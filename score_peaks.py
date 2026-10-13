"""Predict full peak-reference counts with the existing no-bias models."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import time

os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '2')
import numpy as np
import pandas as pd
import tensorflow as tf

SCORER = Path(os.environ.get('CHROMBPNET_SCORER', '/nfs/baldar/quanyiz/app/variant-scorer/src'))
sys.path.insert(0, str(SCORER))
from utils.helpers import load_model_wrapper
from generators.peak_generator import PeakGenerator
from generators.variant_generator import VariantGenerator


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--peaks', type=Path, required=True)
    parser.add_argument('--variants', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--genome', required=True)
    parser.add_argument('--chrom-sizes', required=True)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--benchmark-batches', type=int, default=0)
    args = parser.parse_args()
    gpus = tf.config.list_physical_devices('GPU')
    if not gpus:
        raise RuntimeError('GPU unavailable; refusing unintended CPU inference')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    tf.config.threading.set_intra_op_parallelism_threads(4)
    tf.config.threading.set_inter_op_parallelism_threads(2)
    model_path = args.model
    peak_path = args.peaks
    cols = ['chr', 'start', 'end', 'name', 'score', 'strand', 'signal', 'p', 'q', 'summit']
    peaks = pd.read_csv(peak_path, sep='\t', header=None, names=cols)
    peaks = peaks.sort_values(['chr', 'start', 'end', 'summit', 'q']).drop_duplicates(['chr', 'start', 'end'])
    sizes = pd.read_csv(args.chrom_sizes, sep='\t', header=None, index_col=0)[1]
    center = peaks.start + peaks.summit
    valid = peaks.chr.isin(sizes.index) & (center - 1057 > 0) & (center + 1057 <= peaks.chr.map(sizes))
    peaks = peaks.loc[valid].reset_index(drop=True)
    dest = args.output
    dest.parent.mkdir(parents=True, exist_ok=True)
    meta_path = dest.with_suffix(dest.suffix + '.json')
    signature = {str(p): digest(p) for p in [Path(__file__).resolve(), model_path, peak_path, SCORER / 'utils/helpers.py',
                 SCORER / 'generators/peak_generator.py', SCORER / 'generators/variant_generator.py', Path(args.chrom_sizes), Path(args.genome + '.fai')]}
    if dest.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if meta.get('signature') == signature and meta.get('output_sha256') == digest(dest):
            print('Verified existing output', dest, flush=True)
            return
        print('Peak cache changed; recomputing', dest, flush=True)
    full_model = load_model_wrapper(str(model_path))
    model = tf.keras.Model(full_model.inputs, full_model.outputs[1])
    assert model.input_shape[1] == 2114

    @tf.function(experimental_relax_shapes=True)
    def predict(seqs):
        return model(seqs, training=False)

    def counts(seqs):
        forward = np.exp(predict(tf.convert_to_tensor(seqs, dtype=tf.float32)).numpy().reshape(-1))
        reverse = np.exp(predict(tf.convert_to_tensor(seqs[:, ::-1, ::-1].copy(), dtype=tf.float32)).numpy().reshape(-1))
        return (forward + reverse) / 2

    variants = pd.read_csv(args.variants, sep='\t').head(16)
    vg = VariantGenerator(variants, input_len=2114, genome_fasta=args.genome, batch_size=16)
    _, seq1, seq2 = vg[0]
    checks = {}
    for label, seq in [('allele1', seq1), ('allele2', seq2)]:
        actual = counts(seq)
        expected = variants[f'{label}_pred_counts'].to_numpy()
        checks[label + '_max_relative_error'] = float(np.max(np.abs(actual - expected) / np.maximum(expected, 1e-9)))
        if not np.allclose(actual, expected, rtol=2e-3, atol=1e-3):
            raise RuntimeError(f'Stored variant prediction validation failed: {checks}')
    print('Stored variant predictions reproduced:', checks, flush=True)
    generator = PeakGenerator(peaks, input_len=2114, genome_fasta=args.genome, batch_size=args.batch_size)
    predicted = np.empty(len(peaks), dtype=np.float32)
    started = time.time()
    for batch in range(len(generator)):
        _, seqs = generator[batch]
        start = batch * args.batch_size
        predicted[start:start + len(seqs)] = counts(seqs)
        if batch % 100 == 0 or batch + 1 == len(generator):
            print(json.dumps({'model': str(args.model), 'done': start + len(seqs),
                              'total': len(peaks), 'elapsed_seconds': round(time.time() - started, 1)}), flush=True)
        if args.benchmark_batches and batch + 1 >= args.benchmark_batches:
            print('Benchmark seconds:', time.time() - started, flush=True)
            return
    assert np.isfinite(predicted).all() and (predicted > 0).all()
    peaks['predicted_counts'] = predicted
    tmp = dest.with_name(dest.name + '.tmp')
    peaks[['chr', 'start', 'end', 'summit', 'predicted_counts']].to_csv(tmp, sep='\t', index=False, compression='gzip' if dest.suffix == '.gz' else None)
    tmp.replace(dest)
    meta_path.write_text(json.dumps({'signature': signature, 'output_sha256': digest(dest),
        'peaks': len(peaks), 'model_path': str(model_path), 'peak_path': str(peak_path),
        'tensorflow': tf.__version__, 'prediction_validation': checks, 'seconds': time.time() - started,
        'orientation': 'Mean of forward and reverse-complement predicted counts',
        'coordinate_convention': 'Unmodified official variant-scorer PeakGenerator'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
