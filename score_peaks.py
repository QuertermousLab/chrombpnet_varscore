"""Calibrate a no-bias model with all valid, deduplicated peak summits."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from pyfaidx import Fasta
from chrombpnet.training.utils.one_hot import dna_to_one_hot
from inference import (allele_batch, digest, load_predictor, model_args, positive,
                       read_sizes, settings, signature, strands, write_json)


def read_peaks(path, sizes, width):
    cols = ["chr", "start", "end", "name", "score", "strand", "signal", "p", "q", "summit"]
    peaks = pd.read_csv(path, sep="\t", header=None, names=cols)
    peaks = peaks.sort_values(["chr", "start", "end", "summit", "q"]).drop_duplicates(["chr", "start", "end"])
    center = peaks.start + peaks.summit
    valid = (center > width // 2) & (center + width // 2 <= peaks.chr.map(sizes))
    if not valid.any():
        raise ValueError(f"No valid calibration peaks in {path}")
    return peaks.loc[valid, ["chr", "start", "end", "summit"]].reset_index(drop=True)


def peak_batch(rows, genome, width):
    # Match variant-scorer PeakGenerator's 1-based, inclusive get_seq convention.
    seqs = []
    for row in rows.itertuples(index=False):
        first = row.start + row.summit - width // 2
        seqs.append(str(genome.get_seq(row.chr, first, first + width - 1)))
    return dna_to_one_hot(seqs)


def validate_predictions(model, variants, genome, width):
    panel = pd.read_csv(variants, sep="\t", nrows=16, keep_default_na=False)
    checks = {}
    for label, seqs in zip(("allele1", "allele2"), allele_batch(panel, genome, width)):
        actual, _ = strands(model, seqs)
        expected = panel[f"{label}_pred_counts"].to_numpy()
        checks[label + "_max_relative_error"] = float(np.max(np.abs(actual - expected) / np.maximum(expected, 1e-9)))
        if not np.allclose(actual, expected, rtol=2e-3, atol=1e-3):
            raise ValueError(f"Stored variant prediction validation failed: {checks}")
    return checks


def score_peaks(args, model, genome, variants, dest):
    started = time.monotonic()
    width = int(model.input_shape[1])
    meta_path = dest.with_suffix(dest.suffix + ".json")
    key = signature(args, Path(__file__), args.peaks)
    runtime = {**settings(args), "batch_size": args.batch_size}
    checks = validate_predictions(model, variants, genome, width)
    print("Stored variant predictions reproduced:", checks, flush=True)
    if dest.exists() and meta_path.exists() and not args.benchmark_batches:
        meta = json.loads(meta_path.read_text())
        if (meta.get("signature") == key and meta.get("runtime") == runtime
                and meta.get("output_sha256") == digest(dest)):
            print(f"Reusing verified peak scores from {dest}")
            return
    peaks = read_peaks(args.peaks, read_sizes(args.chrom_sizes), width)
    predicted = np.empty(len(peaks), dtype=np.float32)
    for batch, start in enumerate(range(0, len(peaks), args.batch_size), 1):
        seqs = peak_batch(peaks.iloc[start:start + args.batch_size], genome, width)
        predicted[start:start + len(seqs)], _ = strands(model, seqs)
        if batch % 100 == 0 or start + len(seqs) == len(peaks):
            print(json.dumps({"model": str(args.model), "done": start + len(seqs), "total": len(peaks),
                              "elapsed_seconds": round(time.monotonic() - started, 1)}), flush=True)
        if args.benchmark_batches and batch >= args.benchmark_batches:
            print("Benchmark seconds:", time.monotonic() - started)
            return
    peaks["predicted_counts"] = predicted
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".tmp")
    peaks.to_csv(tmp, sep="\t", index=False, compression="gzip" if dest.suffix == ".gz" else None)
    tmp.replace(dest)
    write_json(meta_path, {"signature": key, "output_sha256": digest(dest), "runtime": runtime,
                           "peaks": len(peaks), "model_path": str(args.model), "peak_path": str(args.peaks),
                           "prediction_validation": checks, "seconds": time.monotonic() - started,
                           "orientation": "Mean of forward and reverse-complement predicted counts",
                           "coordinate_convention": "variant-scorer PeakGenerator (1-based inclusive)"})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser)
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive, default=64)
    parser.add_argument("--benchmark-batches", type=int, default=0)
    args = parser.parse_args()
    _, _, model = load_predictor(args)
    with Fasta(str(args.genome), rebuild=False) as genome:
        score_peaks(args, model, genome, args.variants, args.output)


if __name__ == "__main__":
    main()
