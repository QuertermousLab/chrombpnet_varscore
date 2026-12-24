"""Five-fold AAQ/IPS aggregation and effect/AAQ/peak-direction significance."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from score_storage import background_path

RULE = 'ABS(logfc) >= 0.25 AND active_allele_quantile >= 0.05 AND (in_peak OR (NOT in_peak AND logfc > 0))'


def aaq(counts, reference):
    counts = np.asarray(counts, dtype=float)
    if not np.isfinite(counts).all() or (counts <= 0).any():
        raise ValueError('Invalid allele predicted counts')
    ref = np.sort(np.asarray(reference, dtype=float))
    if not len(ref) or not np.isfinite(ref).all() or (ref <= 0).any():
        raise ValueError('Invalid peak predicted counts')
    return np.maximum(1, np.searchsorted(ref, counts, side='left')) / len(ref)


def in_peaks(frame, peaks):
    out = np.zeros(len(frame), dtype=bool)
    for chrom in frame.chr.unique():
        index = np.flatnonzero(frame.chr.to_numpy() == chrom)
        p = peaks[peaks.chr == chrom].sort_values('start')
        if p.empty:
            continue
        start = frame.iloc[index].pos.to_numpy() - 1
        end = start + frame.iloc[index].allele1.str.len().to_numpy()
        j = np.searchsorted(p.start.to_numpy(), end, side='left') - 1
        out[index] = (j >= 0) & (np.maximum.accumulate(p.end.to_numpy())[np.maximum(j, 0)] > start)
    return out


def significant(frame):
    return (frame.logfc.abs() >= .25) & (frame.active_allele_quantile >= .05) & (frame.in_peak | (frame.logfc > 0))


def empirical_p(observed, background):
    b = np.sort(background)
    return (len(b) - np.searchsorted(b, observed, side='left') + 1) / (len(b) + 1)


def fingerprint(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return {'path': str(path.resolve()), 'sha256': h.hexdigest()}


def mean_filter_sig_snp(base_dir, cluster_name, output_dir, models_dir, peak_predictions_dir=None):
    base, output, models = Path(base_dir), Path(output_dir), Path(models_dir)
    output.mkdir(parents=True, exist_ok=True)
    observed, backgrounds, peak_sets, sources = [], [], [], []
    for fold in range(5):
        score_path = base / f'fold_{fold}.variant_scores.tsv'
        df = pd.read_csv(score_path, sep='\t').set_index('variant_id', drop=False)
        numeric = ['logfc', 'jsd', 'allele1_pred_counts', 'allele2_pred_counts']
        if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
            raise ValueError(f'Non-finite variant scores: {score_path}')
        if not df.index.is_unique:
            raise ValueError(f'Duplicate variant IDs: {score_path}')
        if observed:
            if set(df.index) != set(observed[0].index):
                raise ValueError('All five folds must score exactly the same variants')
            df = df.loc[observed[0].index]
            if not df[['chr', 'pos', 'allele1', 'allele2']].equals(observed[0][['chr', 'pos', 'allele1', 'allele2']]):
                raise ValueError('Fold variant coordinates/alleles differ')
        peak_path = models / f'fold_{fold}/auxiliary/filtered.peaks.bed'
        peaks = pd.read_csv(peak_path, sep='\t', header=None, usecols=[0, 1, 2], names=['chr', 'start', 'end'])
        peak_sets.append(peaks)
        pred_path = (Path(peak_predictions_dir) / f'fold_{fold}.tsv.gz' if peak_predictions_dir else base / f'fold_{fold}.peak_scores.tsv')
        meta_path = (Path(peak_predictions_dir) / f'fold_{fold}.json' if peak_predictions_dir else pred_path.with_suffix(pred_path.suffix + '.json'))
        if peak_predictions_dir and not meta_path.exists():
            raise ValueError(f'Missing peak cache provenance: {meta_path}')
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            if meta['output_sha256'] != fingerprint(pred_path)['sha256']:
                raise ValueError(f'Peak cache checksum mismatch: {pred_path}')
            model_name = Path(meta.get('model_path', 'chrombpnet_nobias.h5')).name
            if model_name not in {f'chrombpnet_nobias.{ext}' for ext in ('keras', 'h5', 'hdf5', 'pt')}:
                raise ValueError(f'Invalid peak cache model: {model_name}')
            model_path = models / f'fold_{fold}/models' / model_name
            signed = {str(Path(k).resolve()): v for k, v in meta['signature'].items()}
            for path in [model_path, peak_path]:
                if signed.get(str(path.resolve())) != fingerprint(path)['sha256']:
                    raise ValueError(f'Peak cache model/reference mismatch: {path}')
            sources.append(fingerprint(meta_path))
        predicted = pd.read_csv(pred_path, sep='\t')
        ref = predicted['predicted_counts' if 'predicted_counts' in predicted else 'peak_score'].to_numpy()
        df['active_allele_quantile'] = aaq(df[['allele1_pred_counts', 'allele2_pred_counts']].max(axis=1), ref)
        df[['variant_id', 'active_allele_quantile']].to_csv(output / f'fold_{fold}.AAQ.tsv', sep='\t', index=False)
        observed.append(df)
        sources.extend(fingerprint(p) for p in [score_path, peak_path, pred_path])
        null_path = background_path(base, fold)
        if null_path.exists():
            null = pd.read_csv(null_path, sep='\t')
            if not np.isfinite(null[numeric].to_numpy(dtype=float)).all():
                raise ValueError(f'Non-finite background scores: {null_path}')
            keys = ['variant_id', 'chr', 'pos', 'allele1', 'allele2', 'random_seed']
            if null.duplicated(keys).any():
                raise ValueError('Duplicate shuffled identities')
            if backgrounds and not null[keys].equals(backgrounds[0][keys]):
                raise ValueError('Shuffled examples must match by variant and seed across all five folds')
            null['active_allele_quantile'] = aaq(null[['allele1_pred_counts', 'allele2_pred_counts']].max(axis=1), ref)
            backgrounds.append(null)
            sources.append(fingerprint(null_path))
    if backgrounds and len(backgrounds) != 5:
        raise ValueError('Provide either all five matched shuffled backgrounds or none')
    result = observed[0][['variant_id', 'chr', 'pos', 'allele1', 'allele2']].copy()
    for column in ['allele1_pred_counts', 'allele2_pred_counts', 'logfc', 'jsd', 'original_jsd', 'logfc_x_jsd', 'active_allele_quantile']:
        if all(column in f for f in observed):
            result[column] = np.mean([f[column].to_numpy() for f in observed], axis=0)
    logfc = np.stack([f.logfc.to_numpy() for f in observed])
    result['abs_logfc'] = np.abs(result.logfc)
    result['mean_abs_logfc'] = np.mean(np.abs(logfc), axis=0)
    result['logfc_std'] = np.std(logfc, axis=0, ddof=1)
    result['abs_logfc_x_jsd'] = np.mean([np.abs(f.logfc.to_numpy()) * f.jsd.to_numpy() for f in observed], axis=0)
    result['IPS'] = result.mean_abs_logfc * result.jsd * result.active_allele_quantile
    result['IES'] = result.logfc * result.jsd
    union = pd.concat(peak_sets).drop_duplicates()
    result['in_peak'] = in_peaks(result, union)
    result['significant'] = significant(result)
    if backgrounds:
        null_abs = np.mean([np.abs(f.logfc.to_numpy()) for f in backgrounds], axis=0)
        null_jsd = np.mean([f.jsd.to_numpy() for f in backgrounds], axis=0)
        null_aaq = np.mean([f.active_allele_quantile.to_numpy() for f in backgrounds], axis=0)
        null_ips = null_abs * null_jsd * null_aaq
        result['IPS.pval'] = empirical_p(result.IPS, null_ips)
        null_product = np.mean([np.abs(f.logfc.to_numpy()) * f.jsd.to_numpy() for f in backgrounds], axis=0)
        result['abs_logfc_x_jsd.pval'] = empirical_p(result.abs_logfc_x_jsd, null_product)
    result = result.sort_values('IPS', ascending=False)
    result.to_csv(output / f'{cluster_name}_ensemble_scores.tsv', sep='\t', index=False)
    result[result.significant].to_csv(output / f'{cluster_name}_sig_hits.tsv', sep='\t', index=False)
    metadata = {'rule': RULE, 'folds': 5, 'variants': len(result), 'significant': int(result.significant.sum()),
                'logfc_definition': 'Mean signed log2(allele2_counts / allele1_counts); abs_logfc is absolute value of this mean',
                'AAQ_definition': 'Mean fold AAQ; each fold uses strict peak-count percentile with 1/N floor',
                'peak_definition': 'Union of all five model-specific filtered peak sets; reference allele BED span',
                'IPS_definition': 'mean(abs(logFC)) * mean(JSD) * mean(AAQ)',
                'background_size': len(backgrounds[0]) if backgrounds else 0,
                'P_values_used_for_significance': False, 'sources': sources}
    (output / f'{cluster_name}_provenance.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print(f'{cluster_name}: {len(result)} variants, {int(result.significant.sum())} significant', flush=True)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-d', '--base_dir', required=True)
    parser.add_argument('-c', '--cluster', required=True)
    parser.add_argument('-o', '--output', required=True)
    parser.add_argument('-m', '--models-dir', required=True)
    parser.add_argument('--peak-predictions-dir', help='Reuse verified fold_N.tsv.gz peak prediction caches')
    args = parser.parse_args()
    mean_filter_sig_snp(args.base_dir, args.cluster, args.output, args.models_dir, args.peak_predictions_dir)
