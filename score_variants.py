"""Score one fold with native ChromBPNet inference and matched null backgrounds."""

import argparse
from contextlib import redirect_stdout
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from pyfaidx import Fasta
from scipy.spatial.distance import jensenshannon

from inference import (SEED, allele_batch, digest, load_predictor, model_args, positive, read_sizes,
                       read_variants, settings, shuffled, signature, strands, write_json)
from score_peaks import score_peaks


def probabilities(logits):
    weights = np.exp(logits - logits.mean(axis=1, keepdims=True))
    return weights / weights.sum(axis=1, keepdims=True)


def distances(rows, profile1, profile2):
    p, q = probabilities(profile1), probabilities(profile2)
    with np.errstate(invalid="ignore"):
        original = jensenshannon(q, p, axis=1, base=2.0).astype(np.float64)
    # Near-identical profiles can round to a negative divergence in float32.
    bad = ~np.isfinite(original)
    if bad.any():
        original[bad] = jensenshannon(probabilities(profile2[bad].astype(float)),
                                      probabilities(profile1[bad].astype(float)), axis=1, base=2.0)
    adjusted = original.copy()
    center = p.shape[1] // 2
    for i, (a, b) in enumerate(zip(rows.allele1, rows.allele2)):
        n, m = len(a.strip("-")), len(b.strip("-"))
        if n == m:
            continue
        # Align the right flanks by removing inserted positions and the
        # corresponding trailing positions in the shorter allele's profile.
        longer, shorter = (p[i], q[i]) if n > m else (q[i], p[i])
        aligned = np.delete(longer, np.s_[center + min(n, m):center + max(n, m)])
        other = shorter[:-abs(n - m)]
        adjusted[i] = jensenshannon(aligned / aligned.sum(), other / other.sum(), base=2.0)
    if not np.isfinite(adjusted).all() or not np.isfinite(original).all():
        raise ValueError("Non-finite profile distance")
    return adjusted, original


def score_table(table, model, genome, batch_size, predictions=None):
    width = int(model.input_shape[1])
    results = []
    for start in range(0, len(table), batch_size):
        rows = table.iloc[start:start + batch_size].copy()
        seq1, seq2 = allele_batch(rows, genome, width)
        c1, p1 = strands(model, seq1)
        c2, p2 = strands(model, seq2)
        if predictions is not None:
            for name, values in (("allele1_pred_counts", c1[:, None]), ("allele2_pred_counts", c2[:, None]),
                                 ("allele1_pred_profiles", p1), ("allele2_pred_profiles", p2)):
                if start == 0:
                    predictions.create_dataset(name, (len(table), values.shape[1]), dtype=values.dtype,
                                               compression="gzip", compression_opts=4)
                predictions[name][start:start + len(rows)] = values
        rows["allele1_pred_counts"] = c1
        rows["allele2_pred_counts"] = c2
        rows["logfc"] = np.log2(c2 / c1)
        rows["abs_logfc"] = rows.logfc.abs()
        rows["jsd"], rows["original_jsd"] = distances(rows, p1, p2)
        rows["logfc_x_jsd"] = rows.logfc * rows.jsd
        rows["abs_logfc_x_jsd"] = rows.abs_logfc * rows.jsd
        results.append(rows)
    return pd.concat(results, ignore_index=True)


def add_pvalues(observed, background):
    for col in ("logfc", "abs_logfc", "jsd", "logfc_x_jsd", "abs_logfc_x_jsd"):
        ordered = np.sort(background[col])
        right = len(ordered) - np.searchsorted(ordered, observed[col], side="left")
        p = (right + 1) / (len(ordered) + 1)
        if col in ("logfc", "logfc_x_jsd"):
            left = np.searchsorted(ordered, observed[col], side="right")
            p = 2 * np.minimum(p, (left + 1) / (len(ordered) + 1))
        observed[col + ".pval"] = p


def write_shap(path, args, engine, device, variants, genome):
    model = engine.load_attribution_model(str(args.model), device)
    width = engine.input_length(model)
    n = len(variants)
    with h5py.File(path, "w") as handle:
        ids = variants.variant_id.tolist()
        handle.create_dataset("variant_ids", data=ids + ids, dtype=h5py.string_dtype())
        handle["alleles"] = np.repeat([0, 1], n)
        keys = ("raw", "shap", "projected_shap") if args.legacy_output else ("raw", "shap")
        for key in keys:
            handle.create_dataset(key + "/seq", shape=(2 * n, 4, width),
                                  dtype="i1" if key == "raw" else "f2", compression="gzip", compression_opts=4)
        # Attribute one sequence (20 reference pairs) per JAX step to bound L4 memory.
        # Keep the variant-scorer batch boundary and allele order for the reference RNG.
        for start in range(0, n, 10000):
            rows = variants.iloc[start:start + 10000]
            seqs = np.concatenate(allele_batch(rows, genome, width))
            _, values = next(engine.attribute(model, seqs, ["counts"], device=device, batch_size=16,
                                              num_shuffles=20, seed=SEED))
            if not np.isfinite(values).all() or np.max(np.abs(values)) > np.finfo(np.float16).max:
                raise ValueError("Invalid counts SHAP scores")
            for offset, x, scores in zip((0, n), np.split(seqs, 2), np.split(values, 2)):
                index = slice(offset + start, offset + start + len(rows))
                handle["raw/seq"][index] = x.transpose(0, 2, 1)
                handle["shap/seq"][index] = scores.transpose(0, 2, 1).astype(np.float16)
                if args.legacy_output:
                    handle["projected_shap/seq"][index] = (x * scores).transpose(0, 2, 1).astype(np.float16)


def cached(marker, inputs, paths):
    if not marker.is_file() or not all(p.is_file() for p in paths):
        return False
    try:
        meta = json.loads(marker.read_text())
    except (ValueError, UnicodeError):
        return False
    return (isinstance(meta, dict) and meta.get("inputs") == inputs
            and meta.get("outputs") == [digest(p) for p in paths])


def publish(marker, inputs, paths):
    for path in paths:
        path.with_name(path.name + ".tmp").replace(path)
    write_json(marker, {"inputs": inputs, "outputs": [digest(p) for p in paths]})


def run_fold(args):
    engine, device, model = load_predictor(args)
    width = int(model.input_shape[1])
    variants = read_variants(args.variants, read_sizes(args.chrom_sizes), width)
    args.prefix.parent.mkdir(parents=True, exist_ok=True)

    def output(suffix):
        return args.prefix.with_name(args.prefix.name + "." + suffix)

    key = {"files": signature(args, Path(__file__), args.variants), "runtime": settings(args),
           "seed": SEED, "legacy_output": args.legacy_output}
    scores = output("variant_scores.tsv")
    null = output("variant_scores.shuffled.tsv" if args.legacy_output else "variant_scores.shuffled.tsv.gz")
    predictions = output("variant_predictions.h5")
    marker = output("scoring.complete")
    with Fasta(str(args.genome), rebuild=False) as genome:
        if not cached(marker, key, [scores, null, predictions]):
            print(f"Scoring {len(variants)} variants and {10 * len(variants)} shuffled sequences", flush=True)
            background = score_table(shuffled(variants), model, genome, 16)
            with h5py.File(output("variant_predictions.h5.tmp"), "w") as handle:
                observed = score_table(variants, model, genome, 16, handle.create_group("observed"))
            add_pvalues(observed, background)
            observed.to_csv(output("variant_scores.tsv.tmp"), sep="\t", index=False)
            compression = None if args.legacy_output else {"method": "gzip", "compresslevel": 4, "mtime": 0}
            background.to_csv(null.with_name(null.name + ".tmp"), sep="\t", index=False, compression=compression)
            publish(marker, key, [scores, null, predictions])
        else:
            print("Reusing verified variant scores")
        with output("peak_scoring.log").open("w") as log, redirect_stdout(log):
            score_peaks(args, model, genome, scores, output("peak_scores.tsv"))
        del model
        if not args.skip_shap:
            shap = output("variant_shap.counts.h5")
            marker = output("shap.complete")
            if not cached(marker, key, [shap]):
                with output("shap.log").open("w") as log, redirect_stdout(log):
                    write_shap(output("variant_shap.counts.h5.tmp"), args, engine, device, variants, genome)
                publish(marker, key, [shap])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    model_args(parser)
    parser.add_argument("--variants", type=Path, required=True)
    parser.add_argument("--peaks", type=Path, required=True)
    parser.add_argument("--prefix", type=Path, required=True)
    parser.add_argument("--batch-size", type=positive, default=64, help="Peak prediction batch size")
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--legacy-output", action="store_true",
                        help="Write plain background TSVs and include projected_shap/seq")
    parser.set_defaults(benchmark_batches=0)
    run_fold(parser.parse_args())


if __name__ == "__main__":
    main()
