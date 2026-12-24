# ChromBPNet Variant Analysis Pipeline

Score variants with five ChromBPNet folds, calculate active allele quantile (AAQ), aggregate effect scores, and select variants using the effect/AAQ/peak-direction rule. P-values are reported separately and do not determine the primary significance call.

## Requirements

Activate `chrombpnet-jax` from the [QuertermousLab fork](https://github.com/QuertermousLab/chrombpnet-refactor). The runner uses native JAX prediction and counts DeepSHAP. It reads both new `.keras` checkpoints and legacy `.h5` checkpoints, preferring `.keras` when both exist. The same model supplies variant and peak scores.

Each model directory must contain all five folds:

```text
models_dir/
  fold_0/
    models/chrombpnet_nobias.keras
    auxiliary/filtered.peaks.bed
  ...
  fold_4/
    models/chrombpnet_nobias.keras
    auxiliary/filtered.peaks.bed
```

The filtered peak files must have narrowPeak columns, including the summit offset. Peak-reference prediction uses the 2,114-bp model input window and averages forward and reverse-complement predicted counts.

## Usage

The runner uses the output directory basename as the model label. Genome overrides are optional when hg38 is in `~/baldar/genome/hg38` or `~/genome/hg38`.

```bash
conda activate chrombpnet-jax
export CHROMBPNET_GENOME=/path/to/hg38.fa
export CHROMBPNET_CHROM_SIZES=/path/to/hg38.chrom.sizes
bash run_analysis.sh variants.tsv /path/to/models/SMC /path/to/results/SMC
```

The defaults are `--engine jax --device cuda --cpus 8`. Use `-j 4` or `--cpus 4` to limit scoring and plot workers. Use `--device cpu` for CPU-only inference. Other engines require their corresponding refactor environments. Equivalent environment variables are `CHROMBPNET_ENGINE`, `CHROMBPNET_DEVICE` and `CHROMBPNET_CPUS`.

The genome requires its FASTA index (`.fai`). The variant input is a headerless TSV with chromosome, 1-based position, reference allele, alternate allele, and variant ID:

```text
chr1	2320766	C	T	rs36096196
chr1	3409348	C	A	rs2493298
```

Other environment overrides are `CHROMBPNET_PYTHON`, `CHROMBPNET_GPU_MAX_USED_MB` (default 2000), and `CHROMBPNET_PEAK_BATCH_SIZE` (default 64). Set `CHROMBPNET_SKIP_SHAP=1` to skip SHAP and plots, or `CHROMBPNET_SKIP_PLOTS=1` to skip only plots. GPU selection respects `CUDA_VISIBLE_DEVICES`.

Use `--legacy-output` with `run_analysis.sh` or `score_variants.py` for older notebooks that require uncompressed shuffled TSVs or a stored `projected_shap/seq` dataset.

The background samples 10 × the number of variants with replacement, with seed 1234 for sampling and shuffling. Each fold uses identical variant and seed pairs. Counts DeepSHAP uses 20 dinucleotide references and a fixed seed of 1234. Archived SHAP plots can differ because the legacy scorer drew unseeded references. SHAP values do not enter the significance rule.

## AAQ and primary significance

For each variant and fold:

```text
active_counts = max(allele1_pred_counts, allele2_pred_counts)
AAQ = max(1/N, count(peak_pred_counts < active_counts) / N)
```

Here N is the number of valid peaks in that fold's full filtered peak reference. Ties use a strict less-than comparison. Ensemble AAQ is the arithmetic mean of the five fold AAQs; ensemble logfc is the mean signed log2(allele2_counts / allele1_counts).

The significance rule is exactly:

```sql
ABS(logfc) >= 0.25
AND active_allele_quantile >= 0.05
AND (in_peak = TRUE OR (in_peak = FALSE AND logfc > 0))
```

`in_peak` means the variant reference span `[POS-1, POS-1+len(allele1))` overlaps the union of the five model-specific filtered peak sets. All thresholds are inclusive. No P-value or FDR threshold is added. The absolute value is taken **after averaging signed logfc**, so opposing fold effects can cancel.

IPS uses a different aggregation:

```text
IPS = mean(abs(fold logfc)) * mean(fold JSD) * mean(fold AAQ)
```

`IPS.pval` and `abs_logfc_x_jsd.pval` are informational upper-tail empirical P-values from matched five-fold shuffled backgrounds, using `(1 + number of background scores >= observed) / (N_background + 1)`. Background rows must match across folds by variant, coordinates, alleles, and random seed. If no background files exist, these P-value columns are omitted; partial backgrounds cause failure.

## Outputs

```text
output_dir/
  fold_0.variant_scores.tsv          # Allele count and profile effects, through fold_4
  fold_0.variant_scores.shuffled.tsv.gz  # Matched background for empirical tests
  fold_0.variant_predictions.h5      # Counts and profiles for replotting
  fold_0.variant_shap.counts.h5      # Optional sequences and full SHAP values
  fold_0.peak_scores.tsv             # Full peak-reference count predictions
  fold_0.peak_scores.tsv.json        # Cache signatures and checksum
  fold_0.AAQ.tsv                     # Per-fold variant AAQ
  MODEL_ensemble_scores.tsv          # All variants, including AAQ and significant
  MODEL_sig_hits.tsv                 # Variants passing the primary rule
  MODEL_provenance.json              # Definitions, source hashes, and counts
  plots/                            # Optional variant profiles and SHAP logos
```

The runner publishes an ensemble only after all five folds succeed. Missing folds, inconsistent variants, non-finite scores, or mismatched backgrounds fail explicitly. Peak-reference caches are verified against model/reference signatures and output checksums. Scoring caches are invalidated when their recorded inputs change. Old output files may remain after a failed rerun; check the exit status and provenance before using results.

### Storage and compatibility

The default stores `raw/seq` and `shap/seq` once. The plotter reconstructs projected scores by multiplying the one-hot sequence by the SHAP values for the displayed window. It also reads archived files with stored projections. For full arrays in either format, use `read_projected_shap(handle)` from `plot_snps.py` with an open h5py file.

`filter_snps.py` accepts plain and gzip-compressed backgrounds in the same ensemble. When both versions exist for one fold, it checks the scoring marker to identify the current file. Use separate directories for unrelated runs.

After all five folds, aggregation and any requested plots finish successfully, the runner removes leftover scoring `.tmp` files and, in compact mode, plain backgrounds identical to the decompressed gzip output. It keeps variant predictions, SHAP, peak caches, fold scores, logs, plots and provenance for reuse. A failed run skips this cleanup.

Existing scores can be summarized without GPU inference:

```bash
python filter_snps.py -d scores -c MODEL -o results -m /path/to/models
```

By default, this uses `fold_N.peak_scores.tsv` in the score directory. To reuse an external verified peak cache, add `--peak-predictions-dir DIR`; this expects `fold_N.tsv.gz` and companion `fold_N.json` provenance files.

## Validation

```bash
python -m unittest discover -s . -p 'test_*.py' -v
bash -n run_analysis.sh
```

Tests cover one-based coordinates, indels, strand averaging, matched shuffles, cache validation, AAQ ties and its minimum quantile, threshold inclusivity, direction outside peaks, half-open interval boundaries, reference-allele spans, fold cancellation, reordered variants, and missing folds. Peak inference can be checked with `score_peaks.py --benchmark-batches 1` and its required model/reference arguments; benchmark mode does not publish a partial reference. Inference first checks predictions for up to 16 variants against stored allele counts.

## References

- [ChromBPNet](https://github.com/kundajelab/chrombpnet)
- [Variant-scorer](https://github.com/kundajelab/variant-scorer)
