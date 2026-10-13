#!/usr/bin/env bash
# Score all five folds, calibrate AAQ, and apply the effect/AAQ/peak rule.
set -euo pipefail
if (( $# != 3 )); then
    echo "Usage: bash $0 <snp_file> <models_dir> <output_dir>" >&2
    exit 2
fi
snp_file=$1
models_dir=$2
output_dir=$3
label=$(basename -- "$output_dir")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${CHROMBPNET_PYTHON:-python}
scorer=${CHROMBPNET_SCORER:-/nfs/baldar/quanyiz/app/variant-scorer/src}
genome=${CHROMBPNET_GENOME:-/nfs/baldar/quanyiz/genome/hg38/hg38.fa}
chrom_sizes=${CHROMBPNET_CHROM_SIZES:-/nfs/baldar/quanyiz/genome/hg38/hg38.chrom.sizes}
threshold=${CHROMBPNET_GPU_MAX_USED_MB:-2000}
[[ $threshold =~ ^[0-9]+$ ]] || exit 2
mkdir -p -- "$output_dir"
for path in "$snp_file" "$genome" "$chrom_sizes" "$scorer/variant_scoring.py" "$script_dir/score_peaks.py"; do
    [[ -r $path && -s $path ]] || { echo "Missing required input: $path" >&2; exit 1; }
done
for fold in {0..4}; do
    for rel in models/chrombpnet_nobias.h5 auxiliary/filtered.peaks.bed; do
        [[ -s $models_dir/fold_$fold/$rel ]] || { echo "Missing fold input: $fold/$rel" >&2; exit 1; }
    done
done
mapfile -t gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader)
(( ${#gpus[@]} > 0 )) || { echo 'No GPUs found' >&2; exit 1; }
if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
    allowed=0
    visible=",${CUDA_VISIBLE_DEVICES// /},"
    for gpu in "${gpus[@]}"; do
        uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader)
        if [[ $visible == *",$gpu,"* || $visible == *",$uuid,"* ]]; then allowed=$((allowed + 1)); fi
    done
    (( allowed > 0 )) || { echo 'No GPUs permitted by CUDA_VISIBLE_DEVICES' >&2; exit 1; }
fi
declare -A jobs=()
failed=false
reap() {
    local gpu pid
    for gpu in "${!jobs[@]}"; do
        pid=${jobs[$gpu]}
        if ! kill -0 "$pid" 2>/dev/null; then
            if ! wait "$pid"; then failed=true; fi
            unset 'jobs[$gpu]'
        fi
    done
}
run_fold() {
    local fold=$1 gpu=$2 prefix model peaks signature
    prefix="$output_dir/fold_$fold"
    model="$models_dir/fold_$fold/models/chrombpnet_nobias.h5"
    peaks="$models_dir/fold_$fold/auxiliary/filtered.peaks.bed"
    export CUDA_VISIBLE_DEVICES=$gpu
    signature=$(sha256sum "$snp_file" "$model" "$scorer/variant_scoring.py" "$scorer/utils/helpers.py" "$scorer/generators/variant_generator.py" "$chrom_sizes" "$genome.fai" | sha256sum)
    if [[ ! -s $prefix.scoring.complete ]] || [[ $(cat "$prefix.scoring.complete") != "$signature" ]] ||
       [[ ! -s $prefix.variant_scores.tsv || ! -s $prefix.variant_scores.shuffled.tsv || ! -s $prefix.variant_predictions.h5 ]]; then
        # The scorer may reuse a shuffled TSV; never reuse it after a signature change.
        if [[ -e $prefix.variant_scores.shuffled.tsv ]]; then
            mv -- "$prefix.variant_scores.shuffled.tsv" "$prefix.variant_scores.shuffled.tsv.before_$(date +%s%N)"
        fi
        "$python_bin" -u "$scorer/variant_scoring.py" -l "$snp_file" -g "$genome" -m "$model" \
            -o "$prefix" -s "$chrom_sizes" -sc chrombpnet > "$prefix.scoring.log" 2>&1
        [[ -s $prefix.variant_scores.tsv && -s $prefix.variant_scores.shuffled.tsv && -s $prefix.variant_predictions.h5 ]]
        printf '%s\n' "$signature" > "$prefix.scoring.complete"
    fi
    "$python_bin" -u "$script_dir/score_peaks.py" --model "$model" --peaks "$peaks" \
        --variants "$prefix.variant_scores.tsv" --genome "$genome" --chrom-sizes "$chrom_sizes" \
        --output "$prefix.peak_scores.tsv" --batch-size "${CHROMBPNET_PEAK_BATCH_SIZE:-64}" > "$prefix.peak_scoring.log" 2>&1
    if [[ ${CHROMBPNET_SKIP_SHAP:-0} != 1 ]]; then
        signature=$(sha256sum "$snp_file" "$model" "$scorer/variant_shap.py" | sha256sum)
        if [[ ! -s $prefix.shap.complete ]] || [[ $(cat "$prefix.shap.complete") != "$signature" ]] || [[ ! -s $prefix.variant_shap.counts.h5 ]]; then
            "$python_bin" -u "$scorer/variant_shap.py" -l "$snp_file" -g "$genome" -m "$model" \
                -o "$prefix" -s "$chrom_sizes" -sc chrombpnet > "$prefix.shap.log" 2>&1
            [[ -s $prefix.variant_shap.counts.h5 ]]
            printf '%s\n' "$signature" > "$prefix.shap.complete"
        fi
    fi
    echo "Completed fold $fold on GPU $gpu"
}
for fold in {0..4}; do
    selected=''
    while [[ -z $selected ]]; do
        reap
        [[ $failed == false ]] || break
        while IFS=, read -r gpu used; do
            gpu=${gpu//[[:space:]]/}; used=${used//[[:space:]]/}
            if [[ ${CUDA_VISIBLE_DEVICES+x} ]]; then
                uuid=$(nvidia-smi --id="$gpu" --query-gpu=uuid --format=csv,noheader)
                visible=",${CUDA_VISIBLE_DEVICES// /},"
                [[ $visible == *",$gpu,"* || $visible == *",$uuid,"* ]] || continue
            fi
            if [[ $used =~ ^[0-9]+$ && -z ${jobs[$gpu]:-} ]] && (( used < threshold )); then selected=$gpu; break; fi
        done < <(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
        [[ -n $selected ]] || sleep 10
    done
    [[ $failed == false ]] || break
    (set -e; run_fold "$fold" "$selected") &
    jobs[$selected]=$!
done
for gpu in "${!jobs[@]}"; do
    if ! wait "${jobs[$gpu]}"; then failed=true; fi
done
[[ $failed == false ]] || { echo 'A fold failed; ensemble was not published. See fold logs.' >&2; exit 1; }
"$python_bin" -u "$script_dir/filter_snps.py" -d "$output_dir" -c "$label" -o "$output_dir" -m "$models_dir"
if [[ ${CHROMBPNET_SKIP_SHAP:-0} != 1 && ${CHROMBPNET_SKIP_PLOTS:-0} != 1 ]]; then
    "$python_bin" -u "$script_dir/plot_snps.py" -s "$snp_file" -d "$output_dir" -c "$label" -o "$output_dir/plots"
fi
