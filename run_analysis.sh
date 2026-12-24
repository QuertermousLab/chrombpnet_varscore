#!/usr/bin/env bash
# Score all five folds, calibrate AAQ, and apply the effect/AAQ/peak rule.
set -euo pipefail

usage() {
    echo "Usage: bash $0 [-j|--cpus N] [--engine NAME] [--device cuda|cpu] [--legacy-output] <snp_file> <models_dir> <output_dir>"
    echo "Defaults: --engine jax --device cuda --cpus 8"
    echo "  --legacy-output  Store projected SHAP and plain shuffled TSVs for older readers"
    exit "${1:-2}"
}

cpus=${CHROMBPNET_CPUS:-8}
engine=${CHROMBPNET_ENGINE:-jax}
device=${CHROMBPNET_DEVICE:-cuda}
extra=()
options=$(getopt -o j:h -l cpus:,engine:,device:,legacy-output,help -- "$@") || usage
eval "set -- $options"
while true; do
    case "$1" in
        -j|--cpus) cpus=$2 ;;
        --engine) engine=$2 ;;
        --device) device=$2 ;;
        --legacy-output) extra+=(--legacy-output); shift; continue ;;
        -h|--help) usage 0 ;;
        --) shift; break ;;
        *) usage ;;
    esac
    shift 2
done
(( $# == 3 )) || usage
[[ $cpus =~ ^[1-9][0-9]*$ && ( $device == cpu || $device == cuda ) ]] || usage
case "$engine" in
    jax|tensorflow) extensions=(keras h5 hdf5) ;;
    pytorch) extensions=(pt h5 hdf5) ;;
    tensorflow-old) extensions=(h5 hdf5) ;;
    *) echo "Unknown engine: $engine" >&2; exit 2 ;;
esac

snp_file=$1
models_dir=$2
mkdir -p -- "$3"
output_dir=$(cd -- "$3" && pwd)
label=$(basename -- "$output_dir")
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python_bin=${CHROMBPNET_PYTHON:-python}
genome_root="$HOME/baldar/genome/hg38"
[[ -d $genome_root ]] || genome_root="$HOME/genome/hg38"
genome=${CHROMBPNET_GENOME:-$genome_root/hg38.fa}
chrom_sizes=${CHROMBPNET_CHROM_SIZES:-$genome_root/hg38.chrom.sizes}
threshold=${CHROMBPNET_GPU_MAX_USED_MB:-2000}
peak_batch=${CHROMBPNET_PEAK_BATCH_SIZE:-64}
[[ $threshold =~ ^[0-9]+$ && $peak_batch =~ ^[1-9][0-9]*$ ]] || usage

for path in "$snp_file" "$genome" "$genome.fai" "$chrom_sizes"; do
    [[ -r $path && -s $path ]] || { echo "Missing required input: $path" >&2; exit 1; }
done
models=()
for fold in {0..4}; do
    dir="$models_dir/fold_$fold"
    for ext in "${extensions[@]}"; do
        model="$dir/models/chrombpnet_nobias.$ext"
        if [[ -s $model ]]; then
            models+=("$model")
            break
        fi
    done
    [[ -s $dir/auxiliary/filtered.peaks.bed && -n ${models[$fold]:-} ]] || {
        echo "Missing $engine model or filtered peaks in $dir" >&2
        exit 1
    }
done

cpu_list=$("$python_bin" -c 'import os, sys; print(",".join(map(str, sorted(os.sched_getaffinity(0))[:int(sys.argv[1])])))' "$cpus")
taskset -pc "$cpu_list" "$$" >/dev/null
export OMP_NUM_THREADS="$cpus" OPENBLAS_NUM_THREADS="$cpus" MKL_NUM_THREADS="$cpus"
export NUMBA_NUM_THREADS="$cpus" NUMEXPR_NUM_THREADS="$cpus" TF_NUM_INTRAOP_THREADS="$cpus"
export TF_NUM_INTEROP_THREADS=1 XLA_PYTHON_CLIENT_PREALLOCATE=false MPLBACKEND=Agg
echo "Scoring with $engine on $device, CPU limit $cpus ($cpu_list)"
if [[ ${CHROMBPNET_SKIP_SHAP:-0} == 1 ]]; then extra+=(--skip-shap); fi
run_fold() {
    local fold=$1 gpu=$2 prefix="$output_dir/fold_$1"
    export CUDA_VISIBLE_DEVICES="${gpu%cpu}"
    "$python_bin" -u "$script_dir/score_variants.py" --engine "$engine" --device "$device" --cpus "$cpus" \
        --variants "$snp_file" --model "${models[$fold]}" --genome "$genome" --chrom-sizes "$chrom_sizes" \
        --peaks "$models_dir/fold_$fold/auxiliary/filtered.peaks.bed" --prefix "$prefix" \
        --batch-size "$peak_batch" "${extra[@]}" > "$prefix.scoring.log" 2>&1 || {
        echo "Fold $fold failed. See $prefix.scoring.log" >&2
        return 1
    }
    echo "Completed fold $fold on device $gpu"
}

declare -A jobs=() allowed=()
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

if [[ $device == cpu ]]; then
    export JAX_PLATFORMS=cpu
    for fold in {0..4}; do run_fold "$fold" cpu; done
else
    # Match numeric CUDA masks to the device indices reported by nvidia-smi.
    export CUDA_DEVICE_ORDER=PCI_BUS_ID
    visible=${CUDA_VISIBLE_DEVICES-}
    visible=",${visible// /},"
    while IFS=, read -r gpu uuid; do
        uuid=${uuid// /}
        if [[ ! ${CUDA_VISIBLE_DEVICES+x} || $visible == *",$gpu,"* || $visible == *",$uuid,"* ]]; then
            allowed[$gpu]=1
        fi
    done < <(nvidia-smi --query-gpu=index,uuid --format=csv,noheader)
    (( ${#allowed[@]} )) || { echo "No permitted GPUs. Check CUDA_VISIBLE_DEVICES." >&2; exit 1; }
    for fold in {0..4}; do
        selected=''
        while [[ -z $selected ]]; do
            reap
            [[ $failed == false ]] || break
            memory=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)
            while IFS=, read -r gpu used; do
                used=${used// /}
                [[ -n ${allowed[$gpu]:-} && -z ${jobs[$gpu]:-} ]] || continue
                if [[ $used =~ ^[0-9]+$ ]] && (( used < threshold )); then selected=$gpu; break; fi
            done <<< "$memory"
            [[ -n $selected ]] || sleep 10
        done
        [[ $failed == false ]] || break
        run_fold "$fold" "$selected" &
        jobs[$selected]=$!
    done
    for gpu in "${!jobs[@]}"; do
        if ! wait "${jobs[$gpu]}"; then failed=true; fi
    done
fi
[[ $failed == false ]] || { echo 'A fold failed. No new ensemble was published.' >&2; exit 1; }
"$python_bin" -u "$script_dir/filter_snps.py" -d "$output_dir" -c "$label" -o "$output_dir" -m "$models_dir"
if [[ ${CHROMBPNET_SKIP_SHAP:-0} != 1 && ${CHROMBPNET_SKIP_PLOTS:-0} != 1 ]]; then
    "$python_bin" -u "$script_dir/plot_snps.py" -s "$snp_file" -d "$output_dir" -c "$label" \
        -o "$output_dir/plots" --cpus "$cpus"
fi
"$python_bin" "$script_dir/score_storage.py" "$output_dir" "${extra[@]}"
