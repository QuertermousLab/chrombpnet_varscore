import pandas as pd
import numpy as np
import os
import h5py
try:
    import hdf5plugin  # Register Blosc filters used by archived Deepdish files.
except ImportError:
    pass
import argparse
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.pyplot import figure
import logomaker
from multiprocessing import Pool

plt.rcParams.update({'xtick.labelsize': 15, 'ytick.labelsize': 15})
FLANK = 150


def read_projected_shap(handle, flank=None):
    """Return (alleles, bases, positions) from either SHAP layout."""
    stored = handle.get("projected_shap/seq")
    values = stored if stored is not None else handle["shap/seq"]
    if values.ndim != 3 or values.shape[1] != 4:
        raise ValueError("Expected four SHAP channels per sequence")
    window = slice(None)
    if flank is not None:
        center = values.shape[2] // 2
        if center < flank:
            raise ValueError("SHAP sequence is shorter than the plot window")
        window = slice(center - flank, center + flank)
    if stored is not None:
        return stored[:, :, window]
    raw = handle["raw/seq"]
    if raw.shape != values.shape:
        raise ValueError("Raw sequences and SHAP scores have different shapes")
    # Multiplication by a one-hot mask preserves the stored float16 values.
    return raw[:, :, window] * values[:, :, window]

def softmax(x, temp=1):
    norm_x = x - np.max(x, axis=1, keepdims=True)
    exp_x = np.exp(temp * norm_x)
    return exp_x / np.sum(exp_x, axis=1, keepdims=True)

def plot_single_variant(args_tuple):
    row, a1_pred_single, a2_pred_single, a1_shap_single, a2_shap_single, output_dir, cluster_name = args_tuple
    
    variant_id = row['variant_id']
    if os.path.basename(str(variant_id)) != str(variant_id):
        raise ValueError(f"Invalid variant ID for a plot filename: {variant_id}")
    outfile = os.path.join(output_dir, f"{variant_id}.pdf")

    center_shap = a1_shap_single.shape[0] // 2
    center_pred = a1_pred_single.shape[0] // 2
    flank = FLANK
    
    try:
        a1_shap = a1_shap_single[center_shap-flank:center_shap+flank]
        a2_shap = a2_shap_single[center_shap-flank:center_shap+flank]
        a1_pred = a1_pred_single[center_pred-flank:center_pred+flank]
        a2_pred = a2_pred_single[center_pred-flank:center_pred+flank]

        if a1_shap.size == 0 or a1_pred.size == 0:
            raise ValueError(f"Empty profile for {variant_id}")

        v_min = np.nanmin([np.nanmin(a1_shap), np.nanmin(a2_shap)])
        v_max = np.nanmax([np.nanmax(a1_shap), np.nanmax(a2_shap)])
        
        padding = (v_max - v_min) * 0.1 if v_max != v_min else 0.05
        ylim = [v_min - padding, v_max + padding]
        if ylim[0] == ylim[1]: ylim[1] += 0.01

        x = np.arange(-flank, flank)
        c = np.zeros(flank * 2)

        fig = figure(figsize=(21, 11))
        
        # Plot 1: Profile Prediction
        ax1 = fig.add_subplot(311)
        ax1.plot(x, c, color='black')
        ax1.axvline(x=0, color='black', ls='--', linewidth=1)
        ax1.set_xlim(-flank, flank)
        ax1.set_title(f"{variant_id} ({row['ref_allele']}/{row['alt_allele']}) --- {cluster_name}", fontsize=21, weight='bold')
        
        ax1.plot(x, a1_pred, color='royalblue', label=f"Ref ({row['ref_allele']})")
        ax1.plot(x, a2_pred, color='firebrick', label=f"Alt ({row['alt_allele']})")
        ax1.legend(prop={'size': 16}, loc='upper right')

        # Plot 2: Ref SHAP Logo
        ax2 = fig.add_subplot(312)
        df1 = pd.DataFrame(a1_shap, columns=['A','C','G','T'])
        logo1 = logomaker.Logo(df1, ax=ax2)
        logo1.ax.set_ylim(ylim)
        logo1.ax.axvline(x=flank, color='black', ls='--', linewidth=1)
        
        ticks = range(0, (flank * 2) + 1, 50)
        logo1.ax.set_xticks(ticks)
        logo1.ax.set_xticklabels([str(i-flank) for i in ticks])
        ax2.text(0.98, 0.90, "Ref SHAP", transform=ax2.transAxes, size=16, weight='bold', ha='right', bbox=dict(facecolor='white', alpha=0.8))

        # Plot 3: Alt SHAP Logo
        ax3 = fig.add_subplot(313)
        df2 = pd.DataFrame(a2_shap, columns=['A','C','G','T'])
        logo2 = logomaker.Logo(df2, ax=ax3)
        logo2.ax.set_ylim(ylim)
        logo2.ax.axvline(x=flank, color='black', ls='--', linewidth=1)
        
        logo2.ax.set_xticks(ticks)
        logo2.ax.set_xticklabels([str(i-flank) for i in ticks])
        ax3.text(0.98, 0.90, "Alt SHAP", transform=ax3.transAxes, size=16, weight='bold', ha='right', bbox=dict(facecolor='white', alpha=0.8))

        plt.subplots_adjust(hspace=0.4)
        plt.savefig(outfile, format='pdf')
        plt.close(fig)
        
    except Exception as e:
        raise RuntimeError(f"Error plotting {variant_id}") from e

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-s", "--snp_file", required=True)
    parser.add_argument("-d", "--base_dir", required=True)
    parser.add_argument("-c", "--cluster", required=True)
    parser.add_argument("-o", "--output_dir", required=True)
    parser.add_argument("-j", "--cpus", type=int, default=int(os.getenv("CHROMBPNET_CPUS", "8")))
    args = parser.parse_args()
    if args.cpus < 1:
        parser.error("--cpus must be positive")

    shap_inputs = pd.read_table(args.snp_file, names=['chr', 'pos', 'ref_allele', 'alt_allele', 'variant_id'],
                                dtype={'variant_id': str}, keep_default_na=False).set_index('variant_id', drop=False)
    scores = pd.read_table(os.path.join(args.base_dir, "fold_0.variant_scores.tsv"),
                           dtype={'variant_id': str}, keep_default_na=False)
    shap_inputs = shap_inputs.loc[scores.variant_id].reset_index(drop=True)

    print(f"Loading data from {args.base_dir}")
    folds = [f"fold_{i}" for i in range(5)]
    
    preds_a1, preds_a2 = [], []
    shaps_a1, shaps_a2 = [], []
    
    valid_count = 0
    for fold in folds:
        pred_file = os.path.join(args.base_dir, f"{fold}.variant_predictions.h5")
        shap_file = os.path.join(args.base_dir, f"{fold}.variant_shap.counts.h5")
        
        if os.path.exists(pred_file) and os.path.exists(shap_file):
            print(f"  > Reading {fold}...")
            with h5py.File(pred_file, 'r') as f:
                c1 = np.array(f['observed']['allele1_pred_counts']) # shape (N, 1)
                c2 = np.array(f['observed']['allele2_pred_counts']) # shape (N, 1)
                p1 = np.array(f['observed']['allele1_pred_profiles']) # shape (N, 1000)
                p2 = np.array(f['observed']['allele2_pred_profiles']) # shape (N, 1000)
                
                preds_a1.append(c1 * softmax(p1))
                preds_a2.append(c2 * softmax(p2))

            with h5py.File(shap_file, 'r') as h:
                alleles = h['alleles'][:]
                ids = h['variant_ids']
                if h5py.check_string_dtype(ids.dtype) is not None:
                    expected = np.tile(shap_inputs.variant_id.to_numpy(), 2)
                    if not np.array_equal(ids.asstr()[:], expected):
                        raise ValueError(f"SHAP variant order differs in {fold}")
                seq_shap = read_projected_shap(h, FLANK).transpose(0, 2, 1)
                if len(c1) != len(shap_inputs) or len(seq_shap) != len(shap_inputs) * 2:
                    raise ValueError(f"Incomplete predictions or SHAP scores in {fold}")

            shaps_a1.append(seq_shap[alleles == 0])
            shaps_a2.append(seq_shap[alleles == 1])
            valid_count += 1

    if valid_count != 5:
        raise ValueError("All five prediction and counts SHAP files are required")

    print(f"Ensembling {valid_count} folds...")
    a1_pred_mean = np.mean(preds_a1, axis=0)
    a2_pred_mean = np.mean(preds_a2, axis=0)
    a1_shap_mean = np.mean(shaps_a1, axis=0)
    a2_shap_mean = np.mean(shaps_a2, axis=0)

    os.makedirs(args.output_dir, exist_ok=True)
    
    tasks = []
    for idx in range(len(shap_inputs)):
        tasks.append((
            shap_inputs.iloc[idx], 
            a1_pred_mean[idx], a2_pred_mean[idx], 
            a1_shap_mean[idx], a2_shap_mean[idx], 
            args.output_dir, args.cluster
        ))
    
    print(f"Generating {len(tasks)} plots using up to {args.cpus} CPUs...")
    with Pool(min(args.cpus, len(tasks))) as p:
        p.map(plot_single_variant, tasks)
        
    print("Done.")

if __name__ == "__main__":
    main()
