"""Shared model, sequence and provenance handling for ChromBPNet fold scoring."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from chrombpnet import engines
from chrombpnet.training.utils.one_hot import dna_to_one_hot

FIELDS = ["chr", "pos", "allele1", "allele2", "variant_id"]
SEED = 1234


def positive(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return count


def model_args(parser):
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--genome", type=Path, required=True)
    parser.add_argument("--chrom-sizes", type=Path, required=True)
    parser.add_argument("--engine", choices=engines.ENGINE_NAMES, default=os.getenv("CHROMBPNET_ENGINE", "jax"))
    parser.add_argument("--device", choices=("cuda", "cpu"), default=os.getenv("CHROMBPNET_DEVICE", "cuda"))
    parser.add_argument("-j", "--cpus", type=positive, default=os.getenv("CHROMBPNET_CPUS", "8"))


def load_predictor(args):
    if args.device == "cpu":
        os.environ.update(CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:args.cpus])
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
        os.environ[name] = str(args.cpus)
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    engine = engines.configure(args.engine)
    engine.prepare(args)
    engine.require()
    device = engine.resolve_device(args.device)
    model = engine.load_predictor(str(args.model), device, summary=False)
    return engine, device, model


def strands(model, seqs):
    """Average forward and reverse-complement counts and orient both profiles forward."""
    x = np.ascontiguousarray(seqs, dtype=np.float32)
    profile, log_counts = model.predict_on_batch(x)
    reverse, log_rc = model.predict_on_batch(np.ascontiguousarray(x[:, ::-1, ::-1]))
    counts = (np.exp(log_counts) + np.exp(log_rc)) / 2
    profiles = (np.asarray(profile) + np.asarray(reverse)[:, ::-1]) / 2
    if not np.isfinite(counts).all() or np.any(counts <= 0) or not np.isfinite(profiles).all():
        raise ValueError("Invalid ChromBPNet predictions")
    return counts.reshape(-1), profiles


def read_sizes(path):
    return pd.read_csv(path, sep="\t", header=None, index_col=0)[1]


def read_variants(path, sizes, width):
    table = pd.read_csv(path, sep="\t", header=None, dtype={0: str, 2: str, 3: str, 4: str},
                        keep_default_na=False)
    if table.shape[1] != 5:
        raise ValueError("Expected five columns: chromosome, position, allele1, allele2, variant_id")
    table.columns = FIELDS
    if not table.chr.str.lower().str.contains("chr").any():
        table["chr"] = "chr" + table.chr
    for key in ("allele1", "allele2"):
        table[key] = table[key].replace("", "-")
    if not pd.api.types.is_integer_dtype(table.pos):
        raise ValueError("Variant positions must be 1-based integers")
    flank = width // 2
    valid = (table.pos > flank) & (table.pos + flank <= table.chr.map(sizes))
    if not valid.all():
        print(f"Excluding {(~valid).sum()} variants outside the model window")
    table = table.loc[valid].reset_index(drop=True)
    if table.empty or not table.variant_id.is_unique or (table.variant_id == "").any():
        raise ValueError("Expected valid variants with unique, nonempty IDs")
    return table


def shuffled(variants):
    # The reference scorer uses independent RandomState(1234) streams for sampling
    # with replacement and for the permutation of dinucleotide shuffle seeds.
    count = 10 * len(variants)
    table = variants.sample(count, random_state=SEED, replace=True, ignore_index=True)
    table["random_seed"] = np.random.RandomState(SEED).permutation(count)
    return table


def allele_batch(rows, genome, width):
    from chrombpnet.engines.jax.attribution.dinuc_shuffle import dinuc_shuffle

    left, right = [], []
    flank = width // 2
    for row in rows.itertuples(index=False):
        a = "" if row.allele1 == "-" else row.allele1
        b = "" if row.allele2 == "-" else row.allele2
        center = row.pos - 1
        extra = max(len(a) - len(b), 0)
        seq = str(genome[row.chr][center - flank:center + flank + extra])
        if len(a) != len(b) and seq[flank:flank + len(a)].upper() != a:
            raise ValueError(f"Reference allele mismatch for indel {row.variant_id}")
        if hasattr(row, "random_seed"):
            seq = dinuc_shuffle(seq, rng=np.random.RandomState(row.random_seed))
        prefix, suffix = seq[:flank], seq[flank + len(a):]
        left.append((prefix + a + suffix)[:width])
        right.append((prefix + b + suffix)[:width])
        if len(left[-1]) != width or len(right[-1]) != width:
            raise ValueError(f"Incomplete variant window for {row.variant_id}")
    return dna_to_one_hot(left), dna_to_one_hot(right)


def digest(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def signature(args, *inputs):
    files = [Path(__file__), args.model, args.chrom_sizes, Path(str(args.genome) + ".fai"), *inputs]
    result = {str(path.resolve()): digest(path) for path in files}
    # Reading the entire FASTA for every stage would dominate short runs.
    info = args.genome.stat()
    result[str(args.genome.resolve())] = f"{info.st_size}:{info.st_mtime_ns}"
    return result


def settings(args):
    packages = ["chrombpnet-refactor", "numpy", "scipy", "pandas", "pyfaidx"]
    packages += {"jax": ["jax", "keras"], "tensorflow": ["tensorflow", "keras"],
                 "tensorflow-old": ["tensorflow", "tf-keras"], "pytorch": ["torch"]}[args.engine]
    return {"engine": args.engine, "device": args.device,
            "versions": {name: importlib.metadata.version(name) for name in packages}}


def write_json(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(path)
