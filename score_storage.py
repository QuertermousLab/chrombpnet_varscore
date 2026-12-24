"""Resolve per-fold background formats and clean completed runner outputs."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


def same_background(plain, compressed):
    with plain.open("rb") as a, gzip.open(compressed, "rb") as b:
        for chunk in iter(lambda: a.read(1024 * 1024), b""):
            if chunk != b.read(len(chunk)):
                return False
        return not b.read(1)


def background_path(base, fold):
    """Resolve mixed archives without silently selecting a stale background."""
    plain = base / f"fold_{fold}.variant_scores.shuffled.tsv"
    compressed = plain.with_suffix(".tsv.gz")
    if not plain.exists():
        return compressed
    if not compressed.exists():
        return plain
    marker = base / f"fold_{fold}.scoring.complete"
    if marker.is_file():
        # score_variants publishes checksums in [observed, background, predictions] order.
        try:
            expected = json.loads(marker.read_text())["outputs"][1]
        except (ValueError, KeyError, IndexError, TypeError) as error:
            raise ValueError(f"Invalid scoring marker: {marker}") from error
        for path in (compressed, plain):
            with path.open("rb") as handle:
                if hashlib.file_digest(handle, "sha256").hexdigest() == expected:
                    return path
        raise ValueError(f"Neither background matches {marker}")
    if same_background(plain, compressed):
        return compressed
    raise ValueError(f"Conflicting backgrounds for fold {fold} in {base}")


def cleanup(base, skip_shap=False, legacy_output=False):
    """Only remove runner-owned scratch names and verified duplicate backgrounds."""
    required = [base / f"{base.name}_{suffix}" for suffix in
                ("ensemble_scores.tsv", "sig_hits.tsv", "provenance.json")]
    suffixes = ["variant_scores.tsv", "variant_predictions.h5", "scoring.complete",
                "peak_scores.tsv", "peak_scores.tsv.json"]
    if not skip_shap:
        suffixes.extend(["variant_shap.counts.h5", "shap.complete"])
    candidates = []
    for fold in range(5):
        prefix = f"fold_{fold}."
        required.append(base / (prefix + "AAQ.tsv"))
        for suffix in suffixes:
            required.append(base / (prefix + suffix))
            candidates.append(base / (prefix + suffix + ".tmp"))
        plain = base / (prefix + "variant_scores.shuffled.tsv")
        compressed = plain.with_suffix(".tsv.gz")
        required.append(plain if legacy_output else compressed)
        candidates.extend([base / (p.name + ".tmp") for p in (plain, compressed)])
        if not legacy_output and plain.is_file() and not plain.is_symlink() and compressed.is_file():
            if not compressed.is_symlink() and same_background(plain, compressed):
                candidates.append(plain)

    for path in required:
        if not path.is_file() or not path.stat().st_size:
            raise ValueError(f"Cleanup cancelled: missing or empty output {path}")
    removed = 0
    for path in candidates:
        if not path.is_symlink() and path.is_file():
            path.unlink()
            removed += 1
    print(f"Cleaned {removed} temporary files or duplicate backgrounds")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path)
    parser.add_argument("--skip-shap", action="store_true")
    parser.add_argument("--legacy-output", action="store_true")
    cleanup(**vars(parser.parse_args()))
