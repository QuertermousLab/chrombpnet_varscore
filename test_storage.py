"""Regression checks for storage, legacy readers and post-run cleanup."""

import gzip
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd

from plot_snps import read_projected_shap
from score_storage import background_path, cleanup
from score_variants import write_shap


class StorageTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.base = Path(work.name)
        self.plain = self.base / "fold_0.variant_scores.shuffled.tsv"
        self.compressed = self.plain.with_suffix(".tsv.gz")

    def test_compact_and_legacy_shap(self):
        rows = pd.DataFrame({"variant_id": ["a", "b"]})
        x = np.eye(4, dtype="i1")[np.arange(16).reshape(2, 8) % 4]
        x[0, 1] = 0
        scores = np.linspace(-1, 1, 128, dtype="f4").reshape(4, 8, 4)
        engine = SimpleNamespace(load_attribution_model=lambda *_: None, input_length=lambda _: 8,
                                 attribute=lambda *a, **kw: iter([(None, scores)]))
        for legacy in (True, False):
            path = self.base / f"{legacy}.h5"
            args = SimpleNamespace(model="test", legacy_output=legacy)
            with patch("score_variants.allele_batch", return_value=(x, x[::-1])):
                write_shap(path, args, engine, "cpu", rows, None)
            with h5py.File(path) as handle:
                self.assertEqual("projected_shap/seq" in handle, legacy)
                if legacy:
                    expected = handle["projected_shap/seq"][:]
                self.assertEqual(read_projected_shap(handle).tobytes(), expected.tobytes())
                self.assertEqual(read_projected_shap(handle, 2).tobytes(), expected[:, :, 2:6].tobytes())

    def test_conflicting_backgrounds_use_the_verified_cache(self):
        self.plain.write_bytes(b"original")
        self.compressed.write_bytes(gzip.compress(b"other"))
        with self.assertRaisesRegex(ValueError, "Conflicting backgrounds"):
            background_path(self.base, 0)
        marker = self.base / "fold_0.scoring.complete"
        for path in (self.plain, self.compressed):
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            marker.write_text(json.dumps({"outputs": ["scores", digest, "predictions"]}))
            self.assertEqual(background_path(self.base, 0), path)

    def test_cleanup_waits_for_all_outputs_and_keeps_unrelated_files(self):
        for suffix in ("ensemble_scores.tsv", "sig_hits.tsv", "provenance.json"):
            (self.base / f"{self.base.name}_{suffix}").write_text("data")
        for i in range(5):
            for suffix in ("variant_scores.tsv", "variant_predictions.h5", "scoring.complete",
                           "peak_scores.tsv", "peak_scores.tsv.json", "shap.complete",
                           "variant_shap.counts.h5", "AAQ.tsv"):
                (self.base / f"fold_{i}.{suffix}").write_text("data")
            (self.base / f"fold_{i}.variant_scores.shuffled.tsv.gz").write_bytes(gzip.compress(b"matched"))
        self.plain.write_bytes(b"matched")
        different = self.base / "fold_1.variant_scores.shuffled.tsv"
        different.write_bytes(b"unrelated")
        scratch = self.base / "fold_0.peak_scores.tsv.tmp"
        scratch.write_text("partial")
        external = self.base / "other.tmp"
        external.write_text("keep")
        link = self.base / "fold_1.variant_predictions.h5.tmp"
        link.symlink_to(external)
        last = self.base / "fold_4.variant_shap.counts.h5"
        last.unlink()
        with self.assertRaisesRegex(ValueError, "Cleanup cancelled"):
            cleanup(self.base)
        self.assertTrue(scratch.exists() and self.plain.exists())
        last.write_text("data")
        cleanup(self.base)
        cleanup(self.base)
        self.assertFalse(scratch.exists() or self.plain.exists())
        self.assertTrue(link.is_symlink() and external.exists() and different.exists())
        self.assertTrue(last.exists() and self.compressed.exists())


if __name__ == "__main__":
    unittest.main()
