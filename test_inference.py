"""Check the scoring conventions with small synthetic inputs, without a GPU."""

import gzip
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from pyfaidx import Fasta

from filter_snps import mean_filter_sig_snp
from inference import FIELDS, allele_batch, read_variants, shuffled, strands
from score_peaks import peak_batch, read_peaks
from score_variants import add_pvalues, cached, distances, publish


class InputTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        fasta = self.root / "test.fa"
        fasta.write_text(">chr1\nAACCGGTTAACCGGTT\n")
        self.genome = Fasta(str(fasta))
        self.addCleanup(self.genome.close)
        self.sizes = pd.Series({"chr1": 16})

    def test_coordinate_conventions_and_filtering(self):
        path = self.root / "variants.tsv"
        path.write_text("1\t4\tC\tT\tout\n1\t5\tG\tA\tv1\n1\t13\tG\tA\tout2\n")
        variants = read_variants(path, self.sizes, 8)
        self.assertEqual(variants.variant_id.tolist(), ["v1"])
        left, right = allele_batch(variants, self.genome, 8)
        np.testing.assert_array_equal(left.argmax(2), [[0, 0, 1, 1, 2, 2, 3, 3]])
        np.testing.assert_array_equal(right.argmax(2), [[0, 0, 1, 1, 0, 2, 3, 3]])
        bed = self.root / "peaks.bed"
        bed.write_text("chr1\t4\t9\tp\t0\t.\t0\t0\t0\t2\n"
                       "chr1\t4\t9\tp\t0\t.\t0\t0\t0\t1\n")
        peaks = read_peaks(bed, self.sizes, 8)
        np.testing.assert_array_equal(peak_batch(peaks, self.genome, 8), left)

    def test_indels_and_background(self):
        panel = pd.DataFrame([["chr1", 5, "GG", "G", "del"], ["chr1", 5, "G", "GG", "ins"]],
                             columns=FIELDS)
        left, right = allele_batch(panel, self.genome, 8)
        np.testing.assert_array_equal(left[0], left[1])
        np.testing.assert_array_equal(right.argmax(2), [[0, 0, 1, 1, 2, 3, 3, 0], [0, 0, 1, 1, 2, 2, 2, 3]])
        bg = shuffled(panel)
        self.assertEqual(len(bg), 20)
        np.testing.assert_array_equal(bg.random_seed, np.random.RandomState(1234).permutation(20))
        pd.testing.assert_frame_equal(bg, shuffled(panel))
        _, first = allele_batch(bg, self.genome, 8)
        _, second = allele_batch(shuffled(panel), self.genome, 8)
        np.testing.assert_array_equal(first, second)

    def test_cache_checks_inputs_and_output(self):
        target, marker = self.root / "scores", self.root / "complete"
        key = {"engine": "jax"}
        (self.root / "scores.tmp").write_text("value")
        publish(marker, key, [target])
        self.assertTrue(cached(marker, key, [target]))
        self.assertFalse(cached(marker, {"engine": "tensorflow"}, [target]))
        target.write_text("truncated")
        self.assertFalse(cached(marker, key, [target]))


class MetricTests(unittest.TestCase):
    def test_five_fold_effects_and_matched_background(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for fold in range(5):
                aux = root / f"fold_{fold}/auxiliary"
                aux.mkdir(parents=True)
                (aux / "filtered.peaks.bed").write_text("chr1\t0\t20\n")
                peaks = pd.DataFrame({"predicted_counts": [1, 2, 4, 6]})
                peaks.to_csv(root / f"fold_{fold}.peak_scores.tsv", sep="\t", index=False)
                row = dict(variant_id="v1", chr="chr1", pos=10, allele1="C", allele2="A",
                           allele1_pred_counts=2, allele2_pred_counts=4, jsd=(fold + 1) / 8,
                           logfc=(-1) ** fold * 0.5)
                pd.DataFrame([row]).to_csv(root / f"fold_{fold}.variant_scores.tsv", sep="\t", index=False)
                background = pd.DataFrame([dict(row, random_seed=i, logfc=effect)
                                           for i, effect in enumerate((0, 0.5, 1))])
                path = root / f"fold_{fold}.variant_scores.shuffled.tsv"
                background.to_csv(path, sep="\t", index=False)

            def aggregate():
                return mean_filter_sig_snp(root, "panel", root, root).iloc[0]

            original = aggregate()
            for i in (0, 2):
                plain = root / f"fold_{i}.variant_scores.shuffled.tsv"
                plain.with_suffix(".tsv.gz").write_bytes(gzip.compress(plain.read_bytes()))
                plain.unlink()
            result = aggregate()
            pd.testing.assert_series_equal(original, result, check_exact=True)
            self.assertAlmostEqual(result.logfc, 0.1)
            self.assertFalse(result.significant)
            self.assertEqual(result.active_allele_quantile, 0.5)
            self.assertEqual(result.IPS, 0.5 * 0.375 * 0.5)
            # One tie and one larger background score, with a +1 correction.
            self.assertEqual(result["IPS.pval"], 0.75)
            self.assertEqual(result["abs_logfc_x_jsd.pval"], 0.75)
            background.iloc[::-1].to_csv(path, sep="\t", index=False)
            with self.assertRaisesRegex(ValueError, "variant and seed"):
                aggregate()
            path.unlink()
            with self.assertRaisesRegex(ValueError, "all five matched"):
                aggregate()

    def test_counts_are_averaged_after_exponentiation(self):
        class Model:
            def predict_on_batch(self, x):
                return x[:, :, 0], np.log(1 + 2 * x[:, 0, :1])
        x = np.zeros((1, 4, 4))
        x[0, 0, 0] = x[0, 2, 3] = 1
        counts, profiles = strands(Model(), x)
        np.testing.assert_allclose(counts, [2])
        np.testing.assert_allclose(profiles, [[0.5, 0, 0.5, 0]])

    def test_indel_alignment_and_pvalue_ties(self):
        rows = pd.DataFrame({"allele1": ["AA"], "allele2": ["A"]})
        a, b = np.zeros((1, 8)), np.zeros((1, 8))
        a[0, 5] = 2
        adjusted, original = distances(rows, a, b)
        self.assertLess(adjusted[0], 1e-6)
        self.assertGreater(original[0], 0)
        cols = ["logfc", "abs_logfc", "jsd", "logfc_x_jsd", "abs_logfc_x_jsd"]
        observed = pd.DataFrame({c: [3] for c in cols})
        add_pvalues(observed, pd.DataFrame({c: [1, 2, 3] for c in cols}))
        self.assertEqual(observed.loc[0, "logfc.pval"], 1)
        self.assertEqual(observed.loc[0, "jsd.pval"], 0.5)


if __name__ == "__main__":
    unittest.main()
