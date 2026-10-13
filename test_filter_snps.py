"""Boundary and alignment checks for the primary significance rule."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from filter_snps import aaq, in_peaks, significant, mean_filter_sig_snp

class RuleTests(unittest.TestCase):
    def test_aaq_strict_ties_and_floor(self):
        np.testing.assert_allclose(aaq([1, 2, 3, 4, 5], [1, 2, 2, 4]), [.25, .25, .75, .75, 1])
        with self.assertRaises(ValueError):
            aaq([np.nan], [1, 2])

    def test_threshold_and_direction(self):
        df = pd.DataFrame({'logfc': [.25, -.25, -.25, .249999, .25, .25],
            'active_allele_quantile': [.05, .05, .05, .9, .049999, .05],
            'in_peak': [False, True, False, True, True, True]})
        self.assertEqual(significant(df).tolist(), [True, True, False, False, False, True])

    def test_half_open_peak_span(self):
        df = pd.DataFrame({'chr': ['chr1'] * 5, 'pos': [100, 101, 200, 201, 99], 'allele1': ['A', 'A', 'A', 'A', 'AAA']})
        peaks = pd.DataFrame({'chr': ['chr1'], 'start': [100], 'end': [200]})
        self.assertEqual(in_peaks(df, peaks).tolist(), [False, True, True, False, True])

    def test_fold_cancellation_alignment_and_missing_fold(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, models, out = root / 'scores', root / 'models', root / 'out'
            base.mkdir()
            for fold, effect in enumerate([1, 1, -1, -1, 0]):
                peaks = models / f'fold_{fold}/auxiliary'
                peaks.mkdir(parents=True)
                (peaks / 'filtered.peaks.bed').write_text('chr1\t100\t200\n')
                pd.DataFrame({'predicted_counts': [1, 2, 3, 4]}).to_csv(base / f'fold_{fold}.peak_scores.tsv', sep='\t', index=False)
                df = pd.DataFrame({'variant_id': ['v1', 'v2'], 'chr': ['chr1'] * 2, 'pos': [120, 130],
                    'allele1': ['A'] * 2, 'allele2': ['T'] * 2, 'allele1_pred_counts': [2, 2], 'allele2_pred_counts': [4, 4],
                    'logfc': [effect, .3], 'jsd': [.1, .1], 'logfc_x_jsd': [effect * .1, .03]})
                if fold % 2:
                    df = df.iloc[::-1]
                df.to_csv(base / f'fold_{fold}.variant_scores.tsv', sep='\t', index=False)
            result = mean_filter_sig_snp(base, 'fixture', out, models).set_index('variant_id')
            self.assertEqual(result.loc['v1', 'logfc'], 0)
            self.assertFalse(result.loc['v1', 'significant'])
            self.assertTrue(result.loc['v2', 'significant'])
            (base / 'fold_4.variant_scores.tsv').unlink()
            with self.assertRaises(FileNotFoundError):
                mean_filter_sig_snp(base, 'fixture', out, models)

if __name__ == '__main__':
    unittest.main()
