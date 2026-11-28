"""Tests for verify/window_dip.py helpers (M07). Standard-library unittest."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import window_dip as D  # noqa: E402


class TestSignCategories(unittest.TestCase):
    def test_categories(self):
        self.assertEqual(D.sign_category([-0.1, -0.2, -0.05]), "all_negative")
        self.assertEqual(D.sign_category([0.1, 0.3, 0.2]), "all_positive")
        self.assertEqual(D.sign_category([0, 0, 0]), "all_zero")
        self.assertEqual(D.sign_category([0, -0.1, -0.2]), "zero_and_one_sign")
        self.assertEqual(D.sign_category([0.1, 0, 0]), "zero_and_one_sign")
        self.assertEqual(D.sign_category([0.1, -0.1, 0]), "opposite_signs")
        self.assertEqual(D.sign_category([0.1, -0.1, 0.2]), "opposite_signs")

    def test_strict_agreement_excludes_zeros(self):
        # columns: all neg (yes), all pos (yes), contains zero (no), mixed (no)
        m = np.array([[-1, 1, 0, 1], [-2, 1, -1, -1], [-1, 3, -1, 1]], dtype=float)
        self.assertEqual(D.strict_agreement_count(m), 2)


class TestPermutationReference(unittest.TestCase):
    def test_deterministic_and_row_preserving(self):
        rng = np.random.default_rng(1)
        m = rng.normal(size=(3, 40))
        a = D.permutation_agreement(m, 200, seed=0)
        b = D.permutation_agreement(m, 200, seed=0)
        self.assertTrue(np.array_equal(a, b))
        self.assertTrue(((a >= 0) & (a <= 40)).all())

    def test_identical_rows_beat_permutation(self):
        # Perfectly consistent class effects: observed agreement 40 of 40 >> permutation mean.
        row = np.concatenate([np.full(20, -1.0), np.full(20, 1.0)])
        m = np.stack([row, row, row])
        self.assertEqual(D.strict_agreement_count(m), 40)
        self.assertLess(D.permutation_agreement(m, 500, seed=0).mean(), 15)


class TestCorrelationsAndBins(unittest.TestCase):
    def test_pairwise_correlations(self):
        m = np.array([[1, 2, 3, 4], [2, 4, 6, 8], [4, 3, 2, 1]], dtype=float)
        r = D.pairwise_correlations(m)
        self.assertAlmostEqual(r["pearson_s0_s1"], 1.0)
        self.assertAlmostEqual(r["pearson_s0_s2"], -1.0)
        self.assertAlmostEqual(r["spearman_s1_s2"], -1.0)
        self.assertEqual(len(r), 6)

    def test_support_bins(self):
        self.assertEqual([D.support_bin(n) for n in (2, 4, 5, 29, 30, 99, 100, 763)],
                         ["2-4", "2-4", "5-9", "10-29", "30-99", "30-99", ">=100", ">=100"])
        with self.assertRaises(ValueError):
            D.support_bin(1)


if __name__ == "__main__":
    unittest.main()
