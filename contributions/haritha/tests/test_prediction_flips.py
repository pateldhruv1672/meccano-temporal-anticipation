"""Tests for verify/prediction_flips.py helpers (M08). Standard-library unittest."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import metrics as M  # noqa: E402
from verify import prediction_flips as F  # noqa: E402


class TestFlipCounts(unittest.TestCase):
    def test_hand_case(self):
        a = np.array([1, 1, 0, 0, 1], dtype=bool)
        b = np.array([1, 0, 1, 0, 0], dtype=bool)
        self.assertEqual(F.flip_counts(a, b), {"both_correct": 1, "both_incorrect": 1,
                                               "correct_to_incorrect": 2, "incorrect_to_correct": 1})

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            F.flip_counts(np.ones(3, bool), np.ones(4, bool))

    def test_describe_identities(self):
        # labels: class 0 x3, class 1 x1. A hits rows 0,1 ; B hits rows 1,2,3.
        y = np.array([0, 0, 0, 1])
        a = np.array([1, 1, 0, 0], dtype=bool)
        b = np.array([0, 1, 1, 1], dtype=bool)
        d = F.describe(a, b, y, n_classes=3, common_mask=np.array([1, 1, 1, 0], dtype=bool))
        self.assertEqual(d["flips"], 3)                               # rows 0, 2, 3
        self.assertEqual(d["net_top5_accuracy_change"], 0.25)         # (2 gains - 1 loss) / 4
        # class 0: (1 gain - 1 loss)/3 = 0; class 1: 1/1 = 1 -> mean 0.5
        self.assertEqual(d["class_mean_top5_change_from_flips"], 0.5)
        self.assertAlmostEqual(d["share_of_flips_in_common_classes"], 2 / 3)
        self.assertEqual((d["net_flips_in_common_classes"], d["net_flips_in_other_classes"]), (0, 1))


class TestClassWeightedReconciliation(unittest.TestCase):
    def test_matches_difference_of_class_means(self):
        rng = np.random.default_rng(9)
        y = rng.integers(0, 61, size=500)
        pa = (rng.integers(0, 5, size=(500, 61)) / 5).astype(np.float16)
        pb = (rng.integers(0, 5, size=(500, 61)) / 5).astype(np.float16)
        ha, hb = M.top_k_hits(pa, y, 5), M.top_k_hits(pb, y, 5)
        expected = M.class_mean_recall(pb, y, 5) - M.class_mean_recall(pa, y, 5)
        self.assertAlmostEqual(F.class_weighted_change(ha, hb, y, 61), expected, places=12)
        self.assertAlmostEqual(F.describe(ha, hb, y, 61, np.zeros(500, bool))["net_top5_accuracy_change"],
                               hb.mean() - ha.mean(), places=12)


if __name__ == "__main__":
    unittest.main()
