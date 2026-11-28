"""Tests for verify/predictions.py helpers (M06). Standard-library unittest."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import metrics as M  # noqa: E402
from verify import predictions as P  # noqa: E402


class TestPredictionHelpers(unittest.TestCase):
    def test_per_class_rate_hand_case(self):
        # class 0: hits 1,0 -> 0.5; class 2: hit 1 -> 1.0; others absent -> NaN
        rate = P.per_class_rate(np.array([True, False, True]), np.array([0, 0, 2]))
        self.assertEqual(rate[0], 0.5)
        self.assertEqual(rate[2], 1.0)
        self.assertTrue(math.isnan(rate[1]) and math.isnan(rate[60]))
        self.assertEqual(P.class_mean(np.array([True, False, True]), np.array([0, 0, 2])), 0.75)

    def test_class_mean_equals_metrics_module_bitwise(self):
        rng = np.random.default_rng(5)
        probs = (rng.integers(0, 4, size=(300, 61)) / 4).astype(np.float16)
        y = rng.integers(0, 61, size=300)
        hit = M.top_k_hits(probs, y, 5)
        self.assertEqual(P.class_mean(hit, y), M.class_mean_recall(probs, y, 5))

    def test_run_id_format(self):
        self.assertEqual(P.run_id("lstm", 2, 0.5, 1), "main_lstm_w2.0_h0.5_ordered_s1")
        self.assertEqual(P.run_id("single", None, 1, 0), "main_single_last_h1.0_ordered_s0")
        self.assertEqual(P.run_id("lstm", 4.0, 2.0, 2, "shuffled"), "main_lstm_w4.0_h2.0_shuffled_s2")

    def test_loaded_arrays_are_read_only(self):
        probs, labels = P.load(P.run_id("lstm", 2.0, 0.5, 0), "test")
        self.assertEqual((probs.shape, probs.dtype, labels.shape), ((2810, 61), np.float16, (2810,)))
        with self.assertRaises(ValueError):
            probs[0, 0] = 0
        with self.assertRaises(ValueError):
            P.hits(P.run_id("lstm", 2.0, 0.5, 0), "test")[0] = True


if __name__ == "__main__":
    unittest.main()
