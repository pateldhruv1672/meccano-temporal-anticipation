"""Tests for verify/experiment_b.py helpers (M09). Standard-library unittest."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import experiment_b as B  # noqa: E402
from verify import metrics as M  # noqa: E402


class TestStatistics(unittest.TestCase):
    def test_sample_and_pooled_sd(self):
        # [1, 2, 3]: SD 1; [2, 4, 6]: SD 2; pooled sqrt((1 + 4) / 2)
        self.assertEqual(B.sample_sd([1, 2, 3]), 1.0)
        self.assertAlmostEqual(B.pooled_sd([1, 2, 3], [2, 4, 6]), math.sqrt(2.5))

    def test_ci_direction(self):
        self.assertEqual(B.ci_direction(0.01, 0.03), "above_zero")
        self.assertEqual(B.ci_direction(-0.03, -0.01), "below_zero")
        self.assertEqual(B.ci_direction(-0.01, 0.01), "contains_zero")
        self.assertEqual(B.ci_direction(0.0, 0.02), "contains_zero")     # zero is not excluded

    def test_class_mean_from_hits_matches_metrics(self):
        rng = np.random.default_rng(4)
        y = rng.integers(0, 61, 400)
        p = rng.dirichlet(np.ones(61), size=400).astype(np.float16)
        hit = M.top_k_hits(p, y, 5).astype(float)
        self.assertEqual(B.class_mean_from_hits(hit, y, 61), M.class_mean_recall(p, y, 5))


class TestBootstrap(unittest.TestCase):
    def test_identity_draw_reproduces_seed_mean(self):
        # A draw that selects every row once must return the plain seed-mean class mean.
        y = np.array([0, 0, 1, 2])
        hits = [np.array([1, 0, 1, 0.]), np.array([1, 1, 0, 0.])]
        draws = np.array([[0, 1, 2, 3]])
        # seed 0: (0.5 + 1 + 0) / 3 = 0.5 ; seed 1: (1 + 0 + 0) / 3 = 1/3 -> mean 5/12
        self.assertAlmostEqual(B.bootstrap_seed_means(hits, y, draws, 3)[0], 5 / 12)

    def test_resample_drops_absent_classes(self):
        # Draw [0, 0, 2, 2]: classes 0 and 1 present; class 2 absent from the replicate.
        y = np.array([0, 2, 1])
        hits = [np.array([1, 1, 0.])]
        self.assertAlmostEqual(B.bootstrap_seed_means(hits, y, np.array([[0, 0, 2, 2]]), 3)[0], 0.5)


class TestLabelTies(unittest.TestCase):
    def test_counts(self):
        p = np.array([[.3, .3, .1, .1, .1, .1, 0], [.4, .2, .1, .1, .1, .05, .05]], dtype=np.float16)
        t = B.label_ties(p, np.array([1, 5]))
        self.assertEqual(t, {"top1": 1, "top5": 0})          # row 2: label 5 ranked 6th, no 5th/6th tie
        self.assertEqual(B.label_ties(p, np.array([2, 0]))["top5"], 1)   # row 1: 5th/6th tie at .1 with label 2


if __name__ == "__main__":
    unittest.main()
