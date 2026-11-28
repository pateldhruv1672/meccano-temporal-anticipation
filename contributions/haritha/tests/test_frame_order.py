"""Tests for verify/frame_order.py helpers (M10). Standard-library unittest."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import frame_order as F  # noqa: E402


class TestTheory(unittest.TestCase):
    def test_probabilities(self):
        self.assertEqual([F.theoretical_latest_last(t) for t in (2, 4, 8, 16)], [0.5, 0.25, 0.125, 0.0625])
        self.assertEqual(F.theoretical_identity(2), 0.5)
        self.assertAlmostEqual(F.theoretical_identity(4), 1 / 24)
        self.assertAlmostEqual(F.theoretical_identity(16), 1 / math.factorial(16))


class TestPermutationRule(unittest.TestCase):
    def test_argsort_rule_and_shares(self):
        u = torch.tensor([[0.1, 0.2, 0.3], [0.9, 0.5, 0.1], [0.2, 0.1, 0.3]])
        perms = F.permutations_from_uniforms(u)
        self.assertEqual(perms.tolist(), [[0, 1, 2], [2, 1, 0], [1, 0, 2]])
        # latest frame (index 2) last in rows 1 and 3; identity only in row 1
        self.assertAlmostEqual(F.latest_last_share(perms), 2 / 3)
        self.assertAlmostEqual(F.identity_share(perms), 1 / 3)

    def test_eval_stream_is_fixed_per_seed(self):
        a, b = F.eval_perms(1030, 4, seed=0), F.eval_perms(1030, 4, seed=0)
        self.assertTrue(torch.equal(a, b))
        self.assertFalse(torch.equal(a, F.eval_perms(1030, 4, seed=1)))
        self.assertEqual(tuple(a.shape), (1030, 4))
        self.assertTrue((a.sort(dim=1).values == torch.arange(4)).all())   # each row is a permutation

    def test_shared_generator_changes_later_batch_order(self):
        o, _ = F.train_stream(300, 4, seed=0, shuffled=False)
        s, perms = F.train_stream(300, 4, seed=0, shuffled=True)
        self.assertTrue(torch.equal(o[0], s[0]))
        self.assertFalse(torch.equal(o[1], s[1]))
        self.assertEqual(len(perms), 300 * F.EPOCHS)


if __name__ == "__main__":
    unittest.main()
