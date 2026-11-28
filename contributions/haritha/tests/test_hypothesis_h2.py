"""Tests for verify/hypothesis_h2.py helpers (M12). Standard-library unittest."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import hypothesis_h2 as H  # noqa: E402


class TestGainsAndContrast(unittest.TestCase):
    def test_diminishing_curve(self):
        # 0.10, 0.14, 0.16, 0.17: gains .04, .02, .01 -> D = +.03, monotone, strictly diminishing
        m = {0.5: 0.10, 1.0: 0.14, 2.0: 0.16, 4.0: 0.17}
        g = H.step_gains(m)
        self.assertEqual([round(x, 10) for x in g], [0.04, 0.02, 0.01])
        self.assertAlmostEqual(H.contrast(g), 0.03)
        self.assertTrue(H.is_monotone(m))
        self.assertTrue(H.strictly_diminishing(g))

    def test_accelerating_curve_gives_negative_contrast(self):
        m = {0.5: 0.10, 1.0: 0.11, 2.0: 0.13, 4.0: 0.17}       # gains .01, .02, .04
        g = H.step_gains(m)
        self.assertAlmostEqual(H.contrast(g), -0.03)
        self.assertTrue(H.is_monotone(m))
        self.assertFalse(H.strictly_diminishing(g))

    def test_dip_is_non_monotone_but_contrast_can_be_zero(self):
        # monotonicity and diminishing returns are different properties
        m = {0.5: 0.10, 1.0: 0.12, 2.0: 0.11, 4.0: 0.13}       # gains .02, -.01, .02 -> D = 0
        g = H.step_gains(m)
        self.assertAlmostEqual(H.contrast(g), 0.0)
        self.assertFalse(H.is_monotone(m))
        self.assertFalse(H.strictly_diminishing(g))

    def test_equal_values_count_as_monotone(self):
        self.assertTrue(H.is_monotone({0.5: 0.1, 1.0: 0.1, 2.0: 0.1, 4.0: 0.1}))


class TestSignFlipReference(unittest.TestCase):
    def test_all_positive_three_seeds(self):
        # 8 patterns; only (+,+,+) reaches the observed mean -> 1/8, the smallest attainable value
        r = H.sign_flip_reference([0.01, 0.02, 0.03])
        self.assertEqual(r["patterns"], 8)
        self.assertEqual(r["patterns_mean_ge_observed"], 1)
        self.assertEqual(r["one_sided_proportion"], 0.125)
        self.assertEqual(r["smallest_attainable_one_sided"], 0.125)
        self.assertEqual(r["two_sided_proportion"], 0.25)       # (+,+,+) and (-,-,-)

    def test_mixed_signs(self):
        # Observed sum +.03 - .01 - .01 = +.01. Signs on the .03 term: with +.03 the four sums are
        # +.01, +.03, +.03, +.05 (all >= +.01); with -.03 they are -.05, -.03, -.03, -.01 (none).
        # So 4 of 8 patterns reach the observed mean.
        r = H.sign_flip_reference([0.03, -0.01, -0.01])
        self.assertEqual(r["patterns_mean_ge_observed"], 4)
        self.assertEqual(r["one_sided_proportion"], 0.5)


if __name__ == "__main__":
    unittest.main()
