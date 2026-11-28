"""Tests for verify/order_class_analysis.py helper (M11). Standard-library unittest."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import order_class_analysis as O  # noqa: E402


class TestRepresentativeRule(unittest.TestCase):
    def test_ordered_higher(self):
        cats = ["all_positive"] * 3 + ["opposite_signs"] * 13
        r = O.summarise_class(cats, [0.1] * 16, support=25)
        self.assertEqual(r["representative_rule"], "reproducibly ordered-higher")
        self.assertEqual((r["conditions_reproducible_ordered_higher"], r["conditions_opposite_signs"]), (3, 13))

    def test_requires_support_threshold(self):
        cats = ["all_positive"] * 5 + ["all_zero"] * 11
        self.assertEqual(O.summarise_class(cats, [0.1] * 16, support=9)["representative_rule"], "")

    def test_requires_no_opposite_reproducible_effect(self):
        cats = ["all_negative"] * 4 + ["all_positive"] + ["all_zero"] * 11
        self.assertEqual(O.summarise_class(cats, [-0.1] * 16, support=50)["representative_rule"], "")

    def test_shuffled_higher_and_too_few_conditions(self):
        cats = ["all_negative"] * 3 + ["zero_and_one_sign"] * 13
        self.assertEqual(O.summarise_class(cats, [-0.1] * 16, support=100)["representative_rule"],
                         "reproducibly shuffled-higher")
        self.assertEqual(O.summarise_class(["all_negative"] * 2 + ["all_zero"] * 14, [0.0] * 16, 100)["representative_rule"], "")


if __name__ == "__main__":
    unittest.main()
