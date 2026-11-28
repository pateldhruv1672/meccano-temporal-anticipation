"""Correctness tests for verify/metrics.py (M04). Standard-library unittest only.

Run from the repository root:
    .venv/bin/python -I -B -m unittest discover -s contributions/haritha/tests -v

Expected values are worked out by hand in the comments, except the randomized
reference test, which compares against a plain-Python sort-and-count implementation.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # contributions/haritha
from verify import metrics as M  # noqa: E402


def onehot(pred, n):
    p = np.zeros((len(pred), n), dtype=np.float32)
    p[np.arange(len(pred)), pred] = 1.0
    return p


# Strictly decreasing scores: rank order is 0, 1, 2, 3, 4, 5.
DESC6 = np.array([0.30, 0.25, 0.20, 0.15, 0.06, 0.04], dtype=np.float32)


class TestBasicOutcomes(unittest.TestCase):
    def test_perfect_predictions(self):
        e = M.evaluate(onehot([0, 1, 2, 2], 6), np.array([0, 1, 2, 2]))
        self.assertEqual((e.top1_acc, e.top5_acc, e.cm_top1_recall, e.cm_top5_recall), (1.0, 1.0, 1.0, 1.0))
        self.assertEqual((e.n_samples, e.n_classes_present), (4, 3))

    def test_all_top1_wrong(self):
        # Every row ranks 0,1,2,3,4,5; true classes 5, 5, 5 are ranked 6th -> no Top-1 or Top-5 hit.
        p = np.tile(DESC6, (3, 1))
        e = M.evaluate(p, np.array([5, 5, 5]))
        self.assertEqual((e.top1_acc, e.top5_acc, e.cm_top1_recall, e.cm_top5_recall), (0.0, 0.0, 0.0, 0.0))

    def test_top5_hit_with_top1_miss(self):
        # Class 4 is ranked 5th (hit), class 5 is ranked 6th (miss), class 1 is ranked 2nd (hit).
        p = np.tile(DESC6, (3, 1))
        y = np.array([4, 5, 1])
        self.assertEqual(M.top_k_hits(p, y, 5).tolist(), [True, False, True])
        self.assertEqual(M.top_k_hits(p, y, 1).tolist(), [False, False, False])
        self.assertAlmostEqual(M.top_k_accuracy(p, y, 5), 2 / 3)
        self.assertEqual(M.top_k_indices(p, 5).tolist(), [[0, 1, 2, 3, 4]] * 3)


class TestMicroVersusMacro(unittest.TestCase):
    def test_imbalance(self):
        # Class 0: 3 samples, all right. Class 1: 1 sample, wrong.
        # Top-1 accuracy = 3/4; class-mean Top-1 = (1 + 0) / 2 = 0.5.
        e = M.evaluate(onehot([0, 0, 0, 0], 6), np.array([0, 0, 0, 1]))
        self.assertEqual(e.top1_acc, 0.75)
        self.assertEqual(e.cm_top1_recall, 0.5)

    def test_small_support_weighs_equally(self):
        # 9 samples of class 0 (right) and 1 of class 1 (wrong): accuracy 0.9, class mean 0.5.
        e = M.evaluate(onehot([0] * 10, 6), np.array([0] * 9 + [1]))
        self.assertAlmostEqual(e.top1_acc, 0.9)
        self.assertEqual(e.cm_top1_recall, 0.5)
        self.assertEqual(e.support[:2].tolist(), [9, 1])

    def test_absent_and_zero_recall_classes(self):
        # Labels only use classes 1 and 3. Class 1 is predicted correctly, class 3 never.
        p = onehot([1, 1], 6)
        y = np.array([1, 3])
        r = M.per_class_recall(p, y, 1)
        self.assertEqual(r[1], 1.0)
        self.assertEqual(r[3], 0.0)                            # zero recall, present class
        self.assertTrue(all(math.isnan(r[c]) for c in (0, 2, 4, 5)))   # absent classes
        self.assertEqual(M.class_support(y, 6).tolist(), [0, 1, 0, 1, 0, 0])
        self.assertEqual(M.class_mean_recall(p, y, 1), 0.5)  # mean over 2 classes, not 6
        self.assertEqual(M.evaluate(p, y).n_classes_present, 2)

    def test_class_support(self):
        self.assertEqual(M.class_support(np.array([0, 0, 2]), 4).tolist(), [2, 0, 1, 0])
        self.assertEqual(M.class_support(np.array([3]), 4).dtype, np.int64)


class TestTies(unittest.TestCase):
    def test_top1_tie_goes_to_lower_id(self):
        # Classes 1 and 3 tie at 0.4: ranking 1, 3, then the rest.
        p = np.array([[0.05, 0.40, 0.05, 0.40, 0.05, 0.05]], dtype=np.float32)
        self.assertEqual(M.rank_classes(p)[0, :2].tolist(), [1, 3])
        self.assertEqual(M.top_k_hits(p, np.array([3]), 1).tolist(), [False])
        self.assertEqual(M.top_k_hits(p, np.array([1]), 1).tolist(), [True])
        self.assertEqual(M.confusion_matrix(p, np.array([3]))[3].tolist(), [0, 1, 0, 0, 0, 0])

    def test_top5_boundary_tie(self):
        # Ranked: 0 (.25), 1 (.20), 3 (.15), 4 (.12), then 2 and 6 tie at .10 -> 2 is 5th, 6 is 6th; 5 (.08) 7th.
        p = np.array([[0.25, 0.20, 0.10, 0.15, 0.12, 0.08, 0.10]], dtype=np.float32)
        self.assertEqual(M.rank_classes(p)[0].tolist(), [0, 1, 3, 4, 2, 6, 5])
        self.assertTrue(M.top_k_hits(p, np.array([2]), 5)[0])
        self.assertFalse(M.top_k_hits(p, np.array([6]), 5)[0])

    def test_all_equal_scores(self):
        # Uniform scores: ranking is 0..6; Top-5 = {0..4}; class 4 hits, class 5 misses.
        p = np.full((2, 7), 1 / 7, dtype=np.float32)
        self.assertEqual(M.rank_classes(p)[0].tolist(), list(range(7)))
        self.assertEqual(M.top_k_hits(p, np.array([4, 5]), 5).tolist(), [True, False])

    def test_float16_ties_are_preserved(self):
        # 0.10001 and 0.10003 differ in float32 but are the same float16 value.
        p32 = np.array([[0.5, 0.10001, 0.05, 0.10003, 0.0]], dtype=np.float32)
        p16 = p32.astype(np.float16)
        self.assertEqual(p16[0, 1], p16[0, 3])
        self.assertNotEqual(p32[0, 1], p32[0, 3])
        self.assertEqual(M.rank_classes(p32)[0, :3].tolist(), [0, 3, 1])   # float32: 3 is higher
        self.assertEqual(M.rank_classes(p16)[0, :3].tolist(), [0, 1, 3])   # float16 tie -> lower id
        e = M.evaluate(p16, np.array([3]))
        self.assertEqual(e.top1_acc, 0.0)
        self.assertEqual(e.confusion[3, 0], 1)

    def test_float16_matches_widened_float64(self):
        rng = np.random.default_rng(7)
        p16 = rng.dirichlet(np.ones(61), size=50).astype(np.float16)
        self.assertTrue(np.array_equal(M.rank_classes(p16), M.rank_classes(p16.astype(np.float64))))


class TestConfusion(unittest.TestCase):
    def test_orientation_and_counts(self):
        # True 0 -> predicted 0; true 1 -> predicted 2; true 2 -> predicted 2. Rows = true, columns = predicted.
        cm = M.confusion_matrix(onehot([0, 2, 2], 3), np.array([0, 1, 2]))
        self.assertEqual(cm.tolist(), [[1, 0, 0], [0, 0, 1], [0, 0, 1]])
        self.assertEqual(cm.sum(axis=1).tolist(), [1, 1, 1])     # row sums = support

    def test_61_classes(self):
        y = np.arange(61) % 61
        e = M.evaluate(onehot(y, 61), y)
        self.assertEqual(e.confusion.shape, (61, 61))
        self.assertTrue(np.array_equal(e.confusion, np.eye(61, dtype=np.int64)))


class TestValidation(unittest.TestCase):
    P = onehot([0, 1, 2], 6)

    def test_invalid_labels(self):
        for bad in (np.array([0, 1, 6]), np.array([0, -1, 2])):
            with self.assertRaises(ValueError):
                M.evaluate(self.P, bad)
        for bad in (np.array([0.0, 1.0, 2.0]), np.array([True, False, True])):
            with self.assertRaises(TypeError):
                M.evaluate(self.P, bad)
        with self.assertRaises(ValueError):
            M.evaluate(self.P, np.array([[0, 1, 2]]))

    def test_mismatched_shapes(self):
        with self.assertRaises(ValueError):
            M.evaluate(self.P, np.array([0, 1]))
        with self.assertRaises(ValueError):
            M.evaluate(np.ones(6, dtype=np.float32), np.array([0]))
        with self.assertRaises(ValueError):
            M.evaluate(self.P, np.array([0, 1, 2]), n_classes=61)

    def test_non_finite(self):
        for value in (np.nan, np.inf, -np.inf):
            p = self.P.copy()
            p[1, 3] = value
            with self.assertRaises(ValueError):
                M.evaluate(p, np.array([0, 1, 2]))
            with self.assertRaises(ValueError):
                M.rank_classes(p)

    def test_non_float_scores(self):
        with self.assertRaises(TypeError):
            M.rank_classes(np.array([[1, 0, 0]]))

    def test_invalid_k(self):
        y = np.array([0, 1, 2])
        for bad in (0, -1, 7):
            with self.assertRaises(ValueError):
                M.top_k_accuracy(self.P, y, bad)
        for bad in (1.5, True, "5"):
            with self.assertRaises(TypeError):
                M.top_k_accuracy(self.P, y, bad)
        with self.assertRaises(ValueError):            # evaluate needs Top-5, so >= 5 classes
            M.evaluate(onehot([0, 1], 4), np.array([0, 1]))

    def test_empty_inputs(self):
        with self.assertRaises(ValueError):
            M.evaluate(np.zeros((0, 6), dtype=np.float32), np.zeros(0, dtype=np.int64))
        with self.assertRaises(ValueError):
            M.rank_classes(np.zeros((3, 0), dtype=np.float32))


class TestDeterminismAndImmutability(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.p = (rng.integers(0, 4, size=(40, 61)) / 4).astype(np.float16)   # many exact ties
        self.y = rng.integers(0, 61, size=40).astype(np.int16)

    def test_repeated_execution(self):
        a, b = M.evaluate(self.p, self.y), M.evaluate(self.p, self.y)
        self.assertEqual(a.scalars(), b.scalars())
        self.assertTrue(np.array_equal(a.confusion, b.confusion))
        self.assertTrue(np.array_equal(a.per_class_top5_recall, b.per_class_top5_recall, equal_nan=True))

    def test_inputs_not_mutated(self):
        p0, y0 = self.p.copy(), self.y.copy()
        p, y = self.p.copy(), self.y.copy()
        p.setflags(write=False)
        y.setflags(write=False)                    # any in-place write would raise
        M.evaluate(p, y)
        M.rank_classes(p)
        M.confusion_matrix(p, y)
        M.class_support(y, 61)
        self.assertTrue(np.array_equal(p, p0) and p.dtype == np.float16)
        self.assertTrue(np.array_equal(y, y0) and y.dtype == np.int16)

    def test_outputs_read_only(self):
        e = M.evaluate(self.p, self.y)
        with self.assertRaises(ValueError):
            e.confusion[0, 0] = 99


class TestCombinedInterface(unittest.TestCase):
    def test_hand_calculated_evaluation(self):
        # Rows ranked 0,1,2,3,4,5 (DESC6). Labels: 0 (Top-1 hit), 4 (Top-5 only), 5 (miss), 4 (Top-5 only).
        # Top-1 acc 1/4; Top-5 acc 3/4.
        # Per-class Top-1: c0 1, c4 0, c5 0 -> mean 1/3. Per-class Top-5: c0 1, c4 1, c5 0 -> mean 2/3.
        p = np.tile(DESC6, (4, 1)).astype(np.float16)
        y = np.array([0, 4, 5, 4], dtype=np.int16)
        e = M.evaluate(p, y)
        self.assertEqual(e.top1_acc, 0.25)
        self.assertEqual(e.top5_acc, 0.75)
        self.assertAlmostEqual(e.cm_top1_recall, 1 / 3)
        self.assertAlmostEqual(e.cm_top5_recall, 2 / 3)
        self.assertEqual(e.support.tolist(), [1, 0, 0, 0, 2, 1])
        self.assertTrue(math.isnan(e.per_class_top5_recall[1]))
        self.assertEqual(e.confusion[:, 0].tolist(), [1, 0, 0, 0, 2, 1])   # every row predicts class 0
        self.assertEqual(set(e.scalars()), {"cm_top5_recall", "cm_top1_recall", "top1_acc", "top5_acc",
                                            "n_samples", "n_classes"})
        self.assertEqual(e.scalars()["n_classes"], 3)

    def test_evaluate_agrees_with_standalone_functions(self):
        rng = np.random.default_rng(3)
        p = rng.dirichlet(np.ones(61), size=80).astype(np.float16)
        y = rng.integers(0, 61, size=80)
        e = M.evaluate(p, y)
        self.assertEqual(e.top5_acc, M.top_k_accuracy(p, y, 5))
        self.assertEqual(e.cm_top5_recall, M.class_mean_recall(p, y, 5))
        self.assertEqual(e.cm_top1_recall, M.class_mean_recall(p, y, 1))
        self.assertTrue(np.array_equal(e.confusion, M.confusion_matrix(p, y)))
        self.assertTrue(np.array_equal(e.support, M.class_support(y, 61)))


class TestReferenceImplementation(unittest.TestCase):
    """Compare against plain-Python sorting and counting on tie-heavy random data."""

    @staticmethod
    def reference(p16, labels, k):
        rows = p16.astype(np.float64).tolist()     # float16 -> Python float is exact
        n_classes = len(rows[0])
        hit1, hitk = [], []
        for row, y in zip(rows, labels.tolist()):
            order = sorted(range(n_classes), key=lambda j: (-row[j], j))
            hit1.append(order[0] == y)
            hitk.append(y in order[:k])
        totals, c1, ck = {}, {}, {}
        for y, a, b in zip(labels.tolist(), hit1, hitk):
            totals[y] = totals.get(y, 0) + 1
            c1[y] = c1.get(y, 0) + a
            ck[y] = ck.get(y, 0) + b
        classes = sorted(totals)
        return {"top1_acc": sum(hit1) / len(hit1), "top5_acc": sum(hitk) / len(hitk),
                "cm_top1_recall": sum(c1[c] / totals[c] for c in classes) / len(classes),
                "cm_top5_recall": sum(ck[c] / totals[c] for c in classes) / len(classes),
                "n_classes": len(classes)}

    def test_random_arrays_with_ties(self):
        rng = np.random.default_rng(255)
        for trial, (n, c, levels) in enumerate([(30, 6, 3), (60, 12, 4), (120, 61, 5), (200, 61, 2)]):
            p = (rng.integers(0, levels, size=(n, c)) / levels).astype(np.float16)
            y = rng.integers(0, c, size=n)
            ref = self.reference(p, y, 5)
            got = M.evaluate(p, y).scalars()
            with self.subTest(trial=trial):
                for key in ("top1_acc", "top5_acc", "cm_top1_recall", "cm_top5_recall"):
                    self.assertAlmostEqual(got[key], ref[key], places=12, msg=key)
                self.assertEqual(got["n_classes"], ref["n_classes"])
                # the tie rule must actually be exercised
                s = -np.sort(-p.astype(np.float64), axis=1)
                self.assertGreater(int((s[:, 4] == s[:, 5]).sum()), 0)


if __name__ == "__main__":
    unittest.main()
