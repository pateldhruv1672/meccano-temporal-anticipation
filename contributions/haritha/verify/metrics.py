"""Independent classification metrics for saved anticipation predictions (M03).

Written separately from the team's evaluation code (notebook 02, cell 15). Only the
documented semantics are shared:

* Ranking: higher score first; exactly equal scores are ordered by ascending class
  id. Implemented with ``numpy.lexsort`` on (class id, negated score), with no
  perturbation of the scores. float16 inputs are widened to float64, which is exact,
  so ties in the saved float16 values stay ties.
* Per-class recall is defined only for classes present in the labels. Absent classes
  get support 0 and recall NaN, never 0.0.
* Class-mean (macro) recall is the unweighted mean over present classes. Top-k
  accuracy (micro) is the share of all samples whose true class is in the Top-k.
* Confusion matrix: rows are true classes, columns are Top-1 predicted classes.

Inputs are validated and never modified; invalid inputs raise ``ValueError`` or
``TypeError`` rather than being corrected.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = [
    "rank_classes", "top_k_indices", "top_k_hits", "top_k_accuracy", "class_support",
    "per_class_recall", "class_mean_recall", "confusion_matrix", "Evaluation", "evaluate",
]


# ---------------------------------------------------------------- validation
def _check_scores(probs: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """Return a new float64 array of a valid (N, C) score array (exact widening; input untouched)."""
    arr = np.asarray(probs)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.floating):
        raise TypeError(f"probabilities must be a floating-point array, got dtype {arr.dtype}")
    if arr.ndim != 2:
        raise ValueError(f"probabilities must be 2-D (samples, classes), got shape {arr.shape}")
    if arr.shape[0] == 0:
        raise ValueError("probabilities contain no samples")
    if arr.shape[1] == 0:
        raise ValueError("probabilities contain no classes")
    if n_classes is not None and arr.shape[1] != n_classes:
        raise ValueError(f"probabilities have {arr.shape[1]} columns, expected n_classes={n_classes}")
    wide = arr.astype(np.float64)          # new array; exact for float16/float32
    if not np.isfinite(wide).all():
        raise ValueError("probabilities contain NaN or infinite values")
    return wide


def _check_labels(labels: np.ndarray, n_samples: int, n_classes: int) -> np.ndarray:
    """Return a valid 1-D int64 copy of the labels."""
    arr = np.asarray(labels)
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise TypeError(f"labels must be an integer array, got dtype {arr.dtype}")
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {arr.shape}")
    if arr.shape[0] != n_samples:
        raise ValueError(f"{arr.shape[0]} labels for {n_samples} prediction rows")
    if n_samples == 0:
        raise ValueError("labels contain no samples")
    if arr.min() < 0 or arr.max() >= n_classes:
        raise ValueError(f"labels must lie in 0..{n_classes - 1}, got range {arr.min()}..{arr.max()}")
    return arr.astype(np.int64)


def _check_k(k: int, n_classes: int) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    if not 1 <= k <= n_classes:
        raise ValueError(f"k must satisfy 1 <= k <= {n_classes}, got {k}")
    return int(k)


def _check_n_classes(n_classes: int) -> int:
    if isinstance(n_classes, (bool, np.bool_)) or not isinstance(n_classes, (int, np.integer)) or n_classes < 1:
        raise ValueError(f"n_classes must be a positive integer, got {n_classes!r}")
    return int(n_classes)


def _prepare(probs, labels, n_classes):
    if n_classes is not None:
        n_classes = _check_n_classes(n_classes)
    scores = _check_scores(probs, n_classes)
    n_classes = scores.shape[1]
    return scores, _check_labels(labels, scores.shape[0], n_classes), n_classes


# ---------------------------------------------------------------- ranking
def _rank(scores: np.ndarray) -> np.ndarray:
    class_ids = np.broadcast_to(np.arange(scores.shape[1]), scores.shape)
    # lexsort: the LAST key is primary. Ascending -score = descending score;
    # equal scores fall back to ascending class id.
    return np.lexsort((class_ids, -scores), axis=1)


def rank_classes(probs: np.ndarray) -> np.ndarray:
    """(N, C) int64 class ids per sample, most to least likely; ties go to the lower id."""
    return _rank(_check_scores(probs))


def top_k_indices(probs: np.ndarray, k: int) -> np.ndarray:
    """(N, k) class ids of the k highest-ranked classes per sample."""
    scores = _check_scores(probs)
    return _rank(scores)[:, :_check_k(k, scores.shape[1])]


def _hits(scores: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    return (_rank(scores)[:, :k] == labels[:, None]).any(axis=1)


def top_k_hits(probs: np.ndarray, labels: np.ndarray, k: int, n_classes: int | None = None) -> np.ndarray:
    """(N,) bool: True where the true class is among the Top-k ranked classes."""
    scores, y, c = _prepare(probs, labels, n_classes)
    return _hits(scores, y, _check_k(k, c))


# ---------------------------------------------------------------- metrics
def top_k_accuracy(probs: np.ndarray, labels: np.ndarray, k: int, n_classes: int | None = None) -> float:
    """Micro Top-k accuracy: share of all samples whose true class is in the Top-k."""
    return float(top_k_hits(probs, labels, k, n_classes).mean())


def class_support(labels: np.ndarray, n_classes: int) -> np.ndarray:
    """(C,) int64 number of samples per class; 0 marks a class absent from the labels."""
    n_classes = _check_n_classes(n_classes)
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1-D, got shape {arr.shape}")
    y = _check_labels(arr, arr.shape[0], n_classes)
    return np.bincount(y, minlength=n_classes).astype(np.int64)


def _per_class(hits: np.ndarray, labels: np.ndarray, n_classes: int) -> tuple[np.ndarray, np.ndarray]:
    support = np.bincount(labels, minlength=n_classes)
    correct = np.bincount(labels, weights=hits.astype(np.float64), minlength=n_classes)
    recall = np.full(n_classes, np.nan)
    present = support > 0
    recall[present] = correct[present] / support[present]
    return recall, support.astype(np.int64)


def per_class_recall(probs: np.ndarray, labels: np.ndarray, k: int, n_classes: int | None = None) -> np.ndarray:
    """(C,) Top-k recall per class; NaN for classes absent from the labels (support 0)."""
    scores, y, c = _prepare(probs, labels, n_classes)
    return _per_class(_hits(scores, y, _check_k(k, c)), y, c)[0]


def class_mean_recall(probs: np.ndarray, labels: np.ndarray, k: int, n_classes: int | None = None) -> float:
    """Macro Top-k recall: unweighted mean of per-class recall over present classes only."""
    recall = per_class_recall(probs, labels, k, n_classes)
    return float(recall[~np.isnan(recall)].mean())


def confusion_matrix(probs: np.ndarray, labels: np.ndarray, n_classes: int | None = None) -> np.ndarray:
    """(C, C) int64 counts; row = true class, column = Top-1 predicted class."""
    scores, y, c = _prepare(probs, labels, n_classes)
    cm = np.zeros((c, c), dtype=np.int64)
    np.add.at(cm, (y, _rank(scores)[:, 0]), 1)
    return cm


# ---------------------------------------------------------------- combined interface
@dataclass(frozen=True)
class Evaluation:
    """All metrics for one prediction split. Per-class arrays have length n_classes."""

    top1_acc: float
    top5_acc: float
    cm_top1_recall: float
    cm_top5_recall: float
    n_samples: int
    n_classes_present: int
    support: np.ndarray                 # samples per class (0 = absent)
    per_class_top1_recall: np.ndarray   # NaN where support == 0
    per_class_top5_recall: np.ndarray   # NaN where support == 0
    confusion: np.ndarray               # rows true, columns Top-1 prediction

    def scalars(self) -> dict[str, float | int]:
        """Scalar metrics, named like the team's run-record fields (n_classes = present classes)."""
        return {"cm_top5_recall": self.cm_top5_recall, "cm_top1_recall": self.cm_top1_recall,
                "top1_acc": self.top1_acc, "top5_acc": self.top5_acc,
                "n_samples": self.n_samples, "n_classes": self.n_classes_present}


def evaluate(probs: np.ndarray, labels: np.ndarray, n_classes: int | None = None) -> Evaluation:
    """Compute every Top-1 and Top-5 metric from a single ranking of the scores."""
    scores, y, c = _prepare(probs, labels, n_classes)
    k = _check_k(5, c)
    ranks = _rank(scores)
    hit1 = ranks[:, 0] == y
    hitk = (ranks[:, :k] == y[:, None]).any(axis=1)
    r1, support = _per_class(hit1, y, c)
    rk, _ = _per_class(hitk, y, c)
    present = support > 0
    cm = np.zeros((c, c), dtype=np.int64)
    np.add.at(cm, (y, ranks[:, 0]), 1)
    for arr in (support, r1, rk, cm):
        arr.setflags(write=False)
    return Evaluation(top1_acc=float(hit1.mean()), top5_acc=float(hitk.mean()),
                      cm_top1_recall=float(r1[present].mean()), cm_top5_recall=float(rk[present].mean()),
                      n_samples=int(len(y)), n_classes_present=int(present.sum()),
                      support=support, per_class_top1_recall=r1, per_class_top5_recall=rk, confusion=cm)
