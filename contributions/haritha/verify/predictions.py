"""Shared read-only access to the team's saved Experiment A/B predictions (M06 onward).

All correctness values come from verify/metrics.py. Row i means the same sample in every
run only under the pipeline's shared sample-order assumption (docs/ARTIFACT_INTEGRITY_REPORT.md):
the NPZ files contain no sample identifiers.
"""

from __future__ import annotations

import csv
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify.metrics import top_k_hits  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
RESULTS = REPO_ROOT / "results"
CONTRIB = REPO_ROOT / "contributions" / "haritha"
OUT = CONTRIB / "results"
FIGURES = CONTRIB / "figures"

_CFG = yaml.safe_load((REPO_ROOT / "configs" / "experiments.yaml").read_text())
WINDOWS = tuple(float(w) for w in _CFG["data"]["windows_s"])
HORIZONS = tuple(float(h) for h in _CFG["data"]["horizons_s"])
SEEDS = tuple(int(s) for s in _CFG["train"]["seeds"])
N_CLASSES = int(_CFG["model"]["n_classes"])
FRAMES_PER_S = int(_CFG["data"]["sample_fps"])


def run_id(model: str, window: float | None, horizon: float, seed: int, order: str = "ordered") -> str:
    """Main-run identifier, e.g. main_lstm_w2.0_h0.5_ordered_s1."""
    token = "last" if window is None else f"w{float(window)}"
    return f"main_{model}_{token}_h{float(horizon)}_{order}_s{seed}"


@lru_cache(maxsize=None)
def load(rid: str, split: str) -> tuple[np.ndarray, np.ndarray]:
    """(float16 probabilities, int64 labels) for one split; arrays are read-only."""
    with np.load(RESULTS / "predictions" / f"{rid}.npz", allow_pickle=False) as z:
        probs, labels = z[f"{split}_probs"].copy(), z[f"{split}_labels"].astype(np.int64)
    probs.setflags(write=False)
    labels.setflags(write=False)
    return probs, labels


@lru_cache(maxsize=None)
def hits(rid: str, split: str, k: int = 5) -> np.ndarray:
    """(N,) bool Top-k correctness from verify/metrics.py; read-only."""
    out = top_k_hits(*load(rid, split), k, n_classes=N_CLASSES)
    out.setflags(write=False)
    return out


def labels(split: str) -> np.ndarray:
    """Labels shared by every run (checked against all Experiment A runs at first use)."""
    ref = load(run_id("lstm", WINDOWS[0], HORIZONS[0], SEEDS[0]), split)[1]
    for w in WINDOWS:
        for h in HORIZONS:
            for s in SEEDS:
                if not np.array_equal(load(run_id("lstm", w, h, s), split)[1], ref):
                    raise AssertionError(f"labels differ in {run_id('lstm', w, h, s)} ({split})")
    return ref


def per_class_rate(hit: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(C,) per-class hit rate; NaN for classes with no samples."""
    support = np.bincount(y, minlength=N_CLASSES)
    correct = np.bincount(y, weights=np.asarray(hit, dtype=np.float64), minlength=N_CLASSES)
    out = np.full(N_CLASSES, np.nan)
    out[support > 0] = correct[support > 0] / support[support > 0]
    return out


def class_mean(hit: np.ndarray, y: np.ndarray) -> float:
    """Class-mean hit rate over present classes (same reduction as verify/metrics.evaluate)."""
    rate = per_class_rate(hit, y)
    return float(rate[~np.isnan(rate)].mean())


def write_csv(path: Path, rows: list[dict]) -> None:
    """Deterministic CSV: floats with 17 significant digits, no index, LF line endings."""
    def fmt(v):
        if isinstance(v, (bool, np.bool_)):
            return str(bool(v))
        if isinstance(v, (int, np.integer)):
            return str(int(v))
        if isinstance(v, (float, np.floating)):
            return "" if np.isnan(v) else f"{float(v):.17g}"
        return "" if v is None else str(v)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k: fmt(v) for k, v in r.items()} for r in rows])


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def save_figure(fig, name: str) -> Path:
    """PNG with fixed metadata so repeated runs give identical bytes."""
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=150, bbox_inches="tight", metadata={"Software": None})
    return path
