#!/usr/bin/env python3
"""Independent reproduction of one frozen Experiment C comparison.

This script reads six committed prediction NPZs and recomputes class-mean
Top-5 recall. It does not use MECCANO data, features, run records, models,
training code, or a GPU.
"""

from __future__ import annotations

import csv
import math
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
PREDICTION_DIR = ROOT / "results" / "predictions"
EXPC_PATH = ROOT / "results" / "expC_h1.csv"
SEED_STATS_PATH = ROOT / "results" / "seed_statistics.csv"
SEEDS = (0, 1, 2)
TOPK = 5
STRICT_ATOL = 1e-12
COMPARISON_ID = "C_h0.25_w4_lstm_minus_single"


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unavailable"


def class_mean_top5_recall(probs: np.ndarray, labels: np.ndarray) -> float:
    """Frozen metric: stable descending rank, then equal-weight class recall."""
    probs = np.asarray(probs, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int64)
    if probs.ndim != 2 or labels.shape != (len(probs),):
        raise ValueError(f"invalid prediction shapes: probs={probs.shape}, labels={labels.shape}")
    if not np.isfinite(probs).all() or (probs < 0).any():
        raise ValueError("probabilities must be finite and non-negative")

    # Stable sorting preserves ascending class IDs for exact probability ties.
    order = np.argsort(-probs, axis=1, kind="stable")
    hit = (order[:, :TOPK] == labels[:, None]).any(axis=1)
    present_classes = np.unique(labels)
    return float(np.mean([hit[labels == class_id].mean() for class_id in present_classes]))


def prediction_path(condition: str, seed: int) -> Path:
    if condition == "single":
        name = f"main_single_last_h0.25_ordered_s{seed}.npz"
    elif condition == "lstm":
        name = f"main_lstm_w4.0_h0.25_ordered_s{seed}.npz"
    else:
        raise ValueError(f"unknown condition: {condition}")
    return PREDICTION_DIR / name


def recompute_condition(condition: str) -> tuple[np.ndarray, np.ndarray]:
    scores = []
    reference_labels = None
    for seed in SEEDS:
        path = prediction_path(condition, seed)
        if not path.is_file():
            raise FileNotFoundError(f"missing committed prediction artifact: {path.relative_to(ROOT)}")
        with np.load(path, allow_pickle=False) as saved:
            if "test_probs" not in saved or "test_labels" not in saved:
                raise ValueError(f"missing test arrays in {path.relative_to(ROOT)}")
            probs = saved["test_probs"]
            labels = saved["test_labels"].astype(np.int64)
        if probs.dtype != np.float16:
            raise ValueError(f"expected float16 probabilities in {path.relative_to(ROOT)}")
        if probs.shape != (2810, 61):
            raise ValueError(f"unexpected probability shape in {path.relative_to(ROOT)}: {probs.shape}")
        if reference_labels is None:
            reference_labels = labels
        elif not np.array_equal(labels, reference_labels):
            raise ValueError(f"test labels are not aligned in {path.relative_to(ROOT)}")
        scores.append(class_mean_top5_recall(probs, labels))
    assert reference_labels is not None
    return np.asarray(scores, dtype=np.float64), reference_labels


def sample_sd(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1))


def load_expected_rows() -> tuple[dict[str, str], dict[str, str]]:
    with EXPC_PATH.open(newline="", encoding="utf-8") as handle:
        expc_matches = [
            row
            for row in csv.DictReader(handle)
            if float(row["horizon_s"]) == 0.25 and float(row["window_s"]) == 4.0
        ]
    with SEED_STATS_PATH.open(newline="", encoding="utf-8") as handle:
        seed_matches = [
            row for row in csv.DictReader(handle) if row["comparison_id"] == COMPARISON_ID
        ]
    if len(expc_matches) != 1 or len(seed_matches) != 1:
        raise ValueError("canonical comparison row is missing or duplicated")
    return expc_matches[0], seed_matches[0]


def assert_close(name: str, actual: float, expected: float, atol: float = STRICT_ATOL) -> None:
    if not math.isclose(actual, expected, rel_tol=0.0, abs_tol=atol):
        raise AssertionError(
            f"{name} mismatch: recomputed={actual:.15f}, expected={expected:.15f}, "
            f"tolerance={atol:g}"
        )


def reproduce() -> dict[str, object]:
    # This hand-made tie check makes the lower-class-ID ranking rule explicit.
    tie_probs = np.zeros((1, 61), dtype=np.float32)
    tie_probs[0, :6] = 1 / 6
    tie_order = np.argsort(-tie_probs, axis=1, kind="stable")
    if tie_order[0, :6].tolist() != [0, 1, 2, 3, 4, 5]:
        raise AssertionError("stable lower-class-ID tie rule failed")

    # Compute first; canonical CSVs are loaded only afterward for comparison.
    lstm_scores, lstm_labels = recompute_condition("lstm")
    single_scores, single_labels = recompute_condition("single")
    if not np.array_equal(lstm_labels, single_labels):
        raise AssertionError("LSTM and single-frame conditions use different test labels")

    lstm_mean, single_mean = float(lstm_scores.mean()), float(single_scores.mean())
    lstm_sd, single_sd = sample_sd(lstm_scores), sample_sd(single_scores)
    gain = lstm_mean - single_mean
    pooled_sd = math.sqrt((lstm_sd**2 + single_sd**2) / 2)
    exceeds = gain > pooled_sd

    expc, seed_stats = load_expected_rows()
    for index, seed in enumerate(SEEDS):
        assert_close(f"LSTM seed {seed}", lstm_scores[index], float(seed_stats[f"a_seed_{seed}"]))
        assert_close(
            f"single-frame seed {seed}",
            single_scores[index],
            float(seed_stats[f"b_seed_{seed}"]),
        )
    for name, actual, expected in (
        ("LSTM mean", lstm_mean, float(expc["lstm_mean"])),
        ("LSTM sample SD", lstm_sd, float(expc["lstm_sd"])),
        ("single-frame mean", single_mean, float(expc["single_mean"])),
        ("single-frame sample SD", single_sd, float(expc["single_sd"])),
        ("LSTM minus single gain", gain, float(expc["gain"])),
        ("pooled seed SD", pooled_sd, float(expc["pooled_seed_sd"])),
    ):
        assert_close(name, actual, expected)
    expected_exceeds = expc["gain_exceeds_sd"].strip().lower() == "true"
    if exceeds != expected_exceeds:
        raise AssertionError(
            f"gain-exceeds-pooled-SD mismatch: recomputed={exceeds}, expected={expected_exceeds}"
        )

    return {
        "lstm_scores": lstm_scores,
        "single_scores": single_scores,
        "lstm_mean": lstm_mean,
        "lstm_sd": lstm_sd,
        "single_mean": single_mean,
        "single_sd": single_sd,
        "gain": gain,
        "pooled_sd": pooled_sd,
        "exceeds": exceeds,
        "samples": len(lstm_labels),
        "classes": len(np.unique(lstm_labels)),
    }


def main() -> int:
    print("Independent reproduction: Experiment C, ordered LSTM W=4 s vs single frame")
    print("Anticipation horizon: 0.25 s")
    print(f"Git commit: {git_commit()}")
    print(f"Python: {platform.python_version()}")
    print(f"NumPy: {np.__version__}")
    print("Source: six committed float16 prediction NPZ files")
    try:
        result = reproduce()
    except Exception as error:  # concise, teammate-friendly failure report
        print(f"RESULT: FAIL — {error}", file=sys.stderr)
        return 1

    print(f"Test set: {result['samples']} samples, {result['classes']} present classes")
    for index, seed in enumerate(SEEDS):
        print(
            f"seed {seed}: LSTM={result['lstm_scores'][index]:.12f}  "
            f"single={result['single_scores'][index]:.12f}"
        )
    print(f"LSTM:   mean={result['lstm_mean']:.12f}  sample SD={result['lstm_sd']:.12f}")
    print(f"single: mean={result['single_mean']:.12f}  sample SD={result['single_sd']:.12f}")
    print(f"gain (LSTM - single)={result['gain']:.12f}")
    print(f"pooled seed SD={result['pooled_sd']:.12f}")
    print(f"gain exceeds pooled seed SD: {result['exceeds']}")
    print(f"canonical tolerance: {STRICT_ATOL:g}")
    print("RESULT: PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
