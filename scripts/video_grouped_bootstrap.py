#!/usr/bin/env python3
"""Video-grouped paired bootstrap for Experiments A/B/C (final-report procedure).

Reconstructs the canonical 2,810 test-sample video mapping from frozen project
rules, recomputes class-mean Top-5 recall from committed float16 predictions,
then runs 10,000 video-grouped bootstrap replicates with NumPy RNG seed
20261211.

Does not train, regenerate predictions, extract features, or modify existing
experiment artifacts.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import yaml


ROOT = Path(__file__).resolve().parents[1]
ANN_DIR = ROOT / "data" / "annotations"
PRED_DIR = ROOT / "results" / "predictions"
OUT_DIR = ROOT / "results"
CFG_PATH = ROOT / "configs" / "experiments.yaml"

MAPPING_PATH = OUT_DIR / "test_sample_video_mapping.csv"
RESULT_PATH = OUT_DIR / "video_grouped_bootstrap.csv"

BOOTSTRAP_RESAMPLES = 10_000
RNG_SEED = 20261211
TOPK = 5
N_CLASSES = 61
TEST_VIDEOS = ("0008", "0009", "0010", "0011", "0012", "0019", "0020")
EXPECTED_COUNTS = {
    "0008": 549,
    "0009": 287,
    "0010": 302,
    "0011": 398,
    "0012": 380,
    "0019": 399,
    "0020": 495,
}
EXPECTED_N = 2810
SEEDS = (0, 1, 2)


def load_config() -> dict:
    with CFG_PATH.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def validate_mapping(mapping: pd.DataFrame) -> pd.DataFrame:
    """Check canonical mapping shape, video IDs, and unique sample indices."""
    required = {"sample_index", "video_id", "label"}
    missing = required - set(mapping.columns)
    if missing:
        raise RuntimeError(f"mapping missing columns: {sorted(missing)}")
    mapping = mapping.copy()
    mapping["sample_index"] = mapping["sample_index"].astype(int)
    mapping["video_id"] = mapping["video_id"].astype(str).str.zfill(4)
    mapping["label"] = mapping["label"].astype(int)
    if len(mapping) != EXPECTED_N:
        raise RuntimeError(f"expected {EXPECTED_N} mapping rows, got {len(mapping)}")
    if mapping["sample_index"].duplicated().any():
        raise RuntimeError("mapping contains duplicate sample_index values")
    if not np.array_equal(mapping["sample_index"].to_numpy(), np.arange(EXPECTED_N)):
        raise RuntimeError("sample_index must be exactly 0..2809 in order")
    counts = mapping["video_id"].value_counts().sort_index().to_dict()
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"unexpected per-video counts: {counts}")
    if set(mapping["video_id"].unique()) != set(TEST_VIDEOS):
        raise RuntimeError(f"unexpected test videos: {sorted(mapping['video_id'].unique())}")
    return mapping


def load_mapping_csv(path: Path = MAPPING_PATH) -> pd.DataFrame:
    if not path.is_file():
        raise FileNotFoundError(f"missing mapping CSV: {path}")
    mapping = pd.read_csv(path, dtype={"video_id": str})
    return validate_mapping(mapping)


def reconstruct_test_samples(cfg: dict) -> pd.DataFrame:
    """Exact frozen eligibility + duplicate-copy removal used by the project."""
    fps = int(cfg["data"]["fps"])
    sample_fps = int(cfg["data"]["sample_fps"])
    step = fps // sample_fps
    windows = list(map(float, cfg["data"]["windows_s"]))
    horizons = list(map(float, cfg["data"]["horizons_s"]))
    max_back = int(round(max(horizons) * fps)) + (int(round(max(windows) * sample_fps)) - 1) * step
    if max_back != 69:
        raise RuntimeError(f"unexpected MAX_BACK={max_back}; expected 69")

    parts = []
    for split in ("train", "val", "test"):
        path = ANN_DIR / f"MECCANO_{split}_actions.csv"
        if not path.is_file():
            raise FileNotFoundError(f"missing annotation file: {path}")
        frame = pd.read_csv(path, dtype={"video_id": str})
        frame["split"] = split
        parts.append(frame)
    seg = pd.concat(parts, ignore_index=True)
    seg["start"] = seg.start_frame.str.replace(".jpg", "", regex=False).astype(int) - 1
    seg["end"] = seg.end_frame.str.replace(".jpg", "", regex=False).astype(int) - 1
    seg["duplicate_copy"] = seg.duplicated(
        ["video_id", "start", "end", "action_id"], keep="first"
    )
    seg["eligible"] = (seg.start >= max_back) & ~seg.duplicate_copy
    samples = seg[(seg.split == "test") & seg.eligible].copy()
    if len(samples) != EXPECTED_N:
        raise RuntimeError(f"expected {EXPECTED_N} test samples, got {len(samples)}")

    counts = samples.video_id.value_counts().sort_index().to_dict()
    if counts != EXPECTED_COUNTS:
        raise RuntimeError(f"unexpected per-video counts: {counts}")
    if set(samples.video_id.unique()) != set(TEST_VIDEOS):
        raise RuntimeError(f"unexpected test videos: {sorted(samples.video_id.unique())}")

    # Minimal committed mapping: only fields required for video-grouped bootstrap.
    mapping = pd.DataFrame(
        {
            "sample_index": np.arange(len(samples), dtype=int),
            "video_id": samples.video_id.astype(str).to_numpy(),
            "label": samples.action_id.astype(int).to_numpy(),
        }
    )
    return validate_mapping(mapping)


def run_id(kind: str, window_s: float | None, horizon_s: float, seed: int, order: str = "ordered") -> str:
    if kind == "single":
        return f"main_single_last_h{float(horizon_s)}_{order}_s{seed}"
    return f"main_lstm_w{float(window_s)}_h{float(horizon_s)}_{order}_s{seed}"


def load_hits(rid: str, expected_labels: np.ndarray) -> np.ndarray:
    path = PRED_DIR / f"{rid}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"missing prediction artifact: {path.relative_to(ROOT)}")
    with np.load(path, allow_pickle=False) as saved:
        if "test_probs" not in saved or "test_labels" not in saved:
            raise ValueError(f"missing test arrays in {path.relative_to(ROOT)}")
        probs = saved["test_probs"]
        labels = saved["test_labels"].astype(np.int64)
    if probs.dtype != np.float16:
        raise ValueError(f"expected float16 probabilities in {path.relative_to(ROOT)}")
    if probs.shape != (EXPECTED_N, N_CLASSES):
        raise ValueError(f"unexpected shape in {path.relative_to(ROOT)}: {probs.shape}")
    if not np.array_equal(labels, expected_labels):
        raise ValueError(f"label sequence mismatch in {path.relative_to(ROOT)}")
    order = np.argsort(-probs.astype(np.float32), axis=1, kind="stable")
    return (order[:, :TOPK] == labels[:, None]).any(axis=1)


def cm_top5_from_hits(hits: np.ndarray, labels: np.ndarray) -> tuple[float, int]:
    """Present-class unweighted mean Top-5 recall; returns (score, n_present_classes)."""
    counts = np.bincount(labels, minlength=N_CLASSES)
    correct = np.bincount(labels, weights=hits.astype(np.float64), minlength=N_CLASSES)
    present = counts > 0
    n_present = int(present.sum())
    if n_present == 0:
        raise RuntimeError("bootstrap replicate contained no classes")
    return float((correct[present] / counts[present]).mean()), n_present


def verify_all_main_predictions(expected_labels: np.ndarray) -> None:
    paths = sorted(PRED_DIR.glob("main_*.npz"))
    if len(paths) != 108:
        raise RuntimeError(f"expected 108 main prediction files, found {len(paths)}")
    for path in paths:
        with np.load(path, allow_pickle=False) as saved:
            labels = saved["test_labels"].astype(np.int64)
            probs = saved["test_probs"]
        if probs.shape != (EXPECTED_N, N_CLASSES) or probs.dtype != np.float16:
            raise RuntimeError(f"bad prediction tensor in {path.name}")
        if not np.array_equal(labels, expected_labels):
            raise RuntimeError(f"label alignment failure: {path.name}")


def seed_rids(kind: str, window_s: float | None, horizon_s: float, order: str = "ordered") -> list[str]:
    return [run_id(kind, window_s, horizon_s, seed, order=order) for seed in SEEDS]


def build_comparisons(cfg: dict) -> list[dict]:
    windows = list(map(float, cfg["data"]["windows_s"]))
    horizons = list(map(float, cfg["data"]["horizons_s"]))
    rows: list[dict] = []

    for horizon in horizons:
        for i, short in enumerate(windows):
            for long in windows[i + 1 :]:
                rows.append(
                    {
                        "experiment": "A",
                        "comparison_id": f"A_h{horizon:g}_w{long:g}_minus_w{short:g}",
                        "horizon_s": horizon,
                        "window_s": math.nan,
                        "condition_a": f"ordered LSTM W={long:g}s",
                        "condition_b": f"ordered LSTM W={short:g}s",
                        "a_model": "lstm",
                        "a_window_s": long,
                        "a_order": "ordered",
                        "b_model": "lstm",
                        "b_window_s": short,
                        "b_order": "ordered",
                        "a_ids": seed_rids("lstm", long, horizon),
                        "b_ids": seed_rids("lstm", short, horizon),
                    }
                )

    for horizon in horizons:
        for window in windows:
            rows.append(
                {
                    "experiment": "B",
                    "comparison_id": f"B_h{horizon:g}_w{window:g}_ordered_minus_shuffled",
                    "horizon_s": horizon,
                    "window_s": window,
                    "condition_a": f"ordered LSTM W={window:g}s",
                    "condition_b": f"shuffled LSTM W={window:g}s",
                    "a_model": "lstm",
                    "a_window_s": window,
                    "a_order": "ordered",
                    "b_model": "lstm",
                    "b_window_s": window,
                    "b_order": "shuffled",
                    "a_ids": seed_rids("lstm", window, horizon, "ordered"),
                    "b_ids": seed_rids("lstm", window, horizon, "shuffled"),
                }
            )

    for horizon in horizons:
        for window in windows:
            rows.append(
                {
                    "experiment": "C",
                    "comparison_id": f"C_h{horizon:g}_w{window:g}_lstm_minus_single",
                    "horizon_s": horizon,
                    "window_s": window,
                    "condition_a": f"ordered LSTM W={window:g}s",
                    "condition_b": "single frame",
                    "a_model": "lstm",
                    "a_window_s": window,
                    "a_order": "ordered",
                    "b_model": "single",
                    "b_window_s": 0.0,
                    "b_order": "ordered",
                    "a_ids": seed_rids("lstm", window, horizon, "ordered"),
                    "b_ids": seed_rids("single", None, horizon),
                }
            )

    if len(rows) != 56:
        raise RuntimeError(f"expected 56 comparisons, built {len(rows)}")
    return rows


def verify_seed_scores(comparisons: list[dict], hit_cache: dict[str, np.ndarray], labels: np.ndarray) -> None:
    seed_stats = pd.read_csv(OUT_DIR / "seed_statistics.csv")
    if len(seed_stats) != 56:
        raise RuntimeError(f"seed_statistics.csv has {len(seed_stats)} rows, expected 56")
    by_id = {row.comparison_id: row for row in seed_stats.itertuples(index=False)}
    for cmp in comparisons:
        row = by_id[cmp["comparison_id"]]
        a_scores = np.array([cm_top5_from_hits(hit_cache[rid], labels)[0] for rid in cmp["a_ids"]])
        b_scores = np.array([cm_top5_from_hits(hit_cache[rid], labels)[0] for rid in cmp["b_ids"]])
        for i, seed in enumerate(SEEDS):
            if not math.isclose(a_scores[i], getattr(row, f"a_seed_{seed}"), rel_tol=0.0, abs_tol=0.0):
                raise RuntimeError(
                    f"seed score mismatch {cmp['comparison_id']} a seed {seed}: "
                    f"{a_scores[i]} vs {getattr(row, f'a_seed_{seed}')}"
                )
            if not math.isclose(b_scores[i], getattr(row, f"b_seed_{seed}"), rel_tol=0.0, abs_tol=0.0):
                raise RuntimeError(
                    f"seed score mismatch {cmp['comparison_id']} b seed {seed}: "
                    f"{b_scores[i]} vs {getattr(row, f'b_seed_{seed}')}"
                )
        gain = float(a_scores.mean() - b_scores.mean())
        if not math.isclose(gain, float(row.mean_gain), rel_tol=0.0, abs_tol=0.0):
            raise RuntimeError(
                f"mean gain mismatch {cmp['comparison_id']}: {gain} vs {row.mean_gain}"
            )


def video_index_map(mapping: pd.DataFrame) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for video_id, group in mapping.groupby("video_id", sort=False):
        out[str(video_id)] = group.sample_index.to_numpy(dtype=np.int64)
    return out


def draw_replicate_indices(
    rng: np.random.Generator,
    group_ids: np.ndarray,
    indices_by_video: dict[str, np.ndarray],
) -> np.ndarray:
    sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
    parts = [indices_by_video[str(video_id)] for video_id in sampled]
    return np.concatenate(parts)


def run_bootstrap(
    comparisons: list[dict],
    hit_cache: dict[str, np.ndarray],
    labels: np.ndarray,
    mapping: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    group_ids = np.asarray(sorted(TEST_VIDEOS), dtype=object)
    indices_by_video = video_index_map(mapping)
    rng = np.random.default_rng(RNG_SEED)

    # One shared set of video draws for every comparison (class coverage depends
    # only on labels + video draws; mean gains stay paired within each replicate).
    replicate_indices = [
        draw_replicate_indices(rng, group_ids, indices_by_video)
        for _ in range(BOOTSTRAP_RESAMPLES)
    ]
    class_counts = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.int64)
    for i, idx in enumerate(replicate_indices):
        class_counts[i] = int(np.unique(labels[idx]).size)

    coverage = {
        "min_classes_per_replicate": int(class_counts.min()),
        "median_classes_per_replicate": float(np.median(class_counts)),
        "max_classes_per_replicate": int(class_counts.max()),
    }

    result_rows = []
    alpha = 0.05
    group_ids_str = ",".join(str(v) for v in group_ids)

    for cmp in comparisons:
        a_hits = [hit_cache[rid] for rid in cmp["a_ids"]]
        b_hits = [hit_cache[rid] for rid in cmp["b_ids"]]
        a_full = np.array([cm_top5_from_hits(h, labels)[0] for h in a_hits])
        b_full = np.array([cm_top5_from_hits(h, labels)[0] for h in b_hits])
        mean_gain = float(a_full.mean() - b_full.mean())

        diffs = np.empty(BOOTSTRAP_RESAMPLES, dtype=np.float64)
        for i, idx in enumerate(replicate_indices):
            yy = labels[idx]
            a_mean = np.mean([cm_top5_from_hits(h[idx], yy)[0] for h in a_hits])
            b_mean = np.mean([cm_top5_from_hits(h[idx], yy)[0] for h in b_hits])
            diffs[i] = a_mean - b_mean

        ci_low, ci_high = np.quantile(diffs, [alpha / 2.0, 1.0 - alpha / 2.0])
        if ci_low > 0:
            direction = "above_zero"
        elif ci_high < 0:
            direction = "below_zero"
        else:
            direction = "contains_zero"

        result_rows.append(
            {
                "experiment": cmp["experiment"],
                "comparison_id": cmp["comparison_id"],
                "horizon_s": cmp["horizon_s"],
                "window_s": cmp["window_s"],
                "condition_a": cmp["condition_a"],
                "condition_b": cmp["condition_b"],
                "a_model": cmp["a_model"],
                "a_window_s": cmp["a_window_s"],
                "a_order": cmp["a_order"],
                "b_model": cmp["b_model"],
                "b_window_s": cmp["b_window_s"],
                "b_order": cmp["b_order"],
                "mean_gain": mean_gain,
                "grouped_ci_low": float(ci_low),
                "grouped_ci_high": float(ci_high),
                "ci_direction": direction,
                "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                "rng_seed": RNG_SEED,
                "resampling_unit": "video_id",
                "n_groups": len(group_ids),
                "group_ids": group_ids_str,
                "paired": True,
                "training_seeds": "0,1,2",
                "seeds_resampled": False,
                "multiple_comparisons_corrected": False,
                "min_classes_per_replicate": coverage["min_classes_per_replicate"],
                "median_classes_per_replicate": coverage["median_classes_per_replicate"],
                "max_classes_per_replicate": coverage["max_classes_per_replicate"],
            }
        )

    return pd.DataFrame(result_rows), coverage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--from-mapping",
        action="store_true",
        help=(
            "Load results/test_sample_video_mapping.csv instead of reconstructing "
            "samples from data/annotations. Enables reproduction without MECCANO data."
        ),
    )
    parser.add_argument(
        "--skip-write-mapping",
        action="store_true",
        help="Do not rewrite results/test_sample_video_mapping.csv",
    )
    parser.add_argument(
        "--skip-seed-check",
        action="store_true",
        help="Skip comparison against results/seed_statistics.csv",
    )
    args = parser.parse_args()

    cfg = load_config()
    if int(cfg["eval"]["topk"]) != TOPK:
        raise RuntimeError("config topk does not match frozen Top-5 metric")
    if list(cfg["train"]["seeds"]) != list(SEEDS):
        raise RuntimeError("config seeds do not match frozen seeds 0,1,2")

    annotations_present = all(
        (ANN_DIR / f"MECCANO_{split}_actions.csv").is_file()
        for split in ("train", "val", "test")
    )
    use_mapping = args.from_mapping or not annotations_present
    if use_mapping:
        mapping = load_mapping_csv(MAPPING_PATH)
        print(f"loaded mapping from {MAPPING_PATH.relative_to(ROOT)} ({len(mapping)} rows)")
    else:
        mapping = reconstruct_test_samples(cfg)
        if not args.skip_write_mapping:
            MAPPING_PATH.parent.mkdir(parents=True, exist_ok=True)
            mapping.to_csv(MAPPING_PATH, index=False)
            print(f"wrote {MAPPING_PATH.relative_to(ROOT)} ({len(mapping)} rows)")

    labels = mapping.label.to_numpy(dtype=np.int64)
    verify_all_main_predictions(labels)

    comparisons = build_comparisons(cfg)
    needed_ids = sorted({rid for cmp in comparisons for rid in cmp["a_ids"] + cmp["b_ids"]})
    hit_cache = {rid: load_hits(rid, labels) for rid in needed_ids}
    print(f"loaded hit arrays for {len(hit_cache)} prediction files")
    if not args.skip_seed_check:
        verify_seed_scores(comparisons, hit_cache, labels)
        print("all 56 canonical seed-level comparison scores reproduced")

    results, coverage = run_bootstrap(comparisons, hit_cache, labels, mapping)
    results.to_csv(RESULT_PATH, index=False)
    print(f"wrote {RESULT_PATH.relative_to(ROOT)} ({len(results)} rows)")
    print(
        "class coverage across replicates: "
        f"min={coverage['min_classes_per_replicate']}, "
        f"median={coverage['median_classes_per_replicate']}, "
        f"max={coverage['max_classes_per_replicate']}"
    )
    counts = results.ci_direction.value_counts().to_dict()
    print(
        "grouped CI directions: "
        f"above_zero={counts.get('above_zero', 0)}, "
        f"contains_zero={counts.get('contains_zero', 0)}, "
        f"below_zero={counts.get('below_zero', 0)}"
    )


if __name__ == "__main__":
    main()
