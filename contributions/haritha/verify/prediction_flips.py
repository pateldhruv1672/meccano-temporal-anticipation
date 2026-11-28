"""M08: sample-level Top-5 correctness flips between windows, against seed-to-seed churn (HARITHA-02).

Exploratory: designed after the test dip was observed. Paired row-level comparison assumes row i
is the same test sample in every run (the pipeline's shared sample order). The NPZ files contain
no sample identifiers, so this is an assumption supported by code, not a verified identity.
Flips are counts of rows, not independent observations: samples share videos, and flips are
not causal effects of the window.

Between windows: for each horizon and seed, the neighbour window A (W1 or W4) against B = W2.
Within a window: for each window, horizon and pair of seeds, seed i against seed j.

Writes results/window_prediction_flips.csv, results/within_window_seed_churn.csv and
figures/prediction_flips_vs_seed_churn.png.
    .venv/bin/python -I -B contributions/haritha/verify/prediction_flips.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402

COMMON_SUPPORT = 100      # test support at or above which a class is "common" (6 classes on test)


# ---------------------------------------------------------------- pure helpers (unit-tested)
def flip_counts(hit_a: np.ndarray, hit_b: np.ndarray) -> dict[str, int]:
    """Paired 2 x 2 table of correctness: A is the reference condition, B the compared one."""
    a, b = np.asarray(hit_a, dtype=bool), np.asarray(hit_b, dtype=bool)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError("hit vectors must be 1-D and the same length")
    return {"both_correct": int((a & b).sum()), "both_incorrect": int((~a & ~b).sum()),
            "correct_to_incorrect": int((a & ~b).sum()), "incorrect_to_correct": int((~a & b).sum())}


def class_weighted_change(hit_a: np.ndarray, hit_b: np.ndarray, y: np.ndarray, n_classes: int) -> float:
    """Class-mean recall change B - A from flips only: mean over present classes of (gains - losses) / support."""
    a, b = np.asarray(hit_a, dtype=bool), np.asarray(hit_b, dtype=bool)
    support = np.bincount(y, minlength=n_classes)
    net = np.bincount(y, weights=(~a & b).astype(float) - (a & ~b).astype(float), minlength=n_classes)
    present = support > 0
    return float((net[present] / support[present]).mean())


def describe(hit_a, hit_b, y, n_classes, common_mask) -> dict:
    c = flip_counts(hit_a, hit_b)
    n = len(y)
    flips = c["correct_to_incorrect"] + c["incorrect_to_correct"]
    a, b = np.asarray(hit_a, bool), np.asarray(hit_b, bool)
    flipped = a != b
    return {**c, "n_samples": n, "flips": flips, "flip_rate": flips / n,
            "net_top5_accuracy_change": (c["incorrect_to_correct"] - c["correct_to_incorrect"]) / n,
            "class_mean_top5_change_from_flips": class_weighted_change(a, b, y, n_classes),
            "share_of_flips_in_common_classes": float(flipped[common_mask].sum() / flips) if flips else float("nan"),
            "net_flips_in_common_classes": int((~a & b)[common_mask].sum() - (a & ~b)[common_mask].sum()),
            "net_flips_in_other_classes": int((~a & b)[~common_mask].sum() - (a & ~b)[~common_mask].sum())}


# ---------------------------------------------------------------- analysis
def main() -> int:
    y = P.labels("test")
    support = np.bincount(y, minlength=P.N_CLASSES)
    common = support[y] >= COMMON_SUPPORT
    n_common = int((support >= COMMON_SUPPORT).sum())
    m05 = {(float(r["window_s"]), float(r["horizon_s"]), int(r["seed"])): r
           for r in P.read_csv(P.OUT / "expA_per_run_verification.csv") if r["model"] == "lstm" and r["split"] == "test"}
    hit = {(w, h, s): P.hits(P.run_id("lstm", w, h, s), "test") for w in P.WINDOWS for h in P.HORIZONS for s in P.SEEDS}
    worst_identity = 0.0
    identity_ok = True

    def reconcile(row, ka, kb):
        nonlocal worst_identity, identity_ok
        identity_ok &= sum(row[k] for k in ("both_correct", "both_incorrect", "correct_to_incorrect",
                                            "incorrect_to_correct")) == row["n_samples"]
        identity_ok &= row["n_samples"] == len(y)
        d_acc = float(m05[kb]["top5_acc"]) - float(m05[ka]["top5_acc"])
        d_cm = float(m05[kb]["cm_top5_recall"]) - float(m05[ka]["cm_top5_recall"])
        worst_identity = max(worst_identity, abs(row["net_top5_accuracy_change"] - d_acc),
                             abs(row["class_mean_top5_change_from_flips"] - d_cm))

    between = []
    for h in P.HORIZONS:
        for nb in (1.0, 4.0):
            for s in P.SEEDS:
                row = {"horizon_s": h, "comparison": f"W{nb:g} -> W2", "reference_window_s": nb, "compared_window_s": 2.0,
                       "seed": s, **describe(hit[(nb, h, s)], hit[(2.0, h, s)], y, P.N_CLASSES, common)}
                reconcile(row, (nb, h, s), (2.0, h, s))
                between.append(row)
    churn = []
    for h in P.HORIZONS:
        for w in P.WINDOWS:
            for i, j in combinations(P.SEEDS, 2):
                row = {"horizon_s": h, "window_s": w, "seed_a": i, "seed_b": j,
                       **describe(hit[(w, h, i)], hit[(w, h, j)], y, P.N_CLASSES, common)}
                reconcile(row, (w, h, i), (w, h, j))
                churn.append(row)

    P.write_csv(P.OUT / "window_prediction_flips.csv", between)
    P.write_csv(P.OUT / "within_window_seed_churn.csv", churn)
    figure(between, churn)
    checks = [("2x2 counts sum to 2,810 for every comparison", identity_ok),
              (f"net accuracy and class-weighted changes from flips reconcile with M05 (max |diff| {worst_identity:.2g})",
               worst_identity < 1e-12)]
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    print(f"common classes (test support >= {COMMON_SUPPORT}): {n_common} of 60 classes, "
          f"{int(common.sum())} of {len(y)} samples ({common.mean():.1%})")
    for h in P.HORIZONS:
        bw = [r["flip_rate"] for r in between if r["horizon_s"] == h]
        ch = [r["flip_rate"] for r in churn if r["horizon_s"] == h]
        ch2 = [r["flip_rate"] for r in churn if r["horizon_s"] == h and r["window_s"] == 2.0]
        print(f"  h={h:<4} between-window flip rate {min(bw):.3f}-{max(bw):.3f} (mean {np.mean(bw):.3f}); "
              f"within-window seed churn {min(ch):.3f}-{max(ch):.3f} (mean {np.mean(ch):.3f}; W2 only {np.mean(ch2):.3f})")
    return 0 if all(ok for _, ok in checks) else 1


def figure(between, churn) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(14, 4.8), gridspec_kw={"width_ratios": [1.15, 1]})
    groups = [("W1 → W2, same seed", "#257de0", "o", lambda r: "W1" in r.get("comparison", "")),
              ("W4 → W2, same seed", "#f47230", "s", lambda r: "W4" in r.get("comparison", "")),
              ("same window, different seeds", "#00b894", "^", None)]
    ax = axes[0]
    for k, h in enumerate(P.HORIZONS):
        for g, (label, color, marker, sel) in enumerate(groups):
            vals = ([r["flip_rate"] for r in between if r["horizon_s"] == h and sel(r)] if sel
                    else [r["flip_rate"] for r in churn if r["horizon_s"] == h])
            x = k + (g - 1) * 0.25
            jitter = np.linspace(-0.06, 0.06, len(vals))
            ax.scatter(x + jitter, vals, color=color, marker=marker, s=26, alpha=0.9, edgecolor="white", linewidth=0.6,
                       label=label if k == 0 else None, zorder=3)
            ax.plot([x - 0.1, x + 0.1], [np.mean(vals)] * 2, color="#191919", lw=2, zorder=4,
                    label="mean" if (k == 0 and g == 0) else None)
    ax.set_xticks(range(len(P.HORIZONS)), [f"τa = {h:g} s" for h in P.HORIZONS])
    ax.set_ylabel("share of test samples whose Top-5\ncorrectness differs (flip rate)")
    ax.set_ylim(0, None)
    ax.set_title("(a) Flips between windows vs churn between seeds", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=4)

    ax = axes[1]
    for g, (label, color, marker, sel) in enumerate(groups[:2]):
        for k, h in enumerate(P.HORIZONS):
            rows = [r for r in between if r["horizon_s"] == h and sel(r)]
            x = k + (g - 0.5) * 0.3
            jitter = np.linspace(-0.06, 0.06, len(rows))
            ax.scatter(x + jitter, [r["net_top5_accuracy_change"] for r in rows], color=color, marker=marker, s=30,
                       edgecolor="white", linewidth=0.6, label=f"{label}: Top-5 accuracy" if k == 0 else None, zorder=3)
            ax.scatter(x + jitter, [r["class_mean_top5_change_from_flips"] for r in rows], facecolor="none",
                       edgecolor=color, marker=marker, s=46, linewidth=1.3,
                       label=f"{label}: class-mean Top-5" if k == 0 else None, zorder=3)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xticks(range(len(P.HORIZONS)), [f"τa = {h:g} s" for h in P.HORIZONS])
    ax.set_ylabel("change for W = 2 s relative to neighbour")
    ax.set_title("(b) Net effect of the flips: per-sample vs class-weighted", fontsize=10)
    ax.legend(frameon=False, fontsize=7.5, loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.8)
    fig.text(0.5, -0.05, "Ordered LSTM, 2,810 test samples, saved float16 predictions; one point per seed (or seed pair). "
             "Exploratory. Rows are paired under the pipeline's shared sample-order assumption (no sample IDs in the NPZ); "
             "flips are not independent and not causal.", ha="center", fontsize=8.3, color="#666666")
    fig.tight_layout()
    P.save_figure(fig, "prediction_flips_vs_seed_churn.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
