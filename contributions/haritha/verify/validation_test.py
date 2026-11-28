"""M06: validation versus test history-window curves for the ordered LSTM (HARITHA-02).

Exploratory: the 2 s dip was first seen on test, and this analysis was designed afterwards.

Series per (horizon, seed or seed-mean), class-mean Top-5 recall:
  test               saved float16 test predictions (canonical, as verified in M05)
  validation         saved float16 validation predictions of the SELECTED checkpoint
                     (the epoch with the best validation score: selection-biased upward)
  test_val_classes   test, restricted to the 56 classes present in validation (composition control)
  val_epoch30        validation score after the last epoch (30), from the JSON training curve;
                     float32, never used for selection, so it is not selection-biased in the
                     same way, but it is a different checkpoint from the one scored on test.

Writes results/expA_validation_test_comparison.csv and figures/expA_validation_test_comparison.png.
    .venv/bin/python -I -B contributions/haritha/verify/validation_test.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402

SERIES = ("test", "validation", "test_val_classes", "val_epoch30")


def series_scores() -> dict:
    """{(series, window, horizon, seed): class-mean Top-5 recall}."""
    y_test, y_val = P.labels("test"), P.labels("val")
    val_classes = np.unique(y_val)
    keep = np.isin(y_test, val_classes)
    out = {}
    for w in P.WINDOWS:
        for h in P.HORIZONS:
            for s in P.SEEDS:
                rid = P.run_id("lstm", w, h, s)
                out[("test", w, h, s)] = P.class_mean(P.hits(rid, "test"), y_test)
                out[("validation", w, h, s)] = P.class_mean(P.hits(rid, "val"), y_val)
                out[("test_val_classes", w, h, s)] = P.class_mean(P.hits(rid, "test")[keep], y_test[keep])
                curve = json.loads((P.RESULTS / "runs" / f"{rid}.json").read_text())["curve"]
                last = [c for c in curve if c["epoch"] == max(c["epoch"] for c in curve)][0]
                out[("val_epoch30", w, h, s)] = float(last["val_cm_top5"])
    return out


def reconcile_with_m05(scores: dict) -> int:
    """Return the number of (run, split) values that differ from M05's per-run table."""
    bad = 0
    for row in P.read_csv(P.OUT / "expA_per_run_verification.csv"):
        if row["model"] != "lstm":
            continue
        series = "test" if row["split"] == "test" else "validation"
        mine = scores[(series, float(row["window_s"]), float(row["horizon_s"]), int(row["seed"]))]
        bad += mine != float(row["cm_top5_recall"])
    return bad


def table(scores: dict) -> list[dict]:
    rows = []
    for h in P.HORIZONS:
        for level in [f"seed_{s}" for s in P.SEEDS] + ["seed_mean"]:
            for series in SERIES:
                if level == "seed_mean":
                    v = {w: float(np.mean([scores[(series, w, h, s)] for s in P.SEEDS])) for w in P.WINDOWS}
                else:
                    s = int(level.split("_")[1])
                    v = {w: scores[(series, w, h, s)] for w in P.WINDOWS}
                w05, w1, w2, w4 = (v[w] for w in P.WINDOWS)
                rows.append({"horizon_s": h, "level": level, "series": series,
                             "w0.5": w05, "w1": w1, "w2": w2, "w4": w4,
                             "change_0.5_to_1": w1 - w05, "change_1_to_2": w2 - w1, "change_2_to_4": w4 - w2,
                             "w2_minus_w1": w2 - w1, "w2_minus_w4": w2 - w4,
                             "w2_below_w1": w2 < w1, "w2_below_both_neighbours": w2 < w1 and w2 < w4})
            # validation - test gap for the matched checkpoint
            val = next(r for r in rows[::-1] if r["level"] == level and r["series"] == "validation" and r["horizon_s"] == h)
            test = next(r for r in rows[::-1] if r["level"] == level and r["series"] == "test" and r["horizon_s"] == h)
            gap = {k: val[k] - test[k] for k in ("w0.5", "w1", "w2", "w4")}
            rows.append({"horizon_s": h, "level": level, "series": "gap_validation_minus_test", **gap,
                         "change_0.5_to_1": gap["w1"] - gap["w0.5"], "change_1_to_2": gap["w2"] - gap["w1"],
                         "change_2_to_4": gap["w4"] - gap["w2"], "w2_minus_w1": gap["w2"] - gap["w1"],
                         "w2_minus_w4": gap["w2"] - gap["w4"], "w2_below_w1": "", "w2_below_both_neighbours": ""})
    return rows


def figure(scores: dict) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style = {  # validated categorical slots 1-3 (dataviz reference palette); identity also by marker/line
        "test": ("#257de0", "o", "-", "test (selected checkpoint)"),
        "validation": ("#f47230", "s", "-", "validation (selected checkpoint;\ncheckpoint-selection set)"),
        "val_epoch30": ("#00b894", "^", "--", "validation, epoch 30\n(not selected; float32 curve)"),
    }
    x = np.arange(len(P.WINDOWS))
    fig, axes = plt.subplots(1, len(P.HORIZONS), figsize=(15, 4.6), sharey=True)
    for ax, h in zip(axes, P.HORIZONS):
        for series, (color, marker, ls, label) in style.items():
            seeds = np.array([[scores[(series, w, h, s)] for w in P.WINDOWS] for s in P.SEEDS])
            for row in seeds:
                ax.plot(x, row, color=color, lw=0.8, alpha=0.35, ls=ls)
            mean = seeds.mean(axis=0)
            ax.plot(x, mean, color=color, lw=2, ls=ls, marker=marker, ms=7, label=label,
                    markeredgecolor="white", markeredgewidth=1.2)
            ax.annotate({"test": "test", "validation": "val (sel.)", "val_epoch30": "val ep30"}[series],
                        (x[-1], mean[-1]), xytext=(6, 0), textcoords="offset points", va="center",
                        fontsize=8, color="#191919")
        ax.set_title(f"anticipation τa = {h:g} s", fontsize=11, color="#191919")
        ax.set_xticks(x, [f"{w:g} s" for w in P.WINDOWS])
        ax.set_xlim(-0.3, len(P.WINDOWS) - 0.4)
        ax.set_xlabel("history window W")
        ax.grid(axis="y", color="#e6e6e6", lw=0.8)
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(2, color="#999999", lw=0.8, ls=":")
    axes[0].set_ylabel("class-mean Top-5 recall")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.08), fontsize=9)
    fig.text(0.5, -0.06, "Ordered LSTM. Thick line with markers = mean of 3 seeds; thin lines = individual seeds; "
             "dotted line marks W = 2 s. Exploratory: designed after the test dip was observed. Validation has 2 videos, "
             "976 samples, 56 classes; test has 7 videos, 2,810 samples, 60 classes.", ha="center", fontsize=8.5,
             color="#666666", wrap=True)
    path = P.save_figure(fig, "expA_validation_test_comparison.png")
    plt.close(fig)
    return path


def main() -> int:
    scores = series_scores()
    mismatches = reconcile_with_m05(scores)
    rows = table(scores)
    P.write_csv(P.OUT / "expA_validation_test_comparison.csv", rows)
    figure(scores)
    print(f"[{'PASS' if mismatches == 0 else 'FAIL'}] test and validation values reconcile with M05 "
          f"(expA_per_run_verification.csv): {mismatches} mismatches over 96 values")
    for r in rows:
        if r["level"] == "seed_mean" and r["series"] != "gap_validation_minus_test":
            print(f"  h={r['horizon_s']:<4} {r['series']:17s} " + " ".join(f"{r[k]:.4f}" for k in ("w0.5", "w1", "w2", "w4"))
                  + f"  W2-W1 {r['w2_minus_w1']:+.4f}  W2-W4 {r['w2_minus_w4']:+.4f}  dip {r['w2_below_both_neighbours']}")
    return 0 if mismatches == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
