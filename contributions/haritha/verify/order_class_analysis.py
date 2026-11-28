"""M11: per-class ordered-versus-shuffled Top-5 recall and its seed consistency (HARITHA-04).

Exploratory. Reporting criteria, fixed before computing the class tables:
  1. Every one of the 60 test classes is reported for all 16 conditions (window x horizon). No class
     is dropped or selected by effect size.
  2. Per class and condition: the per-seed difference d_s = recall_ordered,s - recall_shuffled,s
     (same seed); seed mean; sample SD; sign category (see verify/window_dip.sign_category).
  3. "Reproducible" effect = strict sign agreement: all three seeds nonzero with the same sign.
  4. Class summary across the 16 conditions: the number of conditions with a reproducible positive
     effect (ordered higher) and with a reproducible negative effect (shuffled higher), and the mean
     of the seed-mean differences.
  5. "Representative" classes are ALL classes meeting a fixed rule: test support >= 10, a
     reproducible effect in the same direction in >= 3 of 16 conditions, and no reproducible
     effect in the opposite direction. No top-k list is drawn.
  6. Figure rows are ordered by test support (descending), not by effect.
Condition-level stability reuses the M07 helpers: strict agreement against a permutation
reference (2,000 permutations, seed 0) and cross-seed correlations.

Effects are "ordered minus shuffled", where the shuffle also moves the most recent frame
(docs/FRAME_ORDER_METHODOLOGY.md), so class effects reflect order plus final-frame recency.

Writes results/expB_per_class_order_effects.csv, results/expB_class_seed_stability.csv,
results/expB_class_order_summary.csv and figures/expB_class_order_sensitivity.png.
    .venv/bin/python -I -B contributions/haritha/verify/order_class_analysis.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402
from verify.window_dip import (pairwise_correlations, permutation_agreement, sign_category,  # noqa: E402
                               strict_agreement_count, support_bin)

MIN_SUPPORT_REPRESENTATIVE = 10
MIN_CONDITIONS_REPRESENTATIVE = 3
PERMUTATIONS, PERM_SEED = 2000, 0


# ---------------------------------------------------------------- pure helper (unit-tested)
def summarise_class(categories: list[str], mean_diffs: list[float], support: int) -> dict:
    """Across-condition summary for one class, including the pre-defined representative rule."""
    pos = sum(c == "all_positive" for c in categories)
    neg = sum(c == "all_negative" for c in categories)
    if support >= MIN_SUPPORT_REPRESENTATIVE and pos >= MIN_CONDITIONS_REPRESENTATIVE and neg == 0:
        rep = "reproducibly ordered-higher"
    elif support >= MIN_SUPPORT_REPRESENTATIVE and neg >= MIN_CONDITIONS_REPRESENTATIVE and pos == 0:
        rep = "reproducibly shuffled-higher"
    else:
        rep = ""
    return {"conditions_reproducible_ordered_higher": pos, "conditions_reproducible_shuffled_higher": neg,
            "conditions_all_zero": sum(c == "all_zero" for c in categories),
            "conditions_opposite_signs": sum(c == "opposite_signs" for c in categories),
            "mean_of_seed_mean_differences": float(np.mean(mean_diffs)), "representative_rule": rep}


def main() -> int:
    y = P.labels("test")
    support = np.bincount(y, minlength=P.N_CLASSES)
    present = np.where(support > 0)[0]
    names = {int(r["action_id"]): r["action"] for r in P.read_csv(P.RESULTS / "audit" / "class_counts.csv")}
    m09 = {(r["order"], float(r["window_s"]), float(r["horizon_s"]), int(r["seed"])): float(r["cm_top5_recall"])
           for r in P.read_csv(P.OUT / "expB_per_run_verification.csv") if r["split"] == "test"}
    team = {(r["order"], float(r["window_s"]), float(r["horizon_s"]), int(r["action_id"])): float(r["top5_recall_mean"])
            for r in P.read_csv(P.RESULTS / "error_analysis_per_class.csv") if r["model"] == "lstm"}

    class_rows, cond_rows, per_class_cats = [], [], {int(c): [] for c in present}
    per_class_means = {int(c): [] for c in present}
    worst_identity = worst_team = 0.0
    for h in P.HORIZONS:
        for w in P.WINDOWS:
            rate = {(o, s): P.per_class_rate(P.hits(P.run_id("lstm", w, h, s, o), "test"), y)
                    for o in ("ordered", "shuffled") for s in P.SEEDS}
            d = np.stack([rate[("ordered", s)] - rate[("shuffled", s)] for s in P.SEEDS])[:, present]
            for i, s in enumerate(P.SEEDS):     # averaging per-class differences = class-mean difference
                worst_identity = max(worst_identity, abs(d[i].mean() - (m09[("ordered", w, h, s)] - m09[("shuffled", w, h, s)])))
            for o in ("ordered", "shuffled"):    # seed-mean per-class recall vs team #14 table
                mean_rate = np.mean([rate[(o, s)] for s in P.SEEDS], axis=0)
                worst_team = max(worst_team, max(abs(mean_rate[c] - team[(o, w, h, int(c))]) for c in present))
            cats = [sign_category(d[:, k]) for k in range(d.shape[1])]
            perm = permutation_agreement(d, PERMUTATIONS, PERM_SEED)
            strict = strict_agreement_count(d)
            big = support[present] >= MIN_SUPPORT_REPRESENTATIVE
            corr = pairwise_correlations(d)
            cond_rows.append({
                "horizon_s": h, "window_s": w, "frames_T": int(round(w * P.FRAMES_PER_S)), "n_classes": len(present),
                "class_mean_difference": float(d.mean()),
                "classes_reproducible_ordered_higher": cats.count("all_positive"),
                "classes_reproducible_shuffled_higher": cats.count("all_negative"),
                "classes_all_zero": cats.count("all_zero"), "classes_zero_and_one_sign": cats.count("zero_and_one_sign"),
                "classes_opposite_signs": cats.count("opposite_signs"), "strict_agreement": strict,
                "strict_agreement_permutation_mean": float(perm.mean()),
                "strict_agreement_permutation_p_ge": float((perm >= strict).mean()),
                "strict_agreement_support_ge10": strict_agreement_count(d[:, big]), "n_classes_support_ge10": int(big.sum()),
                **corr, "mean_pearson": float(np.mean([v for k, v in corr.items() if k.startswith("pearson")]))})
            for k, c in enumerate(present):
                c = int(c)
                per_class_cats[c].append(cats[k])
                per_class_means[c].append(float(d[:, k].mean()))
                class_rows.append({"horizon_s": h, "window_s": w, "action_id": c, "action_name": names[c],
                                   "test_support": int(support[c]), "support_bin": support_bin(int(support[c])),
                                   **{f"ordered_recall_seed_{s}": rate[("ordered", s)][c] for s in P.SEEDS},
                                   **{f"shuffled_recall_seed_{s}": rate[("shuffled", s)][c] for s in P.SEEDS},
                                   **{f"diff_seed_{s}": d[i, k] for i, s in enumerate(P.SEEDS)},
                                   "mean_difference": float(d[:, k].mean()), "sd_across_seeds": float(d[:, k].std(ddof=1)),
                                   "sign_category": cats[k], "reproducible": cats[k] in ("all_positive", "all_negative"),
                                   "contribution_to_class_mean_difference": float(d[:, k].mean()) / len(present)})
    summary_rows = [{"action_id": c, "action_name": names[c], "test_support": int(support[c]),
                     "support_bin": support_bin(int(support[c])),
                     **summarise_class(per_class_cats[c], per_class_means[c], int(support[c]))}
                    for c in sorted(per_class_cats, key=lambda c: (-support[c], c))]

    P.write_csv(P.OUT / "expB_per_class_order_effects.csv", class_rows)
    P.write_csv(P.OUT / "expB_class_seed_stability.csv", cond_rows)
    P.write_csv(P.OUT / "expB_class_order_summary.csv", summary_rows)
    figure(class_rows, cond_rows, summary_rows)

    checks = [(f"per-class differences average to the M09 class-mean difference (max |diff| {worst_identity:.2g})", worst_identity < 1e-12),
              (f"seed-mean per-class recall matches team #14 table for ordered and shuffled (max |diff| {worst_team:.2g})", worst_team < 1e-12),
              ("all 60 classes reported for all 16 conditions", len(class_rows) == 960 and len(summary_rows) == 60)]
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    for r in cond_rows:
        print(f"  h={r['horizon_s']:<4} W={r['window_s']:<3} diff {r['class_mean_difference']:+.4f} | ordered-higher "
              f"{r['classes_reproducible_ordered_higher']:2d} shuffled-higher {r['classes_reproducible_shuffled_higher']:2d} "
              f"opposite {r['classes_opposite_signs']:2d} | strict {r['strict_agreement']:2d} vs perm {r['strict_agreement_permutation_mean']:.1f} "
              f"(p>= {r['strict_agreement_permutation_p_ge']:.3f}) | mean r {r['mean_pearson']:+.2f}")
    for r in summary_rows:
        if r["representative_rule"]:
            print(f"  representative: {r['action_name']} (n={r['test_support']}): {r['representative_rule']} "
                  f"[{r['conditions_reproducible_ordered_higher']} pos / {r['conditions_reproducible_shuffled_higher']} neg]")
    return 0 if all(ok for _, ok in checks) else 1


def figure(class_rows, cond_rows, summary_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm

    # diverging: orange (shuffled higher) - neutral grey - blue (ordered higher); validated slots 1-2
    cmap = LinearSegmentedColormap.from_list("div", ["#f47230", "#f2f2f2", "#257de0"])
    conds = [(h, w) for h in P.HORIZONS for w in P.WINDOWS]
    classes = [r["action_id"] for r in summary_rows]          # ordered by test support
    grid = np.zeros((len(classes), len(conds)))
    strict = np.zeros_like(grid, dtype=bool)
    lookup = {(r["horizon_s"], r["window_s"], r["action_id"]): r for r in class_rows}
    for i, c in enumerate(classes):
        for j, (h, w) in enumerate(conds):
            r = lookup[(h, w, c)]
            grid[i, j], strict[i, j] = r["mean_difference"], r["reproducible"]
    lim = float(np.abs(grid).max())

    fig = plt.figure(figsize=(14, 15))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[1, 0.0001], wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    im = ax.imshow(grid, aspect="auto", cmap=cmap, norm=TwoSlopeNorm(0, -lim, lim), interpolation="nearest")
    ys, xs = np.where(strict)
    ax.scatter(xs, ys, s=10, c="#191919", marker="o", label="all 3 seeds agree in sign (nonzero)")
    ax.set_yticks(range(len(classes)), [f"{r['action_name']} ({r['test_support']})" for r in summary_rows], fontsize=6.5)
    ax.set_xticks(range(len(conds)), [f"{w:g}" for _, w in conds], fontsize=8)
    for k, h in enumerate(P.HORIZONS):
        ax.text(k * 4 + 1.5, -1.2, f"τa = {h:g} s", ha="center", fontsize=9)
        if k:
            ax.axvline(k * 4 - 0.5, color="white", lw=2)
    ax.set_xlabel("history window W (s), grouped by anticipation horizon")
    ax.set_title("(a) Seed-mean per-class Top-5 recall, ordered minus shuffled\nrows: 60 test classes, by test support (n)",
                 fontsize=10, pad=24)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("ordered − shuffled (blue: ordered higher; orange: shuffled higher)", fontsize=8)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=8)

    ax2 = fig.add_subplot(gs[0, 1])
    y = np.arange(len(cond_rows))
    pos = [r["classes_reproducible_ordered_higher"] for r in cond_rows]
    neg = [r["classes_reproducible_shuffled_higher"] for r in cond_rows]
    ref = [r["strict_agreement_permutation_mean"] for r in cond_rows]
    ax2.barh(y - 0.2, pos, height=0.38, color="#257de0", label="classes: ordered higher in all 3 seeds")
    ax2.barh(y + 0.2, neg, height=0.38, color="#f47230", label="classes: shuffled higher in all 3 seeds")
    ax2.scatter(ref, y, marker="|", s=140, color="#191919", label="permutation reference for the TOTAL (ordered + shuffled higher)")
    for k in range(len(y)):
        ax2.text(max(pos[k], neg[k], ref[k]) + 0.4, y[k], f"{pos[k]} + {neg[k]} = {pos[k] + neg[k]}  (ref {ref[k]:.1f})",
                 va="center", fontsize=7.5, color="#191919")
    ax2.set_yticks(y, [f"τa {r['horizon_s']:g}, W {r['window_s']:g}" for r in cond_rows], fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlabel("number of classes (of 60)")
    ax2.set_xlim(0, 21)
    ax2.set_title("(b) Reproducible class effects per condition", fontsize=10, pad=24)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.04), frameon=False, fontsize=8)
    ax2.spines[["top", "right"]].set_visible(False)
    ax2.grid(axis="x", color="#eeeeee", lw=0.8)
    fig.text(0.5, 0.075, "Ordered LSTM minus shuffled LSTM, test split, saved float16 predictions. Exploratory. The shuffle "
             "also moves the most recent frame, so effects reflect order plus final-frame recency. Rare-class recall moves "
             "in steps of 1/n.", ha="center", fontsize=8.5, color="#666666")
    P.save_figure(fig, "expB_class_order_sensitivity.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
