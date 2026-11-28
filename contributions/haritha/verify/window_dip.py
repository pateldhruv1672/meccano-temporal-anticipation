"""M07: the 2 s history-window dip and the seed consistency of its class-level changes (HARITHA-02).

Exploratory: the dip was first observed on test, and this analysis was designed afterwards.
Every quantity is from the ordered-LSTM test predictions. The comparisons are W2 - W1 and W2 - W4,
always "the 2 s window minus a neighbour", so negative means the 2 s window is lower.

The team's error analysis (#14, results/error_analysis_window_dip.csv) already reports seed-averaged
per-class differences and training-frequency groups. This module does not repeat that. It adds:
  * per-seed dip size and direction, with the verified pooled-SD and bootstrap evidence (M05);
  * whether per-class changes agree ACROSS SEEDS: correlations, strict sign agreement and a
    permutation reference for agreement expected without any class-level consistency;
  * how that stability depends on TEST support (recall granularity is 1/support).
The team's seed-averaged values are used only as a reconciliation target.

Writes results/window_dip_seed_analysis.csv, results/window_dip_class_stability.csv,
results/window_dip_support_bins.csv and figures/window_dip_seed_stability.png.
    .venv/bin/python -I -B contributions/haritha/verify/window_dip.py
"""

from __future__ import annotations

import sys
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402

COMPARISONS = {"W2-W1": 1.0, "W2-W4": 4.0}          # neighbour window for each comparison
SUPPORT_BINS = ((2, 4), (5, 9), (10, 29), (30, 99), (100, 10**6))
PERMUTATIONS = 2000
PERM_SEED = 0


# ---------------------------------------------------------------- pure helpers (unit-tested)
def sign_category(values) -> str:
    """Sign pattern of one class's change across seeds.

    all_negative / all_positive: every seed nonzero with the same sign (strict agreement);
    all_zero: no seed changed; zero_and_one_sign: some zeros, the nonzero ones agree;
    opposite_signs: at least one positive and one negative seed.
    """
    v = np.asarray(values, dtype=np.float64)
    pos, neg = (v > 0).sum(), (v < 0).sum()
    if pos and neg:
        return "opposite_signs"
    if pos == len(v):
        return "all_positive"
    if neg == len(v):
        return "all_negative"
    if pos == 0 and neg == 0:
        return "all_zero"
    return "zero_and_one_sign"


def strict_agreement_count(matrix: np.ndarray) -> int:
    """Number of columns (classes) whose rows (seeds) are all nonzero with one sign."""
    m = np.asarray(matrix)
    return int(((m > 0).all(axis=0) | (m < 0).all(axis=0)).sum())


def permutation_agreement(matrix: np.ndarray, n_perm: int, seed: int) -> np.ndarray:
    """Strict-agreement counts after independently permuting classes within each seed row.

    This keeps each seed's own distribution of changes, but breaks any link between the
    same class across seeds: the agreement expected if class-level changes were unrelated
    across seeds.
    """
    rng = np.random.default_rng(seed)
    m = np.asarray(matrix)
    out = np.empty(n_perm, dtype=np.int64)
    for i in range(n_perm):
        out[i] = strict_agreement_count(np.stack([row[rng.permutation(m.shape[1])] for row in m]))
    return out


def pairwise_correlations(matrix: np.ndarray) -> dict[str, float]:
    """Pearson and Spearman correlations between every pair of seed rows."""
    out = {}
    for i, j in combinations(range(matrix.shape[0]), 2):
        out[f"pearson_s{i}_s{j}"] = float(np.corrcoef(matrix[i], matrix[j])[0, 1])
        out[f"spearman_s{i}_s{j}"] = float(spearmanr(matrix[i], matrix[j]).statistic)
    return out


def support_bin(n: int) -> str:
    for lo, hi in SUPPORT_BINS:
        if lo <= n <= hi:
            return f"{lo}-{hi}" if hi < 10**6 else f">={lo}"
    raise ValueError(n)


# ---------------------------------------------------------------- analysis
def per_class_changes(y: np.ndarray) -> dict:
    """{(horizon, comparison): (3 x C) per-class Top-5 recall change, NaN for absent classes}."""
    out = {}
    for h in P.HORIZONS:
        rate = {(w, s): P.per_class_rate(P.hits(P.run_id("lstm", w, h, s), "test"), y) for w in P.WINDOWS for s in P.SEEDS}
        for name, nb in COMPARISONS.items():
            out[(h, name)] = np.stack([rate[(2.0, s)] - rate[(nb, s)] for s in P.SEEDS])
    return out


def main() -> int:
    y = P.labels("test")
    support = np.bincount(y, minlength=P.N_CLASSES)
    present = np.where(support > 0)[0]
    names = {int(r["action_id"]): r["action"] for r in P.read_csv(P.RESULTS / "audit" / "class_counts.csv")}
    cm = {(w, h, s): P.class_mean(P.hits(P.run_id("lstm", w, h, s), "test"), y)
          for w in P.WINDOWS for h in P.HORIZONS for s in P.SEEDS}
    pairs = {(float(r["horizon_s"]), float(r["from_s"]), float(r["to_s"])): r
             for r in P.read_csv(P.OUT / "expA_pairwise_verification.csv")}
    changes = per_class_changes(y)
    checks = []

    # reconciliation 1: M05 class means; reconciliation 2: team's seed-averaged per-class differences
    m05 = {(float(r["window_s"]), float(r["horizon_s"]), int(r["seed"])): float(r["cm_top5_recall"])
           for r in P.read_csv(P.OUT / "expA_per_run_verification.csv") if r["model"] == "lstm" and r["split"] == "test"}
    checks.append(("class means equal M05 values", all(cm[k] == m05[k] for k in cm)))
    team = {(float(r["horizon_s"]), int(r["action_id"])): r for r in P.read_csv(P.RESULTS / "error_analysis_window_dip.csv")}
    team_diff = max(abs(changes[(h, n)][:, c].mean() - float(team[(h, c)]["w2_minus_w1" if n == "W2-W1" else "w2_minus_w4"]))
                    for h in P.HORIZONS for n in COMPARISONS for c in present)
    checks.append((f"seed-mean per-class changes match team #14 table (max |diff| {team_diff:.2g})", team_diff < 1e-12))
    # class-weighted identity: mean over present classes of per-class change = class-mean change
    ident = max(abs(changes[(h, n)][s, present].mean() - (cm[(2.0, h, P.SEEDS[s])] - cm[(nb, h, P.SEEDS[s])]))
                for h in P.HORIZONS for n, nb in COMPARISONS.items() for s in range(len(P.SEEDS)))
    checks.append((f"per-class changes average to the class-mean change (max |diff| {ident:.2g})", ident < 1e-12))

    seed_rows, class_rows, bin_rows = [], [], []
    for h in P.HORIZONS:
        for name, nb in COMPARISONS.items():
            per_seed = np.array([cm[(2.0, h, s)] - cm[(nb, h, s)] for s in P.SEEDS])
            below_both = [cm[(2.0, h, s)] < cm[(1.0, h, s)] and cm[(2.0, h, s)] < cm[(4.0, h, s)] for s in P.SEEDS]
            shorter, longer = min(2.0, nb), max(2.0, nb)
            pr = pairs[(h, shorter, longer)]                      # gain = longer - shorter
            sign = 1.0 if longer == 2.0 else -1.0                 # convert to "W2 minus neighbour"
            ci = sorted((sign * float(pr["ci_low"]), sign * float(pr["ci_high"])))
            m = changes[(h, name)][:, present]
            cats = [sign_category(m[:, i]) for i in range(m.shape[1])]
            perm = permutation_agreement(m, PERMUTATIONS, PERM_SEED)
            big = support[present] >= 10
            seed_rows.append({
                "horizon_s": h, "comparison": name,
                **{f"change_seed_{s}": per_seed[i] for i, s in enumerate(P.SEEDS)},
                "mean_change": per_seed.mean(), "sample_sd": per_seed.std(ddof=1),
                "seeds_negative": int((per_seed < 0).sum()), "seeds_positive": int((per_seed > 0).sum()),
                "w2_below_both_neighbours_seeds": int(sum(below_both)),
                "pooled_seed_sd": float(pr["pooled_seed_sd"]),
                "abs_mean_exceeds_pooled_sd": abs(per_seed.mean()) > float(pr["pooled_seed_sd"]),
                "bootstrap_ci_low": ci[0], "bootstrap_ci_high": ci[1],
                "n_classes": len(present),
                **pairwise_correlations(m),
                "classes_all_negative": cats.count("all_negative"), "classes_all_positive": cats.count("all_positive"),
                "classes_all_zero": cats.count("all_zero"), "classes_zero_and_one_sign": cats.count("zero_and_one_sign"),
                "classes_opposite_signs": cats.count("opposite_signs"),
                "strict_agreement": strict_agreement_count(m),
                "strict_agreement_permutation_mean": float(perm.mean()),
                "strict_agreement_permutation_p_ge": float((perm >= strict_agreement_count(m)).mean()),
                "strict_agreement_support_ge10": strict_agreement_count(m[:, big]), "n_classes_support_ge10": int(big.sum()),
                **{k + "_support_ge10": v for k, v in pairwise_correlations(m[:, big]).items() if k.startswith("pearson")},
                "mean_change_from_support_lt5_classes": float(m[:, support[present] < 5].mean(axis=0).sum() / len(present)),
                "mean_change_from_support_ge5_classes": float(m[:, support[present] >= 5].mean(axis=0).sum() / len(present)),
            })
            for i, c in enumerate(present):
                d = m[:, i]
                class_rows.append({"horizon_s": h, "comparison": name, "action_id": int(c), "action_name": names[int(c)],
                                   "test_support": int(support[c]), "support_bin": support_bin(int(support[c])),
                                   "recall_step": 1 / support[c],
                                   **{f"change_seed_{s}": d[k] for k, s in enumerate(P.SEEDS)},
                                   "mean_change": d.mean(), "sd_across_seeds": d.std(ddof=1),
                                   "sign_category": cats[i], "strict_agreement": cats[i] in ("all_negative", "all_positive"),
                                   "contribution_to_class_mean_change": d.mean() / len(present)})
            for lo, hi in SUPPORT_BINS:
                sel = (support[present] >= lo) & (support[present] <= hi)
                if not sel.any():
                    continue
                sub = m[:, sel]
                bin_rows.append({"horizon_s": h, "comparison": name, "support_bin": support_bin(lo), "n_classes": int(sel.sum()),
                                 "mean_abs_change": float(np.abs(sub).mean()),
                                 "mean_sd_across_seeds": float(sub.std(axis=0, ddof=1).mean()),
                                 "strict_agreement": strict_agreement_count(sub),
                                 "strict_agreement_rate": strict_agreement_count(sub) / int(sel.sum()),
                                 "contribution_to_class_mean_change": float(sub.mean(axis=0).sum() / len(present))})

    P.write_csv(P.OUT / "window_dip_seed_analysis.csv", seed_rows)
    P.write_csv(P.OUT / "window_dip_class_stability.csv", class_rows)
    P.write_csv(P.OUT / "window_dip_support_bins.csv", bin_rows)
    figure(seed_rows, changes, present, support)
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    for r in seed_rows:
        print(f"  h={r['horizon_s']:<4} {r['comparison']}: seeds " + " ".join(f"{r[f'change_seed_{s}']:+.4f}" for s in P.SEEDS)
              + f" mean {r['mean_change']:+.4f} SD {r['sample_sd']:.4f} | r(pearson) "
              + " ".join(f"{r[k]:+.2f}" for k in ("pearson_s0_s1", "pearson_s0_s2", "pearson_s1_s2"))
              + f" | strict {r['strict_agreement']}/60 (perm mean {r['strict_agreement_permutation_mean']:.1f}, "
              f"p>= {r['strict_agreement_permutation_p_ge']:.3f}) opposite {r['classes_opposite_signs']}")
    return 0 if all(ok for _, ok in checks) else 1


def _two_level_ticks(ax, xpos) -> None:
    """Comparison labels on the ticks, horizon labels centred under each pair."""
    ax.set_xticks(list(xpos.values()), ["W1" if c == "W2-W1" else "W4" for _, c in xpos], fontsize=8.5)
    for h in P.HORIZONS:
        xs = [x for (hh, _), x in xpos.items() if hh == h]
        ax.text(np.mean(xs), -0.09, f"τa = {h:g} s", transform=ax.get_xaxis_transform(), ha="center", va="top", fontsize=8.5)
    ax.set_xlabel("neighbouring window compared with W = 2 s", labelpad=22)


def figure(seed_rows, changes, present, support) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed_style = {0: ("#257de0", "o"), 1: ("#f47230", "s"), 2: ("#00b894", "^")}   # validated slots 1-3
    fig, axes = plt.subplots(1, 3, figsize=(17, 5.2), gridspec_kw={"width_ratios": [1, 1.7, 1]})

    # (a) per-seed dip size
    ax = axes[0]
    xpos = {}
    for k, r in enumerate(seed_rows):
        x = k + (k // 2) * 0.6
        xpos[(r["horizon_s"], r["comparison"])] = x
        for i, s in enumerate(P.SEEDS):
            color, marker = seed_style[s]
            ax.scatter(x + (i - 1) * 0.16, r[f"change_seed_{s}"], color=color, marker=marker, s=40, zorder=3,
                       edgecolor="white", linewidth=0.8, label=f"seed {s}" if k == 0 else None)
        ax.plot([x - 0.3, x + 0.3], [r["mean_change"]] * 2, color="#191919", lw=2, zorder=4,
                label="mean of 3 seeds" if k == 0 else None)
    ax.axhline(0, color="#999999", lw=0.8)
    _two_level_ticks(ax, xpos)
    ax.set_ylabel("change in class-mean Top-5 recall")
    ax.set_title("(a) W = 2 s minus a neighbouring window, per seed", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=4)

    # (b) per-class W2 - W1 at the horizon with the clearest mean dip (0.5 s)
    ax = axes[1]
    m = changes[(0.5, "W2-W1")][:, present]
    order = np.argsort(m.mean(axis=0), kind="stable")
    xs = np.arange(len(order))
    for i, s in enumerate(P.SEEDS):
        color, marker = seed_style[s]
        ax.scatter(xs, m[i, order], color=color, marker=marker, s=16, alpha=0.85, label=f"seed {s}", zorder=3)
    ax.plot(xs, m.mean(axis=0)[order], color="#191919", lw=1.5, label="mean of 3 seeds", zorder=4)
    small = support[present][order] < 5
    ax.scatter(xs[small], np.full(small.sum(), m.min() - 0.06), marker="|", color="#666666", s=40,
               label="class with < 5 test samples")
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_xlabel("60 test classes, sorted by mean change")
    ax.set_ylabel("per-class Top-5 recall change (W2 - W1)")
    ax.set_title("(b) τa = 0.5 s: per-class changes for each seed", fontsize=10)
    ax.set_ylim(-0.55, 0.48)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.set_xticks([])

    # (c) cross-seed correlation of class-level changes
    ax = axes[2]
    for k, r in enumerate(seed_rows):
        x = xpos[(r["horizon_s"], r["comparison"])]
        vals = [r[f"pearson_s{i}_s{j}"] for i, j in combinations(range(3), 2)]
        ax.scatter([x] * 3, vals, color="#257de0", s=30, zorder=3, edgecolor="white", linewidth=0.8,
                   label="seed pair (Pearson r over 60 classes)" if k == 0 else None)
        ax.plot([x - 0.3, x + 0.3], [np.mean(vals)] * 2, color="#191919", lw=2, label="mean of 3 pairs" if k == 0 else None)
    ax.axhline(0, color="#999999", lw=0.8)
    _two_level_ticks(ax, xpos)
    ax.set_ylim(-1, 1)
    ax.set_ylabel("correlation between seeds")
    ax.set_title("(c) Do class-level changes repeat across seeds?", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="lower center", bbox_to_anchor=(0.5, 1.06), ncol=2)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#e6e6e6", lw=0.8)
    fig.text(0.5, -0.07, "Ordered LSTM, test split, saved float16 predictions. Exploratory: designed after the test dip was "
             "observed. Three seeds per condition; per-class recall moves in steps of 1/support, and 10 classes have fewer "
             "than 5 test samples.", ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout()
    P.save_figure(fig, "window_dip_seed_stability.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
