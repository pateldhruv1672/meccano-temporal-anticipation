"""M12: exploratory diminishing-returns analysis for hypothesis H2 (HARITHA-04).

H2: "More past frames will help initially, but the benefit will diminish as older information is added."

NOT pre-registered. The contrast below was defined after the original Experiment A test results had
been seen, so every result here is exploratory.

Definitions, per split, horizon tau and seed s, with m_W = class-mean Top-5 recall of the ordered LSTM:
    adjacent gains   g1 = m_1 - m_0.5,   g2 = m_2 - m_1,   g3 = m_4 - m_2
    contrast         D  = g1 - g3        (first doubling minus last doubling)
    per-second gains g1 / 0.5,  g2 / 1,  g3 / 2
    monotone         m_0.5 <= m_1 <= m_2 <= m_4
    strictly diminishing steps   g1 > g2 > g3
D > 0 means the first doubling of history gained more than the last; D < 0 means the last gained more.

Why compare doublings: the windows 0.5/1/2/4 s (2/4/8/16 frames) are equally spaced on log2(W), so each
step is one doubling. D compares like with like on that scale. On a linear seconds scale the steps add
0.5, 1 and 2 s, so equal gains per doubling already mean diminishing gains per added second. Both
readings are reported; the doubling contrast is the stricter one.

Uncertainty, all descriptive:
  * seed level: mean and sample SD of D over the 3 seeds, and an exact sign-flip enumeration
    (2^3 = 8 equally likely sign patterns under symmetry; the smallest attainable one-sided p is 1/8);
  * sample level: paired bootstrap with the M05/M09 protocol (default_rng(0), 2,000 replicates of all
    rows, the same rows for every window and seed). It resamples samples, not videos, so it may
    understate uncertainty. Validation uses its own 976 rows and is the checkpoint-selection set.

Writes results/h2_diminishing_returns.csv, results/h2_seed_contrasts.csv, figures/h2_diminishing_returns.png.
    .venv/bin/python -I -B contributions/haritha/verify/hypothesis_h2.py
"""

from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402
from verify.experiment_b import RESAMPLES, CI, BOOT_SEED, bootstrap_seed_means, sample_sd  # noqa: E402

SPLITS = ("test", "validation")
SPLIT_KEY = {"test": "test", "validation": "val"}


# ---------------------------------------------------------------- pure helpers (unit-tested)
def step_gains(m: dict) -> tuple[float, float, float]:
    """(g1, g2, g3) from {window: score} with windows 0.5, 1, 2, 4."""
    return m[1.0] - m[0.5], m[2.0] - m[1.0], m[4.0] - m[2.0]


def contrast(gains) -> float:
    """D = first-step gain minus last-step gain."""
    return gains[0] - gains[-1]


def is_monotone(m: dict) -> bool:
    """Non-decreasing over 0.5 <= 1 <= 2 <= 4."""
    v = [m[w] for w in (0.5, 1.0, 2.0, 4.0)]
    return all(a <= b for a, b in zip(v, v[1:]))


def strictly_diminishing(gains) -> bool:
    return gains[0] > gains[1] > gains[2]


def sign_flip_reference(values) -> dict:
    """Exact enumeration of all sign patterns of the per-seed values (assumes symmetry around 0).

    Returns the number of patterns, how many give a mean >= observed (one-sided), how many give
    |mean| >= |observed| (two-sided), the corresponding proportions and the smallest attainable p.
    """
    v = np.asarray(values, dtype=np.float64)
    obs = v.mean()
    means = np.array([(v * np.array(signs)).mean() for signs in itertools.product((1, -1), repeat=len(v))])
    eps = 1e-15
    ge = int((means >= obs - eps).sum())
    ge_abs = int((np.abs(means) >= abs(obs) - eps).sum())
    n = len(means)
    return {"patterns": n, "patterns_mean_ge_observed": ge, "one_sided_proportion": ge / n,
            "patterns_abs_mean_ge_observed": ge_abs, "two_sided_proportion": ge_abs / n,
            "smallest_attainable_one_sided": 1 / n}


# ---------------------------------------------------------------- analysis
def main() -> int:
    m05 = {(float(r["window_s"]), float(r["horizon_s"]), int(r["seed"]), r["split"]): float(r["cm_top5_recall"])
           for r in P.read_csv(P.OUT / "expA_per_run_verification.csv") if r["model"] == "lstm"}
    seed_rows, cond_rows = [], []
    lo_q, hi_q = (1 - CI) / 2, 1 - (1 - CI) / 2
    recon_bad = 0
    for split in SPLITS:
        key = SPLIT_KEY[split]
        y = P.labels(key)
        rng = np.random.default_rng(BOOT_SEED)
        draws = np.stack([rng.integers(0, len(y), len(y)) for _ in range(RESAMPLES)])
        for h in P.HORIZONS:
            score = {(w, s): P.class_mean(P.hits(P.run_id("lstm", w, h, s), key), y) for w in P.WINDOWS for s in P.SEEDS}
            recon_bad += sum(score[(w, s)] != m05[(w, h, s, key)] for w in P.WINDOWS for s in P.SEEDS)
            per_seed = []
            for s in P.SEEDS:
                m = {w: score[(w, s)] for w in P.WINDOWS}
                g = step_gains(m)
                per_seed.append(g)
                seed_rows.append({"split": split, "horizon_s": h, "seed": s, **{f"w{w:g}": m[w] for w in P.WINDOWS},
                                  "g1_0.5_to_1": g[0], "g2_1_to_2": g[1], "g3_2_to_4": g[2], "contrast_D": contrast(g),
                                  "per_second_g1": g[0] / 0.5, "per_second_g2": g[1] / 1.0, "per_second_g3": g[2] / 2.0,
                                  "monotone": is_monotone(m), "strictly_diminishing_steps": strictly_diminishing(g)})
            gs = np.array(per_seed)
            d = gs[:, 0] - gs[:, 2]
            boot = {w: bootstrap_seed_means([P.hits(P.run_id("lstm", w, h, s), key).astype(float) for s in P.SEEDS],
                                            y, draws, P.N_CLASSES) for w in P.WINDOWS}
            bg = np.stack([boot[1.0] - boot[0.5], boot[2.0] - boot[1.0], boot[4.0] - boot[2.0]], axis=1)
            bd = bg[:, 0] - bg[:, 2]
            mean_m = {w: float(np.mean([score[(w, s)] for s in P.SEEDS])) for w in P.WINDOWS}
            mg = step_gains(mean_m)
            sf = sign_flip_reference(d)
            row = {"split": split, "horizon_s": h, **{f"mean_w{w:g}": mean_m[w] for w in P.WINDOWS}}
            for i, name in enumerate(("g1_0.5_to_1", "g2_1_to_2", "g3_2_to_4")):
                lo, hi = np.quantile(bg[:, i], [lo_q, hi_q])
                row.update({f"{name}_mean": float(gs[:, i].mean()), f"{name}_sd": sample_sd(gs[:, i]),
                            f"{name}_ci_low": float(lo), f"{name}_ci_high": float(hi)})
            lo, hi = np.quantile(bd, [lo_q, hi_q])
            row.update({"contrast_D_mean": float(d.mean()), "contrast_D_sd": sample_sd(d),
                        "contrast_D_ci_low": float(lo), "contrast_D_ci_high": float(hi),
                        "contrast_D_ci_direction": "above_zero" if lo > 0 else ("below_zero" if hi < 0 else "contains_zero"),
                        "seeds_D_positive": int((d > 0).sum()), "seeds_D_negative": int((d < 0).sum()),
                        "sign_flip_patterns": sf["patterns"], "sign_flip_one_sided_proportion": sf["one_sided_proportion"],
                        "sign_flip_two_sided_proportion": sf["two_sided_proportion"],
                        "sign_flip_smallest_attainable": sf["smallest_attainable_one_sided"],
                        "per_second_g1_mean": mg[0] / 0.5, "per_second_g2_mean": mg[1] / 1.0, "per_second_g3_mean": mg[2] / 2.0,
                        "seed_mean_curve_monotone": is_monotone(mean_m),
                        "seeds_monotone": sum(r["monotone"] for r in seed_rows[-3:]),
                        "seeds_strictly_diminishing_steps": sum(r["strictly_diminishing_steps"] for r in seed_rows[-3:]),
                        "contrast_of_seed_means_equals_mean_contrast": abs(contrast(mg) - float(d.mean())) < 1e-12})
            cond_rows.append(row)

    P.write_csv(P.OUT / "h2_seed_contrasts.csv", seed_rows)
    P.write_csv(P.OUT / "h2_diminishing_returns.csv", cond_rows)
    figure(seed_rows, cond_rows)
    checks = [(f"all window scores reconcile with M05 per-run values ({recon_bad} mismatches over 96)", recon_bad == 0),
              ("D of seed-mean curve equals mean of per-seed D", all(r["contrast_of_seed_means_equals_mean_contrast"] for r in cond_rows))]
    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    for r in cond_rows:
        print(f"  {r['split']:10s} h={r['horizon_s']:<4} g1 {r['g1_0.5_to_1_mean']:+.4f} g2 {r['g2_1_to_2_mean']:+.4f} "
              f"g3 {r['g3_2_to_4_mean']:+.4f} | D {r['contrast_D_mean']:+.4f} (SD {r['contrast_D_sd']:.4f}; seeds +{r['seeds_D_positive']}/-{r['seeds_D_negative']}; "
              f"CI [{r['contrast_D_ci_low']:+.4f}, {r['contrast_D_ci_high']:+.4f}]; sign-flip 1-sided {r['sign_flip_one_sided_proportion']:.3f}) "
              f"| monotone mean {r['seed_mean_curve_monotone']} seeds {r['seeds_monotone']}/3, diminishing seeds {r['seeds_strictly_diminishing_steps']}/3")
    return 0 if all(ok for _, ok in checks) else 1


def figure(seed_rows, cond_rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    split_style = {"test": ("#257de0", "o"), "validation": ("#f47230", "s")}   # validated slots 1-2
    steps = (("g1_0.5_to_1", "g1"), ("g2_1_to_2", "g2"), ("g3_2_to_4", "g3"))
    fig, axes = plt.subplots(1, 3, figsize=(17, 5), gridspec_kw={"width_ratios": [1.5, 1, 1]})

    ax = axes[0]
    for k, h in enumerate(P.HORIZONS):
        r = next(c for c in cond_rows if c["split"] == "test" and c["horizon_s"] == h)
        for j, (name, label) in enumerate(steps):
            x = k * 4 + j
            ax.errorbar(x, r[f"{name}_mean"], yerr=[[r[f"{name}_mean"] - r[f"{name}_ci_low"]], [r[f"{name}_ci_high"] - r[f"{name}_mean"]]],
                        fmt="D", color="#191919", ms=5, capsize=3, lw=1.2, zorder=4,
                        label="mean, 95% paired bootstrap CI" if (k == 0 and j == 0) else None)
            vals = [s[name] for s in seed_rows if s["split"] == "test" and s["horizon_s"] == h]
            ax.scatter([x + 0.22] * 3, vals, color="#257de0", s=16, alpha=0.8, zorder=3,
                       label="individual seeds" if (k == 0 and j == 0) else None)
        ax.text(k * 4 + 1, -0.105, f"τa = {h:g} s", transform=ax.get_xaxis_transform(), ha="center", fontsize=9)
    ax.set_xticks([k * 4 + j for k in range(4) for j in range(3)], [lbl for _ in range(4) for _, lbl in steps], fontsize=8.5)
    ax.set_xlabel("g1: 0.5→1 s    g2: 1→2 s    g3: 2→4 s", labelpad=20, fontsize=9)
    ax.axhline(0, color="#999999", lw=0.8)
    ax.set_ylabel("gain in class-mean Top-5 recall")
    ax.set_title("(a) Test: gain from each doubling of history", fontsize=10)
    ax.legend(frameon=False, fontsize=8, loc="upper right")

    for ax, split in zip(axes[1:], SPLITS):
        color, marker = split_style[split]
        for k, h in enumerate(P.HORIZONS):
            r = next(c for c in cond_rows if c["split"] == split and c["horizon_s"] == h)
            ax.errorbar(k, r["contrast_D_mean"], yerr=[[r["contrast_D_mean"] - r["contrast_D_ci_low"]],
                                                      [r["contrast_D_ci_high"] - r["contrast_D_mean"]]],
                        fmt=marker, color=color, ms=7, capsize=4, lw=1.4, zorder=4,
                        label="mean D, 95% paired bootstrap CI" if k == 0 else None)
            vals = [s["contrast_D"] for s in seed_rows if s["split"] == split and s["horizon_s"] == h]
            ax.scatter([k + 0.2] * 3, vals, color=color, s=18, alpha=0.6, marker=marker, zorder=3,
                       label="individual seeds" if k == 0 else None)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(range(4), [f"τa = {h:g} s" for h in P.HORIZONS], fontsize=8.5)
        ax.set_ylabel("D = gain(0.5→1 s) − gain(2→4 s)")
        title = "(b) Test: diminishing-returns contrast D" if split == "test" else \
            "(c) Validation (checkpoint-selection set): D"
        ax.set_title(title, fontsize=10)
        ax.text(0.02, 0.97, "D > 0: first doubling gains more\nD < 0: last doubling gains more", transform=ax.transAxes,
                va="top", fontsize=7.5, color="#666666")
        ax.legend(frameon=False, fontsize=8, loc="lower right")
    ylim = (min(a.get_ylim()[0] for a in axes[1:]), max(a.get_ylim()[1] for a in axes[1:]))
    for a in axes[1:]:
        a.set_ylim(ylim)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
        a.grid(axis="y", color="#eeeeee", lw=0.8)
    fig.text(0.5, -0.06, "Ordered LSTM, saved float16 predictions, 3 seeds. Exploratory and not pre-registered: the contrast was "
             "defined after the test results were seen. Bootstrap resamples samples, not videos (7 test / 2 validation videos), "
             "and may understate uncertainty.", ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout()
    P.save_figure(fig, "h2_diminishing_returns.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
