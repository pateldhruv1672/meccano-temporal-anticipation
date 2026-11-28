"""Independent verification of Experiment B (ordered vs shuffled frames), HARITHA-03 / M09.

Every number is recomputed from the saved float16 predictions with verify/metrics.py. The team's
tables are read only to compare against afterwards; they are never used as inputs.

Inputs (read-only): 48 ordered + 48 shuffled LSTM runs and the 12 single-frame runs (single frame
only for the reference columns of expB_order.csv), configs/experiments.yaml, results/hparams.json.
Comparison targets (read-only): results/expB_order.csv, results/summary.csv, B rows of
results/seed_statistics.csv and results/bootstrap_reliability.csv, results/metric_provenance.csv,
results/runs/*.json.

Outputs (contributions/haritha/results/):
    expB_per_run_verification.csv  96 LSTM runs x 2 splits: metrics, record values, configuration, ties
    expB_verification.csv          16 matched conditions: per-seed differences, pooled SD, bootstrap CI;
                                   plus condition statistics for every order/split/metric
    expB_agreement_summary.csv     agreement counts per comparison source
    expB_discrepancies.csv         every comparison that is not bit-exact, classified
    figures/expB_independent_comparison.png

    .venv/bin/python -I -B contributions/haritha/verify/experiment_b.py
"""

from __future__ import annotations

import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402
from verify.metrics import evaluate  # noqa: E402

CFG = yaml.safe_load((P.REPO_ROOT / "configs" / "experiments.yaml").read_text())
HPARAMS = json.loads((P.RESULTS / "hparams.json").read_text())
CONFIG_SHA = hashlib.sha256((P.REPO_ROOT / "configs" / "experiments.yaml").read_bytes()).hexdigest()
RESAMPLES, CI = int(CFG["eval"]["bootstrap_resamples"]), float(CFG["eval"]["ci"])
BOOT_SEED = 0                    # rng_seed default of compare() in notebook 02, cell 32
METRICS = ("cm_top5_recall", "cm_top1_recall", "top1_acc", "top5_acc")
ORDERS = ("ordered", "shuffled")
TOL = 1e-12


# ---------------------------------------------------------------- pure helpers (unit-tested)
def sample_sd(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(math.sqrt(((v - v.mean()) ** 2).sum() / (len(v) - 1)))


def pooled_sd(a, b) -> float:
    """Pre-declared threshold: sqrt((SD_a^2 + SD_b^2) / 2), sample SDs."""
    return math.sqrt((sample_sd(a) ** 2 + sample_sd(b) ** 2) / 2)


def class_mean_from_hits(hits: np.ndarray, labels: np.ndarray, n_classes: int) -> float:
    support = np.bincount(labels, minlength=n_classes)
    correct = np.bincount(labels, weights=hits, minlength=n_classes)
    present = support > 0
    return float((correct[present] / support[present]).mean())


def bootstrap_seed_means(hit_list: list[np.ndarray], labels: np.ndarray, draws: np.ndarray, n_classes: int) -> np.ndarray:
    """Per replicate: class-mean Top-5 of each seed on the resampled rows, averaged over seeds."""
    out = np.empty(len(draws))
    for i, idx in enumerate(draws):
        yy = labels[idx]
        out[i] = np.mean([class_mean_from_hits(h[idx], yy, n_classes) for h in hit_list])
    return out


def ci_direction(low: float, high: float) -> str:
    return "above_zero" if low > 0 else ("below_zero" if high < 0 else "contains_zero")


def label_ties(probs: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    """Samples whose true class shares the Top-1 or 5th/6th boundary score exactly (see M05)."""
    p = probs.astype(np.float64)
    s = -np.sort(-p, axis=1)
    true = p[np.arange(len(labels)), labels]
    return {"top1": int(((s[:, 0] == s[:, 1]) & (true == s[:, 0])).sum()),
            "top5": int(((s[:, 4] == s[:, 5]) & (true == s[:, 4])).sum())}


# ---------------------------------------------------------------- comparison bookkeeping
class Comparisons:
    def __init__(self):
        self.rows = []

    def add(self, source, key, field, mine, ref):
        if isinstance(mine, (bool, np.bool_)):
            ref_v = str(ref) == "True"
            diff = 0.0 if bool(mine) == ref_v else 1.0
        elif isinstance(mine, str):
            ref_v = str(ref)
            diff = 0.0 if mine == ref_v else 1.0
        else:
            ref_v = float(ref)
            diff = abs(float(mine) - ref_v)
        self.rows.append({"source": source, "key": key, "field": field, "mine": mine, "reference": ref_v,
                          "abs_difference": diff, "exact": diff == 0.0, "within_tol": diff <= TOL})


def main() -> int:
    comp, checks = Comparisons(), []
    provenance = {(r["run_id"], r["split"]): r for r in P.read_csv(P.RESULTS / "metric_provenance.csv")}
    y = {split: P.labels(split) for split in ("val", "test")}

    # ---------------------------------------------------------------- per run
    per_run, score, ties, records = [], {}, {}, {}
    runs = [("lstm", w, h, s, o) for o in ORDERS for w in P.WINDOWS for h in P.HORIZONS for s in P.SEEDS]
    runs += [("single", None, h, s, "ordered") for h in P.HORIZONS for s in P.SEEDS]
    label_ok = True
    for model, w, h, s, order in runs:
        rid = P.run_id(model, w, h, s, order)
        rec = json.loads((P.RESULTS / "runs" / f"{rid}.json").read_text())
        records[rid] = rec
        for split in ("val", "test"):
            probs, labels = P.load(rid, split)
            label_ok &= bool(np.array_equal(labels, y[split]))
            ev = evaluate(probs, labels, n_classes=P.N_CLASSES).scalars()
            score[(model, order, w, h, s, split)] = ev
            if model == "single":
                continue
            ties[(rid, split)] = label_ties(probs, labels)
            row = {"run_id": rid, "order": order, "window_s": w, "horizon_s": h, "seed": s, "split": split,
                   **{m: ev[m] for m in METRICS + ("n_samples", "n_classes")}}
            for m in METRICS:
                row[f"record_float32_{m}"] = rec[f"{split}_{m}"]
                comp.add("run_record_float32", f"{rid}:{split}", m, ev[m], rec[f"{split}_{m}"])
            for m in ("n_samples", "n_classes"):
                comp.add("run_record_float32", f"{rid}:{split}", m, ev[m], rec[f"{split}_{m}"])
            team16 = float(provenance[(rid, split)]["saved_prediction_cm_top5_recall"])
            row["team_saved_float16_cm_top5_recall"] = team16
            comp.add("metric_provenance_float16", f"{rid}:{split}", "cm_top5_recall", ev["cm_top5_recall"], team16)
            row.update({k: rec[k] for k in ("lr", "dropout", "epochs", "best_epoch", "frames", "params", "n_train", "device")})
            row["config_hash_matches"] = rec["env"]["config_sha256"] == CONFIG_SHA
            row["float16_top1_label_ties"], row["float16_top5_label_ties"] = ties[(rid, split)]["top1"], ties[(rid, split)]["top5"]
            per_run.append(row)
    checks.append(("labels identical across all 108 runs used (val and test)", label_ok))

    # ---------------------------------------------------------------- configuration fairness of matched pairs
    fair = True
    for w in P.WINDOWS:
        for h in P.HORIZONS:
            for s in P.SEEDS:
                a, b = records[P.run_id("lstm", w, h, s, "ordered")], records[P.run_id("lstm", w, h, s, "shuffled")]
                fair &= all(a[k] == b[k] for k in ("lr", "dropout", "epochs", "frames", "params", "n_train", "device",
                                                   "model", "window_s", "horizon_s", "seed"))
                fair &= a["env"]["config_sha256"] == b["env"]["config_sha256"] == CONFIG_SHA
                fair &= a["frames"] == int(round(w * P.FRAMES_PER_S))
                fair &= a["lr"] == HPARAMS["lstm"]["lr"] and a["dropout"] == HPARAMS["lstm"]["dropout"]
    checks.append(("all 48 ordered/shuffled pairs share configuration (lr, dropout, epochs, frames, params, "
                   "n_train, device, config hash)", fair))

    # ---------------------------------------------------------------- condition statistics vs summary.csv
    summary = {(r["model"], r["order"], float(r["window"]), float(r["horizon_s"])): r for r in P.read_csv(P.RESULTS / "summary.csv")}
    sfield = {"cm_top5_recall": "cm_top5_mean", "cm_top1_recall": "cm_top1_mean", "top1_acc": "top1_acc_mean", "top5_acc": "top5_acc_mean"}
    cond_rows = []
    for order in ORDERS:
        for w in P.WINDOWS:
            for h in P.HORIZONS:
                for split in ("test", "val"):
                    for m in METRICS:
                        vals = [score[("lstm", order, w, h, s, split)][m] for s in P.SEEDS]
                        cond_rows.append({"order": order, "window_s": w, "horizon_s": h, "split": split, "metric": m,
                                          **{f"seed_{s}": v for s, v in zip(P.SEEDS, vals)}, "mean": float(np.mean(vals)),
                                          "sample_sd": sample_sd(vals), "min": min(vals), "max": max(vals)})
                        if split == "test":
                            ref = summary[("lstm", order, w, h)]
                            key = f"{order}_w{w}_h{h}"
                            comp.add("summary.csv", key, sfield[m], float(np.mean(vals)), ref[sfield[m]])
                            if m == "cm_top5_recall":
                                comp.add("summary.csv", key, "cm_top5_sd", sample_sd(vals), ref["cm_top5_sd"])
                                comp.add("summary.csv", key, "cm_top5_per_seed", " ".join(f"{v:.4f}" for v in vals), ref["cm_top5_per_seed"])

    # ---------------------------------------------------------------- matched comparisons + bootstrap
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.stack([rng.integers(0, len(y["test"]), len(y["test"])) for _ in range(RESAMPLES)])
    expb = {(float(r["horizon_s"]), float(r["window_s"])): r for r in P.read_csv(P.RESULTS / "expB_order.csv")}
    seedstat = {r["comparison_id"]: r for r in P.read_csv(P.RESULTS / "seed_statistics.csv") if r["experiment"] == "B"}
    bootrel = {r["comparison_id"]: r for r in P.read_csv(P.RESULTS / "bootstrap_reliability.csv") if r["experiment"] == "B"}
    lo_q, hi_q = (1 - CI) / 2, 1 - (1 - CI) / 2
    pair_rows = []
    for h in P.HORIZONS:
        single = np.array([score[("single", "ordered", None, h, s, "test")]["cm_top5_recall"] for s in P.SEEDS])
        for w in P.WINDOWS:
            o = np.array([score[("lstm", "ordered", w, h, s, "test")]["cm_top5_recall"] for s in P.SEEDS])
            sh = np.array([score[("lstm", "shuffled", w, h, s, "test")]["cm_top5_recall"] for s in P.SEEDS])
            bo = bootstrap_seed_means([P.hits(P.run_id("lstm", w, h, s, "ordered"), "test").astype(float) for s in P.SEEDS],
                                      y["test"], draws, P.N_CLASSES)
            bs = bootstrap_seed_means([P.hits(P.run_id("lstm", w, h, s, "shuffled"), "test").astype(float) for s in P.SEEDS],
                                      y["test"], draws, P.N_CLASSES)
            low, high = (float(q) for q in np.quantile(bo - bs, [lo_q, hi_q]))
            gain, psd = float(o.mean() - sh.mean()), pooled_sd(o, sh)
            row = {"horizon_s": h, "window_s": w, "frames": int(round(w * P.FRAMES_PER_S)),
                   **{f"ordered_seed_{s}": o[i] for i, s in enumerate(P.SEEDS)},
                   **{f"shuffled_seed_{s}": sh[i] for i, s in enumerate(P.SEEDS)},
                   **{f"diff_seed_{s}": float(o[i] - sh[i]) for i, s in enumerate(P.SEEDS)},
                   "ordered_mean": float(o.mean()), "shuffled_mean": float(sh.mean()), "ordered_sd": sample_sd(o),
                   "shuffled_sd": sample_sd(sh), "ordered_minus_shuffled": gain, "pooled_seed_sd": psd,
                   "gain_exceeds_sd": gain > psd, "seeds_ordered_higher": int((o > sh).sum()),
                   "ci_low": low, "ci_high": high, "ci_excludes_0": low > 0 or high < 0, "ci_direction": ci_direction(low, high),
                   "ordered_minus_single": float(o.mean() - single.mean()), "shuffled_minus_single": float(sh.mean() - single.mean())}
            pair_rows.append(row)
            key = f"h{h}_w{w}"
            ref = expb[(h, w)]
            for mine, theirs in (("ordered_mean", "ordered"), ("shuffled_mean", "shuffled"),
                                 ("ordered_minus_shuffled", "ordered_minus_shuffled"), ("pooled_seed_sd", "pooled_seed_sd"),
                                 ("gain_exceeds_sd", "gain_exceeds_sd"), ("ci_low", "ci_low"), ("ci_high", "ci_high"),
                                 ("ci_excludes_0", "ci_excludes_0"), ("shuffled_minus_single", "shuffled_minus_single"),
                                 ("ordered_minus_single", "ordered_minus_single")):
                comp.add("expB_order.csv", key, theirs, row[mine], ref[theirs])
            cid = f"B_h{h:g}_w{w:g}_ordered_minus_shuffled"
            ss, br = seedstat[cid], bootrel[cid]
            for i, s in enumerate(P.SEEDS):
                comp.add("seed_statistics.csv", cid, f"a_seed_{s}", o[i], ss[f"a_seed_{s}"])
                comp.add("seed_statistics.csv", cid, f"b_seed_{s}", sh[i], ss[f"b_seed_{s}"])
                comp.add("seed_statistics.csv", cid, f"gain_seed_{s}", row[f"diff_seed_{s}"], ss[f"gain_seed_{s}"])
            for mine, theirs in (("ordered_mean", "a_mean"), ("ordered_sd", "a_sample_sd"), ("shuffled_mean", "b_mean"),
                                 ("shuffled_sd", "b_sample_sd"), ("ordered_minus_shuffled", "mean_gain"),
                                 ("pooled_seed_sd", "pooled_seed_sd"), ("gain_exceeds_sd", "gain_exceeds_pooled_sd")):
                comp.add("seed_statistics.csv", cid, theirs, row[mine], ss[theirs])
            for mine, theirs in (("ordered_minus_shuffled", "mean_gain"), ("ci_low", "ci_low"), ("ci_high", "ci_high"),
                                 ("ci_direction", "ci_direction")):
                comp.add("bootstrap_reliability.csv", cid, theirs, row[mine], br[theirs])
    checks.append(("all 16 team expB_order rows and 16 B reliability rows were matched", len(pair_rows) == 16 == len(seedstat) == len(bootrel)))

    # ---------------------------------------------------------------- agreement and discrepancies
    agg = defaultdict(lambda: {"comparisons": 0, "exact": 0, "within_1e-12": 0, "beyond_1e-12": 0, "max_abs_difference": 0.0})
    for c in comp.rows:
        a = agg[c["source"]]
        a["comparisons"] += 1
        a["exact"] += c["exact"]
        a["within_1e-12"] += c["within_tol"] and not c["exact"]
        a["beyond_1e-12"] += not c["within_tol"]
        a["max_abs_difference"] = max(a["max_abs_difference"], c["abs_difference"])
    agreement = [{"source": k, "expected": "float32 pre-serialization" if k == "run_record_float32" else "exact", **v}
                 for k, v in sorted(agg.items())]
    disc = []
    for c in comp.rows:
        if c["exact"]:
            continue
        if c["source"] == "run_record_float32" and not c["within_tol"]:
            rid, split = c["key"].split(":")
            n_ties = ties[(rid, split)]["top1" if "top1" in c["field"] else "top5"]
            changed = round(c["abs_difference"] * len(y[split])) if c["field"].endswith("_acc") else None
            cls = (f"float32 record vs saved float16: consistent with {n_ties} observed float16 tie(s) involving the true class"
                   if n_ties > 0 and (changed is None or changed <= n_ties) else "INCONSISTENT with float16 tie explanation")
        elif c["within_tol"]:
            cls = "floating-point summation order (<= 1e-12)"
        else:
            cls = "UNCLASSIFIED"
        disc.append({k: c[k] for k in ("source", "key", "field", "mine", "reference", "abs_difference")} | {"classification": cls})
    bad = sum(d["classification"].startswith(("INCONSISTENT", "UNCLASSIFIED")) for d in disc)
    checks.append(("every discrepancy is classified and consistent with float16 rounding or summation order", bad == 0))

    P.write_csv(P.OUT / "expB_per_run_verification.csv", per_run)
    P.write_csv(P.OUT / "expB_verification.csv", pair_rows)
    P.write_csv(P.OUT / "expB_condition_statistics.csv", cond_rows)
    P.write_csv(P.OUT / "expB_agreement_summary.csv", agreement)
    P.write_csv(P.OUT / "expB_discrepancies.csv", disc or [{"classification": "no discrepancies"}])
    figure(pair_rows)

    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    for a in agreement:
        print(f"  {a['source']:28s} {a['comparisons']:4d}: {a['exact']} exact, {a['within_1e-12']} within 1e-12, "
              f"{a['beyond_1e-12']} beyond; max |diff| {a['max_abs_difference']:.3g}")
    print(f"ordered mean > shuffled mean: {sum(r['ordered_minus_shuffled'] > 0 for r in pair_rows)}/16; "
          f"> pooled SD: {sum(r['gain_exceeds_sd'] for r in pair_rows)}/16; CI above 0: "
          f"{sum(r['ci_direction'] == 'above_zero' for r in pair_rows)}, contains 0: "
          f"{sum(r['ci_direction'] == 'contains_zero' for r in pair_rows)}, below 0: {sum(r['ci_direction'] == 'below_zero' for r in pair_rows)}; "
          f"all 3 seeds ordered higher: {sum(r['seeds_ordered_higher'] == 3 for r in pair_rows)}/16")
    return 0 if all(ok for _, ok in checks) else 1


def figure(rows) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed_style = {0: ("#257de0", "o"), 1: ("#f47230", "s"), 2: ("#00b894", "^")}   # validated slots 1-3
    fig, axes = plt.subplots(1, len(P.HORIZONS), figsize=(15, 4.6), sharey=True)
    x = np.arange(len(P.WINDOWS))
    for ax, h in zip(axes, P.HORIZONS):
        hr = [r for r in rows if r["horizon_s"] == h]
        for k, r in enumerate(hr):
            ax.fill_between([k - 0.32, k + 0.32], -r["pooled_seed_sd"], r["pooled_seed_sd"], color="#e6e6e6", lw=0,
                            label="± pooled seed SD" if (h == P.HORIZONS[0] and k == 0) else None, zorder=1)
            ax.errorbar(k, r["ordered_minus_shuffled"], yerr=[[r["ordered_minus_shuffled"] - r["ci_low"]],
                                                              [r["ci_high"] - r["ordered_minus_shuffled"]]],
                        fmt="D", color="#191919", ms=6, capsize=4, lw=1.4, zorder=4,
                        label="mean, 95% paired bootstrap CI" if (h == P.HORIZONS[0] and k == 0) else None)
            for i, s in enumerate(P.SEEDS):
                color, marker = seed_style[s]
                ax.scatter(k + (i - 1) * 0.13 + 0.18, r[f"diff_seed_{s}"], color=color, marker=marker, s=28, zorder=3,
                           edgecolor="white", linewidth=0.6, label=f"seed {s}" if (h == P.HORIZONS[0] and k == 0) else None)
        ax.axhline(0, color="#999999", lw=0.8)
        ax.set_xticks(x, [f"{w:g} s\n({int(round(w * P.FRAMES_PER_S))} fr.)" for w in P.WINDOWS], fontsize=8.5)
        ax.set_title(f"τa = {h:g} s", fontsize=11)
        ax.set_xlabel("history window")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#eeeeee", lw=0.8)
    axes[0].set_ylabel("ordered minus shuffled\nclass-mean Top-5 recall")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 1.07), fontsize=9)
    fig.text(0.5, -0.07, "Ordered LSTM minus shuffled LSTM (same frames, same configuration), test split, saved float16 "
             "predictions, recomputed independently. Intervals are descriptive: 16 uncorrected comparisons, 3 seeds, test "
             "samples dependent within 7 videos.", ha="center", fontsize=8.5, color="#666666")
    P.save_figure(fig, "expB_independent_comparison.png")
    plt.close(fig)


if __name__ == "__main__":
    sys.exit(main())
