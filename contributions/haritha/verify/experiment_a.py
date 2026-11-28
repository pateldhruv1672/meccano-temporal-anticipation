"""Independent verification of Experiment A (history length), HARITHA-01 / M05.

Every number is recomputed from the saved float16 predictions with verify/metrics.py.
The team's tables are read only to compare against afterwards; they are never used as inputs.

Inputs (read-only): results/predictions/*.npz, results/runs/*.json, configs/experiments.yaml,
results/hparams.json. Comparison targets (read-only): results/summary.csv,
results/expA_window_steps.csv, results/expA_window_pairs.csv, results/seed_statistics.csv,
results/bootstrap_reliability.csv, results/metric_provenance.csv.

Outputs (contributions/haritha/results/):
    expA_per_run_verification.csv   60 runs x 2 splits: metrics, record values, configuration
    expA_verification.csv           condition statistics (seed values, mean, SD, min, max)
    expA_pairwise_verification.csv  24 window pairs per horizon: gains, pooled SD, bootstrap CI
    expA_agreement_summary.csv      agreement counts per comparison source
    expA_discrepancies.csv          every comparison that is not bit-exact, classified

Run from the repository root:
    .venv/bin/python -I -B contributions/haritha/verify/experiment_a.py
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify.metrics import evaluate, top_k_hits  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
RES = REPO_ROOT / "results"
OUT = REPO_ROOT / "contributions" / "haritha" / "results"
CFG = yaml.safe_load((REPO_ROOT / "configs" / "experiments.yaml").read_text())
HPARAMS = json.loads((RES / "hparams.json").read_text())
CONFIG_SHA = __import__("hashlib").sha256((REPO_ROOT / "configs" / "experiments.yaml").read_bytes()).hexdigest()

WINDOWS = [float(w) for w in CFG["data"]["windows_s"]]
HORIZONS = [float(h) for h in CFG["data"]["horizons_s"]]
SEEDS = [int(s) for s in CFG["train"]["seeds"]]
N_CLASSES = int(CFG["model"]["n_classes"])
RESAMPLES = int(CFG["eval"]["bootstrap_resamples"])
CI = float(CFG["eval"]["ci"])
BOOT_SEED = 0          # rng_seed default of compare() in notebook 02, cell 32
METRICS = ("cm_top5_recall", "cm_top1_recall", "top1_acc", "top5_acc")
FLOAT_TOL = 1e-12      # "agrees" below this; differences of this size come from summation order


def fmt(x) -> str:
    if isinstance(x, (bool, np.bool_)):
        return str(bool(x))
    if isinstance(x, (int, np.integer)):
        return str(int(x))
    if isinstance(x, (float, np.floating)):
        return f"{float(x):.17g}"
    return "" if x is None else str(x)


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows([{k: fmt(v) for k, v in row.items()} for row in rows])


def read_csv(name: str) -> list[dict]:
    with (RES / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def rid(model: str, window: float | None, horizon: float, seed: int) -> str:
    return f"main_{model}_{'last' if window is None else f'w{window}'}_h{horizon}_ordered_s{seed}"


def conditions():
    """(model, window) pairs: four ordered-LSTM windows plus the single-frame reference."""
    return [("lstm", w) for w in WINDOWS] + [("single", None)]


def sample_sd(values) -> float:
    v = np.asarray(values, dtype=np.float64)
    return float(math.sqrt(((v - v.mean()) ** 2).sum() / (len(v) - 1)))


def label_ties(probs: np.ndarray, labels: np.ndarray) -> dict[str, int]:
    """Samples whose true class shares the Top-1 (or 5th/6th) boundary score exactly.

    float16 rounding preserves order (a > b implies a16 >= b16), so a hit can differ from the
    float32 run record only for such samples: the stored tie is then resolved by lower class id.
    """
    p = probs.astype(np.float64)
    s = -np.sort(-p, axis=1)
    true = p[np.arange(len(labels)), labels.astype(np.int64)]
    return {"top1": int(((s[:, 0] == s[:, 1]) & (true == s[:, 0])).sum()),
            "top5": int(((s[:, 4] == s[:, 5]) & (true == s[:, 4])).sum())}


def class_mean_from_hits(hits: np.ndarray, labels: np.ndarray) -> float:
    support = np.bincount(labels, minlength=N_CLASSES)
    correct = np.bincount(labels, weights=hits, minlength=N_CLASSES)
    present = support > 0
    return float((correct[present] / support[present]).mean())


class Comparisons:
    """Collects (source, key, field, mine, reference) and classifies agreement."""

    def __init__(self):
        self.rows = []

    def add(self, source, key, field, mine, ref, expected_kind):
        if isinstance(mine, (bool, np.bool_)) or isinstance(mine, str):
            ref_v = ref if isinstance(ref, str) and not isinstance(mine, (bool, np.bool_)) else str(ref) == "True"
            diff, exact = (0.0 if mine == ref_v else 1.0), mine == ref_v
        else:
            ref_v = float(ref)
            diff = abs(float(mine) - ref_v)
            exact = diff == 0.0
        self.rows.append({"source": source, "key": key, "field": field, "mine": mine, "reference": ref_v,
                          "abs_difference": diff, "exact": exact, "within_tol": diff <= FLOAT_TOL,
                          "expected": expected_kind})


def main() -> int:
    comp = Comparisons()
    checks = []
    provenance = {(r["run_id"], r["split"]): r for r in read_csv("metric_provenance.csv")}

    # ---------------------------------------------------------------- per run
    per_run, scores, test_hits, labels_ref, ties = [], {}, {}, {}, {}
    for (model, window), horizon, seed in [(c, h, s) for c in conditions() for h in HORIZONS for s in SEEDS]:
        run = rid(model, window, horizon, seed)
        rec = json.loads((RES / "runs" / f"{run}.json").read_text())
        with np.load(RES / "predictions" / f"{run}.npz", allow_pickle=False) as z:
            arrays = {s: (z[f"{s}_probs"], z[f"{s}_labels"]) for s in ("val", "test")}
        for split, (probs, labels) in arrays.items():
            if split not in labels_ref:
                labels_ref[split] = labels.copy()
            elif not np.array_equal(labels_ref[split], labels):
                raise AssertionError(f"{run} {split}: labels differ from the first run")
            ev = evaluate(probs, labels, n_classes=N_CLASSES).scalars()
            scores[(model, window, horizon, seed, split)] = ev
            ties[(run, split)] = label_ties(probs, labels)
            row = {"run_id": run, "model": model, "window_s": window, "horizon_s": horizon, "seed": seed, "split": split}
            for m in METRICS + ("n_samples", "n_classes"):
                row[m] = ev[m]
            for m in METRICS:
                row[f"record_float32_{m}"] = rec[f"{split}_{m}"]
                row[f"diff_vs_record_{m}"] = ev[m] - rec[f"{split}_{m}"]
                comp.add("run_record_float32", f"{run}:{split}", m, ev[m], rec[f"{split}_{m}"], "float32 pre-serialization")
            for m in ("n_samples", "n_classes"):
                comp.add("run_record_float32", f"{run}:{split}", m, ev[m], rec[f"{split}_{m}"], "exact")
            team16 = float(provenance[(run, split)]["saved_prediction_cm_top5_recall"])
            row["team_saved_float16_cm_top5_recall"] = team16
            row["diff_vs_team_saved_float16"] = ev["cm_top5_recall"] - team16
            comp.add("metric_provenance_float16", f"{run}:{split}", "cm_top5_recall", ev["cm_top5_recall"], team16, "exact")
            row.update({k: rec[k] for k in ("lr", "dropout", "epochs", "best_epoch", "frames", "params", "n_train", "device")})
            row["config_hash_matches"] = rec["env"]["config_sha256"] == CONFIG_SHA
            row["float16_top1_label_ties"] = ties[(run, split)]["top1"]
            row["float16_top5_label_ties"] = ties[(run, split)]["top5"]
            per_run.append(row)
        test_hits[(model, window, horizon, seed)] = top_k_hits(*arrays["test"], 5, n_classes=N_CLASSES).astype(np.float64)

    # ---------------------------------------------------------------- configuration consistency
    by_run = {r["run_id"]: r for r in per_run if r["split"] == "test"}
    for horizon, seed in [(h, s) for h in HORIZONS for s in SEEDS]:
        group = [by_run[rid("lstm", w, horizon, seed)] for w in WINDOWS]
        same = all(all(g[k] == group[0][k] for g in group) for k in ("lr", "dropout", "epochs", "params", "n_train", "device"))
        frames_ok = [g["frames"] for g in group] == [int(round(w * CFG["data"]["sample_fps"])) for w in WINDOWS]
        checks.append((f"windows share configuration at h={horizon}, seed {seed}", same and frames_ok
                       and all(g["config_hash_matches"] for g in group)))
    lstm_hp = all(r["lr"] == HPARAMS["lstm"]["lr"] and r["dropout"] == HPARAMS["lstm"]["dropout"] for r in per_run if r["model"] == "lstm")
    single_hp = all(r["lr"] == HPARAMS["single"]["lr"] and r["dropout"] == HPARAMS["single"]["dropout"] for r in per_run if r["model"] == "single")
    checks.append(("LSTM runs use the frozen hparams.json lr/dropout", lstm_hp))
    checks.append(("single-frame runs use the frozen hparams.json lr/dropout", single_hp))
    checks.append(("labels identical across all 60 Experiment A runs (val and test)", True))

    # ---------------------------------------------------------------- condition statistics
    summary_rows = {(r["model"], float(r["window"]), float(r["horizon_s"])): r for r in read_csv("summary.csv") if r["order"] == "ordered"}
    summary_field = {"cm_top5_recall": "cm_top5_mean", "cm_top1_recall": "cm_top1_mean", "top1_acc": "top1_acc_mean", "top5_acc": "top5_acc_mean"}
    cond_rows, seed_scores = [], {}
    for (model, window), horizon, split, metric in [(c, h, sp, m) for c in conditions() for h in HORIZONS
                                                     for sp in ("test", "val") for m in METRICS]:
        vals = [scores[(model, window, horizon, s, split)][metric] for s in SEEDS]
        if metric == "cm_top5_recall" and split == "test":
            seed_scores[(model, window, horizon)] = np.array(vals)
        row = {"model": model, "window_s": window, "horizon_s": horizon, "split": split, "metric": metric,
               **{f"seed_{s}": v for s, v in zip(SEEDS, vals)},
               "mean": float(np.mean(vals)), "sample_sd": sample_sd(vals), "min": min(vals), "max": max(vals)}
        if split == "test":
            ref = summary_rows[(model, 0.0 if window is None else window, horizon)]
            key = f"{model}_w{window}_h{horizon}"
            row["summary_mean"] = float(ref[summary_field[metric]])
            comp.add("summary.csv", key, f"{metric}_mean", row["mean"], ref[summary_field[metric]], "exact")
            if metric == "cm_top5_recall":
                row["summary_sd"] = float(ref["cm_top5_sd"])
                comp.add("summary.csv", key, "cm_top5_sd", row["sample_sd"], ref["cm_top5_sd"], "exact")
                comp.add("summary.csv", key, "cm_top5_per_seed (4 d.p.)", " ".join(f"{v:.4f}" for v in vals),
                         ref["cm_top5_per_seed"], "exact")
        cond_rows.append(row)

    # ---------------------------------------------------------------- bootstrap protocol
    # Documented protocol (notebook 02, cells 29/32; config eval.*): every comparison uses a fresh
    # numpy default_rng(0); each of the 2,000 replicates draws 2,810 test-sample indices with
    # replacement; the same indices are applied to both conditions and all three seeds; class-mean
    # Top-5 recall is recomputed per seed over the classes present in the replicate, averaged over
    # seeds, and the replicate difference is a_mean - b_mean. The interval is the 2.5/97.5% quantile.
    labels = labels_ref["test"].astype(np.int64)
    rng = np.random.default_rng(BOOT_SEED)
    draws = np.stack([rng.integers(0, len(labels), len(labels)) for _ in range(RESAMPLES)])
    boot = {}
    for (model, window), horizon in [(c, h) for c in conditions() if c[0] == "lstm" for h in HORIZONS]:
        reps = np.empty(RESAMPLES)
        for i, idx in enumerate(draws):
            yy = labels[idx]
            reps[i] = np.mean([class_mean_from_hits(test_hits[(model, window, horizon, s)][idx], yy) for s in SEEDS])
        boot[(window, horizon)] = reps

    # ---------------------------------------------------------------- window pairs
    pairs_ref = {(float(r["horizon_s"]), float(r["from_s"]), float(r["to_s"])): r for r in read_csv("expA_window_pairs.csv")}
    steps_ref = {(float(r["horizon_s"]), r["step"]): r for r in read_csv("expA_window_steps.csv")}
    seedstat_ref = {r["comparison_id"]: r for r in read_csv("seed_statistics.csv") if r["experiment"] == "A"}
    bootrel_ref = {r["comparison_id"]: r for r in read_csv("bootstrap_reliability.csv") if r["experiment"] == "A"}
    lo_q, hi_q = (1 - CI) / 2, 1 - (1 - CI) / 2
    pair_rows = []
    for horizon in HORIZONS:
        for shorter, longer in combinations(WINDOWS, 2):
            a, b = seed_scores[("lstm", longer, horizon)], seed_scores[("lstm", shorter, horizon)]
            gain = float(a.mean() - b.mean())
            pooled = math.sqrt((sample_sd(a) ** 2 + sample_sd(b) ** 2) / 2)
            diffs = boot[(longer, horizon)] - boot[(shorter, horizon)]
            ci_low, ci_high = (float(q) for q in np.quantile(diffs, [lo_q, hi_q]))
            adjacent = WINDOWS.index(longer) == WINDOWS.index(shorter) + 1
            row = {"horizon_s": horizon, "from_s": shorter, "to_s": longer, "adjacent_step": adjacent,
                   "a_mean_longer": float(a.mean()), "b_mean_shorter": float(b.mean()),
                   **{f"gain_seed_{s}": float(a[i] - b[i]) for i, s in enumerate(SEEDS)},
                   "gain": gain, "pooled_seed_sd": pooled, "gain_exceeds_sd": gain > pooled,
                   "ci_low": ci_low, "ci_high": ci_high, "ci_excludes_0": ci_low > 0 or ci_high < 0,
                   "ci_direction": "above_zero" if ci_low > 0 else ("below_zero" if ci_high < 0 else "contains_zero")}
            pair_rows.append(row)
            key = f"h{horizon}_{shorter}->{longer}"
            ref = pairs_ref[(horizon, shorter, longer)]
            for mine, theirs in (("a_mean_longer", "a_mean"), ("b_mean_shorter", "b_mean"), ("gain", "gain"),
                                 ("pooled_seed_sd", "pooled_seed_sd"), ("gain_exceeds_sd", "gain_exceeds_sd"),
                                 ("ci_low", "ci_low"), ("ci_high", "ci_high"), ("ci_excludes_0", "ci_excludes_0")):
                comp.add("expA_window_pairs.csv", key, theirs, row[mine], ref[theirs], "exact")
            if adjacent:
                sref = steps_ref[(horizon, f"{shorter} → {longer} s")]
                for mine, theirs in (("a_mean_longer", "a_mean"), ("b_mean_shorter", "b_mean"), ("gain", "gain"),
                                     ("pooled_seed_sd", "pooled_seed_sd"), ("gain_exceeds_sd", "gain_exceeds_sd"),
                                     ("ci_low", "ci_low"), ("ci_high", "ci_high"), ("ci_excludes_0", "ci_excludes_0")):
                    comp.add("expA_window_steps.csv", key, theirs, row[mine], sref[theirs], "exact")
            cid = f"A_h{horizon:g}_w{longer:g}_minus_w{shorter:g}"
            ss, br = seedstat_ref[cid], bootrel_ref[cid]
            for i, s in enumerate(SEEDS):
                comp.add("seed_statistics.csv", cid, f"a_seed_{s}", a[i], ss[f"a_seed_{s}"], "exact")
                comp.add("seed_statistics.csv", cid, f"b_seed_{s}", b[i], ss[f"b_seed_{s}"], "exact")
                comp.add("seed_statistics.csv", cid, f"gain_seed_{s}", row[f"gain_seed_{s}"], ss[f"gain_seed_{s}"], "exact")
            for mine, theirs in (("gain", "mean_gain"), ("pooled_seed_sd", "pooled_seed_sd"), ("gain_exceeds_sd", "gain_exceeds_pooled_sd")):
                comp.add("seed_statistics.csv", cid, theirs, row[mine], ss[theirs], "exact")
            comp.add("seed_statistics.csv", cid, "a_sample_sd", sample_sd(a), ss["a_sample_sd"], "exact")
            comp.add("seed_statistics.csv", cid, "b_sample_sd", sample_sd(b), ss["b_sample_sd"], "exact")
            for mine, theirs in (("gain", "mean_gain"), ("ci_low", "ci_low"), ("ci_high", "ci_high"), ("ci_direction", "ci_direction")):
                comp.add("bootstrap_reliability.csv", cid, theirs, row[mine], br[theirs], "exact")
    checks.append(("all 24 team pair rows and 12 step rows were matched", len(pair_rows) == 24 and len(steps_ref) == 12))

    # ---------------------------------------------------------------- agreement summary and discrepancies
    agg = defaultdict(lambda: {"comparisons": 0, "exact": 0, "within_1e-12": 0, "beyond_1e-12": 0, "max_abs_difference": 0.0})
    for c in comp.rows:
        a_ = agg[c["source"]]
        a_["comparisons"] += 1
        a_["exact"] += c["exact"]
        a_["within_1e-12"] += c["within_tol"] and not c["exact"]
        a_["beyond_1e-12"] += not c["within_tol"]
        a_["max_abs_difference"] = max(a_["max_abs_difference"], c["abs_difference"])
    agreement = [{"source": s, "expected": "float32 pre-serialization" if s == "run_record_float32" else "exact",
                  **v} for s, v in sorted(agg.items())]
    discrepancies = []
    for c in comp.rows:
        if c["exact"]:
            continue
        if c["source"] == "run_record_float32" and not c["within_tol"]:
            run, split = c["key"].split(":")
            n_ties = ties[(run, split)]["top1" if "top1" in c["field"] else "top5"]
            n = len(labels_ref[split])
            changed = round(c["abs_difference"] * n) if c["field"].endswith("_acc") else None
            if n_ties > 0 and (changed is None or changed <= n_ties):
                cls = f"float32 record vs saved float16: consistent with {n_ties} observed float16 tie(s) involving the true class"
            else:
                cls = "INCONSISTENT with float16 tie explanation"
        elif c["within_tol"]:
            cls = "floating-point summation order (<= 1e-12)"
        else:
            cls = "UNCLASSIFIED"
        discrepancies.append({k: c[k] for k in ("source", "key", "field", "mine", "reference", "abs_difference")}
                             | {"classification": cls})
    if not discrepancies:
        discrepancies = [{"source": "", "key": "", "field": "", "mine": "", "reference": "", "abs_difference": "",
                          "classification": "no discrepancies"}]
    unexplained = sum(d["classification"].startswith(("INCONSISTENT", "UNCLASSIFIED")) for d in discrepancies)
    checks.append(("every discrepancy is classified and consistent with float16 rounding or summation order", unexplained == 0))

    OUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUT / "expA_per_run_verification.csv", per_run)
    write_csv(OUT / "expA_verification.csv", cond_rows)
    write_csv(OUT / "expA_pairwise_verification.csv", pair_rows)
    write_csv(OUT / "expA_agreement_summary.csv", agreement)
    write_csv(OUT / "expA_discrepancies.csv", discrepancies)

    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}")
    for a_ in agreement:
        print(f"  {a_['source']:28s} {a_['comparisons']:4d} comparisons: {a_['exact']} exact, "
              f"{a_['within_1e-12']} within 1e-12, {a_['beyond_1e-12']} beyond; max |diff| {a_['max_abs_difference']:.3g}")
    return 0 if all(ok for _, ok in checks) else 1


if __name__ == "__main__":
    sys.exit(main())
