"""Audit the frozen single-frame training histories, without retraining.

Extracted from the supplementary baseline-verification notebook at commit
0f0c2e6. Only historical run records, validation scores and training losses
are examined; no prediction metrics are recomputed and no test data are read.
The default/check mode is read-only. --write regenerates the diagnostic
CSV and figure, leaving the team's original experiment artifacts unchanged.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "256368b1ef1fb90e56e9764273f7b20401fdfdc4"
TABLE = ROOT / "results/reproducibility/single_frame/training_diagnostics.csv"
FIGURE = ROOT / "results/figures/single_frame_training_diagnostics.png"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def close(actual, expected, message):
    require(math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), message)


def git_blob(revision, path):
    return subprocess.check_output(
        ["git", "show", f"{revision}:{path}"], cwd=ROOT
    )


def audit_training():
    """Reconstruct the fixed 12-main/6-tuning grid and check every epoch."""
    frozen_inputs = {}

    def frozen(path):
        data = (ROOT / path).read_bytes()
        require(data == git_blob(SOURCE_REVISION, path),
                f"Source artifact differs from {SOURCE_REVISION}: {path}")
        frozen_inputs[path] = data
        return data

    config = yaml.safe_load(frozen("configs/experiments.yaml"))
    hp = json.loads(frozen("results/hparams.json"))["single"]
    counts = {r[""]: r for r in csv.DictReader(io.StringIO(
        frozen("results/audit/sample_counts.csv").decode("utf-8")))}
    tuning_table = list(csv.DictReader(io.StringIO(
        frozen("results/tuning_single.csv").decode("utf-8"))))
    horizons = tuple(float(h) for h in config["data"]["horizons_s"])
    seeds = tuple(int(s) for s in config["train"]["seeds"])
    epochs = int(config["train"]["epochs"])
    projection = int(config["model"]["proj_dim"])
    classes = int(config["model"]["n_classes"])
    params = (2048 + 1) * projection + (projection + 1) * classes
    require(horizons == (0.25, 0.5, 1.0, 2.0) and seeds == (0, 1, 2)
            and epochs == 30, "Unexpected frozen training grid")
    require(config["train"]["select_on"] == "val_cm_top5"
            and hp["selected_on"] == "val_cm_top5_recall",
            "Unexpected checkpoint/parameter selection rule")
    tune_horizon = float(config["tuning"]["reference_horizon_s"])
    require(hp["horizon_s"] == tune_horizon == 1.0 and hp["seed"] == 0
            and hp["window_s"] is None, "Unexpected tuning protocol")

    main_specs = [
        (f"main_single_last_h{h}_ordered_s{s}", "main", h, s,
         hp["lr"], hp["dropout"])
        for h in horizons for s in seeds
    ]
    tune_specs = [
        (f"tune-lr{lr}-do{dropout}_single_last_h{tune_horizon}_ordered_s0",
         f"tune-lr{lr}-do{dropout}", tune_horizon, 0, lr, dropout)
        for lr, dropout in itertools.product(config["tuning"]["lr"],
                                             config["tuning"]["dropout"])
    ]
    main_ids = {spec[0] for spec in main_specs}
    tune_ids = {spec[0] for spec in tune_specs}
    require(len(main_ids) == 12 and len(tune_ids) == 6
            and set(hp["tuning_runs"]) == tune_ids,
            "Unexpected single-frame run inventory")
    actual_ids = {p.stem for p in (ROOT / "results/runs").glob("*.json")
                  if "_single_" in p.stem}
    require(actual_ids == main_ids | tune_ids,
            f"Missing or unexpected single-frame records: {actual_ids ^ (main_ids | tune_ids)}")
    require(len(tuning_table) == 6 and {r["run_id"] for r in tuning_table} == tune_ids,
            "Unexpected tuning table inventory")
    tune_by_id = {r["run_id"]: r for r in tuning_table}

    records, rows, historical_hashes = {}, [], {}
    for rid, stage, horizon, seed, lr, dropout in main_specs + tune_specs:
        record = json.loads(frozen(f"results/runs/{rid}.json"))
        require(record["run_id"] == rid and record["stage"] == stage
                and record["model"] == "single" and record["order"] == "ordered"
                and record["window_s"] is None and record["frames"] == 1
                and record["params"] == params and record["horizon_s"] == horizon
                and record["seed"] == seed, f"Incorrect run identity: {rid}")
        close(record["lr"], lr, f"Learning-rate mismatch: {rid}")
        close(record["dropout"], dropout, f"Dropout mismatch: {rid}")
        require(record["epochs"] == epochs
                and record["n_train"] == int(counts["samples"]["train"])
                and record["val_n_samples"] == int(counts["samples"]["val"])
                and record["val_n_classes"] == int(counts["classes"]["val"])
                and not record["env"]["smoke"], f"Incorrect training budget: {rid}")
        require(math.isfinite(record["train_seconds"]) and record["train_seconds"] > 0,
                f"Invalid recorded training time: {rid}")
        historical_commit = record["env"]["git_commit"]
        if historical_commit not in historical_hashes:
            historical_hashes[historical_commit] = hashlib.sha256(
                git_blob(historical_commit, "configs/experiments.yaml")).hexdigest()
        require(historical_hashes[historical_commit] == record["env"]["config_sha256"],
                f"Historical configuration mismatch: {rid}")

        curve = record["curve"]
        require([row["epoch"] for row in curve] == list(range(1, epochs + 1)),
                f"Incomplete or unordered epoch history: {rid}")
        for row in curve:
            require(math.isfinite(row["train_loss"]) and row["train_loss"] >= 0
                    and all(math.isfinite(row[k]) and 0 <= row[k] <= 1
                            for k in ("val_cm_top5", "val_top1")),
                    f"Invalid epoch values: {rid} at epoch {row['epoch']}")
        # max returns the first maximum; the verified epoch order fixes ties.
        selected = max(curve, key=lambda row: row["val_cm_top5"])
        require(selected["epoch"] == record["best_epoch"],
                f"Checkpoint is not the earliest best validation epoch: {rid}")
        close(selected["val_cm_top5"], record["val_cm_top5_recall"],
              f"Selected validation recall mismatch: {rid}")
        close(selected["val_top1"], record["val_top1_acc"],
              f"Selected validation Top-1 mismatch: {rid}")
        records[rid] = record

        if stage != "main":
            require(not any(key.startswith("test_") for key in record),
                    f"Test metrics found in tuning record: {rid}")
            ref = tune_by_id[rid]
            require(int(ref["best_epoch"]) == selected["epoch"],
                    f"Tuning-table checkpoint mismatch: {rid}")
            close(float(ref["val_cm_top5"]), selected["val_cm_top5"],
                  f"Tuning-table validation recall mismatch: {rid}")
            continue

        rows.append({
            "run_id": rid,
            "horizon_s": horizon,
            "seed": seed,
            "epochs": epochs,
            "best_epoch": selected["epoch"],
            "first_epoch_train_loss": curve[0]["train_loss"],
            "final_epoch_train_loss": curve[-1]["train_loss"],
            "selected_epoch_val_cm_top5": selected["val_cm_top5"],
            "final_epoch_val_cm_top5": curve[-1]["val_cm_top5"],
            "peak_minus_final_val_cm_top5":
                selected["val_cm_top5"] - curve[-1]["val_cm_top5"],
            "status": "PASS",
        })

    best_tuning = max((records[rid] for rid in tune_ids),
                      key=lambda rec: rec["val_cm_top5_recall"])
    require(sum(records[rid]["val_cm_top5_recall"] ==
                best_tuning["val_cm_top5_recall"] for rid in tune_ids) == 1,
            "Tuning winner is not unique")
    close(best_tuning["lr"], hp["lr"], "Frozen learning rate does not match tuning winner")
    close(best_tuning["dropout"], hp["dropout"], "Frozen dropout does not match tuning winner")
    require(len(records) == 18 and len(rows) == 12
            and sum(len(r["curve"]) for r in records.values()) == 540,
            "Incomplete training-history audit")
    return config, records, rows, frozen_inputs


def csv_bytes(rows):
    output = io.StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8")


def draw_training_figure(config, records, path):
    """Use the same plotting design and source curves as the original notebook."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = {0: "#2563a6", 1: "#d27723", 2: "#19856c"}
    fig, axes = plt.subplots(2, 4, figsize=(13.6, 6.5), sharex="col",
                             sharey="row", constrained_layout=True)
    for column, horizon in enumerate(config["data"]["horizons_s"]):
        for seed in config["train"]["seeds"]:
            record = records[f"main_single_last_h{float(horizon)}_ordered_s{seed}"]
            curve = record["curve"]
            color = palette[seed]
            epoch = [row["epoch"] for row in curve]
            axes[0, column].plot(epoch, [row["train_loss"] for row in curve],
                                 color=color, label=f"Seed {seed}", linewidth=1.6)
            axes[1, column].plot(epoch, [100 * row["val_cm_top5"] for row in curve],
                                 color=color, linewidth=1.6)
            peak = curve[record["best_epoch"] - 1]
            axes[1, column].scatter(peak["epoch"], 100 * peak["val_cm_top5"],
                                    color=color, edgecolor="black", linewidth=0.9,
                                    s=45, zorder=3)
        axes[0, column].set_title(f"Horizon {horizon:g} s", fontsize=12, fontweight="bold")
        axes[1, column].set_xlabel("Epoch")
        axes[1, column].set_xticks([1, 10, 20, 30])
        for ax in axes[:, column]:
            ax.grid(True, alpha=0.24)
            ax.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Training loss\n(label-smoothed CE)")
    axes[1, 0].set_ylabel("Validation class-mean\nTop-5 recall (%)")
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=8)
    fig.suptitle("Single-frame baseline: training and validation trajectories\n"
                 "Black-outlined circles mark each seed's validation-selected checkpoint",
                 fontsize=14)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--check", action="store_true", help="Read-only check (default)")
    modes.add_argument("--write", action="store_true", help="Regenerate supplemental CSV and PNG")
    args = parser.parse_args()
    config, records, rows, frozen_inputs = audit_training()
    expected = csv_bytes(rows)
    if args.write:
        TABLE.parent.mkdir(parents=True, exist_ok=True)
        TABLE.write_bytes(expected)
        draw_training_figure(config, records, FIGURE)
    require(TABLE.read_bytes() == expected,
            "Training diagnostics CSV does not match the audited epoch records")
    from matplotlib.image import imread
    image = imread(FIGURE)
    require(image.ndim == 3 and min(image.shape[:2]) > 0,
            "Training diagnostics figure is not a readable color PNG")
    require(all((ROOT / path).read_bytes() == data
                for path, data in frozen_inputs.items()),
            "An original input changed during the audit")

    print(f"Frozen source revision: {SOURCE_REVISION}")
    print("PASS: 12 main runs, 6 validation-only tuning runs, 540 epoch records.")
    print("PASS: all 18 checkpoints equal the earliest maximum recorded validation recall.")
    print("PASS: historical configuration hashes and frozen tuning choice match.")
    decreases = sum(row["final_epoch_train_loss"] < row["first_epoch_train_loss"]
                    for row in rows)
    early = sum(row["best_epoch"] < row["epochs"] for row in rows)
    mean_gap = 100 * sum(row["peak_minus_final_val_cm_top5"] for row in rows) / len(rows)
    print(f"Training loss decreased: {decreases}/12 main runs.")
    print(f"Selected epochs: {min(r['best_epoch'] for r in rows)}–"
          f"{max(r['best_epoch'] for r in rows)}; {early}/12 before epoch 30.")
    print(f"Mean selected-minus-final validation recall: {mean_gap:.2f} percentage points.")
    print("PASS: training diagnostics CSV matches; figure is readable.")
    print(f"PASS: all {len(frozen_inputs)} original input files unchanged.")
    print("No model training, prediction evaluation, or test-data access.")
    print("RESULT: PASS")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"RESULT: FAIL — {exc}") from exc
