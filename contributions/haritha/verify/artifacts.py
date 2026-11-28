"""Inventory and integrity checks for the team's saved prediction artifacts (M02).

Reads (never writes) results/predictions/*.npz, results/runs/*.json,
configs/experiments.yaml, results/hparams.json, results/audit/sample_counts.csv
and results/error_analysis_examples.csv. Writes only:

    contributions/haritha/results/artifact_inventory.csv
    contributions/haritha/results/artifact_integrity_summary.json

Run from the repository root:
    .venv/bin/python -I contributions/haritha/verify/artifacts.py

Exit code 0 when no check FAILs (NOTE items are documented, expected differences).
This module checks artifacts only; it does not compute accuracy or recall metrics.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from itertools import product
from pathlib import Path

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
PRED_DIR = REPO_ROOT / "results" / "predictions"
RUN_DIR = REPO_ROOT / "results" / "runs"
CONFIG_PATH = REPO_ROOT / "configs" / "experiments.yaml"
HPARAMS_PATH = REPO_ROOT / "results" / "hparams.json"
SAMPLE_COUNTS_PATH = REPO_ROOT / "results" / "audit" / "sample_counts.csv"
EXAMPLES_PATH = REPO_ROOT / "results" / "error_analysis_examples.csv"
OUT_DIR = REPO_ROOT / "contributions" / "haritha" / "results"
INVENTORY_PATH = OUT_DIR / "artifact_inventory.csv"
SUMMARY_PATH = OUT_DIR / "artifact_integrity_summary.json"

# ResNet-50 pooled feature width: the input size of the projection layer in
# notebooks/02_experiments.ipynb (cell 19, nn.Linear(2048, proj_dim)); not in the config.
FEATURE_DIM = 2048
# Tolerance on |sum(probs) - 1| per row. Softmax outputs are stored as float16
# (about 3 significant digits per entry, 61 entries per row).
ROW_SUM_TOL = 1e-2
CHECKPOINT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".bin")

RUN_ID_RE = re.compile(
    r"^(?P<stage>main|tune-lr(?P<lr>[0-9.e-]+)-do(?P<dropout>[0-9.]+))"
    r"_(?P<model>single|lstm)_(?P<window>last|w[0-9.]+)_h(?P<horizon>[0-9.]+)"
    r"_(?P<order>ordered|shuffled)_s(?P<seed>[0-9]+)$")


def rel(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_run_id(run_id: str) -> dict:
    match = RUN_ID_RE.match(run_id)
    if not match:
        raise ValueError(f"unrecognised run id: {run_id}")
    g = match.groupdict()
    return {
        "stage": g["stage"], "model": g["model"],
        "window_s": None if g["window"] == "last" else float(g["window"][1:]),
        "horizon_s": float(g["horizon"]), "order": g["order"], "seed": int(g["seed"]),
        "stage_lr": float(g["lr"]) if g["lr"] else None,
        "stage_dropout": float(g["dropout"]) if g["dropout"] else None,
    }


def expected_params(model: str, proj_dim: int, hidden: int, n_classes: int) -> int:
    """Trainable parameters of AnticipationHead (notebook 02, cell 19)."""
    proj = FEATURE_DIM * proj_dim + proj_dim
    if model == "single":
        return proj + proj_dim * n_classes + n_classes
    lstm = 4 * hidden * (proj_dim + hidden) + 8 * hidden   # weight_ih, weight_hh, two bias vectors
    return proj + lstm + hidden * n_classes + n_classes


def tie_counts(probs: np.ndarray, labels: np.ndarray, k: int) -> dict:
    """Exact float ties at the Top-1 and Top-k boundaries.

    boundary: the k-th and (k+1)-th highest scores are equal, so a stable
    lower-class-id rule decides which class enters the Top-k.
    label: additionally, the true class has that tied score, so whether the
    sample counts as a Top-k hit depends on the tie-breaking rule.
    """
    p = probs.astype(np.float32)
    s = -np.sort(-p, axis=1)
    true_score = p[np.arange(len(labels)), labels]
    topk_tie = s[:, k - 1] == s[:, k]
    top1_tie = s[:, 0] == s[:, 1]
    return {"top1_boundary": int(top1_tie.sum()), "top1_label": int((top1_tie & (true_score == s[:, 0])).sum()),
            "topk_boundary": int(topk_tie.sum()), "topk_label": int((topk_tie & (true_score == s[:, k - 1])).sum())}


class Checks:
    def __init__(self):
        self.items = []

    def add(self, name: str, ok: bool, detail, note_only: bool = False, note_name: str | None = None):
        status = "PASS" if ok else ("NOTE" if note_only else "FAIL")
        display_name = note_name if status == "NOTE" and note_name else name
        self.items.append({"check": display_name, "status": status, "detail": detail})
        return ok


def run() -> tuple[list[dict], dict]:
    cfg = yaml.safe_load(CONFIG_PATH.read_text())
    hparams = json.loads(HPARAMS_PATH.read_text())
    config_sha = sha256_file(CONFIG_PATH)
    windows = [float(w) for w in cfg["data"]["windows_s"]]
    horizons = [float(h) for h in cfg["data"]["horizons_s"]]
    seeds = [int(s) for s in cfg["train"]["seeds"]]
    n_classes, topk = int(cfg["model"]["n_classes"]), int(cfg["eval"]["topk"])
    epochs = int(cfg["train"]["epochs"])
    with SAMPLE_COUNTS_PATH.open(newline="") as handle:
        counts = {row[""]: row for row in csv.DictReader(handle)}
    expected_n = {s: int(counts["samples"][s]) for s in ("train", "val", "test")}
    expected_classes = {s: int(counts["classes"][s]) for s in ("val", "test")}
    checks = Checks()

    # ---- expected grid, derived from the config and the frozen hyperparameter record
    expected = {}
    for h, s in product(horizons, seeds):
        expected[f"main_single_last_h{h}_ordered_s{s}"] = ("main", "single", "ordered")
        for w, order in product(windows, ("ordered", "shuffled")):
            expected[f"main_lstm_w{w}_h{h}_{order}_s{s}"] = ("main", "lstm", order)
    for kind in ("single", "lstm"):
        for rid in hparams[kind]["tuning_runs"]:
            expected[rid] = ("tune", kind, "ordered")

    npz_ids = {p.stem for p in PRED_DIR.glob("*.npz")}
    json_ids = {p.stem for p in RUN_DIR.glob("*.json")}
    checks.add("every expected run has an NPZ", not (set(expected) - npz_ids), sorted(set(expected) - npz_ids))
    checks.add("every expected run has a JSON record", not (set(expected) - json_ids), sorted(set(expected) - json_ids))
    checks.add("no unexpected NPZ files", not (npz_ids - set(expected)), sorted(npz_ids - set(expected)))
    checks.add("no unexpected JSON records", not (json_ids - set(expected)), sorted(json_ids - set(expected)))
    grid = Counter(expected[r] for r in sorted(npz_ids & json_ids & set(expected)))
    grid_counts = {"single_main": grid[("main", "single", "ordered")], "lstm_ordered_main": grid[("main", "lstm", "ordered")],
                   "lstm_shuffled_main": grid[("main", "lstm", "shuffled")],
                   "tuning": grid[("tune", "single", "ordered")] + grid[("tune", "lstm", "ordered")]}
    checks.add("grid counts 12 / 48 / 48 / 12",
               [grid_counts[k] for k in ("single_main", "lstm_ordered_main", "lstm_shuffled_main", "tuning")] == [12, 48, 48, 12],
               grid_counts)

    tuning_grid = {(float(lr), float(do)) for lr, do in product(cfg["tuning"]["lr"], cfg["tuning"]["dropout"])}
    rows, reference_labels, config_keys = [], {}, Counter()
    label_mismatch, tie_totals = [], {split: Counter() for split in ("val", "test")}
    for rid in sorted(npz_ids | json_ids):
        npz_path, json_path = PRED_DIR / f"{rid}.npz", RUN_DIR / f"{rid}.json"
        problems, notes = [], []
        meta = parse_run_id(rid)
        is_main = meta["stage"] == "main"
        rec = json.loads(json_path.read_text()) if json_path.exists() else {}
        frames_expected = 1 if meta["window_s"] is None else int(round(meta["window_s"] * cfg["data"]["sample_fps"]))
        params_expected = expected_params(meta["model"], cfg["model"]["proj_dim"], cfg["model"]["lstm_hidden"], n_classes)
        if is_main:
            lr_expected, do_expected = hparams[meta["model"]]["lr"], hparams[meta["model"]]["dropout"]
        else:
            lr_expected, do_expected = meta["stage_lr"], meta["stage_dropout"]
            if (lr_expected, do_expected) not in tuning_grid:
                problems.append("tuning lr/dropout outside configured grid")
            if meta["horizon_s"] != float(cfg["tuning"]["reference_horizon_s"]) or meta["seed"] != 0:
                problems.append("tuning run not at reference horizon / seed 0")
            if meta["model"] == "lstm" and meta["window_s"] != float(cfg["tuning"]["reference_window_s"]):
                problems.append("LSTM tuning run not at reference window")
        config_keys[(meta["stage"], meta["model"], meta["window_s"], meta["horizon_s"], meta["order"], meta["seed"])] += 1

        # ---- run record vs file name vs configuration
        if rec:
            for field, want in (("run_id", rid), ("stage", meta["stage"]), ("model", meta["model"]),
                                ("window_s", meta["window_s"]), ("horizon_s", meta["horizon_s"]), ("order", meta["order"]),
                                ("seed", meta["seed"]), ("frames", frames_expected), ("params", params_expected),
                                ("lr", lr_expected), ("dropout", do_expected), ("epochs", epochs),
                                ("n_train", expected_n["train"])):
                if rec.get(field) != want:
                    problems.append(f"{field}: record {rec.get(field)!r} != expected {want!r}")
            if len(rec.get("curve", [])) != epochs or [c["epoch"] for c in rec.get("curve", [])] != list(range(1, epochs + 1)):
                problems.append("training curve does not cover every epoch")
            if not 1 <= rec.get("best_epoch", 0) <= epochs:
                problems.append("best_epoch outside 1..epochs")
            if rec.get("val_n_samples") != expected_n["val"] or rec.get("val_n_classes") != expected_classes["val"]:
                problems.append("record validation sample/class count mismatch")
            if is_main and (rec.get("test_n_samples") != expected_n["test"] or rec.get("test_n_classes") != expected_classes["test"]):
                problems.append("record test sample/class count mismatch")
            if not is_main and any(k.startswith("test_") for k in rec):
                problems.append("tuning record contains test metrics")
            cfg_hash_ok = rec["env"]["config_sha256"] == config_sha
            device = rec.get("device", rec["env"].get("train_device"))
            if is_main:
                if not cfg_hash_ok:
                    problems.append("config hash differs from configs/experiments.yaml")
                if rec.get("device") != cfg["train"]["device"]:
                    problems.append(f"device {rec.get('device')!r} != configured {cfg['train']['device']!r}")
            else:
                if not cfg_hash_ok:
                    notes.append("older config hash than configs/experiments.yaml (documented in docs/HANDOFF.md, issue #15 notes)")
                if "device" not in rec:
                    notes.append("no top-level device field; env.train_device used")
        else:
            problems.append("missing JSON record")
            cfg_hash_ok, device = False, ""

        # ---- prediction archive
        row_dev, shapes, ties = {}, {}, {}
        if npz_path.exists():
            with np.load(npz_path, allow_pickle=False) as z:
                keys = sorted(z.files)
                splits = ("val", "test") if is_main else ("val",)
                want_keys = sorted(f"{s}_{k}" for s in splits for k in ("probs", "labels"))
                if keys != want_keys:
                    problems.append(f"NPZ keys {keys} != {want_keys}")
                for split in splits:
                    if f"{split}_probs" not in keys or f"{split}_labels" not in keys:
                        continue
                    p, y = z[f"{split}_probs"], z[f"{split}_labels"]
                    shapes[split] = f"{p.shape[0]}x{p.shape[1]}"
                    if p.dtype != np.float16 or y.dtype != np.int16:
                        problems.append(f"{split} dtypes {p.dtype}/{y.dtype} != float16/int16")
                    if p.shape != (expected_n[split], n_classes) or y.shape != (expected_n[split],):
                        problems.append(f"{split} shapes {p.shape}/{y.shape}")
                        continue
                    pf = p.astype(np.float32)
                    if not np.isfinite(pf).all():
                        problems.append(f"{split} non-finite probabilities")
                    if (pf < 0).any() or (pf > 1).any():
                        problems.append(f"{split} probabilities outside [0, 1]")
                    row_dev[split] = float(np.abs(pf.sum(axis=1) - 1).max())
                    if row_dev[split] > ROW_SUM_TOL:
                        problems.append(f"{split} row sum deviation {row_dev[split]:.3e} > {ROW_SUM_TOL}")
                    if y.min() < 0 or y.max() >= n_classes:
                        problems.append(f"{split} labels outside 0..{n_classes - 1}")
                    elif len(np.unique(y)) != expected_classes[split]:
                        problems.append(f"{split} has {len(np.unique(y))} classes, expected {expected_classes[split]}")
                    if split not in reference_labels:
                        reference_labels[split] = (rid, y.copy())
                    elif not np.array_equal(reference_labels[split][1], y):
                        label_mismatch.append(f"{rid}:{split}")
                        problems.append(f"{split} labels differ from {reference_labels[split][0]}")
                    if y.min() >= 0 and y.max() < n_classes:
                        ties[split] = tie_counts(p, y.astype(np.int64), topk)
                        tie_totals[split].update(ties[split])
        else:
            keys = []
            problems.append("missing NPZ")

        rows.append({
            "run_id": rid, "stage": meta["stage"], "model": meta["model"],
            "window_s": "" if meta["window_s"] is None else meta["window_s"], "horizon_s": meta["horizon_s"],
            "order": meta["order"], "seed": meta["seed"],
            "npz_path": rel(npz_path) if npz_path.exists() else "", "json_path": rel(json_path) if json_path.exists() else "",
            "npz_keys": " ".join(keys), "val_shape": shapes.get("val", ""), "test_shape": shapes.get("test", ""),
            "frames": rec.get("frames", ""), "params": rec.get("params", ""), "lr": rec.get("lr", ""),
            "dropout": rec.get("dropout", ""), "epochs": rec.get("epochs", ""), "best_epoch": rec.get("best_epoch", ""),
            "device": device, "config_hash_matches": cfg_hash_ok,
            "val_row_sum_max_abs_dev": f"{row_dev['val']:.6e}" if "val" in row_dev else "",
            "test_row_sum_max_abs_dev": f"{row_dev['test']:.6e}" if "test" in row_dev else "",
            **{f"{split}_{kind}_ties": ties[split][kind] if split in ties else ""
               for split in ("val", "test") for kind in ("top1_boundary", "top1_label", "topk_boundary", "topk_label")},
            "status": "FAIL" if problems else ("NOTE" if notes else "PASS"),
            "issues": "; ".join(problems + notes),
        })

    failed = [r["run_id"] for r in rows if r["status"] == "FAIL"]
    checks.add("every run passes record, configuration and NPZ checks", not failed, failed)
    checks.add("no duplicate configurations", all(v == 1 for v in config_keys.values()),
               [str(k) for k, v in config_keys.items() if v > 1])
    checks.add("labels identical across runs, per split", not label_mismatch, label_mismatch)
    checks.add("main-run config hash equals configs/experiments.yaml",
               all(r["config_hash_matches"] for r in rows if r["stage"] == "main"), config_sha)
    tuning_notes = sorted({r["issues"] for r in rows if r["status"] == "NOTE"})
    checks.add("tuning records match the current config hash and record a device",
               not tuning_notes, tuning_notes, note_only=True,
               note_name="tuning records retain documented legacy config/device metadata")
    listed = sorted(hparams["single"]["tuning_runs"] + hparams["lstm"]["tuning_runs"])
    checks.add("hparams.json tuning_runs list exactly the 12 tuning artifacts",
               listed == sorted(r for r in expected if expected[r][0] == "tune"), len(listed))

    # ---- sample alignment: supporting evidence only (NPZ files carry no sample identifiers)
    test_labels = reference_labels["test"][1]
    with EXAMPLES_PATH.open(newline="") as handle:
        examples = list(csv.DictReader(handle))
    example_hits = [int(test_labels[int(e["sample_index"])]) == int(e["action_id"]) for e in examples]
    checks.add("team's sample_index -> action_id examples agree with NPZ test labels", all(example_hits),
               f"{sum(example_hits)}/{len(examples)} rows of results/error_analysis_examples.csv")
    id_like = sorted({k for r in rows for k in r["npz_keys"].split() if not k.endswith(("_probs", "_labels"))})
    checks.add("NPZ files contain sample/video/segment identifiers", bool(id_like),
               "none: keys are only *_probs and *_labels", note_only=True,
               note_name="NPZ files do not contain sample/video/segment identifiers")

    tracked = subprocess.run(["git", "ls-files"], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.split()
    ckpts = sorted(p for p in tracked if p.endswith(CHECKPOINT_SUFFIXES))
    checks.add("model checkpoints are present in the repository", bool(ckpts),
               ckpts or "none tracked (.gitignore excludes *.pt; train_run keeps the best state in memory)", note_only=True,
               note_name="model checkpoints are not present in the repository")

    present = {split: sorted(int(c) for c in np.unique(reference_labels[split][1])) for split in reference_labels}
    support = np.bincount(test_labels.astype(np.int64), minlength=n_classes)
    summary = {
        "reference_commit": "256368b1ef1fb90e56e9764273f7b20401fdfdc4",
        "config_sha256": config_sha,
        "grid_counts": grid_counts,
        "artifacts": {"npz": len(npz_ids), "json": len(json_ids)},
        "samples": {split: int(len(reference_labels[split][1])) for split in reference_labels},
        "classes_present": {split: len(present[split]) for split in present},
        "classes_absent": {split: sorted(set(range(n_classes)) - set(present[split])) for split in present},
        "test_class_support": {"min": int(support[support > 0].min()), "median": float(np.median(support[support > 0])),
                               "max": int(support.max()), "classes_below_5": int(((support > 0) & (support < 5)).sum()),
                               "classes_below_10": int(((support > 0) & (support < 10)).sum())},
        "row_sum_tolerance": ROW_SUM_TOL,
        "row_sum_max_abs_dev": {split: max(float(r[f"{split}_row_sum_max_abs_dev"]) for r in rows if r[f"{split}_row_sum_max_abs_dev"])
                                for split in ("val", "test")},
        "float16_ties": {
            "definition": ("boundary: the k-th and (k+1)-th highest float16 scores are exactly equal; label: the true "
                           "class also has that score, so Top-k membership of the true class depends on the stable "
                           "lower-class-id tie rule"),
            "top_k": topk,
            "totals": {split: dict(sorted(tie_totals[split].items())) for split in ("val", "test")},
            "runs_with_label_topk_ties": {split: sum(1 for r in rows if r[f"{split}_topk_label_ties"] not in ("", 0))
                                          for split in ("val", "test")},
            "max_label_topk_ties_in_one_run": {split: max((r[f"{split}_topk_label_ties"] for r in rows
                                                           if r[f"{split}_topk_label_ties"] != ""), default=0)
                                               for split in ("val", "test")},
        },
        "checks": checks.items,
        "status": "FAIL" if any(c["status"] == "FAIL" for c in checks.items) else "PASS",
    }
    return rows, summary


def write(rows: list[dict], summary: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with INVENTORY_PATH.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n", encoding="utf-8")


def main() -> int:
    rows, summary = run()
    write(rows, summary)
    for item in summary["checks"]:
        print(f"[{item['status']}] {item['check']}")
    print(f"inventory: {len(rows)} runs -> {rel(INVENTORY_PATH)}; summary -> {rel(SUMMARY_PATH)}; overall {summary['status']}")
    return 1 if summary["status"] == "FAIL" else 0


if __name__ == "__main__":
    sys.exit(main())
