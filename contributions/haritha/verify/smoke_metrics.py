"""Limited real-artifact smoke check of verify/metrics.py (M03/M04).

Not the Experiment A/B verification: three main runs only, chosen in advance as
seed 0 at the tuning reference setting (horizon 1 s; LSTM window 2 s), one per
model group. For each run and split, metrics are recomputed from the saved
float16 NPZ and compared with two references:

* run_record_float32: the JSON run record, computed by the team from float32
  probabilities *before* float16 serialization (differences are possible);
* team_saved_float16: results/metric_provenance.csv, the team's recomputation
  from the same saved float16 file (class-mean Top-5 only; should match exactly).

Writes only contributions/haritha/results/metric_smoke_verification.csv.
    .venv/bin/python -I -B contributions/haritha/verify/smoke_metrics.py
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify.metrics import evaluate  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[3]
RUNS = ("main_single_last_h1.0_ordered_s0", "main_lstm_w2.0_h1.0_ordered_s0", "main_lstm_w2.0_h1.0_shuffled_s0")
METRICS = ("cm_top5_recall", "cm_top1_recall", "top1_acc", "top5_acc", "n_samples", "n_classes")
OUT = REPO_ROOT / "contributions" / "haritha" / "results" / "metric_smoke_verification.csv"


def fmt(x) -> str:
    return str(x) if isinstance(x, (int, np.integer)) else f"{x:.17g}"


def main() -> int:
    with (REPO_ROOT / "results" / "metric_provenance.csv").open(newline="") as handle:
        provenance = {(r["run_id"], r["split"]): r for r in csv.DictReader(handle)}
    rows = []
    for rid in RUNS:
        record = json.loads((REPO_ROOT / "results" / "runs" / f"{rid}.json").read_text())
        with np.load(REPO_ROOT / "results" / "predictions" / f"{rid}.npz", allow_pickle=False) as z:
            for split in ("val", "test"):
                mine = evaluate(z[f"{split}_probs"], z[f"{split}_labels"], n_classes=61).scalars()
                refs = [("run_record_float32", m, record[f"{split}_{m}"]) for m in METRICS]
                refs.append(("team_saved_float16", "cm_top5_recall",
                             float(provenance[(rid, split)]["saved_prediction_cm_top5_recall"])))
                for source, metric, ref in refs:
                    diff = abs(mine[metric] - ref)
                    rows.append({"run_id": rid, "split": split, "metric": metric, "reference_source": source,
                                 "haritha_from_saved_float16": fmt(mine[metric]), "reference_value": fmt(ref),
                                 "abs_difference": fmt(float(diff)), "exact_match": diff == 0})
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    canonical = [r for r in rows if r["reference_source"] == "team_saved_float16"]
    pre = [r for r in rows if r["reference_source"] == "run_record_float32"]
    print(f"team float16 canonical: {sum(r['exact_match'] for r in canonical)}/{len(canonical)} exact")
    print(f"pre-serialization float32 records: {sum(r['exact_match'] for r in pre)}/{len(pre)} exact; "
          f"max |diff| {max(float(r['abs_difference']) for r in pre):.3g}")
    print(f"wrote {OUT.relative_to(REPO_ROOT).as_posix()} ({len(rows)} rows)")
    return 0 if all(r["exact_match"] for r in canonical) else 1


if __name__ == "__main__":
    sys.exit(main())
