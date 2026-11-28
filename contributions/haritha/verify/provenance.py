"""SHA-256 manifest of the original team artifacts used as evidence.

Build (writes only contributions/haritha/results/source_artifact_manifest.csv):
    .venv/bin/python -I contributions/haritha/verify/provenance.py build

Check that every recorded source file is still byte-identical:
    .venv/bin/python -I contributions/haritha/verify/provenance.py check

Standard library only. Source files are opened read-only and never copied.
"""

from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
MANIFEST = REPO_ROOT / "contributions" / "haritha" / "results" / "source_artifact_manifest.csv"
REFERENCE_COMMIT = "256368b1ef1fb90e56e9764273f7b20401fdfdc4"
FIELDS = ("path", "category", "size_bytes", "sha256", "reference_commit")

# (category, glob pattern relative to the repository root). Patterns that
# match nothing are reported as an error rather than silently skipped.
SOURCES = (
    ("prediction_npz", "results/predictions/*.npz"),
    ("run_record_json", "results/runs/*.json"),
    ("summary", "results/summary.csv"),
    ("experiment_a", "results/expA_window_steps.csv"),
    ("experiment_a", "results/expA_window_pairs.csv"),
    ("experiment_a", "results/expA_saturation.csv"),
    ("experiment_b", "results/expB_order.csv"),
    ("reliability", "results/seed_statistics.csv"),
    ("reliability", "results/bootstrap_reliability.csv"),
    ("reliability", "results/metric_provenance.csv"),
    ("error_analysis", "results/error_analysis_per_class.csv"),
    ("error_analysis", "results/error_analysis_window_dip.csv"),
    ("error_analysis", "results/error_analysis_horizon_summary.csv"),
    ("error_analysis", "results/error_analysis_confusions.csv"),
    ("error_analysis", "results/error_analysis_examples.csv"),
    ("class_mapping", "results/audit/class_counts.csv"),
    ("dataset_audit", "results/audit/sample_counts.csv"),
    ("dataset_audit", "results/audit/sample_eligibility.csv"),
    ("dataset_audit", "results/audit/split_summary.csv"),
    ("hyperparameters", "results/hparams.json"),
    ("hyperparameters", "results/tuning_lstm.csv"),
    ("hyperparameters", "results/tuning_single.csv"),
    ("environment", "results/environment.json"),
    ("independent_audit", "results/audit_summary.csv"),
    ("configuration", "configs/experiments.yaml"),
    ("notebook", "notebooks/02_experiments.ipynb"),
    ("notebook", "notebooks/03_audit.ipynb"),
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def collect() -> list[dict[str, str]]:
    rows: dict[str, dict[str, str]] = {}
    for category, pattern in SOURCES:
        matches = sorted(REPO_ROOT.glob(pattern))
        if not matches:
            raise FileNotFoundError(f"no source artifact matches {pattern}")
        for path in matches:
            rel = path.relative_to(REPO_ROOT).as_posix()
            if rel.startswith("contributions/"):
                raise ValueError(f"contribution file must not be a source artifact: {rel}")
            if rel in rows:
                raise ValueError(f"duplicate source path: {rel}")
            rows[rel] = {"path": rel, "category": category, "size_bytes": str(path.stat().st_size),
                         "sha256": sha256(path), "reference_commit": REFERENCE_COMMIT}
    return [rows[key] for key in sorted(rows)]


def build() -> list[dict[str, str]]:
    rows = collect()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def read_manifest() -> list[dict[str, str]]:
    with MANIFEST.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check() -> list[str]:
    """Return a list of problems; an empty list means every source file is unchanged."""
    rows = read_manifest()
    problems = []
    paths = [row["path"] for row in rows]
    if paths != sorted(paths):
        problems.append("manifest is not sorted by path")
    if len(paths) != len(set(paths)):
        problems.append("manifest contains duplicate paths")
    for row in rows:
        path = REPO_ROOT / row["path"]
        if Path(row["path"]).is_absolute() or ".." in Path(row["path"]).parts:
            problems.append(f"non-relative path: {row['path']}")
        elif not path.is_file():
            problems.append(f"missing: {row['path']}")
        elif str(path.stat().st_size) != row["size_bytes"]:
            problems.append(f"size changed: {row['path']}")
        elif sha256(path) != row["sha256"]:
            problems.append(f"checksum changed: {row['path']}")
    return problems


def main(argv: list[str]) -> int:
    if argv[1:] == ["build"]:
        rows = build()
        total = sum(int(row["size_bytes"]) for row in rows)
        print(f"wrote {MANIFEST.relative_to(REPO_ROOT).as_posix()}: {len(rows)} files, {total} bytes")
        return 0
    if argv[1:] == ["check"]:
        problems = check()
        rows = read_manifest()
        print(f"checked {len(rows)} source files: " + ("PASS" if not problems else "FAIL"))
        for problem in problems:
            print("  " + problem)
        return 1 if problems else 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
