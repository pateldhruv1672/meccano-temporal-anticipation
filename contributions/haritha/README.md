# Independent verification of Experiments A and B

**Project:** How Much History Does AI Need? Temporal Context for Future Action Anticipation (MECCANO)
**Course:** DATA 255 Deep Learning, Group 2
**Contributor:** Naga Sai Haritha Gottumukkala
**Reference commit:** `256368b1ef1fb90e56e9764273f7b20401fdfdc4` (`main`, "Add cross-member reproduction procedure (#35)")

## Purpose

This directory holds my individual contribution: an independent check of the team's
history-length experiment (Experiment A) and frame-order experiment (Experiment B), followed
by analyses that the existing work does not cover. I did not train the LSTM models or run the original experiments.
Those are in `notebooks/02_experiments.ipynb` and the commits for issues #9–#11. My work reads their
saved outputs and recomputes the results with separately written code.

The evidence is the team's committed float16 prediction files (`results/predictions/*.npz`) and
run records (`results/runs/*.json`). No model is retrained, no dataset or feature cache is
downloaded, and no GPU is used. This checks the **saved predictions**; it does not
reproduce training. No model checkpoints are stored in the repository.

## Responsibilities

| ID | Responsibility |
|---|---|
| HARI-01 | Independent verification of Experiment A across windows, horizons and seeds |
| HARI-02 | Verification and investigation of the reported 2 s history-window dip |
| HARI-03 | Independent verification of Experiment B (ordered vs shuffled frames) |
| HARI-04 | Per-class temporal-context analysis and interpretation of hypothesis H2 |
| HARI-05 | Executed verification notebook with independently computed results |
| HARI-06 | LSTM methodology and Experiment A/B report sections |

Details, boundaries with teammates' work and completion criteria: [docs/CONTRIBUTION_SCOPE.md](docs/CONTRIBUTION_SCOPE.md).
Source evidence and known limitations: [docs/EVIDENCE_PROVENANCE.md](docs/EVIDENCE_PROVENANCE.md).

## Directory layout

```
contributions/haritha/
  README.md                       this file
  docs/CONTRIBUTION_SCOPE.md      responsibilities, boundaries, completion criteria
  docs/EVIDENCE_PROVENANCE.md     source artifacts, formats, known limitations
  verify/__init__.py              package for verification utilities
  verify/provenance.py            builds and checks the source-artifact manifest
  verify/artifacts.py             prediction-artifact inventory and integrity checks
  docs/ARTIFACT_INTEGRITY_REPORT.md      M02 checks, float16 ties, sample-alignment limits
  results/source_artifact_manifest.csv   SHA-256 of 265 original team artifacts
  results/artifact_inventory.csv         one row per run (120): metadata, shapes, ties, status
  results/artifact_integrity_summary.json  grid counts and check outcomes
  tests/  notebooks/  figures/    added in later milestones
```

## Status

**Done (M01):** directory structure, scope, evidence provenance, and SHA-256 fingerprints of
the original team artifacts.

**Done (M02):** inventory and integrity checks of all 120 prediction archives and run records.
- The grid is complete: 12 single-frame, 48 ordered-LSTM and 48 shuffled-LSTM main runs, plus 12 tuning runs.
- There are no FAIL results. The documented NOTE items are the tuning-record config hash, the absence of sample identifiers in the NPZ files, and the absence of checkpoints.
- Float16 ties are counted. See [docs/ARTIFACT_INTEGRITY_REPORT.md](docs/ARTIFACT_INTEGRITY_REPORT.md).

**Not yet done:** metric computation (M03 onward), Experiment A/B recomputation and every
analysis listed in the scope document. No accuracy or recall results are reported yet.

## Planned workflow

| Milestones | Work |
|---|---|
| M02–M04 | Artifact inventory and integrity, my own metric code, tests with edge cases |
| M05–M08 | Experiment A verification, validation vs test, 2 s dip and seed consistency, sample-level flips |
| M09–M11 | Experiment B verification, final-frame recency confound, per-class order sensitivity |
| M12 | H2 diminishing-returns contrast |
| M13–M16 | Executed notebook, LSTM methodology, report sections, final integrity checks |

## Reproducibility principles

- Original team files are read-only. `verify/provenance.py check` confirms they still match
  the recorded SHA-256 values.
- Metrics are recomputed from saved probabilities, not copied from summary tables.
- The ranking rule is stated explicitly: stable sort, so tied scores go to the lower class ID.
- Analyses designed after seeing test results are labelled exploratory.
- With three seeds, dependent test samples and many comparisons, intervals and counts are
  described, not presented as significance tests.

Reproduce from the repository root with the existing environment:

```bash
.venv/bin/python -I contributions/haritha/verify/provenance.py check   # source files unchanged (standard library)
.venv/bin/python -I contributions/haritha/verify/artifacts.py          # M02 inventory + integrity (NumPy, PyYAML)
```
