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
  verify/metrics.py               independent metric implementation (lexsort ranking)
  verify/smoke_metrics.py         limited smoke check of the metrics on 3 real runs
  tests/test_metrics.py           26 unittest cases for verify/metrics.py
  docs/METRIC_VERIFICATION.md     metric definitions, test and smoke-check results
  verify/experiment_a.py          Experiment A verification (HARI-01)
  docs/EXPERIMENT_A_VERIFICATION.md  method, agreement, verified values, limitations
  verify/predictions.py           shared read-only loader for saved predictions (M06+)
  verify/validation_test.py       M06 validation vs test window curves
  verify/window_dip.py            M07 2 s dip size and class-level seed stability
  verify/prediction_flips.py      M08 sample-level flips vs seed churn
  docs/VALIDATION_TEST_COMPARISON.md, docs/TWO_SECOND_DIP_ANALYSIS.md, docs/PREDICTION_FLIP_ANALYSIS.md
  docs/ARTIFACT_INTEGRITY_REPORT.md      M02 checks, float16 ties, sample-alignment limits
  results/source_artifact_manifest.csv   SHA-256 of 265 original team artifacts
  results/artifact_inventory.csv         one row per run (120): metadata, shapes, ties, status
  results/artifact_integrity_summary.json  grid counts and check outcomes
  results/metric_smoke_verification.csv    smoke-check comparisons (42 rows)
  results/expA_*.csv                       per-run, condition, pairwise, agreement, discrepancies,
                                           validation-vs-test comparison
  results/window_dip_*.csv                 dip per seed, class stability, support bins
  results/window_prediction_flips.csv, results/within_window_seed_churn.csv
  tests/test_*.py                 40 unittest cases (metrics + analysis helpers)
  figures/*.png                   M06-M08 figures
  notebooks/                      added in a later milestone
```

## Status

**Done (M01):** directory structure, scope, evidence provenance, and SHA-256 fingerprints of
the original team artifacts.

**Done (M02):** inventory and integrity checks of all 120 prediction archives and run records.
- The grid is complete: 12 single-frame, 48 ordered-LSTM and 48 shuffled-LSTM main runs, plus 12 tuning runs.
- There are no FAIL results. The documented NOTE items are the tuning-record config hash, the absence of sample identifiers in the NPZ files, and the absence of checkpoints.
- Float16 ties are counted. See [docs/ARTIFACT_INTEGRITY_REPORT.md](docs/ARTIFACT_INTEGRITY_REPORT.md).

**Done (M03–M04):** the metric implementation in `verify/metrics.py` and its tests.
- The module ranks with lexsort, sends ties to the lower class ID, keeps float16 ties as ties and excludes absent classes from class-mean recall.
- `tests/test_metrics.py`: 26 of 26 tests pass.
- Smoke check on 3 runs: matches the team's float16 class-mean Top-5 values 6/6 exactly, and the pre-serialization float32 run records 34/36. The 2 differences are consistent with one float16 Top-1 tie.
- See [docs/METRIC_VERIFICATION.md](docs/METRIC_VERIFICATION.md).

**Done (M05, HARI-01):** Experiment A verified from the saved predictions: 48 ordered-LSTM runs plus 12 single-frame reference runs, on validation and test.
- Every team value derived from the float16 predictions is reproduced: `summary.csv`, the step and pair tables, the Experiment A rows of `seed_statistics.csv` and `bootstrap_reliability.csv` (all 24 bootstrap intervals bit-exact), and `metric_provenance.csv`.
- The only differences beyond 1e-12 are 67 of 720 comparisons against the float32 run records. All are consistent with float16 rounding at observed ties involving the true class. The float32 probabilities were not saved, so this is not proven.
- Configuration is identical across windows.
- See [docs/EXPERIMENT_A_VERIFICATION.md](docs/EXPERIMENT_A_VERIFICATION.md).

**Done (M06–M08, HARI-02, exploratory):** investigation of the 2 s dip, all from saved predictions.
- **M06:** the test dip does not appear in validation seed means at any horizon, either at the selected checkpoint (validation is the checkpoint-selection set) or at epoch 30. Restricting test to the 56 validation classes leaves the test dip unchanged.
- **M07:** the dip is consistent across seeds only at τa = 0.5 s (3/3 seeds; both bootstrap intervals below zero).
  - Class-level changes are mostly unstable across seeds (cross-seed r between −0.25 and +0.43).
  - A small set of classes agrees more often than a permutation reference gives, so the variation is not simply noise.
- **M08:** sample-level flip rates between windows (0.138–0.251) are the same size as churn between seeds of one window (0.150–0.269).
  - Net accuracy and class-mean recall disagree in direction in 8 of 24 comparisons.
- No cause of the dip is established. See [docs/VALIDATION_TEST_COMPARISON.md](docs/VALIDATION_TEST_COMPARISON.md), [docs/TWO_SECOND_DIP_ANALYSIS.md](docs/TWO_SECOND_DIP_ANALYSIS.md) and [docs/PREDICTION_FLIP_ANALYSIS.md](docs/PREDICTION_FLIP_ANALYSIS.md).

**Not yet done:** Experiment B, per-class order sensitivity, H2, the notebook and the report sections (M09 onward).

## Planned workflow

| Milestones | Work |
|---|---|
| M02–M04 (done) | Artifact inventory and integrity, my own metric code, tests with edge cases |
| M05–M08 (done) | Experiment A verification, validation vs test, 2 s dip and seed consistency, sample-level flips |
| M09–M11 | Experiment B verification, final-frame recency confound, per-class order sensitivity |
| M12 | H2 diminishing-returns contrast |
| M13–M16 | Executed notebook, LSTM methodology, report sections, final integrity checks |

## Reproducibility principles

- Original team files are read-only. `verify/provenance.py check` confirms they still match
  the recorded SHA-256 values.
- Metrics are recomputed from saved probabilities, not copied from summary tables.
- The ranking rule is stated explicitly: exact ties go to the lower class ID, with no score perturbation.
- Analyses designed after seeing test results are labelled exploratory.
- With three seeds, dependent test samples and many comparisons, intervals and counts are
  described, not presented as significance tests.

Reproduce from the repository root with the existing environment:

```bash
.venv/bin/python -I contributions/haritha/verify/provenance.py check   # source files unchanged (standard library)
.venv/bin/python -I contributions/haritha/verify/artifacts.py          # M02 inventory + integrity (NumPy, PyYAML)
.venv/bin/python -I -B -m unittest discover -s contributions/haritha/tests -v   # all unit tests (40)
.venv/bin/python -I -B contributions/haritha/verify/smoke_metrics.py   # M03 real-artifact smoke check
.venv/bin/python -I -B contributions/haritha/verify/experiment_a.py    # M05 Experiment A verification
.venv/bin/python -I -B contributions/haritha/verify/validation_test.py # M06 (needs M05 outputs)
.venv/bin/python -I -B contributions/haritha/verify/window_dip.py      # M07 (needs M05 outputs)
.venv/bin/python -I -B contributions/haritha/verify/prediction_flips.py  # M08 (needs M05 outputs)
```
