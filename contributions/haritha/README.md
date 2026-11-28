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

## Final status

**All six responsibilities are complete and submission-ready** (M01–M16). The final audit is in
[docs/FINAL_VERIFICATION.md](docs/FINAL_VERIFICATION.md).
- Every analysis regenerates byte-identically, the 60 tests pass, and the team's 265 source artifacts are unchanged.
- The executed notebook re-runs with 0 errors.
- **Remaining for the team:** add the external references listed in `FINAL_VERIFICATION.md` §5 when integrating the report sections.

## Reviewer guide

| If you want to… | Read |
|---|---|
| See everything in one place, with outputs | [notebooks/expAB_verification.ipynb](notebooks/expAB_verification.ipynb) |
| Use the report text | [docs/LSTM_METHODOLOGY.md](docs/LSTM_METHODOLOGY.md), [docs/REPORT_EXPERIMENTS_A_B.md](docs/REPORT_EXPERIMENTS_A_B.md) |
| Check what was verified and how reproducible it is | [docs/FINAL_VERIFICATION.md](docs/FINAL_VERIFICATION.md) |
| Inspect one analysis in detail | the per-milestone documents under `docs/` (listed under Status below) and their CSVs under `results/` |
| Re-run it | the commands at the end of this file. To review without overwriting the committed notebook, use `--output-dir /tmp` instead of `--inplace` |

## Responsibilities

| ID | Responsibility |
|---|---|
| HARITHA-01 | Independent verification of Experiment A across windows, horizons and seeds |
| HARITHA-02 | Verification and investigation of the reported 2 s history-window dip |
| HARITHA-03 | Independent verification of Experiment B (ordered vs shuffled frames) |
| HARITHA-04 | Per-class temporal-context analysis and interpretation of hypothesis H2 |
| HARITHA-05 | Executed verification notebook with independently computed results |
| HARITHA-06 | LSTM methodology and Experiment A/B report sections |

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
  verify/experiment_a.py          Experiment A verification (HARITHA-01)
  docs/EXPERIMENT_A_VERIFICATION.md  method, agreement, verified values, limitations
  verify/predictions.py           shared read-only loader for saved predictions (M06+)
  verify/validation_test.py       M06 validation vs test window curves
  verify/window_dip.py            M07 2 s dip size and class-level seed stability
  verify/prediction_flips.py      M08 sample-level flips vs seed churn
  docs/VALIDATION_TEST_COMPARISON.md, docs/TWO_SECOND_DIP_ANALYSIS.md, docs/PREDICTION_FLIP_ANALYSIS.md
  verify/experiment_b.py          M09 Experiment B verification (HARITHA-03)
  verify/frame_order.py           M10 replay of the shuffle's random streams (no training)
  verify/order_class_analysis.py  M11 per-class ordered-vs-shuffled seed consistency (HARITHA-04)
  docs/EXPERIMENT_B_VERIFICATION.md, docs/FRAME_ORDER_METHODOLOGY.md, docs/PER_CLASS_ORDER_ANALYSIS.md
  verify/hypothesis_h2.py         M12 exploratory diminishing-returns analysis for H2 (HARITHA-04)
  docs/HYPOTHESIS_H2_ANALYSIS.md  H2 definitions, results, evidence for/against, conclusion
  docs/ARTIFACT_INTEGRITY_REPORT.md      M02 checks, float16 ties, sample-alignment limits
  results/source_artifact_manifest.csv   SHA-256 of 265 original team artifacts
  results/artifact_inventory.csv         one row per run (120): metadata, shapes, ties, status
  results/artifact_integrity_summary.json  grid counts and check outcomes
  results/metric_smoke_verification.csv    smoke-check comparisons (42 rows)
  results/expA_*.csv                       per-run, condition, pairwise, agreement, discrepancies,
                                           validation-vs-test comparison
  results/window_dip_*.csv                 dip per seed, class stability, support bins
  results/window_prediction_flips.csv, results/within_window_seed_churn.csv
  results/expB_*.csv, results/frame_order_*.csv   M09-M11 tables
  results/h2_*.csv                M12 contrasts per seed and per horizon
  tests/test_*.py                 60 unittest cases (metrics + analysis helpers)
  figures/*.png                   M06-M12 figures
  notebooks/expAB_verification.ipynb   M13 executed verification notebook (HARITHA-05)
  docs/LSTM_METHODOLOGY.md        M14 LSTM methodology report section (HARITHA-06)
  docs/REPORT_EXPERIMENTS_A_B.md  M15 Experiment A/B report sections (HARITHA-06)
  docs/FINAL_VERIFICATION.md      M16 final audit: completion matrix, reproducibility, readiness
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

**Done (M05, HARITHA-01):** Experiment A verified from the saved predictions: 48 ordered-LSTM runs plus 12 single-frame reference runs, on validation and test.
- Every team value derived from the float16 predictions is reproduced: `summary.csv`, the step and pair tables, the Experiment A rows of `seed_statistics.csv` and `bootstrap_reliability.csv` (all 24 bootstrap intervals bit-exact), and `metric_provenance.csv`.
- The only differences beyond 1e-12 are 67 of 720 comparisons against the float32 run records. All are consistent with float16 rounding at observed ties involving the true class. The float32 probabilities were not saved, so this is not proven.
- Configuration is identical across windows.
- See [docs/EXPERIMENT_A_VERIFICATION.md](docs/EXPERIMENT_A_VERIFICATION.md).

**Done (M06–M08, HARITHA-02, exploratory):** investigation of the 2 s dip, all from saved predictions.
- **M06:** the test dip does not appear in validation seed means at any horizon, either at the selected checkpoint (validation is the checkpoint-selection set) or at epoch 30. Restricting test to the 56 validation classes leaves the test dip unchanged.
- **M07:** the dip is consistent across seeds only at τa = 0.5 s (3/3 seeds; both bootstrap intervals below zero).
  - Class-level changes are mostly unstable across seeds (cross-seed r from −0.39 to +0.43 across all eight comparisons; −0.25 to +0.43 at τa ≤ 1 s).
  - The number of classes agreeing in sign across all three seeds exceeds the permutation mean in 7 of 8 comparisons, and is reached by at most 5% of permutations in 4 (exploratory, uncorrected). The instability cannot simply be attributed to noise.
- **M08:** sample-level flip rates between windows (0.138–0.251) are similar in size to churn between seeds of one window (0.150–0.269). This is a descriptive comparison, not a test of equivalence.
  - Net accuracy and class-mean recall disagree in direction in 8 of 24 comparisons.
- No cause of the dip is established. See [docs/VALIDATION_TEST_COMPARISON.md](docs/VALIDATION_TEST_COMPARISON.md), [docs/TWO_SECOND_DIP_ANALYSIS.md](docs/TWO_SECOND_DIP_ANALYSIS.md) and [docs/PREDICTION_FLIP_ANALYSIS.md](docs/PREDICTION_FLIP_ANALYSIS.md).

**Done (M09, HARITHA-03):** Experiment B verified from the saved predictions: 48 ordered + 48 shuffled LSTM runs, on validation and test.
- Every team value derived from the float16 predictions is reproduced: `expB_order.csv`, the Experiment B rows of `seed_statistics.csv` and `bootstrap_reliability.csv` (all 16 bootstrap intervals bit-exact), `summary.csv` (to within 1.1e-16) and `metric_provenance.csv`.
- 77 of 1,152 float32 run-record values differ. All are consistent with float16 ties; this is not proven.
- Paired configuration is identical.
- Ordered beats shuffled in 13/16 conditions, by more than the pooled SD in 9/16. Bootstrap intervals are above zero in 6, contain zero in 9 and are below zero in 1.
- See [docs/EXPERIMENT_B_VERIFICATION.md](docs/EXPERIMENT_B_VERIFICATION.md).

**Done (M10):** frame-order methodology. The shuffle permutes all frames, including the most recent one; the latest frame stays last with probability 1/T (0.5, 0.25, 0.125, 0.0625), confirmed by replaying the code's random streams. Paired runs share their batch order only in epoch 1. **Experiment B therefore does not isolate order from final-frame recency.** A latest-frame-preserving control is described as future work. See [docs/FRAME_ORDER_METHODOLOGY.md](docs/FRAME_ORDER_METHODOLOGY.md).

**Done (M11, HARITHA-04, exploratory):** per-class ordered-minus-shuffled Top-5 recall for all 60 classes × 16 conditions, with reporting criteria fixed in advance.
- Strict three-seed sign agreement exceeds the permutation mean in 14/16 conditions; at most 5% of permutations reach it in 11.
- Several mid-frequency part-handling classes are reproducibly ordered-higher; the most frequent classes (`align_objects`, `take_bolt`, `take_partial_model`) are reproducibly shuffled-higher.
- Reproducibility rises with test support.
- No claim that any action inherently requires order. See [docs/PER_CLASS_ORDER_ANALYSIS.md](docs/PER_CLASS_ORDER_ANALYSIS.md).

**Done (M12, HARITHA-04, exploratory, not pre-registered):** H2 diminishing-returns analysis on the verified Experiment A predictions.
- The first doubling of history (0.5 → 1 s) is positive on average at every horizon; its interval excludes zero only at τa 0.25 and 0.5 s.
- The contrast D = gain(0.5→1 s) − gain(2→4 s) is indistinguishable from zero at every horizon on test and validation. Its bootstrap intervals all contain zero, and with 3 seeds the sign-flip reference cannot go below 1/8.
- The last doubling gains about as much as the first at 3 of 4 horizons, and the curves are non-monotone.
- Diminishing returns hold only per added second, which the doubling design largely implies.
- **H2 is neither confirmed nor refuted.** See [docs/HYPOTHESIS_H2_ANALYSIS.md](docs/HYPOTHESIS_H2_ANALYSIS.md).

**Done (M13, HARITHA-05):** [notebooks/expAB_verification.ipynb](notebooks/expAB_verification.ipynb) is a fully executed notebook (24 Markdown + 13 code cells, 0 errors, about 1.6 MB).
- **What it does:** it re-runs every verification module on the saved predictions and the full unit-test suite (60 tests).
- **Asserts:** after each section it checks the key findings of M02–M12, so the text cannot drift from the computed values.
- **Integrity check:** it confirms that the source fingerprints are unchanged and that every regenerated result table and figure is byte-identical to the committed version.
- **Reproducibility:** a second clean execution reproduced all 38 outputs exactly.

**Done (M14–M15, HARITHA-06):** two report sections, ready for the team to integrate into the final report. I did not edit the shared report.
- [docs/LSTM_METHODOLOGY.md](docs/LSTM_METHODOLOGY.md) covers the task, windows and horizons, samples and leakage checks, features, the architecture with equations and parameter counts, training and tuning, the shuffle, metrics and reproducibility.
- [docs/REPORT_EXPERIMENTS_A_B.md](docs/REPORT_EXPERIMENTS_A_B.md) covers Experiments A and B, the 2 s dip, H2, class-level order effects, the recency confound, verification and reproducibility, and the discussion.
- Every table value was cross-checked against the result CSVs. Both documents distinguish the team's work from this verification and include an AI-assistance disclosure.

**Done (M16):** final audit and submission readiness. See [docs/FINAL_VERIFICATION.md](docs/FINAL_VERIFICATION.md).
- All modules, the tests, provenance and the notebook were re-run.
- Two wording inconsistencies were corrected: the correlation-range scope and the class-coverage phrasing. No values changed.

## Milestones

| Milestones | Work |
|---|---|
| M02–M04 (done) | Artifact inventory and integrity, my own metric code, tests with edge cases |
| M05–M08 (done) | Experiment A verification, validation vs test, 2 s dip and seed consistency, sample-level flips |
| M09–M11 (done) | Experiment B verification, final-frame recency confound, per-class order sensitivity |
| M12 (done) | H2 diminishing-returns contrast |
| M13–M16 (done) | Executed notebook, LSTM methodology, report sections, final audit |

## Reproducibility principles

- Original team files are read-only. `verify/provenance.py check` confirms they still match
  the recorded SHA-256 values.
- Metrics are recomputed from saved probabilities, not copied from summary tables.
- The ranking rule is stated explicitly: exact ties go to the lower class ID, with no score perturbation.
- Analyses designed after seeing test results are labelled exploratory.
- With three seeds, dependent test samples and many comparisons, intervals and counts are
  described, not presented as significance tests.

Reproduce from the repository root with the existing environment. The notebook runs everything below and asserts the results (about 30 s on a laptop CPU):

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace contributions/haritha/notebooks/expAB_verification.ipynb
```

Individual steps:

```bash
.venv/bin/python -I contributions/haritha/verify/provenance.py check   # source files unchanged (standard library)
.venv/bin/python -I contributions/haritha/verify/artifacts.py          # M02 inventory + integrity (NumPy, PyYAML)
.venv/bin/python -I -B -m unittest discover -s contributions/haritha/tests -v   # all unit tests (60)
.venv/bin/python -I -B contributions/haritha/verify/smoke_metrics.py   # M03 real-artifact smoke check
.venv/bin/python -I -B contributions/haritha/verify/experiment_a.py    # M05 Experiment A verification
.venv/bin/python -I -B contributions/haritha/verify/validation_test.py # M06 (needs M05 outputs)
.venv/bin/python -I -B contributions/haritha/verify/window_dip.py      # M07 (needs M05 outputs)
.venv/bin/python -I -B contributions/haritha/verify/prediction_flips.py  # M08 (needs M05 outputs)
.venv/bin/python -I -B contributions/haritha/verify/experiment_b.py    # M09 Experiment B verification
.venv/bin/python -I -B contributions/haritha/verify/frame_order.py     # M10 shuffle replay (CPU torch RNG only)
.venv/bin/python -I -B contributions/haritha/verify/order_class_analysis.py  # M11 (needs M09 outputs)
.venv/bin/python -I -B contributions/haritha/verify/hypothesis_h2.py   # M12 (needs M05 outputs)
```
