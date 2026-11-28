# Evidence provenance

Every later result in this contribution is computed from the source artifacts listed here.
Their SHA-256 fingerprints are in [`../results/source_artifact_manifest.csv`](../results/source_artifact_manifest.csv)
(265 files, 52,021,193 bytes). Rebuild or check it with `verify/provenance.py build` or `check`.

## Source

| Item | Value |
|---|---|
| Repository | `https://github.com/pateldhruv1672/meccano-temporal-anticipation` |
| Reference commit | `256368b1ef1fb90e56e9764273f7b20401fdfdc4` (`main`) |
| Contribution branch | `feature/haritha-lstm-verification` |
| Experiment configuration | `configs/experiments.yaml` (SHA-256 `bd422d4e…`, the same hash stored in all 108 main-run records) |
| Frozen hyperparameters | `results/hparams.json`: single frame lr 3e-4 / dropout 0.3; LSTM lr 1e-3 / dropout 0.5 |
| Environment of the original runs | `results/environment.json` and the `env` field of each run record (Python 3.12.6, torch 2.15.0, MPS) |

## Source notebook cells

`notebooks/02_experiments.ipynb`. Cell indices are 0-based positions in the notebook JSON.

| Cell | Content |
|---|---|
| 3 | `run_id`, `save_run`, `load_predictions`: artifact naming and NPZ format |
| 13 | Sample eligibility, `SAMPLES`, `frame_index` (window construction, oldest frame first) |
| 15 | `ranked`, `per_class_recall`, `evaluate`, `confusion`: frozen metric definitions |
| 19 | `AnticipationHead` (single-frame and LSTM models) |
| 20 | `shuffle_frames`, `predict`, `train_run` (training, checkpoint selection, shuffling) |
| 24, 26 | Hyperparameter tuning (validation only) |
| 30–35 | Experiment A main runs, summary, statistics, H2 readings, findings |
| 37–39 | Experiment B runs, comparison, findings |
| 46–47 | Metric provenance and reliability (#13) |
| 49–50 | Error analysis, including the class-level 2 s dip (#14) |

`notebooks/03_audit.ipynb` is the team's independent audit (#15). Its metrics are fingerprinted,
but it is not used as an input.

## Prediction artifacts

`results/predictions/<run_id>.npz`, compressed NumPy archives, loaded with `allow_pickle=False`.

| Set | Count | Keys | Shapes and dtypes |
|---|---|---|---|
| Main runs | 108 | `val_probs`, `val_labels`, `test_probs`, `test_labels` | test (2810, 61) float16 and (2810,) int16; val (976, 61) float16 and (976,) int16 |
| Tuning runs | 12 | `val_probs`, `val_labels` | val only; test was never scored |

The 108 main runs consist of 12 single-frame (`main_single_last_h{τa}_ordered_s{seed}`), 48 ordered LSTM
(`main_lstm_w{W}_h{τa}_ordered_s{seed}`) and 48 shuffled LSTM (`..._shuffled_s{seed}`).
W ∈ {0.5, 1.0, 2.0, 4.0}, τa ∈ {0.25, 0.5, 1.0, 2.0}, seed ∈ {0, 1, 2}. Window, horizon,
order and seed are encoded in the file name and run record; they are not stored inside the NPZ.

## Run records

`results/runs/<run_id>.json`: 108 main and 12 tuning records. Fields include `model`, `window_s`,
`horizon_s`, `order`, `seed`, `lr`, `dropout`, `epochs`, `best_epoch`, `frames`, `params`,
`device`, `train_seconds`, `n_train`, a 30-epoch `curve` (`train_loss`, `val_cm_top5`, `val_top1`),
float32-time metrics `val_*`/`test_*`, and `env` (git commit, config hash, versions).
The JSON metrics were computed before the float16 conversion; the team treats the NPZ files as
canonical (`results/metric_provenance.csv`). The tuning records carry an older config hash and no
top-level `device` field, as documented in `docs/HANDOFF.md`.

## Existing result tables (team-produced, fingerprinted, not modified)

| Category | Files |
|---|---|
| Canonical summary | `results/summary.csv` |
| Experiment A | `results/expA_window_steps.csv`, `results/expA_window_pairs.csv`, `results/expA_saturation.csv` |
| Experiment B | `results/expB_order.csv` |
| Reliability | `results/seed_statistics.csv`, `results/bootstrap_reliability.csv`, `results/metric_provenance.csv` |
| Error analysis | `results/error_analysis_per_class.csv`, `results/error_analysis_window_dip.csv`, `results/error_analysis_horizon_summary.csv`, `results/error_analysis_confusions.csv`, `results/error_analysis_examples.csv` |
| Class mapping | `results/audit/class_counts.csv` (`action_id`, `action` name, raw annotation counts per split) |
| Dataset audit | `results/audit/sample_counts.csv` (2,810 test samples, 60 classes; 976 validation, 56), `sample_eligibility.csv`, `split_summary.csv` |
| Tuning | `results/tuning_lstm.csv`, `results/tuning_single.csv` |
| Audit outcome | `results/audit_summary.csv` |

`class_counts.csv` holds raw annotation counts, which are slightly larger than the eligible sample
counts used for evaluation (for example, `check_booklet` has 771 test annotations). Per-class
support for metrics will be taken from the NPZ labels.

## Known methodological limitations

These were identified during the audit. Each will be re-checked against the source in the milestone named.

| Limitation | Source evidence | Re-checked in |
|---|---|---|
| Probabilities are stored as float16, which creates exact ties | `save_run` (cell 3) | M02–M04 |
| Ranking is a stable sort: tied scores go to the lower class ID | `ranked` (cell 15) | M03–M04 |
| Classes absent from the evaluated labels are excluded from class-mean recall (60 test, 56 validation) | `evaluate` (cell 15) | M03–M04 |
| The NPZ files contain no sample, video or segment identifiers | NPZ keys | M02 |
| Identical label arrays across runs do not by themselves prove the same sample order | — | M02 |
| Row alignment is supported by the pipeline: every run indexes the same `SAMPLES[split]` table | `frame_index` (cell 13) | M02 |
| Only three training seeds per condition | `configs/experiments.yaml` | all |
| Validation predictions come from checkpoints selected on validation; they are not held-out evidence | `train_run` (cell 20) | M06 |
| Test samples are dependent within 7 source videos; the bootstrap resamples samples, not videos | cell 45 text | M07, M12 |
| The shuffled condition permutes all frames, including the most recent one, so order and final-frame recency change together | `shuffle_frames` (cell 20) | M10 |
| Saved predictions allow metric verification, not model retraining | — | all |
| No model checkpoints are stored (`*.pt` is git-ignored; `train_run` keeps the best state in memory only) | `.gitignore`, cell 20 | M02 |
| No mean-pooling baseline exists in the repository | repository search | — |
