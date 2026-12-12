# Session handoff

> **Keep this file current.** Update it in every PR (what changed, the current state, what comes next) and at the end of every work session, so the next session can continue without re-reading the history. Newest state first; keep it precise (paths, commits, numbers), not a diary.

**Last updated:** 2026-12-12 · Video-grouped bootstrap supplementary analysis implemented locally on `verify-video-grouped-bootstrap` (awaiting human Git integration); scientific experiments and prior independent reproductions remain complete

## 1. Project in brief

DATA 255 (Section 22, Fall 2026) term project, Group 2: Drashti Shah, Viraat Chaudhary, Naga Sai Haritha Gottumukkala, Dhruvkumar Patel. Proposal: `DATA255_Group2_Project_Proposal.pdf` (not in the repo).

**Question:** how does the amount of past video (temporal context) affect the accuracy and computational cost of predicting the next action on MECCANO?
- **H1:** an ordered frame sequence beats a single frame, especially at longer horizons.
- **H2:** gains from more history shrink as older frames are added.

**Design (fixed by the proposal):** frozen ResNet-50 features; single-frame reference vs ResNet-50 + LSTM; Experiment A window 0.5/1/2/4 s, B ordered vs shuffled frames, C horizon 0.25/0.5/1/2 s plus cost; 3 seeds; primary metric class-mean Top-5 recall. A lightweight Transformer is an optional stretch (#18).

## 2. Where everything is

| What | Where |
|---|---|
| Repository | https://github.com/pateldhruv1672/meccano-temporal-anticipation (private) |
| Local clone (Mac) | `/Users/dhruv/SJSU/Deep Learning/meccano-temporal-anticipation` |
| Environment | `.venv` (uv, Python 3.12.6, torch 2.15.0, torchvision 0.29.2, MPS available); `uv sync` recreates it |
| Settings | `configs/experiments.yaml`: the only place experiment settings live |
| Data download | `scripts/download_meccano.py` (standard library only; macOS / Windows / Linux) |
| Annotations | `data/annotations/` (git-ignored) |
| Cached features | `data/features/<video>.npy` (frames × 2048, float16) + `<video>.json`; 20 videos, 301,054 frames, 1.1 GB (git-ignored) |
| Notebooks | `01_feature_extraction.ipynb` (done), `02_experiments.ipynb` (sections 1–10, Experiments A–C, reliability and error analysis done), `03_audit.ipynb` (independent frozen-artifact audit, done) |
| Results | `results/` (audit tables, 120 run records and prediction files, canonical summary, Experiment A–C tables/figures, provenance, reliability, error-analysis artifacts, `audit_summary.csv`); `results_smoke/` is git-ignored |
| Plan and tasks | `docs/ACTION_PLAN.md`, GitHub issues #1–#18 in milestones M1–M4 |
| Data provenance | `docs/DATA.md` (sources, sizes, CRC-32, terms) |
| Cross-member reproduction | `scripts/reproduce_expc_w4_h025.py`, instructions in `docs/REPRODUCTION.md`; independent **PASS** log at `docs/reproduction/experiment_c_cross_member.txt` |
| Video-grouped bootstrap | `scripts/video_grouped_bootstrap.py`, `results/test_sample_video_mapping.csv` (`sample_index`, `video_id`, `label`), `results/video_grouped_bootstrap.csv`; method and limitations in `docs/REPRODUCTION.md` |
| Single-frame supplemental verification | `scripts/verify_single_frame_training.py`, `results/reproducibility/single_frame/training_diagnostics.csv`, `results/figures/single_frame_training_diagnostics.png`; independent retraining report in `results/reproducibility/single_frame/retraining/` |

**Machine:** MacBook Pro, Apple M5 (10 cores), 16 GB RAM, macOS 26.5.1, about 27 GB free disk. `ffmpeg` and `gh` (logged in as `pateldhruv1672`) are installed.

## 3. Working rules (keep these)

- **One issue → one branch → one PR.** Branch `issue-<n>-<slug>` from an up-to-date `main`; PR body starts with `Closes #<n>` and lists what changed and the checks run; squash-merge into `main`.
- **Never delete branches** after merging (no `--delete-branch`, no `git branch -d`), on GitHub or locally.
- **Run the notebook end to end before every PR:** `cd notebooks && ../.venv/bin/jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 02_experiments.ipynb`. Commit it with its outputs; check that no cell has an error output; look at every new figure before committing.
- **Quick check first:** `SMOKE=1` runs every cell in minutes (results go to `results_smoke/`).
- **Settings only in the config.** Notebook code reads `configs/experiments.yaml`.
- **Test set:** scored once per configuration, only in main runs (`stage="main"`), after hyperparameters are frozen. Tuning runs (`stage="tune"`) never compute test predictions.
- **Coursework conventions:** describe AI help generically ("an AI coding assistant") in files and commits and do not name specific assistant products. Do not commit dataset files (videos, frames, annotations, features).
- **Keep this file updated** in each PR.

## 4. Done so far

| Issue | PR / commit | Result |
|---|---|---|
| #1 Environment, configs, run records | PR #19 → `a0741de` | `configs/experiments.yaml`; `run_id/save_run/load_run/load_predictions/all_runs` (JSON record + `.npz` val/test probabilities and labels); git commit and config SHA-256 recorded; `SMOKE=1` |
| #2 Data access and terms | direct commit `88596d1` (before the PR rule) | downloader with HTTP-range per-video download, resume and CRC-32 check, tested on macOS (interrupt and resume) and Linux; **not yet tested on Windows**; `docs/DATA.md`; README teammate setup |
| #3 Feature cache | PR #20 → `2bd89af` | 301,054 frames (6.97 h), every video aligned (decoded = ffprobe ≥ last annotated frame); 30.3 min on MPS at 166 frames/s; notebook 01 made cross-platform, and the new code path gives bit-identical features on video 0009 |
| #4 Data audit | PR #21 → `f8060e6` | split 11/2/7 confirmed; imbalance 578:1 (`check_booklet` 1,157 vs `put_objects` 2); 5 classes absent from val, 1 (`put_handlebar`) from test; median duration 1.2 s; about 1/3 of segments overlap the previous one; 146 share a start frame; previous onset median 1.75 s earlier (79% within 4 s) |
| #5 Samples and leakage | PR #22 → `9fbd215` | shared sample set (≥ 69 native frames before onset); 8 exact-duplicate copies dropped; kept train 5,042 / val 976 / test 2,810, no class lost; split-disjointness and index assertions pass; train-only standardisation (170,327 frames) |
| #6 Metrics | PR #23 → `c5a2364` | `evaluate`, `per_class_recall`, `confusion`, `ranked` (ties to the lower id); 7 hand-made checks pass; rules frozen in the README |
| #7 Training loop | PR #24 → `c96b8c6` | `AnticipationHead` (single 1,080,381 params, LSTM 3,181,629); `train_run`: AdamW, warm-up + cosine, label smoothing 0.1, batch 128, 30 epochs, best validation epoch kept; exact repeat with the same seed verified; about 0.1 s/epoch (single) and 2.1 s/epoch (LSTM, 16 frames) on CPU |
| #8 Single-frame baseline | PR for #8 | grid lr {3e-4, 1e-3, 3e-3} × dropout {0.3, 0.5}, τa = 1 s, seed 0, validation only; **frozen lr 3e-4, dropout 0.3** (val class-mean Top-5 0.212 at epoch 17; grid range 0.163–0.212); `results/hparams.json`, `results/tuning_single.csv`, `results/figures/tuning_single.png`; about 3 s per run |
| #9 LSTM baseline | PR for #9 | same grid at W = 2 s, τa = 1 s, seed 0, validation only; **frozen lr 1e-3, dropout 0.5** (val class-mean Top-5 0.256 at epoch 6; grid range 0.211–0.256; runner-up lr 3e-4 / dropout 0.5 at 0.251 is steadier); about 41 s per run; `results/tuning_lstm.csv`, `results/figures/tuning_lstm.png`. **All hyperparameters are now frozen in `results/hparams.json`.** |
| #7 follow-up: train on the Apple GPU | PR (branch `issue-7-gpu-training`) | `train.device: mps` (falls back to cuda, then cpu); data order and frame shuffles still drawn on the CPU; best checkpoint copied to CPU; run records store `device`. Benchmark: LSTM 16 frames 0.94 s vs 2.49 s per 40-step epoch (2.5×), 8 frames 0.51 vs 1.27 s, single frame unchanged. Same-seed repeat on MPS is identical (0.1356 twice). |
| #10 Experiment A | PR for #10 | 60 main runs on MPS (12 single frame + 48 ordered LSTM), 12.5 min. Canonical saved-prediction test class-mean Top-5: single frame 0.187 / 0.165 / 0.171 / 0.148 at τa 0.25 / 0.5 / 1 / 2 s; best LSTM 0.217 (4 s) / 0.188 (4 s, effectively tied with 1 s) / 0.181 (4 s) / 0.164 (2 s). Non-monotonic: the 2 s window dips at τa ≤ 1 s. H2: beyond about 1 s, gains are within seed SD at 3 of 4 horizons. Files: `results/summary.csv`, `expA_window_steps.csv`, `expA_window_pairs.csv`, `expA_saturation.csv`, `figures/expA_history_length.png`; statistics helpers `compare()`, `seed_rids()`, `test_hits()`. |
| #11 Experiment B | PR for #11 | 48 shuffled-order LSTM runs on MPS, 12 min. Ordered beats shuffled by more than the pooled SD in 9/16 conditions (CI above 0 in 6, below 0 in 1: τa 0.5 s, W 0.5 s). At τa 0.25 s the gap widens with the window (+0.044 at 4 s), and the shuffled LSTM stays within ±0.02 of the single frame everywhere. This supports the usefulness of structured temporal context, but the full-shuffle design does not isolate chronological ordering alone (see the independent review below). 16 uncorrected comparisons: descriptive. Files: `results/expB_order.csv`, `figures/expB_frame_order.png`. |
| #12 Experiment C | current work after `23bcb5d` | No new training: all 16 ordered-LSTM vs single-frame comparisons are recomputed from the saved float16 predictions. Gain exceeds pooled seed SD in 10/16 conditions; CI is above zero in 5 and below zero in 0. Best-window gains at τa 0.25 / 0.5 / 1 / 2 s are +0.029 / +0.022 / +0.010 / +0.016, so ordered history often helps but the gain does **not** grow with horizon. ResNet-50 at 400×224 is 14.698 GFLOPs/frame under the documented conv/linear convention. The verified full-notebook MPS comparison has full recomputation growing about 8.85→106.96 ms from 1→16 frames while streaming stays about 8.85–9.46 ms. CPU threads are pinned to 4; the nonlinear 16-frame CPU result is retained as the documented Apple/PyTorch NNPACK anomaly. Files: `results/expC_h1.csv`, `expC_cost.csv`, `expC_latency_raw.csv`, `figures/expC_horizon.png`, `figures/expC_accuracy_latency.png`. |
| #13 Seed statistics and reliability | current work after `6e6ba3a` | Saved float16 NPZ predictions are now the canonical reproducible metric source; historical run JSON metrics remain unchanged. Test class-mean Top-5 differs in 24/108 main runs after float16 storage (15 by >0.0001; maximum 0.003194). Across 56 uncorrected comparisons, gains exceed pooled seed SD in 30; descriptive paired-bootstrap CIs are above/contain/below zero in 17/37/2. By experiment: A 11/24 above SD and 6/17/1 CI directions; B 9/16 and 6/9/1; C 10/16 and 5/11/0. No t-test or significance claim. Files: `results/metric_provenance.csv`, `seed_statistics.csv`, `bootstrap_reliability.csv`; canonical `summary.csv`, A/B figures and single-frame-relative columns were reconciled. |
| #14 Error analysis | current work after `a4db4b2` | Canonical float16 predictions explain the non-monotonic W=2 s result without retraining. At τa=0.5 s, W=2 s is below W=1/W=4 s by 0.0130/0.0131 class-mean Top-5 and loses in 27/26 of 60 present classes; the five largest losses explain only 32.9%/35.2% of negative differences, so the dip is broad. Strong class imbalance can reverse conclusions from ordinary accuracy: at τa=0.25 s, single-frame sample Top-5 is 0.505 vs 0.402 for ordered W=4 s, while class-mean Top-5 is 0.187 vs 0.217. Frequent recurring confusions include `check_booklet ↔ align_objects`, `take_partial_model → check_booklet` and `plug_screw → align_objects/check_booklet`. Six examples were selected by a fixed seed-0 median-rank rule and visually checked against source frames; raw frames are deleted after creating the compact figure. Files: `results/error_analysis_per_class.csv`, `error_analysis_horizon_summary.csv`, `error_analysis_window_dip.csv`, `error_analysis_confusions.csv`, `error_analysis_examples.csv`, `figures/error_analysis_quantitative.png`, `figures/error_analysis_examples.png`. |
| #15 Independent audit | current work after `f936905` | `notebooks/03_audit.ipynb` independently reconstructs annotations, samples, the 108-main/12-tuning run grid, 228 saved prediction splits, canonical metrics, A/B/C results, all 56 seed/bootstrap comparisons, cost-artifact identities, and principal error-analysis claims. Overall status: **PASS**. It performs no training, tuning, prediction generation, or timing benchmarks; all 120 run and 120 prediction hashes remain unchanged. Notes: this clone runs Python 3.11.15 rather than the original 3.12.6; historical CPU tuning records retain their pre-MPS config hash; one selected LSTM tuning row has tiny float32-vs-float16 secondary-metric deltas, while its primary selection metric is unchanged. Files: `notebooks/03_audit.ipynb`, `results/audit_summary.csv`. |

### Independent Experiment A/B verification (Haritha)

The original team trained the models; Haritha independently verified the saved predictions and performed
the additional analyses below. Experiment A covered 60 runs (48 ordered LSTM and 12 single-frame
references) and reproduced all 24 bootstrap intervals. Experiment B covered 96 LSTM runs in 48 matched
ordered/shuffled pairs and reproduced all 16 intervals. There are 108 distinct main runs overall because
the 48 ordered runs are shared by A and B. Canonical metrics derived from the saved float16 predictions
were reproduced (aggregate differences were at most `1.1e-16` from summation order). Against the earlier
float32 run records, 67/720 Experiment A and 77/1,152 Experiment B metric values differ; every difference
is consistent with a true-class boundary tie after float16 serialization, but this cannot be proved because
the original float32 probabilities were not saved.

The Experiment B shuffle permutes every frame, so it changes both chronological order and whether the
most recent frame is the LSTM's final input. Frame shuffling also consumes the generator used for training
batch order: paired runs have the same minibatch order in epoch 1 and different orders in epochs 2–30.
Experiment B therefore supports the usefulness of structured temporal context but does not isolate
chronological ordering alone.

The 2 s history-window investigation is exploratory: the dip is absent from validation seed means at every
horizon and occurs against both neighbouring windows in all three test seeds only at the 0.5 s anticipation
horizon. Between-window prediction-flip rates (13.8–25.1%, mean 18.4%) and within-window seed-churn rates
(15.0–26.9%, mean 18.2%) are similar in size; this does not establish statistical equivalence or causality.
The analysis has three seeds and seven test videos, samples within a video are dependent, and the saved
archives have no sample identifiers. The [complete verification contribution](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/8047fe49f1a8e2eef67c364114c14e833d69b908/contributions/haritha)
retains the detailed methods, tests, tables and executed notebook.

![Prediction flips between windows versus churn between seeds](../results/figures/prediction_flips_vs_seed_churn.png)

*Exploratory comparison of sample-level Top-5 correctness flips caused by changing the history window
with churn between seeds at a fixed window. Similar magnitudes are descriptive, not an equivalence test.*

All branches are kept: `issue-1-environment`, `issue-3-features`, `issue-4-audit`, `issue-5-samples`, `issue-6-metrics`, `issue-7-training`, `issue-8-single-frame`, `issue-9-lstm`, `issue-7-gpu-training`, `issue-10-exp-a`, `issue-11-exp-b`.

### Independent single-frame verification and reproduction (Viraat)

- **#8/#15 training checks:** All 18 baseline/tuning histories (540 epoch
  records) use the earliest validation-selected maximum. Across 12 main
  baseline runs, loss falls from first to final epoch in 12/12, checkpoints
  occur at epochs 10–28, and selected validation recall exceeds final-epoch
  recall by 0.81 percentage points on average. Descriptive, not a proof of
  overfitting. Run `uv run --locked python scripts/verify_single_frame_training.py --check`.
- **#15 retraining:** One fresh 30-epoch single-frame head at a 1 s horizon,
  seed 0, on Apple M4 MPS with the original v1.0 frozen features. All 40
  cache feature/metadata hashes verified. Same selected epoch (15), identical
  saved prediction arrays, exact agreement of all eight validation/test
  metrics and the recorded training curves. Test class-mean Top-5 is
  17.0735%. The retraining report records the actual execution, not a new
  canonical experiment or a comparison of historical weight-file bytes.
- **#16 teammate evaluation:** The unchanged Experiment C script produced
  PASS at `6b7ca1a` on Viraat's Mac; gain 2.9439 percentage points against
  pooled seed SD 1.0593 percentage points. This is the independent evaluation
  check, not feature extraction.

See [REPRODUCTION.md](REPRODUCTION.md) for the precise scope and supporting evidence links. The [complete original contribution](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/0f0c2e6c3c367bef506f2c5e6783a1dd00c0effc/contributions/viraat)
retains both executed notebooks and detailed comparison artifacts.
Only supplemental training checks and independent execution evidence are
integrated here; the original models, results and canonical audit are unchanged.

## 5. Decisions and deviations to remember

- **Input frames:** the full 1920×1080 frame is resized to 400×224 (aspect kept, no centre crop), so hands and parts at the frame edges stay visible.
- **Encoder precision:** float16 weights and inputs on MPS, 2.1× faster than float32 autocast. An earlier one-video smoke run with autocast was discarded.
- **Window sampling:** 4 frames per second, so 0.5/1/2/4 s windows give 2/4/8/16 frames.
- **One shared sample set** for every condition. Exact duplicate annotations are counted once.
- **Training device:** main runs train on the Apple GPU (MPS), about 2.5× faster than the CPU for the LSTM, and repeat exactly with the same seed. The tuning runs of #8 and #9 were trained on the CPU before this switch (their records say so). Training-time costs in #12 must compare runs from the same device.
- **Test scoring is deferred to the main runs.** Issues #8 and #9 listed test metrics; to keep "test used once", they report validation tuning and diagnostics only, and the 3-seed test runs happen in #10–#12.
- **Validation is only 2 videos (976 samples, 56 classes):** expect noisy model selection and keep the tuning grid small.
- **Merge style:** squash. Dhruv may prefer merge commits; ask if unsure.
- **Notebook size:** `02_experiments.ipynb` is now over 200 KB; when reading it with a size-limited file reader, raise the limit or the JSON will be cut off.
- **LSTM selection caveat:** the chosen LSTM setting wins on a one-epoch validation peak; the runner-up is within noise. The pre-declared rule was kept; seeds will show the spread. Do not re-tune after seeing test results.
- **Two H2 readings are reported.** The step rule written before the runs (first failing step) is misleading when the curve dips, so the proposal-faithful reading (shortest window that no longer window beats by > pooled SD) is reported next to it. Both are in the notebook; neither replaces the other.
- **Test predictions exist** for all 108 main runs (12 single, 48 ordered LSTM, 48 shuffled LSTM). Experiment C reuses them; do not change hyperparameters, selection rules or evaluation definitions.
- **Metric provenance (#13):** run JSON metrics were computed on float32 probabilities before predictions were saved as float16. The JSON files remain immutable historical records; committed NPZ predictions are the canonical reproducible source for derived results and the future audit notebook. Reconciliation changes 24/108 main test values, with maximum absolute difference 0.003194. `summary.csv`, the A/B figures and all A–C statistical tables now use NPZ metrics consistently.
- **Reliability interpretation (#13):** pooled seed SD is a descriptive variability threshold, not a standard error or test. With only 3 seeds, no t-test is used. Paired bootstrap resamples the same 2,810 test-sample indices for both conditions and all seeds, not seeds themselves. Samples within the same 7 videos are dependent, and all 56 comparisons are uncorrected, so intervals are descriptive and no family-wise significance claim is made.
- **Pushing large commits:** prediction files make some commits about 25 MB, and one push failed with an SSL error. Push with `git -c http.version=HTTP/1.1 -c http.postBuffer=524288000 push` and retry; verify with `git ls-remote` before opening the PR.
- **Count CI directions separately** (`ci_low > 0` vs `ci_high < 0`); `ci_excludes_0` alone mixes better and worse.
- **Cost convention (#12):** multiply and add count as two FLOPs; convolution/linear/LSTM matrix operations are counted, while normalisation, activations, pooling, softmax and memory operations are not. Latency is model forward only (batch 1, inputs already resized/normalised), 5 warm-ups + 30 repeats, with MPS synchronisation. CPU intra-op threads are explicitly pinned and asserted to equal 4 immediately before profiling. Full recompute encodes every window frame; streaming encodes one new frame and reuses cached ResNet features.
- **CPU scaling anomaly (#12):** focused Apple-CPU diagnostics reproduced ResNet-50 latency of about 27.4/46.8/90.4/173/2,274 ms at frame batches 1/2/4/8/16. Batch 16 switches to `aten::_nnpack_spatial_convolution`; disabling NNPACK reduces it to about 334–350 ms. Keep the original default-backend measurement and label it platform/backend specific. The deployment conclusion relies primarily on the regular MPS scaling.
- **Error-analysis provenance (#14):** all quantitative artifacts use saved float16 predictions and average metrics over the three runs; they do not average probabilities into an ensemble. Frequency bins use eligible training samples: rare <20, medium 20–99, common ≥100. Confusion counts are accumulated across seeds. Entropy, Top-5 mass and ground-truth rank are descriptive uncertainty proxies, not calibration measures.
- **Qualitative protocol (#14):** seed 0 and six contrast categories were fixed first; candidates were selected nearest the median ground-truth-rank contrast with a stable sample-index tie-break and a new video where possible. Manual visual fields are explicitly descriptive and non-causal. The six reviewed examples support fine-part ambiguity and occlusion in individual cases; only two show visible viewpoint change, which is insufficient for a systematic camera-motion claim.
- **Independent audit (#15):** `03_audit.ipynb` is intentionally separate from notebook 02 and has no model, optimizer, training, tuning, prediction-writing, or timing code. It recomputes from annotations and saved float16 predictions, asserts all important invariants, and writes only `results/audit_summary.csv`.
- **Audit provenance notes (#15):** all 108 main records match the current config hash. The 12 validation-only CPU tuning records preserve their older config hash and predate the top-level `device` field (`env.train_device` still records CPU). In one selected LSTM tuning row, historical float32 class-mean Top-1 and Top-1 accuracy differ from saved-float16 recomputation by −0.000330688 and −0.00102459; the class-mean Top-5 selection metric is identical, so model selection is unaffected. Issue #14 probability proxies match within `1e-7` float32 serialization tolerance.
- **Issue #16 independent evaluation:** the standalone script recomputes Experiment C at W=4 s, τa=0.25 s from six committed NPZ files, checks exact seed/aggregate values against canonical CSVs, and needs no data/GPU/training. In addition to the original developer self-test, Viraat's actual independent PASS log now records the teammate, commit, environment and full output. See `docs/reproduction/experiment_c_cross_member.txt`; review the issue's broader checklist separately.

### Video-grouped bootstrap (supplementary statistical analysis)

Local implementation on branch `verify-video-grouped-bootstrap` (not yet staged/committed by the agent; human owns Git integration):

- Reconstructs the canonical 2,810-row test mapping; committed mapping keeps only `sample_index`, `video_id`, `label`.
- Runs 10,000 video-level paired bootstrap replicates (RNG seed `20261211`) for all 56 A/B/C comparisons.
- Direction counts: **23** above zero / **31** containing zero / **2** below zero; eight direction categories change versus the sample-index bootstrap.
- Present-class coverage across replicates: min 48, median 59, max 60.
- Does not retrain, regenerate predictions, or alter existing A/B/C CSVs, run records, or prediction NPZs.
- Reproduce without MECCANO data: `uv run python scripts/video_grouped_bootstrap.py --from-mapping`.

## 6. Next steps (in order)

1. Human Git integration of the video-grouped bootstrap artifacts and documentation updates on this branch (agent does not stage/commit/push).
2. Review the fresh retraining evidence for **#15**; record the independent evaluation sign-off for **#16** using the saved log. Reconcile #16's broader feature-extraction checklist before closing it.
3. Finish **#17** packaging: final report/presentation updates (report and slides not modified in this local integration pass), assistance disclosure.
4. **#18** only if time allows.

## 7. Open items

- A Windows teammate should run `py scripts/download_meccano.py --videos 0009` and report on #2.
- Cross-member evaluation reproduction (#16) has an actual independent PASS log. The issue's requested sign-off and reconciliation of its additional feature-extraction task remain to be recorded; do not close it automatically.
- **Full local reproduction passed (2026-11-23):** this Desktop clone reconstructed and CRC-verified all 20 videos, validated 8,857 annotations and 301,054 frames, regenerated all 20 float16 feature caches, then executed notebooks 01 and 02 end to end with the dedicated `.venv` kernel. All cells passed; all 120 run-record and 120 prediction hashes remained unchanged. The local `data/` cache and generated standardisation tensor remain git-ignored.
