# Reproduction

Procedures for reproducing or independently checking results from this repository. Methodological caveats are in [METHODOLOGY.md](METHODOLOGY.md). Individual verification roles are in [CONTRIBUTIONS.md](CONTRIBUTIONS.md).

| Procedure | Needs data / features / GPU? | Entry point | Historical evidence |
|---|---|---|---|
| Full pipeline / notebook 02 with frozen runs | Annotations; videos or feature cache; GPU only if training missing runs | Notebooks 01 → 02 | Local reconstruction 2026-11-23 reused frozen runs (hashes unchanged) |
| Independent audit from saved artifacts | Annotations + features for sample rebuild; no training/GPU | [`notebooks/03_audit.ipynb`](../notebooks/03_audit.ipynb) | PASS → [`results/audit_summary.csv`](../results/audit_summary.csv) |
| Independent Experiment C metric check | Committed predictions only | [`scripts/reproduce_expc_w4_h025.py`](../scripts/reproduce_expc_w4_h025.py) | Viraat PASS at `6b7ca1a` |
| Single-frame training-history check | Run JSON histories only | [`scripts/verify_single_frame_training.py`](../scripts/verify_single_frame_training.py) | Integrated at `233d5fe` / artifacts under `results/reproducibility/single_frame/` |
| Independent single-frame retraining | Authorized feature cache + GPU | Contribution tree at `0f0c2e6` | Report under `results/reproducibility/single_frame/retraining/` |
| Independent Experiment A/B verification | Saved predictions (Haritha’s analyses) | Historical tree at `8047fe4` | Integrated summary at `88736d0` |
| Video-grouped bootstrap | Mapping CSV + 108 main predictions | [`scripts/video_grouped_bootstrap.py`](../scripts/video_grouped_bootstrap.py) | Artifact `results/video_grouped_bootstrap.csv` (PR #38 → `7b90f09`) |

The audit notebook recomputes A–C metrics, seed scores and the **individual-action** paired bootstrap (2,000 resamples of test-sample indices). That bootstrap does **not** account for within-video dependence. The audit does **not** cover the supplementary video-grouped bootstrap.

---

## 1. Full pipeline and notebook 02 execution

Requires MECCANO annotations, either videos (for feature extraction) or an existing float16 feature cache, and `ffmpeg` for extraction. A GPU is needed only when training runs that are not already present on disk.

1. `uv sync` (or equivalent) at the repository root
2. Download data with [`scripts/download_meccano.py`](../scripts/download_meccano.py) (see [DATA.md](DATA.md))
3. Execute [`notebooks/01_feature_extraction.ipynb`](../notebooks/01_feature_extraction.ipynb) once (or reuse an existing feature cache)
4. Execute [`notebooks/02_experiments.ipynb`](../notebooks/02_experiments.ipynb) for samples, experiments, reliability tables, cost and error analysis

Settings: [`configs/experiments.yaml`](../configs/experiments.yaml). Frozen learning rates and dropout: [`results/hparams.json`](../results/hparams.json).

**Committed artifacts versus fresh training.** Notebook 02’s `train_run` skips any configuration that already has both a run JSON and a prediction NPZ (`load_run` returns the existing record). With the repository’s committed `results/runs/` and `results/predictions/` present, re-executing notebook 02 **reuses** those frozen experimental runs: it does **not** retrain all 120 models. Derived tables and figures can still be recomputed from the saved predictions.

**Fresh training** of missing or deleted runs is supported by the same notebook: remove or omit the corresponding run/prediction pair and re-run; `train_run` will train that configuration and write new artifacts. That path needs a GPU (or a long CPU run) and must not be confused with the recorded reconstruction below.

**Recorded local reconstruction (2026-11-23).** That check CRC-verified all 20 videos, validated 8,857 annotations, regenerated all 20 float16 feature caches, and executed notebooks 01 and 02 successfully. Existing frozen experimental runs were reused; all 120 run-record and 120 prediction hashes remained unchanged. It does **not** imply that all 120 models were independently retrained. Local `data/` remains git-ignored.

---

## 2. Independent audit from saved artifacts

[`notebooks/03_audit.ipynb`](../notebooks/03_audit.ipynb) reconstructs eligibility/samples from local annotations, loads all 120 run/prediction pairs, recomputes canonical metrics and the 56 individual-action bootstrap comparisons, and writes [`results/audit_summary.csv`](../results/audit_summary.csv). The individual-action bootstrap resamples test-sample indices and does **not** model within-video dependence. The notebook performs no training, tuning, prediction writing or timing benchmarks.

**Needs:** `data/annotations/` (and local features/videos where the notebook asserts cache completeness). **Does not need:** GPU or retraining.

---

## 3. Independent Experiment C reproduction (no dataset)

Recomputes one reported Experiment C comparison from six committed prediction files:

- ordered LSTM, 4 s history vs single-frame baseline
- anticipation horizon 0.25 s; seeds 0, 1, 2
- primary metric: class-mean Top-5 recall

No MECCANO download, feature cache, notebook execution, training or GPU.

### Recorded independent execution

Viraat Chaudhary ran the unchanged script on an Apple M4 MacBook Air at revision `6b7ca1ae5b71635692e1ec4914f284949c5fd2b5` (Python 3.12.12, NumPy 2.5.5). The [execution log](reproduction/experiment_c_cross_member.txt) records machine, revision, command, six seed scores and **PASS**. On the 2,810-sample test set, ordered LSTM (4 s) and single frame reached 21.6808% and 18.7368% class-mean Top-5; the 2.9439 percentage-point gain exceeds the pooled seed SD of 1.0593 percentage points (descriptive, not a significance test).

### Setup at the verified revision

```bash
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
git checkout --detach 6b7ca1ae5b71635692e1ec4914f284949c5fd2b5
uv sync
```

Detached HEAD at that commit is expected for this read-only check.

### Run

```bash
uv run python scripts/reproduce_expc_w4_h025.py
```

Expected runtime is under a few seconds on CPU. Successful output ends with:

```text
gain (LSTM - single)=0.029439428660
pooled seed SD=0.010592831935
gain exceeds pooled seed SD: True
RESULT: PASS
```

The script exits nonzero and prints `RESULT: FAIL` if an artifact is missing or any recomputed value disagrees with the canonical tables.

---

## 4. Single-frame training-history verification

[`scripts/verify_single_frame_training.py`](../scripts/verify_single_frame_training.py) checks checkpoint selection on the 18 single-frame baseline/tuning run histories (540 epoch records). It does not need the dataset, feature cache, prediction NPZs or a GPU. Frozen reference revision for the check path documented with the integration: `256368b1ef1fb90e56e9764273f7b20401fdfdc4`.

```bash
uv run --locked python scripts/verify_single_frame_training.py --check
```

Use `--write` only to regenerate the supplemental diagnostics table/figure. Outputs: [`results/reproducibility/single_frame/training_diagnostics.csv`](../results/reproducibility/single_frame/training_diagnostics.csv), [`results/figures/single_frame_training_diagnostics.png`](../results/figures/single_frame_training_diagnostics.png).

All 18 checkpoints use the earliest epoch with maximum validation class-mean Top-5. Across 12 main runs, training loss falls from first to final epoch; selected epochs lie in 10–28; selected validation recall averages 0.81 percentage points above the final-epoch value (descriptive, not proof of overfitting). Integrated on main in PR #37 → `233d5fe`.

---

## 5. Independent single-frame head retraining

Viraat trained a fresh single-frame head (horizon 1 s, seed 0, 30 epochs) on Apple M4 MPS against the team’s authorized v1.0 frozen feature cache. Standardization, hyperparameters and validation-based selection matched the original run `main_single_last_h1.0_ordered_s0`.

The [retraining report](../results/reproducibility/single_frame/retraining/single_frame_h1_s0_retraining_report.json) records environment, hashes, selected epoch **15**, and test class-mean Top-5 **17.0735%**, with exact agreement of the eight evaluation metrics, training curves and prediction arrays (fresh NPZ byte-identical to the historical file). Checkpoint agreement refers to the selected epoch, not byte-identical historical weight files. This covers one fixed configuration only.

Full notebooks and arrays: historical contribution tree [`0f0c2e6`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/0f0c2e6c3c367bef506f2c5e6783a1dd00c0effc/contributions/viraat). Keep data, features and checkpoints out of Git.

---

## 6. Independent Experiment A/B verification (Haritha)

Naga Sai Haritha Gottumukkala independently recomputed Experiment A (60 runs; 24 bootstrap intervals) and Experiment B (48 ordered/shuffled pairs; 16 intervals) from saved float16 predictions. Aggregate metric differences versus canonical float16 scores were at most about `1.1e-16` (summation order). Differences versus historical float32 run records (67/720 A values; 77/1,152 B values) are consistent with true-class boundary ties after float16 serialization; original float32 probabilities were not retained, so that mechanism cannot be proved from the archives alone.

She also documented Experiment B’s final-frame and shared-RNG confounds and the exploratory window-flip versus seed-churn comparison (see [METHODOLOGY.md](METHODOLOGY.md)). Detailed methods and notebooks: historical tree [`8047fe4`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/8047fe49f1a8e2eef67c364114c14e833d69b908/contributions/haritha). Summary integrated on main in PR #36 → `88736d0`.

---

## 7. Video-grouped bootstrap (supplementary reliability)

The individual-action (sample-index) bootstrap in [`results/bootstrap_reliability.csv`](../results/bootstrap_reliability.csv) resamples 2,810 test actions independently and does **not** account for within-video dependence. [`scripts/video_grouped_bootstrap.py`](../scripts/video_grouped_bootstrap.py) instead resamples the **seven** test videos and recomputes all **56** A/B/C comparisons.

### Method

- Draw seven video IDs with replacement for each of **10,000** replicates (NumPy RNG seed **20261211**)
- When a video is redrawn, include all of its observations with that multiplicity
- Use the same video draw for both sides of a comparison and for seeds 0, 1, 2 (seeds are not resampled)
- Recompute class-mean Top-5 under the frozen present-class definition; report the seed-averaged gain A−B and the 2.5th / 97.5th percentiles
- No p-value; no multiple-comparison correction; intervals are descriptive

### Required inputs (no MECCANO videos, annotations, feature caches, GPU or training)

- [`results/test_sample_video_mapping.csv`](../results/test_sample_video_mapping.csv) — `sample_index`, `video_id`, `label` (2,810 rows)
- 108 `results/predictions/main_*.npz` files (tuning NPZs not required)
- [`configs/experiments.yaml`](../configs/experiments.yaml)
- [`results/seed_statistics.csv`](../results/seed_statistics.csv) (seed-score check)

```bash
uv run python scripts/video_grouped_bootstrap.py --from-mapping
```

Expected runtime is on the order of one to two minutes on CPU. The script writes [`results/video_grouped_bootstrap.csv`](../results/video_grouped_bootstrap.csv).

Successful output includes class coverage min/median/max **48 / 59 / 60** and direction counts **23** above zero / **31** containing zero / **2** below zero (versus 17 / 37 / 2 for the sample-index bootstrap; eight direction categories change). Selected grouped intervals:

| Comparison | Mean gain | Grouped 95% CI |
|---|---|---|
| A, τa=0.5 s, W=2−W=1 | −0.0130 (−1.30 pp) | −0.0267 to −0.0001 (−2.67 to −0.01 pp) |
| B, τa=0.25 s, W=4, ordered−shuffled | +0.0437 (+4.37 pp) | +0.0243 to +0.0753 (+2.43 to +7.53 pp) |
| B, τa=0.5 s, W=0.5, ordered−shuffled | −0.0144 (−1.44 pp) | −0.0247 to −0.0065 (−2.47 to −0.65 pp) |
| C, τa=0.25 s, W=4 vs single | +0.0294 (+2.94 pp) | +0.0088 to +0.0708 (+0.88 to +7.08 pp) |
| C, τa=0.5 s, W=4 vs single | +0.0225 (+2.25 pp) | −0.0024 to +0.0575 (−0.24 to +5.75 pp) |
| C, τa=1 s, W=4 vs single | +0.0104 (+1.04 pp) | −0.0054 to +0.0325 (−0.54 to +3.25 pp) |
| C, τa=2 s, W=2 vs single | +0.0158 (+1.58 pp) | +0.0085 to +0.0272 (+0.85 to +2.72 pp) |

Limitations: seven video groups; present-class averages omit absent classes; seeds fixed; 56 uncorrected comparisons. Merged with documentation in PR #38 → `7b90f09`.
