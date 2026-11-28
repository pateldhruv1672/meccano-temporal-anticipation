# Single-frame baseline and reproducibility

**DATA 255 — Group 2 | Viraat Chaudhary | Fall 2026**

Branch: [`viraat-baseline-reproduction`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/viraat-baseline-reproduction)  
Reference project revision: [`256368b`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/commit/256368b1ef1fb90e56e9764273f7b20401fdfdc4)

This contribution covers the assigned single-frame baseline, training diagnostics, and independent reproducibility checks. The team implemented the original feature extraction, models and experiment grid in [02_experiments.ipynb](../../notebooks/02_experiments.ipynb). The work here verifies the existing baseline results, analyzes training behavior, and retrains one baseline configuration on a separate machine. It supplements the team's existing results without changing the original pipeline, selecting new hyperparameters, or repeating the LSTM history-window and frame-order investigations.

## 1. Baseline and training diagnostics (V2–V4)

The reference baseline predicts the next action from only the latest observed frame at the specified anticipation horizon. Frozen ImageNet ResNet-50 features (2,048 dimensions) feed a trainable 512-dimensional projection and classification head with 61 outputs. All conditions use the same eligible samples from the official MECCANO video-level split (11 training, 2 validation and 7 test videos). The primary metric, class-mean Top-5 recall, averages the within-class Top-5 recall across classes present in the evaluated split (56 validation and 60 test classes), giving each class equal weight despite class imbalance. Probability ties are resolved by lower class ID.

The [verification notebook](notebooks/baseline_verification.ipynb) independently recomputes metrics from the committed float16 predictions. It checks the selected validation checkpoint, the six validation-only tuning configurations, the 12 main baseline runs (four horizons × three seeds), and their four canonical summaries. The checks passed for all 30 saved validation/test splits and 540 epoch records. Source-artifact hashes remained unchanged. Derived metrics use the saved float16 probabilities, consistent with the team's canonical evaluation protocol; small differences from the original full-precision run logs do not constitute a failed reproduction.

### Baseline results

| Anticipation horizon | Test class-mean Top-5 recall (mean ± sample SD, %) | Selected epoch range |
| --- | ---: | ---: |
| 0.25 s | 18.74 ± 0.95 | 13–21 |
| 0.5 s | 16.53 ± 0.35 | 10–28 |
| 1 s | 17.06 ± 0.23 | 14–17 |
| 2 s | 14.82 ± 0.82 | 10–16 |

Each row summarizes seeds 0, 1 and 2. The highest observed mean occurs at 0.25 s; the 2 s mean is 3.92 percentage points lower. The sequence is not strictly monotonic. These are descriptive results from the fixed test split, not grounds for choosing a new horizon or tuning parameters on the test set.

The validation-only tuning check confirms the frozen learning rate of `0.0003` and dropout of `0.3`: the winning tuning run reached 21.19% validation class-mean Top-5 recall at epoch 17. None of the six tuning runs contains test predictions. In the 12 main runs, training loss decreased from the first to the final epoch, and every validation-selected checkpoint preceded epoch 30 (selected epochs 10–28). On average, validation class-mean Top-5 recall at the selected checkpoint was 0.81 percentage points above its final-epoch value. This supports using the validation-based checkpoint rule rather than automatically taking the final epoch; it does not by itself establish overfitting.

![Single-frame training diagnostics across horizons and seeds](results/single_frame_training_diagnostics.png)

Supporting files: [run-level checks](results/single_frame_run_checks.csv), [tuning checks](results/single_frame_tuning_checks.csv), [horizon summaries](results/single_frame_horizon_diagnostics.csv), and [verification report](results/baseline_verification_report.json).

## 2. Reproducibility (V1 and V5)

### Independent Experiment C check (V1)

The team's standalone reproduction script was executed on Viraat's MacBook Air (Apple M4, Python 3.12.12, NumPy 2.5.5) at revision [`6b7ca1a`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/commit/6b7ca1ae5b71635692e1ec4914f284949c5fd2b5). The check recomputed the 0.25 s anticipation-horizon comparison of an ordered 4 s LSTM and the single-frame baseline from six committed prediction files. On 2,810 test samples and 60 present classes, the three-seed means were 21.6808% and 18.7368%, respectively. The difference of 2.9439 percentage points exceeded the pooled seed SD of 1.0593 percentage points. The script returned **PASS** at its canonical tolerance of `1e-12`.

This verifies the saved evaluation result, not model training. Exceeding the pooled seed SD is a descriptive reliability criterion, not a formal significance test. See the [actual execution log](docs/reproduction_log.txt) and the team's [reproduction procedure](../../docs/REPRODUCTION.md). The original procedure describes the check as pending; the execution log here records its completion.

### Fresh single-frame head retraining (V5)

One prespecified configuration (`main_single_last_h1.0_ordered_s0`, 1 s horizon, seed 0) was retrained for 30 epochs on the Apple M4 GPU using PyTorch MPS. The [retraining notebook](notebooks/baseline_retraining.ipynb) reuses the team's published [ResNet-50 feature cache, v1.0](https://huggingface.co/datasets/dhruv1672/meccano-resnet50-features/tree/v1.0), checks all 40 feature/metadata files against its published manifest, verifies annotation provenance, and independently recomputes standardization from the 170,327 training-video frames only. The reconstructed eligible split contains 5,042 training, 976 validation and 2,810 test samples.

The original architecture, AdamW optimizer (learning rate `0.0003`, weight decay `0.01`), dropout (`0.3`), batch size 128, label smoothing `0.1`, warm-up/cosine schedule, and earliest-best validation checkpoint rule were retained from the [frozen experiment settings](../../configs/experiments.yaml). The 1,080,381-parameter head was initialized and trained anew. The frozen ResNet-50 encoder was not retrained. No model or hyperparameter choices were made from the test predictions.

| Check | Historical run | Fresh retraining |
| --- | ---: | ---: |
| Selected epoch | 15 | 15 |
| Validation class-mean Top-5 recall | 20.1440% | 20.1440% |
| Test class-mean Top-5 recall | 17.0735% | 17.0735% |
| Test class-mean Top-1 recall | 3.5622% | 3.5622% |
| Test Top-1 accuracy | 19.7509% | 19.7509% |
| Test Top-5 accuracy | 52.2064% | 52.2064% |

All eight compared validation/test metrics matched exactly, and the saved validation/test probability and label arrays were bit-identical. All 30 epochs matched the historical training-loss, validation class-mean Top-5 and validation Top-1 curves. The notebook reported `IDENTICAL_SAVED_PREDICTIONS_AND_CHECKPOINT`; here, checkpoint agreement means selection of the same epoch, not a claim of byte-identical historical model weights. Original source artifacts remained unchanged. Training and validation took approximately 3.99 seconds on the local MPS device, excluding cache verification and feature extraction. The timing is not a controlled hardware-speed comparison.

![Historical and fresh single-frame training curves](results/retraining/single_frame_h1_s0_training_comparison.png)

Supporting files: [retraining report and provenance](results/retraining/single_frame_h1_s0_retraining_report.json), [metric comparison](results/retraining/single_frame_h1_s0_comparison.csv), [fresh predictions](results/retraining/single_frame_h1_s0_retrained_predictions.npz), and [30-epoch training curve](results/retraining/single_frame_h1_s0_training_curve.csv).

The result provides an additional training-level reproducibility check for one fixed baseline condition, beyond the team's prediction-level audit. It does not establish exact retraining reproducibility for every seed, temporal model, feature-extraction device, or platform. The cache release identifies v1.0 as the original experiment features; the historical run record does not contain per-feature hashes.

## 3. Reproduction instructions

Run from the repository root using the project's locked `uv` environment (`uv sync --locked`). The original scripts, configuration, and results remain read-only inputs to these notebooks.

**V1:** Follow the [team procedure](../../docs/REPRODUCTION.md) in a separate checkout of the exact revision `6b7ca1ae5b71635692e1ec4914f284949c5fd2b5` and run `uv run python scripts/reproduce_expc_w4_h025.py`. The saved log records the actual result. No dataset or GPU is required.

**V2–V4:** No local dataset or GPU is required. Execute the notebook against the committed prediction files and run records:

```bash
uv run --locked python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=180 \
  contributions/viraat/notebooks/baseline_verification.ipynb
```

**V5:** Obtain the team's authorized v1.0 feature archive, extract it locally without changing its directory structure, and run:

```bash
mkdir -p data
unzip -n ~/Downloads/meccano-resnet50-features-v1.0.zip -d data
uv run --locked python -m nbconvert --to notebook --execute --inplace \
  --ExecutePreprocessor.timeout=600 \
  contributions/viraat/notebooks/baseline_retraining.ipynb
```

The expected cache root is `data/meccano-resnet50-features/`, with `features/`, `annotations/`, and the release manifest. The notebooks write results only inside this contribution folder; the fresh model checkpoint remains local under `data/reproduction/viraat/`. Do not commit the MECCANO annotations, feature cache, raw frames, videos, or local checkpoint.

## 4. Evidence and report handoff (V6)

| Commit | Evidence |
| --- | --- |
| [`eb893fe`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/commit/eb893fe) | Experiment C execution log |
| [`b0be4d0`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/commit/b0be4d0) | Baseline verification, validation checks, tables and training diagnostics |
| [`fbd9b5d`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/commit/fbd9b5d) | Executed baseline retraining notebook and fresh evaluation evidence |

Sections 1 and 2 provide the Baselines and Reproducibility material for the team report, with direct links to the supporting evidence. Relevant original project tasks are [#8](https://github.com/pateldhruv1672/meccano-temporal-anticipation/issues/8), [#15](https://github.com/pateldhruv1672/meccano-temporal-anticipation/issues/15), [#16](https://github.com/pateldhruv1672/meccano-temporal-anticipation/issues/16) and [#17](https://github.com/pateldhruv1672/meccano-temporal-anticipation/issues/17); this contribution supplements those tasks without changing their status. The team should keep the original experiment grid and canonical results as the primary evidence and include the required assistance disclosure in the report. Any integration into `main` requires team review and approval.
