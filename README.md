# How Much History Does AI Need?

**Temporal Context for Future Action Anticipation**

DATA 255 (Section 22, Fall 2026), Group 2 — San José State University
Drashti Shah, Viraat Chaudhary, Naga Sai Haritha Gottumukkala, Dhruvkumar Patel

## Research question

How do the amount and temporal structure of past visual observations affect future action anticipation accuracy and computational cost?

- **H1** hypothesizes that ordered temporal history improves anticipation recall relative to a single frame, particularly at longer anticipation horizons.
- **H2** hypothesizes that increasing history initially improves recall before producing diminishing returns.

**Action anticipation** scores the next action from observations that end before the action begins. **Action recognition** classifies an action from observations that overlap or include the action interval. This project studies anticipation on recorded MECCANO egocentric assembly videos. It does not evaluate live systems and does not establish deployment readiness.

Primary metric: class-mean Top-5 recall on a shared eligible test set (stable descending score ranking; lower class ID wins ties). Settings live in [`configs/experiments.yaml`](configs/experiments.yaml); frozen learning rates and dropout in [`results/hparams.json`](results/hparams.json). Methodological decisions, profiling protocol and statistical limitations are documented in [`docs/METHODOLOGY.md`](docs/METHODOLOGY.md).

## Method overview

All conditions use the same frozen ImageNet-pretrained ResNet-50 (`torchvision` `IMAGENET1K_V2`) encoder:

- Full 1920×1080 frames resized to 400×224 (approximately preserving the original aspect ratio; no centre crop)
- 2048-dimensional global-average-pooled features cached once as float16
- Features standardised with mean and standard deviation computed on training videos only
- Observation windows sampled at 4 frames per second from 12 fps native video

Temporal heads are trained independently on those cached features (AdamW, label smoothing 0.1, batch 128, 30 epochs). After each epoch the model is scored on validation; the kept checkpoint is the epoch with the highest validation class-mean Top-5 recall, with the earliest epoch retained on ties. Checkpoint selection uses validation only and is distinct from any retrospective comparison of test means. The shared encoder supplies identical visual inputs; projection and classifier weights are not shared across independently trained heads.

Each head applies a linear projection from 2048 to 512 dimensions, followed by ReLU and dropout. The single-frame condition classifies the projected final observed frame. The LSTM conditions apply the same projection to every frame in the window, process the resulting sequence through one LSTM layer with 512 hidden units, and classify from the final hidden state, with dropout before the linear classifier. The ordered condition processes frames chronologically, while the shuffled condition processes the same sampled frames in permuted order.

| Experimental condition | Role | Trainable parameters |
|---|---|---:|
| Single-frame | Reference baseline on the final observed frame | 1,080,381 |
| Ordered LSTM | Temporal head on chronological windows | 3,181,629 |
| Fully shuffled LSTM | Same LSTM design with permuted window order | 3,181,629 |

Parameter counts are from [`results/expC_cost.csv`](results/expC_cost.csv).

## Experimental design

Eligible samples require enough past frames for the longest window and horizon (`start ≥ 69` native frames) and drop exact duplicate annotation copies. Counts: 5,042 train / 976 validation / 2,810 test. Every main configuration is scored on the same 2,810 test examples (60 present classes).

| Experiment | Question | Factors |
|---|---|---|
| A | How does history duration change accuracy? | Windows 0.5, 1, 2, 4 s (ordered LSTM) |
| B | Does structured temporal context matter? | Ordered vs fully shuffled LSTM at each window × horizon |
| C | How does anticipation horizon change accuracy and cost? | Horizons 0.25, 0.5, 1, 2 s; FLOPs and latency profiling |

**Run inventory.** 36 main configurations × 3 seeds = 108 main runs (12 single-frame + 48 ordered LSTM + 48 shuffled LSTM), plus 12 validation-only tuning runs that never write test predictions. Experiment A trained the ordered/single grid; Experiment B newly trained the shuffled LSTM runs; Experiment C reuses existing ordered and single-frame predictions (no new training) and adds cost profiling.

## Main findings

Numbers below are recomputed from committed float16 predictions unless noted. Sources: [`results/summary.csv`](results/summary.csv), [`results/expC_h1.csv`](results/expC_h1.csv), [`results/expB_order.csv`](results/expB_order.csv), [`results/seed_statistics.csv`](results/seed_statistics.csv), [`results/expC_cost.csv`](results/expC_cost.csv).

**Short-horizon comparison (Experiment C).** At the 0.25 s horizon, the ordered 4 s LSTM reaches 21.68% class-mean Top-5 recall versus 18.74% for the single-frame baseline (gain 2.94 percentage points). Sample-weighted Top-5 accuracy moves in the opposite direction in this comparison (40.21% ordered LSTM vs 50.55% single frame), consistent with severe class imbalance on MECCANO.

**History duration (Experiment A).** The effect of temporal history depends on the anticipation horizon. Increasing the observation window improves class-mean recall in several conditions, but the relationship is nonmonotonic, with performance declining at intermediate windows before recovering. These findings suggest that additional context is not uniformly beneficial and do not establish a consistent diminishing returns threshold.

**Horizon and ordered history (Experiment C / H1).** Ordered LSTM exceeds the single-frame baseline by more than the pooled seed SD in 10 of 16 window–horizon comparisons. The largest mean gain is at the shortest horizon (0.25 s). H1 is only partially supported: ordered history improves class-mean Top-5 in several conditions, but the advantage does not increase consistently as anticipation horizon grows.

**Frame structure (Experiment B).** Ordered sequences have higher class-mean Top-5 recall than shuffled sequences in 13 of 16 comparisons; 9 of 16 gains exceed pooled seed SD. The control does not isolate chronology alone: full shuffling also changes which frame occupies the final position in the LSTM input sequence, and shuffle RNG consumption changes minibatch order after the first epoch relative to the paired ordered run.

**Error analysis.** The benefits of temporal context vary across action classes. Longer history improves recall for several less frequent actions while reducing performance on some common actions. The intermediate window performance dip is distributed across multiple classes rather than being attributable to a small number of outliers. Qualitative examples illustrate both successful anticipation and failures involving visually ambiguous actions and partially occluded components.

**Computation (Experiment C profiling).** On the measured Apple MPS platform, median model-forward latency at 16 frames is about 106.96 ms for full ResNet recomputation versus about 9.46 ms when cached features are reused for all but the newest frame ([`results/expC_cost.csv`](results/expC_cost.csv)). These figures exclude video decode, resize, disk I/O and host–device transfers; they are scoped inference measurements, not end-to-end deployment latency.

![History length](results/figures/expA_history_length.png)

![Anticipation horizon](results/figures/expC_horizon.png)

## Statistical reliability

Training variability and test-sampling uncertainty are reported separately.

- **Training seeds.** Each main configuration is trained with seeds 0, 1 and 2. Per-condition sample SDs and a pooled seed SD (for paired gains) appear in [`results/seed_statistics.csv`](results/seed_statistics.csv). A gain “exceeds pooled seed SD” is a descriptive threshold, not a significance test.
- **Individual-action bootstrap.** 2,000 paired resamples of the 2,810 test indices, shared across conditions and seeds ([`results/bootstrap_reliability.csv`](results/bootstrap_reliability.csv)). Across 56 uncorrected A/B/C comparisons: 17 intervals wholly above zero, 37 containing zero, 2 wholly below zero.
- **Video-grouped bootstrap.** 10,000 paired resamples of the seven held-out test videos (NumPy RNG seed `20261211`), with observation multiplicity when a video is redrawn ([`results/video_grouped_bootstrap.csv`](results/video_grouped_bootstrap.csv)). Same 56 comparisons: 23 above zero, 31 containing zero, 2 below zero. Present-class counts per replicate range from 48 to 60 (median 59).

Selected grouped 95% intervals (proportions converted to percentage points for readability):

| Comparison | Mean gain | Grouped 95% CI |
|---|---|---|
| A, τa=0.5 s, W=2 − W=1 | −1.30 pp | −2.67 to −0.01 pp |
| B, τa=0.25 s, W=4, ordered − shuffled | +4.37 pp | +2.43 to +7.53 pp |
| B, τa=0.5 s, W=0.5, ordered − shuffled | −1.44 pp | −2.47 to −0.65 pp |
| C, τa=0.25 s, W=4 vs single | +2.94 pp | +0.88 to +7.08 pp |
| C, τa=0.5 s, W=4 vs single | +2.25 pp | −0.24 to +5.75 pp |
| C, τa=1 s, W=4 vs single | +1.04 pp | −0.54 to +3.25 pp |
| C, τa=2 s, W=2 vs single | +1.58 pp | +0.85 to +2.72 pp |

All intervals are descriptive and uncorrected. This repository does not claim statistical significance for these comparisons.

## Results navigation

| Topic | Artifacts |
|---|---|
| Main results | [`results/summary.csv`](results/summary.csv) |
| History duration (A) | [`results/expA_window_pairs.csv`](results/expA_window_pairs.csv), [`results/expA_window_steps.csv`](results/expA_window_steps.csv), [`results/expA_saturation.csv`](results/expA_saturation.csv), [figure](results/figures/expA_history_length.png) |
| Frame structure (B) | [`results/expB_order.csv`](results/expB_order.csv), [figure](results/figures/expB_frame_order.png) |
| Horizon (C) | [`results/expC_h1.csv`](results/expC_h1.csv), [figure](results/figures/expC_horizon.png) |
| Computational cost | [`results/expC_cost.csv`](results/expC_cost.csv), [`results/expC_latency_raw.csv`](results/expC_latency_raw.csv), [figure](results/figures/expC_accuracy_latency.png) |
| Seed reliability | [`results/seed_statistics.csv`](results/seed_statistics.csv), [`results/bootstrap_reliability.csv`](results/bootstrap_reliability.csv) |
| Video-grouped bootstrap | [`results/video_grouped_bootstrap.csv`](results/video_grouped_bootstrap.csv), [`results/test_sample_video_mapping.csv`](results/test_sample_video_mapping.csv), [`scripts/video_grouped_bootstrap.py`](scripts/video_grouped_bootstrap.py) |
| Metric provenance | [`results/metric_provenance.csv`](results/metric_provenance.csv) |
| Error analysis | [`results/error_analysis_per_class.csv`](results/error_analysis_per_class.csv), [figure](results/figures/error_analysis_quantitative.png) |
| Independent audit | [`notebooks/03_audit.ipynb`](notebooks/03_audit.ipynb), [`results/audit_summary.csv`](results/audit_summary.csv), [figure](results/figures/audit_overview.png) |

The audit notebook independently recomputes Experiments A–C metrics, seed-level scores and the individual-action paired bootstrap from saved float16 predictions, then checks agreement with the committed result tables. It does not run or verify the supplementary video-grouped bootstrap; that procedure has its own standalone script.

## Installation and setup

### Environment

macOS / Linux:

```bash
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if needed
uv sync                                             # Python 3.12 environment from pyproject.toml
```

Windows (PowerShell):

```powershell
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # once, if needed
uv sync
```

Without uv: create a virtual environment, then `pip install -r requirements.txt`.

**GPU backends.** On Apple Silicon, PyTorch uses MPS when available. On Windows/Linux with an NVIDIA GPU, install a CUDA build of PyTorch after `uv sync` (see [pytorch.org](https://pytorch.org); for example `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`). Otherwise training and profiling run on CPU.

**FFmpeg.** Required only for feature extraction (`notebooks/01_feature_extraction.ipynb`): `brew install ffmpeg` on macOS, or `winget install Gyan.FFmpeg` on Windows. Place `ffmpeg` on `PATH`.

## Dataset access and notebook workflow

MECCANO uses the published video-level split: 11 train, 2 validation, 7 test videos (61 action classes). Raw videos and feature caches are git-ignored; see [`docs/DATA.md`](docs/DATA.md) for sources, sizes and CRC-32 checks.

```bash
python scripts/download_meccano.py                  # annotations only (~65 KB)
python scripts/download_meccano.py --list           # sizes per split; downloads nothing
python scripts/download_meccano.py --videos test    # + 7 test videos (~3.7 GB)
python scripts/download_meccano.py --videos all     # + all 20 videos (~11.9 GB)
python scripts/download_meccano.py --videos 0009    # + one video (~295 MB)
python scripts/download_meccano.py --verify         # re-check downloaded videos
```

On Windows, use `py` instead of `python` if needed, or `uv run python scripts/download_meccano.py ...`. Downloads resume after interruption; videos are checked against CRC-32 values in the official zip.

| Notebook | Role |
|---|---|
| [`notebooks/01_feature_extraction.ipynb`](notebooks/01_feature_extraction.ipynb) | Decode video, run frozen ResNet-50, cache features (once) |
| [`notebooks/02_experiments.ipynb`](notebooks/02_experiments.ipynb) | Samples, training, Experiments A–C, seed/bootstrap tables, cost, error analysis |
| [`notebooks/03_audit.ipynb`](notebooks/03_audit.ipynb) | Independent recomputation from saved predictions (no training) |

**Full pipeline reproduction** needs annotations, videos (for extraction) or an existing feature cache, and typically a GPU for training. **Saved-artifact reproduction** needs only committed predictions and result tables (commands below).

## Reproduce key results without downloading MECCANO

Independent Experiment C check (six prediction files; no dataset or GPU):

```bash
uv run python scripts/reproduce_expc_w4_h025.py
```

Video-grouped bootstrap for all 56 A/B/C comparisons (no MECCANO videos, annotations, feature caches, GPU or training):

```bash
uv run python scripts/video_grouped_bootstrap.py --from-mapping
```

Required inputs: [`results/test_sample_video_mapping.csv`](results/test_sample_video_mapping.csv) (`sample_index`, `video_id`, `label`), the 108 main prediction archives `results/predictions/main_*.npz`, [`configs/experiments.yaml`](configs/experiments.yaml), and [`results/seed_statistics.csv`](results/seed_statistics.csv). The 12 validation-only tuning prediction files are not required. Expected output includes 56 rows in [`results/video_grouped_bootstrap.csv`](results/video_grouped_bootstrap.csv), class coverage min/median/max of 48/59/60, and direction counts 23 / 31 / 2. Procedure and limitations: [`docs/REPRODUCTION.md`](docs/REPRODUCTION.md).

## Limitations and responsible use

- Seven test videos; actions within a video are dependent.
- Two validation videos and three training seeds limit selection stability and seed SD estimates.
- History-duration effects are non-monotonic; additional context is not uniformly beneficial.
- Experiment B confounds chronology with which frame occupies the final LSTM input position and with shared RNG / minibatch order after epoch 1.
- Canonical metrics use float16 prediction archives; some historical float32 run-JSON values differ after serialization ([`results/metric_provenance.csv`](results/metric_provenance.csv)).
- The visual encoder is frozen; onsets are taken from ground-truth annotations.
- No evaluation on an external dataset; no claim of deployment readiness.
- Raw MECCANO videos and ResNet feature caches are not distributed in this repository. The repository does include derived evaluation metadata (including the test-sample video mapping) so grouped bootstrap can be reproduced from saved predictions. Presence in a public or private git host does not by itself establish redistribution rights for MECCANO; follow the dataset authors’ terms and cite their paper ([`docs/DATA.md`](docs/DATA.md)).

## Contributions

| Member | Contributions |
|---|---|
| Dhruvkumar Patel | Project infrastructure, dataset access, feature extraction, data audit, sample construction, evaluation and training framework, baseline tuning, and original Experiments A and B |
| Drashti Shah | Experiment C, computational profiling, metric provenance, statistical reliability, video-grouped bootstrap, quantitative and qualitative error analysis, independent audit, reproduction infrastructure, and repository integration |
| Viraat Chaudhary | Independent Experiment C reproduction, single-frame training verification, checkpoint diagnostics, and independent baseline retraining |
| Naga Sai Haritha Gottumukkala | Independent Experiment A/B verification, history-duration analysis, prediction-instability analysis, and identification of frame-shuffling methodological limitations |

Original implementation and later independent verification are distinct roles in the table above. A permanent contribution and peer-review record is maintained in [`docs/CONTRIBUTIONS.md`](docs/CONTRIBUTIONS.md).

## References and assistance disclosure

**Dataset.** F. Ragusa, A. Furnari, G. M. Farinella. MECCANO: A multimodal egocentric dataset for humans behavior understanding in the industrial-like domain. *Computer Vision and Image Understanding*, 2023. https://doi.org/10.1016/j.cviu.2023.103764 — official page: https://iplab.dmi.unict.it/MECCANO/

**Encoder.** Frozen ImageNet-pretrained ResNet-50 from torchvision (`ResNet50_Weights.IMAGENET1K_V2`).

**Assistance.** Generative AI tools were used for technical clarification, coding guidance and suggestions, debugging, documentation refinement, and verification support. The team retained responsibility for research design, implementation decisions, experiment execution, validation, and interpretation of results. Reported numerical findings were verified against saved experimental artifacts, executed notebooks, and independent reproduction procedures.
