# How much history does action anticipation need?

Temporal context for next-action anticipation on **MECCANO** egocentric assembly videos.
DATA 255 (Section 22, Fall 2026), Group 2: Drashti Shah, Viraat Chaudhary, Naga Sai Haritha Gottumukkala, Dhruvkumar Patel.

**Research question.** How does the amount of previous video (temporal context) affect the accuracy and computational cost of predicting the next action?

Scientific experiments A–C, seed/bootstrap reliability, error analysis, independent audit and cross-member reproduction are complete. Current state and remaining coursework packaging: [docs/HANDOFF.md](docs/HANDOFF.md) and [docs/ACTION_PLAN.md](docs/ACTION_PLAN.md).

## Headline results

Primary metric: **class-mean Top-5 recall** on the shared 2,810-sample test set (stable ranking; lower class ID wins ties).

- **History helps a little, mostly at short horizons.** At τa = 0.25 s, ordered LSTM with 4 s history reaches about 0.217 class-mean Top-5 versus about 0.187 for a single frame (+0.029). At τa = 2 s every window lies between about 0.154 and 0.164.
- **H2 (diminishing returns).** Beyond about 1 s of history, gains usually fall within seed variation. The 2 s window is non-monotonic at short horizons (notably τa = 0.5 s).
- **H1 (ordered sequence vs single frame).** Ordered LSTM beats the single frame beyond pooled seed SD in 10/16 window–horizon comparisons; sample-index bootstrap CIs are wholly above zero in 5/16 and never wholly below. The largest gain is at the *shortest* horizon, so the claim that the advantage grows with anticipation horizon is not supported.
- **Frame order / structure (Experiment B).** Ordered beats shuffled beyond seed SD in 9/16 conditions. The shuffle changes chronological order and which frame is last into the LSTM, so the result supports structured temporal context rather than chronological order alone.
- **Reliability.** Across 56 uncorrected A/B/C comparisons, sample-index paired bootstrap directions are 17 above zero / 37 containing zero / 2 below zero. A video-grouped bootstrap (7 videos, 10,000 replicates) yields 23 / 31 / 2; eight direction categories change. Intervals are descriptive.

Selected video-grouped 95% intervals (Table VII style; see [docs/REPRODUCTION.md](docs/REPRODUCTION.md) for the full procedure):

| Comparison | Mean gain | Grouped 95% CI |
|---|---|---|
| A, τa=0.5 s, W=2 − W=1 | −1.30 pp | −2.67 to −0.01 pp |
| B, τa=0.25 s, W=4, ordered − shuffled | +4.37 pp | +2.43 to +7.53 pp |
| B, τa=0.5 s, W=0.5, ordered − shuffled | −1.44 pp | −2.47 to −0.65 pp |
| C, τa=0.25 s, W=4 vs single | +2.94 pp | +0.88 to +7.08 pp |
| C, τa=0.5 s, W=4 vs single | +2.25 pp | −0.24 to +5.75 pp |
| C, τa=1 s, W=4 vs single | +1.04 pp | −0.54 to +3.25 pp |
| C, τa=2 s, W=2 vs single | +1.58 pp | +0.85 to +2.72 pp |

## Conclusions

1. Modest amounts of ordered egocentric history improve class-mean Top-5 anticipation over a strong single-frame baseline, especially near the action onset.
2. Extra history beyond about 1 s yields diminishing or unstable returns under this encoder and LSTM head.
3. Effects are small in absolute terms (typically ≤ about 0.03 class-mean Top-5) and sensitive to the resampling unit (action sample vs video).
4. Ordinary sample accuracy can reverse class-mean conclusions because of severe class imbalance on MECCANO.

## Limitations

- Seven test videos; actions within a video are dependent.
- Validation uses only two videos (noisy hyperparameter selection).
- Float16 committed predictions are the canonical metric source; a few historical float32 run-JSON values differ slightly after serialization.
- Bootstrap intervals (sample-index and video-grouped) are uncorrected and descriptive—not family-wise significance tests.
- Experiment B’s full-frame shuffle does not isolate chronology alone.
- Frozen ResNet-50 features; no end-to-end fine-tuning of the encoder.

## Quick start for teammates

### 1. Get the code and the environment

macOS / Linux:
```bash
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
curl -LsSf https://astral.sh/uv/install.sh | sh     # once, if you do not have uv
uv sync                                             # creates .venv with Python 3.12 and all packages
```

Windows (PowerShell):
```powershell
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"   # once, if you do not have uv
uv sync
```

Without uv: `python -m venv .venv`, activate it, then `pip install -r requirements.txt`.

GPU notes: on a Mac, PyTorch uses the Apple GPU (MPS) automatically. On Windows/Linux with an NVIDIA GPU, install the CUDA build of PyTorch after `uv sync` (see pytorch.org, e.g. `uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`); otherwise it runs on the CPU.

### 2. Download the data

One script, same command on every OS, standard-library Python only (it works before step 1 too):

```bash
python scripts/download_meccano.py                  # annotations only (65 KB)
python scripts/download_meccano.py --list           # sizes per split, downloads nothing
python scripts/download_meccano.py --videos test    # + the 7 test videos (3.7 GB)
python scripts/download_meccano.py --videos all     # + all 20 videos (11.9 GB)
python scripts/download_meccano.py --videos 0009    # + one video (good first test, 295 MB)
python scripts/download_meccano.py --verify         # re-check downloaded videos
```

On Windows use `py` instead of `python` if needed, or `uv run python scripts/download_meccano.py ...`.
Downloads resume after an interruption (run the same command again) and every video is checked against the CRC-32 stored in the official zip. You never need room for the whole 11.9 GB zip: videos are pulled out of it one at a time.

Files go to `data/annotations/` and `data/videos/` (git-ignored). Details, sizes and checksums: [docs/DATA.md](docs/DATA.md).

### 3. Run the notebooks

`ffmpeg` must be on PATH for feature extraction (`brew install ffmpeg` on macOS, `winget install Gyan.FFmpeg` on Windows).

| Notebook | What it does |
|---|---|
| `notebooks/01_feature_extraction.ipynb` | ResNet-50 features for every frame, cached in `data/features/` (run once) |
| `notebooks/02_experiments.ipynb` | Data audit, baselines, experiments A to C, statistics, cost, error analysis |
| `notebooks/03_audit.ipynb` | Recomputes every reported number from the saved predictions |

All experiment settings live in `configs/experiments.yaml`. Frozen hyperparameters: `results/hparams.json`.

## Reproduce key results without the dataset

Cross-member Experiment C evaluation (six NPZ files, no GPU/data):

```bash
uv run python scripts/reproduce_expc_w4_h025.py
```

Video-grouped bootstrap for all 56 A/B/C comparisons (mapping CSV + main predictions; no GPU/data):

```bash
uv run python scripts/video_grouped_bootstrap.py --from-mapping
```

Details, expected numbers and statistical limitations: [docs/REPRODUCTION.md](docs/REPRODUCTION.md).

## Evaluation rules (frozen before any test result)

Set in issue #6, before any model was scored on the test videos.

- **Primary metric:** class-mean Top-5 recall: for each action class present among the evaluated samples, the share of its samples whose true action is in the model's top 5; then the plain mean over those classes (60 classes on test, 56 on validation).
- **Secondary:** class-mean Top-1 recall, Top-1 and Top-5 accuracy, per-class recall, Top-1 confusion matrix.
- **Ranking:** by predicted probability; ties go to the lower class id.
- **Samples:** one shared set for every condition (`notebooks/02_experiments.ipynb`, section 2); 2,810 test samples.
- **Selection:** hyperparameters and checkpoints are chosen on the 2 validation videos only. The test videos are scored once per trained configuration, after these rules and the hyperparameters are frozen.
- **Reliability:** 3 seeds per main comparison; a gain counts when it exceeds the pooled seed standard deviation; 95% paired-bootstrap confidence intervals for differences (sample-index and supplementary video-grouped).

## Data

MECCANO (Ragusa, Furnari, Farinella, *Computer Vision and Image Understanding*, 2023), official page https://iplab.dmi.unict.it/MECCANO/. We use only the RGB videos and the action temporal annotations (61 actions), with the published video-level split (11 train, 2 validation, 7 test videos). The dataset is not redistributed in this repository; please cite the authors when using it.
