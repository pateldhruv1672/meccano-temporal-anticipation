# How much history does action anticipation need?

Temporal context for next-action anticipation on **MECCANO** egocentric assembly videos.
DATA 255 (Section 22, Fall 2026), Group 2: Drashti Shah, Viraat Chaudhary, Naga Sai Haritha Gottumukkala, Dhruvkumar Patel.

**Research question.** How does the amount of previous video (temporal context) affect the accuracy and computational cost of predicting the next action?

> Work in progress. Plan and task list: [docs/ACTION_PLAN.md](docs/ACTION_PLAN.md) and the [issues](../../issues). Current state and next steps: [docs/HANDOFF.md](docs/HANDOFF.md) (updated in every PR).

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

All experiment settings live in `configs/experiments.yaml`.

## Evaluation rules (frozen before any test result)

Set in issue #6, before any model was scored on the test videos.

- **Primary metric:** class-mean Top-5 recall: for each action class present among the evaluated samples, the share of its samples whose true action is in the model's top 5; then the plain mean over those classes (60 classes on test, 56 on validation).
- **Secondary:** class-mean Top-1 recall, Top-1 and Top-5 accuracy, per-class recall, Top-1 confusion matrix.
- **Ranking:** by predicted probability; ties go to the lower class id.
- **Samples:** one shared set for every condition (`notebooks/02_experiments.ipynb`, section 2); 2,810 test samples.
- **Selection:** hyperparameters and checkpoints are chosen on the 2 validation videos only. The test videos are scored once per trained configuration, after these rules and the hyperparameters are frozen.
- **Reliability:** 3 seeds per main comparison; a gain counts when it exceeds the pooled seed standard deviation; 95% paired-bootstrap confidence intervals for differences.

## Data

MECCANO (Ragusa, Furnari, Farinella, *Computer Vision and Image Understanding*, 2023), official page https://iplab.dmi.unict.it/MECCANO/. We use only the RGB videos and the action temporal annotations (61 actions), with the published video-level split (11 train, 2 validation, 7 test videos). The dataset is not redistributed in this repository; please cite the authors when using it.
