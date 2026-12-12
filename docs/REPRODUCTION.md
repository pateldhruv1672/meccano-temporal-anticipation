# Independent cross-member reproduction

**Status: independent evaluation reproduced — PASS (Viraat Chaudhary, 2026-11-28).**

This check reproduces one reported Experiment C evaluation from six committed
prediction artifacts:

- ordered LSTM, 4 s history
- single-frame baseline
- 0.25 s anticipation horizon
- seeds 0, 1, and 2
- primary metric: class-mean Top-5 recall

It does not download MECCANO, read `data/`, extract features, run notebooks,
train models, or require a GPU.

## Recorded independent execution (#16)

Viraat ran the unchanged reproduction script on an Apple M4 MacBook Air at
revision `6b7ca1ae5b71635692e1ec4914f284949c5fd2b5` using Python 3.12.12
and NumPy 2.5.5. The [complete execution log](reproduction/experiment_c_cross_member.txt)
records the machine, revision, command, six seed scores and PASS verdict.
On the fixed 2,810-sample test set, ordered LSTM (4 s history) and single frame
at the 0.25 s anticipation horizon achieved 21.6808% and 18.7368%
class-mean Top-5 recall, respectively. The 2.9439 percentage-point gain exceeds
the pooled seed SD of 1.0593 percentage points; this is a descriptive comparison,
not a significance test.

This is the independently replicated evaluation required by the proposal.
It does not repeat feature extraction or retrain the models. Record the
teammate sign-off in [issue #16](https://github.com/pateldhruv1672/meccano-temporal-anticipation/issues/16)
and reconcile its broader feature-extraction checklist with the completed
scope before closing the issue.

## One-time setup

The person running this must be a teammate who did not write the pertinent
evaluation component.

Fresh clone:

```bash
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
git checkout --detach 6b7ca1ae5b71635692e1ec4914f284949c5fd2b5
uv sync
```

Existing clone:

```bash
git fetch origin
git checkout --detach 6b7ca1ae5b71635692e1ec4914f284949c5fd2b5
uv sync
```

Using the exact verified revision makes the result unambiguous. Checking out
this commit puts Git in detached-HEAD state; that is expected for this
read-only verification.

## Run

From the repository root:

```bash
uv run python scripts/reproduce_expc_w4_h025.py
```

Expected runtime is under 5 seconds on an ordinary CPU, with well under
100 MB additional memory. No GPU or local dataset is needed.

Successful output ends with:

```text
gain (LSTM - single)=0.029439428660
pooled seed SD=0.010592831935
gain exceeds pooled seed SD: True
RESULT: PASS
```

The output also reports the exact Git commit, Python and NumPy versions, all
six seed scores, both means, and both sample SDs. The script exits nonzero and
prints `RESULT: FAIL` if an artifact is missing or any recomputed value differs
from the canonical result.

## Send back

Send the project owner:

```text
Name:
Git commit:
Python version:
Full script output:
PASS or FAIL:
```

Do not summarize away a failure. Send the complete output so it can be retained
as genuine cross-member reproduction evidence.

## Supplementary single-frame training-history checks (#8, #15)

The existing `notebooks/03_audit.ipynb` remains the full prediction-level
audit. The additional [training verification script](../scripts/verify_single_frame_training.py)
extracts the training-history portion of the independent baseline verification.
It works against the frozen original artifacts at
`256368b1ef1fb90e56e9764273f7b20401fdfdc4` and requires neither the dataset
nor the feature cache, saved prediction arrays or a GPU.

From the repository root, after setting up the project's locked environment:

```bash
uv run --locked python scripts/verify_single_frame_training.py --check
```

The default/check mode reads the run histories, confirms that all 18 checkpoints
(12 main runs and 6 validation-only tuning runs) use the earliest epoch with
maximum recorded validation class-mean Top-5 recall, and checks the diagnostic
table and original input integrity. To regenerate only the supplemental table
and figure, replace `--check` with `--write`. The figure's appearance can vary
slightly with the plotting environment; no model is trained or evaluated.

- [Training diagnostics CSV](../results/reproducibility/single_frame/training_diagnostics.csv):
  12 main runs, training loss, selected and final validation recall, and
  selected epochs. Validation scores are the original training-time values,
  not a recomputation from saved float16 predictions.
- [Training diagnostics figure](../results/figures/single_frame_training_diagnostics.png):
  all 12 main runs, grouped by anticipation horizon, with the chosen
  checkpoints marked.

All 540 epoch records are complete and all 18 checkpoint checks pass.
Training loss decreases from the first to the final epoch in all 12 main
runs. All selected main-run epochs precede epoch 30 (range 10–28).
The selected checkpoint's validation recall is on average 0.81 percentage
points above the final-epoch value. These descriptive results support retaining
the validation-based checkpoint rule; they do not establish overfitting.

## Independent single-frame head retraining (#15)

Viraat also trained a fresh single-frame classification head on his Mac
using the original frozen, cached ResNet-50 features (team release v1.0).
The fixed comparison was `main_single_last_h1.0_ordered_s0` (1 s horizon,
seed 0, 30 epochs). The release manifest and all 40 feature/metadata files
were checked. Training-only standardization, the original hyperparameters,
and validation-based selection were retained, with no further tuning.

The [actual retraining report](../results/reproducibility/single_frame/retraining/single_frame_h1_s0_retraining_report.json)
contains the execution environment, reference revision, timings, provenance
hashes, selected epoch and comparison metrics. On Apple M4 MPS with Python
3.12.12 and PyTorch 2.15.0, the independently trained head selected epoch 15
and reproduced test class-mean Top-5 recall of 17.0735%. All eight evaluation
metrics, the recorded training/validation trajectories, and the stored
validation/test prediction arrays agreed exactly with the original run.
The complete fresh prediction NPZ was byte-identical to the historical
file. Checkpoint agreement refers to the selected epoch, not proof of
byte-identical historical weights. This check covers one fixed configuration,
not every model, seed or feature-extraction environment.

The report is the unchanged record of the original independent execution;
its local checkpoint path and execution revision are historical provenance.
To avoid duplicating canonical results, the freshly reproduced arrays and
full notebooks remain in the [complete independent contribution at `0f0c2e6`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/0f0c2e6c3c367bef506f2c5e6783a1dd00c0effc/contributions/viraat).
The [executed retraining notebook](https://github.com/pateldhruv1672/meccano-temporal-anticipation/blob/0f0c2e6c3c367bef506f2c5e6783a1dd00c0effc/contributions/viraat/notebooks/baseline_retraining.ipynb)
and the contribution README provide the instructions to rerun that experiment
from the pinned checkout with access to the team's authorized v1.0 cache.
Keep data, annotations, cached features, and checkpoints out of Git.
The fresh-training comparison addresses the retraining item in
[issue #15](https://github.com/pateldhruv1672/meccano-temporal-anticipation/issues/15);
the team should review the remaining issue requirements before closing it.

## Video-grouped bootstrap (supplementary reliability)

The sample-index paired bootstrap in `results/bootstrap_reliability.csv`
resamples the 2,810 eligible test actions independently. Those actions come
from only seven test videos, so within-video dependence is ignored. The
supplementary procedure in `scripts/video_grouped_bootstrap.py` instead
resamples **videos** and recomputes all 56 Experiment A/B/C comparisons.

### Method

- Resampling unit: one of the seven test video IDs
  (`0008`, `0009`, `0010`, `0011`, `0012`, `0019`, `0020`).
- For each of 10,000 replicates, draw seven video IDs with replacement
  (NumPy RNG seed `20261211`).
- When a video is drawn more than once, include all of its observations with
  that multiplicity.
- Use the same video draw for both sides of a comparison and for all three
  training seeds (0, 1, 2). Seeds are not resampled.
- On each replicate, recompute class-mean Top-5 recall under the frozen
  definition (stable descending score ranking; lower class ID wins ties;
  unweighted mean over classes present in that replicate).
- Report the mean seed-averaged gain A−B and the 2.5th / 97.5th percentiles
  of the replicate differences. No p-value and no multiple-comparison
  correction; intervals are descriptive.

### Required inputs

No MECCANO download, feature cache, GPU, training, or prediction regeneration:

- `results/test_sample_video_mapping.csv` — columns `sample_index`, `video_id`, `label` (2,810 rows)
- `results/predictions/main_*.npz` — the 108 main float16 prediction files
- `configs/experiments.yaml` — windows, horizons, seeds, Top-5
- `results/seed_statistics.csv` — used to confirm seed-level scores before bootstrapping

### Run

From the repository root, after `uv sync` (or an equivalent environment with
NumPy, pandas and PyYAML):

```bash
uv run python scripts/video_grouped_bootstrap.py --from-mapping
```

Expected runtime is on the order of one to two minutes on an ordinary CPU.
The script overwrites `results/video_grouped_bootstrap.csv`.

### Expected results

Successful output includes:

```text
loaded mapping from results/test_sample_video_mapping.csv (2810 rows)
loaded hit arrays for 108 prediction files
all 56 canonical seed-level comparison scores reproduced
wrote results/video_grouped_bootstrap.csv (56 rows)
class coverage across replicates: min=48, median=59.0, max=60
grouped CI directions: above_zero=23, contains_zero=31, below_zero=2
```

Direction counts across all 56 comparisons: **23** intervals wholly above
zero, **31** containing zero, **2** wholly below zero. Relative to the
sample-index bootstrap (17 / 37 / 2), eight comparison direction categories
change. Selected Table VII values (proportions; percentage points in
parentheses) include:

| Comparison | Mean gain | Grouped 95% CI |
|---|---|---|
| A, τa=0.5 s, W=2−W=1 | −0.0130 (−1.30 pp) | −0.0267 to −0.0001 (−2.67 to −0.01 pp) |
| B, τa=0.25 s, W=4, ordered−shuffled | +0.0437 (+4.37 pp) | +0.0243 to +0.0753 (+2.43 to +7.53 pp) |
| B, τa=0.5 s, W=0.5, ordered−shuffled | −0.0144 (−1.44 pp) | −0.0247 to −0.0065 (−2.47 to −0.65 pp) |
| C, τa=0.25 s, W=4 vs single | +0.0294 (+2.94 pp) | +0.0088 to +0.0708 (+0.88 to +7.08 pp) |
| C, τa=0.5 s, W=4 vs single | +0.0225 (+2.25 pp) | −0.0024 to +0.0575 (−0.24 to +5.75 pp) |
| C, τa=1 s, W=4 vs single | +0.0104 (+1.04 pp) | −0.0054 to +0.0325 (−0.54 to +3.25 pp) |
| C, τa=2 s, W=2 vs single | +0.0158 (+1.58 pp) | +0.0085 to +0.0272 (+0.85 to +2.72 pp) |

### Statistical limitations

- Only seven video groups: intervals remain wide and descriptive.
- Present-class averages omit classes absent from a replicate (about 48–60
  classes per replicate; median 59).
- Training-seed variation is not bootstrapped; seeds stay fixed.
- The 56 comparisons are uncorrected; do not treat interval coverage as a
  family-wise significance statement.
- This check does not retrain models or regenerate predictions.