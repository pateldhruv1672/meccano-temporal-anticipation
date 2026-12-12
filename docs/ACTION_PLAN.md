# Action plan

Research question: how does the amount of past video (temporal context) affect the accuracy and computational cost of predicting the next action on MECCANO?

GitHub issues #1–#18 organized the original four proposal phases. Individual **completed** contributions differ in places from the original proposal owner column; see [`CONTRIBUTIONS.md`](CONTRIBUTIONS.md) for the verified record of implementation, independent verification and peer review. Squash merges consolidate many edits into single commits, so commit counts are not a measure of effort.

## Critical path (historical)

```
#1 environment --+
#2 data access --+--> #3 feature cache --> #4 audit --> #5 samples --> #6 metrics --> #7 training loop
                                                                                    |
                                +---------------------------------------------------+
                                v                                                   v
                   #8 single frame (tune on val)                       #9 LSTM (tune on val)
                                +-------------------------+-------------------------+
                                                          v
                     #10 Exp A history --> #11 Exp B order       #12 Exp C horizon + cost
                                                          v
                                   #13 seeds + statistics --> #14 error analysis
                                                          v
                       #15 audit notebook --> #16 teammate reproduction --> #17 deliverables
                                       (#18 Transformer: stretch / optional only)
```

## Issues and completion status

Proposal owners below are the original plan assignments. Status reflects repository evidence, not proposal ownership.

| Issue | Task | Proposal owner (historical) | Status |
|---|---|---|---|
| #1 | Environment, configuration and run records | Dhruvkumar Patel | **Complete** |
| #2 | Dataset access, terms and provenance | Drashti Shah (proposal) | **Complete** (downloader + [`DATA.md`](DATA.md); Windows smoke test not recorded in-repo) |
| #3 | Extract and cache ResNet-50 features | Proposal: Shah / pipeline Patel | **Complete** |
| #4 | Data audit of MECCANO | Drashti Shah (proposal) | **Complete** |
| #5 | Anticipation samples and leakage checks | Shah, Gottumukkala (proposal) | **Complete** |
| #6 | Evaluation pipeline and metrics | Dhruvkumar Patel | **Complete** |
| #7 | Training pipeline | Chaudhary, Gottumukkala (proposal) | **Complete** (implementation on main line; see CONTRIBUTIONS.md) |
| #8 | Single-frame baseline (val tuning) | Viraat Chaudhary (proposal) | **Complete** (frozen hparams; Viraat later independently verified/retrained—not original implementation) |
| #9 | LSTM baseline (val tuning) | Gottumukkala (proposal) | **Complete** (frozen hparams; Haritha later independently verified A/B—not original LSTM/A/B execution) |
| #10 | Experiment A: history length (H2) | Gottumukkala (proposal) | **Complete** (original execution; Haritha independent verification) |
| #11 | Experiment B: frame order | Gottumukkala (proposal) | **Complete** (original execution; Haritha independent verification) |
| #12 | Experiment C: horizon + cost (H1) | Dhruvkumar Patel (proposal) | **Complete** (Drashti Shah per CONTRIBUTIONS.md) |
| #13 | Seed reliability and statistics | Dhruvkumar Patel (proposal) | **Complete** (incl. metric provenance; Drashti Shah per CONTRIBUTIONS.md) |
| #14 | Error analysis | Dhruvkumar Patel (proposal) | **Complete** (Drashti Shah per CONTRIBUTIONS.md) |
| #15 | Audit notebook + single-frame verification/retrain evidence | Dhruvkumar Patel (proposal) | **Complete** (audit; Viraat training checks/retrain evidence) |
| #16 | Cross-member reproduction | Non-author teammate | **Scientific PASS recorded** (Viraat @ `6b7ca1a`); course issue checklist may still need human closure |
| #17 | Figures, README, report, presentation | All members | **Repository documentation complete** (README, METHODOLOGY, REPRODUCTION, CONTRIBUTIONS). Final report, presentation, peer assessments and course submission are **outside this repository** unless separately verified |
| #18 | Stretch: lightweight Transformer | Optional | **Not implemented** — optional future work, not a missing required experiment |

**Supplementary (post-#13 reliability).** Video-grouped bootstrap over seven test videos (10,000 replicates, RNG seed `20261211`) is implemented and documented ([`scripts/video_grouped_bootstrap.py`](../scripts/video_grouped_bootstrap.py); [`REPRODUCTION.md`](REPRODUCTION.md)). Optional **latest-frame-preserving shuffle** control for Experiment B was **not** implemented and remains optional future work ([`METHODOLOGY.md`](METHODOLOGY.md)).

## Fixed rules (set before any test result is seen)

- **Split:** published video-level split, 11 train / 2 validation / 7 test videos. Clips never cross splits.
- **Same samples everywhere:** only actions whose 4 s window at the 2 s horizon fits in the video; every condition is scored on that one set.
- **Same budget:** frozen ResNet-50 features, same projection, optimiser, schedule, epochs and batch size for every run.
- **Selection:** learning rate and dropout chosen on validation at τa = 1 s, seed 0, then frozen. Checkpoint = best validation class-mean Top-5 recall (earliest epoch on ties).
- **Primary metric:** class-mean Top-5 recall. Secondary: Top-1/Top-5 accuracy, per-class recall, confusion matrices.
- **Reliability:** 3 seeds; a gain counts when it exceeds the pooled seed SD; 95% paired-bootstrap CIs for differences (individual-action bootstrap; supplementary video-grouped bootstrap). No significance claims without a suitable test.
- **Test set:** scored once, after the rules above are frozen.

## Experiment grid

| | Windows (s) | Horizons (s) | Seeds | Runs |
|---|---|---|---|---|
| Single frame | last frame only | 0.25, 0.5, 1, 2 | 3 | 12 |
| LSTM, ordered (A, C) | 0.5, 1, 2, 4 | 0.25, 0.5, 1, 2 | 3 | 48 |
| LSTM, shuffled (B) | 0.5, 1, 2, 4 | 0.25, 0.5, 1, 2 | 3 | 48 |
| Validation tuning | single frame + LSTM at 2 s | 1 | 1 | 12 |

## Repository deliverables

- [`notebooks/01_feature_extraction.ipynb`](../notebooks/01_feature_extraction.ipynb), [`02_experiments.ipynb`](../notebooks/02_experiments.ipynb), [`03_audit.ipynb`](../notebooks/03_audit.ipynb)
- [`scripts/reproduce_expc_w4_h025.py`](../scripts/reproduce_expc_w4_h025.py), [`scripts/verify_single_frame_training.py`](../scripts/verify_single_frame_training.py), [`scripts/video_grouped_bootstrap.py`](../scripts/video_grouped_bootstrap.py), [`scripts/download_meccano.py`](../scripts/download_meccano.py)
- [`docs/DATA.md`](DATA.md), [`docs/METHODOLOGY.md`](METHODOLOGY.md), [`docs/REPRODUCTION.md`](REPRODUCTION.md), [`docs/CONTRIBUTIONS.md`](CONTRIBUTIONS.md)
- [`configs/experiments.yaml`](../configs/experiments.yaml), [`results/hparams.json`](../results/hparams.json)
- `results/`: 120 runs, 120 predictions, A/B/C tables, reliability CSVs, error analysis, figures

## Optional future work (not required for this project)

- Lightweight Transformer over the observation window (#18)
- Latest-frame-preserving shuffle control for Experiment B

## Historical risks (mitigations used)

| Risk | Mitigation used |
|---|---|
| Download size / disk | Stream one video at a time; no full zip retained |
| Memory | Float16 feature cache; on-the-fly batches |
| Two-video validation | Coarse tuning only; report seed variation; test once |
| Cross-member check | Independent Exp C PASS log retained in `docs/reproduction/` |
