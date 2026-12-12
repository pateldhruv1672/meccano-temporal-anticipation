# Action plan

Research question: how does the amount of past video (temporal context) affect the accuracy and computational cost of predicting the next action on MECCANO?

Every task is a GitHub issue. Milestones follow the proposal's four phases. Implementation runs on one machine (MacBook Pro, Apple M5, 16 GB), ordered so the expensive step (ResNet-50 over every frame) happens once.

## Order of work (critical path)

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
                                           (#18 Transformer: stretch only)
```

## Issues

| Issue | Task | Milestone | Proposal owner | Depends on |
|---|---|---|---|---|
| #1 | Environment, configuration and run records | M1 | Dhruvkumar Patel | none |
| #2 | Dataset access, terms and provenance | M1 | Drashti Shah | none |
| #3 | Extract and cache ResNet-50 features for all 20 videos | M1 | Drashti Shah (frame sampling); pipeline by Dhruvkumar Patel | #1, #2 |
| #4 | Data audit of MECCANO | M1 | Drashti Shah | #3 |
| #5 | Anticipation samples and leakage checks | M1 | Drashti Shah, Naga Sai Haritha Gottumukkala | #4 |
| #6 | Evaluation pipeline and metrics | M2 | Dhruvkumar Patel | #5 |
| #7 | Training pipeline: config-driven, fixed budget, validation checkpointing | M2 | Viraat Chaudhary, Naga Sai Haritha Gottumukkala | #6, #1 |
| #8 | Reference baseline: single-frame ResNet-50 | M2 | Viraat Chaudhary | #7 |
| #9 | Strong baseline: ResNet-50 + LSTM | M2 | Naga Sai Haritha Gottumukkala | #7 |
| #10 | Experiment A: history length (H2) | M3 | Naga Sai Haritha Gottumukkala | #8, #9 |
| #11 | Experiment B: frame order | M3 | Naga Sai Haritha Gottumukkala | #10 |
| #12 | Experiment C: anticipation horizon and computational cost (H1) | M3 | Dhruvkumar Patel | #8, #9 |
| #13 | Seed reliability and statistics | M3 | Dhruvkumar Patel | #10, #11, #12 |
| #14 | Error analysis and qualitative examples | M3 | Dhruvkumar Patel | #13 |
| #15 | Audit notebook: recompute every reported number; independent single-frame retraining evidence recorded | M4 | Dhruvkumar Patel | #13, #14 |
| #16 | Cross-member reproduction of a key result (**independent evaluation PASS recorded; review remaining checklist**) | M4 | A member who did not write the component (proposal: Resources) | #15 |
| #17 | Figures, README results, report and presentation (**README + reproduction docs updated for video-grouped bootstrap; report/presentation still pending**) | M4 | All members | #13, #14, #15 |
| #18 | Stretch: lightweight Transformer over the window | M4 | Any member, only if time allows | #10 |

## Fixed rules (set before any test result is seen)

- **Split:** published video-level split, 11 train / 2 validation / 7 test videos. Clips never cross splits.
- **Same samples everywhere:** only actions whose 4 s window at the 2 s horizon fits in the video; every condition is scored on that one set.
- **Same budget:** frozen ResNet-50 features, same projection, optimiser, schedule, epochs and batch size for every run.
- **Selection:** learning rate and dropout chosen on validation at τa = 1 s, seed 0, then frozen. Checkpoint = best validation class-mean Top-5 recall.
- **Primary metric:** class-mean Top-5 recall. Secondary: Top-1/Top-5 accuracy, per-class recall, confusion matrices.
- **Reliability:** 3 seeds; a gain counts when it exceeds the pooled seed SD; 95% paired-bootstrap CIs for differences (sample-index bootstrap in the main notebook; supplementary video-grouped bootstrap over the seven test videos). No significance claims without a suitable test.
- **Test set:** scored once, after the rules above are frozen.

## Experiment grid

| | Windows (s) | Horizons (s) | Seeds | Runs |
|---|---|---|---|---|
| Single frame | last frame only | 0.25, 0.5, 1, 2 | 3 | 12 |
| LSTM, ordered (A, C) | 0.5, 1, 2, 4 | 0.25, 0.5, 1, 2 | 3 | 48 |
| LSTM, shuffled (B) | 0.5, 1, 2, 4 | 0.25, 0.5, 1, 2 | 3 | 48 |
| Validation tuning | single frame + LSTM at 2 s | 1 | 1 | 12 |

## Deliverables in the repository

- `notebooks/01_feature_extraction.ipynb`: executed, with extraction logs and alignment checks
- `notebooks/02_experiments.ipynb`: audit, samples, models, all experiments, statistics, cost and error analysis, every table and figure as output
- `notebooks/03_audit.ipynb`: independently recomputes reported results from frozen artifacts; it never trains, tunes, or rewrites predictions
- `scripts/reproduce_expc_w4_h025.py` + `docs/REPRODUCTION.md`: fast no-data Experiment C evaluation reproduction; independent execution PASS retained in `docs/reproduction/experiment_c_cross_member.txt`
- `scripts/video_grouped_bootstrap.py` + `results/test_sample_video_mapping.csv` + `results/video_grouped_bootstrap.csv`: supplementary video-grouped paired bootstrap for all 56 A/B/C comparisons (10,000 replicates, RNG seed 20261211); no-data path via `--from-mapping`
- `scripts/verify_single_frame_training.py`: supplemental checkpoint and training-history check (18 runs, 540 epoch records); outputs in `results/reproducibility/single_frame/training_diagnostics.csv` and `results/figures/single_frame_training_diagnostics.png`
- `results/reproducibility/single_frame/retraining/single_frame_h1_s0_retraining_report.json`: independent 30-epoch single-frame head retraining comparison and actual execution provenance; full evidence linked from `docs/REPRODUCTION.md`
- `configs/experiments.yaml`: the single source of experiment settings
- `results/hparams.json`: frozen learning rate and dropout for single-frame and LSTM families
- `results/`: run records, predictions, `summary.csv`, figures under `results/figures/`

## Risks

| Risk | Mitigation |
|---|---|
| Download speed from the dataset server | Stream one video at a time; extraction resumes where it stopped |
| 30 GB free disk | Never store the 11.9 GB zip; delete each video after encoding |
| 16 GB memory | Features kept as float16 (about 1.5 GB); batches gathered on the fly |
| Validation set is only 2 videos | Use it only for coarse choices; report seed variation; test once |
| Cross-member reproduction (#16) | Independent evaluation PASS is recorded; retain teammate sign-off and reconcile the issue's additional feature-extraction checklist before closure |
