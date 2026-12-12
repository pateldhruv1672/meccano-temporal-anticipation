# Team contributions

DATA 255 (Section 22, Fall 2026), Group 2 — San José State University  
Drashti Shah, Viraat Chaudhary, Naga Sai Haritha Gottumukkala, Dhruvkumar Patel

This record documents completed individual work, confirmed peer review, and reproducibility evidence for the MECCANO temporal action anticipation project. Proposal task owners in [`ACTION_PLAN.md`](ACTION_PLAN.md) are not always the same as the members who completed the corresponding implementation or verification. Squash-merged pull requests consolidate many edits into single commits, so commit counts are not used as a measure of effort. Git authorship alone does not establish every aspect of contribution; the entries below combine merged history with saved verification artifacts and team-confirmed review relationships.

## Individual contributions

### Dhruvkumar Patel

Original project infrastructure and early experimental execution:

- Environment configuration, experiment config, and run/prediction record utilities (PR #19 → `a0741de`)
- Dataset downloader and data provenance (direct commit `88596d1`; [`docs/DATA.md`](DATA.md); [`scripts/download_meccano.py`](../scripts/download_meccano.py))
- Frozen ResNet-50 feature extraction pipeline (PR #20 → `2bd89af`; [`notebooks/01_feature_extraction.ipynb`](../notebooks/01_feature_extraction.ipynb))
- Dataset audit, eligible sample construction, and leakage checks (PRs #21–#22 → `f8060e6`, `9fbd215`)
- Evaluation definitions and shared training framework (PRs #23–#24 → `c5a2364`, `c96b8c6`)
- Single-frame and LSTM baseline tuning; MPS training support (PRs #26–#28 → `ed6b161`, `45f004b`, `a002d48`)
- Original Experiment A and Experiment B execution (PRs #29–#30 → `205e908`, `23bcb5d`)

Relevant merge range for this phase: PRs #19–#30.

### Drashti Shah

Later experimental analysis, reliability work, audit/reproduction infrastructure, and repository integration:

- Experiment C anticipation-horizon analysis and computational profiling (PR #31 → `6e6ba3a`)
- Metric provenance reconciliation; statistical reliability and seed variability (PR #32 → `a4db4b2`)
- Quantitative and qualitative error analysis (PR #33 → `f936905`)
- Independent project audit notebook (PR #34 → `ac7570c`; [`notebooks/03_audit.ipynb`](../notebooks/03_audit.ipynb))
- Cross-member reproduction procedure (PR #35 → `256368b`; [`scripts/reproduce_expc_w4_h025.py`](../scripts/reproduce_expc_w4_h025.py); [`docs/REPRODUCTION.md`](REPRODUCTION.md))
- Supplementary video-grouped bootstrap implementation and verification (PR #38 → `7b90f09`; [`scripts/video_grouped_bootstrap.py`](../scripts/video_grouped_bootstrap.py))
- Final research README and contribution attribution (PR #39 → `1e27254`)
- Review of Haritha’s and Viraat’s independent verification and integration work (see peer review below)

### Viraat Chaudhary

Independent verification and reproducibility evidence (not original baseline implementation):

- Independent Experiment C evaluation from committed predictions (PASS at historical revision `6b7ca1ae5b71635692e1ec4914f284949c5fd2b5`; log in [`docs/reproduction/experiment_c_cross_member.txt`](reproduction/experiment_c_cross_member.txt))
- Single-frame training-history verification and checkpoint-selection diagnostics ([`scripts/verify_single_frame_training.py`](../scripts/verify_single_frame_training.py); [`results/reproducibility/single_frame/training_diagnostics.csv`](../results/reproducibility/single_frame/training_diagnostics.csv))
- Independent baseline retraining under frozen settings ([`results/reproducibility/single_frame/retraining/`](../results/reproducibility/single_frame/retraining/); fuller contribution tree at historical revision [`0f0c2e6`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/0f0c2e6c3c367bef506f2c5e6783a1dd00c0effc/contributions/viraat))

Integrated into the main line in PR #37 → `233d5fe`.

### Naga Sai Haritha Gottumukkala

Independent Experiment A/B verification and methodological analysis (not original LSTM training or original A/B execution):

- Independent verification of saved Experiment A/B predictions and bootstrap intervals
- History-duration and intermediate-window analysis; prediction-instability / seed-churn comparison ([`results/figures/prediction_flips_vs_seed_churn.png`](../results/figures/prediction_flips_vs_seed_churn.png))
- Identification of Experiment B confounds (final-frame position under full shuffle; shared RNG effects on minibatch order after the first epoch)
- Methodological interpretation retained with the verification contribution

Integrated into the main line in PR #36 → `88736d0`. Full verification branch evidence: historical revision [`8047fe4`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/8047fe49f1a8e2eef67c364114c14e833d69b908/contributions/haritha).

## Confirmed peer review

| Reviewer | Work reviewed | Scope |
|---|---|---|
| Naga Sai Haritha Gottumukkala | Dhruvkumar Patel’s Experiments A and B | Independent recomputation from saved predictions and bootstrap intervals; additional history-duration and instability analyses. Does not claim full model retraining. |
| Viraat Chaudhary | Drashti Shah’s Experiment C evaluation | Independent no-data reproduction of the W=4 s / τa=0.25 s ordered-LSTM vs single-frame comparison from six committed prediction files (PASS). Separate single-frame training checks and one frozen-setting baseline retrain. |
| Drashti Shah | Haritha’s verification and integration | Review of independent A/B verification artifacts and their integration (PR #36). |
| Drashti Shah | Viraat’s verification, retraining evidence, and integration | Review of Experiment C PASS log, training diagnostics, retraining report, and integration (PR #37). |

Not every component was independently retrained. Most verification recomputes metrics from committed float16 predictions; Viraat’s single-frame retrain is the documented exception for one fixed configuration.

## Reproducibility evidence by category

| Category | Evidence |
|---|---|
| Original model training | 108 main + 12 tuning run records and predictions under [`results/runs/`](../results/runs/) and [`results/predictions/`](../results/predictions/); notebooks [`01`](../notebooks/01_feature_extraction.ipynb) and [`02`](../notebooks/02_experiments.ipynb); PRs #19–#30 |
| Independent metric recomputation | [`notebooks/03_audit.ipynb`](../notebooks/03_audit.ipynb); [`results/audit_summary.csv`](../results/audit_summary.csv); Haritha’s A/B verification at `8047fe4` |
| Independent baseline retraining | Viraat’s report under [`results/reproducibility/single_frame/retraining/`](../results/reproducibility/single_frame/retraining/); contribution tree at `0f0c2e6` |
| Independent cross-member reproduction | [`scripts/reproduce_expc_w4_h025.py`](../scripts/reproduce_expc_w4_h025.py); PASS log at revision `6b7ca1a`; [`docs/REPRODUCTION.md`](REPRODUCTION.md) |
| Supplementary statistical analysis | Sample-index bootstrap in [`results/bootstrap_reliability.csv`](../results/bootstrap_reliability.csv); video-grouped bootstrap in [`scripts/video_grouped_bootstrap.py`](../scripts/video_grouped_bootstrap.py) and [`results/video_grouped_bootstrap.csv`](../results/video_grouped_bootstrap.csv) (PR #38 → `7b90f09`) |

Historical revisions cited above are preserved as evidence anchors and are not replaced by the current repository HEAD.
