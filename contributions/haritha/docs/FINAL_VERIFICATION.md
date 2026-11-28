# Final verification and submission readiness (M16)

**Contributor:** Naga Sai Haritha Gottumukkala, DATA 255 Group 2.
**Branch:** `feature/haritha-lstm-verification`.

| Reference | Commit |
|---|---|
| Team base | `256368b` (= local `origin/main` at the last fetch) |
| Last committed contribution audited before these corrections | `d63a04b` |

The audit was run on 2026-11-28 with the existing CPU environment. There was no GPU, no training and no downloads.

## 1. Responsibility completion

| Task | Deliverables | Notebook § | Commits | Status |
|---|---|---|---|---|
| **HARITHA-01**: Experiment A verification | `verify/experiment_a.py`; `results/expA_*.csv`; `docs/EXPERIMENT_A_VERIFICATION.md` | 5 | `ef446e2` (M05) | Complete |
| **HARITHA-02**: 2 s dip investigation | `verify/validation_test.py`, `window_dip.py`, `prediction_flips.py`; `results/expA_validation_test_comparison.csv`, `window_dip_*.csv`, `window_prediction_flips.csv`, `within_window_seed_churn.csv`; three figures; `docs/VALIDATION_TEST_COMPARISON.md`, `TWO_SECOND_DIP_ANALYSIS.md`, `PREDICTION_FLIP_ANALYSIS.md` | 6–8 | `be3570e`, `bab4b33`, `7284df7` (M06–M08) | Complete (exploratory) |
| **HARITHA-03**: Experiment B verification | `verify/experiment_b.py`, `frame_order.py`; `results/expB_*` and `frame_order_*.csv`; `figures/expB_independent_comparison.png`; `docs/EXPERIMENT_B_VERIFICATION.md`, `FRAME_ORDER_METHODOLOGY.md` | 9–10 | `dd24139`, `6c524eb` (M09–M10) | Complete |
| **HARITHA-04**: Per-class analysis and H2 | `verify/order_class_analysis.py`, `hypothesis_h2.py`; `results/expB_per_class_*`, `expB_class_*`, `h2_*.csv`; two figures; `docs/PER_CLASS_ORDER_ANALYSIS.md`, `HYPOTHESIS_H2_ANALYSIS.md` | 11–12 | `8125803`, `b4bf907` (M11–M12) | Complete (exploratory) |
| **HARITHA-05**: Executed notebook | `notebooks/expAB_verification.ipynb` | 1–14 | `009be86` (M13) | Complete |
| **HARITHA-06**: Report sections | `docs/LSTM_METHODOLOGY.md`, `docs/REPORT_EXPERIMENTS_A_B.md` | — | `6ddd5ad`, `466e16c` (M14–M15) | Complete; verified references added in the final corrections |

**Supporting foundation:**
- M01 `b6508e4`: scope and SHA-256 provenance.
- M02 `06ade39`: artifact integrity.
- M03 `d1995ac` and M04 `5ffdc53`: independent metrics and tests.

### Assignment-scope clarification

The original project action plan assigned Haritha implementation ownership for the training pipeline,
the LSTM baseline and Experiments A and B. Later, following Drashti's instructions, Viraat assigned the
six operational responsibilities evaluated here and explicitly authorized verification from the existing
saved predictions without retraining or downloading the dataset. He retained the single-frame baseline
and reproducibility work and required this contribution to remain on a separate branch. The later team
instructions define Haritha's updated individual scope. They do not imply that Haritha trained the
original models; model implementation and training remain attributed to the team.

## 2. Reproducibility results (this audit)

| Check | Command | Result |
|---|---|---|
| Source provenance | `.venv/bin/python -I contributions/haritha/verify/provenance.py check` | 265/265 team artifacts unchanged |
| All 10 analysis modules, in dependency order | `artifacts`, `smoke_metrics`, `experiment_a`, `validation_test`, `window_dip`, `prediction_flips`, `experiment_b`, `frame_order`, `order_class_analysis`, `hypothesis_h2` | all exit 0; 43 internal checks PASS, 0 FAIL; about 30 s |
| Determinism | `git status -- contributions/haritha/results contributions/haritha/figures` after regeneration | 27 result files and 6 figures byte-identical to the committed versions |
| Unit tests | `.venv/bin/python -I -B -m unittest discover -s contributions/haritha/tests -v` | 60 run, 0 failures, 0 errors |
| Notebook | executed from the repository into a temporary output file (`nbconvert --execute --output-dir <tmp>`); the committed notebook was not overwritten | 0 errors; 37 of 38 outputs identical to the committed notebook. The one difference is the environment table's "current HEAD", which records the execution-time commit (`b4bf907` when committed, `466e16c` now) |

## 3. Numerical and scientific audit

The key claims were cross-checked across the README, the methodology, the report, the notebook and the result CSVs:

| Claim | Verified value |
|---|---|
| Distinct trained main-run models | **108**: 12 single-frame + 48 ordered + 48 shuffled LSTM. Experiment A uses 60 and Experiment B uses 96; the 48 ordered runs are shared, not double-counted |
| Experiment A bootstrap intervals | 24/24 reproduced bit-exactly |
| Experiment B bootstrap intervals | 16/16 reproduced bit-exactly |
| Agreement with float16-derived team values | exact; `summary.csv` means and SDs within 1.1e-16 |
| float32 run-record differences | 67/720 (A) and 77/1,152 (B); described everywhere as *consistent with* float16 rounding at observed ties, never as proven |
| 2 s dip | absent from validation seed means at every horizon; present in some individual validation seeds (2 at τa 1 s, 1 at τa 2 s) |
| Permutation reference | M07: exceeds the permutation mean in **7/8**, reached by ≤ 5% of permutations in **4/8**. M11: **14/16** and **11/16** |
| Flips vs churn | 0.138–0.251 between windows vs 0.150–0.269 between seeds; stated as descriptive, not as equivalence |
| Experiment B | confounds order with final-frame recency and training batch order; stated in M10, M11, the report and the notebook |
| H2 | inconclusive; the first-doubling gain is positive at all 4 horizons, with intervals excluding zero at 2 |
| Model and data | 3,181,629 LSTM and 1,080,381 single-frame trainable parameters; 5,042 / 976 / 2,810 samples; 61 / 56 / 60 classes present; lr 1e-3 and dropout 0.5 (LSTM); 30 epochs; batch 128 |

**Corrections made in this audit** (genuine inconsistencies, values unchanged):

1. **Correlation range scope.**
   - **Problem:** the M07 document, the README and the notebook text said that cross-seed correlations of class-level window changes range from "−0.25 to +0.43", while the report says "−0.39 to +0.43".
   - **Recomputed:** −0.39 to +0.43 across all eight comparisons, and −0.25 to +0.43 at τa ≤ 1 s. The M07 document's own table already included the −0.39 values.
   - **Fix:** all three places now state both scopes. The notebook change edits one Markdown cell only; its executed outputs are untouched.
2. **Class coverage wording.**
   - **Problem:** `LSTM_METHODOLOGY.md` said "no class is lost through the eligibility rule". That is true, but it could be misread as every split containing all 61 classes.
   - **Fix:** it now states that filtering removes no class from any split in which the class is annotated. Validation and test contain 56 and 60 classes because 5 and 1 classes never occur in their annotations.
3. **README precision.** Three README status lines were tightened to match the detailed documents:
   - M07 now gives the 7/8 and 4/8 permutation counts instead of "agrees more often than a permutation reference";
   - M08 says flip rates are "similar in size", not "the same size", and that this is not a test of equivalence;
   - M12 says the first-doubling gain is positive on average at every horizon, with intervals excluding zero at two, instead of "helps at every horizon".

## 4. Repository and PR readiness

All checks are read-only.

| Check | Result |
|---|---|
| Branch | `feature/haritha-lstm-verification`, tracking `origin/feature/haritha-lstm-verification`, 0 ahead / 0 behind before this audit's edits |
| Diff against base `256368b` | Final corrected working tree: 72 files, +11,647 lines, **all under `contributions/haritha/`**; 0 team files changed. The preceding committed head `d63a04b` contained 72 files and +11,594 lines. |
| Size | 4.0 MB; largest file is the notebook (1.59 MB); no other file above 1 MB |
| Hygiene | no secrets, personal machine paths, e-mail addresses, `__pycache__`, `.DS_Store` or checkpoints tracked |
| Links | 36 relative Markdown links and figure paths resolve; the added academic links use DOI or official publisher/CVF/OpenReview targets |
| Task identifiers | only HARITHA-01 to HARITHA-06; no obsolete IDs |
| Merge conflicts | none expected: every changed path is new and inside `contributions/haritha/` |

**Remote limitations:**
- The comparison with `origin/main` uses the last local fetch (12:06 today). The live GitHub state was not queried.
- The team rule is that this branch is **not merged** into `main`.

## 5. Integration requirements for the team report

**References.** The methodology and Experiment A/B report sections now cite verified primary sources:

| Reference | Status |
|---|---|
| **MECCANO** | Ragusa, Furnari and Farinella (2023), doi:10.1016/j.cviu.2023.103764; matches `docs/DATA.md` and the official dataset publication |
| **Class-mean Top-5 recall** | Furnari, Battiato and Farinella, *ECCV Workshops* (2018/2019 proceedings), doi:10.1007/978-3-030-11021-5_24; the paper explicitly defines Top-*k* recall for egocentric action anticipation |
| **ResNet-50** | He et al., CVPR 2016, doi:10.1109/CVPR.2016.90 |
| **LSTM** | Hochreiter and Schmidhuber, *Neural Computation* 9(8), 1997, doi:10.1162/neco.1997.9.8.1735 |
| **AdamW** | Loshchilov and Hutter, ICLR 2019, official OpenReview publication |
| **Label smoothing and cosine annealing** | Szegedy et al., CVPR 2016; Loshchilov and Hutter, ICLR 2017; official CVF/OpenReview publications |

Titles, authors, publication years and DOI or official publication links were checked against the
publisher, CVF or OpenReview records. The metric citation was checked for direct support of Top-*k*
recall rather than inferred from a paper that merely reports the metric.

**Formatting.**
- The sections are plain Markdown with LaTeX equations and relative figure paths (`../figures/…`).
- When they are moved into the team's report format, the figure paths and equation rendering will need adapting.
- No course report template is in the repository.

**AI-assistance disclosure.** Both report sections include a generic disclosure ("an AI coding assistant"). This follows the team convention in `docs/HANDOFF.md`. Any course-specific disclosure wording should be confirmed with the course policy, which is not in the repository.

**Attribution.** Both sections state that the team implemented and trained the models (notebooks 01–02, issues #3–#11) and that this contribution verifies their saved predictions. It is not an independent retraining.

## 6. Scientific limitations (carried into every deliverable)

- **Seeds and videos:** three seeds and seven test videos. The sample-level bootstrap may underestimate uncertainty because samples share source videos.
- **Validation:** it is the checkpoint-selection set, with 2 videos, 976 samples and 56 classes.
- **Sample identity:** row alignment across runs is supported by the code and by identical labels, but not independently proven. The archives contain no sample identifiers.
- **Exploratory analyses:** analyses designed after the test results were seen (M06–M08, M11, M12) are exploratory, with many uncorrected comparisons.
- **Experiment B** cannot isolate temporal order from recency and batch order.
- **Retraining:** no checkpoints were saved, so this is verification of saved predictions only.

## 7. Verdict

**Submission-ready.** All six responsibilities have accessible, reproducible deliverables:
- every analysis regenerates byte-identically;
- the 60 tests pass;
- the team's 265 source artifacts are unchanged;
- the executed notebook re-runs without error.

No implementation work remains within the six updated responsibilities. Committing and pushing these
final corrections remain manual user actions; this document does not claim that the uncommitted working
tree has already been pushed.
