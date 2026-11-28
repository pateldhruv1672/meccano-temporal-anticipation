# Metric verification (M03–M04)

`verify/metrics.py` is my own implementation of the project's metrics. I read the team's
definition (`notebooks/02_experiments.ipynb`, cell 15) only to confirm the intended semantics.
No team code is imported or copied: the team ranks with `np.argsort(..., kind="stable")` and
averages with pandas `groupby`; this module ranks with `np.lexsort` and averages with `np.bincount`.

## Definitions

For N samples, C = 61 classes, scores p (N × C) and true labels y:

- **Ranking.** For each sample, classes are ordered by decreasing score. Exactly equal scores are ordered by **ascending class ID**.
  - The implementation is `np.lexsort((class_id, −score))`; the last key is the primary one.
  - Scores are never perturbed.
  - float16 inputs are widened to float64, which is exact, so a tie in the saved float16 file stays a tie.
- **Top-k hit:** hitₖ(i) = 1 if yᵢ is among the first k ranked classes of sample i.
- **Top-k accuracy (micro):** (1/N) Σᵢ hitₖ(i). Every sample counts equally, so frequent classes dominate.
- **Support:** n_c = #{i : yᵢ = c}. A class is *present* if n_c > 0.
- **Per-class Top-k recall:** r_c = (1/n_c) Σ_{i : yᵢ = c} hitₖ(i) for present classes. Absent classes have support 0 and recall **NaN**, never 0. A present class that is never predicted correctly has recall **0.0**.
- **Class-mean Top-k recall (macro):** the mean of r_c over present classes only: 60 on test, 56 on validation for these artifacts. The **primary metric** is class-mean Top-5 recall.
- **Confusion matrix:** C × C counts; **row = true class, column = Top-1 predicted class**. Row sums equal support.
- **Combined interface:** `evaluate(probs, labels, n_classes=None)` returns a frozen `Evaluation` with:
  - `top1_acc`, `top5_acc`, `cm_top1_recall`, `cm_top5_recall`, `n_samples`, `n_classes_present`;
  - read-only `support`, `per_class_top1_recall`, `per_class_top5_recall` and `confusion` arrays.

  `Evaluation.scalars()` uses the team's run-record field names; there, `n_classes` means present classes.
- **Validation.** These inputs are rejected with `TypeError` or `ValueError`:
  - non-floating or non-finite scores;
  - non-2-D scores or empty inputs;
  - non-integer, boolean, non-1-D or out-of-range labels;
  - row/label count mismatch, or a column count different from `n_classes`;
  - non-integer k, or k outside 1..C.

  Inputs are never modified.

The micro-versus-macro distinction matters on MECCANO. Test support ranges from 2 to 763
samples per class, so a model can have higher Top-5 accuracy yet lower class-mean Top-5 recall
(see the team's error analysis, notebook 02, cell 50).

## Tests (`tests/test_metrics.py`, standard-library `unittest`)

**26 tests, 26 passed, 0 failed** (0.03 s). Expected values are hand-calculated in the comments.

| Area | Cases |
|---|---|
| Outcomes | perfect; all Top-1 and Top-5 wrong; Top-5 hit with a Top-1 miss (true class ranked 5th vs 6th) |
| Micro vs macro | imbalance (accuracy 0.75 vs class mean 0.5); support 9:1 (0.9 vs 0.5); absent classes give NaN and are excluded from the mean; zero-recall class gives 0.0; support counts |
| Ties | Top-1 tie goes to the lower ID; Top-5 boundary tie (class 2 enters, 6 does not); all-equal scores; values that differ in float32 but are equal in float16 are ranked by ID; float16 and widened float64 rank identically |
| Confusion | row/column orientation and counts; 61 × 61 identity |
| Validation | invalid, float, boolean and 2-D labels; shape and `n_classes` mismatch; NaN, +inf, −inf; integer scores; k ∈ {0, −1, 7, 1.5, True, "5"}; fewer than 5 classes in `evaluate`; empty inputs |
| Determinism and immutability | repeated calls identical; inputs marked read-only are unchanged in value and dtype; returned arrays are read-only |
| Combined interface | full hand-calculated `evaluate`; consistency with the standalone functions |
| Reference | 4 tie-heavy random float16 arrays (up to 200 × 61; ties at the Top-5 boundary asserted), compared with plain-Python `sorted(key=(−score, id))` and dictionary counting |

**Sensitivity check (in memory, not committed).** The suite was rerun against three deliberately
broken versions of the module to confirm the tests can fail:

| Deliberate break | Tests failing |
|---|---|
| Ties go to the higher ID | 8 of 26 |
| Absent classes counted as zero recall | 3 of 26 |
| Ties broken by adding tiny ID-based offsets | 8 of 26 |

## Real-artifact smoke check (`verify/smoke_metrics.py`)

This is a limited check, **not** the Experiment A/B verification. Three main runs were chosen in
advance: seed 0 at the tuning reference setting (τa = 1 s; LSTM W = 2 s), one per model group.
Validation and test metrics are recomputed from the **saved float16** NPZ files and compared with
two references:

1. **Team float16 canonical:** `results/metric_provenance.csv`, the team's recomputation from the same NPZ files (class-mean Top-5 only).
2. **Pre-serialization records:** the JSON run records, computed during training from float32 probabilities *before* the float16 conversion.

| Run | Split | cm-Top-5 (mine) | Team float16 | float32 record | Other metrics vs record |
|---|---|---|---|---|---|
| `main_single_last_h1.0_ordered_s0` | val | 0.2014398 | exact | exact | cm-Top-1, Top-1, Top-5, n exact |
| | test | 0.1707346 | exact | exact | exact |
| `main_lstm_w2.0_h1.0_ordered_s0` | val | 0.2367778 | exact | exact | **cm-Top-1 −0.000595, Top-1 acc −0.001025**; Top-5, n exact |
| | test | 0.1697557 | exact | exact | exact |
| `main_lstm_w2.0_h1.0_shuffled_s0` | val | 0.2398641 | exact | exact | exact |
| | test | 0.1695007 | exact | exact | exact |

Results:
- Against the team's float16 values: 6/6 exact.
- Against the float32 records: 34/36 exact. The full 42 rows are in `results/metric_smoke_verification.csv`.

**The two differences are consistent with one float16 tie.** The original float32 probabilities were not saved, so this cannot be confirmed directly. In validation row 746 of the ordered LSTM:
- True class 52 and class 18 both have the float16 score 0.1677.
- The lower-ID rule ranks class 18 first, so the sample is a Top-1 miss in the saved file. The training-time float32 evaluation apparently counted it as a hit.
- One sample out of 976 gives 1/976 = 0.0010246 in Top-1 accuracy.
- One sample in a class of 30, among 56 present classes, gives 1/(30 × 56) = 0.0005952 in class-mean Top-1.

The implementation was not changed. This is the float16-versus-float32 provenance effect the team
documents in `results/metric_provenance.csv` (#13). The M02 inventory lists this run with one
validation Top-1 tie involving the true class.

## Limitations

- **Verification scope:** the metrics verify what the saved predictions say, not the training that produced them. No checkpoints exist to re-run inference.
- **float16 ties:** these decide a small number of hits (M02: 49 test Top-5 cases across 108 runs). Results therefore match the team's float16 recomputation, not necessarily the float32 run records.
- **Validation:** scores on validation come from checkpoints that were selected on validation.
- **Score validation:** probabilities are checked for finiteness, not for summing to 1. Normalisation was checked once for all artifacts in M02.

## Reproduce

```bash
.venv/bin/python -I -B -m unittest discover -s contributions/haritha/tests -v
.venv/bin/python -I -B contributions/haritha/verify/smoke_metrics.py
.venv/bin/python -I contributions/haritha/verify/provenance.py check
```
