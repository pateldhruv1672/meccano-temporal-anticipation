# Validation versus test history-window curves (M06, HARITHA-02)

**Status: exploratory.** The 2 s dip was first seen on test, and this comparison was designed afterwards.

```bash
.venv/bin/python -I -B contributions/haritha/verify/validation_test.py
```

Outputs:
- `results/expA_validation_test_comparison.csv` (80 rows: 4 horizons × [3 seeds + seed mean] × 5 series)
- `figures/expA_validation_test_comparison.png`

All 96 test and validation scores reconcile exactly with M05 (`expA_per_run_verification.csv`).

## What is compared, and why the two splits are not equivalent

Every series is class-mean Top-5 recall of the ordered LSTM, for each window, horizon and seed.

| Series | Source | Caveat |
|---|---|---|
| `test` | saved float16 test predictions | the canonical result (M05) |
| `validation` | saved float16 validation predictions of the **same selected checkpoint** | **Validation is the checkpoint-selection set.** Each run keeps the epoch with the highest validation class-mean Top-5, so these scores are biased upward. The bias need not be equal across windows. |
| `test_val_classes` | test, restricted to the 56 classes present in validation | controls only for which classes are present, not for their support |
| `val_epoch30` | validation score after epoch 30, from the JSON training curve (float32) | not chosen by selection, but a different checkpoint from the one scored on test |

**The splits also differ in composition:**

| | Videos | Samples | Classes | Absent class IDs |
|---|---|---|---|---|
| Validation | 2 | 976 | 56 | 2, 35, 38, 40, 60 |
| Test | 7 | 2,810 | 60 | 35 |

A difference in window curves between the splits can therefore come from selection bias, class
composition, class support, or the particular videos. It need not reflect generalisation alone.

## Verified observations (seed means)

| τa | Series | W0.5 | W1 | W2 | W4 | W2−W1 | W2−W4 | W2 below both neighbours |
|---|---|---|---|---|---|---|---|---|
| 0.25 | test | .1880 | .2079 | .2020 | .2168 | −.0059 | −.0148 | yes |
| | validation | .2697 | .2687 | .3034 | .3017 | +.0347 | +.0016 | no |
| | test, val classes | .2005 | .2188 | .2164 | .2323 | −.0024 | −.0159 | yes |
| | val epoch 30 | .2249 | .2365 | .2666 | .2745 | +.0301 | −.0079 | no |
| 0.5 | test | .1719 | .1877 | .1747 | .1878 | −.0130 | −.0131 | yes |
| | validation | .2301 | .2487 | .2625 | .2718 | +.0138 | −.0093 | no |
| | test, val classes | .1841 | .2011 | .1872 | .2012 | −.0139 | −.0140 | yes |
| | val epoch 30 | .1887 | .2174 | .2311 | .2464 | +.0137 | −.0153 | no |
| 1 | test | .1635 | .1711 | .1705 | .1810 | −.0006 | −.0105 | yes |
| | validation | .2178 | .2326 | .2329 | .2479 | +.0002 | −.0150 | no |
| | test, val classes | .1752 | .1833 | .1827 | .1939 | −.0006 | −.0112 | yes |
| | val epoch 30 | .1790 | .1906 | .2011 | .1994 | +.0105 | +.0018 | no |
| 2 | test | .1538 | .1593 | .1640 | .1591 | +.0047 | +.0049 | no |
| | validation | .1972 | .2136 | .2234 | .2196 | +.0098 | +.0038 | no |
| | test, val classes | .1648 | .1707 | .1757 | .1705 | +.0051 | +.0053 | no |
| | val epoch 30 | .1603 | .1728 | .1915 | .1850 | +.0188 | +.0065 | no |

**Number of seeds (of 3) in which W2 is below both neighbours:**

| Series | τa 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|
| test | 2 | **3** | 1 | 0 |
| validation (selected) | 0 | **0** | 2 | 1 |
| test, validation classes | 2 | 3 | 1 | 0 |
| validation, epoch 30 | 0 | 1 | 1 | 1 |

**Validation minus test gap** (seed means):

| τa | W0.5 | W1 | W2 | W4 |
|---|---|---|---|---|
| 0.25 | .082 | .061 | .101 | .085 |
| 0.5 | .058 | .061 | .088 | .084 |
| 1 | .054 | .062 | .062 | .067 |
| 2 | .043 | .054 | .059 | .061 |

Validation scores are higher than test everywhere (by 0.043 to 0.101), and the gap is largest at W = 2 s for τa ≤ 0.5 s.

## Descriptive interpretation

- **Seed means:** the dip seen on test (W2 below W1 and W4 at τa ≤ 1 s) **does not appear in validation seed means at any horizon**, neither for the selected checkpoint nor at epoch 30. On validation, W = 2 s is at or above W = 1 s at every horizon.
- **Individual seeds:** the two splits disagree even here. At τa = 0.5 s, the dip appears in 3 of 3 test seeds and 0 of 3 selected-validation seeds. At τa = 1 s, validation shows it in 2 seeds, while the test seed mean barely dips.
- **Class composition:** restricting test to the 56 validation classes leaves the test dip essentially unchanged. This argues against the 4 test-only classes as an explanation, though it does not address support or video differences.
- **The validation–test gap is largest at W = 2 s for short horizons.** This is the same pattern seen from the other side: W = 2 s does relatively better on validation.

## Plausible explanations (not tested here)

1. **Checkpoint selection on a small validation set.** If the selected epoch overfits validation more at some windows, validation inflates and test falls. The W = 2 s setting is also the hyperparameter-tuning reference window. The epoch-30 series reduces, but does not remove, this concern.
2. **Split-specific variation.** The splits differ in videos and participants (2 vs 7), and per-class recall is coarse when support is small.
3. **A real but small test-set effect** that is not reproduced on 976 validation samples.

None is established. Hypotheses about window *content*, such as the previous action entering the 2 s window, cannot be examined without annotations, and are not asserted.

## Unresolved

- Validation predictions exist only for the selected epoch, so test cannot be compared at epoch 30.
- With 3 seeds, the per-seed counts above are not tests.
- A video-level comparison is impossible because the NPZ files carry no video IDs.
