# Experiment A verification (HARITHA-01, M05)

**Scope.** This verifies the team's Experiment A (history length) from the saved predictions.
- All 48 ordered-LSTM runs (4 windows × 4 horizons × 3 seeds) are checked on validation and test.
- The 12 single-frame runs appear only as a reference.
- Nothing is retrained. This verifies the **saved predictions**, not training.
- The 2 s dip, validation-versus-test behaviour, per-class effects and H2 are left to M06–M08 and M12. This document reports the verified numbers without interpreting them.

```bash
.venv/bin/python -I -B contributions/haritha/verify/experiment_a.py     # ~2 s, exit 0
```

## Method

- **Metrics:** recomputed from every NPZ file with `verify/metrics.py` (M03): lexsort ranking, exact ties to the lower class ID, absent classes excluded.
- **Team tables:** read only to compare against afterwards; they are never inputs.
- **Condition statistics:** the 3 seed values, mean, **sample SD** (n − 1), minimum and maximum for each metric, on validation and test.
- **Window comparisons:** for each pair (shorter → longer) at each horizon:
  - gain = mean(longer) − mean(shorter);
  - pooled seed SD = √((SD_a² + SD_b²)/2), and whether the gain exceeds it;
  - the per-seed differences.
- **Bootstrap.** I re-implemented the team's documented protocol (config `eval`; notebook 02, cells 29 and 32):
  - a fresh `numpy.random.default_rng(0)` for each comparison;
  - 2,000 replicates, each drawing 2,810 test indices with replacement;
  - the same indices applied to both conditions and all three seeds;
  - class-mean Top-5 recomputed over the classes present in each replicate, averaged over seeds;
  - 2.5% and 97.5% quantiles of the difference.

  The random-number call pattern was read from cell 32, because the documentation alone does not fix it. An exact match therefore confirms my re-implementation of the *same* procedure; it is not an independent estimate of uncertainty.
- **Configuration across windows:** for every (horizon, seed), the four windows must have identical lr, dropout, epochs, parameter count, training-sample count, device and config hash, with frames = 4W.

## Results: agreement

| Comparison source | Comparisons | Exact | Within 1e-12 | Beyond | Max \|diff\| |
|---|---|---|---|---|---|
| `summary.csv` (means, SD, per-seed string) | 120 | 97 | 23 | 0 | 1.1e-16 |
| `expA_window_steps.csv` (12 steps, incl. CI) | 96 | 96 | 0 | 0 | 0 |
| `expA_window_pairs.csv` (24 pairs, incl. CI) | 192 | 192 | 0 | 0 | 0 |
| `seed_statistics.csv` (24 A rows) | 336 | 336 | 0 | 0 | 0 |
| `bootstrap_reliability.csv` (24 A rows) | 96 | 96 | 0 | 0 | 0 |
| `metric_provenance.csv` (team float16 cm-Top-5, 60 runs × 2 splits) | 120 | 120 | 0 | 0 | 0 |
| Run JSON records (float32, before serialization) | 720 | 653 | 0 | 67 | 0.00357 |

**Every value the team derived from the saved float16 predictions is reproduced.** This covers
means, SDs, gains, pooled SDs, threshold decisions, all 24 bootstrap intervals and their directions.

- **The 23 near-matches** are mean and SD values in `summary.csv` that differ by at most 1.1e-16. This is a difference in summation order: the team's pandas aggregation versus NumPy. The same values match `seed_statistics.csv` exactly.
- **The 67 differences from the float32 run records** are spread over 30 run/split pairs:
  - test: 17 class-mean Top-5, 17 Top-5 accuracy, 7 class-mean Top-1, 7 Top-1 accuracy;
  - validation: 5, 5, 5 and 4 respectively.

  **All 67 are consistent with float16 rounding and the boundary ties observed in the saved files.** Rounding to float16 preserves order (a > b implies a16 ≥ b16). So, if the record was computed from the same probabilities before rounding, a hit can only change where the true class ends up tied exactly at the Top-1 or 5th/6th boundary. There, the stored tie is resolved by the lower class ID. The original float32 probabilities were not saved, so this explanation cannot be confirmed directly: the check shows consistency, not proof.
  - Every one of the 67 differing values occurs in a run/split with at least one such tie (52 with one tie, 15 with two).
  - No accuracy difference implies more changed samples than there are ties.
  - The largest difference is 0.00357, in validation class-mean Top-5 of `main_lstm_w0.5_h0.5_ordered_s2`.

  This agrees with the team's float32-versus-float16 provenance finding (#13). Details are in `expA_discrepancies.csv`. No difference is *inconsistent* with this explanation.
- **Configuration:** identical across windows in all 12 (horizon, seed) groups. The LSTM uses lr 1e-3 and dropout 0.5, the single-frame model lr 3e-4 and dropout 0.3 (`hparams.json`), with 30 epochs and the same config hash. The selected best epoch varies from 5 to 26 across LSTM runs.

## Results: verified Experiment A values (test, class-mean Top-5 recall)

All values below are computed independently from the saved float16 predictions.

| τa (s) | W (s) | seed 0 | seed 1 | seed 2 | mean | SD | min | max |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.5 | .1953 | .1927 | .1761 | .1880 | .0104 | .1761 | .1953 |
| | 1 | .1992 | .2178 | .2066 | .2079 | .0094 | .1992 | .2178 |
| | 2 | .1921 | .1989 | .2149 | .2020 | .0117 | .1921 | .2149 |
| | 4 | .2120 | .2084 | .2300 | .2168 | .0116 | .2084 | .2300 |
| | single | .1861 | .1786 | .1974 | .1874 | .0095 | .1786 | .1974 |
| 0.5 | 0.5 | .1749 | .1848 | .1559 | .1719 | .0147 | .1559 | .1848 |
| | 1 | .1829 | .1828 | .1974 | .1877 | .0084 | .1828 | .1974 |
| | 2 | .1725 | .1778 | .1739 | .1747 | .0028 | .1725 | .1778 |
| | 4 | .1868 | .1997 | .1769 | .1878 | .0114 | .1769 | .1997 |
| | single | .1617 | .1657 | .1686 | .1653 | .0035 | .1617 | .1686 |
| 1 | 0.5 | .1671 | .1731 | .1503 | .1635 | .0118 | .1503 | .1731 |
| | 1 | .1679 | .1751 | .1701 | .1711 | .0037 | .1679 | .1751 |
| | 2 | .1698 | .1678 | .1740 | .1705 | .0032 | .1678 | .1740 |
| | 4 | .1833 | .1887 | .1709 | .1810 | .0091 | .1709 | .1887 |
| | single | .1707 | .1728 | .1682 | .1706 | .0023 | .1682 | .1728 |
| 2 | 0.5 | .1495 | .1627 | .1492 | .1538 | .0078 | .1492 | .1627 |
| | 1 | .1487 | .1606 | .1685 | .1593 | .0100 | .1487 | .1685 |
| | 2 | .1632 | .1612 | .1676 | .1640 | .0033 | .1612 | .1676 |
| | 4 | .1579 | .1613 | .1581 | .1591 | .0019 | .1579 | .1613 |
| | single | .1547 | .1509 | .1390 | .1482 | .0082 | .1390 | .1547 |

The other three metrics, and every validation value, are in `expA_verification.csv`.

**Adjacent window steps (test).** The CI is a descriptive 95% paired bootstrap interval.

| τa | step | gain | pooled SD | gain > SD | CI |
|---|---|---|---|---|---|
| 0.25 | 0.5→1 | +.0199 | .0099 | yes | [+.0054, +.0359] |
| | 1→2 | −.0059 | .0106 | no | [−.0242, +.0112] |
| | 2→4 | +.0148 | .0117 | yes | [−.0007, +.0316] |
| 0.5 | 0.5→1 | +.0159 | .0120 | yes | [+.0031, +.0294] |
| | 1→2 | −.0130 | .0063 | no | [−.0265, −.0010] |
| | 2→4 | +.0131 | .0083 | yes | [+.0012, +.0258] |
| 1 | 0.5→1 | +.0076 | .0088 | no | [−.0060, +.0211] |
| | 1→2 | −.0006 | .0034 | no | [−.0119, +.0112] |
| | 2→4 | +.0105 | .0068 | yes | [−.0010, +.0223] |
| 2 | 0.5→1 | +.0055 | .0089 | no | [−.0075, +.0190] |
| | 1→2 | +.0047 | .0074 | no | [−.0064, +.0160] |
| | 2→4 | −.0049 | .0027 | no | [−.0161, +.0052] |

Across all 24 window pairs, the gain exceeds the pooled SD in 11 pairs. The CI is above zero in 6,
contains zero in 17 and is below zero in 1. This verifies the team's Experiment A counts in #13
(11/24 and 6/17/1). These are 24 uncorrected comparisons and do not constitute significance tests.

## Limitations

- **Saved predictions, not training.** This checks the saved predictions, not the training. No checkpoints exist, so neither inference nor training can be re-run.
- **float16 values are canonical.** Results match the float16 values; they do not always match the float32 numbers in the run records (67 differences, all consistent with float16 rounding at observed ties; not directly provable without the float32 probabilities).
- **Sample alignment is supported, not proven.** The NPZ files carry no sample identifiers. Labels are identical across all 60 runs and all splits, and every run indexes the same `SAMPLES` table in the code (M02). Identical labels alone do not prove identical samples.
- **Dependent test samples.** The 2,810 test samples come from 7 videos, and samples within a video are dependent. The bootstrap resamples samples, not videos, so the intervals may underestimate uncertainty. With only 7 videos, a video-level bootstrap would also be unreliable. Video IDs are not in the NPZ files.
- **Small seed count.** With 3 seeds, an SD is estimated from 2 degrees of freedom. The pooled-SD rule is a descriptive threshold, not a test.
- **Validation is not held out.** Validation values come from checkpoints selected on validation and are optimistically biased (M06 will treat them as such).

## Outputs (`contributions/haritha/results/`)

| File | Rows | Content |
|---|---|---|
| `expA_per_run_verification.csv` | 120 | 60 runs × 2 splits: my metrics; float32 record values and differences; team float16 cm-Top-5; configuration; float16 label-tie counts |
| `expA_verification.csv` | 160 | 20 conditions × 2 splits × 4 metrics: seed values, mean, SD, min, max; `summary.csv` reference for test |
| `expA_pairwise_verification.csv` | 24 | Window pairs: per-seed gains, gain, pooled SD, threshold, bootstrap CI and direction |
| `expA_agreement_summary.csv` | 7 | The agreement table above |
| `expA_discrepancies.csv` | 90 | Every comparison that is not bit-exact, with its classification |

The outputs are deterministic: two consecutive runs gave byte-identical files.
