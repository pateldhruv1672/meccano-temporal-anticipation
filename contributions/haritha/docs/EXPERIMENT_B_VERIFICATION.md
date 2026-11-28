# Experiment B verification (HARITHA-03, M09)

**Scope.** This verifies the team's Experiment B (ordered vs shuffled frames) from saved predictions.
- **Runs:** all 48 ordered and 48 shuffled LSTM runs (4 windows × 4 horizons × 3 seeds), on validation and test.
- **Single-frame runs:** the 12 are used only for the two "minus single" reference columns of `expB_order.csv`.
- **Not reproduced:** training. Nothing is retrained, so this verifies the saved predictions only.
- **Methodology:** what the shuffle changes is covered in [FRAME_ORDER_METHODOLOGY.md](FRAME_ORDER_METHODOLOGY.md) (M10).

```bash
.venv/bin/python -I -B contributions/haritha/verify/experiment_b.py      # ~9 s, exit 0
```

## Method

- **Metrics:** recomputed with `verify/metrics.py`, loaded through `verify/predictions.py`. Team tables are read only to compare against afterwards.
- **Pairs:** the matched pair for each (W, τa, seed) is the ordered run and the shuffled run with the same seed.
- **Per-condition statistics:**
  - per-seed differences;
  - mean and sample SD of each order;
  - pooled seed SD = √((SD_o² + SD_s²)/2), and whether the gain exceeds it;
  - the number of seeds in which ordered is higher.
- **Bootstrap:** re-implemented with the same documented protocol as M05: `default_rng(0)`, 2,000 replicates of 2,810 test indices, the same indices for both orders and all seeds, class-mean over the classes present in each replicate, and 2.5%/97.5% quantiles. The random-number call pattern comes from notebook 02, cell 32.
- **Configuration fairness:** for every pair, lr, dropout, epochs, frames, parameter count, training-sample count, device and config hash must be identical, and equal to `hparams.json` and the config.
- **Labels:** all 108 runs used must have identical validation and test labels.

## Agreement

| Comparison source | Comparisons | Exact | Within 1e-12 | Beyond | Max \|diff\| |
|---|---|---|---|---|---|
| `expB_order.csv` (16 rows, incl. CI and minus-single columns) | 160 | 160 | 0 | 0 | 0 |
| `seed_statistics.csv` (16 B rows) | 256 | 256 | 0 | 0 | 0 |
| `bootstrap_reliability.csv` (16 B rows) | 64 | 64 | 0 | 0 | 0 |
| `summary.csv` (32 LSTM conditions) | 192 | 147 | 45 | 0 | 1.1e-16 |
| `metric_provenance.csv` (team float16 cm-Top-5, 96 runs × 2 splits) | 192 | 192 | 0 | 0 | 0 |
| Run JSON records (float32, before serialization) | 1,152 | 1,075 | 0 | 77 | 0.00357 |

- **Team float16 values:** every value the team derived from the saved predictions is reproduced, including **all 16 bootstrap intervals bit for bit**.
- **The 45 near-matches** are `summary.csv` means and SDs that differ by at most 1.1e-16 (summation order).
- **The 77 float32-record differences:**
  - **where:** 37 run/split pairs (51 values in ordered runs, 26 in shuffled); on test, 19 class-mean Top-5, 19 Top-5 accuracy, 9 class-mean Top-1 and 9 Top-1 accuracy; on validation, 6, 6, 5 and 4;
  - **status:** all are **consistent with** float16 rounding at observed boundary ties involving the true class. No accuracy change exceeds the number of such ties;
  - **limit:** the original float32 probabilities were not saved, so the explanation cannot be confirmed directly. Details are in `expB_discrepancies.csv`.

**Checks (all pass):**
- labels identical across all 108 runs;
- all 48 ordered/shuffled pairs share every configuration field listed above.

The selected best epoch differs between paired runs (5–26 ordered, 5–24 shuffled). This is expected under per-run checkpoint selection.

**Sample identity.** Identical label vectors are consistent with a shared sample order but do not prove it. The NPZ files carry no sample identifiers (M02).

## Verified Experiment B results (test, class-mean Top-5 recall)

| τa | W | Ordered | Shuffled | Diff | Per-seed diff | Pooled SD | > SD | Seeds O > S | 95% bootstrap CI |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.5 | .1880 | .1817 | +.0063 | +.011 +.011 −.003 | .0076 | no | 2 | [−.0044, +.0166] |
| | 1 | .2079 | .1874 | +.0205 | +.004 +.032 +.025 | .0083 | yes | 3 | [+.0055, +.0368] |
| | 2 | .2020 | .1836 | +.0184 | +.003 +.019 +.033 | .0090 | yes | 3 | [+.0005, +.0368] |
| | 4 | .2168 | .1731 | +.0437 | +.026 +.046 +.059 | .0118 | yes | 3 | [+.0244, +.0643] |
| 0.5 | 0.5 | .1719 | .1863 | −.0144 | −.016 −.006 −.022 | .0116 | no | 0 | [−.0267, −.0023] |
| | 1 | .1877 | .1880 | −.0003 | −.007 +.001 +.004 | .0072 | no | 2 | [−.0106, +.0104] |
| | 2 | .1747 | .1702 | +.0045 | +.014 +.000 −.001 | .0077 | no | 2 | [−.0098, +.0191] |
| | 4 | .1878 | .1716 | +.0163 | +.016 +.037 −.004 | .0104 | yes | 2 | [+.0015, +.0316] |
| 1 | 0.5 | .1635 | .1702 | −.0067 | −.012 −.003 −.005 | .0124 | no | 0 | [−.0208, +.0055] |
| | 1 | .1711 | .1688 | +.0023 | −.007 +.008 +.006 | .0046 | no | 2 | [−.0105, +.0148] |
| | 2 | .1705 | .1663 | +.0042 | +.000 +.002 +.011 | .0031 | yes | 3 | [−.0112, +.0182] |
| | 4 | .1810 | .1660 | +.0150 | +.015 +.031 −.000 | .0081 | yes | 2 | [+.0019, +.0290] |
| 2 | 0.5 | .1538 | .1501 | +.0037 | +.004 +.010 −.003 | .0062 | no | 2 | [−.0068, +.0135] |
| | 1 | .1593 | .1487 | +.0106 | −.004 +.014 +.022 | .0074 | yes | 2 | [−.0026, +.0243] |
| | 2 | .1640 | .1512 | +.0128 | +.014 +.019 +.005 | .0080 | yes | 3 | [+.0016, +.0244] |
| | 4 | .1591 | .1484 | +.0107 | +.012 −.000 +.020 | .0086 | yes | 2 | [−.0021, +.0240] |

**Counts across the 16 conditions:**

| Measure | Result |
|---|---|
| Ordered seed mean above shuffled | 13 (the other 3 have negative mean differences: τa 0.5 s at W 0.5 s, −.0144, and W 1 s, −.0003; τa 1 s at W 0.5 s, −.0067) |
| Difference exceeds the pooled seed SD | 9 |
| Bootstrap CI | above zero in 6, contains zero in 9, below zero in 1 (τa 0.5 s, W 0.5 s) |
| All 3 seeds ordered higher | 5 |
| All 3 seeds shuffled higher | 2 (τa 0.5 and 1 s at W 0.5 s, where T = 2) |

Three conditions have a negative mean difference (shuffled higher), but only one, τa 0.5 s at W 0.5 s, has a bootstrap interval entirely below zero. The other two intervals contain zero. These counts match the team's reported 9/16 and 6/9/1. They are 16 uncorrected, descriptive comparisons.

## Limitations

- **What the shuffle changes:** it moves the most recent frame as well as the order. The differences above therefore measure **order plus final-frame recency**, not order alone (M10).
- **Pair matching:** paired runs also diverge in batch order from epoch 2 onward (M10), so the pairing is partial.
- **Statistical limits:** with 3 seeds and test samples dependent within 7 videos, the sample-level bootstrap may underestimate uncertainty.
- **float16 values are canonical:** results match the team's float16 values; differences from the float32 run records are not proven to be float16 effects.
- **Saved predictions only:** no checkpoints exist.

## Outputs (`contributions/haritha/results/`)

| File | Rows | Content |
|---|---|---|
| `expB_per_run_verification.csv` | 192 | 96 LSTM runs × 2 splits: metrics, float32 record values, team float16 value, configuration, float16 label-tie counts |
| `expB_verification.csv` | 16 | Matched comparisons: per-seed values and differences, SDs, pooled SD, bootstrap CI and direction, minus-single columns |
| `expB_condition_statistics.csv` | 256 | 2 orders × 16 conditions × 2 splits × 4 metrics: seed values, mean, SD, min, max |
| `expB_agreement_summary.csv` | 6 | The agreement table above |
| `expB_discrepancies.csv` | 122 | Every comparison that is not bit-exact, classified |
| `figures/expB_independent_comparison.png` | | Ordered minus shuffled per seed, with mean, bootstrap CI and the ± pooled-SD band |
