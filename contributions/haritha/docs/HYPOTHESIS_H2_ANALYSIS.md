# Hypothesis H2: diminishing returns from more history (HARITHA-04, M12)

> **H2:** "More past frames will help initially, but the benefit will diminish as older information is added."

**Status: exploratory, not pre-registered.** The contrast below was defined after the Experiment A
test results had been seen, including the 2 s dip. It uses the independently verified ordered-LSTM
predictions (M05), and every window score reconciles exactly with M05 (0 mismatches over 96 values).

```bash
.venv/bin/python -I -B contributions/haritha/verify/hypothesis_h2.py
```

Outputs:
- `results/h2_diminishing_returns.csv`: 8 rows (2 splits × 4 horizons).
- `results/h2_seed_contrasts.csv`: 24 rows (2 splits × 4 horizons × 3 seeds).
- `figures/h2_diminishing_returns.png`.

## Definitions

For split *x*, horizon τa and seed *s*, let m_W be the class-mean Top-5 recall of the ordered LSTM
with window W ∈ {0.5, 1, 2, 4} s, i.e. 2, 4, 8 or 16 frames.

| Quantity | Definition |
|---|---|
| Adjacent gains | g1 = m_1 − m_0.5, g2 = m_2 − m_1, g3 = m_4 − m_2 |
| **Diminishing-returns contrast** | **D = g1 − g3**: first doubling minus last doubling. **D > 0**: the first doubling gained more (diminishing). **D < 0**: the last doubling gained more |
| Per-second gains | g1 / 0.5 s, g2 / 1 s, g3 / 2 s |
| Monotone | m_0.5 ≤ m_1 ≤ m_2 ≤ m_4 |
| Strictly diminishing steps | g1 > g2 > g3 |

**Why doublings.** The four windows are equally spaced on log₂ W: each step doubles the history.
D therefore compares two steps of equal size on the scale on which the experiment was designed.

On a linear seconds scale the steps add 0.5, 1 and 2 s. Equal gains *per doubling* therefore already mean smaller gains *per added second*. The per-second reading is reported, but it is a weak test: it is satisfied by almost any curve that does not accelerate.

**Monotonicity and diminishing returns are different properties.** A curve can dip and still have D = 0. A curve can also be monotone with D < 0 if it accelerates.

**Uncertainty (all descriptive):**
- **Seeds:** the mean and sample SD of D over 3 seeds, and an exact **sign-flip enumeration**.
  - Under symmetry around zero, all 2³ = **8** sign patterns of the three per-seed values are equally likely, so the smallest attainable one-sided proportion is **1/8 = 0.125**.
  - Three seeds therefore **cannot** reach conventional thresholds such as 0.05, whatever the data.
- **Samples:** a **paired bootstrap** with the M05/M09 protocol:
  - `default_rng(0)`, 2,000 replicates of all rows;
  - the same rows for every window and seed;
  - class-mean recomputed over the classes present in each replicate;
  - 2.5%/97.5% quantiles.

  It resamples samples, not videos (7 test, 2 validation), so it may understate uncertainty.
- **Pooled-SD comparisons** from the team and M05 are descriptive thresholds, not significance tests.
- **Validation is the checkpoint-selection set.** Its scores are biased upward, and it uses its own 976 rows.

## Results

### Test (seed means; 95% paired bootstrap CIs)

| τa | m_0.5 | m_1 | m_2 | m_4 | g1 [CI] | g2 [CI] | g3 [CI] |
|---|---|---|---|---|---|---|---|
| 0.25 | .1880 | .2079 | .2020 | .2168 | +.0199 [+.0054, +.0359] | −.0059 [−.0242, +.0112] | +.0148 [−.0007, +.0316] |
| 0.5 | .1719 | .1877 | .1747 | .1878 | +.0159 [+.0031, +.0294] | −.0130 [−.0265, −.0010] | +.0131 [+.0012, +.0258] |
| 1 | .1635 | .1711 | .1705 | .1810 | +.0076 [−.0060, +.0211] | −.0006 [−.0119, +.0112] | +.0105 [−.0010, +.0223] |
| 2 | .1538 | .1593 | .1640 | .1591 | +.0055 [−.0075, +.0190] | +.0047 [−.0064, +.0160] | −.0049 [−.0161, +.0052] |

**The contrast D and the shape of the curves.** "Sign-flip" is the share of the 8 sign patterns whose mean is at least the observed one (one-sided). "Monotone" and "Diminishing" count seeds whose curve is monotone or has strictly diminishing steps.

| Split | τa | D mean | D seed SD | Per-seed D | Seeds D > 0 | 95% CI | Sign-flip | Mean curve monotone | Seeds monotone | Seeds diminishing |
|---|---|---|---|---|---|---|---|---|---|---|
| test | 0.25 | +.0050 | .0182 | −.016 +.016 +.016 | 2/3 | [−.0174, +.0266] | .500 | no | 1/3 | 0/3 |
| | 0.5 | +.0027 | .0322 | −.006 −.024 +.039 | 1/3 | [−.0143, +.0200] | .500 | no | 0/3 | 0/3 |
| | 1 | −.0029 | .0226 | −.013 −.019 +.023 | 1/3 | [−.0203, +.0152] | .625 | no | 1/3 | 1/3 |
| | 2 | +.0104 | .0163 | +.005 −.002 +.029 | 2/3 | [−.0071, +.0294] | .250 | no | 0/3 | 1/3 |
| validation | 0.25 | +.0007 | .0318 | −.016 −.020 +.037 | 1/3 | [−.0355, +.0391] | .500 | no | 0/3 | 1/3 |
| | 0.5 | +.0093 | .0123 | −.005 +.014 +.019 | 2/3 | [−.0274, +.0426] | .250 | **yes** | 2/3 | 0/3 |
| | 1 | −.0002 | .0136 | −.014 −.000 +.013 | 1/3 | [−.0297, +.0341] | .750 | **yes** | 1/3 | 0/3 |
| | 2 | +.0202 | .0031 | +.024 +.018 +.019 | **3/3** | [−.0197, +.0523] | **.125** | no | 0/3 | 1/3 |

**Per-second gains, test seed means (g1/0.5, g2/1, g3/2):**

| τa | g1/0.5 | g2/1 | g3/2 |
|---|---|---|---|
| 0.25 | .0397 | −.0059 | .0074 |
| 0.5 | .0317 | −.0130 | .0066 |
| 1 | .0151 | −.0006 | .0052 |
| 2 | .0110 | .0047 | −.0025 |

The per-second gain of the last step is below that of the first at every horizon.

**Cross-check.** I re-derived the team's three H2 readings from my verified pair table (M05):
- the step rule written before the runs;
- the shortest window that no longer window beats by more than the pooled SD;
- the same reading with "bootstrap CI above zero" in place of the pooled SD.

All 12 values match `results/expA_saturation.csv`.

## Evidence for, against and inconclusive

**Supporting H2:**
- **History helps at first.** The first doubling (0.5 → 1 s) gains at every horizon on test (+.020, +.016, +.008, +.006), and its interval is above zero at τa 0.25 and 0.5 s.
- **The total gain is positive.** From 0.5 to 4 s, m_4 − m_0.5 > 0 at every horizon on test (+.029, +.016, +.017, +.005).
- **Per-second gains fall** from the first to the last step at every horizon. This is weak evidence (see Definitions).
- **At τa 2 s**, the curve stops improving after 2 s on test (g3 = −.005). On validation, D is positive in all three seeds, which is the maximum the sign-flip reference can show (1/8).
- **The team's saturation readings** are reproduced from verified pairs: beyond about 1 s, no longer window beats a shorter one by more than the pooled seed SD at 3 of 4 horizons. These are descriptive thresholds.

**Contradicting H2 (on the doubling scale):**
- **The last doubling gains about as much as the first.** At τa 0.25, 0.5 and 1 s on test, g3 is similar to or larger than g1 (+.015 vs +.020, +.013 vs +.016, +.011 vs +.008). W = 4 s has the highest seed mean at 3 of 4 horizons.
- **The curves are not monotone.** No test seed-mean curve is monotone, and only 2 of 12 test seed curves are.
- **Steps rarely shrink in order.** Strictly diminishing steps occur in only 2 of 12 seed curves on test, and 2 of 12 on validation.

**Inconclusive:**
- **D cannot be told apart from zero.** Its bootstrap interval contains zero at every horizon on both splits. The seed SD of D (.003–.032) is as large as or larger than its mean at 7 of 8 rows. Per-seed signs are split at every test horizon.
- **The test values of D depend on the 2 s dip.** The dip (M06–M08) is test-specific, seed-unstable at most horizons and absent from validation seed means. It makes g2 negative and lets g3 recover, so D on test partly reflects how the dip falls.
- **Class-level analysis cannot settle H2.** Class-level window changes were mostly unstable across seeds (M07), so class-level analysis does not give a more reliable test of diminishing returns.

## Conclusion

On these data:
- **The first part of H2 is partly supported.** Some history helps compared with the shortest window, clearly at the two shortest horizons.
- **The diminishing-returns part is not established.** Measured per doubling of history, later steps gain about as much as the first at three of four horizons. The pre-defined-after-the-fact contrast D is indistinguishable from zero everywhere, and the curves are non-monotone.
- **Diminishing returns hold only in the weak per-second sense.** That reading is largely implied by the doubling design, plus the flattening at τa 2 s.
- **Overall, H2 is neither confirmed nor refuted.** The effects involved (about 0.01–0.03 class-mean Top-5) are of the same order as seed-to-seed variation. This is consistent with the team's "qualified support" reading in #13, with the added precision that it rests on the first step and on per-second gains, not on a shrinking gain per doubling.

## Limitations

- **Exploratory.** D was defined after the test results were seen; it is not pre-registered.
- **Three seeds.** Seed-level evidence is capped at a sign-flip proportion of 1/8, and SDs have 2 degrees of freedom.
- **Bootstrap.** It resamples samples within 7 test videos and may understate uncertainty. No video IDs are available for a cluster analysis, and 7 clusters would be too few anyway.
- **Validation** is the checkpoint-selection set, with 2 videos, 976 samples and 56 classes.
- **Hyperparameters** were tuned at W = 2 s, τa = 1 s, seed 0 only. Windows were not tuned separately.
- **Grid.** Only four windows (two to three steps) are available to describe a curve's shape.
- **Scope.** These are saved predictions only; no checkpoints exist.
