# Prediction flips between windows and seed churn within a window (M08, HARITHA-02)

**Status: exploratory.** The comparison was designed after the test dip was observed. All values are from the
ordered-LSTM **test** predictions (saved float16), with Top-5 correctness from `verify/metrics.py`.

```bash
.venv/bin/python -I -B contributions/haritha/verify/prediction_flips.py
```

| Output | Rows | Content |
|---|---|---|
| `results/window_prediction_flips.csv` | 24 | 4 horizons × (W1 → W2, W4 → W2) × 3 seeds, same seed |
| `results/within_window_seed_churn.csv` | 48 | 4 horizons × 4 windows × 3 seed pairs, same window |
| `figures/prediction_flips_vs_seed_churn.png` | | Two-panel figure |

**Pairing assumption.** Comparing row *i* across runs assumes row *i* is the same test sample in every
run. This follows from the original pipeline, where every run indexes one shared `SAMPLES` table, and
it is supported by identical labels (M02). It is **not** verified: the NPZ files contain no sample, video or
segment identifiers. Flipped rows are not independent observations (samples share 7 videos), and
they are not causal effects of the window.

## Definitions and checks

For a reference run A and a compared run B:
- **Counts:** a 2 × 2 table of correct/incorrect (both correct, both incorrect, correct → incorrect, incorrect → correct).
- **Flip rate:** flips / 2,810.
- **Net Top-5 accuracy change:** (gains − losses) / 2,810.
- **Class-weighted change:** the mean over the 60 present classes of (gains_c − losses_c) / support_c.
- **Common-class share:** the share of flips in the 6 classes with ≥ 100 test samples. These hold 55.8% of samples but only 10% of the class-mean weight.

Checks (all pass):
- every 2 × 2 table sums to 2,810;
- the net accuracy change equals the M05 difference in Top-5 accuracy;
- the class-weighted change equals the M05 difference in class-mean Top-5 recall (to within 6.6e-17).

## Verified observations

**Between-window flips (W1 → W2 and W4 → W2, same seed).** C→I = correct to incorrect; I→C = incorrect to correct.

| τa | Comparison | Seed | C→I | I→C | Flip rate | Net Top-5 acc | Class-mean change |
|---|---|---|---|---|---|---|---|
| 0.25 | W1→W2 | 0 / 1 / 2 | 209 / 254 / 212 | 291 / 294 / 264 | .178 / .195 / .169 | +.029 / +.014 / +.019 | −.007 / −.019 / +.008 |
| | W4→W2 | 0 / 1 / 2 | 164 / 286 / 278 | 278 / 213 / 205 | .157 / .178 / .172 | +.041 / −.026 / −.026 | −.020 / −.010 / −.015 |
| 0.5 | W1→W2 | 0 / 1 / 2 | 179 / 412 / 501 | 357 / 192 / 158 | .191 / .215 / .235 | +.063 / −.078 / −.122 | −.011 / −.005 / −.024 |
| | W4→W2 | 0 / 1 / 2 | 245 / 249 / 166 | 219 / 190 / 222 | .165 / .156 / .138 | −.009 / −.021 / +.020 | −.014 / −.022 / −.003 |
| 1 | W1→W2 | 0 / 1 / 2 | 164 / 288 / 208 | 502 / 191 / 301 | .237 / .170 / .181 | +.120 / −.035 / +.033 | +.002 / −.007 / +.004 |
| | W4→W2 | 0 / 1 / 2 | 165 / 220 / 214 | 540 / 204 / 228 | .251 / .151 / .157 | +.134 / −.006 / +.005 | −.014 / −.021 / +.003 |
| 2 | W1→W2 | 0 / 1 / 2 | 192 / 250 / 279 | 347 / 240 / 208 | .192 / .174 / .173 | +.055 / −.004 / −.025 | +.015 / +.001 / −.001 |
| | W4→W2 | 0 / 1 / 2 | 186 / 426 / 266 | 398 / 140 / 223 | .208 / .201 / .174 | +.075 / −.102 / −.015 | +.005 / −.000 / +.010 |

**Between windows versus between seeds:**

| Flip rate | Range | Mean |
|---|---|---|
| Between windows (24 comparisons) | 0.138–0.251 | 0.184 |
| Same window, different seeds (48 seed pairs) | 0.150–0.269 | 0.182 |

- **Size of the flips:** no between-window flip rate exceeds the largest seed-churn rate. By horizon, the mean between-window and within-window rates are 0.175 vs 0.172 at τa 0.25, 0.183 vs 0.188 at 0.5, 0.191 vs 0.178 at 1, and 0.187 vs 0.191 at 2.
- **Effect of a seed change alone:** two seeds of the *same* configuration differ by 0.047 in Top-5 accuracy on average (maximum 0.151), and by 0.0105 in class-mean Top-5 (maximum 0.029).
- **Direction:** in 8 of the 24 between-window comparisons, net Top-5 accuracy and class-mean Top-5 change in **opposite directions**. For example, at τa 0.5 s, W1 → W2 with seed 0 gives +0.063 accuracy but −0.011 class-mean recall.
- **Common classes:** they account for 53–64% of between-window flips and 54–68% of within-window churn, roughly in proportion to their 55.8% sample share.

## Descriptive interpretation

- **Changing the window from 1 s (or 4 s) to 2 s reorganises about as many sample-level outcomes as retraining the same window with another seed.** At the sample level, the window change is indistinguishable in size from seed churn. The aggregate dip is a small net difference within roughly 450–700 flipped samples per comparison.
- **The direction of the net change depends on the weighting.** Sample-weighted accuracy is driven by the 6 common classes, which hold most flips. Class-mean recall gives those classes 10% of the weight. The two measures disagree in sign in one-third of comparisons, so the dip is specific to the class-balanced primary metric.
- The flip counts show where the dip **is not** concentrated: it is not a large one-directional shift of samples. They do not show where it comes from.

## Plausible explanations (not established)

- **Training variability.** Each run (window × seed) lands on a different checkpoint (best epochs range from 5 to 26). Large sample-level churn is then expected for any change, including a change of window.
- **Pairing within a seed.** Reading notebook 02 (cell 20), runs with the same seed start from the same initial weights and data order regardless of window. Between-window comparisons are therefore partly paired. This is **inferred from code** and does not make them independent experiments.

## Unresolved

- Whether a larger number of seeds would separate a window effect from seed churn.
- The effect of within-video dependence on these counts (no video IDs in the NPZ files).
- Whether the paired-row assumption holds exactly. This needs the annotation files to rebuild `SAMPLES`.
