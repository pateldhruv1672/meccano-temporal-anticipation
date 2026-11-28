# Experiments A and B: History Length and Frame Order (HARITHA-06, M15)

*Report sections prepared by Naga Sai Haritha Gottumukkala for the DATA 255 Group 2 final report.
The model and training are described in [LSTM_METHODOLOGY.md](LSTM_METHODOLOGY.md).*

**Attribution.** The team trained the models and ran Experiments A and B (`notebooks/02_experiments.ipynb`,
issues #10–#11). All numbers in these sections were **recomputed independently** from the team's saved
predictions as part of my verification contribution (HARITHA-01 to HARITHA-05). Results labelled
*exploratory* come from analyses I designed after the original test results were known.
The experiments use the MECCANO dataset [2], frozen ResNet-50 features [3], an LSTM temporal model [4]
and AdamW optimization [5].

**Notation:**
- **Primary metric:** class-mean Top-5 recall (cm-Top-5) on the 2,810 test samples (60 classes). This follows the Top-*k* recall evaluation proposed for egocentric action anticipation by Furnari, Battiato and Farinella [1], with recall averaged over classes so each class has equal weight.
- **Reported value:** the mean ± sample SD over three seeds.
- **Pooled seed SD:** $\sqrt{(SD_a^2+SD_b^2)/2}$, the team's pre-declared *descriptive* threshold.
- **Intervals:** "CI" is a descriptive 95% paired-bootstrap interval over test samples.

---

## 1. Experiment A: how much history?

### 1.1 Motivation and design

Experiment A asks whether a longer observation window improves anticipation, and whether the gain
levels off (hypothesis H2).

**Design:** an ordered LSTM is trained for every combination of four windows (0.5, 1, 2, 4 s, i.e. 2, 4, 8, 16 frames), four anticipation horizons (τa = 0.25, 0.5, 1, 2 s) and three seeds: 48 runs. The single-frame model at the same horizons (12 runs) is a reference.

**Controlled variables:** only the window length changes. Everything else is held fixed:
- the samples: one shared set of 2,810 test samples, identical labels in every run;
- the frozen features and architecture (3,181,629 trainable parameters at every window);
- the hyperparameters (lr 1e-3, dropout 0.5, tuned at W = 2 s, τa = 1 s);
- the 30-epoch budget and the checkpoint rule.

I verified this configuration equality for every window × horizon × seed.

### 1.2 Results

**Table A1.** Test cm-Top-5, mean ± sample SD over 3 seeds (`contributions/haritha/results/expA_verification.csv`).

| τa | W 0.5 s | W 1 s | W 2 s | W 4 s | Single frame |
|---|---|---|---|---|---|
| 0.25 s | .1880 ± .0104 | .2079 ± .0094 | .2020 ± .0117 | **.2168** ± .0116 | .1874 ± .0095 |
| 0.5 s | .1719 ± .0147 | .1877 ± .0084 | .1747 ± .0028 | **.1878** ± .0114 | .1653 ± .0035 |
| 1 s | .1635 ± .0118 | .1711 ± .0037 | .1705 ± .0032 | **.1810** ± .0091 | .1706 ± .0023 |
| 2 s | .1538 ± .0078 | .1593 ± .0100 | **.1640** ± .0033 | .1591 ± .0019 | .1482 ± .0082 |

**Table A2.** Gain from each doubling of the window (`expA_pairwise_verification.csv`, `h2_diminishing_returns.csv`).

| τa | 0.5 → 1 s [CI] | 1 → 2 s [CI] | 2 → 4 s [CI] |
|---|---|---|---|
| 0.25 s | +.0199 [+.0054, +.0359] | −.0059 [−.0242, +.0112] | +.0148 [−.0007, +.0316] |
| 0.5 s | +.0159 [+.0031, +.0294] | −.0130 [−.0265, −.0010] | +.0131 [+.0012, +.0258] |
| 1 s | +.0076 [−.0060, +.0211] | −.0006 [−.0119, +.0112] | +.0105 [−.0010, +.0223] |
| 2 s | +.0055 [−.0075, +.0190] | +.0047 [−.0064, +.0160] | −.0049 [−.0161, +.0052] |

Across all 24 window pairs (every shorter–longer combination at each horizon):
- the gain exceeds the pooled seed SD in **11**;
- the CI is above zero in **6**, contains zero in **17** and is below zero in **1**.

These are uncorrected, descriptive comparisons, not significance tests.

**Comparison with the single frame.** The ordered LSTM's best window exceeds the single-frame mean at
every horizon: +.029 (τa 0.25 s, W 4 s), +.022 (0.5 s, W 4 s), +.010 (1 s, W 4 s) and +.016 (2 s, W 2 s).
The gain does not grow with the horizon. The full single-frame comparison (H1) belongs to Experiment C and
is reported elsewhere by the team.

**Accuracy versus class-mean recall.** By sample-weighted Top-5 *accuracy*, the single frame (0.501–0.521)
beats every ordered LSTM (0.378–0.461; `results/summary.csv`). The LSTM's advantage therefore appears only
in the class-balanced primary metric. This reflects the strong class imbalance: frequent classes
dominate accuracy.

![Figure A1](../figures/expA_validation_test_comparison.png)

*Figure A1. Class-mean Top-5 recall against history window for the ordered LSTM, on test (blue), on
validation at the selected checkpoint (orange) and on validation at epoch 30 (green, dashed). Thick
lines are 3-seed means; thin lines are individual seeds. Validation is the checkpoint-selection set.*

### 1.3 The 2 s window dip (exploratory)

On test, W = 2 s scores **below both neighbouring windows** in the seed means at τa 0.25, 0.5 and 1 s
(Table A1). Four analyses examined this dip.

**(i) Seed consistency** (`window_dip_seed_analysis.csv`):
- W = 2 s is below both neighbours in 2, 3, 1 and 0 of the 3 seeds at τa 0.25, 0.5, 1 and 2 s.
- **Only at τa 0.5 s** is the dip present in every seed. There, both W2 − W1 (−.0130, CI [−.0265, −.0010]) and W2 − W4 (−.0131, CI [−.0258, −.0012]) have intervals below zero.

**(ii) Validation versus test** (`expA_validation_test_comparison.csv`, Figure A1):
- **The dip is absent from the validation seed means at every horizon**, both at the selected checkpoint and at epoch 30 (W2 − W1 on validation: +.035, +.014, +.000, +.010). Individual validation seeds do show it: 2 seeds at τa 1 s and 1 seed at τa 2 s.
- Restricting test to the 56 classes that occur in validation leaves the test dip essentially unchanged (W2 − W1 at τa 0.5 s: −.0139), so the four test-only classes do not explain it.
- Validation is the checkpoint-selection set, and it differs from test in videos (2 vs 7), samples (976 vs 2,810) and classes (56 vs 60). The difference between the splits therefore cannot be attributed to a single cause.

**(iii) Class-level stability** (`window_dip_class_stability.csv`, Figure A2):
- **Seed-averaged per-class changes:** my values reproduce the team's error-analysis table (#14) to within 1.5e-16.
- **Across seeds, class-level changes are mostly unstable:**
  - correlations of per-class W2 − W1 or W2 − W4 changes between seeds range from −0.39 to +0.43;
  - classes whose sign differs across seeds outnumber classes with a consistent sign in every comparison.
- **The instability is not complete.** The number of classes with the same nonzero sign in all three seeds **exceeds the permutation mean in 7 of 8 comparisons**, and is **reached by at most 5% of permutations in 4 of 8**. For example, at τa 0.5 s, W2 − W1, 9 classes agree against about 4.7 expected. These permutation results are exploratory and uncorrected for multiple comparisons.

**(iv) Sample-level flips** (`window_prediction_flips.csv`, `within_window_seed_churn.csv`, Figure A3):
- Moving from W = 1 s (or 4 s) to 2 s changes the Top-5 correctness of 13.8–25.1% of test samples (mean 18.4%). Retraining the *same* window with a different seed changes 15.0–26.9% (mean 18.2%), and no between-window rate exceeds the largest between-seed rate.
- The comparison is descriptive: **similar flip rates do not establish statistical equivalence.**
- In 8 of 24 comparisons, sample-weighted accuracy and class-mean recall change in opposite directions.
- **Assumption:** this analysis pairs rows across runs. It assumes that row *i* is the same sample in every run, which the code supports but which cannot be independently proven, because the prediction files contain no sample identifiers.

![Figure A2](../figures/window_dip_seed_stability.png)

*Figure A2. (a) W = 2 s minus each neighbouring window, per seed, at every horizon. (b) Per-class
Top-5 recall change W2 − W1 at τa 0.5 s for each seed, classes sorted by mean change. (c)
Correlation of class-level changes between seed pairs.*

![Figure A3](../figures/prediction_flips_vs_seed_churn.png)

*Figure A3. (a) Share of test samples whose Top-5 correctness differs between windows (same seed)
and between seeds (same window). (b) Net change for W = 2 s relative to its neighbour, per sample
(filled) and class-weighted (open).*

**Summary.** The dip is a small (about 0.01 cm-Top-5), test-set, short-horizon effect.
- **Consistency:** it is seed-consistent only at τa 0.5 s and absent from validation seed means.
- **Size:** it is comparable in sample-level terms to seed-to-seed variation.
- **Cause:** no cause is established. Explanations based on what a 2 s window contains, such as the previous action, would need annotation-level evidence that was not examined.

### 1.4 Hypothesis H2 (exploratory)

H2 states that more frames help at first but with diminishing benefit. Because the windows double at
each step (equal steps on log₂ W), I compared the first and last doublings with the contrast

$$D = (m_{1} - m_{0.5}) - (m_{4} - m_{2}),$$

where *D* > 0 indicates diminishing returns. This contrast was defined after the test results were
seen and is not pre-registered.

**Table A3.** Diminishing-returns contrast *D* (`h2_diminishing_returns.csv`, Figure A4).

| τa | D test (seed SD) | Seeds with D > 0 | CI | D validation |
|---|---|---|---|---|
| 0.25 s | +.0050 (.0182) | 2/3 | [−.0174, +.0266] | +.0007 |
| 0.5 s | +.0027 (.0322) | 1/3 | [−.0143, +.0200] | +.0093 |
| 1 s | −.0029 (.0226) | 1/3 | [−.0203, +.0152] | −.0002 |
| 2 s | +.0104 (.0163) | 2/3 | [−.0071, +.0294] | +.0202 |

**Evidence for H2:**
- **The first doubling helps:** it gains on average at all four horizons, but its interval excludes zero at only two (τa 0.25 and 0.5 s).
- **Per-second gains decline** at every horizon. This weak criterion is largely implied by the doubling design.
- **At τa 2 s the curve stops improving** after 2 s.

**Evidence against H2:**
- **The last doubling keeps pace:** at three horizons it gains about as much as the first, and W = 4 s is best.
- **The curves are not monotone:** no test seed-mean curve is monotone, and only 2 of 12 seed curves are.

**Inconclusive:**
- **D is indistinguishable from zero:** every interval contains zero, and the seed SD is at least as large as |D| in 7 of 8 split × horizon rows.
- **Three seeds are too few to decide:** with three seeds, an exact sign-flip reference has only eight outcomes, so it cannot go below 1/8. That is the value reached on validation at τa 2 s, where all three seeds have D > 0.

**H2 is therefore inconclusive regarding consistent diminishing returns.** The data support an initial
benefit of history at short horizons, but not a reliably shrinking benefit per doubling.

![Figure A4](../figures/h2_diminishing_returns.png)

*Figure A4. (a) Gain from each doubling of history on test (g1: 0.5→1 s, g2: 1→2 s, g3: 2→4 s), with
seeds and bootstrap CIs. (b, c) Contrast D on test and on validation (the checkpoint-selection set).*

---

## 2. Experiment B: does frame order matter?

### 2.1 Motivation and design

Experiment B asks whether the LSTM's benefit comes from the **order** of frames or merely from seeing
more of them.

**Design:** for every window, horizon and seed, the ordered LSTM is compared with an LSTM trained and evaluated on the **same frames in random order** (48 shuffled runs). The ordered arm is the same 48 runs as Experiment A.

**Controlled variables:** samples, labels, frame content, frame count, architecture, hyperparameters, epochs and seeds are identical in every one of the 48 pairs, and I verified each.

### 2.2 Results

**Table B1.** Ordered minus shuffled cm-Top-5 on test, mean difference [CI] (`expB_verification.csv`, Figure B1).

| τa | W 0.5 s | W 1 s | W 2 s | W 4 s |
|---|---|---|---|---|
| 0.25 s | +.0063 [−.0044, +.0166] | +.0205 [+.0055, +.0368] | +.0184 [+.0005, +.0368] | **+.0437** [+.0244, +.0643] |
| 0.5 s | −.0144 [−.0267, −.0023] | −.0003 [−.0106, +.0104] | +.0045 [−.0098, +.0191] | +.0163 [+.0015, +.0316] |
| 1 s | −.0067 [−.0208, +.0055] | +.0023 [−.0105, +.0148] | +.0042 [−.0112, +.0182] | +.0150 [+.0019, +.0290] |
| 2 s | +.0037 [−.0068, +.0135] | +.0106 [−.0026, +.0243] | +.0128 [+.0016, +.0244] | +.0107 [−.0021, +.0240] |

Across the 16 conditions:
- the ordered mean is higher in **13**, and higher by more than the pooled seed SD in **9**;
- the CI is above zero in **6**, contains zero in **9** and is below zero in **1**;
- all three seeds favour ordering in 5 conditions.

**Three conditions have negative mean differences** (τa 0.5 s at W 0.5 and 1 s; τa 1 s at W 0.5 s).
Only the first has an interval entirely below zero.

The ordering advantage is clearest at the 4 s window, positive at every horizon, and largest at τa 0.25 s.
At W = 0.5 s (two frames), ordering shows no consistent advantage.

**Accuracy versus class-mean recall.** The shuffled LSTM has the higher sample-weighted Top-5 accuracy in
12 of 16 conditions (`expB_condition_statistics.csv`), while the ordered LSTM has the higher class-mean
recall in 13. The two metrics answer different questions on imbalanced data.

![Figure B1](../figures/expB_independent_comparison.png)

*Figure B1. Ordered minus shuffled class-mean Top-5 recall per seed (coloured markers), mean with
95% paired-bootstrap CI (black) and the ± pooled seed SD band (grey), by window and horizon.*

### 2.3 Class-level order sensitivity (exploratory)

**Method:** per-class ordered-minus-shuffled Top-5 recall was computed for all 60 classes and 16 conditions, under reporting criteria fixed before computation (`expB_per_class_order_effects.csv`, Figure B2). An effect is *reproducible* if all three seeds have the same nonzero sign.

**Reproducibility:**
- Order effects are **more reproducible across seeds than the window effects** of §1.3. The number of reproducible classes **exceeds the permutation mean in 14 of 16 conditions**, and is **reached by at most 5% of permutations in 11 of 16**. This is exploratory and uncorrected.
- Reproducibility rises with test support, from 1.3% of class-condition cells for classes with 2–4 samples to 40.6% for classes with at least 100.

**Effects run in both directions.** Applying a pre-defined rule (test support ≥ 10; reproducible in ≥ 3 conditions; never in the opposite direction) yields:
- **ordered higher:** `take_red_angled_perforated_bar`, `take_red_perforated_bar`, `put_screw`, `take_gray_angled_perforated_bar`, `plug_handlebar`, `take_handlebar`, `take_rim`;
- **shuffled higher:** `align_objects`, `take_bolt`, `take_partial_model`;
- `check_booklet` and `plug_screw` lean towards shuffled without meeting the rule.

**Interpretation.** That the frequent classes favour the shuffled model is consistent with the
accuracy pattern above. These exploratory results do **not** show that any action inherently requires
temporal order.

![Figure B2](../figures/expB_class_order_sensitivity.png)

*Figure B2. (a) Seed-mean per-class ordered-minus-shuffled Top-5 recall for all 60 test classes
(rows, by test support) and 16 conditions; dots mark reproducible cells. (b) Reproducible classes
per condition, by direction, with the permutation reference for their total.*

### 2.4 What Experiment B can and cannot isolate

The shuffle permutes **all** frames, including the most recent one, and the LSTM classifies from its
final hidden state. Ordered and shuffled inputs therefore differ in two ways at once:
1. **chronological order;**
2. **whether the most recent frame is the last input.**

The latest frame stays last with probability 1/*T*: 0.5, 0.25, 0.125 and 0.0625 for 2, 4, 8 and 16 frames.
Replaying the code's random streams confirmed this (training share 0.4996, 0.2501, 0.1251, 0.0626).
These replays are reconstructions; the actual permutations were never saved.

A further difference comes from training. The frame shuffles draw from the same random generator as the
training batch order, so paired runs see identical batch order only in the first epoch and different
orders in all 29 later epochs.

**Experiment B therefore cannot isolate temporal order from final-frame recency and training batch-order
differences.** Its results show that this shuffle reduces class-mean recall in several conditions,
most at longer windows. They do not show which property is responsible.

**Suggested future control:**
- **Design:** a *latest-frame-preserving shuffle* that permutes only the earlier *T* − 1 frames, with the shuffles drawn from a **separate random stream** so the batch order matches the ordered run.
- **What it would isolate:** comparing it with the ordered run would help isolate the order of earlier context. Comparing it with the full shuffle would estimate the contribution of the final-frame position.
- **Cost:** this needs new training runs, which were outside the scope of this verification.

---

## 3. Independent verification and reproducibility

**Scope of the verification:**
- **Method:** all values in §1–2 were recomputed from the team's saved predictions with code written independently of the team's evaluation function (`contributions/haritha/verify/`).
- **Runs covered:** the 108 trained main-run models (12 single-frame, 48 ordered LSTM, 48 shuffled LSTM). Experiment A uses 60 of them and Experiment B uses 96, so the 48 ordered runs are shared.
- **Splits:** both the validation and the test predictions.

| Check | Result | Evidence |
|---|---|---|
| Source provenance | SHA-256 of 265 team artifacts recorded at commit `256368b`; unchanged throughout | `results/source_artifact_manifest.csv` |
| Artifact integrity | 120 archives and records complete and valid (12/48/48 main + 12 tuning); no sample IDs or checkpoints present | `docs/ARTIFACT_INTEGRITY_REPORT.md` |
| Metric implementation | `numpy.lexsort` ranking with lower-ID tie-breaking; absent classes excluded; 60 automated tests pass | `verify/metrics.py`, `tests/` |
| Experiment A | Team values derived from saved float16 predictions reproduced exactly (summary means within 1.1e-16); all 24 bootstrap intervals bit-exact | `docs/EXPERIMENT_A_VERIFICATION.md` |
| Experiment B | Same standard; all 16 bootstrap intervals bit-exact | `docs/EXPERIMENT_B_VERIFICATION.md` |
| float32 run records | 67 of 720 (A) and 77 of 1,152 (B) values differ (≤ 0.0036). Each occurs where the saved file has a tie involving the true class, which is *consistent with* float16 rounding; not provable without the float32 probabilities | `results/exp*_discrepancies.csv` |
| Executed notebook | 14 sections, 0 errors; re-runs every module and asserts the key findings; a second execution reproduced all outputs | `notebooks/expAB_verification.ipynb` |

Reproduce, from the repository root, with no GPU, dataset or download:

```bash
.venv/bin/jupyter nbconvert --to notebook --execute --inplace contributions/haritha/notebooks/expAB_verification.ipynb
.venv/bin/python -I -B -m unittest discover -s contributions/haritha/tests -v
.venv/bin/python -I contributions/haritha/verify/provenance.py check
```

---

## 4. Discussion and conclusions

**Verified observations:**
- The team's Experiment A and B results are reproducible from their saved predictions with independent code. This is a verification of saved predictions, **not** an independent retraining of the models.
- History helps at short horizons. The ordered LSTM with the best window exceeds the single frame at every horizon in class-mean Top-5 recall, though not in sample-weighted accuracy.
- Ordered frames beat shuffled frames in 13 of 16 conditions, most clearly at the 4 s window.

**Exploratory findings:**
- The 2 s dip is seed-consistent only at τa 0.5 s and absent from validation seed means.
- Between-window sample flips are of the same size as between-seed churn.
- Class-level order effects are reproducible in both directions.
- The diminishing-returns contrast for H2 is indistinguishable from zero.

**Interpretations:**
- The dip is best treated as a small, test-specific effect, not a property of 2 s windows.
- The value of ordering reflects order, recency and training differences together.
- H2 is inconclusive regarding consistent diminishing returns.

**Unresolved questions:**
- Whether the dip relates to what a 2 s window contains.
- How much of the ordering effect is due to recency.
- Whether class-level effects would persist with more seeds.

**Limitations:**
- **Seeds and videos:** only three seeds and seven test videos.
- **Bootstrap:** the sample-level bootstrap may underestimate uncertainty, because samples share source videos.
- **Validation:** it is the checkpoint-selection set.
- **Multiple comparisons:** many comparisons are uncorrected.
- **Sample identity:** unique sample identity is not independently established by matching labels.
- **Tuning:** hyperparameters were tuned only at W = 2 s, τa = 1 s.
- **Checkpoints:** no checkpoints were saved.

**Future work:**
- a latest-frame-preserving, separate-stream shuffle control;
- more seeds;
- annotation-level analysis of window content around the 2 s dip;
- a video-level uncertainty analysis if more test videos become available.

## References

1. A. Furnari, S. Battiato, and G. M. Farinella, “Leveraging Uncertainty to Rethink Loss Functions and Evaluation Measures for Egocentric Action Anticipation,” in *Computer Vision – ECCV 2018 Workshops*, pp. 389–405, 2019. [doi:10.1007/978-3-030-11021-5_24](https://doi.org/10.1007/978-3-030-11021-5_24).
2. F. Ragusa, A. Furnari, and G. M. Farinella, “MECCANO: A multimodal egocentric dataset for humans behavior understanding in the industrial-like domain,” *Computer Vision and Image Understanding*, vol. 235, art. 103764, 2023. [doi:10.1016/j.cviu.2023.103764](https://doi.org/10.1016/j.cviu.2023.103764).
3. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).
4. S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).
5. I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in *International Conference on Learning Representations (ICLR)*, 2019. [Official OpenReview publication](https://openreview.net/forum?id=Bkg6RiCqY7).

## AI-assistance disclosure

The verification code, tests, notebook and drafts of these sections were developed with the help of an
AI coding assistant, working under my direction in the repository. I defined the analyses, reviewed the
code, ran every analysis and test, and checked every reported number against the generated result files.
Git staging, commits and pushes were done by me.
