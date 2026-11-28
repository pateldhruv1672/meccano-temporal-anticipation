# The 2 s history-window dip: size, seed consistency and class-level stability (M07, HARITHA-02)

**Status: exploratory.** The dip was first observed on test, and this analysis was designed afterwards. All
values are from the ordered-LSTM **test** predictions (saved float16). Changes are expressed as
"**W = 2 s minus its neighbour**" (W2 − W1, W2 − W4), so negative values mean the 2 s window is lower.

```bash
.venv/bin/python -I -B contributions/haritha/verify/window_dip.py
```

| Output | Rows | Content |
|---|---|---|
| `results/window_dip_seed_analysis.csv` | 8 | Per horizon × comparison: per-seed change, mean, SD, pooled SD, bootstrap CI, cross-seed correlations, sign-agreement counts, permutation reference |
| `results/window_dip_class_stability.csv` | 480 | Per horizon × comparison × class: per-seed change, mean, SD, sign category, test support, recall step 1/support |
| `results/window_dip_support_bins.csv` | 40 | Stability by test-support bin |
| `figures/window_dip_seed_stability.png` | | Three-panel figure |

**Relation to the team's work.** The team's error analysis (#14) already reports *seed-averaged*
per-class W2 − W1 and W2 − W4 by *training-frequency* group (`results/error_analysis_window_dip.csv`).
That is not repeated here. My seed-averaged per-class changes reproduce their table to within
1.5e-16, which independently confirms it. What this milestone adds is the **seed-level** view:
whether class-level changes repeat across seeds, and how that depends on **test** support.

**Reconciliation checks (all pass):**
- class means equal M05 exactly;
- per-class changes averaged over the 60 present classes equal the class-mean change (to within 5.5e-17).

## Verified observations

### Size and direction per seed

The pooled SD and the descriptive 95% paired-bootstrap CI are the verified M05 values, converted
to "W2 minus neighbour". "|mean| > SD" is a **symmetric** comparison of the mean change with the
pooled seed SD. The team's step rule asks only whether a longer window *gains* by more than the SD.

| τa | Change | seed 0 | seed 1 | seed 2 | Mean | Seed SD | Seeds < 0 | Pooled SD | \|mean\| > SD | Bootstrap CI |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.25 | W2−W1 | −.0071 | −.0190 | +.0083 | −.0059 | .0137 | 2 | .0106 | no | [−.0242, +.0112] |
| | W2−W4 | −.0199 | −.0095 | −.0151 | −.0148 | .0052 | 3 | .0117 | yes | [−.0316, +.0007] |
| 0.5 | W2−W1 | −.0105 | −.0050 | −.0236 | −.0130 | .0095 | 3 | .0063 | yes | [−.0265, −.0010] |
| | W2−W4 | −.0144 | −.0219 | −.0031 | −.0131 | .0095 | 3 | .0083 | yes | [−.0258, −.0012] |
| 1 | W2−W1 | +.0018 | −.0074 | +.0039 | −.0006 | .0060 | 1 | .0034 | no | [−.0119, +.0112] |
| | W2−W4 | −.0136 | −.0210 | +.0031 | −.0105 | .0123 | 2 | .0068 | yes | [−.0223, +.0010] |
| 2 | W2−W1 | +.0145 | +.0006 | −.0009 | +.0047 | .0085 | 1 | .0074 | no | [−.0064, +.0160] |
| | W2−W4 | +.0054 | −.0001 | +.0095 | +.0049 | .0048 | 1 | .0027 | yes (positive) | [−.0052, +.0161] |

W = 2 s is below **both** neighbours in 2, 3, 1 and 0 of the 3 seeds at τa = 0.25, 0.5, 1 and 2 s.
**The dip is consistent across seeds only at τa = 0.5 s:** all three seeds are below both neighbours, and both bootstrap
intervals lie below zero. At 0.25 s and 1 s it is partly consistent, and at 2 s it is absent.

### Do class-level changes repeat across seeds?

For each comparison, each class has three per-seed changes in Top-5 recall (60 test classes).

| τa | Change | Pearson r (s0–s1, s0–s2, s1–s2) | Strict agreement | Permutation reference (mean; share ≥ observed) | All −/all + | All zero | Zero + one sign | Opposite signs |
|---|---|---|---|---|---|---|---|---|
| 0.25 | W2−W1 | +.22, +.43, +.30 | 12 | 4.7; .001 | 5 / 7 | 8 | 19 | 21 |
| | W2−W4 | +.12, +.29, +.39 | 5 | 3.4; .266 | 4 / 1 | 12 | 20 | 23 |
| 0.5 | W2−W1 | −.20, −.25, +.36 | 9 | 4.7; .035 | 8 / 1 | 12 | 13 | 26 |
| | W2−W4 | −.05, +.04, −.05 | 9 | 4.0; .009 | 9 / 0 | 15 | 18 | 18 |
| 1 | W2−W1 | −.18, +.09, −.14 | 1 | 2.9; .963 | 1 / 0 | 14 | 19 | 26 |
| | W2−W4 | +.14, +.03, +.08 | 7 | 2.9; .015 | 3 / 4 | 13 | 17 | 23 |
| 2 | W2−W1 | +.22, +.26, −.22 | 5 | 2.4; .081 | 2 / 3 | 18 | 14 | 23 |
| | W2−W4 | −.39, −.16, +.34 | 6 | 2.8; .056 | 3 / 3 | 17 | 9 | 28 |

How to read the table:
- **Strict agreement:** all three seeds are nonzero and share a sign.
- **Permutation reference:** classes are permuted independently within each seed (2,000 permutations, seed 0). This keeps each seed's distribution of changes but removes any link between the same class across seeds. It is a descriptive reference for 8 exploratory comparisons, not a significance test.
- **Spearman correlations** are in the CSV and give the same picture.

At τa = 0.5 s (W2 − W1), the 9 strictly agreeing classes are:

| Direction | Class (test support) | Mean change |
|---|---|---|
| lower at 2 s | `take_gray_perforated_bar` (23) | −.145 |
| | `put_screwdriver` (63) | −.116 |
| | `put_booklet` (12) | −.111 |
| | `screw_screw_with_hands` (83) | −.100 |
| | `take_screwdriver` (76) | −.092 |
| | `take_partial_model` (136) | −.083 |
| | `pull_rod` (14) | −.071 |
| | `put_partial_model` (110) | −.064 |
| higher at 2 s | `take_handlebar` (14) | +.143 |

### Test support

At τa = 0.5 s:
- **Classes with 2–4 test samples:** their recall changes little across windows (mean |change| ≈ 0.017; recall is mostly 0 for these classes). They show no strict agreement, and contribute ≈ 0 to the class-mean change.
- **Classes with 10 or more samples:** these hold all of the strict agreements (9 of 42 classes for both comparisons).
- **Typical per-seed changes in mid-support classes are large.** Mean |change| is 0.10–0.13 for support 10–99, comparable to the across-seed SD of those changes (0.10–0.14). A single class's change is therefore dominated by seed-to-seed variation. Recall in a class of n samples moves in steps of 1/n.

Full bins are in `window_dip_support_bins.csv`.

## Descriptive interpretation

- **The aggregate dip is clearest at τa = 0.5 s:** it holds in every seed, against both neighbours, and both CIs exclude zero. Elsewhere it is weaker or absent. Combined with M06 (no dip in validation seed means), this is a **test-set, short-horizon** phenomenon of about 0.013 class-mean Top-5.
- **Class-level changes are mostly unstable across seeds.** Correlations of per-class changes between seeds are weak and sometimes negative: −0.39 to +0.43 across all eight comparisons, and −0.25 to +0.43 at τa ≤ 1 s, and opposite-sign classes outnumber strictly agreeing ones in every comparison.
- **The instability is not complete.** The observed strict-agreement count exceeds the permutation mean in 7 of the 8 comparisons, and at most 5% of permutations reach it in 4 of them, most clearly W2 − W1 at τa = 0.25 s (12 vs 4.7). At τa = 0.5 s, the agreeing classes are almost all in the negative direction (8 vs 1, and 9 vs 0).
  - This says a small set of classes moves consistently.
  - It does **not** say that the remaining class-level variation is noise.
  - It does not say these classes cause the dip: their combined contribution is not isolated here, and the permutation reference is not adjusted for 8 comparisons.
- **Seed-averaged class attributions should be read with care.** The team's ranked seed-mean losses (#14) average over seeds whose class-level changes often disagree in sign.

## Plausible explanations (not established)

- **Run-to-run training variation.** Seed, data order and dropout produce large per-class swings at the same window. This could account for much of the class-level pattern.
- **Window content.** A consistent loss for a small set of assembly-phase actions (taking or putting partial models, screwdrivers and bars) could relate to what a 2 s window contains. Testing this needs annotations (the previous-action timing) and is not asserted.
- **Selection and composition effects** discussed in M06.

## Unresolved

- Whether the 9 consistent classes would hold with more seeds.
- Whether the dip reflects window content: this needs annotation-level evidence, not available without the 65 KB annotation download.
- How much the within-video dependence of test samples inflates the apparent consistency. The NPZ files carry no video IDs.
