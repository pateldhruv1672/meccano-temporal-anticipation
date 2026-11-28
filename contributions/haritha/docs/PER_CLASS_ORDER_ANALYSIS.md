# Per-class ordered-versus-shuffled analysis (HARITHA-04, M11)

**Status: exploratory.** These are per-class Top-5 recall differences, *ordered minus shuffled*, on test for
all 16 Experiment B conditions, together with their consistency across the three seeds. The
shuffle also moves the most recent frame ([FRAME_ORDER_METHODOLOGY.md](FRAME_ORDER_METHODOLOGY.md)),
so a class effect reflects **order plus final-frame recency**, not order alone.

```bash
.venv/bin/python -I -B contributions/haritha/verify/order_class_analysis.py
```

## Reporting criteria (fixed before the class tables were computed)

1. **Coverage:** all 60 test classes are reported for all 16 conditions. Nothing is dropped or ranked by effect size.
2. **Per class and condition:** the per-seed differences (same seed), their mean and sample SD, and a sign category: all positive, all negative, all zero, zero plus one sign, or opposite signs.
3. **Reproducible effect:** all three seeds are nonzero with the same sign (strict agreement).
4. **Class summary:** the number of conditions with a reproducible ordered-higher effect and with a reproducible shuffled-higher effect.
5. **Representative classes:** *every* class with test support ≥ 10, a reproducible effect in the same direction in ≥ 3 of 16 conditions, and none in the opposite direction. No top-k selection.
6. **Figure rows** are ordered by test support.

**Condition-level stability** reuses the M07 helpers: cross-seed correlations, and strict agreement against a permutation reference that permutes classes within each seed (2,000 permutations, seed 0).

**Relation to the team's work.** The team's error analysis (#14) reports seed-mean per-class recall
for the ordered and shuffled conditions separately (`error_analysis_per_class.csv`). It has no
ordered-minus-shuffled analysis and no seed-consistency analysis. My seed-mean per-class recalls match
their table exactly (max |diff| 0) for both orders.

**Checks (all pass):**
- per-class differences averaged over the 60 present classes reproduce the M09 class-mean difference for every seed (max |diff| 7.1e-17);
- 960 class rows and 60 summary rows are written.

## Verified observations

**Condition level** (`expB_class_seed_stability.csv`). "O-higher" and "S-higher" count classes with a reproducible ordered-higher or shuffled-higher effect.

| τa | W | Class-mean diff | O-higher | S-higher | Opposite signs | Strict total | Permutation reference | Share of perms ≥ observed | Mean cross-seed r |
|---|---|---|---|---|---|---|---|---|---|
| 0.25 | 0.5 | +.0063 | 0 | 2 | 29 | 2 | 3.7 | .901 | −.15 |
| | 1 | +.0205 | 7 | 6 | 26 | 13 | 6.2 | .006 | +.07 |
| | 2 | +.0184 | 11 | 7 | 19 | 18 | 4.2 | <.001 | +.40 |
| | 4 | +.0437 | 12 | 5 | 17 | 17 | 6.2 | <.001 | +.41 |
| 0.5 | 0.5 | −.0144 | 0 | 2 | 22 | 2 | 2.7 | .773 | −.06 |
| | 1 | −.0003 | 3 | 4 | 26 | 7 | 3.0 | .026 | −.13 |
| | 2 | +.0045 | 3 | 5 | 22 | 8 | 3.7 | .018 | +.21 |
| | 4 | +.0163 | 8 | 5 | 19 | 13 | 4.6 | <.001 | +.26 |
| 1 | 0.5 | −.0067 | 3 | 6 | 19 | 9 | 2.6 | <.001 | +.03 |
| | 1 | +.0023 | 4 | 4 | 21 | 8 | 3.6 | .018 | +.17 |
| | 2 | +.0042 | 3 | 3 | 22 | 6 | 2.6 | .037 | +.17 |
| | 4 | +.0150 | 10 | 8 | 14 | 18 | 4.4 | <.001 | +.44 |
| 2 | 0.5 | +.0037 | 3 | 1 | 22 | 4 | 2.2 | .174 | −.07 |
| | 1 | +.0106 | 4 | 4 | 22 | 8 | 3.1 | .011 | +.20 |
| | 2 | +.0128 | 4 | 1 | 30 | 5 | 3.3 | .202 | −.14 |
| | 4 | +.0107 | 4 | 2 | 23 | 6 | 3.1 | .085 | +.11 |

- **Overall:** strict agreement exceeds the permutation mean in **14 of 16** conditions. In 11 of them, at most 5% of permutations reach the observed count (exploratory, uncorrected).
- **Direction:** across all conditions, 79 class-condition cells are reproducibly ordered-higher and 65 reproducibly shuffled-higher.
- **Where agreement is strongest:** at the 4 s window at τa 0.25 and 1 s, and at τa 0.25 s, W 2 s (17–18 classes, mean cross-seed r ≈ 0.40–0.44).
- **Where it is weakest:** at W = 0.5 s (T = 2), where agreement is near the permutation reference at τa 0.25, 0.5 and 2 s.

**Class level** (`expB_class_order_summary.csv`, all 60 classes):
- 42 classes have at least one reproducible effect, and 17 of them have reproducible effects in *both* directions in different conditions.

**Reproducibility depends strongly on test support:**

| Test support | Class-condition cells | Reproducible | Rate |
|---|---|---|---|
| 2–4 | 160 | 2 | 1.3% |
| 5–9 | 128 | 7 | 5.5% |
| 10–29 | 416 | 55 | 13.2% |
| 30–99 | 160 | 41 | 25.6% |
| ≥ 100 | 96 | 39 | 40.6% |

Rare-class recall moves in steps of 1/n and is often 0 under both orders, so rare classes rarely show a reproducible effect in either direction.

**Classes meeting the representative rule (all of them):**

| Class (test support) | Reproducible ordered-higher / shuffled-higher conditions | Direction |
|---|---|---|
| `align_objects` (311) | 0 / 9 | shuffled higher |
| `take_bolt` (98) | 0 / 7 | shuffled higher |
| `take_partial_model` (136) | 0 / 5 | shuffled higher |
| `take_red_angled_perforated_bar` (25) | 5 / 0 | ordered higher |
| `take_red_perforated_bar` (29) | 4 / 0 | ordered higher |
| `put_screw` (28) | 4 / 0 | ordered higher |
| `take_gray_angled_perforated_bar` (23) | 4 / 0 | ordered higher |
| `plug_handlebar` (19) | 4 / 0 | ordered higher |
| `take_handlebar` (14) | 3 / 0 | ordered higher |
| `take_rim` (10) | 3 / 0 | ordered higher |

**The most frequent classes also lean towards the shuffled model** without meeting the rule, because each has at least one opposite reproducible condition:

| Class (test support) | Mean of the 16 seed-mean differences | Reproducible conditions (O-higher / S-higher) |
|---|---|---|
| `check_booklet` (763) | −.062 | 1 / 7 |
| `plug_screw` (145) | −.052 | 2 / 5 |
| `put_partial_model` (110) | −.027 | 2 / 3 |

## Descriptive interpretation

- **Order effects are more reproducible than the 2 s dip effects.** M07 found mostly unstable class changes between windows. Here, many classes keep the sign of their ordered-minus-shuffled difference across all three seeds, well above the permutation reference in most conditions, especially at longer windows.
- **Effects run in both directions.** Several mid-frequency "take/put/plug" part classes are reproducibly higher with ordered frames. The highest-frequency classes (`align_objects`, `take_bolt`, `take_partial_model`; also leaning: `check_booklet`, `plug_screw`) are reproducibly higher with shuffled frames.
- **This fits the aggregate pattern.** Class-mean recall gives frequent classes little weight, which is consistent with the shuffled LSTM having the higher sample-level Top-5 accuracy in 12 of 16 conditions (`expB_condition_statistics.csv`) while the ordered LSTM has higher class-mean recall at longer windows. That observation is **descriptive only**.
- **These results do not show that any action inherently requires temporal order.** The shuffled condition changes order and final-frame recency together. The classes are imbalanced, and the shuffled-higher pattern for frequent classes could reflect prediction-frequency or recency effects. All of this is exploratory with three seeds.

## Plausible explanations (not established)

- Ordered input (with the latest frame last) may help classes whose cue is a recent part-handling motion; shuffled input may push predictions toward frequent, visually generic classes. Neither is tested here.
- Some reproducible effects at W = 0.5 s and 1 s may reflect the partial shuffle at small T: at T = 2, half the samples are unshuffled.

## Unresolved

- A latest-frame-preserving control would help separate order from recency (M10, future work). Such a control must also use a separate random stream for frame shuffles, so that training batch order does not diverge from the ordered run.
- Effects for rare classes cannot be estimated reliably from 2–9 test samples.
- The dependence of samples within the 7 test videos is not modelled (no video IDs).

## Outputs (`contributions/haritha/results/`)

| File | Rows | Content |
|---|---|---|
| `expB_per_class_order_effects.csv` | 960 | 16 conditions × 60 classes: per-seed recalls and differences, mean, SD, sign category, contribution to the class-mean difference |
| `expB_class_seed_stability.csv` | 16 | Condition-level sign counts, permutation reference, correlations |
| `expB_class_order_summary.csv` | 60 | Class-level summary across conditions and the representative rule |
| `figures/expB_class_order_sensitivity.png` | | Heatmap of all 60 classes × 16 conditions, with reproducible cells marked; reproducible counts per condition |
