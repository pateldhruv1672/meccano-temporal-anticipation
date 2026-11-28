# Contribution scope: Naga Sai Haritha Gottumukkala

Reference commit: `256368b1ef1fb90e56e9764273f7b20401fdfdc4`. Status at M01: **planned; no analysis completed.**

## Assignment record and scope clarification

The original project action plan assigned Haritha implementation ownership for the training pipeline,
the LSTM baseline and Experiments A and B. Later, following Drashti's instructions, Viraat assigned the
six operational responsibilities documented below: independent verification of Experiments A and B,
analysis of the 2 s dip and per-class/H2 findings, an executed verification notebook, and the LSTM and
Experiment A/B report sections. Viraat explicitly authorized use of the existing saved predictions and
said that retraining or downloading the dataset was unnecessary. He retained the single-frame baseline
and reproducibility work and instructed Haritha to keep this work on a separate, unmerged branch.

These later team instructions define this contribution. They supersede the earlier implementation
ownership for Haritha's individual deliverables, but they do not change attribution: the original models
and experiments were implemented and trained by the team, not by Haritha.

## What this contribution is, and is not

- It **is** an independent recomputation of Experiments A and B from the team's saved
  predictions, plus additional exploratory analyses of those predictions.
- It is **not** a retraining of any model, a reproduction of feature extraction, or new
  experiments. The existing LSTM and single-frame models were implemented and trained by
  the team in `notebooks/02_experiments.ipynb` (issues #7–#11). I did not train them.
- It does **not** cover a mean-pooling baseline. No mean-pooling implementation or artifact
  exists in the repository at the reference commit.

## Boundaries with teammates' work

| Area | Owner of existing or ongoing work | My position |
|---|---|---|
| Single-frame baseline: verification of 12 runs, tuning/checkpoint checks, diagnostics, retraining | Viraat Chaudhary (branch `viraat-baseline-reproduction`) | Out of scope. Single-frame scores are used only as a reference line, never re-verified as a deliverable. |
| Experiment C (horizon, H1, cost) and its reproduction | Drashti Shah (#12); Viraat (independent reproduction) | Out of scope. Horizons appear in my tables only as a factor of Experiments A and B. |
| Seed statistics and bootstrap (#13) | Drashti Shah | I reuse the frozen definitions (pooled seed SD, paired seed-mean bootstrap) so results stay comparable. I do not rebuild the 56-comparison table. |
| Error analysis (#14): class frequency groups, confusions, qualitative examples, class-level 2 s dip table | Drashti Shah | Not duplicated. I recompute numbers only where my checks need them. |
| Independent audit notebook (#15) | Drashti Shah | My verification is separate. It uses separately written code and runs without the annotation files. |

My added analyses cover what the existing work does not: **validation vs test behaviour,
seed consistency of effects, paired sample-level prediction flips, class-level sensitivity to
frame order, and a pre-defined diminishing-returns contrast for H2.**

## Responsibilities

### HARITHA-01: Experiment A verification

- **Objective:** confirm the recorded ordered-LSTM results for windows 0.5/1/2/4 s × horizons 0.25/0.5/1/2 s × seeds 0/1/2, with single-frame scores as a reference.
- **Existing team work:** 48 ordered-LSTM and 12 single-frame main runs; `results/summary.csv`, `results/expA_window_steps.csv`, `results/expA_window_pairs.csv`, `results/expA_saturation.csv`, `results/figures/expA_history_length.png`.
- **My contribution:** separately written metric code; per-seed and seed-mean tables for all four metrics; an exact comparison with the recorded tables; a check that the run configuration is the same for every window.
- **Source artifacts:** the 60 Experiment A NPZ files and run records.
- **Deliverables:** verification table, list of discrepancies (or confirmation of none), and a notebook section.
- **Limitations:** this verifies the saved predictions, not training; probabilities are float16.
- **Done when:** every recorded value is matched or each difference is explained.

### HARITHA-02: The 2 s history-window dip

- **Objective:** establish where the reported dip appears (metric, horizon, seed) and what the saved evidence can say about it.
- **Existing team work:** Experiment A findings (notebook 02, cell index 35) and the class-level dip table from #14 (`results/error_analysis_window_dip.csv`, cell index 50).
- **My contribution:** per-seed presence of the dip; comparison of validation and test window curves; seed consistency of class-level differences; comparison of between-window flips with flips between seeds of the same condition.
- **Source artifacts:** NPZ validation and test predictions for the ordered LSTM; run-record training curves.
- **Deliverables:** tables and figures, plus a short findings note that separates observations, existing interpretations and untested hypotheses.
- **Limitations:** validation scores belong to the selected checkpoints and are optimistically biased. Only three seeds. The analysis is exploratory, because the dip was found on test. Without annotations, the window's content (for example the previous action) cannot be examined. No causal claim.
- **Done when:** every claim about the dip has a reproducible number behind it, and the limits are stated.

### HARITHA-03: Experiment B verification

- **Objective:** confirm the ordered vs shuffled comparison at every window, horizon and seed.
- **Existing team work:** 48 shuffled-LSTM runs; `results/expB_order.csv`; `results/figures/expB_frame_order.png`; findings in notebook 02, cell index 39.
- **My contribution:** independent recomputation and comparison with the recorded table; written documentation of what the shuffle controls for and what it does not, including that it also moves the most recent frame.
- **Source artifacts:** the 96 ordered and shuffled LSTM NPZ files and run records; the shuffle code in notebook 02, cell index 20.
- **Deliverables:** verification table, confound note, notebook section.
- **Limitations:** Experiment B does not separate chronological order from final-frame recency. This cannot be resolved without retraining.
- **Done when:** recorded values are matched and the confound is documented from the source code.

### HARITHA-04: Per-class analysis and H2

- **Objective:** identify which classes change most with window length and frame order, and interpret H2 ("more past frames help at first, but the benefit shrinks").
- **Existing team work:** per-class tables and frequency groups from #14; the two H2 readings in notebook 02 (cell indices 32–35, 47).
- **My contribution:** class-level ordered vs shuffled differences together with their consistency across seeds; a diminishing-returns contrast defined before computing it (for example, gain from 0.5→1 s minus gain from 2→4 s), estimated with the team's paired seed-mean bootstrap.
- **Source artifacts:** NPZ predictions; `results/audit/class_counts.csv` for class names.
- **Deliverables:** class-level tables and figures; an H2 summary covering evidence for and against.
- **Limitations:** many classes have very few test samples. A class-level effect that is unstable across seeds is reported as unstable, not assumed to be noise. Many comparisons, three seeds.
- **Done when:** the H2 conclusion follows from a contrast defined in advance, with its uncertainty and limits.

### HARITHA-05: Executed verification notebook

- **Objective:** one notebook that runs from a clean checkout and recomputes every number I report.
- **Deliverable:** `notebooks/` notebook with outputs; figures in `figures/`; tables in `results/`.
- **Limitations:** it needs only the repository and the existing environment; it does not run the team's training code.
- **Done when:** it executes end to end without errors, and the source manifest check still passes afterwards.

### HARITHA-06: Report sections

- **Objective:** an LSTM methodology section and Experiment A/B results sections for the final report.
- **Source:** model and training code in notebook 02 (cell indices 19–20), `configs/experiments.yaml`, `results/hparams.json`, and my verified results.
- **Limitations:** values are described as the ones actually used in the experiments; deviations from the proposal are stated.
- **Done when:** every technical statement can be traced to a source cell, configuration value or verified result, and the report sections include verified academic references.
