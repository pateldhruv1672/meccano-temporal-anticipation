# Methodology notes

Permanent record of evaluation conventions, experimental caveats, profiling protocol and statistical limitations for the MECCANO temporal action anticipation project. High-level design and headline results remain in the [README](../README.md). Reproduction procedures are in [REPRODUCTION.md](REPRODUCTION.md). Dataset terms are in [DATA.md](DATA.md).

## Metric provenance

Derived evaluation tables use **committed float16 prediction archives** (`results/predictions/*.npz`) as the canonical source. Run JSON records store metrics computed on float32 probabilities before those archives were written; the JSON files remain immutable historical records and are not overwritten.

On the main test split, float16 recomputation differs from the historical float32 run-record value in **24 of 108** runs (**15** differ by more than 0.0001; maximum absolute difference **0.003194**). See [`results/metric_provenance.csv`](../results/metric_provenance.csv).

**Ranking and averaging.** Class IDs are ordered by descending predicted score with a stable sort, so exact probability ties go to the lower class ID. Class-mean Top-5 recall is the unweighted mean of per-class Top-5 hit rates over classes present in the evaluated sample set (60 on test). Sample-weighted Top-5 accuracy can reverse class-mean conclusions under MECCANO’s imbalance; both are reported where relevant.

## Experiment A: history duration

Observation windows of 0.5, 1, 2 and 4 s (ordered LSTM) are compared at each anticipation horizon. The relationship between window length and class-mean Top-5 recall is **non-monotonic**. In particular, the 2 s window underperforms neighbouring durations at short horizons.

At τa = 0.5 s, W=2 s is below W=1 s and W=4 s by about **0.0130** and **0.0131** class-mean Top-5. It loses relative to W=1 s in **27 of 60** present classes and relative to W=4 s in **26 of 60**; the five largest per-class losses account for only about **33%** and **35%** of the total negative mass, so the dip is distributed rather than driven by a few outliers ([`results/error_analysis_window_dip.csv`](../results/error_analysis_window_dip.csv); [`results/expA_window_pairs.csv`](../results/expA_window_pairs.csv)).

Haritha’s independent review notes that the dip is absent from validation seed means at every horizon and appears against both neighbours in all three test seeds only at τa = 0.5 s. Between-window Top-5 correctness flip rates (about **13.8–25.1%**, mean **18.4%**) and within-window seed-churn rates (about **15.0–26.9%**, mean **18.2%**) are similar in magnitude; that similarity is descriptive and does **not** establish statistical equivalence or a causal mechanism ([figure](../results/figures/prediction_flips_vs_seed_churn.png); historical verification tree at [`8047fe4`](https://github.com/pateldhruv1672/meccano-temporal-anticipation/tree/8047fe49f1a8e2eef67c364114c14e833d69b908/contributions/haritha)).

**Interpretation.** Additional temporal context is not uniformly beneficial. These results do **not** establish a consistent diminishing-returns threshold (H2). No causal explanation for the intermediate-window dip is claimed.

Two complementary H2 readings appear in notebook 02 and the Experiment A tables: (1) a pre-registered step rule that stops at the first non-improving window step, which the 2 s dip can make misleading; (2) a proposal-faithful reading based on the shortest window that no longer window beats by more than pooled seed SD ([`results/expA_saturation.csv`](../results/expA_saturation.csv), [`results/expA_window_steps.csv`](../results/expA_window_steps.csv)). Neither replaces the other.

## Experiment B: frame structure

Ordered and fully shuffled LSTM runs share the same architecture and hyperparameters. Full shuffling permutes every frame in the window, so it changes both chronological order and **which frame occupies the final LSTM input position**. Shuffle draws also consume the training RNG used for minibatch order: paired ordered/shuffled runs share epoch-1 batch order and diverge in epochs 2–30.

Accordingly, Experiment B supports conclusions about **structured temporal context**, not chronological order in isolation. A latest-frame-preserving shuffle would be a useful optional control in future work; it is not an unfinished required experiment of this project.

Ordered sequences have higher class-mean Top-5 than shuffled in 13 of 16 comparisons; 9 of 16 gains exceed pooled seed SD ([`results/expB_order.csv`](../results/expB_order.csv); [`results/seed_statistics.csv`](../results/seed_statistics.csv)).

## Computational profiling

Protocol (from [`configs/experiments.yaml`](../configs/experiments.yaml) and [`results/expC_cost.csv`](../results/expC_cost.csv)):

- Model-forward latency only (batch 1); inputs already resized/normalised to 400×224
- Excludes video decode, resize, disk I/O and host–device transfer
- **5** warm-ups and **30** timed repeats; MPS synchronised around each measurement
- CPU intra-op threads pinned and asserted to **4** immediately before CPU profiling
- Encoder precision matches extraction practice (float16 on MPS, float32 on CPU); heads in float32 as in training
- FLOPs count multiply–add as two operations for conv/linear/LSTM matrix work; normalisation, activations, pooling, softmax and memory ops are omitted

**Full recomputation** runs the ResNet encoder on every window frame. **Cached-feature reuse (streaming)** encodes only the newest frame and reuses stored features for the rest. On the measured Apple MPS platform, median latency at 16 frames is about **106.96 ms** (full recompute) versus about **9.46 ms** (streaming).

**CPU 16-frame anomaly.** Under the same pinned-thread protocol, default-backend CPU full-recompute median latency at 16 frames is about **2277 ms** (recorded in `expC_cost.csv` and retained). Focused diagnostics reproduced ResNet-50 batch latencies of about 27.4 / 46.8 / 90.4 / 173 / 2274 ms at batches 1 / 2 / 4 / 8 / 16; batch 16 dispatched to `aten::_nnpack_spatial_convolution`. Disabling NNPACK reduced the 16-frame case to roughly **334–350 ms**. The original default-backend measurement is not “corrected”; the behaviour is platform- and backend-specific. Deployment-oriented reading relies primarily on the regular MPS scaling.

## Statistical limitations

Three related but distinct uncertainty views are reported:

1. **Training-seed variability** — three seeds (0, 1, 2); sample SDs and pooled seed SD for paired gains ([`results/seed_statistics.csv`](../results/seed_statistics.csv)). Exceeding pooled seed SD is a descriptive threshold, not a hypothesis test.
2. **Individual-action bootstrap** — 2,000 paired resamples of the 2,810 test indices ([`results/bootstrap_reliability.csv`](../results/bootstrap_reliability.csv)): 17 / 37 / 2 above / containing / below zero across 56 comparisons.
3. **Video-grouped bootstrap** — 10,000 paired resamples of seven test videos, RNG seed `20261211` ([`results/video_grouped_bootstrap.csv`](../results/video_grouped_bootstrap.csv)): 23 / 31 / 2. Seeds are not resampled. Present-class counts per replicate range from 48 to 60 (median 59).

All intervals are uncorrected and descriptive. Within-video dependence, three seeds and seven held-out videos limit precision. No family-wise significance claim is made.

## Other limitations

- Frozen ImageNet ResNet-50 encoder; no end-to-end visual fine-tuning
- Action onsets taken from ground-truth annotations (known onset assumption)
- Two validation videos (noisy hyperparameter selection); seven test videos
- No external-dataset generalization study; no deployment-readiness claim
- Tuning runs (#8, #9) were trained on CPU before MPS main runs; device is recorded per run
- LSTM hyperparameter choice wins on a sharp validation peak; the runner-up is within noise of a two-video validation set—the pre-declared selection rule was kept

**Audit notebook notes** ([`notebooks/03_audit.ipynb`](../notebooks/03_audit.ipynb)). All 108 main run records match the current config hash. The 12 validation-only CPU tuning records retain an older pre-MPS config hash (`env.train_device` still records CPU). In one selected LSTM tuning row, historical float32 class-mean Top-1 and Top-1 accuracy differ from float16 recomputation by about −0.000330688 and −0.00102459; the class-mean Top-5 selection metric is identical, so model selection is unaffected. Issue #14 probability proxies match within `1e-7` float32 serialization tolerance.

**Error-analysis conventions.** Quantitative error tables average metrics over the three saved seed runs (not probability ensembles). Frequency bins use eligible training counts: rare &lt;20, medium 20–99, common ≥100. Qualitative examples used a fixed seed-0 median-rank protocol; manual visual fields are descriptive and non-causal ([`results/error_analysis_*.csv`](../results/), [`results/figures/error_analysis_quantitative.png`](../results/figures/error_analysis_quantitative.png)).

Responsible use of MECCANO (no redistribution of raw videos or feature caches in this repository) is stated in [DATA.md](DATA.md) and the README.
