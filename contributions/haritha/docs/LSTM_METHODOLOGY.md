# LSTM Methodology (HARITHA-06, M14)

*Report section prepared by Naga Sai Haritha Gottumukkala for the DATA 255 Group 2 final report.*

**Attribution.** The model, data pipeline, training and experiments described here were implemented
and run by the team in `notebooks/01_feature_extraction.ipynb` and `notebooks/02_experiments.ipynb`.
The Git history attributes the commits for issues #3–#11 to Dhruvkumar Patel. My contribution is the
independent verification of their saved outputs and the analyses built on them
(`contributions/haritha/`). This section documents the implementation **as it exists in the
repository**. Every value below was read from the code, `configs/experiments.yaml`,
`results/hparams.json` or the run records, and checked against them. Cell numbers refer to
0-based positions in the notebook JSON.

## 1. Task

**Data.** MECCANO consists of first-person videos of 20 participants assembling a toy motorbike [1]. The team
uses the RGB videos (1920 × 1080, 12 fps) and the action temporal annotations: **61 action classes**, each
annotation giving a start and end frame. The published video-level split is used: 11 training, 2
validation and 7 test videos, one participant per video.

**Task.** Action anticipation: given only video observed **before** an action starts, predict which of the
61 actions will begin.

**Observation window and horizon.** Let an action start at native frame *s*. For an anticipation horizon
τa, the last observed frame is

$$t_{\text{last}} = s - \operatorname{round}(12\,\tau_a).$$

The model sees a window of *W* seconds that ends at this frame. Frames are sampled at 4 per second
(every third native frame), so a window contains *T* = 4*W* frames, ordered oldest to newest:

| W (s) | 0.5 | 1 | 2 | 4 |
|---|---|---|---|---|
| T (frames) | 2 | 4 | 8 | 16 |

τa ∈ {0.25, 0.5, 1, 2} s. The single-frame reference sees only frame *t*_last. (Cell 13, `frame_index`.)

## 2. Samples and leakage prevention

**One shared sample set.** Every condition is evaluated on the **same** samples. An annotation is
eligible only if the longest window (4 s) at the longest horizon (2 s) fits inside its video. That
requires at least 24 + 15 × 3 = **69 native frames (5.75 s)** before the action starts. Exact duplicate
annotations (same video, frames and label) are counted once; 8 copies were dropped.

| Split | Annotations | Eligible samples | Classes present |
|---|---|---|---|
| Train | 5,057 | 5,042 | 61 |
| Validation | 977 | 976 | 56 |
| Test | 2,823 | 2,810 | 60 |

The eligibility rule removes no class from any split in which it was annotated (team notebook output: no class lost in train, validation or test). Validation and test contain fewer than 61 classes because 5 and 1 classes, respectively, never occur in their annotations, not because of filtering (`results/audit/class_counts.csv`, `sample_eligibility.csv`, `sample_counts.csv`).

**Leakage checks** (cells 12–13):
- **Splits:** splits are disjoint by video, and therefore by participant.
- **Frame indices:** assertions check that every index lies inside its own video, strictly before the action onset, with the correct spacing and length.
- **Standardisation:** feature standardisation statistics come from training videos only.

## 3. Frozen ResNet-50 features

Notebook 01 decodes **every** native frame:
- **Preprocessing:** the full frame is resized to 400 × 224 (aspect ratio kept, no crop, so hands and parts at the frame edges stay visible), then normalised with ImageNet statistics.
- **Encoder:** a frozen torchvision ResNet-50 (`IMAGENET1K_V2`, classifier removed) [2].
- **Storage:** the 2048-dimensional global-average-pooled feature is stored as float16. In total, 301,054 frames from 20 videos are stored in `data/features/`, which is git-ignored and not used by my verification.
- **No augmentation:** features are computed once, so image augmentation is not possible without re-running the encoder.

**Standardisation** (cell 12). Model inputs are standardised per dimension with the mean $\mu$ and
standard deviation $\sigma$ of the **170,327 training-video frames**:

$$\tilde{x}_t = (x_t - \mu)/\sigma, \qquad x_t \in \mathbb{R}^{2048}.$$

A batch has shape **(B, T, 2048)**, float32, with the oldest frame first.

## 4. Architecture

`AnticipationHead` (cell 19). Both models share the projection and the classifier; they differ only
in how frames are combined.

| Stage | LSTM model | Single-frame reference |
|---|---|---|
| Input | $\tilde{x}_1,\dots,\tilde{x}_T$, shape (B, T, 2048) | $\tilde{x}_T$ only |
| Projection (every frame) | Linear 2048 → 512, ReLU, Dropout(p) | same |
| Temporal model | 1-layer unidirectional LSTM [3], input 512, hidden 512, `batch_first`; initial state $h_0 = c_0 = 0$ (PyTorch default) | none |
| Aggregation | final hidden state $h_T$ (`h_n[-1]`) | projected last frame |
| Classifier | Dropout(p), Linear 512 → 61 | same |
| Output | softmax over 61 classes | same |

**Formulation.** For a window $\tilde{x}_{1:T}$:

$$z_t = \operatorname{Dropout}_p\!\big(\operatorname{ReLU}(W_p\tilde{x}_t + b_p)\big)\in\mathbb{R}^{512},$$

$$\begin{aligned}
i_t &= \sigma(W_{ii}z_t + b_{ii} + W_{hi}h_{t-1} + b_{hi}), &
f_t &= \sigma(W_{if}z_t + b_{if} + W_{hf}h_{t-1} + b_{hf}),\\
g_t &= \tanh(W_{ig}z_t + b_{ig} + W_{hg}h_{t-1} + b_{hg}), &
o_t &= \sigma(W_{io}z_t + b_{io} + W_{ho}h_{t-1} + b_{ho}),\\
c_t &= f_t \odot c_{t-1} + i_t \odot g_t, &
h_t &= o_t \odot \tanh(c_t),
\end{aligned}$$

$$\hat{p} = \operatorname{softmax}\!\big(W_c\,\operatorname{Dropout}_p(h_T) + b_c\big)\in\Delta^{61}.$$

No padding or masking is needed, because every sample in a condition has the same *T*. The LSTM reads
frames in array order and classifies from the state after the **last** input, so the final position
is the most recent input to the classified state. This matters for Experiment B (§7).

**Trainable parameters.** The counts match the run records (`params`) and the notebook output:

| Component | Count | Calculation |
|---|---|---|
| Projection | 1,049,088 | 2048·512 + 512 |
| LSTM | 2,101,248 | 4·512·(512 + 512) + 2·4·512 (two bias vectors, PyTorch convention) |
| Classifier | 31,293 | 512·61 + 61 |
| **LSTM model total** | **3,181,629** | the same at every window length |
| Single-frame total | 1,080,381 | projection + classifier |
| Frozen ResNet-50 (not trained) | 23,508,032 | |

## 5. Training

`train_run` (cell 20), with every setting taken from `configs/experiments.yaml`:

| Setting | Value |
|---|---|
| Loss | cross-entropy with label smoothing 0.1 [5] |
| Optimiser | AdamW, weight decay 0.01 [6] |
| Learning rate, dropout *p* | LSTM **1e-3, 0.5**; single frame 3e-4, 0.3 (`results/hparams.json`) |
| Schedule | per-step: linear warm-up over 1 epoch, then cosine decay to 0; the cosine-annealing form follows [7], without warm restarts |
| Batch size, epochs | 128, **30** (40 steps per epoch for 5,042 training samples); the same budget for every run |
| Early stopping, gradient clipping | none |
| Checkpoint | the epoch with the highest **validation class-mean Top-5 recall** (strict improvement, so the earliest epoch wins ties); kept in memory, not saved to disk |
| Device | Apple GPU (MPS) for all 108 main runs; CPU for the 12 tuning runs |
| Seeds | 0, 1, 2; `set_seed` seeds Python, NumPy and PyTorch, and a CPU `torch.Generator(seed)` draws the batch order |

**Hyperparameter selection** (cells 24 and 26). A small grid, learning rate {3e-4, 1e-3, 3e-3} ×
dropout {0.3, 0.5}, was evaluated on **validation only**, at τa = 1 s and seed 0, with the LSTM
at W = 2 s. The setting with the best validation class-mean Top-5 was frozen for all later runs of
that model family, including every window and the shuffled variant. Test predictions were produced
only in the main runs.

| Model | Selected | Validation cm-Top-5 (best epoch) | Runner-up |
|---|---|---|---|
| LSTM, W = 2 s | lr 1e-3, dropout 0.5 | 0.2556 (epoch 6) | lr 3e-4, dropout 0.5: 0.2505 (epoch 15) |
| Single frame | lr 3e-4, dropout 0.3 | 0.2119 (epoch 17) | lr 3e-3, dropout 0.3: 0.1944 |

The team notes that the chosen LSTM setting wins on a one-epoch validation peak, and that the runner-up is
within the noise of a 2-video validation set. Windows other than 2 s were not tuned separately.

**Main runs** (cells 30 and 37). Each run trains 30 epochs and keeps the best validation epoch, then
saves validation and test softmax probabilities (float16) with their labels to
`results/predictions/<run_id>.npz`, and a record to `results/runs/<run_id>.json`:

- **Experiment A:** ordered LSTM, 4 windows × 4 horizons × 3 seeds = **48 runs**, plus the single-frame reference, 4 horizons × 3 seeds = **12 runs**.
- **Experiment B:** shuffled LSTM, 4 × 4 × 3 = **48 runs**.
- **Total:** 108 distinct trained models. The ordered-LSTM runs serve both Experiment A and, as the "ordered" arm, Experiment B, so they are **not** counted twice.

## 6. Evaluation metrics

For $N$ test samples with labels $y_i$, predicted probabilities $\hat{p}_i$, and the set
$\mathcal{C}$ of classes present in the labels:

- **Ranking.** Classes are sorted by decreasing probability, and exact ties go to the **lower class ID** (cell 15, `ranked`). Top-*k* hit: $h_i^{(k)} = \mathbb{1}[y_i \in \text{top-}k(\hat{p}_i)]$.
- **Primary metric: class-mean Top-5 recall.** Furnari, Battiato and Farinella introduced Top-*k*
  recall for egocentric action anticipation to account for future uncertainty; averaging the per-class
  recalls gives equal weight to each class [4].

  $$\text{cm-Top5} = \frac{1}{|\mathcal{C}|}\sum_{c\in\mathcal{C}}\frac{1}{n_c}\sum_{i:\,y_i=c} h_i^{(5)},$$

  Here $n_c$ is the class support. Classes absent from the evaluated labels are excluded, not counted as zero: $|\mathcal{C}|$ = 60 on test and 56 on validation. Every class weighs equally, so the frequent classes of this strongly imbalanced dataset (test support ranges from 2 to 763) cannot dominate.
- **Secondary metrics:**
  - class-mean Top-1 recall;
  - Top-1 and Top-5 **accuracy** (the mean over samples, i.e. sample-weighted);
  - per-class recall;
  - the Top-1 confusion matrix.
- **Reliability**, as frozen by the team before testing:
  - three seeds per condition;
  - a gain counts when it exceeds the pooled seed SD $\sqrt{(SD_a^2+SD_b^2)/2}$;
  - descriptive 95% paired-bootstrap intervals: 2,000 resamples of test samples, the same resample for both conditions and all seeds.

## 7. Ordered and shuffled inputs

The Experiment B variant (cell 20, `shuffle_frames`) feeds the same LSTM the same *T* frames in a
random order. For each sample, $\pi = \operatorname{argsort}(u)$ with $u \sim U(0,1)^T$, and the
input becomes $\tilde{x}_{\pi(1)},\dots,\tilde{x}_{\pi(T)}$.

- **Training:** a new permutation per sample in every batch, drawn from the same generator that orders the batches.
- **Validation and test:** a fixed permutation per sample, from `Generator(10000 + seed)`, re-created on each prediction call.

**All** frames are permuted, including the most recent one. The latest frame therefore stays last
only with probability 1/*T*. Ordered and shuffled runs are trained separately, with identical
configuration. What this comparison can and cannot isolate is discussed in the Experiment B section
and in [FRAME_ORDER_METHODOLOGY.md](FRAME_ORDER_METHODOLOGY.md).

## 8. Reproducibility

- **Configuration:** every setting lives in `configs/experiments.yaml` (SHA-256 `bd422d4e…`, stored in all 108 main-run records). The frozen hyperparameters are in `results/hparams.json`.
- **Repeatability:** the team verified that a run repeats exactly with the same seed on the same device (notebook 02, cell 22).
- **Checkpoints:** none were saved. The saved predictions are the canonical evidence. Retraining would require the feature cache.
- **Saved probabilities** are float16. The metrics in the run records were computed earlier from float32 probabilities and can differ slightly: in my verification, 67 of 720 Experiment A values and 77 of 1,152 Experiment B values. All are consistent with float16 ties ([EXPERIMENT_A_VERIFICATION.md](EXPERIMENT_A_VERIFICATION.md), [EXPERIMENT_B_VERIFICATION.md](EXPERIMENT_B_VERIFICATION.md)).
- **My independent verification** (HARITHA-01 to HARITHA-05):
  - an independently written metric implementation, tested by 60 unit tests;
  - SHA-256 fingerprints of 265 source artifacts;
  - integrity checks of all 120 prediction archives;
  - an executed notebook (`contributions/haritha/notebooks/expAB_verification.ipynb`).

  It recomputes every reported Experiment A and B value from the saved predictions. It is **not** an independent retraining of the models.

## Source map

| Topic | Location |
|---|---|
| Feature extraction and frame-alignment check | `notebooks/01_feature_extraction.ipynb`, cells 1–9 |
| Settings | `configs/experiments.yaml` |
| Samples, eligibility, window indices, standardisation | `notebooks/02_experiments.ipynb`, cells 12–13 |
| Metric definitions and checks | cells 15 and 17 |
| `AnticipationHead` | cell 19 |
| `train_run`, `predict`, `shuffle_frames` | cell 20 |
| Tuning | cells 24 and 26; `results/tuning_*.csv`, `results/hparams.json` |
| Main runs | cells 30 (Experiment A) and 37 (Experiment B); `results/runs/`, `results/predictions/` |

## References

1. F. Ragusa, A. Furnari, and G. M. Farinella, “MECCANO: A multimodal egocentric dataset for humans behavior understanding in the industrial-like domain,” *Computer Vision and Image Understanding*, vol. 235, art. 103764, 2023. [doi:10.1016/j.cviu.2023.103764](https://doi.org/10.1016/j.cviu.2023.103764).
2. K. He, X. Zhang, S. Ren, and J. Sun, “Deep Residual Learning for Image Recognition,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 770–778, 2016. [doi:10.1109/CVPR.2016.90](https://doi.org/10.1109/CVPR.2016.90).
3. S. Hochreiter and J. Schmidhuber, “Long Short-Term Memory,” *Neural Computation*, vol. 9, no. 8, pp. 1735–1780, 1997. [doi:10.1162/neco.1997.9.8.1735](https://doi.org/10.1162/neco.1997.9.8.1735).
4. A. Furnari, S. Battiato, and G. M. Farinella, “Leveraging Uncertainty to Rethink Loss Functions and Evaluation Measures for Egocentric Action Anticipation,” in *Computer Vision – ECCV 2018 Workshops*, pp. 389–405, 2019. [doi:10.1007/978-3-030-11021-5_24](https://doi.org/10.1007/978-3-030-11021-5_24).
5. C. Szegedy, V. Vanhoucke, S. Ioffe, J. Shlens, and Z. Wojna, “Rethinking the Inception Architecture for Computer Vision,” in *Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, pp. 2818–2826, 2016. [Official CVF publication](https://openaccess.thecvf.com/content_cvpr_2016/html/Szegedy_Rethinking_the_Inception_CVPR_2016_paper.html).
6. I. Loshchilov and F. Hutter, “Decoupled Weight Decay Regularization,” in *International Conference on Learning Representations (ICLR)*, 2019. [Official OpenReview publication](https://openreview.net/forum?id=Bkg6RiCqY7).
7. I. Loshchilov and F. Hutter, “SGDR: Stochastic Gradient Descent with Warm Restarts,” in *International Conference on Learning Representations (ICLR)*, 2017. [Official OpenReview publication](https://openreview.net/forum?id=Skq89Scxx).

## AI-assistance disclosure

This document was drafted with the help of an AI coding assistant, working under my direction in the
repository. I specified the content, and every architectural value, setting and count was checked
against the code, configuration and run records listed above.
