# Frame-order methodology: what Experiment B's shuffle changes (M10, HARITHA-03)

This document examines how the shuffled condition is built and what the ordered-versus-shuffled
comparison can and cannot isolate. It relies on reading the team's code (notebook 02, cells 19–20) and on
replaying the code's random-number streams (`verify/frame_order.py`). No model is trained.

```bash
.venv/bin/python -I -B contributions/haritha/verify/frame_order.py
```

Outputs:
- `results/frame_order_permutation_check.csv`: 48 rows, window × seed × stream.
- `results/frame_order_batch_order_check.csv`: 12 rows, window × seed.

## 1. Implementation (verified from code)

**The model** (cell 19, `AnticipationHead`). A shared 2048 → 512 projection is applied to every
frame. A one-layer unidirectional LSTM reads the frames in array order (oldest first in the
ordered condition), and the classifier uses the **final hidden state** `h_n[-1]`. The last frame in
the sequence is therefore the most recent input to the state that is classified.

**The shuffle** (cell 20):

```python
def shuffle_frames(x, generator):
    perm = torch.argsort(torch.rand(x.shape[0], x.shape[1], generator=generator), dim=1)
    return torch.gather(x, 1, perm[:, :, None].expand_as(x))
```

| Question | Answer (code) |
|---|---|
| Which frames are permuted? | **All T frames** of each sample, including the most recent observed frame. Each sample gets its own permutation. |
| Does the latest frame stay last? | Only by chance: position j receives frame perm[j], so the latest frame stays last only when perm[T−1] = T−1. |
| Same frame content? | Yes. The same frame indices and the same features are only reordered: same T, window and horizon. |
| Training shuffles | In `train_run`, a new permutation for every sample in every batch, drawn from `g = Generator().manual_seed(seed)`. |
| Validation and test shuffles | In `predict`, a new `Generator().manual_seed(10000 + seed)` is created on **every call**. Evaluation orders are therefore fixed per seed: identical at every epoch's validation (used for checkpoint selection) and in the final validation and test predictions. |
| Shared generator | The training generator `g` also produces each epoch's batch order (`torch.randperm(n, generator=g)`). In shuffled runs, the frame draws consume the same stream. |
| Separate models? | Yes. Ordered and shuffled runs are separate `train_run` calls with their own records and predictions. They share hyperparameters and configuration (verified for all 48 pairs in M09). No checkpoints are shared, and none are saved. |
| Same initial weights? | **Inferred from code.** `set_seed(seed)` precedes model construction, and the architecture does not depend on order or window, so runs with the same seed should start from the same weights. Dropout masks come from the device generator and cannot be replayed here. |

## 2. Probability that the latest frame stays last

**Theoretical values** for a uniform random permutation of T frames:
- P(latest frame stays last) = 1/T.
- P(the whole chronological order is kept) = 1/T!.

**Reconstructed values** come from replaying the code's CPU torch random streams with the installed
torch 2.15.0, the version in the run records. The permutations were **never saved**, so these are
reconstructions that assume an unchanged code path and RNG. They are not observations from artifacts.
Values are means over seeds 0–2.

| Window | T | Theoretical P(latest last) | Reconstructed: training (151,260 per seed) | Reconstructed: validation (976) | Reconstructed: test (2,810) | Theoretical P(order kept) |
|---|---|---|---|---|---|---|
| 0.5 s | 2 | 0.5000 | 0.4996 | 0.5085 | 0.4985 | 0.5 |
| 1 s | 4 | 0.2500 | 0.2501 | 0.2531 | 0.2535 | 0.042 |
| 2 s | 8 | 0.1250 | 0.1251 | 0.1178 | 0.1227 | 2.5e-5 |
| 4 s | 16 | 0.0625 | 0.0626 | 0.0553 | 0.0588 | 4.8e-14 |

The reconstructed shares match theory within sampling error. The evaluation values vary more
because they come from one fixed draw of 976 or 2,810 permutations per seed.

Consequences:
- **At W = 0.5 s (2 frames)**, about half of the "shuffled" samples are presented exactly in the original order. The shuffled condition is only half-shuffled there.
- **At W = 4 s (16 frames)**, the latest frame is last for about 6% of samples. For the rest, the LSTM's final input is an older frame. The latest frame's position is uniform: across all samples it sits about 7.5 positions before the end on average, and 8 positions for the samples where it is not last (reconstructed mean positions are in the CSV).

## 3. Batch-order divergence (reconstructed)

`frame_order_batch_order_check.csv` compares each ordered run's batch order with its shuffled
partner's, for every window and seed (12 pairs):

- **Epoch 1:** the batch order is identical in all 12 pairs. Both runs draw `randperm` first from the same seed.
- **Epochs 2–30:** the order differs in every pair. The shuffled run's frame draws advance the shared generator.

So ordered and shuffled runs differ not only in frame order but also in the sequence of mini-batches
from epoch 2 on. This is a second, smaller source of difference between the paired runs, of the
same kind as seed-to-seed variation. It is not an error, but it means that a single paired difference
mixes the order effect with training-path variation. That is why the 3-seed spread matters.

## 4. What Experiment B can and cannot isolate

The ordered and shuffled conditions differ in **two** ways at once:
1. **Chronological order:** whether frames arrive oldest to newest.
2. **Recency of the final input:** whether the most recent observed frame, nearest the action onset, is the last input to the hidden state that is classified.

An ordered-minus-shuffled gain can come from either. For example, a model that mainly uses the latest
frame, and ignores the order of earlier ones, would also be hurt by this shuffle. **Experiment B
therefore does not isolate temporal order independently of final-frame recency.** Its results show
that this particular shuffle reduces class-mean Top-5 recall in some conditions (M09). They do not
show which of the two properties is responsible. The team's text describes the gap as "the value of
temporal order"; it should be read as order *plus* recency.

The confound grows with T. P(latest last) falls from 0.5 at T = 2 to 0.06 at T = 16, and Experiment
B's clearest gaps occur at the 4 s window (M09). This pattern is compatible with both explanations and
does not decide between them.

## 5. A control that would separate the two (future work; not implemented)

- **Latest-frame-preserving shuffle.** Permute only frames 1…T−1 and keep the most recent frame at position T. Comparing ordered with this control would help isolate the order of earlier context with recency held fixed, provided the random-stream issue below is also addressed. Comparing this control with the full shuffle would estimate the contribution of the final-frame position, under the same condition.
- **Supporting variants:**
  - a *reversed-order* condition (deterministic, newest first);
  - a *last-frame-only* reference, which already exists as the single-frame model, though with a different head.
- **Requirements:** each control needs new training runs with the same configuration and seeds. It must also draw frame shuffles from a separate random stream, so that training batch order and other generator-dependent choices stay identical to the ordered run. Otherwise the pair again differs in more than one way (§3). This is outside the agreed scope (no retraining) and is recommended for future work only.

## 6. Limitations

- The reconstruction assumes the notebook code and torch RNG behaviour that produced the runs. It cannot be checked against saved permutations, because none exist.
- Equality of initial weights between paired runs is inferred from code, not observed. No checkpoints or initial states were saved.
