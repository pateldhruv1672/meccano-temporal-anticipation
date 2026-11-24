# Independent cross-member reproduction

**Status: procedure prepared; independent teammate execution is still pending.**

This check reproduces one reported Experiment C evaluation from six committed
prediction artifacts:

- ordered LSTM, 4 s history
- single-frame baseline
- 0.25 s anticipation horizon
- seeds 0, 1, and 2
- primary metric: class-mean Top-5 recall

It does not download MECCANO, read `data/`, extract features, run notebooks,
train models, or require a GPU.

## One-time setup

The person running this must be a teammate who did not write the pertinent
evaluation component.

Fresh clone:

```bash
git clone https://github.com/pateldhruv1672/meccano-temporal-anticipation.git
cd meccano-temporal-anticipation
git checkout <COMMIT_HASH_SUPPLIED_BY_PROJECT_OWNER>
uv sync
```

Existing clone:

```bash
git fetch origin
git checkout <COMMIT_HASH_SUPPLIED_BY_PROJECT_OWNER>
uv sync
```

Using an exact supplied commit makes the result unambiguous. Checking out a
commit directly may put Git in detached-HEAD state; that is expected for this
read-only verification.

## Run

From the repository root:

```bash
uv run python scripts/reproduce_expc_w4_h025.py
```

Expected runtime is under 5 seconds on an ordinary CPU, with well under
100 MB additional memory. No GPU or local dataset is needed.

Successful output ends with:

```text
gain (LSTM - single)=0.029439428660
pooled seed SD=0.010592831935
gain exceeds pooled seed SD: True
RESULT: PASS
```

The output also reports the exact Git commit, Python and NumPy versions, all
six seed scores, both means, and both sample SDs. The script exits nonzero and
prints `RESULT: FAIL` if an artifact is missing or any recomputed value differs
from the canonical result.

## Send back

Send the project owner:

```text
Name:
Git commit:
Python version:
Full script output:
PASS or FAIL:
```

Do not summarize away a failure. Send the complete output so it can be retained
as genuine cross-member reproduction evidence.
