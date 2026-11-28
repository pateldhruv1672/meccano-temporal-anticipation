"""M10: frame-order methodology. Reconstructs the shuffled condition's frame permutations.

The team's shuffle (notebook 02, cell 20) is
    perm = argsort(torch.rand(batch, T, generator=g), dim=1);  x = gather(x, 1, perm)
so output position j receives frame perm[j]; the latest frame stays last iff perm[T-1] == T-1.

Random streams, as written in cell 20 (CPU torch.Generator):
  * training:   g = Generator().manual_seed(seed); every epoch randperm(n_train, g) gives the batch
                order, then for shuffled runs one rand(batch, T, g) per batch (shared generator);
  * evaluation: predict() creates Generator().manual_seed(10000 + seed) on every call and draws one
                rand(batch, T, g) per 512-row batch, so evaluation orders are fixed per seed.

This script REPLAYS those random-number streams with the installed torch (2.15.0, the version in
the run records). It trains nothing, reads no features and writes only contribution files. The
permutations were never saved, so these are reconstructions under the assumption that the code
path and torch RNG are unchanged, not observations from artifacts.

Writes results/frame_order_permutation_check.csv and results/frame_order_batch_order_check.csv.
    .venv/bin/python -I -B contributions/haritha/verify/frame_order.py
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from verify import predictions as P  # noqa: E402

CFG = yaml.safe_load((P.REPO_ROOT / "configs" / "experiments.yaml").read_text())
BATCH_TRAIN = int(CFG["train"]["batch_size"])
EPOCHS = int(CFG["train"]["epochs"])
BATCH_EVAL = 512                       # predict(..., batch=512) in cell 20
EVAL_SEED_OFFSET = 10_000              # Generator().manual_seed(10_000 + seed) in cell 20


# ---------------------------------------------------------------- pure helpers (unit-tested)
def theoretical_latest_last(t: int) -> float:
    """P(perm[T-1] == T-1) for a uniform random permutation of T frames."""
    return 1.0 / t


def theoretical_identity(t: int) -> float:
    """P(the permutation keeps the original chronological order) = 1 / T!."""
    return 1.0 / math.factorial(t)


def permutations_from_uniforms(u: torch.Tensor) -> torch.Tensor:
    """The team's rule: argsort of uniform draws along the frame axis."""
    return torch.argsort(u, dim=1)


def latest_last_share(perms: torch.Tensor) -> float:
    t = perms.shape[1]
    return float((perms[:, -1] == t - 1).double().mean())


def identity_share(perms: torch.Tensor) -> float:
    t = perms.shape[1]
    return float((perms == torch.arange(t)).all(dim=1).double().mean())


# ---------------------------------------------------------------- stream replays
def eval_perms(n_rows: int, t: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(EVAL_SEED_OFFSET + seed)
    out = [permutations_from_uniforms(torch.rand(min(BATCH_EVAL, n_rows - b), t, generator=g))
           for b in range(0, n_rows, BATCH_EVAL)]
    return torch.cat(out)


def train_stream(n_train: int, t: int, seed: int, shuffled: bool):
    """(list of per-epoch batch orders, concatenated frame permutations or None)."""
    g = torch.Generator().manual_seed(seed)
    orders, perms = [], []
    for _ in range(EPOCHS):
        order = torch.randperm(n_train, generator=g)
        orders.append(order)
        if shuffled:
            for b in range(0, n_train, BATCH_TRAIN):
                rows = order[b:b + BATCH_TRAIN]
                perms.append(permutations_from_uniforms(torch.rand(len(rows), t, generator=g)))
    return orders, (torch.cat(perms) if perms else None)


def main() -> int:
    if torch.__version__.split("+")[0] != "2.15.0":
        print(f"warning: torch {torch.__version__} differs from the recorded 2.15.0; replay may not match")
    rec = json.loads((P.RESULTS / "runs" / f"{P.run_id('lstm', 2.0, 1.0, 0, 'shuffled')}.json").read_text())
    n_train = int(rec["n_train"])
    n_split = {"val": len(P.labels("val")), "test": len(P.labels("test"))}
    perm_rows, order_rows = [], []
    for w in P.WINDOWS:
        t = int(round(w * P.FRAMES_PER_S))
        for s in P.SEEDS:
            orders_o, _ = train_stream(n_train, t, s, shuffled=False)
            orders_s, train_perms = train_stream(n_train, t, s, shuffled=True)
            streams = {"train (all 30 epochs)": train_perms, "val": eval_perms(n_split["val"], t, s),
                       "test": eval_perms(n_split["test"], t, s)}
            for name, perms in streams.items():
                perm_rows.append({"window_s": w, "frames_T": t, "seed": s, "stream": name, "n_permutations": len(perms),
                                  "theoretical_latest_frame_last": theoretical_latest_last(t),
                                  "reconstructed_latest_frame_last": latest_last_share(perms),
                                  "theoretical_identity_order": theoretical_identity(t),
                                  "reconstructed_identity_order": identity_share(perms),
                                  "reconstructed_mean_position_of_latest_frame":
                                      float((perms == t - 1).nonzero()[:, 1].double().mean())})
            same = [bool(torch.equal(a, b)) for a, b in zip(orders_o, orders_s)]
            order_rows.append({"window_s": w, "frames_T": t, "seed": s,
                               "epoch1_batch_order_identical": same[0],
                               "epochs_2_to_30_identical": sum(same[1:]),
                               "first_divergent_epoch": next((i + 1 for i, v in enumerate(same) if not v), "")})
    P.write_csv(P.OUT / "frame_order_permutation_check.csv", perm_rows)
    P.write_csv(P.OUT / "frame_order_batch_order_check.csv", order_rows)
    for t in sorted({r["frames_T"] for r in perm_rows}):
        sub = [r for r in perm_rows if r["frames_T"] == t]
        print(f"T={t:2d}: theoretical P(latest last) {theoretical_latest_last(t):.4f}; reconstructed "
              + ", ".join(f"{st} {np.mean([r['reconstructed_latest_frame_last'] for r in sub if r['stream'] == st]):.4f}"
                          for st in ("train (all 30 epochs)", "val", "test")))
    print("batch order: epoch 1 identical in", sum(r["epoch1_batch_order_identical"] for r in order_rows), "of",
          len(order_rows), "ordered/shuffled pairs; epochs 2-30 identical:", sum(r["epochs_2_to_30_identical"] for r in order_rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
