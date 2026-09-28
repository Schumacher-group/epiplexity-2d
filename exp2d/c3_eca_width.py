"""C3: is the 1D "collapsers are rules that die" taxonomy a ring-size artifact?

Rule 60 hitting exactly 0.00 is suspicious: additive (XOR-like) ECA rules are
nilpotent on rings whose length is a power of two, and the paper's width is 64.
Rules 60, 90 and 150 are all additive, and 150 sits in the top ten. If the
collapse class disappears at width 63, then "in 1D collapsers are rules that
die" is partly a statement about the ring size rather than about ECA dynamics.

Also supplies burn-in 0 at width 64, so the burn-in-robust minimum statistic is
defined over the same burn-in set in 1D as in 2D (the 2D minimum includes
burn-in 0, which is exactly where Life's minimum falls).

Everything else is the paper's setting: tau = 32, N = 512, depth 3, 256
channels, kernel 3, ridge 0.03, 10 draws, same seed scheme.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from b6_eca_burnin import RULES  # the 88 locally-unique rules

SEED = 0
TAU = 32
NUM_SAMPLES = 512
DEPTH = 3
CHANNELS = 256
KERNEL = 3
RIDGE_LAMBDA = 0.03
EPS = 1e-8
RESULTS = os.path.join(_HERE, "..", "results2d")

# Additive ECA rules, nilpotent on power-of-two rings.
ADDITIVE = {0, 60, 90, 102, 150, 170, 204, 240}


def _work(task):
    import torch

    torch.set_num_threads(1)
    from rc_epiplexity import RCEpiplexity1D
    from systems.eca import eca_stacked_pair, evolve_eca_np

    rule, burnin, width = task["rule"], task["burnin"], task["width"]
    scores = []
    for run in range(task["runs"]):
        torch.manual_seed(SEED + 1000 * run)
        reservoir = RCEpiplexity1D(depth=DEPTH, channels=CHANNELS,
                                   kernel_size=KERNEL, ridge_lambda=RIDGE_LAMBDA,
                                   eps=EPS, device="cpu")
        for p in reservoir.parameters():
            p.requires_grad_(False)
        x, y = eca_stacked_pair(rule=rule, num_samples=task["samples"],
                                width=width, burnin=burnin, tau_max=TAU,
                                seed=SEED + rule + 100_000 * run, device="cpu")
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())

    rng = np.random.default_rng(SEED + 17)
    state = rng.integers(0, 2, size=(256, width), dtype=np.uint8)
    if burnin > 0:
        state = evolve_eca_np(state, burnin, rule)
    densities, changes = [float(state.mean())], []
    for _ in range(TAU):
        nxt = evolve_eca_np(state, 1, rule)
        changes.append(float((nxt != state).mean()))
        densities.append(float(nxt.mean()))
        state = nxt
    arr = np.asarray(scores)
    print(f"w{width} rule {rule:>3} b{burnin:>4}: S={arr.mean():7.3f}", flush=True)
    return {"rule": rule, "burnin": burnin, "width": width, "tau": TAU,
            "additive": int(rule in ADDITIVE),
            "num_samples": task["samples"], "n_runs": task["runs"],
            "activity": f"{np.mean(changes):.5f}",
            "density": f"{np.mean(densities):.5f}",
            "epiplexity_mean": f"{arr.mean():.6f}",
            "epiplexity_std": f"{arr.std():.6f}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--width", type=int, default=63)
    ap.add_argument("--burnins", type=int, nargs="*", default=[0, 32, 128, 1000])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    out = args.out or f"c3_eca_w{args.width}.csv"
    tasks = [{"rule": r, "burnin": b, "width": args.width, "runs": args.runs,
              "samples": args.samples}
             for b in args.burnins for r in RULES]
    tasks.sort(key=lambda t: -t["burnin"])
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, out)
    with open(path, "w", newline="") as f:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(_work, tasks):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
