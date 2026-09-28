"""B6: burn-in sweep over all 88 ECA rules at the paper's settings.

The round-three hypothesis: "ECA space has no coarsening class" may be an
assumption standing in for a protocol artifact. Diamoeba scores 23.99 at
burn-in 128 and 9.19 at burn-in 1000 because by 1000 it has finished
coarsening. A width-64 ring at burn-in 1000 has certainly finished; a 32x32
board at 128 has not. So the paper's 1D protocol may simply run past the
transient that causes the 2D problem.

Test: score all 88 locally-unique ECA rules at burn-in {0, 32, 128, 1000},
everything else at the paper's published settings (width 64, tau = 32, N = 512,
depth 3, 256 channels, kernel 3, ridge 0.03, 10 draws). Look for the
peak-then-collapse signature, ask whether anything overtakes rule 110 at its
own optimum, and record rule 110's own burn-in profile.

Parallel over (rule, burn-in); one torch thread per worker.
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

SEED = 0
WIDTH = 64
TAU = 32
NUM_SAMPLES = 512
DEPTH = 3
CHANNELS = 256
KERNEL = 3
RIDGE_LAMBDA = 0.03
EPS = 1e-8
BURNINS = [32, 128]  # burn-in 1000 is the Step-0 run (verified identical to 5e-7); reused in analysis
RESULTS = os.path.join(_HERE, "..", "results2d")

RULES = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    18, 19, 22, 23, 24, 25, 26, 27, 28, 29, 30, 32, 33, 34, 35, 36,
    37, 38, 40, 41, 42, 43, 44, 45, 46, 50, 51, 54, 56, 57, 58, 60,
    62, 72, 73, 74, 76, 77, 78, 90, 94, 104, 105, 106, 108, 110, 122, 126,
    128, 130, 132, 134, 136, 138, 140, 142, 146, 150, 152, 154, 156, 160, 162, 164,
    168, 170, 172, 178, 184, 200, 204, 232,
]


def _work(task: dict) -> dict:
    import torch

    torch.set_num_threads(1)
    from rc_epiplexity import RCEpiplexity1D
    from systems.eca import eca_stacked_pair, evolve_eca_np

    rule, burnin = task["rule"], task["burnin"]
    scores = []
    for run in range(task["runs"]):
        torch.manual_seed(SEED + 1000 * run)
        reservoir = RCEpiplexity1D(depth=DEPTH, channels=CHANNELS,
                                   kernel_size=KERNEL, ridge_lambda=RIDGE_LAMBDA,
                                   eps=EPS, device="cpu")
        for param in reservoir.parameters():
            param.requires_grad_(False)
        x, y = eca_stacked_pair(rule=rule, num_samples=task["samples"],
                                width=WIDTH, burnin=burnin, tau_max=TAU,
                                seed=SEED + rule + 100_000 * run, device="cpu")
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())

    # Behavioural statistics at this burn-in, for the coarsening signature.
    rng = np.random.default_rng(SEED + 17)
    state = rng.integers(0, 2, size=(256, WIDTH), dtype=np.uint8)
    if burnin > 0:
        state = evolve_eca_np(state, burnin, rule)
    densities, changes = [float(state.mean())], []
    for _ in range(TAU):
        nxt = evolve_eca_np(state, 1, rule)
        changes.append(float((nxt != state).mean()))
        densities.append(float(nxt.mean()))
        state = nxt
    arr = np.asarray(scores)
    print(f"rule {rule:>3} burnin {burnin:>4}: S={arr.mean():7.3f}", flush=True)
    return {"rule": rule, "burnin": burnin, "width": WIDTH, "tau": TAU,
            "num_samples": task["samples"], "n_runs": task["runs"],
            "activity": f"{np.mean(changes):.5f}",
            "density": f"{np.mean(densities):.5f}",
            "epiplexity_mean": f"{arr.mean():.6f}",
            "epiplexity_std": f"{arr.std():.6f}",
            "seed_scheme": f"reservoir=SEED+1000*run, data=SEED+{rule}+100000*run"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", type=str, default="b6_eca_burnin.csv")
    args = ap.parse_args()

    tasks = [{"rule": r, "burnin": b, "runs": args.runs, "samples": args.samples}
             for b in BURNINS for r in RULES]
    tasks.sort(key=lambda t: -t["burnin"])
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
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
