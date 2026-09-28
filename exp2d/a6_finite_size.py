"""A6: finite-size law -- score vs board size at fixed observer and tau = 32.

Round one saw Seeds fall from 11.7 to 9.3 between a 16x16 and a 32x32 board and
read that as chaos needing a board much larger than the observer's patch. Two
points is not a curve. Here the board sweeps {16, 24, 32, 48, 64} with the
observer fixed (depth 3, kernel 3 -> 5x5 patch, 64 channels), so the
observer-patch-to-board area fraction runs 9.8% -> 0.6%.

Prediction under the round-one reading: chaotic scores decay monotonically in
the area fraction toward an asymptote, complex scores hold flat.

Parallel over (rule, size); one torch thread per worker.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

SEED = 0
SIZES = [16, 24, 32, 48, 64]
CHANNELS = 64
DEPTH = 3
KERNEL = 3
PATCH = 5  # depth-3, kernel-3 stack -> 5x5 receptive field
TAU = 32
RIDGE_LAMBDA = 0.03
RESULTS = os.path.join(_HERE, "..", "results2d")


def _work(task: dict) -> list[dict]:
    import numpy as np
    import torch

    torch.set_num_threads(1)
    from lifelike import RULES, lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    name = task["rule_name"]
    rule, _ = RULES[name]
    scores = []
    for run in range(task["runs"]):
        res_seed = SEED + 1000 * run
        data_seed = SEED + task["rule_idx"] + 100_000 * run
        reservoir = make_reservoir_2d(
            seed=res_seed, depth=DEPTH, channels=CHANNELS, kernel_size=KERNEL,
            ridge_lambda=RIDGE_LAMBDA, device="cpu")
        x, y = lifelike_stacked_pair(
            rule=rule, num_samples=task["samples"], size=task["size"],
            burnin=task["burnin"], tau_max=TAU, seed=data_seed, device="cpu",
            p_init=0.5)
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())
    arr = np.asarray(scores)
    print(f"done {name:<26} size={task['size']:<3} S={arr.mean():7.3f}", flush=True)
    return [{
        "rule_name": name, "rule": rule, "size": task["size"],
        "area_fraction": f"{PATCH ** 2 / task['size'] ** 2:.5f}",
        "channels": CHANNELS, "tau": TAU, "burnin": task["burnin"],
        "num_samples": task["samples"], "n_runs": task["runs"],
        "epiplexity_mean": f"{arr.mean():.6f}", "epiplexity_std": f"{arr.std():.6f}",
        "seed_scheme": (f"reservoir=SEED+1000*run, data=SEED+{task['rule_idx']}"
                        f"+100000*run, SEED={SEED}"),
    }]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--burnin", type=int, default=128)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="a6_finite_size.csv")
    args = ap.parse_args()

    from lifelike import RULES

    tasks = [
        {"rule_name": name, "rule_idx": idx, "size": size, "burnin": args.burnin,
         "runs": args.runs, "samples": args.samples}
        for size in SIZES
        for idx, name in enumerate(RULES)
    ]
    tasks.sort(key=lambda t: -t["size"])

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    fields = ["rule_name", "rule", "size", "area_fraction", "channels", "tau",
              "burnin", "num_samples", "n_runs", "epiplexity_mean",
              "epiplexity_std", "seed_scheme"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(_work, tasks):
                writer.writerows(rows)
                f.flush()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
