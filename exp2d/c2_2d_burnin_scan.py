"""C2: burn-in sweep across the 611-rule 2D scan, for the joint distribution
of peak score and collapse.

The peak-versus-collapse claim is about the SHAPE of the joint distribution,
and it currently rests on 12 hand-picked 2D rules against 88 complete ECA
rules. This scores all 611 sampled Life-like rules at burn-in {0, 32, 128,
1000} at 3 draws so the 2D cloud has the same standing as the 1D one.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

SEED = 0
SIZE = 32
CHANNELS = 64
DEPTH = 3
TAU = 32
NUM_SAMPLES = 512
RIDGE_LAMBDA = 0.03
BURNINS = [0, 32, 128, 1000]
RESULTS = os.path.join(_HERE, "..", "results2d")


def _work(task):
    import torch

    torch.set_num_threads(1)
    from lifelike import lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    rule = task["rule"]
    out = []
    for burnin in BURNINS:
        scores = []
        for run in range(task["runs"]):
            reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=DEPTH,
                                          channels=CHANNELS, kernel_size=3,
                                          ridge_lambda=RIDGE_LAMBDA, device="cpu")
            x, y = lifelike_stacked_pair(rule=rule, num_samples=task["samples"],
                                         size=SIZE, burnin=burnin, tau_max=TAU,
                                         seed=SEED + task["idx"] + 100_000 * run,
                                         device="cpu")
            scores.append(reservoir.epiplexity(x, y).epiplexity.item())
        arr = np.asarray(scores)
        out.append({"rule": rule, "burnin": burnin, "size": SIZE,
                    "channels": CHANNELS, "tau": TAU,
                    "num_samples": task["samples"], "n_runs": task["runs"],
                    "epiplexity_mean": f"{arr.mean():.6f}",
                    "epiplexity_std": f"{arr.std():.6f}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--subsample", type=int, default=0)
    ap.add_argument("--out", type=str, default="c2_2d_burnin_scan.csv")
    args = ap.parse_args()

    scan = list(csv.DictReader(open(os.path.join(RESULTS, "b2_rule_scan.csv"))))
    rules = [r["rule"] for r in scan]
    if args.subsample and args.subsample < len(rules):
        # Seeded subsample; the named reference rules are always retained so the
        # 2D cloud contains the points the claim is about.
        from lifelike import RULES as NAMED
        keep = {v[0] for v in NAMED.values()}
        rng = np.random.default_rng(SEED)
        pool = [r for r in rules if r not in keep]
        picked = list(rng.choice(pool, size=args.subsample - len(keep & set(rules)),
                                 replace=False))
        rules = [r for r in rules if r in keep] + picked
    tasks = [{"rule": r, "idx": i, "runs": args.runs, "samples": args.samples}
             for i, r in enumerate(rules)]
    print(f"{len(tasks)} rules x {len(BURNINS)} burn-ins", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    done = 0
    with open(path, "w", newline="") as f:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(_work, tasks):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{len(tasks)}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
