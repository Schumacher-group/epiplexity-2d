"""C7: the weighted-min statistic across the 200-rule held-out sample.

The proposed fix (C4) was selected from eight cells against a known target on
the same twelve rules used to diagnose the problem -- a forking-paths problem.
This applies the winning statistic, unchanged and with no further tuning, to
rules that played no part in choosing it, so its top and bottom can be
classified blind.

Records the residual alongside the score, which C2 did not, since the statistic
needs both. Post-transient burn-ins only, per the criterion fixed in advance
(see c9_relaxation.py): burn-in 0 samples the initial distribution rather than
the rule's dynamics.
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
SIZE, CHANNELS, DEPTH, TAU = 32, 64, 3, 32
NUM_SAMPLES, RIDGE_LAMBDA = 512, 0.03
BURNINS = [32, 128, 1000]
RESULTS = os.path.join(_HERE, "..", "results2d")


def _work(task):
    import torch

    torch.set_num_threads(1)
    from lifelike import lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    rule = task["rule"]
    out = []
    for burnin in BURNINS:
        s, res = [], []
        for run in range(task["runs"]):
            reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=DEPTH,
                                          channels=CHANNELS, kernel_size=3,
                                          ridge_lambda=RIDGE_LAMBDA, device="cpu")
            x, y = lifelike_stacked_pair(rule=rule, num_samples=task["samples"],
                                         size=SIZE, burnin=burnin, tau_max=TAU,
                                         seed=SEED + task["idx"] + 100_000 * run,
                                         device="cpu")
            o = reservoir.epiplexity(x, y)
            s.append(o.epiplexity.item())
            res.append(o.residual.pow(2).mean().item())
        s, res = np.asarray(s), np.asarray(res)
        out.append({"rule": rule, "burnin": burnin, "n_runs": task["runs"],
                    "epiplexity_mean": f"{s.mean():.6f}",
                    "residual_mean": f"{res.mean():.6f}",
                    "weighted_mean": f"{(s * (1 - res)).mean():.6f}"})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", type=str, default="c7_weighted_scan.csv")
    args = ap.parse_args()

    # The same 200 rules C2 used, so the held-out set is fixed independently.
    seen = list(dict.fromkeys(
        r["rule"] for r in csv.DictReader(
            open(os.path.join(RESULTS, "c2_2d_burnin_scan.csv")))))
    scan = [r["rule"] for r in csv.DictReader(
        open(os.path.join(RESULTS, "b2_rule_scan.csv")))]
    idx = {r: i for i, r in enumerate(scan)}
    tasks = [{"rule": r, "idx": idx[r], "runs": args.runs, "samples": args.samples}
             for r in seen]
    print(f"{len(tasks)} rules x {len(BURNINS)} burn-ins", flush=True)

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
                if done % 40 == 0:
                    print(f"  {done}/{len(tasks)}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
