"""B2: the 2D analogue of B1, plus matched-activity pairs.

Samples random Life-like B/S rules, measures activity and density at the
scoring burn-in, and scores each one. Two questions:

1. How much of the 2D score variance do activity and density explain? Run the
   same regression specification as B1 so the 1D and 2D numbers are comparable.
   If activity+density explains most of the 2D variance while explaining little
   of the 1D variance, the proposed mechanism is specific to what 2D rule space
   contains (a coarsening class), not to dimensionality as such.

2. Matched pairs: rules with the same activity AND density but different
   structural class. If the score cannot separate those, the mechanism is
   demonstrated rather than inferred.

Parallel over rules; one torch thread per worker.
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
BURNIN = 128
NUM_SAMPLES = 512
RIDGE_LAMBDA = 0.03
METRIC_BATCH = 64
RESULTS = os.path.join(_HERE, "..", "results2d")


def random_rules(count: int, seed: int = SEED) -> list[str]:
    """Distinct random outer-totalistic rules, excluding B0 (which inverts the
    background every step and makes 'density' meaningless on a torus)."""
    rng = np.random.default_rng(seed)
    seen: set[str] = set()
    rules = []
    while len(rules) < count:
        born = sorted(int(n) for n in range(1, 9) if rng.random() < 0.35)
        survive = sorted(int(n) for n in range(0, 9) if rng.random() < 0.4)
        if not born:
            continue
        rule = "B" + "".join(map(str, born)) + "/S" + "".join(map(str, survive))
        if rule in seen:
            continue
        seen.add(rule)
        rules.append(rule)
    return rules


def _work(task: dict) -> dict:
    import torch

    torch.set_num_threads(1)
    from lifelike import evolve_lifelike, lifelike_stacked_pair, parse_bs, step_lifelike
    from reservoir2d import make_reservoir_2d

    rule = task["rule"]
    rng = np.random.default_rng(SEED + 17)
    state = (rng.random((METRIC_BATCH, SIZE, SIZE)) < 0.5).astype(np.uint8)
    state = evolve_lifelike(state, BURNIN, rule)
    born, survive = parse_bs(rule)
    densities, changes = [float(state.mean())], []
    for _ in range(TAU):
        nxt = step_lifelike(state, born, survive)
        changes.append(float((nxt != state).mean()))
        densities.append(float(nxt.mean()))
        state = nxt
    activity = float(np.mean(changes))
    density = float(np.mean(densities))
    # Activity over the tail of the window: distinguishes a rule still settling
    # from one on its attractor.
    activity_tail = float(np.mean(changes[-8:]))

    scores = []
    for run in range(task["runs"]):
        reservoir = make_reservoir_2d(
            seed=SEED + 1000 * run, depth=DEPTH, channels=CHANNELS,
            kernel_size=3, ridge_lambda=RIDGE_LAMBDA, device="cpu")
        x, y = lifelike_stacked_pair(
            rule=rule, num_samples=task["samples"], size=SIZE, burnin=BURNIN,
            tau_max=TAU, seed=SEED + task["idx"] + 100_000 * run, device="cpu")
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())
    arr = np.asarray(scores)
    return {"rule": rule, "activity": f"{activity:.5f}",
            "activity_tail": f"{activity_tail:.5f}", "density": f"{density:.5f}",
            "epiplexity_mean": f"{arr.mean():.6f}",
            "epiplexity_std": f"{arr.std():.6f}", "n_runs": task["runs"],
            "num_samples": task["samples"], "size": SIZE, "channels": CHANNELS,
            "tau": TAU, "burnin": BURNIN,
            "seed_scheme": f"reservoir=SEED+1000*run, data=SEED+{task['idx']}"
                           f"+100000*run, SEED={SEED}"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--count", type=int, default=600)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--workers", type=int, default=7)
    ap.add_argument("--out", type=str, default="b2_rule_scan.csv")
    args = ap.parse_args()

    from lifelike import RULES as NAMED

    rules = random_rules(args.count)
    # Always include the named reference rules so they sit in the same cloud.
    for _name, (rule, _grp) in NAMED.items():
        if rule not in rules:
            rules.append(rule)
    tasks = [{"rule": r, "idx": i, "runs": args.runs, "samples": args.samples}
             for i, r in enumerate(rules)]
    print(f"scanning {len(tasks)} rules with {args.workers} workers", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    done = 0
    with open(path, "w", newline="") as f:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for row in pool.map(_work, tasks):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(row.keys()))
                    writer.writeheader()
                writer.writerow(row)
                f.flush()
                done += 1
                if done % 50 == 0:
                    print(f"  {done}/{len(tasks)}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
