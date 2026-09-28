"""A5 stage 1: 100-draw per-draw score collection, parallel over rules.

Writes ONE ROW PER DRAW (not per rule-mean) because the hierarchical model in
a5_model.py needs the individual draws. Sample count is held at 512: the score
is not sample-count invariant (it falls with N -- ridge finite-sample bias), so
N must match across everything being compared.

Parallelism is over (rule, configuration) work units, one process each with a
single torch thread, which is far more efficient than one process using all
threads on a small QR.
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
NUM_SAMPLES = 512
TAU = 32
BURNINS = [0, 32, 128, 1000]
CONFIGS = [
    {"label": "32x32_c64", "size": 32, "channels": 64},
    {"label": "16x16_c64", "size": 16, "channels": 64},
]
DEPTH = 3
RIDGE_LAMBDA = 0.03
RESULTS = os.path.join(_HERE, "..", "results2d")


def _work(task: dict) -> list[dict]:
    import torch

    torch.set_num_threads(1)
    from lifelike import RULES, lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    name = task["rule_name"]
    rule, _expected = RULES[name]
    rows = []
    for run in range(task["runs"]):
        res_seed = SEED + 1000 * run
        data_seed = SEED + task["rule_idx"] + 100_000 * run
        reservoir = make_reservoir_2d(
            seed=res_seed, depth=DEPTH, channels=task["channels"],
            kernel_size=3, ridge_lambda=RIDGE_LAMBDA, device="cpu",
        )
        x, y = lifelike_stacked_pair(
            rule=rule, num_samples=task["samples"], size=task["size"],
            burnin=task["burnin"], tau_max=task["tau"], seed=data_seed,
            device="cpu", p_init=task["p_init"],
        )
        out = reservoir.epiplexity(x, y)
        rows.append({
            "rule_name": name, "rule": rule, "setting": task["label"],
            "size": task["size"], "channels": task["channels"],
            "tau": task["tau"], "p_init": task["p_init"], "burnin": task["burnin"],
            "num_samples": task["samples"], "draw": run,
            "reservoir_seed": res_seed, "data_seed": data_seed,
            "epiplexity": f"{out.epiplexity.item():.6f}",
            "residual": f"{out.residual.pow(2).mean().item():.6f}",
        })
    print(f"done {name:<26} {task['label']} burnin={task['burnin']}", flush=True)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=100)
    ap.add_argument("--tau", type=int, default=TAU)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", type=str, default="a5_draws.csv")
    args = ap.parse_args()

    from lifelike import RULES

    tasks = []
    for config in CONFIGS:
        for burnin in BURNINS:
            for rule_idx, name in enumerate(RULES):
                tasks.append({
                    "rule_name": name, "rule_idx": rule_idx, "burnin": burnin,
                    "runs": args.runs, "samples": args.samples, "tau": args.tau,
                    "p_init": args.p, **config,
                })
    # Longest jobs first so the pool drains evenly.
    tasks.sort(key=lambda t: -(t["burnin"] * t["size"] ** 2))

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    fields = ["rule_name", "rule", "setting", "size", "channels", "tau", "p_init",
              "burnin", "num_samples", "draw", "reservoir_seed", "data_seed",
              "epiplexity", "residual"]
    written = 0
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(_work, tasks):
                writer.writerows(rows)
                f.flush()
                written += len(rows)
    print(f"wrote {written} draw rows to {path}")


if __name__ == "__main__":
    main()
