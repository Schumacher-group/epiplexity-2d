"""Bimodality control for the headline claim.

Diamoeba tops the 2D ranking, but its ensemble is heterogeneous at burn-in 128:
some boards die, some fill. A mixture of two outcomes gives the readout
across-sample variance to explain, which could inflate the score for a reason
that has nothing to do with the dynamics. This checks whether the top score
survives restricting to a homogeneous, genuinely-alive sub-ensemble.

Every subset is scored at the SAME sample count, because the score is not
sample-count invariant (it falls as N rises). Comparing a 140-sample subset
against a 512-sample ensemble would confound the control with that bias.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from lifelike import lifelike_stacked_pair
from reservoir2d import make_reservoir_2d

SEED = 0
SIZE = 32
CHANNELS = 64
TAU = 32
BURNIN = 128
RESULTS = os.path.join(_HERE, "..", "results2d")
RULES = [("B35678/S5678", "Diamoeba (B35678/S5678)"),
         ("B3/S23", "Life (B3/S23)"),
         ("B3678/S34678", "DayNight (B3678/S34678)"),
         ("B234/S", "Serviettes (B234/S)")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--match-n", type=int, default=128)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--pool", type=int, default=512)
    ap.add_argument("--out", type=str, default="a7_bimodality_control.csv")
    args = ap.parse_args()

    torch.set_num_threads(1)
    generator = torch.Generator().manual_seed(SEED)
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    fields = ["rule_name", "rule", "subset", "match_n", "n_runs",
              "mean_subset_size", "epiplexity_mean", "epiplexity_std", "seed_scheme"]

    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rule, name in RULES:
            acc: dict[str, list[float]] = {}
            sizes: dict[str, list[int]] = {}
            for run in range(args.runs):
                data_seed = SEED + 100_000 * run
                x, y = lifelike_stacked_pair(rule, args.pool, SIZE, BURNIN, TAU,
                                             data_seed, "cpu")
                density = x.mean(dim=(1, 2, 3))
                alive = (density > 0.05) & (density < 0.95)
                subsets = [
                    ("full ensemble", torch.ones_like(alive, dtype=torch.bool)),
                    ("alive only", alive),
                    ("dead or saturated only", ~alive),
                ]
                for label, mask in subsets:
                    idx = torch.nonzero(mask).squeeze(1)
                    sizes.setdefault(label, []).append(int(idx.numel()))
                    if idx.numel() < args.match_n:
                        continue
                    pick = idx[torch.randperm(idx.numel(), generator=generator)
                               [:args.match_n]]
                    reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=3,
                                                  channels=CHANNELS,
                                                  ridge_lambda=0.03, device="cpu")
                    acc.setdefault(label, []).append(
                        reservoir.epiplexity(x[pick], y[pick]).epiplexity.item())
            for label, values in acc.items():
                arr = np.asarray(values)
                writer.writerow({
                    "rule_name": name, "rule": rule, "subset": label,
                    "match_n": args.match_n, "n_runs": len(values),
                    "mean_subset_size": f"{np.mean(sizes[label]):.1f}",
                    "epiplexity_mean": f"{arr.mean():.6f}",
                    "epiplexity_std": f"{arr.std():.6f}",
                    "seed_scheme": (f"reservoir=SEED+1000*run, "
                                    f"data=SEED+100000*run, SEED={SEED}"),
                })
                print(f"{name:<26}{label:<24} n={np.mean(sizes[label]):6.1f} "
                      f"S={arr.mean():7.2f} ± {arr.std():.2f}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
