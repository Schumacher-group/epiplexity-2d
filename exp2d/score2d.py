"""Score Life-like 2D rules with the reservoir epiplexity estimator.

Mirrors the repo's ``src/eca.py`` protocol: per (rule, draw), a fresh frozen
reservoir (seed SEED + 1000*run) and a fresh input ensemble (seed SEED +
rule_idx + 100_000*run), stacked-horizon target, ridge lambda 0.03, 10 draws.
Swept axes: burn-in in {0, 32, 128, 1000} and two dimension settings
(32x32 torus / 16 channels and 16x16 torus / 64 channels, both tau = 8).

Optional flags:
  --depth 2        observer-depth follow-up (receptive-field check)
  --samples N      override NUM_SAMPLES (rank-ceiling diagnosis)
  --out FILE       CSV name (default scores_2d.csv)
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from lifelike import RULES, lifelike_stacked_pair
from reservoir2d import make_reservoir_2d

SEED = 0
N_RUNS = 10
NUM_SAMPLES = 512
TAU = 8
BURNINS = [0, 32, 128, 1000]
SETTINGS = [
    {"label": "32x32_c16", "size": 32, "channels": 16},
    {"label": "16x16_c64", "size": 16, "channels": 64},
]
RIDGE_LAMBDA = 0.03
KERNEL = 3
DEVICE = "cpu"
RESULTS = os.path.join(_HERE, "..", "results2d")


def score_rule(rule: str, rule_idx: int, size: int, channels: int, burnin: int,
               depth: int, num_samples: int, tau: int = TAU, p_init: float = 0.5,
               n_runs: int = N_RUNS) -> tuple[list[float], list[float], list[dict]]:
    epiplexities, residuals, seeds = [], [], []
    for run in range(n_runs):
        reservoir_seed = SEED + 1000 * run
        data_seed = SEED + rule_idx + 100_000 * run
        reservoir = make_reservoir_2d(
            seed=reservoir_seed, depth=depth, channels=channels,
            kernel_size=KERNEL, ridge_lambda=RIDGE_LAMBDA, device=DEVICE,
        )
        x, y = lifelike_stacked_pair(
            rule=rule, num_samples=num_samples, size=size, burnin=burnin,
            tau_max=tau, seed=data_seed, device=DEVICE, p_init=p_init,
        )
        out = reservoir.epiplexity(x, y)
        epiplexities.append(out.epiplexity.item())
        residuals.append(out.residual.pow(2).mean().item())
        seeds.append({"reservoir_seed": reservoir_seed, "data_seed": data_seed})
    return epiplexities, residuals, seeds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--burnins", type=int, nargs="*", default=BURNINS)
    ap.add_argument("--out", type=str, default="scores_2d.csv")
    ap.add_argument("--size", type=int, default=None,
                    help="override: single setting with this lattice size")
    ap.add_argument("--tau", type=int, default=TAU)
    ap.add_argument("--p", type=float, default=0.5, help="initial density")
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--rules", type=str, nargs="*", default=None,
                    help="filter: only rule names containing one of these substrings")
    ap.add_argument("--channels", type=int, default=None,
                    help="override: single setting with this channel count")
    args = ap.parse_args()

    settings = SETTINGS
    if args.size is not None or args.channels is not None:
        assert args.size is not None and args.channels is not None
        settings = [{
            "label": f"{args.size}x{args.size}_c{args.channels}",
            "size": args.size, "channels": args.channels,
        }]

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    fieldnames = [
        "rule_name", "rule", "expected_group", "setting", "size", "channels",
        "tau", "p_init", "depth", "burnin", "num_samples", "n_runs",
        "epiplexity_mean", "epiplexity_std", "residual_mean", "residual_std",
        "seed_scheme",
    ]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for setting in settings:
            for burnin in args.burnins:
                for rule_idx, (name, (rule, expected)) in enumerate(RULES.items()):
                    if args.rules is not None and not any(
                        s.lower() in name.lower() for s in args.rules
                    ):
                        continue
                    t0 = time.time()
                    eps_list, res_list, seeds = score_rule(
                        rule, rule_idx, setting["size"], setting["channels"],
                        burnin, args.depth, args.samples,
                        tau=args.tau, p_init=args.p, n_runs=args.runs,
                    )
                    eps_arr, res_arr = np.asarray(eps_list), np.asarray(res_list)
                    row = {
                        "rule_name": name, "rule": rule, "expected_group": expected,
                        "setting": setting["label"], "size": setting["size"],
                        "channels": setting["channels"], "tau": args.tau,
                        "p_init": args.p,
                        "depth": args.depth, "burnin": burnin,
                        "num_samples": args.samples, "n_runs": args.runs,
                        "epiplexity_mean": f"{eps_arr.mean():.6f}",
                        "epiplexity_std": f"{eps_arr.std():.6f}",
                        "residual_mean": f"{res_arr.mean():.6f}",
                        "residual_std": f"{res_arr.std():.6f}",
                        "seed_scheme": (
                            f"reservoir=SEED+1000*run, data=SEED+{rule_idx}+100000*run, "
                            f"SEED={SEED}, runs 0..{args.runs - 1}"
                        ),
                    }
                    writer.writerow(row)
                    f.flush()
                    print(
                        f"[{setting['label']} burnin={burnin:>4} depth={args.depth}] "
                        f"{name:<28} S={eps_arr.mean():9.3f} ± {eps_arr.std():6.3f} "
                        f"({time.time() - t0:.1f}s)",
                        flush=True,
                    )
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
