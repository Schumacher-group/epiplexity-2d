"""C1: does dS/dtau at large tau separate structured dynamics from chaos?

The missing second term. Serviettes is unpredictable beyond a short Lyapunov
horizon, so its score should saturate once tau exceeds it; Life's gliders stay
predictable arbitrarily far out, so its score should keep climbing. The
tau in {8,16,32} data is suggestive but not decisive (everything is still
rising, and Diamoeba rises fastest).

Two constraints handled here:
  * The rank ceiling is min(channels, tau), so at 64 channels the score stops
    seeing extra horizon past tau = 64. This sweep uses **256 channels** so the
    saturation measured is the dynamics', not the readout's.
  * The score is not sample-count invariant, so N is fixed at 512 throughout.

Efficiency: the reservoir features do NOT depend on tau -- only the target
columns do -- so the augmented QR is computed ONCE per (rule, draw) and every
tau is solved against it. Verified against the standard path.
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
CHANNELS = 256          # raised so the rank ceiling min(channels, tau) never binds
DEPTH = 3
BURNIN = 128
NUM_SAMPLES = 512
RIDGE_LAMBDA = 0.03
TAUS = [8, 16, 32, 64, 128]
RESULTS = os.path.join(_HERE, "..", "results2d")


def scores_all_taus(reservoir, x, y_full, taus):
    """Score every tau from a single shared QR factorization."""
    import torch
    from rc_epiplexity.core import svd_log_volume

    reservoir.eval()
    h = reservoir.phi(x)
    feature_dim = h.shape[1]
    features = h.movedim(1, 3).reshape(-1, feature_dim)
    target = y_full.movedim(1, 3).reshape(-1, y_full.shape[1])

    target = (target - target.mean(dim=0, keepdim=True)) / reservoir.sigma_y
    features = (features - features.mean(dim=0, keepdim=True)) / (
        features.std(dim=0, correction=0, keepdim=True) * (feature_dim ** 0.5)
        + reservoir.eps)

    identity = torch.eye(feature_dim, dtype=features.dtype, device=features.device)
    augmented = torch.cat([features, (reservoir.ridge_lambda ** 0.5) * identity], dim=0)
    q, r = torch.linalg.qr(augmented, mode="reduced")
    pad = torch.zeros(feature_dim, target.shape[1], dtype=target.dtype,
                      device=target.device)
    rhs_full = q.mT @ torch.cat([target, pad], dim=0)

    out = {}
    for tau in taus:
        w = torch.linalg.solve_triangular(r, rhs_full[:, :tau], upper=True)
        out[tau] = float(svd_log_volume(w, reservoir.lambda_code))
    return out


def _work(task):
    import torch

    torch.set_num_threads(task["threads"])
    from lifelike import RULES, lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    name = task["rule_name"]
    rule, _ = RULES[name]
    per_tau = {tau: [] for tau in TAUS}
    for run in range(task["runs"]):
        reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=DEPTH,
                                      channels=CHANNELS, kernel_size=3,
                                      ridge_lambda=RIDGE_LAMBDA, device="cpu")
        x, y = lifelike_stacked_pair(rule=rule, num_samples=task["samples"],
                                     size=SIZE, burnin=BURNIN, tau_max=max(TAUS),
                                     seed=SEED + task["idx"] + 100_000 * run,
                                     device="cpu")
        got = scores_all_taus(reservoir, x, y, TAUS)
        for tau in TAUS:
            per_tau[tau].append(got[tau])
    rows = []
    for tau in TAUS:
        arr = np.asarray(per_tau[tau])
        rows.append({"rule_name": name, "rule": rule, "tau": tau,
                     "channels": CHANNELS, "size": SIZE, "burnin": BURNIN,
                     "num_samples": task["samples"], "n_runs": task["runs"],
                     "epiplexity_mean": f"{arr.mean():.6f}",
                     "epiplexity_std": f"{arr.std():.6f}",
                     "seed_scheme": f"reservoir=SEED+1000*run, "
                                    f"data=SEED+{task['idx']}+100000*run"})
    print(f"done {name:<26} " +
          "  ".join(f"t{t}={np.mean(per_tau[t]):.1f}" for t in TAUS), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", type=str, default="c1_tau_extension.csv")
    args = ap.parse_args()

    from lifelike import RULES

    tasks = [{"rule_name": n, "idx": i, "runs": args.runs,
              "samples": args.samples, "threads": args.threads}
             for i, n in enumerate(RULES)]
    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    with open(path, "w", newline="") as f:
        writer = None
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(_work, tasks):
                if writer is None:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                    writer.writeheader()
                writer.writerows(rows)
                f.flush()
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
