"""C5: 1D residuals at burn-in 32 and 128, for the repaired objective.

The repaired objective (C4) is S*(1-residual) minimised over post-transient
burn-ins. Step-0 supplies the 1D residual at burn-in 1000; this supplies 32 and
128 for the rules that could plausibly contend, so the repair can be checked
against the 1D result it must not break.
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
DEPTH, CHANNELS, KERNEL = 3, 256, 3
RIDGE_LAMBDA, EPS = 0.03, 1e-8
RESULTS = os.path.join(_HERE, "..", "results2d")


def _work(task):
    import torch

    torch.set_num_threads(1)
    from rc_epiplexity import RCEpiplexity1D
    from systems.eca import eca_stacked_pair

    rule, burnin = task["rule"], task["burnin"]
    scores, resids = [], []
    for run in range(task["runs"]):
        torch.manual_seed(SEED + 1000 * run)
        res = RCEpiplexity1D(depth=DEPTH, channels=CHANNELS, kernel_size=KERNEL,
                             ridge_lambda=RIDGE_LAMBDA, eps=EPS, device="cpu")
        for p in res.parameters():
            p.requires_grad_(False)
        x, y = eca_stacked_pair(rule=rule, num_samples=NUM_SAMPLES, width=WIDTH,
                                burnin=burnin, tau_max=TAU,
                                seed=SEED + rule + 100_000 * run, device="cpu")
        out = res.epiplexity(x, y)
        scores.append(out.epiplexity.item())
        resids.append(out.residual.pow(2).mean().item())
    s, r = np.asarray(scores), np.asarray(resids)
    print(f"rule {rule:>3} b{burnin:>4}: S={s.mean():7.3f} res={r.mean():.4f} "
          f"weighted={(s*(1-r)).mean():7.3f}", flush=True)
    return {"rule": rule, "burnin": burnin, "width": WIDTH, "tau": TAU,
            "n_runs": task["runs"], "num_samples": NUM_SAMPLES,
            "epiplexity_mean": f"{s.mean():.6f}",
            "residual_mean": f"{r.mean():.6f}",
            "weighted_mean": f"{(s*(1-r)).mean():.6f}"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", type=int, nargs="*",
                    default=[110, 25, 73, 54, 22, 9, 41, 105, 150, 106, 126,
                             30, 45, 122, 62, 60, 90, 146, 18, 94])
    ap.add_argument("--burnins", type=int, nargs="*", default=[32, 128])
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", type=str, default="c5_eca_residual.csv")
    args = ap.parse_args()

    tasks = [{"rule": r, "burnin": b, "runs": args.runs}
             for b in args.burnins for r in args.rules]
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
