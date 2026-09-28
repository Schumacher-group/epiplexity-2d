"""A2: per-rule criticality, and gain renormalisation.

Round one measured chi on Gaussian input, but observed 0.72 (16ch) / 1.10
(64ch) on real burned-in Life states -- i.e. chi depends on the input
distribution. If chi varies across rules, different rules are being scored by
observers at different effective criticality, and part of the ranking would be
that rather than the dynamics.

Stage 1: measure chi on each rule's own burned-in state ensemble, at every
burn-in, using the authors' finite-difference estimator; correlate chi with the
scores from the tau = 32 sweep.

Stage 2 (run regardless, so the ranking can be reported both ways): for each
(rule, burn-in), bisect the PreActNorm gain to hold chi = 1 on that rule's own
input distribution, then re-score with the renormalised reservoir.
"""

from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from reservoir_criticality import bulk_chi  # noqa: E402
from lifelike import RULES, lifelike_stacked_pair  # noqa: E402
from reservoir2d import GainPreActNorm, make_reservoir_2d  # noqa: E402

SEED = 0
SIZE = 32
CHANNELS = 64
DEPTH = 3
RIDGE_LAMBDA = 0.03
BURNINS = [0, 32, 128, 1000]
CHI_SAMPLES = 16  # chi is stable in the sample count: 1.099 (8) vs 1.104 (64)
DEVICE = "cpu"
RESULTS = os.path.join(_HERE, "..", "results2d")


def _set_gain(reservoir, gain: float) -> None:
    """Retune the gain in place: bisection must not rebuild the reservoir, or
    each probe would draw different random weights."""
    for module in reservoir.phi:
        if isinstance(module, GainPreActNorm):
            module.gain = gain


def make_tunable(seed: int):
    """A reservoir whose PreActNorm carries an adjustable gain (1.0 initially).

    Built with ``gain != 1.0`` so the layers are GainPreActNorm, then set back
    to exactly 1.0 -- identical arithmetic to the default PreActNorm.
    """
    reservoir = make_reservoir_2d(seed=seed, depth=DEPTH, channels=CHANNELS,
                                  kernel_size=3, ridge_lambda=RIDGE_LAMBDA,
                                  device=DEVICE, gain=2.0)
    _set_gain(reservoir, 1.0)
    return reservoir


def chi_for(reservoir, states: torch.Tensor, gain: float) -> float:
    _set_gain(reservoir, gain)
    chi = bulk_chi(reservoir.phi, states)
    _set_gain(reservoir, 1.0)
    return chi


def solve_gain(reservoir, states: torch.Tensor, target: float = 1.0,
               lo: float = 0.25, hi: float = 6.0, iters: int = 8) -> tuple[float, float]:
    """Bisect the gain so that chi(states, gain) = target. Monotone in gain."""
    chi_lo, chi_hi = chi_for(reservoir, states, lo), chi_for(reservoir, states, hi)
    if chi_lo > target:
        return lo, chi_lo
    if chi_hi < target:
        return hi, chi_hi
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if chi_for(reservoir, states, mid) < target:
            lo = mid
        else:
            hi = mid
    gain = 0.5 * (lo + hi)
    return gain, chi_for(reservoir, states, gain)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=int, default=32)
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--samples", type=int, default=512)
    ap.add_argument("--p", type=float, default=0.5)
    ap.add_argument("--out", type=str, default="a2_criticality.csv")
    ap.add_argument("--shard", type=int, default=0,
                    help="this process handles rules where index %% nshards == shard")
    ap.add_argument("--nshards", type=int, default=1)
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    fields = ["rule_name", "rule", "burnin", "tau", "p_init", "chi_mean", "chi_std",
              "gain_mean", "gain_std", "chi_after_mean",
              "score_default_mean", "score_default_std",
              "score_renorm_mean", "score_renorm_std", "seed_scheme"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for rule_idx, (name, (rule, _)) in enumerate(RULES.items()):
            if rule_idx % args.nshards != args.shard:
                continue
            for burnin in BURNINS:
                chis, gains, chis_after = [], [], []
                s_default, s_renorm = [], []
                for run in range(args.runs):
                    res_seed = SEED + 1000 * run
                    data_seed = SEED + rule_idx + 100_000 * run
                    x, y = lifelike_stacked_pair(
                        rule=rule, num_samples=args.samples, size=SIZE,
                        burnin=burnin, tau_max=args.tau, seed=data_seed,
                        device=DEVICE, p_init=args.p,
                    )
                    chi_states = x[:CHI_SAMPLES]
                    tunable = make_tunable(res_seed)
                    chi = chi_for(tunable, chi_states, 1.0)
                    gain, chi_after = solve_gain(tunable, chi_states)
                    chis.append(chi)
                    gains.append(gain)
                    chis_after.append(chi_after)

                    _set_gain(tunable, 1.0)
                    s_default.append(tunable.epiplexity(x, y).epiplexity.item())
                    _set_gain(tunable, gain)
                    s_renorm.append(tunable.epiplexity(x, y).epiplexity.item())
                    _set_gain(tunable, 1.0)

                arrays = [np.asarray(v) for v in
                          (chis, gains, chis_after, s_default, s_renorm)]
                chi_a, gain_a, chi_after_a, def_a, ren_a = arrays
                writer.writerow({
                    "rule_name": name, "rule": rule, "burnin": burnin,
                    "tau": args.tau, "p_init": args.p,
                    "chi_mean": f"{chi_a.mean():.4f}", "chi_std": f"{chi_a.std():.4f}",
                    "gain_mean": f"{gain_a.mean():.4f}", "gain_std": f"{gain_a.std():.4f}",
                    "chi_after_mean": f"{chi_after_a.mean():.4f}",
                    "score_default_mean": f"{def_a.mean():.6f}",
                    "score_default_std": f"{def_a.std():.6f}",
                    "score_renorm_mean": f"{ren_a.mean():.6f}",
                    "score_renorm_std": f"{ren_a.std():.6f}",
                    "seed_scheme": (f"reservoir=SEED+1000*run, data=SEED+{rule_idx}"
                                    f"+100000*run, SEED={SEED}"),
                })
                f.flush()
                print(f"{name:<26} b={burnin:<5} chi={chi_a.mean():.3f} "
                      f"gain={gain_a.mean():.3f} -> chi={chi_after_a.mean():.3f} | "
                      f"S {def_a.mean():7.3f} -> {ren_a.mean():7.3f}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
