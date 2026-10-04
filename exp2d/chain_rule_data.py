"""Designs for the chain-rule round: the main run's seeds and n_fixed subsamples.

``load(kind, key, run, size)`` returns the standardised features projected onto
the retained eigenbasis of G, the raw 0/1 targets, and the input state at each
sampled site, all on the identical subsample used in results/bayes_ridge/.
"""

from __future__ import annotations

import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC, os.path.join(_REPO_SRC, "appendix")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bayes_ridge as br  # noqa: E402
import bayes_ridge_run as R  # noqa: E402
import chain_rule as cr  # noqa: E402

N_FIXED = R.N_FIXED


def raw_rows(kind, key, run, size, f64=False):
    """Raw features (float32; float64 forward pass in 1D if f64), 0/1 targets and input cell per site."""
    import torch

    torch.set_num_threads(1)
    if kind == "eca":
        import eca as eca_experiment
        from systems.eca import eca_stacked_pair

        reservoir = eca_experiment.make_eca_reservoir(eca_experiment.SEED + 1000 * run)
        x, y = eca_stacked_pair(rule=key, num_samples=512, width=size, burnin=1000, tau_max=32,
                                seed=eca_experiment.SEED + key + 100_000 * run, device="cpu")
        with torch.no_grad():
            if f64:
                import copy

                h = copy.deepcopy(reservoir).double().phi(x.double())
            else:
                h = reservoir.phi(x)
        feats = h.movedim(1, 2).reshape(-1, reservoir.channels).numpy()
        targ = y.movedim(1, 2).reshape(-1, 32).numpy()
        xin = x[:, 0].reshape(-1).numpy()
        return feats, targ, xin, reservoir.feature_dim, x[:, 0].numpy()
    from lifelike import RULES, lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    rule = RULES[list(RULES)[key]][0]
    reservoir = make_reservoir_2d(seed=R.SEED + 1000 * run, depth=3, channels=64, kernel_size=3,
                                  ridge_lambda=0.03, device="cpu")
    x, y = lifelike_stacked_pair(rule=rule, num_samples=512, size=size, burnin=128, tau_max=32,
                                 seed=R.SEED + key + 100_000 * run, device="cpu", p_init=0.5)
    with torch.no_grad():
        h = reservoir.phi(x)
    feats = h.movedim(1, 3).reshape(-1, reservoir.channels).numpy()
    targ = y.movedim(1, 3).reshape(-1, 32).numpy()
    xin = x[:, 0].reshape(-1).numpy()
    return feats, targ, xin, reservoir.feature_dim, x[:, 0].numpy()


def subsample_index(kind, key, run, size, n_total):
    sseed = R.subsample_seed(kind, run, key, size)
    if n_total > N_FIXED:
        return np.sort(np.random.default_rng(sseed).choice(n_total, N_FIXED, replace=False)), sseed
    return np.arange(n_total), sseed


def load(kind, key, run, size, with_windows=False, f64=False):
    feats, targ, xin, fdim, x = raw_rows(kind, key, run, size, f64=f64)
    idx, sseed = subsample_index(kind, key, run, size, feats.shape[0])
    H, _ = br.normalize_design(feats[idx], targ[idx], fdim)
    out = {"H": H, "Hproj": cr.retained_basis(H), "Y": targ[idx].astype(np.uint8),
           "x": xin[idx].astype(np.uint8), "subsample_seed": sseed, "idx": idx}
    if with_windows and kind == "eca":
        code = np.zeros(x.shape, dtype=np.int64)
        for j, k in enumerate(range(-2, 3)):
            code |= np.roll(x, -k, axis=1).astype(np.int64) << j
        out["window"] = code.reshape(-1)[idx]
    return out
