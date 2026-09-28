"""Step 1 validation: per-layer perturbation multiplier chi of the 2D reservoir.

Reuses the authors' finite-difference measurement (``bulk_chi`` /
``perturbation_norms`` from ``src/reservoir_criticality.py``) on the exact
reservoirs used for 2D scoring, plus a plain (no PreActNorm) contrast and a
depth sweep. Chi is measured both on Gaussian input (as in the paper's
criticality figure) and on real burned-in Game of Life states, since the
scoring reservoir sees binary fields, not Gaussians.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for p in (_HERE, _REPO_SRC):
    if p not in sys.path:
        sys.path.insert(0, p)

from reservoir_criticality import bulk_chi, conv_reservoir, init_reservoir  # noqa: E402
from reservoir2d import make_reservoir_2d  # noqa: E402
from lifelike import lifelike_stacked_pair  # noqa: E402

SEED = 0
RESULTS = os.path.join(_HERE, "..", "results2d")


def gaussian_input(size: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(SEED)
    return torch.randn(64, 1, size, size, generator=g)


def life_input(size: int, burnin: int = 128) -> torch.Tensor:
    x, _ = lifelike_stacked_pair(
        "B3/S23", num_samples=64, size=size, burnin=burnin, tau_max=1,
        seed=SEED, device="cpu",
    )
    return x


def main() -> None:
    out: dict[str, float | dict] = {}

    # The two scoring configurations (depth 3, kernel 3 with kernel-1 last layer).
    for label, channels, size in [("32x32_c16", 16, 32), ("16x16_c64", 64, 16)]:
        res = make_reservoir_2d(seed=SEED, depth=3, channels=channels)
        out[f"chi_{label}_gaussian"] = bulk_chi(res.phi, gaussian_input(size))
        out[f"chi_{label}_life"] = bulk_chi(res.phi, life_input(size))

    # Plain contrast: same stack without PreActNorm (authors' helper).
    plain = init_reservoir(conv_reservoir(2, 1, 64, 3, 3, use_norm=False))
    out["chi_plain_depth3_c64_gaussian"] = bulk_chi(plain, gaussian_input(16))
    plain16 = init_reservoir(conv_reservoir(2, 1, 16, 3, 3, use_norm=False))
    out["chi_plain_depth3_c16_gaussian"] = bulk_chi(plain16, gaussian_input(32))

    # Depth sweep for the normalized 2D reservoir (chi should stay ~1).
    sweep = {}
    for depth in (3, 4, 8, 16):
        res = make_reservoir_2d(seed=SEED, depth=depth, channels=64)
        sweep[str(depth)] = bulk_chi(res.phi, gaussian_input(16))
    out["chi_normalized_c64_by_depth"] = sweep

    # Deeper plain contrast (matches the paper's chi ~ 0.55 claim regime).
    sweep_plain = {}
    for depth in (3, 4, 8, 16):
        plain = init_reservoir(conv_reservoir(2, 1, 64, depth, 3, use_norm=False))
        sweep_plain[str(depth)] = bulk_chi(plain, gaussian_input(16))
    out["chi_plain_c64_by_depth"] = sweep_plain

    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "chi_2d.json"), "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
