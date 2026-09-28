"""A3: static-texture ensembles scored with the same observer and pipeline.

The question: does any ensemble with NO dynamics at all score at or above Life?

For a static ensemble the honest analogue of a frozen attractor is the state
repeated tau times as the target window (F^k x = x for all k), which is exactly
what a truly frozen rule produces. Ensembles:

  daynight_frozen  Day & Night configurations lifted from burn-in 1000
  life_ash         Life configurations lifted from burn-in 1000
  life_ash_perm    the same ash, cells permuted within each sample: identical
                   density, all spatial structure destroyed
  ising_T*         2D Ising configurations spanning the critical point
                   (T_c = 2/ln(1+sqrt2) ~ 2.269)
  grf_L*           thresholded Gaussian random fields at several correlation
                   lengths, density matched to Life's ash

Each is also compared against the dynamic scores from the rule sweeps, and
against a "static identity floor" reference: the score a perfectly frozen
ensemble can reach, which is what makes the comparison interpretable.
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

from lifelike import evolve_lifelike
from reservoir2d import make_reservoir_2d

SEED = 0
N_RUNS = 10
NUM_SAMPLES = 512
SIZE = 32
CHANNELS = 64
DEPTH = 3
RIDGE_LAMBDA = 0.03
DEVICE = "cpu"
RESULTS = os.path.join(_HERE, "..", "results2d")

ISING_TC = 2.0 / np.log(1.0 + np.sqrt(2.0))  # ~2.269


def ising_ensemble(n: int, size: int, temperature: float, seed: int,
                   sweeps: int = 300) -> np.ndarray:
    """Metropolis-sampled 2D Ising configurations, returned as {0,1} arrays.

    Checkerboard (vectorised) updates; `sweeps` full lattice sweeps from a
    random start is ample for equilibration at these sizes away from T_c, and
    adequate near it for our purpose (we need textures, not precise critical
    exponents).
    """
    rng = np.random.default_rng(seed)
    spins = rng.choice(np.array([-1, 1], dtype=np.int8), size=(n, size, size))
    ii, jj = np.meshgrid(np.arange(size), np.arange(size), indexing="ij")
    masks = [((ii + jj) % 2 == 0), ((ii + jj) % 2 == 1)]
    for _ in range(sweeps):
        for mask in masks:
            neighbours = (
                np.roll(spins, 1, axis=-2) + np.roll(spins, -1, axis=-2)
                + np.roll(spins, 1, axis=-1) + np.roll(spins, -1, axis=-1)
            )
            delta_e = 2.0 * spins * neighbours
            accept = (delta_e <= 0) | (
                rng.random(spins.shape) < np.exp(-delta_e / max(temperature, 1e-6))
            )
            spins = np.where(mask & accept, -spins, spins)
    return ((spins + 1) // 2).astype(np.uint8)


def grf_ensemble(n: int, size: int, corr_length: float, density: float,
                 seed: int) -> np.ndarray:
    """Gaussian random field with Gaussian covariance, thresholded to `density`."""
    rng = np.random.default_rng(seed)
    freqs = np.fft.fftfreq(size) * size
    kx, ky = np.meshgrid(freqs, freqs, indexing="ij")
    k_squared = kx**2 + ky**2
    # Gaussian covariance <-> Gaussian power spectrum
    power = np.exp(-0.5 * (2.0 * np.pi * corr_length / size) ** 2 * k_squared)
    noise = rng.normal(size=(n, size, size))
    field = np.fft.ifft2(np.fft.fft2(noise, axes=(-2, -1)) * np.sqrt(power),
                         axes=(-2, -1)).real
    # Per-sample threshold so every sample hits the target density exactly.
    flat = field.reshape(n, -1)
    k = max(1, int(round(density * flat.shape[1])))
    cutoff = np.partition(flat, -k, axis=1)[:, -k][:, None]
    return (flat >= cutoff).reshape(n, size, size).astype(np.uint8)


def permute_cells(states: np.ndarray, seed: int) -> np.ndarray:
    """Permute cells within each sample: density preserved, structure destroyed."""
    rng = np.random.default_rng(seed)
    flat = states.reshape(states.shape[0], -1).copy()
    for i in range(flat.shape[0]):
        rng.shuffle(flat[i])
    return flat.reshape(states.shape)


def rule_states(rule: str, n: int, size: int, burnin: int, seed: int,
                p_init: float = 0.5) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = (rng.random(size=(n, size, size)) < p_init).astype(np.uint8)
    return evolve_lifelike(x, burnin, rule) if burnin > 0 else x


def build_ensemble(name: str, n: int, size: int, seed: int) -> np.ndarray:
    if name == "daynight_frozen":
        return rule_states("B3678/S34678", n, size, 1000, seed)
    if name == "life_ash":
        return rule_states("B3/S23", n, size, 1000, seed)
    if name == "life_ash_perm":
        return permute_cells(rule_states("B3/S23", n, size, 1000, seed), seed + 7)
    if name.startswith("ising_T"):
        return ising_ensemble(n, size, float(name.split("T")[1]), seed)
    if name.startswith("grf_L"):
        # density matched to Life's ash (~0.036 at burn-in 1000)
        return grf_ensemble(n, size, float(name.split("L")[1]), 0.036, seed)
    if name.startswith("grfd_L"):
        # density-matched to Day & Night's frozen texture (~0.52)
        return grf_ensemble(n, size, float(name.split("L")[1]), 0.52, seed)
    raise ValueError(name)


ENSEMBLES = [
    "daynight_frozen",
    "life_ash",
    "life_ash_perm",
    "ising_T1.5", "ising_T2.0", f"ising_T{ISING_TC:.3f}", "ising_T2.5", "ising_T3.5",
    "grf_L1.0", "grf_L2.0", "grf_L4.0", "grf_L8.0",
    "grfd_L1.0", "grfd_L2.0", "grfd_L4.0", "grfd_L8.0",
]


def score_static(name: str, ens_idx: int, tau: int, n_runs: int,
                 num_samples: int) -> tuple[np.ndarray, np.ndarray]:
    """Score an ensemble with the frozen-attractor target: y = x repeated tau."""
    scores, densities = [], []
    for run in range(n_runs):
        reservoir = make_reservoir_2d(
            seed=SEED + 1000 * run, depth=DEPTH, channels=CHANNELS,
            kernel_size=3, ridge_lambda=RIDGE_LAMBDA, device=DEVICE,
        )
        states = build_ensemble(name, num_samples, SIZE,
                                SEED + ens_idx + 100_000 * run)
        densities.append(float(states.mean()))
        x = torch.from_numpy(states.astype(np.float32)).unsqueeze(1).to(DEVICE)
        y = x.expand(-1, tau, -1, -1).contiguous()
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())
    return np.asarray(scores), np.asarray(densities)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tau", type=int, default=32)
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--samples", type=int, default=NUM_SAMPLES)
    ap.add_argument("--out", type=str, default="a3_static_textures.csv")
    args = ap.parse_args()

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, args.out)
    fields = ["ensemble", "kind", "tau", "size", "channels", "num_samples",
              "n_runs", "density", "epiplexity_mean", "epiplexity_std",
              "seed_scheme"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for ens_idx, name in enumerate(ENSEMBLES):
            scores, densities = score_static(name, ens_idx, args.tau,
                                             args.runs, args.samples)
            kind = ("lifted" if name in ("daynight_frozen", "life_ash") else
                    "control" if name == "life_ash_perm" else
                    "ising" if name.startswith("ising") else "grf")
            writer.writerow({
                "ensemble": name, "kind": kind, "tau": args.tau, "size": SIZE,
                "channels": CHANNELS, "num_samples": args.samples,
                "n_runs": args.runs, "density": f"{densities.mean():.4f}",
                "epiplexity_mean": f"{scores.mean():.6f}",
                "epiplexity_std": f"{scores.std():.6f}",
                "seed_scheme": (f"reservoir=SEED+1000*run, data=SEED+{ens_idx}"
                                f"+100000*run, SEED={SEED}"),
            })
            f.flush()
            print(f"{name:<20} density={densities.mean():.3f} "
                  f"S={scores.mean():8.3f} ± {scores.std():.3f}", flush=True)
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
