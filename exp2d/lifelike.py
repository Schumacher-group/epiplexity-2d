"""Life-like (outer-totalistic B/S) cellular automata on a torus.

Mirrors the data-generation style of the repo's ``systems/eca.py``: numpy
evolution with periodic boundaries, then a stacked-horizon (x, y) pair where
``y`` channel k holds F^{k+1}(x).
"""

from __future__ import annotations

import numpy as np
import torch

# Candidate rule set from the experiment brief, with *expected* groups.
# Ground truth for the write-up is the observed rollout behaviour, not these
# labels.
RULES = {
    "Life (B3/S23)": ("B3/S23", "complex"),
    "HighLife (B36/S23)": ("B36/S23", "complex"),
    "DayNight (B3678/S34678)": ("B3678/S34678", "complex"),
    "Seeds (B2/S)": ("B2/S", "chaotic"),
    "LwoD (B3/S012345678)": ("B3/S012345678", "chaotic"),
    "Maze (B3/S12345)": ("B3/S12345", "chaotic"),
    "Vote (B5678/S45678)": ("B5678/S45678", "ordered"),
    "Stains (B3678/S235678)": ("B3678/S235678", "ordered"),
    "Null (B/S)": ("B/S", "null"),
    # Round two (A4): appended AFTER the round-one rules so that rule_idx, and
    # therefore the data seeds of every round-one run, stay unchanged.
    "Serviettes (B234/S)": ("B234/S", "chaotic"),
    "Coral (B3/S45678)": ("B3/S45678", "chaotic"),
    "Diamoeba (B35678/S5678)": ("B35678/S5678", "chaotic"),
}


def parse_bs(rule: str) -> tuple[frozenset[int], frozenset[int]]:
    born_part, survive_part = rule.split("/")
    assert born_part.startswith("B") and survive_part.startswith("S"), rule
    born = frozenset(int(c) for c in born_part[1:])
    survive = frozenset(int(c) for c in survive_part[1:])
    return born, survive


def _tables(born: frozenset[int], survive: frozenset[int]) -> tuple[np.ndarray, np.ndarray]:
    born_table = np.zeros(9, dtype=np.uint8)
    survive_table = np.zeros(9, dtype=np.uint8)
    for n in born:
        born_table[n] = 1
    for n in survive:
        survive_table[n] = 1
    return born_table, survive_table


def step_lifelike(state: np.ndarray, born: frozenset[int], survive: frozenset[int]) -> np.ndarray:
    """One synchronous update on a torus. state: (..., H, W) uint8 in {0,1}.

    Semantically identical to the round-one np.isin implementation, but the
    born/survive membership test is a 9-entry lookup table (order-of-magnitude
    faster; verified bit-identical against the old path).
    """
    neighbors = np.zeros(state.shape, dtype=np.uint8)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dy == 0 and dx == 0:
                continue
            neighbors += np.roll(np.roll(state, dy, axis=-2), dx, axis=-1)
    born_table, survive_table = _tables(born, survive)
    return np.where(state == 1, survive_table[neighbors], born_table[neighbors])


def evolve_lifelike(state: np.ndarray, steps: int, rule: str) -> np.ndarray:
    born, survive = parse_bs(rule)
    for _ in range(steps):
        state = step_lifelike(state, born, survive)
    return state


def lifelike_stacked_pair(
    rule: str,
    num_samples: int,
    size: int,
    burnin: int,
    tau_max: int,
    seed: int,
    device,
    p_init: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Burned-in state ``x`` (B, 1, H, W) and stacked futures ``y`` (B, tau, H, W)."""
    rng = np.random.default_rng(seed)
    x = (rng.random(size=(num_samples, size, size)) < p_init).astype(np.uint8)
    if burnin > 0:
        x = evolve_lifelike(x, burnin, rule)
    born, survive = parse_bs(rule)
    futures = []
    state = x
    for _ in range(tau_max):
        state = step_lifelike(state, born, survive)
        futures.append(state)
    y = np.stack(futures, axis=1)  # (B, tau, H, W)
    x_t = torch.from_numpy(x.astype(np.float32)).unsqueeze(1).to(device)
    y_t = torch.from_numpy(y.astype(np.float32)).to(device)
    return x_t, y_t
