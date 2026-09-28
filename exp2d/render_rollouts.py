"""Step 4 prerequisite: render rollouts of every rule at every lattice size and
burn-in used for scoring, plus per-configuration activity/density metrics, so
behavioural groups are assigned from observed dynamics in this exact
configuration rather than from folklore labels.

For each (rule, size): one PNG. Rows = burn-in in {0, 32, 128, 1000}; columns =
the state at t = burnin + {0, 1, 2, 4, 8} (the scoring window is tau = 8).
Metrics (batch-averaged density, and activity = fraction of cells that change
per step across the tau=8 window) go to rollout_metrics.csv.
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from lifelike import RULES, evolve_lifelike, parse_bs, step_lifelike

SEED = 0
BURNINS = [0, 32, 128, 1000]
SIZES = [32, 16]
FRAME_OFFSETS = [0, 1, 2, 4, 8]
TAU = 8
METRIC_BATCH = 64
RESULTS = os.path.join(_HERE, "..", "results2d", "rollouts")


def rollout_frames(rule: str, size: int, burnin: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    state = (rng.random(size=(size, size)) < 0.5).astype(np.uint8)
    state = evolve_lifelike(state, burnin, rule)
    frames = [state.copy()]
    born, survive = parse_bs(rule)
    for t in range(1, max(FRAME_OFFSETS) + 1):
        state = step_lifelike(state, born, survive)
        if t in FRAME_OFFSETS:
            frames.append(state.copy())
    return frames


def metrics(rule: str, size: int, burnin: int, seed: int) -> tuple[float, float]:
    """Batch-averaged (density at burn-in, activity over the tau window)."""
    rng = np.random.default_rng(seed)
    state = (rng.random(size=(METRIC_BATCH, size, size)) < 0.5).astype(np.uint8)
    state = evolve_lifelike(state, burnin, rule)
    density = float(state.mean())
    born, survive = parse_bs(rule)
    changed = []
    for _ in range(TAU):
        nxt = step_lifelike(state, born, survive)
        changed.append(float((nxt != state).mean()))
        state = nxt
    return density, float(np.mean(changed))


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for name, (rule, expected) in RULES.items():
        safe = rule.replace("/", "_")
        for size in SIZES:
            fig, axes = plt.subplots(
                len(BURNINS), len(FRAME_OFFSETS),
                figsize=(1.6 * len(FRAME_OFFSETS), 1.6 * len(BURNINS)),
            )
            for i, burnin in enumerate(BURNINS):
                frames = rollout_frames(rule, size, burnin, SEED)
                density, activity = metrics(rule, size, burnin, SEED + 1)
                rows.append({
                    "rule_name": name, "rule": rule, "expected_group": expected,
                    "size": size, "burnin": burnin,
                    "density": f"{density:.4f}", "activity": f"{activity:.4f}",
                })
                for j, (off, frame) in enumerate(zip(FRAME_OFFSETS, frames)):
                    ax = axes[i, j]
                    ax.imshow(frame, cmap="binary", interpolation="nearest",
                              vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if i == 0:
                        ax.set_title(f"+{off}", fontsize=8)
                    if j == 0:
                        ax.set_ylabel(f"burn-in {burnin}\nact {activity:.3f}",
                                      fontsize=7)
            fig.suptitle(f"{name}  |  {size}x{size} torus  (seed {SEED})", fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.96))
            fig.savefig(os.path.join(RESULTS, f"{safe}_{size}.png"), dpi=130)
            plt.close(fig)
            print(f"rendered {name} at {size}x{size}")

    with open(os.path.join(RESULTS, "rollout_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("metrics written")


if __name__ == "__main__":
    main()
