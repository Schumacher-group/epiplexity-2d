"""A4: density-swept rollout renders and metrics for the full 12-rule set.

For each rule and initial density p in {0.05, 0.1, 0.3, 0.5}, on the 32x32
torus: one PNG (rows = burn-in {0, 32, 128, 1000}, cols = frames at
+{0,1,2,4,8,16,32}), plus batch metrics (density, activity over a tau=32
window, and activity over the last 8 steps of the window) to
rollout_density_metrics.csv. Observed behaviour in this exact configuration
remains the ground truth for classification.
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
DENSITIES = [0.05, 0.1, 0.3, 0.5]
SIZE = 32
FRAME_OFFSETS = [0, 1, 2, 4, 8, 16, 32]
TAU = 32
METRIC_BATCH = 64
RESULTS = os.path.join(_HERE, "..", "results2d", "rollouts_density")


def metrics(rule: str, p: float, burnin: int, seed: int) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    state = (rng.random(size=(METRIC_BATCH, SIZE, SIZE)) < p).astype(np.uint8)
    state = evolve_lifelike(state, burnin, rule)
    density = float(state.mean())
    born, survive = parse_bs(rule)
    changed = []
    for _ in range(TAU):
        nxt = step_lifelike(state, born, survive)
        changed.append(float((nxt != state).mean()))
        state = nxt
    return density, float(np.mean(changed)), float(np.mean(changed[-8:]))


def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    rows = []
    for name, (rule, expected) in RULES.items():
        safe = rule.replace("/", "_")
        for p in DENSITIES:
            fig, axes = plt.subplots(
                len(BURNINS), len(FRAME_OFFSETS),
                figsize=(1.45 * len(FRAME_OFFSETS), 1.55 * len(BURNINS)),
            )
            for i, burnin in enumerate(BURNINS):
                rng = np.random.default_rng(SEED)
                state = (rng.random(size=(SIZE, SIZE)) < p).astype(np.uint8)
                state = evolve_lifelike(state, burnin, rule)
                born, survive = parse_bs(rule)
                frames = {0: state.copy()}
                st = state
                for t in range(1, max(FRAME_OFFSETS) + 1):
                    st = step_lifelike(st, born, survive)
                    if t in FRAME_OFFSETS:
                        frames[t] = st.copy()
                density, activity, act_tail = metrics(rule, p, burnin, SEED + 1)
                rows.append({
                    "rule_name": name, "rule": rule, "expected_group": expected,
                    "p_init": p, "size": SIZE, "burnin": burnin,
                    "density": f"{density:.4f}", "activity_tau32": f"{activity:.4f}",
                    "activity_last8": f"{act_tail:.4f}",
                })
                for j, off in enumerate(FRAME_OFFSETS):
                    ax = axes[i, j]
                    ax.imshow(frames[off], cmap="binary", interpolation="nearest",
                              vmin=0, vmax=1)
                    ax.set_xticks([])
                    ax.set_yticks([])
                    if i == 0:
                        ax.set_title(f"+{off}", fontsize=8)
                    if j == 0:
                        ax.set_ylabel(f"burn-in {burnin}\nact {activity:.3f}",
                                      fontsize=7)
            fig.suptitle(f"{name}  |  p={p}  |  {SIZE}x{SIZE}  (seed {SEED})",
                         fontsize=10)
            fig.tight_layout(rect=(0, 0, 1, 0.95))
            fig.savefig(os.path.join(RESULTS, f"{safe}_p{p}.png"), dpi=120)
            plt.close(fig)
        print(f"rendered {name}", flush=True)

    with open(os.path.join(RESULTS, "rollout_density_metrics.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print("metrics written")


if __name__ == "__main__":
    main()
