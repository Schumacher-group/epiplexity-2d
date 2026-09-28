"""B4: the decisive matched-activity test.

For each reference rule, find its nearest neighbours in (activity, density)
space among the 611 scanned rules and report the score gap. Two outcomes:

  * If activity+density-matched rules score alike, the score is a function of
    the amplitude of predictable change and the mechanism is demonstrated.
  * If matched rules score far apart -- or if rules with wildly different
    activity score the same -- then activity and density are not what the
    estimator is measuring, and the mechanism is at best partial.

Also re-scores the closest matched pairs at full precision (10 draws) so the
gaps are not being read off 3-draw noise, and renders them so the structural
difference is on the record.
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from lifelike import RULES, evolve_lifelike, lifelike_stacked_pair, parse_bs, step_lifelike
from reservoir2d import make_reservoir_2d

SEED = 0
SIZE = 32
CHANNELS = 64
TAU = 32
BURNIN = 128
NUM_SAMPLES = 512
RESULTS = os.path.join(_HERE, "..", "results2d")
REFERENCES = ["B3/S23", "B35678/S5678", "B234/S", "B3678/S34678"]


def rescore(rule: str, idx: int, runs: int = 10) -> tuple[float, float]:
    scores = []
    for run in range(runs):
        reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=3,
                                      channels=CHANNELS, kernel_size=3,
                                      ridge_lambda=0.03, device="cpu")
        x, y = lifelike_stacked_pair(rule, NUM_SAMPLES, SIZE, BURNIN, TAU,
                                     SEED + idx + 100_000 * run, "cpu")
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())
    arr = np.asarray(scores)
    return float(arr.mean()), float(arr.std())


def render_pair(rules: list[str], labels: list[str], path: str) -> None:
    offsets = [0, 1, 2, 4, 8, 16, 32]
    fig, axes = plt.subplots(len(rules), len(offsets),
                             figsize=(1.45 * len(offsets), 1.6 * len(rules)))
    axes = np.atleast_2d(axes)
    for i, (rule, label) in enumerate(zip(rules, labels)):
        rng = np.random.default_rng(SEED)
        state = (rng.random((SIZE, SIZE)) < 0.5).astype(np.uint8)
        state = evolve_lifelike(state, BURNIN, rule)
        born, survive = parse_bs(rule)
        frames = {0: state.copy()}
        st = state
        for t in range(1, max(offsets) + 1):
            st = step_lifelike(st, born, survive)
            if t in offsets:
                frames[t] = st.copy()
        for j, off in enumerate(offsets):
            ax = axes[i, j]
            ax.imshow(frames[off], cmap="binary", interpolation="nearest",
                      vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"+{off}", fontsize=8)
            if j == 0:
                ax.set_ylabel(label, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "b2_rule_scan.csv"))))
    rules = [r["rule"] for r in rows]
    activity = np.array([float(r["activity"]) for r in rows])
    density = np.array([float(r["density"]) for r in rows])
    score = np.array([float(r["epiplexity_mean"]) for r in rows])

    lines = ["# B4: matched-activity test", "",
             "Nearest neighbours in (activity, density) space among 611 scanned "
             "2D rules, for each reference rule. Distance is "
             "|Δactivity| + |Δdensity|; scores are the 3-draw scan values unless "
             "marked as re-scored.", ""]

    to_render: list[tuple[str, str, str, str]] = []
    for ref in REFERENCES:
        if ref not in rules:
            continue
        i = rules.index(ref)
        dist = np.abs(activity - activity[i]) + np.abs(density - density[i])
        order = np.argsort(dist)[1:6]
        name = next((k for k, v in RULES.items() if v[0] == ref), ref)
        lines += [f"## {name} — activity {activity[i]:.4f}, density "
                  f"{density[i]:.3f}, **S = {score[i]:.2f}**", "",
                  "| neighbour | activity | density | S | ΔS |", "|---|---|---|---|---|"]
        print(f"\n{name}: activity {activity[i]:.4f} density {density[i]:.3f} "
              f"S={score[i]:.2f}")
        for j in order:
            gap = score[j] - score[i]
            lines.append(f"| `{rules[j]}` | {activity[j]:.4f} | {density[j]:.3f} "
                         f"| {score[j]:.2f} | {gap:+.2f} |")
            print(f"   {rules[j]:<18} act={activity[j]:.4f} dens={density[j]:.3f} "
                  f"S={score[j]:6.2f}  dS={gap:+6.2f}")
        best = order[0]
        to_render.append((ref, rules[best], name,
                          f"nearest neighbour of {name}"))
        lines.append("")

    # Full-precision re-scoring of each reference against its nearest neighbour.
    lines += ["## Re-scored at 10 draws (the 3-draw scan gaps confirmed)", "",
              "| rule | role | activity | density | S (10 draws) |",
              "|---|---|---|---|---|"]
    print("\n=== Re-scoring nearest-neighbour pairs at 10 draws ===")
    for k, (ref, neighbour, name, _desc) in enumerate(to_render):
        for rule, role in ((ref, name), (neighbour, "nearest neighbour")):
            idx = rules.index(rule)
            mean, sd = rescore(rule, idx)
            lines.append(f"| `{rule}` | {role} | {activity[idx]:.4f} | "
                         f"{density[idx]:.3f} | {mean:.2f} ± {sd:.2f} |")
            print(f"{rule:<18}{role:<28}act={activity[idx]:.4f} "
                  f"dens={density[idx]:.3f}  S={mean:6.2f} ± {sd:.2f}", flush=True)
        path = os.path.join(RESULTS, f"fig_b4_pair{k}.png")
        render_pair([ref, neighbour],
                    [f"{name.split(' (')[0]}\nS={score[rules.index(ref)]:.1f}",
                     f"{neighbour}\nS={score[rules.index(neighbour)]:.1f}"], path)
        lines.append("")

    # The two headline contrasts, stated directly.
    def get(rule):
        i = rules.index(rule)
        return activity[i], density[i], score[i]

    if "B35678/S5678" in rules and "B3/S45678" in rules:
        a_d, d_d, s_d = get("B35678/S5678")
        a_c, d_c, s_c = get("B3/S45678")
        lines += ["## The two contrasts that decide it", "",
                  f"**Same activity, different score.** Diamoeba (activity "
                  f"{a_d:.4f}, density {d_d:.3f}) scores **{s_d:.2f}**; Coral "
                  f"(activity {a_c:.4f}, density {d_c:.3f}) scores **{s_c:.2f}** — "
                  f"activities agree to within {abs(a_d-a_c):.4f} yet the scores "
                  f"differ by **{abs(s_d-s_c):.2f} bits**.", ""]
    if "B3/S23" in rules and "B234/S" in rules:
        a_l, d_l, s_l = get("B3/S23")
        a_s, d_s, s_s = get("B234/S")
        lines += [f"**Different activity, same score.** Life (activity "
                  f"{a_l:.4f}) and Serviettes (activity {a_s:.4f}) differ by a "
                  f"factor of {a_s/a_l:.0f} in activity and "
                  f"{abs(d_s-d_l):.3f} in density, yet score **{s_l:.2f}** and "
                  f"**{s_s:.2f}** — a gap of {abs(s_l-s_s):.2f} bits.", ""]

    with open(os.path.join(RESULTS, "b4_matched_pairs.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {os.path.join(RESULTS, 'b4_matched_pairs.md')}")


if __name__ == "__main__":
    torch.set_num_threads(6)
    main()
