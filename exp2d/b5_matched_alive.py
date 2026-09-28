"""B5: the matched-activity test, controlled for ensemble heterogeneity.

B4's nearest-neighbour comparison used Diamoeba's batch-mean activity and
density, but Diamoeba's ensemble at burn-in 128 is bimodal (some boards die,
some fill), so its mean density of 0.67 describes no actual board. A critic
could attribute the 13.8-bit gap to that heterogeneity rather than to
structure.

This restricts every rule to its ALIVE boards (density in [0.05, 0.95]),
recomputes activity and density on that homogeneous sub-ensemble, matches rules
on those controlled statistics, and scores every ensemble at the same sample
count -- since the score is not sample-count invariant.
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

from lifelike import RULES, evolve_lifelike, parse_bs, step_lifelike
from reservoir2d import make_reservoir_2d

SEED = 0
SIZE = 32
CHANNELS = 64
TAU = 32
BURNIN = 128
POOL = 2048          # large pool so rare survivors still fill MATCH_N
MATCH_N = 128        # every ensemble scored at this sample count
RUNS = 10
RESULTS = os.path.join(_HERE, "..", "results2d")


def alive_ensemble(rule: str, seed: int, pool: int | None = None):
    pool = POOL if pool is None else pool
    """Burned-in boards restricted to survivors, plus their tau-step futures."""
    rng = np.random.default_rng(seed)
    state = (rng.random((pool, SIZE, SIZE)) < 0.5).astype(np.uint8)
    state = evolve_lifelike(state, BURNIN, rule)
    density = state.reshape(pool, -1).mean(axis=1)
    alive = (density > 0.05) & (density < 0.95)
    state = state[alive]
    if state.shape[0] == 0:
        return None, None, None, None
    born, survive = parse_bs(rule)
    futures, changes, densities = [], [], [float(state.mean())]
    current = state
    for _ in range(TAU):
        nxt = step_lifelike(current, born, survive)
        changes.append(float((nxt != current).mean()))
        densities.append(float(nxt.mean()))
        futures.append(nxt)
        current = nxt
    return (state, np.stack(futures, axis=1), float(np.mean(changes)),
            float(np.mean(densities)))


def score_alive(rule: str, idx: int, runs: int = RUNS):
    """Score a rule on its alive sub-ensemble at a fixed sample count."""
    scores, acts, dens, fracs = [], [], [], []
    generator = torch.Generator().manual_seed(SEED)
    for run in range(runs):
        x_np, y_np, activity, density = alive_ensemble(
            rule, SEED + idx + 100_000 * run)
        if x_np is None or x_np.shape[0] < MATCH_N:
            continue
        fracs.append(x_np.shape[0] / POOL)  # NB: uses module POOL
        acts.append(activity)
        dens.append(density)
        pick = torch.randperm(x_np.shape[0], generator=generator)[:MATCH_N]
        x = torch.from_numpy(x_np.astype(np.float32)).unsqueeze(1)[pick]
        y = torch.from_numpy(y_np.astype(np.float32))[pick]
        reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=3,
                                      channels=CHANNELS, kernel_size=3,
                                      ridge_lambda=0.03, device="cpu")
        scores.append(reservoir.epiplexity(x, y).epiplexity.item())
    if not scores:
        return None
    return {"activity": float(np.mean(acts)), "density": float(np.mean(dens)),
            "alive_fraction": float(np.mean(fracs)),
            "mean": float(np.mean(scores)), "std": float(np.std(scores)),
            "n": len(scores)}


def render(rules: list[str], labels: list[str], path: str) -> None:
    """Render one SURVIVING board per rule (searching seeds for a live one)."""
    offsets = [0, 1, 2, 4, 8, 16, 32]
    fig, axes = plt.subplots(len(rules), len(offsets),
                             figsize=(1.45 * len(offsets), 1.7 * len(rules)))
    axes = np.atleast_2d(axes)
    for i, (rule, label) in enumerate(zip(rules, labels)):
        board = None
        for attempt in range(400):
            rng = np.random.default_rng(SEED + attempt)
            candidate = (rng.random((SIZE, SIZE)) < 0.5).astype(np.uint8)
            candidate = evolve_lifelike(candidate, BURNIN, rule)
            if 0.05 < candidate.mean() < 0.95:
                board = candidate
                break
        if board is None:
            board = candidate
        born, survive = parse_bs(rule)
        frames, st = {0: board.copy()}, board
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
    fig.suptitle("Matched activity and density, surviving boards only",
                 fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    torch.set_num_threads(6)
    scan = list(csv.DictReader(open(os.path.join(RESULTS, "b2_rule_scan.csv"))))
    all_rules = [r["rule"] for r in scan]

    # Candidates: Diamoeba plus every scanned rule in its neighbourhood, judged
    # on the controlled (alive-only) statistics.
    target = "B35678/S5678"
    target_stats = score_alive(target, all_rules.index(target))
    print(f"{target} (alive only): activity={target_stats['activity']:.4f} "
          f"density={target_stats['density']:.3f} "
          f"alive_frac={target_stats['alive_fraction']:.2f} "
          f"S={target_stats['mean']:.2f} ± {target_stats['std']:.2f}\n")

    scan_act = np.array([float(r["activity"]) for r in scan])
    scan_den = np.array([float(r["density"]) for r in scan])
    # Pre-filter on raw stats, but around the target's CONTROLLED statistics:
    # Diamoeba's alive-only activity/density (0.046 / 0.276) differ sharply from
    # its batch means (0.016 / 0.670), and it is the controlled values that the
    # match has to be made on. For rules that mostly survive, raw ~ controlled,
    # so this pre-filter finds them; the controlled check below is what decides.
    dist = (np.abs(scan_act - target_stats["activity"]) / 0.02
            + np.abs(scan_den - target_stats["density"]) / 0.06)
    candidates = [all_rules[i] for i in np.argsort(dist)[:60]
                  if all_rules[i] != target]

    results = []
    print(f"{'rule':<18}{'act':>8}{'dens':>8}{'alive':>7}{'S':>9}{'dS':>8}")
    print(f"{target:<18}{target_stats['activity']:>8.4f}"
          f"{target_stats['density']:>8.3f}{target_stats['alive_fraction']:>7.2f}"
          f"{target_stats['mean']:>9.2f}{0.0:>8.2f}")
    for rule in candidates:
        stats = score_alive(rule, all_rules.index(rule))
        if stats is None:
            continue
        # Accept only genuinely matched rules on the CONTROLLED statistics.
        if (abs(stats["activity"] - target_stats["activity"]) > 0.006
                or abs(stats["density"] - target_stats["density"]) > 0.05):
            continue
        stats["rule"] = rule
        results.append(stats)
        print(f"{rule:<18}{stats['activity']:>8.4f}{stats['density']:>8.3f}"
              f"{stats['alive_fraction']:>7.2f}{stats['mean']:>9.2f}"
              f"{stats['mean'] - target_stats['mean']:>8.2f}", flush=True)

    path = os.path.join(RESULTS, "b5_matched_alive.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "rule", "role", "activity", "density", "alive_fraction",
            "match_n", "n_runs", "epiplexity_mean", "epiplexity_std"])
        writer.writeheader()
        for stats, role in ([(target_stats | {"rule": target}, "target")]
                            + [(s, "matched") for s in results]):
            writer.writerow({
                "rule": stats["rule"], "role": role,
                "activity": f"{stats['activity']:.5f}",
                "density": f"{stats['density']:.5f}",
                "alive_fraction": f"{stats['alive_fraction']:.3f}",
                "match_n": MATCH_N, "n_runs": stats["n"],
                "epiplexity_mean": f"{stats['mean']:.6f}",
                "epiplexity_std": f"{stats['std']:.6f}"})

    lines = ["# B5: matched-activity test, controlled for heterogeneity", "",
             f"Every ensemble restricted to surviving boards (density in "
             f"[0.05, 0.95]) after burn-in {BURNIN}, activity and density "
             f"recomputed on that sub-ensemble, and every score taken at the "
             f"same sample count N = {MATCH_N} over {RUNS} draws.", "",
             "| rule | role | activity | density | alive fraction | S |",
             "|---|---|---|---|---|---|",
             f"| `{target}` (Diamoeba) | target | "
             f"{target_stats['activity']:.4f} | {target_stats['density']:.3f} | "
             f"{target_stats['alive_fraction']:.2f} | "
             f"**{target_stats['mean']:.2f} ± {target_stats['std']:.2f}** |"]
    for stats in results:
        lines.append(f"| `{stats['rule']}` | matched | {stats['activity']:.4f} | "
                     f"{stats['density']:.3f} | {stats['alive_fraction']:.2f} | "
                     f"{stats['mean']:.2f} ± {stats['std']:.2f} |")
    if results:
        gaps = np.array([target_stats["mean"] - s["mean"] for s in results])
        lines += ["", f"Across **{len(results)}** rules matched to Diamoeba on "
                  f"the controlled statistics, Diamoeba scores "
                  f"**{gaps.mean():+.2f} bits** higher on average "
                  f"(range {gaps.min():+.2f} to {gaps.max():+.2f}), against a "
                  f"typical draw-to-draw sd of "
                  f"{np.mean([s['std'] for s in results]):.2f} bits."]
        best = min(results, key=lambda s: abs(s["activity"] - target_stats["activity"]))
        render([target, best["rule"]],
               [f"Diamoeba\nS={target_stats['mean']:.1f}",
                f"{best['rule']}\nS={best['mean']:.1f}"],
               os.path.join(RESULTS, "fig_b5_matched.png"))
        lines += ["", f"Closest match `{best['rule']}`: activity "
                  f"{best['activity']:.4f} vs {target_stats['activity']:.4f}, "
                  f"density {best['density']:.3f} vs "
                  f"{target_stats['density']:.3f}, score "
                  f"{best['mean']:.2f} vs {target_stats['mean']:.2f} — a gap of "
                  f"**{target_stats['mean'] - best['mean']:.2f} bits** between "
                  f"ensembles matched on both statistics. See "
                  f"`fig_b5_matched.png`."]
    with open(os.path.join(RESULTS, "b5_matched_alive.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {path} and b5_matched_alive.md")


if __name__ == "__main__":
    main()
