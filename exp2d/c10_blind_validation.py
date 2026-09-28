"""C10: held-out validation of the proposed fix.

The fix was chosen from eight cells against a known target on the same twelve
rules used to diagnose the problem. This tests it on rules that played no part
in choosing it: apply the weighted-min statistic, unchanged, to the 200-rule
sample, take its top 20 and bottom 20, and classify those forty from their
rollouts WITHOUT reference to any score.

Blindness is by construction rather than by good intentions: classification
uses the pre-registered quantitative criteria of A4 (`observed_groups2.py`),
which read only activity and density and never the score. The forty are also
rendered for visual audit.

The question: does the statistic promote the rules an independent criterion
calls structured, and demote chaos?
"""

from __future__ import annotations

import argparse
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

from lifelike import evolve_lifelike, parse_bs, step_lifelike
from observed_groups2 import (CHAOTIC_ACTIVITY, COARSENING_ACTIVITY,
                              DEAD_DENSITY, FROZEN_ACTIVITY, _classify)

SEED = 0
SIZE, TAU, BURNIN, BATCH = 32, 32, 128, 64
RESULTS = os.path.join(_HERE, "..", "results2d")
NAMED = {"B3/S23": "Life", "B35678/S5678": "Diamoeba", "B234/S": "Serviettes",
         "B3678/S34678": "DayNight", "B3/S45678": "Coral", "B2/S": "Seeds",
         "B36/S23": "HighLife", "B3/S012345678": "LwoD", "B3/S12345": "Maze",
         "B5678/S45678": "Vote", "B3678/S235678": "Stains", "B/S": "Null"}


def behaviour(rule: str):
    """Activity and density at burn-in 128 -- the A4 criteria, score-blind."""
    rng = np.random.default_rng(SEED + 17)
    state = (rng.random((BATCH, SIZE, SIZE)) < 0.5).astype(np.uint8)
    state = evolve_lifelike(state, BURNIN, rule)
    density = float(state.mean())
    born, survive = parse_bs(rule)
    changes = []
    for _ in range(TAU):
        nxt = step_lifelike(state, born, survive)
        changes.append(float((nxt != state).mean()))
        state = nxt
    return density, float(np.mean(changes[-8:]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=20)
    ap.add_argument("--render", type=int, default=1)
    args = ap.parse_args()

    rows = list(csv.DictReader(open(os.path.join(RESULTS, "c7_weighted_scan.csv"))))
    per_rule: dict[str, dict[int, float]] = {}
    raw: dict[str, dict[int, float]] = {}
    for r in rows:
        per_rule.setdefault(r["rule"], {})[int(r["burnin"])] = \
            float(r["weighted_mean"])
        raw.setdefault(r["rule"], {})[int(r["burnin"])] = \
            float(r["epiplexity_mean"])
    burnins = sorted({int(r["burnin"]) for r in rows})
    complete = {k: v for k, v in per_rule.items() if len(v) == len(burnins)}
    stat = {k: min(v.values()) for k, v in complete.items()}
    raw_stat = {k: max(raw[k].values()) for k in complete}
    print(f"{len(stat)} held-out rules with the full burn-in set {burnins}")

    order = sorted(stat, key=lambda r: -stat[r])
    top, bottom = order[:args.k], order[-args.k:]

    print(f"\nClassifying {2*args.k} rules by the A4 criteria (activity/density "
          f"only -- the score is never consulted)...")
    groups: dict[str, str] = {}
    beh: dict[str, tuple] = {}
    for rule in top + bottom:
        d, a = behaviour(rule)
        beh[rule] = (d, a)
        groups[rule] = _classify(d, a)

    def summarize(label, rules):
        counts: dict[str, int] = {}
        for r in rules:
            counts[groups[r]] = counts.get(groups[r], 0) + 1
        print(f"\n=== {label} ===")
        print("  " + ", ".join(f"{g}: {c}" for g, c in
                               sorted(counts.items(), key=lambda kv: -kv[1])))
        for r in rules:
            tag = f"  [{NAMED[r]}]" if r in NAMED else ""
            print(f"  {r:<20}{groups[r]:<12}act={beh[r][1]:.4f} "
                  f"dens={beh[r][0]:.3f}  stat={stat[r]:6.2f}{tag}")
        return counts

    tc = summarize(f"TOP {args.k} by the repaired statistic", top)
    bc = summarize(f"BOTTOM {args.k} by the repaired statistic", bottom)

    structured = ("complex", "coarsening")
    top_struct = sum(tc.get(g, 0) for g in structured) / args.k
    bot_struct = sum(bc.get(g, 0) for g in structured) / args.k
    top_chaos = tc.get("chaotic", 0) / args.k
    print(f"\n--- Verdict ---")
    print(f"structured (complex or coarsening) in top {args.k}:    "
          f"{top_struct*100:.0f}%")
    print(f"structured in bottom {args.k}:                         "
          f"{bot_struct*100:.0f}%")
    print(f"chaotic in top {args.k}:                               "
          f"{top_chaos*100:.0f}%")

    # Contrast: what does the RAW statistic promote, on the same rules?
    raw_order = sorted(raw_stat, key=lambda r: -raw_stat[r])
    raw_top = raw_order[:args.k]
    for rule in raw_top:
        if rule not in groups:
            d, a = behaviour(rule)
            beh[rule] = (d, a)
            groups[rule] = _classify(d, a)
    rtc: dict[str, int] = {}
    for r in raw_top:
        rtc[groups[r]] = rtc.get(groups[r], 0) + 1
    raw_struct = sum(rtc.get(g, 0) for g in structured) / args.k
    raw_chaos = rtc.get("chaotic", 0) / args.k
    print(f"\nSame comparison for the RAW published statistic "
          f"(max over burn-in), same rules:")
    print("  " + ", ".join(f"{g}: {c}" for g, c in
                           sorted(rtc.items(), key=lambda kv: -kv[1])))
    print(f"structured in raw top {args.k}: {raw_struct*100:.0f}%   "
          f"chaotic in raw top {args.k}: {raw_chaos*100:.0f}%")

    lines = ["# C10: held-out validation of the proposed fix", "",
             f"The statistic was chosen on twelve rules; this applies it "
             f"unchanged to {len(stat)} rules that played no part in choosing "
             f"it. Classification uses the pre-registered A4 criteria "
             f"(activity and density only, never the score).", "",
             f"| group | top {args.k} (repaired) | bottom {args.k} (repaired) | "
             f"top {args.k} (raw, as published) |", "|---|---|---|---|"]
    for g in ("complex", "coarsening", "chaotic", "frozen", "dead"):
        lines.append(f"| {g} | {tc.get(g,0)} | {bc.get(g,0)} | {rtc.get(g,0)} |")
    lines += ["", f"**Structured (complex or coarsening) in the top {args.k}: "
              f"{top_struct*100:.0f}% under the repaired statistic against "
              f"{raw_struct*100:.0f}% under the raw one. Chaotic in the top "
              f"{args.k}: {top_chaos*100:.0f}% against {raw_chaos*100:.0f}%.**",
              "", f"| rule | group | activity | density | repaired statistic |",
              "|---|---|---|---|---|"]
    for r in top:
        lines.append(f"| `{r}`{' (' + NAMED[r] + ')' if r in NAMED else ''} | "
                     f"{groups[r]} | {beh[r][1]:.4f} | {beh[r][0]:.3f} | "
                     f"{stat[r]:.2f} |")
    with open(os.path.join(RESULTS, "c10_blind_validation.md"), "w") as f:
        f.write("\n".join(lines) + "\n")

    if args.render:
        offsets = [0, 2, 8, 32]
        sel = top[:10]
        fig, axes = plt.subplots(len(sel), len(offsets),
                                 figsize=(1.5 * len(offsets), 1.35 * len(sel)))
        for i, rule in enumerate(sel):
            rng = np.random.default_rng(SEED)
            st = (rng.random((SIZE, SIZE)) < 0.5).astype(np.uint8)
            st = evolve_lifelike(st, BURNIN, rule)
            born, survive = parse_bs(rule)
            frames = {0: st.copy()}
            cur = st
            for t in range(1, max(offsets) + 1):
                cur = step_lifelike(cur, born, survive)
                if t in offsets:
                    frames[t] = cur.copy()
            for j, off in enumerate(offsets):
                ax = axes[i, j]
                ax.imshow(frames[off], cmap="binary", interpolation="nearest",
                          vmin=0, vmax=1)
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(f"+{off}", fontsize=8)
                if j == 0:
                    ax.set_ylabel(f"{rule}\n{groups[rule]}", fontsize=6)
        fig.suptitle("Top 10 held-out rules under the repaired statistic",
                     fontsize=10)
        fig.tight_layout(rect=(0, 0, 1, 0.96))
        fig.savefig(os.path.join(RESULTS, "fig_c10_top.png"), dpi=130)
        plt.close(fig)
    print("\nwrote c10_blind_validation.md")


if __name__ == "__main__":
    main()
