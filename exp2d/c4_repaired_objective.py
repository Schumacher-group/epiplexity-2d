"""C4: the two repairs combined.

Two separate failure modes were identified:

  * COARSENING is over-rewarded because its high score is a caught transient.
    Repair: take the MINIMUM over a burn-in sweep rather than each rule's own
    optimum (B8).
  * STATIONARY CHAOS is over-rewarded because the spectral log-volume charges
    for the readout's WEIGHTS, not for whether the readout predicts anything.
    Chaos fills many independent readout directions while explaining almost no
    variance. Repair: weight the score by the variance actually explained,
    S * (1 - residual), where `residual` is the mean squared readout residual
    the estimator already computes and discards.

The tau extension (C1) ruled out the horizon-slope candidate for the second
term: chaos does not saturate with tau, it climbs FASTER than Life
(dS/dlog2 tau: Seeds 31.9, Serviettes 31.6, Life 27.1), because each extra
horizon of a chaotic system is a fresh independent readout direction.

Computed from the 100-draw collection so both statistics are well resolved.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups2 import group_of

RESULTS = os.path.join(_HERE, "..", "results2d")
SETTING = "32x32_c64"


def main() -> None:
    rows = [r for r in csv.DictReader(open(os.path.join(RESULTS, "a5_draws.csv")))
            if r["setting"] == SETTING]
    burnins = sorted({int(r["burnin"]) for r in rows})
    names = list(dict.fromkeys(r["rule_name"] for r in rows))

    table = []
    for name in names:
        raw, weighted, residuals = {}, {}, {}
        for b in burnins:
            sel = [r for r in rows
                   if r["rule_name"] == name and int(r["burnin"]) == b]
            s = np.array([float(r["epiplexity"]) for r in sel])
            res = np.array([float(r["residual"]) for r in sel])
            raw[b] = s.mean()
            residuals[b] = res.mean()
            weighted[b] = (s * (1.0 - res)).mean()
        table.append({
            "name": name, "group": group_of(name),
            "raw_max": max(raw.values()), "raw_min": min(raw.values()),
            "w_max": max(weighted.values()), "w_min": min(weighted.values()),
            "w_min_burnin": min(weighted, key=lambda b: weighted[b]),
            "res_at_128": residuals[128],
        })

    def show(key, title):
        print(f"\n=== {title} ===")
        for i, t in enumerate(sorted(table, key=lambda x: -x[key]), 1):
            print(f"{i:>3}. {t['name']:<26}{t['group']:<12}{t[key]:>8.2f}")

    show("raw_max", "As published: raw score at each rule's own best burn-in")
    show("w_min", "REPAIRED: variance-weighted score, minimum over burn-in")

    life = next(t for t in table if t["name"].startswith("Life "))
    others = [t for t in table if t is not life and t["group"] != "dead"]
    beats = [t for t in others if t["w_min"] > life["w_min"]]
    print(f"\nRules above Life under the repaired objective: "
          f"{[t['name'].split(' (')[0] for t in beats] or 'NONE'}")

    lines = ["# C4: the repaired objective", "",
             "Two independent repairs, each targeting one half of the "
             "misalignment:", "",
             "1. **Minimum over the burn-in sweep** instead of each rule's own "
             "optimum — removes the coarsening advantage, which is a caught "
             "transient (§10g).",
             "2. **Variance weighting**, `S · (1 − residual)` — removes the "
             "chaotic advantage. The spectral log-volume charges for the "
             "readout's weights and ignores whether the readout predicts "
             "anything; chaos fills many independent readout directions while "
             "explaining almost no variance (residual 0.227 for Serviettes and "
             "0.165 for Seeds, against 0.067 for Life). The residual is already "
             "computed by the estimator and discarded.", "",
             "Both are computed from the 100-draw collection "
             f"({SETTING}, τ = 32, N = 512).", "",
             "| rule | observed | as published (raw, best burn-in) | "
             "**repaired (weighted, min burn-in)** |", "|---|---|---|---|"]
    for t in sorted(table, key=lambda x: -x["w_min"]):
        lines.append(f"| {t['name']} | {t['group']} | {t['raw_max']:.2f} | "
                     f"**{t['w_min']:.2f}** |")
    lines += ["", "## Outcome", "",
              f"Under the repaired objective the ordering is "
              f"{' > '.join(t['name'].split(' (')[0] for t in sorted(table, key=lambda x: -x['w_min'])[:6])} …",
              "", f"Rules scoring above Life: "
              f"**{', '.join(t['name'].split(' (')[0] for t in beats) if beats else 'none'}**.",
              "", "| rule | mean squared readout residual at burn-in 128 |",
              "|---|---|"]
    for t in sorted(table, key=lambda x: -x["res_at_128"]):
        lines.append(f"| {t['name']} ({t['group']}) | {t['res_at_128']:.4f} |")

    path = os.path.join(RESULTS, "c4_repaired_objective.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule_name", "group", "raw_max",
                                          "raw_min", "weighted_max",
                                          "weighted_min", "weighted_min_burnin",
                                          "residual_at_128"])
        w.writeheader()
        for t in sorted(table, key=lambda x: -x["w_min"]):
            w.writerow({"rule_name": t["name"], "group": t["group"],
                        "raw_max": f"{t['raw_max']:.6f}",
                        "raw_min": f"{t['raw_min']:.6f}",
                        "weighted_max": f"{t['w_max']:.6f}",
                        "weighted_min": f"{t['w_min']:.6f}",
                        "weighted_min_burnin": t["w_min_burnin"],
                        "residual_at_128": f"{t['res_at_128']:.6f}"})
    with open(os.path.join(RESULTS, "c4_repaired_objective.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {path} and c4_repaired_objective.md")


if __name__ == "__main__":
    main()
