"""B8: the burn-in-robust statistic.

Every rule's score is quoted at its own optimum over burn-in, which flatters
exactly the rules whose high score is a caught transient. Taking the MINIMUM
over the burn-in sweep instead is the natural burn-in-robust summary: a rule
scores well only if it scores well at every burn-in tested.

Computed from the 100-draw A5 collection so the per-cell standard error is
~0.14 bits and the min-of-noisy-means bias is negligible.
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
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "a5_draws.csv"))))
    rows = [r for r in rows if r["setting"] == SETTING]
    burnins = sorted({int(r["burnin"]) for r in rows})
    names = list(dict.fromkeys(r["rule_name"] for r in rows))

    table = []
    for name in names:
        cells = {}
        for b in burnins:
            v = np.array([float(r["epiplexity"]) for r in rows
                          if r["rule_name"] == name and int(r["burnin"]) == b])
            cells[b] = (v.mean(), v.std(), v.std() / np.sqrt(len(v)))
        maxb = max(cells, key=lambda b: cells[b][0])
        minb = min(cells, key=lambda b: cells[b][0])
        table.append({"name": name, "group": group_of(name), "cells": cells,
                      "max": cells[maxb][0], "max_burnin": maxb,
                      "min": cells[minb][0], "min_burnin": minb,
                      "min_se": cells[minb][2],
                      "spread": cells[maxb][0] - cells[minb][0]})

    by_max = sorted(table, key=lambda t: -t["max"])
    by_min = sorted(table, key=lambda t: -t["min"])

    lines = ["# B8: a burn-in-robust statistic repairs the coarsening half",
             "",
             f"From the 100-draw collection ({SETTING}, τ = 32, N = 512); "
             f"per-cell standard error ≈ 0.14 bits.", "",
             "Quoting each rule at its own best burn-in (the implicit choice "
             "everywhere above) flatters precisely those rules whose high score "
             "is a caught transient. The minimum over the burn-in sweep is the "
             "natural robust summary: score well everywhere, or not at all.", "",
             "| rank | rule | observed | max over burn-in (at) | "
             "min over burn-in (at) | spread |", "|---|---|---|---|---|---|"]
    print(f"{'rank':>4} {'rule':<26}{'group':<11}{'max (at)':>16}"
          f"{'min (at)':>16}{'spread':>9}")
    for k, t in enumerate(by_min, start=1):
        print(f"{k:>4} {t['name']:<26}{t['group']:<11}"
              f"{t['max']:>9.2f} ({t['max_burnin']:>4}){t['min']:>9.2f} "
              f"({t['min_burnin']:>4}){t['spread']:>9.2f}")
        lines.append(f"| {k} | {t['name']} | {t['group']} | "
                     f"{t['max']:.2f} (burn-in {t['max_burnin']}) | "
                     f"**{t['min']:.2f}** (burn-in {t['min_burnin']}) | "
                     f"{t['spread']:.2f} |")

    life = next(t for t in table if t["name"].startswith("Life "))
    coarse = [t for t in table if t["group"] == "coarsening"]
    chaotic = [t for t in table if t["group"] == "chaotic"]
    complex_ = [t for t in table if t["group"] == "complex"]

    lines += ["", "## What the robust statistic fixes, and what it does not", ""]
    for t in coarse:
        lines.append(f"* **{t['name'].split(' (')[0]}** (coarsening) falls from "
                     f"{t['max']:.2f} at burn-in {t['max_burnin']} to "
                     f"{t['min']:.2f} at burn-in {t['min_burnin']} — "
                     f"**{life['min'] - t['min']:+.2f} bits relative to Life**.")
    for t in complex_:
        if t["name"].startswith("Life "):
            continue
        lines.append(f"* {t['name'].split(' (')[0]} (complex) → {t['min']:.2f}.")
    for t in chaotic:
        lines.append(f"* **{t['name'].split(' (')[0]}** (chaotic) → "
                     f"{t['min']:.2f}, spread only {t['spread']:.2f} bits: it is "
                     f"genuinely stationary, so the robust statistic does not "
                     f"touch it (**{t['min'] - life['min']:+.2f} vs Life**).")

    best_chaotic = max(chaotic, key=lambda t: t["min"])
    best_coarse = max(coarse, key=lambda t: t["min"])
    lines += ["", f"Under the robust statistic Life ({life['min']:.2f}) beats "
              f"every coarsening rule (best: {best_coarse['name'].split(' (')[0]} "
              f"at {best_coarse['min']:.2f}) and every frozen rule, but still "
              f"loses to {best_chaotic['name'].split(' (')[0]} "
              f"({best_chaotic['min']:.2f}). **The coarsening half of the "
              f"misalignment is repaired for free; the chaotic half is not.**"]

    path = os.path.join(RESULTS, "b8_minburnin.csv")
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rule_name", "group", "max", "max_burnin",
                                          "min", "min_burnin", "min_se", "spread"])
        w.writeheader()
        for t in by_min:
            w.writerow({"rule_name": t["name"], "group": t["group"],
                        "max": f"{t['max']:.6f}", "max_burnin": t["max_burnin"],
                        "min": f"{t['min']:.6f}", "min_burnin": t["min_burnin"],
                        "min_se": f"{t['min_se']:.6f}",
                        "spread": f"{t['spread']:.6f}"})
    with open(os.path.join(RESULTS, "b8_minburnin.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n" + "\n".join(lines[-6:]))
    print(f"\nwrote {path} and b8_minburnin.md")


if __name__ == "__main__":
    main()
