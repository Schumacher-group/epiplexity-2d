"""Pass-condition checks and outcome determination.

1. Step 0: parse the repo's results/eca CSV and check rule 110 ranks first.
2. Step 5: per (setting, burnin), compare Life against the best ordered rule
   and the best chaotic rule, with the pre-registered outcome logic:
     outcome 1 (transfer): Life > every ordered and every chaotic rule with
       non-overlapping error bars (mean +/- std over the 10 draws)
     outcome 2 (receptive-field failure): ordered at the bottom, chaotic at or
       above Life
     outcome 3 (no separation): compressed / unordered
Also emits markdown score tables.
"""

from __future__ import annotations

import csv
import glob
import os
import sys
from collections import defaultdict

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups import OBSERVED_GROUP
from plot_scores import load, short_name

RESULTS = os.path.join(_HERE, "..", "results2d")
ECA_RESULTS = os.path.join(_HERE, "..", "learnable-novelty", "results", "eca")


def check_eca_regression() -> None:
    paths = sorted(glob.glob(os.path.join(ECA_RESULTS, "*.csv")))
    if not paths:
        print("STEP 0: no ECA csv found yet")
        return
    with open(paths[-1]) as f:
        rows = [r for r in csv.DictReader(f) if r.get("rule", "").strip().isdigit()]
    rows.sort(key=lambda r: -float(r["reservoir_epiplexity"]))
    top = [(r["rule"], float(r["reservoir_epiplexity"])) for r in rows[:6]]
    print(f"STEP 0 ({os.path.basename(paths[-1])}): top rules:", top)
    verdict = "PASS" if rows[0]["rule"] == "110" else "FAIL"
    print(f"STEP 0 pass condition (rule 110 first over {len(rows)} rules): {verdict}")


def outcome_table(csv_name: str = "scores_2d.csv") -> None:
    rows = load(csv_name)
    by_cfg = defaultdict(list)
    for r in rows:
        by_cfg[(r["setting"], r["burnin"])].append(r)

    print("\n| setting | burn-in | Life | best complex | best chaotic | best ordered | outcome check |")
    print("|---|---|---|---|---|---|---|")
    for (setting, burnin) in sorted(by_cfg):
        sub = by_cfg[(setting, burnin)]
        def grp(g):
            return [r for r in sub if OBSERVED_GROUP[r["rule_name"]] == g]
        life = next(r for r in sub if r["rule_name"].startswith("Life "))
        best = {g: max(grp(g), key=lambda r: r["epiplexity_mean"]) for g in
                ("complex", "chaotic", "ordered")}
        lm, ls = life["epiplexity_mean"], life["epiplexity_std"]
        checks = []
        for g in ("chaotic", "ordered"):
            b = best[g]
            sep = lm - ls > b["epiplexity_mean"] + b["epiplexity_std"]
            above = lm > b["epiplexity_mean"]
            checks.append(f"{g}: {'SEP' if sep else ('above' if above else 'BELOW')}")
        fmt = lambda r: f"{short_name(r['rule_name'])} {r['epiplexity_mean']:.2f}±{r['epiplexity_std']:.2f}"
        print(f"| {setting} | {burnin} | {lm:.2f}±{ls:.2f} | {fmt(best['complex'])} | "
              f"{fmt(best['chaotic'])} | {fmt(best['ordered'])} | {'; '.join(checks)} |")


def full_table(csv_name: str = "scores_2d.csv") -> None:
    rows = load(csv_name)
    settings = sorted({r["setting"] for r in rows})
    burnins = sorted({r["burnin"] for r in rows})
    for setting in settings:
        print(f"\n### {setting}")
        header = "| rule | observed | " + " | ".join(f"burn-in {b}" for b in burnins) + " |"
        print(header)
        print("|" + "---|" * (len(burnins) + 2))
        for rule_name, g in OBSERVED_GROUP.items():
            cells = []
            for b in burnins:
                r = next((x for x in rows if x["setting"] == setting
                          and x["burnin"] == b and x["rule_name"] == rule_name), None)
                cells.append(f"{r['epiplexity_mean']:.2f} ± {r['epiplexity_std']:.2f}" if r else "—")
            print(f"| {rule_name} | {g} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    check_eca_regression()
    name = sys.argv[1] if len(sys.argv) > 1 else "scores_2d.csv"
    if os.path.exists(os.path.join(RESULTS, name)):
        outcome_table(name)
        full_table(name)
