"""B7: refit 1D and 2D under a COMMON specification and requote the residual.

Two problems with the headline "R^2 = 0.25 in 1D, 0.49 in 2D":

1. Rule 110's +44.68-bit residual was measured against the linear
   activity+density fit, which only reaches R^2 = 0.25, while B1's own table
   shows a quadratic term takes 1D to 0.522. The residual has to be quoted
   against the best available model.
2. The 1D relationship is visibly an inverted U in activity, while the 2D one
   is roughly log-linear -- so the two R^2 values may have been comparing
   different functional forms. Every specification below is fitted to BOTH.

The richest common specification is a cubic in activity plus density terms,
which nests the inverted U and (through log activity) the 2D shape.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(_HERE, "..", "results2d")
EPS = 1e-4


def ols(design, y):
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    r2 = 1.0 - resid.var() / y.var()
    n, k = len(y), design.shape[1] - 1
    return coef, float(r2), float(1 - (1 - r2) * (n - 1) / (n - k - 1)), resid


def specs(activity, density):
    ones = np.ones(len(activity))
    balance = density * (1.0 - density)
    log_activity = np.log10(np.maximum(activity, EPS))
    return {
        "activity + density (linear)":
            np.column_stack([ones, activity, density]),
        "+ balance":
            np.column_stack([ones, activity, density, balance]),
        "+ activity^2 (inverted U)":
            np.column_stack([ones, activity, activity**2, density, balance]),
        "+ activity^3":
            np.column_stack([ones, activity, activity**2, activity**3,
                             density, balance]),
        "log activity + density + balance":
            np.column_stack([ones, log_activity, density, balance]),
        "full: cubic activity + log activity + density + balance":
            np.column_stack([ones, activity, activity**2, activity**3,
                             log_activity, density, balance]),
    }


def main():
    r1 = list(csv.DictReader(open(os.path.join(RESULTS, "b1_eca_activity.csv"))))
    a1 = np.array([float(r["activity"]) for r in r1])
    d1 = np.array([float(r["density"]) for r in r1])
    y1 = np.array([float(r["epiplexity"]) for r in r1])
    rules1 = [r["rule"] for r in r1]

    r2 = list(csv.DictReader(open(os.path.join(RESULTS, "b2_rule_scan.csv"))))
    a2 = np.array([float(r["activity"]) for r in r2])
    d2 = np.array([float(r["density"]) for r in r2])
    y2 = np.array([float(r["epiplexity_mean"]) for r in r2])
    rules2 = [r["rule"] for r in r2]

    s1, s2 = specs(a1, d1), specs(a2, d2)
    i110 = rules1.index("110")

    lines = ["# B7: common specification, 1D and 2D", "",
             "Every specification fitted to BOTH dimensions, so the R² values "
             "compare like with like. 88 ECA rules; 611 sampled 2D Life-like "
             "rules. `balance` is density·(1−density); `log activity` is "
             "log₁₀(max(activity, 1e-4)).", "",
             "| specification | 1D R² | 1D adj R² | 2D R² | 2D adj R² | "
             "rule 110 residual (bits) |", "|---|---|---|---|---|---|"]
    print(f"{'specification':<52}{'1D R2':>8}{'2D R2':>8}{'r110 resid':>12}")
    best = None
    for label in s1:
        _, r2a, adja, resa = ols(s1[label], y1)
        _, r2b, adjb, _ = ols(s2[label], y2)
        res110 = resa[i110]
        print(f"{label:<52}{r2a:>8.3f}{r2b:>8.3f}{res110:>12.2f}")
        lines.append(f"| {label} | {r2a:.3f} | {adja:.3f} | {r2b:.3f} | "
                     f"{adjb:.3f} | **{res110:+.2f}** |")
        if best is None or adja > best[1]:
            best = (label, adja, resa, r2a)

    label, adja, resa, r2a = best
    order = np.argsort(-resa)
    rank_resid = int(np.where(order == i110)[0][0]) + 1
    lines += ["", f"## Rule 110 against the best-fitting 1D model", "",
              f"Best 1D specification by adjusted R²: **{label}** "
              f"(R² = {r2a:.3f}).", "",
              f"Rule 110's residual against it is **{resa[i110]:+.2f} bits**, "
              f"which is rank **{rank_resid} of 88** among positive residuals.",
              "", "| rank | rule | score | predicted | residual |",
              "|---|---|---|---|---|"]
    print(f"\nBest 1D spec: {label} (R2={r2a:.3f})")
    print(f"rule 110 residual {resa[i110]:+.2f}, rank {rank_resid} of 88")
    print(f"\n{'rank':>5}{'rule':>6}{'score':>9}{'predicted':>11}{'residual':>10}")
    for k, i in enumerate(order[:8], start=1):
        pred = y1[i] - resa[i]
        print(f"{k:>5}{rules1[i]:>6}{y1[i]:>9.2f}{pred:>11.2f}{resa[i]:>10.2f}")
        lines.append(f"| {k} | {rules1[i]} | {y1[i]:.2f} | {pred:.2f} | "
                     f"{resa[i]:+.2f} |")

    # Same for 2D under the same best spec, for the unifying claim.
    _, r2b, _, resb = ols(s2[label], y2)
    order2 = np.argsort(-resb)
    lines += ["", f"## Largest positive residuals in 2D under the same "
              f"specification (R² = {r2b:.3f})", "",
              "| rank | rule | score | predicted | residual |", "|---|---|---|---|---|"]
    print(f"\n2D top residuals under the same spec (R2={r2b:.3f}):")
    named = {"B3/S23": "Life", "B35678/S5678": "Diamoeba", "B234/S": "Serviettes",
             "B3678/S34678": "Day & Night", "B36/S23": "HighLife",
             "B3/S45678": "Coral", "B2/S": "Seeds"}
    for k, i in enumerate(order2[:10], start=1):
        tag = named.get(rules2[i], "")
        pred = y2[i] - resb[i]
        print(f"{k:>5} {rules2[i]:<16}{tag:<12}{y2[i]:>7.2f}{pred:>9.2f}{resb[i]:>8.2f}")
        lines.append(f"| {k} | `{rules2[i]}` {tag} | {y2[i]:.2f} | {pred:.2f} | "
                     f"{resb[i]:+.2f} |")
    # Where do the named 2D rules rank by residual?
    lines += ["", "### Residual rank of the named 2D reference rules", "",
              "| rule | residual | rank of 611 |", "|---|---|---|"]
    print("\nnamed 2D rules by residual rank:")
    for rule, tag in named.items():
        if rule not in rules2:
            continue
        i = rules2.index(rule)
        rank = int(np.where(order2 == i)[0][0]) + 1
        print(f"  {tag:<12}{resb[i]:>8.2f}  rank {rank}/611")
        lines.append(f"| {tag} `{rule}` | {resb[i]:+.2f} | {rank} / 611 |")

    with open(os.path.join(RESULTS, "b7_common_spec.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {os.path.join(RESULTS, 'b7_common_spec.md')}")


if __name__ == "__main__":
    main()
