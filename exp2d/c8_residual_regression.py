"""C8: is the residual an activity penalty wearing different clothes?

The residual runs 0.17-0.23 for chaos, 0.067-0.077 for complex, 0.013-0.031 for
coarsening -- an ordering that is monotone in activity (Serviettes 0.74, Life
0.05, Diamoeba 0.016). If activity explains most of the residual, then
"weighting by explained variance" is just "penalising activity", which is both
less interesting and more obviously ad hoc.

Regresses residual on activity and density across the 611-rule scan, and asks
the decisive question: does the residual carry information about the SCORE that
activity and density do not?
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

RESULTS = os.path.join(_HERE, "..", "results2d")
EPS = 1e-4


def ols(X, y):
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ coef
    return coef, float(1 - r.var() / y.var()), r


def main():
    # b2 has activity/density/score for 611 rules but no residual; c7/a1 have
    # residuals. Use the 12 reference rules' residuals plus the held-out scan.
    scan = {r["rule"]: r for r in csv.DictReader(
        open(os.path.join(RESULTS, "b2_rule_scan.csv")))}
    path = os.path.join(RESULTS, "c7_weighted_scan.csv")
    if not os.path.exists(path):
        print("c7_weighted_scan.csv not present yet"); return
    rows = [r for r in csv.DictReader(open(path)) if int(r["burnin"]) == 128]
    rows = [r for r in rows if r["rule"] in scan]
    print(f"{len(rows)} rules with residual + activity/density at burn-in 128\n")

    act = np.array([float(scan[r["rule"]]["activity"]) for r in rows])
    den = np.array([float(scan[r["rule"]]["density"]) for r in rows])
    resid = np.array([float(r["residual_mean"]) for r in rows])
    score = np.array([float(r["epiplexity_mean"]) for r in rows])
    ones = np.ones(len(rows))
    bal = den * (1 - den)
    lga = np.log10(np.maximum(act, EPS))

    print("=== 1. How much of the RESIDUAL do activity and density explain? ===")
    specs = {
        "activity": np.column_stack([ones, act]),
        "activity + density": np.column_stack([ones, act, den]),
        "activity + density + balance": np.column_stack([ones, act, den, bal]),
        "cubic activity + log activity + density + balance":
            np.column_stack([ones, act, act**2, act**3, lga, den, bal]),
    }
    for label, X in specs.items():
        _, r2, _ = ols(X, resid)
        print(f"  {label:<52} R^2 = {r2:.3f}")
    Xbest = specs["cubic activity + log activity + density + balance"]
    _, r2_best, resid_resid = ols(Xbest, resid)
    print(f"\n  Pearson r(activity, residual) = {np.corrcoef(act, resid)[0,1]:+.3f}")

    print("\n=== 2. The decisive test: does the residual add anything to the "
          "SCORE model that activity and density do not? ===")
    _, r2_ad, _ = ols(Xbest, score)
    Xplus = np.column_stack([Xbest, resid])
    _, r2_adr, _ = ols(Xplus, score)
    # And with only the part of the residual that activity/density cannot explain
    Xorth = np.column_stack([Xbest, resid_resid])
    _, r2_orth, _ = ols(Xorth, score)
    print(f"  score ~ activity+density terms                : R^2 = {r2_ad:.3f}")
    print(f"  score ~ ... + residual                        : R^2 = {r2_adr:.3f} "
          f"(+{r2_adr-r2_ad:.3f})")
    print(f"  score ~ ... + residual ORTHOGONALISED to them  : R^2 = {r2_orth:.3f} "
          f"(+{r2_orth-r2_ad:.3f})")

    print("\n=== 3. Does the WEIGHTED score differ from an activity-penalised "
          "score? ===")
    weighted = np.array([float(r["weighted_mean"]) for r in rows])
    # Best achievable activity-only penalty, fitted to imitate the weighting
    _, r2_imit, _ = ols(np.column_stack([Xbest, score]), weighted)
    print(f"  weighted ~ score + activity/density terms      : R^2 = {r2_imit:.3f}")
    print(f"  (if ~1.0, the weighting IS an activity penalty)")

    lines = ["# C8: is the residual an activity penalty in disguise?", "",
             f"{len(rows)} held-out 2D rules at burn-in 128.", "",
             "## Variance of the residual explained by activity and density", "",
             "| model | R² |", "|---|---|"]
    for label, X in specs.items():
        _, r2, _ = ols(X, resid)
        lines.append(f"| {label} | {r2:.3f} |")
    lines += ["", f"Pearson r(activity, residual) = "
              f"{np.corrcoef(act, resid)[0,1]:+.3f}.", "",
              "## Does the residual add information about the score?", "",
              "| model for the score | R² |", "|---|---|",
              f"| activity + density terms | {r2_ad:.3f} |",
              f"| + residual | {r2_adr:.3f} |",
              f"| + residual orthogonalised to activity/density | {r2_orth:.3f} |",
              "", "## Is the weighted score imitable by an activity penalty?", "",
              f"| weighted ~ score + activity/density terms | R² = {r2_imit:.3f} |",
              "|---|---|"]
    with open(os.path.join(RESULTS, "c8_residual_regression.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote c8_residual_regression.md")


if __name__ == "__main__":
    main()
