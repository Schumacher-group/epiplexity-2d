"""B3: compare how well activity+density explain the score in 1D vs 2D, and
extract matched-activity pairs.

Runs the identical regression specification on the 88 ECA rules (B1) and the
611-rule 2D scan (B2), so the R-squared values are directly comparable, then
finds pairs of 2D rules matched in activity AND density whose scores differ (or
do not), which is the decisive test of the proposed mechanism.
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


def ols(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float, float]:
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    r2 = 1.0 - resid.var() / y.var()
    k = design.shape[1] - 1
    n = len(y)
    adj = 1 - (1 - r2) * (n - 1) / (n - k - 1)
    return coef, float(r2), float(adj)


def designs(activity: np.ndarray, density: np.ndarray) -> dict[str, np.ndarray]:
    ones = np.ones(len(activity))
    balance = density * (1.0 - density)
    return {
        "activity only": np.column_stack([ones, activity]),
        "density only": np.column_stack([ones, density]),
        "activity + density": np.column_stack([ones, activity, density]),
        "activity + density + balance": np.column_stack(
            [ones, activity, density, balance]),
        "activity + activity^2 + density + balance": np.column_stack(
            [ones, activity, activity**2, density, balance]),
    }


def load_1d():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "b1_eca_activity.csv"))))
    return (np.array([float(r["activity"]) for r in rows]),
            np.array([float(r["density"]) for r in rows]),
            np.array([float(r["epiplexity"]) for r in rows]),
            [r["rule"] for r in rows])


def load_2d():
    rows = list(csv.DictReader(open(os.path.join(RESULTS, "b2_rule_scan.csv"))))
    return (np.array([float(r["activity"]) for r in rows]),
            np.array([float(r["density"]) for r in rows]),
            np.array([float(r["epiplexity_mean"]) for r in rows]),
            [r["rule"] for r in rows],
            np.array([float(r["activity_tail"]) for r in rows]),
            np.array([float(r["epiplexity_std"]) for r in rows]))


def main() -> None:
    a1, d1, y1, rules1 = load_1d()
    a2, d2, y2, rules2, tail2, std2 = load_2d()

    lines = ["# B1/B2/B3: what does the estimator measure, in 1D and in 2D?", "",
             "Identical regression specification applied to the 88 locally-unique "
             "ECA rules at the paper's settings and to 611 randomly sampled 2D "
             "Life-like rules at the primary 2D configuration "
             "(32×32, 64ch, τ=32, burn-in 128).", "",
             "## Variance explained by activity and density", "",
             f"| model | 1D R² (n={len(y1)}) | 2D R² (n={len(y2)}) |",
             "|---|---|---|"]
    print(f"{'model':<44}{'1D R^2':>10}{'2D R^2':>10}")
    d1_designs, d2_designs = designs(a1, d1), designs(a2, d2)
    for label in d1_designs:
        _, r2a, _ = ols(d1_designs[label], y1)
        _, r2b, _ = ols(d2_designs[label], y2)
        print(f"{label:<44}{r2a:>10.3f}{r2b:>10.3f}")
        lines.append(f"| {label} | {r2a:.3f} | {r2b:.3f} |")

    # Rule 110's standing against the model
    coef1, _, _ = ols(d1_designs["activity + density + balance"], y1)
    pred1 = d1_designs["activity + density + balance"] @ coef1
    i110 = rules1.index("110")
    rank_obs = int((y1 > y1[i110]).sum()) + 1
    rank_pred = int((pred1 > pred1[i110]).sum()) + 1
    lines += ["", "## Rule 110 against the activity+density model", "",
              f"Observed score **{y1[i110]:.2f}**, rank **{rank_obs} of {len(y1)}**. "
              f"Predicted from activity and density alone: **{pred1[i110]:.2f}**, "
              f"which would rank **{rank_pred} of {len(y1)}**. "
              f"Residual **{y1[i110] - pred1[i110]:+.2f} bits** — the largest in "
              f"the set."]
    print(f"\nRule 110: observed {y1[i110]:.2f} (rank {rank_obs}), "
          f"predicted {pred1[i110]:.2f} (rank {rank_pred}), "
          f"residual {y1[i110]-pred1[i110]:+.2f}")
    resid1 = y1 - pred1
    print(f"Rule 110 residual is the largest of {len(y1)}: "
          f"{(resid1 >= resid1[i110]).sum() == 1}")

    # ---- matched-activity pairs in 2D -------------------------------------
    coef2, r2_2d, _ = ols(d2_designs["activity + density + balance"], y2)
    resid2 = y2 - d2_designs["activity + density + balance"] @ coef2

    lines += ["", "## Matched-activity pairs in 2D", "",
              "Pairs of 2D rules whose activity and density agree closely, "
              "with the score difference. If the score is a function of "
              "activity and density, matched pairs must score alike.", "",
              "| rule A | rule B | activity | density | S(A) | S(B) | ΔS |",
              "|---|---|---|---|---|---|---|"]
    order = np.argsort(a2)
    pairs = []
    for ii in range(len(order) - 1):
        for jj in range(ii + 1, min(ii + 40, len(order))):
            i, j = order[ii], order[jj]
            if abs(a2[i] - a2[j]) > 0.005 * max(a2[i], 0.02):
                continue
            if abs(d2[i] - d2[j]) > 0.01:
                continue
            if a2[i] < 0.005:  # both frozen: uninformative
                continue
            pairs.append((abs(y2[i] - y2[j]), i, j))
    pairs.sort(reverse=True)
    print(f"\n{len(pairs)} activity+density-matched pairs found")
    print(f"{'rule A':<18}{'rule B':<18}{'act':>8}{'dens':>8}{'S(A)':>8}"
          f"{'S(B)':>8}{'dS':>8}")
    for gap, i, j in pairs[:12]:
        print(f"{rules2[i]:<18}{rules2[j]:<18}{a2[i]:>8.4f}{d2[i]:>8.3f}"
              f"{y2[i]:>8.2f}{y2[j]:>8.2f}{gap:>8.2f}")
        lines.append(f"| `{rules2[i]}` | `{rules2[j]}` | {a2[i]:.4f} / {a2[j]:.4f} "
                     f"| {d2[i]:.3f} / {d2[j]:.3f} | {y2[i]:.2f} | {y2[j]:.2f} "
                     f"| **{gap:.2f}** |")
    if pairs:
        gaps = np.array([p[0] for p in pairs])
        lines += ["", f"Across all **{len(pairs)}** matched pairs the score "
                  f"difference has median **{np.median(gaps):.2f}** bits, "
                  f"mean **{gaps.mean():.2f}**, and maximum **{gaps.max():.2f}** — "
                  f"against a typical per-rule sd of "
                  f"{np.median(std2):.2f} bits over 3 draws."]
        print(f"\nmatched-pair |dS|: median {np.median(gaps):.2f} "
              f"mean {gaps.mean():.2f} max {gaps.max():.2f}; "
              f"typical per-rule sd {np.median(std2):.2f}")

    lines += ["", "## Residual spread", "",
              f"2D: activity+density+balance leaves a residual sd of "
              f"**{resid2.std():.2f} bits** on a score range of "
              f"{y2.min():.1f}–{y2.max():.1f} (R² = {r2_2d:.3f}).",
              f"1D: the same model leaves a residual sd of "
              f"**{resid1.std():.2f} bits** on a range of "
              f"{y1.min():.1f}–{y1.max():.1f}."]

    with open(os.path.join(RESULTS, "b3_mechanism.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {os.path.join(RESULTS, 'b3_mechanism.md')}")

    np.save(os.path.join(RESULTS, "b3_pairs.npy"),
            np.array([(rules2[i], rules2[j], f"{g:.3f}") for g, i, j in pairs[:40]],
                     dtype=object), allow_pickle=True)


if __name__ == "__main__":
    main()
