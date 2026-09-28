"""B1: is the 1D ranking also explained by activity and density?

The mechanism proposed in round two -- the score tracks the amplitude of
linearly predictable change -- is a property of a per-site readout predicting a
tau-step future through a fixed local reservoir. That architecture is identical
in 1D. If activity and density explain most of the variance in the published
ECA scores, the critique stops being about a failed 2D transfer and becomes a
statement about what the estimator measures anywhere.

Measures mean activity (fraction of cells changing per step) and mean density
for all 88 locally-unique ECA rules at the paper's exact settings (width 64
ring, Bernoulli(1/2) init, 1000 burn-in steps, measured over the tau = 32
scoring window, 512 samples), then regresses the published scores on them.
"""

from __future__ import annotations

import csv
import os
import sys

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from systems.eca import evolve_eca_np  # noqa: E402

sys.path.insert(0, os.path.join(_REPO_SRC))
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location(
    "eca_experiment", os.path.join(_REPO_SRC, "eca.py"))

SEED = 0
WIDTH = 64
BURNIN = 1000
TAU = 32
NUM_SAMPLES = 512
RESULTS = os.path.join(_HERE, "..", "results2d")
ECA_SCORES = os.path.join(_HERE, "..", "learnable-novelty", "results", "eca",
                          "eca_reservoir_scores.csv")


def activity_density(rule: int, seed: int = SEED) -> tuple[float, float]:
    """Mean per-step activity and density over the tau-step scoring window."""
    rng = np.random.default_rng(seed)
    state = rng.integers(0, 2, size=(NUM_SAMPLES, WIDTH), dtype=np.uint8)
    state = evolve_eca_np(state, BURNIN, rule)
    densities, changes = [float(state.mean())], []
    for _ in range(TAU):
        nxt = evolve_eca_np(state, 1, rule)
        changes.append(float((nxt != state).mean()))
        densities.append(float(nxt.mean()))
        state = nxt
    return float(np.mean(changes)), float(np.mean(densities))


def ols(design: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares fit with an intercept column already in `design`."""
    coef, *_ = np.linalg.lstsq(design, y, rcond=None)
    resid = y - design @ coef
    r_squared = 1.0 - resid.var() / y.var()
    return coef, float(r_squared)


def main() -> None:
    with open(ECA_SCORES) as f:
        score_rows = [r for r in csv.DictReader(f)
                      if r.get("rule", "").strip().isdigit()]
    scores = {int(r["rule"]): float(r["reservoir_epiplexity"]) for r in score_rows}
    print(f"loaded {len(scores)} published ECA scores")

    records = []
    for rule in sorted(scores):
        activity, density = activity_density(rule)
        records.append({"rule": rule, "activity": activity, "density": density,
                        "epiplexity": scores[rule]})
        print(f"rule {rule:>3}: activity={activity:.4f} density={density:.4f} "
              f"S={scores[rule]:.3f}", flush=True)

    os.makedirs(RESULTS, exist_ok=True)
    path = os.path.join(RESULTS, "b1_eca_activity.csv")
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    activity = np.array([r["activity"] for r in records])
    density = np.array([r["density"] for r in records])
    y = np.array([r["epiplexity"] for r in records])
    n = len(y)
    ones = np.ones(n)
    # Density enters as a symmetric "distance from empty/full" term too: a rule
    # at density 0 or 1 has nothing to predict either way.
    balance = density * (1.0 - density)

    models = {
        "activity only": np.column_stack([ones, activity]),
        "density only": np.column_stack([ones, density]),
        "activity + density": np.column_stack([ones, activity, density]),
        "activity + density + balance": np.column_stack(
            [ones, activity, density, balance]),
        "activity + activity^2 + density + balance": np.column_stack(
            [ones, activity, activity**2, density, balance]),
    }
    print("\n=== Regression of the published 1D scores on behavioural statistics ===")
    print(f"{'model':<44}{'R^2':>8}{'adj R^2':>10}")
    lines = ["# B1: do activity and density explain the 1D ECA ranking?", "",
             f"{n} locally-unique ECA rules, paper settings "
             f"(width {WIDTH}, burn-in {BURNIN}, tau = {TAU}, N = {NUM_SAMPLES}).",
             "", "| model | R² | adjusted R² |", "|---|---|---|"]
    for label, design in models.items():
        _, r2 = ols(design, y)
        k = design.shape[1] - 1
        adj = 1 - (1 - r2) * (n - 1) / (n - k - 1)
        print(f"{label:<44}{r2:>8.3f}{adj:>10.3f}")
        lines.append(f"| {label} | {r2:.3f} | {adj:.3f} |")

    coef, r2 = ols(models["activity + density + balance"], y)
    print(f"\nbest model coefficients: intercept={coef[0]:.2f} "
          f"activity={coef[1]:.2f} density={coef[2]:.2f} balance={coef[3]:.2f}")

    order = np.argsort(-y)
    resid = y - models["activity + density + balance"] @ coef
    lines += ["", "### Largest positive residuals (score higher than "
              "activity/density predict)", "",
              "| rule | score | predicted | residual | activity | density |",
              "|---|---|---|---|---|---|"]
    print("\nTop 8 rules by score, with the activity+density prediction:")
    print(f"{'rule':>5}{'score':>9}{'predicted':>11}{'residual':>10}"
          f"{'activity':>10}{'density':>9}")
    for i in order[:8]:
        r = records[i]
        print(f"{r['rule']:>5}{y[i]:>9.2f}{y[i]-resid[i]:>11.2f}{resid[i]:>10.2f}"
              f"{activity[i]:>10.4f}{density[i]:>9.4f}")
    for i in np.argsort(-resid)[:8]:
        r = records[i]
        lines.append(f"| {r['rule']} | {y[i]:.2f} | {y[i]-resid[i]:.2f} | "
                     f"{resid[i]:+.2f} | {activity[i]:.4f} | {density[i]:.4f} |")

    rule110 = next(i for i, r in enumerate(records) if r["rule"] == 110)
    pred110 = y[rule110] - resid[rule110]
    pred_rank = int((( models["activity + density + balance"] @ coef) > pred110).sum()) + 1
    print(f"\nRule 110: score {y[rule110]:.2f} (rank 1 of {n}); "
          f"activity/density predicts {pred110:.2f}, "
          f"which ranks {pred_rank} of {n}; residual {resid[rule110]:+.2f}")
    lines += ["", f"**Rule 110**: observed score {y[rule110]:.2f} (rank 1 of {n}). "
              f"The activity+density model predicts {pred110:.2f}, which would rank "
              f"**{pred_rank} of {n}**; residual {resid[rule110]:+.2f}.",
              "", f"Pearson r(activity, score) = "
              f"{np.corrcoef(activity, y)[0, 1]:.3f}; "
              f"r(density, score) = {np.corrcoef(density, y)[0, 1]:.3f}; "
              f"r(balance, score) = {np.corrcoef(balance, y)[0, 1]:.3f}."]

    with open(os.path.join(RESULTS, "b1_eca_regression.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote {path} and b1_eca_regression.md")


if __name__ == "__main__":
    main()
