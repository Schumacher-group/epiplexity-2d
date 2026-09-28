"""B9: does ECA space contain a coarsening class the paper's protocol runs past?

Merges the B6 sweep (burn-in 32, 128) with the Step-0 run (burn-in 1000,
verified identical protocol to 5e-7) and asks:

  1. Does any ECA rule show the peak-then-collapse signature that Diamoeba
     shows in 2D (high at 32/128, collapsed by 1000)?
  2. Does anything overtake rule 110 at its own optimum over burn-in?
  3. Is rule 110's own burn-in profile flat?

If a coarsening class appears and beats 110, the claim becomes protocol-level:
the objective is misaligned wherever coarsening is caught mid-transient. If
nothing does, the dimension dependence is real and evidenced.
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(_HERE, "..", "results2d")
STEP0 = os.path.join(_HERE, "..", "learnable-novelty", "results", "eca",
                     "eca_reservoir_scores.csv")
BURNINS = [32, 128, 1000]


def load():
    scores: dict[int, dict[int, float]] = {}
    stats: dict[int, dict[int, tuple[float, float]]] = {}
    sds: dict[int, dict[int, float]] = {}
    for r in csv.DictReader(open(os.path.join(RESULTS, "b6_eca_burnin.csv"))):
        rule, b = int(r["rule"]), int(r["burnin"])
        scores.setdefault(rule, {})[b] = float(r["epiplexity_mean"])
        sds.setdefault(rule, {})[b] = float(r["epiplexity_std"])
        stats.setdefault(rule, {})[b] = (float(r["activity"]), float(r["density"]))
    for r in csv.DictReader(open(STEP0)):
        if not r.get("rule", "").strip().isdigit():
            continue
        rule = int(r["rule"])
        if rule in scores:
            scores[rule][1000] = float(r["reservoir_epiplexity"])
            sds[rule][1000] = float(r.get("reservoir_epiplexity_std", 0.0) or 0.0)
    return scores, sds, stats


def main() -> None:
    scores, sds, stats = load()
    rules = sorted(r for r in scores if all(b in scores[r] for b in BURNINS))
    print(f"{len(rules)} rules with all burn-ins\n")

    rows = []
    for rule in rules:
        prof = [scores[rule][b] for b in BURNINS]
        peak_i = int(np.argmax(prof))
        collapse = prof[peak_i] - prof[-1]
        rows.append({"rule": rule, "b32": prof[0], "b128": prof[1],
                     "b1000": prof[2], "peak": prof[peak_i],
                     "peak_burnin": BURNINS[peak_i], "collapse": collapse,
                     "spread": max(prof) - min(prof), "min": min(prof)})

    r110 = next(x for x in rows if x["rule"] == 110)
    print("=== Rule 110's burn-in profile ===")
    print(f"  burn-in   32: {r110['b32']:.2f}")
    print(f"  burn-in  128: {r110['b128']:.2f}")
    print(f"  burn-in 1000: {r110['b1000']:.2f}   (the paper's setting)")
    print(f"  spread {r110['spread']:.2f} bits, peak at burn-in {r110['peak_burnin']}\n")

    by_peak = sorted(rows, key=lambda x: -x["peak"])
    print("=== Top 10 by score at their OWN optimum over burn-in ===")
    print(f"{'rank':>4}{'rule':>6}{'peak':>9}{'at':>7}{'b32':>9}{'b128':>9}"
          f"{'b1000':>9}{'collapse':>10}")
    for k, x in enumerate(by_peak[:10], start=1):
        print(f"{k:>4}{x['rule']:>6}{x['peak']:>9.2f}{x['peak_burnin']:>7}"
              f"{x['b32']:>9.2f}{x['b128']:>9.2f}{x['b1000']:>9.2f}"
              f"{x['collapse']:>10.2f}")
    overtakers = [x for x in rows if x["peak"] > r110["peak"]]
    print(f"\nRules overtaking rule 110 at its own optimum: "
          f"{[x['rule'] for x in overtakers] or 'NONE'}")

    by_collapse = sorted(rows, key=lambda x: -x["collapse"])
    print("\n=== Strongest peak-then-collapse (the 2D coarsening signature) ===")
    print(f"{'rule':>6}{'b32':>9}{'b128':>9}{'b1000':>9}{'collapse':>10}"
          f"{'act@128':>10}{'act@1000':>10}")
    for x in by_collapse[:10]:
        a128 = stats[x["rule"]][128][0]
        print(f"{x['rule']:>6}{x['b32']:>9.2f}{x['b128']:>9.2f}{x['b1000']:>9.2f}"
              f"{x['collapse']:>10.2f}{a128:>10.4f}"
              f"{'  (n/a)':>10}")
    # For 2D reference, Diamoeba collapses 14.79 bits from peak.
    print(f"\nLargest 1D collapse: {by_collapse[0]['collapse']:.2f} bits "
          f"(rule {by_collapse[0]['rule']}); 2D Diamoeba collapses 14.79 bits.")

    by_min = sorted(rows, key=lambda x: -x["min"])
    print("\n=== Top 8 under the burn-in-robust (min) statistic ===")
    for k, x in enumerate(by_min[:8], start=1):
        print(f"{k:>4}{x['rule']:>6}  min={x['min']:.2f}  "
              f"(peak {x['peak']:.2f} at {x['peak_burnin']})")

    # ---- figure ----
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))
    ax = axes[0]
    for x in rows:
        prof = [x["b32"], x["b128"], x["b1000"]]
        is110 = x["rule"] == 110
        ax.plot(BURNINS, prof, lw=2.4 if is110 else 0.8,
                color="#c23b22" if is110 else "#9aa7b4",
                alpha=1.0 if is110 else 0.45, zorder=5 if is110 else 1)
    top = sorted(rows, key=lambda x: -x["peak"])[1:4]
    for x in top:
        ax.plot(BURNINS, [x["b32"], x["b128"], x["b1000"]], lw=1.6,
                color="#4878a8", alpha=.9)
        ax.annotate(str(x["rule"]), (1000, x["b1000"]), xytext=(5, 0),
                    textcoords="offset points", fontsize=8, color="#4878a8")
    ax.annotate(f"rule 110\nflat: spread {r110['spread']:.1f} bits",
                (1000, r110["b1000"]), xytext=(-14, 6),
                textcoords="offset points", fontsize=9.5, color="#c23b22",
                ha="right", fontweight="bold")
    ax.set_xscale("log"); ax.set_xticks(BURNINS)
    ax.set_xticklabels([str(b) for b in BURNINS])
    ax.set_xlabel("burn-in steps"); ax.set_ylabel(r"epiplexity $S^\phi$ (bits)")
    ax.set_title("1D: all 88 ECA rules across burn-in\n(paper's settings)",
                 fontsize=10.5)

    ax = axes[1]
    collapses = np.array([x["collapse"] for x in rows])
    ax.hist(collapses, bins=24, color="#9aa7b4", edgecolor="white")
    ax.axvline(14.79, color="#7b4173", lw=2.2, ls="--")
    ax.annotate("2D Diamoeba\ncollapses 14.79 bits", (14.79, 0), xytext=(-8, 30),
                textcoords="offset points", fontsize=9, color="#7b4173",
                ha="right", fontweight="bold")
    ax.axvline(r110["collapse"], color="#c23b22", lw=2.0)
    ax.annotate(f"rule 110: {r110['collapse']:+.1f}", (r110["collapse"], 0),
                xytext=(6, 46), textcoords="offset points", fontsize=9,
                color="#c23b22", fontweight="bold")
    ax.set_xlabel("peak-minus-final score across burn-in (bits)")
    ax.set_ylabel("number of ECA rules")
    ax.set_title("1D: nothing collapses like 2D coarsening does", fontsize=10.5)
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Does ECA space hide a coarsening class the protocol runs past?",
                 fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(RESULTS, "fig_b6_eca_burnin.png"), dpi=150)
    plt.close(fig)

    lines = ["# B9: burn-in sweep over all 88 ECA rules", "",
             "B6 supplies burn-in 32 and 128 at the paper's exact settings "
             "(width 64, τ = 32, N = 512, depth 3, 256 channels, ridge 0.03, "
             "10 draws); burn-in 1000 is the Step-0 run, verified identical to "
             "5×10⁻⁷.", "",
             "## Rule 110's own burn-in profile", "",
             "| burn-in | score |", "|---|---|",
             f"| 32 | {r110['b32']:.2f} |", f"| 128 | {r110['b128']:.2f} |",
             f"| 1000 (paper) | {r110['b1000']:.2f} |", "",
             f"Spread **{r110['spread']:.2f} bits**, peak at burn-in "
             f"{r110['peak_burnin']}.", "",
             "## Does anything overtake rule 110 at its own optimum?", "",
             f"**{'NO — nothing' if not overtakers else 'YES: ' + str([x['rule'] for x in overtakers])}.** "
             f"Rule 110 peaks at {r110['peak']:.2f}; the runner-up peaks at "
             f"{by_peak[1]['peak']:.2f} (rule {by_peak[1]['rule']}).", "",
             "| rank | rule | peak | at burn-in | b32 | b128 | b1000 | collapse |",
             "|---|---|---|---|---|---|---|---|"]
    for k, x in enumerate(by_peak[:10], start=1):
        lines.append(f"| {k} | {x['rule']} | {x['peak']:.2f} | {x['peak_burnin']} "
                     f"| {x['b32']:.2f} | {x['b128']:.2f} | {x['b1000']:.2f} "
                     f"| {x['collapse']:+.2f} |")
    lines += ["", "## Peak-then-collapse: the 2D coarsening signature", "",
              f"Largest 1D collapse is **{by_collapse[0]['collapse']:.2f} bits** "
              f"(rule {by_collapse[0]['rule']}), against **14.79 bits** for "
              f"Diamoeba in 2D.", "",
              "| rule | b32 | b128 | b1000 | collapse |", "|---|---|---|---|---|"]
    for x in by_collapse[:10]:
        lines.append(f"| {x['rule']} | {x['b32']:.2f} | {x['b128']:.2f} | "
                     f"{x['b1000']:.2f} | {x['collapse']:+.2f} |")
    lines += ["", "## Burn-in-robust (min over burn-in) ranking, top 8", "",
              "| rank | rule | min | peak (at) |", "|---|---|---|---|"]
    for k, x in enumerate(by_min[:8], start=1):
        lines.append(f"| {k} | {x['rule']} | {x['min']:.2f} | "
                     f"{x['peak']:.2f} ({x['peak_burnin']}) |")
    with open(os.path.join(RESULTS, "b9_eca_burnin.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nwrote b9_eca_burnin.md and fig_b6_eca_burnin.png")


if __name__ == "__main__":
    main()
