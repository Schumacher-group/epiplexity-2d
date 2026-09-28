"""C6: the peak-versus-collapse joint distribution, with matched n.

The claim -- in 1D high scorers never collapse, in 2D the top scorer is a
collapse -- is about the SHAPE of the joint distribution of peak score and
collapse. Previously it compared 88 complete ECA rules against 12 hand-picked
2D rules. This uses the 200-rule 2D burn-in scan (C2) so both clouds are
populations rather than selections.

Burn-in sets are matched: {0, 32, 128, 1000} in both dimensions, using the
width-64 burn-in-0 run (C3) to complete the 1D side.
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
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

RESULTS = os.path.join(_HERE, "..", "results2d")
STEP0 = os.path.join(_HERE, "..", "learnable-novelty", "results", "eca",
                     "eca_reservoir_scores.csv")


def load_1d(with_b0: bool) -> dict[int, dict[int, float]]:
    prof: dict[int, dict[int, float]] = {}
    for r in csv.DictReader(open(os.path.join(RESULTS, "b6_eca_burnin.csv"))):
        prof.setdefault(int(r["rule"]), {})[int(r["burnin"])] = \
            float(r["epiplexity_mean"])
    for r in csv.DictReader(open(STEP0)):
        if r.get("rule", "").strip().isdigit() and int(r["rule"]) in prof:
            prof[int(r["rule"])][1000] = float(r["reservoir_epiplexity"])
    b0 = os.path.join(RESULTS, "c3_eca_w64_b0.csv")
    if with_b0 and os.path.exists(b0):
        for r in csv.DictReader(open(b0)):
            if int(r["rule"]) in prof:
                prof[int(r["rule"])][0] = float(r["epiplexity_mean"])
    return prof


def load_2d() -> dict[str, dict[int, float]]:
    prof: dict[str, dict[int, float]] = {}
    for r in csv.DictReader(open(os.path.join(RESULTS, "c2_2d_burnin_scan.csv"))):
        prof.setdefault(r["rule"], {})[int(r["burnin"])] = \
            float(r["epiplexity_mean"])
    return prof


def stats(profile: dict[int, float], burnins: list[int]):
    v = [profile[b] for b in burnins if b in profile]
    if len(v) < len(burnins):
        return None
    peak = max(v)
    return peak, peak - v[-1], peak - min(v)


def main() -> None:
    p1 = load_1d(with_b0=True)
    p2 = load_2d()
    # Collapse is measured over POST-TRANSIENT burn-ins in both dimensions.
    # Including burn-in 0 conflates "settles from a random soup" with the
    # coarsening transient of interest: with it, 1D median collapse is 9.76
    # simply because many rules peak on the soup itself. The burn-in sets are
    # matched either way; {32, 128, 1000} is the one that measures the thing.
    burnins = [32, 128, 1000]
    print(f"burn-ins used (both dimensions): {burnins}; "
          f"1D {len(p1)} rules, 2D {len(p2)} rules")

    d1 = {r: stats(v, burnins) for r, v in p1.items()}
    d1 = {r: v for r, v in d1.items() if v}
    d2 = {r: stats(v, burnins) for r, v in p2.items()}
    d2 = {r: v for r, v in d2.items() if v}

    # Sensitivity: the same statistics with burn-in 0 included.
    alt1 = {r: v for r, v in ((r, stats(v, [0] + burnins))
                              for r, v in p1.items()) if v}
    alt2 = {r: v for r, v in ((r, stats(v, [0] + burnins))
                              for r, v in p2.items()) if v}
    for nm, d in (("1D", alt1), ("2D", alt2)):
        pk = np.array([v[0] for v in d.values()])
        col = np.array([v[1] for v in d.values()])
        th = np.quantile(pk, 0.9)
        top = [(c, q) for c, q in zip(col, pk) if q >= th]
        print(f"  [with burn-in 0] {nm}: median collapse "
              f"{np.median(col):.2f}, top-decile collapsing >25%: "
              f"{np.mean([c > 0.25 * q for c, q in top])*100:.0f}%")

    named = {"B3/S23": "Life", "B35678/S5678": "Diamoeba", "B234/S": "Serviettes",
             "B3678/S34678": "Day & Night", "B3/S45678": "Coral", "B2/S": "Seeds"}

    fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.2), sharey=False)
    for ax, data, title, marker in (
        (axes[0], d1, f"1D: {len(d1)} ECA rules (complete set)", "o"),
        (axes[1], d2, f"2D: {len(d2)} Life-like rules (sample)", "o")):
        col = np.array([v[1] for v in data.values()])
        pk = np.array([v[0] for v in data.values()])
        ax.scatter(col, pk, s=28, c="#9aa7b4", alpha=.7, marker=marker,
                   edgecolor="white", linewidth=.4)
        ax.set_xlabel("collapse: peak − score at burn-in 1000 (bits)")
        ax.set_ylabel(r"peak epiplexity $S^\phi$ (bits)")
        ax.set_title(title, fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)
        # top-decile guide
        thresh = np.quantile(pk, 0.9)
        ax.axhline(thresh, ls=":", lw=1.2, color="#c23b22", alpha=.8)
        top = [(c, p) for c, p in zip(col, pk) if p >= thresh]
        frac = np.mean([c > 0.25 * p for c, p in top])
        ax.text(0.98, 0.04,
                f"top decile by peak (above dotted line):\n"
                f"{frac*100:.0f}% collapse by >25% of their peak",
                transform=ax.transAxes, fontsize=9, ha="right", color="#c23b22")

    i110 = list(d1).index(110)
    c110, p110 = d1[110][1], d1[110][0]
    axes[0].scatter([c110], [p110], s=170, c="#c23b22", zorder=6,
                    edgecolor="white", linewidth=1.4)
    axes[0].annotate("rule 110", (c110, p110), xytext=(12, -2),
                     textcoords="offset points", fontsize=10, color="#c23b22",
                     fontweight="bold")
    for rule, label in named.items():
        if rule not in d2:
            continue
        pkv, colv, _ = d2[rule]
        colour = "#7b4173" if label in ("Diamoeba", "Coral") else (
            "#e8a33d" if label in ("Serviettes", "Seeds") else "#c23b22")
        axes[1].scatter([colv], [pkv], s=150, c=colour, zorder=6,
                        edgecolor="white", linewidth=1.3)
        axes[1].annotate(label, (colv, pkv), xytext=(8, 4),
                         textcoords="offset points", fontsize=9.5,
                         color=colour, fontweight="bold")
    fig.suptitle("Peak score against collapse, matched populations and burn-ins "
                 "{32, 128, 1000}", fontsize=12.5)
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    fig.savefig(os.path.join(RESULTS, "fig_c6_joint.png"), dpi=150)
    plt.close(fig)

    # quantitative version of the claim
    lines = ["# C6: peak-versus-collapse, matched populations", "",
             f"1D: {len(d1)} ECA rules (the complete locally-unique set), "
             f"10 draws. 2D: {len(d2)} sampled Life-like rules, 3 draws. "
             f"Burn-ins {burnins} in both dimensions.", "",
             "| | 1D | 2D |", "|---|---|---|"]
    for label, fn in [
        ("rules", lambda d: f"{len(d)}"),
        ("median peak (bits)", lambda d: f"{np.median([v[0] for v in d.values()]):.2f}"),
        ("median collapse (bits)", lambda d: f"{np.median([v[1] for v in d.values()]):.2f}"),
    ]:
        lines.append(f"| {label} | {fn(d1)} | {fn(d2)} |")
    for name, d in (("1D", d1), ("2D", d2)):
        pk = np.array([v[0] for v in d.values()])
        col = np.array([v[1] for v in d.values()])
        thresh = np.quantile(pk, 0.9)
        top = [(c, p) for c, p in zip(col, pk) if p >= thresh]
        frac = np.mean([c > 0.25 * p for c, p in top])
        rho = np.corrcoef(col, pk)[0, 1]
        lines.append(f"| top-decile rules collapsing >25% of peak ({name}) | "
                     f"{frac*100:.0f}% | |" if name == "1D" else
                     f"| top-decile rules collapsing >25% of peak ({name}) | | "
                     f"{frac*100:.0f}% |")
        print(f"{name}: median peak {np.median(pk):.2f}, median collapse "
              f"{np.median(col):.2f}, corr(collapse, peak) {rho:+.3f}, "
              f"top-decile collapsing >25%: {frac*100:.0f}%")
    with open(os.path.join(RESULTS, "c6_joint.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\nwrote fig_c6_joint.png and c6_joint.md")


if __name__ == "__main__":
    main()
