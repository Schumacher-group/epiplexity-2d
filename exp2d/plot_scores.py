"""Figures for the 2D scoring sweep.

Fig A (per setting x burn-in): Figure-2-style bar chart — epiplexity per rule,
sorted, coloured by OBSERVED behavioural group, error bars = std over 10 draws.
Fig B: score vs burn-in per rule (the burn-in sweep as a first-class result),
one panel per dimension setting.
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups import GROUP_COLOR, GROUP_ORDER, OBSERVED_GROUP

RESULTS = os.path.join(_HERE, "..", "results2d")


def load(csv_name: str = "scores_2d.csv") -> list[dict]:
    with open(os.path.join(RESULTS, csv_name)) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["epiplexity_mean"] = float(r["epiplexity_mean"])
        r["epiplexity_std"] = float(r["epiplexity_std"])
        r["burnin"] = int(r["burnin"])
    return rows


def short_name(rule_name: str) -> str:
    return rule_name.split(" (")[0]


def bar_charts(rows: list[dict], tag: str = "") -> None:
    settings = sorted({r["setting"] for r in rows})
    burnins = sorted({r["burnin"] for r in rows})
    fig, axes = plt.subplots(
        len(settings), len(burnins),
        figsize=(3.4 * len(burnins), 3.1 * len(settings)),
        squeeze=False,
    )
    for i, setting in enumerate(settings):
        for j, burnin in enumerate(burnins):
            sub = [r for r in rows if r["setting"] == setting and r["burnin"] == burnin]
            sub.sort(key=lambda r: -r["epiplexity_mean"])
            names = [short_name(r["rule_name"]) for r in sub]
            means = [r["epiplexity_mean"] for r in sub]
            stds = [r["epiplexity_std"] for r in sub]
            colors = [GROUP_COLOR[OBSERVED_GROUP[r["rule_name"]]] for r in sub]
            ax = axes[i, j]
            ax.bar(range(len(sub)), means, yerr=stds, color=colors, capsize=2,
                   error_kw={"lw": 0.8})
            ax.set_xticks(range(len(sub)))
            ax.set_xticklabels(names, rotation=60, ha="right", fontsize=7)
            ax.set_title(f"{setting}, burn-in {burnin}", fontsize=9)
            if j == 0:
                ax.set_ylabel("epiplexity $S^\\phi$ (bits)")
            ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=GROUP_COLOR[g], label=g) for g in GROUP_ORDER]
    fig.legend(handles=handles, loc="upper right", ncol=4, fontsize=8,
               title="observed behaviour (this configuration)", title_fontsize=8)
    fig.suptitle("Reservoir epiplexity of Life-like rules (10 draws, mean ± std)",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out = os.path.join(RESULTS, f"bars_2d{tag}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


def burnin_sweep(rows: list[dict], tag: str = "") -> None:
    settings = sorted({r["setting"] for r in rows})
    fig, axes = plt.subplots(1, len(settings), figsize=(5.2 * len(settings), 4.0),
                             squeeze=False)
    by_rule: dict = defaultdict(list)
    for r in rows:
        by_rule[(r["setting"], r["rule_name"])].append(r)
    for k, setting in enumerate(settings):
        ax = axes[0, k]
        for rule_name in OBSERVED_GROUP:
            series = sorted(by_rule[(setting, rule_name)], key=lambda r: r["burnin"])
            if not series:
                continue
            x = [r["burnin"] for r in series]
            y = [r["epiplexity_mean"] for r in series]
            e = [r["epiplexity_std"] for r in series]
            color = GROUP_COLOR[OBSERVED_GROUP[rule_name]]
            ax.errorbar(x, y, yerr=e, label=short_name(rule_name), color=color,
                        marker="o", ms=3.5, lw=1.3, capsize=2, alpha=0.9)
            ax.annotate(short_name(rule_name), (x[-1], y[-1]), xytext=(4, 0),
                        textcoords="offset points", fontsize=7, color=color,
                        va="center")
        ax.set_xscale("symlog", linthresh=32)
        ax.set_xticks([0, 32, 128, 1000])
        ax.set_xticklabels(["0", "32", "128", "1000"])
        ax.set_xlabel("burn-in steps")
        ax.set_ylabel("epiplexity $S^\\phi$ (bits)")
        ax.set_title(setting, fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Score vs burn-in (colour = observed behaviour)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out = os.path.join(RESULTS, f"burnin_sweep_2d{tag}.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print("wrote", out)


if __name__ == "__main__":
    csv_name = sys.argv[1] if len(sys.argv) > 1 else "scores_2d.csv"
    tag = sys.argv[2] if len(sys.argv) > 2 else ""
    rows = load(csv_name)
    bar_charts(rows, tag)
    burnin_sweep(rows, tag)
