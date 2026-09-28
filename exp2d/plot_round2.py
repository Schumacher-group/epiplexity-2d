"""Round-two figures: tau sweep, static-texture control, finite-size law,
criticality-vs-score, and the headline ranking bar chart.

Each function is independent and skips silently if its CSV is absent, so this
can be run repeatedly as results land.
"""

from __future__ import annotations

import csv
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups2 import GROUP_COLOR, GROUP_ORDER, group_of

RESULTS = os.path.join(_HERE, "..", "results2d")


def _read(name: str) -> list[dict] | None:
    path = os.path.join(RESULTS, name)
    if not os.path.exists(path):
        print(f"skip: {name} not found")
        return None
    return list(csv.DictReader(open(path)))


def short(rule_name: str) -> str:
    return rule_name.split(" (")[0]


def fig_tau_sweep() -> None:
    files = [("scores_2d_32c64.csv", 8), ("a1_32c64_tau16.csv", 16),
             ("a1_32c64_tau32.csv", 32)]
    series: dict[str, dict[int, tuple[float, float]]] = {}
    for fname, tau in files:
        rows = _read(fname)
        if rows is None:
            continue
        for r in rows:
            if int(r["burnin"]) != 128:
                continue
            series.setdefault(r["rule_name"], {})[tau] = (
                float(r["epiplexity_mean"]), float(r["epiplexity_std"]))
    if not series:
        return
    fig, ax = plt.subplots(figsize=(7.2, 5.0))
    for rule_name, by_tau in series.items():
        taus = sorted(by_tau)
        if len(taus) < 2:
            continue
        means = [by_tau[t][0] for t in taus]
        errs = [by_tau[t][1] for t in taus]
        color = GROUP_COLOR.get(group_of(rule_name), "#999999")
        ax.errorbar(taus, means, yerr=errs, marker="o", ms=4, lw=1.4, capsize=3,
                    color=color, alpha=0.9)
        ax.annotate(short(rule_name), (taus[-1], means[-1]), xytext=(5, 0),
                    textcoords="offset points", fontsize=8, color=color,
                    va="center")
    ax.set_xscale("log", base=2)
    ax.set_xticks([8, 16, 32])
    ax.set_xticklabels(["8", "16", "32"])
    ax.set_xlim(7, 46)
    ax.set_xlabel(r"target window $\tau$")
    ax.set_ylabel(r"epiplexity $S^\phi$ (bits)")
    ax.set_title("A1: score vs $\\tau$ (32×32, 64ch, burn-in 128)", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=GROUP_COLOR[g], label=g) for g in GROUP_ORDER]
    ax.legend(handles=handles, fontsize=8, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_a1_tau_sweep.png"), dpi=150)
    plt.close(fig)
    print("wrote fig_a1_tau_sweep.png")


def fig_ranking(csv_name: str = "a1_32c64_tau32.csv", burnins=(128, 1000)) -> None:
    rows = _read(csv_name)
    if rows is None:
        return
    fig, axes = plt.subplots(1, len(burnins), figsize=(6.4 * len(burnins), 4.6),
                             squeeze=False)
    for k, burnin in enumerate(burnins):
        sub = [r for r in rows if int(r["burnin"]) == burnin]
        sub = [r for r in sub if r["epiplexity_mean"] not in ("", None)]
        sub.sort(key=lambda r: -float(r["epiplexity_mean"]))
        ax = axes[0, k]
        names = [short(r["rule_name"]) for r in sub]
        means = [float(r["epiplexity_mean"]) for r in sub]
        errs = [float(r["epiplexity_std"]) for r in sub]
        colors = [GROUP_COLOR.get(group_of(r["rule_name"]), "#999") for r in sub]
        bars = ax.bar(range(len(sub)), means, yerr=errs, color=colors, capsize=2,
                      error_kw={"lw": 0.9})
        for i, r in enumerate(sub):
            if r["rule_name"].startswith("Life "):
                bars[i].set_edgecolor("black")
                bars[i].set_linewidth(2.0)
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(names, rotation=55, ha="right", fontsize=8)
        ax.set_ylabel(r"epiplexity $S^\phi$ (bits)")
        ax.set_title(f"burn-in {burnin}", fontsize=10)
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=GROUP_COLOR[g], label=g) for g in GROUP_ORDER]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=8,
               frameon=False, title="observed behaviour (32×32, p=0.5)",
               title_fontsize=8, bbox_to_anchor=(0.5, -0.012))
    fig.suptitle("Reservoir epiplexity, 2D Life-like rules "
                 "(32×32, 64ch, τ=32, 10 draws; Life outlined)", fontsize=12)
    fig.tight_layout(rect=(0, 0.10, 1, 0.95))
    fig.savefig(os.path.join(RESULTS, "fig_a1_ranking_tau32.png"), dpi=150)
    plt.close(fig)
    print("wrote fig_a1_ranking_tau32.png")


def fig_static() -> None:
    rows = _read("a3_static_textures.csv")
    if rows is None:
        return
    live = _read("a1_32c64_tau32.csv") or []
    refs = {}
    for r in live:
        if int(r["burnin"]) in (128, 1000):
            refs[(r["rule_name"], int(r["burnin"]))] = float(r["epiplexity_mean"])

    rows.sort(key=lambda r: -float(r["epiplexity_mean"]))
    kind_color = {"lifted": "#7b4173", "control": "#9a9a9a",
                  "ising": "#4878a8", "grf": "#5aa06a"}
    fig, ax = plt.subplots(figsize=(9.5, 5.0))
    means = [float(r["epiplexity_mean"]) for r in rows]
    errs = [float(r["epiplexity_std"]) for r in rows]
    colors = [kind_color[r["kind"]] for r in rows]
    ax.bar(range(len(rows)), means, yerr=errs, color=colors, capsize=2,
           error_kw={"lw": 0.9})
    ax.set_xticks(range(len(rows)))
    ax.set_xticklabels([r["ensemble"] for r in rows], rotation=55, ha="right",
                       fontsize=8)
    ax.set_ylabel(r"epiplexity $S^\phi$ (bits)")

    for label, key, color in [
        ("Life, burn-in 128 (live dynamics)", ("Life (B3/S23)", 128), "#c23b22"),
        ("Day & Night, burn-in 1000 (live)", ("DayNight (B3678/S34678)", 1000),
         "#e07b39"),
    ]:
        if key in refs:
            ax.axhline(refs[key], ls="--", lw=1.4, color=color, label=label)
    ax.legend(fontsize=8, frameon=False)
    handles = [Patch(color=c, label=k) for k, c in kind_color.items()]
    ax.legend(handles=handles + ax.get_legend_handles_labels()[0], fontsize=8,
              frameon=False, loc="upper right")
    ax.set_title("A3: static ensembles (target = state repeated τ=32 times)\n"
                 "vs live-dynamics references", fontsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_a3_static.png"), dpi=150)
    plt.close(fig)
    print("wrote fig_a3_static.png")


def fig_finite_size() -> None:
    rows = _read("a6_finite_size.csv")
    if rows is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    by_rule: dict[str, list[dict]] = {}
    for r in rows:
        by_rule.setdefault(r["rule_name"], []).append(r)
    for rule_name, series in by_rule.items():
        series.sort(key=lambda r: int(r["size"]))
        group = group_of(rule_name)
        if group == "dead":
            continue
        color = GROUP_COLOR.get(group, "#999")
        sizes = [int(r["size"]) for r in series]
        fracs = [float(r["area_fraction"]) for r in series]
        means = [float(r["epiplexity_mean"]) for r in series]
        errs = [float(r["epiplexity_std"]) for r in series]
        for ax, xs in ((axes[0], sizes), (axes[1], fracs)):
            ax.errorbar(xs, means, yerr=errs, marker="o", ms=4, lw=1.3,
                        capsize=2, color=color, alpha=0.9)
        axes[0].annotate(short(rule_name), (sizes[-1], means[-1]), xytext=(4, 0),
                         textcoords="offset points", fontsize=7.5, color=color,
                         va="center")
    axes[0].set_xlabel("board size L")
    axes[1].set_xlabel("observer-patch area fraction $(5/L)^2$")
    axes[1].set_xscale("log")
    for ax in axes:
        ax.set_ylabel(r"epiplexity $S^\phi$ (bits)")
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=GROUP_COLOR[g], label=g)
               for g in GROUP_ORDER if g != "dead"]
    axes[0].legend(handles=handles, fontsize=8, frameon=False)
    fig.suptitle("A6: finite-size law (64ch, τ=32, burn-in 128)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(RESULTS, "fig_a6_finite_size.png"), dpi=150)
    plt.close(fig)
    print("wrote fig_a6_finite_size.png")


def fig_criticality() -> None:
    rows = _read("a2_criticality.csv")
    if rows is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))
    chis = np.array([float(r["chi_mean"]) for r in rows])
    default = np.array([float(r["score_default_mean"]) for r in rows])
    renorm = np.array([float(r["score_renorm_mean"]) for r in rows])
    colors = [GROUP_COLOR.get(group_of(r["rule_name"]), "#999") for r in rows]

    axes[0].scatter(chis, default, c=colors, s=28, alpha=0.85)
    finite = np.isfinite(chis) & np.isfinite(default)
    if finite.sum() > 2:
        rho = np.corrcoef(chis[finite], default[finite])[0, 1]
        axes[0].set_title(f"χ vs score (Pearson r = {rho:.2f})", fontsize=10)
    axes[0].axvline(1.0, ls="--", lw=1, color="grey")
    axes[0].set_xlabel("measured χ on the rule's own states (gain = 1)")
    axes[0].set_ylabel(r"epiplexity $S^\phi$ (bits)")

    lim = [min(default.min(), renorm.min()) - 1, max(default.max(), renorm.max()) + 1]
    axes[1].plot(lim, lim, ls="--", lw=1, color="grey")
    axes[1].scatter(default, renorm, c=colors, s=28, alpha=0.85)
    axes[1].set_xlabel("score, default reservoir (gain = 1)")
    axes[1].set_ylabel("score, gain renormalised to χ = 1")
    axes[1].set_title("ranking before vs after renormalisation", fontsize=10)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    handles = [Patch(color=GROUP_COLOR[g], label=g) for g in GROUP_ORDER]
    axes[0].legend(handles=handles, fontsize=8, frameon=False)
    fig.suptitle("A2: per-rule criticality", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(os.path.join(RESULTS, "fig_a2_criticality.png"), dpi=150)
    plt.close(fig)
    print("wrote fig_a2_criticality.png")


if __name__ == "__main__":
    fig_tau_sweep()
    fig_ranking()
    fig_static()
    fig_finite_size()
    fig_criticality()


def fig_posterior(prefix: str = "a5_primary") -> None:
    """Forest plot of the Life-vs-best-of-class contrasts from the A5 model."""
    import arviz as az

    path = os.path.join(RESULTS, f"{prefix}_posterior.nc")
    if not os.path.exists(path):
        print(f"skip: {prefix}_posterior.nc not found")
        return
    import sys as _sys
    _sys.path.insert(0, _HERE)
    from a5_model import _hdi, load_draws

    idata = az.from_netcdf(path)
    data = load_draws("a5_draws.csv", only_config="32x32_c64")
    post = idata.posterior
    classes, rules, burnins = data["classes"], data["rules"], data["burnins"]
    ci = post["class_effect"].values.reshape(-1, len(classes))
    be = post["burnin_effect"].values.reshape(-1, len(classes), len(burnins))
    re = post["rule_effect"].values.reshape(-1, len(rules))
    rbe = post["rule_burnin_effect"].values.reshape(-1, len(rules), len(burnins))
    ic = {c: i for i, c in enumerate(classes)}
    life = rules.index("Life (B3/S23)")
    rule_class = data["rule_to_class"]

    others = [c for c in ("chaotic", "coarsening", "frozen") if c in ic]
    fig, ax = plt.subplots(figsize=(8.2, 5.4))
    ypos, labels, colors = [], [], []
    y = 0
    for b_i, b in enumerate(burnins):
        life_mu = (ci[:, ic["complex"]] + re[:, life]
                   + be[:, ic["complex"], b_i] + rbe[:, life, b_i])
        for other in others:
            members = [i for i in range(len(rules)) if rule_class[i] == ic[other]]
            other_mu = np.stack(
                [ci[:, ic[other]] + re[:, m] + be[:, ic[other], b_i] + rbe[:, m, b_i]
                 for m in members], axis=1).max(axis=1)
            diff = life_mu - other_mu
            lo, hi = _hdi(diff)
            color = GROUP_COLOR[other]
            ax.plot([lo, hi], [y, y], lw=2.4, color=color, solid_capstyle="round")
            ax.plot([diff.mean()], [y], "o", ms=6, color=color,
                    markeredgecolor="white", markeredgewidth=1.0)
            ypos.append(y)
            labels.append(f"burn-in {b}   vs best {other}")
            colors.append(color)
            y -= 1
        y -= 0.6

    ax.axvline(0, ls="--", lw=1.2, color="#444")
    ax.set_yticks(ypos)
    ax.set_yticklabels(labels, fontsize=8.5)
    for tick, color in zip(ax.get_yticklabels(), colors):
        tick.set_color(color)
    ax.set_xlabel("Life − best rule of class  (bits; posterior mean and 94% HDI)")
    ax.set_title("A5: Life against the best rule of each behavioural class\n"
                 "32×32, 64ch, τ=32, 100 draws, hierarchical model", fontsize=11)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.text(0.015, 0.02, "Life loses  ←", transform=ax.transAxes, fontsize=8.5,
            color="#666")
    ax.text(0.985, 0.02, "→  Life wins", transform=ax.transAxes, fontsize=8.5,
            color="#666", ha="right")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, "fig_a5_posterior.png"), dpi=150)
    plt.close(fig)
    print("wrote fig_a5_posterior.png")
