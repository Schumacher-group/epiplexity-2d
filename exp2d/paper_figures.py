"""Main-text figures for paper_draft/epiplexity_2d_paper_skeleton_v2.md.

Every panel is drawn from CSVs already in results2d/ (and the Step-0 1D run in
learnable-novelty/results/eca/); nothing here re-runs the estimator. The only
computation beyond plotting is Fig 4b, which classifies the top-20 rules under
each statistic by the score-blind A4 criteria (CA rollouts only, as in C10).

    Fig 1  replication: (a) 88-rule 1D ranking, (b) ring width 64 vs 63
    Fig 2  2D ordering: (a) 12 reference rules at burn-in 128, 100 draws,
           (b) burn-in sweep, 100 draws
    Fig 3  rejected explanations: (a) score vs activity, 1D and 2D,
           (b) static ensembles
    Fig 4  mechanism and closed repair: (a) score vs tau at 256 channels,
           (b) top-20 composition on 200 held-out rules under four statistics

Output: paper_draft/figures/fig{1..4}.{png,pdf}
"""

from __future__ import annotations

import csv
import os
import sys
from collections import defaultdict

import matplotlib
import matplotlib.patches

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from observed_groups2 import GROUP_COLOR, GROUP_ORDER, _classify, group_of

# The authors' own class table, copied verbatim from
# learnable-novelty/src/plot/eca.py (WOLFRAM_CLASS); importing it pulls in torch.
WOLFRAM_CLASS = {
    1: 2, 2: 2, 3: 2, 9: 2, 15: 2, 25: 2, 43: 2, 73: 2, 142: 2, 154: 2, 170: 2,
    22: 3, 30: 3, 45: 3, 105: 3, 150: 3,
    41: 4, 54: 4, 106: 4, 110: 4,
}

RESULTS = os.path.join(_HERE, "..", "results2d")
STEP0 = os.path.join(_HERE, "..", "learnable-novelty", "results", "eca",
                     "eca_reservoir_scores.csv")
OUT = os.path.join(_HERE, "..", "paper_draft", "figures")

WOLFRAM_COLOR = {2: "#2e67a5", 3: "#d86b1f", 4: "#b3413b"}
WOLFRAM_LABEL = {2: "Class II", 3: "Class III", 4: "Class IV"}
UNCLASSIFIED = "#c3c8ce"
ARTIFACT = "#222222"
YLABEL = r"estimated epiplexity $S^\phi$ (bits)"

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.bbox": "tight", "savefig.dpi": 200,
})


def _read(path: str) -> list[dict]:
    return list(csv.DictReader(open(path)))


def short(rule_name: str) -> str:
    return {"DayNight": "Day & Night"}.get(rule_name.split(" (")[0],
                                           rule_name.split(" (")[0])


def panel_label(ax, letter: str, x: float = -0.09, y: float = 1.04) -> None:
    ax.text(x, y, letter, transform=ax.transAxes, fontsize=12,
            fontweight="bold", va="bottom", ha="left")


def save(fig, name: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"))
    plt.close(fig)
    print(f"wrote {name}.png/.pdf")


# ---------------------------------------------------------------- Figure 1 ----

def fig1() -> None:
    w64 = {int(r["rule"]): (float(r["reservoir_epiplexity"]),
                            float(r["reservoir_epiplexity_std"]))
           for r in _read(STEP0)}
    w63 = {int(r["rule"]): float(r["epiplexity_mean"])
           for r in _read(os.path.join(RESULTS, "c3_eca_w63.csv"))
           if int(r["burnin"]) == 1000}

    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 3.9),
                                 gridspec_kw={"width_ratios": [2.5, 1]})

    order = sorted(w64, key=lambda r: (-w64[r][0], r))
    means = [w64[r][0] for r in order]
    errs = [w64[r][1] for r in order]
    colors = [WOLFRAM_COLOR[WOLFRAM_CLASS[r]] if r in WOLFRAM_CLASS
              else UNCLASSIFIED for r in order]
    x = np.arange(len(order))
    ax.bar(x, means, yerr=errs, color=colors, width=0.8,
           error_kw={"lw": 0.6, "capsize": 0})
    ax.set_xlim(-1, len(order))
    ax.set_xticks([])
    ax.set_xlabel(f"all {len(order)} locally-unique ECA rules, ranked "
                  "(width 64, burn-in 1000, as published)")
    ax.set_ylabel(YLABEL)
    for rule in (110, 25):
        i = order.index(rule)
        ax.annotate(f"rule {rule}: {w64[rule][0]:.2f}", (i + 0.5, w64[rule][0]),
                    xytext=(4, -2), textcoords="offset points", ha="left",
                    va="top", fontsize=7.5)
    zeros = [order.index(r) for r in (60, 90)]
    for i in zeros:
        ax.annotate("", (i, 0.3), xytext=(np.mean(zeros), 7),
                    arrowprops={"arrowstyle": "-|>", "lw": 0.7,
                                "color": ARTIFACT})
    ax.text(np.mean(zeros), 7.5, "rules 60, 90:\nexactly 0.00",
            ha="center", va="bottom", fontsize=7.5, color=ARTIFACT)
    handles = [Patch(color=WOLFRAM_COLOR[c], label=WOLFRAM_LABEL[c])
               for c in (2, 3, 4)]
    handles.append(Patch(color=UNCLASSIFIED, label="not in authors' class table"))
    ax.legend(handles=handles, frameon=False, loc="upper right")
    ax.set_title("Published protocol reproduces: rule 110 first of 88", loc="left")
    panel_label(ax, "a")

    common = sorted(set(w64) & set(w63))
    a = np.array([w64[r][0] for r in common])
    b = np.array([w63[r] for r in common])
    col = [WOLFRAM_COLOR[WOLFRAM_CLASS[r]] if r in WOLFRAM_CLASS
           else UNCLASSIFIED for r in common]
    lim = [-2, max(a.max(), b.max()) + 5]
    bx.plot(lim, lim, ls="--", lw=0.8, color="#888")
    bx.scatter(a, b, s=16, c=col, edgecolor="white", linewidth=0.4, zorder=3)
    for r in (60, 90):
        bx.scatter([w64[r][0]], [w63[r]], s=46, facecolor="none",
                   edgecolor=ARTIFACT, linewidth=1.2, zorder=4)
    bx.annotate(f"60: {w64[60][0]:.2f} → {w63[60]:.2f}\n"
                f"90: {w64[90][0]:.2f} → {w63[90]:.2f}",
                (0, max(w63[60], w63[90])), xytext=(2, 42),
                textcoords="data", va="center", fontsize=7.5, color=ARTIFACT,
                arrowprops={"arrowstyle": "-", "lw": 0.6, "color": ARTIFACT})
    bx.annotate(f"110: {w64[110][0]:.2f} → {w63[110]:.2f}",
                (w64[110][0], w63[110]), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="center",
                fontsize=7.5)
    bx.set_xlim(lim)
    bx.set_ylim(lim)
    bx.set_aspect("equal")
    bx.set_xlabel(r"$S^\phi$, width 64 = 2$^6$ (bits)")
    bx.set_ylabel(r"$S^\phi$, width 63 (bits)")
    bx.set_title("Power-of-two ring artifact", loc="left")
    panel_label(bx, "b")

    fig.tight_layout(w_pad=3)
    save(fig, "fig1_replication")


# ------------------------------------------------------- CA snapshots ----

SNAP_SIZE, SNAP_P, SNAP_SEED, SNAP_BATCH = 32, 0.5, 0, 64
ALIVE_BAND = (0.05, 0.95)  # the surviving-board criterion of B5/A7


def _lifelike():
    try:
        import torch  # noqa: F401
    except ImportError:  # lifelike imports torch only for lifelike_stacked_pair
        import types
        sys.modules["torch"] = types.ModuleType("torch")
    import lifelike
    return lifelike


def _rollout(rule: str, times: list[int]) -> tuple[np.ndarray, int]:
    """Evolve a batch of p=0.5 soups on the 32x32 torus; return the frames at
    `times` as (len(times), B, H, W) and the index of the example board: the
    first board alive (density in ALIVE_BAND) at t = 128 and at the last time
    shown, else the first alive at t = 128, else board 0."""
    ll = _lifelike()
    rng = np.random.default_rng(SNAP_SEED)
    st = (rng.random((SNAP_BATCH, SNAP_SIZE, SNAP_SIZE)) < SNAP_P).astype(np.uint8)
    born, survive = ll.parse_bs(rule)
    frames, t = {}, 0
    want = set(times) | {128}
    while t <= max(want):
        if t in want:
            frames[t] = st.copy()
        st = ll.step_lifelike(st, born, survive)
        t += 1

    def alive(t):
        d = frames[t].reshape(len(st), -1).mean(axis=1)
        return {i for i in range(len(st)) if ALIVE_BAND[0] <= d[i] <= ALIVE_BAND[1]}

    both, early = alive(128) & alive(max(times)), alive(128)
    pick = min(both) if both else (min(early) if early else 0)
    return np.stack([frames[k] for k in times]), pick


def _show_board(ax, board, color) -> None:
    ax.imshow(board, cmap="binary", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_color(color)
        sp.set_linewidth(1.4)


def _rule_of(rule_name: str) -> str:
    return rule_name.split("(")[1].rstrip(")")


# ---------------------------------------------------------------- Figure 2 ----

def _draws(config: str = "32x32_c64"):
    """{rule_name: {burnin: array of per-draw scores}} from the 100-draw run."""
    out: dict[str, dict[int, list[float]]] = defaultdict(lambda: defaultdict(list))
    for r in _read(os.path.join(RESULTS, "a5_draws.csv")):
        if r["setting"] == config:
            out[r["rule_name"]][int(r["burnin"])].append(float(r["epiplexity"]))
    return {k: {b: np.array(v) for b, v in d.items()} for k, d in out.items()}


def fig2() -> None:
    draws = _draws()
    burnins = sorted(next(iter(draws.values())))
    n = len(next(iter(draws.values()))[128])

    fig = plt.figure(figsize=(12, 7.6))
    outer = fig.add_gridspec(2, 2, width_ratios=[1, 1.08], hspace=0.62,
                             wspace=0.2, left=0.1, right=0.97, top=0.93,
                             bottom=0.1)
    _snapshot_panel(fig, outer[:, 0])
    ax = fig.add_subplot(outer[0, 1])
    bx = fig.add_subplot(outer[1, 1])

    rules = sorted(draws, key=lambda k: -draws[k][128].mean())
    means = [draws[k][128].mean() for k in rules]
    sds = [draws[k][128].std(ddof=1) for k in rules]
    colors = [GROUP_COLOR[group_of(k)] for k in rules]
    bars = ax.bar(range(len(rules)), means, yerr=sds, color=colors, capsize=2,
                  error_kw={"lw": 0.8})
    for i, k in enumerate(rules):
        if k.startswith("Life "):
            bars[i].set_edgecolor("black")
            bars[i].set_linewidth(1.6)
    ax.set_xticks(range(len(rules)))
    ax.set_xticklabels([short(k) for k in rules], rotation=45, ha="right")
    ax.set_ylabel(YLABEL)
    ax.set_title(f"Scores at burn-in 128, mean ± s.d. over {n} draws", loc="left")
    handles = [Patch(color=GROUP_COLOR[g], label=g) for g in GROUP_ORDER]
    ax.legend(handles=handles, frameon=False, title="observed behaviour",
              title_fontsize=8, loc="upper right")
    panel_label(ax, "b")

    xpos = np.arange(len(burnins))
    highlight = {"Diamoeba (B35678/S5678)", "Coral (B3/S45678)",
                 "DayNight (B3678/S34678)", "Life (B3/S23)",
                 "Serviettes (B234/S)", "Seeds (B2/S)"}
    label_dy = {"Serviettes (B234/S)": 0.3, "Life (B3/S23)": 0.5,
                "Seeds (B2/S)": -0.4, "Coral (B3/S45678)": 0.0,
                "Diamoeba (B35678/S5678)": 0.0, "DayNight (B3678/S34678)": 0.0}
    for k in rules:
        g = group_of(k)
        m = np.array([draws[k][b].mean() for b in burnins])
        se = np.array([draws[k][b].std(ddof=1) / np.sqrt(len(draws[k][b]))
                       for b in burnins])
        strong = k in highlight
        bx.errorbar(xpos, m, yerr=se, marker="o", ms=4 if strong else 3,
                    lw=2.0 if k.startswith("Life ") else (1.4 if strong else 0.8),
                    capsize=0, color=GROUP_COLOR[g],
                    alpha=1.0 if strong else 0.45, zorder=3 if strong else 2)
        if strong:
            bx.annotate(short(k), (xpos[-1], m[-1] + label_dy[k]), xytext=(6, 0),
                        textcoords="offset points", va="center", fontsize=8,
                        color=GROUP_COLOR[g],
                        fontweight="bold" if k.startswith("Life ") else None)
    bx.set_xticks(xpos)
    bx.set_xticklabels([str(b) for b in burnins])
    bx.set_xlim(-0.2, len(burnins) - 0.2)
    bx.set_xlabel("burn-in steps")
    bx.set_ylabel(YLABEL)
    bx.set_title("No burn-in restores the intended ordering "
                 "(mean ± s.e.)", loc="left")
    panel_label(bx, "c")

    save(fig, "fig2_2d_ordering")


FIG2_RULES = ["Life (B3/S23)", "DayNight (B3678/S34678)", "Serviettes (B234/S)",
              "Seeds (B2/S)", "Diamoeba (B35678/S5678)", "Maze (B3/S12345)"]
FIG2_TIMES = [0, 32, 128, 144, 160, 1000]


def _snapshot_panel(fig, spec) -> None:
    """One board per behavioural class, from the soup through the scored window
    (input at t = 128, targets t = 129..160)."""
    grid = spec.subgridspec(len(FIG2_RULES), len(FIG2_TIMES), wspace=0.07,
                            hspace=0.07)
    first = None
    for i, name in enumerate(FIG2_RULES):
        frames, b = _rollout(_rule_of(name), FIG2_TIMES)
        g = group_of(name)
        for j, t in enumerate(FIG2_TIMES):
            ax = fig.add_subplot(grid[i, j])
            first = first or ax
            _show_board(ax, frames[j, b], GROUP_COLOR[g])
            if i == 0:
                ax.set_title(f"t = {t}", fontsize=8,
                             fontweight="bold" if 128 <= t <= 160 else None)
            if j == 0:
                ax.set_ylabel(f"{short(name)}\n{g}", fontsize=8, rotation=0,
                              ha="right", va="center", labelpad=6,
                              color=GROUP_COLOR[g])
            if i == 0 and t == 128:
                x0 = ax
            if i == 0 and t == 160:
                x1 = ax
    # bracket over the scored window: input at t = 128, targets t = 129..160
    y = 1.32
    fig.add_artist(matplotlib.patches.ConnectionPatch(
        (0.05, y), (0.95, y), "axes fraction", "axes fraction",
        axesA=x0, axesB=x1, lw=1.0, color="#333"))
    x1.text(-0.1, y + 0.05, "scored window (burn-in 128, τ = 32)",
            transform=x1.transAxes, ha="center", va="bottom", fontsize=8)
    first.text(0, 1.75, "Example boards (32×32 torus, p = 0.5)",
               transform=first.transAxes, fontsize=10, va="bottom")
    panel_label(first, "a", x=-1.1, y=1.75)


SUPP_TIMES = [0, 8, 32, 128, 129, 130, 132, 136, 144, 160, 1000]
SUPP_ENSEMBLE = 8


def fig_s_snapshots() -> None:
    """All 12 reference rules: one board through time, and a sample of the
    ensemble at t = 128 (the scored burn-in) to show between-board spread."""
    names = sorted(_draws(), key=lambda k: (GROUP_ORDER.index(group_of(k)),
                                            -_draws()[k][128].mean()))
    nt, ne = len(SUPP_TIMES), SUPP_ENSEMBLE
    fig = plt.figure(figsize=(0.62 * (nt + ne) + 2.2, 0.66 * len(names) + 1.0))
    outer = fig.add_gridspec(1, 2, width_ratios=[nt, ne], wspace=0.08,
                             left=0.1, right=0.99, top=0.9, bottom=0.02)
    left = outer[0].subgridspec(len(names), nt, wspace=0.06, hspace=0.08)
    right = outer[1].subgridspec(len(names), ne, wspace=0.06, hspace=0.08)
    for i, name in enumerate(names):
        frames, b = _rollout(_rule_of(name), SUPP_TIMES)
        g = group_of(name)
        c = GROUP_COLOR[g]
        for j, t in enumerate(SUPP_TIMES):
            ax = fig.add_subplot(left[i, j])
            _show_board(ax, frames[j, b], c)
            if i == 0:
                ax.set_title(f"t={t}", fontsize=7,
                             fontweight="bold" if 128 <= t <= 160 else None)
            if j == 0:
                ax.set_ylabel(f"{short(name)}\n{_rule_of(name)}\n{g}",
                              fontsize=7, rotation=0, ha="right", va="center",
                              labelpad=5, color=c)
        k128 = SUPP_TIMES.index(128)
        others = [k for k in range(frames.shape[1]) if k != b][:ne]
        for j, k in enumerate(others):
            ax = fig.add_subplot(right[i, j])
            _show_board(ax, frames[k128, k], c)
            if i == 0:
                ax.set_title(f"board {k + 1}", fontsize=7)
    fig.text(0.1, 0.965, "Left: one board per rule through time (bold: the "
             "scored window, input t = 128, targets t = 129–160).   "
             f"Right: {ne} further boards from the same ensemble at t = 128.",
             fontsize=9, va="bottom")
    save(fig, "figS_snapshots")


# ---------------------------------------------------------------- Figure 3 ----

def _cubic_residuals(activity, density, score):
    """Residuals under the best-fitting 1D specification (B7: + activity^3)."""
    balance = density * (1 - density)
    X = np.column_stack([np.ones_like(activity), activity, activity**2,
                         activity**3, density, balance])
    coef, *_ = np.linalg.lstsq(X, score, rcond=None)
    return score - X @ coef


def fig3() -> None:
    fig = plt.figure(figsize=(11.5, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.9], hspace=0.55, wspace=0.25)
    ax1, ax2, bx = (fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]),
                    fig.add_subplot(gs[1, :]))

    # (a, left) 1D
    r1 = _read(os.path.join(RESULTS, "b1_eca_activity.csv"))
    a1 = np.array([float(r["activity"]) for r in r1])
    d1 = np.array([float(r["density"]) for r in r1])
    y1 = np.array([float(r["epiplexity"]) for r in r1])
    rules1 = [r["rule"] for r in r1]
    res1 = _cubic_residuals(a1, d1, y1)
    i110 = rules1.index("110")
    assert int(np.argmax(res1)) == i110
    ax1.scatter(a1, y1, s=18, color="#8e9aa8", edgecolor="white", linewidth=0.4)
    ax1.scatter([a1[i110]], [y1[i110]], s=60, color=WOLFRAM_COLOR[4], zorder=3)
    ax1.annotate(f"rule 110: residual {res1[i110]:+.1f} bits\n"
                 f"(rank 1 of {len(y1)}, best-fitting model)",
                 (a1[i110], y1[i110]), xytext=(14, -10),
                 textcoords="offset points", fontsize=8, color=WOLFRAM_COLOR[4],
                 va="top")
    ax1.set_xlabel("mean activity (fraction of cells changing per step)")
    ax1.set_ylabel(YLABEL)
    ax1.set_title(f"1D: all {len(y1)} ECA rules", loc="left")
    panel_label(ax1, "a")

    # (a, right) 2D scan, with the 10-draw re-scores of the named rules (B4)
    r2 = _read(os.path.join(RESULTS, "b2_rule_scan.csv"))
    n_scan = len(r2)
    # the four highlighted rules are drawn at their 10-draw re-scores instead
    r2 = [r for r in r2 if r["rule"] not in
          ("B35678/S5678", "B348/S34567", "B3/S23", "B234/S")]
    a2 = np.array([float(r["activity"]) for r in r2])
    y2 = np.array([float(r["epiplexity_mean"]) for r in r2])
    ax2.scatter(np.maximum(a2, 1e-4), y2, s=10, color="#b4bcc6", alpha=0.8,
                edgecolor="none")
    rescored = {  # b4_matched_pairs.md, "Re-scored at 10 draws"
        "Diamoeba": (0.0163, 24.48, "coarsening"),
        "B348/S34567": (0.0170, 10.71, "coarsening"),
        "Life": (0.0529, 17.08, "complex"),
        "Serviettes": (0.7426, 16.68, "chaotic"),
    }
    for name, (act, s, g) in rescored.items():
        ax2.scatter([act], [s], s=55, color=GROUP_COLOR[g], zorder=4,
                    edgecolor="white", linewidth=0.6)
    dia, b348 = rescored["Diamoeba"], rescored["B348/S34567"]
    ax2.annotate("", xy=(b348[0], b348[1] + 0.6), xytext=(dia[0], dia[1] - 0.6),
                 arrowprops={"arrowstyle": "<->", "lw": 1.2,
                             "color": GROUP_COLOR["coarsening"]})
    ax2.annotate("Diamoeba", (dia[0], dia[1]), xytext=(-8, 4),
                 textcoords="offset points", ha="right", fontsize=8,
                 fontweight="bold", color=GROUP_COLOR["coarsening"])
    ax2.annotate("B348/S34567", (b348[0], b348[1]), xytext=(-8, -4),
                 textcoords="offset points", ha="right", va="top", fontsize=8,
                 fontweight="bold", color=GROUP_COLOR["coarsening"])
    ax2.text(dia[0] / 1.25, (dia[1] + b348[1]) / 2 + 1,
             f"activity within 0.0007,\ndensity within 0.025:\n"
             f"{dia[1] - b348[1]:.1f} bits apart", fontsize=7.5, ha="right",
             color=GROUP_COLOR["coarsening"], va="center")
    life, serv = rescored["Life"], rescored["Serviettes"]
    ax2.annotate("Life", (life[0], life[1]), xytext=(-6, -9),
                 textcoords="offset points", ha="right", fontsize=8,
                 fontweight="bold", color=GROUP_COLOR["complex"])
    ax2.annotate("Serviettes", (serv[0], serv[1]), xytext=(0, -12),
                 textcoords="offset points", ha="center", fontsize=8,
                 fontweight="bold", color=GROUP_COLOR["chaotic"])
    note = (np.sqrt(life[0] * serv[0]), 24.5)
    ax2.text(*note, f"14× apart in activity,\n{abs(life[1] - serv[1]):.1f} bits apart in score",
             ha="center", va="center", fontsize=7.5, color="#555")
    for pt in (life, serv):
        ax2.annotate("", (pt[0], pt[1] + 0.5), xytext=(note[0], note[1] - 1.1),
                     arrowprops={"arrowstyle": "-", "lw": 0.6, "color": "#777",
                                 "ls": ":"})
    ax2.set_xscale("log")
    ax2.set_xlabel("mean activity (log scale; floored at 10$^{-4}$)")
    ax2.set_ylabel(YLABEL)
    ax2.set_title(f"2D: {n_scan} sampled Life-like rules", loc="left")

    # (b) static ensembles
    rows = _read(os.path.join(RESULTS, "a3_static_textures.csv"))
    pretty = {"daynight_frozen": "frozen Day & Night", "life_ash": "Life ash",
              "life_ash_perm": "Life ash, permuted"}
    for r in rows:
        e = r["ensemble"]
        if e.startswith("ising_T"):
            t = e[len("ising_T"):]
            pretty[e] = f"Ising T={t}" + (" (T$_c$)" if t == "2.269" else "")
        elif e.startswith("grfd_L"):
            pretty[e] = f"GRF ℓ={float(e[6:]):g}, D&N density"
        elif e.startswith("grf_L"):
            pretty[e] = f"GRF ℓ={float(e[5:]):g}, ash density"
    kind_color = {"lifted": GROUP_COLOR["coarsening"], "control": "#9a9a9a",
                  "ising": "#4878a8", "grf": "#5aa06a"}
    kind_label = {"lifted": "lifted from a CA attractor",
                  "control": "same, cells permuted", "ising": "Ising",
                  "grf": "Gaussian random field"}
    # sort by score, but keep the permuted ash immediately after Life ash
    rows.sort(key=lambda r: -float(r["epiplexity_mean"]))
    perm = next(r for r in rows if r["ensemble"] == "life_ash_perm")
    rows.remove(perm)
    rows.insert(next(i for i, r in enumerate(rows)
                     if r["ensemble"] == "life_ash") + 1, perm)
    means = [float(r["epiplexity_mean"]) for r in rows]
    sds = [float(r["epiplexity_std"]) for r in rows]
    bx.bar(range(len(rows)), means, yerr=sds, capsize=2, error_kw={"lw": 0.8},
           color=[kind_color[r["kind"]] for r in rows])
    bx.set_xticks(range(len(rows)))
    bx.set_xticklabels([pretty[r["ensemble"]] for r in rows], rotation=40,
                       ha="right")
    life_live = _draws()["Life (B3/S23)"][128].mean()
    refs = [("Life, live dynamics, burn-in 128", life_live,
             GROUP_COLOR["complex"])]
    for label, val, c in refs:
        bx.axhline(val, ls="--", lw=1.2, color=c)
        bx.text(len(rows) - 0.4, val + 0.4, f"{label}: {val:.2f}", ha="right",
                va="bottom", fontsize=8, color=c)
    lo, hi = min(means), max(means)
    bx.axhspan(lo, hi, color="#000", alpha=0.05, lw=0)
    ash = next(r for r in rows if r["ensemble"] == "life_ash")
    bx.set_ylim(0, 20)
    bx.set_ylabel(YLABEL)
    bx.set_title("Static ensembles (target = state repeated τ = 32 times) all "
                 f"fall in {lo:.1f}–{hi:.1f} bits; permuting Life ash changes "
                 f"the score by {float(ash['epiplexity_mean']) - float(perm['epiplexity_mean']):.2f} bits",
                 loc="left")
    handles = [Patch(color=kind_color[k], label=kind_label[k]) for k in kind_color]
    bx.legend(handles=handles, frameon=False, ncol=4, loc="upper left",
              bbox_to_anchor=(0, 0.82))
    panel_label(bx, "b")

    save(fig, "fig3_rejected_explanations")


# ---------------------------------------------------------------- Figure 4 ----

TOP_K = 20


def _top_k_composition() -> dict[str, dict[str, int]]:
    """Top-20 group counts on the 200 held-out rules under four statistics.

    Statistics are max or min over burn-in {32, 128, 1000} of the raw score or
    the variance-weighted score S*(1 - residual) (C7). Groups come from the A4
    criteria (activity, density at burn-in 128), never from any score.
    """
    _lifelike()
    from c10_blind_validation import behaviour

    raw: dict[str, dict[int, float]] = defaultdict(dict)
    wtd: dict[str, dict[int, float]] = defaultdict(dict)
    for r in _read(os.path.join(RESULTS, "c7_weighted_scan.csv")):
        raw[r["rule"]][int(r["burnin"])] = float(r["epiplexity_mean"])
        wtd[r["rule"]][int(r["burnin"])] = float(r["weighted_mean"])
    nb = max(len(v) for v in raw.values())
    rules = [k for k in raw if len(raw[k]) == nb and len(wtd[k]) == nb]
    stats = {
        "raw, max over burn-in\n(as published)": {k: max(raw[k].values()) for k in rules},
        "raw, min over burn-in": {k: min(raw[k].values()) for k in rules},
        "weighted, max over burn-in": {k: max(wtd[k].values()) for k in rules},
        "weighted, min over burn-in\n(candidate repair)": {k: min(wtd[k].values()) for k in rules},
    }
    cache: dict[str, str] = {}
    comp = {}
    for label, s in stats.items():
        top = sorted(rules, key=lambda k: -s[k])[:TOP_K]
        counts = {g: 0 for g in GROUP_ORDER}
        for k in top:
            if k not in cache:
                d, a = behaviour(k)
                cache[k] = _classify(d, a)
            counts[cache[k]] += 1
        comp[label] = counts
        print(f"  {label.replace(chr(10), ' '):<45}" +
              "  ".join(f"{g}={c}" for g, c in counts.items()))
    print(f"  ({len(rules)} held-out rules)")
    return comp


def fig4() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.3),
                                 gridspec_kw={"width_ratios": [1, 1.1]})

    rows = _read(os.path.join(RESULTS, "c1_tau_extension.csv"))
    series: dict[str, dict[int, float]] = defaultdict(dict)
    for r in rows:
        series[r["rule_name"]][int(r["tau"])] = float(r["epiplexity_mean"])
    taus = sorted({t for s in series.values() for t in s})
    named = {"Life (B3/S23)", "Serviettes (B234/S)", "Seeds (B2/S)",
             "Diamoeba (B35678/S5678)", "Coral (B3/S45678)"}
    ratio_rules = ["Seeds (B2/S)", "Serviettes (B234/S)", "Life (B3/S23)"]
    for k, s in sorted(series.items(), key=lambda kv: kv[1][taus[-1]]):
        g = group_of(k)
        y = [s[t] for t in taus]
        is_life = k.startswith("Life ")
        ax.plot(taus, y, marker="o", ms=3.5, color=GROUP_COLOR[g],
                lw=2.2 if is_life else 1.2, alpha=1 if k in named else 0.55,
                zorder=3 if is_life else 2)
    labels_at = {"Diamoeba (B35678/S5678)": 0, "Serviettes (B234/S)": 5,
                 "Seeds (B2/S)": -3, "Life (B3/S23)": -4, "Coral (B3/S45678)": 0}
    for k, dy in labels_at.items():
        s = series[k]
        txt = short(k)
        if k in ratio_rules:
            txt += f"  (×{s[128] / s[64]:.2f})"
        ax.annotate(txt, (taus[-1], s[taus[-1]]), xytext=(5, dy),
                    textcoords="offset points", va="center", fontsize=8,
                    color=GROUP_COLOR[group_of(k)],
                    fontweight="bold" if k in ratio_rules else None)
    ax.annotate("frozen rules", (taus[-1], 9), xytext=(5, 0),
                textcoords="offset points", va="center", fontsize=8,
                color=GROUP_COLOR["frozen"])
    ax.set_xscale("log", base=2)
    ax.set_xticks(taus)
    ax.set_xticklabels([str(t) for t in taus])
    ax.set_xlim(taus[0] / 1.2, taus[-1] * 2.6)
    ax.set_xlabel(r"target horizon $\tau$ (256 channels, burn-in 128)")
    ax.set_ylabel(YLABEL)
    ax.set_title(r"Chaos climbs fastest with $\tau$ (×: $S(128)/S(64)$)",
                 loc="left")
    handles = [Line2D([], [], color=GROUP_COLOR[g], marker="o", ms=4, label=g)
               for g in GROUP_ORDER if g != "dead"]
    ax.legend(handles=handles, frameon=False, loc="upper left")
    panel_label(ax, "a")

    comp = _top_k_composition()
    labels = list(comp)
    left = np.zeros(len(labels))
    y = np.arange(len(labels))[::-1]
    for g in GROUP_ORDER:
        vals = np.array([comp[l][g] for l in labels]) / TOP_K * 100
        bx.barh(y, vals, left=left, color=GROUP_COLOR[g], label=g, height=0.62,
                edgecolor="white", linewidth=0.8)
        for yi, v, l0 in zip(y, vals, left):
            if v >= 10:
                bx.text(l0 + v / 2, yi, f"{v:.0f}%", ha="center", va="center",
                        fontsize=7.5, color="white")
        left += vals
    bx.set_yticks(y)
    bx.set_yticklabels(labels)
    bx.set_xlim(0, 100)
    bx.set_xlabel(f"composition of top {TOP_K} of 200 held-out rules (%)")
    bx.set_title("Candidate repairs do not raise the structured share",
                 loc="left")
    bx.legend(frameon=False, ncol=5, loc="lower center",
              bbox_to_anchor=(0.45, -0.32))
    panel_label(bx, "b")

    fig.tight_layout(w_pad=3)
    save(fig, "fig4_mechanism_repair")


if __name__ == "__main__":
    which = set(sys.argv[1:]) or {"1", "2", "3", "4", "S"}
    for k, f in (("1", fig1), ("2", fig2), ("3", fig3), ("4", fig4),
                 ("S", fig_s_snapshots)):
        if k in which:
            f()
