"""Assemble results/bayes_ridge/*.csv and SUMMARY.md from the run's part files.

Pre-set operationalisations (fixed before the 2D per-horizon numbers were seen):
  P1  held if mean S_B(Serviettes) < mean S_B(Life) at every board size.
  P2  "near zero" = at every board size, Serviettes' mean KL_d at each of
      tau = 3, 8, 32 is below 5 % of its mean KL_1.
  P3  held if mean S_B(Diamoeba) >= mean S_B(Life) at every board size.
  Gaussian/Bernoulli agreement: Spearman rho >= 0.9 on the reference rules.
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
sys.path.insert(0, _REPO_SRC)
OUT = os.path.join(_HERE, "..", "results", "bayes_ridge")
ROOT = os.path.join(_HERE, "..")

SHORT = {"Life (B3/S23)": "Life", "HighLife (B36/S23)": "HighLife",
         "DayNight (B3678/S34678)": "DayNight", "Seeds (B2/S)": "Seeds",
         "LwoD (B3/S012345678)": "LwoD", "Maze (B3/S12345)": "Maze",
         "Vote (B5678/S45678)": "Vote", "Stains (B3678/S235678)": "Stains",
         "Null (B/S)": "Null", "Serviettes (B234/S)": "Serviettes",
         "Coral (B3/S45678)": "Coral", "Diamoeba (B35678/S5678)": "Diamoeba"}
ORDER = list(SHORT.values())
SIZES = [16, 24, 32, 48, 64]


def part(label, key):
    p = os.path.join(OUT, "parts", f"{label}.{key}.part.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


def ms(x, fmt="{:.1f}"):
    return f"{fmt.format(np.mean(x))} ± {fmt.format(np.std(x))}"


def rank_of(series, key):
    """1 = highest. Ties share the best rank."""
    return int((series > series[key]).sum() + 1)


def main():
    from plot.eca import WOLFRAM_CLASS

    L = []  # SUMMARY lines
    # ---------------------------------------------------------------- final CSVs
    e63, e64, c2 = part("eca_w63", "main"), part("eca_w64", "main"), part("ca2d_reference", "main")
    for lab, df in (("eca_w63", e63), ("eca_w64", e64)):
        df = df.copy()
        df["wolfram_class"] = df["rule"].map(WOLFRAM_CLASS)
        df.sort_values(["rule", "run"]).to_csv(os.path.join(OUT, f"{lab}.csv"), index=False)
    c2 = c2.copy()
    if not c2.empty:
        c2["short"] = c2["rule_name"].map(SHORT)
    if not c2.empty:
        c2.sort_values(["size", "rule_name", "run"]).to_csv(os.path.join(OUT, "ca2d_reference.csv"), index=False)

    ph = pd.concat([part(l, "per_h") for l in ("eca_w63", "eca_w64", "ca2d_reference")], ignore_index=True)
    ph.to_csv(os.path.join(OUT, "per_horizon.csv"), index=False)
    bern = pd.concat([part(l, "bern") for l in ("eca_w63", "ca2d_reference")], ignore_index=True)
    bern.to_csv(os.path.join(OUT, "bernoulli.csv"), index=False)
    shared = pd.concat([part(l, "shared") for l in ("eca_w63", "eca_w64", "ca2d_reference")], ignore_index=True)
    shared.to_csv(os.path.join(OUT, "shared_lambda.csv"), index=False)
    nsw = part("ca2d_reference", "nsweep")
    nsw.to_csv(os.path.join(OUT, "n_sweep.csv"), index=False)
    cond = pd.concat([part(l, "cond") for l in ("eca_w63", "eca_w64", "ca2d_reference")], ignore_index=True)
    cond.to_csv(os.path.join(OUT, "conditioning.csv"), index=False)
    floor = part("ca2d_reference", "floor")
    floor.to_csv(os.path.join(OUT, "floor_sensitivity.csv"), index=False)

    L.append("# Evidence-optimised Bayesian readout vs the published spectral code\n")
    L.append("S = published spectral code (ridge lambda = 0.03). S_B = sum over horizons of the Gaussian KL at the "
             "per-horizon evidence optimum, in bits. All S_B variants use n_fixed = 32,256 site-samples. 1D: 88 "
             "ECA rules, 256 channels, burn-in 1000, tau 32, N = 512. 2D: twelve reference rules, 64 channels, "
             "burn-in 128, tau 32, N = 512, boards 16 to 64. Ten draws each; seeds in the CSVs. Mean ± s.d. over "
             "draws throughout.\n")

    # ---------------------------------------------------------------- 1. Step 0
    L.append("## 1. Step 0\n")
    s0 = open(os.path.join(OUT, "step0_tests.md")).read()
    L.append([l for l in s0.splitlines() if l.startswith("Overall")][0] + "\n")
    L.append("- 0a (synthetic, n = 4000, m = 64): all three identities hold to <= 1.1e-11 relative.")
    L.append("- 0b (rule 110, w64): posterior mean at lambda = 0.03 equals `ridge_least_squares` to 2.5e-10; our "
             "normalization is bit-identical to `normalized_design`; float64 S = 63.2176 vs the repository's float32 "
             "63.2214 (6.0e-5 relative).")
    L.append("- 0c (rule 110, w63): in float64 the identity holds to <= 1.8e-11 on the 30 horizons with "
             "cond(beta G + alpha I) <= 1e10, but to only 1.2e-9 and 3.6e-8 on the two floor-hit horizons "
             "(tau = 1, 2; cond 1e11 and 3e12). The 3.6e-8 exceeds the 1e-8 tolerance, so the first run of 0c "
             "FAILED. Both sides then evaluated at 40 digits from the same sufficient statistics agree to 6e-35; "
             "the float64 miss is conditioning of the reference computation, not the formula. Recorded as a pass "
             "with this caveat; see step0_tests.md.")
    L.append("- Eigenvalues of G below 1e-12 max(g) are treated as zero. In 1D the observer sees a 5-cell window, "
             "so the exact feature matrix has at most 32 distinct rows and rank <= 32 of 256; the other directions "
             "are float32 jitter (checked against a float64 forward pass). The Bernoulli arm is fitted in the same "
             "retained eigenbasis.\n")
    L.append("*Reading.* The Gaussian identities are exact to rounding. The one tolerance miss is on horizons where "
             "the sigma^2 floor makes the precision matrix nearly singular. Those same floor-hit horizons dominate "
             "S_B in 1D (Section 2).\n")

    # ---------------------------------------------------------------- 2. ECA
    L.append("## 2. ECA\n")
    pub = pd.read_csv(os.path.join(ROOT, "learnable-novelty", "results", "eca", "eca_reservoir_scores.csv"))
    for w, df in ((63, e63), (64, e64)):
        if df.empty or df["rule"].nunique() < 88:
            continue
        g = df.groupby("rule")
        mean = g[["S_full", "S_nfixed", "S_B", "S_B_plus_gamma", "S_B_shared", "S_B_nonfloor",
                  "S_B_floor1e-4"] + (["S_B_bern"] if "S_B_bern" in df else [])].mean()
        L.append(f"### Width {w}\n")
        if w == 64:
            m = mean["S_full"].reindex(pub["rule"]).values
            dd = m - pub["reservoir_epiplexity"].values
            L.append(f"Cross-check: S (full, float64) rule means vs the published `eca_reservoir_scores.csv` (float32 "
                     f"path): max |diff| = {np.nanmax(np.abs(dd)):.3f} bits, median {np.nanmedian(np.abs(dd)):.3f}; "
                     f"float64 is never higher (max {np.nanmax(dd):+.4f}); Spearman over 88 rules "
                     f"{spearmanr(m, pub['reservoir_epiplexity'].values).statistic:.4f}; rule 110 first in both. "
                     "The gap is a float32 artifact in the published path, not a protocol difference: on rule 2, draw 0, "
                     "the float32 ridge solve on the float64-normalized design reproduces the published value (1.921 vs "
                     "1.921) while float64 gives 0.963, and the float32 readout carries spurious singular values of "
                     "about 0.67 (relative error in W 0.96). Rounding along the ~226-dimensional null space of G (rank "
                     "<= 32 in 1D) is amplified by 1/lambda = 33 and priced by the spectral code. The effect is up to "
                     "about 1 bit per draw, largest for rules with small readouts, and 0.004 bits for rule 110. "
                     "All S values in this report are float64.\n")
        top_s = mean["S_full"].sort_values(ascending=False).head(10)
        top_b = mean["S_B"].sort_values(ascending=False).head(10)
        L.append("| rank | rule (S) | S | rule (S_B) | S_B | S_B excl. floor-hit horizons |")
        L.append("|---|---|---|---|---|---|")
        for i in range(10):
            rs, rb = top_s.index[i], top_b.index[i]
            L.append(f"| {i + 1} | {rs} | {top_s.iloc[i]:.2f} | {rb} | {top_b.iloc[i]:.0f} | {mean.loc[rb, 'S_B_nonfloor']:.0f} |")
        L.append("")
        cols = [c for c in ["S_full", "S_nfixed", "S_B", "S_B_plus_gamma", "S_B_shared", "S_B_bern",
                            "S_B_nonfloor", "S_B_floor1e-4"] if c in mean]
        L.append("Rank of rule 110 (of 88): " + ", ".join(f"{c} {rank_of(mean[c], 110)}" for c in cols) + ".\n")
        cls = mean.copy()
        cls["cls"] = cls.index.map(WOLFRAM_CLASS)
        cm = cls.dropna(subset=["cls"]).groupby("cls")[cols].agg(["mean", "count"])
        L.append("Wolfram-class means (20 classified rules):\n")
        L.append("| class | n | " + " | ".join(cols) + " |")
        L.append("|---|---|" + "---|" * len(cols))
        for c in cm.index:
            L.append(f"| {int(c)} | {int(cm.loc[c, (cols[0], 'count')])} | " +
                     " | ".join(f"{cm.loc[c, (k, 'mean')]:.1f}" for k in cols) + " |")
        rho = spearmanr(mean["S_full"], mean["S_B"]).statistic
        rho_n = spearmanr(mean["S_nfixed"], mean["S_B"]).statistic
        rho_nf = spearmanr(mean["S_full"], mean["S_B_nonfloor"]).statistic
        L.append(f"\nSpearman over 88 rule means: S (full) vs S_B {rho:.3f}; S (n_fixed) vs S_B {rho_n:.3f}; "
                 f"S (full) vs S_B excluding floor-hit horizons {rho_nf:.3f}.\n")
        fl = ph[(ph.kind == "eca") & (ph["size"] == w) & (ph.arm == "gauss")]
        fh = fl.groupby("tau")["floor_hit"].mean()
        share = (df["S_B"] - df["S_B_nonfloor"]).sum() / df["S_B"].sum()
        L.append(f"Floor hits (Gaussian, floor 1e-6) by horizon, fraction of (rule, draw): "
                 + ", ".join(f"tau {t}: {fh.get(t, 0):.2f}" for t in (1, 2, 3, 4)) +
                 f", tau >= 5: {fl[fl.tau >= 5]['floor_hit'].mean():.3f}. Floor-hit horizons carry "
                 f"{100 * share:.1f} % of total S_B. Raising the floor to 1e-4 changes S_B by "
                 f"{(df['S_B_floor1e-4'] - df['S_B']).mean():.1f} bits on average.\n")
    L.append("*Reading.* " + "{ECA_READING}" + "\n")

    # ---------------------------------------------------------------- 3. 2D table
    L.append("## 3. 2D reference rules\n")
    cols2 = ["S_full", "S_nfixed", "S_B", "S_B_plus_gamma", "S_B_shared", "S_B_bern"]
    if not c2.empty:
        a6 = pd.read_csv(os.path.join(ROOT, "results2d", "a6_finite_size.csv"))
        mm = c2.groupby(["rule_name", "size"])["S_full"].mean()
        diffs = [abs(mm.get((r.rule_name, r.size), np.nan) - r.epiplexity_mean) for r in a6.itertuples()]
        L.append(f"Cross-check: S (full) vs the A6 finite-size run (same seeds, float32 path): max |diff| of "
                 f"rule x size means = {np.nanmax(diffs):.4f} bits over {int(np.sum(~np.isnan(diffs)))} cells.\n")
        L.append("| board | rule | S (full) | S (n_fixed) | S_B | S_B + gamma/2 | S_B shared | S_B Bernoulli |")
        L.append("|---|---|---|---|---|---|---|---|")
        for size in SIZES:
            for r in ORDER:
                d = c2[(c2["size"] == size) & (c2.short == r)]
                if d.empty:
                    continue
                L.append(f"| {size} | {r} | {ms(d.S_full, '{:.2f}')} | {ms(d.S_nfixed, '{:.2f}')} | {ms(d.S_B, '{:.0f}')} | "
                         f"{ms(d.S_B_plus_gamma, '{:.0f}')} | {ms(d.S_B_shared, '{:.0f}')} | {ms(d.S_B_bern, '{:.0f}')} |")
        L.append("")
        L.append("Rank order under S_B (mean over draws), per board:\n")
        for size in SIZES:
            d = c2[c2["size"] == size].groupby("short")[["S_B", "S_full"]].mean()
            if d.empty:
                continue
            L.append(f"- {size}: S_B " + " > ".join(d["S_B"].sort_values(ascending=False).index) +
                     f"; S " + " > ".join(d["S_full"].sort_values(ascending=False).index))
        L.append("\n*Reading.* {CA2D_READING}\n")

    # ---------------------------------------------------------------- 4. predictions
    L.append("## 4. Pre-registered predictions\n")
    if not c2.empty:
        def paired(a, b, size, col="S_B"):
            x = c2[(c2["size"] == size) & (c2.short == a)].set_index("run")[col]
            y = c2[(c2["size"] == size) & (c2.short == b)].set_index("run")[col]
            d = (x - y).dropna()
            return x.mean(), y.mean(), d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int((d > 0).sum()), len(d)

        L.append("**P1.** Serviettes strictly below Life under S_B at every board size.\n")
        L.append("| board | Life S_B | Serviettes S_B | Serv - Life (paired by draw) ± s.e. | draws with Serv > Life |")
        L.append("|---|---|---|---|---|")
        p1 = True
        for size in SIZES:
            s, l, dm, se, k, n = paired("Serviettes", "Life", size)
            p1 &= s < l
            L.append(f"| {size} | {l:.0f} | {s:.0f} | {dm:+.0f} ± {se:.0f} | {k}/{n} |")
        L.append(f"\nP1: **{'HELD' if p1 else 'NOT HELD'}**.\n")

        L.append("**P2.** Serviettes' KL_d near zero from about tau = 3 (criterion: mean KL_d at tau = 3, 8, 32 each "
                 "< 5 % of mean KL_1, at every board).\n")
        sv = ph[(ph.kind == "ca2d") & (ph.rule_name == "Serviettes (B234/S)") & (ph.arm == "gauss")]
        lf = ph[(ph.kind == "ca2d") & (ph.rule_name == "Life (B3/S23)") & (ph.arm == "gauss")]
        L.append("| board | KL_1 | KL_2 | KL_3 | KL_8 | KL_32 | KL_3/KL_1 | KL_8/KL_1 | KL_32/KL_1 | Life KL_3, KL_8, KL_32 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        p2 = True
        for size in SIZES:
            k = sv[sv["size"] == size].groupby("tau")["kl_bits"].mean()
            kl_ = lf[lf["size"] == size].groupby("tau")["kl_bits"].mean()
            if k.empty:
                continue
            ratios = [k[t] / k[1] for t in (3, 8, 32)]
            p2 &= all(r < 0.05 for r in ratios)
            L.append(f"| {size} | {k[1]:.1f} | {k[2]:.1f} | {k[3]:.1f} | {k[8]:.2f} | {k[32]:.2f} | "
                     + " | ".join(f"{r:.3f}" for r in ratios) + f" | {kl_[3]:.1f}, {kl_[8]:.1f}, {kl_[32]:.1f} |")
        L.append(f"\nP2: **{'HELD' if p2 else 'NOT HELD'}**.\n")

        L.append("**P3.** Diamoeba at or above Life under S_B.\n")
        L.append("| board | Life S_B | Diamoeba S_B | Diam - Life (paired) ± s.e. | draws with Diam >= Life | S: Diam - Life |")
        L.append("|---|---|---|---|---|---|")
        p3 = True
        for size in SIZES:
            dmo, l, dm, se, k, n = paired("Diamoeba", "Life", size)
            s_d = paired("Diamoeba", "Life", size, "S_full")[2]
            p3 &= dmo >= l
            L.append(f"| {size} | {l:.0f} | {dmo:.0f} | {dm:+.0f} ± {se:.0f} | {k}/{n} | {s_d:+.2f} |")
        L.append(f"\nP3: **{'HELD' if p3 else 'NOT HELD'}**.\n")
        L.append("*Reading.* {PRED_READING}\n")

    # ---------------------------------------------------------------- 5. Bernoulli
    L.append("## 5. Gaussian vs Bernoulli\n")
    if not bern.empty:
        b2 = bern[bern.kind == "ca2d"].copy()
        b2["short"] = b2["rule_name"].map(SHORT)
        mb = b2.groupby(["size", "short"])[["S_B", "S_B_bern"]].mean()
        rho_all = spearmanr(mb["S_B"], mb["S_B_bern"]).statistic
        L.append(f"Reference rules, 60 rule x board means: Spearman rho = **{rho_all:.3f}** "
                 f"({'agreement' if rho_all >= 0.9 else 'below the 0.9 agreement line'}).\n")
        L.append("| board | rho (12 rules) | Life / Diamoeba / Serviettes order, Gaussian | same, Bernoulli | reversals |")
        L.append("|---|---|---|---|---|")
        trio = ["Life", "Diamoeba", "Serviettes"]
        for size in SIZES:
            if size not in mb.index.get_level_values(0):
                continue
            d = mb.loc[size]
            rho = spearmanr(d["S_B"], d["S_B_bern"]).statistic
            og = " > ".join(d.loc[trio, "S_B"].sort_values(ascending=False).index)
            ob = " > ".join(d.loc[trio, "S_B_bern"].sort_values(ascending=False).index)
            rev = []
            for i, a in enumerate(trio):
                for b in trio[i + 1:]:
                    if np.sign(d.loc[a, "S_B"] - d.loc[b, "S_B"]) != np.sign(d.loc[a, "S_B_bern"] - d.loc[b, "S_B_bern"]):
                        rev.append(f"{a}/{b}")
            L.append(f"| {size} | {rho:.3f} | {og} | {ob} | {', '.join(rev) or 'none'} |")
        be = bern[bern.kind == "eca"]
        if not be.empty:
            me = be.groupby("rule")[["S_B", "S_B_bern"]].mean()
            L.append(f"\nECA width 63, 88 rule means: Spearman rho = {spearmanr(me['S_B'], me['S_B_bern']).statistic:.3f}; "
                     f"rank of rule 110 under Bernoulli {rank_of(me['S_B_bern'], 110)}.")
        L.append(f"\nSchur-complement variant (intercept marginalised rather than plugged in) differs from the brief's "
                 f"Bernoulli KL by at most {100 * np.max(np.abs(bern.S_B_bern_schur - bern.S_B_bern) / bern.S_B_bern.replace(0, np.nan)):.1f} % per draw.\n")
        L.append("*Reading.* {BERN_READING}\n")

    # ---------------------------------------------------------------- 6. sensitivity
    L.append("## 6. Sample size, conditioning, floor\n")
    if not nsw.empty:
        nsw = nsw.copy()
        nsw["short"] = nsw["rule_name"].map(SHORT)
        L.append("**n-sweep** (S_B, mean over 10 draws x 5 subsample seeds):\n")
        L.append("| board | n | Life | Diamoeba | Serviettes | Vote | order |")
        L.append("|---|---|---|---|---|---|---|")
        stable = {}
        for size in SIZES:
            orders = []
            for n in sorted(nsw.n.unique()):
                d = nsw[(nsw["size"] == size) & (nsw.n == n)].groupby("short")["S_B"].mean()
                if d.empty:
                    continue
                o = " > ".join(d.sort_values(ascending=False).index)
                orders.append(o)
                L.append(f"| {size} | {n} | {d.get('Life', np.nan):.0f} | {d.get('Diamoeba', np.nan):.0f} | "
                         f"{d.get('Serviettes', np.nan):.0f} | {d.get('Vote', np.nan):.0f} | {o} |")
            stable[size] = len(set(orders)) == 1
        L.append("\nOrdering stable across n: " + ", ".join(f"{s}: {'yes' if v else 'no'}" for s, v in stable.items()) + ".\n")
    if not cond.empty:
        L.append("**Conditioning** (full-data G; Spearman with published S over rule means):\n")
        L.append("| set | log10 cond(G) | effective rank | fraction of ‖W‖² in g_k < 100 lambda |")
        L.append("|---|---|---|---|")
        for lab, sel in (("ECA w63 (88)", (cond.kind == "eca") & (cond["size"] == 63)),
                         ("ECA w64 (88)", (cond.kind == "eca") & (cond["size"] == 64)),
                         ("2D reference (rule x board)", cond.kind == "ca2d")):
            d = cond[sel].replace([np.inf, -np.inf], np.nan)
            keys = ["rule", "size"] if lab.startswith("2D") else ["rule"]
            m = d.groupby(keys)[["S_full", "log10_cond", "eff_rank", "frac_w_small"]].mean()
            vals = []
            for c in ("log10_cond", "eff_rank", "frac_w_small"):
                mm = m[["S_full", c]].dropna()
                vals.append(f"{spearmanr(mm.S_full, mm[c]).statistic:.3f} (n={len(mm)})")
            L.append(f"| {lab} | " + " | ".join(vals) + " |")
        L.append("\nIn 1D, cond(G) is set by the float32 null space (rank <= 32 of 256), so log10 cond is ~15-17 "
                 "for every live rule and carries no information about the dynamics.\n")
    if not floor.empty:
        floor = floor.copy()
        floor["short"] = floor["rule_name"].map(SHORT)
        L.append("**Floor sensitivity** (2D reference rules, S_B at sigma^2 floor 1e-6 vs 1e-4 x var(y_d)):\n")
        fm = floor.groupby(["size", "short"])[["S_B_1e-6", "S_B_1e-4", "delta", "n_floor_1e-6", "n_floor_1e-4"]].mean()
        nz = fm[fm["delta"].abs() > 1e-9]
        L.append(f"Cells (rule x board) whose mean S_B changes: {len(nz)} of {len(fm)}; largest |change| "
                 f"{fm['delta'].abs().max():.2f} bits.")
        rk = []
        for size in SIZES:
            if size not in fm.index.get_level_values(0):
                continue
            d = fm.loc[size]
            same = list(d["S_B_1e-6"].sort_values().index) == list(d["S_B_1e-4"].sort_values().index)
            rk.append(f"{size}: {'unchanged' if same else 'CHANGED'}")
        L.append("Ranking of the twelve rules: " + ", ".join(rk) + ".")
        if "S_B_bern_1e-4" in floor:
            dbern = (floor["S_B_bern_1e-4"] - floor["S_B_bern_1e-6"]).abs()
            L.append(f"Bernoulli arm: largest per-draw |change| {dbern.max():.2f} bits; "
                     f"{int(floor['bern_horizons_rerun'].sum())} horizons re-fitted.")
        for _, r in nz.iterrows():
            pass
        if len(nz):
            L.append("\n| board | rule | S_B (1e-6) | S_B (1e-4) | change | floor hits per draw (1e-6) |")
            L.append("|---|---|---|---|---|---|")
            for (size, r), row in nz.iterrows():
                L.append(f"| {size} | {r} | {row['S_B_1e-6']:.0f} | {row['S_B_1e-4']:.0f} | {row['delta']:+.1f} | {row['n_floor_1e-6']:.1f} |")
        L.append("")
    L.append("*Reading.* {SENS_READING}\n")

    # ---------------------------------------------------------------- 7. counts
    L.append("## 7. Non-converged fits and floor hits\n")
    g = ph.groupby(["kind", "arm"])[["converged", "floor_hit", "alpha_inf", "degenerate"]].agg(
        lambda s: int(s.sum()) if s.name != "converged" else int((1 - s).sum()))
    tot = ph.groupby(["kind", "arm"]).size()
    L.append("| set | arm | horizon fits | non-converged | floor hits | alpha -> inf | degenerate (constant target) |")
    L.append("|---|---|---|---|---|---|---|")
    for (k, a), row in g.iterrows():
        L.append(f"| {k} | {a} | {tot[(k, a)]} | {row.converged} | {row.floor_hit} | {row.alpha_inf} | {row.degenerate} |")
    L.append("\n2D reference rules, per rule (all boards and draws; Gaussian floor 1e-6 / Bernoulli):\n")
    L.append("| rule | Gaussian non-conv | Gaussian floor hits | Gaussian alpha->inf | Bernoulli non-conv | Bernoulli floor hits | degenerate |")
    L.append("|---|---|---|---|---|---|---|")
    p2d = ph[ph.kind == "ca2d"].copy()
    p2d["short"] = p2d["rule_name"].map(SHORT)
    for r in (ORDER if not p2d.empty else []):
        gg = p2d[(p2d.short == r) & (p2d.arm == "gauss")]
        bb = p2d[(p2d.short == r) & (p2d.arm == "bern")]
        if gg.empty:
            continue
        L.append(f"| {r} | {int((1 - gg.converged).sum())} | {int(gg.floor_hit.sum())} | {int(gg.alpha_inf.sum())} | "
                 f"{int((1 - bb.converged).sum())} | {int(bb.floor_hit.sum())} | {int(gg.degenerate.sum())} |")
    pe = ph[(ph.kind == "eca") & (ph.arm == "gauss")]
    nc = pe[pe.converged == 0].groupby(["size", "rule"]).size()
    L.append(f"\nECA (Gaussian): non-converged horizons occur in {len(nc)} (width, rule) cells, at most "
             f"{int(nc.max()) if len(nc) else 0} per cell; the full list is in per_horizon.csv (converged = 0). "
             "In a spot check (rule 30, w64, draw 0) running the two non-converged horizons to 20,000 iterations "
             "changed S_B by 3e-7 bits: they are slow drifts towards alpha -> inf with KL_d < 0.2 bits.\n")

    # ---------------------------------------------------------------- 8. timing
    L.append("## 8. Wall clock\n")
    L.append("| stage | tasks | workers | wall clock |")
    L.append("|---|---|---|---|")
    L.append("| Step 0 tests (incl. 40-digit check) | 3 | 1 | 232 s |")
    for lab in ("eca_w63", "eca_w64", "ca2d_reference"):
        p = os.path.join(OUT, "parts", f"{lab}.timing.json")
        if os.path.exists(p):
            t = json.load(open(p))
            L.append(f"| {lab} | {t['tasks']} | {t['workers']} | {t['wall_s'] / 60:.1f} min |")
    L.append("\nApple M1 Max, CPU only: reservoir forward passes in float32 (the existing code's device), all readout "
             "algebra in float64. Each worker is single-threaded.\n")

    txt = "\n".join(L)
    readings = os.path.join(OUT, "parts", "readings.json")
    if os.path.exists(readings):
        for k, v in json.load(open(readings)).items():
            txt = txt.replace("{" + k + "}", v)
    with open(os.path.join(OUT, "SUMMARY.md"), "w") as f:
        f.write(txt)
    print(txt)


if __name__ == "__main__":
    main()
