"""SUMMARY.md, stepR_*.csv and per_horizon.csv for results/shared_lag/."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(_HERE, "..", "learnable-novelty", "src"))
OUT = os.path.join(_HERE, "..", "results", "shared_lag")
BR = os.path.join(_HERE, "..", "results", "bayes_ridge")
CR = os.path.join(_HERE, "..", "results", "chain_rule")
SHORT = {"Life (B3/S23)": "Life", "HighLife (B36/S23)": "HighLife", "DayNight (B3678/S34678)": "DayNight",
         "Seeds (B2/S)": "Seeds", "LwoD (B3/S012345678)": "LwoD", "Maze (B3/S12345)": "Maze",
         "Vote (B5678/S45678)": "Vote", "Stains (B3678/S235678)": "Stains", "Null (B/S)": "Null",
         "Serviettes (B234/S)": "Serviettes", "Coral (B3/S45678)": "Coral",
         "Diamoeba (B35678/S5678)": "Diamoeba"}
ORDER = list(SHORT.values())
READ = {}


def rd(k):
    return READ.get(k, "{" + k + "}")


def ms(x, f="{:.0f}"):
    return f"{f.format(np.mean(x))} ± {f.format(np.std(x))}"


def wmedian(x, w):
    o = np.argsort(x)
    cw = np.cumsum(w[o])
    return x[o][np.searchsorted(cw, 0.5 * cw[-1])]


def main():
    rp = os.path.join(OUT, "readings.json")
    if os.path.exists(rp):
        READ.update(json.load(open(rp)))
    null = json.load(open(os.path.join(OUT, "T5_null_reference.json")))
    S = ["# Shared-lag Bernoulli estimator: summary\n",
         "S_SL = shared-lag estimator (frozen specification). S_CR = last round's chain-rule estimator. S_PH = "
         "per-horizon Bernoulli arm. S = published spectral code at n_fixed (float64). All in bits. Deviations and "
         "implementation choices: DEVIATIONS.md.\n"]
    # 1. Step 0
    s0 = open(os.path.join(OUT, "step0_mechanism.md")).read().splitlines()
    i = [k for k, l in enumerate(s0) if l.startswith("| rule | tau")][0]
    S.append("## 1. Step 0: mechanism check (S_CR refits, 32x32, draws 0-2)\n")
    S += s0[i:i + 17]
    S.append("")
    S.append("Rule convention for the held-out sets: as in the 611-rule scan, B0 excluded, nonempty birth set, any "
             "survival set (step0_mechanism.md).\n")
    S.append(f"*Reading.* {rd('S1')}\n")
    # 2. T
    tb = open(os.path.join(OUT, "testbed_T.md")).read().splitlines()
    i = tb.index("## Pass / fail")
    S.append("## 2. Test bed T\n")
    S += tb[i + 2:i + 11]
    S.append(f"\n*Reading.* {rd('S2')}\n")
    # 3./4. H
    H = pd.read_csv(os.path.join(OUT, "stepH.csv"))
    rt = json.load(open(os.path.join(OUT, "stepH_runtime.json")))
    sets = json.load(open(os.path.join(OUT, "stepH_rule_sets.json")))
    H["log_ratio"] = np.log(H.S_SL / H.S_CR)
    valid = H[(H.S_SL > 0) & (H.S_CR > 0)]
    excl = len(H) - len(valid)
    per_rule = valid.groupby(["set", "rule"]).agg(lr=("log_ratio", "mean"), activity=("activity", "first"),
                                                  density=("density", "first")).reset_index()
    a = per_rule[per_rule.set == "H-empty"].lr.values
    b = per_rule[per_rule.set == "H-random"].lr.values
    rng = np.random.default_rng(20261004)
    diffs = np.array([wmedian(a, rng.dirichlet(np.ones(len(a)))) - wmedian(b, rng.dirichlet(np.ones(len(b))))
                      for _ in range(10000)])
    lo, hi = np.quantile(diffs, [0.025, 0.975])
    point = np.median(a) - np.median(b)
    h1 = hi < 0
    S.append("## 3. Pre-registered predictions on held-out rules\n")
    S.append(f"Rule-draws scored: {len(H)} ({H[H.set == 'H-random'].rule.nunique()} H-random rules, "
             f"{H[H.set == 'H-empty'].rule.nunique()} H-empty rules, 2 draws each). Runtime projection after the 20-draw "
             f"pilot: {rt['projected_total_h']:.1f} h; sets {'cut to 100 / 20' if rt['cut'] else 'not cut'}.\n")
    S.append(f"**H1** (log(S_SL / S_CR) lower in H-empty than in H-random). Median per-rule log ratio: H-empty "
             f"{np.median(a):+.3f} (n = {len(a)} rules), H-random {np.median(b):+.3f} (n = {len(b)}); difference "
             f"{point:+.3f}, 95 % Bayesian-bootstrap interval [{lo:+.3f}, {hi:+.3f}]. Rule-draws excluded for a zero score: "
             f"{excl}. **{'HELD' if h1 else 'NOT HELD'}**.\n")
    thr = null["2D_p0.5"]["S_SL_95"]
    low = H[H.activity < 1e-3]
    frac = (low.S_SL <= thr).mean() if len(low) else np.nan
    h2 = bool(len(low) and frac >= 0.9)
    S.append(f"**H2** (frozen rules at the null). Rule-draws with activity < 0.001: {len(low)} "
             f"({low.rule.nunique()} rules; H-random {int((low.set == 'H-random').sum())}, H-empty {int((low.set == 'H-empty').sum())}). "
             f"At or below the T5 2D null 95th percentile ({thr:.1f} bits): {int((low.S_SL <= thr).sum())} = {100 * frac:.1f} %. "
             f"S_SL among them: median {low.S_SL.median():.1f}, max {low.S_SL.max():.1f} bits. **{'HELD' if h2 else 'NOT HELD'}**.\n")
    S.append(f"*Reading.* {rd('S3')}\n")
    S.append("## 4. Held-out descriptive results\n")
    hr = H[H.set == "H-random"].groupby("rule").agg(S_SL=("S_SL", "mean"), S_CR=("S_CR", "mean"), S=("S", "mean"),
                                                   K_b=("K_b", "mean"), activity=("activity", "first"),
                                                   density=("density", "first"),
                                                   frac_sep=("frac_separated", "mean"))
    S.append(f"Spearman over {len(hr)} H-random rules (means over draws):\n")
    S.append("| score | with activity | with density |")
    S.append("|---|---|---|")
    for c in ("S_SL", "S_CR", "S"):
        S.append(f"| {c} | {spearmanr(hr[c], hr.activity).statistic:+.3f} | {spearmanr(hr[c], hr.density).statistic:+.3f} |")
    S.append("\nTop ten H-random rules by S_SL:\n")
    S.append("| rank | rule | S_SL | K^beta | S_CR | S | activity | density |")
    S.append("|---|---|---|---|---|---|---|---|")
    for k, (r, v) in enumerate(hr.sort_values("S_SL", ascending=False).head(10).iterrows()):
        S.append(f"| {k + 1} | {r} | {v.S_SL:.0f} | {v.K_b:.1f} | {v.S_CR:.0f} | {v.S:.2f} | {v.activity:.4f} | {v.density:.3f} |")
    he = H[H.set == "H-empty"].groupby("rule").agg(S_SL=("S_SL", "mean"), S_CR=("S_CR", "mean"), activity=("activity", "first"))
    S.append(f"\nH-empty: median S_SL {he.S_SL.median():.0f} (H-random {hr.S_SL.median():.0f}); median S_CR {he.S_CR.median():.0f} "
             f"(H-random {hr.S_CR.median():.0f}).")
    R2 = pd.read_csv(os.path.join(OUT, "stepR_2d.part.csv"))
    R2["short"] = R2.rule.map(SHORT)
    ref32 = R2[R2["size"] == 32].groupby("short").S_SL.mean()
    dist = np.sort(hr.S_SL.values)
    S.append("\nReference rules (Step R, 32x32, mean of draws 0-4) placed in the H-random S_SL distribution "
             f"({len(dist)} rules; rank 1 = highest):\n")
    S.append("| rule | S_SL | would rank | percentile |")
    S.append("|---|---|---|---|")
    for r in ("Life", "HighLife", "DayNight", "Diamoeba", "Coral"):
        v = ref32[r]
        S.append(f"| {r} | {v:.0f} | {int((dist > v).sum()) + 1} of {len(dist) + 1} | {100 * (dist < v).mean():.0f} |")
    S.append(f"\n*Reading.* {rd('S4')}\n")
    # 5. R
    ca = pd.read_csv(os.path.join(BR, "ca2d_reference.csv"))[["rule_name", "size", "run", "S_nfixed"]].rename(columns={"rule_name": "rule", "S_nfixed": "S"})
    be = pd.read_csv(os.path.join(BR, "bernoulli.csv"))
    ph2 = be[be.kind == "ca2d"][["rule_name", "size", "run", "S_B_bern"]].rename(columns={"rule_name": "rule", "S_B_bern": "S_PH"})
    c2 = pd.read_csv(os.path.join(CR, "stepC_2d.csv"))[["rule", "size", "run", "S_CR"]]
    R2 = R2.merge(ca, on=["rule", "size", "run"], how="left").merge(ph2, on=["rule", "size", "run"], how="left") \
           .merge(c2, on=["rule", "size", "run"], how="left")
    R2.to_csv(os.path.join(OUT, "stepR_2d.csv"), index=False)
    S.append("## 5. Step R: reference rules and 1D (not held-out)\n")
    S.append("2D, draws 0-4, mean ± s.d. beta_1 is the shared coefficient on y_(tau-1).\n")
    S.append("| board | rule | S | S_PH | S_CR | S_SL | K^beta | sum K^h | beta_1 | separated horizons |")
    S.append("|---|---|---|---|---|---|---|---|---|---|")
    for size in (32, 64):
        for r in ORDER:
            d = R2[(R2["size"] == size) & (R2.short == r)]
            S.append(f"| {size} | {r} | {ms(d.S, '{:.2f}')} | {ms(d.S_PH)} | {ms(d.S_CR)} | {ms(d.S_SL)} | {ms(d.K_b, '{:.1f}')} | "
                     f"{ms(d.K_h_sum)} | {d.beta1.mean():+.2f} | {d.frac_separated.mean():.2f} |")
    S.append("")

    def paired(x, y, size):
        a_ = R2[(R2.short == x) & (R2["size"] == size)].set_index("run").S_SL
        b_ = R2[(R2.short == y) & (R2["size"] == size)].set_index("run").S_SL
        d = (a_ - b_).dropna()
        return d.mean(), d.std(ddof=1) / np.sqrt(len(d)), int((d < 0).sum()), len(d)

    r1 = True
    lines = []
    for size in (32, 64):
        for x in ("Seeds", "Serviettes"):
            m_, se, k, n = paired(x, "Life", size)
            r1 &= m_ < 0 and R2[(R2.short == x) & (R2["size"] == size)].S_SL.mean() < R2[(R2.short == "Life") & (R2["size"] == size)].S_SL.mean()
            lines.append(f"{x} - Life at {size}: {m_:+.0f} ± {se:.0f} ({k}/{n} draws below)")
    S.append(f"**R1** (retest of C2, not held-out: Seeds and Serviettes below Life at both boards): "
             f"**{'HELD' if r1 else 'NOT HELD'}**. " + "; ".join(lines) + ".")
    oth = []
    for size in (32, 64):
        for x in ("Diamoeba", "Coral"):
            m_, se, k, n = paired(x, "Life", size)
            oth.append(f"{x} - Life at {size}: {m_:+.0f} ± {se:.0f} ({k}/{n} draws below Life)")
    S.append("Other comparisons under S_SL: " + "; ".join(oth) + ".\n")
    # 1D
    E = pd.read_csv(os.path.join(OUT, "stepR_eca.part.csv"))
    E["rule"] = E.rule.astype(int)
    e63 = pd.read_csv(os.path.join(BR, "eca_w63.csv"))[["rule", "run", "S_nfixed", "S_B_bern"]].rename(columns={"S_nfixed": "S", "S_B_bern": "S_PH"})
    ce = pd.read_csv(os.path.join(CR, "stepC_eca.csv"))[["rule", "run", "S_CR"]]
    E = E.merge(e63, on=["rule", "run"], how="left").merge(ce, on=["rule", "run"], how="left")
    E.to_csv(os.path.join(OUT, "stepR_eca.csv"), index=False)
    m = E.groupby("rule")[["S", "S_PH", "S_CR", "S_SL", "K_b", "frac_separated"]].mean()
    rank = lambda s, k: int((s > s[k]).sum() + 1)
    t1d = null["1D_p0.5"]["S_SL_95"]
    S.append(f"1D, width 63, 10 draws. Rank of rule 110 (of 88): S {rank(m.S, 110)}, S_PH {rank(m.S_PH, 110)}, "
             f"S_CR {rank(m.S_CR, 110)}, S_SL {rank(m.S_SL, 110)}. Spearman S_SL vs S {spearmanr(m.S_SL, m.S).statistic:.3f}, "
             f"vs S_CR {spearmanr(m.S_SL, m.S_CR).statistic:.3f}. Rules with mean S_SL at or below the T5 1D null 95th "
             f"percentile ({t1d:.1f} bits): {int((m.S_SL <= t1d).sum())}.\n")
    S.append("| rank | S | | S_CR | | S_SL | | K^beta |")
    S.append("|---|---|---|---|---|---|---|---|")
    ts, tc, tl = (m[k].sort_values(ascending=False).head(10) for k in ("S", "S_CR", "S_SL"))
    for k in range(10):
        S.append(f"| {k + 1} | {ts.index[k]} | {ts.iloc[k]:.2f} | {tc.index[k]} | {tc.iloc[k]:.0f} | {tl.index[k]} | {tl.iloc[k]:.0f} | {m.loc[tl.index[k], 'K_b']:.1f} |")
    from plot.eca import WOLFRAM_CLASS
    cl = m.copy()
    cl["cls"] = cl.index.map(WOLFRAM_CLASS)
    cm = cl.dropna(subset=["cls"]).groupby("cls")[["S", "S_CR", "S_SL"]].mean()
    S.append("\nWolfram-class means (20 classified rules): " + "; ".join(
        f"class {int(k)}: S {v.S:.1f}, S_CR {v.S_CR:.0f}, S_SL {v.S_SL:.0f}" for k, v in cm.iterrows()) + ".\n")
    S.append(f"*Reading.* {rd('S5')}\n")
    # per_horizon
    ph = pd.concat([pd.read_csv(os.path.join(OUT, "stepH_per_horizon.part.csv")).assign(stage="H"),
                    pd.read_csv(os.path.join(OUT, "stepR_per_horizon.part.csv")).assign(stage="R")], ignore_index=True)
    ph.to_csv(os.path.join(OUT, "per_horizon.csv"), index=False)
    # 6. counts
    T = pd.read_csv(os.path.join(OUT, "T_fits.csv"))
    S.append("## 6. Non-converged fits, cap and floor hits, separated horizons\n")
    S.append("| set | joint fits | MacKay non-converged | Newton non-convergence (solves) | beta capped | beta floor | alpha_h capped (horizons) | alpha_h floor | separated horizons |")
    S.append("|---|---|---|---|---|---|---|---|---|")
    T = T[T.case != "F64"]
    for lab, d in (("Test bed T", T), ("Step H", H), ("Step R 2D", R2), ("Step R 1D", E)):
        sep = (d.n_separated.sum() / d.n_horizons.sum()) if "n_separated" in d else (d.frac_separated * d.n_horizons).sum() / d.n_horizons.sum()
        S.append(f"| {lab} | {len(d)} | {int((1 - d.converged).sum())} | {int(d.newton_fail.sum())} | {int(d.cap_b.sum())} | "
                 f"{int(d.floor_b.sum())} | {int(d.n_cap_h.sum())} | {int(d.n_floor_h.sum())} | {100 * sep:.1f} % |")
    S.append("\nFraction of separated horizons per 2D reference rule (Step R, both boards): " + ", ".join(
        f"{r} {R2[R2.short == r].frac_separated.mean():.2f}" for r in ORDER) + ".")
    S.append(f"Held-out: H-random {H[H.set == 'H-random'].frac_separated.mean():.2f}, H-empty "
             f"{H[H.set == 'H-empty'].frac_separated.mean():.2f}. 1D: {E.frac_separated.mean():.2f}.\n")
    S.append(f"*Reading.* {rd('S6')}\n")
    # 7. timing
    S.append("## 7. Wall clock\n")
    S.append("| stage | wall clock |")
    S.append("|---|---|")
    S.append("| Step 0 | 1.2 min |")
    for f_, k, lab in (("timing_T.json", "T", "Test bed T"), ("timing_H.json", "H", "Step H"), ("timing_R.json", "R", "Step R")):
        p = os.path.join(OUT, f_)
        if os.path.exists(p):
            S.append(f"| {lab} | {json.load(open(p))[k] / 60:.1f} min |")
    S.append("\nApple M1 Max, 9 single-threaded workers, float64 readout algebra.\n")
    txt = "\n".join(S)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
