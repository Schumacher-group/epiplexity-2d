"""testbed_A.md, A*.csv, stepC_*.csv and SUMMARY.md for results/chain_rule/."""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.join(_HERE, "..", "learnable-novelty", "src"))
OUT = os.path.join(_HERE, "..", "results", "chain_rule")
BR = os.path.join(_HERE, "..", "results", "bayes_ridge")
SHORT = {"Life (B3/S23)": "Life", "HighLife (B36/S23)": "HighLife", "DayNight (B3678/S34678)": "DayNight",
         "Seeds (B2/S)": "Seeds", "LwoD (B3/S012345678)": "LwoD", "Maze (B3/S12345)": "Maze",
         "Vote (B5678/S45678)": "Vote", "Stains (B3678/S235678)": "Stains", "Null (B/S)": "Null",
         "Serviettes (B234/S)": "Serviettes", "Coral (B3/S45678)": "Coral",
         "Diamoeba (B35678/S5678)": "Diamoeba"}
ORDER = list(SHORT.values())
SIZES = [16, 24, 32, 48, 64]
READ = {}


def rd(k):
    return READ.get(k, "{" + k + "}")


def ms(x, f="{:.1f}"):
    return f"{f.format(np.mean(x))} ± {f.format(np.std(x))}"


def rank_of(s, key):
    return int((s > s[key]).sum() + 1)


def q(x):
    x = np.asarray(x)
    if x.size == 0:
        return "n = 0"
    return (f"median {np.median(x):.3f}, IQR {np.quantile(x, .25):.3f}-{np.quantile(x, .75):.3f}, "
            f"range {x.min():.3f}-{x.max():.3f} (n = {x.size})")


def testbed_A(L_sum):
    A = pd.read_csv(os.path.join(OUT, "A_per_horizon.csv"))
    import chain_rule_tables as T

    L = ["# Test bed A: 1D table reference\n",
         "88 ECA rules, width 63, 10 draws, n_fixed = 32,256 (all samples at width 63), same subsamples as the "
         "main run. Per-horizon values in A_per_horizon.csv. Degenerate (constant-target) horizons are "
         "excluded from ratios and flagged.\n"]
    # ---- A1
    n = np.full(32, 1000.0)
    det = T.a1_horizon(n, np.array([1000.0] * 12 + [0.0] * 20))
    com = T.a1_horizon(n, np.random.default_rng(1).binomial(1000, 0.3, 32).astype(float))
    target = 32 * (-(12 / 32) * math.log2(12 / 32) - (20 / 32) * math.log2(20 / 32))
    live = A[A.degenerate == 0]
    L.append("## A1. Exact Beta-binomial reference\n")
    L.append("Sanity checks (32 windows, n_w = 1000):\n")
    L.append(f"- 32 deterministic windows, 12 mapping to 1: KL = {det['kl'] / math.log(2):.4f} bits "
             f"(target 32 x H2(12/32) = {target:.4f}); a = {det['a']:.2e}, b = {det['b']:.2e} (lower bound hit: {det['bound_lo']}).")
    L.append(f"- Windows sharing one rate (Binomial(1000, 0.3)): KL = {com['kl'] / math.log(2):.4f} bits; "
             f"a = {com['a']:.2e}, b = {com['b']:.2e} (upper bound hit: {com['bound_hi']}, treated as a concentrated prior).\n")
    L.append(f"Real data: {len(A)} horizon fits, {int(A.degenerate.sum())} degenerate. Lower-bound hits (a or b = 1e-8): "
             f"{int(live.A1_bound_lo.sum())}; upper-bound hits (KL set to 0): {int(live.A1_bound_hi.sum())}; "
             f"largest clipped negative KL term: {live.A1_clipped.min():.2e} nats.\n")
    A[["rule", "run", "tau", "windows", "separated", "degenerate", "A1_kl_bits", "A1_a", "A1_b", "A1_bound_lo",
       "A1_bound_hi", "A1_clipped"]].to_csv(os.path.join(OUT, "A1.csv"), index=False)
    # ---- A2
    L.append("## A2. Laplace accuracy (logistic-normal per horizon)\n")
    ok = live[live.A2_kl_exact_bits > 1e-6].copy()
    ok["r_lap"] = ok.A2_kl_laplace_bits / ok.A2_kl_exact_bits
    ok["r_mk"] = ok.A2_kl_mackay_bits / ok.A2_kl_exact_bits
    nz = int((live.A2_kl_exact_bits <= 1e-6).sum())
    L.append(f"Exact type-II ML hyperparameters (mu0, alpha); KL(q_w || prior) summed over windows, exactly by "
             f"quadrature and by per-window Laplace at those hyperparameters. 'MacKay' = the Laplace/MacKay fit "
             f"with its own hyperparameters (flat intercept, Schur, one group on window indicators). Ratios "
             f"exclude {nz} horizons with exact KL <= 1e-6 bits. Hyperparameter bound hits: {int(live.A2_bound.sum())}.\n")
    L.append("| horizons | Laplace / exact (same hyperparameters) | MacKay-Laplace / exact |")
    L.append("|---|---|---|")
    for lab, sel in (("completely separated", ok.separated == 1), ("not separated", ok.separated == 0)):
        L.append(f"| {lab} | {q(ok[sel].r_lap)} | {q(ok[sel].r_mk)} |")
    tot = live.groupby(["rule", "run"])[["A2_kl_exact_bits", "A2_kl_laplace_bits", "A2_kl_mackay_bits"]].sum()
    L.append(f"\nSummed over the 32 horizons per (rule, draw): Laplace / exact {q((tot.A2_kl_laplace_bits / tot.A2_kl_exact_bits).replace([np.inf], np.nan).dropna())}; "
             f"MacKay / exact {q((tot.A2_kl_mackay_bits / tot.A2_kl_exact_bits).replace([np.inf], np.nan).dropna())}.\n")
    L.append(f"*Reading.* {rd('A2')}\n")
    ok[["rule", "run", "tau", "separated", "A2_kl_exact_bits", "A2_kl_laplace_bits", "A2_kl_mackay_bits", "A2_mu0",
        "A2_alpha", "A2_bound", "r_lap", "r_mk"]].to_csv(os.path.join(OUT, "A2.csv"), index=False)
    # ---- A3
    L.append("## A3. Basis effect (reservoir features vs 32 window indicators)\n")
    draw = A.groupby(["rule", "run"])[["A1_kl_bits", "ind_cr_bits", "ind_ph_bits", "ind_phs_bits", "res_cr_bits",
                                       "res_phs_bits"]].sum().reset_index()
    saved = pd.read_csv(os.path.join(BR, "bernoulli.csv"))
    saved = saved[saved.kind == "eca"][["rule", "run", "S_B_bern"]].rename(columns={"S_B_bern": "res_ph_bits"})
    saved["rule"] = saved.rule.astype(int)
    draw = draw.merge(saved, on=["rule", "run"], how="left")
    g = draw.groupby("rule")
    per = g.mean().drop(columns="run")
    cv = (g.std(ddof=0) / g.mean()).drop(columns="run").add_suffix("_cv")
    per = per.join(cv)
    per["diff_ph_res_minus_ind"] = per.res_ph_bits - per.ind_ph_bits
    per["diff_cr_res_minus_ind"] = per.res_cr_bits - per.ind_cr_bits
    per.to_csv(os.path.join(OUT, "A3.csv"))
    pairs = [("S_PH: reservoir vs indicator", "res_ph_bits", "ind_ph_bits"),
             ("S_CR: reservoir vs indicator", "res_cr_bits", "ind_cr_bits"),
             ("indicator S_PH vs A1 (sum over horizons)", "ind_ph_bits", "A1_kl_bits"),
             ("(also) S_PH^S: reservoir vs indicator", "res_phs_bits", "ind_phs_bits"),
             ("(also) indicator S_CR vs A1", "ind_cr_bits", "A1_kl_bits"),
             ("(also) reservoir S_CR vs A1", "res_cr_bits", "A1_kl_bits")]
    L.append("Spearman over the 88 rule means:\n")
    L.append("| pair | Spearman | median per-rule difference (first - second, bits) |")
    L.append("|---|---|---|")
    tabA3 = []
    for lab, a, b in pairs:
        rho = spearmanr(per[a], per[b]).statistic
        tabA3.append((lab, rho))
        L.append(f"| {lab} | {rho:.3f} | {np.median(per[a] - per[b]):+.1f} |")
    L.append("\nCoefficient of variation across draws (median over rules): " + ", ".join(
        f"{c.replace('_bits', '')} {per[c + '_cv'].median():.3f}" for c in ["A1_kl_bits", "ind_ph_bits", "ind_cr_bits", "res_ph_bits", "res_cr_bits"]) + ".")
    L.append("Rank of rule 110 (of 88): " + ", ".join(f"{c.replace('_bits', '')} {rank_of(per[c], 110)}" for c in
                                                   ["A1_kl_bits", "ind_ph_bits", "ind_cr_bits", "res_ph_bits", "res_cr_bits"]) + ".\n")
    L.append(f"*Reading.* {rd('A3')}\n")
    L.append("Per-rule means, CVs and differences: A3.csv.\n")
    t = json.load(open(os.path.join(OUT, "timing_A.json")))
    L.append(f"Wall clock (Test bed A together with the Step C ECA fits): {t['A_and_C_eca'] / 60:.1f} min.\n")
    open(os.path.join(OUT, "testbed_A.md"), "w").write("\n".join(L))
    # rows for SUMMARY
    L_sum.append("## 3. Test bed A\n")
    L_sum.append("| A3 correlation (88 rules) | Spearman |")
    L_sum.append("|---|---|")
    for lab, rho in tabA3[:3]:
        L_sum.append(f"| {lab} | {rho:.3f} |")
    L_sum.append("\n| A2 horizons | Laplace / exact | MacKay-Laplace / exact |")
    L_sum.append("|---|---|---|")
    for lab, sel in (("completely separated", ok.separated == 1), ("not separated", ok.separated == 0)):
        L_sum.append(f"| {lab} | median {ok[sel].r_lap.median():.3f} (IQR {ok[sel].r_lap.quantile(.25):.3f}-{ok[sel].r_lap.quantile(.75):.3f}) | "
                     f"median {ok[sel].r_mk.median():.3f} (IQR {ok[sel].r_mk.quantile(.25):.3f}-{ok[sel].r_mk.quantile(.75):.3f}) |")
    L_sum.append(f"\nA1 sanity: deterministic 12/32 windows {det['kl'] / math.log(2):.3f} bits (target {target:.3f}); common rate {com['kl'] / math.log(2):.3f} bits.\n")
    L_sum.append(f"*Reading.* {rd('S3')}\n")
    return per


def step_C(L_sum):
    pe = pd.read_csv(os.path.join(OUT, "stepC_eca_per_horizon.part.csv"))
    p2 = pd.read_csv(os.path.join(OUT, "stepC_2d_per_horizon.part.csv"))
    ph = pd.concat([pe.assign(rule=pe.rule.astype(str)), p2], ignore_index=True)
    ph.to_csv(os.path.join(OUT, "stepC_per_horizon.csv"), index=False)
    null = json.load(open(os.path.join(OUT, "B1_null_reference.json")))

    def per_draw(d, keys):
        live = d[d.degenerate == 0]
        agg = d.groupby(keys).agg(S_CR=("kl_bits", "sum"), S_PH_S=("phs_kl_bits", "sum"),
                                  n_nonconv=("converged", lambda s: int((1 - s).sum())),
                                  n_cap_h=("cap_h", "sum"), n_cap_y=("cap_y", "sum"),
                                  n_floor_h=("floor_h", "sum"), n_floor_y=("floor_y", "sum"),
                                  n_degenerate=("degenerate", "sum"), n_newton_fail=("newton_fail", "sum"))
        agg["frac_cap_h"] = live.groupby(keys).cap_h.mean()
        return agg.reset_index()

    # ECA
    e = per_draw(pe, ["rule", "run"])
    br63 = pd.read_csv(os.path.join(BR, "eca_w63.csv"))[["rule", "run", "S_nfixed", "S_B_bern"]]
    e = e.merge(br63.rename(columns={"S_B_bern": "S_PH"}), on=["rule", "run"], how="left")
    e["null_ref_95_p05"] = null["1D_p0.5"]["tot95"]
    e.to_csv(os.path.join(OUT, "stepC_eca.csv"), index=False)
    # 2D
    c = per_draw(p2, ["rule", "size", "run"])
    ref = pd.read_csv(os.path.join(BR, "ca2d_reference.csv"))[["rule_name", "size", "run", "S_nfixed", "S_B_bern"]]
    c = c.merge(ref.rename(columns={"rule_name": "rule", "S_B_bern": "S_PH"}), on=["rule", "size", "run"], how="left")
    c["null_ref_95_p05"] = null["2D_p0.5"]["tot95"]
    c["short"] = c.rule.map(SHORT)
    c.to_csv(os.path.join(OUT, "stepC_2d.csv"), index=False)

    # ---- section 4: 2D table
    L_sum.append("## 4. Step C: 2D reference rules\n")
    L_sum.append(f"Mean ± s.d. over 10 draws. S = published spectral code at n_fixed (float64). Null reference "
                 f"(B1, 2D Life features, iid targets, 32-horizon S_CR): median {null['2D_p0.5']['tot_median']:.1f} / 95th pct "
                 f"{null['2D_p0.5']['tot95']:.1f} bits at p = 0.5; {null['2D_p0.2']['tot_median']:.1f} / {null['2D_p0.2']['tot95']:.1f} at p = 0.2. "
                 f"alpha_h cap = fraction of non-degenerate horizons where the window features add nothing once the site's past is known.\n")
    L_sum.append("| board | rule | S | S_PH | S_PH^S | S_CR | alpha_h cap fraction |")
    L_sum.append("|---|---|---|---|---|---|---|")
    for size in SIZES:
        for r in ORDER:
            d = c[(c["size"] == size) & (c.short == r)]
            if d.empty:
                continue
            L_sum.append(f"| {size} | {r} | {ms(d.S_nfixed, '{:.2f}')} | {ms(d.S_PH, '{:.0f}')} | {ms(d.S_PH_S, '{:.0f}')} | "
                         f"{ms(d.S_CR, '{:.0f}')} | {d.frac_cap_h.mean():.2f} |")
    L_sum.append("\nOrder under S_CR per board: ")
    for size in SIZES:
        m = c[c["size"] == size].groupby("short").S_CR.mean().sort_values(ascending=False)
        L_sum.append(f"- {size}: " + " > ".join(m.index))
    L_sum.append(f"\n*Reading.* {rd('S4')}\n")

    # ---- section 5: C1-C3
    def mean(r, size, col):
        return c[(c.short == r) & (c["size"] == size)][col].mean()

    def paired(a, b, size, col="S_CR"):
        x = c[(c.short == a) & (c["size"] == size)].set_index("run")[col]
        y = c[(c.short == b) & (c["size"] == size)].set_index("run")[col]
        dd = (x - y).dropna()
        return dd.mean(), dd.std(ddof=1) / np.sqrt(len(dd)), int((dd < 0).sum()), len(dd)

    L_sum.append("## 5. Pre-registered expectations C1-C3\n")
    L_sum.append("| board | Life S_CR | Stains | Vote | Serviettes | Diamoeba | Coral | Coral/Life S_CR | Coral/Life S_PH | Coral/Life S_PH^S |")
    L_sum.append("|---|---|---|---|---|---|---|---|---|---|")
    c1 = c2 = c3 = True
    c3s = True
    for size in SIZES:
        life = mean("Life", size, "S_CR")
        st, vo, sv = mean("Stains", size, "S_CR"), mean("Vote", size, "S_CR"), mean("Serviettes", size, "S_CR")
        dm, co = mean("Diamoeba", size, "S_CR"), mean("Coral", size, "S_CR")
        r_cr = co / life
        r_ph = mean("Coral", size, "S_PH") / mean("Life", size, "S_PH")
        r_phs = mean("Coral", size, "S_PH_S") / mean("Life", size, "S_PH_S")
        c1 &= st < life and vo < life
        c2 &= sv < life
        c3 &= r_cr < r_ph
        c3s &= r_cr < r_phs
        L_sum.append(f"| {size} | {life:.0f} | {st:.0f} | {vo:.0f} | {sv:.0f} | {dm:.0f} | {co:.0f} | {r_cr:.3f} | {r_ph:.3f} | {r_phs:.3f} |")
    L_sum.append("")
    L_sum.append(f"- **C1** (Stains and Vote below Life at every board, S_CR): **{'HELD' if c1 else 'NOT HELD'}**.")
    L_sum.append(f"- **C2** (Serviettes below Life at every board): **{'HELD' if c2 else 'NOT HELD'}**.")
    L_sum.append(f"- **C3** (Coral/Life smaller under S_CR than under S_PH at every board): **{'HELD' if c3 else 'NOT HELD'}** "
                 f"(against S_PH^S: {'held' if c3s else 'not held'}).")
    dl = []
    for size in SIZES:
        dmn, se, k, n = paired("Life", "Diamoeba", size)
        dl.append(f"{size}: Diamoeba - Life {-dmn:+.0f} ± {se:.0f} bits ({n - k}/{n} draws Diamoeba > Life)")
    L_sum.append("- Diamoeba vs Life (no prediction): " + "; ".join(dl) + ".")
    pair_rows = []
    for size in SIZES:
        for a in ("Stains", "Vote", "Serviettes", "Diamoeba", "Coral"):
            dmn, se, k, n = paired(a, "Life", size)
            pair_rows.append({"size": size, "rule": a, "minus_Life_mean": dmn, "se": se, "draws_below_Life": k, "draws": n})
    pd.DataFrame(pair_rows).to_csv(os.path.join(OUT, "stepC_2d_paired_vs_life.csv"), index=False)
    L_sum.append(f"\n*Reading.* {rd('S5')}\n")

    # ---- section 6: ECA top ten
    m = e.groupby("rule")[["S_nfixed", "S_PH", "S_PH_S", "S_CR", "frac_cap_h"]].mean()
    L_sum.append("## 6. ECA (width 63) top ten\n")
    L_sum.append("| rank | S | | S_PH | | S_CR | | alpha_h cap fraction (S_CR rule) |")
    L_sum.append("|---|---|---|---|---|---|---|---|")
    ts, tp, tc = (m[k].sort_values(ascending=False).head(10) for k in ("S_nfixed", "S_PH", "S_CR"))
    for i in range(10):
        L_sum.append(f"| {i + 1} | {ts.index[i]} | {ts.iloc[i]:.2f} | {tp.index[i]} | {tp.iloc[i]:.0f} | {tc.index[i]} | "
                     f"{tc.iloc[i]:.0f} | {m.loc[tc.index[i], 'frac_cap_h']:.2f} |")
    from plot.eca import WOLFRAM_CLASS  # noqa: E402

    cls = m.copy()
    cls["cls"] = cls.index.map(WOLFRAM_CLASS)
    cm = cls.dropna(subset=["cls"]).groupby("cls")[["S_nfixed", "S_PH", "S_CR"]].mean()
    L_sum.append(f"\nRank of rule 110 (of 88): S {rank_of(m.S_nfixed, 110)}, S_PH {rank_of(m.S_PH, 110)}, "
                 f"S_PH^S {rank_of(m.S_PH_S, 110)}, S_CR {rank_of(m.S_CR, 110)}. Spearman over 88 rules: S vs S_CR "
                 f"{spearmanr(m.S_nfixed, m.S_CR).statistic:.3f}, S_PH vs S_CR {spearmanr(m.S_PH, m.S_CR).statistic:.3f}. "
                 f"Null reference (1D rule-30 features, p = 0.5): 95th pct {null['1D_p0.5']['tot95']:.1f} bits; rules with mean "
                 f"S_CR below it: {int((m.S_CR < null['1D_p0.5']['tot95']).sum())}.")
    L_sum.append("Wolfram-class means (20 classified rules): " + "; ".join(
        f"class {int(k)}: S {r.S_nfixed:.1f}, S_PH {r.S_PH:.0f}, S_CR {r.S_CR:.0f}" for k, r in cm.iterrows()) + ".")
    L_sum.append(f"\n*Reading.* {rd('S6')}\n")

    # ---- section 7: counts
    L_sum.append("## 7. Non-converged fits, cap and floor hits (S_CR)\n")
    L_sum.append("| set | horizon fits | degenerate | non-converged | alpha_h capped | alpha_y capped | alpha_h floor | alpha_y floor | Newton non-convergence |")
    L_sum.append("|---|---|---|---|---|---|---|---|---|")
    for lab, d in (("ECA w63", pe), ("2D reference", p2)):
        L_sum.append(f"| {lab} | {len(d)} | {int(d.degenerate.sum())} | {int((1 - d.converged).sum())} | {int(d.cap_h.sum())} | "
                     f"{int(d.cap_y.sum())} | {int(d.floor_h.sum())} | {int(d.floor_y.sum())} | {int(d.newton_fail.sum())} |")
    B = pd.read_csv(os.path.join(OUT, "B_all_horizons.csv"), low_memory=False)
    Bc = B[B.arm == "cr"]
    L_sum.append(f"| Test bed B (S_CR fits) | {len(Bc)} | {int(Bc.degenerate.sum())} | {int((1 - Bc.converged).sum())} | "
                 f"{int(Bc.cap_h.sum())} | {int(Bc.cap_y.sum())} | {int(Bc.floor_h.sum())} | {int(Bc.floor_y.sum())} | {int(Bc.newton_fail.sum())} |")
    L_sum.append("\nPer 2D rule (all boards and draws):\n")
    L_sum.append("| rule | non-converged | alpha_h capped | alpha_y capped | floor hits |")
    L_sum.append("|---|---|---|---|---|")
    p2s = p2.assign(short=p2.rule.map(SHORT))
    for r in ORDER:
        d = p2s[p2s.short == r]
        L_sum.append(f"| {r} | {int((1 - d.converged).sum())} | {int(d.cap_h.sum())} | {int(d.cap_y.sum())} | {int(d.floor_h.sum() + d.floor_y.sum())} |")
    nce = pe[pe.converged == 0].groupby("rule").size()
    L_sum.append(f"\nECA: non-converged horizons in {len(nce)} rules (max {int(nce.max()) if len(nce) else 0} per rule over 10 draws); list in stepC_per_horizon.csv.\n")
    return c, e


def main():
    rp = os.path.join(OUT, "readings.json")
    if os.path.exists(rp):
        READ.update(json.load(open(rp)))
    L = ["# Chain-rule Bernoulli estimator: summary\n",
         "S_CR = chain-rule estimator (frozen specification). S_PH = the previous round's per-horizon Bernoulli arm "
         "(baseline; saved values, reproduced in 0b). S_PH^S = the frozen specification without the lag block. "
         "S = published spectral code at n_fixed. Deviations and implementation choices: DEVIATIONS.md.\n"]
    L.append("## 1. Step 0\n")
    s0 = open(os.path.join(OUT, "step0.md")).read()
    L.append([l for l in s0.splitlines() if l.startswith("Overall")][0] + ".")
    L.append("0a: exact KL from Sigma vs 1/2 log det(I + A^-1/2 S A^-1/2), relative 1.3e-14. 0b: the engine without the "
             "lag block, with the previous round's curvature and bounds, reproduces the saved S_PH on five 2D cells to "
             "<= 1.5e-10.\n")
    L.append(f"*Reading.* {rd('S1')}\n")
    L.append("## 2. Test bed B\n")
    tb = open(os.path.join(OUT, "testbed_B.md")).read().splitlines()
    i = tb.index("## Pass / fail")
    L += tb[i + 2: i + 12]
    L.append("\nThe three non-gated failures were checked for bugs before Test bed A (B_bugcheck.md); none was found.\n")
    L.append(f"*Reading.* {rd('S2')}\n")
    testbed_A(L)
    step_C(L)
    L.append("## 8. Wall clock\n")
    L.append("| stage | wall clock |")
    L.append("|---|---|")
    L.append("| Step 0 | 3.9 min |")
    for f, k, lab in (("timing_B.json", "B", "Test bed B"), ("timing_A.json", "A_and_C_eca", "Test bed A + Step C ECA"),
                      ("timing_C2d.json", "C_2d", "Step C 2D")):
        p = os.path.join(OUT, f)
        if os.path.exists(p):
            L.append(f"| {lab} | {json.load(open(p))[k] / 60:.1f} min |")
    L.append("\nApple M1 Max, 9 single-threaded workers, float64 readout algebra, float32 reservoir forward passes.\n")
    txt = "\n".join(L)
    open(os.path.join(OUT, "SUMMARY.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
