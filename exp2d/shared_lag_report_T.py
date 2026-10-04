"""testbed_T.md and T*.csv. Exit code 1 if T1 or T2 fails."""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "..", "results", "shared_lag")
CR = os.path.join(_HERE, "..", "results", "chain_rule")
N, D, L = 32_256, 32, 8
B3 = (L / 2) * math.log2(8)
B4 = (L / 2) * math.log2(N * D)


def pf(x):
    return "PASS" if x else "FAIL"


def main():
    f = pd.read_csv(os.path.join(OUT, "T_fits.csv"))
    t1 = json.load(open(os.path.join(OUT, "T1.json")))
    V = {}
    R = ["# Test bed T: synthetic properties of S_SL\n",
         f"Bits throughout. n = {N}, L = {L}. Cases: DEVIATIONS.md section 3. Fit-level values in T_fits.csv, "
         "per-horizon values in T_per_horizon.csv.\n"]
    # T1
    V["T1"] = t1["pass"]
    R.append("## T1. Identity and decomposition (gated)\n")
    R.append(f"n = 1500, m = 6, D = 6, L = 3; converged {t1['converged']} ({t1['iters']} updates). Exact KL from the joint "
             f"Sigma {t1['kl_exact']:.10f} nats; log-det formula {t1['kl_logdet']:.10f}; sum K_tau^h + K^beta "
             f"{t1['kl_decomp']:.10f}. Relative differences {t1['rel_logdet']:.1e} and {t1['rel_decomp']:.1e}: "
             f"**{pf(V['T1'])}**. beta = {np.round(t1['beta'], 3).tolist()} (true -1.5, 0.6, 0.3), sd "
             f"{np.round(t1['beta_sd'], 3).tolist()}.\n")
    # T2
    t2 = f[f.case == "T2"]
    rows, worst = [], 0.0
    for (feat, dr), g in t2.groupby(["feat", "draw"]):
        s0 = g[g.variant == "orig"].S_SL.iloc[0]
        for v in ("flip_all", "rotate_x5"):
            s1 = g[g.variant == v].S_SL.iloc[0]
            rel = abs(s1 - s0) / s0
            worst = max(worst, rel)
            rows.append({"features": feat, "draw": dr, "transform": v, "S_SL_orig": s0, "S_SL_transformed": s1, "rel_change": rel})
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "T2.csv"), index=False)
    V["T2"] = worst < 1e-6
    R.append("## T2. Exact invariances (gated)\n")
    R.append("| features | draw | transform | S_SL orig | S_SL transformed | relative change |")
    R.append("|---|---|---|---|---|---|")
    for r in rows:
        R.append(f"| {r['features']} | {r['draw']} | {r['transform']} | {r['S_SL_orig']:.4f} | {r['S_SL_transformed']:.4f} | {r['rel_change']:.1e} |")
    R.append(f"\nWorst {worst:.1e}: **{pf(V['T2'])}** (pass < 1e-6). Features: 1D = rule 110 width 63, 2D = Life 32x32.\n")
    # T3
    t3 = f[f.case == "T3"].copy()
    R.append("## T3. Stationary site dynamics (features uninformative)\n")
    R.append(f"Pass: mean K^beta(D = 32) - K^beta(D = 4) <= (L/2) log2 8 = {B3:.0f} bits for every chain and feature set. "
             "Positive control: S_CR on the same targets (prefix sums of the D = 32 fit).\n")
    R.append("| chain | features | K^beta at D = 4 / 8 / 16 / 32 | growth 4 -> 32 | sum K^h at D = 4 / 8 / 16 / 32 | S_SL at D = 32 | S_CR at D = 4 / 8 / 16 / 32 | S_CR growth | beta_1 (mean ± sd over seeds) |")
    R.append("|---|---|---|---|---|---|---|---|---|")
    rows3 = []
    ok3 = True
    for (chain, feat), g in t3.groupby(["chain", "feat"]):
        kb = g.groupby("D").K_b.mean()
        kh = g.groupby("D").K_h_sum.mean()
        g32 = g[g.D == 32]
        scr = np.array([json.loads(x) for x in g32.S_CR_prefix]).mean(axis=0)
        growth = kb[32] - kb[4]
        ok = growth <= B3
        ok3 &= ok
        rows3.append({"chain": chain, "features": feat, **{f"K_b_D{d}": kb[d] for d in (4, 8, 16, 32)},
                      **{f"K_h_sum_D{d}": kh[d] for d in (4, 8, 16, 32)}, "K_b_growth": growth,
                      **{f"S_CR_D{d}": v for d, v in zip((4, 8, 16, 32), scr)}, "S_SL_D32": g32.S_SL.mean(),
                      "beta1_mean": g32.beta1.mean(), "pass": ok})
        R.append(f"| {chain} | {feat} | {' / '.join(f'{kb[d]:.1f}' for d in (4, 8, 16, 32))} | {growth:+.1f} | "
                 f"{' / '.join(f'{kh[d]:.1f}' for d in (4, 8, 16, 32))} | {g32.S_SL.mean():.1f} | "
                 f"{' / '.join(f'{v:.0f}' for v in scr)} | x{scr[-1] / scr[0]:.1f} | {g32.beta1.mean():+.2f} ± {g32.beta1.std(ddof=0):.2f} |")
    pd.DataFrame(rows3).to_csv(os.path.join(OUT, "T3.csv"), index=False)
    V["T3"] = ok3
    R.append(f"\n**{pf(ok3)}**.\n")
    # T4
    t4 = f[f.case == "T4"].copy()
    t4["SL_tau_ge2_plus_Kb"] = t4.K_h_tau_ge2_bits + t4.K_b
    t4.to_csv(os.path.join(OUT, "T4.csv"), index=False)
    ok4 = bool((t4.SL_tau_ge2_plus_Kb <= B4).all())
    V["T4"] = ok4
    R.append("## T4. Frozen and period-2 targets\n")
    R.append(f"Pass: sum_(tau >= 2) K_tau^h + K^beta <= (L/2) log2(n D) = {B4:.1f} bits.\n")
    R.append("| targets | features | draw | sum_(tau>=2) K^h + K^beta | K^beta | K_1^h | S_SL | S_CR (total) |")
    R.append("|---|---|---|---|---|---|---|---|")
    for _, r in t4.sort_values(["kind", "feat", "draw"]).iterrows():
        R.append(f"| {r.kind} | {r.feat} | {r.draw} | {r.SL_tau_ge2_plus_Kb:.2f} | {r.K_b:.2f} | {r.K_h_tau1_bits:.2f} | {r.S_SL:.2f} | {r.S_CR:.1f} |")
    R.append(f"\n**{pf(ok4)}**.\n")
    # T5
    t5 = f[f.case == "T5"]
    t5.to_csv(os.path.join(OUT, "T5.csv"), index=False)
    R.append("## T5. Null reference (iid Bernoulli(p) targets and y_0, D = 32)\n")
    R.append("| features | p | fits | S_SL median / mean / 95th pct | K^beta median / mean / 95th pct | sum K^h median / mean / 95th pct | beta capped | separated horizons |")
    R.append("|---|---|---|---|---|---|---|---|")
    null = {}
    for (feat, p), g in t5.groupby(["feat", "p"]):
        q = lambda s: f"{s.median():.2f} / {s.mean():.2f} / {s.quantile(0.95):.2f}"
        null[f"{feat}_p{p}"] = {"S_SL_95": float(g.S_SL.quantile(0.95)), "S_SL_median": float(g.S_SL.median()),
                                "K_b_95": float(g.K_b.quantile(0.95)), "K_h_sum_95": float(g.K_h_sum.quantile(0.95))}
        R.append(f"| {feat} | {p} | {len(g)} | {q(g.S_SL)} | {q(g.K_b)} | {q(g.K_h_sum)} | {g.cap_b.mean():.2f} | {g.n_separated.sum()} |")
    json.dump(null, open(os.path.join(OUT, "T5_null_reference.json"), "w"), indent=1)
    R.append("")
    # T6
    t6 = f[f.case == "T6"]
    rows6 = []
    for dr, g in t6.groupby("draw"):
        o, d = g[g.variant == "orig"].iloc[0], g[g.variant == "dup"].iloc[0]
        rows6.append({"draw": dr, "S_SL_orig": o.S_SL, "S_SL_dup": d.S_SL, "dS_SL": d.S_SL - o.S_SL,
                      "dK_b": d.K_b - o.K_b, "dK_h_sum": d.K_h_sum - o.K_h_sum,
                      "logloss_orig": o.logloss_bits, "logloss_dup": d.logloss_bits,
                      "dlogloss": d.logloss_bits - o.logloss_bits})
    pd.DataFrame(rows6).to_csv(os.path.join(OUT, "T6.csv"), index=False)
    R.append("## T6. Inserted duplicate (rule 110, horizon 4 duplicated in place; report only)\n")
    R.append("| draw | S_SL orig | S_SL dup | change | change in K^beta | change in sum K^h | training log-loss change (bits) |")
    R.append("|---|---|---|---|---|---|---|")
    for r in rows6:
        R.append(f"| {r['draw']} | {r['S_SL_orig']:.1f} | {r['S_SL_dup']:.1f} | {r['dS_SL']:+.2f} | {r['dK_b']:+.2f} | {r['dK_h_sum']:+.2f} | {r['dlogloss']:+.1f} |")
    R.append("")
    # F64
    f64 = f[f.case == "F64"]
    saved = pd.read_csv(os.path.join(CR, "stepC_eca.csv"))
    rowsF = []
    for _, r in f64.iterrows():
        s = saved[(saved.rule == r.rule) & (saved.run == 0)].S_CR.iloc[0]
        rowsF.append({"rule": int(r.rule), "S_CR_saved_f32": s, "S_CR_f64": r.S_CR_f64, "rel": abs(r.S_CR_f64 - s) / s})
    F = pd.DataFrame(rowsF)
    V["F64"] = bool((F.rel <= 1e-4).all())
    R.append("## 1D float64 forward pass: S_CR check against saved values (draw 0)\n")
    R.append("| rule | saved S_CR (float32 features) | S_CR (float64 features) | relative difference |")
    R.append("|---|---|---|---|")
    for _, r in F.iterrows():
        R.append(f"| {r.rule} | {r.S_CR_saved_f32:.4f} | {r.S_CR_f64:.4f} | {r.rel:.1e} |")
    R.append(f"\nPass at 1e-4: **{pf(V['F64'])}**.\n")
    t = json.load(open(os.path.join(OUT, "timing_T.json")))
    R.append(f"Wall clock: {t['T'] / 60:.1f} min (9 workers).\n")
    tbl = ["| test | criterion | result |", "|---|---|---|",
           f"| T1 (gated) | exact KL = log-det = decomposition to 1e-8 | {pf(V['T1'])} |",
           f"| T2 (gated) | global flip and rotation x5, relative change < 1e-6 | {pf(V['T2'])} |",
           f"| T3 | K^beta(32) - K^beta(4) <= {B3:.0f} bits, every chain and feature set | {pf(V['T3'])} |",
           f"| T4 | sum_(tau>=2) K^h + K^beta <= {B4:.1f} bits | {pf(V['T4'])} |",
           "| T5 | null reference (no criterion) | reported |",
           "| T6 | inserted duplicate (report only) | reported |",
           f"| float64 1D check | S_CR within 1e-4 of saved, five rules | {pf(V['F64'])} |"]
    R[2:2] = ["## Pass / fail\n"] + tbl + [""]
    open(os.path.join(OUT, "testbed_T.md"), "w").write("\n".join(R))
    json.dump({k: bool(v) for k, v in V.items()}, open(os.path.join(OUT, "T_verdict.json"), "w"))
    print("\n".join(tbl))
    sys.exit(0 if V["T1"] and V["T2"] else 1)


if __name__ == "__main__":
    main()
