"""testbed_B.md and B1-B6 CSVs from B_all_horizons.csv. Exit code 1 if B3 or B4 fails."""

from __future__ import annotations

import json
import math
import os
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(_HERE, "..", "results", "chain_rule")
N = 32_256
H = 0.5 * math.log2(N)
BOUND = 31 * H
EPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]


def pf(ok):
    return "PASS" if ok else "FAIL"


def main():
    df = pd.read_csv(os.path.join(OUT, "B_all_horizons.csv"), low_memory=False)
    L = ["# Test bed B: synthetic properties\n",
         f"n = {N}; 1/2 log2 n = {H:.3f} bits; (D - 1) x 1/2 log2 n = {BOUND:.1f} bits. S_CR = chain rule "
         "(frozen specification); S_PH = previous round's per-horizon arm. Case construction: DEVIATIONS.md "
         "section 4. Per-horizon values in B_all_horizons.csv.\n"]
    verdict = {}

    # ---------------------------------------------------------------- B1
    b1 = df[df.case == "B1"]
    b1.to_csv(os.path.join(OUT, "B1.csv"), index=False)
    L.append("## B1. Null (iid Bernoulli targets)\n")
    L.append("| features | p | arm | fits | per-horizon KL: fraction exactly 0 | median | mean | 95th pct | 32-horizon total: median | mean | 95th pct | alpha_h capped | alpha_y capped |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    null_ref = {}
    ok_b1 = True
    for feat in ("1D", "2D"):
        for p in (0.5, 0.2):
            for arm in ("cr", "ph"):
                d = b1[(b1.feat == feat) & (b1.p == p) & (b1.arm == arm)]
                if d.empty:
                    continue
                tot = d.groupby("seed").kl_bits.sum()
                k = d.kl_bits
                if arm == "cr":
                    ok_b1 &= k.median() <= 1.0
                    null_ref[(feat, p)] = {"tot95": float(tot.quantile(0.95)), "tot_mean": float(tot.mean()),
                                           "tau1_95": float(d[d.tau == 1].kl_bits.quantile(0.95)),
                                           "tot_median": float(tot.median())}
                L.append(f"| {feat} | {p} | {arm.upper()} | {d.seed.nunique()} | {(k == 0).mean():.3f} | {k.median():.3f} | "
                         f"{k.mean():.3f} | {k.quantile(0.95):.3f} | {tot.median():.2f} | {tot.mean():.2f} | "
                         f"{tot.quantile(0.95):.2f} | {d.cap_h.mean():.3f} | {d.cap_y.mean() if arm == 'cr' else float('nan'):.3f} |")
    verdict["B1"] = ok_b1
    L.append(f"\nPre-registered: median per-horizon S_CR KL <= 1 bit in every case: **{pf(ok_b1)}**.\n")
    json.dump({f"{k[0]}_p{k[1]}": v for k, v in null_ref.items()}, open(os.path.join(OUT, "B1_null_reference.json"), "w"), indent=1)

    # ---------------------------------------------------------------- B2
    L.append("## B2. Duplication\n")
    rows2 = []
    b2i = df[df.case == "B2i"]
    L.append(f"**(i) Rule 110, horizon 4 duplicated in place (D = 33).** Bound: S(dup) - S(orig) <= {H:.2f} bits.\n")
    L.append("| draw | S_CR orig | S_CR dup | difference | S_PH orig | S_PH dup | difference |")
    L.append("|---|---|---|---|---|---|---|")
    ok_i, ok_i_ph = True, True
    for dr in sorted(b2i.draw.unique()):
        v = {}
        for arm in ("cr", "ph"):
            for var in ("orig", "dup"):
                v[(arm, var)] = b2i[(b2i.draw == dr) & (b2i.arm == arm) & (b2i.variant == var)].kl_bits.sum()
        dc, dp = v[("cr", "dup")] - v[("cr", "orig")], v[("ph", "dup")] - v[("ph", "orig")]
        ok_i &= dc <= H
        ok_i_ph &= dp <= H
        rows2.append({"test": "B2i", "draw": dr, "S_CR_orig": v[("cr", "orig")], "S_CR_dup": v[("cr", "dup")],
                      "diff_CR": dc, "S_PH_orig": v[("ph", "orig")], "S_PH_dup": v[("ph", "dup")], "diff_PH": dp})
        L.append(f"| {dr} | {v[('cr', 'orig')]:.2f} | {v[('cr', 'dup')]:.2f} | {dc:+.3f} | {v[('ph', 'orig')]:.1f} | {v[('ph', 'dup')]:.1f} | {dp:+.1f} |")
    L.append(f"\nS_CR: **{pf(ok_i)}**; S_PH positive control: {pf(ok_i_ph)} (expected FAIL).\n")
    verdict["B2i"] = ok_i
    for case, title in (("B2ii", "(ii) Fully frozen: y_tau = centre cell for all tau"),
                        ("B2iii", "(iii) Period 2 from rule 110: y_tau = y_(tau-2)")):
        d = df[df.case == case]
        L.append(f"**{title}.** Bound: sum over tau >= 2 of KL <= {BOUND:.1f} bits.\n")
        L.append("| features | draw | S_CR, tau >= 2 | KL_1 (S_CR) | S_PH, tau >= 2 |")
        L.append("|---|---|---|---|---|")
        ok, ok_ph = True, True
        feats = sorted(d.feat.dropna().unique()) if "feat" in d and d.feat.notna().any() else ["1D (rule 110)"]
        for feat in feats:
            dd = d[d.feat == feat] if d.feat.notna().any() else d
            for dr in sorted(dd.draw.unique()):
                x = dd[dd.draw == dr]
                c2 = x[(x.arm == "cr") & (x.tau >= 2)].kl_bits.sum()
                c1 = x[(x.arm == "cr") & (x.tau == 1)].kl_bits.sum()
                p2 = x[(x.arm == "ph") & (x.tau >= 2)].kl_bits.sum()
                ok &= c2 <= BOUND
                ok_ph &= p2 <= BOUND
                rows2.append({"test": case, "features": feat, "draw": dr, "S_CR_tau_ge2": c2, "KL1_CR": c1,
                              "S_PH_tau_ge2": p2})
                L.append(f"| {feat} | {dr} | {c2:.2f} | {c1:.2f} | {p2:.1f} |")
        L.append(f"\nS_CR: **{pf(ok)}**; S_PH positive control: {pf(ok_ph)} (expected FAIL).\n")
        verdict[case] = ok
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, "B2.csv"), index=False)

    # ---------------------------------------------------------------- B3, B4
    rows34 = []
    for case, title in (("B3", "Bit-flip invariance (random half of horizons flipped)"),
                        ("B4", "Feature invariance (random orthogonal rotation, then x5)")):
        d = df[df.case == case]
        L.append(f"## {case}. {title} (gated)\n")
        L.append("| features | draw | S_CR orig | seed | S_CR transformed | relative change |")
        L.append("|---|---|---|---|---|---|")
        worst = 0.0
        for feat in ("1D", "2D"):
            for dr in sorted(d[d.feat == feat].draw.unique()):
                x = d[(d.feat == feat) & (d.draw == dr)]
                s0 = x[x.variant == "orig"].kl_bits.sum()
                for s in sorted(x[x.variant == "transformed"].seed.unique()):
                    s1 = x[(x.variant == "transformed") & (x.seed == s)].kl_bits.sum()
                    rel = abs(s1 - s0) / s0
                    worst = max(worst, rel)
                    rows34.append({"test": case, "features": feat, "draw": dr, "seed": s, "S_CR_orig": s0,
                                   "S_CR_transformed": s1, "rel_change": rel})
                    L.append(f"| {feat} | {dr} | {s0:.4f} | {s} | {s1:.4f} | {rel:.1e} |")
        verdict[case] = worst < 1e-6
        L.append(f"\nWorst relative change {worst:.1e}: **{pf(verdict[case])}** (pass < 1e-6).\n")
    pd.DataFrame(rows34).to_csv(os.path.join(OUT, "B3_B4.csv"), index=False)

    # ---------------------------------------------------------------- B5
    d = df[df.case == "B5"]
    d.to_csv(os.path.join(OUT, "B5.csv"), index=False)
    cr5 = d[d.arm == "cr"]
    fin = np.isfinite(cr5.kl_bits).all()
    nfloor = int(cr5.floor_h.sum())
    ok5 = bool(fin and nfloor == 0)
    verdict["B5"] = ok5
    L.append("## B5. Deterministic targets (horizon 1, rule-30 input states, all 32 windows)\n")
    L.append(f"{len(cr5)} fits; all finite: {fin}; alpha floor hits: {nfloor}; capped: {int(cr5.cap_h.sum())}; "
             f"non-converged: {int((cr5.converged == 0).sum())}; min training accuracy {cr5.accuracy.min():.4f}. "
             f"**{pf(ok5)}**.\n")
    ecas = cr5[cr5.rule >= 0]
    tabs = cr5[cr5.rule < 0]
    idn = ecas[ecas.rule == 204].kl_bits.iloc[0]
    L.append(f"Identity (rule 204, y = centre cell): S_CR {idn:.2f} bits. Random 5-cell tables (20): "
             f"median {tabs.kl_bits.median():.2f}, range {tabs.kl_bits.min():.2f}-{tabs.kl_bits.max():.2f} bits. "
             f"ECA horizon-1 targets (88): median {ecas.kl_bits.median():.2f}, range {ecas.kl_bits.min():.2f}-{ecas.kl_bits.max():.2f}.\n")
    ph5 = d[d.arm == "ph"].set_index("target").kl_bits
    L.append("| target | S_CR (bits) | S_PH (bits) | alpha_h | accuracy |")
    L.append("|---|---|---|---|---|")
    for _, r in cr5.sort_values("kl_bits").iterrows():
        L.append(f"| {r.target} | {r.kl_bits:.2f} | {ph5.get(r.target, np.nan):.2f} | {r.alpha_h:.3g} | {r.accuracy:.4f} |")
    L.append("")

    # ---------------------------------------------------------------- B6
    d = df[df.case == "B6"]
    rows6 = []
    L.append("## B6. Monotone degradation (rule 110, label flips at rate eps)\n")
    L.append("| eps | S_CR D = 1 (mean ± s.d.) | S_CR D = 32 | S_PH D = 1 | S_PH D = 32 |")
    L.append("|---|---|---|---|---|")
    means = {1: [], 32: []}
    for eps in EPS:
        x = d[d.eps == eps]
        c1 = x[(x.arm == "cr") & (x.tau == 1)].groupby("seed").kl_bits.sum()
        c32 = x[x.arm == "cr"].groupby("seed").kl_bits.sum()
        p1 = x[(x.arm == "ph") & (x.tau == 1)].groupby("seed").kl_bits.sum()
        p32 = x[x.arm == "ph"].groupby("seed").kl_bits.sum()
        means[1].append(c1.mean())
        means[32].append(c32.mean())
        rows6.append({"eps": eps, "S_CR_D1_mean": c1.mean(), "S_CR_D1_sd": c1.std(ddof=0), "S_CR_D32_mean": c32.mean(),
                      "S_CR_D32_sd": c32.std(ddof=0), "S_PH_D1_mean": p1.mean(), "S_PH_D32_mean": p32.mean(), "seeds": len(c32)})
        L.append(f"| {eps} | {c1.mean():.2f} ± {c1.std(ddof=0):.2f} | {c32.mean():.1f} ± {c32.std(ddof=0):.1f} | {p1.mean():.2f} | {p32.mean():.1f} |")
    pd.DataFrame(rows6).to_csv(os.path.join(OUT, "B6.csv"), index=False)
    ref = null_ref.get(("1D", 0.5), {})
    ok6 = {}
    for D, key in ((1, "tau1_95"), (32, "tot95")):
        dec = all(a > b for a, b in zip(means[D][:-1], means[D][1:]))
        below = means[D][-1] <= ref.get(key, np.nan)
        ok6[D] = dec and below
        L.append(f"\nD = {D}: strictly decreasing {dec}; eps = 0.5 mean {means[D][-1]:.3f} vs B1 95th percentile "
                 f"(1D features, p = 0.5, {'tau = 1' if D == 1 else '32-horizon total'}) {ref.get(key, np.nan):.3f}: "
                 f"{below}. **{pf(ok6[D])}**.")
    verdict["B6"] = all(ok6.values())
    L.append("")

    # ---------------------------------------------------------------- summary table
    tbl = ["| test | criterion | result |", "|---|---|---|",
           f"| B1 | median per-horizon KL <= 1 bit (null) | {pf(verdict['B1'])} |",
           f"| B2 (i) | dup - orig <= {H:.2f} bits | {pf(verdict['B2i'])} |",
           f"| B2 (ii) | sum tau >= 2 <= {BOUND:.1f} bits | {pf(verdict['B2ii'])} |",
           f"| B2 (iii) | sum tau >= 2 <= {BOUND:.1f} bits | {pf(verdict['B2iii'])} |",
           f"| B3 (gated) | relative change < 1e-6 | {pf(verdict['B3'])} |",
           f"| B4 (gated) | relative change < 1e-6 | {pf(verdict['B4'])} |",
           f"| B5 | all finite, no floor hits | {pf(verdict['B5'])} |",
           f"| B6 | strictly decreasing, eps = 0.5 <= null 95th pct (D = 1 and 32) | {pf(verdict['B6'])} |"]
    L[2:2] = ["## Pass / fail\n"] + tbl + [""]
    t = json.load(open(os.path.join(OUT, "timing_B.json")))
    L.append(f"Wall clock: {t['B'] / 60:.1f} min (9 workers).\n")
    open(os.path.join(OUT, "testbed_B.md"), "w").write("\n".join(L))
    json.dump({k: bool(v) for k, v in verdict.items()}, open(os.path.join(OUT, "B_verdict.json"), "w"))
    print("\n".join(tbl))
    sys.exit(0 if verdict["B3"] and verdict["B4"] else 1)


if __name__ == "__main__":
    main()
