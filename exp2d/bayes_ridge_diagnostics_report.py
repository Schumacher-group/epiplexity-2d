"""Write results/bayes_ridge/diagnostics/DIAGNOSTICS.md from the D1-D3 CSVs and saved outputs."""

from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_HERE = os.path.dirname(os.path.abspath(__file__))
BR = os.path.join(_HERE, "..", "results", "bayes_ridge")
OUT = os.path.join(BR, "diagnostics")
ROOT = os.path.join(_HERE, "..")
SHORT = {"Life (B3/S23)": "Life", "HighLife (B36/S23)": "HighLife", "DayNight (B3678/S34678)": "DayNight",
         "Seeds (B2/S)": "Seeds", "LwoD (B3/S012345678)": "LwoD", "Maze (B3/S12345)": "Maze",
         "Vote (B5678/S45678)": "Vote", "Stains (B3678/S235678)": "Stains", "Null (B/S)": "Null",
         "Serviettes (B234/S)": "Serviettes", "Coral (B3/S45678)": "Coral",
         "Diamoeba (B35678/S5678)": "Diamoeba"}
ORDER = list(SHORT.values())
SIZES = [16, 24, 32, 48, 64]
READ = {}  # one-sentence readings, filled from readings.json if present


def f(x, fmt="{:.3f}"):
    return "" if pd.isna(x) else fmt.format(x)


def main():
    rp = os.path.join(OUT, "readings.json")
    if os.path.exists(rp):
        READ.update(json.load(open(rp)))
    timing = json.load(open(os.path.join(OUT, "timing.json")))
    L = ["# Diagnostics on the Bayesian-ridge run\n",
         "Inputs: `results/bayes_ridge/` (main run, same seeds). All linear algebra in float64. "
         "Tables summarise the CSVs in this folder.\n"]

    # ------------------------------------------------------------------ D1
    d1 = pd.read_csv(os.path.join(OUT, "d1_bernoulli.csv"), low_memory=False)
    live = d1[d1.degenerate == 0].copy()
    live["label"] = np.where(live.kind == "ca2d", live.rule_name.map(SHORT), "ECA " + live.rule.astype(str))
    L.append("## D1. Bernoulli arm: separation and floor hits\n")
    L.append(f"Refitted every Bernoulli horizon at its saved alpha_hat on the identical subsampled design "
             f"({len(d1)} horizons, {int(d1.degenerate.sum())} with a constant target excluded below). The "
             f"reproduced KL matches the saved value to at most {live.kl_rel_diff.max():.1e} relative. "
             "IRLS iterations are counted from a cold start (intercept at logit(mean y), coefficients 0) at "
             "the final alpha; in the main run the final solve was warm-started. Readout coefficients mu are "
             "in the standardised-feature basis. Near-saturated = p_hat < 1e-6 or > 1 - 1e-6.\n")
    L.append(f"alpha floor (1e-6) hits: **{int(live.floor_hit.sum())}** of {len(live)} horizons "
             f"(smallest alpha_hat {live.alpha_hat.min():.2e}); alpha -> inf: {int(live.alpha_inf.sum())}.\n")
    fin = live[live.alpha_inf == 0]
    for lab, sel in (("all", slice(None)), ("2D", fin.kind == "ca2d"), ("ECA w63", fin.kind == "eca")):
        d = fin[sel]
        L.append(f"- Spearman(per-horizon KL, near-saturated fraction), {lab}: "
                 f"{spearmanr(d.kl_bits, d.frac_saturated).statistic:.3f} (n = {len(d)} horizons with finite alpha)")
    L.append("")
    g = live.groupby("label")
    tab = pd.DataFrame({
        "horizons": g.size(),
        "frac_separated": g.separated.mean(),
        "frac_floor": g.floor_hit.mean(),
        "share_SB_separated": g.apply(lambda d: d.kl_bits[d.separated == 1].sum() / d.kl_bits.sum() if d.kl_bits.sum() > 0 else np.nan, include_groups=False),
        "share_SB_floor": g.apply(lambda d: d.kl_bits[d.floor_hit == 1].sum() / d.kl_bits.sum() if d.kl_bits.sum() > 0 else np.nan, include_groups=False),
        "mean_frac_saturated": g.frac_saturated.mean(),
        "min_accuracy": g.accuracy.min(),
        "median_max_abs_mu": g.max_abs_mu.median(),
        "max_max_abs_mu": g.max_abs_mu.max(),
        "median_iters": g.irls_iters_cold.median(),
        "max_iters": g.irls_iters_cold.max(),
        "SB_bern_per_draw": g.kl_bits.sum() / g.apply(lambda d: d[["size", "run"]].drop_duplicates().shape[0], include_groups=False),
    })
    order = [r for r in ORDER if r in tab.index] + sorted([r for r in tab.index if r.startswith("ECA")], key=lambda s: int(s.split()[1]))
    tab = tab.loc[order]
    tab.to_csv(os.path.join(OUT, "d1_per_rule.csv"))
    L.append("Per rule (2D rules pooled over the five boards; ECA at width 63). Shares are of the rule's summed Bernoulli KL.\n")
    L.append("| rule | horizons | separated | alpha-floor hits | share of S_B, separated | share of S_B, floor | mean near-saturated fraction | min accuracy | max &#124;mu&#124; (median / max) | IRLS iters (median / max) | S_B Bern per draw |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r, row in tab.iterrows():
        L.append(f"| {r} | {int(row.horizons)} | {row.frac_separated:.3f} | {row.frac_floor:.3f} | {f(row.share_SB_separated)} | "
                 f"{f(row.share_SB_floor)} | {row.mean_frac_saturated:.4f} | {row.min_accuracy:.4f} | "
                 f"{row.median_max_abs_mu:.3g} / {row.max_max_abs_mu:.3g} | {row.median_iters:.0f} / {row.max_iters:.0f} | {row.SB_bern_per_draw:.0f} |")
    sep_by_tau = live[live.kind == "eca"].groupby("tau").separated.mean()
    L.append(f"\nECA, fraction of (rule, draw) horizons completely separated by tau: "
             + ", ".join(f"{t}: {sep_by_tau[t]:.2f}" for t in (1, 2, 3, 4, 8, 32)) + ".")
    L.append(f"\n*Reading.* {READ.get('D1', '{D1}')}\n")

    # ------------------------------------------------------------------ D2
    d2 = pd.read_csv(os.path.join(OUT, "d2_eca_rank.csv"))
    L.append("## D2. 1D: feature rank and prediction invariance\n")
    L.append("Float64 forward pass of the published reservoir (same seeds), 88 rules x widths 63/64 x 10 draws. "
             "Rank of the centred features at relative tolerance 1e-10. Deviations are max over samples and "
             "horizons of |fitted - E[y_tau | window]|; cross-draw values are the max over horizons and over "
             "windows seen in all 10 draws of the range of the per-window fitted value; (a) lambda = 0.03, "
             "(b) lambda = 1e-10. 'table range' is the same cross-draw range for the conditional-mean table "
             "itself. CV of S uses the float64 published S (population s.d. / mean). Cells show w63 / w64.\n")
    cv = {}
    for w in (63, 64):
        e = pd.read_csv(os.path.join(BR, f"eca_w{w}.csv")).groupby("rule").S_full
        cv[w] = (e.std(ddof=0) / e.mean()).replace([np.inf], np.nan)
    per = d2.groupby(["rule", "width"]).agg(
        win_min=("windows", "min"), win_max=("windows", "max"), rank_min=("rank", "min"),
        rank_max=("rank", "max"), rank_ok=("rank_eq_windows_minus_1", "min"),
        dev_a=("dev_table_a", "max"), dev_b=("dev_table_b", "max"),
        cross_a=("cross_draw_range_a", "max"), cross_b=("cross_draw_range_b", "max"),
        cross_t=("cross_draw_range_table", "max")).reset_index()
    per["cv_S"] = [cv[w].get(r, np.nan) for r, w in zip(per.rule, per.width)]
    per.to_csv(os.path.join(OUT, "d2_per_rule.csv"), index=False)

    def rng(a, b):
        return f"{a}" if a == b else f"{a}-{b}"

    L.append("| rule | distinct windows | rank | rank = windows - 1 | dev from table (a) | dev from table (b) | cross-draw (a) | cross-draw (b) | table range | CV of S |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for rule in sorted(per.rule.unique()):
        a, b = per[(per.rule == rule) & (per.width == 63)].iloc[0], per[(per.rule == rule) & (per.width == 64)].iloc[0]
        L.append(f"| {rule} | {rng(a.win_min, a.win_max)} / {rng(b.win_min, b.win_max)} | {rng(a.rank_min, a.rank_max)} / {rng(b.rank_min, b.rank_max)} | "
                 f"{'yes' if a.rank_ok else 'NO'} / {'yes' if b.rank_ok else 'NO'} | {a.dev_a:.2g} / {b.dev_a:.2g} | {a.dev_b:.1e} / {b.dev_b:.1e} | "
                 f"{a.cross_a:.2g} / {b.cross_a:.2g} | {a.cross_b:.2g} / {b.cross_b:.2g} | {a.cross_t:.2g} / {b.cross_t:.2g} | "
                 f"{f(a.cv_S)} / {f(b.cv_S)} |")
    fl_rank = d2[d2.rank_eq_windows_minus_1 == 0][["rule", "width", "run", "windows", "rank"]].drop_duplicates()
    fl_dev = d2[d2.dev_table_b > 1e-6].groupby(["rule", "width", "run"]).dev_table_b.max().reset_index()
    L.append(f"\n**Flagged: rank < windows - 1**: {len(fl_rank)} (rule, width, draw) cases" +
             (": " + "; ".join(f"rule {r.rule} w{r.width} draw {r.run} ({r.windows} windows, rank {r['rank']})" for _, r in fl_rank.iterrows()) if len(fl_rank) else "") + ".")
    L.append(f"\n**Flagged: |fitted - table| > 1e-6 under (b)**: {len(fl_dev)} (rule, width, draw) cases" +
             (": " + "; ".join(f"rule {r.rule} w{r.width} draw {r.run} ({r.dev_table_b:.1e})" for _, r in fl_dev.iterrows()) if len(fl_dev) else "") + ".")
    L.append(f"\n*Reading.* {READ.get('D2', '{D2}')}\n")

    # ------------------------------------------------------------------ D3
    d3 = pd.read_csv(os.path.join(OUT, "d3_floor_2d.csv"))
    d3["short"] = d3.rule_name.map(SHORT)
    L.append("## D3. 2D: floor status by horizon (Gaussian arm, per-horizon hyperparameters)\n")
    L.append("Floor-hit rate over the 10 draws at each tau is in `d3_floor_2d.csv` (all 32 horizons, with mean R^2 "
             "and KL). Here: horizons with any floor hit, R^2 at selected tau, and the share of the rule's S_B "
             "carried by floor-hit horizons.\n")
    L.append("| board | rule | horizons with floor hits (tau: rate) | share of S_B in floor-hit horizons | R^2 tau=1 | 2 | 3 | 8 | 32 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    for size in SIZES:
        for r in ORDER:
            d = d3[(d3["size"] == size) & (d3.short == r)].set_index("tau")
            if d.empty:
                continue
            hits = d[d.floor_hit_rate > 0]
            hs = ", ".join(f"{t}: {v:.1f}" for t, v in hits.floor_hit_rate.items()) or "none"
            r2 = [f(d.r2_mean.get(t), "{:.4f}") for t in (1, 2, 3, 8, 32)]
            L.append(f"| {size} | {r} | {hs} | {f(d.share_SB_floor_hit.iloc[0])} | " + " | ".join(r2) + " |")
    L.append("\n**Serviettes: KL (bits, mean over draws) and floor-hit rate**\n")
    L.append("| board | KL_1 (floor) | KL_2 | KL_3 | KL_8 | KL_32 | first tau not floor-hit in any draw | KL_3/KL_den | KL_8/KL_den | KL_32/KL_den | P2 at 5 % |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    p2_all = True
    for size in SIZES:
        d = d3[(d3["size"] == size) & (d3.short == "Serviettes")].set_index("tau")
        kl = d.kl_bits_mean
        fr = d.floor_hit_rate
        den_tau = int(fr[fr == 0].index.min())
        ratios = [kl[t] / kl[den_tau] for t in (3, 8, 32)]
        ok = all(x < 0.05 for x in ratios)
        p2_all &= ok
        cells = [f"{kl[t]:.1f} ({fr[t]:.1f})" for t in (1, 2, 3, 8, 32)]
        L.append(f"| {size} | " + " | ".join(cells) + f" | {den_tau} | " + " | ".join(f"{x:.3f}" for x in ratios) + f" | {'held' if ok else 'not held'} |")
    L.append(f"\nP2 with the recomputed denominator: **{'HELD' if p2_all else 'NOT HELD'}** (originally NOT HELD with denominator KL_1); "
             f"verdict {'changes' if p2_all else 'unchanged'}.")
    L.append(f"\n*Reading.* {READ.get('D3', '{D3}')}\n")

    # ------------------------------------------------------------------ D4
    L.append("## D4. Published (float32) vs float64 1D ranking, width 64\n")
    pub = pd.read_csv(os.path.join(ROOT, "learnable-novelty", "results", "eca", "eca_reservoir_scores.csv")).set_index("rule").reservoir_epiplexity
    f64 = pd.read_csv(os.path.join(BR, "eca_w64.csv")).groupby("rule").S_full.mean().reindex(pub.index)
    rho = spearmanr(pub, f64).statistic
    tp, tf = pub.sort_values(ascending=False).head(10), f64.sort_values(ascending=False).head(10)
    L.append(f"Spearman over 88 rule means: **{rho:.4f}**.\n")
    L.append("| rank | published (float32) | S | float64 | S |")
    L.append("|---|---|---|---|---|")
    for i in range(10):
        L.append(f"| {i + 1} | {tp.index[i]} | {tp.iloc[i]:.2f} | {tf.index[i]} | {tf.iloc[i]:.2f} |")
    moved = [(r, i + 1, list(tf.index).index(r) + 1 if r in tf.index else None) for i, r in enumerate(tp.index)]
    changes = [f"rule {r}: {a} -> {b}" for r, a, b in moved if a != b]
    out_ = [int(r) for r in tp.index if r not in tf.index]
    in_ = [int(r) for r in tf.index if r not in tp.index]
    full_rank_f64 = f64.rank(ascending=False, method="min")
    L.append(f"\nTop-ten changes: {', '.join(changes) or 'none'}" +
             (f"; leaving the top ten: {out_} (float64 rank {[int(full_rank_f64[r]) for r in out_]}); entering: {in_}" if out_ else "; same ten rules") + ".")
    L.append(f"\n*Reading.* {READ.get('D4', '{D4}')}\n")

    # ------------------------------------------------------------------ timing
    L.append("## Wall clock\n")
    L.append("| item | wall clock |")
    L.append("|---|---|")
    for k in ("d1", "d2", "d3"):
        if k in timing:
            L.append(f"| {k.upper()} | {timing[k] / 60:.1f} min |")
    L.append("| D4 and report | < 1 min |")
    L.append("\nApple M1 Max, 9 single-threaded workers for D1 and D2.\n")
    txt = "\n".join(L)
    open(os.path.join(OUT, "DIAGNOSTICS.md"), "w").write(txt)
    print(txt)


if __name__ == "__main__":
    main()
