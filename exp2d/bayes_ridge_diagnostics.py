"""Diagnostics on the Bayesian-ridge run (results/bayes_ridge/). No new estimators.

D1  Bernoulli arm: separation, saturation and floor status of every horizon fit.
    Recomputes the logistic mode once at the saved alpha_hat on the identical
    subsampled design (same seeds, same retained eigenbasis), cold-started, and
    checks that the reproduced KL matches the saved one.
D2  1D: distinct 5-cell windows, float64 feature rank, the conditional-mean
    table E[y_tau | window], ridge fitted values vs that table and across draws.
D3  2D: Gaussian floor status and R^2 by horizon, from per_horizon.csv.
D4  Published (float32) vs float64 1D ranking at width 64, from saved CSVs.

Usage: python exp2d/bayes_ridge_diagnostics.py [--only d1 d2 ...]
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC, os.path.join(_REPO_SRC, "appendix")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

BR = os.path.join(_HERE, "..", "results", "bayes_ridge")
OUT = os.path.join(BR, "diagnostics")
SAT = 1e-6
RANK_TOL = 1e-10
LAMBDAS = {"a": 0.03, "b": 1e-10}


# ------------------------------------------------------------------ D1

def d1_task(task):
    from scipy.special import expit
    import bayes_ridge as br
    import bayes_ridge_run as R

    kind, run, size = task["kind"], task["run"], task["size"]
    if kind == "eca":
        feats, targ, fdim, _, _ = R.eca_rows(task["rule"], run, size)
        key = task["rule"]
    else:
        feats, targ, fdim, _, _ = R.ca2d_rows(task["rule_idx"], run, size)
        key = task["rule_idx"]
    n_total = feats.shape[0]
    sseed = R.subsample_seed(kind, run, key, size)
    idx = (np.sort(np.random.default_rng(sseed).choice(n_total, R.N_FIXED, replace=False))
           if n_total > R.N_FIXED else np.arange(n_total))
    Hs, Ys = br.normalize_design(feats[idx], targ[idx], fdim)
    des = br.make_design(Hs, Ys, need_rss=False)
    keep = des.g > 0
    Ur = des.U[:, keep]
    Xu, inv, counts = br.aggregate_rows(Hs @ Ur)
    X1 = np.hstack([np.ones((len(counts), 1)), Xu])
    Yraw = targ[idx]
    rows = []
    for d in range(Yraw.shape[1]):
        h = task["horizons"][d]
        succ = np.bincount(inv, weights=Yraw[:, d].astype(np.float64), minlength=len(counts))
        ntot = counts.sum()
        ybar = succ.sum() / ntot
        base = {"kind": kind, "rule": task["rule"], "rule_name": task.get("rule_name", ""),
                "size": size, "run": run, "tau": d + 1, "subsample_seed": sseed,
                "alpha_hat": h["alpha_hat"], "kl_bits_saved": h["kl_bits"]}
        if ybar <= 0 or ybar >= 1:
            rows.append({**base, "degenerate": 1})
            continue
        alpha = h["alpha_hat"]
        theta0 = np.zeros(X1.shape[1])
        theta0[0] = math.log(ybar / (1 - ybar))
        if not np.isfinite(alpha):
            theta, iters, ok = theta0, 0, True
            kl = 0.0
        else:
            theta, ok, iters = br._logistic_mode(X1, succ, counts, alpha, theta0)
            e, _, _ = br._bern_curvature(Xu, X1, theta, counts)
            kl = 0.5 * float(np.sum(np.log1p(e / alpha))) / math.log(2)
        p = expit(X1 @ theta)
        correct = np.where(p > 0.5, succ, counts - succ).sum()
        acc = correct / ntot
        sat = counts[(p < SAT) | (p > 1 - SAT)].sum() / ntot
        w = Ur @ theta[1:]
        rows.append({**base, "degenerate": 0, "alpha_inf": int(not np.isfinite(alpha)),
                     "floor_hit": int(np.isfinite(alpha) and alpha <= 1e-6 * (1 + 1e-9)),
                     "accuracy": acc, "separated": int(correct == ntot),
                     "frac_saturated": sat, "max_abs_mu": float(np.max(np.abs(w))) if w.size else 0.0,
                     "irls_iters_cold": iters, "irls_converged": int(ok), "kl_bits": kl,
                     "kl_rel_diff": abs(kl - h["kl_bits"]) / max(h["kl_bits"], 1e-12) if h["kl_bits"] > 0 else abs(kl)})
    return rows


def run_d1(workers):
    ph = pd.read_csv(os.path.join(BR, "per_horizon.csv"), low_memory=False)
    b = ph[ph.arm == "bern"].copy()
    b["alpha_hat"] = b["alpha_hat"].astype(float)
    tasks = []
    from lifelike import RULES
    names = list(RULES)
    for (kind, rule, rn, size, run), g in b.groupby(["kind", "rule", "rule_name", "size", "run"], dropna=False):
        g = g.sort_values("tau")
        t = {"kind": kind, "size": int(size), "run": int(run),
             "horizons": g[["alpha_hat", "kl_bits"]].to_dict("records")}
        if kind == "eca":
            t["rule"] = int(rule)
        else:
            t["rule"], t["rule_name"], t["rule_idx"] = rule, rn, names.index(rn)
        tasks.append(t)
    tasks.sort(key=lambda t: -t["size"] if t["kind"] == "ca2d" else 0)
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(d1_task, tasks, chunksize=1)):
            rows += r
            if (i + 1) % 100 == 0:
                print(f"d1 {i + 1}/{len(tasks)}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "d1_bernoulli.csv"), index=False)
    return df


# ------------------------------------------------------------------ D2

def window_codes(x: np.ndarray) -> np.ndarray:
    """5-cell window code at every site, (B, W) -> (B*W,), bits = offsets -2..+2."""
    code = np.zeros(x.shape, dtype=np.int64)
    for j, k in enumerate(range(-2, 3)):
        code |= np.roll(x, -k, axis=1).astype(np.int64) << j
    return code.reshape(-1)


def ridge_all(H, Y, lam):
    """Augmented-QR ridge for all columns (the repository's solve, one factorisation)."""
    m = H.shape[1]
    A = np.vstack([H, math.sqrt(lam) * np.eye(m)])
    Q, Rm = np.linalg.qr(A)
    rhs = Q.T @ np.vstack([Y, np.zeros((m, Y.shape[1]))])
    return np.linalg.solve(Rm, rhs) if np.all(np.abs(np.diag(Rm)) > 0) else np.linalg.lstsq(Rm, rhs, rcond=None)[0]


def d2_task(task):
    import torch
    import bayes_ridge as br
    import eca as eca_experiment
    from systems.eca import eca_stacked_pair

    torch.set_num_threads(1)
    rule, run, width = task["rule"], task["run"], task["width"]
    res_seed = eca_experiment.SEED + 1000 * run
    data_seed = eca_experiment.SEED + rule + 100_000 * run
    reservoir = eca_experiment.make_eca_reservoir(res_seed)
    r64 = copy.deepcopy(reservoir).double()
    x, y = eca_stacked_pair(rule=rule, num_samples=512, width=width, burnin=1000, tau_max=32,
                            seed=data_seed, device="cpu")
    with torch.no_grad():
        h = r64.phi(x.double())
    feats = h.movedim(1, 2).reshape(-1, 256).numpy()
    targ = y.movedim(1, 2).reshape(-1, 32).numpy().astype(np.float64)
    codes = window_codes(x[:, 0].numpy().astype(np.uint8))
    uniq, inv = np.unique(codes, return_inverse=True)
    H, Yc = br.normalize_design(feats, targ, 256)
    # Rank of the centred (unscaled) features; a matrix whose centred entries are
    # at rounding level relative to the raw features (a dead lattice) has rank 0.
    Hc = feats - feats.mean(axis=0, keepdims=True)
    if np.abs(Hc).max() <= 1e-12 * max(np.abs(feats).max(), 1e-300):
        s = np.zeros(1)
        rank = 0
    else:
        s = np.linalg.svd(Hc, compute_uv=False)
        rank = int(np.sum(s > RANK_TOL * s[0]))
    cnt = np.bincount(inv)
    table = np.stack([np.bincount(inv, weights=targ[:, d]) / cnt for d in range(32)], axis=1)
    ymean = targ.mean(axis=0)
    out = {"rule": rule, "width": width, "run": run, "reservoir_seed": res_seed,
           "data_seed": data_seed, "windows": len(uniq), "rank": rank,
           "codes": uniq.tolist(), "table": table.tolist()}
    for k, lam in LAMBDAS.items():
        if rank > 0:
            W = ridge_all(H, Yc, lam)
            fit = H @ W + ymean
        else:
            fit = np.tile(ymean, (H.shape[0], 1))
        dev = np.abs(fit - table[inv]).max(axis=0)
        per_window = np.stack([np.bincount(inv, weights=fit[:, d]) / cnt for d in range(32)], axis=1)
        out[f"dev_table_{k}"] = dev.tolist()
        out[f"fit_window_{k}"] = per_window.tolist()
    return out


def run_d2(workers):
    from b6_eca_burnin import RULES as ECA_RULES

    tasks = [{"rule": r, "run": run, "width": w} for w in (63, 64) for r in ECA_RULES for run in range(10)]
    res = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, r in enumerate(pool.map(d2_task, tasks, chunksize=4)):
            res.append(r)
            if (i + 1) % 200 == 0:
                print(f"d2 {i + 1}/{len(tasks)}", flush=True)
    rows = []
    by = {}
    for r in res:
        by.setdefault((r["rule"], r["width"]), []).append(r)
    for (rule, width), rr in by.items():
        common = set(rr[0]["codes"])
        for r in rr[1:]:
            common &= set(r["codes"])
        common = sorted(common)
        cross = {}
        for k in ("a", "b", "table"):
            vals = []
            for r in rr:
                pos = [r["codes"].index(c) for c in common]
                arr = np.asarray(r["table"] if k == "table" else r[f"fit_window_{k}"])
                vals.append(arr[pos] if pos else np.zeros((0, 32)))
            v = np.stack(vals)  # (draws, windows, 32)
            cross[k] = (v.max(axis=0) - v.min(axis=0)).max(axis=0) if v.shape[1] else np.full(32, np.nan)
        for r in rr:
            for d in range(32):
                rows.append({"rule": rule, "width": width, "run": r["run"], "tau": d + 1,
                             "reservoir_seed": r["reservoir_seed"], "data_seed": r["data_seed"],
                             "windows": r["windows"], "rank": r["rank"],
                             "rank_eq_windows_minus_1": int(r["rank"] == r["windows"] - 1),
                             "dev_table_a": r["dev_table_a"][d], "dev_table_b": r["dev_table_b"][d],
                             "windows_common_to_draws": len(common),
                             "cross_draw_range_a": cross["a"][d], "cross_draw_range_b": cross["b"][d],
                             "cross_draw_range_table": cross["table"][d]})
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "d2_eca_rank.csv"), index=False)
    return df


# ------------------------------------------------------------------ D3

def run_d3():
    ph = pd.read_csv(os.path.join(BR, "per_horizon.csv"), low_memory=False)
    g = ph[(ph.kind == "ca2d") & (ph.arm == "gauss")].copy()
    agg = g.groupby(["rule_name", "size", "tau"]).agg(
        floor_hit_rate=("floor_hit", "mean"), r2_mean=("r2", "mean"), kl_bits_mean=("kl_bits", "mean"),
        n_draws=("run", "nunique")).reset_index()
    tot = g.groupby(["rule_name", "size"])["kl_bits"].sum()
    fh = g[g.floor_hit == 1].groupby(["rule_name", "size"])["kl_bits"].sum()
    share = (fh.reindex(tot.index).fillna(0) / tot.replace(0, np.nan)).rename("share_SB_floor_hit")
    agg = agg.merge(share.reset_index(), on=["rule_name", "size"])
    agg.to_csv(os.path.join(OUT, "d3_floor_2d.csv"), index=False)
    return agg, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=["d1", "d2", "d3"])
    ap.add_argument("--workers", type=int, default=9)
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    timing_path = os.path.join(OUT, "timing.json")
    timing = json.load(open(timing_path)) if os.path.exists(timing_path) else {}
    for item in args.only:
        t0 = time.time()
        {"d1": lambda: run_d1(args.workers), "d2": lambda: run_d2(args.workers), "d3": run_d3}[item]()
        timing[item] = time.time() - t0
        print(f"{item} done in {timing[item]:.0f}s", flush=True)
        json.dump(timing, open(timing_path, "w"))


if __name__ == "__main__":
    main()
