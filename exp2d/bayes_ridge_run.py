"""Evidence-optimised Bayesian readout vs the published spectral code (Steps 1-3).

Per (rule, draw[, board size]) on identical features and draws:
  S_full      published spectral code, ridge lambda = 0.03, all pooled site-samples
  S_nfixed    the same on a uniform subsample of n_fixed = 32,256 site-samples
  S_B         sum_d KL_d at the per-horizon evidence optimum (Gaussian, floor 1e-6)
  S_B + g/2   plug-in regret analogue, sum_d (KL_d + gamma_d / 2)
  S_B floor 1e-4, S_B shared (one sigma^2, sigma_w^2 across horizons),
  S_B Bernoulli (logistic Laplace, raw 0/1 targets, unpenalised intercept),
  conditioning of G on the full data, and (2D, four rules) an n-sweep.

Protocols are the repository's: ECA (src/eca.py; 256 channels, depth 3, kernel
3, tau 32, N = 512, burn-in 1000, widths 63 and 64) and the 2D observer of the
earlier rounds (exp2d/reservoir2d.py; 64 channels, depth 3, kernel 3, tau 32,
N = 512, burn-in 128, boards 16, 24, 32, 48, 64). Reservoir forward passes in
float32 on CPU (the existing code's device); readout algebra in float64.

Usage:
  python exp2d/bayes_ridge_run.py --stage eca --width 63
  python exp2d/bayes_ridge_run.py --stage eca --width 64
  python exp2d/bayes_ridge_run.py --stage ca2d
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC, os.path.join(_REPO_SRC, "appendix")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = os.path.join(_HERE, "..", "results", "bayes_ridge")
SEED = 0
N_RUNS = 10
N_FIXED = 32_256          # 512 x 63
TAU = 32
RIDGE_LAMBDA = 0.03
FLOORS = (1e-6, 1e-4)
SUB_BASE = 20_260_929     # subsample seeds, see subsample_seed()
SIZES_2D = [16, 24, 32, 48, 64]
BURNIN_2D = 128
CHANNELS_2D = 64
NSWEEP_RULES = ["Life (B3/S23)", "Diamoeba (B35678/S5678)", "Serviettes (B234/S)",
                "Vote (B5678/S45678)"]
NSWEEP_NS = [N_FIXED // 4, N_FIXED // 2, N_FIXED]
NSWEEP_SEEDS = 5


def subsample_seed(kind: str, run: int, key: int, size: int) -> int:
    """1D: key = rule, size = width. 2D: key = rule_idx, size = board side."""
    offset = 0 if kind == "eca" else 500_000
    return SUB_BASE + 1_000_000 * run + offset + 1000 * size + key


def nsweep_seed(run: int, rule_idx: int, size: int, n: int, s: int) -> int:
    return SUB_BASE + 7 + 1_000_000 * run + 10_000 * s + 1000 * rule_idx + size + 17 * (n // 8064)


# ------------------------------------------------------------------ data

def eca_rows(rule: int, run: int, width: int):
    import torch
    import eca as eca_experiment
    from systems.eca import eca_stacked_pair

    torch.set_num_threads(1)
    res_seed = eca_experiment.SEED + 1000 * run
    data_seed = eca_experiment.SEED + rule + 100_000 * run
    reservoir = eca_experiment.make_eca_reservoir(res_seed)
    x, y = eca_stacked_pair(rule=rule, num_samples=eca_experiment.NUM_SAMPLES, width=width,
                            burnin=eca_experiment.BURNIN_STEPS, tau_max=eca_experiment.TAU_MAX,
                            seed=data_seed, device="cpu")
    with torch.no_grad():
        h = reservoir.phi(x)
    feats = h.movedim(1, 2).reshape(-1, reservoir.channels).numpy()
    targ = y.movedim(1, 2).reshape(-1, y.shape[1]).numpy()
    return feats, targ, reservoir.feature_dim, res_seed, data_seed


def ca2d_rows(rule_idx: int, run: int, size: int):
    import torch
    from lifelike import RULES, lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    torch.set_num_threads(1)
    name = list(RULES)[rule_idx]
    rule = RULES[name][0]
    res_seed = SEED + 1000 * run
    data_seed = SEED + rule_idx + 100_000 * run
    reservoir = make_reservoir_2d(seed=res_seed, depth=3, channels=CHANNELS_2D, kernel_size=3,
                                  ridge_lambda=RIDGE_LAMBDA, device="cpu")
    x, y = lifelike_stacked_pair(rule=rule, num_samples=512, size=size, burnin=BURNIN_2D,
                                 tau_max=TAU, seed=data_seed, device="cpu", p_init=0.5)
    with torch.no_grad():
        h = reservoir.phi(x)
    feats = h.movedim(1, 3).reshape(-1, reservoir.channels).numpy()
    targ = y.movedim(1, 3).reshape(-1, y.shape[1]).numpy()
    return feats, targ, reservoir.feature_dim, res_seed, data_seed


# ------------------------------------------------------------------ scoring

def horizon_rows(base: dict, arm: str, fit: dict) -> list[dict]:
    rows = []
    for d in range(len(fit["kl"])):
        rows.append({**base, "tau": d + 1, "arm": arm,
                     "alpha_hat": fit["alpha"][d], "beta_hat": fit.get("beta", [np.nan] * TAU)[d],
                     "lambda_hat": fit["lam"][d], "gamma": fit["gamma"][d],
                     "kl_bits": fit["kl"][d] / math.log(2), "r2": fit["r2"][d],
                     "converged": int(fit["converged"][d]), "iters": int(fit["iters"][d]),
                     "floor_hit": int(fit["floor_hit"][d]), "degenerate": int(fit["degenerate"][d]),
                     "alpha_inf": int(fit["alpha_inf"][d]),
                     "kl_schur_bits": fit.get("kl_schur", [np.nan] * TAU)[d] / math.log(2)})
    return rows


def gauss_summary(fit: dict) -> dict:
    ln2 = math.log(2)
    return {"S_B": float(fit["kl"].sum() / ln2),
            "S_B_plus_gamma": float((fit["kl"] + 0.5 * fit["gamma"]).sum() / ln2),
            "gamma_total": float(fit["gamma"].sum()),
            "S_B_nonfloor": float(fit["kl"][~fit["floor_hit"]].sum() / ln2),
            "n_nonconv": int((~fit["converged"]).sum()), "n_floor": int(fit["floor_hit"].sum()),
            "n_degenerate": int(fit["degenerate"].sum()), "n_alpha_inf": int(fit["alpha_inf"].sum())}


def run_bernoulli(Hs, Ys_raw, des, floor):
    """Bernoulli arm on the retained eigenbasis of G (the Gaussian arm's space)."""
    import bayes_ridge as br

    keep = des.g > 0
    Z = Hs @ des.U[:, keep]
    Xu, inv, counts = br.aggregate_rows(Z)
    out = {k: [] for k in ("alpha", "lam", "gamma", "kl", "kl_schur", "r2", "converged",
                           "iters", "floor_hit", "degenerate", "alpha_inf", "min_alpha",
                           "newton_fail")}
    for d in range(Ys_raw.shape[1]):
        succ = np.bincount(inv, weights=Ys_raw[:, d].astype(np.float64), minlength=len(counts))
        r = br.bernoulli_laplace(Xu, counts, succ, alpha_floor=floor)
        r["lam"] = r["alpha"]
        for k in out:
            out[k].append(r[k])
    return {k: np.asarray(v) for k, v in out.items()}, Xu, inv, counts


def rerun_bernoulli_floor(Xu, inv, counts, Ys_raw, fit6, floor):
    """Floor 1e-4: only horizons whose alpha path went below it can change."""
    import bayes_ridge as br

    fit = {k: v.copy() for k, v in fit6.items()}
    changed = []
    for d in range(Ys_raw.shape[1]):
        if fit6["degenerate"][d] or not (fit6["min_alpha"][d] < floor):
            continue
        succ = np.bincount(inv, weights=Ys_raw[:, d].astype(np.float64), minlength=len(counts))
        r = br.bernoulli_laplace(Xu, counts, succ, alpha_floor=floor)
        r["lam"] = r["alpha"]
        for k in fit:
            fit[k][d] = r[k]
        changed.append(d)
    return fit, changed


def score_task(task: dict) -> dict:
    import bayes_ridge as br

    t0 = time.time()
    kind, run = task["kind"], task["run"]
    if kind == "eca":
        feats, targ, fdim, res_seed, data_seed = eca_rows(task["rule"], run, task["size"])
        key = task["rule"]
    else:
        feats, targ, fdim, res_seed, data_seed = ca2d_rows(task["rule_idx"], run, task["size"])
        key = task["rule_idx"]
    n_total = feats.shape[0]
    if n_total < N_FIXED:
        raise RuntimeError(f"n_total {n_total} < n_fixed {N_FIXED} for {task}")
    base = {"kind": kind, "rule": task["rule"], "rule_name": task.get("rule_name", ""),
            "size": task["size"], "run": run}

    # full data: published S and conditioning
    H, Y = br.normalize_design(feats, targ, fdim)
    des_full = br.make_design(H, Y, need_rss=False)
    W = br.ridge_readout(des_full, RIDGE_LAMBDA)
    s_full = br.spectral_bits(W)
    cond = br.conditioning(des_full, W, RIDGE_LAMBDA)
    del H, Y

    # n_fixed subsample
    sseed = subsample_seed(kind, run, key, task["size"])
    if n_total > N_FIXED:
        idx = np.sort(np.random.default_rng(sseed).choice(n_total, N_FIXED, replace=False))
    else:
        idx = np.arange(n_total)
    Hs, Ys = br.normalize_design(feats[idx], targ[idx], fdim)
    Ys_raw = targ[idx]
    des = br.make_design(Hs, Ys)
    s_nfixed = br.spectral_bits(br.ridge_readout(des, RIDGE_LAMBDA))

    per_h = []
    g6 = br.gauss_evidence(des, floor_rel=FLOORS[0])
    g4 = br.gauss_evidence(des, floor_rel=FLOORS[1])
    sh = br.gauss_shared(des, floor_rel=FLOORS[0])
    per_h += horizon_rows(base, "gauss", g6)
    per_h += horizon_rows(base, "gauss_floor1e-4", g4)
    sh_h = {"alpha": np.full(TAU, sh["alpha"]), "beta": np.full(TAU, sh["beta"]),
            "lam": np.full(TAU, sh["lam"]), "gamma": sh["gamma"], "kl": sh["kl"], "r2": sh["r2"],
            "converged": np.full(TAU, sh["converged"]), "iters": np.full(TAU, sh["iters"]),
            "floor_hit": np.full(TAU, sh["floor_hit"]), "degenerate": des.yy <= 0,
            "alpha_inf": np.full(TAU, sh["alpha_inf"])}
    per_h += horizon_rows(base, "gauss_shared", sh_h)

    gs6, gs4 = gauss_summary(g6), gauss_summary(g4)
    main = {**base, "reservoir_seed": res_seed, "data_seed": data_seed, "subsample_seed": sseed,
            "n_total": n_total, "n_fixed": N_FIXED, "num_rank_full": des_full.num_rank,
            "num_rank_sub": des.num_rank, "S_full": s_full, "S_nfixed": s_nfixed,
            **gs6, "S_B_floor1e-4": gs4["S_B"], "n_floor_1e-4": gs4["n_floor"],
            "S_B_shared": sh["kl_total"] / math.log(2)}
    shared_row = {**base, "S_B": gs6["S_B"], "S_B_shared": main["S_B_shared"],
                  "alpha_shared": sh["alpha"], "beta_shared": sh["beta"], "lambda_shared": sh["lam"],
                  "gamma_total_shared": sh["gamma_total"], "D_eff": sh["D_eff"],
                  "converged": int(sh["converged"]), "iters": sh["iters"],
                  "floor_hit": int(sh["floor_hit"]), "alpha_inf": int(sh["alpha_inf"])}
    cond_row = {**base, "S_full": s_full, **cond}
    floor_row = {**base, "S_B_1e-6": gs6["S_B"], "S_B_1e-4": gs4["S_B"],
                 "delta": gs4["S_B"] - gs6["S_B"], "n_floor_1e-6": gs6["n_floor"],
                 "n_floor_1e-4": gs4["n_floor"]}

    bern_row = None
    if task["bernoulli"]:
        tb = time.time()
        b6, Xu, inv, counts = run_bernoulli(Hs, Ys_raw, des, FLOORS[0])
        per_h += horizon_rows(base, "bern", b6)
        bern_row = {**base, "S_B": gs6["S_B"],
                    "S_B_bern": float(b6["kl"].sum() / math.log(2)),
                    "S_B_bern_schur": float(b6["kl_schur"].sum() / math.log(2)),
                    "gamma_total_bern": float(b6["gamma"].sum()),
                    "n_nonconv": int((~b6["converged"].astype(bool)).sum()),
                    "n_floor": int(b6["floor_hit"].sum()),
                    "n_degenerate": int(b6["degenerate"].sum()),
                    "n_alpha_inf": int(b6["alpha_inf"].sum()),
                    "n_newton_fail": int(b6["newton_fail"].sum()),
                    "n_unique_rows": len(counts), "retained_dim": Xu.shape[1]}
        main["S_B_bern"] = bern_row["S_B_bern"]
        if task["bern_floor2"]:
            b4, changed = rerun_bernoulli_floor(Xu, inv, counts, Ys_raw, b6, FLOORS[1])
            per_h += [r for r in horizon_rows(base, "bern_floor1e-4", b4) if r["tau"] - 1 in changed]
            bern_row["S_B_bern_floor1e-4"] = float(b4["kl"].sum() / math.log(2))
            bern_row["n_floor_1e-4"] = int(b4["floor_hit"].sum())
            floor_row["S_B_bern_1e-6"] = bern_row["S_B_bern"]
            floor_row["S_B_bern_1e-4"] = bern_row["S_B_bern_floor1e-4"]
            floor_row["bern_horizons_rerun"] = len(changed)
        bern_row["time_s"] = time.time() - tb

    nsweep = []
    if task["nsweep"]:
        for n in NSWEEP_NS:
            for s in range(NSWEEP_SEEDS):
                ns = nsweep_seed(run, key, task["size"], n, s)
                ii = np.sort(np.random.default_rng(ns).choice(n_total, n, replace=False))
                Hn, Yn = br.normalize_design(feats[ii], targ[ii], fdim)
                dn = br.make_design(Hn, Yn)
                gn = br.gauss_evidence(dn, floor_rel=FLOORS[0])
                sn = gauss_summary(gn)
                nsweep.append({**base, "n": n, "subsample_seed": ns, "S_B": sn["S_B"],
                               "S_nfixed_equiv": br.spectral_bits(br.ridge_readout(dn, RIDGE_LAMBDA)),
                               "n_floor": sn["n_floor"], "n_nonconv": sn["n_nonconv"]})

    main["time_s"] = time.time() - t0
    return {"main": main, "per_h": per_h, "shared": shared_row, "cond": cond_row,
            "floor": floor_row, "bern": bern_row, "nsweep": nsweep}


# ------------------------------------------------------------------ driver

class CsvSink:
    def __init__(self, path, mode="w"):
        self.path, self.mode, self.f, self.w = path, mode, None, None

    def write(self, rows):
        if not rows:
            return
        if self.w is None:
            exists = os.path.exists(self.path) and self.mode == "a"
            self.f = open(self.path, self.mode, newline="")
            self.w = csv.DictWriter(self.f, fieldnames=list(rows[0].keys()), extrasaction="ignore")
            if not exists:
                self.w.writeheader()
        for r in rows:
            self.w.writerow({k: (f"{v:.10g}" if isinstance(v, float) else v) for k, v in r.items()})
        self.f.flush()


def build_tasks(stage, width, runs):
    tasks = []
    if stage == "eca":
        from b6_eca_burnin import RULES as ECA_RULES
        for rule in ECA_RULES:
            for run in range(runs):
                tasks.append({"kind": "eca", "rule": rule, "rule_idx": rule, "size": width,
                              "run": run, "bernoulli": width == 63, "bern_floor2": False,
                              "nsweep": False})
    else:
        from lifelike import RULES
        for size in sorted(SIZES_2D, reverse=True):
            for i, (name, (rule, _)) in enumerate(RULES.items()):
                for run in range(runs):
                    tasks.append({"kind": "ca2d", "rule": rule, "rule_name": name, "rule_idx": i,
                                  "size": size, "run": run, "bernoulli": True,
                                  "bern_floor2": True, "nsweep": name in NSWEEP_RULES})
    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["eca", "ca2d"], required=True)
    ap.add_argument("--width", type=int, default=63)
    ap.add_argument("--runs", type=int, default=N_RUNS)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--limit", type=int, default=None, help="first K tasks only (pilot)")
    ap.add_argument("--tag", type=str, default="")
    args = ap.parse_args()

    os.makedirs(os.path.join(OUT, "parts"), exist_ok=True)
    tasks = build_tasks(args.stage, args.width, args.runs)
    if args.limit:
        tasks = tasks[: args.limit]
    label = f"eca_w{args.width}" if args.stage == "eca" else "ca2d_reference"
    label += args.tag
    sinks = {k: CsvSink(os.path.join(OUT, "parts", f"{label}.{k}.part.csv"))
             for k in ("main", "per_h", "shared", "cond", "floor", "bern", "nsweep")}
    t0 = time.time()
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(score_task, t): t for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            for k, sink in sinks.items():
                v = res[k]
                sink.write(v if isinstance(v, list) else ([v] if v else []))
            done += 1
            m = res["main"]
            print(f"[{done}/{len(tasks)} {time.time() - t0:7.0f}s] {m['kind']} {m['rule_name'] or m['rule']} "
                  f"L={m['size']} run={m['run']}: S={m['S_full']:.2f} S_n={m['S_nfixed']:.2f} "
                  f"S_B={m['S_B']:.2f} sh={m['S_B_shared']:.2f} bern={m.get('S_B_bern', float('nan')):.2f} "
                  f"floor={m['n_floor']} nc={m['n_nonconv']} ({m['time_s']:.1f}s)", flush=True)
    wall = time.time() - t0
    with open(os.path.join(OUT, "parts", f"{label}.timing.json"), "w") as f:
        json.dump({"stage": label, "tasks": len(tasks), "workers": args.workers,
                   "wall_s": wall}, f)
    print(f"done {label} in {wall:.0f}s")


if __name__ == "__main__":
    main()
