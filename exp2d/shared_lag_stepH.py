"""Step H: held-out rules (H-random 150 from the 611 scan, H-empty 30 with S = {}).

32x32, burn-in 128, 64 channels, 2 draws per rule, n_fixed subsamples. S_SL, S_CR
(last round's code) and the published S (n_fixed, float64) on identical subsamples,
plus activity and density by the scan's definition. Seeds: DEVIATIONS.md section 4.
Runtime: the first 20 rule-draws are a pilot whose projection is recorded; the 8-hour cut
was waived by the user, so the full sets are always run.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC):
    if _p not in sys.path:
        sys.path.insert(0, _p)

OUT = os.path.join(_HERE, "..", "results", "shared_lag")
SCAN = os.path.join(_HERE, "..", "results2d", "b2_rule_scan.csv")
LN2 = math.log(2)
SEED = 0
SIZE, BURNIN, TAU = 32, 128, 32


def rule_sets():
    from lifelike import RULES

    scan = pd.read_csv(SCAN)
    scan["idx"] = np.arange(len(scan))
    ref = {r for r, _ in RULES.values()}
    cand = scan[~scan.rule.isin(ref)].reset_index(drop=True)
    pick = np.random.default_rng(20261002).choice(len(cand), 150, replace=False)
    hr = cand.iloc[pick][["rule", "idx"]].to_dict("records")
    hr_rules = {r["rule"] for r in hr}
    pool = []
    for k in range(1, 9):
        for born in itertools.combinations(range(1, 9), k):
            pool.append("B" + "".join(map(str, born)) + "/S")
    pool = sorted(r for r in pool if r not in ("B2/S", "B234/S") and r not in hr_rules and r not in ref)
    pick_e = np.random.default_rng(20261003).choice(len(pool), 30, replace=False)
    scan_idx = dict(zip(scan.rule, scan.idx))
    he = []
    for j, i in enumerate(pick_e):
        r = pool[i]
        he.append({"rule": r, "idx": int(scan_idx.get(r, 10000 + j))})
    return ([{**r, "set": "H-random", "order": k} for k, r in enumerate(hr)],
            [{**r, "set": "H-empty", "order": k} for k, r in enumerate(he)], len(pool), len(cand))


def activity_density(rule):
    from lifelike import evolve_lifelike, parse_bs, step_lifelike

    rng = np.random.default_rng(SEED + 17)
    state = (rng.random((64, SIZE, SIZE)) < 0.5).astype(np.uint8)
    state = evolve_lifelike(state, BURNIN, rule)
    born, survive = parse_bs(rule)
    dens, ch = [float(state.mean())], []
    for _ in range(TAU):
        nxt = step_lifelike(state, born, survive)
        ch.append(float((nxt != state).mean()))
        dens.append(float(nxt.mean()))
        state = nxt
    return float(np.mean(ch)), float(np.mean(dens))


def task(t):
    import torch
    import bayes_ridge as br
    import bayes_ridge_run as R
    import chain_rule as cr
    import shared_lag as sl
    from lifelike import lifelike_stacked_pair
    from reservoir2d import make_reservoir_2d

    torch.set_num_threads(1)
    t0 = time.time()
    rule, idx, run = t["rule"], t["idx"], t["run"]
    act, dens = activity_density(rule)
    reservoir = make_reservoir_2d(seed=SEED + 1000 * run, depth=3, channels=64, kernel_size=3,
                                  ridge_lambda=0.03, device="cpu")
    x, y = lifelike_stacked_pair(rule=rule, num_samples=512, size=SIZE, burnin=BURNIN, tau_max=TAU,
                                 seed=SEED + idx + 100_000 * run, device="cpu", p_init=0.5)
    with torch.no_grad():
        h = reservoir.phi(x)
    feats = h.movedim(1, 3).reshape(-1, 64).numpy()
    targ = y.movedim(1, 3).reshape(-1, 32).numpy()
    xin = x[:, 0].reshape(-1).numpy()
    sseed = R.subsample_seed("ca2d", run, 100 + idx, SIZE)
    sub = np.sort(np.random.default_rng(sseed).choice(len(feats), R.N_FIXED, replace=False))
    Hs, Ys = br.normalize_design(feats[sub], targ[sub], 64)
    S_pub = br.spectral_bits(br.ridge_readout(br.make_design(Hs, Ys, need_rss=False), 0.03))
    Hp = cr.retained_basis(Hs)
    Y = targ[sub].astype(np.uint8)
    y0 = xin[sub].astype(np.uint8)
    res = cr.score(Hp, Y, "cr")
    S_CR = cr.total_bits(res)
    r = sl.fit(Hp, Y, y0, aggregate=False)
    row = {**{k: t[k] for k in ("set", "order", "rule", "idx", "run")}, "subsample_seed": sseed,
           "data_seed": SEED + idx + 100_000 * run, "activity": act, "density": dens,
           "S": S_pub, "S_CR": S_CR, "S_SL": sl.bits(r["S"]), "K_b": sl.bits(r["K_b"]),
           "K_h_sum": sl.bits(r["K_h_sum"]), "alpha_b": r["alpha_b"], "cap_b": int(r["cap_b"]),
           "floor_b": int(r["floor_b"]), "converged": int(r["converged"]), "iters": r["iters"],
           "newton_fail": r["newton_fail"], "n_horizons": len(r["per"]), "n_degenerate": len(r["degenerate"]),
           "frac_separated": np.mean([p["separated"] for p in r["per"]]) if r["per"] else np.nan,
           "n_cap_h": sum(p["cap_h"] for p in r["per"]), "n_floor_h": sum(p["floor_h"] for p in r["per"]),
           "cr_nonconv": sum(1 - int(x_["converged"]) for x_ in res),
           "time_s": time.time() - t0}
    for l in range(8):
        row[f"beta{l + 1}"] = r["beta"][l]
        row[f"beta{l + 1}_sd"] = r["beta_sd"][l]
    per = [{"set": t["set"], "rule": rule, "run": run, "size": SIZE, "tau": p["tau"],
            "K_h_bits": sl.bits(p["K_h"]), "alpha_h": p["alpha_h"], "gamma_h": p["gamma_h"],
            "cap_h": int(p["cap_h"]), "floor_h": int(p["floor_h"]), "accuracy": p["accuracy"],
            "separated": int(p["separated"]), "S_CR_kl_bits": res[p["tau"] - 1]["kl"] / LN2}
           for p in r["per"]]
    return row, per


def safe_task(t):
    import traceback

    try:
        return task(t)
    except Exception:  # recorded as an error row; never lost silently
        return ({**{k: t[k] for k in ("set", "order", "rule", "idx", "run")}, "error": traceback.format_exc()}, [])


def _append(path, rows):
    if not rows:
        return
    pd.DataFrame(rows).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def main():
    os.makedirs(OUT, exist_ok=True)
    inc_rows = os.path.join(OUT, "stepH_rows.incremental.csv")
    inc_per = os.path.join(OUT, "stepH_per_horizon.incremental.csv")
    for p_ in (inc_rows, inc_per):
        if os.path.exists(p_):
            os.remove(p_)
    hr, he, n_pool, n_cand = rule_sets()
    json.dump({"H-random": hr, "H-empty": he, "H-empty pool size": n_pool, "H-random candidates": n_cand},
              open(os.path.join(OUT, "stepH_rule_sets.json"), "w"), indent=1)
    # drawn order, interleaved so that a cut keeps the first 100 H-random and first 20 H-empty
    rules = sorted(hr + he, key=lambda r: (r["order"] / (150 if r["set"] == "H-random" else 30), r["set"]))
    tasks = [{**r, "run": run} for r in rules for run in range(2)]
    t0 = time.time()
    rows, pers = [], []
    pilot, rest = tasks[:20], tasks[20:]
    with ProcessPoolExecutor(max_workers=9) as pool:
        for row, per in pool.map(safe_task, pilot):
            rows.append(row)
            pers += per
            _append(inc_rows, [row])
            _append(inc_per, per)
        pilot_wall = time.time() - t0
        mean_task = float(np.mean([r["time_s"] for r in rows if "time_s" in r]))
        proj = mean_task * len(tasks) / 9
        cut = False  # runtime cut waived by the user (DEVIATIONS.md section 6); projection recorded only
        note = {"pilot_wall_s": pilot_wall, "mean_task_s": mean_task, "projected_total_h": proj / 3600, "cut": cut}
        print(note, flush=True)
        if cut:
            keep_r = {r["rule"] for r in hr[:100]}
            keep_e = {r["rule"] for r in he[:20]}
            rest = [t for t in rest if t["rule"] in keep_r | keep_e]
        json.dump(note, open(os.path.join(OUT, "stepH_runtime.json"), "w"), indent=1)
        futs = [pool.submit(safe_task, t) for t in rest]
        for i, f in enumerate(as_completed(futs)):
            row, per = f.result()
            rows.append(row)
            pers += per
            _append(inc_rows, [row])
            _append(inc_per, per)
            if "error" in row:
                print(f"ERROR {row['rule']} run {row['run']}: {row['error'][-300:]}", flush=True)
                continue
            print(f"[{len(rows)}/{len(rest) + 20} {time.time() - t0:6.0f}s] {row['set']} {row['rule']} run {row['run']}: "
                  f"S={row['S']:.1f} S_CR={row['S_CR']:.0f} S_SL={row['S_SL']:.0f} K_b={row['K_b']:.0f} act={row['activity']:.4f}",
                  flush=True)
    pd.DataFrame(rows).sort_values(["set", "order", "run"]).to_csv(os.path.join(OUT, "stepH.csv"), index=False)
    pd.DataFrame(pers).to_csv(os.path.join(OUT, "stepH_per_horizon.part.csv"), index=False)
    json.dump({"H": time.time() - t0}, open(os.path.join(OUT, "timing_H.json"), "w"))
    print(f"done H in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
