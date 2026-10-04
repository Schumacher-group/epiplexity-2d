"""Test bed A (1D table reference) and Step C for ECA width 63.

Per (rule, draw) on the main run's n_fixed subsample (width 63: all samples):
  A1  Beta-binomial exact reference per horizon.
  A2  logistic-normal exact type-II ML, exact and Laplace KL at those
      hyperparameters; the Laplace/MacKay fit with its own hyperparameters is the
      indicator-basis S_PH^S (flat intercept, Schur, one isotropic group).
  A3  S_PH, S_PH^S and S_CR on centred window-indicator columns.
  C   S_CR and S_PH^S on the reservoir features (Step C, ECA). S_PH on the
      reservoir features is the saved previous-round value.
"""

from __future__ import annotations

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
sys.path.insert(0, _HERE)
import chain_rule as cr  # noqa: E402
import chain_rule_tables as T  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "chain_rule")
LN2 = math.log(2)


def cr_rec(r):
    return {"kl_bits": r["kl"] / LN2, "alpha_h": r["alpha"][0],
            "alpha_y": r["alpha"][1] if len(r["alpha"]) > 1 else np.nan,
            "gamma_h": r["gamma"][0], "gamma_y": r["gamma"][1] if len(r["gamma"]) > 1 else np.nan,
            "cap_h": int(r["capped"][0]), "cap_y": int(r["capped"][1]) if len(r["capped"]) > 1 else 0,
            "floor_h": int(r["floor_hit"][0]),
            "floor_y": int(r["floor_hit"][1]) if len(r["floor_hit"]) > 1 else 0,
            "converged": int(r["converged"]), "iters": r["iters"], "accuracy": r["accuracy"],
            "degenerate": int(r["degenerate"]), "n_lags": r["n_lags"], "n_rows": r["n_rows"],
            "newton_fail": r["newton_fail"]}


def task(t):
    import chain_rule_data as cd

    t0 = time.time()
    rule, run = t["rule"], t["run"]
    d = cd.load("eca", rule, run, 63, with_windows=True)
    Y, win = d["Y"], d["window"]
    codes, inv = np.unique(win, return_inverse=True)
    nw = np.bincount(inv).astype(float)
    ind = np.zeros((len(win), 32))
    ind[np.arange(len(win)), win] = 1.0
    ind -= ind.mean(axis=0, keepdims=True)
    base = {"rule": rule, "run": run, "subsample_seed": d["subsample_seed"],
            "windows": len(codes), "retained_dim": d["Hproj"].shape[1]}
    arms = {"ind_cr": cr.score(ind, Y, "cr"), "ind_ph": cr.score(ind, Y, "ph"),
            "ind_phs": cr.score(ind, Y, "phs"), "res_cr": cr.score(d["Hproj"], Y, "cr"),
            "res_phs": cr.score(d["Hproj"], Y, "phs")}
    rowsA, rowsC = [], []
    for tau in range(1, 33):
        kw = np.bincount(inv, weights=Y[:, tau - 1].astype(float))
        a1 = T.a1_horizon(nw, kw)
        a2 = T.a2_horizon(nw, kw)
        row = {**base, "tau": tau, "separated": int(np.all((kw == 0) | (kw == nw))),
               "A1_kl_bits": a1["kl"] / LN2, "A1_a": a1["a"], "A1_b": a1["b"],
               "A1_bound_lo": a1["bound_lo"], "A1_bound_hi": a1["bound_hi"], "A1_clipped": a1["clipped"],
               "degenerate": a1["degenerate"],
               "A2_kl_exact_bits": a2["kl_exact"] / LN2, "A2_kl_laplace_bits": a2["kl_laplace"] / LN2,
               "A2_mu0": a2["mu0"], "A2_alpha": a2["alpha"], "A2_bound": a2["bound"],
               "A2_kl_mackay_bits": arms["ind_phs"][tau - 1]["kl"] / LN2}
        for k in ("ind_cr", "ind_ph", "ind_phs", "res_cr", "res_phs"):
            row[f"{k}_bits"] = arms[k][tau - 1]["kl"] / LN2
        rowsA.append(row)
        rowsC.append({"kind": "eca", "rule": rule, "run": run, "size": 63, "tau": tau,
                      **cr_rec(arms["res_cr"][tau - 1]),
                      "phs_kl_bits": arms["res_phs"][tau - 1]["kl"] / LN2})
    return rowsA, rowsC, time.time() - t0


def main():
    from b6_eca_burnin import RULES as ECA_RULES

    os.makedirs(OUT, exist_ok=True)
    tasks = [{"rule": r, "run": run} for r in ECA_RULES for run in range(10)]
    t0 = time.time()
    A, C = [], []
    with ProcessPoolExecutor(max_workers=9) as pool:
        futs = [pool.submit(task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs)):
            a, c, dt = f.result()
            A += a
            C += c
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:6.0f}s] rule {a[0]['rule']} run {a[0]['run']} ({dt:.0f}s)", flush=True)
    pd.DataFrame(A).sort_values(["rule", "run", "tau"]).to_csv(os.path.join(OUT, "A_per_horizon.csv"), index=False)
    pd.DataFrame(C).sort_values(["rule", "run", "tau"]).to_csv(os.path.join(OUT, "stepC_eca_per_horizon.part.csv"), index=False)
    json.dump({"A_and_C_eca": time.time() - t0}, open(os.path.join(OUT, "timing_A.json"), "w"))
    print(f"done A in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
