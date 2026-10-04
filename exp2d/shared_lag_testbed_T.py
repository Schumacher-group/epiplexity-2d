"""Test bed T for the shared-lag estimator (cases: results/shared_lag/DEVIATIONS.md section 3).

T1 identity and decomposition (gated), T2 exact invariances (gated), T3 stationary
site dynamics, T4 frozen / period-2, T5 null reference, T6 inserted duplicate,
plus the 1D float64 S_CR check against saved values.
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
import shared_lag as sl  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "shared_lag")
LN2 = math.log(2)
SEED_T = 20_261_100
FEAT = {"1D": ("eca", 30, 63, True), "2D": ("ca2d", 0, 32, False)}
CHAINS = {"no_survival": (1.0, 0.4), "persistent": (0.1, 0.1)}   # (p(1->0), p(0->1))


def fit_rec(r, base):
    """Fit-level and per-horizon records (bits)."""
    fit = {**base, "S_SL": sl.bits(r["S"]), "K_b": sl.bits(r["K_b"]), "K_h_sum": sl.bits(r["K_h_sum"]),
           "alpha_b": r["alpha_b"], "cap_b": int(r["cap_b"]), "floor_b": int(r["floor_b"]),
           "gamma_b": r["gamma_b"], "converged": int(r["converged"]), "iters": r["iters"],
           "newton_fail": r["newton_fail"], "n_horizons": len(r["per"]), "n_degenerate": len(r["degenerate"]),
           "n_separated": sum(p["separated"] for p in r["per"]), "n_cap_h": sum(p["cap_h"] for p in r["per"]),
           "n_floor_h": sum(p["floor_h"] for p in r["per"]),
           "logloss_bits": sum(p["logloss_nats"] for p in r["per"]) / LN2,
           "K_h_tau1_bits": sl.bits(r["per"][0]["K_h"]) if r["per"] and r["per"][0]["tau"] == 1 else np.nan,
           "K_h_tau_ge2_bits": sl.bits(sum(p["K_h"] for p in r["per"] if p["tau"] >= 2))}
    for l in range(len(r["beta"])):
        fit[f"beta{l + 1}"] = r["beta"][l]
        fit[f"beta{l + 1}_sd"] = r["beta_sd"][l]
    per = [{**base, "tau": p["tau"], "K_h_bits": sl.bits(p["K_h"]), "alpha_h": p["alpha_h"],
            "gamma_h": p["gamma_h"], "cap_h": int(p["cap_h"]), "floor_h": int(p["floor_h"]),
            "accuracy": p["accuracy"], "separated": int(p["separated"]), "logloss_bits": p["logloss_nats"] / LN2,
            "n_rows": p["n_rows"]} for p in r["per"]]
    return fit, per


def load(feat, draw=0):
    import chain_rule_data as cd

    kind, key, size, f64 = FEAT[feat] if feat in FEAT else feat
    return cd.load(kind, key, draw, size, f64=f64)


def task(t):
    fits, pers = [], []
    case = t["case"]

    def run(H, Y, y0, base, D=None, cr_too=False):
        Yd = Y if D is None else Y[:, :D]
        r = sl.fit(H, Yd, y0)
        f, p = fit_rec(r, {**base, "D": Yd.shape[1]})
        if cr_too:
            res = cr.score(H, Yd, "cr")
            f["S_CR"] = cr.total_bits(res)
            f["S_CR_prefix"] = json.dumps([float(np.cumsum([x["kl"] for x in res])[k - 1] / LN2)
                                           for k in (4, 8, 16, 32) if k <= Yd.shape[1]])
        fits.append(f)
        pers.extend(p)

    if case == "T2":
        k = ("eca", 110, 63, True) if t["feat"] == "1D" else ("ca2d", 0, 32, False)
        d = load(k, t["draw"])
        b = {"case": "T2", "feat": t["feat"], "draw": t["draw"]}
        run(d["Hproj"], d["Y"], d["x"], {**b, "variant": "orig"})
        run(d["Hproj"], 1 - d["Y"], 1 - d["x"], {**b, "variant": "flip_all"})
        rng = np.random.default_rng(SEED_T + 7 + t["draw"])
        m = d["H"].shape[1]
        Q, R = np.linalg.qr(rng.standard_normal((m, m)))
        Q = Q * np.sign(np.diag(R))
        run(cr.retained_basis(5.0 * (d["H"] @ Q)), d["Y"], d["x"], {**b, "variant": "rotate_x5"})
    elif case == "T3":
        d = load(t["feat"])
        p10, p01 = CHAINS[t["chain"]]
        rng = np.random.default_rng(SEED_T + 1000 * t["seed"] + (0 if t["chain"] == "no_survival" else 500))
        n = d["Y"].shape[0]
        pi1 = p01 / (p01 + p10)
        y = (rng.random(n) < pi1).astype(np.uint8)
        y0 = y.copy()
        Y = np.zeros((n, 32), np.uint8)
        for tau in range(32):
            u = rng.random(n)
            y = np.where(y == 1, (u >= p10), (u < p01)).astype(np.uint8)
            Y[:, tau] = y
        b = {"case": "T3", "feat": t["feat"], "chain": t["chain"], "seed": t["seed"]}
        for D in (4, 8, 16):
            run(d["Hproj"], Y, y0, b, D=D)
        run(d["Hproj"], Y, y0, b, D=32, cr_too=True)
    elif case == "T4":
        if t["kind"] == "frozen":
            d = load(t["feat"], t["draw"])
            Y = np.repeat(d["x"][:, None], 32, axis=1)
        else:
            d = load(("eca", 110, 63, True), t["draw"])
            Y = d["Y"].copy()
            Y[:, 1] = d["x"]                      # y_2 = y_0
            for tau in range(2, 32):
                Y[:, tau] = Y[:, tau - 2]
        run(d["Hproj"], Y, d["x"], {"case": "T4", "kind": t["kind"], "feat": t["feat"], "draw": t["draw"]},
            cr_too=True)
    elif case == "T5":
        d = load(t["feat"])
        rng = np.random.default_rng(SEED_T + 3000 + 1000 * t["seed"] + int(100 * t["p"]))
        n = d["Y"].shape[0]
        y0 = (rng.random(n) < t["p"]).astype(np.uint8)
        Y = (rng.random((n, 32)) < t["p"]).astype(np.uint8)
        run(d["Hproj"], Y, y0, {"case": "T5", "feat": t["feat"], "p": t["p"], "seed": t["seed"]})
    elif case == "T6":
        d = load(("eca", 110, 63, True), t["draw"])
        Y = d["Y"]
        Yd = np.hstack([Y[:, :4], Y[:, 3:4], Y[:, 4:]])
        b = {"case": "T6", "draw": t["draw"]}
        run(d["Hproj"], Y, d["x"], {**b, "variant": "orig"})
        run(d["Hproj"], Yd, d["x"], {**b, "variant": "dup"})
    elif case == "F64":
        d = load(("eca", t["rule"], 63, True), 0)
        fits.append({"case": "F64", "rule": t["rule"], "S_CR_f64": cr.total_bits(cr.score(d["Hproj"], d["Y"], "cr"))})
    return fits, pers


def t1():
    rng = np.random.default_rng(1)
    n, m, D, L = 1500, 6, 6, 3
    H = rng.standard_normal((n, m))
    y0 = (rng.random(n) < 0.4).astype(np.uint8)
    beta_true = np.array([-1.5, 0.6, 0.3])
    ser = [y0]
    Y = np.zeros((n, D), np.uint8)
    for t in range(D):
        eta = 0.2 + H @ (rng.standard_normal(m) * 0.5) + sum(beta_true[l] * ser[t - l] for l in range(L) if t - l >= 0)
        Y[:, t] = rng.random(n) < 1 / (1 + np.exp(-eta))
        ser.append(Y[:, t])
    r = sl.fit(H, Y, y0, L=L)
    keep = [k for k in range(len(r["per"])) if not r["cap_h"][k]]
    blocks = [r["S_tt"][k] for k in keep]
    Cs = [r["C_t"][k] for k in keep]
    kdim = m * len(keep) + (0 if r["cap_b"] else L)
    S = np.zeros((kdim, kdim))
    A = np.zeros(kdim)
    for i, k in enumerate(keep):
        S[i * m:(i + 1) * m, i * m:(i + 1) * m] = blocks[i]
        A[i * m:(i + 1) * m] = r["alpha_h"][k]
        if not r["cap_b"]:
            S[i * m:(i + 1) * m, -L:] = Cs[i]
            S[-L:, i * m:(i + 1) * m] = Cs[i].T
    if not r["cap_b"]:
        S[-L:, -L:] = r["Sbb"]
        A[-L:] = r["alpha_b"]
    mu = np.concatenate([r["W"][k] for k in keep] + ([r["beta"]] if not r["cap_b"] else []))
    Sigma = np.linalg.inv(S + np.diag(A))
    ld_SA = np.linalg.slogdet(S + np.diag(A))[1]
    kl_exact = 0.5 * (np.sum(A * np.diag(Sigma)) + mu @ (A * mu) - kdim + ld_SA - np.sum(np.log(A)))
    kl_logdet = 0.5 * np.linalg.slogdet(np.eye(kdim) + (S / np.sqrt(A)[:, None]) / np.sqrt(A)[None, :])[1]
    kl_decomp = r["S"]
    rel1 = abs(kl_exact - kl_logdet) / abs(kl_exact)
    rel2 = abs(kl_exact - kl_decomp) / abs(kl_exact)
    return {"converged": r["converged"], "iters": r["iters"], "kl_exact": kl_exact, "kl_logdet": kl_logdet,
            "kl_decomp": kl_decomp, "rel_logdet": rel1, "rel_decomp": rel2, "pass": bool(max(rel1, rel2) < 1e-8),
            "alpha_h": r["alpha_h"].tolist(), "alpha_b": r["alpha_b"], "beta": r["beta"].tolist(),
            "beta_sd": r["beta_sd"].tolist(), "K_b_bits": sl.bits(r["K_b"])}


def build():
    ts = []
    for feat in ("1D", "2D"):
        for dr in range(3):
            ts.append({"case": "T2", "feat": feat, "draw": dr})
    for chain in CHAINS:
        for feat in ("2D", "1D"):
            for s in range(10):
                ts.append({"case": "T3", "chain": chain, "feat": feat, "seed": s})
    for dr in range(3):
        ts.append({"case": "T4", "kind": "frozen", "feat": "2D", "draw": dr})
        ts.append({"case": "T4", "kind": "frozen", "feat": "1D", "draw": dr})
        ts.append({"case": "T4", "kind": "period2", "feat": "1D (rule 110)", "draw": dr})
    for feat in ("2D", "1D"):
        for p in (0.5, 0.2):
            for s in range(20):
                ts.append({"case": "T5", "feat": feat, "p": p, "seed": s})
    for dr in range(3):
        ts.append({"case": "T6", "draw": dr})
    for rule in (30, 54, 90, 110, 184):
        ts.append({"case": "F64", "rule": rule})
    return ts


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    r1 = t1()
    json.dump(r1, open(os.path.join(OUT, "T1.json"), "w"), indent=1)
    print("T1", r1["rel_logdet"], r1["rel_decomp"], r1["pass"], flush=True)
    tasks = build()
    fits, pers = [], []
    with ProcessPoolExecutor(max_workers=9) as pool:
        futs = {pool.submit(task, t): t for t in tasks}
        for i, f in enumerate(as_completed(futs)):
            a, b = f.result()
            fits += a
            pers += b
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:6.0f}s] {futs[f]}", flush=True)
    pd.DataFrame(fits).to_csv(os.path.join(OUT, "T_fits.csv"), index=False)
    pd.DataFrame(pers).to_csv(os.path.join(OUT, "T_per_horizon.csv"), index=False)
    json.dump({"T": time.time() - t0}, open(os.path.join(OUT, "timing_T.json"), "w"))
    print(f"done T in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
