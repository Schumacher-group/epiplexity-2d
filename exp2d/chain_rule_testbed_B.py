"""Test bed B: synthetic properties of the chain-rule estimator (S_CR) vs S_PH.

B1 null, B2 duplication (+ S_PH positive control), B3 bit-flip invariance (gated),
B4 feature invariance (gated), B5 deterministic targets, B6 monotone degradation.
Case construction is logged in results/chain_rule/DEVIATIONS.md section 4.
"""

from __future__ import annotations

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
sys.path.insert(0, _HERE)
import chain_rule as cr  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "chain_rule")
LN2 = math.log(2)
N = 32_256
HALF_LOG2N = 0.5 * math.log2(N)
EPS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
FEAT = {"1D": ("eca", 30, 63), "2D": ("ca2d", 0, 32)}
SEED_B = 20_261_000


def recs(res, base, arm):
    out = []
    for r in res:
        out.append({**base, "arm": arm, "tau": r["tau"], "kl_bits": r["kl"] / LN2,
                    "alpha_h": r["alpha"][0], "alpha_y": r["alpha"][1] if len(r["alpha"]) > 1 else np.nan,
                    "gamma_h": r["gamma"][0], "gamma_y": r["gamma"][1] if len(r["gamma"]) > 1 else np.nan,
                    "cap_h": int(r["capped"][0]), "cap_y": int(r["capped"][1]) if len(r["capped"]) > 1 else 0,
                    "floor_h": int(r["floor_hit"][0]),
                    "floor_y": int(r["floor_hit"][1]) if len(r["floor_hit"]) > 1 else 0,
                    "converged": int(r["converged"]), "iters": r["iters"], "accuracy": r["accuracy"],
                    "degenerate": int(r["degenerate"]), "n_lags": r["n_lags"], "n_rows": r["n_rows"],
                    "newton_fail": r["newton_fail"]})
    return out


def both(H, Y, base):
    return recs(cr.score(H, Y, "cr"), base, "cr") + recs(cr.score(H, Y, "ph"), base, "ph")


def eca_lookup(rule, x2d):
    """One ECA step on (B, W) states: horizon-1 target of ``rule``."""
    table = np.array([(rule >> i) & 1 for i in range(8)], dtype=np.uint8)
    l, c, r = np.roll(x2d, 1, axis=1), x2d, np.roll(x2d, -1, axis=1)
    return table[(l.astype(int) << 2) | (c.astype(int) << 1) | r.astype(int)]


def task(t):
    import chain_rule_data as cd

    rows = []
    kind = t["case"]
    if kind == "B1":
        k, key, size = FEAT[t["feat"]]
        d = cd.load(k, key, 0, size)
        for s in t["seeds"]:
            rng = np.random.default_rng(SEED_B + 1000 * s + int(100 * t["p"]))
            Y = (rng.random((d["Y"].shape[0], 32)) < t["p"]).astype(np.uint8)
            rows += both(d["Hproj"], Y, {"case": "B1", "feat": t["feat"], "p": t["p"], "seed": s})
    elif kind == "B2i":
        d = cd.load("eca", 110, t["draw"], 63)
        Y = d["Y"]
        Yd = np.hstack([Y[:, :4], Y[:, 3:4], Y[:, 4:]])
        rows += both(d["Hproj"], Y, {"case": "B2i", "variant": "orig", "draw": t["draw"]})
        rows += both(d["Hproj"], Yd, {"case": "B2i", "variant": "dup", "draw": t["draw"]})
    elif kind == "B2ii":
        k, key, size = FEAT[t["feat"]]
        d = cd.load(k, key, t["draw"], size)
        Y = np.repeat(d["x"][:, None], 32, axis=1)
        rows += both(d["Hproj"], Y, {"case": "B2ii", "feat": t["feat"], "draw": t["draw"]})
    elif kind == "B2iii":
        d = cd.load("eca", 110, t["draw"], 63)
        Y = d["Y"].copy()
        for tau in range(2, 32):
            Y[:, tau] = Y[:, tau - 2]
        rows += both(d["Hproj"], Y, {"case": "B2iii", "draw": t["draw"]})
    elif kind in ("B3", "B4"):
        k, key, size = ("eca", 110, 63) if t["feat"] == "1D" else ("ca2d", 0, 32)
        d = cd.load(k, key, t["draw"], size)
        base = {"case": kind, "feat": t["feat"], "draw": t["draw"]}
        rows += recs(cr.score(d["Hproj"], d["Y"], "cr"), {**base, "variant": "orig", "seed": -1}, "cr")
        for s in range(3):
            rng = np.random.default_rng(SEED_B + 77 + 1000 * s + t["draw"])
            if kind == "B3":
                flip = rng.permutation(32)[:16]
                Y = d["Y"].copy()
                Y[:, flip] = 1 - Y[:, flip]
                H = d["Hproj"]
            else:
                m = d["H"].shape[1]
                Q, Rq = np.linalg.qr(rng.standard_normal((m, m)))
                Q = Q * np.sign(np.diag(Rq))
                H = cr.retained_basis(5.0 * (d["H"] @ Q))
                Y = d["Y"]
            rows += recs(cr.score(H, Y, "cr"), {**base, "variant": "transformed", "seed": s}, "cr")
    elif kind == "B5":
        d = cd.load("eca", 30, 0, 63, with_windows=True)
        # full input states for the rule-30 draw 0 (B, W), then the same subsample
        _, _, _, _, x2d = cd.raw_rows("eca", 30, 0, 63)
        for rule in t["rules"]:
            y = eca_lookup(rule, x2d).reshape(-1)[d["idx"]][:, None]
            rows += both(d["Hproj"], y, {"case": "B5", "target": f"ECA {rule}", "rule": rule})
        for s in t["tables"]:
            tab = np.random.default_rng(SEED_B + 500 + s).integers(0, 2, 32).astype(np.uint8)
            y = tab[d["window"]][:, None]
            rows += both(d["Hproj"], y, {"case": "B5", "target": f"table {s}", "rule": -1,
                                         "table_ones": int(tab.sum())})
    elif kind == "B6":
        d = cd.load("eca", 110, 0, 63)
        for s in t["seeds"]:
            rng = np.random.default_rng(SEED_B + 900 + 1000 * s + int(1000 * t["eps"]))
            flip = rng.random(d["Y"].shape) < t["eps"]
            Y = np.where(flip, 1 - d["Y"], d["Y"]).astype(np.uint8)
            rows += both(d["Hproj"], Y, {"case": "B6", "eps": t["eps"], "seed": s})
    return rows


def build():
    ts = []
    for feat in ("1D", "2D"):
        for p in (0.5, 0.2):
            for s in range(20):
                ts.append({"case": "B1", "feat": feat, "p": p, "seeds": [s]})
    for dr in range(10):
        ts.append({"case": "B2i", "draw": dr})
        ts.append({"case": "B2iii", "draw": dr})
        for feat in ("1D", "2D"):
            ts.append({"case": "B2ii", "feat": feat, "draw": dr})
    for case in ("B3", "B4"):
        for feat in ("1D", "2D"):
            for dr in range(3):
                ts.append({"case": case, "feat": feat, "draw": dr})
    from b6_eca_burnin import RULES as ECA_RULES
    for i in range(0, 88, 11):
        ts.append({"case": "B5", "rules": ECA_RULES[i:i + 11], "tables": []})
    ts.append({"case": "B5", "rules": [], "tables": list(range(20))})
    for eps in EPS:
        for s in range(10):
            ts.append({"case": "B6", "eps": eps, "seeds": [s]})
    # longest first
    order = {"B1": 0, "B2ii": 1, "B3": 2, "B4": 2, "B6": 3, "B2i": 3, "B2iii": 3, "B5": 4}
    ts.sort(key=lambda t: (order[t["case"]], t.get("feat", "") != "2D"))
    return ts


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tasks = build()
    rows = []
    with ProcessPoolExecutor(max_workers=9) as pool:
        for i, r in enumerate(pool.map(task, tasks, chunksize=1)):
            rows += r
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:6.0f}s] {tasks[i]['case']}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "B_all_horizons.csv"), index=False)
    json.dump({"B": time.time() - t0}, open(os.path.join(OUT, "timing_B.json"), "w"))
    print(f"done B in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
