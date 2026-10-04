"""Step R (not held-out): S_SL on the twelve 2D reference rules (boards 32 and 64,
draws 0-4) and on the 88 ECA rules (width 63, 10 draws, float64 forward pass),
next to saved S, S_PH and S_CR."""

from __future__ import annotations

import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import shared_lag as sl  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "shared_lag")


def task(t):
    import chain_rule_data as cd

    t0 = time.time()
    d = cd.load(t["kind"], t["key"], t["run"], t["size"], f64=(t["kind"] == "eca"))
    r = sl.fit(d["Hproj"], d["Y"], d["x"], aggregate=(t["kind"] == "eca"))
    row = {"kind": t["kind"], "rule": t["rule"], "size": t["size"], "run": t["run"],
           "subsample_seed": d["subsample_seed"], "S_SL": sl.bits(r["S"]), "K_b": sl.bits(r["K_b"]),
           "K_h_sum": sl.bits(r["K_h_sum"]), "alpha_b": r["alpha_b"], "cap_b": int(r["cap_b"]),
           "floor_b": int(r["floor_b"]), "converged": int(r["converged"]), "iters": r["iters"],
           "newton_fail": r["newton_fail"], "n_horizons": len(r["per"]), "n_degenerate": len(r["degenerate"]),
           "frac_separated": (sum(p["separated"] for p in r["per"]) / len(r["per"])) if r["per"] else float("nan"),
           "n_cap_h": sum(p["cap_h"] for p in r["per"]), "n_floor_h": sum(p["floor_h"] for p in r["per"]),
           "time_s": time.time() - t0}
    for l in range(8):
        row[f"beta{l + 1}"] = r["beta"][l]
        row[f"beta{l + 1}_sd"] = r["beta_sd"][l]
    per = [{"kind": t["kind"], "rule": t["rule"], "size": t["size"], "run": t["run"], "tau": p["tau"],
            "K_h_bits": sl.bits(p["K_h"]), "alpha_h": p["alpha_h"], "gamma_h": p["gamma_h"],
            "cap_h": int(p["cap_h"]), "floor_h": int(p["floor_h"]), "accuracy": p["accuracy"],
            "separated": int(p["separated"]), "n_rows": p["n_rows"]} for p in r["per"]]
    return row, per


def safe_task(t):
    import traceback

    try:
        return task(t)
    except Exception:
        return ({"kind": t["kind"], "rule": t["rule"], "size": t["size"], "run": t["run"],
                 "error": traceback.format_exc()}, [])


def main():
    from b6_eca_burnin import RULES as ECA_RULES
    from lifelike import RULES

    names = list(RULES)
    tasks = [{"kind": "ca2d", "key": i, "rule": n, "size": s, "run": run}
             for s in (64, 32) for i, n in enumerate(names) for run in range(5)]
    tasks += [{"kind": "eca", "key": r, "rule": str(r), "size": 63, "run": run} for r in ECA_RULES for run in range(10)]
    t0 = time.time()
    rows, pers = [], []
    with ProcessPoolExecutor(max_workers=9) as pool:
        inc = os.path.join(OUT, "stepR_rows.incremental.csv")
        if os.path.exists(inc):
            os.remove(inc)
        futs = [pool.submit(safe_task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs)):
            row, per = f.result()
            rows.append(row)
            pers += per
            pd.DataFrame([row]).to_csv(inc, mode="a", header=not os.path.exists(inc), index=False)
            if "error" in row:
                print(f"ERROR {row['rule']} {row['size']} {row['run']}: {row['error'][-300:]}", flush=True)
                continue
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:6.0f}s] {row['kind']} {row['rule']} L={row['size']} "
                  f"run={row['run']}: S_SL={row['S_SL']:.0f} K_b={row['K_b']:.1f}", flush=True)
    df = pd.DataFrame(rows)
    df[df.kind == "ca2d"].to_csv(os.path.join(OUT, "stepR_2d.part.csv"), index=False)
    df[df.kind == "eca"].to_csv(os.path.join(OUT, "stepR_eca.part.csv"), index=False)
    pd.DataFrame(pers).to_csv(os.path.join(OUT, "stepR_per_horizon.part.csv"), index=False)
    json.dump({"R": time.time() - t0}, open(os.path.join(OUT, "timing_R.json"), "w"))
    print(f"done R in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
