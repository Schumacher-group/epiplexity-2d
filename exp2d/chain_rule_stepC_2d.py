"""Step C, 2D: S_CR and S_PH^S on the twelve reference rules, boards 16-64, 10 draws,
on the main run's n_fixed subsamples. S_PH is the saved previous-round value."""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

for _v in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import chain_rule as cr  # noqa: E402
from chain_rule_testbed_A import cr_rec  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "chain_rule")
SIZES = [16, 24, 32, 48, 64]


def task(t):
    import chain_rule_data as cd
    from lifelike import RULES

    t0 = time.time()
    d = cd.load("ca2d", t["rule_idx"], t["run"], t["size"])
    res = cr.score(d["Hproj"], d["Y"], "cr")
    phs = cr.score(d["Hproj"], d["Y"], "phs")
    name = list(RULES)[t["rule_idx"]]
    rows = [{"kind": "ca2d", "rule": name, "run": t["run"], "size": t["size"], "tau": r["tau"],
             "subsample_seed": d["subsample_seed"], **cr_rec(r), "phs_kl_bits": p["kl"] / cr.LN2}
            for r, p in zip(res, phs)]
    return rows, time.time() - t0


def main():
    from lifelike import RULES

    tasks = [{"rule_idx": i, "size": s, "run": run}
             for s in sorted(SIZES, reverse=True) for i in range(len(RULES)) for run in range(10)]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=9) as pool:
        futs = [pool.submit(task, t) for t in tasks]
        for i, f in enumerate(as_completed(futs)):
            r, dt = f.result()
            rows += r
            print(f"[{i + 1}/{len(tasks)} {time.time() - t0:6.0f}s] {r[0]['rule']} L={r[0]['size']} "
                  f"run={r[0]['run']} S_CR={sum(x['kl_bits'] for x in r):.1f} ({dt:.0f}s)", flush=True)
    pd.DataFrame(rows).sort_values(["size", "rule", "run", "tau"]).to_csv(
        os.path.join(OUT, "stepC_2d_per_horizon.part.csv"), index=False)
    json.dump({"C_2d": time.time() - t0}, open(os.path.join(OUT, "timing_C2d.json"), "w"))
    print(f"done C2d in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
