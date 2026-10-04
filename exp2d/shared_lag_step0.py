"""Step 0 (diagnostic): does S_CR learn the empty-survival constraint once per horizon?

Refits S_CR (last round's code, unchanged) for Seeds, Serviettes and Life at 32x32,
draws 0-2, at tau in {2, 4, 8, 16, 32}. Reports the posterior mean and sd of the lag
coefficients on y_(tau-1) and y_(tau-2), and the lag block's share of KL_tau
(KL_tau minus the KL of the same horizon without lags, S_PH^S). Checks the refit KL
against the saved stepC values.
"""

from __future__ import annotations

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

OUT = os.path.join(_HERE, "..", "results", "shared_lag")
CR = os.path.join(_HERE, "..", "results", "chain_rule")
RULES = {"Seeds (B2/S)": 3, "Serviettes (B234/S)": 9, "Life (B3/S23)": 0}
TAUS = [2, 4, 8, 16, 32]
LN2 = math.log(2)


def task(t):
    import chain_rule_data as cd

    d = cd.load("ca2d", t["idx"], t["run"], 32)
    H, Y = d["Hproj"], d["Y"]
    m = H.shape[1]
    rows = []
    for tau in TAUS:
        raw = Y[:, : tau - 1].astype(float)
        kept = np.where(raw.std(axis=0) > 0)[0]          # lag columns kept (0-based lag index = y_(j+1))
        L = cr.lag_block(Y, tau)
        Xu, c, s = cr.aggregate(np.hstack([H, L]), Y[:, tau - 1])
        groups = [np.arange(m), m + np.arange(L.shape[1])]
        r = cr.fit_horizon(Xu, c, s, groups)
        th = r["theta"]
        X1 = np.hstack([np.ones((len(c), 1)), Xu])
        active = [0] + [1 + j for j in range(m + L.shape[1])
                        if not r["capped"][0 if j < m else 1]]
        S, _ = cr._curvature(X1[:, active], th[active], c, True)
        A = np.array([r["alpha"][0 if j - 1 < m else 1] for j in active[1:]])
        Sigma = np.linalg.inv(S + np.diag(A))
        pos = {j: k for k, j in enumerate(active[1:])}    # design column (1-based) -> Sigma index

        def coef(lag):                                   # lag = 1 -> y_(tau-1)
            j = tau - 1 - lag                            # 0-based target index of y_(tau-lag)
            if j < 0 or j not in kept:
                return np.nan, np.nan
            col = 1 + m + int(np.where(kept == j)[0][0])
            if col not in pos:
                return 0.0, 0.0                          # y group capped: coefficient fixed at 0
            return th[col], math.sqrt(Sigma[pos[col], pos[col]])

        m1, s1 = coef(1)
        m2, s2 = coef(2)
        noLag = cr.score(H, Y[:, tau - 1: tau], "phs")[0]["kl"]
        rows.append({"rule": t["name"], "run": t["run"], "tau": tau, "beta_tm1_mean": m1, "beta_tm1_sd": s1,
                     "beta_tm2_mean": m2, "beta_tm2_sd": s2, "KL_bits": r["kl"] / LN2,
                     "KL_nolag_bits": noLag / LN2, "lag_share_bits": (r["kl"] - noLag) / LN2,
                     "alpha_h": r["alpha"][0], "alpha_y": r["alpha"][1], "cap_h": int(r["capped"][0]),
                     "cap_y": int(r["capped"][1]), "accuracy": r["accuracy"]})
    return rows


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    tasks = [{"name": n, "idx": i, "run": run} for n, i in RULES.items() for run in range(3)]
    rows = []
    with ProcessPoolExecutor(max_workers=9) as pool:
        for r in pool.map(task, tasks):
            rows += r
    df = pd.DataFrame(rows)
    saved = pd.read_csv(os.path.join(CR, "stepC_per_horizon.csv"), low_memory=False)
    saved = saved[(saved.kind == "ca2d") & (saved["size"] == 32)][["rule", "run", "tau", "kl_bits", "phs_kl_bits"]]
    df = df.merge(saved.rename(columns={"kl_bits": "KL_saved", "phs_kl_bits": "KL_nolag_saved"}),
                  on=["rule", "run", "tau"], how="left")
    df.to_csv(os.path.join(OUT, "step0_mechanism.csv"), index=False)
    chk = max((df.KL_bits - df.KL_saved).abs().max() / df.KL_saved.abs().max(),
              (df.KL_nolag_bits - df.KL_nolag_saved).abs().max() / df.KL_nolag_saved.abs().max())
    L = ["# Step 0: does S_CR pay for the empty-survival constraint once per horizon?\n",
         "S_CR refitted with last round's code (unchanged), 32x32, draws 0-2. Coefficients are on the centred "
         "lag columns (logit scale); sd is the Laplace posterior sd. 'Lag share' = KL_tau - KL of the same horizon "
         "without lags (S_PH^S). A coefficient of 0 with sd 0 means the lag group was capped. tau = 2 has no "
         f"y_(tau-2) column in S_CR (its lags are y_1..y_(tau-1)). Refit vs saved stepC KL: max relative difference {chk:.1e}.\n",
         "| rule | tau | beta on y_(tau-1): mean ± sd (draws 0, 1, 2) | beta on y_(tau-2) | KL_tau (bits) | KL without lags | lag share (bits) |",
         "|---|---|---|---|---|---|---|"]
    for name in RULES:
        for tau in TAUS:
            d = df[(df.rule == name) & (df.tau == tau)].sort_values("run")
            f = lambda m, s: "n/a" if np.isnan(m) else f"{m:+.2f} ± {s:.2f}"
            L.append(f"| {name.split()[0]} | {tau} | " + "; ".join(f(a, b) for a, b in zip(d.beta_tm1_mean, d.beta_tm1_sd)) +
                     " | " + "; ".join(f(a, b) for a, b in zip(d.beta_tm2_mean, d.beta_tm2_sd)) +
                     f" | {d.KL_bits.mean():.1f} | {d.KL_nolag_bits.mean():.1f} | {d.lag_share_bits.mean():+.1f} |")
    tot = df.groupby("rule")[["KL_bits", "lag_share_bits"]].sum() / 3
    L.append("\nSum over the five horizons (mean over draws): " + "; ".join(
        f"{r.split()[0]} KL {v.KL_bits:.0f} bits, lag share {v.lag_share_bits:+.0f}" for r, v in tot.iterrows()) + ".\n")
    L.append("{READING}\n")
    L.append(RULE_CONVENTION)
    L.append(f"Wall clock: {time.time() - t0:.0f} s.\n")
    open(os.path.join(OUT, "step0_mechanism.md"), "w").write("\n".join(L))
    print("\n".join(L))


RULE_CONVENTION = """## Rule convention of the 611-rule scan (exp2d/b2_rule_scan.py), used below

- Random outer-totalistic rules with **B0 excluded** (B0 inverts the background each step) and a **nonempty
  birth set**: each of B1-B8 is included with probability 0.35 and each of S0-S8 with probability 0.4, using
  `numpy.random.default_rng(0)`, with duplicates rejected. The survival set may be empty. S0 is allowed.
  No other exclusions.
- 600 random rules, with the twelve reference rules appended unless already drawn (611 rows: one reference
  rule was among the 600).
- Activity = mean fraction of cells changing per step, and density = mean live fraction, both over the
  32 steps after burn-in 128 on 64 boards of 32x32 from `default_rng(17)` (SEED + 17) at initial density 0.5.
- Data seed SEED + idx + 100000 x run (idx = the rule's position in the scan list), reservoir seed
  SEED + 1000 x run.
"""

if __name__ == "__main__":
    main()
