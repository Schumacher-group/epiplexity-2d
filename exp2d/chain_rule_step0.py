"""Step 0 (gate) for the chain-rule round.

0a  KL identity at the MacKay fixed point on a synthetic logistic problem
    (n = 3000, m = 20 Gaussian features plus one centred binary lag): exact
    KL(N(mu, Sigma) || N(0, A^-1)) from Sigma vs 1/2 log det(I + A^-1/2 S A^-1/2).
0b  Reduction: the engine with the lag block removed and the previous round's
    curvature (schur=False, floor 1e-6, infinity at 1e14) reproduces the saved
    per-horizon Bernoulli S_PH on five (rule, draw, board) cells to 1e-6.
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
import chain_rule as cr  # noqa: E402
import chain_rule_data as cd  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "chain_rule")
BR = os.path.join(_HERE, "..", "results", "bayes_ridge")
CELLS = [("Life (B3/S23)", 0, 32, 0), ("Serviettes (B234/S)", 9, 64, 0),
         ("Stains (B3678/S235678)", 7, 16, 3), ("Coral (B3/S45678)", 10, 24, 5),
         ("Diamoeba (B35678/S5678)", 11, 48, 7)]


def test_0a(lines):
    rng = np.random.default_rng(20260930)
    n, m = 3000, 20
    Hf = rng.standard_normal((n, m))
    lag = (rng.random(n) < 0.4).astype(float)
    w = rng.standard_normal(m) * 0.4
    y = (rng.random(n) < 1 / (1 + np.exp(-(0.3 + Hf @ w + 1.5 * (lag - 0.4))))).astype(float)
    X = np.hstack([Hf, (lag - lag.mean())[:, None]])
    Xu, c, s = cr.aggregate(X, y)
    groups = [np.arange(m), np.array([m])]
    r = cr.fit_horizon(Xu, c, s, groups, schur=True)
    X1 = np.hstack([np.ones((len(c), 1)), Xu])
    S, _ = cr._curvature(X1, r["theta"], c, True)
    A = np.concatenate([np.full(m, r["alpha"][0]), [r["alpha"][1]]])
    Sigma = np.linalg.inv(S + np.diag(A))
    mu = r["theta"][1:]
    k = m + 1
    sign, ld = np.linalg.slogdet(Sigma)
    kl_exact = 0.5 * (np.trace(np.diag(A) @ Sigma) + mu @ (A * mu) - k + ld * -1 - np.sum(np.log(A)))
    kl_formula = r["kl"]
    rel = abs(kl_exact - kl_formula) / abs(kl_exact)
    ok = rel < 1e-8 and r["converged"]
    lines.append("## 0a. KL identity\n")
    lines.append(f"n = {n}, m = {m} Gaussian features plus one centred binary lag; seed 20260930. "
                 f"Converged: {r['converged']} ({r['iters']} updates); alpha_h = {r['alpha'][0]:.6g}, "
                 f"alpha_y = {r['alpha'][1]:.6g}; gamma_h = {r['gamma'][0]:.4f}, gamma_y = {r['gamma'][1]:.4f}.\n")
    lines.append(f"- exact KL(N(mu, Sigma) || N(0, A^-1)) from Sigma: {kl_exact:.12f} nats")
    lines.append(f"- 1/2 log det(I + A^-1/2 S A^-1/2): {kl_formula:.12f} nats")
    lines.append(f"- relative difference **{rel:.2e}** (pass < 1e-8)")
    lines.append(f"\n**0a: {'PASS' if ok else 'FAIL'}**\n")
    return ok


def test_0b(lines):
    saved = pd.read_csv(os.path.join(BR, "bernoulli.csv"))
    ph = pd.read_csv(os.path.join(BR, "per_horizon.csv"), low_memory=False)
    lines.append("## 0b. Reduction to the saved per-horizon Bernoulli arm\n")
    lines.append("Engine with the lag block removed, run with the previous round's curvature and "
                 "bounds (no Schur complement, floor 1e-6, alpha > 1e14 as infinite), on the identical "
                 "subsample and retained eigenbasis. Also shown: the same with the frozen specification's "
                 "Schur complement and bounds (S_PH^S).\n")
    lines.append("| rule | board | draw | saved S_PH | reproduced | relative difference | saved fits converged | S_PH^S |")
    lines.append("|---|---|---|---|---|---|---|---|")
    ok = True
    for name, idx, size, run in CELLS:
        d = cd.load("ca2d", idx, run, size)
        res = cr.score(d["Hproj"], d["Y"], arm="ph")
        res_s = cr.score(d["Hproj"], d["Y"], arm="phs")
        rep = cr.total_bits(res)
        sv = float(saved[(saved.kind == "ca2d") & (saved.rule_name == name) & (saved["size"] == size)
                         & (saved.run == run)].S_B_bern.iloc[0])
        conv = ph[(ph.kind == "ca2d") & (ph.rule_name == name) & (ph["size"] == size) & (ph.run == run)
                  & (ph.arm == "bern")].converged.all()
        rel = abs(rep - sv) / sv
        ok &= rel < 1e-6
        lines.append(f"| {name} | {size} | {run} | {sv:.6f} | {rep:.6f} | {rel:.2e} | {bool(conv)} | {cr.total_bits(res_s):.3f} |")
    lines.append(f"\n**0b: {'PASS' if ok else 'FAIL'}** (pass < 1e-6 relative on every cell)\n")
    return ok


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    lines = ["# Step 0: implementation checks\n"]
    a = test_0a(lines)
    b = test_0b(lines)
    lines.insert(1, f"Overall: 0a {'PASS' if a else 'FAIL'}, 0b {'PASS' if b else 'FAIL'}\n")
    lines.append(f"Wall clock: {time.time() - t0:.0f} s.\n")
    open(os.path.join(OUT, "step0.md"), "w").write("\n".join(lines))
    print("\n".join(lines))
    sys.exit(0 if a and b else 1)


if __name__ == "__main__":
    main()
