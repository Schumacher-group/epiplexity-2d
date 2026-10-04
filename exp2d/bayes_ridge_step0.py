"""Step 0 correctness tests for the evidence-optimised Bayesian readout.

0a  synthetic identity: exact Gaussian KL from Sigma vs 1/2 sum log(1+g/lam_hat);
    log evidence (eigen formula) vs E_q[log lik] - KL; plug-in regret vs KL + gamma/2.
0b  ridge equivalence on one ECA rule/draw: posterior mean at lambda = 0.03 vs the
    repository's ``ridge_least_squares`` (float64); published S in float64 vs the
    repository's float32 ``reservoir.epiplexity`` value.
0c  real-data evidence identity on rule 110 (width 63, draw 0), all 32 horizons.

Writes results/bayes_ridge/step0_tests.md. Exits non-zero on any failure.
"""

from __future__ import annotations

import math
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_SRC = os.path.join(_HERE, "..", "learnable-novelty", "src")
for _p in (_HERE, _REPO_SRC, os.path.join(_REPO_SRC, "appendix")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import torch  # noqa: E402

import bayes_ridge as br  # noqa: E402

OUT = os.path.join(_HERE, "..", "results", "bayes_ridge")
TOL = 1e-8
F32_TOL = 1e-4  # relative tolerance for the float32 repository path (pre-set)
LOG2PI = math.log(2 * math.pi)


def direct_quantities(H, y, alpha, beta):
    """Everything from Sigma = (beta G + alpha I)^-1 built by Cholesky, no eigen."""
    n, m = H.shape
    G = H.T @ H
    A = beta * G + alpha * np.eye(m)
    L = np.linalg.cholesky(A)
    Linv = np.linalg.solve(L, np.eye(m))
    Sigma = Linv.T @ Linv
    mu = beta * (Sigma @ (H.T @ y))
    logdetA = 2.0 * np.sum(np.log(np.diag(L)))
    trS = np.trace(Sigma)
    kl = 0.5 * (alpha * trS + alpha * mu @ mu - m - m * math.log(alpha) + logdetA)
    rss = float(np.sum((y - H @ mu) ** 2))
    trGS = float(np.sum(G * Sigma))
    eq_ll = 0.5 * n * math.log(beta) - 0.5 * n * LOG2PI - 0.5 * beta * (rss + trGS)
    plug_ll = 0.5 * n * math.log(beta) - 0.5 * n * LOG2PI - 0.5 * beta * rss
    gamma_direct = beta * trGS
    return {"kl": kl, "eq_ll": eq_ll, "plug_ll": plug_ll, "gamma": gamma_direct,
            "mu": mu, "rss": rss}


def eigen_log_evidence(g, n, alpha, beta, rss, mu2):
    m = g.size
    E = 0.5 * beta * rss + 0.5 * alpha * mu2
    return (0.5 * m * math.log(alpha) + 0.5 * n * math.log(beta) - E
            - 0.5 * np.sum(np.log(beta * g + alpha)) - 0.5 * n * LOG2PI)


def rel(a, b):
    return abs(a - b) / max(abs(a), abs(b), 1e-300)


def check_horizon(H, y, des, fit, d):
    """Three identities for horizon d at the fitted (alpha, beta)."""
    alpha, beta = float(fit["alpha"][d]), float(fit["beta"][d])
    lam = alpha / beta
    dq = direct_quantities(H, y, alpha, beta)
    kl_eig = 0.5 * float(np.sum(np.log1p(des.g / lam)))
    logev = eigen_log_evidence(np.clip(des.g_raw, 0, None), H.shape[0], alpha, beta,
                               dq["rss"], float(dq["mu"] @ dq["mu"]))
    r1 = rel(dq["kl"], kl_eig)
    r2 = rel(logev, dq["eq_ll"] - dq["kl"])
    r3 = rel(dq["plug_ll"] - logev, dq["kl"] + 0.5 * dq["gamma"])
    return r1, r2, r3, dq, kl_eig, logev


def test_0a(lines):
    rng = np.random.default_rng(20260929)
    n, m = 4000, 64
    Lc = rng.standard_normal((m, m)) / math.sqrt(m) + 0.8 * np.eye(m)
    Lc[:, :8] += 1.5 * rng.standard_normal((m, 1))  # strongly correlated block
    Z = rng.standard_normal((n, m)) @ Lc.T
    w_true = rng.standard_normal((m, 3)) * np.array([0.5, 2.0, 0.05])
    Hraw = Z
    Yraw = Z @ w_true + rng.standard_normal((n, 3)) * np.array([1.0, 0.3, 2.0])
    H, Y = br.normalize_design(Hraw, Yraw, feature_dim=m)
    Hraw_n = (Hraw - Hraw.mean(0)) / (Hraw.std(0) * math.sqrt(m) + 1e-8)
    assert np.allclose(H, Hraw_n)
    des = br.make_design(H, Y)
    fit = br.gauss_evidence(des, floor_rel=1e-6)
    ok = True
    lines.append("## 0a. Synthetic identity\n")
    lines.append(f"n = {n}, m = {m}, correlated columns (log10 cond(G) = "
                 f"{math.log10(des.g_raw[-1] / des.g_raw[0]):.2f}), 3 targets with "
                 f"different SNR; seed 20260929. Tolerance: relative {TOL:g}.\n")
    lines.append("| target | converged (iters) | lambda_hat | KL direct vs 1/2 sum log(1+g/lam) | log ev vs E_q[ll] - KL | regret vs KL + gamma/2 | also: gamma direct vs sum g/(g+lam) |")
    lines.append("|---|---|---|---|---|---|---|")
    for d in range(3):
        r1, r2, r3, dq, _, _ = check_horizon(H, Y[:, d], des, fit, d)
        rg = rel(dq["gamma"], float(fit["gamma"][d]))
        passed = max(r1, r2, r3) < TOL and bool(fit["converged"][d])
        ok &= passed
        lines.append(f"| {d} | {bool(fit['converged'][d])} ({fit['iters'][d]}) | "
                     f"{fit['lam'][d]:.6g} | {r1:.2e} | {r2:.2e} | {r3:.2e} | {rg:.2e} |")
    lines.append(f"\n**0a: {'PASS' if ok else 'FAIL'}**\n")
    return ok


def test_0b(lines):
    import eca as eca_experiment
    from rc_epiplexity.core import ridge_least_squares
    from surrogate_vs_mdl import normalized_design
    from systems.eca import eca_stacked_pair

    rule, run = 110, 0
    res_seed = eca_experiment.SEED + 1000 * run
    data_seed = eca_experiment.SEED + rule + 100_000 * run
    reservoir = eca_experiment.make_eca_reservoir(res_seed)
    x, y = eca_stacked_pair(rule=rule, num_samples=512, width=64, burnin=1000,
                            tau_max=32, seed=data_seed, device="cpu")
    s_repo = float(reservoir.epiplexity(x, y).epiplexity)
    feats, targ = normalized_design(reservoir, x, y)
    # our normalization of the same raw rows must be bit-identical
    with torch.no_grad():
        h = reservoir.phi(x)
    raw_f = h.movedim(1, 2).reshape(-1, reservoir.channels)
    raw_t = y.movedim(1, 2).reshape(-1, y.shape[1])
    H, Y = br.normalize_design(raw_f, raw_t, feature_dim=reservoir.feature_dim)
    bitwise = bool(np.array_equal(H, feats.numpy()) and np.array_equal(Y, targ.numpy()))
    w_repo = torch.stack([ridge_least_squares(feats, targ[:, d], 0.03)
                          for d in range(targ.shape[1])], dim=1).numpy()
    des = br.make_design(H, Y)
    w_post = br.ridge_readout(des, 0.03)
    dw = float(np.max(np.abs(w_post - w_repo)) / np.max(np.abs(w_repo)))
    s64 = br.spectral_bits(w_post)
    s64_repo_w = br.spectral_bits(w_repo)
    ds = rel(s64, s_repo)
    ok = bitwise and dw < TOL and ds < F32_TOL
    lines.append("## 0b. Ridge equivalence (rule 110, width 64, burn-in 1000, draw 0)\n")
    lines.append(f"Seeds: reservoir {res_seed}, data {data_seed}. n = {H.shape[0]}, m = {H.shape[1]}, D = {Y.shape[1]}.\n")
    lines.append(f"- `bayes_ridge.normalize_design` on the same raw rows is bit-identical to the repository's `normalized_design`: **{bitwise}**")
    lines.append(f"- Gaussian posterior mean at lambda = 0.03 (eigen form) vs `ridge_least_squares` (float64 QR), max |dW| / max |W|: **{dw:.2e}** (tolerance {TOL:g})")
    lines.append(f"- Published S, float64 from the posterior mean: {s64:.9f} bits; from the float64 repository readout: {s64_repo_w:.9f} bits")
    lines.append(f"- Repository `reservoir.epiplexity` (float32 path): {s_repo:.9f} bits; relative difference **{ds:.2e}** (pre-set tolerance {F32_TOL:g}, float32 vs float64)")
    lines.append(f"\n**0b: {'PASS' if ok else 'FAIL'}**\n")
    return ok


COND_MP = 1e10  # above this cond(beta G + alpha I), float64 cannot resolve 1e-8


def mp_identity(G, c, yy, n, alpha, beta, eig_cache, dps=40):
    """Both sides of log evidence = E_q[log lik] - KL at 40 digits.

    Uses the float64 sufficient statistics (G = H^T H, c = H^T y, yy = y^T y) as
    exact inputs. Eigen side: mpmath eigsy of G. Direct side: mpmath Cholesky of
    A = beta G + alpha I, Sigma = A^-1, KL(N(mu,Sigma) || N(0, I/alpha)).
    """
    import mpmath as mp

    mp.mp.dps = dps
    m = G.shape[0]
    a, b, nn = mp.mpf(alpha), mp.mpf(beta), mp.mpf(n)
    if "E" not in eig_cache:
        Gm = mp.matrix(G.tolist())
        E, Q = mp.eigsy(Gm)
        eig_cache.update(E=E, Q=Q, Gm=Gm)
    E, Q, Gm = eig_cache["E"], eig_cache["Q"], eig_cache["Gm"]
    cm = mp.matrix(c.tolist())
    # eigen side
    qc = Q.T * cm
    mu_e = Q * mp.matrix([b * qc[k] / (b * E[k] + a) for k in range(m)])
    mu2 = sum(x * x for x in mu_e)
    rss = mp.mpf(yy) - 2 * (mu_e.T * cm)[0] + (mu_e.T * (Gm * mu_e))[0]
    logdetA_e = mp.fsum(mp.log(b * E[k] + a) for k in range(m))
    logev = (m / 2 * mp.log(a) + nn / 2 * mp.log(b) - (b / 2 * rss + a / 2 * mu2)
             - logdetA_e / 2 - nn / 2 * mp.log(2 * mp.pi))
    # direct side
    A = b * Gm + a * mp.eye(m)
    L = mp.cholesky(A)
    Linv = mp.inverse(L)
    Sigma = Linv.T * Linv
    mu_d = b * (Sigma * cm)
    logdetA_d = 2 * mp.fsum(mp.log(L[i, i]) for i in range(m))
    trS = mp.fsum(Sigma[i, i] for i in range(m))
    trGS = mp.fsum(Gm[i, j] * Sigma[j, i] for i in range(m) for j in range(m))
    mu2_d = sum(x * x for x in mu_d)
    rss_d = mp.mpf(yy) - 2 * (mu_d.T * cm)[0] + (mu_d.T * (Gm * mu_d))[0]
    kl = (a * trS + a * mu2_d - m - m * mp.log(a) + logdetA_d) / 2
    eq_ll = nn / 2 * mp.log(b) - nn / 2 * mp.log(2 * mp.pi) - b / 2 * (rss_d + trGS)
    plug_ll = nn / 2 * mp.log(b) - nn / 2 * mp.log(2 * mp.pi) - b / 2 * rss_d
    r_ev = abs(logev - (eq_ll - kl)) / abs(logev)
    r_reg = abs((plug_ll - logev) - (kl + b * trGS / 2)) / abs(kl + b * trGS / 2)
    return float(r_ev), float(r_reg), float(kl)


def test_0c(lines):
    import eca as eca_experiment
    from surrogate_vs_mdl import normalized_design
    from systems.eca import eca_stacked_pair

    rule, run, width = 110, 0, 63
    res_seed = eca_experiment.SEED + 1000 * run
    data_seed = eca_experiment.SEED + rule + 100_000 * run
    reservoir = eca_experiment.make_eca_reservoir(res_seed)
    x, y = eca_stacked_pair(rule=rule, num_samples=512, width=width, burnin=1000,
                            tau_max=32, seed=data_seed, device="cpu")
    feats, targ = normalized_design(reservoir, x, y)
    H, Y = feats.numpy(), targ.numpy()
    des = br.make_design(H, Y)
    fit = br.gauss_evidence(des, floor_rel=1e-6)
    G = H.T @ H
    gmax = des.g_raw[-1]
    rows, ok, cache = [], True, {}
    for d in range(Y.shape[1]):
        if fit["degenerate"][d]:
            continue
        r1, r2, r3, dq, kl_clip, _ = check_horizon(H, Y[:, d], des, fit, d)
        a, b = float(fit["alpha"][d]), float(fit["beta"][d])
        cond = (b * gmax + a) / a
        if cond <= COND_MP:
            passed = r2 < TOL
            rows.append((d + 1, cond, bool(fit["floor_hit"][d]), r2, None, r1, r3, None, passed))
        else:
            c = H.T @ Y[:, d]
            yy = float(Y[:, d] @ Y[:, d])
            mr_ev, mr_reg, mkl = mp_identity(G, c, yy, H.shape[0], a, b, cache)
            passed = mr_ev < TOL
            kl_gap = abs(mkl - kl_clip) / mkl
            rows.append((d + 1, cond, bool(fit["floor_hit"][d]), r2, mr_ev, r1, r3, (mr_reg, kl_gap), passed))
        ok &= passed
    lines.append(f"## 0c. Real-data evidence check (rule 110, width {width}, draw 0)\n")
    lines.append(f"Seeds: reservoir {res_seed}, data {data_seed}. n = {H.shape[0]}, m = {H.shape[1]}; "
                 f"numerical rank of G = {des.num_rank} (eigenvalues below 1e-12 max(g) are set to 0; see note). "
                 f"All 32 horizons converged: {bool(fit['converged'].all())}; floor hits: {int(fit['floor_hit'].sum())}.\n")
    lines.append(f"Criterion: log evidence (eigen formula) equals E_q[log lik] - KL to {TOL:g} relative. "
                 f"Evaluated in float64 where cond(beta G + alpha I) <= {COND_MP:g}; above that, float64 "
                 f"carries O(m beta eps ||G|| / alpha) error on either side of the identity, so both sides are "
                 f"evaluated at 40 significant digits (mpmath) from the same float64 sufficient statistics "
                 f"(G, H^T y, y^T y).\n")
    lines.append("| tau | cond(A) | floor hit | float64: log ev vs E_q - KL | 40-digit: log ev vs E_q - KL | float64: KL(Sigma) vs 1/2 sum log(1+g/lam) | float64: regret vs KL + gamma/2 | pass |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for tau, cond, fh, r2, mr, r1, r3, extra, passed in rows:
        lines.append(f"| {tau} | {cond:.1e} | {fh} | {r2:.1e} | {'' if mr is None else f'{mr:.1e}'} | {r1:.1e} | {r3:.1e} | {passed} |")
    mp_rows = [r for r in rows if r[4] is not None]
    if mp_rows:
        lines.append("")
        for tau, cond, fh, r2, mr, r1, r3, (mr_reg, kl_gap), _ in mp_rows:
            lines.append(f"- tau = {tau} at 40 digits: regret vs KL + gamma/2 {mr_reg:.1e}; exact KL (all 256 eigen-directions) "
                         f"vs the scored KL (float32-noise directions clipped) differ by {kl_gap:.1e} relative.")
    lines.append("\nNote on clipping. The reservoir runs in float32; in 1D the observer sees a 5-cell window, so the "
                 "exact feature matrix has at most 32 distinct rows, but float32 jitter makes the rows differ "
                 "(16,041 distinct here) and leaves 226 eigenvalues of G between 1e-13 and 2e-9 (relative 1e-17 to "
                 "2e-13). A float64 reservoir forward pass puts all of them at <= 4e-14 relative, and the smallest "
                 "genuine eigenvalue at >= 6.5e-6 relative (rules 30, 54, 90, 110, 204), so the 1e-12 relative "
                 "threshold separates noise from signal. They matter only on floor-hit horizons, where lambda_hat "
                 "is comparable to them.")
    lines.append(f"\n**0c: {'PASS' if ok else 'FAIL'}**\n")
    return ok


def main():
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    lines = ["# Step 0: correctness tests\n"]
    results = {"0a": test_0a(lines), "0b": test_0b(lines), "0c": test_0c(lines)}
    lines.append(f"Wall clock: {time.time() - t0:.1f} s.\n")
    lines.insert(1, "Overall: " + ", ".join(f"{k} {'PASS' if v else 'FAIL'}" for k, v in results.items()) + "\n")
    with open(os.path.join(OUT, "step0_tests.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))
    sys.exit(0 if all(results.values()) else 1)


if __name__ == "__main__":
    main()
