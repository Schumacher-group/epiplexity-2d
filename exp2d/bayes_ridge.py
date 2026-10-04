"""Evidence-optimised Bayesian readouts on the reservoir features (float64, CPU).

Everything here works on the sufficient statistics of one normalized design
(H, Y) produced by the repository's normalization (``normalized_design`` in
``src/appendix/surrogate_vs_mdl.py``):

  * ``Design``            eigendecomposition of G = H^T H (done once), the
                          projected cross-products b = U^T H^T Y, target sums of
                          squares, and the part of the target orthogonal to the
                          column space of H (computed directly, so RSS(lambda)
                          has no cancellation).
  * ``published_score``   the published spectral code of the ridge readout at a
                          fixed lambda: 1/2 sum log2(1 + eta s_i^2).
  * ``gauss_evidence``    per-horizon MacKay fixed point (alpha = 1/sigma_w^2,
                          beta = 1/sigma^2), vectorized over horizons.
  * ``gauss_shared``      one (alpha, beta) across all horizons.
  * ``bernoulli_laplace`` logistic readout with unpenalised intercept, Laplace
                          approximation at the mode, MacKay alpha update.

KL values are returned in nats; callers convert to bits.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

LN2 = math.log(2.0)
EIG_CLIP_REL = 1e-12  # eigenvalues of G below this * max(g) are numerical zeros
MAX_ITER = 500
REL_TOL = 1e-10
ALPHA_INF = 1e14      # alpha beyond this: prior has swallowed the readout, KL -> 0


def normalize_design(features: np.ndarray, target: np.ndarray, feature_dim: int,
                     sigma_y: float = 1.0, eps: float = 1e-8):
    """The arithmetic of ``normalized_design`` applied to precomputed rows.

    ``features`` (n, m) and ``target`` (n, D) are cast to float64; targets are
    centred and divided by the fixed sigma_y, features standardized (population
    std) and divided by sqrt(feature_dim). Implemented in torch with the same
    operations so that on identical rows it is bit-identical to the repository
    function (checked in Step 0).
    """
    import torch

    f = torch.as_tensor(features).double()
    t = torch.as_tensor(target).double()
    t = (t - t.mean(dim=0, keepdim=True)) / sigma_y
    f = (f - f.mean(dim=0, keepdim=True)) / (
        f.std(dim=0, correction=0, keepdim=True) * (feature_dim**0.5) + eps
    )
    return f.numpy(), t.numpy()


@dataclass
class Design:
    n: int
    m: int
    D: int
    g_raw: np.ndarray      # (m,) eigenvalues of G, ascending, unclipped
    g: np.ndarray          # (m,) eigenvalues with numerical zeros set to 0
    U: np.ndarray          # (m, m) eigenvectors
    b: np.ndarray          # (m, D) U^T H^T Y, numerical-zero directions set to 0
    b_raw: np.ndarray      # (m, D) U^T H^T Y, unclipped
    yy: np.ndarray         # (D,) ||y_d||^2 (targets centred)
    rss_perp: np.ndarray   # (D,) ||(I - P_H) y_d||^2
    num_rank: int


def make_design(H: np.ndarray, Y: np.ndarray, need_rss: bool = True) -> Design:
    n, m = H.shape
    G = H.T @ H
    G = 0.5 * (G + G.T)
    g_raw, U = np.linalg.eigh(G)
    gmax = max(g_raw[-1], 0.0)
    keep = g_raw > EIG_CLIP_REL * gmax if gmax > 0 else np.zeros(m, bool)
    g = np.where(keep, g_raw, 0.0)
    C = H.T @ Y
    b_raw = U.T @ C
    b = np.where(keep[:, None], b_raw, 0.0)
    yy = np.einsum("nd,nd->d", Y, Y)
    # Least-squares residual on the numerically retained column space, computed
    # explicitly (no yy - fit cancellation).
    if need_rss:
        inv = np.where(keep, 1.0 / np.where(keep, g, 1.0), 0.0)
        w_ls = U @ (inv[:, None] * b)
        resid = Y - H @ w_ls
        rss_perp = np.einsum("nd,nd->d", resid, resid)
    else:
        rss_perp = np.full(Y.shape[1], np.nan)
    return Design(n=n, m=m, D=Y.shape[1], g_raw=g_raw, g=g, U=U, b=b, b_raw=b_raw, yy=yy,
                  rss_perp=rss_perp, num_rank=int(keep.sum()))


def ridge_readout(des: Design, lam: float) -> np.ndarray:
    """Posterior mean / ridge readout W (m, D) at fixed lambda (unclipped g)."""
    return des.U @ (des.b_raw / (des.g_raw[:, None] + lam))


def spectral_bits(W: np.ndarray, eta: float = 1.0) -> float:
    s = np.linalg.svd(W, compute_uv=False)
    return float(0.5 * np.sum(np.log1p(eta * s * s)) / LN2)


def _rss(des: Design, lam: np.ndarray) -> np.ndarray:
    """RSS(lambda) per horizon: rss_perp + sum_k (b_k^2/g_k) (lam/(g_k+lam))^2."""
    g = des.g[:, None]
    pos = g > 0
    coef = np.where(pos, des.b**2 / np.where(pos, g, 1.0), 0.0)
    shrink = lam[None, :] / (g + lam[None, :])
    return des.rss_perp + np.sum(coef * shrink**2, axis=0)


def gauss_stats(des: Design, lam: np.ndarray):
    g = des.g[:, None]
    denom = g + lam[None, :]
    gamma = np.sum(g / denom, axis=0)
    mu2 = np.sum(des.b**2 / denom**2, axis=0)
    rss = _rss(des, lam)
    return gamma, mu2, rss


def gauss_evidence(des: Design, floor_rel: float = 1e-6, max_iter: int = MAX_ITER,
                   tol: float = REL_TOL) -> dict:
    """Per-horizon MacKay fixed point. Returns arrays over horizons (nats)."""
    D, n = des.D, des.n
    var = des.yy / n
    degenerate = var <= 0.0
    alpha = np.ones(D)
    beta = np.where(degenerate, 1.0, 1.0 / np.where(degenerate, 1.0, var))
    beta_cap = np.where(degenerate, np.inf, 1.0 / (floor_rel * np.where(degenerate, 1.0, var)))
    active = ~degenerate
    converged = degenerate.copy()
    alpha_inf = np.zeros(D, bool)
    iters = np.zeros(D, int)
    for it in range(1, max_iter + 1):
        if not active.any():
            break
        idx = np.where(active)[0]
        lam = alpha[idx] / beta[idx]
        sub = Design(n, des.m, len(idx), des.g_raw, des.g, des.U, des.b[:, idx],
                     des.b_raw[:, idx], des.yy[idx], des.rss_perp[idx], des.num_rank)
        gamma, mu2, rss = gauss_stats(sub, lam)
        with np.errstate(divide="ignore"):
            a_new = np.where(mu2 > 0, gamma / np.where(mu2 > 0, mu2, 1.0), np.inf)
        with np.errstate(divide="ignore"):
            b_new = (n - gamma) / rss
        b_new = np.minimum(b_new, beta_cap[idx])
        inf_now = ~np.isfinite(a_new) | (a_new > ALPHA_INF)
        a_new = np.where(inf_now, np.inf, a_new)
        with np.errstate(invalid="ignore"):
            da = np.abs(a_new - alpha[idx]) / alpha[idx]
        db = np.abs(b_new - beta[idx]) / beta[idx]
        done = inf_now | ((da < tol) & (db < tol))
        alpha[idx], beta[idx] = a_new, b_new
        iters[idx] = it
        alpha_inf[idx[inf_now]] = True
        converged[idx[done]] = True
        active[idx[done]] = False
    lam = alpha / beta
    finite = ~degenerate & ~alpha_inf
    lam_f = np.where(finite, lam, 1.0)
    gamma, mu2, rss = gauss_stats(des, lam_f)
    kl = np.where(finite, 0.5 * np.sum(np.log1p(des.g[:, None] / lam_f[None, :]), axis=0), 0.0)
    gamma = np.where(finite, gamma, 0.0)
    r2 = np.where(degenerate, np.nan, 1.0 - np.where(finite, rss, des.yy) / np.where(degenerate, 1.0, des.yy))
    floor_hit = finite & (beta >= beta_cap * (1 - 1e-12))
    return {"alpha": alpha, "beta": beta, "lam": np.where(finite, lam, np.inf),
            "gamma": gamma, "kl": kl, "r2": r2, "converged": converged,
            "iters": iters, "degenerate": degenerate, "floor_hit": floor_hit,
            "alpha_inf": alpha_inf}


def gauss_shared(des: Design, floor_rel: float = 1e-6, max_iter: int = MAX_ITER,
                 tol: float = REL_TOL) -> dict:
    """One (alpha, beta) across all non-degenerate horizons."""
    n = des.n
    var = des.yy / n
    inc = var > 0
    D_eff = int(inc.sum())
    out_kl = np.zeros(des.D)
    out_r2 = np.full(des.D, np.nan)
    out_gamma = np.zeros(des.D)
    if D_eff == 0:
        return {"alpha": np.nan, "beta": np.nan, "lam": np.nan, "gamma_total": 0.0,
                "kl_total": 0.0, "kl": out_kl, "r2": out_r2, "gamma": out_gamma,
                "converged": True, "iters": 0, "floor_hit": False, "alpha_inf": False,
                "D_eff": 0}
    sub = Design(n, des.m, D_eff, des.g_raw, des.g, des.U, des.b[:, inc],
                 des.b_raw[:, inc], des.yy[inc], des.rss_perp[inc], des.num_rank)
    beta_cap = 1.0 / (floor_rel * var[inc].mean())
    alpha, beta = 1.0, 1.0 / var[inc].mean()
    converged, alpha_inf, it = False, False, 0
    for it in range(1, max_iter + 1):
        lam = np.full(D_eff, alpha / beta)
        gamma, mu2, rss = gauss_stats(sub, lam)
        gt, mt, rt = gamma.sum(), mu2.sum(), rss.sum()
        a_new = gt / mt if mt > 0 else np.inf
        b_new = min((n * D_eff - gt) / rt, beta_cap)
        if not np.isfinite(a_new) or a_new > ALPHA_INF:
            alpha, alpha_inf, converged = np.inf, True, True
            break
        done = abs(a_new - alpha) / alpha < tol and abs(b_new - beta) / beta < tol
        alpha, beta = a_new, b_new
        if done:
            converged = True
            break
    if alpha_inf:
        return {"alpha": np.inf, "beta": beta, "lam": np.inf, "gamma_total": 0.0,
                "kl_total": 0.0, "kl": out_kl, "r2": np.where(inc, 0.0, np.nan),
                "gamma": out_gamma, "converged": True, "iters": it, "floor_hit": False,
                "alpha_inf": True, "D_eff": D_eff}
    lam = alpha / beta
    gamma, mu2, rss = gauss_stats(sub, np.full(D_eff, lam))
    logdet = np.sum(np.log1p(des.g / lam))
    # Exact per-horizon KL under the shared prior; sums to D_eff/2 logdet at the
    # fixed point (alpha * ||M||_F^2 = gamma_total).
    kl_d = 0.5 * (logdet - gamma + alpha * mu2)
    out_kl[inc] = kl_d
    out_gamma[inc] = gamma
    out_r2[inc] = 1.0 - rss / sub.yy
    return {"alpha": alpha, "beta": beta, "lam": lam, "gamma_total": float(gamma.sum()),
            "kl_total": 0.5 * D_eff * logdet, "kl": out_kl, "r2": out_r2,
            "gamma": out_gamma, "converged": converged, "iters": it,
            "floor_hit": bool(beta >= beta_cap * (1 - 1e-12)), "alpha_inf": False,
            "D_eff": D_eff}


# ---------------------------------------------------------------- Bernoulli arm

def aggregate_rows(H: np.ndarray):
    """Exact aggregation of identical feature rows (binomial sufficient stats)."""
    Xu, inv, counts = np.unique(H, axis=0, return_inverse=True, return_counts=True)
    return Xu, inv.reshape(-1), counts.astype(np.float64)


def _logistic_mode(X1, s, c, alpha, theta0, max_newton=100):
    """Penalised logistic mode; X1 = [1, X]; intercept (column 0) unpenalised."""
    m1 = X1.shape[1]
    pen = np.full(m1, alpha)
    pen[0] = 0.0
    theta = theta0.copy()

    def objective(th):
        eta = X1 @ th
        return float(np.sum(s * eta - c * np.logaddexp(0.0, eta)) - 0.5 * np.sum(pen * th * th))

    obj = objective(theta)
    for k in range(max_newton):
        eta = X1 @ theta
        p = expit(eta)
        grad = X1.T @ (s - c * p) - pen * theta
        wgt = c * p * (1.0 - p)
        Hn = (X1 * wgt[:, None]).T @ X1 + np.diag(pen)
        try:
            L = np.linalg.cholesky(Hn)
            step = np.linalg.solve(L.T, np.linalg.solve(L, grad))
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(Hn, grad, rcond=None)[0]
        dec = float(grad @ step)
        if dec < 1e-22 * max(1.0, abs(obj)):
            return theta, True, k
        t = 1.0
        while True:
            cand = theta + t * step
            new = objective(cand)
            if new >= obj - 1e-12 * abs(obj) or t < 1e-10:
                break
            t *= 0.5
        converged_step = np.max(np.abs(t * step)) <= 1e-14 * (1.0 + np.max(np.abs(theta)))
        theta, obj = cand, new
        if converged_step:
            return theta, True, k + 1
    return theta, False, max_newton


def _bern_curvature(X, X1, theta, c):
    p = expit(X1 @ theta)
    wgt = c * p * (1.0 - p)
    M = (X * wgt[:, None]).T @ X
    e = np.linalg.eigvalsh(0.5 * (M + M.T))
    e = np.clip(e, 0.0, None)
    # Schur complement for the unpenalised intercept (reported, not scored).
    v = X.T @ wgt
    sw = wgt.sum()
    Ms = M - np.outer(v, v) / sw if sw > 0 else M
    es = np.clip(np.linalg.eigvalsh(0.5 * (Ms + Ms.T)), 0.0, None)
    return e, es, p


def bernoulli_laplace(Xu, counts, succ, alpha_floor=1e-6, max_iter=MAX_ITER,
                      tol=REL_TOL, alpha0=1.0, theta0=None) -> dict:
    """MacKay alpha fixed point for one horizon on aggregated rows.

    Xu (u, m) unique standardized feature rows, counts (u,), succ (u,) number of
    ones. Returns KL in nats (brief's formula, intercept treated as plug-in),
    plus the Schur-complement variant for reference.
    """
    u, m = Xu.shape
    X1 = np.hstack([np.ones((u, 1)), Xu])
    ntot = counts.sum()
    ybar = succ.sum() / ntot
    if ybar <= 0.0 or ybar >= 1.0:
        return {"degenerate": True, "alpha": np.nan, "kl": 0.0, "kl_schur": 0.0,
                "gamma": 0.0, "r2": np.nan, "converged": True, "iters": 0,
                "floor_hit": False, "alpha_inf": False, "min_alpha": np.nan,
                "newton_fail": 0}
    if theta0 is None:
        theta0 = np.zeros(m + 1)
        theta0[0] = math.log(ybar / (1.0 - ybar))
    alpha = max(alpha0, alpha_floor)
    theta = theta0
    converged, alpha_inf, newton_fail, min_alpha, it = False, False, 0, alpha, 0
    for it in range(1, max_iter + 1):
        theta, ok, _ = _logistic_mode(X1, succ, counts, alpha, theta)
        newton_fail += int(not ok)
        e, _, _ = _bern_curvature(Xu, X1, theta, counts)
        gamma = float(np.sum(e / (e + alpha)))
        w2 = float(theta[1:] @ theta[1:])
        a_new = gamma / w2 if w2 > 0 else np.inf
        if not np.isfinite(a_new) or a_new > ALPHA_INF:
            alpha_inf, converged = True, True
            alpha = np.inf
            break
        a_new = max(a_new, alpha_floor)
        done = abs(a_new - alpha) / alpha < tol
        alpha = a_new
        min_alpha = min(min_alpha, alpha)
        if done:
            converged = True
            break
    if alpha_inf:
        p = np.full(u, ybar)
        kl = kl_s = gamma = 0.0
    else:
        theta, ok, _ = _logistic_mode(X1, succ, counts, alpha, theta)
        newton_fail += int(not ok)
        e, es, p = _bern_curvature(Xu, X1, theta, counts)
        kl = 0.5 * float(np.sum(np.log1p(e / alpha)))
        kl_s = 0.5 * float(np.sum(np.log1p(es / alpha)))
        gamma = float(np.sum(e / (e + alpha)))
    # Efron pseudo-R^2 on the rows: 1 - sum (y - p)^2 / sum (y - ybar)^2
    sse = float(np.sum(succ * (1 - p) ** 2 + (counts - succ) * p**2))
    sst = ntot * ybar * (1 - ybar)
    return {"degenerate": False, "alpha": alpha, "kl": kl, "kl_schur": kl_s,
            "gamma": gamma, "r2": 1.0 - sse / sst, "converged": converged,
            "iters": it, "floor_hit": bool(np.isfinite(alpha) and alpha <= alpha_floor * (1 + 1e-12)),
            "alpha_inf": alpha_inf, "min_alpha": min_alpha, "newton_fail": newton_fail}


# ---------------------------------------------------------------- diagnostics

def conditioning(des: Design, W: np.ndarray, lam: float) -> dict:
    g = des.g_raw
    gmax, gmin = g[-1], g[0]
    log10_cond = float(np.log10(gmax / gmin)) if gmin > 0 else float("inf")
    p = np.clip(g, 0, None)
    p = p / p.sum() if p.sum() > 0 else p
    nz = p[p > 0]
    eff_rank = float(np.exp(-np.sum(nz * np.log(nz)))) if nz.size else 0.0
    coef = des.U.T @ W
    tot = float(np.sum(coef**2))
    small = g < 100.0 * lam
    frac = float(np.sum(coef[small] ** 2) / tot) if tot > 0 else float("nan")
    return {"log10_cond": log10_cond, "eff_rank": eff_rank, "num_rank": des.num_rank,
            "frac_w_small": frac}
