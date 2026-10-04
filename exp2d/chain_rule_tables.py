"""Reservoir-free 1D references for Test bed A (per horizon, per window counts).

A1  Beta-binomial: p_w ~ Beta(a, b) iid, (a, b) by exact type-II ML, KL summed
    over windows in closed form.
A2  Logistic-normal: f_w ~ N(mu0, 1/alpha), (mu0, alpha) by exact type-II ML with
    per-window evidence by piecewise Gauss-Legendre quadrature around the mode; exact and Laplace
    KL(q_w || prior) at those hyperparameters.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, digamma, expit, log_expit, logsumexp

LO, HI = math.log(1e-8), math.log(1e8)


# ------------------------------------------------------------------ A1

def bb_logev(la, lb, n, k):
    a, b = math.exp(la), math.exp(lb)
    return float(np.sum(betaln(a + k, b + n - k) - betaln(a, b)))


def bb_grad(la, lb, n, k):
    a, b = math.exp(la), math.exp(lb)
    da = np.sum(digamma(a + k) - digamma(a + b + n) - digamma(a) + digamma(a + b))
    db = np.sum(digamma(b + n - k) - digamma(a + b + n) - digamma(b) + digamma(a + b))
    return np.array([da * a, db * b])


def bb_fit(n, k):
    n, k = np.asarray(n, float), np.asarray(k, float)
    f = lambda z: -bb_logev(z[0], z[1], n, k)
    g = lambda z: -bb_grad(z[0], z[1], n, k)
    pbar = k.sum() / n.sum()
    starts = [(0.0, 0.0), (-5.0, -5.0), (5.0, 5.0), (-15.0, -15.0),
              (math.log(max(pbar, 1e-6)) + 2, math.log(max(1 - pbar, 1e-6)) + 2)]
    best = None
    for s in starts:
        r = minimize(f, np.array(s), jac=g, method="L-BFGS-B", bounds=[(LO, HI), (LO, HI)],
                     options={"ftol": 1e-15, "gtol": 1e-10, "maxiter": 2000})
        if best is None or r.fun < best.fun:
            best = r
    la, lb = best.x
    return math.exp(la), math.exp(lb), -best.fun


def bb_kl(a, b, n, k):
    """sum_w KL(Beta(a', b') || Beta(a, b)) in nats, with the brief's numerics."""
    n, k = np.asarray(n, float), np.asarray(k, float)
    a2, b2 = a + k, b + n - k
    t_a = np.where(k > 0, (a2 - a) * digamma(a2), 0.0)
    t_b = np.where(k < n, (b2 - b) * digamma(b2), 0.0)
    kl = betaln(a, b) - betaln(a2, b2) + t_a + t_b + (a - a2 + b - b2) * digamma(a2 + b2)
    clipped = float(min(kl.min(), 0.0))
    return float(np.sum(np.clip(kl, 0.0, None))), clipped


def a1_horizon(n, k):
    if k.sum() == 0 or k.sum() == n.sum():
        return {"kl": 0.0, "a": np.nan, "b": np.nan, "degenerate": 1, "bound_lo": 0, "bound_hi": 0,
                "clipped": 0.0}
    a, b, _ = bb_fit(n, k)
    lo = int(a <= 1e-8 * 1.0001 or b <= 1e-8 * 1.0001)
    hi = int(a >= 1e8 * 0.9999 or b >= 1e8 * 0.9999)
    if hi:
        kl, clip = 0.0, 0.0
    else:
        kl, clip = bb_kl(a, b, n, k)
    return {"kl": kl, "a": a, "b": b, "degenerate": 0, "bound_lo": lo, "bound_hi": hi, "clipped": clip}


# ------------------------------------------------------------------ A2

def _modes(n, k, mu0, alpha, iters=200):
    """Posterior modes of f_w (vectorised Newton with step halving on a concave objective)."""
    f = np.full(n.shape, mu0, float)

    def g(x):
        return k * log_expit(x) + (n - k) * log_expit(-x) - 0.5 * alpha * (x - mu0) ** 2

    for _ in range(iters):
        p = expit(f)
        grad = k - n * p - alpha * (f - mu0)
        curv = n * p * (1 - p) + alpha
        step = grad / curv
        cand = f + step
        worse = g(cand) < g(f)
        t = np.ones_like(f)
        for _ in range(60):
            if not worse.any():
                break
            t = np.where(worse, t * 0.5, t)
            cand = f + t * step
            worse = g(cand) < g(f) - 1e-15 * np.abs(g(f))
        if np.max(np.abs(cand - f)) < 1e-13 * (1 + np.max(np.abs(f))):
            f = cand
            break
        f = cand
    p = expit(f)
    return f, n * p * (1 - p) + alpha


_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def _nodes(fh, c, alpha, n, k):
    """Piecewise Gauss-Legendre nodes. Breakpoints: fh +- s 2^j (s = Laplace scale at
    the mode) and f_t +- 0.25 2^j around the likelihood's transition point f_t
    (logit(k/n), or -+log n for a separated window), all within fh +- E with
    E = 14/sqrt(alpha) + 40 s. The posterior is log-concave with curvature >= alpha,
    so its mass beyond E is below e^-98."""
    s = 1.0 / np.sqrt(c)
    E = 14.0 / math.sqrt(alpha) + 40.0 * s
    ft = np.where(k == 0, -np.log(n), np.where(k == n, np.log(n), np.log(np.maximum(k, 1) / np.maximum(n - k, 1))))
    J1 = int(np.ceil(np.log2(np.max(E / (0.25 * s))))) + 1
    J2 = int(np.ceil(np.log2(np.max(4 * (E + np.abs(ft - fh)))))) + 1
    r1 = 0.25 * s[:, None] * 2.0 ** np.arange(J1)[None, :]
    r2 = 0.25 * 2.0 ** np.arange(J2)[None, :] * np.ones((len(fh), 1))
    pts = np.concatenate([fh[:, None] - r1, fh[:, None] + r1, fh[:, None],
                          ft[:, None] - r2, ft[:, None] + r2, ft[:, None],
                          (fh - E)[:, None], (fh + E)[:, None]], axis=1)
    pts = np.clip(pts, (fh - E)[:, None], (fh + E)[:, None])
    edges = np.sort(pts, axis=1)
    a, b = edges[:, :-1], edges[:, 1:]
    half, mid = 0.5 * (b - a), 0.5 * (b + a)
    x = mid[:, :, None] + half[:, :, None] * _GL_X[None, None, :]
    w = half[:, :, None] * _GL_W[None, None, :]
    W = len(fh)
    x, w = x.reshape(W, -1), w.reshape(W, -1)
    keep = w > 0
    return x, np.where(keep, w, 1.0), keep


def ln_evidence_windows(n, k, mu0, alpha, grad=False):
    """Per-window log Z_w = log int lik(f) N(f; mu0, 1/alpha) df (binomial coefficient
    omitted) by piecewise Gauss-Legendre around the mode; also E_q[log lik], and with
    grad=True the gradient of sum_w log Z_w in (mu0, log alpha)."""
    fh, c = _modes(n, k, mu0, alpha)
    x, w, keep = _nodes(fh, c, alpha, n, k)
    loglik = k[:, None] * log_expit(x) + (n - k)[:, None] * log_expit(-x)
    logprior = 0.5 * math.log(alpha / (2 * math.pi)) - 0.5 * alpha * (x - mu0) ** 2
    lj = np.where(keep, np.log(w) + loglik + logprior, -np.inf)
    lnZ = logsumexp(lj, axis=1)
    post = np.where(keep, np.exp(lj - lnZ[:, None]), 0.0)
    e_ll = np.sum(post * loglik, axis=1)
    if not grad:
        return lnZ, e_ll, fh, c
    d = np.where(keep, x - mu0, 0.0)
    g_mu = alpha * np.sum(post * d)
    g_la = np.sum(0.5 - 0.5 * alpha * np.sum(post * d * d, axis=1))
    return lnZ, e_ll, fh, c, np.array([g_mu, g_la])


def a2_fit(n, k):
    pbar = min(max(k.sum() / n.sum(), 1e-6), 1 - 1e-6)
    lp = math.log(pbar / (1 - pbar))

    def f(z):
        lnZ, _, _, _, g = ln_evidence_windows(n, k, z[0], math.exp(z[1]), grad=True)
        return -float(np.sum(lnZ)), -g

    best = None
    for s0 in [(lp, 0.0), (lp, -6.0), (0.0, 3.0), (lp, -12.0)]:
        r = minimize(f, np.array(s0), jac=True, method="L-BFGS-B", bounds=[(-1e4, 1e4), (LO, HI)],
                     options={"ftol": 1e-15, "gtol": 1e-9, "maxiter": 1000})
        if best is None or r.fun < best.fun:
            best = r
    return best.x[0], math.exp(best.x[1]), -best.fun


def a2_horizon(n, k):
    """Exact and Laplace KL (nats) at the exact type-II ML hyperparameters."""
    if k.sum() == 0 or k.sum() == n.sum():
        return {"degenerate": 1, "kl_exact": 0.0, "kl_laplace": 0.0, "mu0": np.nan, "alpha": np.nan,
                "bound": 0, "separated": 1}
    mu0, alpha, _ = a2_fit(n, k)
    lnZ, e_ll, fh, c = ln_evidence_windows(n, k, mu0, alpha)
    kl_exact = float(np.sum(e_ll - lnZ))
    kl_lap = float(np.sum(0.5 * (alpha / c + alpha * (fh - mu0) ** 2 - 1 + np.log(c / alpha))))
    bound = int(math.log(alpha) <= LO + 1e-6 or math.log(alpha) >= HI - 1e-6)
    sep = int(np.all((k == 0) | (k == n)))
    return {"degenerate": 0, "kl_exact": kl_exact, "kl_laplace": kl_lap, "mu0": mu0, "alpha": alpha,
            "bound": bound, "separated": sep}
