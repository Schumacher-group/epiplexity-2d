"""Chain-rule Bernoulli estimator (frozen specification, results/chain_rule/).

p(Y | X) = prod_tau p(y_tau | h, y_<tau), one logistic readout per horizon:

    logit p(y_tau = 1) = theta_0 + w_h^T h + w_y^T (y_<tau - mean(y_<tau))

theta_0 flat (integrated out through the Schur complement of the intercept),
w_h ~ N(0, alpha_h^-1 I), w_y ~ N(0, alpha_y^-1 I). Laplace at the mode (IRLS,
float64), MacKay updates per group, KL_tau = 1/2 log det(I + A^-1/2 S A^-1/2).

``fit_horizon`` is the general engine: any partition of the penalised columns
into isotropic groups, Schur or plain curvature. With one group (features only),
``schur=False``, floor 1e-6 and infinity at 1e14 it is the previous round's
per-horizon Bernoulli arm (S_PH); with one group and ``schur=True`` it is the
frozen specification without the lag block (S_PH^S).

KL values are returned in nats.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import expit

LN2 = math.log(2.0)
CAP = 1e10
FLOOR = 1e-8
MAX_ITER = 500
TOL = 1e-10

# the previous round's per-horizon arm (bayes_ridge.bernoulli_laplace)
LEGACY = {"schur": False, "floor": 1e-6, "cap": 1e14}


def _mode(X1, s, c, pen, theta0, max_newton=100):
    """Penalised logistic mode; pen[0] = 0 for the flat intercept."""
    theta = theta0.copy()

    def objective(th):
        eta = X1 @ th
        return float(np.sum(s * eta - c * np.logaddexp(0.0, eta)) - 0.5 * np.sum(pen * th * th))

    obj = objective(theta)
    for k in range(max_newton):
        p = expit(X1 @ theta)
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
        small = np.max(np.abs(t * step)) <= 1e-14 * (1.0 + np.max(np.abs(theta)))
        theta, obj = cand, new
        if small:
            return theta, True, k + 1
    return theta, False, max_newton


def _curvature(X1, theta, c, schur):
    """Fisher of the penalised block at theta: Schur complement of the intercept or plain."""
    p = expit(X1 @ theta)
    wgt = c * p * (1.0 - p)
    F = (X1 * wgt[:, None]).T @ X1
    F = 0.5 * (F + F.T)
    Fww = F[1:, 1:]
    if schur and F[0, 0] > 0:
        Fw0 = F[1:, 0]
        return Fww - np.outer(Fw0, Fw0) / F[0, 0], p
    return Fww, p


def _logdet_spd(M):
    L = np.linalg.cholesky(M)
    return 2.0 * float(np.sum(np.log(np.diag(L)))), L


def fit_horizon(X, counts, succ, groups, *, schur=True, floor=FLOOR, cap=CAP,
                max_iter=MAX_ITER, tol=TOL) -> dict:
    """MacKay fixed point for one horizon on aggregated rows.

    X (u, p) penalised design rows, counts (u,), succ (u,), groups: list of
    integer index arrays partitioning range(p) (empty groups allowed).
    """
    u, p = X.shape
    G = len(groups)
    ntot = counts.sum()
    ybar = succ.sum() / ntot
    out = {"degenerate": False, "kl": 0.0, "alpha": np.full(G, np.nan), "gamma": np.zeros(G),
           "capped": np.zeros(G, bool), "floor_hit": np.zeros(G, bool), "converged": True,
           "iters": 0, "accuracy": np.nan, "newton_fail": 0, "min_alpha": np.full(G, np.nan),
           "group_size": np.array([len(g) for g in groups])}
    if ybar <= 0.0 or ybar >= 1.0:
        out["degenerate"] = True
        out["accuracy"] = 1.0
        return out
    X1 = np.hstack([np.ones((u, 1)), X])
    theta = np.zeros(p + 1)
    theta[0] = math.log(ybar / (1.0 - ybar))
    alpha = np.array([1.0 if len(g) else np.inf for g in groups])
    capped = np.array([len(g) == 0 for g in groups])
    min_alpha = alpha.copy()
    col_group = np.empty(p, int)
    for gi, g in enumerate(groups):
        col_group[g] = gi
    converged, fails, it = False, 0, 0

    def active_cols():
        keep = ~capped[col_group] if p else np.zeros(0, bool)
        return np.concatenate([[0], 1 + np.where(keep)[0]])

    for it in range(1, max_iter + 1):
        cols = active_cols()
        if len(cols) == 1:
            converged = True
            break
        pen = np.concatenate([[0.0], alpha[col_group[cols[1:] - 1]]])
        th, ok, _ = _mode(X1[:, cols], succ, counts, pen, theta[cols])
        fails += int(not ok)
        theta[:] = 0.0
        theta[cols] = th
        S, _ = _curvature(X1[:, cols], th, counts, schur)
        A = pen[1:]
        Sigma = np.linalg.inv(S + np.diag(A))
        dS = np.diag(Sigma)
        gcols = col_group[cols[1:] - 1]
        new = alpha.copy()
        changed = False
        for gi in range(G):
            if capped[gi]:
                continue
            sel = gcols == gi
            gamma = sel.sum() - alpha[gi] * dS[sel].sum()
            mu2 = float(th[1:][sel] @ th[1:][sel])
            a = gamma / mu2 if mu2 > 0 else np.inf
            if not np.isfinite(a) or a >= cap:
                capped[gi] = True
                new[gi] = np.inf
                changed = True
                continue
            new[gi] = max(a, floor)
        rel = [abs(new[g] - alpha[g]) / alpha[g] for g in range(G) if not capped[g]]
        alpha = new
        for g in range(G):
            if not capped[g]:
                min_alpha[g] = min(min_alpha[g], alpha[g])
        if not changed and all(r < tol for r in rel):
            converged = True
            break
    # final mode and score at the final hyperparameters
    cols = active_cols()
    kl, acc = 0.0, np.nan
    gam = np.zeros(G)
    if len(cols) > 1:
        pen = np.concatenate([[0.0], alpha[col_group[cols[1:] - 1]]])
        th, ok, _ = _mode(X1[:, cols], succ, counts, pen, theta[cols])
        fails += int(not ok)
        theta[:] = 0.0
        theta[cols] = th
        S, pr = _curvature(X1[:, cols], th, counts, schur)
        A = pen[1:]
        ld_SA, _ = _logdet_spd(S + np.diag(A))
        kl = 0.5 * (ld_SA - float(np.sum(np.log(A))))
        Sigma = np.linalg.inv(S + np.diag(A))
        gcols = col_group[cols[1:] - 1]
        for gi in range(G):
            sel = gcols == gi
            if sel.any():
                gam[gi] = sel.sum() - alpha[gi] * np.diag(Sigma)[sel].sum()
    else:
        pr = expit(X1[:, :1] @ theta[:1])
    correct = np.where(pr > 0.5, succ, counts - succ).sum()
    acc = correct / ntot
    out.update({"kl": kl, "alpha": alpha, "gamma": gam, "capped": capped & (out["group_size"] > 0),
                "floor_hit": np.array([np.isfinite(a) and a <= floor * (1 + 1e-12) for a in alpha]),
                "converged": converged, "iters": it, "accuracy": acc, "newton_fail": fails,
                "min_alpha": min_alpha, "theta": theta})
    return out


# ------------------------------------------------------------------ design

def retained_basis(H):
    """Project standardised features onto the retained eigenbasis of G = H^T H
    (eigenvalues below 1e-12 max are float32 noise; see results/bayes_ridge)."""
    G = H.T @ H
    g, U = np.linalg.eigh(0.5 * (G + G.T))
    keep = g > 1e-12 * g[-1] if g[-1] > 0 else np.zeros(len(g), bool)
    return H @ U[:, keep]


def lag_block(Y, tau):
    """Centred lag columns y_1..y_{tau-1}; constant columns dropped."""
    if tau == 1:
        return np.zeros((Y.shape[0], 0))
    L = Y[:, : tau - 1].astype(np.float64)
    L = L[:, L.std(axis=0) > 0]
    return L - L.mean(axis=0, keepdims=True)


def aggregate(X, y):
    """Identical design rows -> (unique rows, counts, successes)."""
    Xu, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    succ = np.bincount(inv.reshape(-1), weights=y.astype(np.float64), minlength=len(counts))
    return Xu, counts.astype(np.float64), succ


def score(Hproj, Y, arm="cr", **kw):
    """All horizons of one design. arm: 'cr' (chain rule), 'phs' (no lags, Schur),
    'ph' (previous round's per-horizon arm). Returns per-horizon dicts."""
    res = []
    Y = np.asarray(Y)
    if arm == "ph":
        kw = {**LEGACY, **kw}
    Xu_h = None
    if arm in ("ph", "phs"):
        Xu_h, inv, counts = np.unique(Hproj, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        counts = counts.astype(np.float64)
    for d in range(Y.shape[1]):
        tau = d + 1
        if arm == "cr":
            L = lag_block(Y, tau)
            X = np.hstack([Hproj, L])
            Xu, counts_d, succ = aggregate(X, Y[:, d])
            groups = [np.arange(Hproj.shape[1]), Hproj.shape[1] + np.arange(L.shape[1])]
            r = fit_horizon(Xu, counts_d, succ, groups, **kw)
            r["n_lags"] = L.shape[1]
            r["n_rows"] = len(counts_d)
        else:
            succ = np.bincount(inv, weights=Y[:, d].astype(np.float64), minlength=len(counts))
            r = fit_horizon(Xu_h, counts, succ, [np.arange(Hproj.shape[1])],
                            schur=(arm == "phs") if "schur" not in kw else kw["schur"],
                            **{k: v for k, v in kw.items() if k != "schur"})
            r["n_lags"] = 0
            r["n_rows"] = len(counts)
        r["tau"] = tau
        r.pop("theta", None)
        res.append(r)
    return res


def total_bits(res):
    return float(sum(r["kl"] for r in res) / LN2)
