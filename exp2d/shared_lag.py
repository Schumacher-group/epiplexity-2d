"""Shared-lag Bernoulli estimator S_SL (frozen specification, results/shared_lag/).

    logit p(y_tau = 1) = theta_tau + w_tau^T h + sum_{l=1..L} 1[tau - l >= 0] beta_l y_(tau-l)

y_0 = the site's current state. theta_tau flat (one per horizon, integrated out
by a per-horizon Schur complement), w_tau ~ N(0, alpha_h,tau^-1 I_m), one shared
beta ~ N(0, alpha_beta^-1 I_L). All horizons form one joint model. The Laplace
approximation is taken at the joint mode, found by full Newton with block
elimination of the arrowhead Hessian. MacKay updates per group;
S_SL = sum_tau K_tau^h + K^beta (nats here; callers convert to bits).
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
L_DEFAULT = 8
NEWTON_MAX = 200
NEWTON_TOL = 1e-10   # relative decrement; one further full step is taken after it is met


class Horizon:
    """Aggregated rows of one horizon: [h, centred lags] -> counts, successes."""

    __slots__ = ("tau", "Xh", "Xl", "c", "s", "ybar")

    def __init__(self, tau, H, lags, y):
        X = np.hstack([H, lags])
        Xu, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
        inv = inv.reshape(-1)
        m = H.shape[1]
        self.tau = tau
        self.Xh, self.Xl = Xu[:, :m], Xu[:, m:]
        self.c = counts.astype(np.float64)
        self.s = np.bincount(inv, weights=y.astype(np.float64), minlength=len(counts))
        self.ybar = self.s.sum() / self.c.sum()


class _View:
    """Per-horizon view of a SharedDesign (same attributes as Horizon, rows unaggregated)."""

    __slots__ = ("tau", "Xh", "Xl", "c", "s", "ybar")


class SharedDesign(list):
    """All horizons on the same (unaggregated) rows, for the vectorised pass.

    Every horizon shares the feature rows H, so the 32 Fisher blocks H^T diag(r_tau) H are one
    GEMM against the Khatri-Rao matrix of feature pairs (n x m(m+1)/2). The maths is identical to
    the per-horizon loop over aggregated rows.
    """

    def __init__(self, H, lag_list, Y_live, taus):
        super().__init__()
        self.H = np.ascontiguousarray(H)
        self.Xl = np.stack(lag_list)                      # (D, n, L)
        self.XlT = np.ascontiguousarray(self.Xl.transpose(1, 0, 2))  # (n, D, L) for the GEMMs
        self.XlTt = np.ascontiguousarray(self.Xl.transpose(0, 2, 1))  # (D, L, n) for batched matmul
        self.S = np.ascontiguousarray(Y_live.astype(np.float64))  # (n, D)
        m = H.shape[1]
        self.iu, self.ju = np.triu_indices(m)
        self.KR = self.H[:, self.iu] * self.H[:, self.ju]  # (n, m(m+1)/2)
        ones = np.ones(H.shape[0])
        for k, tau in enumerate(taus):
            v = _View()
            v.tau, v.Xh, v.Xl, v.c, v.s = tau, self.H, self.Xl[k], ones, self.S[:, k]
            v.ybar = float(self.S[:, k].mean())
            self.append(v)


def build_horizons(H, Y, y0, L=L_DEFAULT, aggregate=True):
    """Per-horizon designs. Lag column l (1..L) of horizon tau is y_(tau-l) if tau-l >= 0
    (y_0 = y0), else 0; lag columns are centred per horizon. aggregate=False returns a
    SharedDesign (unaggregated rows, vectorised pass)."""
    n, D = Y.shape
    series = np.hstack([np.asarray(y0).reshape(-1, 1), Y]).astype(np.float64)  # column k = y_k
    hs, degenerate, lag_list, taus = [], [], [], []
    for tau in range(1, D + 1):
        y = Y[:, tau - 1]
        if y.min() == y.max():
            degenerate.append(tau)
            continue
        lags = np.zeros((n, L))
        for l in range(1, L + 1):
            if tau - l >= 0:
                lags[:, l - 1] = series[:, tau - l]
        lags -= lags.mean(axis=0, keepdims=True)
        if aggregate:
            hs.append(Horizon(tau, H, lags, y))
        else:
            lag_list.append(lags)
            taus.append(tau)
    if not aggregate:
        live = [t - 1 for t in taus]
        hs = SharedDesign(H, lag_list, Y[:, live], taus) if taus else []
    return hs, degenerate


def _eta_shared(sd, theta, W, beta):
    n, D, L = sd.XlT.shape
    return theta[None, :] + sd.H @ W.T + (sd.XlT.reshape(n * D, L) @ beta).reshape(n, D)


def _objective(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b):
    if isinstance(hs, SharedDesign):
        Wm = np.where(cap_h[:, None], 0.0, W)
        eta = _eta_shared(hs, theta, Wm, beta)
        tot = float(np.sum(hs.S * eta - np.logaddexp(0.0, eta)))
        live = ~cap_h
        tot -= 0.5 * float(np.sum(alpha_h[live] * np.sum(W[live] ** 2, axis=1)))
        if not cap_b:
            tot -= 0.5 * alpha_b * float(beta @ beta)
        return tot
    tot = 0.0
    for k, hz in enumerate(hs):
        eta = theta[k] + hz.Xl @ beta
        if not cap_h[k]:
            eta = eta + hz.Xh @ W[k]
        tot += float(np.sum(hz.s * eta - hz.c * np.logaddexp(0.0, eta)))
        if not cap_h[k]:
            tot -= 0.5 * alpha_h[k] * float(W[k] @ W[k])
    if not cap_b:
        tot -= 0.5 * alpha_b * float(beta @ beta)
    return tot


def _pass(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b, need_newton=True):
    """One pass over horizons: gradient, Newton blocks and Fisher (Schur) blocks."""
    if isinstance(hs, SharedDesign):
        return _pass_shared(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
    L = len(beta)
    out = []
    Hbb = np.zeros((L, L))
    gb = np.zeros(L)
    for k, hz in enumerate(hs):
        eta = theta[k] + hz.Xl @ beta
        if not cap_h[k]:
            eta = eta + hz.Xh @ W[k]
        p = expit(eta)
        r = hz.c * p * (1.0 - p)
        g = hz.s - hz.c * p
        Xw = hz.Xh if not cap_h[k] else np.zeros((len(r), 0))
        Z = np.hstack([np.ones((len(r), 1)), Xw])          # (theta, w) block
        Zr = Z * r[:, None]
        Hk = Z.T @ Zr                                      # Fisher of (theta, w)
        Gk = Zr.T @ hz.Xl                                   # coupling to beta
        Fbb = hz.Xl.T @ (hz.Xl * r[:, None])
        gk = Z.T @ g
        if not cap_h[k]:
            gk[1:] -= alpha_h[k] * W[k]
        gb += hz.Xl.T @ g
        Hbb += Fbb
        out.append({"H": Hk, "G": Gk, "Fbb": Fbb, "g": gk, "p": p})
    if not cap_b:
        gb -= alpha_b * beta
    return out, Hbb, gb


def _pass_shared(sd, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b):
    """Vectorised _pass for a SharedDesign (counts are 1)."""
    L = len(beta)
    D = len(sd)
    m = sd.H.shape[1]
    Wm = np.where(cap_h[:, None], 0.0, W)
    P = expit(_eta_shared(sd, theta, Wm, beta))
    R = P * (1.0 - P)
    Gr = sd.S - P
    sum_r, sum_g = R.sum(axis=0), Gr.sum(axis=0)
    Hr = sd.H.T @ R                                        # (m, D)
    Hg = sd.H.T @ Gr                                       # (m, D)
    HH = sd.KR.T @ R                                       # (m(m+1)/2, D)
    n = sd.H.shape[0]
    XlR = sd.XlT * R[:, :, None]                           # (n, D, L)
    HXl = (sd.H.T @ XlR.reshape(n, D * L)).reshape(m, D, L)
    rXl = XlR.sum(axis=0)                                  # (D, L)
    Fbb_all = np.matmul(sd.XlTt, XlR.transpose(1, 0, 2))   # (D, L, L)
    gl = np.matmul(sd.XlTt, Gr.T[:, :, None])[:, :, 0]     # (D, L)
    out = []
    Hbb = Fbb_all.sum(axis=0)
    gb = gl.sum(axis=0)
    for k in range(D):
        if cap_h[k]:
            Hk = np.array([[sum_r[k]]])
            Gk = rXl[k][None, :]
            gk = np.array([sum_g[k]])
        else:
            Hhh = np.empty((m, m))
            Hhh[sd.iu, sd.ju] = HH[:, k]
            Hhh[sd.ju, sd.iu] = HH[:, k]
            Hk = np.empty((m + 1, m + 1))
            Hk[0, 0] = sum_r[k]
            Hk[0, 1:] = Hk[1:, 0] = Hr[:, k]
            Hk[1:, 1:] = Hhh
            Gk = np.vstack([rXl[k][None, :], HXl[:, k, :]])
            gk = np.concatenate([[sum_g[k]], Hg[:, k] - alpha_h[k] * W[k]])
        out.append({"H": Hk, "G": Gk, "Fbb": Fbb_all[k], "g": gk, "p": P[:, k]})
    if not cap_b:
        gb = gb - alpha_b * beta
    return out, Hbb, gb


def _newton(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b):
    L = len(beta)
    obj = _objective(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
    met = False
    for it in range(NEWTON_MAX):
        blocks, Hbb, gb = _pass(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
        steps, Us, Vs = [], [], []
        if not cap_b:
            M = Hbb + alpha_b * np.eye(L)
            rhs = gb.copy()
        for k, b in enumerate(blocks):
            Hk = b["H"].copy()
            if not cap_h[k]:
                Hk[1:, 1:] += alpha_h[k] * np.eye(Hk.shape[0] - 1)
            Lc = np.linalg.cholesky(Hk)
            sol = lambda B: np.linalg.solve(Lc.T, np.linalg.solve(Lc, B))
            u = sol(b["g"])
            Us.append(u)
            if not cap_b:
                V = sol(b["G"])
                Vs.append(V)
                M -= b["G"].T @ V
                rhs -= b["G"].T @ u
        db = np.linalg.solve(M, rhs) if not cap_b else np.zeros(L)
        dec = float(gb @ db) if not cap_b else 0.0
        for k in range(len(blocks)):
            d = Us[k] - (Vs[k] @ db if not cap_b else 0.0)
            steps.append(d)
            dec += float(blocks[k]["g"] @ d)
        if dec <= NEWTON_TOL * max(1.0, abs(obj)):
            if met:
                return theta, W, beta, True, it, blocks
            met = True
        t = 1.0
        while True:
            th2 = theta + t * np.array([s[0] for s in steps])
            W2 = W.copy()
            for k, s in enumerate(steps):
                if not cap_h[k]:
                    W2[k] = W[k] + t * s[1:]
            b2 = beta + t * db
            new = _objective(hs, th2, W2, b2, alpha_h, alpha_b, cap_h, cap_b)
            if new >= obj - 1e-12 * abs(obj) or t < 1e-10:
                break
            t *= 0.5
        small = t * max(np.max(np.abs(db)) if L else 0.0,
                        max(np.max(np.abs(s)) for s in steps)) <= 1e-13 * (1.0 + np.max(np.abs(W)) + np.max(np.abs(beta)))
        theta, W, beta, obj = th2, W2, b2, new
        if small:
            return theta, W, beta, True, it + 1, None
    return theta, W, beta, False, NEWTON_MAX, None


def _schur_blocks(blocks, cap_h, m):
    """Per-horizon Schur complement over theta_tau -> S_tt (m' x m'), C_t (m' x L), Sbb_t."""
    S_tt, C_t, Sbb = [], [], 0.0
    for k, b in enumerate(blocks):
        H, G, Fbb = b["H"], b["G"], b["Fbb"]
        f0 = H[0, 0]
        fw, fb = H[1:, 0], G[0, :]
        S_tt.append(H[1:, 1:] - np.outer(fw, fw) / f0)
        C_t.append(G[1:, :] - np.outer(fw, fb) / f0)
        Sbb = Sbb + Fbb - np.outer(fb, fb) / f0
    return S_tt, C_t, Sbb


def fit(H, Y, y0, L=L_DEFAULT, max_iter=MAX_ITER, tol=TOL, cap=CAP, floor=FLOOR, hs=None, aggregate=True):
    """Joint MacKay fixed point. Returns score decomposition (nats) and diagnostics."""
    if hs is None:
        hs, degenerate = build_horizons(H, Y, y0, L, aggregate=aggregate)
    else:
        degenerate = []
    D = len(hs)
    m = H.shape[1]
    if D == 0:  # every horizon has a constant target and is dropped: an empty model scores 0
        return {"S": 0.0, "K_b": 0.0, "K_h_sum": 0.0, "per": [], "degenerate": degenerate, "alpha_b": np.nan,
                "cap_b": False, "floor_b": False, "gamma_b": 0.0, "beta": np.zeros(L), "beta_sd": np.zeros(L),
                "converged": True, "iters": 0, "newton_fail": 0, "theta": np.zeros(0), "W": np.zeros((0, m)),
                "S_tt": [], "C_t": [], "Sbb": np.zeros((L, L)), "alpha_h": np.zeros(0), "cap_h": np.zeros(0, bool)}
    theta = np.array([math.log(hz.ybar / (1 - hz.ybar)) for hz in hs])
    W = np.zeros((D, m))
    beta = np.zeros(L)
    alpha_h = np.ones(D)
    alpha_b = 1.0
    cap_h = np.zeros(D, bool)
    cap_b = False
    newton_fail = 0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        theta, W, beta, ok, _, blocks = _newton(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
        newton_fail += int(not ok)
        if blocks is None:  # stopped on a tiny step or the step limit: evaluate at the returned point
            blocks, _, _ = _pass(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
        S_tt, C_t, Sbb = _schur_blocks(blocks, cap_h, m)
        post = _posterior(S_tt, C_t, Sbb, alpha_h, alpha_b, cap_h, cap_b, m, L)
        new_h = alpha_h.copy()
        new_b = alpha_b
        changed = False
        rel = []
        for k in range(D):
            if cap_h[k]:
                continue
            gam = m - alpha_h[k] * post["trS_tt"][k]
            w2 = float(W[k] @ W[k])
            a = gam / w2 if w2 > 0 else np.inf
            if not np.isfinite(a) or a >= cap:
                cap_h[k], new_h[k], changed = True, np.inf, True
                W[k] = 0.0
                continue
            new_h[k] = max(a, floor)
            rel.append(abs(new_h[k] - alpha_h[k]) / alpha_h[k])
        if not cap_b:
            gam = L - alpha_b * post["trS_bb"]
            b2 = float(beta @ beta)
            a = gam / b2 if b2 > 0 else np.inf
            if not np.isfinite(a) or a >= cap:
                cap_b, new_b, changed = True, np.inf, True
                beta = np.zeros(L)
            else:
                new_b = max(a, floor)
                rel.append(abs(new_b - alpha_b) / alpha_b)
        alpha_h, alpha_b = new_h, new_b
        if not changed and all(r < tol for r in rel):
            converged = True
            break
    # final mode and score at the final hyperparameters
    theta, W, beta, ok, _, blocks = _newton(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
    newton_fail += int(not ok)
    if blocks is None:
        blocks, _, _ = _pass(hs, theta, W, beta, alpha_h, alpha_b, cap_h, cap_b)
    S_tt, C_t, Sbb = _schur_blocks(blocks, cap_h, m)
    post = _posterior(S_tt, C_t, Sbb, alpha_h, alpha_b, cap_h, cap_b, m, L)
    per = []
    for k, hz in enumerate(hs):
        p = blocks[k]["p"]
        correct = np.where(p > 0.5, hz.s, hz.c - hz.s).sum()
        ll = float(np.sum(hz.s * np.log(np.clip(p, 1e-300, None)) + (hz.c - hz.s) * np.log(np.clip(1 - p, 1e-300, None))))
        per.append({"tau": hz.tau, "K_h": post["K_h"][k], "alpha_h": alpha_h[k], "gamma_h": post["gamma_h"][k],
                    "cap_h": bool(cap_h[k]), "floor_h": bool(np.isfinite(alpha_h[k]) and alpha_h[k] <= floor * (1 + 1e-12)),
                    "accuracy": correct / hz.c.sum(), "separated": bool(correct == hz.c.sum()),
                    "logloss_nats": -ll, "n_rows": len(hz.c)})
    return {"S": float(sum(post["K_h"]) + post["K_b"]), "K_b": post["K_b"], "K_h_sum": float(sum(post["K_h"])),
            "per": per, "degenerate": degenerate, "alpha_b": alpha_b, "cap_b": cap_b,
            "floor_b": bool(np.isfinite(alpha_b) and alpha_b <= floor * (1 + 1e-12)), "gamma_b": post["gamma_b"],
            "beta": beta.copy(), "beta_sd": post["beta_sd"], "converged": converged, "iters": it,
            "newton_fail": newton_fail, "theta": theta, "W": W, "S_tt": S_tt, "C_t": C_t, "Sbb": Sbb,
            "alpha_h": alpha_h, "cap_h": cap_h}


def _posterior(S_tt, C_t, Sbb, alpha_h, alpha_b, cap_h, cap_b, m, L):
    D = len(S_tt)
    K_h, trS_tt, gamma_h = np.zeros(D), np.zeros(D), np.zeros(D)
    Binv, BinvC = [None] * D, [None] * D
    for k in range(D):
        if cap_h[k]:
            continue
        B = S_tt[k] + alpha_h[k] * np.eye(m)
        Lc = np.linalg.cholesky(B)
        K_h[k] = 0.5 * (2 * np.sum(np.log(np.diag(Lc))) - m * math.log(alpha_h[k]))
        Bi = np.linalg.solve(Lc.T, np.linalg.solve(Lc, np.eye(m)))
        Binv[k] = Bi
        BinvC[k] = Bi @ C_t[k]
    if cap_b:
        K_b, trS_bb, gamma_b, beta_sd = 0.0, 0.0, 0.0, np.zeros(L)
        for k in range(D):
            if not cap_h[k]:
                trS_tt[k] = np.trace(Binv[k])
    else:
        M = Sbb + alpha_b * np.eye(L)
        for k in range(D):
            if not cap_h[k]:
                M -= C_t[k].T @ BinvC[k]
        M = 0.5 * (M + M.T)
        Lm = np.linalg.cholesky(M)
        K_b = 0.5 * (2 * np.sum(np.log(np.diag(Lm))) - L * math.log(alpha_b))
        Mi = np.linalg.solve(Lm.T, np.linalg.solve(Lm, np.eye(L)))
        trS_bb = float(np.trace(Mi))
        gamma_b = L - alpha_b * trS_bb
        beta_sd = np.sqrt(np.diag(Mi))
        for k in range(D):
            if not cap_h[k]:
                trS_tt[k] = np.trace(Binv[k]) + float(np.sum((BinvC[k] @ Mi) * BinvC[k]))
    for k in range(D):
        if not cap_h[k]:
            gamma_h[k] = m - alpha_h[k] * trS_tt[k]
    return {"K_h": K_h, "K_b": K_b, "trS_tt": trS_tt, "trS_bb": trS_bb, "gamma_h": gamma_h,
            "gamma_b": gamma_b, "beta_sd": beta_sd}


def bits(x):
    return x / LN2
