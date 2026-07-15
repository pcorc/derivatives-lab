"""Hedge-ratio estimation ladder — pulled forward from Phase 3.5 by request
(DESIGN.md sign-off note, 2026-07-14).

Implements the ladder from docs/statistical-arbitrage.md §3 and the hedge-
ratio Substack series in references/resources.md:

  rung 1    ols_hedge_ratio        static OLS on LEVELS (super-consistency
                                   under cointegration) + Engle-Granger test
  rung 1.5  rolling_ols            the honest baseline for drifting betas
  rung 2/3  KalmanHedgeRatio       random-walk [alpha_t, beta_t]; FILTERED
                                   estimates only — smoothed betas leak the
                                   future into backtests, by construction
  rung 4    quantile_hedge_ratio   pinball-loss LP: hedge the tail regime,
                                   not the average regime
  EIV       tls_hedge_ratio        total least squares (Deming, delta=1) —
                                   the errors-in-variables fix
  rung 5    iv_2sls                instrumental variables (user supplies the
                                   instrument; first-stage F reported)
  extras    half_life              AR(1)/OU mean-reversion speed of a spread
            hedge_ratio_report     run the ladder, return a comparison dict

numpy/scipy only (quantile regression via scipy.optimize.linprog, method
'highs'). Estimation utilities may use pandas-free numpy arrays exclusively.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.optimize import linprog

# MacKinnon (2010) asymptotic critical values for the Engle-Granger residual
# ADF, N=2 variables, constant in the cointegrating regression. Approximate —
# finite-sample response-surface refinements are a documented backlog item.
_EG_CRIT = {"1%": -3.90, "5%": -3.34, "10%": -3.05}


# ---------------------------------------------------------------------------
# rung 1: OLS + Engle-Granger
# ---------------------------------------------------------------------------

@dataclass(slots=True)
class OLSResult:
    alpha: float
    beta: float
    residuals: np.ndarray
    r2: float
    beta_se: float
    engle_granger: dict = field(default_factory=dict)


def ols_hedge_ratio(y, x, cointegration_test: bool = True, adf_lags: int = 1) -> OLSResult:
    """Static OLS of y on x (levels). Under cointegration the beta is
    super-consistent (converges at rate T); the residual is the spread."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    if y.size != x.size or y.size < 8:
        raise ValueError("y and x must be equal-length arrays, length >= 8")
    X = np.column_stack([np.ones_like(x), x])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    alpha, beta = float(coef[0]), float(coef[1])
    resid = y - X @ coef
    ss_res = float(resid @ resid)
    ss_tot = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    dof = y.size - 2
    s2 = ss_res / dof
    beta_se = float(np.sqrt(s2 / ((x - x.mean()) ** 2).sum()))
    eg = _engle_granger(resid, lags=adf_lags) if cointegration_test else {}
    return OLSResult(alpha, beta, resid, r2, beta_se, eg)


def _engle_granger(resid: np.ndarray, lags: int = 1) -> dict:
    """ADF on cointegrating residuals: du_t = rho * u_{t-1} + sum g_i du_{t-i}
    (no constant — residuals are mean-zero by construction). Compare the
    t-stat on rho to MacKinnon Engle-Granger critical values (N=2, constant
    in the first stage)."""
    u = np.asarray(resid, dtype=float).ravel()
    du = np.diff(u)
    ul = u[:-1]
    rows = []
    cols = [ul[lags:]]
    for i in range(1, lags + 1):
        cols.append(du[lags - i : -i])
    Z = np.column_stack(cols)
    dy = du[lags:]
    coef, *_ = np.linalg.lstsq(Z, dy, rcond=None)
    e = dy - Z @ coef
    s2 = float(e @ e) / (dy.size - Z.shape[1])
    cov = s2 * np.linalg.inv(Z.T @ Z)
    t_rho = float(coef[0] / np.sqrt(cov[0, 0]))
    return {
        "adf_stat": t_rho,
        "critical_values": dict(_EG_CRIT),
        "cointegrated_5pct": bool(t_rho < _EG_CRIT["5%"]),
        "lags": lags,
        "note": "MacKinnon asymptotic approximations, N=2, constant in stage-1",
    }


# ---------------------------------------------------------------------------
# rung 1.5: rolling OLS
# ---------------------------------------------------------------------------

def rolling_ols(y, x, window: int = 60):
    """Rolling-window OLS betas/alphas. Returns dict of arrays aligned to the
    input's tail (first window-1 entries are NaN)."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = y.size
    if window < 8 or window > n:
        raise ValueError("need 8 <= window <= len(y)")
    alphas = np.full(n, np.nan)
    betas = np.full(n, np.nan)
    for t in range(window - 1, n):
        xs = x[t - window + 1 : t + 1]
        ys = y[t - window + 1 : t + 1]
        xm, ym = xs.mean(), ys.mean()
        vx = ((xs - xm) ** 2).sum()
        b = float(((xs - xm) * (ys - ym)).sum() / vx) if vx > 0 else np.nan
        betas[t] = b
        alphas[t] = ym - b * xm
    return {"alpha": alphas, "beta": betas, "window": window}


# ---------------------------------------------------------------------------
# rung 2/3: Kalman filter (random-walk alpha, beta) — FILTERED ONLY
# ---------------------------------------------------------------------------

class KalmanHedgeRatio:
    """Time-varying hedge ratio via a linear-Gaussian state space:

        state:  [alpha_t, beta_t]' = [alpha_{t-1}, beta_{t-1}]' + w_t,
                w_t ~ N(0, Q)
        obs:    y_t = alpha_t + beta_t x_t + e_t,  e_t ~ N(0, R)

    Q/R is the smoothness knob (bigger ratio -> faster-adapting, noisier
    beta). Defaults: R = static-OLS residual variance, Q = q_scale * R with
    q_scale = 1e-5 applied per state. q_scale may be a scalar or a per-state
    pair (q_alpha, q_beta): when the regressor's LEVEL dwarfs its local
    variation (e.g. price levels ~200 wiggling by ~1), alpha and beta*x are
    only weakly identified pointwise and Q = qI lets the split wander along
    the ridge alpha + beta*mean(x) ~ const even while the fit tracks y —
    pin the intercept with a tiny q_alpha (or demean x) if you believe it
    stable. Only the FILTERED path is exposed: smoothed (two-sided) betas
    use future data and silently poison backtests.
    """

    def __init__(self, q_scale=1e-5, R: float | None = None):
        qs = np.atleast_1d(np.asarray(q_scale, dtype=float))
        if qs.size == 1:
            qs = np.repeat(qs, 2)
        if qs.size != 2 or np.any(qs < 0):
            raise ValueError("q_scale must be a non-negative scalar or pair")
        self.q_scale = qs
        self.R = R
        self.state = None
        self.P = None

    def fit(self, y, x):
        y = np.asarray(y, dtype=float).ravel()
        x = np.asarray(x, dtype=float).ravel()
        n = y.size
        # --- no-look-ahead initialization -------------------------------
        # Full-sample OLS both leaks the future and, under a drifting beta
        # with a trending regressor, produces a badly misspecified static
        # fit whose residual variance poisons the default R (gains collapse
        # and the filter never recovers). Instead:
        #   beta0, R  <- regression of dy on dx (robust to beta drift and
        #                to the level ridge; Var(diff resid) ~ 2R)
        #   alpha0    <- leading-window mean(y) - beta0 * mean(x)
        dy, dx = np.diff(y), np.diff(x)
        vdx = float(dx @ dx)
        b0 = float((dx @ dy) / vdx) if vdx > 0 else 0.0
        diff_resid = dy - b0 * dx
        R = self.R if self.R is not None else max(
            0.5 * float(diff_resid.var(ddof=1)), 1e-12
        )
        w = max(8, min(60, n // 5))
        a0 = float(y[:w].mean() - b0 * x[:w].mean())
        Q = np.diag(self.q_scale * R)
        m = np.array([a0, b0])
        P = np.eye(2) * 1e3 * R                 # diffuse: adapt fast early
        alphas = np.empty(n)
        betas = np.empty(n)
        innov = np.empty(n)
        innov_var = np.empty(n)
        for t in range(n):
            P = P + Q                                # predict (F = I)
            H = np.array([1.0, x[t]])
            S_t = float(H @ P @ H) + R               # innovation variance
            K_t = (P @ H) / S_t                      # gain
            v_t = y[t] - float(H @ m)
            m = m + K_t * v_t
            P = P - np.outer(K_t, H) @ P
            alphas[t], betas[t] = m
            innov[t], innov_var[t] = v_t, S_t
        self.state, self.P = m, P
        return {
            "alpha": alphas,
            "beta": betas,
            "innovations": innov,
            "innovation_var": innov_var,
            "R": R,
            "q_scale": tuple(self.q_scale),
            "final_state": m.copy(),
        }


# ---------------------------------------------------------------------------
# rung 4: quantile regression (pinball-loss LP)
# ---------------------------------------------------------------------------

def quantile_hedge_ratio(y, x, tau: float = 0.5):
    """Quantile regression of y on x at quantile tau via LP:

        min  sum tau*u+ + (1-tau)*u-
        s.t. alpha + beta x_t + u+_t - u-_t = y_t,  u+, u- >= 0

    tau=0.5 is LAD (median) regression; tau in the tails hedges the regime
    where hedges actually get tested (statistical-arbitrage.md §3, rung 4).
    """
    if not 0.0 < tau < 1.0:
        raise ValueError("tau in (0, 1)")
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = y.size
    # variables: [alpha, beta, u+ (n), u- (n)]
    c = np.concatenate([[0.0, 0.0], np.full(n, tau), np.full(n, 1.0 - tau)])
    A_eq = np.zeros((n, 2 + 2 * n))
    A_eq[:, 0] = 1.0
    A_eq[:, 1] = x
    A_eq[:, 2 : 2 + n] = np.eye(n)
    A_eq[:, 2 + n :] = -np.eye(n)
    bounds = [(None, None), (None, None)] + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"quantile LP failed: {res.message}")
    alpha, beta = float(res.x[0]), float(res.x[1])
    return {"alpha": alpha, "beta": beta, "tau": tau,
            "pinball_loss": float(res.fun) / n}


# ---------------------------------------------------------------------------
# errors-in-variables: total least squares (Deming, delta = 1)
# ---------------------------------------------------------------------------

def tls_hedge_ratio(y, x):
    """Orthogonal (total) least squares — closed-form Deming regression with
    equal error variances. OLS attenuates beta when x carries measurement
    noise; TLS treats both series as noisy."""
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    xm, ym = x.mean(), y.mean()
    sxx = float(((x - xm) ** 2).mean())
    syy = float(((y - ym) ** 2).mean())
    sxy = float(((x - xm) * (y - ym)).mean())
    if abs(sxy) < 1e-16:
        raise ValueError("x and y are uncorrelated; TLS slope undefined")
    beta = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4.0 * sxy**2)) / (2.0 * sxy)
    alpha = ym - beta * xm
    return {"alpha": float(alpha), "beta": float(beta)}


# ---------------------------------------------------------------------------
# rung 5: instrumental variables (2SLS, just-identified)
# ---------------------------------------------------------------------------

def iv_2sls(y, x, z):
    """Two-stage least squares with one endogenous regressor x and one
    instrument z. Reports the first-stage F (weak-instrument screen; the
    folk threshold F > 10 is a floor, not a target)."""
    y, x, z = (np.asarray(a, dtype=float).ravel() for a in (y, x, z))
    Z = np.column_stack([np.ones_like(z), z])
    g, *_ = np.linalg.lstsq(Z, x, rcond=None)
    xhat = Z @ g
    e1 = x - xhat
    dof1 = x.size - 2
    ssr_u = float(e1 @ e1)
    x_dm = x - x.mean()
    ssr_r = float(x_dm @ x_dm)
    F = ((ssr_r - ssr_u) / 1.0) / (ssr_u / dof1)
    Xh = np.column_stack([np.ones_like(xhat), xhat])
    coef, *_ = np.linalg.lstsq(Xh, y, rcond=None)
    return {"alpha": float(coef[0]), "beta": float(coef[1]),
            "first_stage_F": float(F), "weak_instrument": bool(F < 10.0)}


# ---------------------------------------------------------------------------
# extras
# ---------------------------------------------------------------------------

def half_life(spread) -> float:
    """OU/AR(1) half-life of mean reversion, in bars of the input frequency:
    du_t = a + b u_{t-1} + e  ->  HL = -ln 2 / ln(1 + b). Infinite if b >= 0."""
    u = np.asarray(spread, dtype=float).ravel()
    du = np.diff(u)
    ul = u[:-1]
    X = np.column_stack([np.ones_like(ul), ul])
    coef, *_ = np.linalg.lstsq(X, du, rcond=None)
    b = float(coef[1])
    if b >= 0:
        return float("inf")
    return float(-np.log(2.0) / np.log1p(b))


def hedge_ratio_report(y, x, window: int = 60, tau: float = 0.10,
                       q_scale: float = 1e-5) -> dict:
    """Run the estimation ladder on one pair and return a comparison dict —
    the 'which beta should I trade?' one-stop. Instrument-based rung 5 is
    excluded (needs a user-supplied instrument)."""
    ols = ols_hedge_ratio(y, x)
    roll = rolling_ols(y, x, window=window)
    kf = KalmanHedgeRatio(q_scale=q_scale).fit(y, x)
    qlo = quantile_hedge_ratio(y, x, tau=tau)
    qmed = quantile_hedge_ratio(y, x, tau=0.5)
    qhi = quantile_hedge_ratio(y, x, tau=1.0 - tau)
    tls = tls_hedge_ratio(y, x)
    return {
        "ols": {"alpha": ols.alpha, "beta": ols.beta, "r2": ols.r2,
                 "beta_se": ols.beta_se, "engle_granger": ols.engle_granger},
        "rolling_ols_last": {"alpha": float(roll["alpha"][-1]),
                              "beta": float(roll["beta"][-1]), "window": window},
        "kalman_last": {"alpha": float(kf["alpha"][-1]),
                         "beta": float(kf["beta"][-1]), "q_scale": q_scale},
        "quantile": {f"tau={tau:g}": qlo, "tau=0.5": qmed,
                      f"tau={1-tau:g}": qhi},
        "tls": tls,
        "spread_half_life_bars": half_life(ols.residuals),
        "beta_dispersion_note": (
            "If these betas disagree materially, the disagreement IS the "
            "finding: the pair's hedge is regime-dependent (statistical-"
            "arbitrage.md §3)."
        ),
    }
