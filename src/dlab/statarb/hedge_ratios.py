"""Hedge-ratio estimation ladder — pulled forward from Phase 3.5 by request
(DESIGN.md sign-off note, 2026-07-14).

Purpose: estimate the hedge ratio beta (units of x that neutralize one unit of y) for a pair of
series, from static to time-varying to tail-specific estimators, so that the disagreement between
rungs can itself be read as a diagnostic (docs/statistical-arbitrage.md §3):

  rung 1    ols_hedge_ratio        static OLS on LEVELS (super-consistency
                                   under cointegration) + Engle-Granger test
  rung 1.5  rolling_ols            trailing-window OLS (point-in-time; beta[t]
                                   includes bar t, so signal on beta[t-1])
  rung 2/3  KalmanHedgeRatio       random-walk [alpha_t, beta_t]; FILTERED and
                                   ONE-STEP-PREDICTED estimates only, from a
                                   point-in-time burn-in (smoothed betas leak
                                   the future into backtests, by construction)
  rung 4    quantile_hedge_ratio   pinball-loss LP (sparse): hedge the tail
                                   regime, not the average regime
  EIV       tls_hedge_ratio        total least squares (Deming, delta=1) —
                                   the errors-in-variables fix
  rung 5    iv_2sls                instrumental variables (user supplies the
                                   instrument; first-stage F reported)
  extras    half_life              AR(1)/OU mean-reversion speed of a spread
            hedge_ratio_report     run the ladder, return a comparison dict

Key equations:
  OLS       y_t = alpha + beta x_t + u_t;  Engle-Granger = ADF on u_hat (no constant).
  Kalman    theta_t = [alpha_t, beta_t]' = theta_{t-1} + w_t,  w ~ N(0, Q);
            y_t = H_t theta_t + e_t,  H_t = [1, x_t],  e ~ N(0, R).
            predict  theta_{t|t-1} = theta_{t-1|t-1},  P_{t|t-1} = P_{t-1|t-1} + Q
            innov.   v_t = y_t - H_t theta_{t|t-1},  S_t = H_t P_{t|t-1} H_t' + R
            update   K_t = P_{t|t-1} H_t' / S_t,  theta_{t|t} = theta_{t|t-1} + K_t v_t,
                     P_{t|t} = (I - K_t H_t) P_{t|t-1} (I - K_t H_t)' + R K_t K_t'  (Joseph form)
  quantile  min_{alpha,beta} sum_t rho_tau(y_t - alpha - beta x_t),
            rho_tau(u) = u (tau - 1[u < 0]),
            as the LP  min tau 1'u+ + (1-tau) 1'u-  s.t.  alpha + beta x + u+ - u- = y,  u+-, >= 0.
  TLS       beta = (s_yy - s_xx + sqrt((s_yy - s_xx)^2 + 4 s_xy^2)) / (2 s_xy).
  half-life HL = -ln 2 / ln b_AR  from  u_t = a + b_AR u_{t-1} + e_t  (b_AR = 1 + b of the legacy
            du_t = a + b u_{t-1} + e_t); +inf for b_AR >= 1, NaN for b_AR <= 0 (Phase 8 SA1).

Units: inputs are levels (prices or log prices) of y and x on a common bar grid. alpha is in y
units; beta in y units per x unit (shares of x per share of y when both are prices); R and the
innovation variances in squared y units; time indices and half-lives in bars of the input
frequency. Every output is a P-measure (historical, real-world) estimate.

Point-in-time (docs/conventions.md §7): the time-series outputs (rolling_ols, KalmanHedgeRatio) use
only data at times <= t for the value reported at t. Both carry a same-bar caveat: rolling_ols
beta[t] and the filtered Kalman beta[t] are fitted with y_t itself, so they are the hedge to HOLD
from bar t on, and a bar-t spread built from them is in-sample. Build bar-t signals from rolling
beta[t-1] or from the Kalman one-step-predicted state (beta_pred[t], spread_pred[t],
zscore_pred[t]). KalmanHedgeRatio estimates its initial state and R from a burn-in window
[0, n_init) and reports NaN there; n_init is a fixed integer, so appending data never changes
earlier outputs. The legacy full-sample initialization is available only under the explicit flag
lookahead="full_sample" (a labelled non-paper diagnostic mode) and is labelled in the output.
The static rungs (OLS, quantile, TLS, 2SLS, hedge_ratio_report's full-sample fits) are in-sample
descriptive estimates by definition; do not feed them into a backtest without re-estimating them on
a trailing window.

Input policy: mismatched lengths, bad configuration, inf anywhere, NaN inside the Kalman burn-in
window (or anywhere under lookahead="full_sample"), a degenerate burn-in R (flat y) and NaN in
quantile_hedge_ratio raise ValueError. A NaN in y or x after the Kalman burn-in is a missing
observation (predict-only step, flagged in ``missing`` / ``n_missing``).

Sources: docs/statistical-arbitrage.md §3-4; specs/SPEC_DERIVATIVES_LAB.md §3.11 and §6.11 (Kalman
recursions, filtered-only default); specs/COMPONENT_CATALOG.md MS.C33; specs/ERRATA.md MS-24 (gain
depends on (Q/R, P0/R)); IMPLEMENTATION_PLAN.md §1.2 (Kalman look-ahead and same-bar leakage; dense
quantile LP) and Phase 1 (TR-P1-04); Koenker & Bassett (1978) for the quantile LP; Harvey (1989) and
Durbin & Koopman (2012, ch. 4, including missing observations) for the Kalman recursions;
MacKinnon (1991) for the EG critical values. Phase 8 interface contract §0.3 SA1, §6.1, §6.2
(SA-G10 - SA-G12) for the EC7 re-routing.

Limitations:
  - Engle-Granger uses MacKinnon asymptotic critical values (N = 2) and a fixed ADF lag.
  - Kalman: Q/R is a fixed knob (q_scale) — no MLE / prediction-error tuning yet (spec §6.11); no
    smoother (the spec's allow_lookahead smoothed output is not implemented). The burn-in R is
    0.5 Var(dy - beta0 dx), which is the measurement-noise variance only if the spread is white; for
    an AR(1) spread with coefficient phi it equals sigma^2 / (1 + phi), well below the spread's
    level variance — pass R= to override. A flat (stale / forward-filled) y over the burn-in gives
    R_hat = 0 and fit() raises rather than mis-scaling innovation_var and zscore_pred by
    sqrt(R_true / 1e-12) ~ 1e6; pass R= explicitly in that case. The first n_init outputs are NaN by
    design; the burn-in itself must be complete (no missing-data handling inside it).
  - Kalman units of x: Q = diag(q_scale) R and P0 = p0_scale R I put R (y^2 units) on the beta
    entries, whose natural units are (y/x)^2, so q_scale[1] and p0_scale are NOT unit-free.
    Re-quoting x (cents vs dollars, x / 1000) changes the beta path and the gain path, and changes
    zscore_pred by orders of magnitude (measured: mean |zscore_pred| 0.82 / 2.70 / 0.001 for x,
    x / 1e3, x * 1e3 on one pair; an equivariant filter would give identical numbers). Scale x
    to O(1) moves per bar (e.g. divide by a burn-in std of dx; demeaning by a trailing mean also
    eases the level ridge) or tune q_scale[1] and p0_scale for the units in use.
  - Level ridge: when x's level dwarfs its variation, alpha and beta*x are weakly identified
    pointwise (see KalmanHedgeRatio).
  - rolling_ols windows containing NaN return NaN and +/-inf raises; ols_hedge_ratio raises on NaN / inf
    (econometrics.ols); tls/2SLS do not validate finiteness.
  - Phase 8 EC7 (contract SA1): ols_hedge_ratio and rolling_ols delegate to dlab.econometrics.ols /
    rolling_ols (lazy imports); not bit-identical: values agree with the legacy lstsq within the contract
    SA-G10 / SA-G11 bounds (rtol 1e-12 plus atol 1e-13 max|y|); ols_hedge_ratio centres y and x before the
    QR, so its alpha / beta are closer to exact arithmetic than the legacy values (review R2-4); half_life
    classifies with the shared AR(1) slope of statarb.cointegration and evaluates ln(b_AR) as log1p of the
    centred Delta-slope.
  - Quantile: one tau per call (no default 5-tau profile yet); when tau*n is an integer the optimum
    can be a non-unique face and the returned vertex is solver-dependent.

numpy/scipy only (quantile regression via scipy.optimize.linprog with HiGHS on a scipy.sparse
constraint matrix). Estimation utilities use pandas-free numpy arrays exclusively.
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy import stats
from scipy.optimize import linprog

# MacKinnon (1991) asymptotic critical values for the Engle-Granger residual
# ADF (Table 1, N=2 variables, constant in the cointegrating regression;
# beta_inf -3.9001 / -3.3377 / -3.0462 rounded to 2 dp; ERRATA MS stale-claims
# clarification). Approximate — the finite-sample MacKinnon (2010) values are
# reported alongside as "critical_values_finite" (Phase 6).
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


def _pair_arrays(y, x, name_y: str = "y", name_x: str = "x") -> tuple[np.ndarray, np.ndarray]:
    """y, x as raveled float64 arrays (bools refused with a ValueError naming the argument)."""
    out = []
    for v, name in ((y, name_y), (x, name_x)):
        a = np.asarray(v)
        if a.dtype.kind == "b":
            raise ValueError(f"{name} must be numeric: bool input is refused (pass 0.0 / 1.0 floats)")
        try:
            out.append(np.asarray(a, dtype=float).ravel())
        except (TypeError, ValueError):
            raise ValueError(f"{name} must be real-numeric, got {type(v).__name__}") from None
    return out[0], out[1]


def ols_hedge_ratio(y, x, cointegration_test: bool = True, adf_lags: int = 1) -> OLSResult:
    """Static OLS of y on x (levels). Under cointegration the beta is
    super-consistent (converges at rate T); the residual is the spread.

    The fit is ``dlab.econometrics.ols(y, x, add_constant=True)`` (Phase 8 EC7, contract SA1: one OLS of the
    P-measure side; pivoted QR). alpha, beta, residuals, r2 (centred) and beta_se (the classical SE
    sqrt(s^2 [(X'X)^-1]_11), s^2 = SSR/(n - 2)) agree with the Phase 1-7 SVD least-squares arithmetic within the
    contract §6.2 SA-G10 bounds (rtol 1e-12 with atol 1e-13 max|y|; not bit-identical). y and x are centred before
    the QR and alpha = ybar - beta xbar is recovered (review R2-4): against exact rational arithmetic beta is
    accurate to ~1e-15 relative and alpha to a few eps (|ybar| + |beta xbar|), more accurate than the legacy
    SVD least squares on level data (the uncentred QR missed alpha by 2.5e-11 relative at level 2000). Behaviour changes (CHANGELOG v0.9.0): NaN in y or x
    raises (the legacy code returned beta = NaN), +/-inf raises, a constant x raises naming x (the legacy code
    returned a min-norm beta with an inf / NaN beta_se), bools are refused. The length rule (equal lengths,
    >= 8) and the Engle-Granger delegation (``_engle_granger`` on the residuals) are unchanged."""
    from ..econometrics import regression as _reg   # statarb -> econometrics (EC7), lazy; never the reverse

    y, x = _pair_arrays(y, x)
    if y.size != x.size or y.size < 8:
        raise ValueError("y and x must be equal-length arrays, length >= 8")
    finite_x = x[np.isfinite(x)]
    if finite_x.size == x.size and float(np.ptp(x)) == 0.0:
        raise ValueError("x is constant: the hedge ratio beta is not identified (pass a non-constant x)")
    # centre both series before the QR (review R2-4): on level data (x around 1e3 .. 1e5) the uncentred design
    # loses digits in alpha; the slope, residuals, r2 and the slope SE are invariant to the shift and
    # alpha = ybar - beta xbar (+ the fitted intercept of the centred fit, zero up to rounding)
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        _reg.ols(y, x, add_constant=True, names=("x",))   # raises naming y / x (NaN, +/-inf)
    xm, ym = float(x.mean()), float(y.mean())
    fit = _reg.ols(y - ym, x - xm, add_constant=True, names=("x",))
    beta = float(fit.params[1])
    alpha = float(ym - beta * xm + float(fit.params[0]))
    resid = np.array(fit.resid, dtype=float)              # a plain writable array, as before
    beta_se = float(fit.bse[1])
    eg = _engle_granger(resid, lags=adf_lags) if cointegration_test else {}
    return OLSResult(alpha, beta, resid, float(fit.r2), beta_se, eg)


def _engle_granger(resid: np.ndarray, lags: int = 1) -> dict:
    """ADF on cointegrating residuals: du_t = rho * u_{t-1} + sum g_i du_{t-i}
    (no constant — residuals are mean-zero by construction). Compare the
    t-stat on rho to MacKinnon Engle-Granger critical values (N=2, constant
    in the first stage).

    The regression is the shared ADF kernel of dlab.econometrics
    (``timeseries_tests._adf_regression(u, regression="n", lags=lags)``; Phase 6
    contract EC7: one ADF implementation, statarb -> econometrics). The legacy
    keys and values are unchanged: adf_stat (bit-identical to the Phase 5 code),
    critical_values (the asymptotic MacKinnon (1991) _EG_CRIT), cointegrated_5pct
    (still adf_stat < _EG_CRIT["5%"]), lags, note. Two keys are ADDITIVE:
    pvalue (MacKinnon 1994 response surface, N=2, constant; NaN when adf_stat is
    not finite) and critical_values_finite (MacKinnon 2010, N=2, constant, at
    T = len(resid) - 1, the statsmodels coint convention). A rank-deficient
    design (e.g. a constant residual) raises ValueError.
    """
    from ..econometrics import timeseries_tests as _ts   # statarb -> econometrics (EC7), never the reverse

    u = np.asarray(resid, dtype=float).ravel()
    fit = _ts._adf_regression(u, regression="n", lags=lags)
    t_rho = fit.stat
    pvalue = (_ts.mackinnon_pvalue(t_rho, regression="c", n_vars=2)
              if np.isfinite(t_rho) else float("nan"))
    return {
        "adf_stat": t_rho,
        "critical_values": dict(_EG_CRIT),
        "cointegrated_5pct": bool(t_rho < _EG_CRIT["5%"]),
        "lags": lags,
        "note": "MacKinnon asymptotic approximations, N=2, constant in stage-1",
        "pvalue": pvalue,
        "critical_values_finite": dict(_ts.mackinnon_crit(regression="c", n_vars=2, nobs=u.size - 1)),
    }


# ---------------------------------------------------------------------------
# rung 1.5: rolling OLS
# ---------------------------------------------------------------------------

def rolling_ols(y, x, window: int = 60):
    """Rolling-window OLS betas/alphas. Returns dict of arrays aligned to the
    input's tail (first window-1 entries are NaN).

    alpha[t], beta[t] are fitted on the trailing window [t - window + 1, t], which INCLUDES bar t:
    they use only data <= t (point-in-time) and are the hedge to hold from bar t on, but a bar-t
    spread y_t - alpha[t] - beta[t] x_t is in-sample (same-bar leakage, the same caveat as the
    filtered Kalman beta). For a bar-t trading signal use the previous fit, alpha[t-1] and
    beta[t-1] (window [t - window, t - 1]).

    The fit is ``dlab.econometrics.rolling_ols(y, x, window=window)`` (Phase 8 EC7, contract SA1): per-window
    centred moments in a fixed order, so every output depends only on its own window (a future perturbation
    leaves earlier outputs bit-identical). Values agree with the Phase 1-7 loop to atol 1e-13 (max|y| +
    |beta| max|x|) + rtol 1e-10 (contract §6.2 SA-G11; not bit-identical). A window containing a NaN, or whose x
    is constant, gives NaN (as before); +/-inf in y or x now raises ValueError (the legacy loop returned NaN
    windows). The dict keeps "alpha", "beta", "window" and gains the additive keys "se_beta" (classical slope SE,
    units of y per unit of x) and "n_obs" (valid pairs per window); all arrays are plain writable copies."""
    from ..econometrics import regression as _reg   # statarb -> econometrics (EC7), lazy; never the reverse

    y, x = _pair_arrays(y, x)
    n = y.size
    if window < 8 or window > n:
        raise ValueError("need 8 <= window <= len(y)")
    if x.size != n:
        raise ValueError(f"y and x must have equal length, got {n} and {x.size}")
    roll = _reg.rolling_ols(y, x, window=window)
    return {"alpha": np.array(roll.alpha, dtype=float), "beta": np.array(roll.beta, dtype=float),
            "window": window, "se_beta": np.array(roll.se_beta, dtype=float),
            "n_obs": np.array(roll.n_obs, dtype=float)}


# ---------------------------------------------------------------------------
# rung 2/3: Kalman filter (random-walk alpha, beta) — FILTERED ONLY
# ---------------------------------------------------------------------------

_KF_MIN_INIT = 8                       # same floor as ols_hedge_ratio / rolling_ols
_KF_DEFAULT_INIT = 60                   # default burn-in length (bars); fixed, never from len(y)
_KF_LOOKAHEAD_MODES = (None, "full_sample")
_KF_R_FLOOR = 1e-12                     # burn-in R below this (y^2 units) is degenerate -> raise
_KF_SIGNAL_NOTE = (
    "Signals on bar t: use spread_pred[t] = y_t - alpha_pred[t] - beta_pred[t] x_t (the "
    "innovation) and zscore_pred[t] = spread_pred[t] / sqrt(innovation_var[t]); both use the "
    "state predicted from data <= t-1. The filtered alpha[t], beta[t] already use y_t: they are "
    "the hedge to HOLD from bar t on (beta[t] == beta_pred[t+1]); a bar-t spread built from them "
    "equals (R / S_t) * innovation, mechanically shrunk toward 0 (same-bar leakage)."
)


def _diff_regression(y: np.ndarray, x: np.ndarray):
    """beta0 = sum(dx dy) / sum(dx^2) and R = 0.5 Var(dy - beta0 dx, ddof=1) on the given window.

    The regression of first differences is robust to a drifting beta and to the level ridge;
    Var(diff of white noise) = 2R. The caller guarantees finite data. Returns
    (beta0, R, beta0_identified, R_degenerate); R is the raw estimate (never floored) and
    R_degenerate is True when it is not a usable measurement variance (R < 1e-12 in y^2 units,
    e.g. y flat or exactly linear in x over the window, or non-finite after overflow).
    """
    dy, dx = np.diff(y), np.diff(x)
    vdx = float(dx @ dx)
    identified = bool(vdx > 0.0)
    b0 = float((dx @ dy) / vdx) if identified else 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        R = 0.5 * float(np.var(dy - b0 * dx, ddof=1))
    degenerate = not (np.isfinite(R) and R >= _KF_R_FLOOR)
    return b0, R, identified, degenerate


class KalmanHedgeRatio:
    """Time-varying hedge ratio via a linear-Gaussian state space, point-in-time by default:

        state:  [alpha_t, beta_t]' = [alpha_{t-1}, beta_{t-1}]' + w_t,  w_t ~ N(0, Q)
        obs:    y_t = alpha_t + beta_t x_t + e_t,                        e_t ~ N(0, R)

    with Q = diag(q_scale) * R and a diffuse prior P0 = p0_scale * R * I.

    Burn-in initialization (point-in-time; IMPLEMENTATION_PLAN Phase 1, TR-P1-04): the initial state
    and R are estimated from the first ``n_init`` observations ONLY —

        beta0  = sum(dx dy) / sum(dx^2)          (first differences on [0, n_init))
        R      = 0.5 * Var(dy - beta0 dx)        (Var of differenced white noise is 2R)
        alpha0 = mean(y[:n_init]) - beta0 * mean(x[:n_init])

    — and the filter runs from t = n_init on. Rows t < n_init of every per-bar output are NaN, so
    every reported value at t depends only on data at times <= t. ``n_init`` is a fixed integer
    (default 60 when omitted, minimum 8), never a function of the sample length, so appending data
    cannot change earlier outputs (fit(y[:m], x[:m]) reproduces the first m outputs of fit(y, x)).
    The burn-in must be complete: NaN inside [0, n_init) raises ValueError. If the burn-in R is
    degenerate (R_hat < 1e-12 in y^2 units — y flat, e.g. stale or forward-filled pre-listing
    quotes, or exactly linear in x over the window) fit() raises ValueError instead of flooring it:
    by MS-24 a floored R leaves the state paths intact but mis-scales innovation_var and
    zscore_pred by sqrt(R_true / R_floor) for the whole series. A user-supplied ``R`` replaces the
    burn-in R (alpha0, beta0 still come from the burn-in) and is the remedy for a degenerate
    burn-in; ``init["R_burn_in"]`` and ``init["R_burn_in_degenerate"]`` report the raw window
    estimate. The legacy initialization (beta0 and R from a regression over the FULL sample,
    alpha0 from the leading window [0, w) with w = max(8, min(60, n // 5)), filter from t = 0) uses
    future data; it is available only with ``lookahead="full_sample"`` — a labelled non-paper
    diagnostic mode for comparison, which takes no ``n_init`` (passing one raises ValueError),
    needs NaN-free data, and reports ``init["window"] = (0, n)``, ``init["alpha0_window"] =
    (0, w)``, ``lookahead="full_sample"``, ``point_in_time=False``, ``n_init=None``.

    Missing observations: a NaN in y_t or x_t after the burn-in is treated as missing (standard
    Kalman handling, Durbin & Koopman 2012 ch. 4): the step is prediction only — theta_{t|t} =
    theta_{t|t-1}, P_{t|t} = P_{t|t-1} = P_{t-1|t-1} + Q — so alpha[t], beta[t] equal
    alpha_pred[t], beta_pred[t], while innovations, innovation_var, spread_pred and zscore_pred
    are NaN at that bar; the filter continues with the next observed bar. ``missing`` (bool per
    bar) and ``n_missing`` report the gaps. inf is never a missing-data marker: inf anywhere
    raises ValueError.

    Filtered vs predicted (same-bar leakage): ``alpha``/``beta`` are the filtered
    theta_{t|t}, which use y_t. ``alpha_pred``/``beta_pred`` are the one-step-predicted
    theta_{t|t-1} (data <= t-1), and ``spread_pred`` (= ``innovations``) and ``zscore_pred``
    are the bar-t spread and its standardization built from them. Build bar-t trading signals from
    the predicted quantities; the filtered beta[t] is the hedge to hold from t on and equals
    beta_pred[t+1] (random-walk transition).

    Gain and tuning (ERRATA MS-24): the gain path K_t depends on (Q/R, P0/R), not on Q/R alone —
    the spec's "only Q/R matters" holds only when P0 is scaled by R (or diffuse). Here both Q and
    P0 are proportional to R, so the gain path depends only on (q_scale, p0_scale) and the x path,
    not on the level of R: on the same data, rescaling R (e.g. via the R= override) leaves alpha,
    beta, alpha_pred, beta_pred unchanged and rescales innovation_var by the same factor.
    q_scale is the smoothness knob (larger -> faster-adapting, noisier beta); it may be a scalar or
    a per-state pair (q_alpha, q_beta). p0_scale = 1e3 makes the prior diffuse (adapt fast after
    the burn-in) only relative to the units of x — see the next paragraph.

    Units caveat: Q and P0 are multiples of R, which is in y^2 units, but beta's variance is in
    (y/x)^2 units. q_scale[1] and p0_scale are therefore not unit-free and the filter is not
    equivariant to the units of x: re-quoting x as c * x changes the beta path (in original units)
    and the gain path, and S_t = H P H' + R contains x_t^2 P_beta, so zscore_pred changes scale
    (measured mean |zscore_pred| 0.82 / 2.70 / 0.001 for c = 1 / 1e-3 / 1e3 on one pair; large c
    makes beta over-adaptive and z ~ 0, small c makes it rigid and z large). Scale x so that its
    per-bar moves are O(1) (e.g. divide by a burn-in std of dx) before fitting, or tune q_scale[1]
    and p0_scale for the units in use; demeaning x by a trailing mean also eases the level ridge.

    Level ridge: when the regressor's LEVEL dwarfs its local variation (e.g. price levels ~200
    wiggling by ~1), alpha and beta*x are only weakly identified pointwise and Q = qI lets the split
    wander along the ridge alpha + beta*mean(x) ~ const even while the fit tracks y — pin the
    intercept with a tiny q_alpha (or demean x with a trailing mean) if you believe it stable.

    Only the FILTERED and PREDICTED paths are exposed: smoothed (two-sided) betas use future data
    and silently poison backtests. Outputs are P-measure estimates (``measure="P"``).

    Sources: specs/SPEC_DERIVATIVES_LAB.md §3.11, §6.11; specs/ERRATA.md MS-24; IMPLEMENTATION_PLAN
    §1.2 (Kalman look-ahead / same-bar leakage); docs/conventions.md §7; Harvey (1989) §3.2;
    Durbin & Koopman (2012) ch. 4 (missing observations).
    """

    def __init__(self, q_scale=1e-5, R: float | None = None, *, n_init: int | None = None,
                 p0_scale: float = 1e3, lookahead: str | None = None):
        qs = np.atleast_1d(np.asarray(q_scale, dtype=float)).ravel()
        if qs.size == 1:
            qs = np.repeat(qs, 2)
        if qs.size != 2 or not np.all(np.isfinite(qs)) or np.any(qs < 0):
            raise ValueError("q_scale must be a finite non-negative scalar or pair")
        if R is not None:
            R = _positive_float(R, "R")
        if isinstance(lookahead, (bool, np.bool_)) or lookahead not in _KF_LOOKAHEAD_MODES:
            raise ValueError(
                f"lookahead must be None (point-in-time) or 'full_sample', got {lookahead!r}")
        if lookahead is not None:
            if n_init is not None:
                raise ValueError(
                    "n_init is not used with lookahead='full_sample' (beta0 and R come from the "
                    "full sample, alpha0 from the legacy leading window); drop n_init or use the "
                    f"point-in-time default lookahead=None, got n_init={n_init!r}")
        else:
            if n_init is None:
                n_init = _KF_DEFAULT_INIT
            if isinstance(n_init, (bool, np.bool_)) or not isinstance(n_init, numbers.Integral):
                raise ValueError(f"n_init must be an integer, got {n_init!r}")
            if int(n_init) < _KF_MIN_INIT:
                raise ValueError(f"n_init must be >= {_KF_MIN_INIT}, got {n_init!r}")
            n_init = int(n_init)
        self.q_scale = qs
        self.R = R
        self.n_init = n_init                   # None under lookahead='full_sample'
        self.p0_scale = _positive_float(p0_scale, "p0_scale")
        self.lookahead = lookahead
        self.state = None
        self.P = None

    def fit(self, y, x) -> dict:
        """Run the filter on equal-length level series y, x. See the class docstring for keys."""
        y = np.asarray(y, dtype=float).ravel()
        x = np.asarray(x, dtype=float).ravel()
        n = y.size
        if x.size != n:
            raise ValueError(f"y and x must have equal length, got {n} and {x.size}")
        if np.any(np.isinf(y)) or np.any(np.isinf(x)):
            raise ValueError("y and x must not contain inf (use NaN to mark a missing observation)")
        point_in_time = self.lookahead is None
        if point_in_time:
            if n <= self.n_init:
                raise ValueError(
                    f"n_init={self.n_init} must be < len(y)={n}: the filter needs at least one "
                    "observation after the burn-in")
            start = self.n_init
            yb, xb = y[:start], x[:start]
            if np.any(np.isnan(yb)) or np.any(np.isnan(xb)):
                raise ValueError(
                    f"the burn-in window [0, {start}) contains NaN: the initial state and R need "
                    "complete data there (missing observations are handled only after the "
                    "burn-in); drop or fill the leading gap, or move the series start")
            b0, R_hat, identified, degenerate = _diff_regression(yb, xb)
            a0 = float(yb.mean() - b0 * xb.mean())
            init_window = alpha0_window = (0, start)
        else:  # lookahead == "full_sample": the legacy initialization, uses future data
            if n < _KF_MIN_INIT:
                raise ValueError(f"need len(y) >= {_KF_MIN_INIT}, got {n}")
            if np.any(np.isnan(y)) or np.any(np.isnan(x)):
                raise ValueError(
                    "lookahead='full_sample' initializes on the whole sample, which contains NaN; "
                    "drop missing observations or use the point-in-time default")
            start = 0
            b0, R_hat, identified, degenerate = _diff_regression(y, x)
            w = max(8, min(60, n // 5))
            a0 = float(y[:w].mean() - b0 * x[:w].mean())
            init_window, alpha0_window = (0, n), (0, w)
        if self.R is None and degenerate:
            raise ValueError(
                f"burn-in R estimate is degenerate (R_hat = {R_hat!r} over [{init_window[0]}, "
                f"{init_window[1]}), threshold {_KF_R_FLOOR:g} in y^2 units): y is flat or exactly "
                "linear in x there, so innovation_var and zscore_pred would be mis-scaled for the "
                "whole series; pass an explicit R= (measurement-noise variance in y^2 units) or "
                "choose an n_init / series start whose burn-in has live prices")
        R = self.R if self.R is not None else R_hat
        q0, q1 = (float(v) * R for v in self.q_scale)
        # a NaN in y or x after the burn-in is a missing observation: predict only, no update
        missing = np.isnan(y) | np.isnan(x)
        # 2x2 symmetric covariance kept as scalars (p00, p01, p11) for speed and exact symmetry
        a, b = a0, b0
        p00 = p11 = self.p0_scale * R
        p01 = 0.0
        alpha_f = np.full(n, np.nan)
        beta_f = np.full(n, np.nan)
        alpha_p = np.full(n, np.nan)
        beta_p = np.full(n, np.nan)
        innov = np.full(n, np.nan)
        innov_var = np.full(n, np.nan)
        for t in range(start, n):
            p00 += q0                                 # predict (F = I)
            p11 += q1
            alpha_p[t], beta_p[t] = a, b
            if missing[t]:                            # no observation: theta_{t|t} = theta_{t|t-1},
                alpha_f[t], beta_f[t] = a, b          # P_{t|t} = P_{t|t-1}; innovation stays NaN
                continue
            xt = float(x[t])
            h0 = p00 + p01 * xt                       # P H'
            h1 = p01 + p11 * xt
            S_t = h0 + h1 * xt + R                    # innovation variance
            k0, k1 = h0 / S_t, h1 / S_t               # gain
            v_t = float(y[t]) - (a + b * xt)          # innovation = predicted spread
            a += k0 * v_t
            b += k1 * v_t
            # Joseph form P <- (I - K H) P (I - K H)' + R K K' (keeps P symmetric PSD)
            m00, m01, m10, m11 = 1.0 - k0, -k0 * xt, -k1, 1.0 - k1 * xt
            c00 = m00 * p00 + m01 * p01
            c01 = m00 * p01 + m01 * p11
            c10 = m10 * p00 + m11 * p01
            c11 = m10 * p01 + m11 * p11
            p00, p01, p11 = (c00 * m00 + c01 * m01 + R * k0 * k0,
                             c00 * m10 + c01 * m11 + R * k0 * k1,
                             c10 * m10 + c11 * m11 + R * k1 * k1)
            alpha_f[t], beta_f[t] = a, b
            innov[t], innov_var[t] = v_t, S_t
        m = np.array([a, b])
        P = np.array([[p00, p01], [p01, p11]])
        self.state, self.P = m, P
        with np.errstate(invalid="ignore", divide="ignore"):
            zscore = innov / np.sqrt(innov_var)
        return {
            "alpha": alpha_f,                 # filtered alpha_{t|t} (uses y_t)
            "beta": beta_f,                   # filtered beta_{t|t}  (uses y_t)
            "alpha_pred": alpha_p,            # one-step predicted alpha_{t|t-1} (data <= t-1)
            "beta_pred": beta_p,              # one-step predicted beta_{t|t-1}  (data <= t-1)
            "innovations": innov,             # v_t = y_t - alpha_pred_t - beta_pred_t x_t
            "innovation_var": innov_var,      # S_t = Var(y_t | data <= t-1, x_t)
            "spread_pred": innov.copy(),      # same values as innovations, signal-facing name
            "zscore_pred": zscore,            # v_t / sqrt(S_t)
            "R": R,
            "q_scale": tuple(float(v) for v in self.q_scale),
            "p0_scale": self.p0_scale,
            "n_init": self.n_init,            # None under lookahead='full_sample'
            "first_valid": start,
            "missing": missing,               # bars (after the burn-in) with NaN y or x
            "n_missing": int(missing.sum()),
            "init": {
                "alpha0": a0, "beta0": b0, "R": R,
                "R_source": "user" if self.R is not None else "burn-in",
                "window": init_window,         # beta0 and R estimation window
                "alpha0_window": alpha0_window,
                "beta0_identified": identified,  # False: x constant in the window, beta0 := 0
                "R_burn_in": R_hat,            # raw window estimate (before any user override)
                # True only with a user R (otherwise fit raises): the window estimate was unusable
                "R_burn_in_degenerate": bool(degenerate),
            },
            "lookahead": self.lookahead,
            "point_in_time": point_in_time,
            "measure": "P",
            "signal_note": _KF_SIGNAL_NOTE,
            "final_state": m.copy(),
            "final_P": P.copy(),
        }


def _positive_float(v, name: str) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite positive number, got {v!r}") from None
    if not (np.isfinite(f) and f > 0.0):
        raise ValueError(f"{name} must be a finite positive number, got {v!r}")
    return f


# ---------------------------------------------------------------------------
# rung 4: quantile regression (pinball-loss LP)
# ---------------------------------------------------------------------------

_QR_METHODS = ("highs-ipm", "highs-ds", "highs")


def _scalar_tau(tau) -> float:
    """tau as a Python float: a real scalar or any size-1 array-like (e.g. np.array([0.3]));
    anything else raises ValueError (never TypeError or a numpy DeprecationWarning)."""
    if tau is None or isinstance(tau, (bool, np.bool_)):
        raise ValueError(f"tau must be a real number in (0, 1), got {tau!r}")
    try:
        arr = np.asarray(tau, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"tau must be a real number in (0, 1), got {tau!r}") from None
    if arr.size != 1:
        raise ValueError(f"tau must be a scalar (or a size-1 array), got shape {arr.shape}")
    return float(arr.reshape(-1)[0])


def quantile_hedge_ratio(y, x, tau: float = 0.5, *, method: str = "highs-ipm"):
    """Quantile regression of y on x at quantile tau via LP (Koenker & Bassett 1978):

        min  sum tau*u+ + (1-tau)*u-
        s.t. alpha + beta x_t + u+_t - u-_t = y_t,  u+, u- >= 0

    tau=0.5 is LAD (median) regression; tau in the tails hedges the regime
    where hedges actually get tested (statistical-arbitrage.md §3, rung 4).

    The n x (2 + 2n) equality matrix [1, x, I, -I] is built as a scipy.sparse CSC matrix with 4n
    stored entries (O(n) memory; the former dense build needed 8 n (2 + 2n) bytes, 6.4 GB at
    n = 20000). ``method`` is the HiGHS algorithm passed to scipy.optimize.linprog: the default
    "highs-ipm" (interior point + crossover, so the result is still an LP vertex) solves
    n = 20000 in a few seconds (0.6 s unloaded to ~5 s under load, measured; n = 100000 takes
    ~25 s); "highs-ds" (dual simplex) and "highs" (HiGHS' choice) give the same optimum and are
    much slower at large n (12-60 s at n = 20000). ``tau`` is a real scalar or a size-1
    array-like. Raises ValueError for a non-scalar or non-numeric tau, tau outside (0, 1),
    mismatched or too-short inputs, non-finite data, or a constant x (beta not identified), and
    RuntimeError if the LP solver fails. ``pinball_loss`` is the mean loss per observation.
    """
    tau = _scalar_tau(tau)
    if not 0.0 < tau < 1.0:
        raise ValueError(f"tau in (0, 1) required, got {tau!r}")
    if method not in _QR_METHODS:
        raise ValueError(f"method must be one of {_QR_METHODS}, got {method!r}")
    y = np.asarray(y, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    n = y.size
    if x.size != n:
        raise ValueError(f"y and x must have equal length, got {n} and {x.size}")
    if n < 2:
        raise ValueError("need at least 2 observations")
    if not (np.all(np.isfinite(y)) and np.all(np.isfinite(x))):
        raise ValueError("y and x must be finite (drop missing observations first)")
    if float(np.ptp(x)) == 0.0:
        raise ValueError("x is constant: the quantile slope beta is not identified")
    # variables: [alpha, beta, u+ (n), u- (n)]
    c = np.concatenate([[0.0, 0.0], np.full(n, tau), np.full(n, 1.0 - tau)])
    i = np.arange(n)
    rows = np.concatenate([i, i, i, i])
    cols = np.concatenate([np.zeros(n, dtype=np.intp), np.ones(n, dtype=np.intp),
                           2 + i, 2 + n + i])
    data = np.concatenate([np.ones(n), x, np.ones(n), -np.ones(n)])
    A_eq = sparse.csc_matrix((data, (rows, cols)), shape=(n, 2 + 2 * n))
    bounds = np.zeros((2 + 2 * n, 2))
    bounds[:, 1] = np.inf
    bounds[:2, 0] = -np.inf
    res = linprog(c, A_eq=A_eq, b_eq=y, bounds=bounds, method=method)
    if not res.success:
        raise RuntimeError(f"quantile LP failed: {res.message}")
    alpha, beta = float(res.x[0]), float(res.x[1])
    return {"alpha": alpha, "beta": beta, "tau": tau,
            "pinball_loss": float(res.fun) / n, "method": method, "measure": "P"}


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
    u_t = a + b_AR u_{t-1} + e  ->  HL = -ln 2 / ln b_AR  (b_AR = 1 + b of du_t = a + b u_{t-1} + e).

    Phase 8 SA1 fix: b_AR is the least-squares AR(1) slope computed as ``statarb.cointegration.ou_from_ar1``
    computes it (the shared ``_ar1_fit``), then mapped here:
      b_AR >= 1      -> +inf (unchanged: a non-mean-reverting spread has no half-life);
      b_AR <= 0      -> NaN, no RuntimeWarning (the legacy code warned for b_AR < 0 and returned a plausible
                        0.0 at b_AR = 0: an oscillating spread has no OU half-life);
      0 < b_AR < 1   -> -ln 2 / ln b_AR, ln b_AR = log1p(centred Delta-slope) (unchanged up to rounding).
    A constant spread (slope undefined) gives NaN. The spread must be finite with >= 3 points (ValueError)."""
    from .cointegration import _ar1_fit           # the one AR(1) fit of statarb (SA1)

    u = np.asarray(spread, dtype=float).ravel()
    if u.size < 3 or not np.all(np.isfinite(u)):
        raise ValueError("spread must be a finite series of length >= 3")
    b = float(_ar1_fit(u, 0)["b"][0])
    if b >= 1.0:
        return float("inf")
    if not b > 0.0:                                   # b <= 0 or NaN (constant spread)
        return float("nan")
    # ln b_AR as log1p of the centred Delta-slope b_AR - 1 (review R2-4: log(b_AR) loses ~eps/(1 - b_AR)
    # relative on slow spreads; the legacy code used log1p of the Delta-slope)
    lag = u[:-1] - u[:-1].mean()
    du = np.diff(u)
    bd = float(np.dot(lag, du - du.mean()) / np.dot(lag, lag))
    if -1.0 < bd < 0.0:
        return float(-math.log(2.0) / math.log1p(bd))
    return float(-math.log(2.0) / math.log(b))


def hedge_ratio_report(y, x, window: int = 60, tau: float = 0.10,
                       q_scale: float = 1e-5, n_init: int = 60) -> dict:
    """Run the estimation ladder on one pair and return a comparison dict —
    the 'which beta should I trade?' one-stop. Instrument-based rung 5 is
    excluded (needs a user-supplied instrument). The Kalman rung is the
    point-in-time filter with an ``n_init``-bar burn-in (needs len(y) > n_init);
    ``kalman_last`` is its filtered state at the last bar, i.e. the hedge to hold
    for the next bar. The static rungs are full-sample (in-sample) fits."""
    ols = ols_hedge_ratio(y, x)
    roll = rolling_ols(y, x, window=window)
    kf = KalmanHedgeRatio(q_scale=q_scale, n_init=n_init).fit(y, x)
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
                         "beta": float(kf["beta"][-1]), "q_scale": q_scale,
                         "n_init": kf["n_init"], "point_in_time": kf["point_in_time"]},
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
