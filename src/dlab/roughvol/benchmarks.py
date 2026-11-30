"""AR (Yule-Walker) and HAR benchmarks for the RFSV horse race [M] (spec §3.7, §6.6; catalog RV.C05).

Purpose
    Gatheral, Jaisson and Rosenbaum (2014, §5) compare the RFSV kernel forecast with AR(5), AR(10) and HAR on log
    realized variance (Table 5.1) and on realized variance itself (Table 5.2). This module fits those benchmarks
    (``fit_ar``, ``fit_har``), forecasts from a fit (``forecast_ar``, ``forecast_har``), and wraps them as
    ``volforecast.base.Forecaster`` objects (``ARForecaster``, ``HARForecaster``) that ``roughvol.evaluate.backtest``
    and ``volforecast.evaluation.rolling_origin`` drive on a rolling window.

    ``fit_ar``          AR(p) by Yule-Walker (``econometrics.timeseries_tests.yule_walker``) or direct OLS
    ``forecast_ar``     the h-step path from an ``ARFit``
    ``har_regressors``  the HAR regressor rows (spec-literal or Corsi; additive helper)
    ``fit_har``         direct per-horizon HAR regressions (``econometrics.regression.ols``)
    ``forecast_har``    the h-step path from a ``HARFit`` (additive helper)
    ``ARForecaster``    ids ``ar{p}`` / ``ar{p}-ols`` (+ ``-var`` in variance space)
    ``HARForecaster``   ids ``har`` / ``har-corsi`` (+ ``-var``)

Equations (spec §3.7, contract RF8, VF6; y = log RV in log space, y = RV in variance space)
    AR(p), p lags (ERRATA RV-06: the spec's Σ_{i=0..p} would be p + 1 lags):
        "iterated_yw" (default; Table 5.1 / 5.2 replication): φ_1..φ_p by Levinson-Durbin on the biased
            autocovariances of the demeaned series, μ = ȳ; ŷ_{t+h} − μ = Σ_i φ_i (ŷ_{t+h−i} − μ) with ŷ_s = y_s for
            s ≤ t; equivalently ŷ_{t+h} = K_0^h + Σ_{i=0}^{p−1} C_i^h y_{t−i} (the spec form; ``ARFit.coef``).
            h-step error variance σ²Σ_{i<h}ψ_i², ψ the MA(∞) weights of φ, σ² the YW innovation variance.
        "direct_ols": for each h, OLS of y_{s+h} on (1, y_s, …, y_{s−p+1}); error variance = SSR/(n_h − p − 1).
    HAR (direct per-horizon OLS of y_{s+h} on (1, d_s, w_s, m_s); error variance SSR/(n_h − 4)):
        "paper" (spec-literal, default): d_s = y_s, w_s = (1/5)Σ_{i=0..5} y_{s−i}, m_s = (1/20)Σ_{i=0..20} y_{s−i}
            (6 and 21 terms divided by 5 and 20);
        "corsi": w_s = (1/5)Σ_{i=0..4} y_{s−i}, m_s = (1/22)Σ_{i=0..21} y_{s−i}.
        With OLS the divisors only rescale C^h_5, C^h_20 (ERRATA RV-21): only the window lengths change forecasts.
    Log space (VF6): variance_h = E_t σ²_{t+h} = exp(m_h + v_h/2), m_h = ŷ_{t+h}, v_h the h-step error variance
    above; ``bias_correction=False`` gives exp(m_h) (``variance_rule`` "exp(m), biased low", flag
    ``jensen_uncorrected``). Variance space (``space="var"``): variance_h = ŷ_{t+h} (no log, no correction; a
    negative forecast is kept, and the evaluator turns a total ≤ 0 into NaN ``nonpositive_forecast``).

Forecasters (contract VF7, RF8)
    ``forecast(window, horizon, *, refit)`` reads ``window.require_rv()`` (P-labelled; zero RV raises naming ``rv``
    in log space). ``refit=True`` (or no fit yet) fits on the whole window; ``refit=False`` keeps the coefficients
    of the last refit (stale, VF7) and applies them to the current window's last observations. ``window`` (500 by
    default, spec §3.7 "500-day rolling estimation window") and ``refit_every`` (None: the evaluator's cadence; an
    int overrides it, VF7) are attributes the evaluator reads. ``roughvol.backtest`` refits at every origin
    (``refit_every=1``, spec §6.7). The per-origin direct regressions of the forecasters (HAR, AR ``direct_ols``)
    are solved for all horizons 1..H in one batched Householder QR (``numpy.linalg.qr`` on zero-padded stacks:
    zero rows do not change a least-squares solution) instead of H calls to ``econometrics.regression.ols``
    (1.5 ms per call measured, i.e. 90 s per backtest at H 20 and 3000 origins); ``fit_ar`` / ``fit_har`` use
    ``ols`` and a wiring test pins the two to rtol 1e-12. Likewise the forecasters' per-origin Yule-Walker refit
    (``_yw_window``) computes ``yule_walker``'s estimator (same mean and biased autocovariances, Levinson-Durbin on
    Python floats, the RF8 Toeplitz condition and warning rule) without its validation and result objects, and
    falls back to ``fit_ar`` for a constant window or a recursion breakdown; it equals ``fit_ar`` to rtol 1e-12
    (review R4-01: about 40 % less time per AR refit; ``fit_ar`` itself still calls
    ``econometrics.timeseries_tests.yule_walker``, contract §8.1).

Units
    y and forecasts: log of decimal² per session (log space) or decimal² per session (variance space); coefficients
    dimensionless except K_0 (units of y); error variances in squared units of y; horizons, windows and lags in
    sessions. Nothing is annualized.

Labels (contract §0.5)
    ``ARFit``, ``HARFit``: ``"P"`` (estimates on observed data). ``ForecastResult``: ``"P-forecast:<id>"`` with method
    ``"regression"``.

Validation
    ``y`` must be 1-D and finite (NaN / ±inf raise naming ``y``; contract RF11: missing days are dropped explicitly
    upstream). p, horizon and windows are ints ≥ 1 (bools refused); a window too short for the regressions raises
    naming ``y`` (functions) or ``window`` (forecaster construction). A Yule-Walker recursion that breaks down in
    rounding gives NaN coefficients with ``diagnostics["code"] = "acov_not_positive_definite"`` (never a raise on
    data), and the forecasters then return NaN with that code (VF7 (b)); a rank-deficient batched regression gives
    NaN with code ``"rank_deficient"``; an exp overflow NaN with code ``"overflow"``.

Sources: Phase 6 interface contract §0.3 RF8, RF9, RF11, VF6, VF7, §0.5, §8.1, §8.2 G28; SPEC_ROUGH_VOLATILITY §3.7,
    §6.6; specs/COMPONENT_CATALOG.md RV.C05; docs/papers/2014-gjr-volatility-is-rough.md §5; ERRATA RV-06, RV-11,
    RV-21.

Limitations
    * Yule-Walker coefficients are biased toward zero in short windows for persistent series (the biased
      autocovariance); this is the paper's (R ``stats::ar``, ``aic=FALSE``) estimator, kept for replication.
    * HAR and direct AR error variances are in-window residual variances of each horizon's regression; with
      overlapping targets (h > 1) they are consistent but not efficient.
    * The forecasters are stateful between refits (stale coefficients, VF7); a fit is always computed from the
      window passed, so no data after the origin can enter.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.snapshot import EMPTY
from ..core.result import validate_measure
from ..volforecast.base import ForecastInput, ForecastResult
from .forecast import _exp_checked, _flag, _freeze, _history, _int, _ro, _short

__all__ = [
    "AR_METHODS", "HAR_CONVENTIONS", "SPACES", "HAR_WINDOWS",
    "ARFit", "HARFit", "fit_ar", "forecast_ar", "har_regressors", "fit_har", "forecast_har",
    "ARForecaster", "HARForecaster",
]

#: AR estimation methods (contract RF8)
AR_METHODS: tuple[str, ...] = ("iterated_yw", "direct_ols")
#: HAR regressor conventions (contract RF8)
HAR_CONVENTIONS: tuple[str, ...] = ("paper", "corsi")
#: forecast spaces: log RV (Table 5.1, default) or RV (Table 5.2)
SPACES: tuple[str, ...] = ("log", "var")
#: (weekly terms, weekly divisor, monthly terms, monthly divisor) per convention (spec §3.7; ERRATA RV-21)
HAR_WINDOWS: Mapping[str, tuple[int, float, int, float]] = MappingProxyType({
    "paper": (6, 5.0, 21, 20.0), "corsi": (5, 5.0, 22, 22.0)})

_LOGNORMAL_RULE = "lognormal: exp(m + v/2)"
_BIASED_RULE = "exp(m), biased low"
_VAR_RULE = "variance space: direct forecast of RV (no log, no correction)"
_DEFAULT_WINDOW = 500

_AR_UNITS: Mapping[str, str] = MappingProxyType({
    "mean": "units of y (window mean; Yule-Walker demeaning)",
    "phi": "dimensionless (AR coefficients at lags 1..p)",
    "sigma2": "squared units of y (Yule-Walker innovation variance)",
    "coef": "row h-1: [K_0^h (units of y), C_0^h..C_{p-1}^h (dimensionless)] of y_hat_{t+h} = K_0 + sum C_i y_{t-i}",
    "err_var": "squared units of y (h-step forecast-error variance)",
    "nobs": "observations in y",
    "p": "lags (AR order)",
    "horizon": "sessions (largest forecast horizon fitted)",
})
_HAR_UNITS: Mapping[str, str] = MappingProxyType({
    "regressors": "units of y (columns daily, weekly, monthly; row j is series index first_index + j)",
    "coef": "row h-1: [K_0^h (units of y), C_0^h, C_5^h, C_20^h (dimensionless)]",
    "bse": "units of coef (classical OLS standard errors, per horizon)",
    "err_var": "squared units of y (in-window residual variance of the horizon-h regression)",
    "r2": "dimensionless",
    "nobs": "observations in y",
    "horizon": "sessions (largest forecast horizon fitted)",
    "windows": "sessions (weekly and monthly averaging windows)",
    "divisors": "dimensionless (divisors of the weekly and monthly regressors)",
    "first_index": "series index of the first regressor row",
})
_FR_UNITS = {
    "log": MappingProxyType({"params": "h = 1 coefficients: K0 in log of decimal^2 per session, C dimensionless"}),
    "var": MappingProxyType({"params": "h = 1 coefficients: K0 in decimal^2 per session, C dimensionless"}),
}


# --------------------------------------------------------------------------------------------- #
# validation helpers (private)
# --------------------------------------------------------------------------------------------- #
def _choice(x: Any, name: str, options: tuple[str, ...]) -> str:
    if not isinstance(x, str) or x not in options:
        raise ValueError(f"{name} must be one of {options}, got {_short(x)}")
    return x


def _series(y: Any) -> np.ndarray:
    try:
        return _history(y, "y")
    except ValueError as exc:
        msg = str(exc)
        raise ValueError(msg if msg.startswith("y") else f"y: {msg}") from None


# --------------------------------------------------------------------------------------------- #
# AR
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class ARFit:
    """An AR(p) fit (contract §8.1). Label ``"P"``.

    ``p`` lags (RV-06); ``method`` ("iterated_yw" | "direct_ols"); ``horizon`` (rows of ``coef``); ``nobs`` (length
    of y); ``mean``, ``phi`` (p,), ``sigma2`` (Yule-Walker; NaN for direct OLS); ``coef`` (horizon, p + 1) the
    horizon coefficients [K_0^h, C_0^h, …, C_{p−1}^h]; ``err_var`` (horizon,) the h-step error variances;
    ``yw_condition_warning`` (RF8: the Toeplitz autocovariance matrix is near singular or a reflection coefficient
    has |κ| ≥ 1 − 1e-6; always False for direct OLS); ``diagnostics``: condition_number, max_abs_pacf, pacf,
    yw_method, nobs_by_horizon (direct OLS), code (on a Yule-Walker breakdown). Arrays read-only.
    """

    p: int
    method: str
    horizon: int
    nobs: int
    mean: float
    phi: np.ndarray
    sigma2: float
    coef: np.ndarray
    err_var: np.ndarray
    yw_condition_warning: bool
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _AR_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        validate_measure(self.measure)


def _yw_coef(mean: float, phi: np.ndarray, horizon: int) -> np.ndarray:
    """Horizon coefficients of the iterated AR forecast: rows [K_0^h, C_0^h..C_{p−1}^h], h = 1..horizon.

    With the companion matrix A (first row φ, ones on the subdiagonal) and z_t = (y_t − μ, …, y_{t−p+1} − μ),
    ŷ_{t+h} − μ = e_1ᵀ A^h z_t, so C^h = e_1ᵀ A^h (the row recursion r_h = r_{h−1} A, r_0 = e_1) and
    K_0^h = μ(1 − Σ_i C_i^h). With A's structure, (r A)_i = r_0 φ_i + r_{i+1} (r_p = 0): the row recursion runs on
    Python floats (p ≤ a few tens; about 4x faster than p × p matmuls at p 10, H 20, review R4-01)."""
    ph = [float(v) for v in phi]
    p = len(ph)
    C = np.empty((horizon, p))
    r = [1.0] + [0.0] * (p - 1)
    for h in range(horizon):
        r0 = r[0]
        r = [r0 * ph[i] + r[i + 1] for i in range(p - 1)] + [r0 * ph[p - 1]]
        C[h] = r
    K = mean * (1.0 - C.sum(axis=1))
    return np.column_stack([K, C])


def _yw_err_var(coef: np.ndarray, sigma2: float) -> np.ndarray:
    """h-step error variances σ²Σ_{i<h}ψ_i² from the horizon coefficients: ψ_0 = 1 and ψ_i = (A^i)_{11} = C_0^i (the
    lag-0 coefficient of the i-step forecast), so no separate MA(∞) recursion is needed."""
    psi = np.concatenate([[1.0], coef[:-1, 1]])
    return sigma2 * np.cumsum(psi * psi)


def _ar_design(y: np.ndarray, p: int) -> np.ndarray:
    """Rows [1, y_s, y_{s−1}, …, y_{s−p+1}] for s = p − 1..n − 1."""
    n = y.size
    lags = np.column_stack([y[p - 1 - i:n - i] for i in range(p)])
    return np.column_stack([np.ones(n - p + 1), lags])


def fit_ar(y: Any, p: Any, *, method: str = "iterated_yw", horizon: Any = 1) -> ARFit:
    """AR(p) fit with p lags (ERRATA RV-06) [M].

    ``"iterated_yw"``: ``econometrics.timeseries_tests.yule_walker(y, p)`` (Levinson-Durbin on the biased
    autocovariances of the demeaned series); ``coef`` are the iterated horizon coefficients for h = 1..horizon and
    ``err_var`` = σ²Σ_{i<h}ψ_i² (VF6). ``"direct_ols"``: for each h ≤ ``horizon`` an OLS
    (``econometrics.regression.ols``) of y_{s+h} on (1, y_s, …, y_{s−p+1}); ``err_var`` = SSR/(n_h − p − 1).
    ``y`` is a 1-D finite series (log RV or RV), p an int in [1, n − 1]. Returns an ``ARFit`` (label "P").
    Sources: spec §3.7, §6.6; contract RF8, VF6; ERRATA RV-06.
    """
    yv = _series(y)
    n = yv.size
    try:
        p = _int(p, "p")
    except ValueError as exc:
        raise ValueError(f"{exc} (AR order)") from None
    method = _choice(method, "method", AR_METHODS)
    horizon = _int(horizon, "horizon")
    if p > n - 1:
        raise ValueError(f"p = {p} needs at least p + 1 = {p + 1} observations in y, got {n}")
    if method == "iterated_yw":
        from ..econometrics.timeseries_tests import yule_walker

        try:
            yw = yule_walker(yv, p)
        except ValueError as exc:                           # e.g. a constant series (zero variance)
            raise ValueError(f"y: {exc}") from None
        phi = np.asarray(yw.phi, dtype=np.float64)
        sigma2 = float(yw.sigma2)
        mean = float(yw.mean)
        diag: dict[str, Any] = {"condition_number": float(yw.diagnostics["toeplitz_cond"]),
                                "max_abs_pacf": float(yw.diagnostics["max_abs_pacf"]),
                                "pacf": np.asarray(yw.pacf), "yw_method": yw.diagnostics.get("method")}
        warn = bool(yw.diagnostics["near_unit_root"])
        if "code" in yw.diagnostics or not np.all(np.isfinite(phi)):
            diag["code"] = yw.diagnostics.get("code", "acov_not_positive_definite")
            coef = np.full((horizon, p + 1), np.nan)
            err = np.full(horizon, np.nan)
        else:
            coef = _yw_coef(mean, phi, horizon)
            err = _yw_err_var(coef, sigma2)
        return ARFit(p=p, method=method, horizon=horizon, nobs=n, mean=mean, phi=_ro(phi), sigma2=sigma2,
                     coef=_ro(coef), err_var=_ro(err), yw_condition_warning=warn, diagnostics=_freeze(diag))

    from ..econometrics.regression import ols

    X = _ar_design(yv, p)
    k = p + 1
    nobs_h = [n - p + 1 - h for h in range(1, horizon + 1)]
    if nobs_h[-1] < k + 1:
        raise ValueError(f"y has {n} observations: the horizon-{horizon} direct AR({p}) regression needs at least "
                         f"{k + 1} rows (got {nobs_h[-1]})")
    coef = np.empty((horizon, k))
    err = np.empty(horizon)
    for h in range(1, horizon + 1):
        res = ols(yv[p - 1 + h:], X[:n - p + 1 - h], names=["const"] + [f"lag{i}" for i in range(p)])
        coef[h - 1] = res.params
        err[h - 1] = float(res.ssr) / (res.nobs - k)
    nan = math.nan
    return ARFit(p=p, method=method, horizon=horizon, nobs=n, mean=nan, phi=_ro(np.full(p, nan)), sigma2=nan,
                 coef=_ro(coef), err_var=_ro(err), yw_condition_warning=False,
                 diagnostics=_freeze({"nobs_by_horizon": tuple(nobs_h), "condition_number": nan}))


_TOEPLITZ_INDEX: dict[int, np.ndarray] = {}


def _yw_window(y: np.ndarray, p: int) -> dict[str, Any] | None:
    """The Yule-Walker fit of ``fit_ar(y, p)`` for the forecasters' per-origin refits, without ``fit_ar``'s
    validation and result objects (a backtest refits AR(5) and AR(10) at about 3000 origins; contract §8.2
    performance row, review R4-01).

    The estimator of ``econometrics.timeseries_tests.yule_walker`` (same mean and biased autocovariances by the
    same dot products; the Levinson-Durbin recursion of ``levinson_durbin`` written on Python floats, so φ and σ²
    agree with ``fit_ar`` to rounding, pinned at rtol 1e-12 by test_p6_fix_r4_roughvol); the RF8 condition number
    λmax/λmin of the p × p Toeplitz matrix comes from ``numpy.linalg.eigvalsh`` (``yule_walker`` uses scipy's
    driver: same value to rounding) and the RF8 warning rule is ``yule_walker``'s. Returns None when
    ``yule_walker`` would raise or report a breakdown code (a constant window, a Toeplitz matrix that is not
    positive definite): the caller then runs ``fit_ar`` itself, which raises or records the code exactly as before.
    ``y`` is the validated, finite window.
    """
    n = y.size
    if p > n - 1 or float(np.ptp(y)) == 0.0:
        return None
    mean = float(y.mean())
    z = y - mean
    g = np.empty(p + 1)
    g[0] = float(z @ z) / n
    for k in range(1, p + 1):
        g[k] = float(z[k:] @ z[:n - k]) / n
    if not g[0] > 0.0:
        return None
    idx = _TOEPLITZ_INDEX.get(p)
    if idx is None:
        a = np.arange(p)
        idx = _TOEPLITZ_INDEX.setdefault(p, np.abs(a[:, None] - a[None, :]))
    ev = np.linalg.eigvalsh(g[idx])
    lo, hi = float(ev[0]), float(ev[-1])
    gl = g.tolist()
    phi: list[float] = []
    sig = gl[0]
    max_k = 0.0
    for m in range(1, p + 1):                               # levinson_durbin, on floats
        kappa = (gl[m] - sum(phi[i] * gl[m - 1 - i] for i in range(m - 1))) / sig
        phi = [phi[i] - kappa * phi[m - 2 - i] for i in range(m - 1)] + [kappa]
        sig *= 1.0 - kappa * kappa
        max_k = max(max_k, abs(kappa))
        if not sig > 0.0 or not math.isfinite(kappa):
            return None                                     # fit_ar records "acov_not_positive_definite"
    warn = bool(not lo > 1e-8 * hi or max_k >= 1.0 - 1e-6)
    return {"mean": mean, "phi": np.array(phi), "sigma2": float(sig), "warn": warn,
            "condition_number": hi / lo if lo > 0.0 else math.inf}


def _hist(y_hist: Any, need: int) -> np.ndarray:
    try:
        h = _history(y_hist, "y_hist")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    if h.size < need:
        raise ValueError(f"y_hist must hold at least {need} observations (the lags used), got {h.size}")
    return h


def _ar_path(mean: float, phi: np.ndarray, hist: np.ndarray, horizon: int) -> np.ndarray:
    p = phi.size
    z = list((hist[-p:] - mean)[::-1])                     # most recent first
    out = np.empty(horizon)
    for j in range(horizon):
        nxt = float(phi @ np.asarray(z[:p]))
        out[j] = nxt + mean
        z.insert(0, nxt)
    return out


def forecast_ar(fit: ARFit, y_hist: Any, horizon: Any) -> np.ndarray:
    """The path ŷ_{t+h}, h = 1..horizon, from ``fit`` at the last observation t of ``y_hist`` (most recent last).

    Iterated YW: the recursion on (y_hist − μ) with the fitted φ (any horizon). Direct OLS: row h − 1 of
    ``fit.coef`` applied to (1, y_t, …, y_{t−p+1}); ``horizon`` > ``fit.horizon`` raises naming horizon. Returns a
    new (horizon,) float array (NaN when the fit carries a Yule-Walker breakdown code).
    """
    if not isinstance(fit, ARFit):
        raise ValueError(f"fit must be an ARFit, got {type(fit).__name__}")
    horizon = _int(horizon, "horizon")
    hist = _hist(y_hist, fit.p)
    if fit.method == "iterated_yw":
        if not np.all(np.isfinite(fit.phi)):
            return np.full(horizon, np.nan)
        return _ar_path(fit.mean, fit.phi, hist, horizon)
    if horizon > fit.horizon:
        raise ValueError(f"horizon {horizon} exceeds the {fit.horizon} horizons of the direct OLS fit")
    x = np.concatenate([[1.0], hist[-fit.p:][::-1]])
    return fit.coef[:horizon] @ x


# --------------------------------------------------------------------------------------------- #
# HAR
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class HARFit:
    """A direct per-horizon HAR fit (contract §8.1, RF8). Label ``"P"``.

    ``convention`` ("paper" | "corsi"); ``horizon``; ``nobs`` (length of y); ``windows`` (weekly, monthly terms) and
    ``divisors``; ``regressors`` (n − n_month + 1, 3) the stored rows [daily, weekly, monthly] for series indices
    ``first_index`` = n_month − 1 .. n − 1 (spec-literal for "paper"); ``coef`` (horizon, 4) [K_0^h, C_0^h, C_5^h,
    C_20^h]; ``bse`` (horizon, 4) classical OLS standard errors; ``err_var`` (horizon,) SSR/(n_h − 4); ``r2``
    (horizon,); ``diagnostics``: nobs_by_horizon. Arrays read-only.
    """

    convention: str
    horizon: int
    nobs: int
    windows: tuple[int, int]
    divisors: tuple[float, float]
    regressors: np.ndarray
    first_index: int
    coef: np.ndarray
    bse: np.ndarray
    err_var: np.ndarray
    r2: np.ndarray
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _HAR_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        validate_measure(self.measure)


def _har_rows_exact(y: np.ndarray, convention: str) -> np.ndarray:
    """The rows by windowed sums (``np.convolve`` with a box: no cumulative-sum differencing, so far-from-zero
    levels such as log RV ≈ −9 keep full precision)."""
    nw, dw, nm, dm = HAR_WINDOWS[convention]
    week = np.convolve(y, np.ones(nw), mode="valid")[nm - nw:] / dw
    month = np.convolve(y, np.ones(nm), mode="valid") / dm
    return np.column_stack([y[nm - 1:], week, month])


def har_regressors(y: Any, *, convention: str = "paper") -> np.ndarray:
    """HAR regressor rows [y_s, w_s, m_s] for s = n_month − 1..n − 1 (additive helper; contract RF8).

    ``"paper"``: w_s = (1/5)Σ_{i=0..5} y_{s−i}, m_s = (1/20)Σ_{i=0..20} y_{s−i} (spec-literal); ``"corsi"``:
    (1/5)Σ_{i=0..4} and (1/22)Σ_{i=0..21}. On y = 0..29 the last row is (29, 31.8, 19.95) / (29, 27.0, 18.5).
    Returns a new (n − n_month + 1, 3) array; y needs at least n_month observations (raise naming y).
    """
    yv = _series(y)
    convention = _choice(convention, "convention", HAR_CONVENTIONS)
    nm = HAR_WINDOWS[convention][2]
    if yv.size < nm:
        raise ValueError(f"y must hold at least {nm} observations for the {convention!r} monthly window, got {yv.size}")
    return _har_rows_exact(yv, convention)


def fit_har(y: Any, *, convention: str = "paper", horizon: Any = 1) -> HARFit:
    """Direct per-horizon HAR fit [M]: for h = 1..horizon an OLS (``econometrics.regression.ols``) of y_{s+h} on
    (1, y_s, w_s, m_s) over every s with a full monthly window and an observed target (spec §3.7, contract RF8).

    ``convention`` "paper" (spec-literal regressors, default) or "corsi"; only the window lengths change forecasts
    (ERRATA RV-21). Needs at least 5 regression rows at the largest horizon (raise naming y). Returns a ``HARFit``.
    """
    from ..econometrics.regression import ols

    yv = _series(y)
    convention = _choice(convention, "convention", HAR_CONVENTIONS)
    horizon = _int(horizon, "horizon")
    nw, dw, nm, dm = HAR_WINDOWS[convention]
    n = yv.size
    nobs_h = [n - nm + 1 - h for h in range(1, horizon + 1)]
    if nobs_h[-1] < 5:
        raise ValueError(f"y has {n} observations: the horizon-{horizon} HAR regression ({convention!r}, monthly "
                         f"window {nm}) needs at least 5 rows for 4 coefficients (got {max(nobs_h[-1], 0)})")
    R = _har_rows_exact(yv, convention)
    coef = np.empty((horizon, 4))
    bse = np.empty((horizon, 4))
    err = np.empty(horizon)
    r2 = np.empty(horizon)
    for h in range(1, horizon + 1):
        m = nobs_h[h - 1]
        res = ols(yv[nm - 1 + h:], R[:m], add_constant=True, names=["daily", "weekly", "monthly"])
        coef[h - 1], bse[h - 1] = res.params, res.bse
        err[h - 1] = float(res.ssr) / (res.nobs - 4)
        r2[h - 1] = float(res.r2)
    return HARFit(convention=convention, horizon=horizon, nobs=n, windows=(nw, nm), divisors=(dw, dm),
                  regressors=_ro(R), first_index=nm - 1, coef=_ro(coef), bse=_ro(bse), err_var=_ro(err),
                  r2=_ro(r2), diagnostics=_freeze({"nobs_by_horizon": tuple(nobs_h)}))


def forecast_har(fit: HARFit, y_hist: Any, horizon: Any) -> np.ndarray:
    """The path ŷ_{t+h} = K_0^h + C_0^h d_t + C_5^h w_t + C_20^h m_t, h = 1..horizon (≤ ``fit.horizon``), at the last
    observation t of ``y_hist`` (additive helper). Returns a new (horizon,) array."""
    if not isinstance(fit, HARFit):
        raise ValueError(f"fit must be a HARFit, got {type(fit).__name__}")
    horizon = _int(horizon, "horizon")
    if horizon > fit.horizon:
        raise ValueError(f"horizon {horizon} exceeds the {fit.horizon} horizons of the HAR fit")
    nm = fit.windows[1]
    hist = _hist(y_hist, nm)
    row = _har_rows_exact(hist[-nm:], fit.convention)[-1]
    return fit.coef[:horizon] @ np.concatenate([[1.0], row])


# --------------------------------------------------------------------------------------------- #
# batched direct regressions for the forecasters
# --------------------------------------------------------------------------------------------- #
def _direct_batch(y: np.ndarray, F: np.ndarray, r0: int, H: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """OLS of y_{s+h} on the design rows F_s, s = r0..n − 1 − h, for every h = 1..H at once.

    The h-th system is the common row block with its last h − 1 rows zeroed (zero rows leave a least-squares
    solution unchanged). One batched Householder QR of the augmented stacks [A_h | b_h] (``mode="r"``, Q never
    formed) gives R_h (the leading k × k block), Qᵀb_h (its last column) and √SSR_h (the corner |r_{k,k}|). Returns
    (coef (H, k), err_var (H,) = SSR/(n_h − k), rank_deficient). Row s of F may only use data ≤ s (the caller's
    design)."""
    n, k = F.shape
    m = n - 1 - r0                                          # rows for h = 1
    nobs = m - np.arange(H)                                 # n_h = n - r0 - h
    Aug = np.zeros((H, m, k + 1))                           # slice fills (measured 4x faster than a masked
    for h in range(1, H + 1):                               # broadcast at H 20, m 479)
        rows = m - h + 1
        Aug[h - 1, :rows, :k] = F[r0:r0 + rows]
        Aug[h - 1, :rows, k] = y[r0 + h:r0 + h + rows]
    R = np.linalg.qr(Aug, mode="r")                         # (H, k + 1, k + 1)
    Rk = R[:, :k, :k]
    d = np.abs(np.diagonal(Rk, axis1=1, axis2=2))
    rank_bad = bool((d <= d.max(axis=1, keepdims=True) * k * np.finfo(np.float64).eps).any()) or not d.all()
    if rank_bad:
        return np.full((H, k), np.nan), np.full(H, np.nan), True
    coef = np.linalg.solve(Rk, R[:, :k, k:])[:, :, 0]
    ssr = R[:, k, k] ** 2
    return coef, ssr / (nobs - k), False


# --------------------------------------------------------------------------------------------- #
# forecasters
# --------------------------------------------------------------------------------------------- #
class _RegressionForecaster:
    """Shared forecaster machinery (log / variance space, stale coefficients, ForecastResult)."""

    forecaster_id: str

    def __init__(self, *, window: Any, space: str, refit_every: Any, bias_correction: Any, min_window: int) -> None:
        self._space = _choice(space, "space", SPACES)
        self._bias_correction = _flag(bias_correction, "bias_correction")
        w = _int(window, "window")
        if w < min_window:
            raise ValueError(f"window must be >= {min_window} sessions for {self.forecaster_id!r}, got {w}")
        self._window = w
        self._refit_every = None if refit_every is None else _int(refit_every, "refit_every")
        self._state: dict[str, Any] | None = None

    window = property(lambda self: self._window, doc="rolling estimation window (sessions; read by the evaluator)")
    refit_every = property(lambda self: self._refit_every,
                           doc="refit cadence overriding the evaluator's (None: the evaluator's; VF7)")
    space = property(lambda self: self._space, doc="'log' (log RV) or 'var' (RV)")
    bias_correction = property(lambda self: self._bias_correction, doc="exp(m + v/2) (True) or exp(m) (False)")

    def _y(self, window: Any) -> np.ndarray:
        if not isinstance(window, ForecastInput):
            raise ValueError(f"window must be a volforecast.base.ForecastInput, got {type(window).__name__}")
        rv = window.require_rv(who=self.forecaster_id)
        if self._space == "var":
            return np.array(rv, dtype=np.float64)
        if (rv <= 0.0).any():
            i = int(np.flatnonzero(rv <= 0.0)[0])
            raise ValueError(f"rv must be > 0 for a log-space forecast (window position {i}); drop zero days first "
                             "(roughvol.adapters.prepare_rv, contract RF11) or use space='var'")
        return np.log(rv)

    # subclasses: _fit(y, H) -> dict(horizon, err_var, params, diag, code, ...), _path(state, y, H) and optionally
    # _extend(state, H) -> a state for more horizons from the SAME (stale) coefficients, or None (then a horizon
    # beyond the last fit's triggers a refit on the current window, recorded as fit_reason "horizon_extended")
    def _extend(self, st: dict[str, Any], H: int) -> dict[str, Any] | None:
        return None

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        """The forecast over (t, t + horizon] at the window's origin t (module docstring)."""
        y = self._y(window)
        H = _int(horizon, "horizon")
        refit = _flag(refit, "refit")
        t = window.origin_index
        fitted_now = refit or self._state is None
        reason = "refit" if refit else ("first_call" if self._state is None else None)
        if not fitted_now and self._state["horizon"] < H:
            extended = self._extend(self._state, H)          # stale coefficients for more horizons, if possible
            if extended is None:
                fitted_now, reason = True, "horizon_extended"
            else:
                self._state = extended
        if fitted_now:
            self._state = {**self._fit(y, H), "fit_origin": t, "fit_n": int(y.size), "fit_reason": reason}
        st = self._state
        m = self._path(st, y, H)
        v = st["err_var"][:H]
        diag: dict[str, Any] = {"space": self._space, "refit": bool(fitted_now), "refit_requested": refit,
                                "fit_origin": st["fit_origin"], "fit_n": st["fit_n"], "fit_reason": st["fit_reason"],
                                **st["diag"]}
        if self._space == "log":
            diag["bias_correction"] = self._bias_correction
            diag["variance_rule"] = _LOGNORMAL_RULE if self._bias_correction else _BIASED_RULE
            diag["jensen_uncorrected"] = not self._bias_correction
            diag["err_var"] = v
            with np.errstate(invalid="ignore"):
                expo = m + 0.5 * v if self._bias_correction else m
            variance, bad = _exp_checked(np.asarray(expo, dtype=np.float64))
            log_variance: np.ndarray | None = m
            if bad.any() and not np.isnan(expo).any():
                diag["code"] = "overflow"
        else:
            diag["variance_rule"] = _VAR_RULE
            diag["bias_correction"] = "not applicable (variance space)"
            variance, log_variance = np.array(m, dtype=np.float64), None
        if st.get("code") is not None:
            variance = np.full(H, np.nan)
            log_variance = None if log_variance is None else np.full(H, np.nan)
            diag["code"] = st["code"]
        elif np.isnan(variance).any() and "code" not in diag:
            diag["code"] = "nan_forecast"
        return ForecastResult(origin=window.origin_date if window.dates is not None else t,
                              horizons=np.arange(1, H + 1), variance=variance, log_variance=log_variance,
                              method="regression", model_id=self.forecaster_id,
                              measure="P-forecast:" + self.forecaster_id, n_obs=window.n, point_in_time=True,
                              lookahead=None, params=st["params"], units=_FR_UNITS[self._space],
                              diagnostics=diag)


class ARForecaster(_RegressionForecaster):
    """AR(p) benchmark as a ``volforecast.base.Forecaster`` (contract §8.1, RF8, VF6, VF7).

    ``p`` lags; ``method`` "iterated_yw" (default; ``fit_ar``'s Yule-Walker) or "direct_ols" (one regression per
    horizon, batched QR); ``window`` (default 500 sessions); ``space`` "log" (default) or "var"; ``refit_every``
    (None or an int overriding the evaluator's cadence); ``bias_correction`` (log space: exp(m + v/2), else
    exp(m)). forecaster_id ``ar{p}`` / ``ar{p}-ols``, plus ``-var`` in variance space. Diagnostics: space, refit,
    fit_origin (origin index of the coefficients used), fit_n, coef (H, p + 1), err_var, variance_rule,
    yw_condition_warning and condition_number (RF8), and code on NaN.
    """

    def __init__(self, p: Any, *, method: str = "iterated_yw", window: Any = _DEFAULT_WINDOW, space: str = "log",
                 refit_every: Any = None, bias_correction: Any = True) -> None:
        try:
            self._p = _int(p, "p")
        except ValueError as exc:
            raise ValueError(f"{exc} (AR order)") from None
        self._method = _choice(method, "method", AR_METHODS)
        sp = space if isinstance(space, str) else ""
        self.forecaster_id = (f"ar{self._p}" + ("-ols" if self._method == "direct_ols" else "")
                              + ("-var" if sp == "var" else ""))
        need = self._p + 2 if self._method == "iterated_yw" else 2 * (self._p + 1) + 1
        super().__init__(window=window, space=space, refit_every=refit_every, bias_correction=bias_correction,
                         min_window=need)

    p = property(lambda self: self._p, doc="AR order (lags)")
    method = property(lambda self: self._method, doc="'iterated_yw' or 'direct_ols'")

    def _fit(self, y: np.ndarray, H: int) -> dict[str, Any]:
        p = self._p
        if self._method == "iterated_yw":
            yw = _yw_window(y, p)                           # fast path, bit-identical to fit_ar (R4-01)
            if yw is not None:
                mean, phi, sigma2 = yw["mean"], yw["phi"], yw["sigma2"]
                coef = _yw_coef(mean, phi, H)
                err = _yw_err_var(coef, sigma2)
                warn, cond, code = yw["warn"], yw["condition_number"], None
            else:                                           # constant window (raises) or a YW breakdown (code)
                fit = fit_ar(y, p, horizon=H)
                mean, phi, sigma2 = fit.mean, np.asarray(fit.phi), fit.sigma2
                coef, err = fit.coef, fit.err_var
                warn, cond = fit.yw_condition_warning, fit.diagnostics["condition_number"]
                code = fit.diagnostics.get("code")
            params = {"mean": mean, **{f"phi[{i + 1}]": float(phi[i]) for i in range(p)}, "sigma2": sigma2}
            diag = {"coef": coef, "yw_condition_warning": warn, "condition_number": cond, "method": self._method}
            return {"horizon": H, "yw": (mean, phi, sigma2), "coef": coef, "err_var": err, "params": params,
                    "diag": diag, "code": code}
        if y.size - p + 1 - H < p + 2:
            raise ValueError(f"window: {y.size} observations are too few for the horizon-{H} direct AR({p}) "
                             "regressions")
        coef, err, bad = _direct_batch(y, _ar_design_full(y, p), p - 1, H)
        params = {"K0": float(coef[0, 0]), **{f"C{i}": float(coef[0, i + 1]) for i in range(p)}}
        diag = {"coef": coef, "yw_condition_warning": False, "method": self._method}
        return {"horizon": H, "coef": coef, "err_var": err, "params": params, "diag": diag,
                "code": "rank_deficient" if bad else None}

    def _extend(self, st: dict[str, Any], H: int) -> dict[str, Any] | None:
        if self._method != "iterated_yw" or st.get("code") is not None:
            return None
        mean, phi, sigma2 = st["yw"]
        coef = _yw_coef(mean, phi, H)
        err = _yw_err_var(coef, sigma2)
        return {**st, "horizon": H, "coef": coef, "err_var": err, "diag": {**st["diag"], "coef": coef}}

    def _path(self, st: dict[str, Any], y: np.ndarray, H: int) -> np.ndarray:
        if st.get("code") is not None:
            return np.full(H, np.nan)
        # iterated YW and direct OLS alike: y_hat_{t+h} = K_0^h + sum_i C_i^h y_{t-i} (the horizon coefficients;
        # for YW identical to iterating the recursion, ``forecast_ar``, up to rounding)
        x = np.concatenate([[1.0], y[-self._p:][::-1]])
        return st["coef"][:H] @ x


def _ar_design_full(y: np.ndarray, p: int) -> np.ndarray:
    """(n, p + 1) design whose row s is [1, y_s, …, y_{s−p+1}] (rows s < p − 1 are zero and never used)."""
    F = np.zeros((y.size, p + 1))
    F[p - 1:] = _ar_design(y, p)
    return F


class HARForecaster(_RegressionForecaster):
    """HAR benchmark as a ``volforecast.base.Forecaster`` (contract §8.1, RF8, VF6, VF7).

    ``convention`` "paper" (spec-literal regressors, default) or "corsi"; direct per-horizon OLS of y_{s+h} on
    (1, d_s, w_s, m_s) inside the window, all horizons in one batched QR; ``window`` (default 500), ``space``,
    ``refit_every``, ``bias_correction`` as for ``ARForecaster``. forecaster_id ``har`` / ``har-corsi`` (+ ``-var``).
    Diagnostics: space, refit, fit_origin, fit_n, coef (H, 4), err_var, variance_rule, code on NaN.
    """

    def __init__(self, *, convention: str = "paper", window: Any = _DEFAULT_WINDOW, space: str = "log",
                 refit_every: Any = None, bias_correction: Any = True) -> None:
        self._convention = _choice(convention, "convention", HAR_CONVENTIONS)
        sp = space if isinstance(space, str) else ""
        self.forecaster_id = ("har" + ("-corsi" if self._convention == "corsi" else "")
                              + ("-var" if sp == "var" else ""))
        nm = HAR_WINDOWS[self._convention][2]
        super().__init__(window=window, space=space, refit_every=refit_every, bias_correction=bias_correction,
                         min_window=nm + 5)

    convention = property(lambda self: self._convention, doc="'paper' or 'corsi'")

    def _design(self, y: np.ndarray) -> np.ndarray:
        nm = HAR_WINDOWS[self._convention][2]
        F = np.zeros((y.size, 4))
        F[nm - 1:, 0] = 1.0
        F[nm - 1:, 1:] = _har_rows_exact(y, self._convention)
        return F

    def _fit(self, y: np.ndarray, H: int) -> dict[str, Any]:
        nm = HAR_WINDOWS[self._convention][2]
        if y.size - nm + 1 - H < 5:
            raise ValueError(f"window: {y.size} observations are too few for the horizon-{H} HAR regressions "
                             f"(monthly window {nm})")
        coef, err, bad = _direct_batch(y, self._design(y), nm - 1, H)
        params = {"K0": float(coef[0, 0]), "C0": float(coef[0, 1]), "C5": float(coef[0, 2]),
                  "C20": float(coef[0, 3])}
        return {"horizon": H, "coef": coef, "err_var": err, "params": params,
                "diag": {"coef": coef, "convention": self._convention}, "code": "rank_deficient" if bad else None}

    def _path(self, st: dict[str, Any], y: np.ndarray, H: int) -> np.ndarray:
        if st.get("code") is not None:
            return np.full(H, np.nan)
        nm = HAR_WINDOWS[self._convention][2]
        row = _har_rows_exact(y[-nm:], self._convention)[-1]
        return st["coef"][:H] @ np.concatenate([[1.0], row])
