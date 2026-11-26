"""Forecast evaluation of ``dlab.volforecast``: losses, Mincer-Zarnowitz, Diebold-Mariano, proxies and the
rolling-origin engine / evaluator [M] (Parkinson proxy [X]).

Purpose
    One harness to compare P-measure variance forecasts (contract VF1: the rolling-origin evaluator lives here,
    one owner): GARCH / EWMA (``garch``, ``ewma``), the roughvol forecasters and any ``Forecaster``.

    ``qlike`` / ``mse``            loss kernels on (total) variance (R1).
    ``parkinson_variance``         the high-low range proxy (R1) [X].
    ``mincer_zarnowitz``           MZ regression (levels ``"ols"`` and Patton-Sheppard ``"gls"``) with a
                                   Bartlett HAC Wald test of (a, b) = (0, 1) -> ``MZResult``.
    ``diebold_mariano``            DM test of equal accuracy (uniform kernel + HLN default) -> ``DMResult``.
    ``rolling_origin``             the point-in-time rolling-origin engine -> ``RollingForecasts``.
    ``evaluate``                   targets, losses, summary rows, MZ and DM matrices -> ``EvaluationResult``.
    ``PathForecaster``             a ``Forecaster`` returning a supplied table (tests, external forecasts).

Equations
    QLIKE (VF8; ERRATA GV-24), h the proxy (target), f the forecast (> 0):
        "patton"      L = h/f + ln f                       (defined at h = 0; used for averages and DM)
        "normalized"  L = h/f - ln(h/f) - 1 = d - log1p(d), d = (h - f)/f   (>= 0, = 0 iff h = f; NaN at h = 0)
        both forms differ by a function of h only, so their loss differentials agree.
    MSE   L = (h - f)^2.
    Parkinson  sigma^2_P = (ln H/L)^2 / (4 ln 2)  (decimal^2 per session; unbiased for sigma^2 under continuous
        monitoring of a driftless Brownian log price; biased low under discrete monitoring).
    Mincer-Zarnowitz (VF10; ERRATA GV-26), Bartlett HAC (``econometrics.regression.ols``, cov "HAC", no
        small-sample factor), lags L = max(NW94(n), h - 1) by default:
        "ols"  h_t = a + b f_t + u_t
        "gls"  h_t / f_t = a (1/f_t) + b + u_t           (Patton-Sheppard; the inferential default)
        W = (a, b - 1) V^{-1} (a, b - 1)' ~ chi2_2, p = exp(-W/2).
    Diebold-Mariano (VF9; ERRATA GV-25), d_t = L1_t - L2_t, n rows, horizon h:
        lrv = gamma_0 + 2 sum_{l=1}^{L} w_l gamma_l (``econometrics.covariance.long_run_cov``, demeaned,
              autocovariances / n), L = h - 1, w_l = 1 (uniform, default) or 1 - l/(L + 1) (Bartlett);
        DM = mean(d) / sqrt(lrv / n); HLN = DM sqrt((n + 1 - 2h + h(h - 1)/n) / n) (Harvey-Leybourne-Newbold);
        p two-sided from t_{n-1} ("t", default) or N(0, 1) ("normal") on HLN (``hln=True``) or DM;
        uniform lrv <= 0 -> Bartlett with L = max(h - 1, NW94(n)), flagged ``fallback``; a final lrv <= 0
        gives NaN statistics with code ``nonpositive_long_run_variance``.
    Rolling origin (VF7): series index t; origin t uses data[0..t]; the window is [t - W + 1, t] (int W) or
        [0, t] (``"expanding"``); origins t = first_origin, first_origin + step, ... while t + H <= n - 1 (and
        t <= last_origin); refit at origin ordinal i iff i mod refit_every == 0 (anchored to the first origin;
        a forecaster's own ``refit_every`` / ``window`` attributes override the evaluator's).
        Target TV_proxy(t, H) = sum_{s=t+1}^{t+H} proxy_s; forecast TV = ``ForecastResult.total_at(H)``.

Point in time (contract §0.5 PIT rules, VF7)
    A forecaster receives a read-only ``ForecastInput`` that ENDS at the origin (sliced by construction; it can
    never see later data). ``lookahead`` None is point in time; ``"full_sample"`` / ``"paper"`` first call each
    forecaster with ``refit=True`` on the expanding window [0, n - 1], then at every origin with ``refit=False``
    (labelled, never point in time). The evaluation flag is ``point_in_time = (lookahead is None) and
    all(ForecastResult.point_in_time)`` with per-model flags in ``diagnostics["point_in_time_by_model"]``.
    Series dates map to session dates by ``base.session_dates`` (VF12: the UTC calendar date of each stamp)
    before any slicing; returns and RV given together must share their session dates.

Failure and mask policy (VF7 (a)-(d); L10)
    A forecaster that raises stops the run: the exception propagates with a note naming the forecaster, the
    origin index and the origin date. NaN forecasts (their ``diagnostics["code"]``) are kept and counted. In the
    evaluator a forecast TV <= 0 becomes NaN with code ``nonpositive_forecast`` (the standalone ``qlike`` raises).
    Summary rows use each model's finite rows (``n``, ``n_nan``); the normalized QLIKE mean excludes zero
    targets (``n_qlike_excluded``, GV-24); DM uses the pairwise finite mask (``n_pairwise``); MZ uses the
    model's finite rows, and an MZ that cannot be computed (e.g. a constant forecast) is None with a code. No
    ``nanmean`` / ``nansum``: explicit masks with counts.

Units
    Proxies, targets and forecast totals are decimal^2 (total variance over the H sessions after the origin,
    unannualized); per-session forecasts decimal^2 per session. QLIKE Patton is in units of ln(decimal^2) (plus
    a dimensionless ratio); normalized QLIKE dimensionless; MSE decimal^4. MZ a in decimal^2 ("ols") or
    dimensionless ("gls": the coefficient of 1/f is decimal^2), b dimensionless. DM / HLN / Wald statistics
    dimensionless; p-values probabilities; lrv in squared loss units.

Labels (contract §0.5)
    MZResult / DMResult (mixed): every value field -> (forecast label(s), proxy label); RollingForecasts: forecast
    fields -> the models' ``"P-forecast:<id>"``; EvaluationResult: forecast fields -> model labels, targets ->
    the input series label (inherited, not hard-coded: ``"P"`` for every series P6 accepts, ``"Q"`` on a
    Q-labelled simulation), losses / summary / DM -> model labels + series label.

Validation (contract §0.2 D-inf)
    Kernels (``qlike``, ``mse``, ``parkinson_variance``) follow R1 (all-0-d input -> Python float; any ndim >= 1
    -> an array of the broadcast shape), refuse bools / None / strings / objects and +/-inf naming the argument,
    and propagate NaN cell by cell. Tests and the engine refuse NaN / +/-inf in their inputs (result objects
    with read-only arrays and Python-float scalars; outside R1). Invalid options raise ValueError naming them.

Sources: Phase 6 interface contract §0.3 VF1, VF4, VF7-VF10, VF12, §0.5, §6.1, §6.3; SPEC_GREEKS_DISTRIBUTIONS_
    VOLFORECAST Track V §3.9 (forecast evaluation, QLIKE, MZ, DM, proxies), §8 Phase 2 (QLIKE >= 0, DM hand
    example); SPEC_DERIVATIVES_LAB §3.10 (rolling one-step forecasts, QLIKE, DM); specs/COMPONENT_CATALOG.md
    GV.C21; IMPLEMENTATION_PLAN.md §1.5, §4 Phase 6 (forecast target = total variance over (t, t + H]), §5.3
    (point in time); docs/conventions.md §1, §4, §7; ERRATA GV-24 (QLIKE forms), GV-25 (DM kernel / HLN),
    GV-26 (MZ GLS form); Patton (2011); Patton and Sheppard (2009); Diebold and Mariano (1995); Harvey,
    Leybourne and Newbold (1997); Mincer and Zarnowitz (1969); Parkinson (1980). Tag [M]; Parkinson [X].

Limitations
    * DM and MZ use asymptotic (chi2 / t / normal) references; the MZ levels form is oversized with a
      squared-return proxy (GV-26: reported, not used for inference); DM with the uniform kernel can need the
      flagged Bartlett fallback (GV-25).
    * The engine calls forecasters origin by origin in Python (no batching): cost is (origins x models) calls;
      GARCH refits at every origin are slow (use a refit cadence, contract §13.4).
    * All horizons share one origin set (t + max H <= n - 1), so short horizons lose the last max H - H origins.
    * Proxies are taken as given (no microstructure-noise correction); Parkinson ignores drift and opening jumps.
    * ``summary_table`` is a plain-text table (the V7 table; no figure in P6).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import special

from ..core.result import validate_measure
from ..data.schemas import PriceSeries, ReturnSeries, RVSeries
from ..econometrics.covariance import long_run_cov, nw_lags
from ..econometrics.regression import ols
from .base import LOOKAHEAD_MODES, ForecastInput, ForecastResult, _freeze, _vector, session_dates

__all__ = [
    "QLIKE_FORMS", "MZ_FORMS", "DM_KERNELS", "DM_DISTS", "PROXIES",
    "qlike", "mse", "parkinson_variance",
    "MZResult", "mincer_zarnowitz", "DMResult", "diebold_mariano",
    "PathForecaster", "RollingForecasts", "rolling_origin",
    "SummaryRow", "DMMatrix", "EvaluationResult", "evaluate",
]

#: QLIKE forms (VF8): "patton" h/f + ln f (default), "normalized" h/f - ln(h/f) - 1
QLIKE_FORMS: tuple[str, ...] = ("patton", "normalized")
#: Mincer-Zarnowitz forms (VF10): "gls" (Patton-Sheppard, default) and "ols" (levels)
MZ_FORMS: tuple[str, ...] = ("gls", "ols")
#: Diebold-Mariano long-run variance kernels (VF9)
DM_KERNELS: tuple[str, ...] = ("uniform", "bartlett")
#: Diebold-Mariano reference distributions
DM_DISTS: tuple[str, ...] = ("t", "normal")
#: evaluator proxies (an RVSeries built by the caller, e.g. estimator "parkinson", is an "rv")
PROXIES: tuple[str, ...] = ("rv", "squared_returns")

_FOUR_LN2 = 4.0 * math.log(2.0)
_FORECAST_PREFIX = "P-forecast:"

_MZ_UNITS: Mapping[str, str] = MappingProxyType({
    "a": "decimal^2 (form 'ols': intercept in proxy units) or decimal^2 (form 'gls': coefficient of 1/f)",
    "b": "dimensionless (slope; 1 for an unbiased forecast)",
    "se": "standard errors of (a, b) in their units (Bartlett HAC)",
    "cov": "Bartlett HAC covariance of (a, b) (products of their units)",
    "wald": "dimensionless (Wald statistic of (a, b) = (0, 1), chi2 with 2 degrees of freedom)",
    "pvalue": "probability",
    "lags": "observations (HAC lag)",
    "nobs": "observations",
})

_DM_UNITS: Mapping[str, str] = MappingProxyType({
    "stat": "dimensionless (Diebold-Mariano statistic)",
    "stat_hln": "dimensionless (Harvey-Leybourne-Newbold corrected statistic)",
    "pvalue": "probability (two-sided)",
    "lrv": "squared loss units (long-run variance of the loss differential)",
    "mean_diff": "loss units (mean of loss1 - loss2)",
    "lags": "observations (long-run variance lag)",
    "n": "observations",
    "h": "sessions (forecast horizon)",
})


# --------------------------------------------------------------------------------------------- #
# private helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _kernel_array(x: Any, name: str) -> np.ndarray:
    """A real-numeric float64 copy of a kernel input; bools, None, strings and objects refused; +/-inf raises
    naming ``name`` (D-inf); NaN passes (propagates cell by cell)."""
    if x is None or _is_bool(x):
        raise ValueError(f"{name} must be a real number or an array of real numbers, got {_short(x)}")
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number or an array of real numbers, got {_short(x)}") from None
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers (bools, strings, None and objects are refused), got "
                         f"dtype {raw.dtype}: {_short(x)}")
    a = np.array(raw, dtype=np.float64, copy=True)
    if np.isinf(a).any():
        raise ValueError(f"{name} must not contain +/-inf (contract §0.2 D-inf)")
    return a


def _pair(a: Any, b: Any, name_a: str, name_b: str) -> tuple[np.ndarray, np.ndarray, bool]:
    x = _kernel_array(a, name_a)
    y = _kernel_array(b, name_b)
    scalar = x.ndim == 0 and y.ndim == 0
    try:
        x, y = np.broadcast_arrays(x, y)
    except ValueError:
        raise ValueError(f"{name_a} of shape {x.shape} and {name_b} of shape {y.shape} do not broadcast") from None
    return x, y, scalar


def _out(v: np.ndarray, scalar: bool) -> Any:
    return float(v) if scalar else np.array(v, dtype=np.float64)


def _check_forecast_positive(f: np.ndarray, name: str = "forecast") -> None:
    bad = ~np.isnan(f) & (f <= 0.0)
    if bad.any():
        raise ValueError(f"{name} must be > 0 for QLIKE (a variance forecast); {int(bad.sum())} cell(s) are <= 0 "
                         f"(contract VF8; the evaluator turns f <= 0 into NaN with code nonpositive_forecast)")


def _check_nonneg(h: np.ndarray, name: str) -> None:
    bad = ~np.isnan(h) & (h < 0.0)
    if bad.any():
        raise ValueError(f"{name} must be >= 0 (a realized-variance proxy); {int(bad.sum())} cell(s) are negative")


def _patton(h: np.ndarray, f: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        return h / f + np.log(f)


def _normalized(h: np.ndarray, f: np.ndarray) -> np.ndarray:
    out = np.full(np.shape(h), np.nan)
    pos = ~np.isnan(h) & ~np.isnan(f) & (h > 0.0)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        d = (h[pos] - f[pos]) / f[pos]
        out[pos] = d - np.log1p(d)
    return out


def _label(x: Any, name: str) -> str:
    if not isinstance(x, str):
        raise ValueError(f"{name} must be a measure label (str), got {_short(x)}")
    try:
        return validate_measure(x)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


def _forecast_label(x: Any, name: str) -> str:
    lab = _label(x, name)
    if not lab.startswith(_FORECAST_PREFIX) or len(lab) == len(_FORECAST_PREFIX):
        raise ValueError(f"{name} must be a forecast label 'P-forecast:<model_id>', got {lab!r}")
    return lab


def _int_arg(x: Any, name: str, *, lower: int) -> int:
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an int >= {lower}, got {_short(x)}")
    v = int(x)
    if v < lower:
        raise ValueError(f"{name} must be an int >= {lower}, got {v}")
    return v


def _bool_arg(x: Any, name: str) -> bool:
    if not _is_bool(x):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _series_1d(x: Any, name: str) -> np.ndarray:
    """A finite 1-D float64 read-only copy (NaN and +/-inf raise naming ``name``)."""
    if x is None or _is_bool(x):
        raise ValueError(f"{name} must be a 1-D array of real numbers, got {_short(x)}")
    return _vector(x, name)


def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype, copy=True)
    out.setflags(write=False)
    return out


def _mean(x: np.ndarray) -> float:
    return float(np.mean(x)) if x.size else math.nan


# --------------------------------------------------------------------------------------------- #
# losses and proxies (R1 kernels)
# --------------------------------------------------------------------------------------------- #
def qlike(proxy: Any, forecast: Any, *, form: str = "patton", return_info: bool = False) -> Any:
    """QLIKE loss per cell (R1; contract VF8, ERRATA GV-24).

    ``form="patton"`` (default): h/f + ln f, defined at a zero proxy (used for averages and DM).
    ``form="normalized"``: h/f - ln(h/f) - 1 >= 0 (= 0 iff h = f), computed as d - log1p(d) with d = (h - f)/f
    (no cancellation near h = f); NaN where the proxy is 0 (mathematically +inf), counted in the info.

    ``proxy`` h >= 0 and ``forecast`` f > 0 broadcast; NaN propagates cell by cell; f <= 0 raises ValueError
    naming ``forecast``, h < 0 naming ``proxy``; +/-inf, bools, None and strings raise naming the argument.
    All-0-d input returns a Python float, else an array of the broadcast shape. ``return_info=True`` returns
    ``(value, info)`` with info {"form", "code" ("zero_proxy" for a normalized loss with a zero proxy, else
    None), "n_zero_proxy"}. Units: Patton ln(decimal^2) plus a ratio; normalized dimensionless.
    """
    if not isinstance(form, str) or form not in QLIKE_FORMS:
        raise ValueError(f"form must be one of {QLIKE_FORMS}, got {_short(form)}")
    want_info = _bool_arg(return_info, "return_info")
    h, f, scalar = _pair(proxy, forecast, "proxy", "forecast")
    _check_forecast_positive(f)
    _check_nonneg(h, "proxy")
    val = _patton(h, f) if form == "patton" else _normalized(h, f)
    out = _out(val, scalar)
    if not want_info:
        return out
    n_zero = int(np.count_nonzero(~np.isnan(h) & (h == 0.0)))
    code = "zero_proxy" if (form == "normalized" and n_zero) else None
    return out, {"form": form, "code": code, "n_zero_proxy": n_zero}


def mse(proxy: Any, forecast: Any) -> Any:
    """Squared error (h - f)^2 per cell (R1; decimal^4 on variances). ``proxy`` >= 0 (else ValueError naming
    ``proxy``); ``forecast`` any real (MSE is defined for every forecast). NaN propagates; +/-inf, bools, None
    and strings raise naming the argument."""
    h, f, scalar = _pair(proxy, forecast, "proxy", "forecast")
    _check_nonneg(h, "proxy")
    with np.errstate(over="ignore", invalid="ignore"):
        val = (h - f) ** 2
    return _out(val, scalar)


def parkinson_variance(high: Any, low: Any) -> Any:
    """Parkinson (1980) range proxy (ln H/L)^2 / (4 ln 2), decimal^2 per session (R1) [X].

    Unbiased for sigma^2 per session under continuous monitoring of a driftless Brownian log price; biased low
    under discrete monitoring (-8.94% on a 200-point grid, contract §6.3 G-PARK). ``low`` must be > 0 (else
    ValueError naming ``low``) and ``high`` >= ``low`` (else naming ``high``); NaN propagates; +/-inf, bools,
    None and strings raise naming the argument.
    """
    H, L, scalar = _pair(high, low, "high", "low")
    nan = np.isnan(H) | np.isnan(L)
    if (~np.isnan(L) & (L <= 0.0)).any():
        raise ValueError("low must be > 0 (a price)")
    if (~np.isnan(H) & (H <= 0.0)).any():
        raise ValueError("high must be > 0 (a price)")
    if (~nan & (H < L)).any():
        raise ValueError("high must be >= low in every cell")
    with np.errstate(invalid="ignore", divide="ignore"):
        val = np.log(H / L) ** 2 / _FOUR_LN2
    return _out(val, scalar)


# --------------------------------------------------------------------------------------------- #
# Mincer-Zarnowitz
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class MZResult:
    """Mincer-Zarnowitz regression with a Bartlett HAC Wald test of (a, b) = (0, 1) (contract §6.1, VF10).

    ``form`` "gls" (h/f on [1/f, 1], Patton-Sheppard) or "ols" (h on [1, f]); ``a``, ``b`` the coefficients;
    ``se`` (2,), ``cov`` (2, 2) Bartlett HAC (no small-sample factor); ``wald`` ~ chi2_2 and its ``pvalue``;
    ``lags`` the HAC lag; ``nobs``. Mixed labels: every value field -> (forecast label, proxy label).
    ``diagnostics``: lag_rule, h, kernel, r2, and ``code`` when the Wald test is unavailable (NaN).
    """

    form: str
    a: float
    b: float
    se: np.ndarray
    cov: np.ndarray
    wald: float
    pvalue: float
    lags: int
    nobs: int
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "se", _ro(self.se))
        put(self, "cov", _ro(self.cov))
        for f in ("a", "b", "wald", "pvalue"):
            put(self, f, float(getattr(self, f)))
        put(self, "lags", int(self.lags))
        put(self, "nobs", int(self.nobs))
        put(self, "measures", _freeze(dict(self.measures)))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def mincer_zarnowitz(proxy: Any, forecast: Any, *, form: str = "gls", lags: Any = None, h: Any = 1,
                     forecast_label: str = "P-forecast:unknown", proxy_label: str = "P") -> MZResult:
    """Mincer-Zarnowitz regression of the proxy on the forecast with a Bartlett HAC Wald test (VF10, GV-26).

    ``form="gls"`` (default, the inferential form): h/f = a (1/f) + b + u (needs f > 0); ``form="ols"`` (the
    spec-literal levels regression, reported, oversized with a squared-return proxy): h = a + b f + u. HAC lag
    ``lags`` (default max(NW94(n), h - 1): ``h`` is the forecast horizon of overlapping observations). Wald of
    (a, b) = (0, 1) against chi2_2, p = exp(-W/2). Via ``econometrics.regression.ols(cov="HAC",
    kernel="bartlett")``.

    ``proxy`` (>= 0) and ``forecast`` are finite 1-D arrays of one length n >= 3 (NaN / +/-inf raise naming the
    argument). A constant (or otherwise degenerate) forecast raises naming ``forecast`` (the regression is not
    identified). ``lags`` an int in [0, n - 1]; ``h`` an int in [1, n]. ``forecast_label``
    ("P-forecast:<id>") and ``proxy_label`` (the target series label, default "P") label every value field.
    Returns an ``MZResult`` (outside R1).
    """
    if not isinstance(form, str) or form not in MZ_FORMS:
        raise ValueError(f"form must be one of {MZ_FORMS}, got {_short(form)}")
    flabel = _forecast_label(forecast_label, "forecast_label")
    plabel = _label(proxy_label, "proxy_label")
    y = _series_1d(proxy, "proxy")
    f = _series_1d(forecast, "forecast")
    if f.size != y.size:
        raise ValueError(f"forecast must have the length of proxy ({y.size}), got {f.size}")
    n = int(y.size)
    if n < 3:
        raise ValueError(f"proxy must hold at least 3 observations for a 2-coefficient regression, got {n}")
    _check_nonneg(y, "proxy")
    hh = _int_arg(h, "h", lower=1)
    if hh > n:
        raise ValueError(f"h must be <= n = {n} (the forecast horizon of the overlapping rows), got {hh}")
    if lags is None:
        L, rule = max(nw_lags(n), hh - 1), "max(nw1994, h - 1)"
    else:
        L, rule = _int_arg(lags, "lags", lower=0), "given"
    if L > n - 1:
        raise ValueError(f"lags must be <= n - 1 = {n - 1}, got {L}")
    if float(np.max(f)) == float(np.min(f)):
        raise ValueError("forecast is constant: the Mincer-Zarnowitz regression is not identified")
    if form == "gls":
        if (f <= 0.0).any():
            raise ValueError("forecast must be > 0 for form='gls' (h/f on [1/f, 1]); use form='ols' for a "
                             "non-positive forecast")
        Y = y / f
        X = np.column_stack([1.0 / f, np.ones(n)])
        names = ("inv_forecast", "const")
    else:
        Y = y
        X = np.column_stack([np.ones(n), f])
        names = ("const", "forecast")
    try:
        res = ols(Y, X, cov="HAC", lags=L, kernel="bartlett", names=names)
    except ValueError as exc:
        raise ValueError(f"forecast: the Mincer-Zarnowitz design is degenerate ({exc})") from None
    a, b = float(res.params[0]), float(res.params[1])
    V = np.array(res.cov, dtype=np.float64)
    diag: dict[str, Any] = {"lag_rule": rule, "h": hh, "kernel": "bartlett", "r2": float(res.r2),
                            "small_sample": False}
    d = np.array([a, b - 1.0])
    W = math.nan
    with np.errstate(all="ignore"):
        try:
            W = float(d @ np.linalg.solve(V, d))
        except np.linalg.LinAlgError:
            W = math.nan
    if math.isfinite(W) and W >= 0.0:
        p = math.exp(-0.5 * W)
    else:
        W = p = math.nan
        diag["code"] = "singular_hac_covariance"
    se = np.sqrt(np.where(np.diag(V) >= 0.0, np.diag(V), np.nan))
    fields = ("a", "b", "se", "cov", "wald", "pvalue")
    return MZResult(form=form, a=a, b=b, se=se, cov=V, wald=W, pvalue=p, lags=L, nobs=n,
                    measures={k: (flabel, plabel) for k in fields}, units=_MZ_UNITS, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Diebold-Mariano
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class DMResult:
    """Diebold-Mariano test of equal predictive accuracy on d = loss1 - loss2 (contract §6.1, VF9).

    ``stat`` DM, ``stat_hln`` the HLN-corrected statistic, ``pvalue`` two-sided (on HLN if ``hln`` else DM,
    from t_{n-1} or N(0, 1) per ``dist``), ``lrv`` the long-run variance used, ``mean_diff`` mean(d);
    ``kernel`` / ``lags`` actually used, ``fallback`` True when the uniform lrv was <= 0 and Bartlett was used;
    ``n``, ``h``. Mixed labels: every value field -> (label1, label2, proxy label). ``diagnostics``:
    kernel_requested, lags_requested, uniform_lrv (on fallback), hln_factor, code (NaN statistics).
    """

    stat: float
    stat_hln: float
    pvalue: float
    lrv: float
    mean_diff: float
    kernel: str
    lags: int
    hln: bool
    dist: str
    fallback: bool
    n: int
    h: int
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("stat", "stat_hln", "pvalue", "lrv", "mean_diff"):
            put(self, f, float(getattr(self, f)))
        for f in ("lags", "n", "h"):
            put(self, f, int(getattr(self, f)))
        put(self, "hln", bool(self.hln))
        put(self, "fallback", bool(self.fallback))
        put(self, "measures", _freeze(dict(self.measures)))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _dm_labels(labels: Any) -> tuple[str, str]:
    if not isinstance(labels, (tuple, list)) or len(labels) != 2:
        raise ValueError(f"labels must be a pair of forecast labels ('P-forecast:<id>', 'P-forecast:<id>'), got "
                         f"{_short(labels)}")
    return (_forecast_label(labels[0], "labels"), _forecast_label(labels[1], "labels"))


def diebold_mariano(loss1: Any, loss2: Any, *, h: Any = 1, kernel: str = "uniform", hln: bool = True,
                    dist: str = "t", labels: Any = ("P-forecast:model1", "P-forecast:model2"),
                    proxy_label: str = "P") -> DMResult:
    """Diebold-Mariano (1995) test on d = loss1 - loss2 with the HLN (1997) correction (VF9, ERRATA GV-25).

    lrv = ``long_run_cov(d, h - 1, kernel=kernel, demean=True).value`` (autocovariances / n); DM =
    mean(d) / sqrt(lrv / n); HLN = DM sqrt((n + 1 - 2h + h(h - 1)/n)/n); p two-sided from t_{n-1} (``dist="t"``)
    or N(0, 1) on HLN (``hln=True``) or DM. A uniform lrv <= 0 falls back to Bartlett with lag
    max(h - 1, NW94(n)) (capped at n - 1), ``fallback=True``; a final lrv <= 0 gives NaN statistics with
    ``diagnostics["code"] = "nonpositive_long_run_variance"`` (never a warning, never a raise).

    ``loss1`` / ``loss2``: finite 1-D arrays of one length n >= 2 (NaN / +/-inf raise naming the argument; mask
    first). ``h``: an int in [1, n - 1] (the HLN factor vanishes at h = n). ``labels``: the two forecast labels;
    ``proxy_label`` the target series label. Returns a ``DMResult`` (outside R1).
    """
    a = _series_1d(loss1, "loss1")
    b = _series_1d(loss2, "loss2")
    if b.size != a.size:
        raise ValueError(f"loss2 must have the length of loss1 ({a.size}), got {b.size}")
    n = int(a.size)
    if n < 2:
        raise ValueError(f"loss1 must hold at least 2 observations, got {n}")
    hh = _int_arg(h, "h", lower=1)
    if hh > n - 1:
        raise ValueError(f"h must be <= n - 1 = {n - 1} (the HLN factor vanishes at h = n), got {hh}")
    if not isinstance(kernel, str) or kernel not in DM_KERNELS:
        raise ValueError(f"kernel must be one of {DM_KERNELS}, got {_short(kernel)}")
    if not isinstance(dist, str) or dist not in DM_DISTS:
        raise ValueError(f"dist must be one of {DM_DISTS}, got {_short(dist)}")
    use_hln = _bool_arg(hln, "hln")
    lab = _dm_labels(labels)
    plabel = _label(proxy_label, "proxy_label")

    d = a - b
    L = hh - 1
    lrv = long_run_cov(d, L, kernel=kernel, demean=True).value
    diag: dict[str, Any] = {"kernel_requested": kernel, "lags_requested": L}
    used_kernel, used_L, fell_back = kernel, L, False
    if kernel == "uniform" and not lrv > 0.0:
        diag["uniform_lrv"] = float(lrv)
        used_kernel, used_L, fell_back = "bartlett", min(max(hh - 1, nw_lags(n)), n - 1), True
        lrv = long_run_cov(d, used_L, kernel="bartlett", demean=True).value
    mean = float(np.mean(d))
    factor = math.sqrt((n + 1.0 - 2.0 * hh + hh * (hh - 1.0) / n) / n)
    diag["hln_factor"] = factor
    if lrv > 0.0:
        stat = mean / math.sqrt(lrv / n)
        stat_hln = stat * factor
        rep = stat_hln if use_hln else stat
        p = float(2.0 * (special.stdtr(n - 1, -abs(rep)) if dist == "t" else special.ndtr(-abs(rep))))
    else:
        stat = stat_hln = p = math.nan
        diag["code"] = "nonpositive_long_run_variance"
    fields = ("stat", "stat_hln", "pvalue", "lrv", "mean_diff")
    return DMResult(stat=stat, stat_hln=stat_hln, pvalue=p, lrv=float(lrv), mean_diff=mean, kernel=used_kernel,
                    lags=used_L, hln=use_hln, dist=dist, fallback=fell_back, n=n, h=hh,
                    measures={k: (lab[0], lab[1], plabel) for k in fields}, units=_DM_UNITS, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# PathForecaster
# --------------------------------------------------------------------------------------------- #
class PathForecaster:
    """A ``Forecaster`` that returns a supplied table: ``variance_table[t, h - 1]`` is the forecast of
    sigma^2_{t+h} (decimal^2 per session) made at origin t (the series index).

    The table is 2-D (rows = series indices, columns = horizons 1..H_max), real; NaN cells are allowed (the
    forecast then carries ``diagnostics["code"] = "nan_in_table"``), +/-inf and bools are refused. Negative
    cells are kept (the evaluator turns a total <= 0 into NaN ``nonpositive_forecast``). ``point_in_time``:
    the caller certifies that row t uses data <= t only (default True). ``forecast`` raises ValueError naming
    ``origin`` when the table has no row for the origin and naming ``horizon`` when it has too few columns.
    ``refit`` is ignored (no parameters). model_id = ``forecaster_id``; method "provider".
    """

    def __init__(self, variance_table: Any, *, forecaster_id: str = "path", point_in_time: bool = True):
        if variance_table is None or _is_bool(variance_table):
            raise ValueError(f"variance_table must be a 2-D array of real numbers, got {_short(variance_table)}")
        raw = np.asarray(variance_table)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"variance_table must hold real numbers, got dtype {raw.dtype}")
        tab = np.array(raw, dtype=np.float64, copy=True)
        if tab.ndim != 2 or tab.shape[0] == 0 or tab.shape[1] == 0:
            raise ValueError(f"variance_table must be 2-D (origins x horizons), got shape {tab.shape}")
        if np.isinf(tab).any():
            raise ValueError("variance_table must not contain +/-inf (contract §0.2 D-inf)")
        if not isinstance(forecaster_id, str) or not forecaster_id or any(c.isspace() for c in forecaster_id):
            raise ValueError(f"forecaster_id must be a non-empty str without whitespace, got {_short(forecaster_id)}")
        tab.setflags(write=False)
        self.variance_table = tab
        self.forecaster_id = forecaster_id
        self.point_in_time = _bool_arg(point_in_time, "point_in_time")

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        t = int(window.origin_index)
        H = _int_arg(horizon, "horizon", lower=1)
        rows, cols = self.variance_table.shape
        if t >= rows:
            raise ValueError(f"origin index {t}: variance_table of forecaster {self.forecaster_id!r} has only "
                             f"{rows} rows")
        if H > cols:
            raise ValueError(f"horizon {H} exceeds the {cols} columns of variance_table of forecaster "
                             f"{self.forecaster_id!r}")
        v = self.variance_table[t, :H]
        diag = {"code": "nan_in_table"} if np.isnan(v).any() else {}
        origin = window.origin_date if window.origin_date is not None else t
        return ForecastResult(origin=origin, horizons=np.arange(1, H + 1), variance=v, method="provider",
                              model_id=self.forecaster_id, measure=_FORECAST_PREFIX + self.forecaster_id,
                              n_obs=window.n, point_in_time=self.point_in_time, lookahead=None, params={},
                              diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# rolling-origin engine
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class RollingForecasts:
    """Per-origin forecasts of every model (contract §6.1).

    ``origins`` (m,) int64 series indices; ``origin_dates`` (m,) session dates or None; ``horizon`` H;
    ``variance`` / ``total`` {model: (m, H)} per-session paths and their cumulative totals (decimal^2 per session /
    decimal^2); ``log_variance`` {model: (m, H) or None}; ``refit_log`` {model: origin ordinals refitted};
    ``point_in_time``, ``lookahead``; mixed ``measures`` (forecast fields -> the models' labels in order);
    ``diagnostics``: point_in_time_by_model, measure_by_model, window_by_model, refit_every_by_model,
    n_nan_by_model, nan_codes_by_model, nan_rows_by_model, first_origin, last_origin, step, refit_every, n,
    series_measures, rv_estimator, lookahead, initial_refit (look-ahead modes).
    """

    origins: np.ndarray
    origin_dates: np.ndarray | None
    horizon: int
    variance: Mapping[str, np.ndarray]
    total: Mapping[str, np.ndarray]
    log_variance: Mapping[str, np.ndarray | None]
    refit_log: Mapping[str, tuple[int, ...]]
    point_in_time: bool
    lookahead: str | None
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "origins", _ro(self.origins, np.int64))
        if self.origin_dates is not None:
            put(self, "origin_dates", _ro(self.origin_dates, "datetime64[D]"))
        put(self, "horizon", int(self.horizon))
        put(self, "variance", MappingProxyType({k: _ro(v) for k, v in self.variance.items()}))
        put(self, "total", MappingProxyType({k: _ro(v) for k, v in self.total.items()}))
        put(self, "log_variance", MappingProxyType({k: None if v is None else _ro(v)
                                                    for k, v in self.log_variance.items()}))
        put(self, "refit_log", MappingProxyType({k: tuple(int(i) for i in v) for k, v in self.refit_log.items()}))
        put(self, "point_in_time", bool(self.point_in_time))
        put(self, "measures", _freeze(dict(self.measures)))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


_ROLL_UNITS: Mapping[str, str] = MappingProxyType({
    "origins": "series index of each origin (the last observation the forecasts use)",
    "origin_dates": "session date of each origin (numpy datetime64[D], VF12), None for undated series",
    "horizon": "sessions after the origin",
    "variance": "decimal^2 per session (E_t sigma^2_{t+h}, h = 1..H, per model)",
    "total": "decimal^2 (cumulative forecast total variance over (t, t + h], per model)",
    "log_variance": "log of decimal^2 per session (log-space forecasters; None otherwise)",
    "refit_log": "origin ordinals (0 = first origin) at which each model was refitted",
})


def _forecaster_items(forecasters: Any) -> list[tuple[str, Any]]:
    if isinstance(forecasters, Mapping):
        items = list(forecasters.items())
    elif isinstance(forecasters, (list, tuple)):
        items = [(getattr(f, "forecaster_id", None), f) for f in forecasters]
    else:
        raise ValueError(f"forecasters must be a mapping forecaster_id -> Forecaster or a sequence of Forecasters, "
                         f"got {_short(forecasters)}")
    if not items:
        raise ValueError("forecasters must hold at least one Forecaster")
    seen: set[str] = set()
    for key, f in items:
        fid = getattr(f, "forecaster_id", None)
        if not isinstance(fid, str) or not fid or not callable(getattr(f, "forecast", None)):
            raise ValueError(f"forecasters[{key!r}] must implement Forecaster (a non-empty str forecaster_id and "
                             f"forecast(window, horizon, *, refit)), got {_short(f)}")
        if key != fid:
            raise ValueError(f"forecasters: the key {key!r} must equal the forecaster's forecaster_id {fid!r}")
        if fid in seen:
            raise ValueError(f"forecasters: duplicate forecaster_id {fid!r}")
        seen.add(fid)
    return items


def _returns_input(x: Any) -> tuple[np.ndarray, np.ndarray | None, str]:
    if isinstance(x, ReturnSeries):
        return _vector(x.values, "returns"), session_dates(x.dates, "returns"), x.measure
    if isinstance(x, (RVSeries, PriceSeries)):
        raise ValueError(f"returns must be a ReturnSeries or a 1-D array of decimal log returns, got a "
                         f"{type(x).__name__} (pass RV as rv=, prices as PriceSeries.log_returns())")
    return _series_1d(x, "returns"), None, "P"


def _rv_input(x: Any) -> tuple[np.ndarray, np.ndarray | None, str, str | None]:
    if isinstance(x, RVSeries):
        return _vector(x.values, "rv", nonneg=True), session_dates(x.dates, "rv"), x.measure, x.estimator
    if isinstance(x, (ReturnSeries, PriceSeries)):
        raise ValueError(f"rv must be an RVSeries or a 1-D array of daily realized variances, got a "
                         f"{type(x).__name__} (use ReturnSeries.squared() for squared returns)")
    if x is None or _is_bool(x):
        raise ValueError(f"rv must be a 1-D array of daily realized variances, got {_short(x)}")
    return _vector(x, "rv", nonneg=True), None, "P", None


def _window_arg(x: Any, name: str) -> int | str:
    if isinstance(x, str):
        if x == "expanding":
            return x
        raise ValueError(f"{name} must be an int >= 1 or 'expanding', got {x!r}")
    return _int_arg(x, name, lower=1)


@dataclass
class _Data:
    n: int
    dates: np.ndarray | None
    returns: np.ndarray | None
    rv: np.ndarray | None
    returns_measure: str | None
    rv_measure: str | None
    rv_estimator: str | None


def _data(returns: Any, rv: Any) -> _Data:
    if returns is None and rv is None:
        raise ValueError("returns: give returns (a ReturnSeries or an array) and / or rv (an RVSeries or an array)")
    r = rd = rlab = v = vd = vlab = est = None
    if returns is not None:
        r, rd, rlab = _returns_input(returns)
    if rv is not None:
        v, vd, vlab, est = _rv_input(rv)
    if r is not None and v is not None:
        if v.size != r.size:
            raise ValueError(f"rv must align with returns: length {v.size} vs {r.size}")
        if rd is not None and vd is not None and not np.array_equal(rd, vd):
            raise ValueError("rv must have the session dates of returns (contract §6.1: identical dates when both "
                             "series are given)")
    dates = rd if rd is not None else vd
    n = int((r if r is not None else v).size)
    return _Data(n=n, dates=dates, returns=r, rv=v, returns_measure=rlab, rv_measure=vlab, rv_estimator=est)


def _check_result(fr: Any, fid: str, t: int, H: int, origin_date: Any) -> ForecastResult:
    if not isinstance(fr, ForecastResult):
        raise ValueError(f"forecaster {fid!r}: forecast(...) at origin index {t} must return a ForecastResult, got "
                         f"{type(fr).__name__}")
    if fr.horizon < H:
        raise ValueError(f"forecaster {fid!r}: forecast at origin index {t} has {fr.horizon} horizons, horizon {H} "
                         "was requested")
    o = fr.origin
    if isinstance(o, int):
        ok = o == t
    else:
        ok = origin_date is not None and bool(o == origin_date)
    if not ok:
        want = origin_date if origin_date is not None else t
        raise ValueError(f"forecaster {fid!r}: forecast origin {o} differs from the window origin {want} (origin "
                         f"index {t}; a forecast is made at the last observation of its window, VF7)")
    return fr


def _call(f: Any, fid: str, win: ForecastInput, H: int, refit: bool, t: int, ordinal: int | None,
          date: Any) -> Any:
    try:
        return f.forecast(win, H, refit=refit)
    except Exception as exc:
        where = f"origin index {t}" + (f" (origin ordinal {ordinal})" if ordinal is not None else "")
        when = f", origin date {date}" if date is not None else ""
        exc.add_note(f"volforecast.evaluation: forecaster {fid!r} raised at {where}{when} (refit={refit})")
        raise


def rolling_origin(forecasters: Any, *, returns: Any = None, rv: Any = None, horizon: Any, window: Any = 1000,
                   min_train: Any = None, step: Any = 1, refit_every: Any = 20, first_origin: Any = None,
                   last_origin: Any = None, lookahead: Any = None) -> RollingForecasts:
    """Point-in-time rolling-origin forecasts of every model (contract §6.1, VF7, VF12).

    ``forecasters``: a mapping forecaster_id -> Forecaster (the key must equal ``forecaster_id``) or a sequence
    of Forecasters (keyed by their ids, unique). Data: ``returns`` (a ``ReturnSeries`` or a 1-D array of decimal
    log returns, taken as P) and / or ``rv`` (an ``RVSeries`` or a 1-D array of daily variances >= 0); given
    together they must align (same length; identical session dates when both are dated, else ValueError naming
    ``rv``). Series dates map to sessions by ``session_dates`` (VF12) before slicing; the window passed to a
    forecaster carries the series labels (a forecaster refuses non-P data itself, VF7).

    ``horizon`` H >= 1; ``window`` W (int: [t - W + 1, t]) or ``"expanding"`` ([0, t]; requires ``min_train``);
    a forecaster's own ``window`` / ``refit_every`` attributes override the evaluator's. ``first_origin``
    (default max(W, min_train) - 1, or min_train - 1 when expanding; never earlier), every ``step``, up to
    ``last_origin`` and while t + H <= n - 1. Refit at origin ordinal i iff i mod refit_every == 0.
    ``lookahead``: None (point in time), ``"full_sample"`` / ``"paper"`` (one initial ``refit=True`` call on
    [0, n - 1], then ``refit=False`` at every origin; never point in time).

    A forecaster that raises stops the run (exception note: forecaster, origin index, ordinal, date). A result
    that is not a ``ForecastResult``, has too few horizons, a wrong origin or a changing model_id raises
    ValueError naming the forecaster. Returns ``RollingForecasts`` (outside R1).
    """
    items = _forecaster_items(forecasters)
    H = _int_arg(horizon, "horizon", lower=1)
    W = _window_arg(window, "window")
    mt = None if min_train is None else _int_arg(min_train, "min_train", lower=1)
    st = _int_arg(step, "step", lower=1)
    k = _int_arg(refit_every, "refit_every", lower=1)
    if lookahead is not None and (not isinstance(lookahead, str) or lookahead not in LOOKAHEAD_MODES):
        raise ValueError(f"lookahead must be one of {LOOKAHEAD_MODES}, got {_short(lookahead)}")
    data = _data(returns, rv)
    n = data.n
    if W == "expanding":
        if mt is None:
            raise ValueError("min_train is required with window='expanding' (the first origin is min_train - 1)")
        default_first = mt - 1
    else:
        default_first = max(W, mt if mt is not None else 1) - 1
    if first_origin is None:
        t0 = default_first
    else:
        t0 = _int_arg(first_origin, "first_origin", lower=0)
        if t0 < default_first:
            raise ValueError(f"first_origin must be >= {default_first} (window / min_train - 1), got {t0}")
    t_end = n - 1 - H
    if last_origin is not None:
        lo = _int_arg(last_origin, "last_origin", lower=0)
        if lo < t0:
            raise ValueError(f"last_origin must be >= the first origin {t0}, got {lo}")
        t_end = min(t_end, lo)
    if t_end < t0:
        raise ValueError(f"no origin: the first origin {t0} plus horizon {H} exceeds the last series index {n - 1} "
                         f"(n = {n})")
    origins = np.arange(t0, t_end + 1, st, dtype=np.int64)

    # per-forecaster windows and cadences
    win_by: dict[str, int | str] = {}
    k_by: dict[str, int] = {}
    for fid, f in items:
        own_w = getattr(f, "window", None)
        wf = W if own_w is None else _window_arg(own_w, f"window of forecaster {fid!r}")
        if wf != "expanding" and wf > t0 + 1:
            raise ValueError(f"window {wf} of forecaster {fid!r} exceeds the {t0 + 1} observations available at the "
                             f"first origin {t0}")
        own_k = getattr(f, "refit_every", None)
        kf = k if own_k is None else _int_arg(own_k, f"refit_every of forecaster {fid!r}", lower=1)
        win_by[fid], k_by[fid] = wf, kf

    def make_input(start: int, t: int) -> ForecastInput:
        sl = slice(start, t + 1)
        return ForecastInput(origin_index=t, dates=None if data.dates is None else data.dates[sl],
                             returns=None if data.returns is None else data.returns[sl],
                             rv=None if data.rv is None else data.rv[sl], rv_estimator=data.rv_estimator,
                             returns_measure=data.returns_measure, rv_measure=data.rv_measure)

    m = origins.size
    ids = [fid for fid, _ in items]
    var = {fid: np.full((m, H), np.nan) for fid in ids}
    tot = {fid: np.full((m, H), np.nan) for fid in ids}
    logv = {fid: np.full((m, H), np.nan) for fid in ids}
    has_log = {fid: False for fid in ids}
    refits: dict[str, list[int]] = {fid: [] for fid in ids}
    pit_by = {fid: True for fid in ids}
    label_by: dict[str, str] = {}
    nan_rows: dict[str, dict[int, str]] = {fid: {} for fid in ids}
    initial: dict[str, dict[str, int]] = {}

    if lookahead is not None:
        full = make_input(0, n - 1)
        for fid, f in items:
            fr0 = _call(f, fid, full, H, True, n - 1, None, None if data.dates is None else data.dates[-1])
            if not isinstance(fr0, ForecastResult):
                raise ValueError(f"forecaster {fid!r}: the initial full-sample refit must return a ForecastResult, "
                                 f"got {type(fr0).__name__}")
            initial[fid] = {"start_index": 0, "end_index": n - 1}

    for i, t in enumerate(origins.tolist()):
        date = None if data.dates is None else data.dates[t]
        cache: dict[int, ForecastInput] = {}
        for fid, f in items:
            wf = win_by[fid]
            start = 0 if wf == "expanding" else t - wf + 1
            win = cache.get(start)
            if win is None:
                win = cache[start] = make_input(start, t)
            refit = False if lookahead is not None else (i % k_by[fid] == 0)
            fr = _check_result(_call(f, fid, win, H, refit, t, i, date), fid, t, H, date)
            if refit:
                refits[fid].append(i)
            lab = fr.measure
            if fid not in label_by:
                label_by[fid] = lab
            elif label_by[fid] != lab:
                raise ValueError(f"forecaster {fid!r}: its forecast label changed from {label_by[fid]!r} to {lab!r} "
                                 f"at origin index {t} (one model_id per model)")
            v = fr.variance[:H]
            var[fid][i] = v
            tot[fid][i] = fr.total_variance[:H]
            if fr.log_variance is not None:
                logv[fid][i] = fr.log_variance[:H]
                has_log[fid] = True
            pit_by[fid] = pit_by[fid] and bool(fr.point_in_time)
            if np.isnan(v).any():
                code = fr.diagnostics.get("code")
                if isinstance(code, tuple):
                    code = next((c for c in code if isinstance(c, str) and c), None)
                nan_rows[fid][t] = code if isinstance(code, str) and code else "nan_forecast"

    pit = lookahead is None and all(pit_by.values())
    nan_codes: dict[str, dict[str, int]] = {}
    for fid in ids:
        counts: dict[str, int] = {}
        for code in nan_rows[fid].values():
            counts[code] = counts.get(code, 0) + 1
        nan_codes[fid] = counts
    labels = tuple(label_by[fid] for fid in ids)
    diagnostics: dict[str, Any] = {
        "point_in_time_by_model": dict(pit_by), "measure_by_model": dict(label_by),
        "window_by_model": dict(win_by), "refit_every_by_model": dict(k_by),
        "n_nan_by_model": {fid: len(nan_rows[fid]) for fid in ids}, "nan_codes_by_model": nan_codes,
        "nan_rows_by_model": nan_rows, "first_origin": int(t0), "last_origin": int(origins[-1]), "step": st,
        "refit_every": k, "window": W, "min_train": mt, "n": n, "lookahead": lookahead,
        "series_measures": {**({"returns": data.returns_measure} if data.returns is not None else {}),
                            **({"rv": data.rv_measure} if data.rv is not None else {})},
        "rv_estimator": data.rv_estimator,
    }
    if lookahead is not None:
        diagnostics["initial_refit"] = initial
    return RollingForecasts(
        origins=origins, origin_dates=None if data.dates is None else data.dates[origins], horizon=H,
        variance=var, total=tot, log_variance={fid: (logv[fid] if has_log[fid] else None) for fid in ids},
        refit_log={fid: tuple(refits[fid]) for fid in ids}, point_in_time=pit, lookahead=lookahead,
        measures={"variance": labels, "total": labels, "log_variance": labels}, units=_ROLL_UNITS,
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# evaluator
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class SummaryRow:
    """One (model, horizon) row of the V7 evaluation table (contract §6.1).

    ``n`` finite rows used (``n_nan`` excluded: NaN or non-positive forecasts); ``qlike_patton`` mean Patton
    QLIKE; ``qlike_normalized`` mean normalized QLIKE over the finite rows with a positive target
    (``n_qlike_excluded`` zero-target rows, GV-24); ``mse``; ``mz_ols`` / ``mz_gls`` the MZ results (None with
    ``diagnostics["mz_<form>_code"]`` / ``["mz_<form>_reason"]`` when not computable). Mixed labels: value
    fields -> (model label, target label).
    """

    model_id: str
    horizon: int
    n: int
    n_nan: int
    qlike_patton: float
    qlike_normalized: float
    n_qlike_excluded: int
    mse: float
    mz_ols: MZResult | None
    mz_gls: MZResult | None
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("horizon", "n", "n_nan", "n_qlike_excluded"):
            put(self, f, int(getattr(self, f)))
        for f in ("qlike_patton", "qlike_normalized", "mse"):
            put(self, f, float(getattr(self, f)))
        put(self, "measures", _freeze(dict(self.measures)))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


_ROW_UNITS: Mapping[str, str] = MappingProxyType({
    "horizon": "sessions", "n": "origins (finite rows used)", "n_nan": "origins (NaN or non-positive forecasts)",
    "qlike_patton": "ln(decimal^2) plus a dimensionless ratio (mean Patton QLIKE on total variance)",
    "qlike_normalized": "dimensionless (mean normalized QLIKE over rows with a positive target)",
    "n_qlike_excluded": "origins (finite rows with a zero target, excluded from the normalized mean)",
    "mse": "decimal^4 (mean squared error of total variance)",
    "mz_ols": "MZResult (levels form)", "mz_gls": "MZResult (Patton-Sheppard form)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class DMMatrix:
    """Pairwise Diebold-Mariano tests on the Patton losses at one horizon (contract §6.1).

    ``models`` (m,); ``stat`` / ``stat_hln`` (m, m) with entry (i, j) the test of loss_i - loss_j (negative:
    model i more accurate; antisymmetric) and NaN diagonal; ``pvalue`` (m, m) symmetric; ``n_pairwise`` (m, m)
    the rows where both losses are finite. ``diagnostics["pairs"]``: per (i, j), i < j, kernel, lags, fallback
    and code. Mixed labels: (model labels..., target label).
    """

    models: tuple[str, ...]
    h: int
    stat: np.ndarray
    stat_hln: np.ndarray
    pvalue: np.ndarray
    n_pairwise: np.ndarray
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "models", tuple(self.models))
        put(self, "h", int(self.h))
        for f in ("stat", "stat_hln", "pvalue"):
            put(self, f, _ro(getattr(self, f)))
        put(self, "n_pairwise", _ro(self.n_pairwise, np.int64))
        put(self, "measures", _freeze(dict(self.measures)))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


_DMM_UNITS: Mapping[str, str] = MappingProxyType({
    "stat": "dimensionless (DM of loss_i - loss_j)", "stat_hln": "dimensionless (HLN of loss_i - loss_j)",
    "pvalue": "probability (two-sided)", "n_pairwise": "origins where both losses are finite",
    "h": "sessions",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class EvaluationResult:
    """Rolling-origin evaluation on total variance (contract §6.1).

    ``horizons``; ``origins`` / ``origin_dates`` (shared by every horizon); ``forecast_tv`` {model: {H: (m,)}}
    (NaN where the forecast is NaN or non-positive); ``target_tv`` {H: (m,)} = sum of the proxy over
    (t, t + H]; ``loss`` {model: {H: {"patton", "normalized", "mse"}}}; ``summary`` (SummaryRow per model and
    horizon, models outer); ``dm`` {H: DMMatrix}; ``refit_log``; ``point_in_time``; ``lookahead``; ``proxy``;
    mixed ``measures``; ``diagnostics`` (point_in_time_by_model, nonpositive_forecasts {model: {H: origin
    indices}}, forecast_codes {model: {H: {code: count}}}, proxy_estimator, rolling (the engine's diagnostics)).
    ``summary_table()`` prints the V7 table.
    """

    horizons: tuple[int, ...]
    origins: np.ndarray
    origin_dates: np.ndarray | None
    forecast_tv: Mapping[str, Mapping[int, np.ndarray]]
    target_tv: Mapping[int, np.ndarray]
    loss: Mapping[str, Mapping[int, Mapping[str, np.ndarray]]]
    summary: tuple[SummaryRow, ...]
    dm: Mapping[int, DMMatrix]
    refit_log: Mapping[str, tuple[int, ...]]
    point_in_time: bool
    lookahead: str | None
    proxy: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "horizons", tuple(int(h) for h in self.horizons))
        put(self, "origins", _ro(self.origins, np.int64))
        if self.origin_dates is not None:
            put(self, "origin_dates", _ro(self.origin_dates, "datetime64[D]"))
        put(self, "forecast_tv", MappingProxyType({
            m: MappingProxyType({int(h): _ro(a) for h, a in d.items()}) for m, d in self.forecast_tv.items()}))
        put(self, "target_tv", MappingProxyType({int(h): _ro(a) for h, a in self.target_tv.items()}))
        put(self, "loss", MappingProxyType({
            m: MappingProxyType({int(h): MappingProxyType({k: _ro(a) for k, a in forms.items()})
                                 for h, forms in d.items()})
            for m, d in self.loss.items()}))
        put(self, "summary", tuple(self.summary))
        put(self, "dm", MappingProxyType(dict(self.dm)))
        put(self, "refit_log", MappingProxyType({k: tuple(v) for k, v in self.refit_log.items()}))
        put(self, "point_in_time", bool(self.point_in_time))
        put(self, "measures", _freeze(dict(self.measures)))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))

    def summary_table(self) -> str:
        """The V7 evaluation table as plain text: one row per (model, H) with n, the mean QLIKE (Patton and
        normalized), MSE, the MZ GLS (a, b, p) and the MZ levels p."""
        def num(x: Any, fmt: str) -> str:
            return "nan" if x is None or not math.isfinite(x) else format(x, fmt)

        head = (f"{'model':<16} {'H':>4} {'n':>6} {'n_nan':>6} {'QLIKE_patton':>14} {'QLIKE_norm':>12} "
                f"{'MSE':>12} {'MZ_gls_a':>12} {'MZ_gls_b':>9} {'MZ_gls_p':>9} {'MZ_ols_p':>9}")
        lines = [f"V7 evaluation table (proxy {self.proxy}; total variance over (t, t + H]; lookahead "
                 f"{self.lookahead}; point_in_time {self.point_in_time})", head, "-" * len(head)]
        for r in self.summary:
            g, o = r.mz_gls, r.mz_ols
            lines.append(
                f"{r.model_id:<16} {r.horizon:>4} {r.n:>6} {r.n_nan:>6} {num(r.qlike_patton, '.6f'):>14} "
                f"{num(r.qlike_normalized, '.6f'):>12} {num(r.mse, '.4e'):>12} "
                f"{num(None if g is None else g.a, '.4e'):>12} {num(None if g is None else g.b, '.4f'):>9} "
                f"{num(None if g is None else g.pvalue, '.4f'):>9} {num(None if o is None else o.pvalue, '.4f'):>9}")
        return "\n".join(lines)


_EVAL_UNITS: Mapping[str, str] = MappingProxyType({
    "horizons": "sessions after the origin",
    "origins": "series index of each origin",
    "origin_dates": "session date of each origin (numpy datetime64[D]) or None",
    "forecast_tv": "decimal^2 (forecast total variance over (t, t + H])",
    "target_tv": "decimal^2 (proxy summed over the sessions (t, t + H])",
    "loss": "Patton QLIKE ln(decimal^2) + ratio; normalized QLIKE dimensionless; MSE decimal^4",
    "summary": "per-row units in SummaryRow.units",
    "dm": "dimensionless statistics and probabilities (DMMatrix.units)",
    "refit_log": "origin ordinals",
})


def _horizons_arg(x: Any) -> tuple[int, ...]:
    if isinstance(x, (str, bytes)) or not hasattr(x, "__iter__"):
        raise ValueError(f"horizons must be a non-empty sequence of distinct ints >= 1, got {_short(x)}")
    hs = tuple(x)
    if not hs:
        raise ValueError("horizons must be a non-empty sequence of distinct ints >= 1")
    out = tuple(_int_arg(h, "horizons", lower=1) for h in hs)
    if len(set(out)) != len(out):
        raise ValueError(f"horizons must be distinct, got {out}")
    return out


def _dm_matrix(models: list[str], labels: list[str], plabel: str, H: int,
               patton: Mapping[str, np.ndarray]) -> DMMatrix:
    k = len(models)
    stat = np.full((k, k), np.nan)
    stat_hln = np.full((k, k), np.nan)
    pval = np.full((k, k), np.nan)
    npair = np.zeros((k, k), dtype=np.int64)
    pairs: dict[str, Any] = {}
    for i in range(k):
        npair[i, i] = int(np.count_nonzero(np.isfinite(patton[models[i]])))
        for j in range(i + 1, k):
            li, lj = patton[models[i]], patton[models[j]]
            mask = np.isfinite(li) & np.isfinite(lj)
            cnt = int(mask.sum())
            npair[i, j] = npair[j, i] = cnt
            key = f"{models[i]}|{models[j]}"
            if cnt < H + 1 or cnt < 2:
                pairs[key] = {"code": "insufficient_pairs", "n_pairwise": cnt}
                continue
            res = diebold_mariano(li[mask], lj[mask], h=H, labels=(labels[i], labels[j]), proxy_label=plabel)
            stat[i, j], stat[j, i] = res.stat, -res.stat
            stat_hln[i, j], stat_hln[j, i] = res.stat_hln, -res.stat_hln
            pval[i, j] = pval[j, i] = res.pvalue
            pairs[key] = {"kernel": res.kernel, "lags": res.lags, "fallback": res.fallback,
                          "code": res.diagnostics.get("code"), "n_pairwise": cnt}
    lab = tuple(labels) + (plabel,)
    return DMMatrix(models=tuple(models), h=H, stat=stat, stat_hln=stat_hln, pvalue=pval, n_pairwise=npair,
                    measures={"stat": lab, "stat_hln": lab, "pvalue": lab}, units=_DMM_UNITS,
                    diagnostics={"pairs": pairs, "loss": "patton", "kernel": "uniform", "hln": True,
                                 "dist": "t"})


def evaluate(forecasters: Any, *, returns: Any = None, rv: Any = None, proxy: str = "rv", horizons: Any = (1,),
             window: Any = 1000, min_train: Any = None, step: Any = 1, refit_every: Any = 20,
             first_origin: Any = None, lookahead: Any = None) -> EvaluationResult:
    """Rolling-origin evaluation of variance forecasts on total variance (contract §6.1, VF7-VF10).

    Runs ``rolling_origin`` with horizon max(horizons) (all horizons share the origins). ``proxy``: ``"rv"``
    (the ``rv`` series; an ``RVSeries`` built by the caller, e.g. estimator ``"parkinson"``, is an "rv") or
    ``"squared_returns"`` (r^2 of ``returns``). Target TV(t, H) = sum_{s=t+1}^{t+H} proxy_s; forecast
    TV = ``ForecastResult.total_at(H)``; a TV <= 0 becomes NaN with code ``nonpositive_forecast``. Losses per
    origin: Patton and normalized QLIKE and MSE; summary rows per model and H (means on the model's finite rows;
    the normalized mean excludes zero targets); MZ ("ols" and "gls", lags max(NW94, H - 1)) on the model's
    finite rows; DM matrices on the Patton losses (uniform + HLN, the pairwise finite mask). Labels: forecasts
    -> the models' labels, targets -> the proxy series label, losses / summary / DM -> both.

    ``horizons``: distinct ints >= 1. Other arguments as ``rolling_origin``. Returns an ``EvaluationResult``.
    """
    hs = _horizons_arg(horizons)
    if not isinstance(proxy, str) or proxy not in PROXIES:
        raise ValueError(f"proxy must be one of {PROXIES}, got {_short(proxy)}")
    if proxy == "rv" and rv is None:
        raise ValueError("rv: proxy='rv' needs the rv series (an RVSeries or an array)")
    if proxy == "squared_returns" and returns is None:
        raise ValueError("returns: proxy='squared_returns' needs the returns series")
    roll = rolling_origin(forecasters, returns=returns, rv=rv, horizon=max(hs), window=window,
                          min_train=min_train, step=step, refit_every=refit_every, first_origin=first_origin,
                          lookahead=lookahead)
    data = _data(returns, rv)                                 # validated already; values for the proxy
    if proxy == "rv":
        px, plabel, est = data.rv, data.rv_measure, data.rv_estimator
    else:
        px, plabel, est = data.returns * data.returns, data.returns_measure, "squared_returns"
    origins = roll.origins
    models = list(roll.variance)
    labels = [roll.diagnostics["measure_by_model"][m] for m in models]
    target: dict[int, np.ndarray] = {}
    for H in hs:
        win = sliding_window_view(px[1:], H)
        target[H] = np.sum(win[origins], axis=1)

    forecast_tv: dict[str, dict[int, np.ndarray]] = {}
    loss: dict[str, dict[int, dict[str, np.ndarray]]] = {}
    nonpos: dict[str, dict[int, tuple[int, ...]]] = {}
    codes: dict[str, dict[int, dict[str, int]]] = {}
    summary: list[SummaryRow] = []
    nan_rows = roll.diagnostics["nan_rows_by_model"]
    for m, mlab in zip(models, labels):
        forecast_tv[m], loss[m], nonpos[m], codes[m] = {}, {}, {}, {}
        for H in hs:
            f = np.array(roll.total[m][:, H - 1], dtype=np.float64)
            nan0 = np.isnan(f)
            bad = ~nan0 & (f <= 0.0)
            f[bad] = np.nan
            y = target[H]
            fin = np.isfinite(f)
            pat = np.full(f.shape, np.nan)
            nor = np.full(f.shape, np.nan)
            sq = np.full(f.shape, np.nan)
            pat[fin] = _patton(y[fin], f[fin])
            nor[fin] = _normalized(y[fin], f[fin])
            with np.errstate(over="ignore"):
                sq[fin] = (y[fin] - f[fin]) ** 2
            forecast_tv[m][H] = f
            loss[m][H] = {"patton": pat, "normalized": nor, "mse": sq}
            nonpos[m][H] = tuple(int(t) for t in origins[bad])
            cnt: dict[str, int] = {}
            for t in origins[nan0].tolist():
                c = nan_rows[m].get(int(t), "nan_forecast")
                cnt[c] = cnt.get(c, 0) + 1
            if bad.any():
                cnt["nonpositive_forecast"] = int(bad.sum())
            codes[m][H] = cnt
            n_fin = int(fin.sum())
            pos = fin & (y > 0.0)
            row_diag: dict[str, Any] = {"n_nonpositive": int(bad.sum()), "codes": cnt}
            mz: dict[str, MZResult | None] = {}
            for form in ("ols", "gls"):
                try:
                    mz[form] = mincer_zarnowitz(y[fin], f[fin], form=form, h=H, forecast_label=mlab,
                                                proxy_label=plabel)
                except ValueError as exc:
                    mz[form] = None
                    row_diag[f"mz_{form}_code"] = "mz_unavailable"
                    row_diag[f"mz_{form}_reason"] = str(exc)
            if n_fin == 0:
                row_diag["code"] = "no_finite_rows"
            vlab = (mlab, plabel)
            summary.append(SummaryRow(
                model_id=m, horizon=H, n=n_fin, n_nan=int(f.size - n_fin), qlike_patton=_mean(pat[fin]),
                qlike_normalized=_mean(nor[pos]), n_qlike_excluded=int(np.count_nonzero(fin & ~(y > 0.0))),
                mse=_mean(sq[fin]), mz_ols=mz["ols"], mz_gls=mz["gls"],
                measures={k: vlab for k in ("qlike_patton", "qlike_normalized", "mse", "mz_ols", "mz_gls")},
                units=_ROW_UNITS, diagnostics=row_diag))

    dm = {H: _dm_matrix(models, labels, plabel, H, {m: loss[m][H]["patton"] for m in models}) for H in hs}
    lab_models = tuple(labels)
    mixed = lab_models + (plabel,)
    diagnostics = {
        "point_in_time_by_model": roll.diagnostics["point_in_time_by_model"], "nonpositive_forecasts": nonpos,
        "forecast_codes": codes, "proxy_estimator": est, "proxy_measure": plabel, "rolling": roll.diagnostics,
    }
    return EvaluationResult(
        horizons=hs, origins=origins, origin_dates=roll.origin_dates, forecast_tv=forecast_tv, target_tv=target,
        loss=loss, summary=tuple(summary), dm=dm, refit_log=roll.refit_log, point_in_time=roll.point_in_time,
        lookahead=roll.lookahead, proxy=proxy,
        measures={"forecast_tv": lab_models, "target_tv": (plabel,), "loss": mixed, "summary": mixed, "dm": mixed},
        units=_EVAL_UNITS, diagnostics=diagnostics)
