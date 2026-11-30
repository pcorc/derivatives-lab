"""Estimators of the normal volatility and of Bachelier's coefficient of instability k (catalog BA.C13) [M].

Purpose
    Estimate sigma_n (and the paper's k) from a series of deviations X observed up to the forecast origin, with
    the day unit explicit (BA-16) and the drift removed before the mean absolute deviation (BA-14), plus the
    paper's normality diagnostic and the explicit unit converters. The module is named ``estimation`` (not
    ``calibration``, which would collide with the ``dlab.calibration`` package; contract deviation (2)).

Equations (dX = diff(X), n = len(dX), dt the sampling step in the caller's time unit)
    sigma_n_hat   = std(dX, ddof = 1) / sqrt(dt)                      (spec §3.12; per sqrt(time unit))
    k_hat         = mean|dX - mean dX| / (2 sqrt(dt))                  (BA-14: demeaned; E|Z| = sigma sqrt(2/pi),
                                                                        so E|dX| / 2 = k sqrt(dt) for driftless dX)
    normality_ratio = k_hat sqrt(2 pi) / sigma_n_hat                   (~ 1 under normality; Geary's ratio
                                                                        times sqrt(pi/2))
    sigma_n = k sqrt(2 pi), k = sigma_n / sqrt(2 pi)                   (spec §3.0)
    per_sqrt_day_to_per_sqrt_year(x) = x sqrt(days_per_year)           (explicit converter; ACT/365F default)
    TRADING_DAYS_1900 = 307 trading days per year in the paper; TRADING_TO_CALENDAR_1900 = DAYS_PER_YEAR / 307
    calendar days per trading day (365/307 = 1.18893). On the paper's trading-day differences the
    calendar-day k is k_hat(X, dt = TRADING_TO_CALENDAR_1900) (k = 5), while dt = 1 returns a_1 = 5 sqrt(365/307)
    = 5.4519 (BA-14, BA-16: the errata MC 5.4493 -> 4.9976).
    Drift: std demeans, the spec's mean|dX| does not, so with a drift of 5 c per step and sd 5 sqrt(2 pi)
    sqrt(365/307) the undemeaned ratio is biased to 1.0662; k_hat demeans and is not (BA-14).

Units
    X in price units (the paper: centimes); dt in the caller's time unit (paper data: calendar days, so k is per
    sqrt(calendar day); dlab convention: years, so sigma_n is per sqrt(year)); results per sqrt(that unit).
    ``dt`` is mandatory (BA-16): there is no default unit.

Measure
    "P" (estimates from observed or simulated physical data; contract BA3). The functions return Python floats /
    R1 arrays; the label is this docstring's.

Point-in-time
    Every estimator uses only the observations it is given; pass the data up to (and including) the forecast
    origin. No smoothing, no look-ahead, no implicit resampling (conventions §7; contract §0.5 (3)).

Input policy
    X: a 1-D array of at least 3 finite-or-NaN reals (two increments for ddof = 1; fewer raises naming X);
    +/-inf, bools, None, strings raise naming X; NaN propagates (the estimate is NaN: missing values are never
    skipped, L10). dt: a finite real > 0 (None, NaN, inf, bools raise naming dt; omitting it is a TypeError of
    the keyword-only signature). ``sigma_n_from_k``, ``k_from_sigma_n`` and ``per_sqrt_day_to_per_sqrt_year``
    follow R1; negative k / sigma_n / x raise; days_per_year must be a finite real > 0.

Sources: SPEC_bachelier_1900 §3.0, §3.12; catalog BA.C13; Phase 8 interface contract §0.3 BA3, BA10, §3.1,
    §3.2 BL-G11, BL-G18; ERRATA BA-06, BA-14, BA-16. Tag [M].

Limitations
    * The estimators assume increments of a driftless (or drift-removed) ABM sampled on a regular grid; they do
      not model weekends, jumps or microstructure noise.
    * The normality ratio is a diagnostic, not a test: its sampling sd is about 0.33 / sqrt(n).
    * Paper-unit conversions live here and in ``carry`` / ``replication`` only (contract BA10).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_real_array, to_output
from ..core.daycount import DAYS_PER_YEAR
from .primes import _arr, _nonneg, _num

__all__ = [
    "sigma_n_hat", "k_hat", "normality_ratio", "sigma_n_from_k", "k_from_sigma_n", "per_sqrt_day_to_per_sqrt_year",
    "TRADING_DAYS_1900", "TRADING_TO_CALENDAR_1900",
]

#: trading days per year in Bachelier (1900) (a named paper constant; contract BA10)
TRADING_DAYS_1900 = 307
#: calendar days per trading day in the paper, DAYS_PER_YEAR / TRADING_DAYS_1900 = 365/307
TRADING_TO_CALENDAR_1900 = DAYS_PER_YEAR / TRADING_DAYS_1900

#: measure label of every estimate (contract BA3)
MEASURE = "P"
_SQ2PI = math.sqrt(2.0 * math.pi)


def _increments(X: Any, dt: Any) -> tuple[np.ndarray, float]:
    if dt is None:
        raise ValueError("dt must be given (the sampling step in the caller's time unit; BA-16: no default unit)")
    step = _num(dt, "dt")
    if not step > 0.0:
        raise ValueError(f"dt must be > 0 (the sampling step), got {step!r}")
    a = as_real_array(X, "X")
    if a.ndim != 1:
        raise ValueError(f"X must be a one-dimensional series of levels, got shape {a.shape}")
    if np.any(np.isinf(a)):
        raise ValueError("X must be finite or NaN (+/-inf refused)")
    if a.size < 3:
        raise ValueError(f"X must hold at least 3 observations (2 increments), got {a.size}")
    return np.diff(a), step


def sigma_n_hat(X, *, dt) -> float:
    """std(dX, ddof=1)/sqrt(dt), dX = diff(X) (per sqrt of dt's time unit; spec §3.12). NaN in X gives NaN.
    measure "P"."""
    dX, step = _increments(X, dt)
    return float(np.std(dX, ddof=1) / math.sqrt(step))


def k_hat(X, *, dt) -> float:
    """Bachelier's k: mean|dX - mean dX| / (2 sqrt(dt)) (demeaned, BA-14; per sqrt of dt's time unit, BA-16).
    NaN in X gives NaN. measure "P"."""
    dX, step = _increments(X, dt)
    return float(np.mean(np.abs(dX - np.mean(dX))) / (2.0 * math.sqrt(step)))


def normality_ratio(X, *, dt) -> float:
    """k_hat sqrt(2 pi) / sigma_n_hat (~ 1 for normal increments; dimensionless; dt cancels but is still
    validated). measure "P"."""
    dX, step = _increments(X, dt)
    mad = float(np.mean(np.abs(dX - np.mean(dX))))
    sd = float(np.std(dX, ddof=1))
    return mad / 2.0 * _SQ2PI / sd if sd > 0.0 else math.nan


def sigma_n_from_k(k):
    """sigma_n = k sqrt(2 pi) (same time unit as k); k >= 0; R1; NaN propagates."""
    scalar = all_scalar(k)
    ka = _arr(k, "k")
    _nonneg(ka, "k", "coefficient of instability, price units per sqrt(time unit)")
    return to_output(ka * _SQ2PI, scalar, shape=ka.shape)


def k_from_sigma_n(sigma_n):
    """k = sigma_n / sqrt(2 pi) (same time unit as sigma_n); sigma_n >= 0; R1; NaN propagates."""
    scalar = all_scalar(sigma_n)
    sa = _arr(sigma_n, "sigma_n")
    _nonneg(sa, "sigma_n", "normal volatility, price units per sqrt(time unit)")
    return to_output(sa / _SQ2PI, scalar, shape=sa.shape)


def per_sqrt_day_to_per_sqrt_year(x, *, days_per_year=DAYS_PER_YEAR):
    """Convert a volatility per sqrt(day) to per sqrt(year): x sqrt(days_per_year) (default ACT/365F
    ``DAYS_PER_YEAR``; pass the convention explicitly for any other). x >= 0; R1 over x; NaN propagates."""
    dpy = _num(days_per_year, "days_per_year")
    if not dpy > 0.0:
        raise ValueError(f"days_per_year must be > 0, got {dpy!r}")
    scalar = all_scalar(x)
    xa = _arr(x, "x")
    _nonneg(xa, "x", "a volatility per sqrt(day)")
    return to_output(xa * math.sqrt(dpy), scalar, shape=xa.shape)
