"""The forecast bridge: price a European option at the Black-Scholes volatility that matches a P-forecast's
total variance [M].

Purpose
    ``forecast_value`` turns a P-measure variance forecast (``ForecastResult``) into a Black-Scholes value: the
    "what is this option worth if realized variance equals the forecast" bridge of SPEC_GREEKS §3.9 / §6 A13.
    The result is a P-forecast-labelled number, not a Q price (exposure and attribution refuse it by design).

Equations (VF11; ERRATA GV-15, GV-23)
    n        = sessions in (asof, expiry] (``core.daycount.busdays_between(..., inclusive="end")``) or the given
               ``sessions``;
    TV(n)    = forecast.total_at(n) = sum_{h=1}^{n} E_t sigma^2_{t+h}          (decimal^2)
               with (asof, expiry) the forecast's origin is checked against asof (VF12): an origin AFTER asof
               raises naming ``forecast`` (look-ahead); an origin g sessions before asof (g =
               ``busdays_between(origin, asof, inclusive="end")``, 0 < g <= ``max_stale_sessions``, default 3)
               gives TV = total_at(g + n) - total_at(g), flagged ``stale_origin`` / ``gap_sessions``; g above the
               maximum raises naming ``asof``. An ordinal (int) origin has g = 0. With ``sessions=n`` the n
               sessions count from the forecast's own origin (no asof to check against: the caller's choice).
    sigma_BS = sqrt(TV(n) / T_cal)  (``core.daycount.total_variance_match``; sigma_BS^2 T_cal = TV exactly)
    V        = ``greeks.bsm.price(S, K, T_cal, r, sigma_BS, q, right)``; price, discounting and carry all use
               T_cal (ACT/365F), never n / A (catalog GV.C23's "tau basis = n/A" is superseded, GV-15).
    For a flat per-session forecast v, sigma_BS = sqrt(n v / T_cal) is NOT flat in n (weekends, holidays: 0.125
    Fri -> Mon vs 0.217 Thu -> Fri at v = 0.18^2/252, GV-23); flatness and long-run limits hold on the session
    basis (the per-session path, sqrt(A v)).

Units
    S, K currency; T_cal ACT/365F years; r, q decimal per year; sigma_BS decimal per sqrt(year) (ACT/365F);
    TV decimal^2; price currency; Greeks raw calculus per ``dlab.core.result.GREEK_UNITS`` (vega per 1.00 of
    sigma_BS, theta per calendar year at fixed sigma_BS).

Labels
    ``PricingResult.measure`` = the forecast's ``"P-forecast:<model_id>"``; ``model_id`` =
    ``"black_scholes:forecast_bridge"`` (a NEW PricingResult: the label is validated at construction).
    ``diagnostics``: sigma_bs, total_variance, n_sessions, T_cal, forecast_model_id, forecast_origin,
    gap_sessions and stale_origin (VF12; 0 / False for ``sessions=n``), no_sessions, greeks_note ("sticky-sigma at
    sigma_BS; theta is not forecast-consistent"), and ``code`` when the price is NaN, plus bsm's own diagnostics.

Input policy
    ``forecast`` a ``ForecastResult`` (sits in the frozen functional signature's sigma slot: recorded deviation
    §12 (20); ``numerical_greeks`` never drives this function). ``T`` a real scalar >= 0 (T = 0 prices the payoff
    and needs n = 0). Exactly one of ``sessions`` (an int >= 0) or (``asof``, ``expiry``) (session dates; an
    intraday instant raises; then |T - year_fraction(asof, expiry)| <= one calendar day, else ValueError naming
    ``T``). n (g + n for a stale origin) > forecast H raises naming ``sessions``; a dated forecast origin after
    ``asof`` raises naming ``forecast``; a gap g > ``max_stale_sessions`` (an int >= 0) raises naming ``asof``.
    n = 0 with T > 0 gives sigma_BS = 0 (the forward-moneyness limit of bsm) with flag ``no_sessions``. A NaN
    total (a forecast NaN cell with its code) gives a NaN price with that code; a negative total gives NaN with
    code ``negative_total_variance``. S, K, r, q follow R1 (broadcast; bsm validates them, +/-inf raises naming
    the argument).

Sources: Phase 6 interface contract §0.3 VF11, VF12, §0.5, §6.2, §6.3, §12 (20); SPEC_GREEKS_DISTRIBUTIONS_
    VOLFORECAST Track V §3.9 (bridge), §6 A13; specs/COMPONENT_CATALOG.md GV.C23; docs/conventions.md §1 (total
    variance, ACT/365F); ERRATA GV-15 (sessions vs calendar time), GV-23 (sigma_BS is not flat in n). Tag [M].

Limitations
    * Greeks are sticky-sigma at sigma_BS: theta and the time decay are not forecast-consistent (a day later the
      forecast and n change); the Greeks are labelled with the forecast's P label, not Q.
    * The bridge prices the forecast mean of total variance (no variance-of-variance / convexity adjustment).
    * Holidays come from the caller's list (no built-in calendar, L1).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core.daycount import DAYS_PER_YEAR, busdays_between, total_variance_match, year_fraction
from ..core.result import PricingResult
from ..greeks import bsm
from .base import ForecastResult, session_date

__all__ = ["BRIDGE_MODEL_ID", "GREEKS_NOTE", "forecast_value"]

#: model_id of every bridge result
BRIDGE_MODEL_ID = "black_scholes:forecast_bridge"
#: the Greeks caveat recorded in every result
GREEKS_NOTE = "sticky-sigma at sigma_BS; theta is not forecast-consistent"
#: slack on the one-calendar-day T check (rounding of the ACT/365F fractions)
_DAY_SLACK = 1e-12


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _scalar_T(T: Any) -> float:
    if T is None or isinstance(T, (bool, np.bool_)):
        raise ValueError(f"T must be a real scalar >= 0 (ACT/365F years), got {_short(T)}")
    if isinstance(T, np.ndarray):
        if T.ndim != 0 or T.dtype.kind not in "iuf":
            raise ValueError(f"T must be a real scalar >= 0 (ACT/365F years), got {_short(T)}")
        T = T[()]
    if not isinstance(T, (int, float, np.integer, np.floating)):
        raise ValueError(f"T must be a real scalar >= 0 (ACT/365F years), got {_short(T)}")
    v = float(T)
    if not math.isfinite(v):
        raise ValueError(f"T must be finite (contract §0.2 D-inf; NaN refused), got {v!r}")
    if v < 0.0:
        raise ValueError(f"T must be >= 0, got {v!r}")
    return v


def _code_of(diag: Any) -> str | None:
    """The reason code of a forecast's diagnostics: a non-empty str, or the first one of a tuple of codes."""
    c = diag.get("code") if hasattr(diag, "get") else None
    if isinstance(c, tuple):
        c = next((e for e in c if isinstance(e, str) and e), None)
    return c if isinstance(c, str) and c else None


def _sessions(n: Any) -> int:
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise ValueError(f"sessions must be an int >= 0 (close-to-close sessions to expiry), got {_short(n)}")
    if int(n) < 0:
        raise ValueError(f"sessions must be an int >= 0, got {int(n)}")
    return int(n)


def _gap_sessions(forecast: ForecastResult, asof: Any, holidays: Any, weekmask: str, max_stale: Any) -> int:
    """VF12 gap g = sessions in (origin, asof] of a dated forecast (0 for an ordinal origin); an origin after asof
    raises naming ``forecast`` (look-ahead), g > ``max_stale_sessions`` raises naming ``asof``."""
    if isinstance(max_stale, (bool, np.bool_)) or not isinstance(max_stale, (int, np.integer)) or int(max_stale) < 0:
        raise ValueError(f"max_stale_sessions must be an int >= 0, got {_short(max_stale)}")
    origin = forecast.origin
    if isinstance(origin, (int, np.integer)):
        return 0
    o = np.datetime64(origin, "D")
    if o > asof:
        raise ValueError(f"forecast origin {o} of {forecast.model_id!r} is after asof {asof}: the forecast used data "
                         "after asof (point-in-time violation, contract VF12)")
    g = int(busdays_between(o, asof, holidays, weekmask=weekmask, inclusive="end"))
    if g > int(max_stale):
        raise ValueError(f"asof {asof}: the forecast origin {o} of {forecast.model_id!r} is {g} sessions before asof, "
                         f"more than max_stale_sessions={int(max_stale)} (contract VF12)")
    return g


def forecast_value(S: Any, K: Any, T: Any, r: Any, forecast: Any, q: Any = 0.0, right: Any = "call", *,
                   sessions: Any = None, asof: Any = None, expiry: Any = None, holidays: Any = (),
                   weekmask: str = "1111100", max_stale_sessions: int = 3, greeks: bool = False,
                   order: int = 1) -> PricingResult:
    """Black-Scholes value at the volatility that matches the forecast's total variance (module docstring).

    sigma_BS = sqrt(TV / T) with TV = ``forecast.total_at(g + n) - forecast.total_at(g)`` (g = 0 unless a dated
    call meets a stale origin, VF12); price = ``greeks.bsm.price(S, K, T, r,
    sigma_BS, q, right, greeks, order=order)`` relabelled ``forecast.measure`` / ``"black_scholes:forecast_bridge"``.
    n is ``sessions`` or the sessions in (``asof``, ``expiry``] under ``holidays`` / ``weekmask`` (exactly one
    of the two; with dates, T must match year_fraction(asof, expiry) within one calendar day, and the forecast's
    origin is checked against asof: after asof raises naming ``forecast``, g sessions before it bridges the gap up
    to ``max_stale_sessions``). R1 over S, K, r, q; T scalar. Returns a NEW ``PricingResult``.
    """
    if not isinstance(forecast, ForecastResult):
        raise ValueError(f"forecast must be a ForecastResult (the P-forecast whose total variance is matched), got "
                         f"{_short(forecast)}")
    T_cal = _scalar_T(T)
    dated = asof is not None or expiry is not None
    if sessions is not None and dated:
        raise ValueError("sessions: give exactly one of sessions=n or (asof, expiry), not both")
    info: dict[str, Any] = {}
    g = 0
    if sessions is not None:
        n = _sessions(sessions)
    else:
        if asof is None and expiry is None:
            raise ValueError("sessions: give exactly one of sessions=n or (asof, expiry)")
        if expiry is None:
            raise ValueError("expiry: (asof, expiry) must be given together")
        if asof is None:
            raise ValueError("asof: (asof, expiry) must be given together")
        a = session_date(asof, "asof")
        e = session_date(expiry, "expiry")
        if e < a:
            raise ValueError(f"expiry {e} is before asof {a}")
        n = int(busdays_between(a, e, holidays, weekmask=weekmask, inclusive="end"))
        yf = float(year_fraction(a, e))
        if abs(T_cal - yf) > 1.0 / DAYS_PER_YEAR + _DAY_SLACK:
            raise ValueError(f"T = {T_cal!r} years differs from year_fraction(asof, expiry) = {yf!r} by more than one "
                             f"calendar day ({a} -> {e}); price, discount and carry use T, the forecast covers the "
                             "sessions between the dates (ERRATA GV-15)")
        g = _gap_sessions(forecast, a, holidays, weekmask, max_stale_sessions)
        info.update(asof=a, expiry=e, year_fraction=yf, gap_sessions=g, stale_origin=g > 0)
    H = forecast.horizon
    if g + n > H:
        need = f"g + n = {g} + {n}" if g else f"n = {n}"
        raise ValueError(f"sessions: {need} sessions exceed the forecast horizon H = {H} of "
                         f"{forecast.model_id!r}")
    with np.errstate(invalid="ignore"):
        tv = forecast.total_at(g + n) - (forecast.total_at(g) if g else 0.0)
    code = None
    if math.isnan(tv):
        code = _code_of(forecast.diagnostics) or "nan_total_variance"
    elif tv < 0.0 or bool((forecast.variance[g:g + n] < 0.0).any()):
        tv, code = math.nan, "negative_total_variance"
    if T_cal == 0.0 and not (tv == 0.0 or math.isnan(tv)):
        raise ValueError(f"T = 0 with n = {n} sessions of forecast variance (TV {tv!r}) is inconsistent: at expiry "
                         "no session is left (pass sessions=0, or a T > 0)")
    sigma = math.nan if math.isnan(tv) else float(total_variance_match(tv, tau=T_cal))
    res = bsm.price(S, K, T_cal, r, sigma, q, right, greeks, order=order)
    diag = dict(res.diagnostics)
    diag.update(info)
    diag.setdefault("gap_sessions", 0)
    diag.setdefault("stale_origin", False)
    diag.update(sigma_bs=sigma, total_variance=float(tv), n_sessions=n, T_cal=T_cal,
                forecast_model_id=forecast.model_id, forecast_origin=forecast.origin, no_sessions=n == 0,
                greeks_note=GREEKS_NOTE, forecast_point_in_time=forecast.point_in_time)
    if code is not None:
        diag["code"] = code
    return PricingResult(price=res.price, greeks=res.greeks, stderr=None, diagnostics=diag,
                         measure=forecast.measure, model_id=BRIDGE_MODEL_ID)
