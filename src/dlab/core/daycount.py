"""Dates to year fractions: ACT/365F, business days with explicit holidays, session time, total variance.

Purpose
    Turn calendar inputs (valuation timestamp, expiry timestamp, ex-dates) into the year fractions every
    dlab pricer takes, and reconcile calendar-time and trading-session variance on TOTAL variance.

Functions and equations
    ``to_datetime64(x)``                 -> naive ``datetime64[us]`` (array, or a scalar for 0-d input).
    ``parse_iso_utc(text)``              one ISO string -> (UTC datetime64, date_only): the shared parser.
    ``to_utc_instant(x, name)``          ONE UTC instant -> ``datetime64[us]``; a value without a time
                                         of day raises (Phase 3: moved here from ``dlab.data.schemas``,
                                         which re-exports this same object, so ``MarketSnapshot.as_of``,
                                         ``Option.expiry_at``, ``BookRow.as_of`` and ``TradeRow.time``
                                         share one implementation; core may not import data).
    ``year_fraction(start, end)``        tau = (end - start) in days / 365   (ACT/365F, conventions §1);
                                         ``basis="ACT/360"`` divides by 360 (money-market accrual).
                                         Time of day is kept to the microsecond.
    ``at_time(dates, time_of_day)``      date + explicit time of day, e.g. ``at_time(expiry, "16:00")``
                                         (PM settlement) or ``"09:30"`` (AM settlement).
    ``busdays_between(start, end, holidays)``
                                         number of business days in (start_date, end_date] (default
                                         ``inclusive="end"``: the sessions whose close falls after the
                                         start and at or before the end, close-to-close convention), or
                                         in [start_date, end_date) with ``inclusive="start"`` (numpy's
                                         ``busday_count`` convention). Only the calendar date counts.
    ``session_year_fraction(...)``       busdays_between / sessions_per_year   (default A = 252).
    ``total_variance_match(...)``        sigma_BS = sqrt( V_total / tau_cal ), where V_total is the
                                         variance to expiry (e.g. sum_h E_t sigma^2_{t+h}, or
                                         sigma_fcst^2 * n / A for an n-session forecast annualized on
                                         A sessions). Plugging sigma_fcst (252 basis) into a pricer
                                         with calendar tau does NOT preserve total variance: the
                                         error factor is (n/A)/(tau_cal), ~365/252 = 1.45 in the worst
                                         case (ERRATA GV-15; VS-04 shows 21/252 vs 30/365 = +1.389%).

Units
    tau in years (ACT/365F unless ``basis`` says otherwise); variance in decimal^2 (0.04 = 20% vol for
    one year); sigma annualized decimal per sqrt(calendar year).

Input policy
    Dates may be ISO strings ("2026-05-19", "2026-05-19T16:00", "2026-05-19T21:00Z",
    "2026-05-19T16:00-05:00"), ``datetime.date``, ``datetime.datetime``, ``numpy.datetime64`` or
    arrays / lists of these (vectorized; inputs broadcast with numpy rules). Naive timestamps are
    taken to be on ONE common clock (UTC recommended); a timezone-aware ``datetime`` and an ISO
    string carrying ``Z`` or an offset are converted to naive UTC. Every string goes through
    ``parse_iso_utc``, the same parser ``to_utc_instant`` (and so ``dlab.data.schemas``) uses,
    so every module reads a string identically (dates must be full ``YYYY-MM-DD``; the date /
    time separator is ``T``, ``t`` or a space). ``None``, numbers, booleans, timedeltas, unparseable strings and dates
    coarser than a day (year / month / week strings or datetime64 units) raise ValueError naming the
    argument; arrays and lists are checked element by element. ``NaT`` (or the string "NaT")
    marks a missing date and propagates to NaN. An interval with end < start raises ValueError
    unless ``allow_negative=True``. Results follow the R1 shape rule (Python float for all-scalar
    input, float64 ndarray otherwise); business-day counts are floats so NaT can become NaN.

Holidays
    There is NO built-in exchange calendar. ``holidays`` is an explicit list of dates supplied by
    the caller (e.g. NYSE closures for the period); weekends follow ``weekmask`` (default Mon-Fri).
    Half-day sessions count as full sessions.

Sources: Phase 2 interface contract §7; IMPLEMENTATION_PLAN.md §2.2 (``core/daycount.py``), §3 card
    ``core.daycount``; specs/COMPONENT_CATALOG.md MS.C40; docs/conventions.md §1 (ACT/365F, total-variance
    rule) and §7 (EOD close-to-close timestamps); SPEC_DEFINED_OUTCOME_STRUCTURES §2/§3 (Ticket B
    2026-05-19 -> 2027-05-21, tau = 367/365 = 1.0055); ERRATA DO-11 (Ticket-B T), GV-15 (match on total
    variance), VS-04 (strip vs realized basis), HP-10 (one-day tau error = +17bp on a 30d rate); Phase 2
    substrate review m1 (element-wise coarse-date check), m3 (shared sessions_per_year check), m5
    (one UTC string parser shared with dlab.data.schemas); Phase 3 interface contract §0.2 L1
    (caller-supplied UTC instants, no time-zone conversion), §1.1 (``to_utc_instant`` moved here).

Limitations
    * Resolution is one microsecond; nanosecond inputs are truncated.
    * Strings are parsed one element at a time in Python (``parse_iso_utc``): about 1-2 us per
      element, so pass ``datetime64`` arrays for very large vectors.
    * No timezone database: convert local exchange times (e.g. 16:00 America/New_York) to the common
      clock before calling, or keep every timestamp in the same local clock (DST shifts then cost at
      most one hour, 1.1e-4 years).
    * Business days are whole sessions; intraday partial-session time is not apportioned.
    * ACT/365F and ACT/360 only (no 30/360, ACT/ACT); leap days count as ordinary days (366/365 > 1).
"""
from __future__ import annotations

import datetime as _dt
import re
from typing import Any

import numpy as np

from .._util.arrays import as_float_array, to_output
from .._util.validate import check_finite_or_nan

__all__ = [
    "DAYS_PER_YEAR", "SESSIONS_PER_YEAR", "BASES", "parse_iso_utc", "to_utc_instant", "to_datetime64",
    "year_fraction", "at_time",
    "busdays_between", "session_year_fraction", "total_variance_match",
]

#: ACT/365F denominator (docs/conventions.md §1)
DAYS_PER_YEAR = 365.0
#: default trading sessions per year for session-time annualization (conventions §1, A = 252)
SESSIONS_PER_YEAR = 252
#: supported year-fraction bases -> days per year
BASES: dict[str, float] = {"ACT/365F": 365.0, "ACT/360": 360.0}

_US_PER_DAY = 86_400_000_000.0
_COARSE_UNITS = ("Y", "M", "W")
_ISO_DATE = re.compile(r"^(\d{4}-\d{2}-\d{2})(?:[Tt ](.+))?$")
_TIME_OF_DAY = re.compile(r"^(\d{1,2}):(\d{2})(?::(\d{2})(?:\.(\d{1,6}))?)?$")
_DUMMY_DAY = np.datetime64("2000-01-03", "D")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def parse_iso_utc(text: str, name: str = "date") -> tuple[np.datetime64, bool]:
    """Parse one ISO-8601 string -> ``(value, date_only)``: the single UTC string parser of dlab.

    ``"YYYY-MM-DD"`` -> ``datetime64[D]`` with ``date_only=True``. ``"YYYY-MM-DD<T|t| >time"`` with
    an optional ``Z`` / ``z`` / ``+HH:MM`` / ``-HH:MM`` suffix -> ``datetime64[us]`` in UTC (an offset
    is subtracted; no suffix = already UTC / the common clock) with ``date_only=False``. Used by
    ``dlab.core.daycount`` and ``dlab.data.schemas.to_utc_instant`` / ``to_utc_dates`` so both read a
    string the same way. Year-, month- or week-only strings and anything unparseable raise
    ValueError naming ``name``.
    """
    s = text.strip()
    m = _ISO_DATE.match(s)
    if m is None:
        raise ValueError(
            f"{name}: cannot parse {text!r} as an ISO-8601 date 'YYYY-MM-DD' or date-time "
            "'YYYY-MM-DDTHH:MM[:SS[.ffffff]][Z|+HH:MM]' (year-, month- or week-only values are "
            "coarser than a day)")
    try:
        if m.group(2) is None:
            return np.datetime64(_dt.date.fromisoformat(m.group(1)), "D"), True
        body = m.group(1) + "T" + m.group(2)
        if body[-1] in "Zz":
            body = body[:-1] + "+00:00"
        x = _dt.datetime.fromisoformat(body)
    except ValueError:
        raise ValueError(f"{name}: cannot parse {text!r} as an ISO-8601 date / date-time") from None
    if x.tzinfo is not None and x.utcoffset() is not None:
        x = x.astimezone(_dt.timezone.utc)
    return np.datetime64(x.replace(tzinfo=None), "us"), False


_DATE_UNITS = ("Y", "M", "W", "D")


def _parse_instant(x: Any, name: str) -> tuple[np.datetime64, bool]:
    """One timestamp -> ``(UTC datetime64, date_only)`` (the instant parser behind
    ``to_utc_instant`` and ``dlab.data.schemas.to_utc_dates``; moved from data.schemas in Phase 3).

    datetime64: NaT and unit-less values raise; units of a day or coarser are date-only (``[D]``),
    finer units become ``[us]``. Strings go through ``parse_iso_utc``. A timezone-aware
    ``datetime`` (including a pandas Timestamp) is converted to UTC; a naive one is taken as UTC;
    a datetime that is not equal to itself (pandas ``NaT``) raises the same "must not be NaT"
    ValueError as a numpy NaT. A ``datetime.date`` is date-only. Anything else raises ValueError
    naming ``name``.
    """
    if isinstance(x, np.datetime64):
        if np.isnat(x):
            raise ValueError(f"{name} must not be NaT")
        unit = np.datetime_data(x.dtype)[0]
        if unit == "generic":
            raise ValueError(f"{name} must be a datetime64 with a unit, got {_short(x)}")
        if unit in _DATE_UNITS:
            return x.astype("datetime64[D]"), True
        return x.astype("datetime64[us]"), False
    if isinstance(x, str):
        return parse_iso_utc(x, name)
    if isinstance(x, _dt.datetime):          # includes pandas.Timestamp (and pandas.NaT)
        if x != x:                           # pandas.NaT is a datetime that is not equal to itself
            raise ValueError(f"{name} must not be NaT")
        if x.tzinfo is not None and x.utcoffset() is not None:
            x = x.astimezone(_dt.timezone.utc)
        x = x.replace(tzinfo=None)
        return np.datetime64(x, "us"), False
    if isinstance(x, _dt.date):
        return np.datetime64(x, "D"), True
    raise ValueError(f"{name} must be a datetime, numpy datetime64 or ISO-8601 string, "
                     f"got {_short(x)}")


def to_utc_instant(x: Any, name: str = "asof") -> np.datetime64:
    """A single UTC instant as ``datetime64[us]``; a date without a time of day raises.

    Accepts a timezone-aware or naive ``datetime`` (naive = UTC already), a ``datetime64`` finer
    than a day (or a 0-d array of one), or an ISO string with a time of day (``parse_iso_utc``:
    ``Z`` / offsets converted to UTC). NaT (numpy or pandas), None, numbers, date-only values and
    unparseable text raise ValueError naming ``name``. dlab never converts local exchange times:
    a 16:00 New York close is passed as 21:00Z (EST) or 20:00Z (EDT) by the caller (contract L1).
    """
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    value, date_only = _parse_instant(x, name)
    if date_only:
        raise ValueError(f"{name} must include a time of day (UTC), got the date-only value "
                         f"{_short(x)}; e.g. '2026-11-20T21:00:00Z' for the 16:00 New York close")
    return value


def _check_unit(v: np.datetime64, name: str) -> np.datetime64:
    unit = np.datetime_data(v.dtype)[0]
    if unit in _COARSE_UNITS:
        raise ValueError(f"{name} has datetime64 unit {unit!r}, coarser than a day; pass full dates "
                         "(YYYY-MM-DD)")
    return v


def _scalar_to_dt64(v: Any, name: str) -> np.datetime64:
    if v is None:
        raise ValueError(f"{name} must not be None (pass NaT to mark a missing date)")
    if isinstance(v, np.datetime64):
        return np.datetime64("NaT", "us") if np.isnat(v) else _check_unit(v, name)
    if isinstance(v, _dt.datetime):
        if v.tzinfo is not None and v.utcoffset() is not None:
            v = v.astimezone(_dt.timezone.utc).replace(tzinfo=None)
        return np.datetime64(v.replace(tzinfo=None), "us")
    if isinstance(v, _dt.date):
        return np.datetime64(v, "D")
    if isinstance(v, str):
        if v.strip() == "NaT":
            return np.datetime64("NaT", "us")
        return parse_iso_utc(v, name)[0]
    raise ValueError(f"{name} must be a date (ISO string, datetime.date/datetime, numpy.datetime64 or an "
                     f"array of these), got {_short(v)}")


def _to_dt64_array(x: Any, name: str) -> np.ndarray:
    """Input-policy conversion to a ``datetime64[us]`` ndarray (0-d for a scalar).

    Strings and object elements are converted ONE BY ONE (``_scalar_to_dt64``), so a coarse
    element is never widened to a day by its neighbours and every string goes through the shared
    UTC parser ``parse_iso_utc``.
    """
    if x is None:
        raise ValueError(f"{name} must not be None (pass NaT to mark a missing date)")
    if isinstance(x, (np.ndarray, np.generic)) and x.dtype.kind == "M":
        arr = np.asarray(x)
    elif isinstance(x, (np.ndarray, np.generic)) and x.dtype.kind not in "OUS":
        raise ValueError(f"{name} must hold dates, got an array of dtype {x.dtype} "
                         "(numbers and timedeltas are not dates)")
    elif isinstance(x, (list, tuple, np.ndarray, np.generic)):
        if isinstance(x, (np.ndarray, np.generic)) and x.dtype.kind in "US":
            obj = np.asarray(x).astype(str).astype(object)
        else:
            try:
                obj = np.asarray(x, dtype=object)
            except ValueError:
                raise ValueError(f"{name}: ragged nested sequence {_short(x)}") from None
        flat = [_scalar_to_dt64(v, name) for v in obj.ravel()]
        try:
            arr = np.array(flat, dtype="datetime64").reshape(obj.shape) if flat else                 np.empty(obj.shape, dtype="datetime64[us]")
        except (TypeError, ValueError):
            raise ValueError(f"{name}: cannot combine {_short(x)} into one datetime64 array") from None
    else:
        arr = np.asarray(_scalar_to_dt64(x, name))
    unit = np.datetime_data(arr.dtype)[0]
    if unit == "generic":                 # all-NaT input without a unit (numpy deprecates casting it)
        return np.full(arr.shape, np.datetime64("NaT", "us"))
    if unit in _COARSE_UNITS:
        raise ValueError(f"{name} has datetime64 unit {unit!r}, coarser than a day; pass full dates "
                         "(YYYY-MM-DD)")
    return arr.astype("datetime64[us]")


def to_datetime64(x: Any, name: str = "date") -> Any:
    """Convert dates / datetimes / ISO strings (or arrays of them) to naive ``datetime64[us]``.

    Returns a ``numpy.datetime64`` for scalar input and an ndarray otherwise. See the module
    docstring for the input policy (timezones, NaT, rejected inputs).
    """
    arr = _to_dt64_array(x, name)
    return arr[()] if arr.ndim == 0 else arr


def _check_order(s: np.ndarray, e: np.ndarray, allow_negative: bool) -> None:
    if allow_negative:
        return
    bad = e < s                       # NaT compares False
    if np.any(bad):
        sb, eb = np.broadcast_arrays(s, e)
        i = int(np.flatnonzero(np.broadcast_to(bad, sb.shape).ravel())[0])
        raise ValueError(f"end {eb.ravel()[i]} is before start {sb.ravel()[i]} (pass "
                         "allow_negative=True for a signed interval)")


def year_fraction(start: Any, end: Any, *, basis: str = "ACT/365F",
                  allow_negative: bool = False) -> Any:
    """Year fraction from ``start`` to ``end``: actual elapsed days (time of day included) / 365.

    ``basis="ACT/360"`` divides by 360 instead. Vectorized; inputs broadcast. NaT -> NaN.
    Raises ValueError for end < start unless ``allow_negative``.
    """
    if basis not in BASES:
        raise ValueError(f"basis must be one of {tuple(BASES)}, got {basis!r}")
    s = _to_dt64_array(start, "start")
    e = _to_dt64_array(end, "end")
    _check_order(s, e, allow_negative)
    delta = e - s
    nat = np.isnat(delta)
    us = np.where(nat, 0, delta.astype(np.int64)).astype(np.float64)
    days = np.where(nat, np.nan, us / _US_PER_DAY)
    out = days / BASES[basis]
    return to_output(out, out.ndim == 0)


def _parse_time_of_day(t: Any) -> np.timedelta64:
    err = ("time_of_day must be 'HH:MM[:SS[.ffffff]]', a naive datetime.time, or a timedelta in "
           f"[0, 24h), got {_short(t)}")
    if isinstance(t, (_dt.timedelta, np.timedelta64)):   # before the integer check: np.timedelta64
        td = (np.timedelta64(t, "us") if isinstance(t, _dt.timedelta)   # subclasses np.integer
              else np.asarray(t).astype("timedelta64[us]")[()])
        if np.isnat(td) or not (np.timedelta64(0, "us") <= td < np.timedelta64(1, "D")):
            raise ValueError(err)
        return td
    if t is None or isinstance(t, (bool, int, float, np.integer, np.floating)):
        raise ValueError(err)
    if isinstance(t, str):
        m = _TIME_OF_DAY.match(t.strip())
        if not m:
            raise ValueError(err)
        hh, mm = int(m.group(1)), int(m.group(2))
        ss = int(m.group(3) or 0)
        us = int((m.group(4) or "0").ljust(6, "0"))
        if hh > 23 or mm > 59 or ss > 59:
            raise ValueError(err)
        total = ((hh * 60 + mm) * 60 + ss) * 1_000_000 + us
        return np.timedelta64(total, "us")
    if isinstance(t, _dt.time):
        if t.tzinfo is not None:
            raise ValueError(err + " (timezone-aware times are not supported)")
        total = ((t.hour * 60 + t.minute) * 60 + t.second) * 1_000_000 + t.microsecond
        return np.timedelta64(total, "us")
    raise ValueError(err)


def at_time(dates: Any, time_of_day: Any) -> Any:
    """Attach an explicit time of day to date-only input (e.g. ``at_time(expiry, "16:00")``).

    ``dates`` must not already carry a time component (ValueError, so a time is never added twice).
    Returns ``numpy.datetime64[us]`` (scalar for scalar input, else an array). NaT stays NaT.
    """
    off = _parse_time_of_day(time_of_day)
    d = _to_dt64_array(dates, "dates")
    has_time = ~np.isnat(d) & (d != d.astype("datetime64[D]").astype("datetime64[us]"))
    if np.any(has_time):
        raise ValueError("dates already carry a time of day; pass date-only values to at_time")
    out = d + off
    return out[()] if out.ndim == 0 else out


def _holiday_array(holidays: Any) -> np.ndarray:
    if holidays is None:
        return np.empty(0, dtype="datetime64[D]")
    h = _to_dt64_array(holidays if np.ndim(holidays) else [holidays], "holidays").ravel()
    if np.any(np.isnat(h)):
        raise ValueError("holidays must not contain NaT (list actual closure dates)")
    return h.astype("datetime64[D]")


def busdays_between(start: Any, end: Any, holidays: Any = (), *, weekmask: str = "1111100",
                    inclusive: str = "end", allow_negative: bool = False) -> Any:
    """Business days between two dates with an explicit holiday list (no built-in calendar).

    ``inclusive="end"`` (default) counts business days d with start_date < d <= end_date (sessions
    whose close falls after the start and at or before the end); ``inclusive="start"`` counts
    start_date <= d < end_date (numpy ``busday_count``). Time of day is ignored for the count but
    used for the end < start check. Returns floats (NaT -> NaN), R1 shapes.
    """
    if inclusive not in ("end", "start"):
        raise ValueError(f"inclusive must be 'end' or 'start', got {inclusive!r}")
    s = _to_dt64_array(start, "start")
    e = _to_dt64_array(end, "end")
    _check_order(s, e, allow_negative)
    cal = np.busdaycalendar(weekmask=weekmask, holidays=_holiday_array(holidays))
    sd, ed = np.broadcast_arrays(s.astype("datetime64[D]"), e.astype("datetime64[D]"))
    nat = np.isnat(sd) | np.isnat(ed)
    sd = np.where(nat, _DUMMY_DAY, sd)
    ed = np.where(nat, _DUMMY_DAY, ed)
    if inclusive == "end":
        one = np.timedelta64(1, "D")
        cnt = np.busday_count(sd + one, ed + one, busdaycal=cal)
    else:
        cnt = np.busday_count(sd, ed, busdaycal=cal)
    out = np.where(nat, np.nan, np.asarray(cnt, dtype=np.float64))
    return to_output(out, out.ndim == 0)


def _check_sessions_per_year(a: Any) -> float:
    """Shared check of ``sessions_per_year``: a real finite number > 0 (bools, numpy bools, None,
    strings and arrays raise ValueError)."""
    if isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, float, np.integer, np.floating)) \
            or not (np.isfinite(a) and a > 0):
        raise ValueError(f"sessions_per_year must be a finite number > 0, got {a!r}")
    return float(a)


def session_year_fraction(start: Any, end: Any, holidays: Any = (), *,
                          sessions_per_year: float = SESSIONS_PER_YEAR, weekmask: str = "1111100",
                          inclusive: str = "end", allow_negative: bool = False) -> Any:
    """Trading-session year fraction: ``busdays_between(...) / sessions_per_year`` (default 252)."""
    sessions_per_year = _check_sessions_per_year(sessions_per_year)
    n = busdays_between(start, end, holidays, weekmask=weekmask, inclusive=inclusive,
                        allow_negative=allow_negative)
    out = np.asarray(n, dtype=np.float64) / float(sessions_per_year)
    return to_output(out, out.ndim == 0)


def total_variance_match(total_variance: Any = None, *, tau: Any, sigma_annualized: Any = None,
                         sessions: Any = None, sessions_per_year: float = SESSIONS_PER_YEAR) -> Any:
    """Pricer volatility that preserves total variance to expiry (ERRATA GV-15).

    Give EXACTLY ONE of
      * ``total_variance`` V (decimal^2 to expiry, e.g. sum_h E_t sigma^2_{t+h}), or
      * ``sigma_annualized`` with ``sessions`` n (and ``sessions_per_year`` A): V = sigma^2 n / A.
    Returns ``sigma_BS = sqrt(V / tau)`` with ``tau`` the pricer's calendar year fraction (ACT/365F),
    so that sigma_BS^2 * tau == V exactly. At tau = 0 a zero V returns 0 (any sigma prices the payoff);
    V > 0 at tau = 0 raises. Negative V or tau, and +/-inf, raise ValueError; NaN propagates.
    """
    if (total_variance is None) == (sigma_annualized is None):
        raise ValueError("give exactly one of total_variance or sigma_annualized (with sessions)")
    if total_variance is None:
        if sessions is None:
            raise ValueError("sigma_annualized needs sessions (the number of sessions to expiry)")
        sessions_per_year = _check_sessions_per_year(sessions_per_year)
        sig = as_float_array(sigma_annualized, "sigma_annualized")
        n = as_float_array(sessions, "sessions")
        check_finite_or_nan(sigma_annualized=sig, sessions=n)
        with np.errstate(invalid="ignore"):
            if np.any(sig < 0) or np.any(n < 0):
                raise ValueError("sigma_annualized and sessions must be >= 0")
        v = sig * sig * n / float(sessions_per_year)
    else:
        v = as_float_array(total_variance, "total_variance")
        check_finite_or_nan(total_variance=v)
    t = as_float_array(tau, "tau")
    check_finite_or_nan(tau=t)
    with np.errstate(invalid="ignore"):
        if np.any(v < 0):
            raise ValueError("total_variance must be >= 0")
        if np.any(t < 0):
            raise ValueError("tau must be >= 0")
        vb, tb = np.broadcast_arrays(v, t)
        if np.any((tb == 0) & (vb > 0)):
            raise ValueError("total variance > 0 at tau = 0 is inconsistent (no time left to accrue it)")
        safe_t = np.where(tb > 0, tb, 1.0)
        out = np.where(tb > 0, np.sqrt(vb / safe_t), np.where(np.isnan(vb), np.nan, 0.0))
        out = np.where(np.isnan(tb), np.nan, out)
    return to_output(out, out.ndim == 0)
