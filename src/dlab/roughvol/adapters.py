"""Realized-variance preparation for the rough-volatility estimators: the numpy side of RV.C09 [M].

Purpose
    The scaling fit and the kernel forecaster work on log σ = ½ log RV, so a zero RV (an unchanged close, a halted
    day) or a missing day cannot enter them silently. ``prepare_rv`` takes an ``RVSeries`` (the dated, validated
    container of ``dlab.data``; the pandas side is ``dlab.data.io.rv_series_from_pandas``) or a raw 1-D array,
    applies an explicit NaN policy and zero policy, records every dropped observation, counts the session gaps
    left in the dated series, and returns the transformed arrays as ``PreparedRV``.

Equations (spec §3.0)
    σ_t = √RV_t,  log σ_t = ½ log RV_t,  log RV_t = log RV_t  (RV daily, unannualized; the factor-of-2 discipline)
    gaps: for consecutive kept dates d_i < d_{i+1} (session dates by the VF12 rule ``volforecast.base.session_dates``:
        the UTC calendar date of each stamp), gap_i = max(busdays_between(d_i, d_{i+1}, holidays) − 1, 0);
        ``n_gap_sessions`` = Σ gap_i (``core.daycount.busdays_between``, sessions in (d_i, d_{i+1}], explicit
        holiday list, Mon–Fri week). Lags in the estimators are positional, so every gap is a recorded fact, never
        filled.

Policies (contract RF11)
    ``nan_policy``: ``"raise"`` (default) or ``"drop"`` (UserWarning with the count; dates and indices recorded).
    NaN can only arrive through raw arrays (``RVSeries`` refuses it). **Recorded deviation (contract §12 (22)):**
    the spec's default is "drop with a count warning" (§6.1, §7.2 item 8); P6 raises by default (AGENTS.md "no
    silent failure") and dropping is an explicit opt-in.
    ``zero_policy``: ``"drop"`` (default, the spec's; UserWarning with the count, dates and indices recorded) or
    ``"raise"``.

Units
    ``rv`` decimal² per session (daily, unannualized); ``sigma`` decimal per √session; ``log_sigma`` / ``log_rv``
    log units; ``proxy_window_days`` days; gaps in sessions. Nothing here annualizes.

Labels (contract §0.5)
    ``PreparedRV.measure``: the ``RVSeries`` label ("traded" → "P"), "P" for raw arrays.

Validation (contract §0.2 D-inf)
    ``rv``: an ``RVSeries`` or a 1-D real array (None, bools, strings, 2-D, ±inf and negative values raise
    ValueError naming ``rv``; a median above 0.01 raises as "looks annualized" unless ``allow_large=True``, the
    ``RVSeries`` guard). ``dates`` (raw arrays only): strictly increasing, one per value (ValueError naming
    ``dates``); passing ``dates`` or a different ``estimator`` with an ``RVSeries`` raises (one source of truth).
    ``estimator`` is required for raw arrays. Nothing left after the drops raises naming ``rv``.

Sources: SPEC_ROUGH_VOLATILITY §3.0, §5.2, §6.1, §7.2 item 8, §9.3; specs/COMPONENT_CATALOG.md RV.C09; Phase 6
    interface contract §0.3 RF1, RF11, §0.5, §7.1, §7.2 ("adapters"), §12 (22), §13.4 (date gaps via
    ``busdays_between``).

Limitations
    * The gap count uses the holiday list the caller passes (no built-in exchange calendar, L1); dates that fall on
      non-sessions (weekends, listed holidays) are counted in ``diagnostics["n_non_session_dates"]`` and contribute
      no gap.
    * No resampling, overnight adjustment or annualization (data-gated items, contract §14).
"""
from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.daycount import busdays_between
from ..core.snapshot import EMPTY
from ..data.schemas import RV_DAILY_GUARD, RVSeries, to_utc_dates
from ..volforecast.base import session_dates
from .fbm import _flag, _freeze_fields, _is_bool, _real, _short

__all__ = ["ZERO_POLICIES", "NAN_POLICIES", "prepare_rv", "PreparedRV"]

#: zero-RV policies (contract RF11)
ZERO_POLICIES: tuple[str, ...] = ("drop", "raise")
#: NaN policies for raw arrays (contract RF11; "raise" is the recorded deviation from the spec's "drop")
NAN_POLICIES: tuple[str, ...] = ("raise", "drop")

_UNITS: Mapping[str, str] = MappingProxyType({
    "dates": "UTC stamps as given (session = UTC calendar date, VF12)",
    "rv": "decimal^2 per session (daily, unannualized)",
    "sigma": "decimal per sqrt(session) (sqrt(RV))",
    "log_sigma": "log units (1/2 log RV)",
    "log_rv": "log units (log RV)",
    "proxy_window_days": "days (RV averaging window delta, Appendix C)",
    "n_gap_sessions": "sessions (missing sessions between consecutive kept dates)",
    "n_dropped": "count of dropped input observations (zero_policy / nan_policy)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class PreparedRV:
    """RV after the NaN / zero policies (contract §7.1). Label ``measure``; outside R1.

    ``dates`` (n,) kept stamps (None for a raw array without dates); ``rv``, ``sigma`` = √RV, ``log_sigma`` =
    ½ log RV, ``log_rv`` (n,); ``estimator``; ``proxy_window_days``; ``n_dropped`` and ``dropped_dates`` (empty
    when nothing was dropped or no dates exist); ``n_gap_sessions``; ``diagnostics``: n, n_input, n_zero_dropped,
    n_nan_dropped, dropped_index (input positions), gap_index (kept positions preceded by a gap), gap_sessions
    (per gap), gaps_checked, n_non_session_dates, holidays, zero_policy, nan_policy. Read-only; eq=False.
    """

    dates: np.ndarray | None
    rv: np.ndarray
    sigma: np.ndarray
    log_sigma: np.ndarray
    log_rv: np.ndarray
    estimator: str
    proxy_window_days: float | None
    n_dropped: int
    dropped_dates: np.ndarray
    n_gap_sessions: int
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _freeze_fields(self)


def _raw_values(rv: Any) -> np.ndarray:
    if rv is None:
        raise ValueError("rv must be an RVSeries or a 1-D array of daily variances, got None")
    if _is_bool(rv) or isinstance(rv, (str, bytes)):
        raise ValueError(f"rv must be an RVSeries or a 1-D array of daily variances, got {_short(rv)}")
    raw = np.asarray(rv)
    if raw.dtype.kind == "b" or raw.dtype.kind not in "iuf":
        raise ValueError(f"rv must be real-numeric (an RVSeries or a 1-D float array), got dtype {raw.dtype}")
    a = raw.astype(np.float64)
    if a.ndim != 1:
        raise ValueError(f"rv must be 1-D, got shape {a.shape}")
    if a.size == 0:
        raise ValueError("rv must not be empty")
    if np.isinf(a).any():
        raise ValueError("rv must not hold +/-inf (contract §0.2 D-inf)")
    with np.errstate(invalid="ignore"):
        neg = a < 0.0
    if neg.any():
        i = int(np.flatnonzero(neg)[0])
        raise ValueError(f"rv must be >= 0 (a variance), got {a[i]!r} at index {i}")
    return a


def prepare_rv(rv: Any, *, dates: Any = None, estimator: Any = None, zero_policy: str = "drop",
               nan_policy: str = "raise", proxy_window_days: Any = None, holidays: Any = (),
               allow_large: Any = False) -> PreparedRV:
    """Prepare daily RV for the rough-volatility estimators: NaN / zero policies, drops recorded, gaps counted [M].

    ``rv``: an ``RVSeries`` (dates, estimator and label from it) or a raw 1-D array (``estimator`` required,
    ``dates`` optional). ``zero_policy`` "drop" (default; warns, records count / dates / indices) or "raise";
    ``nan_policy`` "raise" (default; deviation §12 (22)) or "drop" (warns, records). ``proxy_window_days``: the RV
    averaging window δ in days (None or ≥ 0; carried to the scaling fit's bias context). ``holidays``: the explicit
    holiday list for the gap count. ``allow_large`` (keyword-only, appended): skip the "looks annualized" guard
    (median > 0.01) for raw arrays, as ``RVSeries(allow_large=True)``. Returns ``PreparedRV``.
    Sources: spec §3.0, §6.1; catalog RV.C09; contract RF11, §7.1.
    """
    if not isinstance(zero_policy, str) or zero_policy not in ZERO_POLICIES:
        raise ValueError(f"zero_policy must be one of {ZERO_POLICIES}, got {_short(zero_policy)}")
    if not isinstance(nan_policy, str) or nan_policy not in NAN_POLICIES:
        raise ValueError(f"nan_policy must be one of {NAN_POLICIES}, got {_short(nan_policy)}")
    allow_large = _flag(allow_large, "allow_large")
    window = None if proxy_window_days is None else _real(proxy_window_days, "proxy_window_days", lower=0.0)
    if isinstance(rv, RVSeries):
        if dates is not None:
            raise ValueError("dates must not be given with an RVSeries (the series carries its own dates)")
        if estimator is not None and estimator != rv.estimator:
            raise ValueError(f"estimator {_short(estimator)} conflicts with the RVSeries estimator "
                             f"{rv.estimator!r}")
        values = np.array(rv.values, dtype=float)
        d = np.array(rv.dates)
        est = rv.estimator
        measure = "P" if rv.measure == "traded" else rv.measure
    else:
        values = _raw_values(rv)
        if estimator is None or not isinstance(estimator, str) or not estimator.strip():
            raise ValueError(f"estimator (the RV estimator tag) is required for a raw array, got {_short(estimator)}")
        est = estimator
        measure = "P"
        if dates is None:
            d = None
        else:
            d = to_utc_dates(dates, "dates")
            if d.size != values.size:
                raise ValueError(f"dates must hold one date per rv value: {d.size} dates for {values.size} values")
        finite = values[np.isfinite(values)]
        if not allow_large and finite.size and float(np.median(finite)) > RV_DAILY_GUARD:
            raise ValueError(f"rv median {float(np.median(finite)):.4g} > {RV_DAILY_GUARD} (10% daily vol): the "
                             "values look annualized; rv holds daily unannualized variance (allow_large=True to "
                             "override)")
    n_input = int(values.size)
    nan_mask = np.isnan(values)
    if nan_mask.any() and nan_policy == "raise":
        i = int(np.flatnonzero(nan_mask)[0])
        raise ValueError(f"rv holds {int(nan_mask.sum())} NaN value(s) (first at index {i}); pass "
                         "nan_policy='drop' to drop them with a record (contract RF11)")
    zero_mask = ~nan_mask & (np.where(nan_mask, 1.0, values) == 0.0)
    if zero_mask.any() and zero_policy == "raise":
        i = int(np.flatnonzero(zero_mask)[0])
        raise ValueError(f"rv holds {int(zero_mask.sum())} zero value(s) (first at index {i}); log RV is "
                         "undefined there (zero_policy='drop' drops them with a record, contract RF11)")
    drop = nan_mask | zero_mask
    keep = ~drop
    if not keep.any():
        raise ValueError(f"rv has no positive value left after dropping {int(nan_mask.sum())} NaN and "
                         f"{int(zero_mask.sum())} zero value(s)")
    dropped_index = np.flatnonzero(drop)
    if nan_mask.any():
        warnings.warn(f"prepare_rv dropped {int(nan_mask.sum())} NaN RV value(s) (nan_policy='drop'); dates and "
                      "indices are in diagnostics", UserWarning, stacklevel=2)
    if zero_mask.any():
        warnings.warn(f"prepare_rv dropped {int(zero_mask.sum())} zero RV value(s) (log RV undefined; "
                      "zero_policy='drop'); dates and indices are in diagnostics", UserWarning, stacklevel=2)
    kept = values[keep]
    hol = tuple(holidays) if holidays is not None else ()
    if d is None:
        kept_dates = None
        dropped_dates = np.array([], dtype="datetime64[D]")
        gap_sessions = np.array([], dtype=np.int64)
        gap_index = np.array([], dtype=np.int64)
        n_non_session = 0
        gaps_checked = False
    else:
        kept_dates = d[keep]
        dropped_dates = d[drop]
        sess = session_dates(kept_dates, "dates")
        if sess.size > 1:
            counts = np.asarray(busdays_between(sess[:-1], sess[1:], hol), dtype=float)
            per = np.maximum(counts - 1.0, 0.0).astype(np.int64)
        else:
            per = np.array([], dtype=np.int64)
        gap_pos = np.flatnonzero(per > 0)
        gap_index = gap_pos + 1
        gap_sessions = per[gap_pos]
        hol_d = np.array([np.datetime64(h, "D") for h in hol], dtype="datetime64[D]")
        n_non_session = int(np.count_nonzero(~np.is_busday(sess, holidays=hol_d)))
        gaps_checked = True
    log_rv = np.log(kept)
    diagnostics = {"n": int(kept.size), "n_input": n_input, "n_zero_dropped": int(zero_mask.sum()),
                   "n_nan_dropped": int(nan_mask.sum()), "dropped_index": dropped_index, "gap_index": gap_index,
                   "gap_sessions": gap_sessions, "gaps_checked": gaps_checked,
                   "n_non_session_dates": n_non_session, "holidays": tuple(str(h) for h in hol),
                   "zero_policy": zero_policy, "nan_policy": nan_policy}
    return PreparedRV(dates=kept_dates, rv=kept, sigma=np.sqrt(kept), log_sigma=0.5 * log_rv, log_rv=log_rv,
                      estimator=est, proxy_window_days=window, n_dropped=int(drop.sum()),
                      dropped_dates=dropped_dates, n_gap_sessions=int(gap_sessions.sum()), measure=measure,
                      units=_UNITS, diagnostics=diagnostics)
