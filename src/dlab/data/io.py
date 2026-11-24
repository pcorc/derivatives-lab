"""DataFrame / Series adapters for the dlab.data schemas (the optional [data] extra).

Purpose
    Convert between the numpy-only schemas of ``dlab.data.schemas`` and tabular objects from the
    optional dataframe library. This is the ONLY dlab module allowed to use that library
    (hygiene test); it is imported lazily inside each function through
    ``dlab._util.compat.require_extra``, so ``import dlab.data.io`` works without the extra and a
    call raises an ImportError that names ``pip install -e .[data]``.

Conventions
    * Times: a timezone-aware index / column is converted to UTC; a naive one is taken as UTC
      (the schemas store UTC). ``*_to_pandas`` returns a UTC-aware ``DatetimeIndex``. An index
      whose UTC times are all midnight is read as dates (``datetime64[D]``), so a daily series
      round-trips as dates.
    * Chain frames: one row per quote with columns ``tau, K, right, bid, ask`` (required),
      ``mid, F, r, q`` (optional; r / q may instead be given as scalars). Snapshot scalars
      (asof, underlying, S, multiplier, style) come from the arguments or, when omitted, from
      ``df.attrs`` (``chain_to_frame`` writes them there, plus the snapshot's provenance
      ``diagnostics``). ``columns`` maps canonical names to the frame's own column names; an
      unknown canonical name raises ValueError.
    * Book frames: one row per ``BookRow``; option rows carry ``right, strike, expiry, style``
      (scalars) and ``expiry_at`` (UTC-aware Timestamp, empty when absent); equity and share rows
      leave them empty. Phase 3 columns: ``position_id`` (empty = derived id) and ``kind``
      ("option" | "equity" | "shares"). A well-formed legacy frame without them loads as before
      (an option when ``right`` is set, else shares); a legacy row without ``right`` that still
      carries option fields (strike, expiry, expiry_at) now raises instead of loading as shares.
    * Attribution frames: ``attribution_to_frame(result)`` = ``pd.DataFrame(result.columns())``
      (long format, one row per position x method x component), datetime64 columns UTC-aware.

Sources: IMPLEMENTATION_PLAN.md §2.4 ("pandas adapters only in data/io.py"), §2.5 ([data] extra);
    Phase 2 interface contract §8; DESIGN.md principle 9 (optional extras imported lazily); Phase 2
    substrate review m2 (unknown ``columns`` keys), m4 (diagnostics carried through attrs); Phase 3
    interface contract §1.5 (book columns, ``attribution_to_frame``), §9.1 (``columns()``).

Limitations: no file readers (CSV / parquet / SQL) - read with the dataframe library, then adapt;
    ``book_to_frame`` needs scalar option strikes / expiries; ``df.attrs`` is not preserved by every
    dataframe operation, so pass the snapshot scalars explicitly after transforming a frame. Book
    frames store ids once per row: instrument-level ids are not kept separately, so a round trip
    returns instruments without their own ids (``BookRow.resolved_instrument()`` is unchanged).
    No TradeRow adapter yet (contract §13).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np

from .._util.compat import require_extra
from ..core.instruments import Equity, Option
from .schemas import BookRow, OptionChainSnapshot, PriceSeries, ReturnSeries, RVSeries

__all__ = [
    "chain_to_frame", "chain_from_frame",
    "price_series_to_pandas", "price_series_from_pandas",
    "return_series_to_pandas", "return_series_from_pandas",
    "rv_series_to_pandas", "rv_series_from_pandas",
    "book_to_frame", "book_from_frame", "attribution_to_frame",
]

_CHAIN_REQUIRED = ("tau", "K", "right", "bid", "ask")
_CHAIN_OPTIONAL = ("mid", "F", "r", "q")


def _pd():
    return require_extra("pandas")


def _none(v: Any) -> Any:
    """Frame cell -> None for missing (None / NaN / NaT), else the value."""
    if v is None:
        return None
    if isinstance(v, float) and math.isnan(v):
        return None
    try:
        if _pd().isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return v


# ------------------------------------------------------------------------------ chains

def chain_to_frame(snapshot: OptionChainSnapshot):
    """One row per quote (tau, K, right, bid, ask, mid, r, q[, F]); snapshot scalars in attrs."""
    pd = _pd()
    if not isinstance(snapshot, OptionChainSnapshot):
        raise ValueError(f"snapshot must be an OptionChainSnapshot, got {type(snapshot).__name__}")
    data = {"tau": snapshot.tau, "K": snapshot.K, "right": snapshot.right.astype(object),
            "bid": snapshot.bid, "ask": snapshot.ask, "mid": snapshot.mid, "r": snapshot.r,
            "q": snapshot.q}
    if snapshot.F is not None:
        data["F"] = snapshot.F
    df = pd.DataFrame({k: np.array(v) for k, v in data.items()})
    df.attrs.update(asof=snapshot.asof, underlying=snapshot.underlying, S=snapshot.S,
                    multiplier=snapshot.multiplier, style=snapshot.style,
                    diagnostics=dict(snapshot.diagnostics))
    return df


def chain_from_frame(df, *, asof: Any = None, underlying: str | None = None,
                     S: float | None = None, r: Any = None, q: Any = None,
                     multiplier: float | None = None, style: str | None = None,
                     columns: dict[str, str] | None = None) -> OptionChainSnapshot:
    """Build an ``OptionChainSnapshot`` from a quote frame (see the module docstring)."""
    pd = _pd()
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a DataFrame, got {type(df).__name__}")
    colmap = {c: c for c in _CHAIN_REQUIRED + _CHAIN_OPTIONAL}
    unknown = set(columns or {}) - set(colmap)          # before the update (review m2)
    colmap.update(columns or {})
    if unknown:
        raise ValueError(f"columns has unknown canonical names {sorted(unknown)}; allowed: "
                         f"{_CHAIN_REQUIRED + _CHAIN_OPTIONAL}")

    needed = list(_CHAIN_REQUIRED) + [k for k, v in (("r", r), ("q", q)) if v is None]
    missing = [f"'{colmap[k]}' (canonical '{k}')" for k in needed if colmap[k] not in df.columns]
    if missing:
        raise ValueError(f"chain frame is missing required columns: {', '.join(missing)}")

    def col(name: str, required: bool):
        src = colmap[name]
        if src in df.columns:
            return df[src].to_numpy()
        if required:
            raise ValueError(f"chain frame is missing the '{src}' column (canonical '{name}')")
        return None

    attrs = getattr(df, "attrs", {}) or {}
    scal = {"asof": asof, "underlying": underlying, "S": S, "multiplier": multiplier,
            "style": style}
    for k in ("asof", "underlying", "S"):
        if scal[k] is None:
            if k not in attrs:
                raise ValueError(f"{k} is required (pass it or set df.attrs['{k}'])")
            scal[k] = attrs[k]
    mult = scal["multiplier"] if scal["multiplier"] is not None else attrs.get("multiplier", 100.0)
    sty = scal["style"] if scal["style"] is not None else attrs.get("style", "european")
    rv = r if r is not None else col("r", True)
    qv = q if q is not None else col("q", True)
    right = np.array([_none(x) for x in col("right", True)], dtype=object)
    return OptionChainSnapshot(
        scal["asof"], scal["underlying"], scal["S"], col("tau", True).astype(float),
        col("K", True).astype(float), right, col("bid", True).astype(float),
        col("ask", True).astype(float), r=rv, q=qv,
        mid=None if col("mid", False) is None else col("mid", False).astype(float),
        F=None if col("F", False) is None else col("F", False).astype(float),
        multiplier=mult, style=sty, diagnostics=dict(attrs.get("diagnostics") or {}))


# ------------------------------------------------------------------------------ series

def _index_to_dates(series) -> np.ndarray:
    pd = _pd()
    if not isinstance(series, pd.Series):
        raise ValueError(f"expected a Series, got {type(series).__name__}")
    idx = series.index
    if not isinstance(idx, pd.DatetimeIndex):
        raise ValueError(f"the Series must have a DatetimeIndex, got {type(idx).__name__}")
    if idx.tz is not None:
        idx = idx.tz_convert("UTC").tz_localize(None)
    if len(idx) and bool((idx == idx.normalize()).all()):
        return idx.to_numpy().astype("datetime64[D]")
    return idx.to_numpy().astype("datetime64[us]")


def _to_series(obj, name: Any):
    pd = _pd()
    idx = pd.DatetimeIndex(obj.dates.astype("datetime64[ns]")).tz_localize("UTC")
    return pd.Series(np.array(obj.values), index=idx, name=name)


def price_series_from_pandas(series, *, name: str | None = None,
                             measure: str = "traded") -> PriceSeries:
    """``PriceSeries`` from a Series with a DatetimeIndex (name defaults to ``series.name``)."""
    dates = _index_to_dates(series)
    nm = name if name is not None else (series.name if isinstance(series.name, str) else None)
    return PriceSeries(dates, series.to_numpy(dtype=float), name=nm, measure=measure)


def price_series_to_pandas(ps: PriceSeries):
    """UTC-indexed Series of the prices."""
    _pd()
    return _to_series(ps, ps.name)


def return_series_from_pandas(series, *, name: str | None = None, measure: str = "P",
                              allow_large: bool = False) -> ReturnSeries:
    """``ReturnSeries`` (decimal log returns) from a Series with a DatetimeIndex."""
    dates = _index_to_dates(series)
    nm = name if name is not None else (series.name if isinstance(series.name, str) else None)
    return ReturnSeries(dates, series.to_numpy(dtype=float), name=nm, measure=measure,
                        allow_large=allow_large)


def return_series_to_pandas(rs: ReturnSeries):
    """UTC-indexed Series of the log returns."""
    _pd()
    return _to_series(rs, rs.name)


def rv_series_from_pandas(series, *, estimator: str, name: str | None = None,
                          measure: str = "P", allow_large: bool = False) -> RVSeries:
    """``RVSeries`` (daily unannualized variance, estimator tag required) from a Series."""
    dates = _index_to_dates(series)
    nm = name if name is not None else (series.name if isinstance(series.name, str) else None)
    return RVSeries(dates, series.to_numpy(dtype=float), estimator, name=nm, measure=measure,
                    allow_large=allow_large)


def rv_series_to_pandas(rv: RVSeries):
    """UTC-indexed Series of the daily variances (estimator in ``attrs``)."""
    _pd()
    s = _to_series(rv, rv.name)
    s.attrs["estimator"] = rv.estimator
    return s


# ------------------------------------------------------------------------------ book

#: book frame columns; Phase 3 appended position_id, kind ("option" | "equity" | "shares") and
#: expiry_at (a UTC Timestamp, empty when absent). Frames without the Phase 3 columns still load.
_BOOK_COLUMNS = ("instrument_id", "underlying_id", "quantity", "multiplier", "as_of", "fund_id",
                 "structure_id", "beta_u", "beta_source", "beta_measure", "right", "strike",
                 "expiry", "style", "position_id", "kind", "expiry_at")
BOOK_KINDS = ("option", "equity", "shares")


def _utc_timestamp(pd, value):
    return None if value is None else pd.Timestamp(value).tz_localize("UTC")


def book_to_frame(rows):
    """One row per ``BookRow`` (columns ``_BOOK_COLUMNS``; option fields empty for equity and
    shares rows; ``kind`` is "option", "equity" or "shares"; ``expiry_at`` is UTC-aware)."""
    pd = _pd()
    recs = []
    for i, row in enumerate(rows):
        if not isinstance(row, BookRow):
            raise ValueError(f"rows[{i}] must be a BookRow, got {type(row).__name__}")
        inst = row.instrument
        opt = inst if isinstance(inst, Option) else None
        if opt is not None and (np.ndim(opt.strike) or np.ndim(opt.expiry)):
            raise ValueError(f"rows[{i}]: book_to_frame needs a scalar strike and expiry")
        kind = "shares" if inst is None else ("option" if opt is not None else "equity")
        recs.append({
            "instrument_id": row.instrument_id, "underlying_id": row.underlying_id,
            "quantity": row.quantity, "multiplier": row.multiplier,
            "as_of": pd.Timestamp(row.as_of).tz_localize("UTC"), "fund_id": row.fund_id,
            "structure_id": row.structure_id, "beta_u": row.beta_u,
            "beta_source": row.beta_source, "beta_measure": row.beta_measure,
            "right": None if opt is None else opt.right,
            "strike": None if opt is None else float(opt.strike),
            "expiry": None if opt is None else float(opt.expiry),
            "style": None if opt is None else opt.style,
            "position_id": row.position_id, "kind": kind,
            "expiry_at": None if opt is None else _utc_timestamp(pd, opt.expiry_at),
        })
    return pd.DataFrame.from_records(recs, columns=list(_BOOK_COLUMNS))


def book_from_frame(df) -> list[BookRow]:
    """``BookRow`` list from a frame with ``_BOOK_COLUMNS`` (option columns empty for equity and
    shares rows).

    ``kind`` selects the instrument: "option" -> ``Option`` (with ``expiry_at`` when given; a
    missing ``expiry`` is NaN then), "equity" -> ``Equity`` (multiplier from the frame, default
    1), "shares" -> None. A frame without a ``kind`` column (or an empty cell) is read the legacy
    way: an option when ``right`` is set, else shares. Equity and share rows must leave the option
    fields (right, strike, expiry, expiry_at) empty, inferred or not: a legacy row without
    ``right`` that carries a strike, expiry or expiry_at raises instead of loading as shares (it
    is probably an option row that lost its right; Phase 2 ignored the fields and loaded
    quantity x multiplier shares). Instrument-level ids are not stored: the row's ids apply
    (``BookRow.resolved_instrument()``).
    """
    pd = _pd()
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a DataFrame, got {type(df).__name__}")
    missing = [c for c in ("instrument_id", "underlying_id", "quantity", "as_of")
               if c not in df.columns]
    if missing:
        raise ValueError(f"book frame is missing required columns {missing}")
    out = []
    for i, rec in enumerate(df.to_dict(orient="records")):
        get = lambda k: _none(rec.get(k))  # noqa: E731
        right = get("right")
        kind = get("kind")
        inferred = kind is None
        if inferred:
            kind = "shares" if right is None else "option"
        if kind not in BOOK_KINDS:
            raise ValueError(f"book frame row {i}: kind must be one of {BOOK_KINDS}, got {kind!r}")
        mult = get("multiplier")
        if kind == "option":
            expiry_at = get("expiry_at")
            expiry = get("expiry")
            if expiry is None and expiry_at is not None:
                expiry = np.nan          # the instant carries the expiry (contract §1.6)
            inst = Option(right=right, strike=get("strike"), expiry=expiry,
                          style=get("style") or "european",
                          multiplier=mult if mult is not None else 100.0, expiry_at=expiry_at)
        else:
            set_fields = [c for c in ("right", "strike", "expiry", "expiry_at")
                          if get(c) is not None]
            if set_fields and inferred:
                raise ValueError(f"book frame row {i}: no 'right' (and no 'kind'), so the row "
                                 f"reads as shares, but it carries the option fields "
                                 f"{set_fields}; set 'right' (or kind='option') for an option "
                                 "row, or leave the option fields empty for shares")
            if set_fields:
                raise ValueError(f"book frame row {i}: kind {kind!r} conflicts with the option "
                                 f"fields {set_fields} (leave them empty)")
            inst = (None if kind == "shares" else
                    Equity(get("underlying_id"), multiplier=mult if mult is not None else 1.0))
        beta_measure = get("beta_measure") or "P"
        out.append(BookRow(inst, get("quantity"), instrument_id=get("instrument_id"),
                           underlying_id=get("underlying_id"), as_of=get("as_of"),
                           multiplier=mult, fund_id=get("fund_id"),
                           structure_id=get("structure_id"), beta_u=get("beta_u"),
                           beta_source=get("beta_source"), beta_measure=beta_measure,
                           position_id=get("position_id")))
    return out


# ------------------------------------------------------------------------------ attribution

def attribution_to_frame(result):
    """Long-format attribution rows as a DataFrame: ``pd.DataFrame(result.columns())``.

    ``result`` is a ``dlab.attribution.result.AttributionResult`` or any object with a
    ``columns()`` method returning a mapping of equal-length 1-D arrays (duck-typed; this module
    does not import dlab.attribution). datetime64 columns (``period_start`` / ``period_end``) are
    returned UTC-aware, as every ``*_to_pandas`` adapter here does; every other column is passed
    through unchanged.
    """
    pd = _pd()
    columns = getattr(result, "columns", None)
    if not callable(columns):
        raise ValueError("result must be an AttributionResult (an object with a columns() method), "
                         f"got {type(result).__name__}")
    data = columns()
    if not isinstance(data, Mapping):
        raise ValueError(f"result.columns() must return a mapping of column -> array, got "
                         f"{type(data).__name__}")
    df = pd.DataFrame(dict(data))
    for name in df.columns:
        if np.asarray(data[name]).dtype.kind == "M":
            df[name] = df[name].dt.tz_localize("UTC")
    return df
