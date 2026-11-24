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
      (scalars), share rows leave them empty.

Sources: IMPLEMENTATION_PLAN.md §2.4 ("pandas adapters only in data/io.py"), §2.5 ([data] extra);
    Phase 2 interface contract §8; DESIGN.md principle 9 (optional extras imported lazily); Phase 2
    substrate review m2 (unknown ``columns`` keys), m4 (diagnostics carried through attrs).

Limitations: no file readers (CSV / parquet / SQL) - read with the dataframe library, then adapt;
    ``book_to_frame`` needs scalar option strikes / expiries; ``df.attrs`` is not preserved by every
    dataframe operation, so pass the snapshot scalars explicitly after transforming a frame.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._util.compat import require_extra
from ..core.instruments import Option
from .schemas import BookRow, OptionChainSnapshot, PriceSeries, ReturnSeries, RVSeries

__all__ = [
    "chain_to_frame", "chain_from_frame",
    "price_series_to_pandas", "price_series_from_pandas",
    "return_series_to_pandas", "return_series_from_pandas",
    "rv_series_to_pandas", "rv_series_from_pandas",
    "book_to_frame", "book_from_frame",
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

_BOOK_COLUMNS = ("instrument_id", "underlying_id", "quantity", "multiplier", "as_of", "fund_id",
                 "structure_id", "beta_u", "beta_source", "beta_measure", "right", "strike",
                 "expiry", "style")


def book_to_frame(rows):
    """One row per ``BookRow`` (columns ``_BOOK_COLUMNS``; option fields empty for shares)."""
    pd = _pd()
    recs = []
    for i, row in enumerate(rows):
        if not isinstance(row, BookRow):
            raise ValueError(f"rows[{i}] must be a BookRow, got {type(row).__name__}")
        inst = row.instrument
        if inst is not None and (np.ndim(inst.strike) or np.ndim(inst.expiry)):
            raise ValueError(f"rows[{i}]: book_to_frame needs a scalar strike and expiry")
        recs.append({
            "instrument_id": row.instrument_id, "underlying_id": row.underlying_id,
            "quantity": row.quantity, "multiplier": row.multiplier,
            "as_of": pd.Timestamp(row.as_of).tz_localize("UTC"), "fund_id": row.fund_id,
            "structure_id": row.structure_id, "beta_u": row.beta_u,
            "beta_source": row.beta_source, "beta_measure": row.beta_measure,
            "right": None if inst is None else inst.right,
            "strike": None if inst is None else float(inst.strike),
            "expiry": None if inst is None else float(inst.expiry),
            "style": None if inst is None else inst.style,
        })
    return pd.DataFrame.from_records(recs, columns=list(_BOOK_COLUMNS))


def book_from_frame(df) -> list[BookRow]:
    """``BookRow`` list from a frame with ``_BOOK_COLUMNS`` (option columns empty for shares)."""
    pd = _pd()
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"df must be a DataFrame, got {type(df).__name__}")
    missing = [c for c in ("instrument_id", "underlying_id", "quantity", "as_of")
               if c not in df.columns]
    if missing:
        raise ValueError(f"book frame is missing required columns {missing}")
    out = []
    for rec in df.to_dict(orient="records"):
        get = lambda k: _none(rec.get(k))  # noqa: E731
        right = get("right")
        if right is None:
            inst = None
        else:
            inst = Option(right=right, strike=get("strike"), expiry=get("expiry"),
                          style=get("style") or "european",
                          multiplier=get("multiplier") if get("multiplier") is not None else 100.0)
        beta_measure = get("beta_measure") or "P"
        out.append(BookRow(inst, get("quantity"), instrument_id=get("instrument_id"),
                           underlying_id=get("underlying_id"), as_of=get("as_of"),
                           multiplier=get("multiplier"), fund_id=get("fund_id"),
                           structure_id=get("structure_id"), beta_u=get("beta_u"),
                           beta_source=get("beta_source"), beta_measure=beta_measure))
    return out
