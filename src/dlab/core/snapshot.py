"""``MarketSnapshot``: one timestamped, multi-underlying market state keyed by ids.

Purpose
    The market input of Phase 3 exposure and attribution: spots and continuous dividend yields per
    ``underlying_id``, one flat continuously compounded rate, and per-contract Black-Scholes
    implied vols and option marks per ``instrument_id`` (sticky-strike, contract L4), plus an
    optional borrow cost per underlying. ``market_for(instrument)`` builds the single-underlying
    ``dlab.core.Market`` every pricer takes; ``dt_to(later)`` is the attribution period length.

Equations
    q_u   = div_yield[u] + borrow.get(u, 0)          (borrow is a q adjustment, plan §7 / L5)
    Market(S_u, r, q_u, sigma)                       sigma = implied_vol[instrument_id] when that key
                                                     exists (0.0 stays 0.0), else None; an explicit
                                                     ``sigma=`` overrides
    dt    = year_fraction(t0, t1)                    ACT/365F calendar years (L1): Fri 21:00Z ->
                                                     Mon 21:00Z = 3/365

Units
    spot, marks: currency per unit of underlying (a mark is the per-share option premium, the unit
    of V); rate, div_yield, borrow: annualized continuous decimals; implied_vol: annualized decimal
    BS vol (0.20 = 20%); as_of: a UTC instant stored as ``numpy.datetime64[us]``.

Measure labels (ERRATA GP-27)
    Spots and option marks are traded quotes: ``MarketSnapshot.MARK_MEASURE = "traded"``. An
    implied vol carries no label of its own: it inherits the label of the price it inverts
    (``dlab.vol.implied``). There is deliberately NO ``measure`` field (SPEC §5.2's
    ``measure = "Q"`` would mislabel the marks): model values and Greeks computed FROM a snapshot
    carry the pricer's Q label. ``implied_vol`` holds BS implied vols only; a model-parameter vol
    (Merton diffusion sigma, Heston v0) never goes in a snapshot (L4a).

Validation (``__post_init__``; D-inf; conventions §5)
    * ``as_of`` through ``dlab.core.daycount.to_utc_instant`` (a time of day is required; NaT,
      None and non-dates raise).
    * Every mapping must be a ``collections.abc.Mapping`` whose keys are ids under the rule of
      ``dlab.core.instruments.check_id`` (non-empty str, no leading or trailing whitespace, not
      starting with "<", which is reserved for sentinels such as "<cash>"): a key that no valid
      book id can match raises here instead of surfacing later as a "missing id". It is stored as
      a read-only ``MappingProxyType`` copy of Python floats (a later change to the caller's dict
      does not leak in). None values, bools, strings, arrays and +/-inf raise ValueError naming
      the mapping and key (the None message suggests NaN only where NaN is allowed).
    * spot >= 0 or NaN; implied_vol >= 0 or NaN; option_mark >= 0 or NaN (NaN = missing data,
      propagates); div_yield and borrow finite (NaN raises, as ``Market`` rejects a NaN q); rate a
      finite scalar (NaN raises: Market rule; None raises "rate is required"). Negative rates
      and yields are valid. Implied vols are not range-checked beyond >= 0: an IV typed in vol
      points (20.0 for 20%) is accepted (an opt-in large-IV guard would change the frozen
      signature; see Limitations).
    * ``source`` is a non-empty provenance string.

Lookups (``spot_of``, ``q_of``, ``iv_of``, ``mark_of``)
    A str id (or a 0-d array of one, R1) returns a Python float; an array-like of str returns a
    float64 ndarray of the same shape (shape (1,) stays (1,)). A missing key raises ValueError
    listing at most 10 missing ids (first-seen order) and the count; ``iv_of`` / ``mark_of`` take
    ``missing="nan"`` to return NaN instead. A missing ``div_yield`` key always raises ("pass 0.0 explicitly"): there is no
    default dividend yield. Non-str ids raise.

Sources: Phase 3 interface contract §0.2 (L1, L4, L4a, L5, L10), §1.4; SPEC_GREEK_PNL_ATTRIBUTION
    §3.1 (timing, units), §5.2 (MarketSnapshot); specs/COMPONENT_CATALOG.md GP.C05;
    IMPLEMENTATION_PLAN §2.4, §7 (borrow as a q adjustment, default 0); ERRATA GP-27 (snapshot
    labels), HP-28 (BS IVs only, not Heston sqrt(v0)); docs/conventions.md §1 (ACT/365F), §4
    (measure vocabulary), §5 (input policy).

Limitations
    * One flat rate per snapshot (a DiscountCurve rate is deferred, contract §13); dividends are a
      continuous yield (discrete ex-date attribution is deferred).
    * No ``OptionChainSnapshot`` -> ``MarketSnapshot`` adapter yet (contract §13).
    * The vol is sticky-strike per contract: there is no surface and no sticky-delta dynamics (P7).
    * Instances are not hashable (the mappings are read-only views of dicts); pickling and
      ``copy`` work through ``__reduce__``.
    * Lookups are Python-level dict gets (about 0.1 us per id); 1e5 ids take a few milliseconds.
      Construction checks every key against the id rule (about 0.15 us per key).
    * No guard against an implied vol passed in vol points (20.0 instead of 0.20): it is a
      valid >= 0 number here and prices as a 2000% vol (review R5-10; an ``allow_large``
      opt-in, like revalue_grid's ``allow_large_vol_shocks``, needs a contract change).
"""
from __future__ import annotations

import math
import types
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from typing import Any, ClassVar

import numpy as np

from .._util.arrays import as_float_array
from .daycount import to_utc_instant, year_fraction
from .instruments import RESERVED_ID_PREFIX, Equity, Option
from .market import Market

__all__ = ["MarketSnapshot", "EMPTY"]

#: the empty read-only mapping used as the default of every optional mapping field
EMPTY: Mapping[str, float] = types.MappingProxyType({})

_MISSING_LIST = 10
_FROM_SNAPSHOT = object()        # sentinel: market_for(..., sigma=<from snapshot>)


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _number(v: Any, what: str, *, allow_nan: bool = True) -> float:
    """One mapping value -> Python float (None, bools, strings, arrays raise naming ``what``).
    ``allow_nan`` only shapes the None message: NaN is suggested where it marks missing data."""
    if type(v) is float:
        return v
    if v is None:
        raise ValueError(f"{what} must not be None "
                         + ("(pass NaN to mark a missing value)" if allow_nan
                            else "(pass a finite value; NaN is not allowed here)"))
    if isinstance(v, (bool, np.bool_)):
        raise ValueError(f"{what} must be a real number, got {v!r}")
    if isinstance(v, (int, float, np.integer, np.floating)):
        return float(v)
    try:
        a = as_float_array(v, what)
    except ValueError:
        raise ValueError(f"{what} must be a real number, got {_short(v)}") from None
    if a.ndim != 0 or a.dtype.kind != "f" or np.asarray(v).dtype.kind == "b":
        raise ValueError(f"{what} must be a real scalar, got {_short(v)}")
    return float(a)


def _float_map(m: Any, name: str, *, allow_nan: bool, nonneg: bool) -> Mapping[str, float]:
    if not isinstance(m, Mapping):
        raise ValueError(f"MarketSnapshot.{name} must be a mapping of id -> value (e.g. a dict), "
                         f"got {_short(m)}")
    keys, vals = list(m.keys()), list(m.values())
    if (all(type(k) is str and k and k == k.strip() and k[0] != RESERVED_ID_PREFIX for k in keys)
            and all(type(v) is float for v in vals)):
        # fast path (all str keys, all Python float values): vectorized checks; the slow loop
        # below re-runs only to build the error message when a check fails
        a = np.array(vals, dtype=np.float64)
        with np.errstate(invalid="ignore"):
            bad = np.isinf(a)
            if not allow_nan:
                bad |= np.isnan(a)
            if nonneg:
                bad |= a < 0.0
        if not bad.any():
            return types.MappingProxyType(dict(zip(keys, vals)))
    out: dict[str, float] = {}
    for k, v in m.items():
        if not (isinstance(k, str) and k and k == k.strip()
                and not k.startswith(RESERVED_ID_PREFIX)):
            raise ValueError(f"MarketSnapshot.{name} keys must be ids: non-empty strings without "
                             f"leading or trailing whitespace that do not start with "
                             f"'{RESERVED_ID_PREFIX}' (reserved for sentinels such as '<cash>'), "
                             f"got {_short(k)}")
        what = f"MarketSnapshot.{name}[{k!r}]"
        x = _number(v, what, allow_nan=allow_nan)
        if math.isinf(x):
            raise ValueError(f"{what} must be finite{' or NaN' if allow_nan else ''} (+/-inf is "
                             f"not a valid input), got {x!r}")
        if math.isnan(x) and not allow_nan:
            raise ValueError(f"{what} must be finite (NaN is not allowed here), got nan")
        if nonneg and x < 0.0:
            raise ValueError(f"{what} must be >= 0, got {x!r}")
        out[str(k)] = x
    return types.MappingProxyType(out)


def _rebuild(as_of, spot, rate, div_yield, implied_vol, option_mark, borrow, source):
    return MarketSnapshot(as_of, spot, rate, div_yield=div_yield, implied_vol=implied_vol,
                          option_mark=option_mark, borrow=borrow, source=source)


def _scalar_id(ids: Any) -> Any:
    """A 0-d ndarray id is a scalar id (R1: all-0-d input gives a Python float): unwrap it, and
    make a str subclass (``numpy.str_``) a plain str. Anything else is returned unchanged."""
    if isinstance(ids, np.ndarray) and ids.ndim == 0:
        ids = ids[()]
    if isinstance(ids, str) and type(ids) is not str:
        ids = str(ids)
    return ids


def _id_list(ids: Any) -> tuple[list[str], tuple[int, ...]]:
    """Array-like of str ids -> (flat list of str, shape); anything else raises."""
    if isinstance(ids, np.ndarray) and ids.dtype.kind == "U" and ids.ndim > 0:
        return ids.ravel().tolist(), ids.shape           # fast path: a numpy unicode array
    bad = ("ids must be a str or an array-like of str (instrument / underlying ids), "
           f"got {_short(ids)}")
    if ids is None or isinstance(ids, (bytes, int, float, np.number, Mapping)):
        raise ValueError(bad)
    try:
        arr = np.asarray(ids, dtype=object)
    except (TypeError, ValueError):
        raise ValueError(bad) from None
    if arr.ndim == 0:
        raise ValueError(bad)
    flat = arr.ravel().tolist()
    for e in flat:
        if not isinstance(e, str):
            raise ValueError(bad + f" (element {_short(e)})")
    return flat, arr.shape


@dataclass(frozen=True, slots=True)
class MarketSnapshot:
    """Market state at one UTC instant, keyed by underlying_id / instrument_id (see the module)."""

    as_of: Any                                       # UTC instant -> numpy.datetime64[us]
    spot: Mapping[str, float]                        # underlying_id -> S >= 0 or NaN
    rate: float                                      # flat continuous r, finite
    _: KW_ONLY
    div_yield: Mapping[str, float] = field(default_factory=lambda: EMPTY)           # underlying_id -> q (finite; no default)
    implied_vol: Mapping[str, float] = field(default_factory=lambda: EMPTY)         # instrument_id -> BS IV >= 0 or NaN
    option_mark: Mapping[str, float] = field(default_factory=lambda: EMPTY)         # instrument_id -> mark per unit >= 0 or NaN
    borrow: Mapping[str, float] = field(default_factory=lambda: EMPTY)              # underlying_id -> borrow cost added to q
    source: str = "unspecified"                      # provenance text

    MARK_MEASURE: ClassVar[str] = "traded"           # GP-27: spots and marks are traded quotes

    def __post_init__(self) -> None:
        set_ = object.__setattr__
        set_(self, "as_of", to_utc_instant(self.as_of, "as_of"))
        if self.spot is None:
            raise ValueError("MarketSnapshot.spot is required (a mapping underlying_id -> S)")
        set_(self, "spot", _float_map(self.spot, "spot", allow_nan=True, nonneg=True))
        if self.rate is None:
            raise ValueError("MarketSnapshot.rate is required: a finite flat continuously "
                             "compounded rate (decimal, e.g. 0.05), got None")
        rate = _number(self.rate, "MarketSnapshot.rate", allow_nan=False)
        if not math.isfinite(rate):
            raise ValueError(f"MarketSnapshot.rate must be finite (a flat continuous rate; NaN "
                             f"and +/-inf raise, as for Market), got {rate!r}")
        set_(self, "rate", rate)
        set_(self, "div_yield", _float_map(self.div_yield, "div_yield", allow_nan=False,
                                           nonneg=False))
        set_(self, "implied_vol", _float_map(self.implied_vol, "implied_vol", allow_nan=True,
                                             nonneg=True))
        set_(self, "option_mark", _float_map(self.option_mark, "option_mark", allow_nan=True,
                                             nonneg=True))
        set_(self, "borrow", _float_map(self.borrow, "borrow", allow_nan=False, nonneg=False))
        if not (isinstance(self.source, str) and self.source.strip()):
            raise ValueError(f"MarketSnapshot.source must be a non-empty provenance string, got "
                             f"{_short(self.source)}")

    def __reduce__(self):
        return (_rebuild, (self.as_of, dict(self.spot), self.rate, dict(self.div_yield),
                           dict(self.implied_vol), dict(self.option_mark), dict(self.borrow),
                           self.source))

    # ------------------------------------------------------------------ lookups
    @staticmethod
    def _lookup(mapping: Mapping[str, float], ids: Any, *, field: str, key: str, missing: str,
                hint: str) -> Any:
        if missing not in ("raise", "nan"):
            raise ValueError(f"missing must be 'raise' or 'nan', got {missing!r}")
        ids = _scalar_id(ids)
        if isinstance(ids, str):
            v = mapping.get(ids)
            if v is not None:
                return v
            if missing == "nan":
                return math.nan
            raise ValueError(f"MarketSnapshot.{field} has no entry for {key} {ids!r}{hint}")
        flat, shape = _id_list(ids)
        if missing == "raise":
            absent_set = set(flat).difference(mapping.keys())
            if absent_set:
                absent = [k for k in dict.fromkeys(flat) if k in absent_set]   # first-seen order
                shown = ", ".join(repr(k) for k in absent[:_MISSING_LIST])
                more = f" (+{len(absent) - _MISSING_LIST} more)" if len(absent) > _MISSING_LIST \
                    else ""
                raise ValueError(f"MarketSnapshot.{field} has no entry for {len(absent)} missing "
                                 f"{key}(s): {shown}{more}{hint}")
        get = mapping.get
        nan = math.nan
        out = np.array([get(k, nan) for k in flat], dtype=np.float64)
        return out.reshape(shape)

    def spot_of(self, ids: Any) -> Any:
        """Spot per underlying_id (a missing id raises)."""
        return self._lookup(self.spot, ids, field="spot", key="underlying_id", missing="raise",
                            hint="")

    def q_of(self, ids: Any) -> Any:
        """Continuous yield q = div_yield[u] + borrow.get(u, 0) per underlying_id; a missing
        div_yield always raises (no default)."""
        hint = "; pass 0.0 explicitly for a non-dividend underlying (there is no default q)"
        ids = _scalar_id(ids)
        q = self._lookup(self.div_yield, ids, field="div_yield", key="underlying_id",
                         missing="raise", hint=hint)
        if not self.borrow:
            return q
        b = self._lookup(self.borrow, ids, field="borrow", key="underlying_id", missing="nan",
                         hint="")
        if isinstance(ids, str):
            return q + (0.0 if math.isnan(b) else b)
        return q + np.where(np.isnan(b), 0.0, b)

    def iv_of(self, ids: Any, *, missing: str = "raise") -> Any:
        """BS implied vol per instrument_id (``missing="nan"``: NaN for an absent id)."""
        return self._lookup(self.implied_vol, ids, field="implied_vol", key="instrument_id",
                            missing=missing, hint=" (pass missing='nan' to get NaN instead)")

    def mark_of(self, ids: Any, *, missing: str = "raise") -> Any:
        """Option mark (per unit of underlying, "traded") per instrument_id."""
        return self._lookup(self.option_mark, ids, field="option_mark", key="instrument_id",
                            missing=missing, hint=" (pass missing='nan' to get NaN instead)")

    # ------------------------------------------------------------------ market / period
    def market_for(self, instrument: Any, *, sigma: Any = _FROM_SNAPSHOT) -> Market:
        """``Market(spot, rate, div_yield=q_of(u), sigma=...)`` for one Option or Equity.

        sigma defaults to ``implied_vol[instrument_id]`` when that key exists (an IV of 0.0 stays
        0.0), else None; Equity gets None. An explicit ``sigma=`` (including None) overrides it.
        """
        if not isinstance(instrument, (Option, Equity)):
            raise ValueError(f"market_for needs an instrument (dlab.core.Option or Equity), got "
                             f"{type(instrument).__name__}")
        u = instrument.underlying_id
        if u is None:
            raise ValueError("market_for needs the option's underlying_id (the snapshot is keyed "
                             "by ids)")
        if sigma is _FROM_SNAPSHOT:
            if isinstance(instrument, Equity):
                sigma = None
            else:
                if instrument.instrument_id is None:
                    raise ValueError("market_for needs the option's instrument_id to look up its "
                                     "implied vol (or pass sigma= explicitly)")
                sigma = self.implied_vol.get(instrument.instrument_id)
        return Market(self.spot_of(u), self.rate, div_yield=self.q_of(u), sigma=sigma)

    def dt_to(self, later: "MarketSnapshot") -> float:
        """Period length year_fraction(self.as_of, later.as_of) in ACT/365F years; t1 <= t0
        raises."""
        if not isinstance(later, MarketSnapshot):
            raise ValueError(f"dt_to needs a later MarketSnapshot, got {type(later).__name__}")
        if not later.as_of > self.as_of:
            raise ValueError(f"t1 must be after t0: later.as_of {later.as_of} <= as_of "
                             f"{self.as_of}")
        return float(year_fraction(self.as_of, later.as_of))
