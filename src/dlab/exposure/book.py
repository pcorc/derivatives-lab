"""``Book``: the columnar, validated position table that exposure and attribution consume.

Purpose
    One immutable table of n >= 1 positions (option and equity rows), built once (from
    ``dlab.data.BookRow`` objects or directly from arrays) and then read by every book-level
    computation: the pricing adapter (``dlab.exposure.pricing``), aggregation, translation,
    scenarios and attribution. Columns are read-only numpy arrays indexed by position, so a 1e5
    position book is grouped, priced and summed with array operations instead of Python objects
    (contract L6, L9).

Columns (every array 1-D of length n, read-only)
    position_id, instrument_id, underlying_id, fund_id, structure_id   unicode ids
    kind                    "option" | "equity"
    right, style            "call"/"put", "european"/"american" ("" on equity rows)
    strike, expiry          float64; expiry = tau in years (ACT/365F) at as_of; NaN on equity rows,
                            and expiry may be NaN on an option row only when expiry_at is set
    quantity, multiplier    float64: signed contracts / shares n and the multiplier M
    beta_u                  float64 user beta of the underlying (P label; NaN = absent)
    expiry_at, as_of        datetime64[us] UTC instants (expiry_at NaT when absent)
    beta_source             object: provenance text, None when beta is absent
    beta_measure            unicode: "P" or "P-forecast:<model>", "" when beta is absent
    Sentinels: ``UNSTRUCTURED = "<unstructured>"`` for a missing structure_id and
    ``NO_FUND = "<no fund>"`` for a missing fund_id (ids starting with "<" are otherwise
    reserved and raise).

Equations
    N_i = n_i M_i                       ``units``: signed units of the underlying
    tau_i(t) = year_fraction(t, expiry_at_i)   (``tau_source="expiry_at"``; ACT/365F, L7)
    tau_i = expiry_i                    (``tau_source="option.expiry"``: the stored year fraction)
    "auto" uses expiry_at where it is set, else expiry (the source is returned per row).
    group_codes: per key c_k = unique(col_k, return_inverse); the codes are combined key by key
    and re-densified, code <- unique(code * card_k + c_k, return_inverse), so a code stays < n and
    the mixed-radix product never overflows int64 (contract §1.6).

Units
    strike: currency per unit of underlying; expiry / tau: years (ACT/365F); quantity: contracts
    or shares (signed); multiplier: units of underlying per contract; units = n M: underlying units.

Validation (vectorized; ValueError naming the first offending position_id)
    n >= 1; unique position_id; ids non-empty, no surrounding whitespace, not starting with "<"
    (except the exact sentinel in fund_id / structure_id); kind in {option, equity}; option rows:
    right in {call, put}, style in {european, american}, strike finite > 0, expiry >= 0 (NaN only
    when expiry_at is set); equity rows: right "", style "" or "european" (stored ""), strike,
    expiry NaN and expiry_at NaT; multiplier finite > 0; quantity finite (0 allowed); +/-inf in
    any numeric column raises (D-inf); as_of a UTC instant (date-only, NaT raise); expiry_at a
    UTC instant or NaT (date-only raises); a finite beta_u needs a beta_source and a "P" /
    "P-forecast:<m>" beta_measure (where beta_u is NaN the measure is stored "" and the source
    None).
    Cross-checks (review R3-EXP-08 / -09): an option row with both a finite expiry and an
    expiry_at needs expiry = max(year_fraction(as_of, expiry_at), 0) within ``EXPIRY_TOL`` = 1e-9
    years (L7: the two tau sources are never mixed silently; a passed expiry_at goes with 0);
    rows sharing an instrument_id must agree on ``INSTRUMENT_TERMS`` (underlying_id, kind,
    right, style, strike, multiplier, expiry_at) and, at one as_of, on expiry, because the
    snapshot keys IVs and marks by instrument_id.
    ``check_spot(book, spot)`` (used by aggregation and translate) accepts one spot per
    underlying: a scalar only for a one-underlying book, and no two finite spots for rows of one
    underlying_id (review R3-EXP-07).

Sources: Phase 3 interface contract §0.2 (L6, L7, L9, L10), §1.5 (BookRow), §1.6;
    SPEC_GREEK_PNL_ATTRIBUTION §3.9 (positions, hierarchy), §5.2 (Instrument / Position schema);
    specs/COMPONENT_CATALOG.md GP.C04, GP.C05, GP.C06 (hierarchy keys); IMPLEMENTATION_PLAN §2.2,
    §2.4; ERRATA GP stale-claims table (Option already has a multiplier), GP-27 (marks "traded");
    Phase 3 review R3-EXP-07 (one spot per underlying), R3-EXP-08 (expiry vs expiry_at, L7),
    R3-EXP-09 (instrument terms).

Limitations
    * Option and Equity rows only (L6): ``from_rows`` refuses any other instrument type; a generic
      per-object path waits for P4 structures.
    * beta_u is validated per row (contract §1.6): rows of one underlying may carry different
      betas or P labels (e.g. per-fund benchmarks). ``translate`` lists such underlyings in
      ``diagnostics["beta_conflicts"]``, and ``Translation.totals`` refuses mixed P labels.
    * Contracts are scalar: an Option with an array strike or expiry raises in ``BookRow`` (review
      R5-7) and again, as defence in depth, in ``from_rows``.
    * ``Book`` compares by value (``==``; NaN / NaT equal to themselves) and is unhashable.
    * Group codes are cached per column on the instance (``group_codes`` is called once per level
      by aggregation); the cache is private and never affects results.
    * ``from_rows`` costs a few microseconds per row (about 0.5 s per 1e5 rows); large books should
      be built with ``from_arrays``.
"""
from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from ..core.daycount import to_utc_instant, year_fraction
from ..core.instruments import INSTRUMENT_TYPES, RESERVED_ID_PREFIX, Option
from ..core.result import validate_measure

__all__ = ["Book", "UNSTRUCTURED", "NO_FUND", "KINDS", "TAU_SOURCES", "COLUMNS", "EXPIRY_TOL",
           "INSTRUMENT_TERMS", "check_spot"]

#: sentinel stored for a missing structure_id
UNSTRUCTURED = "<unstructured>"
#: sentinel stored for a missing fund_id
NO_FUND = "<no fund>"
#: the row kinds a Book holds (contract L6)
KINDS = ("option", "equity")
#: tau sources accepted by ``Book.tau_at`` (contract L7)
TAU_SOURCES = ("auto", "expiry_at", "option.expiry")
#: years: how far a stored expiry may sit from year_fraction(as_of, expiry_at) (about 32 ms)
EXPIRY_TOL = 1e-9
#: contract terms every row of one instrument_id must share
INSTRUMENT_TERMS = ("underlying_id", "kind", "right", "style", "strike", "multiplier",
                    "expiry_at")

_ID_COLS = ("position_id", "instrument_id", "underlying_id", "fund_id", "structure_id")
_STR_COLS = _ID_COLS + ("kind", "right", "style")
_FLOAT_COLS = ("strike", "expiry", "quantity", "multiplier", "beta_u")
_DT_COLS = ("expiry_at", "as_of")
#: every column of a Book, in field order
COLUMNS: tuple[str, ...] = _STR_COLS + _FLOAT_COLS + _DT_COLS + ("beta_source", "beta_measure")
_SENTINEL = {"fund_id": NO_FUND, "structure_id": UNSTRUCTURED}
_NAT = np.datetime64("NaT", "us")
_DATE_UNITS = ("Y", "M", "W", "D")


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


# ============================================================================ column coercion

def _broadcast(a: np.ndarray, name: str, n: int) -> np.ndarray:
    if a.ndim == 0:
        return np.full(n, a[()], dtype=a.dtype) if a.dtype != object else \
            np.array([a[()]] * n, dtype=object)
    if a.ndim != 1 or a.shape[0] != n:
        raise ValueError(f"Book column {name} must be a scalar or a 1-D array of length n = {n} "
                         f"(one entry per position), got shape {a.shape}")
    return a


def _str_column(x: Any, name: str, n: int | None, *, none_as: str | None = None) -> np.ndarray:
    """Strings (scalar or 1-D) -> a unicode array; None (or None elements) -> ``none_as`` when
    given, else ValueError."""
    bad = f"Book column {name} must hold strings, got {_short(x)}"
    if x is None:
        if none_as is None:
            raise ValueError(f"Book column {name} is required (got None)")
        x = none_as
    if isinstance(x, str):
        a = np.asarray(x)
    else:
        try:
            raw = np.asarray(x, dtype=object) if not isinstance(x, np.ndarray) else x
        except ValueError:
            raise ValueError(bad) from None
        if raw.dtype.kind == "U":
            a = raw
        elif raw.dtype.kind == "O":
            flat = raw.ravel().tolist()
            out = []
            for e in flat:
                if e is None:
                    if none_as is None:
                        raise ValueError(f"Book column {name} must not hold None")
                    e = none_as
                elif not isinstance(e, str):
                    raise ValueError(bad + f" (element {_short(e)})")
                out.append(e)
            a = np.array(out, dtype=str).reshape(raw.shape) if out else \
                np.empty(raw.shape, dtype="<U1")
        else:
            raise ValueError(bad)
    if n is None:
        if a.ndim != 1:
            raise ValueError(f"Book column {name} must be a 1-D array of ids (one per position), "
                             f"got shape {a.shape}")
        n = a.shape[0]
    return np.array(_broadcast(a, name, n), dtype=str)


def _float_column(x: Any, name: str, n: int) -> np.ndarray:
    a = as_float_array(x, f"Book column {name}")
    if np.asarray(x).dtype.kind == "b":
        raise ValueError(f"Book column {name} must be real numbers, got booleans")
    return np.array(_broadcast(a, name, n), dtype=np.float64)


def _instant(e: Any, name: str, allow_nat: bool) -> np.datetime64:
    if e is None or (isinstance(e, np.datetime64) and np.isnat(e)):
        if allow_nat:
            return _NAT
        raise ValueError(f"Book column {name} must be a UTC instant (NaT / None not allowed)")
    if isinstance(e, str) and e.strip() == "NaT":
        if allow_nat:
            return _NAT
        raise ValueError(f"Book column {name} must be a UTC instant (NaT not allowed)")
    return to_utc_instant(e, name)


def _dt_column(x: Any, name: str, n: int, *, allow_nat: bool) -> np.ndarray:
    if isinstance(x, np.ndarray) and x.dtype.kind == "M":
        unit = np.datetime_data(x.dtype)[0]
        nat = np.isnat(x)
        if not allow_nat and nat.any():
            raise ValueError(f"Book column {name} must hold UTC instants (NaT not allowed)")
        if unit == "generic":
            if not nat.all():
                raise ValueError(f"Book column {name} must be a datetime64 with a unit")
            a = np.full(x.shape, _NAT)
        elif unit in _DATE_UNITS and not nat.all():
            raise ValueError(f"{name} must include a time of day (UTC), got the date-only "
                             f"datetime64[{unit}] array; e.g. '2026-11-20T21:00:00Z'")
        else:
            a = x.astype("datetime64[us]")
        return np.array(_broadcast(a, name, n), dtype="datetime64[us]")
    if x is None or isinstance(x, (str, np.datetime64)) or not isinstance(
            x, (list, tuple, np.ndarray)):
        one = _instant(x, name, allow_nat)
        return np.full(n, one, dtype="datetime64[us]")
    raw = np.asarray(x, dtype=object)
    vals = [_instant(e, name, allow_nat) for e in raw.ravel().tolist()]
    a = np.array(vals, dtype="datetime64[us]").reshape(raw.shape) if vals else \
        np.empty(raw.shape, dtype="datetime64[us]")
    return np.array(_broadcast(a, name, n), dtype="datetime64[us]")


def _object_column(x: Any, name: str, n: int) -> np.ndarray:
    if x is None or isinstance(x, str):
        return np.array([x] * n, dtype=object)
    raw = np.asarray(x, dtype=object)
    out = _broadcast(raw, name, n)
    flat = out.tolist()
    for e in flat:
        if e is not None and not isinstance(e, str):
            raise ValueError(f"Book column {name} must hold strings or None, got {_short(e)}")
    res = np.empty(n, dtype=object)
    res[:] = flat
    return res


def _coerce(values: dict[str, Any]) -> dict[str, np.ndarray]:
    """Every column -> a fresh 1-D array of the column dtype (scalars broadcast to n)."""
    pid = _str_column(values["position_id"], "position_id", None)
    n = pid.shape[0]
    if n == 0:
        raise ValueError("an empty book is not allowed (Book needs n >= 1 positions)")
    out: dict[str, np.ndarray] = {"position_id": pid}
    for name in _STR_COLS[1:]:
        out[name] = _str_column(values[name], name, n, none_as=_SENTINEL.get(name))
    for name in _FLOAT_COLS:
        out[name] = _float_column(values[name], name, n)
    out["expiry_at"] = _dt_column(values["expiry_at"], "expiry_at", n, allow_nat=True)
    out["as_of"] = _dt_column(values["as_of"], "as_of", n, allow_nat=False)
    out["beta_source"] = _object_column(values["beta_source"], "beta_source", n)
    out["beta_measure"] = _str_column(values["beta_measure"], "beta_measure", n, none_as="")
    return out


# ============================================================================ validation

def _rv(x: Any) -> str:
    """repr of one column element as a plain Python value (str, float; datetime64 as text)."""
    if isinstance(x, np.datetime64):
        return str(x)
    return repr(x.item() if isinstance(x, np.generic) else x)


def _first(pid: np.ndarray, mask: np.ndarray) -> str:
    i = int(np.flatnonzero(mask)[0])
    k = int(np.count_nonzero(mask))
    more = f" (and {k - 1} more)" if k > 1 else ""
    return f"position_id {_rv(pid[i])}{more}"


def _check_ids(c: dict[str, np.ndarray]) -> None:
    pid = c["position_id"]
    for name in _ID_COLS:
        a = c[name]
        bad = np.char.str_len(a) == 0
        bad |= np.char.strip(a) != a
        reserved = np.char.startswith(a, RESERVED_ID_PREFIX)
        if name in _SENTINEL:
            reserved &= a != _SENTINEL[name]
        bad |= reserved
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            raise ValueError(
                f"invalid {name} {a[i]!r} at {_first(pid, bad)}: ids must be non-empty strings "
                f"without leading or trailing whitespace that do not start with "
                f"'{RESERVED_ID_PREFIX}' (reserved for the sentinels '{UNSTRUCTURED}', "
                f"'{NO_FUND}', '<cash>')")
    order = np.argsort(pid, kind="stable")
    srt = pid[order]
    dup = srt[1:] == srt[:-1]
    if dup.any():
        d = srt[1:][dup][0]
        raise ValueError(f"position_id must be unique; {d!r} appears more than once")


def _validate(c: dict[str, np.ndarray]) -> None:
    pid = c["position_id"]
    _check_ids(c)
    kind = c["kind"]
    bad = ~np.isin(kind, KINDS)
    if bad.any():
        raise ValueError(f"kind must be one of {KINDS} at {_first(pid, bad)}, got "
                         f"{kind[bad][0]!r}")
    opt = kind == "option"
    eq = ~opt
    for name in _FLOAT_COLS:
        a = c[name]
        bad = np.isinf(a)
        if bad.any():
            raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input) at "
                             f"{_first(pid, bad)}")
    right, style = c["right"], c["style"]
    strike, expiry, at = c["strike"], c["expiry"], c["expiry_at"]
    checks = (
        (opt & ~np.isin(right, ("call", "put")), "right must be 'call' or 'put' on option rows"),
        (opt & ~np.isin(style, ("european", "american")),
         "style must be 'european' or 'american' on option rows"),
        (opt & ~(strike > 0.0), "strike must be finite and > 0 on option rows"),
        (opt & (expiry < 0.0), "expiry (tau in years) must be >= 0 on option rows"),
        (opt & np.isnan(expiry) & np.isnat(at),
         "expiry (tau in years) may be NaN only when expiry_at is set (option rows)"),
        (eq & (right != ""), "equity rows carry no right (pass '')"),
        (eq & ~np.isin(style, ("", "european")), "equity rows carry no style"),
        (eq & ~(np.isnan(strike) & np.isnan(expiry)),
         "equity rows carry no strike or expiry (pass NaN)"),
        (eq & ~np.isnat(at), "equity rows carry no expiry_at (pass None / NaT)"),
        (~(c["multiplier"] > 0.0), "multiplier must be finite and > 0"),
        (np.isnan(c["quantity"]), "quantity must be finite (0 is allowed)"),
    )
    for mask, text in checks:
        if mask.any():
            raise ValueError(f"{text}; invalid at {_first(pid, mask)}")
    # beta: provenance and a P label when present; normalized away when absent
    beta = c["beta_u"]
    has = ~np.isnan(beta)
    src = c["beta_source"]
    if has.any():
        no_src = has & np.array([s is None or not s.strip() for s in src.tolist()], dtype=bool)
        if no_src.any():
            raise ValueError("a finite beta_u needs provenance: pass beta_source (estimator, "
                             f"window, date); missing at {_first(pid, no_src)}")
        meas = c["beta_measure"]
        for m in np.unique(meas[has]).tolist():
            ok = True
            try:
                validate_measure(m)
            except ValueError:
                ok = False
            if not ok or not m.startswith("P"):
                where = has & (meas == m)
                raise ValueError(f"beta_measure must be 'P' or 'P-forecast:<model>' (beta is a "
                                 f"real-world quantity), got {m!r} at {_first(pid, where)}")
    c["beta_measure"] = np.where(has, c["beta_measure"], "")
    src = src.copy()
    src[~has] = None
    c["beta_source"] = src
    # equity rows: right / style stored as ""
    c["style"] = np.where(eq, "", style)
    _check_expiry_sources(c, opt)
    _check_instrument_terms(c)


def _check_expiry_sources(c: dict[str, np.ndarray], opt: np.ndarray) -> None:
    """L7: an option row carrying both a year-fraction expiry and an expiry_at instant must say
    the same thing, expiry = max(year_fraction(as_of, expiry_at), 0) within EXPIRY_TOL years (the
    stored fraction cannot be negative, so an expiry_at already passed at as_of goes with 0)."""
    expiry, at = c["expiry"], c["expiry_at"]
    both = opt & ~np.isnan(expiry) & ~np.isnat(at)
    if not both.any():
        return
    yf = np.asarray(year_fraction(c["as_of"][both], at[both], allow_negative=True),
                    dtype=np.float64).reshape(-1)
    bad = np.zeros(expiry.shape, dtype=bool)
    bad[both] = ~(np.abs(expiry[both] - np.maximum(yf, 0.0)) <= EXPIRY_TOL)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        j = int(np.flatnonzero(np.flatnonzero(both) == i)[0])
        raise ValueError(
            f"expiry {_rv(expiry[i])} (tau in years at as_of) contradicts expiry_at {at[i]} at "
            f"{_first(c['position_id'], bad)}: year_fraction(as_of {c['as_of'][i]}, expiry_at) "
            f"= {float(yf[j])!r} (ACT/365F; tolerance {EXPIRY_TOL:g} years). The two tau "
            "sources are never mixed silently (contract L7): pass one of them, or make them agree")


def _sorted_runs(keys: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """(row order sorting by ``keys`` (first key primary), True where row order[k + 1] has the
    same key values as row order[k])."""
    order = np.lexsort(tuple(reversed(keys)))
    same = np.ones(order.size - 1, dtype=bool)
    for k in keys:
        s = k[order]
        same &= s[1:] == s[:-1]
    return order, same


def _differs(a: np.ndarray, order: np.ndarray, tol: float = 0.0) -> np.ndarray:
    """Adjacent rows (in ``order``) whose values differ: NaN / NaT equal themselves; floats differ
    when |x - y| > tol."""
    s = a[order]
    x, y = s[1:], s[:-1]
    if a.dtype.kind == "f":
        both_nan = np.isnan(x) & np.isnan(y)
        with np.errstate(invalid="ignore"):
            return ~both_nan & ~(np.abs(x - y) <= tol)
    if a.dtype.kind == "M":
        return x.view(np.int64) != y.view(np.int64)
    return x != y


def _check_instrument_terms(c: dict[str, np.ndarray]) -> None:
    """Rows sharing an instrument_id hold one contract: they must agree on its terms
    (``INSTRUMENT_TERMS``), and rows of it at one as_of on the year-fraction expiry (the IV, mark
    and model state of the snapshot are keyed by instrument_id)."""
    inst = c["instrument_id"]
    if inst.size < 2:
        return
    order, same = _sorted_runs([inst])
    if not same.any():
        return
    for name in INSTRUMENT_TERMS:
        bad = same & _differs(c[name], order)
        if bad.any():
            k = int(np.flatnonzero(bad)[0])
            i, j = int(order[k]), int(order[k + 1])
            col, pid = c[name], c["position_id"]
            raise ValueError(
                f"instrument_id {_rv(inst[i])} is held with different {name} ({_rv(col[i])} at "
                f"position_id {_rv(pid[i])}, {_rv(col[j])} at {_rv(pid[j])}): rows of one "
                f"instrument_id must share its contract "
                f"terms {INSTRUMENT_TERMS} (the snapshot keys IVs and marks by instrument_id)")
    order, same = _sorted_runs([inst, c["as_of"].view(np.int64)])
    bad = same & _differs(c["expiry"], order, EXPIRY_TOL)
    if bad.any():
        k = int(np.flatnonzero(bad)[0])
        i, j = int(order[k]), int(order[k + 1])
        raise ValueError(
            f"instrument_id {_rv(inst[i])} is held with different expiry (tau in years) at one "
            f"as_of ({_rv(c['expiry'][i])} at position_id {_rv(c['position_id'][i])}, "
            f"{_rv(c['expiry'][j])} at {_rv(c['position_id'][j])}): rows of one instrument_id must "
            "share its contract terms")


def check_spot(book: "Book", spot: Any, *, name: str = "spot") -> np.ndarray:
    """``spot`` (a scalar or an (n,) array: the S each row is valued at) as a float64 (n,) array,
    after checking that it is one spot per underlying: a scalar (or any input that is not a full
    (n,) array) is accepted only for a one-underlying book, and an (n,) array must not give two
    different finite spots to rows of one underlying_id (NaN marks a missing spot). Booleans,
    +/-inf and S < 0 raise. ValueError names the underlying."""
    if isinstance(spot, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got a boolean")
    if isinstance(spot, (list, tuple, np.ndarray)) and np.asarray(spot).dtype.kind == "b":
        raise ValueError(f"{name} must hold real numbers, got a boolean array")
    n = book.n
    a = as_float_array(spot, name)
    full = a.shape == (n,)
    try:
        a = np.broadcast_to(a, (n,))
    except ValueError:
        raise ValueError(f"{name} must be a scalar or an (n,) = ({n},) array (one S per "
                         f"position), got shape {a.shape}") from None
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input)")
    with np.errstate(invalid="ignore"):
        if (a < 0.0).any():
            raise ValueError(f"{name} must be >= 0 (NaN marks a missing value)")
    codes, n_und, first = book._column_codes("underlying_id")
    if not full and n_und > 1:
        und = book.underlying_id[first]
        raise ValueError(
            f"one {name} for a book of {n_und} underlyings ({', '.join(map(_rv, und[:5]))}"
            f"{', ...' if n_und > 5 else ''}): every row's display / dollar value would use the "
            f"same S; pass the (n,) array of each row's underlying spot")
    if full and n_und < n:
        fin = ~np.isnan(a)
        ref = np.full(n_und, np.nan)
        ref[codes[fin]] = a[fin]                            # last write wins per underlying
        bad = fin & (a != ref[codes])
        if bad.any():
            i = int(np.flatnonzero(bad)[0])
            u = book.underlying_id[i]
            vals = np.unique(a[fin & (book.underlying_id == u)])
            raise ValueError(
                f"{name} gives underlying_id {_rv(u)} more than one spot "
                f"({', '.join(repr(float(v)) for v in vals[:5])}; first at position_id "
                f"{_rv(book.position_id[i])}): one underlying has one spot (NaN marks a missing "
                "value)")
    return np.array(a, dtype=np.float64)


def _freeze(c: dict[str, np.ndarray]) -> None:
    for a in c.values():
        a.flags.writeable = False


def _rebuild(columns: dict[str, Any]) -> "Book":
    return Book(**columns)


# ============================================================================ Book

@dataclass(frozen=True, slots=True, eq=False, repr=False)
class Book:
    """Columnar, validated, read-only position table (see the module docstring)."""

    position_id: np.ndarray
    instrument_id: np.ndarray
    underlying_id: np.ndarray
    fund_id: np.ndarray
    structure_id: np.ndarray
    kind: np.ndarray
    right: np.ndarray
    style: np.ndarray
    strike: np.ndarray
    expiry: np.ndarray
    quantity: np.ndarray
    multiplier: np.ndarray
    beta_u: np.ndarray
    expiry_at: np.ndarray
    as_of: np.ndarray
    beta_source: np.ndarray
    beta_measure: np.ndarray
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        cols = _coerce({name: getattr(self, name) for name in COLUMNS})
        _validate(cols)
        _freeze(cols)
        for name, arr in cols.items():
            object.__setattr__(self, name, arr)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def _from_valid(cls, cols: dict[str, np.ndarray]) -> "Book":
        """Build from columns that are already validated (internal: select / with_quantity)."""
        new = object.__new__(cls)
        for name in COLUMNS:
            a = cols[name]
            if a.flags.writeable:
                a.flags.writeable = False
            object.__setattr__(new, name, a)
        object.__setattr__(new, "_cache", {})
        return new

    @classmethod
    def from_rows(cls, rows: Sequence[Any]) -> "Book":
        """Book from ``dlab.data.BookRow`` objects (``resolved_instrument()``,
        ``resolved_position_id``). An array strike / expiry, or an instrument that is neither an
        Option nor an Equity, raises ValueError."""
        from ..data.schemas import BookRow

        if isinstance(rows, BookRow):
            rows = [rows]
        rows = list(rows)
        if not rows:
            raise ValueError("an empty book is not allowed (from_rows needs >= 1 BookRow)")
        col: dict[str, list] = {name: [] for name in COLUMNS}
        for i, row in enumerate(rows):
            if not isinstance(row, BookRow):
                raise ValueError(f"rows[{i}] must be a dlab.data.BookRow, got "
                                 f"{type(row).__name__}")
            raw = row.instrument
            if raw is not None and not isinstance(raw, INSTRUMENT_TYPES):
                raise ValueError(
                    f"the Book holds Option and Equity rows only (contract L6); rows[{i}] "
                    f"({row.resolved_position_id!r}) has an instrument of type "
                    f"{type(raw).__name__} (other instruments wait for P4 structures)")
            inst = row.resolved_instrument()
            pid = row.resolved_position_id
            if isinstance(inst, Option):
                if np.ndim(inst.strike) != 0:
                    raise ValueError(f"rows[{i}] ({pid!r}): an Option with an array strike "
                                     "cannot be a Book row (one contract per row)")
                if np.ndim(inst.expiry) != 0:
                    raise ValueError(f"rows[{i}] ({pid!r}): an Option with an array expiry "
                                     "cannot be a Book row (one contract per row)")
                col["kind"].append("option")
                col["right"].append(inst.right)
                col["style"].append(inst.style)
                col["strike"].append(float(inst.strike))
                col["expiry"].append(float(inst.expiry))
                col["expiry_at"].append(_NAT if inst.expiry_at is None else inst.expiry_at)
            else:
                col["kind"].append("equity")
                col["right"].append("")
                col["style"].append("")
                col["strike"].append(math.nan)
                col["expiry"].append(math.nan)
                col["expiry_at"].append(_NAT)
            col["position_id"].append(pid)
            col["instrument_id"].append(row.instrument_id)
            col["underlying_id"].append(row.underlying_id)
            col["fund_id"].append(row.fund_id)
            col["structure_id"].append(row.structure_id)
            col["quantity"].append(row.quantity)
            col["multiplier"].append(row.multiplier)
            col["beta_u"].append(math.nan if row.beta_u is None else row.beta_u)
            col["as_of"].append(row.as_of)
            col["beta_source"].append(row.beta_source)
            col["beta_measure"].append(row.beta_measure if row.beta_u is not None else "")
        arrays: dict[str, Any] = {k: v for k, v in col.items()}
        arrays["expiry_at"] = np.array(col["expiry_at"], dtype="datetime64[us]")
        arrays["as_of"] = np.array(col["as_of"], dtype="datetime64[us]")
        return cls(**arrays)

    @classmethod
    def from_arrays(cls, *, position_id: Any, instrument_id: Any, underlying_id: Any,
                    quantity: Any, as_of: Any, kind: Any = "option", right: Any = "",
                    style: Any = "european", strike: Any = np.nan, expiry: Any = np.nan,
                    expiry_at: Any = None, multiplier: Any = None, fund_id: Any = None,
                    structure_id: Any = None, beta_u: Any = np.nan, beta_source: Any = None,
                    beta_measure: Any = "P") -> "Book":
        """Vectorized constructor: scalars broadcast to n = len(position_id).
        ``multiplier=None`` means 100 for option rows and 1 for equity rows; None ids in
        fund_id / structure_id become the sentinels."""
        pid = _str_column(position_id, "position_id", None)
        n = pid.shape[0]
        if n == 0:
            raise ValueError("an empty book is not allowed (Book needs n >= 1 positions)")
        kinds = _str_column(kind, "kind", n)
        if multiplier is None:
            mult: Any = np.where(kinds == "equity", 1.0, 100.0)
        else:
            mult = multiplier
        return cls(position_id=pid, instrument_id=instrument_id, underlying_id=underlying_id,
                   fund_id=fund_id, structure_id=structure_id, kind=kinds, right=right,
                   style=style, strike=strike, expiry=expiry, quantity=quantity,
                   multiplier=mult, beta_u=beta_u, expiry_at=expiry_at, as_of=as_of,
                   beta_source=beta_source, beta_measure=beta_measure)

    # ------------------------------------------------------------------ basic properties
    @property
    def n(self) -> int:
        """Number of positions."""
        return int(self.position_id.shape[0])

    def __len__(self) -> int:
        return self.n

    @property
    def units(self) -> np.ndarray:
        """N = quantity x multiplier (signed units of the underlying), shape (n,)."""
        return self.quantity * self.multiplier

    @property
    def is_option(self) -> np.ndarray:
        """Boolean mask (n,) of option rows."""
        return self.kind == "option"

    @property
    def is_equity(self) -> np.ndarray:
        """Boolean mask (n,) of equity rows."""
        return self.kind == "equity"

    def columns(self) -> dict[str, np.ndarray]:
        """The columns as a dict (read-only arrays; field order)."""
        return {name: getattr(self, name) for name in COLUMNS}

    # ------------------------------------------------------------------ derived books
    def select(self, idx_or_mask: Any) -> "Book":
        """Sub-book of the rows picked by a boolean mask (n,) or integer indices (no repeats);
        an empty selection raises."""
        n = self.n
        a = np.asarray(idx_or_mask)
        if a.dtype == bool:
            if a.shape != (n,):
                raise ValueError(f"select: a boolean mask must have shape ({n},), got {a.shape}")
            take = np.flatnonzero(a)
        elif a.dtype.kind in "iu":
            if a.ndim != 1:
                raise ValueError(f"select: indices must be 1-D, got shape {a.shape}")
            take = a.astype(np.int64)
            if take.size and (take.min() < -n or take.max() >= n):
                raise ValueError(f"select: index out of range for a book of n = {n}")
            take = np.where(take < 0, take + n, take)
            if np.unique(take).size != take.size:
                raise ValueError("select: duplicate indices would duplicate position_ids")
        else:
            raise ValueError(f"select takes a boolean mask or integer indices, got dtype "
                             f"{a.dtype}")
        if take.size == 0:
            raise ValueError("select would give an empty book (Book needs n >= 1 positions)")
        return Book._from_valid({name: getattr(self, name)[take] for name in COLUMNS})

    def with_quantity(self, q: Any) -> "Book":
        """The same rows with a new (n,) quantity (finite; 0 allowed), re-validated."""
        a = as_float_array(q, "quantity")
        if a.shape != (self.n,):
            raise ValueError(f"with_quantity needs shape ({self.n},), got shape {a.shape}")
        bad = ~np.isfinite(a)
        if bad.any():
            raise ValueError(f"quantity must be finite (0 is allowed); invalid at "
                             f"{_first(self.position_id, bad)}")
        cols = self.columns()
        cols["quantity"] = np.array(a, dtype=np.float64)
        new = Book._from_valid(cols)
        new._cache.update({k: v for k, v in self._cache.items() if k != "quantity"})
        return new

    # ------------------------------------------------------------------ time
    def tau_at(self, as_of: Any, *, tau_source: str = "auto") -> tuple[np.ndarray, np.ndarray]:
        """(tau (n,) years, source (n,) str) at the UTC instant ``as_of``.

        "auto": year_fraction(as_of, expiry_at) where expiry_at is set, else the stored expiry;
        "expiry_at": raises if an option row lacks expiry_at; "option.expiry": the stored year
        fraction (raises where it is NaN). tau may be negative (expired). Equity rows: NaN, "".
        """
        if tau_source not in TAU_SOURCES:
            raise ValueError(f"tau_source must be one of {TAU_SOURCES}, got {tau_source!r}")
        t = to_utc_instant(as_of, "as_of")
        opt = self.is_option
        has_at = ~np.isnat(self.expiry_at)
        if tau_source == "expiry_at":
            lacking = opt & ~has_at
            if lacking.any():
                raise ValueError("tau_source='expiry_at' needs expiry_at on every option row; "
                                 f"missing at {_first(self.position_id, lacking)}")
            use_at = opt
        elif tau_source == "option.expiry":
            lacking = opt & np.isnan(self.expiry)
            if lacking.any():
                raise ValueError("tau_source='option.expiry' needs a year-fraction expiry on "
                                 "every option row; NaN at "
                                 f"{_first(self.position_id, lacking)}")
            use_at = np.zeros(self.n, dtype=bool)
        else:
            use_at = opt & has_at
        use_exp = opt & ~use_at
        tau = np.full(self.n, np.nan)
        src = np.full(self.n, "", dtype="<U13")
        if use_at.any():
            tau[use_at] = year_fraction(np.full(int(use_at.sum()), t), self.expiry_at[use_at],
                                        allow_negative=True)
            src[use_at] = "expiry_at"
        if use_exp.any():
            tau[use_exp] = self.expiry[use_exp]
            src[use_exp] = "option.expiry"
        return tau, src

    # ------------------------------------------------------------------ grouping
    def _column_codes(self, name: str) -> tuple[np.ndarray, int, np.ndarray]:
        """(dense int64 codes (n,), cardinality, first-occurrence row of each code) of one
        column, codes in sorted order of the values (cached on the instance)."""
        hit = self._cache.get(name)
        if hit is not None:
            return hit
        col = getattr(self, name)
        if col.dtype == object:                      # beta_source: None -> "" (never a source)
            col = np.array(["" if v is None else v for v in col.tolist()], dtype=str)
        uniq, first, inv = np.unique(col, return_index=True, return_inverse=True)
        out = (np.asarray(inv, dtype=np.int64).ravel(), int(uniq.size),
               np.asarray(first, dtype=np.int64))
        self._cache[name] = out
        return out

    def group_codes(self, keys: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
        """(codes int64 (n,), labels object (g, len(keys))) of the groups of ``keys``.

        Groups are sorted lexicographically by the key values; ``keys=()`` gives one group. Any
        column may be a key (datetime and float keys group NaT / NaN together). Per-key codes
        are combined as code * card_k + c_k and re-densified (np.unique) whenever the next
        product could exceed 2**62, and once at the end, so no int64 overflow is possible.
        """
        if isinstance(keys, str):
            keys = (keys,)
        keys = tuple(keys)
        for k in keys:
            if not (isinstance(k, str) and k in COLUMNS):
                raise ValueError(f"unknown group key {k!r}; keys must be Book columns {COLUMNS}")
        n = self.n
        if not keys:
            return np.zeros(n, dtype=np.int64), np.empty((1, 0), dtype=object)
        if len(keys) == 1:
            code, _, first = self._column_codes(keys[0])
        else:
            code, bound = None, 1
            for k in keys:
                c, card, _ = self._column_codes(k)
                if code is None:
                    code, bound = c, card
                    continue
                if bound * card > (1 << 62):
                    code = np.asarray(np.unique(code, return_inverse=True)[1],
                                      dtype=np.int64).ravel()
                    bound = int(code.max()) + 1
                code = code * card + c
                bound *= card
            _, first, inv = np.unique(code, return_index=True, return_inverse=True)
            code = np.asarray(inv, dtype=np.int64).ravel()
        labels = np.empty((first.size, len(keys)), dtype=object)
        for j, k in enumerate(keys):
            col = getattr(self, k)[first]
            labels[:, j] = list(col) if col.dtype.kind == "M" else col.tolist()
        return code, labels

    # ------------------------------------------------------------------ dunder
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Book):
            return NotImplemented
        if self.n != other.n:
            return False
        for name in COLUMNS:
            a, b = getattr(self, name), getattr(other, name)
            if a.dtype.kind == "f":
                if not np.array_equal(a, b, equal_nan=True):
                    return False
            elif a.dtype.kind == "M":
                if not np.array_equal(a.view(np.int64), b.view(np.int64)):
                    return False
            elif a.tolist() != b.tolist():
                return False
        return True

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        n_opt = int(np.count_nonzero(self.is_option))
        return (f"Book(n={self.n}, options={n_opt}, equity={self.n - n_opt}, "
                f"underlyings={np.unique(self.underlying_id).size}, "
                f"funds={np.unique(self.fund_id).size})")

    def __reduce__(self):
        return (_rebuild, ({name: np.array(getattr(self, name)) for name in COLUMNS},))
