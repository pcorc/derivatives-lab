"""Ticket terms, set structures, instants, the clock, the cash sleeve and the result types.

Purpose
    The data layer of ``dlab.structures`` (SPEC §5.2 definitions.py; catalog DO.C01). It holds the
    two ticket shapes and everything that turns calendar inputs into consistent year fractions:
    * ``Leg``: one European FLEX leg (strike, right, side; optional role).
    * ``BufferCapTerms``: Ticket-A shape. Strike ratios off the strike-setting level L; the cap
      leg is solved (the plug, ``structures.roll``). Implements plan §2.4 ``StructureTerms``.
    * ``SetStructure``: Ticket-B shape. All four legs in dollars (or a solved roll,
      ``from_terms``), in role order (deep, buffer_start, buffer_end, cap).
    * ``structure_instant``: the ONE classifier of dates vs instants (contract S4).
    * ``Clock`` and ``SetStructure.resolve_clock``: the elapsed / remaining clock shared by mark
      and scenarios, checked against the pricer's T (S3).
    * ``sleeve_value`` / ``SetStructure.sleeve_at``: the accruing cash sleeve (owner decision D7).
    * ``LegRow``, ``RollResult``, ``MarkResult``: result types filled by ``structures.bridge``,
      ``structures.roll`` and ``structures.mark``.
    Infrastructure: no pricing model lives here.

Three levels (owner decision D6; contract S1)
    pricing spot      held by the pricer, never inferred from the terms
    reference  ref    the budget reference: budget = m ref (SPEC §7 open item 2 default)
    level      L      ``strike_setting_level`` (None -> ref): fixed strikes = ratio x L, the plug
                      bracket is bracket x L, and the cap is reported vs L (primary) and vs ref
Equations
    K_d = deep_ratio L, K_a = buffer_start L, K_b = buffer_end L, 0 < deep_ratio < buffer_end <
    buffer_start; bracket strikes (b0 L, b1 L) with buffer_start < b0 < b1 <= 10 (contract §6
    step 1; buffer_start may be 1.00 or below 1).
    cap_vs_level = K_c/L - 1 (primary), cap_vs_reference = K_c/ref - 1.
    T_term = term_years (clock "term_years") or year_fraction(trade_instant, expiry_instant)
    (clock "dates", ACT/365F: Ticket A 364/365, Ticket B 367/365).
    t = year_fraction(trade_instant, valuation) or an explicit t_elapsed;
    T_remaining = T_term - t; the pricer's T must equal it within CLOCK_ATOL = 1e-12 years.
    The clock ends at expiry_instant (clock "dates") or at trade_instant + T_term (clock
    "term_years"): one rule for a valuation, a t_elapsed and remaining_at; past it they raise
    ClockError "after_expiry". A ``Clock`` enforces T_remaining = max(T_term - t, 0) and
    t <= T_term within CLOCK_ATOL, and as_of = valuation when a valuation is given.
    as_of = the valuation instant, or trade_instant + round(t x 365 x 86 400e6) us for a
    t_elapsed-only clock (never the trade instant for a later t; year-fraction error 0 at whole
    days, at most 0.5 us = 1.6e-14 years otherwise).
    sleeve_t = (1 - m) ref exp((r_s - e) t) per reference share (D7, with D7's S0 read as ref;
    r_s = sleeve_rate, else the pricing rate of the call; e = expense_rate >= 0).
Instants (contract S4)
    Dates -- ``datetime.date`` (not datetime), "YYYY-MM-DD" and a day-unit datetime64 -- become
    that date at STRUCTURE_TIME_OF_DAY = 20:00 UTC (16:00 New York in EDT) via
    ``dlab.core.daycount.at_time``. Instants -- a ``datetime.datetime`` (aware -> UTC, naive =
    UTC, midnight included), an ISO string with a time of day, a sub-day datetime64 -- pass
    through ``to_utc_instant`` unchanged (at_time is never applied to them: it would move a
    midnight-UTC datetime to 20:00). Coarser datetime64 units (Y/M/W), NaT, numbers and anything
    else raise. Valuation and expiry dates share the time of day, so date-based tau is whole
    days / 365 regardless of DST.

Units
    Strikes, spots, prices and sleeve: currency per share (per unit of the structure = per
    reference share). Caps and returns: decimal. Rates: continuous decimals. T, t: ACT/365F
    years. USD amounts: N = side x contracts x CONTRACT_MULTIPLIER. Result ``units`` mappings
    hold a text per numeric field (raw Greeks per ``dlab.core.result.GREEK_UNITS``, naming the
    engine's vega_kind; dollar keys "dollar_greeks.<key>" per ``dlab.greeks.units``).

Measures
    Result types carry the pricer's label for model values (``LegRow.measure``,
    ``RollResult.measure``) or, when they mix labels, ``measures`` (``MarkResult``: NAV fields
    (pricer, "traded"), sleeve fields ("traded",), package / leg fields (pricer,)). Cash is
    "traded"; nothing here is P. ``Clock`` holds no value and has units only.

Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §2.1 (tickets), §3.1 (conventions), §3.3 (package, plug,
    sleeve), §5.2 (definitions.py), §5.4 (I/O schemas), §7 items 2, 4, 5; specs/COMPONENT_CATALOG.md
    DO.C01; IMPLEMENTATION_PLAN §2.4 (StructureTerms), owner decisions D6, D7; Phase 4 interface
    contract §0.1, §0.3 (S1-S4, S7, S16), §0.5, §2; ERRATA DO-11 (strike-setting level 739.17,
    T 367/365), DO-18 (sleeve accrual), DO-22 (no gamma_usd key), DO-24 (levels) and the DO reader
    flags (kw_only dataclasses; three levels; Literal side as a validated int; ACT/365 vs T = 1.0).

Limitations
    * The FLEX settlement instant (AM vs PM) is unstated (contract §15 #9): dates get 20:00 UTC.
      Pass an explicit instant for anything else.
    * ``term_years`` overrides the dated term without a consistency check (the shared mock uses
      T = 1.0 on Ticket A's 364-day dates; ERRATA reader flag). On that clock the dated expiry
      is informational: the clock ends at trade_instant + T_term on every path, so the mock
      accepts a valuation of 2027-07-17 (365 days, t = T_term, T_remaining 0) one day after its
      dated expiry, and a term_years shorter than the dated term ends before the dated expiry.
      The dated expiry still names the legs (``bridge`` instrument ids).
    * ``BufferCapTerms`` has no ``strike_convention`` field: ratio terms and dollar terms are two
      classes, and ``SetStructure.ratios()`` converts (contract S16; SPEC §5.2 deviation).
    * A role-less ``Leg`` in a ``SetStructure`` gets its role from (right, side), which is unique
      per role; the structure then requires exactly one leg per role and K_d < K_b < K_a < K_c.
    * The sleeve rate is one constant over [0, t] (no curve; contract §14).
    * Result types validate and freeze what they are given (mappings become read-only copies,
      scalars Python floats) and fill missing unit texts and MarkResult measure labels from the
      contract tables; they do not recompute any value.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import math
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from ..core.daycount import DAYS_PER_YEAR, at_time, parse_iso_utc, to_utc_instant, year_fraction
from ..core.instruments import check_id
from ..core.result import GREEK_FIELDS, GREEK_UNITS, VEGA_KINDS, GreekVector, validate_measure
from ..exposure.aggregation import SIGMA_FIELDS, Exposure
from ..exposure.pricing import vol_basis_text
from ..greeks.units import ConventionSet, display_units
from ._schema import (
    BRACKET_EXPANSION_CAP,
    CLOCK_ATOL,
    CLOCKS,
    DEFAULT_BRACKET,
    DOLLAR_KEYS,
    EMPTY,
    LEG_ROLES,
    PRICER_KINDS,
    ROLE_RIGHT,
    ROLE_SIDE,
    SLEEVE_RATE_SOURCES,
    STRUCTURE_TIME_OF_DAY,
    UNITS,
    VOL_MOVE,
    ClockError,
)

__all__ = [
    "Leg", "BufferCapTerms", "SetStructure", "Clock", "LegRow", "RollResult", "MarkResult",
    "sleeve_value", "structure_instant",
]

_RIGHTS = ("call", "put")
_ROLE_OF = MappingProxyType({(ROLE_RIGHT[r], ROLE_SIDE[r]): r for r in LEG_ROLES})
_US_PER_DAY = 86_400_000_000
_DATE_UNITS = ("D",)
_COARSE_UNITS = ("Y", "M", "W")
_NOTE_PER_SHARE = "per share (one share-equivalent of each leg; per reference share)"


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _unwrap(x: Any) -> Any:
    """A 0-d ndarray -> its scalar."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        return x[()]
    return x


def _real(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False,
          allow_none: bool = False) -> float | None:
    """A finite real number (Python float); bools, strings, arrays, NaN and +/-inf raise naming
    ``name`` (D-inf: structures terms and market inputs never take NaN)."""
    x = _unwrap(x)
    if x is None:
        if allow_none:
            return None
        raise ValueError(f"{name} is required (a finite real number), got None")
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are not valid inputs), got {v!r}")
    if lo is not None and (v <= lo if lo_open else v < lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _int(x: Any, name: str) -> int:
    """An integer > 0 (Python int); bools and floats (even 206.0) raise naming ``name``."""
    x = _unwrap(x)
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer > 0 (bools and floats are refused), got "
                         f"{_short(x)}")
    v = int(x)
    if v <= 0:
        raise ValueError(f"{name} must be an integer > 0, got {v}")
    return v


def _side(x: Any, name: str = "Leg.side") -> int:
    x = _unwrap(x)
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) \
            or int(x) not in (1, -1):
        raise ValueError(f"{name} must be the integer +1 (BYO, long) or -1 (SLO, short); bools, "
                         f"floats, 0 and +/-2 are refused, got {_short(x)}")
    return int(x)


def _label(x: Any, name: str) -> str:
    if not (isinstance(x, str) and x.strip() and x == x.strip()):
        raise ValueError(f"{name} must be a non-empty string without surrounding whitespace, got "
                         f"{_short(x)}")
    return str(x)


def _ro_map(x: Any, name: str) -> Mapping[str, Any]:
    if x is None:
        return EMPTY
    if not isinstance(x, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(x).__name__}")
    return MappingProxyType(dict(x))


def _float_map(x: Any, name: str) -> Mapping[str, float] | None:
    """Mapping of numbers -> read-only mapping of Python floats; None values become NaN
    (missing); None stays None."""
    if x is None:
        return None
    if not isinstance(x, Mapping):
        raise ValueError(f"{name} must be a mapping or None, got {type(x).__name__}")
    out: dict[str, float] = {}
    for k, v in x.items():
        if not isinstance(k, str):
            raise ValueError(f"{name} keys must be strings, got {_short(k)}")
        v = _unwrap(v)
        if v is None:
            out[k] = math.nan
            continue
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer,
                                                                 np.floating)):
            raise ValueError(f"{name}[{k!r}] must be a number, got {_short(v)}")
        out[k] = float(v)
    return MappingProxyType(out)


def _measure(x: Any, name: str) -> str:
    """A measure label of a structures value: validated, and never P (structures numbers are
    model values, contractual payoffs or traded cash; contract §0.5)."""
    try:
        label = validate_measure(x)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    if label.startswith("P"):
        raise ValueError(f"{name} must not be a P label (structures values are Q, Q-model-free or "
                         f"traded; contract §0.5), got {label!r}")
    return label


def _instant_or_none(x: Any, name: str) -> np.datetime64 | None:
    if x is None:
        return None
    return to_utc_instant(x, name)


# --------------------------------------------------------------------------------------------- #
# instants (S4)
# --------------------------------------------------------------------------------------------- #
def structure_instant(x: Any, name: str) -> np.datetime64:
    """One date or instant -> a UTC ``datetime64[us]`` instant (contract S4; module docstring).

    Dates (``datetime.date``, "YYYY-MM-DD", day-unit datetime64) get STRUCTURE_TIME_OF_DAY
    (20:00 UTC); instants (``datetime.datetime`` aware or naive, ISO strings with a time of day,
    sub-day datetime64) pass through ``to_utc_instant`` unchanged. Everything else raises
    ValueError naming ``name``.
    """
    if not isinstance(name, str):
        raise ValueError(f"name must be a string, got {_short(name)}")
    x = _unwrap(x)
    if isinstance(x, np.datetime64):
        if np.isnat(x):
            raise ValueError(f"{name} must not be NaT")
        unit = np.datetime_data(x.dtype)[0]
        if unit == "generic":
            raise ValueError(f"{name} must be a datetime64 with a unit, got {_short(x)}")
        if unit in _COARSE_UNITS:
            raise ValueError(f"{name} has datetime64 unit {unit!r}, coarser than a day; pass a "
                             "full date (YYYY-MM-DD) or a UTC instant")
        if unit in _DATE_UNITS:
            return np.datetime64(at_time(x.astype("datetime64[D]"), STRUCTURE_TIME_OF_DAY), "us")
        return to_utc_instant(x, name)
    if isinstance(x, str):
        value, date_only = parse_iso_utc(x, name)
        if date_only:
            return np.datetime64(at_time(value, STRUCTURE_TIME_OF_DAY), "us")
        return np.datetime64(value, "us")
    if isinstance(x, _dt.datetime):                   # before date: datetime subclasses date
        return to_utc_instant(x, name)
    if isinstance(x, _dt.date):
        return np.datetime64(at_time(np.datetime64(x, "D"), STRUCTURE_TIME_OF_DAY), "us")
    raise ValueError(f"{name} must be a date (datetime.date, 'YYYY-MM-DD', datetime64[D]) or a UTC "
                     f"instant (datetime.datetime, ISO string with a time of day, sub-day "
                     f"datetime64), got {_short(x)}")


def _keep_date_input(x: Any) -> Any:
    """Store the caller's date input (verbatim record), unwrapping a 0-d array so the terms stay
    hashable."""
    return _unwrap(x)


# --------------------------------------------------------------------------------------------- #
# Leg
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Leg:
    """One European FLEX leg: strike (currency per share, finite > 0), right ("call" | "put"),
    side (+1 BYO | -1 SLO, a Python int) and an optional role (one of LEG_ROLES; when given,
    right and side must be the role's ROLE_RIGHT / ROLE_SIDE)."""

    strike: float
    right: str
    side: int
    _: KW_ONLY
    role: str | None = None

    def __post_init__(self) -> None:
        strike = _real(self.strike, "Leg.strike", lo=0.0, lo_open=True)
        if not (isinstance(self.right, str) and self.right in _RIGHTS):
            raise ValueError(f"Leg.right must be 'call' or 'put', got {_short(self.right)}")
        side = _side(self.side)
        role = self.role
        if role is not None:
            if not (isinstance(role, str) and role in LEG_ROLES):
                raise ValueError(f"Leg.role must be one of {LEG_ROLES} or None, got "
                                 f"{_short(role)}")
            if self.right != ROLE_RIGHT[role]:
                raise ValueError(f"Leg.right {self.right!r} contradicts role {role!r}, which is "
                                 f"a {ROLE_RIGHT[role]!r}")
            if side != ROLE_SIDE[role]:
                raise ValueError(f"Leg.side {side:+d} contradicts role {role!r}, whose side is "
                                 f"{ROLE_SIDE[role]:+d}")
            role = str(role)
        object.__setattr__(self, "strike", strike)
        object.__setattr__(self, "right", str(self.right))
        object.__setattr__(self, "side", side)
        object.__setattr__(self, "role", role)


# --------------------------------------------------------------------------------------------- #
# shared scalar terms
# --------------------------------------------------------------------------------------------- #
def _validate_scalars(obj: Any, cls: str) -> None:
    """The scalar rules shared by BufferCapTerms and SetStructure (normalizes in place)."""
    put = object.__setattr__
    put(obj, "reference", _real(obj.reference, f"{cls}.reference", lo=0.0, lo_open=True))
    put(obj, "multiplier", _real(obj.multiplier, f"{cls}.multiplier", lo=0.0, lo_open=True))
    put(obj, "contracts", _int(obj.contracts, f"{cls}.contracts"))
    put(obj, "trade_date", _keep_date_input(obj.trade_date))
    put(obj, "expiry", _keep_date_input(obj.expiry))
    trade = structure_instant(obj.trade_date, f"{cls}.trade_date")
    expiry = structure_instant(obj.expiry, f"{cls}.expiry")
    if not expiry > trade:
        raise ValueError(f"{cls}.expiry ({expiry}) must be after trade_date ({trade}) (UTC "
                         f"instants; dates at {STRUCTURE_TIME_OF_DAY}Z)")
    put(obj, "_trade_instant", trade)
    put(obj, "_expiry_instant", expiry)
    put(obj, "strike_setting_level", _real(obj.strike_setting_level,
                                           f"{cls}.strike_setting_level", lo=0.0, lo_open=True,
                                           allow_none=True))
    put(obj, "term_years", _real(obj.term_years, f"{cls}.term_years", lo=0.0, lo_open=True,
                                 allow_none=True))
    put(obj, "sleeve_rate", _real(obj.sleeve_rate, f"{cls}.sleeve_rate", allow_none=True))
    put(obj, "expense_rate", _real(obj.expense_rate, f"{cls}.expense_rate", lo=0.0))
    put(obj, "underlying_id", check_id(obj.underlying_id, f"{cls}.underlying_id", required=True))
    put(obj, "fund_id", check_id(obj.fund_id, f"{cls}.fund_id"))
    put(obj, "structure_id", check_id(obj.structure_id, f"{cls}.structure_id"))


class _Dated:
    """Shared read-only properties of the two term shapes."""

    reference: float
    multiplier: float
    strike_setting_level: float | None
    term_years: float | None

    @property
    def level(self) -> float:
        """The strike-setting level L (``strike_setting_level``, else ``reference``; D6)."""
        return self.reference if self.strike_setting_level is None else self.strike_setting_level

    @property
    def budget(self) -> float:
        """The budget m x ref per share (contract S1)."""
        return self.multiplier * self.reference

    @property
    def trade_instant(self) -> np.datetime64:
        """The trade date as a UTC instant (S4)."""
        return self._trade_instant                         # type: ignore[attr-defined]

    @property
    def expiry_instant(self) -> np.datetime64:
        """The expiry as a UTC instant (S4)."""
        return self._expiry_instant                        # type: ignore[attr-defined]

    def term(self) -> tuple[float, str]:
        """(T_term in ACT/365F years, clock): ``term_years`` with clock "term_years", else
        year_fraction(trade_instant, expiry_instant) with clock "dates" (S3)."""
        if self.term_years is not None:
            return float(self.term_years), "term_years"
        return float(year_fraction(self.trade_instant, self.expiry_instant)), "dates"


# --------------------------------------------------------------------------------------------- #
# BufferCapTerms (Ticket A shape)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class BufferCapTerms(_Dated):
    """Ratio terms of a buffer / cap roll (plan §2.4 ``StructureTerms``; Ticket-A shape): the cap
    leg is solved by ``structures.roll.solve_plug``. See the module docstring for the levels, the
    clock and the sleeve fields."""

    reference: float
    multiplier: float
    contracts: int
    trade_date: Any
    expiry: Any
    strike_setting_level: float | None = None
    term_years: float | None = None
    deep_ratio: float = 0.01
    buffer_start: float = 1.00
    buffer_end: float = 0.90
    sleeve_rate: float | None = None
    expense_rate: float = 0.0
    underlying_id: str = "SPY"
    fund_id: str | None = None
    structure_id: str | None = None

    def __post_init__(self) -> None:
        _validate_scalars(self, "BufferCapTerms")
        put = object.__setattr__
        d = _real(self.deep_ratio, "BufferCapTerms.deep_ratio", lo=0.0, lo_open=True)
        a = _real(self.buffer_start, "BufferCapTerms.buffer_start", lo=0.0, lo_open=True)
        b = _real(self.buffer_end, "BufferCapTerms.buffer_end", lo=0.0, lo_open=True)
        if not d < b:
            raise ValueError(f"BufferCapTerms.deep_ratio ({d!r}) must be below buffer_end "
                             f"({b!r}): require 0 < deep_ratio < buffer_end < buffer_start")
        if not b < a:
            raise ValueError(f"BufferCapTerms.buffer_end ({b!r}) must be below buffer_start "
                             f"({a!r}): require 0 < deep_ratio < buffer_end < buffer_start")
        put(self, "deep_ratio", d)
        put(self, "buffer_start", a)
        put(self, "buffer_end", b)

    def fixed_legs(self) -> tuple[Leg, Leg, Leg]:
        """(deep +1 call at deep_ratio L, buffer_start +1 put at buffer_start L, buffer_end -1 put
        at buffer_end L), roles set, strikes in currency per share."""
        L = self.level
        return (Leg(self.deep_ratio * L, "call", +1, role="deep"),
                Leg(self.buffer_start * L, "put", +1, role="buffer_start"),
                Leg(self.buffer_end * L, "put", -1, role="buffer_end"))

    def bracket_strikes(self, bracket: Sequence[float] = DEFAULT_BRACKET) -> tuple[float, float]:
        """(bracket[0] L, bracket[1] L): the plug bracket off the strike-setting level (S1).

        Requires buffer_start < bracket[0] < bracket[1] <= BRACKET_EXPANSION_CAP (contract §6
        step 1; any buffer_start, including the default 1.00 and values below 1)."""
        if isinstance(bracket, (str, bytes)) or not isinstance(bracket, Sequence) \
                or len(bracket) != 2:
            raise ValueError(f"bracket must be a pair (lower, upper) of ratios of L, got "
                             f"{_short(bracket)}")
        b0 = _real(bracket[0], "bracket[0]")
        b1 = _real(bracket[1], "bracket[1]")
        if not b0 > self.buffer_start:
            raise ValueError(f"bracket[0] ({b0!r}) must exceed buffer_start "
                             f"({self.buffer_start!r}): the cap strike lies above the buffer "
                             "start")
        if not b1 > b0:
            raise ValueError(f"bracket[1] ({b1!r}) must exceed bracket[0] ({b0!r})")
        if not b1 <= BRACKET_EXPANSION_CAP:
            raise ValueError(f"bracket[1] ({b1!r}) must be <= BRACKET_EXPANSION_CAP "
                             f"({BRACKET_EXPANSION_CAP:g}) x L")
        L = self.level
        return float(b0 * L), float(b1 * L)


# --------------------------------------------------------------------------------------------- #
# Clock
# --------------------------------------------------------------------------------------------- #
_CLOCK_UNITS = MappingProxyType({
    "t_elapsed": UNITS["t_elapsed"],
    "T_remaining": "years to expiry at as_of (ACT/365F): T_term - t_elapsed",
    "T_term": "years from trade to expiry (ACT/365F, or the term_years override)",
    "as_of": "UTC instant (datetime64[us]): the valuation, or trade_instant + t_elapsed",
    "valuation": "UTC instant (datetime64[us]) of the valuation input, or None",
    "clock": "source of T_term: 'dates' or 'term_years'",
})


@dataclass(frozen=True, kw_only=True)
class Clock:
    """The resolved clock of one mark or scenario (S3; ``SetStructure.resolve_clock``): elapsed
    and remaining years, the term, the point-in-time ``as_of`` instant, the valuation instant
    (None on a t_elapsed-only clock) and the term clock. Holds no value, hence no measure.
    Construction enforces the relations between the fields (ValueError naming them):
    T_remaining = max(T_term - t_elapsed, 0) and t_elapsed <= T_term, both within CLOCK_ATOL,
    and valuation == as_of when a valuation is given."""

    t_elapsed: float
    T_remaining: float
    T_term: float
    as_of: Any
    valuation: Any = None
    clock: str
    units: Mapping[str, str] = field(default_factory=lambda: _CLOCK_UNITS, compare=False)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "t_elapsed", _real(self.t_elapsed, "Clock.t_elapsed", lo=0.0))
        put(self, "T_remaining", _real(self.T_remaining, "Clock.T_remaining", lo=0.0))
        put(self, "T_term", _real(self.T_term, "Clock.T_term", lo=0.0, lo_open=True))
        put(self, "as_of", to_utc_instant(self.as_of, "Clock.as_of"))
        put(self, "valuation", _instant_or_none(self.valuation, "Clock.valuation"))
        if self.clock not in CLOCKS:
            raise ValueError(f"Clock.clock must be one of {CLOCKS}, got {_short(self.clock)}")
        # relations between the fields (their unit texts; contract §2.3): a Clock never carries
        # an inconsistent clock into a result
        t, T_rem, T_term = self.t_elapsed, self.T_remaining, self.T_term
        if not t <= T_term + CLOCK_ATOL:
            raise ValueError(f"Clock.t_elapsed ({t!r}) must not exceed T_term ({T_term!r}) + "
                             f"CLOCK_ATOL ({CLOCK_ATOL:g} years): the clock ends at expiry")
        want = max(T_term - t, 0.0)
        if not abs(T_rem - want) <= CLOCK_ATOL:
            raise ValueError(f"Clock.T_remaining ({T_rem!r}) must equal max(T_term - t_elapsed, "
                             f"0) = {want!r} within CLOCK_ATOL ({CLOCK_ATOL:g} years)")
        if self.valuation is not None and self.valuation != self.as_of:
            raise ValueError(f"Clock.valuation ({self.valuation}) must equal as_of ({self.as_of}) "
                             "when given: a valuation clock is stamped at the valuation instant")
        units = dict(_CLOCK_UNITS)
        units.update(_ro_map(self.units, "Clock.units"))
        put(self, "units", MappingProxyType(units))


# --------------------------------------------------------------------------------------------- #
# SetStructure (Ticket B shape)
# --------------------------------------------------------------------------------------------- #
def _role_ordered(legs: Any) -> tuple[Leg, ...]:
    if isinstance(legs, (str, bytes)) or not isinstance(legs, (Sequence, np.ndarray)):
        raise ValueError(f"SetStructure.legs must be a sequence of four Leg objects, got "
                         f"{_short(legs)}")
    legs = list(legs)
    if len(legs) != 4:
        raise ValueError(f"SetStructure.legs must hold exactly four legs (one per role "
                         f"{LEG_ROLES}), got {len(legs)}")
    by_role: dict[str, Leg] = {}
    for i, leg in enumerate(legs):
        if not isinstance(leg, Leg):
            raise ValueError(f"SetStructure.legs[{i}] must be a Leg, got {type(leg).__name__}")
        role = leg.role if leg.role is not None else _ROLE_OF[(leg.right, leg.side)]
        if role in by_role:
            raise ValueError(f"SetStructure.legs must hold exactly one leg per role: legs[{i}] "
                             f"({leg.side:+d} {leg.right} at {leg.strike!r}) is a second "
                             f"{role!r} leg (deep +1 call, buffer_start +1 put, buffer_end -1 "
                             "put, cap -1 call)")
        by_role[role] = leg if leg.role is not None else dataclasses.replace(leg, role=role)
    ordered = tuple(by_role[r] for r in LEG_ROLES)
    K = [leg.strike for leg in ordered]
    if not (K[0] < K[2] < K[1] < K[3]):
        raise ValueError(f"SetStructure leg strikes must be ordered K_d < K_b < K_a < K_c "
                         f"(deep < buffer_end < buffer_start < cap), got deep {K[0]!r}, "
                         f"buffer_end {K[2]!r}, buffer_start {K[1]!r}, cap {K[3]!r}")
    return ordered


def _read_only(a: np.ndarray) -> np.ndarray:
    a.flags.writeable = False
    return a


@dataclass(frozen=True, kw_only=True)
class SetStructure(_Dated):
    """A four-leg structure with dollar strikes (Ticket-B shape, or a solved roll via
    ``from_terms``). ``legs`` may be given in any order; they are stored in LEG_ROLES order with
    roles set. See the module docstring for the levels, the clock and the sleeve."""

    legs: tuple[Leg, Leg, Leg, Leg]
    reference: float
    multiplier: float
    contracts: int
    trade_date: Any
    expiry: Any
    strike_setting_level: float | None = None
    term_years: float | None = None
    sleeve_rate: float | None = None
    expense_rate: float = 0.0
    underlying_id: str = "SPY"
    fund_id: str | None = None
    structure_id: str | None = None

    def __post_init__(self) -> None:
        legs = _role_ordered(self.legs)
        object.__setattr__(self, "legs", legs)
        _validate_scalars(self, "SetStructure")
        put = object.__setattr__
        put(self, "_strikes", _read_only(np.array([leg.strike for leg in legs], dtype=float)))
        put(self, "_rights", _read_only(np.array([leg.right for leg in legs], dtype=str)))
        put(self, "_sides", _read_only(np.array([leg.side for leg in legs], dtype=np.int64)))
        put(self, "_roles", _read_only(np.array(LEG_ROLES, dtype=str)))

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_terms(cls, terms: BufferCapTerms, plug_strike: float) -> SetStructure:
        """The structure of a solved roll: the terms' fixed legs plus the short cap call at
        ``plug_strike``; every other field is copied from the terms."""
        if not isinstance(terms, BufferCapTerms):
            raise ValueError(f"terms must be a BufferCapTerms, got {type(terms).__name__}")
        cap = Leg(_real(plug_strike, "plug_strike", lo=0.0, lo_open=True), "call", -1, role="cap")
        return cls(legs=(*terms.fixed_legs(), cap), reference=terms.reference,
                   multiplier=terms.multiplier, contracts=terms.contracts,
                   trade_date=terms.trade_date, expiry=terms.expiry,
                   strike_setting_level=terms.strike_setting_level, term_years=terms.term_years,
                   sleeve_rate=terms.sleeve_rate, expense_rate=terms.expense_rate,
                   underlying_id=terms.underlying_id, fund_id=terms.fund_id,
                   structure_id=terms.structure_id)

    @classmethod
    def from_dollar_strikes(cls, *, deep: float, buffer_start: float, buffer_end: float,
                            cap: float, **fields: Any) -> SetStructure:
        """Build from the four dollar strikes (rights and sides from the roles); ``fields`` are
        the other SetStructure fields."""
        strikes = {"deep": deep, "buffer_start": buffer_start, "buffer_end": buffer_end,
                   "cap": cap}
        legs = tuple(Leg(strikes[r], ROLE_RIGHT[r], ROLE_SIDE[r], role=r) for r in LEG_ROLES)
        return cls(legs=legs, **fields)

    # ------------------------------------------------------------------ per-leg views
    @property
    def strikes(self) -> np.ndarray:
        """(4,) strikes in role order (read-only), currency per share."""
        return self._strikes                               # type: ignore[attr-defined]

    @property
    def rights(self) -> np.ndarray:
        """(4,) rights in role order (read-only)."""
        return self._rights                                # type: ignore[attr-defined]

    @property
    def sides(self) -> np.ndarray:
        """(4,) sides (+1 / -1, int64) in role order (read-only)."""
        return self._sides                                 # type: ignore[attr-defined]

    @property
    def roles(self) -> np.ndarray:
        """(4,) roles: LEG_ROLES (read-only)."""
        return self._roles                                 # type: ignore[attr-defined]

    def leg(self, role: str) -> Leg:
        """The leg of ``role`` (one of LEG_ROLES)."""
        if not (isinstance(role, str) and role in LEG_ROLES):
            raise ValueError(f"role must be one of {LEG_ROLES}, got {_short(role)}")
        return self.legs[LEG_ROLES.index(role)]

    def ratios(self) -> Mapping[str, np.ndarray]:
        """{"vs_level": K / L, "vs_reference": K / ref}, each a read-only (4,) array in role
        order (dimensionless; DO-11: Ticket B is 0.01 / 1.00 / 0.90 of L = 739.17)."""
        K = self.strikes
        return MappingProxyType({"vs_level": _read_only(K / self.level),
                                 "vs_reference": _read_only(K / self.reference)})

    @property
    def cap_vs_level(self) -> float:
        """K_c / L - 1 (decimal; primary basis, D6)."""
        return float(self.legs[3].strike / self.level - 1.0)

    @property
    def cap_vs_reference(self) -> float:
        """K_c / ref - 1 (decimal; D6)."""
        return float(self.legs[3].strike / self.reference - 1.0)

    # ------------------------------------------------------------------ clock (S3)
    def _valuation_instant(self, valuation: Any) -> np.datetime64:
        v = structure_instant(valuation, "valuation")
        if v < self.trade_instant:
            raise ClockError(kind="before_trade", clock=self.term()[1],
                             values={"valuation": v, "trade_instant": self.trade_instant})
        return v

    def elapsed(self, valuation: Any) -> float:
        """year_fraction(trade_instant, structure_instant(valuation)) in ACT/365F years; a
        valuation before the trade instant raises ClockError (kind "before_trade") naming
        both."""
        v = self._valuation_instant(valuation)
        return float(year_fraction(self.trade_instant, v))

    def _after_end(self, v: np.datetime64, t: float, T_term: float, clock: str) -> bool:
        """True when the valuation instant ``v`` (t years after the trade) is past the end of the
        clock: the dated expiry instant on the dates clock (where it is T_term after the trade),
        elapsed > T_term + CLOCK_ATOL on the term_years clock. One rule for the valuation,
        t_elapsed and remaining_at paths (a term_years override ends the clock at trade_instant
        + T_term, whatever the dated expiry says)."""
        if clock == "dates":
            return bool(v > self.expiry_instant) or t > T_term + CLOCK_ATOL
        return t > T_term + CLOCK_ATOL

    def remaining_at(self, valuation: Any) -> float:
        """T_term - elapsed(valuation), a float (not ``Book.tau_at``'s tuple). A valuation past
        the end of the clock raises ClockError ("after_expiry"): after the expiry instant on the
        dates clock, elapsed > T_term + CLOCK_ATOL on the term_years clock (contract §2.3)."""
        v = self._valuation_instant(valuation)
        T_term, clock = self.term()
        t = float(year_fraction(self.trade_instant, v))
        if self._after_end(v, t, T_term, clock):
            raise ClockError(kind="after_expiry", clock=clock,
                             values={"valuation": v, "expiry_instant": self.expiry_instant,
                                     "elapsed": t, "T_term": T_term})
        return max(T_term - t, 0.0)

    def resolve_clock(self, pricer_T: float, *, valuation: Any = None,
                      t_elapsed: Any = None) -> Clock:
        """The clock of a mark or scenario at ``valuation`` and/or ``t_elapsed``, checked against
        the pricer's remaining T (S3; contract §2.3). Every failure raises ClockError:

        * t = t_elapsed if given, else elapsed(valuation); neither -> "missing"; both must agree
          within CLOCK_ATOL -> else "conflict";
        * t_elapsed must be a finite real ("invalid"), >= 0 ("before_trade") and <= T_term +
          CLOCK_ATOL ("after_expiry", naming T_term and the expiry instant); a valuation before
          trade_instant or past the end of the clock raises the same kinds, naming the
          instants. The end of the clock is the expiry instant on the dates clock and
          trade_instant + T_term on the term_years clock (the same rule as t_elapsed and
          ``remaining_at``, whatever the dated expiry says);
        * |pricer_T - (T_term - t)| <= CLOCK_ATOL, else "mismatch" naming both and the clock.
        ``as_of`` is the valuation instant, else trade_instant + t (us-rounded)."""
        T_term, clock = self.term()
        pT = _unwrap(pricer_T)
        if isinstance(pT, (bool, np.bool_)) or not isinstance(pT, (int, float, np.integer,
                                                                   np.floating)) \
                or not math.isfinite(float(pT)) or float(pT) < 0.0:
            raise ClockError(kind="invalid", clock=clock, values={"pricer_T": pT})
        pT = float(pT)
        v = None
        t_val = None
        if valuation is not None:
            v = structure_instant(valuation, "valuation")
            if v < self.trade_instant:
                raise ClockError(kind="before_trade", clock=clock,
                                 values={"valuation": v, "trade_instant": self.trade_instant})
            t_val = float(year_fraction(self.trade_instant, v))
            if self._after_end(v, t_val, T_term, clock):
                raise ClockError(kind="after_expiry", clock=clock,
                                 values={"valuation": v, "expiry_instant": self.expiry_instant,
                                         "trade_instant": self.trade_instant,
                                         "t_elapsed": t_val, "T_term": T_term})
        if t_elapsed is not None:
            te = _unwrap(t_elapsed)
            if isinstance(te, (bool, np.bool_)) or not isinstance(te, (int, float, np.integer,
                                                                       np.floating)) \
                    or not math.isfinite(float(te)):
                raise ClockError(kind="invalid", clock=clock, values={"t_elapsed": te})
            t = float(te)
            if t < 0.0:
                raise ClockError(kind="before_trade", clock=clock,
                                 values={"t_elapsed": t, "trade_instant": self.trade_instant})
            if t_val is not None and not abs(t - t_val) <= CLOCK_ATOL:
                raise ClockError(kind="conflict", clock=clock,
                                 values={"t_elapsed": t, "t_from_valuation": t_val,
                                         "valuation": v})
        elif t_val is not None:
            t = t_val
        else:
            raise ClockError(kind="missing", clock=clock)
        if t > T_term + CLOCK_ATOL:
            raise ClockError(kind="after_expiry", clock=clock,
                             values={"t_elapsed": t, "T_term": T_term,
                                     "expiry_instant": self.expiry_instant})
        if not abs(pT - (T_term - t)) <= CLOCK_ATOL:
            raise ClockError(kind="mismatch", clock=clock,
                             values={"pricer_T": pT, "T_remaining": T_term - t, "T_term": T_term,
                                     "t_elapsed": t})
        if v is not None:
            as_of = v
        else:
            as_of = self.trade_instant + np.timedelta64(round(t * DAYS_PER_YEAR * _US_PER_DAY),
                                                        "us")
        return Clock(t_elapsed=t, T_remaining=max(T_term - t, 0.0), T_term=T_term, as_of=as_of,
                     valuation=v, clock=clock)

    # ------------------------------------------------------------------ sleeve (D7)
    def sleeve_at(self, t: Any, *, pricing_rate: float | None = None
                  ) -> tuple[Any, float, str]:
        """(sleeve per reference share at t, r_s used, source): r_s = ``sleeve_rate`` ("terms"),
        else ``pricing_rate`` ("pricing_rate"); both None raises. The value follows R1 over t
        (``sleeve_value``). ``pricing_rate`` is validated even when the terms' rate wins (an
        invalid input raises, used or not)."""
        rate = _real(pricing_rate, "pricing_rate", allow_none=True)
        if self.sleeve_rate is not None:
            r_s, source = float(self.sleeve_rate), "terms"
        elif rate is None:
            raise ValueError("sleeve_at needs pricing_rate when the structure has no "
                             "sleeve_rate (D7: r_s defaults to the pricing rate of the call)")
        else:
            r_s, source = rate, "pricing_rate"
        value = sleeve_value(reference=self.reference, multiplier=self.multiplier, t=t, rate=r_s,
                             expense_rate=self.expense_rate)
        return value, r_s, source


# --------------------------------------------------------------------------------------------- #
# sleeve_value (D7)
# --------------------------------------------------------------------------------------------- #
def _holds_bool(x: Any) -> bool:
    """True when ``x`` is a bool or holds one anywhere: in a bool array, or as an element of a
    (nested) list, tuple or object array, where numpy would silently read it as 1.0 / 0.0."""
    if isinstance(x, (bool, np.bool_)):
        return True
    if isinstance(x, np.ndarray):
        return x.dtype.kind == "b" or (x.dtype.kind == "O"
                                       and any(_holds_bool(e) for e in x.ravel().tolist()))
    if isinstance(x, (list, tuple)):
        return any(_holds_bool(e) for e in x)
    return False


def sleeve_value(*, reference: float, multiplier: float, t: Any, rate: float,
                 expense_rate: float = 0.0) -> Any:
    """Cash sleeve per reference share: (1 - m) ref exp((rate - expense_rate) t) (owner decision
    D7, with S0 read as the budget reference; contract S2). t >= 0 in ACT/365F years (R1 over t:
    a Python float for 0-d input, else an array of t's shape); rate is the continuous sleeve rate,
    expense_rate a continuous drag >= 0. Invalid inputs (t < 0, NaN, +/-inf, bools) raise naming
    the argument. Label: "traded" (cash)."""
    ref = _real(reference, "reference", lo=0.0, lo_open=True)
    m = _real(multiplier, "multiplier", lo=0.0, lo_open=True)
    r_s = _real(rate, "rate")
    e = _real(expense_rate, "expense_rate", lo=0.0)
    if _holds_bool(t):
        raise ValueError(f"t must be real years >= 0, got a boolean {_short(t)}")
    scalar = all_scalar(t)
    ta = as_float_array(t, "t")
    if not np.all(np.isfinite(ta)):
        raise ValueError("t must be finite years >= 0 (NaN and +/-inf are not valid clock inputs)")
    if np.any(ta < 0.0):
        raise ValueError(f"t must be >= 0 (years since the trade instant), got min {ta.min()!r}")
    out = (1.0 - m) * ref * np.exp((r_s - e) * ta)
    return to_output(out, scalar)


# --------------------------------------------------------------------------------------------- #
# result types (§2.5)
# --------------------------------------------------------------------------------------------- #
def _greek_units(vega_kind: str, vol_basis: str,
                 conventions: ConventionSet | None = None) -> dict[str, str]:
    """Unit texts of raw package Greeks (keys = GREEK_FIELDS and "rho_b", per share; the
    sigma-derivatives name the vega_kind and the vol basis) and of the dollar keys
    ("dollar_greeks.<key>", ``dlab.greeks.units.display_units``); never hand-typed numbers."""
    tag = f" [vega_kind {vega_kind!r}; vol_basis {vol_basis!r}: {vol_basis_text(vol_basis)}]"
    u: dict[str, str] = {}
    for f in GREEK_FIELDS:
        text = f"{GREEK_UNITS[f]}; {_NOTE_PER_SHARE}: sum of side x leg Greek"
        u[f] = text + tag if f in SIGMA_FIELDS else text
    u["rho_b"] = (f"dV/dr with b = r - q fixed: price units per 1.00 of r (ERRATA GV-02); "
                  f"{_NOTE_PER_SHARE}: sum of side x leg Greek")
    disp = display_units(conventions if conventions is not None else ConventionSet(), vega_kind)
    for k in DOLLAR_KEYS:
        if k in disp:
            u[f"dollar_greeks.{k}"] = (f"{disp[k]} (structure group display_net of "
                                       "dlab.exposure.aggregate; N = side x contracts x "
                                       "CONTRACT_MULTIPLIER)")
    u["greeks"] = "raw package Greeks per share (GreekVector; see the per-field entries)"
    u["dollar_greeks"] = ("display Greeks of the structure group (see the 'dollar_greeks.<key>' "
                          "entries; a missing Greek is NaN)")
    return u


def _check_blotter(rows: Any, name: str) -> tuple[LegRow, ...]:
    if isinstance(rows, (str, bytes)) or not isinstance(rows, (Sequence, np.ndarray)):
        raise ValueError(f"{name} must be a sequence of four LegRow, got {_short(rows)}")
    rows = tuple(rows)
    if len(rows) != 4 or not all(isinstance(r, LegRow) for r in rows):
        raise ValueError(f"{name} must hold four LegRow objects in role order {LEG_ROLES}")
    if tuple(r.role for r in rows) != LEG_ROLES:
        raise ValueError(f"{name} rows must be in role order {LEG_ROLES}, got "
                         f"{tuple(r.role for r in rows)}")
    return rows


def _check_kinds(obj: Any, cls: str) -> None:
    put = object.__setattr__
    put(obj, "pricer_name", _label(obj.pricer_name, f"{cls}.pricer_name"))
    if obj.pricer_kind not in PRICER_KINDS:
        raise ValueError(f"{cls}.pricer_kind must be one of {PRICER_KINDS}, got "
                         f"{_short(obj.pricer_kind)}")
    put(obj, "model_id", _label(obj.model_id, f"{cls}.model_id"))
    if not (isinstance(obj.vega_kind, str) and obj.vega_kind in VEGA_KINDS):
        raise ValueError(f"{cls}.vega_kind must be one of {VEGA_KINDS}, got "
                         f"{_short(obj.vega_kind)}")
    put(obj, "vol_basis", _label(obj.vol_basis, f"{cls}.vol_basis"))


def _check_greeks(obj: Any, cls: str) -> None:
    if obj.greeks is not None and not isinstance(obj.greeks, GreekVector):
        raise ValueError(f"{cls}.greeks must be a GreekVector or None, got "
                         f"{type(obj.greeks).__name__}")
    if obj.exposure is not None and not isinstance(obj.exposure, Exposure):
        raise ValueError(f"{cls}.exposure must be a dlab.exposure Exposure or None, got "
                         f"{type(obj.exposure).__name__}")
    object.__setattr__(obj, "dollar_greeks", _float_map(obj.dollar_greeks,
                                                        f"{cls}.dollar_greeks"))


def _floats(obj: Any, cls: str, names: Sequence[str]) -> None:
    for n in names:
        object.__setattr__(obj, n, _real(getattr(obj, n), f"{cls}.{n}"))


def _values(obj: Any, cls: str, names: Sequence[str]) -> None:
    """Pricer-dependent value fields: Python floats; NaN marks a missing value (L10)."""
    for n in names:
        v = _unwrap(getattr(obj, n))
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer,
                                                                 np.floating)):
            raise ValueError(f"{cls}.{n} must be a number (NaN marks a missing value), got "
                             f"{_short(v)}")
        object.__setattr__(obj, n, float(v))


def _bool(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


_LEG_ROW_UNITS = MappingProxyType({
    "strike": UNITS["strike"],
    "side": "+1 long (BYO), -1 short (SLO)",
    "ratio_vs_level": "strike / L, the strike-setting level (dimensionless; D6)",
    "ratio_vs_reference": "strike / ref, the budget reference (dimensionless; D6)",
    "price": f"{UNITS['price']}: the engine value of one long share-equivalent (unsigned)",
    "vol_input": ("sigma handed to a bs_iv engine at this strike (annualized decimal); NaN for "
                  "model-parameter pricers"),
    "iv": (f"{UNITS['iv']}, inverted from price; inherits the pricer's measure (GP-27); None for "
           "the deep leg and for codes low_vega / at_lower_bound or a NaN value (S7)"),
    "iv_code": "dlab.vol.implied code, 'deep_leg_suppressed' for the deep leg (S7)",
    "iv_engine_code": "raw dlab.vol.implied code of the engine price (S7)",
    "value_usd": UNITS["value_usd"],
})


@dataclass(frozen=True, kw_only=True, eq=False)
class LegRow:
    """One blotter row (per share unless stated; S7 for the IV fields). ``measure`` is the
    pricer's label (an IV inverted from a model price inherits it; GP-27)."""

    role: str
    strike: float
    right: str
    side: int
    ratio_vs_level: float
    ratio_vs_reference: float
    price: float
    vol_input: float
    iv: float | None
    iv_code: str
    iv_engine_code: str
    value_usd: float
    measure: str
    model_id: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if self.role not in LEG_ROLES:
            raise ValueError(f"LegRow.role must be one of {LEG_ROLES}, got {_short(self.role)}")
        put(self, "strike", _real(self.strike, "LegRow.strike", lo=0.0, lo_open=True))
        if self.right not in _RIGHTS:
            raise ValueError(f"LegRow.right must be 'call' or 'put', got {_short(self.right)}")
        put(self, "side", _side(self.side, "LegRow.side"))
        for n in ("ratio_vs_level", "ratio_vs_reference", "price", "vol_input", "value_usd"):
            v = _unwrap(getattr(self, n))
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer,
                                                                     np.floating)):
                raise ValueError(f"LegRow.{n} must be a number (NaN marks a missing value), got "
                                 f"{_short(v)}")
            put(self, n, float(v))                     # NaN propagates (engine failure)
        iv = _unwrap(self.iv)
        if iv is not None:
            if isinstance(iv, (bool, np.bool_)) or not isinstance(iv, (int, float, np.integer,
                                                                       np.floating)):
                raise ValueError(f"LegRow.iv must be a number or None, got {_short(iv)}")
            iv = float(iv)
        put(self, "iv", iv)
        put(self, "iv_code", _label(self.iv_code, "LegRow.iv_code"))
        put(self, "iv_engine_code", _label(self.iv_engine_code, "LegRow.iv_engine_code"))
        put(self, "measure", _measure(self.measure, "LegRow.measure"))
        put(self, "model_id", _label(self.model_id, "LegRow.model_id"))
        units = dict(_LEG_ROW_UNITS)
        units.update(_ro_map(self.units, "LegRow.units"))
        put(self, "units", MappingProxyType(units))


_ROLL_FLOATS = ("plug_strike", "cap_vs_level", "cap_vs_reference", "required_credit",
                "fixed_cost", "budget", "package_value", "spot", "r", "q", "T")
_ROLL_UNITS = MappingProxyType({
    "plug_strike": UNITS["strike"],
    "cap_vs_level": f"{UNITS['cap']}: K_plug / L - 1 (primary basis, D6)",
    "cap_vs_reference": f"{UNITS['cap']}: K_plug / ref - 1 (D6)",
    "required_credit": f"{UNITS['price']}: c* = fixed - budget",
    "fixed_cost": f"{UNITS['price']}: C(K_d) + P(K_a) - P(K_b)",
    "budget": f"{UNITS['price']}: m x ref",
    "package_value": f"{UNITS['price']}: sum of side x leg value at the plug (Book path)",
    "spot": UNITS["spot"], "r": UNITS["rate"], "q": UNITS["rate"], "T": UNITS["T"],
    "blotter": "per-leg LegRow (units on each row)",
    "deep_leg_ok": "bool: the S5 deep-leg check passed (False only under on_deep_leg='flag')",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RollResult:
    """Result of ``structures.roll.solve_plug`` (contract §2.5, §6): the plug, both cap bases
    (level primary, D6), the credit decomposition, the Book-path package value, the blotter,
    opt-in Greeks, the deep-leg flag (S5) and the pricer labels. Single ``measure``: the
    pricer's."""

    terms: BufferCapTerms
    structure: SetStructure
    pricer: Any
    plug_strike: float
    cap_vs_level: float
    cap_vs_reference: float
    required_credit: float
    fixed_cost: float
    budget: float
    package_value: float
    blotter: tuple[LegRow, ...]
    greeks: GreekVector | None = None
    dollar_greeks: Mapping[str, float] | None = None
    exposure: Exposure | None = None
    spot: float
    r: float
    q: float
    T: float
    deep_leg_ok: bool
    pricer_name: str
    pricer_kind: str
    measure: str
    model_id: str
    vega_kind: str
    vol_basis: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if not isinstance(self.terms, BufferCapTerms):
            raise ValueError(f"RollResult.terms must be a BufferCapTerms, got "
                             f"{type(self.terms).__name__}")
        if not isinstance(self.structure, SetStructure):
            raise ValueError(f"RollResult.structure must be a SetStructure, got "
                             f"{type(self.structure).__name__}")
        _floats(self, "RollResult", _ROLL_FLOATS)
        put(self, "blotter", _check_blotter(self.blotter, "RollResult.blotter"))
        _check_greeks(self, "RollResult")
        put(self, "deep_leg_ok", _bool(self.deep_leg_ok, "RollResult.deep_leg_ok"))
        _check_kinds(self, "RollResult")
        put(self, "measure", _measure(self.measure, "RollResult.measure"))
        conv = self.exposure.conventions if self.exposure is not None else None
        units = {**_ROLL_UNITS, **_greek_units(self.vega_kind, self.vol_basis, conv)}
        units.update(_ro_map(self.units, "RollResult.units"))
        put(self, "units", MappingProxyType(units))
        put(self, "diagnostics", _ro_map(self.diagnostics, "RollResult.diagnostics"))


_MARK_FLOATS = ("T_years", "t_elapsed", "sleeve_per_share", "cash_sleeve_usd", "sleeve_rate",
                "expense_rate", "spot", "r", "q")
#: pricer-dependent values: NaN allowed (an engine failure propagates as missing, L10)
_MARK_VALUES = ("package_value_share", "options_nav_usd", "fund_nav_per_ref_share",
                "fund_nav_usd")
_MARK_UNITS = MappingProxyType({
    "T_years": f"{UNITS['T']}: remaining term at the valuation",
    "t_elapsed": UNITS["t_elapsed"],
    "package_value_share": f"{UNITS['price']}: sum of side x leg value",
    "options_nav_usd": "USD: package value x contracts x CONTRACT_MULTIPLIER",
    "sleeve_per_share": UNITS["sleeve"],
    "cash_sleeve_usd": "USD: sleeve x contracts x CONTRACT_MULTIPLIER",
    "fund_nav_per_ref_share": f"{UNITS['nav']}: package + sleeve",
    "fund_nav_usd": "USD: options NAV + cash sleeve",
    "sleeve_rate": f"{UNITS['rate']}: r_s used for the sleeve (D7)",
    "expense_rate": f"{UNITS['rate']}: continuous drag on the sleeve (D7)",
    "spot": UNITS["spot"], "r": UNITS["rate"], "q": UNITS["rate"],
    "outcome": "decimal returns (cap and distance ratios); T_remaining in years",
    "blotter": "per-leg LegRow (units on each row)",
    "valuation": "UTC instant (datetime64[us]) or None", "as_of": "UTC instant (datetime64[us])",
    "deep_leg_ok": "bool: the S5 deep-leg check passed (False only under on_deep_leg='flag')",
})
_YEAR_OUTCOMES = ("T_remaining",)


@dataclass(frozen=True, kw_only=True, eq=False)
class MarkResult:
    """Result of ``structures.mark.mark_structure`` (contract §2.5, §7): blotter, package value,
    options NAV, the D7 sleeve, fund NAV, outcome statistics (D6 level primary), opt-in Greeks
    and the deep-leg flag (S5). Mixed labels: ``measures`` (§0.5), no ``measure``; missing
    entries are filled from the contract table (NAV (pricer, "traded"), sleeve ("traded",),
    package / leg (pricer,))."""

    structure: SetStructure
    valuation: Any
    as_of: Any
    T_years: float
    t_elapsed: float
    clock: str
    deep_leg_ok: bool
    blotter: tuple[LegRow, ...]
    package_value_share: float
    options_nav_usd: float
    sleeve_per_share: float
    cash_sleeve_usd: float
    fund_nav_per_ref_share: float
    fund_nav_usd: float
    sleeve_rate: float
    sleeve_rate_source: str
    expense_rate: float
    greeks: GreekVector | None = None
    dollar_greeks: Mapping[str, float] | None = None
    exposure: Exposure | None = None
    outcome: Mapping[str, float] = field(default_factory=lambda: EMPTY)
    spot: float
    r: float
    q: float
    pricer_name: str
    pricer_kind: str
    model_id: str
    vega_kind: str
    vol_basis: str
    measures: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: EMPTY)
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)
    vol_move: str = VOL_MOVE

    def __post_init__(self) -> None:
        put = object.__setattr__
        if not isinstance(self.structure, SetStructure):
            raise ValueError(f"MarkResult.structure must be a SetStructure, got "
                             f"{type(self.structure).__name__}")
        put(self, "valuation", None if self.valuation is None
            else structure_instant(self.valuation, "MarkResult.valuation"))
        put(self, "as_of", to_utc_instant(self.as_of, "MarkResult.as_of"))
        _floats(self, "MarkResult", _MARK_FLOATS)
        _values(self, "MarkResult", _MARK_VALUES)
        if self.clock not in CLOCKS:
            raise ValueError(f"MarkResult.clock must be one of {CLOCKS}, got "
                             f"{_short(self.clock)}")
        if self.sleeve_rate_source not in SLEEVE_RATE_SOURCES:
            raise ValueError(f"MarkResult.sleeve_rate_source must be one of "
                             f"{SLEEVE_RATE_SOURCES}, got {_short(self.sleeve_rate_source)}")
        put(self, "deep_leg_ok", _bool(self.deep_leg_ok, "MarkResult.deep_leg_ok"))
        put(self, "blotter", _check_blotter(self.blotter, "MarkResult.blotter"))
        _check_greeks(self, "MarkResult")
        outcome = _float_map(self.outcome, "MarkResult.outcome")
        put(self, "outcome", outcome if outcome is not None else EMPTY)
        _check_kinds(self, "MarkResult")
        if self.vol_move != VOL_MOVE:
            raise ValueError(f"MarkResult.vol_move must be {VOL_MOVE!r} (S9), got "
                             f"{_short(self.vol_move)}")
        put(self, "measures", self._measures())
        conv = self.exposure.conventions if self.exposure is not None else None
        units = {**_MARK_UNITS, **_greek_units(self.vega_kind, self.vol_basis, conv)}
        for k in self.outcome:
            units[f"outcome.{k}"] = UNITS["T"] if k in _YEAR_OUTCOMES else UNITS["return"]
        units.update(_ro_map(self.units, "MarkResult.units"))
        put(self, "units", MappingProxyType(units))
        put(self, "diagnostics", _ro_map(self.diagnostics, "MarkResult.diagnostics"))

    def _measures(self) -> Mapping[str, tuple[str, ...]]:
        pm = self.blotter[0].measure
        out: dict[str, tuple[str, ...]] = {
            "package_value_share": (pm,), "options_nav_usd": (pm,), "blotter": (pm,),
            "sleeve_per_share": ("traded",), "cash_sleeve_usd": ("traded",),
            "fund_nav_per_ref_share": (pm, "traded"), "fund_nav_usd": (pm, "traded"),
        }
        if self.greeks is not None:
            out["greeks"] = (pm,)
        if self.dollar_greeks is not None:
            out["dollar_greeks"] = (pm,)
        given = _ro_map(self.measures, "MarkResult.measures")
        names = {f.name for f in dataclasses.fields(self)}
        for k, labels in given.items():
            if not (isinstance(k, str) and k.split(".", 1)[0] in names):
                raise ValueError(f"MarkResult.measures key {k!r} does not name a field")
            if not (isinstance(labels, tuple) and labels):
                raise ValueError(f"MarkResult.measures[{k!r}] must be a non-empty tuple of "
                                 f"measure labels, got {_short(labels)}")
            out[k] = tuple(_measure(x, f"MarkResult.measures[{k!r}]") for x in labels)
        return MappingProxyType(out)
