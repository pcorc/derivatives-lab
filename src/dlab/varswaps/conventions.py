"""Variance-swap conventions: unit factors, unit helpers, expected observations, contract terms [M].

Purpose
    The single home of the variance-swap unit factors (decision V8): every x1e4 (decimal variance
    -> variance points) and x100 (decimal vol -> vol points) conversion in ``dlab.varswaps`` goes
    through the constants and helpers below, and a tokenize hygiene scan
    (``tests/varswaps/test_varswaps_hygiene.py``) forbids those literals in every other varswaps
    source. ``VarSwapTerms`` is the typed contract (strike in vol pts, one notional, annualization,
    expected observations, cap); ``expected_observations`` counts the close-to-close returns of a
    contract period from an explicit holiday list.

Equations and units
    var pts  = 1e4 x decimal annualized variance (0.04 -> 400 var pts)
    vol pts  = 100 x decimal annualized vol      (0.20 -> 20 vol pts); var pts = (vol pts)^2
    N_vega   = 2 K N_var  (currency per vol pt; spec §3.2, verified claim VS1)
    N_var    = N_vega / (2 K)  (currency per var pt); the sign of the notional is the side
               (+ = receive realized variance, the long)
    K^2      = strike in var pts; cap level (c K)^2 var pts with c = ``cap_multiple`` (default
               2.5, verified claim VS14) when ``capped``
    N_exp    = busdays_between(start, end, holidays, inclusive="end"): the sessions whose close
               falls in (start, end], i.e. the number of close-to-close returns of the period
               (weekends by ``weekmask``, holidays from the caller's list; no built-in calendar)
    A        = annualization in sessions per year (default 252, the
               ``core.daycount.SESSIONS_PER_YEAR`` value)

Input policy
    ``VarSwapTerms``: strike finite > 0; a strike below 1 vol pt raises unless
    ``allow_small_strike=True`` (transposed-units guard: 0.2 is a decimal vol passed by mistake);
    exactly one of ``notional_vega`` / ``notional_variance``, finite and non-zero; ``A`` an integer
    >= 1; ``N_exp`` an integer >= 1 or derived from ``start`` / ``end`` (both needed; when
    ``N_exp`` and the dates are both given they must agree); ``holidays`` only with dates;
    ``cap_multiple`` finite >= 1 (a cap at or below the strike makes the long a sure loser, almost
    certainly an input error); booleans are real ``bool``. Every refusal is a ValueError naming the
    argument. Dates follow ``dlab.core.daycount`` (ISO strings, ``date`` / ``datetime``,
    ``datetime64``; caller-supplied UTC, contract L1) and are stored normalized: ``start`` / ``end``
    as ``numpy.datetime64[us]``, ``holidays`` as a tuple of ``numpy.datetime64[D]``.
    Unit helpers: numeric input (R1 shapes); +-inf raises naming the argument; NaN propagates
    (L10); signed values are allowed (differences, biases).

Sources: SPEC_variance_swaps §3.0, §3.2, §3.8, §5, §7; specs/COMPONENT_CATALOG.md VS.C01, VS.C13;
    ERRATA VS-12 (session basis vs calendar basis), VS-13 (one x1e4 adapter), verified claims VS1
    (N_vega = 2 K N_var), VS14 (cap (2.5 K)^2); Phase 5 interface contract §0.2 (D-inf, L1, L10),
    §0.3 V8, V10, V13, §0.5, §4.1; IMPLEMENTATION_PLAN.md §4 Phase 5 bullet 3. Tag [M].

Limitations
    ``VarSwapTerms`` derives N_exp with the Mon-Fri weekmask only (pass ``N_exp`` directly for
    other session calendars, or use ``expected_observations(weekmask=...)``). Half-day sessions
    count as full sessions. The weekend / holiday variance is assumed carried by the next
    close-to-close return (contract V10). No day count other than ACT/365F exists in dlab.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from ..core.daycount import busdays_between, to_datetime64

__all__ = [
    "VAR_POINTS_PER_UNIT", "VOL_POINTS_PER_UNIT", "DEFAULT_ANNUALIZATION", "CAP_MULTIPLE", "UNITS",
    "to_var_points", "from_var_points", "to_vol_points", "from_vol_points",
    "expected_observations", "VarSwapTerms",
]

#: variance points per 1.00 of decimal annualized variance (0.04 -> 400 var pts)
VAR_POINTS_PER_UNIT = 1e4
#: vol points per 1.00 of decimal annualized vol (0.20 -> 20 vol pts)
VOL_POINTS_PER_UNIT = 100.0
#: default annualization A (sessions per year; equals dlab.core.daycount.SESSIONS_PER_YEAR)
DEFAULT_ANNUALIZATION = 252
#: default cap multiple: cap level (2.5 K)^2 var pts (verified claim VS14)
CAP_MULTIPLE = 2.5

_CUR = "currency units of the notional (e.g. USD)"
#: unit texts of the variance-swap contract quantities (read-only)
UNITS: Mapping[str, str] = MappingProxyType({
    "var_pts": "var pts (variance points): 1e4 x decimal annualized variance (= vol pts squared)",
    "vol_pts": "vol pts (vol points): 100 x decimal annualized volatility",
    "usd": _CUR,
    "notional_vega": f"{_CUR} per vol pt (N_vega = 2 K N_var)",
    "notional_variance": f"{_CUR} per var pt (N_var = N_vega / (2 K))",
    "var_vega": f"{_CUR} per var pt of the remaining fair variance K^2_tT (dV/dK^2_tT)",
    "vol_vega_raw": (f"{_CUR} per 1.00 of decimal model-free fair vol (raw dV/dsigma_fair = 100 x "
                     "the per-vol-pt value; display per vol pt only through dlab.greeks.units)"),
    "variance_decimal": "decimal annualized variance (per year of the stated basis)",
    "vol_decimal": "decimal annualized volatility",
    "annualization": "sessions per year (A)",
    "observations": "count of close-to-close returns (sessions)",
    "weight": "dimensionless fraction of the expected observations",
    "discount_factor": "dimensionless discount factor for the remaining period",
    "tau_cal": "calendar years (ACT/365F)",
    "log_return": "decimal log return ln(S_i / S_{i-1})",
})


# --------------------------------------------------------------------------------------------- #
# shared private validators (used by notional, realized, mtm)
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _int_param(x: Any, name: str, *, lo: int = 1) -> int:
    """An integer >= ``lo`` (Python or numpy integer; bool, float and None refused)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Integral):
        raise ValueError(f"{name} must be an integer >= {lo}, got {_short(x)}")
    v = int(x)
    if v < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {v}")
    return v


def _real_scalar(x: Any, name: str, *, allow_nan: bool = False) -> float:
    """One real number (Python / numpy scalar; bool, None, strings, arrays refused); +-inf
    refused; NaN refused unless ``allow_nan``."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if math.isinf(v) or (math.isnan(v) and not allow_nan):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _bool_param(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _freeze(obj: Any) -> Any:
    """Read-only deep copy of a diagnostics tree (contract §0.5: read-only mapping and array
    fields, at every level): mappings -> MappingProxyType, lists / tuples -> tuples, sets ->
    frozensets, ndarrays -> read-only copies; everything else as is. Shared by fair_strike,
    hedging_sim and jumps (review finding R2-VS-06)."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in obj.items()})
    if isinstance(obj, (list, tuple)):
        return tuple(_freeze(v) for v in obj)
    if isinstance(obj, (set, frozenset)):
        return frozenset(_freeze(v) for v in obj)
    if isinstance(obj, np.ndarray):
        a = obj.copy()
        a.setflags(write=False)
        return a
    return obj


def _numeric(x: Any, name: str, *, allow_nan: bool) -> np.ndarray:
    """Float array of ``x`` (any shape); +-inf refused; NaN refused unless ``allow_nan``."""
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must not contain +-inf, got {_short(x)}")
    if not allow_nan and np.isnan(a).any():
        raise ValueError(f"{name} must not contain NaN (no silent drop), got {_short(x)}")
    return a


def _strike_array(K: Any, *, allow_small_strike: bool, name: str = "strike_vol_pts") -> np.ndarray:
    """Strike(s) in vol pts: finite > 0, and >= 1 unless ``allow_small_strike`` (V8 guard)."""
    k = _numeric(K, name, allow_nan=False)
    if not (k > 0.0).all():
        raise ValueError(f"{name} must be > 0 (vol points), got {_short(K)}")
    if not allow_small_strike and not (k >= 1.0).all():
        raise ValueError(
            f"{name} = {_short(K)} is below 1 vol pt: strikes are quoted in vol points (20 = 20% "
            "vol), so this looks like a decimal vol passed by mistake; pass "
            "allow_small_strike=True if it is intended (contract V8)")
    return k


# --------------------------------------------------------------------------------------------- #
# unit helpers (R1)
# --------------------------------------------------------------------------------------------- #
def _scaled(x: Any, name: str, factor: float, divide: bool) -> Any:
    a = _numeric(x, name, allow_nan=True)
    out = a / factor if divide else a * factor
    return to_output(out, all_scalar(x))


def to_var_points(var_decimal: Any) -> Any:
    """Decimal annualized variance -> variance points (x 1e4). R1 shapes; NaN propagates."""
    return _scaled(var_decimal, "var_decimal", VAR_POINTS_PER_UNIT, divide=False)


def from_var_points(var_pts: Any) -> Any:
    """Variance points -> decimal annualized variance (/ 1e4). R1 shapes; NaN propagates."""
    return _scaled(var_pts, "var_pts", VAR_POINTS_PER_UNIT, divide=True)


def to_vol_points(vol_decimal: Any) -> Any:
    """Decimal annualized vol -> vol points (x 100). R1 shapes; NaN propagates."""
    return _scaled(vol_decimal, "vol_decimal", VOL_POINTS_PER_UNIT, divide=False)


def from_vol_points(vol_pts: Any) -> Any:
    """Vol points -> decimal annualized vol (/ 100). R1 shapes; NaN propagates."""
    return _scaled(vol_pts, "vol_pts", VOL_POINTS_PER_UNIT, divide=True)


# --------------------------------------------------------------------------------------------- #
# expected observations
# --------------------------------------------------------------------------------------------- #
def expected_observations(start: Any, end: Any, holidays: Any = (), *,
                          weekmask: str = "1111100") -> int:
    """Number of close-to-close returns in (start, end]: ``busdays_between(start, end, holidays,
    weekmask=weekmask, inclusive="end")`` as an ``int``.

    ``start`` / ``end`` are single dates (``dlab.core.daycount`` input policy; only the calendar
    date counts); ``holidays`` is the caller's explicit closure list (no built-in calendar).
    end < start, NaT and array inputs raise ValueError.
    """
    for x, nm in ((start, "start"), (end, "end")):
        if np.ndim(x) != 0:
            raise ValueError(f"{nm} must be a single date, got {_short(x)}")
    n = busdays_between(start, end, holidays, weekmask=weekmask, inclusive="end")
    if not math.isfinite(n):
        raise ValueError(f"expected_observations needs actual dates (start={_short(start)}, "
                         f"end={_short(end)}); NaT is not allowed")
    return int(n)


def _single_date(x: Any, name: str) -> np.datetime64:
    if np.ndim(x) != 0:
        raise ValueError(f"{name} must be a single date, got {_short(x)}")
    v = to_datetime64(x, name)
    if np.isnat(v):
        raise ValueError(f"{name} must not be NaT")
    return v


def _holiday_tuple(h: Any) -> tuple[np.datetime64, ...]:
    if h is None:
        raise ValueError("holidays must be a sequence of dates (use () for none), got None")
    items = [h] if np.ndim(h) == 0 else list(np.asarray(h, dtype=object).ravel())
    out = []
    for i, x in enumerate(items):
        v = to_datetime64(x, f"holidays[{i}]")
        if np.isnat(v):
            raise ValueError(f"holidays[{i}] must not be NaT (list actual closure dates)")
        out.append(v.astype("datetime64[D]"))
    return tuple(out)


# --------------------------------------------------------------------------------------------- #
# VarSwapTerms
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class VarSwapTerms:
    """Variance-swap contract terms (frozen value type; ``eq=True``, hashable).

    Fields: ``strike_vol_pts`` K (vol pts, finite > 0; < 1 raises unless ``allow_small_strike``);
    exactly one of ``notional_vega`` (currency per vol pt) and ``notional_variance`` (currency per
    var pt), finite and non-zero, its sign the side (+ = long realized variance); ``A`` sessions per
    year (int >= 1, default 252); ``N_exp`` expected returns (int >= 1) or derived from ``start`` /
    ``end`` / ``holidays`` via ``expected_observations`` (both routes given must agree);
    ``capped`` with ``cap_multiple`` c (finite >= 1, default 2.5): cap level (c K)^2 var pts.

    Properties: ``N_var`` = N_vega / (2 K); ``N_vega`` = 2 K N_var; ``strike_var_pts`` = K^2;
    ``cap_level_var_pts`` = (c K)^2 or None when not capped; ``n_expected`` = N_exp (None if
    neither N_exp nor dates were given: payoff kernels do not need it, ``mark_variance_swap``
    does). See the module docstring for the input policy.
    """

    strike_vol_pts: float
    notional_vega: float | None = None
    notional_variance: float | None = None
    A: int = DEFAULT_ANNUALIZATION
    N_exp: int | None = None
    start: Any = None
    end: Any = None
    holidays: tuple = ()
    capped: bool = False
    cap_multiple: float = CAP_MULTIPLE
    allow_small_strike: bool = False

    def __post_init__(self) -> None:
        put = object.__setattr__
        small = _bool_param(self.allow_small_strike, "allow_small_strike")
        put(self, "allow_small_strike", small)
        if isinstance(self.strike_vol_pts, (bool, np.bool_)) or \
                not isinstance(self.strike_vol_pts, numbers.Real):
            raise ValueError("strike_vol_pts must be a real number (vol points), got "
                             f"{_short(self.strike_vol_pts)}")
        K = float(_strike_array(float(self.strike_vol_pts), allow_small_strike=small))
        put(self, "strike_vol_pts", K)
        given = [n for n in ("notional_vega", "notional_variance") if getattr(self, n) is not None]
        if len(given) != 1:
            raise ValueError("exactly one of notional_vega / notional_variance must be given, got "
                             f"{'both' if given else 'neither'}")
        name = given[0]
        v = _real_scalar(getattr(self, name), name)
        if v == 0.0:
            raise ValueError(f"{name} must be non-zero (its sign is the side), got 0")
        put(self, name, v)
        put(self, "A", _int_param(self.A, "A"))
        n_exp = None if self.N_exp is None else _int_param(self.N_exp, "N_exp")
        have_s, have_e = self.start is not None, self.end is not None
        if have_s != have_e:
            missing = "end" if have_s else "start"
            raise ValueError(f"{missing} is required when {'start' if have_s else 'end'} is given "
                             "(N_exp is derived from both dates)")
        hol = _holiday_tuple(self.holidays)
        if have_s:
            s = _single_date(self.start, "start")
            e = _single_date(self.end, "end")
            derived = expected_observations(s, e, hol)
            if derived < 1:
                raise ValueError(f"N_exp derived from start={s} / end={e} is {derived}: the period "
                                 "holds no session close (N_exp must be >= 1)")
            if n_exp is not None and n_exp != derived:
                raise ValueError(f"N_exp={n_exp} disagrees with the {derived} close-to-close "
                                 f"returns in (start, end] = ({s}, {e}] with {len(hol)} holiday(s)")
            n_exp = derived
            put(self, "start", s)
            put(self, "end", e)
        elif hol:
            raise ValueError("holidays only apply with start and end dates (N_exp is derived from "
                             "them); pass N_exp directly or give the dates")
        put(self, "holidays", hol)
        put(self, "N_exp", n_exp)
        put(self, "capped", _bool_param(self.capped, "capped"))
        cm = _real_scalar(self.cap_multiple, "cap_multiple")
        if cm < 1.0:
            raise ValueError("cap_multiple must be >= 1 (a cap at or below the strike), got "
                             f"{cm!r}")
        put(self, "cap_multiple", cm)

    @property
    def N_var(self) -> float:
        """Variance notional (currency per var pt): N_vega / (2 K) if a vega notional was given."""
        if self.notional_variance is not None:
            return self.notional_variance
        return self.notional_vega / (2.0 * self.strike_vol_pts)

    @property
    def N_vega(self) -> float:
        """Vega notional (currency per vol pt): 2 K N_var if a variance notional was given."""
        if self.notional_vega is not None:
            return self.notional_vega
        return 2.0 * self.strike_vol_pts * self.notional_variance

    @property
    def strike_var_pts(self) -> float:
        """K^2 in var pts."""
        return self.strike_vol_pts * self.strike_vol_pts

    @property
    def cap_level_var_pts(self) -> float | None:
        """(cap_multiple K)^2 var pts when capped, else None."""
        if not self.capped:
            return None
        c = self.cap_multiple * self.strike_vol_pts
        return c * c

    @property
    def n_expected(self) -> int | None:
        """N_exp: the expected number of close-to-close returns (None if not specified)."""
        return self.N_exp
