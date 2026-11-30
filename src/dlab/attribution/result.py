"""Attribution result schema: AttributionConfig, AttributionResult (long format) and Pivot.

Purpose
    The one result type of the attribution engine (``dlab.attribution.report.attribute``) and its
    configuration. A result is a long ("tidy") table: one row per position x method x component,
    so new components, methods and buckets never change the schema (SPEC_GREEK_PNL_ATTRIBUTION
    §5.2, §7.2 #7). Wide views and roll-ups (position -> underlying -> structure -> fund) are
    derived from the rows by ``pivot`` and ``totals``, so a total is always the sum of its rows.

AttributionConfig (resolved in ``__post_init__``; the resolved values are what is stored)
    method        "taylor" | "stepwise" | "shapley" | "full" (the primary method).
    level         Taylor level A | B | B+ ("B+" = GV.C07 extension [X]); "auto" -> "B" for taylor
                  with t0 Greeks; None for avg mode and for every non-taylor method.
    greek_eval    "t0" | "avg"; "auto" -> "t0" for taylor ("avg" when level=None); None for
                  non-taylor methods. "avg" is exclusive with every level (ERRATA GP-04, GP-13).
    vol_move      "sticky_strike" only (lead default L4; sticky-delta / surface-consistent: P7).
    actual_source "model" (full revaluation, default L15) | "marks" (N(mark1 - mark0)).
    step_order, factors
                  unique names from FACTORS = (t, S, sigma, r, q): the step-wise order and the
                  Shapley factor set. Unlisted moving factors go to the "other" component
                  (ERRATA GP-11).
    split_spot    step-wise only: spot = spot_delta + spot_gamma_higher; needs a step-wise block
                  (primary or cross-check) and "S" in step_order.
    iv            "snapshot" | "self_consistent" (IVs backed out of the marks, SPEC §7.2 #5).
    tau_source    "expiry_at" (default L7) | "roll" (tau1 = tau0 - Δt); never mixed.
    cross_check   extra methods for held positions (plan §7): "auto" -> ("shapley",) for taylor
                  (SPEC §7.2 #3) and () otherwise; else a tuple from (stepwise, shapley, full)
                  that excludes ``method``.
    gamma_theta   add the gamma_theta_net and carry info rows (§8; ERRATA GP-03).
    short_dated_tau
                  None -> max(1 hour, 2Δt) in years (lead default; owner question §14 #1), or an
                  explicit threshold >= 0 (0 disables the short_dated flag).
    ``methods`` = (method,) + cross_check, in that order. Changing ``method`` on a resolved config
    with ``dataclasses.replace`` re-validates the resolved level / cross_check; build a new
    ``AttributionConfig(...)`` instead.

AttributionResult rows (every row array has shape (R,), read-only)
    ids           position_id, instrument_id, underlying_id, fund_id, structure_id (non-empty str;
                  sentinels "<cash>", "<unstructured>", "<no fund>").
    method        the method block the row belongs to. Cross-check blocks repeat explain +
                  residual + actual for held positions only; info, event and cash rows carry
                  ``config.method``.
    role, component
                  from ROLES / COMPONENTS (``dlab.attribution._schema``). Taylor rows explain with
                  Taylor terms (delta ... theta_tt), revaluation rows with factor components
                  (time, spot, vol, rate, div, other; spot_delta / spot_gamma_higher only for a
                  split_spot step-wise block).
    measure       validated label (docs/conventions.md §4). Explain and residual rows carry the
                  position's pricing measure ("traded" for equity); actual and event rows are
                  "traded" under ``actual_source="marks"``; cash rows are always "traded"; a P
                  label never appears (contract §0.4, §9.1; ERRATA GP-27).
    model_id      non-empty str (the engine id; "equity" for equity rows).
    link_id       "" except on event rows (a roll's closed_trade and new_trade share one id).
    value         float64 currency for the whole position (N = n·M applied). NaN = missing
                  (never filled, L10); ±inf raises.
    flags         uint32 bitmask over FLAGS.
    Identities the rows carry (asserted by the producers and by the tests):
      residual = actual - Σ explain           per position and method block (never forced to 0)
      ΔNAV = Σ actual(held) + Σ event + Σ cash  (contract §9.4)

    Metadata: period_start < period_end (UTC instants, datetime64[us]); dt = year_fraction(
    period_start, period_end) under ACT/365F (L1; checked to 1e-12 relative); day_count =
    "ACT/365F"; tau_source = config.tau_source; point_in_time = (config.greek_eval != "avg")
    (avg mode uses t1 Greeks, conventions §7); truncation = the Taylor truncation label for a
    taylor primary (dlab.attribution.taylor.TRUNCATION) and None otherwise; units (must state
    "value" and "dt"; ``RESULT_UNITS`` is the standard set); diagnostics (dict).

Views
    select(**eq_filters)    rows whose string fields equal a value (or lie in a tuple / list / set
                            of values); role, component and method values are checked against
                            their vocabularies, so a typo raises instead of returning nothing.
    pivot(index, method, roles) and totals(by, method, roles)
        value[g, c] = Σ_{rows in group g with component c} value_row
    over the rows of ONE method (default ``config.method``; totals never mix methods) and the
    given roles. Columns are the components present, in ROLES x COMPONENTS order; groups are the
    distinct index labels, sorted lexicographically. ``n_rows[g, c]`` counts the summed rows:
    a cell with no row is NaN with n_rows 0 ("absent"), a NaN row makes its cell NaN with
    n_rows >= 1 ("missing"; no nansum, L10). Sums are sorted-segment ``np.add.reduceat`` (pairwise
    summation): within 1e-12·Σ|rows| of math.fsum even on adversarial cells where a sequential
    (bincount) sum is not.
    columns()   every row field plus per-row expansions of period_start, period_end, level,
                greek_eval (the Taylor settings on taylor-method rows, "" elsewhere), vol_move,
                actual_source, day_count and tau_source: the input of
                ``dlab.data.io.attribution_to_frame`` (pandas) and of a SQL long table.

Units
    value, Pivot.values: currency for the whole position (N = n·M applied); dt: years (ACT/365F
    calendar); flags: uint32 bitmask; period_*: UTC instants (datetime64[us]).

Sources: Phase 3 interface contract §0.2 (L1, L3, L9, L10, L15), §0.4, §9.1, §9.2, §9.4 (cash
    ids), §9.7; IMPLEMENTATION_PLAN.md §7; SPEC_GREEK_PNL_ATTRIBUTION §1.3, §5.2 (AttributionInput /
    AttributionResult long format; "carry" moved to an info row), §7.2 #3, #7, §8 Phase 3 ("fund-level
    totals equal sum of position rows for every component"); specs/COMPONENT_CATALOG.md GP.C07,
    GP.C14, GP.C17, GP.C20 (events part), GV.C07; ERRATA GP-03, GP-04, GP-11, GP-13, GP-19, GP-27.

Limitations
    * The result checks every per-row invariant above, but not row uniqueness: two rows with the
      same (position, method, component) are summed by ``pivot`` (n_rows shows 2). The producer
      (``attribute``) guarantees one row per cell.
    * Rules that need the book or the policy are checked by ``attribute``, not here: "B+" needs a
      Black-Scholes European spec for every option row; model-labelled actual / event rows under
      ``actual_source="model"`` carry the pricing measure of their position.
    * Groups are sorted lexicographically by label, not in book order.
    * Construction validates with vectorized passes (fixed-vocabulary columns via
      ``np.searchsorted``); ``pivot`` / ``totals`` factorize keys with at most 8 distinct values by
      equality masks and others with ``np.unique`` (a string sort). Measured on 1.8e6 rows (1e5
      positions, Taylor B + Shapley blocks), numpy 1.26 and 2.x, under load: construction 1.0-1.6 s,
      totals by fund 0.36-0.53 s, pivot by position 0.35-0.61 s, select 0.12-0.24 s, columns()
      0.27-0.40 s; about 10x less at 1.8e5 rows. ``select`` reuses the validated codes and does not
      re-validate.
    * ``units`` is a read-only MappingProxyType; pickling / deepcopy are supported explicitly.
"""
from __future__ import annotations

import math
import operator
from collections.abc import Mapping
from dataclasses import KW_ONLY, dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from dlab._util.arrays import as_float_array
from dlab.attribution._schema import (
    COMPONENT_ROLE, COMPONENTS, FACTOR_COMPONENT, FACTORS, FLAG_DTYPE, FLAGS, GREEK_EVAL, ROLES,
    TAYLOR_LEVELS, flag_bit, flag_names, flags_of, has_flag,
)
from dlab.core.daycount import DAYS_PER_YEAR, to_datetime64, year_fraction
from dlab.core.result import validate_measure

__all__ = [
    # this module
    "AttributionConfig", "AttributionResult", "Pivot",
    "METHODS", "CROSS_CHECK_METHODS", "ACTUAL_SOURCES", "IV_MODES", "TAU_SOURCES", "VOL_MOVES",
    "DAY_COUNT", "SHORT_DATED_FLOOR", "CASH_ID", "TAYLOR_COMPONENTS", "REVALUATION_COMPONENTS",
    "SPLIT_SPOT_COMPONENTS", "ROW_FIELDS", "STRING_FIELDS", "ID_FIELDS", "INDEX_KEYS", "COLUMN_KEYS",
    "RESULT_UNITS", "PIVOT_UNITS",
    # re-exported from dlab.attribution._schema
    "ROLES", "COMPONENTS", "COMPONENT_ROLE", "FLAGS", "FLAG_DTYPE", "FACTORS", "FACTOR_COMPONENT",
    "TAYLOR_LEVELS", "GREEK_EVAL", "flag_bit", "flags_of", "has_flag", "flag_names",
]

# --------------------------------------------------------------------------------------------- #
# vocabularies
# --------------------------------------------------------------------------------------------- #
#: attribution methods (the primary ``AttributionConfig.method``)
METHODS: tuple[str, ...] = ("taylor", "stepwise", "shapley", "full")
#: methods allowed as cross-checks of held positions (taylor is never a cross-check)
CROSS_CHECK_METHODS: tuple[str, ...] = ("stepwise", "shapley", "full")
ACTUAL_SOURCES: tuple[str, ...] = ("model", "marks")
IV_MODES: tuple[str, ...] = ("snapshot", "self_consistent")
#: attribution tau sources ("auto" / "option.expiry" are single-snapshot exposure sources, L7)
TAU_SOURCES: tuple[str, ...] = ("expiry_at", "roll")
VOL_MOVES: tuple[str, ...] = ("sticky_strike",)
DAY_COUNT = "ACT/365F"
#: one hour in years: the floor of the default short-dated threshold max(1 hour, 2Δt)
SHORT_DATED_FLOOR = 1.0 / (DAYS_PER_YEAR * 24.0)
#: position / instrument / underlying id of the per-fund financing rows (contract §9.4)
CASH_ID = "<cash>"

#: explain components of Taylor rows (contract §6 table) and of revaluation rows (§7)
TAYLOR_COMPONENTS: tuple[str, ...] = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna",
                                      "volga", "charm", "veta", "theta_tt")
REVALUATION_COMPONENTS: tuple[str, ...] = ("time", "spot", "vol", "rate", "div", "other", "spot_delta",
                                           "spot_gamma_higher")
SPLIT_SPOT_COMPONENTS: tuple[str, ...] = ("spot_delta", "spot_gamma_higher")

#: the per-row string fields, in field order; the first five are ids
STRING_FIELDS: tuple[str, ...] = ("position_id", "instrument_id", "underlying_id", "fund_id",
                                  "structure_id", "method", "role", "component", "measure", "model_id",
                                  "link_id")
ID_FIELDS: tuple[str, ...] = STRING_FIELDS[:5]
ROW_FIELDS: tuple[str, ...] = STRING_FIELDS + ("value", "flags")
#: keys pivot / totals / select may group or filter on ("component" is the pivot column axis)
INDEX_KEYS: tuple[str, ...] = tuple(f for f in STRING_FIELDS if f != "component")
#: keys of ``AttributionResult.columns()`` in order
COLUMN_KEYS: tuple[str, ...] = ROW_FIELDS + ("period_start", "period_end", "level", "greek_eval",
                                             "vol_move", "actual_source", "day_count", "tau_source")

RESULT_UNITS: Mapping[str, str] = MappingProxyType({
    "value": "currency for the whole position (N = n·M applied); explain, residual, actual, info, "
             "event and cash rows of one period; NaN = missing",
    "dt": "years, ACT/365F calendar (year_fraction(period_start, period_end))",
    "period_start": "UTC instant, datetime64[us] (t0 = snap0.as_of)",
    "period_end": "UTC instant, datetime64[us] (t1 = snap1.as_of)",
    "flags": "uint32 bitmask over dlab.attribution._schema.FLAGS (bit i = 1 << i)",
})
PIVOT_UNITS: Mapping[str, str] = MappingProxyType({
    "values": "currency for the whole position (N = n·M applied): the sum of the result rows of "
              "each (group, component) cell; NaN = no row (n_rows 0) or a missing (NaN) row",
    "n_rows": "count of result rows summed into each cell",
})

_EMPTY: Mapping[str, str] = MappingProxyType({})

# canonical component order (ROLES x COMPONENTS) and integer codes for the fixed vocabularies
_CANON: tuple[str, ...] = tuple(c for role in ROLES for c in COMPONENTS[role])
_COMP_ROLE_CODE = np.array([ROLES.index(COMPONENT_ROLE[c]) for c in _CANON], dtype=np.intp)
_IS_TAYLOR_COMP = np.array([c in TAYLOR_COMPONENTS for c in _CANON], dtype=bool)
_IS_SPLIT_COMP = np.array([c in SPLIT_SPOT_COMPONENTS for c in _CANON], dtype=bool)
_ROLE = {r: i for i, r in enumerate(ROLES)}
_ROLE_NAMES = np.array(ROLES)
#: columns with at most this many distinct values are factorized by equality masks
_FACTORIZE_PEEL_MAX = 8
_METHOD = {m: i for i, m in enumerate(METHODS)}
_HELD_ROLES = (_ROLE["explain"], _ROLE["residual"], _ROLE["actual"])
_FINANCING = _CANON.index("financing")
_ALL_BITS = (1 << len(FLAGS)) - 1

if set(_CANON[: len(COMPONENTS["explain"])]) != set(TAYLOR_COMPONENTS + REVALUATION_COMPONENTS):
    raise RuntimeError("TAYLOR_COMPONENTS + REVALUATION_COMPONENTS must equal COMPONENTS['explain']")  # pragma: no cover


def _vocab(names: tuple[str, ...]) -> tuple[np.ndarray, np.ndarray]:
    srt = sorted(names)
    return np.array(srt), np.array([names.index(s) for s in srt], dtype=np.intp)


_METHOD_VOCAB = _vocab(METHODS)
_COMP_VOCAB = _vocab(_CANON)


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


# --------------------------------------------------------------------------------------------- #
# AttributionConfig
# --------------------------------------------------------------------------------------------- #
def _choice(value: Any, allowed: tuple[str, ...], name: str) -> str:
    if not isinstance(value, str) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {_short(value)}")
    return value


def _flag_arg(value: Any, name: str) -> bool:
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(value)}")
    return bool(value)


def _factor_tuple(value: Any, name: str) -> tuple[str, ...]:
    hint = f"{name} must be a tuple of factor names from FACTORS {FACTORS}"
    if isinstance(value, str):
        raise ValueError(f"{hint}, got the str {value!r}; pass e.g. {tuple(value)!r}")
    try:
        out = tuple(value)
    except TypeError:
        raise ValueError(f"{hint}, got {_short(value)}") from None
    if not out:
        raise ValueError(f"{name} must list at least one factor from FACTORS {FACTORS}")
    for f in out:
        if not isinstance(f, str) or f not in FACTORS:
            raise ValueError(f"{name}: {_short(f)} is not one of FACTORS {FACTORS}")
    if len(set(out)) != len(out):
        raise ValueError(f"{name} must hold unique factor names, got {out}")
    return out


def _resolve_taylor(method: str, level: Any, greek_eval: Any) -> tuple[str | None, str | None]:
    if not (level == "auto" or level is None or (isinstance(level, str) and level in TAYLOR_LEVELS)):
        raise ValueError(f"level must be 'auto', None or one of {TAYLOR_LEVELS}, got {_short(level)}")
    if not (greek_eval == "auto" or greek_eval is None
            or (isinstance(greek_eval, str) and greek_eval in GREEK_EVAL)):
        raise ValueError(f"greek_eval must be 'auto', None or one of {GREEK_EVAL}, got {_short(greek_eval)}")
    if method != "taylor":
        if level not in ("auto", None) or greek_eval not in ("auto", None):
            raise ValueError(f"level and greek_eval apply to method='taylor' only; method={method!r} needs "
                             f"'auto' or None, got level={level!r}, greek_eval={greek_eval!r}")
        return None, None
    if greek_eval is None:
        raise ValueError("method='taylor' needs greek_eval 'auto', 't0' or 'avg' (None is for "
                         "non-taylor methods)")
    if greek_eval == "auto":
        greek_eval = "avg" if level is None else "t0"
    if greek_eval == "avg":
        if level not in ("auto", None):
            raise ValueError(f"greek_eval='avg' is exclusive with every Taylor level (got level={level!r}): "
                             "averaged first-order Greeks already contain the second-order terms, so "
                             "adding a level double-counts gamma, vanna, volga and charm (ERRATA GP-04, "
                             "GP-13); use level=None")
        return None, "avg"
    if level is None:
        raise ValueError("greek_eval='t0' needs a Taylor level ('A', 'B' or 'B+'); level=None is only "
                         "for greek_eval='avg'")
    return ("B" if level == "auto" else level), "t0"


def _resolve_cross_check(method: str, value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        if value == "auto":
            return ("shapley",) if method == "taylor" else ()
        raise ValueError(f"cross_check must be 'auto' or a tuple of method names, got the str {value!r}; "
                         f"pass ({value!r},)")
    try:
        out = tuple(value)
    except TypeError:
        raise ValueError(f"cross_check must be 'auto' or a tuple from {CROSS_CHECK_METHODS}, got "
                         f"{_short(value)}") from None
    for m in out:
        if not isinstance(m, str) or m not in CROSS_CHECK_METHODS:
            raise ValueError(f"cross_check entries must be methods from {CROSS_CHECK_METHODS} (taylor is "
                             f"never a cross-check), got {_short(m)}")
    if len(set(out)) != len(out):
        raise ValueError(f"cross_check must hold unique methods, got {out}")
    if method in out:
        raise ValueError(f"cross_check must be a tuple from {CROSS_CHECK_METHODS} that excludes "
                         f"method={method!r}; got {out}")
    return out


@dataclass(frozen=True)
class AttributionConfig:
    """How ``attribute`` explains one period (contract §9.1); see the module docstring.

    Stored values are resolved: ``AttributionConfig()`` has level "B", greek_eval "t0" and
    cross_check ("shapley",); non-taylor methods store level = greek_eval = None and
    cross_check "auto" -> (). Every invalid combination raises ValueError.
    """

    method: str = "taylor"
    level: str | None = "auto"
    greek_eval: str | None = "auto"
    vol_move: str = "sticky_strike"
    actual_source: str = "model"
    step_order: tuple[str, ...] = FACTORS
    factors: tuple[str, ...] = FACTORS
    split_spot: bool = False
    iv: str = "snapshot"
    tau_source: str = "expiry_at"
    cross_check: str | tuple[str, ...] = "auto"
    gamma_theta: bool = False
    short_dated_tau: float | None = None

    def __post_init__(self) -> None:
        method = _choice(self.method, METHODS, "method")
        if not isinstance(self.vol_move, str) or self.vol_move not in VOL_MOVES:
            raise ValueError(f"vol_move must be 'sticky_strike' (sticky-delta / surface-consistent: P7), got "
                             f"{_short(self.vol_move)}")
        actual_source = _choice(self.actual_source, ACTUAL_SOURCES, "actual_source")
        iv = _choice(self.iv, IV_MODES, "iv")
        tau_source = _choice(self.tau_source, TAU_SOURCES, "tau_source")
        step_order = _factor_tuple(self.step_order, "step_order")
        factors = _factor_tuple(self.factors, "factors")
        split_spot = _flag_arg(self.split_spot, "split_spot")
        gamma_theta = _flag_arg(self.gamma_theta, "gamma_theta")
        sdt = self.short_dated_tau
        if sdt is not None:
            if isinstance(sdt, (bool, np.bool_)) or not isinstance(sdt, (int, float, np.integer, np.floating)):
                raise ValueError(f"short_dated_tau must be None or a year fraction >= 0, got {_short(sdt)}")
            sdt = float(sdt)
            if not (math.isfinite(sdt) and sdt >= 0.0):
                raise ValueError(f"short_dated_tau must be None or a finite year fraction >= 0, got {sdt!r}")
        level, greek_eval = _resolve_taylor(method, self.level, self.greek_eval)
        cross_check = _resolve_cross_check(method, self.cross_check)
        if split_spot:
            if "stepwise" not in (method,) + cross_check:
                raise ValueError("split_spot=True splits the step-wise spot step: it needs method='stepwise' "
                                 f"or 'stepwise' in cross_check (methods run: {(method,) + cross_check})")
            if "S" not in step_order:
                raise ValueError(f"split_spot=True needs 'S' in step_order (there is no spot step to split in "
                                 f"{step_order})")
        for name, val in (("method", method), ("level", level), ("greek_eval", greek_eval),
                          ("actual_source", actual_source), ("iv", iv), ("tau_source", tau_source),
                          ("step_order", step_order), ("factors", factors), ("split_spot", split_spot),
                          ("cross_check", cross_check), ("gamma_theta", gamma_theta),
                          ("short_dated_tau", sdt)):
            object.__setattr__(self, name, val)

    @property
    def methods(self) -> tuple[str, ...]:
        """The method blocks a run computes: (method,) + cross_check."""
        return (self.method,) + tuple(self.cross_check)

    def short_dated_threshold(self, dt: float) -> float:
        """The short-dated τ0 threshold in years: ``short_dated_tau``, or max(1 hour, 2·dt) if None."""
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer, np.floating)):
            raise ValueError(f"dt must be a year fraction > 0, got {_short(dt)}")
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be a finite year fraction > 0, got {dt!r}")
        if self.short_dated_tau is not None:
            return float(self.short_dated_tau)
        return max(SHORT_DATED_FLOOR, 2.0 * dt)


# --------------------------------------------------------------------------------------------- #
# column normalization
# --------------------------------------------------------------------------------------------- #
def _readonly(a: np.ndarray) -> np.ndarray:
    a.setflags(write=False)
    return a


def _str_column(x: Any, name: str) -> np.ndarray:
    """A 1-D unicode copy of ``x``; every element must be a str (None, bytes and numbers raise)."""
    if x is None or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a 1-D array of str (one per row), got {_short(x)}")
    if isinstance(x, np.ndarray):
        if x.ndim != 1:
            raise ValueError(f"{name} must be 1-D (one entry per row), got shape {x.shape}")
        if x.dtype.kind == "U":
            return _readonly(x.copy())
        if x.dtype.kind != "O":
            raise ValueError(f"{name} must hold str, got an array of dtype {x.dtype}")
        seq = x.tolist()
    else:
        try:
            seq = list(x)
        except TypeError:
            raise ValueError(f"{name} must be a 1-D array of str (one per row), got {_short(x)}") from None
    for i, v in enumerate(seq):
        if not isinstance(v, str):
            raise ValueError(f"{name}[{i}] must be a str, got {_short(v)}")
    return _readonly(np.array(seq, dtype=str) if seq else np.empty(0, dtype="<U1"))


def _value_column(x: Any) -> np.ndarray:
    if isinstance(x, (np.ndarray, list, tuple)):
        try:
            kind = np.asarray(x).dtype.kind
        except (TypeError, ValueError):
            raise ValueError(f"value must be a 1-D array of floats (one per row), got {_short(x)}") from None
        if kind == "b":
            raise ValueError("value must be real-numeric currency amounts, got bools")
    a = as_float_array(x, "value")
    if a.ndim != 1:
        raise ValueError(f"value must be 1-D (one entry per row), got shape {a.shape}")
    a = np.array(a, dtype=np.float64, copy=True)
    inf = np.isinf(a)
    if inf.any():
        i = int(np.flatnonzero(inf)[0])
        raise ValueError(f"value[{i}] is {a[i]!r}: ±inf is not a currency amount (D-inf); NaN marks a "
                         "missing value")
    return _readonly(a)


def _flags_column(x: Any) -> np.ndarray:
    if x is None or isinstance(x, (str, bytes)):
        raise ValueError(f"flags must be a 1-D array of uint32 bitmasks, got {_short(x)}")
    arr = np.asarray(x)
    if arr.ndim != 1:
        raise ValueError(f"flags must be 1-D (one mask per row), got shape {arr.shape}")
    if arr.size == 0:
        return _readonly(np.empty(0, dtype=FLAG_DTYPE))
    if arr.dtype.kind not in "ui":
        raise ValueError(f"flags must have an integer dtype (uint32 bitmasks over FLAGS), got dtype {arr.dtype}")
    if arr.dtype.kind == "i" and int(arr.min()) < 0:
        raise ValueError("flags must be non-negative bitmasks")
    if int(arr.max()) > 0xFFFFFFFF:
        raise ValueError("flags must fit in 32 bits (uint32)")
    extra = int(np.bitwise_or.reduce(arr.astype(np.uint64))) & ~_ALL_BITS
    if extra:
        raise ValueError(f"flags have bits {extra:#x} set outside the {len(FLAGS)} defined FLAGS")
    return _readonly(arr.astype(FLAG_DTYPE))


def _instant(x: Any, name: str) -> np.datetime64:
    if isinstance(x, np.ndarray) and x.ndim != 0:
        raise ValueError(f"{name} must be one UTC instant, got an array of shape {x.shape}")
    v = to_datetime64(x, name)
    if isinstance(v, np.ndarray):
        raise ValueError(f"{name} must be one UTC instant, got {_short(x)}")
    if np.isnat(v):
        raise ValueError(f"{name} must be a valid UTC instant, got NaT")
    return v.astype("datetime64[us]")


def _units(x: Any, name: str, required: tuple[str, ...] = ()) -> Mapping[str, str]:
    if not isinstance(x, Mapping):
        raise ValueError(f"{name} must be a mapping field -> unit text, got {type(x).__name__}")
    clean = {}
    for k, v in x.items():
        if not isinstance(k, str) or not isinstance(v, str):
            raise ValueError(f"{name} must map str -> str, got {_short(k)}: {_short(v)}")
        clean[k] = v
    missing = [k for k in required if k not in clean]
    if missing:
        raise ValueError(f"{name} must state the unit of {missing} (contract §0.4)")
    return MappingProxyType(clean)


def _encode(col: np.ndarray, vocab: tuple[np.ndarray, np.ndarray], name: str,
            allowed: tuple[str, ...]) -> np.ndarray:
    """Codes (index in ``allowed``) of a str column over a fixed vocabulary; ValueError otherwise."""
    srt, rank = vocab
    if col.size == 0:
        return np.empty(0, dtype=np.intp)
    pos = np.minimum(np.searchsorted(srt, col), srt.size - 1)
    ok = srt[pos] == col
    if not ok.all():
        i = int(np.flatnonzero(~ok)[0])
        raise ValueError(f"{name}[{i}] = {str(col[i])!r} is not one of {allowed}")
    return rank[pos]


def _role_codes(role_col: np.ndarray, comp: np.ndarray) -> np.ndarray:
    """Role codes of the rows, checked against the role their component implies (component names
    are unique across roles, so one string comparison validates both columns)."""
    expected = _COMP_ROLE_CODE[comp]
    if role_col.size:
        bad = _ROLE_NAMES[expected] != role_col
        if bad.any():
            i = _first(bad)
            r, c = str(role_col[i]), _CANON[comp[i]]
            if r not in ROLES:
                raise ValueError(f"role[{i}] = {r!r} is not one of {ROLES}")
            raise ValueError(f"row {i}: component {c!r} is not a {r!r} component (COMPONENTS[{r!r}] = "
                             f"{COMPONENTS[r]})")
    return expected


def _distinct(col: np.ndarray, limit: int | None = 64) -> list[str] | None:
    """Distinct values of a low-cardinality str column, cheaply, by peeling one value per pass.

    Past ``limit`` values it falls back to ``np.unique`` (``limit=None`` -> it returns None instead,
    so the caller can choose another route).
    """
    out: list[str] = []
    rem = col
    while rem.size:
        if limit is not None and len(out) >= limit:
            out.extend(str(u) for u in np.unique(rem))
            break
        v = rem[0]
        out.append(str(v))
        rem = rem[rem != v]
        if limit is None and len(out) > _FACTORIZE_PEEL_MAX and rem.size:
            return None
    return out


def _factorize(col: np.ndarray) -> tuple[int, np.ndarray]:
    """(number of distinct values, inverse codes in sorted-value order) of a str column."""
    few = len(set(col[:4096].tolist())) <= _FACTORIZE_PEEL_MAX      # cheap cardinality probe
    vals = _distinct(col, limit=None) if few else None
    if vals is None:                                       # high cardinality: one string sort
        uniq, inv = np.unique(col, return_inverse=True)
        return int(uniq.size), inv.ravel().astype(np.int64)
    vals = sorted(vals)                                    # few values: equality masks, no string sort
    inv = np.zeros(col.size, dtype=np.int64)
    for j, v in enumerate(vals[1:], start=1):
        inv[col == v] = j
    return len(vals), inv


def _attribution_measure(label: Any, where: str) -> str:
    try:
        validate_measure(label)
    except ValueError as exc:
        raise ValueError(f"{where}: {exc}") from None
    if label == "P" or label.startswith("P-forecast:"):
        raise ValueError(f"{where}: attribution rows never carry a P label (got {label!r}): Taylor and "
                         "revaluation components carry the pricing measure, marks and cash are 'traded' "
                         "(contract §0.4)")
    return label


def _first(mask: np.ndarray) -> int:
    return int(np.flatnonzero(mask)[0])


# --------------------------------------------------------------------------------------------- #
# pickling of frozen dataclasses holding MappingProxyType / read-only arrays
# --------------------------------------------------------------------------------------------- #
class _FrozenState:
    """Pickle / deepcopy support: MappingProxyType fields travel as dicts, arrays stay read-only."""

    _PROXY_FIELDS: tuple[str, ...] = ()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(self.__dict__)
        for k in self._PROXY_FIELDS:
            state[k] = dict(state[k])
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        for k, v in state.items():
            if k in self._PROXY_FIELDS:
                v = MappingProxyType(dict(v))
            elif isinstance(v, np.ndarray):
                v = _readonly(v)
            elif isinstance(v, dict) and k == "_codes":
                v = {ck: _readonly(cv) for ck, cv in v.items()}
            object.__setattr__(self, k, v)


# --------------------------------------------------------------------------------------------- #
# Pivot
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False, repr=False)
class Pivot(_FrozenState):
    """A wide view of AttributionResult rows: values[g, c] = Σ value over group g, component c.

    ``index_keys``: the row fields that define a group; ``index_labels``: (g, len(index_keys))
    labels, one row per group (sorted); ``columns``: component names; ``values``: (g, c) float64
    currency, NaN = absent (``n_rows`` 0) or missing (a NaN row; ``n_rows`` >= 1). The keyword
    fields record how the view was made (``method``, ``roles``), the union of the contributing
    measure labels (``measures``) and the ``units``.
    """

    index_keys: tuple[str, ...]
    index_labels: np.ndarray
    columns: tuple[str, ...]
    values: np.ndarray
    _: KW_ONLY
    n_rows: np.ndarray | None = None
    method: str | None = None
    roles: tuple[str, ...] = ()
    measures: tuple[str, ...] = ()
    units: Mapping[str, str] = field(default_factory=lambda: _EMPTY)

    _PROXY_FIELDS = ("units",)

    def __post_init__(self) -> None:
        if isinstance(self.index_keys, str):
            raise ValueError(f"index_keys must be a tuple of row field names, got the str {self.index_keys!r}")
        try:
            keys = tuple(self.index_keys)
        except TypeError:
            raise ValueError(f"index_keys must be a tuple of str, got {_short(self.index_keys)}") from None
        if not all(isinstance(k, str) for k in keys) or len(set(keys)) != len(keys):
            raise ValueError(f"index_keys must be unique str, got {keys}")
        labels = np.array(self.index_labels, copy=True)
        if labels.ndim != 2 or labels.shape[1] != len(keys):
            raise ValueError(f"index_labels must have shape (g, {len(keys)}), got {labels.shape}")
        if isinstance(self.columns, str):
            raise ValueError(f"columns must be a tuple of component names, got the str {self.columns!r}")
        cols = tuple(self.columns)
        if not all(isinstance(c, str) for c in cols) or len(set(cols)) != len(cols):
            raise ValueError(f"columns must be unique str, got {cols}")
        vals = as_float_array(self.values, "values")
        g, c = labels.shape[0], len(cols)
        if vals.shape != (g, c):
            raise ValueError(f"values must have shape (g, c) = {(g, c)}, got {vals.shape}")
        vals = np.array(vals, dtype=np.float64, copy=True)
        n_rows = self.n_rows
        if n_rows is not None:
            n_rows = np.array(n_rows, copy=True)
            if n_rows.shape != (g, c) or n_rows.dtype.kind not in "ui" or (n_rows.size and n_rows.min() < 0):
                raise ValueError(f"n_rows must be a non-negative integer array of shape {(g, c)}")
            if np.any((n_rows == 0) & ~np.isnan(vals)):
                raise ValueError("values must be NaN where n_rows == 0 (an absent cell is never 0.0)")
            n_rows = _readonly(n_rows.astype(np.int64))
        method = self.method
        if method is not None:
            _choice(method, METHODS, "method")
        if isinstance(self.roles, str):
            raise ValueError(f"roles must be a tuple of roles from {ROLES}, got the str {self.roles!r}")
        roles = tuple(self.roles)
        for r in roles:
            _choice(r, ROLES, "role")
        if isinstance(self.measures, str):
            raise ValueError(f"measures must be a tuple of measure labels, got the str {self.measures!r}")
        measures = tuple(_attribution_measure(m, "Pivot.measures") for m in self.measures)
        units = _units(self.units, "units")
        for name, val in (("index_keys", keys), ("index_labels", _readonly(labels)), ("columns", cols),
                          ("values", _readonly(vals)), ("n_rows", n_rows), ("roles", roles),
                          ("measures", measures), ("units", units)):
            object.__setattr__(self, name, val)

    @property
    def n_groups(self) -> int:
        """Number of groups (rows of ``values``)."""
        return int(self.values.shape[0])

    def column(self, name: str) -> np.ndarray:
        """The (g,) values of one component column (KeyError if the component is absent)."""
        if name not in self.columns:
            raise KeyError(f"component {name!r} is not a column of this pivot; columns: {self.columns}")
        return self.values[:, self.columns.index(name)]

    def row(self, labels: Any) -> dict[str, float]:
        """{component: value} of the group with these index labels (a bare str for a 1-key index)."""
        key = (labels,) if isinstance(labels, str) else tuple(labels)
        if len(key) != len(self.index_keys):
            raise KeyError(f"labels {key!r} do not match index_keys {self.index_keys}")
        if not all(isinstance(k, str) for k in key):
            raise KeyError(f"labels must be str, got {key!r}")
        hit = np.all(self.index_labels.astype(str) == np.array(key, dtype=str).reshape(1, -1), axis=1) \
            if self.n_groups and key else np.ones(self.n_groups, dtype=bool)
        if not hit.any():
            raise KeyError(f"no group with labels {key!r} for index_keys {self.index_keys}")
        g = _first(hit)
        return {c: float(self.values[g, j]) for j, c in enumerate(self.columns)}

    def __repr__(self) -> str:
        return (f"Pivot(index_keys={self.index_keys}, groups={self.n_groups}, columns={self.columns}, "
                f"method={self.method!r}, roles={self.roles}, measures={self.measures})")


# --------------------------------------------------------------------------------------------- #
# AttributionResult
# --------------------------------------------------------------------------------------------- #
def _key_tuple(keys: Any, name: str) -> tuple[str, ...]:
    if isinstance(keys, str):
        raise ValueError(f"{name} must be a tuple of row field names, got the str {keys!r}; pass ({keys!r},)")
    try:
        out = tuple(keys)
    except TypeError:
        raise ValueError(f"{name} must be a tuple of row field names, got {_short(keys)}") from None
    for k in out:
        if k == "component":
            raise ValueError(f"{name}: 'component' is the column axis of a pivot, not an index key")
        if not isinstance(k, str) or k not in INDEX_KEYS:
            raise ValueError(f"{name}: {_short(k)} is not a groupable row field; choose from {INDEX_KEYS} "
                             "(value and flags are not keys)")
    if len(set(out)) != len(out):
        raise ValueError(f"{name} has a duplicate key: {out}")
    return out


def _role_tuple(roles: Any) -> tuple[str, ...]:
    if isinstance(roles, str):
        raise ValueError(f"roles must be a tuple of roles from {ROLES}, got the str {roles!r}; pass ({roles!r},)")
    try:
        out = tuple(roles)
    except TypeError:
        raise ValueError(f"roles must be a tuple of roles from {ROLES}, got {_short(roles)}") from None
    if not out:
        raise ValueError(f"roles must name at least one role from {ROLES}")
    for r in out:
        _choice(r, ROLES, "role")
    if len(set(out)) != len(out):
        raise ValueError(f"roles has a duplicate role: {out}")
    return out


def _group_codes(cols: list[np.ndarray], n: int) -> tuple[np.ndarray, np.ndarray]:
    """Dense group codes (lexicographic label order) and the (g, k) labels of k str columns."""
    k = len(cols)
    if n == 0:
        return np.empty(0, dtype=np.int64), np.empty((0, k), dtype="<U1")
    code = np.zeros(n, dtype=np.int64)
    for j, col in enumerate(cols):
        card, inv = _factorize(col)
        # combine lexicographically, re-densifying after each key so codes stay < n (no mixed-radix
        # overflow); the first key's codes are already dense
        code = inv if j == 0 else \
            np.unique(code * card + inv, return_inverse=True)[1].ravel().astype(np.int64)
    first = np.unique(code, return_index=True)[1]
    if k == 0:
        return code, np.empty((first.size, 0), dtype="<U1")
    return code, np.stack([col[first] for col in cols], axis=1)


@dataclass(frozen=True, eq=False, repr=False)
class AttributionResult(_FrozenState):
    """Long-format attribution of one period t0 -> t1 (contract §9.1); see the module docstring.

    Construction validates and normalizes every row field (read-only copies: str columns as
    unicode arrays, ``value`` float64, ``flags`` uint32) and the metadata; any violation raises
    ValueError naming the field and the first offending row.
    """

    position_id: np.ndarray
    instrument_id: np.ndarray
    underlying_id: np.ndarray
    fund_id: np.ndarray
    structure_id: np.ndarray
    method: np.ndarray
    role: np.ndarray
    component: np.ndarray
    measure: np.ndarray
    model_id: np.ndarray
    link_id: np.ndarray
    value: np.ndarray
    flags: np.ndarray
    period_start: np.datetime64
    period_end: np.datetime64
    dt: float
    day_count: str
    tau_source: str
    point_in_time: bool
    config: AttributionConfig
    truncation: str | None
    units: Mapping[str, str]
    diagnostics: dict

    _PROXY_FIELDS = ("units",)

    # ---------------------------------------------------------------- validation
    def __post_init__(self) -> None:
        cfg = self.config
        if not isinstance(cfg, AttributionConfig):
            raise ValueError(f"config must be an AttributionConfig, got {type(cfg).__name__}")
        cols = {name: _str_column(getattr(self, name), name) for name in STRING_FIELDS}
        cols["value"] = _value_column(self.value)
        cols["flags"] = _flags_column(self.flags)
        lengths = {name: a.shape[0] for name, a in cols.items()}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"every row field must have the same length R, got lengths {lengths}")

        for name in ID_FIELDS + ("model_id",):
            empty = cols[name] == ""
            if empty.any():
                raise ValueError(f"{name}[{_first(empty)}] is empty: ids and model ids are non-empty str "
                                 "(sentinels: '<cash>', '<unstructured>', '<no fund>')")
        comp = _encode(cols["component"], _COMP_VOCAB, "component", _CANON)
        codes = {
            "method": _encode(cols["method"], _METHOD_VOCAB, "method", METHODS),
            "role": _role_codes(cols["role"], comp),
            "component": comp,
        }
        self._check_rows(cfg, cols, codes)

        ps, pe = _instant(self.period_start, "period_start"), _instant(self.period_end, "period_end")
        if not pe > ps:
            raise ValueError(f"period_end {pe} must be after period_start {ps} (t1 > t0; L1)")
        dt = self.dt
        if isinstance(dt, (bool, np.bool_)) or not isinstance(dt, (int, float, np.integer, np.floating)):
            raise ValueError(f"dt must be a year fraction > 0, got {_short(dt)}")
        dt = float(dt)
        if not (math.isfinite(dt) and dt > 0.0):
            raise ValueError(f"dt must be a finite year fraction > 0, got {dt!r}")
        yf = float(year_fraction(ps, pe))
        if abs(dt - yf) > 1e-12 * yf:
            raise ValueError(f"dt={dt!r} does not match year_fraction(period_start, period_end) = {yf!r} "
                             "(ACT/365F calendar years; L1)")
        if not isinstance(self.day_count, str) or self.day_count != DAY_COUNT:
            raise ValueError(f"day_count must be {DAY_COUNT!r} (L1), got {_short(self.day_count)}")
        if not isinstance(self.tau_source, str) or self.tau_source != cfg.tau_source:
            raise ValueError(f"tau_source {_short(self.tau_source)} must equal config.tau_source "
                             f"{cfg.tau_source!r} (sources are never mixed; L7)")
        if not isinstance(self.point_in_time, (bool, np.bool_)):
            raise ValueError(f"point_in_time must be a bool, got {_short(self.point_in_time)}")
        expected_pit = cfg.greek_eval != "avg"
        if bool(self.point_in_time) != expected_pit:
            raise ValueError(f"point_in_time must be {expected_pit} for greek_eval={cfg.greek_eval!r}: only "
                             "avg-mode Taylor blocks use t1 Greeks (conventions §7)")
        trunc = self.truncation
        if cfg.method == "taylor":
            if not isinstance(trunc, str) or not trunc.strip():
                raise ValueError("truncation must be the Taylor truncation label (non-empty str) for a taylor "
                                 f"primary method, got {_short(trunc)}")
        elif trunc is not None:
            raise ValueError(f"truncation must be None for method={cfg.method!r} (revaluation has no "
                             f"truncation), got {_short(trunc)}")
        units = _units(self.units, "units", required=("value", "dt"))
        if not isinstance(self.diagnostics, dict):
            raise ValueError(f"diagnostics must be a dict, got {type(self.diagnostics).__name__}")

        for name, arr in cols.items():
            object.__setattr__(self, name, arr)
        for name, val in (("period_start", ps), ("period_end", pe), ("dt", dt), ("day_count", DAY_COUNT),
                          ("tau_source", cfg.tau_source), ("point_in_time", bool(self.point_in_time)),
                          ("truncation", None if trunc is None else str(trunc)), ("units", units),
                          ("diagnostics", dict(self.diagnostics))):
            object.__setattr__(self, name, val)
        object.__setattr__(self, "_codes", {k: _readonly(v) for k, v in codes.items()})

    @staticmethod
    def _check_rows(cfg: AttributionConfig, cols: dict[str, np.ndarray], codes: dict[str, np.ndarray]) -> None:
        method, role, comp = codes["method"], codes["role"], codes["component"]
        run = np.array([_METHOD[m] for m in cfg.methods], dtype=np.intp)
        bad = ~np.isin(method, run)
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: method {METHODS[method[i]]!r} was not run in this result; config.methods "
                             f"= {cfg.methods}")
        bad = (method != _METHOD[cfg.method]) & ~np.isin(role, _HELD_ROLES)
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: a cross-check block ({METHODS[method[i]]!r}) holds explain, residual and "
                             f"actual rows of held positions only; {ROLES[role[i]]!r} rows carry config.method "
                             f"{cfg.method!r}")
        explain = role == _ROLE["explain"]
        taylor = method == _METHOD["taylor"]
        bad = explain & taylor & ~_IS_TAYLOR_COMP[comp]
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: method 'taylor' explains with Taylor terms {TAYLOR_COMPONENTS}, got the "
                             f"revaluation component {_CANON[comp[i]]!r}")
        bad = explain & ~taylor & _IS_TAYLOR_COMP[comp]
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: method {METHODS[method[i]]!r} is a revaluation method; it explains with "
                             f"{REVALUATION_COMPONENTS}, not the Taylor term {_CANON[comp[i]]!r}")
        split_ok = (method == _METHOD["stepwise"]) if cfg.split_spot else np.zeros(method.shape, dtype=bool)
        bad = _IS_SPLIT_COMP[comp] & ~split_ok
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: {_CANON[comp[i]]!r} belongs to a split_spot step-wise block only "
                             f"(config.split_spot={cfg.split_spot})")
        bad = (cols["link_id"] != "") & (role != _ROLE["event"])
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: link_id {str(cols['link_id'][i])!r} is set on a {ROLES[role[i]]!r} row; "
                             "only event rows (roll legs) carry a link_id")
        fin = comp == _FINANCING
        if fin.any():
            bad = fin & ((cols["position_id"] != CASH_ID) | (cols["instrument_id"] != CASH_ID)
                         | (cols["underlying_id"] != CASH_ID))
            if bad.any():
                raise ValueError(f"row {_first(bad)}: financing rows use position_id = instrument_id = "
                                 f"underlying_id = {CASH_ID!r} (contract §9.4)")
        meas = cols["measure"]
        for label in _distinct(meas):
            _attribution_measure(label, f"measure[{_first(meas == label)}]")
        traded = meas == "traded"
        bad = (role == _ROLE["cash"]) & ~traded
        if bad.any():
            i = _first(bad)
            raise ValueError(f"row {i}: cash rows are 'traded' (GP-27), got measure {str(meas[i])!r}")
        if cfg.actual_source == "marks":
            bad = np.isin(role, (_ROLE["actual"], _ROLE["event"])) & ~traded
            if bad.any():
                i = _first(bad)
                raise ValueError(f"row {i}: with actual_source='marks' the {ROLES[role[i]]!r} rows are 'traded', "
                                 f"got measure {str(meas[i])!r}")

    # ---------------------------------------------------------------- echoes of the run
    @property
    def n_rows(self) -> int:
        """Number of rows R."""
        return int(self.value.shape[0])

    @property
    def primary_method(self) -> str:
        return self.config.method

    @property
    def methods(self) -> tuple[str, ...]:
        return self.config.methods

    @property
    def level(self) -> str | None:
        return self.config.level

    @property
    def greek_eval(self) -> str | None:
        return self.config.greek_eval

    @property
    def vol_move(self) -> str:
        return self.config.vol_move

    @property
    def actual_source(self) -> str:
        return self.config.actual_source

    @property
    def step_order(self) -> tuple[str, ...]:
        return self.config.step_order

    @property
    def factors(self) -> tuple[str, ...]:
        return self.config.factors

    @property
    def model_ids(self) -> tuple[str, ...]:
        """The distinct model ids of the rows, sorted."""
        return tuple(sorted(_distinct(self.model_id)))

    @property
    def measures(self) -> tuple[str, ...]:
        """The distinct measure labels of the rows, sorted."""
        return tuple(sorted(_distinct(self.measure)))

    # ---------------------------------------------------------------- row views
    def _take(self, idx: np.ndarray) -> AttributionResult:
        """The rows ``idx`` (int index array) with the same metadata; no re-validation is needed."""
        new = object.__new__(type(self))
        for name in ROW_FIELDS:
            object.__setattr__(new, name, _readonly(getattr(self, name)[idx]))
        for name in ("period_start", "period_end", "dt", "day_count", "tau_source", "point_in_time",
                     "config", "truncation", "units"):
            object.__setattr__(new, name, getattr(self, name))
        object.__setattr__(new, "diagnostics", dict(self.diagnostics))
        object.__setattr__(new, "_codes", {k: _readonly(v[idx]) for k, v in self._codes.items()})
        return new

    def select(self, **eq_filters: Any) -> AttributionResult:
        """Rows whose fields match every filter: ``field=value`` (equality) or ``field=(v1, v2, ...)``
        (membership; a tuple, list, set or array). Filterable: the str row fields."""
        mask = np.ones(self.n_rows, dtype=bool)
        for key, want in eq_filters.items():
            if key not in STRING_FIELDS:
                raise ValueError(f"select: {key!r} is not a filterable row field; choose from {STRING_FIELDS} "
                                 "(use has_flag for flags; values are never compared for equality)")
            if isinstance(want, str):
                values = [want]
            elif isinstance(want, (tuple, list, set, frozenset, np.ndarray)):
                values = list(np.asarray(want).ravel()) if isinstance(want, np.ndarray) else list(want)
            else:
                raise ValueError(f"select: {key} must be a str or a collection of str, got {_short(want)}")
            for v in values:
                if not isinstance(v, str):
                    raise ValueError(f"select: {key} values must be str, got {_short(v)}")
            vocab = {"role": ROLES, "component": _CANON, "method": METHODS}.get(key)
            if vocab is not None:
                for v in values:
                    _choice(v, vocab, key)
            col = getattr(self, key)
            hit = np.zeros(self.n_rows, dtype=bool)
            for v in dict.fromkeys(values):
                hit |= col == v
            mask &= hit
        return self._take(np.flatnonzero(mask))

    def has_flag(self, name: str) -> np.ndarray:
        """Boolean (R,) array: True on the rows with flag ``name`` set."""
        return has_flag(self.flags, name)

    def flag_names(self, i: int) -> tuple[str, ...]:
        """The flag names of row ``i`` (FLAGS order)."""
        if isinstance(i, (bool, np.bool_)):
            raise ValueError(f"row index must be an int, got {i!r}")
        return flag_names(self.flags[operator.index(i)])

    def columns(self) -> dict[str, np.ndarray]:
        """Every row field plus the per-row expansions (COLUMN_KEYS order); fresh writable copies."""
        n = self.n_rows
        out: dict[str, np.ndarray] = {name: np.array(getattr(self, name), copy=True) for name in ROW_FIELDS}
        out["period_start"] = np.full(n, self.period_start, dtype="datetime64[us]")
        out["period_end"] = np.full(n, self.period_end, dtype="datetime64[us]")
        taylor = self._codes["method"] == _METHOD["taylor"]
        out["level"] = np.where(taylor, self.config.level or "", "").astype(str)
        out["greek_eval"] = np.where(taylor, self.config.greek_eval or "", "").astype(str)
        for name, val in (("vol_move", self.config.vol_move), ("actual_source", self.config.actual_source),
                          ("day_count", self.day_count), ("tau_source", self.tau_source)):
            out[name] = np.full(n, val)
        return out

    # ---------------------------------------------------------------- pivot / totals
    def _resolve_method(self, method: Any) -> str:
        m = self.config.method if method is None else method
        if not isinstance(m, str) or m not in METHODS:
            raise ValueError(f"method must be None or one of {METHODS}, got {_short(m)} (pivots and totals "
                             "never mix methods: pass one)")
        if m not in self.config.methods:
            raise ValueError(f"method {m!r} was not run in this result; its methods are {self.config.methods}")
        return m

    def _group_sum(self, keys: tuple[str, ...], method: str, roles: tuple[str, ...]) -> Pivot:
        sel = (self._codes["method"] == _METHOD[method]) & np.isin(self._codes["role"],
                                                                   [_ROLE[r] for r in roles])
        idx = np.flatnonzero(sel)
        comp = self._codes["component"][idx]
        present = np.unique(comp)                              # canonical ranks, ascending
        columns = tuple(_CANON[c] for c in present)
        col_of = np.searchsorted(present, comp).astype(np.int64)
        gcode, labels = _group_codes([getattr(self, k)[idx] for k in keys], idx.size)
        g, c = labels.shape[0], len(columns)
        cell = gcode * c + col_of
        values = np.full(g * c, np.nan)
        counts = np.bincount(cell, minlength=g * c).astype(np.int64) if idx.size else \
            np.zeros(g * c, dtype=np.int64)
        if idx.size:
            order = np.argsort(cell, kind="stable")
            sc = cell[order]
            starts = np.r_[0, np.flatnonzero(np.diff(sc)) + 1]
            # pairwise summation per contiguous cell segment (NaN propagates; no nansum, L10)
            values[sc[starts]] = np.add.reduceat(self.value[idx][order], starts)
        return Pivot(keys, labels, columns, values.reshape(g, c), n_rows=counts.reshape(g, c), method=method,
                     roles=roles, measures=tuple(sorted(_distinct(self.measure[idx]))), units=PIVOT_UNITS)

    def pivot(self, index: Any = ("position_id",), *, method: str | None = None,
              roles: Any = ("explain", "residual", "actual")) -> Pivot:
        """Wide view: one row per ``index`` label combination, one column per component, over the
        rows of one method (default ``config.method``) and the given roles."""
        return self._group_sum(_key_tuple(index, "index"), self._resolve_method(method), _role_tuple(roles))

    def totals(self, by: Any = ("fund_id",), *, method: str | None = None,
               roles: Any = ("explain", "residual", "actual", "event", "cash")) -> Pivot:
        """Roll-up by ``by`` (default per fund) of one method's rows; event and cash rows carry
        ``config.method``, so a cross-check total holds that block's held-position rows only."""
        return self._group_sum(_key_tuple(by, "by"), self._resolve_method(method), _role_tuple(roles))

    def __repr__(self) -> str:
        return (f"AttributionResult(rows={self.n_rows}, methods={self.methods}, level={self.level!r}, "
                f"greek_eval={self.greek_eval!r}, period={self.period_start} -> {self.period_end}, "
                f"dt={self.dt:.6g}, tau_source={self.tau_source!r}, actual_source={self.actual_source!r}, "
                f"point_in_time={self.point_in_time}, measures={self.measures}, model_ids={self.model_ids})")
