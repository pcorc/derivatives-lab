"""Shared constants of the attribution engine: roles, components, flags, factors, Taylor levels.

Purpose
    One leaf module that every attribution module (states, revaluation, result, events, report,
    taylor) imports, so none of them has to import another at module level (it breaks the B5 <-> B6
    import cycle of the Phase 3 plan). It holds names and the bit layout of the uint32 flag masks,
    nothing else, and imports only numpy.

Rows and components
    An AttributionResult row has a ``role`` from ``ROLES`` and a ``component`` from
    ``COMPONENTS[role]``:
      explain   Taylor terms (delta, gamma, vega, theta, rho, epsilon, vanna, volga, charm, veta,
                theta_tt) and revaluation factors (time, spot, vol, rate, div, plus "other" for
                unlisted moving factors and the split-spot pair spot_delta / spot_gamma_higher);
                only explain components are summed into "explained";
      residual  actual - Σ explain (reported, never forced to 0);
      actual    the model (full revaluation) or mark-to-mark P&L of the held quantity;
      info      never summed: delta_convexity (avg mode), gamma_theta_net, carry, mark_model_gap,
                model_revaluation;
      event     new_trade, closed_trade, intraperiod_trading, fees, expiry (intra-period quantity
                changes, valued at trade or expiry prices);
      cash      financing (per fund), dividend (per position).
    Component names are unique across roles (``COMPONENT_ROLE`` is the inverse map).

Flags
    ``FLAGS`` fixes the bit layout: flag i is bit ``1 << i`` of a ``np.uint32`` mask (17 of 32 bits
    used). The four Revision-2 flags (engine_error, iv_from_mark, iv_ill_posed, model_state_frozen)
    are appended, so the first 13 bits never move. Helpers:
      flag_bit(name) -> int                 1 << FLAGS.index(name)
      flags_of(*names) -> np.uint32         bitwise OR of the named bits (0 for no names)
      has_flag(flags, name) -> bool ndarray (flags & bit) != 0, same shape as ``flags``
      flag_names(mask) -> tuple[str, ...]   the names set in one scalar mask, in FLAGS order
    Masks must be non-negative integers below 2**32 with no bit outside FLAGS set; anything else
    (floats, bools, negative values, unknown bits, unknown names) raises ValueError.

Factors and Taylor settings
    FACTORS = (t, S, sigma, r, q) is the revaluation factor order (and the column order of the
    (2^k, k) subset matrices of the Shapley / step-wise cores); FACTOR_COMPONENT maps each factor
    to its explain component. TAYLOR_LEVELS = (A, B, B+) and GREEK_EVAL = (t0, avg): "avg" is
    exclusive with every level (ERRATA GP-04, GP-13); "B+" is the GV.C07 extension [X].

Units
    None: names and integer bit masks only. The numeric rows that use these names are currency for
    the whole position (N = n·M applied); see dlab.attribution.result.

Sources: Phase 3 interface contract §0.4 (Flags), §6 (TAYLOR_LEVELS, GREEK_EVAL), §7 (FACTORS,
    FACTOR_COMPONENT), §9.1 (ROLES, COMPONENTS, FLAGS, helpers), §9.3 (flag meanings), §12.1 (import
    rules); SPEC_GREEK_PNL_ATTRIBUTION §3.6–§3.8, §5.2, §7.2; specs/COMPONENT_CATALOG.md GP.C07,
    GP.C14, GP.C16, GP.C17, GV.C07; ERRATA GP-04, GP-11, GP-13, GP-16, GP-19.

Limitations
    * 17 of 32 bits are used; a flag beyond bit 31 would need a wider mask dtype (FLAG_DTYPE).
    * Bits are positional: reordering FLAGS would silently reinterpret stored masks, so new flags
      must be appended, never inserted.
    * The mappings are read-only ``MappingProxyType`` views (lookups, iteration, ``dict(...)`` and
      ``==`` work as for a dict; they cannot be pickled or deep-copied: copy with ``dict(...)``).
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Any

import numpy as np

__all__ = [
    "TAYLOR_LEVELS", "GREEK_EVAL", "FACTORS", "FACTOR_COMPONENT", "ROLES", "COMPONENTS",
    "COMPONENT_ROLE", "FLAGS", "FLAG_DTYPE", "flag_bit", "flags_of", "has_flag", "flag_names",
]

#: Taylor truncation levels (contract §6). "B+" = GV.C07 extension [X], off by default.
TAYLOR_LEVELS: tuple[str, ...] = ("A", "B", "B+")
#: where the Greeks are evaluated: at t0, or the trapezoid average of t0 and t1 (exclusive with levels)
GREEK_EVAL: tuple[str, ...] = ("t0", "avg")

#: revaluation factors in the default step-wise / Shapley order (contract §7)
FACTORS: tuple[str, ...] = ("t", "S", "sigma", "r", "q")
#: factor -> explain component name
FACTOR_COMPONENT = MappingProxyType(
    {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}
)

#: row roles of an AttributionResult (contract §9.1)
ROLES: tuple[str, ...] = ("explain", "residual", "actual", "info", "event", "cash")
#: role -> allowed component names
COMPONENTS = MappingProxyType({
    "explain": ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm", "veta",
                "theta_tt", "time", "spot", "vol", "rate", "div", "other", "spot_delta",
                "spot_gamma_higher"),
    "residual": ("residual",),
    "actual": ("actual",),
    "info": ("delta_convexity", "gamma_theta_net", "carry", "mark_model_gap", "model_revaluation"),
    "event": ("new_trade", "closed_trade", "intraperiod_trading", "fees", "expiry"),
    "cash": ("financing", "dividend"),
})
#: component name -> its role (names are unique across roles)
COMPONENT_ROLE = MappingProxyType({c: role for role, comps in COMPONENTS.items() for c in comps})

#: flag names; flag i is bit 1 << i of a uint32 mask. Append only (bits are positional).
FLAGS: tuple[str, ...] = (
    "short_dated", "iv_failed", "expired_in_period", "missing_settlement", "greek_missing", "dirac_cell",
    "financing_not_supplied", "dividends_not_supplied", "unlisted_factor_moved", "uses_t1_information",
    "iv_not_self_consistent", "monte_carlo", "marks_fallback",
    "engine_error", "iv_from_mark", "iv_ill_posed", "model_state_frozen",
)
#: dtype of every stored flag mask
FLAG_DTYPE = np.uint32

_BIT = MappingProxyType({name: 1 << i for i, name in enumerate(FLAGS)})
_ALL_BITS = (1 << len(FLAGS)) - 1

# module-load consistency checks (cheap; a broken edit fails at import, not in a report)
if len(set(FLAGS)) != len(FLAGS) or len(FLAGS) > 32:  # pragma: no cover - guards future edits
    raise RuntimeError("FLAGS must be unique and fit a uint32 mask")
if len(COMPONENT_ROLE) != sum(len(v) for v in COMPONENTS.values()):  # pragma: no cover
    raise RuntimeError("component names must be unique across roles")
if tuple(COMPONENTS) != ROLES or not set(FACTOR_COMPONENT.values()) <= set(COMPONENTS["explain"]):
    raise RuntimeError("COMPONENTS / FACTOR_COMPONENT inconsistent with ROLES")  # pragma: no cover


def flag_bit(name: str) -> int:
    """The bit of flag ``name`` (``1 << FLAGS.index(name)``); ValueError for an unknown name."""
    if not isinstance(name, str) or name not in _BIT:
        raise ValueError(f"unknown attribution flag {name!r}; valid flags: {FLAGS}")
    return _BIT[name]


def flags_of(*names: str) -> np.uint32:
    """The uint32 mask with the named flags set (``np.uint32(0)`` for no names)."""
    mask = 0
    for name in names:
        mask |= flag_bit(name)
    return FLAG_DTYPE(mask)


def _as_mask_array(flags: Any) -> np.ndarray:
    """Validate a flag mask (scalar or array) and return it as a uint32 ndarray of the same shape."""
    if flags is None or isinstance(flags, (str, bytes)):
        raise ValueError(f"flags must be an integer bitmask (uint32) or array of them, got {flags!r}")
    arr = np.asarray(flags)
    if arr.dtype.kind not in "ui":
        raise ValueError(f"flags must have an integer dtype (uint32 bitmask), got dtype {arr.dtype}")
    if arr.size:
        if arr.dtype.kind == "i" and int(arr.min()) < 0:
            raise ValueError("flags must be non-negative bitmasks")
        hi = int(arr.max())
        if hi > 0xFFFFFFFF:
            raise ValueError("flags must fit in 32 bits (uint32)")
        if int(np.bitwise_or.reduce(arr.astype(np.uint64), axis=None)) & ~_ALL_BITS:
            raise ValueError(f"flags have bits set outside the {len(FLAGS)} defined FLAGS")
    return arr.astype(FLAG_DTYPE, copy=False)


def has_flag(flags: Any, name: str) -> np.ndarray:
    """Boolean ndarray, same shape as ``flags`` (0-d for a scalar mask): True where ``name`` is set."""
    bit = FLAG_DTYPE(flag_bit(name))
    arr = _as_mask_array(flags)
    return np.asarray((arr & bit) != 0, dtype=bool)


def flag_names(mask: Any) -> tuple[str, ...]:
    """The flag names set in one scalar mask, in ``FLAGS`` order."""
    arr = _as_mask_array(mask)
    if arr.ndim != 0:
        raise ValueError(f"flag_names decodes one scalar mask, got shape {arr.shape}")
    m = int(arr)
    return tuple(name for name in FLAGS if m & _BIT[name])
