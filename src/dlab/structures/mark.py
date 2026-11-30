"""The daily mark of a set structure, its expiry payoff profile and the current-mark curve.

Purpose [X]
    ``mark_structure(structure, pricer, ...)`` revalues the four legs of a ``SetStructure`` at one
    point in time (SPEC §6.2 Algorithm B; catalog DO.C09, DO.C10): blotter, package value per
    share, options NAV, the accruing cash sleeve (owner decision D7), fund NAV, outcome
    statistics (owner decision D6: strike-setting level primary), opt-in raw and dollar Greeks,
    and the S5 deep-leg flag. ``payoff_profile(structure, S_T=...)`` is the contractual expiry
    payoff plus the sleeve accrued to expiry, with the ERRATA DO-04 corrected plateaus and bounds
    (catalog DO.C13). ``mark_curve(structure, pricer, spots=...)`` re-prices the legs over a spot
    grid at the same clock (sticky strike), for the F5 mark-walk figure. No pricing model lives
    here: values come from the pricer through ``structures.bridge`` (the four-row Book of
    contract S10 priced by ``dlab.exposure.pricing.price_positions``), dollar Greeks from
    ``dlab.exposure.aggregate`` only.

Algorithm (mark_structure; contract §7)
    1. validate the structure, the options and the pricer (ValueError naming the argument)
    2. clock = structure.resolve_clock(pricer.T, valuation=..., t_elapsed=...) (S3; ClockError
       before the trade instant, after expiry, on a missing / conflicting clock or a pricer T
       that disagrees with T_term - t by more than 1e-12 years). T = 0 at expiry is allowed: the
       BS engine then gives the undiscounted intrinsic (ERRATA DO-23).
    3. S5 deep-leg check (``pricing.deep_leg_check``) BEFORE any pricing; on_deep_leg "raise"
       raises DeepLegError, "flag" records it (deep_leg_ok False) and continues (ERRATA DO-26)
    4. sp = bridge.price_structure(structure, pricer, as_of=clock.as_of, greeks, order,
       conventions): blotter (S7 IVs), package value, raw package Greeks, dollar Greeks
    5. sleeve, r_s, source = structure.sleeve_at(clock.t_elapsed, pricing_rate=pricer.r) (D7)
    6. NAV assembly and outcome statistics (below)
Equations (N = contracts x CONTRACT_MULTIPLIER; per share = per reference share)
    package_value_share     = sum_i side_i V_i                     (Book path, math.fsum)
    options_nav_usd         = package x N
    sleeve_per_share        = (1 - m) ref exp((r_s - e) t)          (D7, S0 := ref; S2)
    cash_sleeve_usd         = sleeve x N
    fund_nav_per_ref_share  = package + sleeve      (= ref at inception: package = m ref, t = 0)
    fund_nav_usd            = options_nav_usd + cash_sleeve_usd
    outcome (decimal):  cap_remaining_vs_spot = K_c/S - 1; cap_vs_level = K_c/L - 1 (primary);
        cap_vs_reference = K_c/ref - 1; buffer_start_distance = K_a/S - 1; buffer_end_distance
        = K_b/S - 1; spot_vs_reference = S/ref - 1; spot_vs_level = S/L - 1; T_remaining (years)
    outcome region (diagnostics["outcome_region"]; the "outcome status" of the plan card):
        "below_deep" (S < K_d), "below_buffer_end" (K_d <= S < K_b: 1:1, shifted), "buffer"
        (K_b <= S <= K_a), "participation" (K_a < S < K_c), "capped" (S >= K_c)
    Expiry payoff (payoff_profile; SPEC §3.5 with ERRATA DO-04, DO-18, DO-19 under D7):
        nav_T(S_T) = sum_i side_i option_payoff(right_i, K_i, S_T) + sleeve_T,
        sleeve_T = sleeve_at(T_term, pricing_rate); fund_return = nav_T/ref - 1
        plateaus: upside = (K_c - K_d + sleeve_T)/ref - 1; buffer = (K_a - K_d + sleeve_T)/ref - 1;
                  shift_below_buffer_end = (K_a - K_b - K_d + sleeve_T)/ref
        bounds over S_T >= K_b: [buffer, upside], i.e. upper = cap_vs_reference + (1 - m)
        e^{(r_s - e) T} - K_d/ref (the spec's cap + (1 - m) is wrong: DO-04) and lower =
        nav_T(K_b)/ref - 1 = shift_below_buffer_end + (K_b/ref - 1)
        (mock skew, r_s = 0: 15.785644% / +0.110000% / +10.110000%; r_s = r = 4.2%: 15.833257% /
        +0.157613% / +10.157613%)
    Mark curve (mark_curve): S5 deep-leg check at the pricer's spot first (engine-error kinds
        raise DeepLegError; "negligibility" is recorded); then price_positions(book, S =
        spots[:, None], tau = pricer.T, r, sigma_i, q) with sigma_i = pricer.leg_sigma(K_i,
        role_i) frozen at the base marks (sticky strike; the marks' forward stays frozen, S9,
        ERRATA DO-17); fund NAV = package + sleeve(t); fund_return = NAV/ref - 1.
    Diagnostics are read-only all the way down (contract §0.5): nested records (deep_leg,
        clock, book_path, leg_greeks) are MappingProxyType, sequences tuples.

Units
    Strikes, spots, values, sleeve, NAV per share: currency per share (per reference share).
    *_usd: USD for the whole structure (N applied). Caps, distances and returns: decimal (0.157 =
    15.7%). T, t: ACT/365F years; rates continuous decimals. Raw Greeks per share in the engine's
    vega_kind (``dlab.core.result.GREEK_UNITS``; Heston vega per 1.00 sqrt(v0), ERRATA HP-28);
    dollar Greeks per ``dlab.greeks.units.display_units`` (ERRATA DO-22 keys: delta_dollars,
    gamma_pnl_1pct, cash_gamma_1pct, vega, theta, rho, rho_b, epsilon; never gamma_usd).
Measures (contract §0.5)
    MarkResult and MarkCurve mix labels (``measures``, no ``measure``): package / leg / Greek
    values -> (pricer measure,): "Q" for BS marks, lattice and PDE, "Q-model:merton",
    "Q-model:heston"; cash sleeve -> ("traded",); NAV and fund return -> (pricer measure,
    "traded"). PayoffProfile: nav_T, fund_return, plateaus, bounds -> ("Q-model-free", "traded")
    (contractual payoff plus cash; no model); sleeve_T -> ("traded",). Input grids (S_T, spots)
    and the outcome ratios carry units only. P is never involved.

Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §3.3 (NAV), §3.5, §3.6, §5.2 mark.py, §5.4, §6.2, §9
    items 5, 6, 7, 9; specs/COMPONENT_CATALOG.md DO.C09, DO.C10, DO.C13; IMPLEMENTATION_PLAN §3
    card ``structures.mark`` ("DO-2 bounds" = DO-04), owner decisions D6, D7; Phase 4 interface
    contract §7, §0.3 (S1-S5, S7-S9), §0.5, §2.3; ERRATA DO-04, DO-05, DO-07, DO-12, DO-17, DO-18,
    DO-19, DO-22, DO-23, DO-26 and the DO reader flags (inception identity; F5 mixes tickets).

Limitations
    * ``mark_structure`` takes a pricer object (spot, r, q, T and marks live on it), not the
      spec's ``(valuation | T, spot, r, q, marks)``, and defaults to greeks=False (the AGENTS
      opt-in rule; SPEC §5.2 says greeks=True; contract §15 #10).
    * The sleeve rate is one constant over [0, t] (the structure's sleeve_rate, else the pricing
      rate of the call; contract §15 #3); the expense drag is a continuous rate on the sleeve
      only (§15 #4). No fees, shares outstanding or fund-level accruals (contract §14).
    * The deep leg's blotter IV is None under every engine (S7): its value is carry-driven.
    * ``mark_curve`` runs the S5 deep-leg check at the base spot BEFORE any pricing, but its
      frozen signature has no on_deep_leg (an owner question, contract §15 #5). It therefore
      refuses the failure kinds that mean the ENGINE is wrong (``ENGINE_ERROR_KINDS``:
      "vs_reference", "arbitrage"; DeepLegError, as ``mark_structure``'s default does) and
      records "negligibility" (a positive model residual that may be genuine fat-tail put value)
      as on_deep_leg="flag" would: ``deep_leg_ok`` False and ``diagnostics["deep_leg"]``. It
      re-prices at fixed sigma_i (sticky strike) and fixed r, q, T: no smile dynamics, no carry
      along the curve.
    * ``payoff_profile`` is the contractual European payoff at the expiry instant (FLEX AM / PM
      settlement unstated, contract §15 #9) with continuous-rate sleeve accrual; no dividends.
    * Measured cost (numpy 2.x, F5 clock, Ticket B): mark_structure about 4-8 ms with BS marks
      (7 ms with Greeks) and 20-30 ms with lattice, PDE or Heston pricers. ``mark_curve`` is one
      vectorised call for BS marks (301 spots about 6 ms), but every other engine costs one
      engine solve per (leg, spot) through the Phase 3 Book path, i.e. one tree or one PDE grid
      per point: 301 spots take about 5.0 s (CRR-801), 5.3 s (LR-801), 5.9 s (FDM 301 x 200),
      2.9 s (Heston, adaptive quadrature) and 0.7 s (Merton series). For figure grids use BS
      marks or a few tens of spots with lattice, PDE and Heston pricers.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from ..attribution.events import option_payoff
from ..core.result import GREEK_FIELDS, validate_measure
from ..exposure.pricing import price_positions
from ..greeks.units import ConventionSet
from ._schema import (
    CLOCKS,
    CONTRACT_MULTIPLIER,
    EMPTY,
    ON_DEEP_LEG,
    PRICER_KINDS,
    SLEEVE_RATE_SOURCES,
    UNITS,
    VOL_MOVE,
    DeepLegError,
)
from .bridge import price_structure, structure_book, structure_policy
from .definitions import MarkResult, SetStructure
from .pricing import PackagePricer, deep_leg_check

__all__ = ["mark_structure", "payoff_profile", "mark_curve", "PayoffProfile", "MarkCurve"]

_ORDERS = (1, 2, 3)
_MODEL_FREE = "Q-model-free"
_TRADED = "traded"
_LABELS = ("measure", "model_id", "vega_kind", "vol_basis")
_OUTCOME_KEYS = ("cap_remaining_vs_spot", "cap_vs_level", "cap_vs_reference",
                 "buffer_start_distance", "buffer_end_distance", "spot_vs_reference",
                 "spot_vs_level", "T_remaining")
#: where the pricing spot sits against the kinks (diagnostics["outcome_region"])
OUTCOME_REGIONS = ("below_deep", "below_buffer_end", "buffer", "participation", "capped")
#: S5 failure kinds that mean the ENGINE is wrong (ERRATA DO-26): "vs_reference" (a bs_iv
#: engine off its exact BS reference) and "arbitrage" (a model engine below the forward
#: intrinsic, DO-01). Paths without an on_deep_leg argument (``mark_curve``,
#: ``scenarios.structure_scenario_grid``) refuse these and record only "negligibility".
ENGINE_ERROR_KINDS: tuple[str, ...] = ("vs_reference", "arbitrage")


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _finite(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False) -> float:
    """A finite real input as a Python float; bools, NaN, +/-inf and non-numbers raise."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer,
                                                               np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are not valid inputs), got {v!r}")
    if lo is not None and not (v > lo if lo_open else v >= lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _require_structure(structure: Any) -> None:
    if not isinstance(structure, SetStructure):
        raise ValueError(f"structure must be a dlab.structures SetStructure (dollar strikes; solve "
                         f"a BufferCapTerms with solve_plug first), got {type(structure).__name__}")


def _require_pricer(pricer: Any) -> tuple[float, float, float, float]:
    """The PackagePricer protocol and its market (spot finite > 0; r, q finite; T finite >= 0)."""
    if not isinstance(pricer, PackagePricer):
        raise ValueError(f"pricer must satisfy the PackagePricer protocol (name, kind, spot, r, "
                         f"q, T, labels, has_marks, deep_leg_tol, price, leg_sigma, pricer_spec, "
                         f"with_market), got {_short(pricer)}")
    if pricer.kind not in PRICER_KINDS:
        raise ValueError(f"pricer.kind must be one of {PRICER_KINDS}, got {_short(pricer.kind)}")
    return (_finite(pricer.spot, "pricer.spot", lo=0.0, lo_open=True),
            _finite(pricer.r, "pricer.r"), _finite(pricer.q, "pricer.q"),
            _finite(pricer.T, "pricer.T (years)", lo=0.0))


def _options(greeks: Any, order: Any, conventions: Any, on_deep_leg: Any) -> tuple[bool, int]:
    if not isinstance(greeks, (bool, np.bool_)):
        raise ValueError(f"greeks must be a bool (opt-in Greeks, default False), got "
                         f"{_short(greeks)}")
    if isinstance(order, (bool, np.bool_)) or not isinstance(order, (int, np.integer)) \
            or int(order) not in _ORDERS:
        raise ValueError(f"order must be one of {_ORDERS}, got {_short(order)}")
    if int(order) > 1 and not greeks:
        raise ValueError("order > 1 selects higher-order Greeks and needs greeks=True")
    if not isinstance(conventions, ConventionSet):
        raise ValueError(f"conventions must be a dlab.greeks.units.ConventionSet, got "
                         f"{_short(conventions)}")
    if not (isinstance(on_deep_leg, str) and on_deep_leg in ON_DEEP_LEG):
        raise ValueError(f"on_deep_leg must be one of {ON_DEEP_LEG}, got {_short(on_deep_leg)}")
    return bool(greeks), int(order)


def _grid(x: Any, name: str, *, positive: bool) -> np.ndarray:
    """A scalar or one-dimensional, non-empty grid as a float64 (n,) copy. +/-inf, bools, strings,
    None and values below the domain (<= 0 when ``positive``, else < 0) raise naming ``name``;
    NaN propagates cell by cell (contract §0.2: grids are exempt from the NaN rule)."""
    if x is None:
        raise ValueError(f"{name} is required (a scalar or one-dimensional array)")
    try:
        raw = x if isinstance(x, np.ndarray) else np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a scalar or a rectangular one-dimensional array of "
                         f"floats, got {_short(x)}") from None
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must be real-numeric, got booleans {_short(x)}")
    a = as_float_array(x, name)
    if a.ndim > 1:
        raise ValueError(f"{name} must be a scalar or one-dimensional, got shape {a.shape}")
    a = np.array(a, dtype=np.float64).reshape(-1)
    if a.size == 0:
        raise ValueError(f"{name} must hold at least one value")
    if np.any(np.isinf(a)):
        raise ValueError(f"{name} must be finite (+/-inf is not a valid input; NaN marks a "
                         "missing cell)")
    with np.errstate(invalid="ignore"):
        bad = (a <= 0.0) if positive else (a < 0.0)
    if np.any(bad):
        raise ValueError(f"{name} must be {'> 0' if positive else '>= 0'} (currency per share), "
                         f"got min {float(np.nanmin(a))!r}")
    return a


def _read_only(a: Any, name: str, shape: tuple[int, ...] | None = None) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    if shape is not None and out.shape != shape:
        raise ValueError(f"{name} must have shape {shape}, got {out.shape}")
    out.flags.writeable = False
    return out


def _label(x: Any, name: str) -> str:
    if not (isinstance(x, str) and x.strip()):
        raise ValueError(f"{name} must be a non-empty string, got {_short(x)}")
    return x


def _no_p(label: Any, name: str) -> str:
    try:
        lab = validate_measure(label)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None
    if lab.startswith("P"):
        raise ValueError(f"{name} must not be a P label (structures values are Q, Q-model-free or "
                         f"traded; contract §0.5), got {lab!r}")
    return lab


def _freeze_measures(m: Any, cls: str, names: set[str]) -> Mapping[str, tuple[str, ...]]:
    if not isinstance(m, Mapping) or not m:
        raise ValueError(f"{cls}.measures must be a non-empty mapping field -> labels")
    out: dict[str, tuple[str, ...]] = {}
    for k, labels in m.items():
        if not (isinstance(k, str) and k.split(".", 1)[0] in names):
            raise ValueError(f"{cls}.measures key {k!r} does not name a field")
        if not (isinstance(labels, tuple) and labels):
            raise ValueError(f"{cls}.measures[{k!r}] must be a non-empty tuple of labels")
        out[k] = tuple(_no_p(x, f"{cls}.measures[{k!r}]") for x in labels)
    return MappingProxyType(out)


def _float_map(m: Any, name: str) -> Mapping[str, float]:
    if not isinstance(m, Mapping):
        raise ValueError(f"{name} must be a mapping of numbers")
    return MappingProxyType({str(k): float(v) for k, v in m.items()})


def _str_map(m: Any, name: str) -> Mapping[str, str]:
    if not isinstance(m, Mapping):
        raise ValueError(f"{name} must be a mapping key -> unit text")
    return MappingProxyType({str(k): str(v) for k, v in m.items()})


def _frozen(x: Any) -> Any:
    """A read-only deep copy of a diagnostic record (contract §0.5: every Mapping a read-only
    copy, every array a read-only copy): mappings -> MappingProxyType, lists and tuples ->
    tuples (named tuples keep their type), sets -> frozensets, ndarrays -> read-only copies;
    other values are returned unchanged."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _frozen(v) for k, v in x.items()})
    if isinstance(x, tuple) and hasattr(x, "_fields"):
        return type(x)(*(_frozen(v) for v in x))
    if isinstance(x, (list, tuple)):
        return tuple(_frozen(v) for v in x)
    if isinstance(x, (set, frozenset)):
        return frozenset(x)
    if isinstance(x, np.ndarray):
        out = np.array(x, copy=True)
        out.flags.writeable = False
        return out
    return x


def _refuse_engine_errors(check: Any, pricer: Any) -> None:
    """Raise DeepLegError when the S5 check failed with an engine-error kind
    (``ENGINE_ERROR_KINDS``); a passed check and "negligibility" return (the caller records)."""
    if not check.ok and check.kind in ENGINE_ERROR_KINDS:
        raise DeepLegError(kind=check.kind, check=check.as_dict(), pricer=pricer.name)


# --------------------------------------------------------------------------------------------- #
# shared pieces
# --------------------------------------------------------------------------------------------- #
def _strikes(structure: SetStructure) -> tuple[float, float, float, float]:
    """(K_d, K_a, K_b, K_c): the four strikes in role order."""
    K = structure.strikes
    return float(K[0]), float(K[1]), float(K[2]), float(K[3])


def _outcome(structure: SetStructure, spot: float, T_remaining: float) -> dict[str, float]:
    K_d, K_a, K_b, K_c = _strikes(structure)
    L, ref = float(structure.level), float(structure.reference)
    return {
        "cap_remaining_vs_spot": K_c / spot - 1.0,
        "cap_vs_level": K_c / L - 1.0,
        "cap_vs_reference": K_c / ref - 1.0,
        "buffer_start_distance": K_a / spot - 1.0,
        "buffer_end_distance": K_b / spot - 1.0,
        "spot_vs_reference": spot / ref - 1.0,
        "spot_vs_level": spot / L - 1.0,
        "T_remaining": float(T_remaining),
    }


def _region(structure: SetStructure, spot: float) -> str:
    K_d, K_a, K_b, K_c = _strikes(structure)
    if spot < K_d:
        return "below_deep"
    if spot < K_b:
        return "below_buffer_end"
    if spot <= K_a:
        return "buffer"
    if spot < K_c:
        return "participation"
    return "capped"


def _leg_greeks(prices: Any) -> dict[str, tuple[float, ...]] | None:
    """Unsigned per-leg raw Greeks per share in role order (fields the engine computed, plus
    rho_b), or None without Greeks."""
    g = prices.greeks
    if g is None:
        return None
    out: dict[str, tuple[float, ...]] = {}
    for f in GREEK_FIELDS:
        v = getattr(g, f)
        if v is not None:
            out[f] = tuple(float(x) for x in np.asarray(v, dtype=np.float64).reshape(-1))
    rb = g.extras.get("rho_b")
    if rb is not None:
        out["rho_b"] = tuple(float(x) for x in np.asarray(rb, dtype=np.float64).reshape(-1))
    return out


def _leg_sigmas(structure: SetStructure, pricer: Any) -> np.ndarray:
    """(4,) sigma per leg: pricer.leg_sigma(K_i, role=role_i) (NaN for model parameters)."""
    out = np.empty(4)
    for i, leg in enumerate(structure.legs):
        v = np.asarray(pricer.leg_sigma(leg.strike, role=leg.role), dtype=np.float64)
        if v.size != 1:
            raise ValueError(f"pricer.leg_sigma({leg.strike!r}) must return one sigma for a "
                             f"scalar strike (R1), got shape {v.shape}")
        out[i] = float(v.reshape(-1)[0])
    return out


def _check_labels(prices: Any, pricer: Any) -> None:
    """price_positions must report the pricer's own labels for its spec (contract §5.1)."""
    for name in _LABELS:
        got = sorted(set(np.asarray(getattr(prices, name)).reshape(-1).tolist()))
        if got != [getattr(pricer, name)]:
            raise ValueError(f"price_positions reported {name} {got} for pricer {pricer.name!r} "
                             f"whose {name} is {getattr(pricer, name)!r} (contract §5.1)")


def _clock_dict(clock: Any) -> dict[str, Any]:
    return {"t_elapsed": clock.t_elapsed, "T_remaining": clock.T_remaining,
            "T_term": clock.T_term, "as_of": clock.as_of, "valuation": clock.valuation,
            "clock": clock.clock}


# --------------------------------------------------------------------------------------------- #
# mark_structure
# --------------------------------------------------------------------------------------------- #
def mark_structure(structure: SetStructure, pricer: PackagePricer, *, valuation: Any = None,
                   t_elapsed: Any = None, greeks: bool = False, order: int = 1,
                   conventions: ConventionSet = ConventionSet(),  # noqa: B008 (frozen value)
                   on_deep_leg: str = "raise") -> MarkResult:
    """Mark a set structure with one pricer at one point in time (module docstring, steps 1-6).

    Parameters
        structure    SetStructure (four dollar legs; reference, multiplier, contracts, dates)
        pricer       a PackagePricer whose T is the remaining term at the valuation (S3) and
                     whose spot, r, q are the mark's market (S1: the spot is never the
                     reference by default)
        valuation    date or UTC instant (a date gets 20:00Z, S4); and/or
        t_elapsed    years since the trade instant (ACT/365F); with both they must agree
        greeks       opt-in raw package Greeks and dollar Greeks (S8; default False)
        order        Greek order passed to ``price_positions`` (needs greeks=True above 1)
        conventions  display conventions of the dollar Greeks (``dlab.greeks.units``)
        on_deep_leg  "raise" (DeepLegError on a failed S5 check) or "flag" (record, continue)
    Returns a MarkResult (blotter, package value, options NAV, sleeve, fund NAV, outcome, opt-in
    Greeks, deep_leg_ok, measures, units, diagnostics incl. "deep_leg", "outcome_region",
    "leg_greeks" (unsigned per-leg raw Greeks per share in role order, None without Greeks)).
    Raises ValueError (invalid input), ClockError (S3), DeepLegError (S5 with on_deep_leg
    "raise").
    """
    _require_structure(structure)
    greeks, order = _options(greeks, order, conventions, on_deep_leg)
    S, r, q, T = _require_pricer(pricer)
    clock = structure.resolve_clock(T, valuation=valuation, t_elapsed=t_elapsed)

    check = deep_leg_check(pricer, float(structure.strikes[0]), role="deep")
    check_dict = check.as_dict()
    if not check.ok and on_deep_leg == "raise":
        raise DeepLegError(kind=check.kind, check=check_dict, pricer=pricer.name)

    sp = price_structure(structure, pricer, as_of=clock.as_of, greeks=greeks, order=order,
                         conventions=conventions)
    sleeve, r_s, source = structure.sleeve_at(clock.t_elapsed, pricing_rate=r)
    n = structure.contracts * CONTRACT_MULTIPLIER
    package = float(sp.package_value)
    options_usd = package * n
    sleeve_usd = float(sleeve) * n
    pm = sp.measure
    measures: dict[str, tuple[str, ...]] = {
        "package_value_share": (pm,), "options_nav_usd": (pm,), "blotter": (pm,),
        "sleeve_per_share": (_TRADED,), "cash_sleeve_usd": (_TRADED,),
        "fund_nav_per_ref_share": (pm, _TRADED), "fund_nav_usd": (pm, _TRADED),
    }
    if sp.package_greeks is not None:
        measures["greeks"] = (pm,)
    if sp.dollar_greeks is not None:
        measures["dollar_greeks"] = (pm,)
    marks = getattr(pricer, "marks", None)
    diagnostics: dict[str, Any] = {
        "deep_leg": check_dict, "on_deep_leg": on_deep_leg,
        "clock": _clock_dict(clock),
        "pricer_name": pricer.name, "pricer_kind": pricer.kind,
        "marks_name": getattr(marks, "name", None),
        "spot": S, "reference": float(structure.reference),
        "strike_setting_level": float(structure.level),
        "level_source": ("strike_setting_level" if structure.strike_setting_level is not None
                         else "reference"),
        "contracts_x_multiplier": n,
        "outcome_region": _region(structure, S),
        "leg_values": tuple(float(v) for v in sp.values),
        "leg_greeks": _leg_greeks(sp.prices),
        "missing_dollar_keys": tuple(sp.diagnostics.get("missing_dollar_keys", ())),
        "dropped_extras": tuple(sp.diagnostics.get("dropped_extras", ())),
        "n_engine_errors": sp.diagnostics.get("n_engine_errors", 0),
        "book_path": dict(sp.diagnostics),
    }
    units = {"deep_leg_ok": "bool: the S5 deep-leg check passed (False only under "
                            "on_deep_leg='flag'; ERRATA DO-26)"}
    return MarkResult(
        structure=structure, valuation=clock.valuation, as_of=clock.as_of, T_years=T,
        t_elapsed=clock.t_elapsed, clock=clock.clock, deep_leg_ok=bool(check.ok),
        blotter=sp.blotter, package_value_share=package, options_nav_usd=options_usd,
        sleeve_per_share=float(sleeve), cash_sleeve_usd=sleeve_usd,
        fund_nav_per_ref_share=package + float(sleeve), fund_nav_usd=options_usd + sleeve_usd,
        sleeve_rate=r_s, sleeve_rate_source=source, expense_rate=float(structure.expense_rate),
        greeks=sp.package_greeks, dollar_greeks=sp.dollar_greeks, exposure=sp.exposure,
        outcome=_outcome(structure, S, clock.T_remaining), spot=S, r=r, q=q,
        pricer_name=pricer.name, pricer_kind=pricer.kind, model_id=sp.model_id,
        vega_kind=sp.vega_kind, vol_basis=sp.vol_basis, measures=measures, units=units,
        diagnostics=_frozen(diagnostics))


# --------------------------------------------------------------------------------------------- #
# payoff_profile
# --------------------------------------------------------------------------------------------- #
_PAYOFF_FLOATS = ("sleeve_T", "sleeve_rate", "expense_rate", "T_term")
_PAYOFF_SERIES = ("S_T", "spot_return", "nav_T", "fund_return")


@dataclass(frozen=True, kw_only=True, eq=False)
class PayoffProfile:
    """Expiry payoff of a set structure (``payoff_profile``): the contractual payoff
    ("Q-model-free") plus the cash sleeve accrued to expiry ("traded"); no model.

    S_T (n,) expiry spots and spot_return = S_T/ref - 1; nav_T (n,) per reference share and
    fund_return = nav_T/ref - 1; sleeve_T, sleeve_rate (r_s), sleeve_rate_source, expense_rate,
    T_term (years), clock ("dates" | "term_years"); plateaus {"upside", "buffer",
    "shift_below_buffer_end"} and bounds {"lower", "upper"} (fund return over S_T >= K_b), decimal
    (ERRATA DO-04 corrected, D7); kinks (K_d, K_b, K_a, K_c); measures (mixed, contract §0.5);
    note; units. Arrays are read-only copies, mappings read-only; eq=False."""

    S_T: np.ndarray
    spot_return: np.ndarray
    nav_T: np.ndarray
    fund_return: np.ndarray
    sleeve_T: float
    sleeve_rate: float
    sleeve_rate_source: str
    expense_rate: float
    T_term: float
    clock: str
    plateaus: Mapping[str, float]
    bounds: Mapping[str, float]
    kinks: np.ndarray
    measures: Mapping[str, tuple[str, ...]]
    note: str
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        put = object.__setattr__
        S_T = _read_only(self.S_T, "PayoffProfile.S_T")
        if S_T.ndim != 1 or S_T.size == 0:
            raise ValueError(f"PayoffProfile.S_T must be a non-empty (n,) array, got {S_T.shape}")
        put(self, "S_T", S_T)
        for f in _PAYOFF_SERIES[1:]:
            put(self, f, _read_only(getattr(self, f), f"PayoffProfile.{f}", S_T.shape))
        put(self, "kinks", _read_only(self.kinks, "PayoffProfile.kinks", (4,)))
        for f in _PAYOFF_FLOATS:
            put(self, f, _finite(getattr(self, f), f"PayoffProfile.{f}"))
        if self.sleeve_rate_source not in SLEEVE_RATE_SOURCES:
            raise ValueError(f"PayoffProfile.sleeve_rate_source must be one of "
                             f"{SLEEVE_RATE_SOURCES}, got {_short(self.sleeve_rate_source)}")
        if self.clock not in CLOCKS:
            raise ValueError(f"PayoffProfile.clock must be one of {CLOCKS}, got "
                             f"{_short(self.clock)}")
        put(self, "plateaus", _float_map(self.plateaus, "PayoffProfile.plateaus"))
        put(self, "bounds", _float_map(self.bounds, "PayoffProfile.bounds"))
        names = {f for f in self.__dataclass_fields__}
        put(self, "measures", _freeze_measures(self.measures, "PayoffProfile", names))
        put(self, "note", _label(self.note, "PayoffProfile.note"))
        put(self, "units", _str_map(self.units, "PayoffProfile.units"))


def payoff_profile(structure: SetStructure, *, S_T: Any, pricing_rate: float | None = None
                   ) -> PayoffProfile:
    """The expiry payoff profile of ``structure`` on the expiry-spot grid ``S_T`` (module
    docstring): nav_T = sum_i side_i option_payoff(right_i, K_i, S_T) + sleeve_T per reference
    share, with sleeve_T = structure.sleeve_at(T_term, pricing_rate) (r_s = sleeve_rate, else
    ``pricing_rate``; one of them is required), and the DO-04 / D7 plateaus and bounds.

    ``S_T`` is a scalar or one-dimensional grid (currency per share, >= 0; a scalar gives one
    point; NaN propagates cell by cell; +/-inf raises). ``pricing_rate`` (continuous decimal) is
    validated whenever given, even if the structure's sleeve_rate takes precedence."""
    _require_structure(structure)
    if pricing_rate is not None:
        pricing_rate = _finite(pricing_rate, "pricing_rate")
    elif structure.sleeve_rate is None:
        raise ValueError("payoff_profile needs pricing_rate when the structure has no sleeve_rate "
                         "(D7: the sleeve accrues at sleeve_rate, else at the pricing rate)")
    ST = _grid(S_T, "S_T", positive=False)
    T_term, clock = structure.term()
    sleeve_T, r_s, source = structure.sleeve_at(T_term, pricing_rate=pricing_rate)
    sleeve_T = float(sleeve_T)
    nav = np.zeros(ST.shape)
    for leg in structure.legs:                         # role order (deep, a, b, cap), then cash
        nav = nav + leg.side * option_payoff(leg.right, leg.strike, ST)
    nav = nav + sleeve_T
    ref = float(structure.reference)
    K_d, K_a, K_b, K_c = _strikes(structure)
    upside = (K_c - K_d + sleeve_T) / ref - 1.0
    buffer = (K_a - K_d + sleeve_T) / ref - 1.0
    shift = (K_a - K_b - K_d + sleeve_T) / ref
    plateaus = {"upside": upside, "buffer": buffer, "shift_below_buffer_end": shift}
    bounds = {"lower": buffer, "upper": upside}
    both = (_MODEL_FREE, _TRADED)
    measures = {"nav_T": both, "fund_return": both, "plateaus": both, "bounds": both,
                "sleeve_T": (_TRADED,)}
    note = (f"Contractual expiry payoff (Q-model-free) of the four legs plus the cash sleeve "
            f"(traded) accrued at r_s = {r_s:g} ({source}) net of e = {structure.expense_rate:g} "
            f"over T_term = {T_term:.10g} years ({clock}); returns vs the reference {ref:g}. "
            "Plateaus and bounds per ERRATA DO-04 / DO-19 under D7: the upper bound is "
            "cap_vs_reference + (1 - m) e^{(r_s - e) T} - K_d/ref, not cap + (1 - m).")
    ret = UNITS["return"]
    units = {
        "S_T": f"{UNITS['spot']}: expiry spot (input grid)",
        "spot_return": f"{ret}: S_T/ref - 1 (input grid)",
        "nav_T": f"{UNITS['nav']}: sum of side x payoff + sleeve_T",
        "fund_return": f"{ret}: nav_T/ref - 1",
        "sleeve_T": f"{UNITS['sleeve']}: (1 - m) ref e^((r_s - e) T_term) (D7)",
        "sleeve_rate": f"{UNITS['rate']}: r_s of the sleeve (D7)",
        "expense_rate": f"{UNITS['rate']}: continuous drag on the sleeve (D7)",
        "T_term": f"{UNITS['T']}: trade to expiry",
        "plateaus": f"{ret}: expiry fund-return plateaus (ERRATA DO-04, D7)",
        "plateaus.upside": f"{ret}: (K_c - K_d + sleeve_T)/ref - 1 (S_T >= K_c)",
        "plateaus.buffer": f"{ret}: (K_a - K_d + sleeve_T)/ref - 1 (K_b <= S_T <= K_a)",
        "plateaus.shift_below_buffer_end": (f"{ret}: (K_a - K_b - K_d + sleeve_T)/ref, the shift "
                                            "of the 1:1 leg below K_b"),
        "bounds": f"{ret}: fund-return bounds over S_T >= K_b (ERRATA DO-04)",
        "bounds.lower": f"{ret}: nav_T(K_b)/ref - 1 (= the buffer plateau)",
        "bounds.upper": f"{ret}: cap_vs_reference + (1 - m) e^((r_s - e) T) - K_d/ref",
        "kinks": f"{UNITS['strike']}: (K_d, K_b, K_a, K_c)",
    }
    return PayoffProfile(
        S_T=ST, spot_return=ST / ref - 1.0, nav_T=nav, fund_return=nav / ref - 1.0,
        sleeve_T=sleeve_T, sleeve_rate=r_s, sleeve_rate_source=source,
        expense_rate=float(structure.expense_rate), T_term=T_term, clock=clock,
        plateaus=plateaus, bounds=bounds, kinks=(K_d, K_b, K_a, K_c), measures=measures,
        note=note, units=units)


# --------------------------------------------------------------------------------------------- #
# mark_curve
# --------------------------------------------------------------------------------------------- #
_CURVE_SERIES = ("spots", "package_value", "fund_nav_per_ref_share", "fund_return")
_CURVE_FLOATS = ("sleeve_per_share", "sleeve_rate", "expense_rate", "T_years", "t_elapsed")


@dataclass(frozen=True, kw_only=True, eq=False)
class MarkCurve:
    """The current mark over a spot grid at one clock (``mark_curve``): spots (n,), package_value
    (n,) per share, fund_nav_per_ref_share (n,) = package + sleeve, fund_return (n,) = NAV/ref - 1,
    the sleeve (per share, rate, source, expense rate), leg_sigmas (4,) frozen (sticky strike;
    NaN for model parameters), T_years (remaining), t_elapsed, as_of, valuation (or None), clock,
    deep_leg_ok (S5 at the base spot: False only for a recorded "negligibility"; engine-error
    kinds raise in ``mark_curve``), the pricer's name, kind and labels,
    measures (mixed, contract §0.5), units, diagnostics, vol_move "sticky_strike". Arrays are
    read-only copies, mappings read-only; eq=False."""

    spots: np.ndarray
    package_value: np.ndarray
    fund_nav_per_ref_share: np.ndarray
    fund_return: np.ndarray
    sleeve_per_share: float
    sleeve_rate: float
    sleeve_rate_source: str
    expense_rate: float
    leg_sigmas: np.ndarray
    T_years: float
    t_elapsed: float
    as_of: np.datetime64
    valuation: np.datetime64 | None
    clock: str
    deep_leg_ok: bool
    pricer_name: str
    pricer_kind: str
    model_id: str
    vega_kind: str
    vol_basis: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)
    vol_move: str = VOL_MOVE

    def __post_init__(self) -> None:
        put = object.__setattr__
        spots = _read_only(self.spots, "MarkCurve.spots")
        if spots.ndim != 1 or spots.size == 0:
            raise ValueError(f"MarkCurve.spots must be a non-empty (n,) array, got {spots.shape}")
        put(self, "spots", spots)
        for f in _CURVE_SERIES[1:]:
            put(self, f, _read_only(getattr(self, f), f"MarkCurve.{f}", spots.shape))
        put(self, "leg_sigmas", _read_only(self.leg_sigmas, "MarkCurve.leg_sigmas", (4,)))
        for f in _CURVE_FLOATS:
            put(self, f, _finite(getattr(self, f), f"MarkCurve.{f}"))
        if self.sleeve_rate_source not in SLEEVE_RATE_SOURCES:
            raise ValueError(f"MarkCurve.sleeve_rate_source must be one of "
                             f"{SLEEVE_RATE_SOURCES}, got {_short(self.sleeve_rate_source)}")
        if not isinstance(self.as_of, np.datetime64):
            raise ValueError(f"MarkCurve.as_of must be a datetime64 instant, got "
                             f"{_short(self.as_of)}")
        if self.valuation is not None and not isinstance(self.valuation, np.datetime64):
            raise ValueError(f"MarkCurve.valuation must be a datetime64 instant or None, got "
                             f"{_short(self.valuation)}")
        if self.clock not in CLOCKS:
            raise ValueError(f"MarkCurve.clock must be one of {CLOCKS}, got {_short(self.clock)}")
        if not isinstance(self.deep_leg_ok, (bool, np.bool_)):
            raise ValueError(f"MarkCurve.deep_leg_ok must be a bool, got "
                             f"{_short(self.deep_leg_ok)}")
        put(self, "deep_leg_ok", bool(self.deep_leg_ok))
        if self.pricer_kind not in PRICER_KINDS:
            raise ValueError(f"MarkCurve.pricer_kind must be one of {PRICER_KINDS}")
        for f in ("pricer_name", "model_id", "vega_kind", "vol_basis"):
            put(self, f, _label(getattr(self, f), f"MarkCurve.{f}"))
        if self.vol_move != VOL_MOVE:
            raise ValueError(f"MarkCurve.vol_move must be {VOL_MOVE!r} (S9), got "
                             f"{_short(self.vol_move)}")
        names = {f for f in self.__dataclass_fields__}
        put(self, "measures", _freeze_measures(self.measures, "MarkCurve", names))
        put(self, "units", _str_map(self.units, "MarkCurve.units"))
        if not isinstance(self.diagnostics, Mapping):
            raise ValueError("MarkCurve.diagnostics must be a mapping")
        put(self, "diagnostics", _frozen(self.diagnostics))


def mark_curve(structure: SetStructure, pricer: PackagePricer, *, spots: Any,
               valuation: Any = None, t_elapsed: Any = None) -> MarkCurve:
    """The structure's mark over a grid of pricing spots at one clock (module docstring): one
    ``price_positions`` call with S of shape (n, 1) against the four Book rows, sigma_i frozen at
    ``pricer.leg_sigma(K_i, role_i)`` (sticky strike, forward frozen), remaining T = pricer.T;
    fund NAV = package + sleeve(t); returns vs the reference.

    ``spots`` is a scalar or one-dimensional grid (currency per share, > 0; NaN propagates cell by
    cell). The clock follows ``mark_structure`` (S3; ClockError on failure). The S5 deep-leg check
    runs at the pricer's spot before any pricing. There is no on_deep_leg (frozen signature):
    the engine-error kinds "vs_reference" and "arbitrage" raise DeepLegError (as
    ``mark_structure``'s default does); "negligibility" (possibly genuine model put value) is
    recorded with ``deep_leg_ok`` False, as on_deep_leg="flag" would."""
    _require_structure(structure)
    S, r, q, T = _require_pricer(pricer)
    grid = _grid(spots, "spots", positive=True)
    clock = structure.resolve_clock(T, valuation=valuation, t_elapsed=t_elapsed)
    check = deep_leg_check(pricer, float(structure.strikes[0]), role="deep")
    _refuse_engine_errors(check, pricer)
    book = structure_book(structure, as_of=clock.as_of, T=T)
    sigmas = _leg_sigmas(structure, pricer)
    prices = price_positions(book, S=grid[:, None], tau=T, r=r, sigma=sigmas, q=q,
                             policy=structure_policy(pricer))
    _check_labels(prices, pricer)
    V = np.asarray(prices.value, dtype=np.float64).reshape(grid.size, 4)
    sd = structure.sides.astype(np.float64)
    package = ((sd[0] * V[:, 0] + sd[1] * V[:, 1]) + sd[2] * V[:, 2]) + sd[3] * V[:, 3]
    sleeve, r_s, source = structure.sleeve_at(clock.t_elapsed, pricing_rate=r)
    sleeve = float(sleeve)
    ref = float(structure.reference)
    nav = package + sleeve
    pm = str(pricer.measure)
    measures = {"package_value": (pm,), "fund_nav_per_ref_share": (pm, _TRADED),
                "fund_return": (pm, _TRADED), "sleeve_per_share": (_TRADED,)}
    units = {
        "spots": f"{UNITS['spot']}: pricing spots (input grid)",
        "package_value": f"{UNITS['price']}: sum of side x leg value at each spot",
        "fund_nav_per_ref_share": f"{UNITS['nav']}: package + sleeve",
        "fund_return": f"{UNITS['return']}: NAV/ref - 1",
        "sleeve_per_share": f"{UNITS['sleeve']}: (1 - m) ref e^((r_s - e) t) (D7)",
        "sleeve_rate": f"{UNITS['rate']}: r_s of the sleeve (D7)",
        "expense_rate": f"{UNITS['rate']}: continuous drag on the sleeve (D7)",
        "leg_sigmas": (f"{UNITS['vol']}: sigma per leg in role order, frozen at the base marks "
                       "(sticky strike); NaN for model-parameter pricers"),
        "T_years": f"{UNITS['T']}: remaining term (the pricer's T)",
        "t_elapsed": UNITS["t_elapsed"],
        "as_of": "UTC instant (datetime64[us])",
        "valuation": "UTC instant (datetime64[us]) or None",
        "deep_leg_ok": ("bool: the S5 deep-leg check at the pricer's spot (False only for a "
                        "recorded 'negligibility'; engine-error kinds raise; ERRATA DO-26)"),
    }
    flags = np.asarray(prices.flags["engine_error"], dtype=bool)
    diagnostics = {
        "deep_leg": check.as_dict(), "clock": _clock_dict(clock),
        "pricer_name": pricer.name, "pricer_kind": pricer.kind,
        "marks_name": getattr(getattr(pricer, "marks", None), "name", None),
        "spot": S, "reference": ref, "strike_setting_level": float(structure.level),
        "n_spots": int(grid.size), "n_engine_errors": int(np.count_nonzero(flags)),
        "engine_errors": list(prices.diagnostics.get("engine_errors", [])),
        "forward": "frozen (sigma_i fixed at the base marks; S9, ERRATA DO-17)",
        "book_as_of": book.as_of[0],
    }
    return MarkCurve(
        spots=grid, package_value=package, fund_nav_per_ref_share=nav,
        fund_return=nav / ref - 1.0, sleeve_per_share=sleeve, sleeve_rate=r_s,
        sleeve_rate_source=source, expense_rate=float(structure.expense_rate),
        leg_sigmas=sigmas, T_years=T, t_elapsed=clock.t_elapsed, as_of=clock.as_of,
        valuation=clock.valuation, clock=clock.clock, deep_leg_ok=bool(check.ok),
        pricer_name=pricer.name, pricer_kind=pricer.kind, model_id=str(pricer.model_id),
        vega_kind=str(pricer.vega_kind), vol_basis=str(pricer.vol_basis), measures=measures,
        units=units, diagnostics=diagnostics)
