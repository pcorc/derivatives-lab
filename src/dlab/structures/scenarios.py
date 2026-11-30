"""Spot x vol scenario P&L grid of a defined-outcome structure (SPEC §4 T3), on the Phase 3 grid.

Purpose [X]
    ``structure_scenario_grid`` revalues the four legs of a ``SetStructure`` on a tensor grid of
    relative spot shocks x absolute (parallel, sticky-strike) vol shocks at one point in time and
    adds the cash sleeve's accrual over the horizon. It does no pricing of its own: the structure
    becomes the four-row Book of ``structures.bridge`` (contract S10) and the grid is
    ``dlab.exposure.scenarios.revalue_grid`` (the single book revaluation and Taylor engine), so a
    structure grid and a book grid of the same legs agree exactly. Default shocks are the T3 set:
    ds in {-10, -5, -2, 0, +2, +5, +10}% x dv in {-3, 0, +3} vol points (``_schema.T3_*``).

Algorithm (contract §9)
    clock    = structure.resolve_clock(pricer.T, valuation=..., t_elapsed=...)       (S3; §2.3)
               as_of = the valuation instant, or trade_instant + t for a t_elapsed-only clock
               (never the trade instant: that would re-derive tau 367/365 instead of 307/365 on
               the F5 book and move the base by -91,787.27 USD)
    check    = pricing.deep_leg_check(pricer, K_d) BEFORE any revaluation (S5, ERRATA DO-26):
               the engine-error kinds "vs_reference" / "arbitrage" raise DeepLegError;
               "negligibility" is recorded (``deep_leg_ok`` False, ``diagnostics["deep_leg"]``)
    book     = structure_book(structure, as_of=clock.as_of, T=pricer.T)    (tau = pricer.T check)
    snapshot = structure_snapshot(structure, pricer, as_of=clock.as_of)    (sigma_i = leg_sigma)
    grid     = revalue_grid(book, snapshot, spot_shocks, vol_shocks, policy=structure_policy(
               pricer), taylor_level, horizon, allow_large_vol_shocks)
    sleeve   = structure.sleeve_at(t) and sleeve_at(t + horizon) (D7; r_s = sleeve_rate, else the
               pricing rate)

Equations (N_i = side_i x contracts x CONTRACT_MULTIPLIER; base = the pricer's market)
    options_pnl_usd[i, j] = sum_k N_k [V_k(S (1 + ds_i), sigma_k + dv_j, T - h)
                                       - V_k(S, sigma_k, T)]
                          = grid.pnl          (sigma_k = pricer.leg_sigma(K_k, role_k), frozen)
    sleeve_pnl_usd        = (sleeve(t + h) - sleeve(t)) x contracts x CONTRACT_MULTIPLIER
                            (0.0 when h = 0); sleeve(t) = (1 - m) ref e^{(r_s - e) t}
    nav_pnl_usd           = options_pnl_usd + sleeve_pnl_usd           (cash is shock-independent)
    base_options_value_usd = sum_k N_k V_k(S, sigma_k, T) = grid.base_value
                             (= MarkResult.options_nav_usd of the same structure and pricer)
    Sticky-strike (S9; ERRATA DO-17): sigma_k is the marks' value at K_k at the base; a spot
    shock never moves it and the marks' forward stays frozen (``forward = "frozen"``); a vol
    shock adds dv to every leg's sigma, with no floor (Phase 3: sigma + dv < 0 gives a NaN cell
    counted in grid.n_invalid). r and q are held; the horizon rolls tau only.

Reading T3 (ERRATA DO-25)
    Under the F5 marks the package is net short vega at every T3 spot (per share per 1.00 sigma
    -70.94 / -67.78 / -93.37 / -140.45 / -188.49 at ds = -10 / -5 / 0 / +5 / +10%), so up-vol
    loses in every spot row, most on the upside. The SPEC §4 reading "down-spot/up-vol is where
    the long puts work" is wrong; only "up-spot/up-vol is where the short cap fights the rally"
    holds. Tests pin cell values and the row ordering, never corner signs from the prose.

Units
    spot_shocks relative decimal (0.01 = +1%); vol_shocks absolute decimal of each leg's sigma
    (0.01 = 1 vol point); horizon ACT/365F years; every *_usd field USD for the whole structure
    (N applied). ``grid`` keeps the Phase 3 units (its pnl, taylor, error, base_value).

Measures (contract §0.5; StructureGrid mixes labels, so it has ``measures`` and no ``measure``)
    options (options_pnl_usd, base_options_value_usd, grid) -> (pricer measure,): "Q" for BS
    marks, lattice and PDE pricers, "Q-model:merton", "Q-model:heston"; sleeve (sleeve_pnl_usd)
    -> ("traded",) (cash); nav (nav_pnl_usd) -> (pricer measure, "traded"). No P label: the
    shocks are deterministic stresses, not a forecast (Phase 3 ``shock_source`` stays
    "deterministic").

Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §4 T3, §5.2 scenarios.py, §3.3 (sleeve); catalog DO.C12;
    IMPLEMENTATION_PLAN card structures.sensitivity/scenarios, owner decision D7; Phase 4
    interface contract §0.3 S2, S3, S5, S9, S10, §0.5, §2.3, §9, §15 #5; Phase 3 contract §3 (DO
    T3 shock set accepted), L7, L10, L11; ERRATA DO-17 (frozen forward, sticky-strike), DO-18
    (sleeve accrual), DO-25 (T3 reading), DO-26 (S5 deep-leg check: engine-error kinds refused,
    negligibility recorded), DO-01 (arbitrage kind), HP-28 (no BS-IV shock on a sqrt(v0) vol).

Limitations
    * Sticky-strike only: parallel absolute vol shocks per leg; sticky-delta / smile dynamics,
      relative vol shocks and shocks to model-parameter vols (Merton sigma, Heston sqrt(v0)) are
      deferred (contract §14). A Merton or Heston pricer runs spot-only grids (vol_shocks=(0.0,));
      any dv != 0 raises the Phase 3 L11 error unchanged.
    * One underlying: per-underlying spot shocks (a mapping) are refused.
    * r, q and the marks are held; the horizon rolls tau and accrues the sleeve at the constant
      r_s, with no spot carry and no rate scenario.
    * The frozen signature has no on_deep_leg (an owner question, contract §15 #5). The S5 check
      runs at the base before any revaluation: the kinds that mean the engine is wrong
      ("vs_reference", "arbitrage"; ``mark.ENGINE_ERROR_KINDS``) raise DeepLegError, as
      ``mark_structure``'s default does; "negligibility" (a positive model residual that may be
      genuine fat-tail put value) is recorded as on_deep_leg="flag" would, with the top-level
      ``deep_leg_ok`` False and the check in ``diagnostics["deep_leg"]``.
    * Cost is the Phase 3 grid's: one vectorised call per chunk for BS marks (7 x 3 about 9 ms),
      per-position calls for lattice / PDE / Merton / Heston (CRR-801 7 x 3 about 0.6 s, FDM
      301 x 200 about 0.8 s, Merton 7 x 1 about 70 ms, Heston 7 x 1 about 0.25 s, measured on the
      Phase 4 tree; reported, not asserted).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..exposure.scenarios import GridResult, revalue_grid
from ._schema import CONTRACT_MULTIPLIER, EMPTY, T3_SPOT_SHOCKS, T3_VOL_SHOCKS, UNITS, VOL_MOVE
from .bridge import structure_book, structure_policy, structure_snapshot
from .definitions import SetStructure, _measure, _real
from .mark import _frozen, _refuse_engine_errors
from .pricing import deep_leg_check

__all__ = ["structure_scenario_grid", "StructureGrid"]

#: the marks' forward under the scenario grid (S9; ERRATA DO-17): frozen, never re-anchored
FORWARD_FROZEN = "frozen"
#: measure keys of the three series (contract §0.5 table)
_SERIES = ("options", "sleeve", "nav")
#: field -> series whose labels it carries
_FIELD_SERIES = MappingProxyType({
    "grid": "options", "options_pnl_usd": "options", "base_options_value_usd": "options",
    "sleeve_pnl_usd": "sleeve", "nav_pnl_usd": "nav",
})
_PRICER_ATTRS = ("name", "kind", "spot", "r", "q", "T", "measure", "model_id", "vega_kind",
                 "vol_basis", "deep_leg_tol", "price", "leg_sigma", "pricer_spec")
_USD = "USD for the whole structure (N_i = side_i x contracts x CONTRACT_MULTIPLIER applied)"
_GRID_UNITS = MappingProxyType({
    "grid": "dlab.exposure.scenarios.GridResult of the structure Book (see grid.units: pnl, "
            "taylor, error, base_value in USD for the whole structure)",
    "spot_shocks": "relative decimal spot shock of the pricing spot (0.01 = +1%)",
    "vol_shocks": f"{UNITS['vol']}, added to every leg's sigma (sticky-strike, parallel; "
                  "bs_iv pricers only)",
    "horizon": f"{UNITS['T']}: tau is rolled by it and the sleeve accrues over it",
    "options_pnl_usd": f"{_USD}: sum_i N_i [V_i(S(1 + ds), sigma_i + dv, T - horizon) - "
                       "V_i(S, sigma_i, T)] = grid.pnl, shape (n_spot, n_vol)",
    "sleeve_pnl_usd": f"{_USD}: (sleeve(t + horizon) - sleeve(t)) x contracts x "
                      "CONTRACT_MULTIPLIER (cash accrual, D7; 0 at horizon 0)",
    "nav_pnl_usd": f"{_USD}: options_pnl_usd + sleeve_pnl_usd, shape (n_spot, n_vol)",
    "base_options_value_usd": f"{_USD}: sum_i N_i V_i at the base market (= grid.base_value)",
    "deep_leg_ok": ("bool: the S5 deep-leg check at the base (False only for a recorded "
                    "'negligibility'; engine-error kinds raise; ERRATA DO-26)"),
    "options": "series: options_pnl_usd, base_options_value_usd, grid (USD; pricer measure)",
    "sleeve": "series: sleeve_pnl_usd (USD; traded cash)",
    "nav": "series: nav_pnl_usd (USD; pricer measure and traded cash)",
})


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _require_pricer(pricer: Any) -> None:
    missing = [a for a in _PRICER_ATTRS if not hasattr(pricer, a)]
    if missing:
        raise ValueError(f"pricer must satisfy the PackagePricer protocol; "
                         f"{type(pricer).__name__} lacks {missing}")


def _read_only_array(x: Any, name: str, ndim: int) -> np.ndarray:
    try:
        a = np.array(x, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"StructureGrid.{name} must be a numeric array, got {_short(x)}") from None
    if a.ndim != ndim:
        raise ValueError(f"StructureGrid.{name} must be {ndim}-D, got shape {a.shape}")
    a.flags.writeable = False
    return a


def _labels(x: Any, name: str) -> tuple[str, ...]:
    if isinstance(x, str) or not isinstance(x, (tuple, list)) or not x:
        raise ValueError(f"{name} must be a non-empty tuple of measure labels, got {_short(x)}")
    return tuple(_measure(lab, name) for lab in x)


# --------------------------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class StructureGrid:
    """The spot x vol P&L grid of one structure (``structure_scenario_grid``; module docstring).

    ``grid`` is the Phase 3 GridResult (pnl, taylor, error, base_value, n_invalid, ...);
    options / nav P&L have shape (n_spot, n_vol); the sleeve P&L is one number (cash does not
    depend on the shocks). ``deep_leg_ok``: the S5 check at the base (False only for a recorded
    "negligibility"; the engine-error kinds raise before a grid exists). ``measures``: options
    (pricer,), sleeve ("traded",), nav (pricer, "traded"), plus one entry per value field;
    ``units`` a text per numeric field; ``diagnostics`` read-only all the way down.
    """

    grid: GridResult
    spot_shocks: np.ndarray
    vol_shocks: np.ndarray
    horizon: float
    options_pnl_usd: np.ndarray
    sleeve_pnl_usd: float
    nav_pnl_usd: np.ndarray
    base_options_value_usd: float
    deep_leg_ok: bool
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)
    vol_move: str = VOL_MOVE
    forward: str = FORWARD_FROZEN

    def __post_init__(self) -> None:
        put = object.__setattr__
        if not isinstance(self.grid, GridResult):
            raise ValueError(f"StructureGrid.grid must be a dlab.exposure.scenarios.GridResult, "
                             f"got {type(self.grid).__name__}")
        if self.vol_move != VOL_MOVE:
            raise ValueError(f"StructureGrid.vol_move must be {VOL_MOVE!r} (S9; sticky-delta and "
                             f"surface dynamics are deferred), got {_short(self.vol_move)}")
        if self.forward != FORWARD_FROZEN:
            raise ValueError(f"StructureGrid.forward must be {FORWARD_FROZEN!r} (the marks' "
                             f"forward is frozen under scenarios; ERRATA DO-17), got "
                             f"{_short(self.forward)}")
        spot = _read_only_array(self.spot_shocks, "spot_shocks", 1)
        vol = _read_only_array(self.vol_shocks, "vol_shocks", 1)
        shape = (spot.size, vol.size)
        put(self, "spot_shocks", spot)
        put(self, "vol_shocks", vol)
        for name in ("options_pnl_usd", "nav_pnl_usd"):
            a = _read_only_array(getattr(self, name), name, 2)
            if a.shape != shape:
                raise ValueError(f"StructureGrid.{name} must have shape (n_spot, n_vol) = "
                                 f"{shape}, got {a.shape}")
            put(self, name, a)
        put(self, "horizon", _real(self.horizon, "StructureGrid.horizon", lo=0.0))
        put(self, "sleeve_pnl_usd", _real(self.sleeve_pnl_usd, "StructureGrid.sleeve_pnl_usd"))
        base = self.base_options_value_usd
        if isinstance(base, (bool, np.bool_)) or not isinstance(base, (int, float, np.integer,
                                                                       np.floating)):
            raise ValueError(f"StructureGrid.base_options_value_usd must be a number (NaN marks a "
                             f"failed base, L10), got {_short(base)}")
        put(self, "base_options_value_usd", float(base))
        if not isinstance(self.deep_leg_ok, (bool, np.bool_)):
            raise ValueError(f"StructureGrid.deep_leg_ok must be a bool (the S5 deep-leg check), "
                             f"got {_short(self.deep_leg_ok)}")
        put(self, "deep_leg_ok", bool(self.deep_leg_ok))
        put(self, "measures", self._checked_measures())
        units = dict(_GRID_UNITS)
        if not isinstance(self.units, Mapping):
            raise ValueError(f"StructureGrid.units must be a mapping, got "
                             f"{type(self.units).__name__}")
        units.update(self.units)
        put(self, "units", MappingProxyType(units))
        if not isinstance(self.diagnostics, Mapping):
            raise ValueError(f"StructureGrid.diagnostics must be a mapping, got "
                             f"{type(self.diagnostics).__name__}")
        put(self, "diagnostics", _frozen(self.diagnostics))

    def _checked_measures(self) -> Mapping[str, tuple[str, ...]]:
        m = self.measures
        if not isinstance(m, Mapping):
            raise ValueError(f"StructureGrid.measures must be a mapping, got {type(m).__name__}")
        out = {str(k): _labels(v, f"StructureGrid.measures[{k!r}]") for k, v in m.items()}
        missing = [s for s in _SERIES if s not in out]
        if missing:
            raise ValueError(f"StructureGrid.measures needs the series {_SERIES}; missing "
                             f"{missing}")
        opt = out["options"]
        if len(opt) != 1 or opt[0] == "traded":
            raise ValueError(f"StructureGrid.measures['options'] must be the pricer's single "
                             f"model label, got {opt!r}")
        expect = {"options": opt, "sleeve": ("traded",), "nav": (opt[0], "traded")}
        for key, labels in out.items():
            series = key if key in expect else _FIELD_SERIES.get(key)
            if series is None:
                raise ValueError(f"StructureGrid.measures key {key!r} names no field or series "
                                 f"({sorted(_FIELD_SERIES)} or {_SERIES})")
            if labels != expect[series]:
                raise ValueError(f"StructureGrid.measures[{key!r}] must be {expect[series]!r} "
                                 f"(contract §0.5), got {labels!r}")
        for key, series in _FIELD_SERIES.items():
            out.setdefault(key, expect[series])
        return MappingProxyType(out)


# --------------------------------------------------------------------------------------------- #
# public API
# --------------------------------------------------------------------------------------------- #
def structure_scenario_grid(structure: SetStructure, pricer: Any, *, valuation: Any = None,
                            t_elapsed: Any = None, spot_shocks: Any = T3_SPOT_SHOCKS,
                            vol_shocks: Any = T3_VOL_SHOCKS, horizon: float = 0.0,
                            taylor_level: str = "B", allow_large_vol_shocks: bool = False
                            ) -> StructureGrid:
    """Spot x vol P&L grid of ``structure`` priced by ``pricer`` at ``valuation`` and/or
    ``t_elapsed`` (module docstring; contract §9).

    spot_shocks: 1-D relative shocks of the pricing spot; vol_shocks: 1-D absolute decimal
    shocks added to every leg's sigma (sticky-strike; |dv| >= 1 raises unless
    ``allow_large_vol_shocks``); horizon: years by which tau is rolled and the sleeve accrues
    (0 <= horizon <= pricer.T); taylor_level: the Phase 3 error-surface level ("A", "B", "B+",
    "none"). Clock failures raise ``ClockError`` (S3); a vol shock on a Merton / Heston pricer
    raises the Phase 3 L11 ValueError naming the vol basis; invalid input raises ValueError.
    """
    if not isinstance(structure, SetStructure):
        raise ValueError(f"structure must be a dlab.structures SetStructure (dollar strikes; a "
                         f"solved roll's RollResult.structure), got {type(structure).__name__}")
    _require_pricer(pricer)
    if isinstance(spot_shocks, Mapping):
        raise ValueError("spot_shocks must be a 1-D sequence of relative shocks: a structure has "
                         "one underlying, so per-underlying shocks (a mapping) are refused")
    h = _real(horizon, "horizon (years)", lo=0.0)
    clock = structure.resolve_clock(pricer.T, valuation=valuation, t_elapsed=t_elapsed)
    T = float(pricer.T)
    if h > T:
        raise ValueError(f"horizon {h!r} years exceeds the remaining term T = {T!r} years "
                         f"(t_elapsed {clock.t_elapsed!r}, T_term {clock.T_term!r})")
    # deep-leg check at the base (S5) BEFORE any revaluation: engine errors refused,
    # negligibility recorded (no on_deep_leg in the frozen signature; contract §15 #5)
    check = deep_leg_check(pricer, structure.legs[0].strike, role=structure.legs[0].role)
    _refuse_engine_errors(check, pricer)
    book = structure_book(structure, as_of=clock.as_of, T=T)
    snapshot = structure_snapshot(structure, pricer, as_of=clock.as_of)
    # cash sleeve (D7): one constant r_s over [t, t + h]; shock-independent
    s_t, r_s, source = structure.sleeve_at(clock.t_elapsed, pricing_rate=pricer.r)
    if h > 0.0:
        s_h = structure.sleeve_at(clock.t_elapsed + h, pricing_rate=pricer.r)[0]
        sleeve_pnl = (s_h - s_t) * structure.contracts * CONTRACT_MULTIPLIER
    else:
        s_h, sleeve_pnl = s_t, 0.0
    grid = revalue_grid(book, snapshot, spot_shocks=spot_shocks, vol_shocks=vol_shocks,
                        policy=structure_policy(pricer), taylor_level=taylor_level, horizon=h,
                        allow_large_vol_shocks=allow_large_vol_shocks)
    pm = str(pricer.measure)
    if tuple(grid.measures) != (pm,):
        raise ValueError(f"pricer.measure {pm!r} disagrees with the grid's pricing labels "
                         f"{grid.measures!r} for its pricer_spec() (contract §5.1)")
    bases = sorted(set(np.asarray(grid.diagnostics["vol_basis"]).reshape(-1).tolist()))
    if bases != [pricer.vol_basis]:
        raise ValueError(f"pricer.vol_basis {pricer.vol_basis!r} disagrees with the grid's "
                         f"{bases!r} for its pricer_spec() (contract §5.1)")
    options = np.array(grid.pnl, dtype=np.float64)
    iv = snapshot.implied_vol
    diagnostics = {
        "pricer_name": pricer.name, "pricer_kind": pricer.kind, "measure": pm,
        "model_id": pricer.model_id, "vega_kind": pricer.vega_kind,
        "vol_basis": pricer.vol_basis, "spot": float(pricer.spot), "r": float(pricer.r),
        "q": float(pricer.q), "T": T,
        "clock": clock.clock, "t_elapsed": clock.t_elapsed, "T_remaining": clock.T_remaining,
        "T_term": clock.T_term, "as_of": clock.as_of, "valuation": clock.valuation,
        "tau_source": tuple(np.asarray(grid.diagnostics["tau_source"]).reshape(-1).tolist()),
        "taylor_level": grid.taylor_level,
        "structure_id": structure.structure_id, "fund_id": structure.fund_id,
        "contracts": structure.contracts,
        "units_per_leg": tuple(float(x) for x in book.units.tolist()),
        "leg_sigmas": tuple(float(iv.get(i, math.nan)) for i in book.instrument_id.tolist()),
        "sleeve_rate": float(r_s), "sleeve_rate_source": source,
        "expense_rate": float(structure.expense_rate), "sleeve_per_share": float(s_t),
        "sleeve_per_share_at_horizon": float(s_h),
        "deep_leg": check.as_dict(), "deep_leg_ok": bool(check.ok),
        "n_invalid_cells": int(np.count_nonzero(grid.n_invalid)),
        "n_engine_error_cells": int(np.count_nonzero(grid.n_engine_error)),
    }
    return StructureGrid(
        grid=grid, spot_shocks=grid.spot_shocks, vol_shocks=grid.vol_shocks, horizon=h,
        options_pnl_usd=options, sleeve_pnl_usd=float(sleeve_pnl),
        nav_pnl_usd=options + float(sleeve_pnl), base_options_value_usd=grid.base_value,
        deep_leg_ok=bool(check.ok),
        measures={"options": (pm,), "sleeve": ("traded",), "nav": (pm, "traded")},
        units=_GRID_UNITS, diagnostics=diagnostics)
