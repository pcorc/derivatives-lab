"""Defined-outcome structures: figure data (F1-F7) and text tables (T1-T3, blotters).

Purpose
    SPEC_DEFINED_OUTCOME_STRUCTURES §4 asks for seven figures and three tables, each regenerated
    from code and stated parameters (catalog DO.C18). This module computes the figure data as
    pure-numpy objects that carry a caption stating every parameter, a measure label (or one per
    series) and units, and prints the tables as plain text. No number shown is typed in by hand:
    every value comes from a dlab engine or a dlab.structures result at run time.

API (Phase 4 interface contract §12)
    plot data (pure numpy; frozen, eq=False; caption, units and measure or measures each):
    binomial_convergence_data(*, params=None, steps=tuple(range(11, 402, 10))) -> ConvergenceData
                                                                                          (F1)
    dynamics_smile_data(*, params=None, ratios=SMILE_RATIOS) -> DynamicsSmiles           (F2)
    cost_curve_data(terms, pricer, *, ratios=np.linspace(1.02, 1.5, 241)) -> CostCurve     (F3)
    payoff_figure_data(structure, *, pricing_rate, s_ratio=(0.6, 1.4), n=401)
                                                               -> PayoffFigureData        (F4)
    mark_walk_data(structure, pricer, *, valuation, spots) -> MarkWalkData                (F5)
    engine_smile_data(table) -> EngineSmileData                                           (F6)
    cap_curve_panels(terms, marks, *, spot, r, q, T, atm_grid=np.linspace(0.10, 0.25, 61),
                     slope_grid=np.linspace(0.0, 1.0, 41)) -> CapCurvePanels              (F7)
    text tables (pure python):
    format_blotter(rows, *, title=None) -> str          a structure blotter (LegRow rows, §2.5)
    format_t1(table) -> str                             T1 from an EngineTable (§8)
    format_t2(jac) -> str                               T2 from a LegJacobian (§8)
    format_t3(grid) -> str                              T3 from a StructureGrid (§9)
    plots (matplotlib, lazily; one per figure; each returns the Figure; save with
    ``dlab.viz.attribution.save_figure``):
    plot_binomial_convergence(d, *, ax=None)   plot_dynamics_smiles(d, *, ax=None)
    plot_cost_curve(d, *, ax=None)             plot_payoff(d, *, ax=None)
    plot_mark_walk(d, *, ax=None)              plot_engine_smiles(d, *, ax=None)
    plot_cap_curves(d)                         (two panels)
    The format functions read only the field names the contract fixes for their types (duck
    typed); a missing field raises ValueError naming the argument. F3-F7 take the real
    ``dlab.structures`` inputs and results and never recompute what a structures function owns:
    F3 prices Π(K) = fixed − C(K) with the pricer and takes the plug from ``roll.solve_plug``; F4
    is two ``mark.payoff_profile`` calls; F5 is ``mark.mark_curve`` + ``mark.mark_structure`` +
    ``mark.payoff_profile``; F6 reads the rows of a ``sensitivity.compare_engines`` table; F7 is
    two ``sensitivity.cap_curve`` sweeps plus one ``solve_plug`` at the base marks.

Parameters (``params=None``)
    F1 and F2 take a mapping of parameters. ``None`` resolves ``dlab.structures.fixtures.F1_PARAMS``
    / ``F2_PARAMS`` lazily, inside the function, so importing this module never imports the
    fixtures (contract §12; the fixtures arrive at gate G1). Accepted keys:
        F1: S (alias spot), K (alias strike), T (alias term_years), r (alias rate),
            q (alias div_yield), sigma.
        F2: the F1 market keys without sigma (K is the ATM strike), plus one block per series:
            "bs" (alias "black_scholes") {sigma}; "merton" {sigma, lam (alias lambda),
            mu_j (alias mu_J), delta}; "heston" {kappa, theta, xi, rho, v0}.
        Market keys may also sit in a nested "market" mapping, model blocks in a "models" mapping.
        Other keys (for example "tag", "source", "note") are metadata and ignored, except that a
        string "tag" is shown in the caption. Two aliases of one key with different values raise.
    Every value must be a finite real number (bool and None raise); S, K, T and every sigma must
    be > 0. They are figure settings, so NaN raises instead of propagating.

Equations (European calls; generalized BSM with continuous r, q; T in ACT/365F years)
    F1  e_CRR(n) = CRR(n) - BS and e_LR(n) = LR(n) - BS for odd n (``dlab.models.binomial``,
        methods "crr" and "lr" = Leisen-Reimer with Peizer-Pratt method 2; ``dlab.greeks.bsm``
        closed form). The empirical order is the least-squares slope of ln|e(n)| on ln n
        (CRR about -1 with the odd-even sawtooth; LR about -2). The DO-08 anchor is reported at
        n = 201 whether or not 201 is on the grid: |LR(201) - BS| < 1e-5 (SPEC §9 item 11).
    F2  One call chain K = ratio x S priced under (a) BS at sigma, (b) Merton (series form;
        lam, mu_J, delta, diffusion sigma; ``dlab.models.merton``), (c) Heston (adaptive
        quadrature, never the legacy u_max / n_nodes rule; ``dlab.models.heston``), each inverted
        to a Black-Scholes implied vol with ``dlab.vol.implied.implied_vol``; the IV is NaN where
        the code is not "ok" (the code is kept). The ATM call value and IV are computed at the
        stated K, not read off the grid.
    F3  Π(K) = fixed − C(K), fixed = C(K_d) + P(K_a) − P(K_b) (fixed legs priced once with their
        roles, ratio x L), K = ratio x L (owner decision D6: strikes and bracket are ratios of
        the strike-setting level L); budget line m ref; the plug solves Π(K_plug) = m ref
        (``solve_plug``; the intersection IS the solve), cap = K_plug/L − 1 (and vs ref).
    F4  Expiry fund return vs spot return, both vs ref: nav_T = Σ side_i payoff_i(S_T) +
        sleeve_T; D7 sleeve_T = (1 − m) ref e^{(r_s − e) T} (solid) and the static sleeve
        (1 − m) ref, r_s = e = 0 (dashed; ERRATA DO-04). Plateaus (DO-04 / DO-19 under D7):
        upside (K_c − K_d + sleeve_T)/ref − 1, buffer (K_a − K_d + sleeve_T)/ref − 1, shift
        below K_b (K_a − K_b − K_d + sleeve_T)/ref. Buffer band (K_b/ref − 1, K_a/ref − 1).
        The S_T grid is n points over s_ratio x ref with every kink inside it inserted (grid
        points within 1e-9 K of a kink replaced by the kink), so the polyline is exact.
    F5  The current mark across spot (sticky strike: sigma_i frozen at the base marks, forward
        frozen, remaining T; ``mark_curve``), NAV = package + sleeve(t), against the expiry
        outcome (``payoff_profile`` with the same r_s), and the full mark at today's spot
        (``mark_structure``); returns vs ref.
    F6  BS implied vols of each model row's call prices (``EngineRow.smile``) vs K/ref; markers
        at the buffer puts K_b, K_a; the plug zone is [min, max] of every row's solved plug /
        ref (computed, not typed); dots at each row's IVs at K_a, K_b and its own plug.
        Method-check rows (lattice, PDE) price the flat-sigma BS model by another method and
        are listed, not drawn.
    F7  cap(sigma_ATM) at the marks' slope and cap(s) at the marks' sigma_ATM, each point a
        full re-solve (``cap_curve``); the direction is empirical (ERRATA DO-13, DO-16).

Units
    Prices: currency per share. Vols and IVs: absolute annualized decimals (0.22 = 22%). Rates:
    continuous decimals per year. T: years. Steps: counts. Caps: decimal, printed in percent
    (``format(x, ".4%")``); cap differences in bp (dcap / BP) or percentage points. The T3 vol
    shocks are printed in vol points ("dv -3 vol pts" for -0.03 of absolute σ; the vol point is
    ``dlab.greeks.units.ConventionSet().vol_point``, display only). USD amounts
    use N = side x contracts x CONTRACT_MULTIPLIER (done upstream; the tables only print them).
    Every data object has a ``units`` entry for every numeric field.

Measure (contract §0.5)
    ConvergenceData: "Q" (BSM and lattice values), copied from the engines. DynamicsSmiles is
    mixed: ``measures`` maps each series to its engine's label, "bs" -> ("Q",), "merton" ->
    ("Q-model:merton",), "heston" -> ("Q-model:heston",); an IV inverted from a model price
    inherits that label (ERRATA GP-27). CostCurve: the pricer's label. PayoffFigureData (mixed):
    nav_T_*, fund_return_*, plateaus, bounds -> ("Q-model-free", "traded"), sleeve ->
    ("traded",). MarkWalkData (mixed): package, today_package -> (pricer,); nav, fund_return,
    today_nav, today_return -> (pricer, "traded"); payoff, payoff_return -> ("Q-model-free",
    "traded"); sleeve, sleeve_T -> ("traded",). EngineSmileData (mixed): each series (row
    name) -> (row.measure,). CapCurvePanels: "Q" (BS marks). Every label is copied from the
    structures result it comes from, never typed here. Plot-data types are
    ``@dataclass(frozen=True, kw_only=True, eq=False)`` with read-only arrays and mappings and
    Python-float scalars.

Captions and provenance
    Every caption states the parameters it rests on, formatted from the inputs and results.
    When an input equals a ``dlab.structures.fixtures`` object (compared by value; the fixtures
    are imported lazily inside the function), the caption names it with its S13 tag and the
    fixture's own note (OBSERVED, INFERRED, SPEC, PROPOSED), e.g. the F5 inputs mix Ticket-B
    strikes with the Ticket-A spot and inferred r, q, slope, floor and F.

Colours (``dlab.viz._style``; dataviz method)
    Fixed categorical slots follow the engine, not the row order: BS flat / bs slot 1, Merton
    slot 2, Heston slot 3, BS with strike-dependent marks slot 4 (F2 and F6 agree); other
    figures use slots 1 and 2 in order (F1 CRR / LR; F4 D7 / static; F5 expiry outcome /
    current mark). Reference lines (budget, 45°, bounds) and bands wear neutral inks. Every
    series is direct-labelled or in a legend, so identity is never colour alone; text wears
    INK colours.

Import rules (contract §12; Phase 3 §11)
    The module level imports only the standard library, numpy and dlab (never matplotlib or
    pandas, never ``dlab.structures.fixtures``; ``dlab.viz.attribution`` supplies the shared
    caption layout and the lazy pyplot loader). Plot functions load matplotlib inside
    themselves through ``dlab._util.compat.require_extra``. ``dlab/__init__`` never imports viz.

Sources: Phase 4 interface contract §12, §0.5, §13.2 (waves 1 and 4, B6); SPEC_DEFINED_OUTCOME_
    STRUCTURES §3.3, §3.5, §4 (F1-F7, T1-T3), §8 Phase 4, §9 item 11; specs/COMPONENT_CATALOG.md
    DO.C18; IMPLEMENTATION_PLAN §4 Phase 4 bullet 2, §8; owner decisions D6, D7; ERRATA DO-01 (T1
    Heston row), DO-03 (T2 bump semantics), DO-04 and DO-19 (F4 plateaus and bound), DO-08 (F1
    anchor 7.4067e-6), DO-09 (F2 market S = K = 100, T .5, r .05, q .01), DO-10 (F8 not
    produced), DO-13 and DO-16 (F7 direction empirical), DO-17 (forward frozen), DO-25 (T3
    reading), DO-26 (T1 deep-leg residuals), GP-27, and the DO reader flag (F5 mixes tickets).
    Tags: F1 and F2 are spec replications (R-exact at the DO-08 / DO-09 parameters); F3, F4, F6
    and F7 replicate the spec's mock figures (R-exact where the oracle pins them); F5 is an
    approximate replication (inferred inputs); the tables are project reporting [X].

Limitations
    * F1 is a European call only, one lattice call per n (about 60 ms for the default 40 odd n).
      Steps must be odd ints (LR needs odd n); the slope needs two or more points and is NaN, with
      a diagnostic, if any error is exactly zero or not finite.
    * F2's Heston parameters are risk-neutral and uncalibrated; a strike whose Heston quadrature
      misses its tolerance is NaN (engine rule) and counted in ``diagnostics``. IVs of prices
      outside the no-arbitrage band are NaN with their implied_vol code.
    * The F2 market is the DO-09 inference (F2 does not state it); the caption says so.
    * F3: a typed solve failure (PlugExistenceError, MarksArbitrageError) keeps the curve and
      reports a NaN plug with the failure in ``diagnostics["solve_failure"]`` and the caption;
      every other error propagates. A NaN engine price on the curve is a NaN cell, counted.
    * F5 gates on the S5 deep-leg check through ``mark_structure`` (on_deep_leg="raise").
    * F6 draws model rows only; a table without model rows raises. The plug zone is the span of
      the solved plugs of every table row (method-check rows included), not the band SPEC §4 F6
      types (112-122% in contract §12's caption table); the caption says the zone is computed and
      is not the spec's band (a P4 deviation from the contract caption, motivated by the
      no-hand-typed-numbers rule).
    * F7 needs LogMoneynessSkew marks (it sweeps their atm and slope); about 1.1 s for the
      default 61 + 41 full solves (numpy 2.x).
    * Captions are long by design (they state every parameter); figures wrap them below the
      plot. Tables are monospace text with Unicode labels (Δ, σ, —); print them on a UTF-8
      stream. ``format_t3`` assumes ``options_pnl_usd`` of shape (n_spot, n_vol).
    * F8 (American engines panel) is not produced (ERRATA DO-10: unverifiable as specified).
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from .._util.compat import require_extra
from ..core.daycount import DAYS_PER_YEAR
from ..core.result import validate_measure
from ..greeks import bsm as _bsm
from ..greeks.units import ConventionSet
from ..models import binomial as _binomial
from ..models import heston as _heston
from ..models import merton as _merton
from ..structures._schema import (
    BP,
    CLOCK_ATOL,
    EMPTY,
    SIDES,
    SMILE_RATIOS,
    UNITS,
    ClockError,
    MarksArbitrageError,
    PlugExistenceError,
)
from ..structures.definitions import BufferCapTerms, SetStructure, structure_instant
from ..structures.mark import mark_curve, mark_structure, payoff_profile
from ..structures.marks import FlatVol, LogMoneynessSkew, PerLegMarks, ShiftedMarks
from ..structures.pricing import (
    BSMarksPricer,
    FDMPricer,
    HestonPricer,
    LatticePricer,
    MertonPricer,
    PackagePricer,
)
from ..structures.roll import solve_plug
from ..structures.sensitivity import EngineTable, cap_curve
from ..vol.implied import implied_vol
from ._style import INK, PALETTE, RC_PARAMS
from .attribution import _figure, _pyplot

__all__ = [
    "ConvergenceData", "binomial_convergence_data",
    "DynamicsSmiles", "dynamics_smile_data",
    "CostCurve", "cost_curve_data",
    "PayoffFigureData", "payoff_figure_data",
    "MarkWalkData", "mark_walk_data",
    "EngineSmileData", "engine_smile_data",
    "CapCurvePanels", "cap_curve_panels",
    "format_blotter", "format_t1", "format_t2", "format_t3",
    "plot_binomial_convergence", "plot_dynamics_smiles", "plot_cost_curve", "plot_payoff",
    "plot_mark_walk", "plot_engine_smiles", "plot_cap_curves",
]

#: SPEC §9 item 11 / ERRATA DO-08: the F1 anchor step count and the bound on |LR(201) - BS|
_ANCHOR_STEPS = 201
_ANCHOR_BOUND = 1e-5
#: F2 series, fixed order (contract §0.5 measure table)
_F2_SERIES: tuple[str, ...] = ("bs", "merton", "heston")
_FIXTURES = "dlab.structures.fixtures"
_DASH = "—"

_MARKET_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "S": ("S", "spot"), "K": ("K", "strike"), "T": ("T", "term_years"), "r": ("r", "rate"),
    "q": ("q", "div_yield"), "sigma": ("sigma",),
})
_SERIES_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "bs": ("bs", "black_scholes"), "merton": ("merton",), "heston": ("heston",),
})
_MODEL_FIELDS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "bs": ("sigma",),
    "merton": ("sigma", "lam", "mu_j", "delta"),
    "heston": ("kappa", "theta", "xi", "rho", "v0"),
})
_MODEL_ALIASES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "lam": ("lam", "lambda"), "mu_j": ("mu_j", "mu_J"),
})
_POSITIVE = frozenset({"S", "K", "T", "sigma"})

_UNIT_Q = "continuous dividend yield, decimal per year"
_UNIT_STEPS = "lattice time steps n (count)"

_F1_UNITS: Mapping[str, str] = MappingProxyType({
    "steps": f"{_UNIT_STEPS}; odd",
    "crr": f"{UNITS['price']}: CRR European call value with n steps",
    "lr": f"{UNITS['price']}: Leisen-Reimer (Peizer-Pratt 2) European call value with n steps",
    "bs": f"{UNITS['price']}: Black-Scholes closed-form call value",
    "crr_error": f"{UNITS['price']}: CRR(n) - BS, signed",
    "lr_error": f"{UNITS['price']}: LR(n) - BS, signed",
    "crr_slope": "dimensionless: least-squares slope of ln|CRR(n) - BS| on ln n (about -1)",
    "lr_slope": "dimensionless: least-squares slope of ln|LR(n) - BS| on ln n (about -2)",
    "anchor_steps": f"{_UNIT_STEPS}: the ERRATA DO-08 anchor n",
    "crr_error_at_anchor": f"{UNITS['price']}: CRR(anchor) - BS, signed",
    "lr_error_at_anchor": f"{UNITS['price']}: LR(anchor) - BS, signed",
    "anchor_bound": f"{UNITS['price']}: SPEC §9 item 11 bound on |LR(anchor) - BS|",
    "anchor_holds": "bool: |LR(anchor) - BS| < anchor_bound",
    "S": UNITS["spot"], "K": UNITS["strike"], "T": UNITS["T"], "r": UNITS["rate"], "q": _UNIT_Q,
    "sigma": UNITS["vol"],
})

_F2_UNITS: Mapping[str, str] = MappingProxyType({
    "ratios": "dimensionless: strike / spot",
    "strikes": UNITS["strike"],
    "prices": f"{UNITS['price']}: European call value, per series",
    "iv": f"{UNITS['iv']}, per series; NaN where the implied_vol code is not 'ok'",
    "codes": "text: dlab.vol.implied.implied_vol status code per strike, per series",
    "atm_strike": f"{UNITS['strike']}: the stated ATM strike K",
    "atm_price": f"{UNITS['price']}: European call value at the ATM strike, per series",
    "atm_iv": f"{UNITS['iv']} at the ATM strike, per series (NaN unless the code is 'ok')",
    "atm_code": "text: implied_vol status code at the ATM strike, per series",
    "S": UNITS["spot"], "T": UNITS["T"], "r": UNITS["rate"], "q": _UNIT_Q,
    "model_params": ("per series: sigma (diffusion) absolute annualized decimal; lam jumps per "
                     "year; mu_j mean and delta std of the log jump size; kappa per year; theta "
                     "and v0 variance (decimal^2 per year); xi vol of variance; rho correlation"),
})


# --------------------------------------------------------------------------------------------- #
# helpers: immutability, validation
# --------------------------------------------------------------------------------------------- #
def _ro(x: Any, dtype: Any = np.float64) -> np.ndarray:
    """A read-only copy."""
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _freeze(x: Any) -> Any:
    """Read-only copy of nested mappings (Mapping -> MappingProxyType, list -> tuple)."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype.kind == "b")


def _is_numeric(v: Any) -> bool:
    if isinstance(v, (bool, int, float, np.number)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, Mapping):
        return any(_is_numeric(x) for x in v.values())
    return False


def _require_units(obj: Any) -> None:
    """Every numeric field of a plot-data object has a units entry (contract §0.5)."""
    missing = [f.name for f in fields(obj)
               if f.name not in ("units", "diagnostics", "measures")
               and _is_numeric(getattr(obj, f.name)) and f.name not in obj.units]
    if missing:
        raise ValueError(f"{type(obj).__name__}.units has no entry for the numeric field(s) "
                         f"{missing}")


def _number(x: Any, name: str, *, positive: bool = False) -> float:
    """A finite real scalar (bool, None, str and arrays raise ValueError naming ``name``)."""
    if _is_bool(x):
        raise ValueError(f"{name} must be a finite real number, got the bool {x!r}")
    a = as_float_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (a figure setting, not a data cell), got {v!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


_MISSING = object()


def _same(a: Any, b: Any) -> bool:
    try:
        return _is_bool(a) == _is_bool(b) and bool(a == b)
    except (TypeError, ValueError):
        return a is b


def _lookup(m: Mapping[str, Any], key: str, aliases: Sequence[str], where: str,
            nested: str | None) -> Any:
    """The value of ``key`` (or one of its aliases) in ``m``, else in ``m[nested]``; ``_MISSING``
    when absent. Two aliases with different values raise ValueError naming ``key``."""
    scopes = [m]
    if nested is not None and isinstance(m.get(nested), Mapping):
        scopes.append(m[nested])
    for scope in scopes:
        hits = [(a, scope[a]) for a in aliases if a in scope]
        if not hits:
            continue
        first = hits[0][1]
        if not all(_same(v, first) for _, v in hits[1:]):
            given = ", ".join(f"{a!r}={v!r}" for a, v in hits)
            raise ValueError(f"{where} gives {key!r} twice with different values: {given}")
        return first
    return _MISSING


def _required(m: Mapping[str, Any], key: str, aliases: Sequence[str], where: str,
              nested: str | None) -> Any:
    v = _lookup(m, key, aliases, where, nested)
    if v is _MISSING:
        raise ValueError(f"{where} is missing {key!r} (accepted keys: "
                         f"{', '.join(map(repr, aliases))})")
    return v


def _params_mapping(params: Any) -> Mapping[str, Any]:
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping of parameters (or None for the fixtures), "
                         f"got {type(params).__name__}")
    return params


def _market(params: Mapping[str, Any], keys: Sequence[str]) -> dict[str, float]:
    out = {}
    for k in keys:
        v = _required(params, k, _MARKET_ALIASES[k], "params", "market")
        out[k] = _number(v, f"params[{k!r}]", positive=k in _POSITIVE)
    return out


def _model_block(params: Mapping[str, Any], series: str) -> dict[str, float]:
    aliases = _SERIES_ALIASES[series]
    block = _lookup(params, series, aliases, "params", "models")
    if block is _MISSING:
        raise ValueError(f"params is missing the {series!r} parameter block (accepted keys: "
                         f"{', '.join(map(repr, aliases))}; fields {_MODEL_FIELDS[series]})")
    where = f"params[{series!r}]"
    if not isinstance(block, Mapping):
        raise ValueError(f"{where} must be a mapping of {_MODEL_FIELDS[series]}, "
                         f"got {type(block).__name__}")
    out = {}
    for k in _MODEL_FIELDS[series]:
        v = _required(block, k, _MODEL_ALIASES.get(k, (k,)), where, None)
        out[k] = _number(v, f"{where}[{k!r}]", positive=k == "sigma")
    return out


def _resolve(params: Any, name: str) -> tuple[Mapping[str, Any], str]:
    """(params, source): ``None`` -> ``dlab.structures.fixtures.<name>``, imported here, lazily."""
    if params is not None:
        return _params_mapping(params), "caller"
    try:
        from ..structures import fixtures          # lazy by contract §12 (fixtures land at G1)
    except ImportError as exc:
        raise ImportError(f"params=None needs {_FIXTURES}.{name}, which is not importable "
                          f"({exc}); pass params= explicitly") from exc
    return _params_mapping(getattr(fixtures, name)), f"{_FIXTURES}.{name}"


def _tag(params: Mapping[str, Any]) -> str:
    tag = params.get("tag")
    return f" [{tag}]" if isinstance(tag, str) and tag else ""


def _sci(x: float, digits: int = 4, *, sign: bool = False) -> str:
    """Scientific notation without exponent padding: 7.4067e-6, +4.0431e-3, 1e-5."""
    if not math.isfinite(x):
        return str(x)
    mant, _, exp = f"{x:{'+' if sign else ''}.{digits}e}".partition("e")
    return f"{mant}e{int(exp)}"


# --------------------------------------------------------------------------------------------- #
# F1 binomial convergence
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class ConvergenceData:
    """F1 "the sawtooth and its cure": CRR and Leisen-Reimer European call values vs odd n.

    Grid arrays (n,): ``steps`` (odd ints), ``crr``, ``lr`` (lattice values), ``crr_error``,
    ``lr_error`` (signed, lattice - BS). ``bs`` is the closed form; ``crr_slope`` / ``lr_slope``
    the empirical orders (least-squares slope of ln|error| on ln n). The ERRATA DO-08 anchor:
    ``anchor_steps`` (201), the signed errors there, ``anchor_bound`` (1e-5, SPEC §9 item 11) and
    ``anchor_holds``. Parameters S, K, T, r, q, sigma; ``params_source`` "caller" or the fixtures
    name. Measure "Q" (copied from the engines). Arrays and mappings are read-only.
    """

    steps: np.ndarray
    crr: np.ndarray
    lr: np.ndarray
    bs: float
    crr_error: np.ndarray
    lr_error: np.ndarray
    crr_slope: float
    lr_slope: float
    anchor_steps: int
    crr_error_at_anchor: float
    lr_error_at_anchor: float
    anchor_bound: float
    anchor_holds: bool
    S: float
    K: float
    T: float
    r: float
    q: float
    sigma: float
    params_source: str
    caption: str
    right: str = "call"
    style: str = "european"
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _F1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        steps = _ro(self.steps, np.int64)
        if steps.ndim != 1:
            raise ValueError(f"ConvergenceData.steps must be one-dimensional, got {steps.shape}")
        object.__setattr__(self, "steps", steps)
        for name in ("crr", "lr", "crr_error", "lr_error"):
            a = _ro(getattr(self, name))
            if a.shape != steps.shape:
                raise ValueError(f"ConvergenceData.{name} must have shape {steps.shape}, "
                                 f"got {a.shape}")
            object.__setattr__(self, name, a)
        for name in ("bs", "crr_slope", "lr_slope", "crr_error_at_anchor", "lr_error_at_anchor",
                     "anchor_bound", "S", "K", "T", "r", "q", "sigma"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "anchor_steps", int(self.anchor_steps))
        object.__setattr__(self, "anchor_holds", bool(self.anchor_holds))
        object.__setattr__(self, "measure", validate_measure(self.measure))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))
        _require_units(self)


def _steps(steps: Any) -> np.ndarray:
    """Odd ints >= 1, strictly increasing, at least two (a convergence order needs two)."""
    bad = f"steps must be a 1-D sequence of two or more odd ints >= 1, strictly increasing; got {steps!r}"
    if isinstance(steps, np.ndarray):
        if steps.ndim != 1 or steps.dtype.kind not in "iu":
            raise ValueError(bad)
        items = [int(x) for x in steps]
    elif isinstance(steps, Sequence) and not isinstance(steps, (str, bytes)):
        if not all(isinstance(x, (int, np.integer)) and not _is_bool(x) for x in steps):
            raise ValueError(bad)
        items = [int(x) for x in steps]
    else:
        raise ValueError(bad)
    if len(items) < 2:
        raise ValueError(f"steps needs at least two step counts for a convergence order, got {items}")
    if any(n < 1 for n in items):
        raise ValueError(f"steps must be >= 1, got {items}")
    if any(n % 2 == 0 for n in items):
        raise ValueError(f"steps must be odd (Leisen-Reimer needs odd n), got even "
                         f"{[n for n in items if n % 2 == 0]}")
    if any(b <= a for a, b in zip(items, items[1:])):
        raise ValueError(f"steps must be strictly increasing, got {items}")
    return np.array(items, dtype=np.int64)


def _slope(n: np.ndarray, err: np.ndarray, name: str, diag: dict[str, Any]) -> float:
    """Least-squares slope of ln|err| on ln n; NaN with a diagnostic when undefined."""
    a = np.abs(err)
    if not (np.all(np.isfinite(a)) and np.all(a > 0.0)):
        bad = n[~(np.isfinite(a) & (a > 0.0))].tolist()
        diag[f"{name}_slope"] = f"undefined: zero or non-finite error at n = {bad}"
        return math.nan
    return float(np.polyfit(np.log(n.astype(np.float64)), np.log(a), 1)[0])


def binomial_convergence_data(*, params=None, steps=tuple(range(11, 402, 10))) -> ConvergenceData:
    """F1 plot data: CRR and Leisen-Reimer convergence to the closed form for a European call.

    ``params`` maps S, K, T, r, q, sigma (module docstring; ``None`` -> fixtures.F1_PARAMS,
    resolved lazily). ``steps`` are odd ints, strictly increasing, at least two. Each n is one
    ``dlab.models.binomial.price(..., style="european", steps=n, method="crr" | "lr")`` call; the
    closed form is ``dlab.greeks.bsm.price``. The DO-08 anchor at n = 201 is always reported,
    priced separately when 201 is not on the grid. Raises ValueError for invalid steps or
    parameters (naming them) and ImportError when ``params=None`` and the fixtures are missing.
    """
    params, source = _resolve(params, "F1_PARAMS")
    p = _market(params, ("S", "K", "T", "r", "q", "sigma"))
    n = _steps(steps)
    S, K, T, r, q, sigma = (p[k] for k in ("S", "K", "T", "r", "q", "sigma"))

    def tree(k: int, method: str):
        return _binomial.price(S, K, T, r, sigma, q, "call", style="european", steps=int(k),
                               method=method)

    closed = _bsm.price(S, K, T, r, sigma, q, "call")
    crr_res = [tree(k, "crr") for k in n]
    lr_res = [tree(k, "lr") for k in n]
    idx = np.flatnonzero(n == _ANCHOR_STEPS)
    if idx.size:
        anchor = (crr_res[int(idx[0])], lr_res[int(idx[0])])
    else:
        anchor = (tree(_ANCHOR_STEPS, "crr"), tree(_ANCHOR_STEPS, "lr"))
    labels = {closed.measure, *(x.measure for x in (*crr_res, *lr_res, *anchor))}
    if len(labels) != 1:
        raise ValueError(f"F1 engines disagree on the measure label: {sorted(labels)}")
    measure = validate_measure(closed.measure)

    bs = float(closed.price)
    crr = np.array([float(x.price) for x in crr_res])
    lr = np.array([float(x.price) for x in lr_res])
    crr_err, lr_err = crr - bs, lr - bs
    crr_a, lr_a = float(anchor[0].price) - bs, float(anchor[1].price) - bs
    holds = abs(lr_a) < _ANCHOR_BOUND
    diagnostics: dict[str, Any] = {
        "engines": {"bs": "dlab.greeks.bsm.price",
                    "crr": "dlab.models.binomial.price(style='european', method='crr')",
                    "lr": "dlab.models.binomial.price(style='european', method='lr')"},
        "model_ids": {"bs": closed.model_id, "crr": crr_res[0].model_id,
                      "lr": lr_res[0].model_id},
        "slope_fit": "numpy.polyfit(ln n, ln|error|, 1)[0] over every n of the grid",
        "anchor_on_grid": bool(idx.size),
    }
    crr_slope = _slope(n, crr_err, "crr", diagnostics)
    lr_slope = _slope(n, lr_err, "lr", diagnostics)
    A = _ANCHOR_STEPS
    caption = (
        f"F1 binomial convergence (the sawtooth and its cure): |V_tree(n) − V_BS| vs n for a "
        f"European call, S {S:g}, K {K:g}, T {T:g}, r {r:g}, q {q:g}, σ {sigma:g}{_tag(params)}; "
        f"odd n {n[0]}…{n[-1]} ({n.size} values); CRR vs Leisen-Reimer (Peizer-Pratt 2); "
        f"|LR({A}) − BS| = {_sci(abs(lr_a))} {'<' if holds else '≥'} {_sci(_ANCHOR_BOUND, 0)} "
        f"(ERRATA DO-08); CRR({A}) − BS = {_sci(crr_a, sign=True)}; log-log slopes "
        f"CRR {crr_slope:.3f}, LR {lr_slope:.3f}")
    return ConvergenceData(
        steps=n, crr=crr, lr=lr, bs=bs, crr_error=crr_err, lr_error=lr_err, crr_slope=crr_slope,
        lr_slope=lr_slope, anchor_steps=A, crr_error_at_anchor=crr_a, lr_error_at_anchor=lr_a,
        anchor_bound=_ANCHOR_BOUND, anchor_holds=holds, S=S, K=K, T=T, r=r, q=q, sigma=sigma,
        params_source=source, caption=caption, measure=measure, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# F2 one chain, three dynamics
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class DynamicsSmiles:
    """F2 "one chain, three dynamics": BS implied vols of one call chain under three engines.

    ``series`` = ("bs", "merton", "heston"). Grid arrays (n,): ``ratios`` (K/S), ``strikes``.
    Per series (read-only mappings keyed by ``series``): ``prices`` (n,), ``iv`` (n,; NaN where
    the code is not "ok"), ``codes`` (n,; implied_vol codes), ``atm_price``, ``atm_iv``,
    ``atm_code`` (at the stated ATM strike ``atm_strike``), ``model_params``, ``model_ids``.
    Mixed labels: ``measures`` maps each series to (its engine's label,) (contract §0.5).
    """

    series: tuple[str, ...]
    ratios: np.ndarray
    strikes: np.ndarray
    prices: Mapping[str, np.ndarray]
    iv: Mapping[str, np.ndarray]
    codes: Mapping[str, np.ndarray]
    atm_strike: float
    atm_price: Mapping[str, float]
    atm_iv: Mapping[str, float]
    atm_code: Mapping[str, str]
    S: float
    T: float
    r: float
    q: float
    model_params: Mapping[str, Mapping[str, float]]
    model_ids: Mapping[str, str]
    params_source: str
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    right: str = "call"
    units: Mapping[str, str] = field(default_factory=lambda: _F2_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        series = tuple(self.series)
        object.__setattr__(self, "series", series)
        ratios, strikes = _ro(self.ratios), _ro(self.strikes)
        if ratios.ndim != 1 or strikes.shape != ratios.shape:
            raise ValueError(f"DynamicsSmiles.ratios and .strikes must be 1-D of one shape, got "
                             f"{ratios.shape} and {strikes.shape}")
        object.__setattr__(self, "ratios", ratios)
        object.__setattr__(self, "strikes", strikes)
        for name, dtype in (("prices", np.float64), ("iv", np.float64), ("codes", str)):
            src = getattr(self, name)
            if set(src) != set(series):
                raise ValueError(f"DynamicsSmiles.{name} must have the keys {series}, "
                                 f"got {tuple(src)}")
            arrays = {s: _ro(src[s], dtype) for s in series}
            bad = [s for s, a in arrays.items() if a.shape != ratios.shape]
            if bad:
                raise ValueError(f"DynamicsSmiles.{name}: arrays for {bad} do not have shape "
                                 f"{ratios.shape}")
            object.__setattr__(self, name, MappingProxyType(arrays))
        for name, conv in (("atm_price", float), ("atm_iv", float), ("atm_code", str),
                           ("model_ids", str)):
            src = getattr(self, name)
            if set(src) != set(series):
                raise ValueError(f"DynamicsSmiles.{name} must have the keys {series}")
            object.__setattr__(self, name, MappingProxyType({s: conv(src[s]) for s in series}))
        if set(self.model_params) != set(series):
            raise ValueError(f"DynamicsSmiles.model_params must have the keys {series}")
        object.__setattr__(self, "model_params", MappingProxyType(
            {s: MappingProxyType({k: float(v) for k, v in self.model_params[s].items()})
             for s in series}))
        if set(self.measures) != set(series):
            raise ValueError(f"DynamicsSmiles.measures must have one entry per series {series}")
        object.__setattr__(self, "measures", MappingProxyType(
            {s: tuple(validate_measure(x) for x in self.measures[s]) for s in series}))
        for name in ("atm_strike", "S", "T", "r", "q"):
            object.__setattr__(self, name, float(getattr(self, name)))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))
        _require_units(self)


def _ratios(ratios: Any) -> np.ndarray:
    """Finite ratios > 0, 1-D, strictly increasing, at least two."""
    bad = f"ratios must be a 1-D sequence of two or more finite ratios > 0, strictly increasing; got {ratios!r}"
    if isinstance(ratios, (str, bytes)) or _is_bool(ratios):
        raise ValueError(bad)
    if isinstance(ratios, Sequence) and any(_is_bool(x) for x in ratios):
        raise ValueError(bad)
    try:
        a = as_float_array(ratios, "ratios")
    except ValueError:
        raise ValueError(bad) from None
    if a.ndim != 1 or a.size < 2 or not np.all(np.isfinite(a)) or not np.all(a > 0.0):
        raise ValueError(bad)
    if not np.all(np.diff(a) > 0.0):
        raise ValueError(f"ratios must be strictly increasing, got {a.tolist()}")
    return np.array(a, dtype=np.float64, copy=True)


def _f2_price(series: str, K: Any, m: Mapping[str, float], mp: Mapping[str, float]):
    S, T, r, q = m["S"], m["T"], m["r"], m["q"]
    if series == "bs":
        return _bsm.price(S, K, T, r, mp["sigma"], q, "call")
    if series == "merton":                  # lam / mu_j / delta always explicit (contract §0.6)
        return _merton.price(S, K, T, r, mp["sigma"], q, "call", lam=mp["lam"], mu_j=mp["mu_j"],
                             delta=mp["delta"])
    # Heston by keywords; adaptive quadrature (never the legacy fixed rule; ERRATA DO-01)
    return _heston.price(S, K, T, r, q=q, right="call", kappa=mp["kappa"], theta=mp["theta"],
                         xi=mp["xi"], rho=mp["rho"], v0=mp["v0"])


def _invert(prices: np.ndarray, S: float, K: np.ndarray, T: float, r: float,
            q: float) -> tuple[np.ndarray, np.ndarray]:
    """BS implied vols and codes, unpacked and reshaped (implied_vol is not R1); NaN unless ok."""
    n = K.size
    iv, info = implied_vol(prices, S, K, T, r, q, "call", return_info=True)
    iv = np.asarray(iv, dtype=np.float64).reshape(n)
    codes = np.asarray(info["code"]).reshape(n).astype(str)
    return np.where(codes == "ok", iv, np.nan), codes


def dynamics_smile_data(*, params=None, ratios=SMILE_RATIOS) -> DynamicsSmiles:
    """F2 plot data: one call chain priced under BS, Merton and Heston, inverted to BS IVs.

    ``params`` maps the market S, K (ATM strike), T, r, q and the blocks "bs", "merton",
    "heston" (module docstring; ``None`` -> fixtures.F2_PARAMS, resolved lazily). The chain is
    K = ratios x S; ``ratios`` are finite, > 0, strictly increasing, at least two. Raises
    ValueError for invalid ratios or parameters (naming them) and ImportError when
    ``params=None`` and the fixtures are missing.
    """
    params, source = _resolve(params, "F2_PARAMS")
    m = _market(params, ("S", "K", "T", "r", "q"))
    models = {s: _model_block(params, s) for s in _F2_SERIES}
    x = _ratios(ratios)
    S, K, T, r, q = (m[k] for k in ("S", "K", "T", "r", "q"))
    strikes = x * S

    prices, iv, codes, atm_price, atm_iv, atm_code, measures, model_ids = ({} for _ in range(8))
    diagnostics: dict[str, Any] = {"engines": {
        "bs": "dlab.greeks.bsm.price",
        "merton": "dlab.models.merton.price (series; lam, mu_j, delta explicit)",
        "heston": "dlab.models.heston.price (adaptive quadrature, keywords)"},
        "inversion": "dlab.vol.implied.implied_vol(return_info=True)",
        "n_nan_price": {}, "n_not_ok": {}}
    for s in _F2_SERIES:
        chain = _f2_price(s, strikes, m, models[s])
        atm = _f2_price(s, K, m, models[s])
        if chain.measure != atm.measure:
            raise ValueError(f"F2 {s}: the engine labels its chain {chain.measure!r} and its ATM "
                             f"value {atm.measure!r}")
        px = np.asarray(chain.price, dtype=np.float64).reshape(strikes.size)
        prices[s] = px
        iv[s], codes[s] = _invert(px, S, strikes, T, r, q)
        a_px = float(np.asarray(atm.price, dtype=np.float64))
        a_iv, a_code = _invert(np.array([a_px]), S, np.array([K]), T, r, q)
        atm_price[s], atm_iv[s], atm_code[s] = a_px, float(a_iv[0]), str(a_code[0])
        measures[s] = (validate_measure(chain.measure),)
        model_ids[s] = chain.model_id
        diagnostics["n_nan_price"][s] = int(np.count_nonzero(np.isnan(px)))
        diagnostics["n_not_ok"][s] = int(np.count_nonzero(codes[s] != "ok"))

    b, mj, h = models["bs"], models["merton"], models["heston"]
    mk = f"S = K = {S:g}" if S == K else f"S {S:g}, ATM K {K:g}"
    caption = (
        f"F2 one chain, three dynamics: Black-Scholes implied vol of European calls vs strike, "
        f"K/S ∈ [{x[0]:g}, {x[-1]:g}] ({x.size} strikes; chains priced, then inverted with "
        f"dlab.implied_vol); {mk}, T {T:g}, r {r:g}, q {q:g} (market per ERRATA DO-09: F2 does "
        f"not state it){_tag(params)}; (a) flat BS σ {b['sigma']:g}; (b) Merton λ {mj['lam']:g}, "
        f"μ_J {mj['mu_j']:g}, δ {mj['delta']:g}, diffusion σ {mj['sigma']:g}; (c) Heston "
        f"κ {h['kappa']:g}, θ {h['theta']:g}, ξ {h['xi']:g}, ρ {h['rho']:g}, v0 {h['v0']:g} "
        f"(adaptive quadrature; risk-neutral, uncalibrated); ATM call "
        f"{' / '.join(f'{atm_price[s]:.4f}' for s in _F2_SERIES)}")
    return DynamicsSmiles(
        series=_F2_SERIES, ratios=x, strikes=strikes, prices=prices, iv=iv, codes=codes,
        atm_strike=K, atm_price=atm_price, atm_iv=atm_iv, atm_code=atm_code, S=S, T=T, r=r, q=q,
        model_params=models, model_ids=model_ids, params_source=source, caption=caption,
        measures=measures, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# part B helpers: sealing plot data, texts, provenance, grids
# --------------------------------------------------------------------------------------------- #
_TEXT_FIELDS = frozenset({"units", "diagnostics", "measures"})


def _freeze_ro(x: Any) -> Any:
    """Read-only deep copy: Mapping -> MappingProxyType, list -> tuple, arrays read-only, numpy
    floats -> Python floats."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze_ro(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze_ro(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x, x.dtype)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _seal(obj: Any, *, series: Sequence[str] = ()) -> None:
    """Freeze a plot-data object in place (contract §0.5): arrays become read-only copies,
    mappings read-only, numpy scalars Python scalars; ``measures`` keys must name a field or a
    series and carry valid, non-P labels; every numeric field needs a units entry."""
    put = object.__setattr__
    names = {f.name for f in fields(obj)}
    for f in fields(obj):
        v = getattr(obj, f.name)
        if f.name in _TEXT_FIELDS:
            continue
        if isinstance(v, (bool, np.bool_)):
            put(obj, f.name, bool(v))
        elif isinstance(v, (np.ndarray, Mapping, list)):
            put(obj, f.name, _freeze_ro(v))
        elif isinstance(v, np.floating):
            put(obj, f.name, float(v))
        elif isinstance(v, np.integer):
            put(obj, f.name, int(v))
    if hasattr(obj, "measures"):
        out = {}
        for key, labels in dict(obj.measures).items():
            if key not in names and key not in series:
                raise ValueError(f"{type(obj).__name__}.measures key {key!r} names no field or "
                                 f"series")
            labels = (labels,) if isinstance(labels, str) else tuple(labels)
            if not labels:
                raise ValueError(f"{type(obj).__name__}.measures[{key!r}] is empty")
            for lab in labels:
                validate_measure(lab)
                if lab == "P" or lab.startswith("P-"):
                    raise ValueError(f"{type(obj).__name__}.measures[{key!r}]: a P label "
                                     f"{lab!r} has no place in structures figures (§0.5)")
            out[key] = labels
        put(obj, "measures", MappingProxyType(out))
    if hasattr(obj, "measure"):
        put(obj, "measure", validate_measure(obj.measure))
    put(obj, "units", MappingProxyType(dict(obj.units)))
    put(obj, "diagnostics", _freeze(dict(obj.diagnostics)))
    _require_units(obj)


def _same_shape(obj: Any, names: Sequence[str], like: str) -> None:
    shape = getattr(obj, like).shape
    bad = [n for n in names if getattr(obj, n).shape != shape]
    if bad:
        raise ValueError(f"{type(obj).__name__}: {bad} must have the shape {shape} of {like}")


def _pct_g(x: float) -> str:
    """A rate in percent without trailing zeros (display only): 0.042 -> '4.2%'."""
    text = f"{float(x):.6%}"[:-1]
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text + "%"


def _years(T: float) -> str:
    """A year fraction as text: whole years '1 y'; whole ACT/365F days '307/365 (0.8411 y)'."""
    T = float(T)
    if T == round(T):
        return f"{T:g} y"
    days = T * DAYS_PER_YEAR
    if abs(days - round(days)) <= 1e-9 * max(1.0, days):
        return f"{round(days)}/{DAYS_PER_YEAR:g} ({T:.4f} y)"
    return f"{T:.6g} y"


def _instant_text(x: Any) -> str:
    return f"{np.datetime_as_string(np.datetime64(x, 'us'), unit='m')}Z"


def _marks_text(m: Any) -> str:
    if isinstance(m, FlatVol):
        return f"flat σ {m.sigma:g}"
    if isinstance(m, LogMoneynessSkew):
        return (f"log-moneyness skew (atm {m.atm:g}, slope {m.slope:g}, floor {m.floor:g}, "
                f"F {m.forward:.4f} frozen)")
    if isinstance(m, ShiftedMarks):
        return f"{_marks_text(m.base)} shifted {m.dv:+g}"
    if isinstance(m, PerLegMarks):
        return (f"per-leg marks ({m.strikes.size} nodes, {m.interpolation}, extrapolation "
                f"{m.extrapolation})")
    return f"marks {getattr(m, 'name', type(m).__name__)!r}"


def _pricer_text(p: Any) -> str:
    """The engine and its parameters, from the pricer's own fields."""
    if isinstance(p, BSMarksPricer):
        text = f"Black-Scholes with {_marks_text(p.marks)}"
        if p.leg_marks:
            text += "; leg overrides " + ", ".join(f"{k}: {_marks_text(v)}"
                                                  for k, v in p.leg_marks.items())
        return text
    if isinstance(p, LatticePricer):
        return f"{p.method.upper()} lattice, {p.steps} steps, flat σ {p.sigma:g}"
    if isinstance(p, FDMPricer):
        grid = (f"{p.n_space}×{p.n_time}" if p.n_space is not None and p.n_time is not None
                else "auto grid")
        return (f"FDM {p.scheme} {grid}{', Rannacher' if p.rannacher else ''}, flat σ "
                f"{p.sigma:g}, one strike per call")
    if isinstance(p, MertonPricer):
        total = math.sqrt(p.sigma * p.sigma + p.lam * (p.mu_j * p.mu_j + p.delta * p.delta))
        return (f"Merton σ_diff {p.sigma:.6g}, λ {p.lam:g}, μ_J {p.mu_j:g}, δ {p.delta:g} "
                f"(total vol √(σ_diff² + λ(μ_J² + δ²)) = {total:.6g}: variance matching [H], "
                f"MC9)")
    if isinstance(p, HestonPricer):
        return (f"Heston κ {p.kappa:g}, θ {p.theta:g}, ξ {p.xi:g}, ρ {p.rho:g}, v0 {p.v0:g} "
                f"(adaptive quadrature; risk-neutral, uncalibrated; Feller 2κθ − ξ² = "
                f"{p.feller:+.4g})")
    return f"{getattr(p, 'name', type(p).__name__)} ({getattr(p, 'model_id', '?')})"


def _engine_kind(p: Any) -> str:
    """The colour identity of an engine: bs_flat, bs_marks, merton, heston or other."""
    if isinstance(p, BSMarksPricer):
        return "bs_marks" if p.has_marks else "bs_flat"
    if isinstance(p, MertonPricer):
        return "merton"
    if isinstance(p, HestonPricer):
        return "heston"
    return "other"


#: fixed categorical slots by engine identity (F2 and F6 agree; dataviz fixed order)
_ENGINE_SLOT: Mapping[str, int] = MappingProxyType({"bs_flat": 0, "bs": 0, "merton": 1,
                                                    "heston": 2, "bs_marks": 3})


def _market_text(S: float, r: float, q: float, T: float) -> str:
    return f"S {S:g}, r {r:g}, q {q:g}, T {_years(T)}"


def _provenance(*, terms: Any = None, structure: Any = None, pricer: Any = None,
                marks: Any = None, valuation: Any = None) -> list[str]:
    """Caption notes naming the ``dlab.structures.fixtures`` objects the inputs equal (by value),
    with their S13 tags and the fixture's own note. The fixtures are imported here, lazily."""
    try:
        from ..structures import fixtures as fx
    except ImportError:                                  # pragma: no cover (fixtures land at G1)
        return []
    mm, lvl = fx.MOCK_MARKET, fx.FIXTURE["ticket_b_strike_setting_level"]
    level_note = f"L {lvl['value']:g} [{lvl['tag']}; ERRATA DO-11]"
    out: list[str] = []
    if terms is not None:
        if terms == fx.ticket_a_terms(term_years=mm["term_years"]):
            out.append(f"terms: the shared mock (Ticket A [{fx.TICKET_A['tag']}] with term_years "
                       f"{mm['term_years']:g}) [{mm['tag']}: {mm['note']}]")
        elif terms == fx.ticket_a_terms():
            out.append(f"terms: Ticket A by dates [{fx.TICKET_A['tag']}]")
        elif terms == fx.ticket_b_terms():
            out.append(f"terms: Ticket B [{fx.TICKET_B['tag']}], spec ratios off {level_note}")
        elif terms == fx.ticket_b_terms(observed_strikes=True):
            out.append(f"terms: Ticket B [{fx.TICKET_B['tag']}], observed strikes, {level_note}")
    is_b = structure is not None and structure == fx.ticket_b_structure()
    if is_b:
        out.append(f"structure: Ticket B [{fx.TICKET_B['tag']}] with {level_note}")
    if marks is not None and marks == fx.mock_skew():
        out.append(f"marks: fixtures.mock_skew() [{mm['tag']}]")
    if pricer is not None:
        hit = next((k for k, p in fx.mock_pricers().items() if pricer == p), None)
        if hit is not None:
            out.append(f"pricer: fixtures.mock_pricers()[{hit!r}] [{mm['tag']}]")
        elif pricer == fx.f5_pricer():
            f5 = fx.F5_MARK
            same_day = (valuation is not None and np.datetime64(valuation, "us")
                        == structure_instant(f5["valuation"], "valuation"))
            if is_b and same_day:
                out.append(f"inputs: fixtures.F5_MARK [{f5['tag']}]: {f5['note']}")
            else:
                out.append(f"pricer: fixtures.f5_pricer() [{f5['tag']}]")
        elif pricer == fx.ticket_b_d6_pricer(pricer.spot):
            out.append(f"pricer: fixtures.ticket_b_d6_pricer({pricer.spot:g}) [{mm['tag']}]")
    return out


def _with_provenance(caption: str, notes: Sequence[str]) -> str:
    return caption + ("; " + "; ".join(notes) if notes else "")


def _with_kinks(grid: np.ndarray, kinks: Sequence[float]) -> np.ndarray:
    """A sorted grid with every kink inside [grid min, grid max] inserted exactly (grid points
    within 1e-9 K of a kink are replaced by the kink), so a polyline passes through the kinks."""
    g = np.sort(np.asarray(grid, dtype=np.float64))
    lo, hi = float(g[0]), float(g[-1])
    inside = [float(k) for k in kinks if lo <= float(k) <= hi]
    for k in inside:
        g = g[~(np.abs(g - k) <= 1e-9 * k)]
    return np.unique(np.r_[g, inside])


def _require_pricer(pricer: Any) -> None:
    if not isinstance(pricer, PackagePricer):
        raise ValueError(f"pricer must satisfy the dlab.structures PackagePricer protocol, got "
                         f"{type(pricer).__name__}")


def _require_structure(structure: Any) -> None:
    if not isinstance(structure, SetStructure):
        raise ValueError(f"structure must be a dlab.structures SetStructure (all four strikes "
                         f"set), got {type(structure).__name__}")


def _structure_label(s: SetStructure) -> str:
    ids = [x for x in (s.fund_id, s.structure_id) if x]
    return "/".join(ids) if ids else "structure"


def _strike_text(s: SetStructure) -> str:
    K = [float(k) for k in s.strikes]
    return (f"K_d {K[0]:g}, K_a {K[1]:g}, K_b {K[2]:g}, K_c {K[3]:.6g}; ref {s.reference:g}, "
            f"L {s.level:g}")


def _band_and_kinks(s: SetStructure) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """(buffer band (K_b/ref − 1, K_a/ref − 1), kinks (K_d, K_b, K_a, K_c), kink returns,
    cap vs ref, cap vs L) of a set structure."""
    ref = float(s.reference)
    K_d, K_a, K_b, K_c = (float(k) for k in s.strikes)
    kinks = np.array([K_d, K_b, K_a, K_c])
    return (np.array([K_b / ref - 1.0, K_a / ref - 1.0]), kinks, kinks / ref - 1.0,
            float(s.cap_vs_reference), float(s.cap_vs_level))


_UNIT_RATIO_L = "dimensionless: strike / strike-setting level L"
_UNIT_RET_REF = f"{UNITS['return']} vs the reference"
_UNIT_INSTANT = "UTC instant (datetime64[us])"
_UNIT_BAND = f"{UNITS['return']}: (K_b/ref − 1, K_a/ref − 1), the buffer band in spot return"
_UNIT_KINKS = f"{UNITS['strike']}: (K_d, K_b, K_a, K_c), the expiry kinks"
_UNIT_KINK_RET = f"{UNITS['return']}: kinks / ref − 1"


# --------------------------------------------------------------------------------------------- #
# F3 package cost vs plug strike
# --------------------------------------------------------------------------------------------- #
_F3_UNITS: Mapping[str, str] = MappingProxyType({
    "ratios": _UNIT_RATIO_L, "strikes": f"{UNITS['strike']}: ratios × L",
    "call": f"{UNITS['price']}: C(K), role 'cap'",
    "cost": f"{UNITS['price']}: Π(K) = fixed − C(K)",
    "fixed": f"{UNITS['price']}: C(K_d) + P(K_a) − P(K_b)",
    "fixed_legs": f"{UNITS['price']}: per fixed role (deep call, buffer_start put, buffer_end put)",
    "fixed_strikes": f"{UNITS['strike']}: per fixed role (ratio × L)",
    "budget": f"{UNITS['price']}: m × ref",
    "required_credit": f"{UNITS['price']}: c* = fixed − budget",
    "plug": f"{UNITS['strike']}: K_plug from solve_plug (NaN if the solve failed)",
    "plug_ratio": _UNIT_RATIO_L + " (K_plug / L)",
    "cap_vs_level": f"{UNITS['cap']}: K_plug / L − 1 (D6, primary)",
    "cap_vs_reference": f"{UNITS['cap']}: K_plug / ref − 1",
    "cost_at_plug": f"{UNITS['price']}: Π(K_plug), equal to the budget to the solve tolerance",
    "reference": UNITS["spot"] + ": budget reference ref",
    "level": UNITS["spot"] + ": strike-setting level L", "multiplier": "fraction m",
    "spot": UNITS["spot"] + ": pricing spot", "r": UNITS["rate"], "q": _UNIT_Q, "T": UNITS["T"],
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CostCurve:
    """F3 "package cost vs plug strike": Π(K) = fixed − C(K) over K = ratio × L, the budget line
    m ref and the solved plug (the intersection). Arrays (n,): ``ratios`` (K/L), ``strikes``,
    ``call`` (C(K)), ``cost`` (Π). The fixed legs (per role, priced once), ``fixed``, ``budget``,
    ``required_credit`` (c*), the solve (``plug``, ``plug_ratio``, both caps, ``cost_at_plug``;
    NaN after a typed solve failure), the market and terms. Measure: the pricer's."""

    ratios: np.ndarray
    strikes: np.ndarray
    call: np.ndarray
    cost: np.ndarray
    fixed: float
    fixed_legs: Mapping[str, float]
    fixed_strikes: Mapping[str, float]
    budget: float
    required_credit: float
    plug: float
    plug_ratio: float
    cap_vs_level: float
    cap_vs_reference: float
    cost_at_plug: float
    reference: float
    level: float
    multiplier: float
    spot: float
    r: float
    q: float
    T: float
    pricer_name: str
    caption: str
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: _F3_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self)
        if self.ratios.ndim != 1:
            raise ValueError(f"CostCurve.ratios must be one-dimensional, got {self.ratios.shape}")
        _same_shape(self, ("strikes", "call", "cost"), "ratios")


def _leg_price(pricer: Any, K: float, right: str, role: str) -> float:
    v = float(np.asarray(pricer.price(K, right, role=role), dtype=np.float64).reshape(-1)[0])
    if not math.isfinite(v):
        raise ValueError(f"pricer returned NaN at K={K:.10g} ({right}, role {role!r}; F3 fixed "
                         f"leg): the cost curve needs every fixed leg")
    return v


def cost_curve_data(terms, pricer, *, ratios=np.linspace(1.02, 1.5, 241)) -> CostCurve:
    """F3 plot data: Π(K) = fixed − C(K) on K = ratios × L, the budget m ref and the plug.

    ``terms`` is a BufferCapTerms and ``pricer`` a PackagePricer at its trade date (|T − T_term|
    <= CLOCK_ATOL, else ClockError). ``ratios`` are K/L: finite, > 0, strictly increasing, at
    least two. The plug comes from ``solve_plug(terms, pricer)`` (default bracket and xtol); a
    PlugExistenceError or MarksArbitrageError leaves the curve and gives a NaN plug with the
    failure in diagnostics["solve_failure"]. Raises ValueError for invalid input (naming it).
    """
    if not isinstance(terms, BufferCapTerms):
        raise ValueError(f"terms must be a dlab.structures BufferCapTerms (ratio terms with the "
                         f"cap solved), got {type(terms).__name__}")
    _require_pricer(pricer)
    x = _ratios(ratios)
    L, ref, m = float(terms.level), float(terms.reference), float(terms.multiplier)
    S, r, q, T = (float(getattr(pricer, k)) for k in ("spot", "r", "q", "T"))
    T_term, clock = terms.term()
    if not abs(T - T_term) <= CLOCK_ATOL:
        raise ClockError(kind="mismatch", clock=clock,
                         values={"pricer_T": T, "T_term": T_term,
                                 "trade_instant": terms.trade_instant})
    legs = terms.fixed_legs()
    fixed_legs = {leg.role: _leg_price(pricer, float(leg.strike), leg.right, leg.role)
                  for leg in legs}
    fixed_strikes = {leg.role: float(leg.strike) for leg in legs}
    fixed = fixed_legs["deep"] + fixed_legs["buffer_start"] - fixed_legs["buffer_end"]
    strikes = x * L
    call = np.asarray(pricer.price(strikes, "call", role="cap"), dtype=np.float64)
    call = call.reshape(strikes.shape)
    cost = fixed - call
    budget = float(terms.budget)
    diagnostics: dict[str, Any] = {
        "n_nan": int(np.count_nonzero(~np.isfinite(cost))), "clock": clock, "T_term": T_term,
        "solve": "dlab.structures.roll.solve_plug(terms, pricer) (default bracket and xtol)",
        "basis": "strikes and plug ratio vs L (D6); caps vs L (primary) and ref",
        "marks_name": getattr(getattr(pricer, "marks", None), "name", None),
        "model_id": pricer.model_id,
    }
    try:
        roll = solve_plug(terms, pricer)
    except (PlugExistenceError, MarksArbitrageError) as exc:
        roll = None
        diagnostics["solve_failure"] = {
            "type": type(exc).__name__,
            "case": getattr(exc, "case", None), "at_K": getattr(exc, "at_K", None),
            "message": str(exc)}
    if roll is not None:
        plug = float(roll.plug_strike)
        cap_L, cap_ref = float(roll.cap_vs_level), float(roll.cap_vs_reference)
        cost_plug = fixed - float(np.asarray(pricer.price(plug, "call", role="cap"),
                                             dtype=np.float64).reshape(-1)[0])
        diagnostics["fixed_cost_vs_solve"] = fixed - float(roll.fixed_cost)
        diagnostics["solve_diagnostics"] = {k: roll.diagnostics[k] for k in
                                            ("bracket", "expanded", "iterations",
                                             "function_calls", "budget_residual")}
        solved = (f"the intersection is the solve: plug {plug:.4f} (K/L {plug / L:.6f}), cap "
                  f"{cap_L:.4%} vs L ({cap_ref:.4%} vs ref; D6)")
    else:
        plug = cap_L = cap_ref = cost_plug = math.nan
        f = diagnostics["solve_failure"]
        what = f"case {f['case']!r}" if f["case"] is not None else f"at K {f['at_K']:.6g}"
        solved = f"no plug: {f['type']} {what} ({f['message']})"
    level_text = f"L {L:g} = ref" if L == ref else f"L {L:g}, ref {ref:g}"
    caption = _with_provenance(
        f"F3 package cost vs cap strike: Π(K) = fixed − C(K), fixed = C(K_d) + P(K_a) − P(K_b) = "
        f"{fixed:.6f} (K_d {fixed_strikes['deep']:g}, K_a {fixed_strikes['buffer_start']:g}, "
        f"K_b {fixed_strikes['buffer_end']:g}); K/L ∈ [{x[0]:g}, {x[-1]:g}] ({x.size} strikes; "
        f"{level_text}); budget line m·ref = {m:g} × {ref:g} = {budget:.6f}; {solved}; pricer "
        f"{pricer.name} ({pricer.measure}, {pricer.model_id}): {_pricer_text(pricer)}; "
        f"{_market_text(S, r, q, T)}",
        _provenance(terms=terms, pricer=pricer))
    return CostCurve(
        ratios=x, strikes=strikes, call=call, cost=cost, fixed=fixed, fixed_legs=fixed_legs,
        fixed_strikes=fixed_strikes, budget=budget, required_credit=fixed - budget, plug=plug,
        plug_ratio=plug / L, cap_vs_level=cap_L, cap_vs_reference=cap_ref, cost_at_plug=cost_plug,
        reference=ref, level=L, multiplier=m, spot=S, r=r, q=q, T=T, pricer_name=str(pricer.name),
        caption=caption, measure=pricer.measure, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# F4 defined-outcome payoff (D7 accrual and the static sleeve)
# --------------------------------------------------------------------------------------------- #
_F4_SERIES: tuple[str, ...] = ("d7", "static")
_F4_UNITS: Mapping[str, str] = MappingProxyType({
    "S_T": f"{UNITS['spot']}: expiry spot grid (kinks inserted)",
    "spot_return": f"{_UNIT_RET_REF}: S_T/ref − 1 (the SPY return)",
    "nav_T_d7": f"{UNITS['nav']}: Σ side × payoff + sleeve_T, D7 sleeve",
    "nav_T_static": f"{UNITS['nav']}: Σ side × payoff + (1 − m) ref, no accrual (DO-04)",
    "fund_return_d7": f"{_UNIT_RET_REF}: nav_T_d7/ref − 1",
    "fund_return_static": f"{_UNIT_RET_REF}: nav_T_static/ref − 1",
    "sleeve": f"{UNITS['sleeve']}: sleeve_T per series (d7, static)",
    "sleeve_rate": f"{UNITS['rate']}: r_s per series",
    "expense_rate": f"{UNITS['rate']}: e per series (continuous drag on the sleeve, D7)",
    "plateaus": f"{UNITS['return']}: upside, buffer, shift_below_buffer_end per series (DO-04)",
    "bounds": f"{UNITS['return']}: lower, upper fund-return bounds over S_T >= K_b per series",
    "buffer_band": _UNIT_BAND, "kinks": _UNIT_KINKS, "kink_returns": _UNIT_KINK_RET,
    "cap_return": f"{UNITS['cap']}: K_c/ref − 1 (cap vs ref, where the cap is marked)",
    "cap_vs_level": f"{UNITS['cap']}: K_c/L − 1 (D6, primary)",
    "reference": UNITS["spot"] + ": reference ref", "level": UNITS["spot"] + ": level L",
    "T_term": UNITS["T"] + ": trade to expiry", "pricing_rate": UNITS["rate"],
})


@dataclass(frozen=True, kw_only=True, eq=False)
class PayoffFigureData:
    """F4 "defined-outcome payoff": expiry fund return vs spot return (both vs ref) with the D7
    cash sleeve (``series`` "d7", solid) and the static sleeve (r_s = e = 0, "static", dashed;
    ERRATA DO-04). Arrays (n,): ``S_T`` (kinks inserted), ``spot_return``, ``nav_T_d7``,
    ``nav_T_static``, ``fund_return_d7``, ``fund_return_static``. Per series (mappings):
    ``sleeve``, ``sleeve_rate``, ``sleeve_rate_source``, ``expense_rate``, ``plateaus``,
    ``bounds``. ``buffer_band`` (2,), ``kinks`` (4,), ``kink_returns`` (4,), ``cap_return``,
    ``cap_vs_level``, the levels, T_term, clock, pricing_rate. Mixed measures (§0.5)."""

    series: tuple[str, ...]
    S_T: np.ndarray
    spot_return: np.ndarray
    nav_T_d7: np.ndarray
    nav_T_static: np.ndarray
    fund_return_d7: np.ndarray
    fund_return_static: np.ndarray
    sleeve: Mapping[str, float]
    sleeve_rate: Mapping[str, float]
    sleeve_rate_source: Mapping[str, str]
    expense_rate: Mapping[str, float]
    plateaus: Mapping[str, Mapping[str, float]]
    bounds: Mapping[str, Mapping[str, float]]
    buffer_band: np.ndarray
    kinks: np.ndarray
    kink_returns: np.ndarray
    cap_return: float
    cap_vs_level: float
    reference: float
    level: float
    T_term: float
    clock: str
    pricing_rate: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _F4_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "series", tuple(self.series))
        _seal(self, series=self.series)
        if self.S_T.ndim != 1:
            raise ValueError(f"PayoffFigureData.S_T must be one-dimensional, got {self.S_T.shape}")
        _same_shape(self, ("spot_return", "nav_T_d7", "nav_T_static", "fund_return_d7",
                           "fund_return_static"), "S_T")


def _s_ratio(s_ratio: Any) -> tuple[float, float]:
    bad = f"s_ratio must be a pair (lo, hi) of finite S_T/ref ratios with 0 <= lo < hi, got {s_ratio!r}"
    if isinstance(s_ratio, (str, bytes)) or not isinstance(s_ratio, (Sequence, np.ndarray)) \
            or len(s_ratio) != 2 or any(_is_bool(v) for v in s_ratio):
        raise ValueError(bad)
    try:
        lo, hi = (_number(v, "s_ratio") for v in s_ratio)
    except ValueError:
        raise ValueError(bad) from None
    if not 0.0 <= lo < hi:
        raise ValueError(bad)
    return lo, hi


def _count(n: Any, name: str, minimum: int) -> int:
    if _is_bool(n) or not isinstance(n, (int, np.integer)) or int(n) < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {n!r}")
    return int(n)


def payoff_figure_data(structure, *, pricing_rate, s_ratio=(0.6, 1.4), n=401) -> PayoffFigureData:
    """F4 plot data: the expiry payoff of ``structure`` (a SetStructure) under the D7 sleeve at
    ``pricing_rate`` (the structure's sleeve_rate wins when set; ``mark.payoff_profile``) and
    under the static sleeve (r_s = e = 0, ERRATA DO-04), on n spots over s_ratio × ref with the
    kinks inserted. Raises ValueError for invalid input (naming it)."""
    _require_structure(structure)
    if pricing_rate is None:
        raise ValueError("pricing_rate is required (the D7 sleeve accrues at the pricing rate "
                         "unless the structure sets sleeve_rate)")
    r = _number(pricing_rate, "pricing_rate")
    lo, hi = _s_ratio(s_ratio)
    n = _count(n, "n", 2)
    ref, L = float(structure.reference), float(structure.level)
    band, kinks, kink_ret, cap_ref, cap_L = _band_and_kinks(structure)
    S_T = _with_kinks(np.linspace(lo, hi, n) * ref, kinks)
    static = dataclasses.replace(structure, sleeve_rate=0.0, expense_rate=0.0)
    prof = {"d7": payoff_profile(structure, S_T=S_T, pricing_rate=r),
            "static": payoff_profile(static, S_T=S_T, pricing_rate=r)}
    d7, st = prof["d7"], prof["static"]
    measures = {"nav_T_d7": d7.measures["nav_T"], "nav_T_static": st.measures["nav_T"],
                "fund_return_d7": d7.measures["fund_return"],
                "fund_return_static": st.measures["fund_return"],
                "plateaus": d7.measures["plateaus"], "bounds": d7.measures["bounds"],
                "sleeve": d7.measures["sleeve_T"]}
    p7, p0 = d7.plateaus, st.plateaus
    caption = _with_provenance(
        f"F4 defined-outcome payoff at expiry: fund return vs SPY (spot) return, both vs the "
        f"reference {ref:g} ({_structure_label(structure)}: {_strike_text(structure)}); buffer "
        f"band [{band[0]:+.2%}, {band[1]:+.2%}] of spot return shaded (K_b/ref − 1, K_a/ref − 1); "
        f"cap K_c marked at {cap_ref:+.4%} vs ref ({cap_L:+.4%} vs L, D6); 45° line = SPY; "
        f"solid: D7 cash sleeve (1 − m)·ref·e^((r_s − e)T) at r_s = {_pct_g(d7.sleeve_rate)} "
        f"({d7.sleeve_rate_source}), e {d7.expense_rate:g}, over T {_years(d7.T_term)}: sleeve_T "
        f"{d7.sleeve_T:.6f}, plateaus upside {p7['upside']:+.4%}, buffer {p7['buffer']:+.4%}, "
        f"shift below K_b {p7['shift_below_buffer_end']:+.4%}; dashed: static sleeve "
        f"(1 − m)·ref = {st.sleeve_T:.6f}, no accrual (r_s = 0, e = 0; ERRATA DO-04): "
        f"{p0['upside']:+.4%} / {p0['buffer']:+.4%} / {p0['shift_below_buffer_end']:+.4%}; upper "
        f"bound cap + (1 − m)e^((r_s − e)T) − K_d/ref, not cap + (1 − m) (ERRATA DO-04, DO-19)",
        _provenance(structure=structure))
    return PayoffFigureData(
        series=_F4_SERIES, S_T=S_T, spot_return=d7.spot_return, nav_T_d7=d7.nav_T,
        nav_T_static=st.nav_T, fund_return_d7=d7.fund_return, fund_return_static=st.fund_return,
        sleeve={s: prof[s].sleeve_T for s in _F4_SERIES},
        sleeve_rate={s: prof[s].sleeve_rate for s in _F4_SERIES},
        sleeve_rate_source={s: prof[s].sleeve_rate_source for s in _F4_SERIES},
        expense_rate={s: prof[s].expense_rate for s in _F4_SERIES},
        plateaus={s: dict(prof[s].plateaus) for s in _F4_SERIES},
        bounds={s: dict(prof[s].bounds) for s in _F4_SERIES}, buffer_band=band, kinks=kinks,
        kink_returns=kink_ret, cap_return=cap_ref, cap_vs_level=cap_L, reference=ref, level=L,
        T_term=d7.T_term, clock=d7.clock, pricing_rate=r, caption=caption, measures=measures,
        diagnostics={"payoff_profile": "dlab.structures.mark.payoff_profile",
                     "static": "dataclasses.replace(structure, sleeve_rate=0.0, expense_rate=0.0)",
                     "note_d7": d7.note, "n_grid": n, "s_ratio": (lo, hi)})


# --------------------------------------------------------------------------------------------- #
# F5 the mark walks down to the outcome
# --------------------------------------------------------------------------------------------- #
_F5_UNITS: Mapping[str, str] = MappingProxyType({
    "spots": f"{UNITS['spot']}: pricing spots of the mark curve (input grid)",
    "spot_return": f"{_UNIT_RET_REF}: spots/ref − 1",
    "package": f"{UNITS['price']}: package mark per share (sticky strike, remaining T)",
    "nav": f"{UNITS['nav']}: package + sleeve(t)", "fund_return": f"{_UNIT_RET_REF}: nav/ref − 1",
    "payoff_spots": f"{UNITS['spot']}: expiry spots (the spot grid with the kinks inserted)",
    "payoff_spot_return": f"{_UNIT_RET_REF}: payoff_spots/ref − 1",
    "payoff": f"{UNITS['nav']}: expiry NAV Σ side × payoff + sleeve_T",
    "payoff_return": f"{_UNIT_RET_REF}: payoff/ref − 1",
    "today_spot": UNITS["spot"] + ": the pricer's spot",
    "today_spot_return": f"{_UNIT_RET_REF}: today_spot/ref − 1",
    "today_package": f"{UNITS['price']}: mark_structure package at today's spot",
    "today_nav": f"{UNITS['nav']}: mark_structure NAV at today's spot",
    "today_return": f"{_UNIT_RET_REF}: today_nav/ref − 1",
    "sleeve": f"{UNITS['sleeve']}: sleeve at t (D7)", "sleeve_T": f"{UNITS['sleeve']}: at expiry",
    "sleeve_rate": UNITS["rate"] + ": r_s (D7)",
    "T_years": UNITS["T"] + ": remaining (the pricer's T)", "t_elapsed": UNITS["t_elapsed"],
    "T_term": UNITS["T"] + ": trade to expiry",
    "valuation": _UNIT_INSTANT, "as_of": _UNIT_INSTANT,
    "kinks": _UNIT_KINKS, "kink_returns": _UNIT_KINK_RET, "buffer_band": _UNIT_BAND,
    "cap_return": f"{UNITS['cap']}: K_c/ref − 1", "reference": UNITS["spot"] + ": reference",
    "level": UNITS["spot"] + ": level L",
    "deep_leg_ok": "bool: the S5 deep-leg check of the mark at today's spot",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MarkWalkData:
    """F5 "the mark walks down to the outcome": the current mark across spot (sticky strike,
    remaining T) against the expiry outcome, and today's mark. Arrays (n,): ``spots``,
    ``spot_return``, ``package``, ``nav``, ``fund_return`` (``mark_curve``); arrays (m,):
    ``payoff_spots`` (spots with the kinks), ``payoff_spot_return``, ``payoff``,
    ``payoff_return`` (``payoff_profile``); today's point (``mark_structure``); the sleeve at t
    and at expiry; the clock; kinks, band and cap. Mixed measures (§0.5)."""

    spots: np.ndarray
    spot_return: np.ndarray
    package: np.ndarray
    nav: np.ndarray
    fund_return: np.ndarray
    payoff_spots: np.ndarray
    payoff_spot_return: np.ndarray
    payoff: np.ndarray
    payoff_return: np.ndarray
    today_spot: float
    today_spot_return: float
    today_package: float
    today_nav: float
    today_return: float
    sleeve: float
    sleeve_T: float
    sleeve_rate: float
    sleeve_rate_source: str
    T_years: float
    t_elapsed: float
    T_term: float
    valuation: np.datetime64
    as_of: np.datetime64
    kinks: np.ndarray
    kink_returns: np.ndarray
    buffer_band: np.ndarray
    cap_return: float
    reference: float
    level: float
    pricer_name: str
    model_id: str
    deep_leg_ok: bool
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _F5_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self)
        _same_shape(self, ("spot_return", "package", "nav", "fund_return"), "spots")
        _same_shape(self, ("payoff_spot_return", "payoff", "payoff_return"), "payoff_spots")


def mark_walk_data(structure, pricer, *, valuation, spots) -> MarkWalkData:
    """F5 plot data: ``mark.mark_curve`` over ``spots`` at ``valuation`` (sticky strike, forward
    frozen, remaining T = pricer.T), ``mark.payoff_profile`` at expiry (same sleeve rate) on the
    spots with the kinks inserted, and ``mark.mark_structure`` at the pricer's spot. Clock and
    deep-leg failures raise as in those functions (ClockError, DeepLegError)."""
    _require_structure(structure)
    _require_pricer(pricer)
    if valuation is None:
        raise ValueError("valuation is required (the mark date; F5 marks one day)")
    curve = mark_curve(structure, pricer, spots=spots, valuation=valuation)
    mark = mark_structure(structure, pricer, valuation=valuation)
    ref, L = float(structure.reference), float(structure.level)
    band, kinks, kink_ret, cap_ref, _ = _band_and_kinks(structure)
    finite = curve.spots[np.isfinite(curve.spots)]
    if finite.size == 0:
        raise ValueError("spots has no finite spot to draw")
    pay_grid = _with_kinks(finite, kinks)
    prof = payoff_profile(structure, S_T=pay_grid, pricing_rate=float(pricer.r))
    S = float(pricer.spot)
    measures = {
        "package": curve.measures["package_value"],
        "nav": curve.measures["fund_nav_per_ref_share"],
        "fund_return": curve.measures["fund_return"],
        "payoff": prof.measures["nav_T"], "payoff_return": prof.measures["fund_return"],
        "today_package": mark.measures["package_value_share"],
        "today_nav": mark.measures["fund_nav_per_ref_share"],
        "today_return": mark.measures["fund_nav_per_ref_share"],
        "sleeve": mark.measures["sleeve_per_share"], "sleeve_T": prof.measures["sleeve_T"],
    }
    today_ret = mark.fund_nav_per_ref_share / ref - 1.0
    caption = _with_provenance(
        f"F5 the mark walks down to the outcome: {_structure_label(structure)} "
        f"({_strike_text(structure)}) marked on {_instant_text(mark.valuation)} at spot {S:g} "
        f"(spot/ref − 1 = {S / ref - 1.0:+.4%}); T = {_years(mark.T_years)} remaining, t = "
        f"{_years(mark.t_elapsed)} elapsed of {_years(prof.T_term)}; sticky-strike revaluation "
        f"(σ_i frozen at the base marks, forward frozen): {_pricer_text(pricer)}; r {pricer.r:g}, "
        f"q {pricer.q:g}; D7 sleeve at t: {mark.sleeve_per_share:.6f} per reference share (r_s = "
        f"{_pct_g(mark.sleeve_rate)}, {mark.sleeve_rate_source}); lines: the expiry outcome "
        f"(payoff + sleeve_T {prof.sleeve_T:.6f}) and the current mark NAV (package + sleeve) "
        f"across spot, both vs ref; point at today's spot: package "
        f"{mark.package_value_share:.6f}, NAV {mark.fund_nav_per_ref_share:.6f} (fund return "
        f"{today_ret:+.4%})",
        _provenance(structure=structure, pricer=pricer, valuation=mark.valuation))
    return MarkWalkData(
        spots=curve.spots, spot_return=curve.spots / ref - 1.0, package=curve.package_value,
        nav=curve.fund_nav_per_ref_share, fund_return=curve.fund_return, payoff_spots=prof.S_T,
        payoff_spot_return=prof.spot_return, payoff=prof.nav_T, payoff_return=prof.fund_return,
        today_spot=S, today_spot_return=S / ref - 1.0, today_package=mark.package_value_share,
        today_nav=mark.fund_nav_per_ref_share, today_return=today_ret,
        sleeve=mark.sleeve_per_share, sleeve_T=prof.sleeve_T, sleeve_rate=mark.sleeve_rate,
        sleeve_rate_source=mark.sleeve_rate_source, T_years=mark.T_years,
        t_elapsed=mark.t_elapsed, T_term=prof.T_term, valuation=mark.valuation, as_of=mark.as_of,
        kinks=kinks, kink_returns=kink_ret, buffer_band=band, cap_return=cap_ref, reference=ref,
        level=L, pricer_name=str(pricer.name), model_id=str(pricer.model_id),
        deep_leg_ok=mark.deep_leg_ok, caption=caption, measures=measures,
        diagnostics={"curve": "dlab.structures.mark.mark_curve",
                     "today": "dlab.structures.mark.mark_structure (on_deep_leg='raise')",
                     "payoff": "dlab.structures.mark.payoff_profile",
                     "curve_deep_leg_ok": curve.deep_leg_ok, "vol_move": curve.vol_move,
                     "outcome": dict(mark.outcome),
                     "outcome_region": mark.diagnostics.get("outcome_region")})


# --------------------------------------------------------------------------------------------- #
# F6 engine smiles with the structure strikes marked
# --------------------------------------------------------------------------------------------- #
_F6_UNITS: Mapping[str, str] = MappingProxyType({
    "strikes": f"{UNITS['strike']}: smile strikes (shared by every row)",
    "ratios": "dimensionless: strike / reference",
    "prices": f"{UNITS['price']}: call values per series",
    "iv": f"{UNITS['iv']} per series; NaN where the implied_vol code is not 'ok'",
    "codes": "text: implied_vol status code per strike, per series",
    "structure_strikes": f"{UNITS['strike']}: K_a, K_b and the row's own K_plug, per series",
    "structure_iv": f"{UNITS['iv']}: blotter IVs at K_a, K_b (puts), K_plug (call), per series",
    "put_ratios": "dimensionless: (K_b/ref, K_a/ref), the buffer-put markers",
    "plug_zone": "dimensionless: [min, max] of every row's K_plug / ref",
    "plugs": f"{UNITS['strike']}: K_plug per series",
    "caps": f"{UNITS['cap']}: cap_vs_level per series (D6)",
    "reference": UNITS["spot"] + ": reference", "level": UNITS["spot"] + ": level L",
    "spot": UNITS["spot"] + ": pricing spot", "r": UNITS["rate"], "q": _UNIT_Q, "T": UNITS["T"],
})


@dataclass(frozen=True, kw_only=True, eq=False)
class EngineSmileData:
    """F6 "smile per engine with structure strikes marked": the BS implied vols of each model
    row's calls (``series`` = model row names in table order). Grid arrays (n,): ``strikes``,
    ``ratios`` (K/ref). Per series: ``prices``, ``iv``, ``codes`` (n,), ``structure_strikes`` and
    ``structure_iv`` {K_a, K_b, K_plug}, ``plugs``, ``caps``, ``model_ids``, ``pricer_names``,
    ``engine_kinds``. ``put_ratios`` (2,), ``plug_zone`` (2,), ``excluded`` (method-check rows).
    Mixed: ``measures`` maps each series to (row.measure,)."""

    series: tuple[str, ...]
    strikes: np.ndarray
    ratios: np.ndarray
    prices: Mapping[str, np.ndarray]
    iv: Mapping[str, np.ndarray]
    codes: Mapping[str, np.ndarray]
    structure_strikes: Mapping[str, Mapping[str, float]]
    structure_iv: Mapping[str, Mapping[str, float]]
    put_ratios: np.ndarray
    plug_zone: np.ndarray
    plugs: Mapping[str, float]
    caps: Mapping[str, float]
    model_ids: Mapping[str, str]
    pricer_names: Mapping[str, str]
    engine_kinds: Mapping[str, str]
    excluded: tuple[str, ...]
    reference: float
    level: float
    spot: float
    r: float
    q: float
    T: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _F6_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "series", tuple(self.series))
        object.__setattr__(self, "excluded", tuple(self.excluded))
        _seal(self, series=self.series)
        if set(self.measures) != set(self.series):
            raise ValueError(f"EngineSmileData.measures must have one entry per series "
                             f"{self.series}")
        for name in ("prices", "iv", "codes"):
            m = getattr(self, name)
            if set(m) != set(self.series) or any(m[s].shape != self.strikes.shape
                                                 for s in self.series):
                raise ValueError(f"EngineSmileData.{name} needs one {self.strikes.shape} array "
                                 f"per series {self.series}")


def engine_smile_data(table) -> EngineSmileData:
    """F6 plot data from a ``compare_engines`` EngineTable: the implied smile of every model row
    (method-check rows are listed in ``excluded``), the buffer-put markers K_b/ref and K_a/ref,
    each row's IVs at K_a, K_b and its own plug, and the plug zone [min, max] K_plug/ref over all
    rows. Raises ValueError for a non-table, a table without model rows, or rows whose smiles
    use different strikes."""
    if not isinstance(table, EngineTable):
        raise ValueError(f"table must be a dlab.structures EngineTable (compare_engines), got "
                         f"{type(table).__name__}")
    rows = [x for x in table.rows if x.kind == "model"]
    excluded = tuple(x.name for x in table.rows if x.kind != "model")
    if not rows:
        raise ValueError(f"table has no model rows to draw (kinds "
                         f"{sorted({x.kind for x in table.rows})})")
    strikes = np.asarray(rows[0].smile.strikes, dtype=np.float64)
    for x in rows[1:]:
        if x.smile.strikes.shape != strikes.shape or not np.array_equal(x.smile.strikes, strikes):
            raise ValueError(f"table rows {rows[0].name!r} and {x.name!r} carry smiles on "
                             f"different strikes; F6 needs one strike grid")
    first = rows[0].roll
    terms, structure = first.terms, first.structure
    ref, L = float(terms.reference), float(terms.level)
    K = [float(k) for k in structure.strikes]
    K_a, K_b = K[1], K[2]
    all_plugs = np.array([float(x.plug) for x in table.rows])
    zone = np.array([all_plugs.min() / ref, all_plugs.max() / ref])
    series = tuple(x.name for x in rows)
    by = {x.name: x for x in rows}

    def siv(x: Any) -> dict[str, float]:
        return {k: (math.nan if x.structure_iv.get(k) is None else float(x.structure_iv[k]))
                for k in ("K_a", "K_b", "K_plug")}

    parts = [f"{s}: {_pricer_text(by[s].roll.pricer)}" for s in series]
    market = _market_text(first.spot, first.r, first.q, first.T)
    mock_keys = []
    try:
        from ..structures import fixtures as fx
        mp = fx.mock_pricers()
        mock_keys = [x.name for x in table.rows if x.name in mp and x.roll.pricer == mp[x.name]]
        mock_note = (f"rows {', '.join(mock_keys)}: fixtures.mock_pricers() "
                     f"[{fx.MOCK_MARKET['tag']}]") if mock_keys else None
    except ImportError:                                  # pragma: no cover (fixtures land at G1)
        mock_note = None
    notes = _provenance(terms=terms) + ([mock_note] if mock_note else [])
    caption = _with_provenance(
        f"F6 smile per engine with the structure strikes marked: Black-Scholes implied vol of "
        f"each model row's calls vs K/ref ∈ [{strikes[0] / ref:.2f}, {strikes[-1] / ref:.2f}] "
        f"({strikes.size} strikes; ref {ref:g}, L {L:g}; {market}); "
        + "; ".join(parts)
        + f"; vertical markers at the buffer puts K_b {K_b:g} ({K_b / ref:.2%} of ref) and K_a "
        f"{K_a:g} ({K_a / ref:.2%}); shaded plug zone {zone[0]:.2%}–{zone[1]:.2%} of ref = the "
        f"span of the solved plugs of all {all_plugs.size} rows (computed from the table rows; "
        f"not the band typed in SPEC §4 F6); dots: each engine's IV at K_a, "
        f"K_b and its own plug; method-check rows ({', '.join(excluded) or 'none'}) price the "
        f"flat-σ BS model by another method and are not drawn (their Δcap is in T1); cap "
        f"differences across engines are the vol differences at the structure strikes",
        notes)
    return EngineSmileData(
        series=series, strikes=strikes, ratios=strikes / ref,
        prices={s: by[s].smile.prices for s in series}, iv={s: by[s].smile.iv for s in series},
        codes={s: by[s].smile.codes for s in series},
        structure_strikes={s: {"K_a": K_a, "K_b": K_b, "K_plug": float(by[s].plug)}
                           for s in series},
        structure_iv={s: siv(by[s]) for s in series}, put_ratios=np.array([K_b / ref, K_a / ref]),
        plug_zone=zone, plugs={s: float(by[s].plug) for s in series},
        caps={s: float(by[s].cap_vs_level) for s in series},
        model_ids={s: by[s].model_id for s in series},
        pricer_names={s: by[s].pricer_name for s in series},
        engine_kinds={s: _engine_kind(by[s].roll.pricer) for s in series}, excluded=excluded,
        reference=ref, level=L, spot=float(first.spot), r=float(first.r), q=float(first.q),
        T=float(first.T), caption=caption, measures={s: (by[s].measure,) for s in series},
        diagnostics={"source": "EngineRow.smile (implied_smile) and EngineRow.structure_iv",
                     "plug_zone": "[min, max] of every table row's plug / reference (computed)",
                     "n_not_ok": {s: int(np.count_nonzero(by[s].smile.codes != "ok"))
                                  for s in series},
                     "all_plugs": {x.name: float(x.plug) for x in table.rows}})


# --------------------------------------------------------------------------------------------- #
# F7 cap vs vol level and skew slope
# --------------------------------------------------------------------------------------------- #
_F7_UNITS: Mapping[str, str] = MappingProxyType({
    "atm_grid": UNITS["vol"] + ": σ_ATM of the left panel",
    "atm_cap": f"{UNITS['cap']}: cap_vs_level (D6) per σ_ATM (NaN where the solve failed)",
    "atm_cap_vs_reference": f"{UNITS['cap']}: cap vs ref per σ_ATM",
    "atm_plug": f"{UNITS['strike']}: K_plug per σ_ATM",
    "slope_grid": "dimensionless: skew slope s of the right panel",
    "slope_cap": f"{UNITS['cap']}: cap_vs_level (D6) per slope (NaN where the solve failed)",
    "slope_cap_vs_reference": f"{UNITS['cap']}: cap vs ref per slope",
    "slope_plug": f"{UNITS['strike']}: K_plug per slope",
    "base_atm": UNITS["vol"] + ": the marks' σ_ATM", "base_slope": "dimensionless: the marks' slope",
    "base_cap": f"{UNITS['cap']}: cap_vs_level at the base marks",
    "base_cap_vs_reference": f"{UNITS['cap']}: cap vs ref at the base marks",
    "base_plug": f"{UNITS['strike']}: K_plug at the base marks",
    "floor": UNITS["vol"] + ": skew floor", "forward": UNITS["spot"] + ": the frozen forward F",
    "n_failures": "count of failed points per panel (atm, slope)",
    "reference": UNITS["spot"] + ": reference", "level": UNITS["spot"] + ": level L",
    "multiplier": "fraction m", "spot": UNITS["spot"] + ": pricing spot", "r": UNITS["rate"],
    "q": _UNIT_Q, "T": UNITS["T"],
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CapCurvePanels:
    """F7 "cap vs vol level; cap vs skew slope": two ``cap_curve`` sweeps of full BS-marks
    re-solves. Left: ``atm_grid`` with ``atm_cap`` (cap_vs_level), ``atm_cap_vs_reference``,
    ``atm_plug`` at the marks' slope; right: ``slope_grid`` with ``slope_cap``,
    ``slope_cap_vs_reference``, ``slope_plug`` at the marks' σ_ATM. ``base_*`` is the solve at
    the marks themselves. Failed points are NaN (``n_failures``; failures in diagnostics).
    Measure "Q" (BS marks)."""

    atm_grid: np.ndarray
    atm_cap: np.ndarray
    atm_cap_vs_reference: np.ndarray
    atm_plug: np.ndarray
    slope_grid: np.ndarray
    slope_cap: np.ndarray
    slope_cap_vs_reference: np.ndarray
    slope_plug: np.ndarray
    base_atm: float
    base_slope: float
    base_cap: float
    base_cap_vs_reference: float
    base_plug: float
    floor: float
    forward: float
    n_failures: Mapping[str, int]
    reference: float
    level: float
    multiplier: float
    spot: float
    r: float
    q: float
    T: float
    caption: str
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: _F7_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self)
        _same_shape(self, ("atm_cap", "atm_cap_vs_reference", "atm_plug"), "atm_grid")
        _same_shape(self, ("slope_cap", "slope_cap_vs_reference", "slope_plug"), "slope_grid")


def _direction(y: np.ndarray) -> str:
    d = np.diff(y[np.isfinite(y)])
    if d.size and np.all(d > 0.0):
        return "increasing"
    if d.size and np.all(d < 0.0):
        return "decreasing"
    return "not monotone"


def cap_curve_panels(terms, marks, *, spot, r, q, T, atm_grid=np.linspace(0.10, 0.25, 61),
                     slope_grid=np.linspace(0.0, 1.0, 41)) -> CapCurvePanels:
    """F7 plot data: ``cap_curve(over="atm")`` on ``atm_grid`` and ``cap_curve(over="slope")`` on
    ``slope_grid`` for ``terms`` under LogMoneynessSkew ``marks`` (forward frozen) at the market
    spot, r, q, T (T must equal the terms' clock), plus ``solve_plug`` at the marks themselves.
    Per-point PlugExistenceError / MarksArbitrageError are NaN (cap_curve's rule); everything
    else raises. ``marks`` other than LogMoneynessSkew raise ValueError."""
    if not isinstance(marks, LogMoneynessSkew):
        raise ValueError(f"marks must be a LogMoneynessSkew (F7 sweeps its atm and its slope), "
                         f"got {type(marks).__name__}")
    if not isinstance(terms, BufferCapTerms):
        raise ValueError(f"terms must be a dlab.structures BufferCapTerms, got "
                         f"{type(terms).__name__}")
    mk = {"spot": spot, "r": r, "q": q, "T": T}
    ca = cap_curve(terms, marks, over="atm", grid=atm_grid, **mk)
    cs = cap_curve(terms, marks, over="slope", grid=slope_grid, **mk)
    S, r_, q_, T_ = (float(ca.diagnostics[k]) for k in ("spot", "r", "q", "T"))
    base = solve_plug(terms, BSMarksPricer(spot=S, r=r_, q=q_, T=T_, marks=marks,
                                           name="cap_curve_panels[base]"))
    if ca.measure != cs.measure or ca.measure != base.measure:
        raise ValueError(f"F7 panels disagree on the measure: {ca.measure!r}, {cs.measure!r}, "
                         f"{base.measure!r}")
    nf = {"atm": int(ca.diagnostics["n_failures"]), "slope": int(cs.diagnostics["n_failures"])}
    ag, sg = ca.grid, cs.grid
    caption = _with_provenance(
        f"F7 cap vs vol level and vs skew slope, each point a full BS-marks re-solve of the plug "
        f"(cap = K_plug/L − 1, D6): left σ_ATM ∈ [{ag[0]:g}, {ag[-1]:g}] ({ag.size} points) at "
        f"slope {marks.slope:g}: {ca.cap_vs_level[0]:.4%} → {ca.cap_vs_level[-1]:.4%} "
        f"({_direction(ca.cap_vs_level)} on this grid); right s ∈ [{sg[0]:g}, {sg[-1]:g}] "
        f"({sg.size} points) at σ_ATM {marks.atm:g}: {cs.cap_vs_level[0]:.4%} → "
        f"{cs.cap_vs_level[-1]:.4%} ({_direction(cs.cap_vs_level)} on this grid); base (σ_ATM "
        f"{marks.atm:g}, s {marks.slope:g}) {base.cap_vs_level:.4%}; floor {marks.floor:g}, F "
        f"{marks.forward:.4f} frozen; {_market_text(S, r_, q_, T_)}, m {terms.multiplier:g}, ref "
        f"{terms.reference:g}, L {terms.level:g}; failed points {nf['atm']} / {nf['slope']} "
        f"(NaN); direction empirical (DO-13, DO-16): not asserted a priori",
        _provenance(terms=terms, marks=marks))
    return CapCurvePanels(
        atm_grid=ag, atm_cap=ca.cap_vs_level, atm_cap_vs_reference=ca.cap_vs_reference,
        atm_plug=ca.plug, slope_grid=sg, slope_cap=cs.cap_vs_level,
        slope_cap_vs_reference=cs.cap_vs_reference, slope_plug=cs.plug, base_atm=marks.atm,
        base_slope=marks.slope, base_cap=base.cap_vs_level,
        base_cap_vs_reference=base.cap_vs_reference, base_plug=base.plug_strike,
        floor=marks.floor, forward=marks.forward, n_failures=nf,
        reference=float(terms.reference), level=float(terms.level),
        multiplier=float(terms.multiplier), spot=S, r=r_, q=q_, T=T_, caption=caption,
        measure=ca.measure,
        diagnostics={"atm_failures": ca.diagnostics["failures"],
                     "slope_failures": cs.diagnostics["failures"],
                     "direction": {"atm": _direction(ca.cap_vs_level),
                                   "slope": _direction(cs.cap_vs_level)},
                     "direction_rule": ca.diagnostics.get("direction_rule"),
                     "method": "dlab.structures.sensitivity.cap_curve (full re-solve per point)"})


# --------------------------------------------------------------------------------------------- #
# text tables (pure python; contract §12) against the contract types, read by field name
# --------------------------------------------------------------------------------------------- #
_LEGROW_FIELDS = ("role", "strike", "right", "side", "ratio_vs_level", "ratio_vs_reference",
                  "price", "vol_input", "iv", "iv_code", "iv_engine_code", "value_usd",
                  "measure", "model_id")
_ENGINEROW_FIELDS = ("name", "kind", "measure", "plug", "cap_vs_level", "cap_vs_reference",
                     "dcap_bp_vs_bs_flat", "dcap_bp_vs_baseline", "deep_leg")
_DEEPLEG_FIELDS = ("residual", "reference", "ok")
_JACOBIAN_FIELDS = ("roles", "cap_base", "cap_bumped", "dcap", "parallel_cap", "parallel_dcap",
                    "bump", "basis")
_GRID_FIELDS = ("spot_shocks", "vol_shocks", "options_pnl_usd", "sleeve_pnl_usd",
                "nav_pnl_usd", "base_options_value_usd")
_SIDE_CODE: Mapping[int, str] = MappingProxyType({v: k for k, v in SIDES.items()})


def _need(obj: Any, names: Sequence[str], arg: str, kind: str) -> None:
    missing = [n for n in names if not hasattr(obj, n)]
    if missing:
        raise ValueError(f"{arg} must be a {kind} (Phase 4 contract field names); missing "
                         f"attribute(s) {missing} on {type(obj).__name__}")


def _finite(x: Any) -> bool:
    return x is not None and not _is_bool(x) and math.isfinite(float(x))


def _pct(x: Any, digits: int = 4) -> str:
    return f"{float(x):.{digits}%}" if _finite(x) else _DASH


def _pts(x: Any, digits: int = 6) -> str:
    """A decimal difference in percentage points, signed: 0.01349475 -> +1.349475."""
    return f"{float(x):+.{digits}%}"[:-1] if _finite(x) else _DASH


def _bp(x: Any) -> str:
    return f"{float(x):+.4f}" if _finite(x) else _DASH


def _fix(x: Any, digits: int = 6) -> str:
    return f"{float(x):.{digits}f}" if _finite(x) else _DASH


def _usd(x: Any) -> str:
    return f"{round(float(x), 2) + 0.0:,.2f}" if _finite(x) else "n/a"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """Monospace table: the first column left-aligned, the others right-aligned."""
    widths = [max(len(str(r[i])) for r in (headers, *rows)) for i in range(len(headers))]

    def line(cells: Sequence[str]) -> str:
        out = [str(cells[0]).ljust(widths[0])]
        out += [str(c).rjust(w) for c, w in zip(cells[1:], widths[1:])]
        return "  ".join(out).rstrip()

    return [line(headers)] + [line(r) for r in rows]


def format_blotter(rows, *, title=None) -> str:
    """A structure blotter: one line per LegRow in role order, then the package line.

    Columns: role, right, side (BYO / SLO), strike (4 dp), K/L and K/ref, price per share, the σ
    handed to a bs_iv engine (— for model-parameter pricers), the blotter IV (— when None, S7),
    its code and the raw engine code, and the signed USD value. The package line is
    Σ side·price per share (math.fsum) and Σ value_usd. ``title`` (a string) heads the table.
    """
    if isinstance(rows, (str, bytes)) or not isinstance(rows, Iterable):
        raise ValueError(f"rows must be a sequence of LegRow objects, got {type(rows).__name__}")
    rows = tuple(rows)
    if not rows:
        raise ValueError("rows must hold at least one LegRow")
    for i, row in enumerate(rows):
        _need(row, _LEGROW_FIELDS, f"rows[{i}]", "LegRow")
    if title is not None and not isinstance(title, str):
        raise ValueError(f"title must be a string or None, got {type(title).__name__}")
    body = []
    for row in rows:
        side = int(row.side)
        body.append((row.role, row.right, _SIDE_CODE.get(side, str(side)), _fix(row.strike, 4),
                     _fix(row.ratio_vs_level), _fix(row.ratio_vs_reference), _fix(row.price),
                     _fix(row.vol_input), _fix(row.iv), row.iv_code, row.iv_engine_code,
                     _usd(row.value_usd)))
    package = math.fsum(int(r.side) * float(r.price) for r in rows)
    total = math.fsum(float(r.value_usd) for r in rows)
    body.append(("package (Σ side·price)", "", "", "", "", "", _fix(package), "", "", "", "",
                 _usd(total)))
    headers = ("role", "right", "side", "strike", "K/L", "K/ref", "price/share", "σ input", "IV",
               "IV code", "engine code", "value USD")
    measures = sorted({r.measure for r in rows})
    models = sorted({r.model_id for r in rows})
    out = [title] if title is not None else []
    out += _table(headers, body)
    out.append(f"measure {', '.join(measures)}; model {', '.join(models)}; prices per share "
               f"(one share-equivalent of each leg); value USD = side × price × contracts × M")
    return "\n".join(out)


def format_t1(table) -> str:
    """T1: one row per EngineRow, keyed by the row name (the compare_engines mapping key).

    Columns: key, pricer kind, measure, plug, cap vs L (primary, D6) and vs ref in percent
    (4 dp), Δcap vs BS flat and vs the baseline in bp (— where not defined), and the deep-leg
    check (residual vs its reference, the reference, ok). A second block lists each row's
    ``structure_iv`` when present.
    """
    _need(table, ("rows",), "table", "EngineTable")
    rows = tuple(table.rows)
    if not rows:
        raise ValueError("table has no rows")
    for i, row in enumerate(rows):
        _need(row, _ENGINEROW_FIELDS, f"table.rows[{i}]", "EngineRow")
        _need(row.deep_leg, _DEEPLEG_FIELDS, f"table.rows[{i}].deep_leg", "DeepLegCheck")
    headers = ("key", "kind", "measure", "plug", "cap vs L", "cap vs ref", "Δcap vs BS flat (bp)",
               "Δcap vs baseline (bp)", "deep-leg residual", "deep-leg reference", "deep ok")
    body = [(str(r.name), r.kind, r.measure, _fix(r.plug), _pct(r.cap_vs_level),
             _pct(r.cap_vs_reference), _bp(r.dcap_bp_vs_bs_flat), _bp(r.dcap_bp_vs_baseline),
             _sci(float(r.deep_leg.residual), 3, sign=True), r.deep_leg.reference,
             "yes" if r.deep_leg.ok else "NO") for r in rows]
    out = ["T1 engine comparison: cap = K_plug/L − 1 (primary, owner decision D6) and "
           "K_plug/ref − 1; Δcap in bp (dcap / BP, BP = " f"{BP:g}); deep-leg residual = "
           "C(K_d) − reference, per share (S5; ERRATA DO-26)"]
    out += _table(headers, body)
    iv_keys: list[str] = []
    for r in rows:
        for k in (getattr(r, "structure_iv", None) or {}):
            if k not in iv_keys:
                iv_keys.append(k)
    if iv_keys:
        out.append("")
        out.append("BS implied vol of each engine's prices at the structure strikes "
                   "(— where not inverted)")
        out += _table(("key", *iv_keys), [
            (str(r.name), *(_fix((getattr(r, "structure_iv", None) or {}).get(k)) for k in iv_keys))
            for r in rows])
    return "\n".join(out)


def format_t2(jac) -> str:
    """T2: the cap after bumping one role at a time, then the parallel shift for contrast.

    Caps in percent (4 dp); Δcap in percentage points (6 dp, signed) vs the base cap.
    """
    _need(jac, _JACOBIAN_FIELDS, "jac", "LegJacobian")
    roles = [str(x) for x in np.asarray(jac.roles).ravel()]
    caps = np.asarray(jac.cap_bumped, dtype=np.float64).ravel()
    dcap = np.asarray(jac.dcap, dtype=np.float64).ravel()
    if not (len(roles) == caps.size == dcap.size):
        raise ValueError(f"jac.roles, .cap_bumped and .dcap must have one entry per role, got "
                         f"{len(roles)}, {caps.size}, {dcap.size}")
    body = [(role, _pct(c), _pts(d)) for role, c, d in zip(roles, caps, dcap)]
    body.append(("parallel", _pct(jac.parallel_cap), _pts(jac.parallel_dcap)))
    measure = getattr(jac, "measure", None)
    out = [f"T2 leg-bump Jacobian: cap after +{float(jac.bump):g} absolute vol on one role at a "
           f"time (DO-03 semantics; 'parallel' bumps every role, for contrast); basis "
           f"{jac.basis}; base cap {_pct(jac.cap_base)}"
           + (f"; measure {measure}" if measure else "")]
    out += _table(("bumped role", "cap", "Δcap (pct pts)"), body)
    return "\n".join(out)


def format_t3(grid) -> str:
    """T3: scenario P&L in USD, rows = relative spot shocks, columns = absolute vol shocks.

    Prints the options grid, the base value and the sleeve P&L; when the sleeve P&L is not zero
    the NAV grid (options + sleeve) follows. The last line counts the spot rows in which P&L
    falls as vol rises (the DO-25 reading is per row, never from corner signs).
    """
    _need(grid, _GRID_FIELDS, "grid", "StructureGrid")
    ds = np.asarray(grid.spot_shocks, dtype=np.float64).ravel()
    dv = np.asarray(grid.vol_shocks, dtype=np.float64).ravel()
    pnl = np.asarray(grid.options_pnl_usd, dtype=np.float64)
    nav = np.asarray(grid.nav_pnl_usd, dtype=np.float64)
    if pnl.shape != (ds.size, dv.size) or nav.shape != pnl.shape:
        raise ValueError(f"grid.options_pnl_usd and .nav_pnl_usd must have shape "
                         f"({ds.size}, {dv.size}), got {pnl.shape} and {nav.shape}")
    vp = ConventionSet().vol_point                       # display only: 1 vol point = vp of σ
    headers = ("spot \\ vol", *(f"dv {v / vp:+g} vol pts" for v in dv))

    def block(values: np.ndarray) -> list[str]:
        return _table(headers, [(f"{s:+.0%}", *(_usd(x) for x in row))
                                for s, row in zip(ds, values)])

    vol_move = getattr(grid, "vol_move", "sticky_strike")
    forward = getattr(grid, "forward", "frozen")
    measures = getattr(grid, "measures", None) or {}
    out = [f"T3 scenario P&L of the options, USD: rows relative spot shock, columns absolute vol "
           f"shock in vol points (1 vol point = {vp:g} of σ; {vol_move}, forward {forward})"]
    out += block(pnl)
    sleeve = float(grid.sleeve_pnl_usd)
    horizon = float(getattr(grid, "horizon", 0.0))
    out.append(f"base options value {_usd(grid.base_options_value_usd)} USD; sleeve P&L "
               f"{_usd(sleeve)} USD over horizon {horizon:g} y; NAV P&L = options + sleeve")
    if sleeve != 0.0:
        out.append("NAV P&L, USD (options + sleeve):")
        out += block(nav)
    if measures:
        out.append("measures: " + "; ".join(f"{k} {'+'.join(v)}" for k, v in measures.items()))
    if dv.size >= 2:
        order = np.argsort(dv)
        falling = int(np.count_nonzero(np.all(np.diff(pnl[:, order], axis=1) < 0.0, axis=1)))
        out.append(f"P&L falls as vol rises in {falling} of {ds.size} spot rows (read per row, "
                   f"never from corner signs; ERRATA DO-25)")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def _require_data(d: Any, cls: type, maker: str) -> None:
    if not isinstance(d, cls):
        raise ValueError(f"d must be a {cls.__name__} (from {maker}), got {type(d).__name__}")


def _axes(plt: Any, ax: Any, width: float, height: float, caption: str) -> tuple[Any, Any]:
    """(figure, axes): a new captioned figure (the shared ``viz.attribution`` layout: caption in
    its own subfigure below the plot), or the figure of a given axes (no caption drawn then)."""
    if ax is None:
        fig, main = _figure(plt, width, height, caption)
        return fig, main.add_subplot()
    return ax.figure, ax


def _percent_axis(ax: Any, which: str = "y", decimals: int | None = None) -> None:
    ticker = require_extra("matplotlib.ticker")
    fmt = ticker.PercentFormatter(1.0, decimals=decimals)
    (ax.yaxis if which == "y" else ax.xaxis).set_major_formatter(fmt)


def _end_label(ax: Any, x: np.ndarray, y: np.ndarray, text: str, gid: str,
               dy_points: float = 0.0) -> None:
    """A direct label at the last finite point of a line (text in secondary ink)."""
    ok = np.isfinite(x) & np.isfinite(y)
    if not ok.any():
        return
    i = int(np.flatnonzero(ok)[-1])
    ax.annotate(text, xy=(float(x[i]), float(y[i])), xytext=(4, dy_points),
                textcoords="offset points", ha="left", va="center", fontsize=7.5,
                color=INK["secondary"], gid=gid, parse_math=False, annotation_clip=False)


def _marker(ax: Any, x: float, y: float, color: str, gid: str, size: float = 7.5) -> None:
    """A data point with a 1.4 pt surface ring (dataviz: overlapping marks stay separable)."""
    ax.plot([x], [y], "o", color=color, ms=size, mec=INK["surface"], mew=1.4, zorder=4, gid=gid)


def _engine_colors(kinds: Mapping[str, str], series: Sequence[str]) -> dict[str, str]:
    """Fixed slot by engine identity (_ENGINE_SLOT); unknown engines take the next free slots in
    order (never cycled)."""
    out: dict[str, str] = {}
    used: set[int] = set()
    for s in series:
        slot = _ENGINE_SLOT.get(kinds.get(s, s))
        if slot is not None and slot not in used:
            out[s] = PALETTE[slot]
            used.add(slot)
    free = [i for i in range(len(PALETTE)) if i not in used]
    for s in series:
        if s not in out:
            if not free:
                raise ValueError(f"more than {len(PALETTE)} series to colour: fold the tail or "
                                 f"facet (dataviz: hues are never cycled)")
            out[s] = PALETTE[free.pop(0)]
    return out


def plot_binomial_convergence(d, *, ax=None):
    """Draw F1: |V_tree(n) − V_BS| vs odd n on a log scale, CRR (slot 1) and Leisen-Reimer
    (slot 2), the SPEC §9 item 11 bound and the n = 201 anchor (ERRATA DO-08). Returns the
    Figure."""
    plt = _pyplot()
    _require_data(d, ConvergenceData, "binomial_convergence_data")
    n = d.steps.astype(np.float64)
    with plt.rc_context(dict(RC_PARAMS)):
        fig, ax = _axes(plt, ax, 7.2, 4.4, d.caption)
        ax.set_yscale("log")
        for key, err, slope, color, name in (
                ("crr", d.crr_error, d.crr_slope, PALETTE[0], "CRR"),
                ("lr", d.lr_error, d.lr_slope, PALETTE[1], "Leisen-Reimer")):
            ax.plot(n, np.abs(err), color=color, lw=1.6, gid=f"line:{key}",
                    label=f"{name} (log-log slope {slope:.3f})")
            _end_label(ax, n, np.abs(err), name, f"label:{key}")
        A = float(d.anchor_steps)
        _marker(ax, A, abs(d.crr_error_at_anchor), PALETTE[0], "point:anchor:crr")
        _marker(ax, A, abs(d.lr_error_at_anchor), PALETTE[1], "point:anchor:lr")
        ax.annotate(f"|LR({d.anchor_steps}) − BS| = {_sci(abs(d.lr_error_at_anchor))}",
                    xy=(A, abs(d.lr_error_at_anchor)), xytext=(-8, -16),
                    textcoords="offset points", ha="right", fontsize=7.5,
                    color=INK["primary"], gid="label:anchor", parse_math=False)
        ax.axhline(d.anchor_bound, color=INK["muted"], lw=0.9, ls=(0, (4, 3)), gid="line:bound",
                   label=f"SPEC §9 item 11 bound {_sci(d.anchor_bound, 0)}")
        ax.set_xlabel("lattice steps n (odd)")
        ax.set_ylabel("|V_tree(n) − V_BS| (currency per share)")
        ax.set_title("Binomial convergence (F1): the sawtooth and its cure", loc="left")
        ax.legend(loc="upper right")
    return fig


def plot_dynamics_smiles(d, *, ax=None):
    """Draw F2: Black-Scholes implied vol vs K/S for the BS, Merton and Heston chains (fixed
    colour per engine), with the ATM points computed at the stated K. Returns the Figure."""
    plt = _pyplot()
    _require_data(d, DynamicsSmiles, "dynamics_smile_data")
    colors = _engine_colors({}, d.series)
    names = {"bs": "flat BS", "merton": "Merton (jumps)", "heston": "Heston (SV)"}
    with plt.rc_context(dict(RC_PARAMS)):
        fig, ax = _axes(plt, ax, 7.2, 4.4, d.caption)
        ax.axvline(d.atm_strike / d.S, color=INK["grid"], lw=1.0, zorder=1)
        for s in d.series:
            ax.plot(d.ratios, d.iv[s], color=colors[s], lw=1.8, zorder=3, gid=f"line:{s}",
                    label=f"{names.get(s, s)} ({d.measures[s][0]}), ATM call "
                          f"{d.atm_price[s]:.4f}")
            _marker(ax, d.atm_strike / d.S, d.atm_iv[s], colors[s], f"point:atm:{s}")
            _end_label(ax, d.ratios, d.iv[s], names.get(s, s), f"label:{s}")
        _percent_axis(ax, "x", 0)
        _percent_axis(ax, "y", 0)
        ax.set_xlabel("strike K / spot S")
        ax.set_ylabel("Black-Scholes implied vol")
        ax.set_title("One chain, three dynamics (F2): implied vol by engine", loc="left")
        ax.legend(loc="upper right")
    return fig


def plot_cost_curve(d, *, ax=None):
    """Draw F3: Π(K) = fixed − C(K) vs K/L, the budget line m·ref and the plug (the
    intersection), annotated with the plug ratio and both caps; a failed solve says so.
    Returns the Figure."""
    plt = _pyplot()
    _require_data(d, CostCurve, "cost_curve_data")
    with plt.rc_context(dict(RC_PARAMS)):
        fig, ax = _axes(plt, ax, 7.2, 4.4, d.caption)
        ax.plot(d.ratios, d.cost, color=PALETTE[0], lw=2.0, zorder=3, gid="line:cost",
                label="package cost Π(K) = fixed − C(K)")
        ax.axhline(d.budget, color=INK["secondary"], lw=1.0, ls=(0, (4, 3)), zorder=2,
                   gid="line:budget", label=f"budget m·ref = {d.budget:.4f}")
        if math.isfinite(d.plug):
            _marker(ax, d.plug_ratio, d.cost_at_plug, PALETTE[0], "point:plug", size=8.0)
            ax.annotate(f"plug K/L = {d.plug_ratio:.4f} (K {d.plug:.2f})\ncap "
                        f"{d.cap_vs_level:.4%} vs L, {d.cap_vs_reference:.4%} vs ref",
                        xy=(d.plug_ratio, d.cost_at_plug), xytext=(14, -38),
                        textcoords="offset points", fontsize=8, color=INK["primary"],
                        gid="label:plug", parse_math=False,
                        arrowprops={"arrowstyle": "-", "color": INK["muted"], "lw": 0.7})
        else:
            fail = d.diagnostics.get("solve_failure", {})
            ax.text(0.02, 0.04, f"no plug on this curve: {fail.get('type', 'solve failed')}",
                    transform=ax.transAxes, fontsize=8, color=INK["secondary"], gid="label:plug",
                    parse_math=False)
        _percent_axis(ax, "x", 0)
        ax.set_xlabel("cap strike K / strike-setting level L")
        ax.set_ylabel("package value per share (currency)")
        ax.set_title("Package cost vs cap strike (F3): the intersection is the solve", loc="left")
        ax.legend(loc="lower right")
    return fig


def _payoff_frame(ax: Any, band: np.ndarray, xlim: tuple[float, float]) -> None:
    """Buffer band (neutral fill), the 45° SPY line (muted ink) and the zero line."""
    ax.axvspan(float(band[0]), float(band[1]), color=INK["neutral"], zorder=0, gid="band:buffer",
               label="buffer band (K_b to K_a)")
    x = np.array(xlim, dtype=np.float64)
    ax.plot(x, x, color=INK["muted"], lw=1.0, zorder=1, gid="line:spy", label="SPY (45°)")
    ax.axhline(0.0, color=INK["baseline"], lw=0.8, zorder=1)
    ax.set_xlim(*xlim)
    _percent_axis(ax, "x", 0)
    _percent_axis(ax, "y", 0)


def plot_payoff(d, *, ax=None):
    """Draw F4: expiry fund return vs SPY return (both vs ref): the D7 sleeve (slot 1, solid)
    and the static sleeve (slot 2, dashed), the 45° SPY line, the buffer band shaded, the cap
    marked and the D7 plateaus labelled with their values. Returns the Figure."""
    plt = _pyplot()
    _require_data(d, PayoffFigureData, "payoff_figure_data")
    x = d.spot_return
    p = d.plateaus["d7"]
    with plt.rc_context(dict(RC_PARAMS)):
        fig, ax = _axes(plt, ax, 7.6, 5.0, d.caption)
        _payoff_frame(ax, d.buffer_band, (float(x[0]), float(x[-1])))
        ax.plot(x, d.fund_return_d7, color=PALETTE[0], lw=2.0, zorder=3, gid="line:d7",
                label=f"fund, D7 sleeve (r_s {_pct_g(d.sleeve_rate['d7'])})")
        ax.plot(x, d.fund_return_static, color=PALETTE[1], lw=1.6, ls=(0, (5, 3)), zorder=3,
                gid="line:static", label="fund, static sleeve (r_s = 0; DO-04)")
        ax.axvline(d.cap_return, color=INK["secondary"], lw=0.9, zorder=2, gid="line:cap")
        ax.annotate(f"cap K_c: {d.cap_return:+.2%} vs ref", xy=(d.cap_return, 0.0),
                    xycoords=("data", "axes fraction"), xytext=(3, 6), textcoords="offset points",
                    fontsize=7.5, color=INK["secondary"], gid="label:cap", parse_math=False)
        b0, b1 = float(d.buffer_band[0]), float(d.buffer_band[1])
        p0 = d.plateaus["static"]
        x_left = 0.5 * (float(x[0]) + b0)
        key_s = "shift_below_buffer_end"
        # (key, anchor point, text offset in points, horizontal alignment, text)
        for key, xy, off, ha, text in (
                ("upside", (float(x[-1]), p["upside"]), (-4, 8), "right",
                 f"upside {p['upside']:+.4%} (static {p0['upside']:+.4%})"),
                ("buffer", (b0, p["buffer"]), (-6, 8), "right",
                 f"buffer {p['buffer']:+.4%} (static {p0['buffer']:+.4%})"),
                (key_s, (x_left, x_left + p[key_s]), (8, -14), "left",
                 f"1:1 below K_b, shifted {p[key_s]:+.4%} (static {p0[key_s]:+.4%})")):
            ax.annotate(text, xy=xy, xytext=off, textcoords="offset points", ha=ha,
                        fontsize=7.5, color=INK["primary"], gid=f"label:plateau:{key}",
                        parse_math=False)
        ax.set_xlabel("SPY (spot) return at expiry vs reference")
        ax.set_ylabel("fund return at expiry vs reference")
        ax.set_title("Defined-outcome payoff at expiry (F4)", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_mark_walk(d, *, ax=None):
    """Draw F5: the expiry outcome (slot 1) and the current mark NAV across spot (slot 2), both
    as returns vs ref, the buffer band, the 45° line and the point at today's spot. Returns the
    Figure."""
    plt = _pyplot()
    _require_data(d, MarkWalkData, "mark_walk_data")
    xs = np.r_[d.spot_return, d.payoff_spot_return]
    xs = xs[np.isfinite(xs)]
    with plt.rc_context(dict(RC_PARAMS)):
        fig, ax = _axes(plt, ax, 7.6, 5.0, d.caption)
        _payoff_frame(ax, d.buffer_band, (float(xs.min()), float(xs.max())))
        ax.plot(d.payoff_spot_return, d.payoff_return, color=PALETTE[0], lw=2.0, zorder=3,
                gid="line:payoff", label="outcome at expiry (payoff + sleeve_T)")
        ax.plot(d.spot_return, d.fund_return, color=PALETTE[1], lw=2.0, zorder=3,
                gid="line:mark", label=f"mark now (package + sleeve), T {_years(d.T_years)} left")
        _marker(ax, d.today_spot_return, d.today_return, PALETTE[1], "point:today", size=8.0)
        ax.annotate(f"today: spot {d.today_spot:g}, NAV {d.today_nav:.2f}\n(fund "
                    f"{d.today_return:+.2%} vs ref)", xy=(d.today_spot_return, d.today_return),
                    xytext=(12, -34), textcoords="offset points", fontsize=8,
                    color=INK["primary"], gid="label:today", parse_math=False,
                    arrowprops={"arrowstyle": "-", "color": INK["muted"], "lw": 0.7})
        ax.set_xlabel("SPY (spot) return vs reference")
        ax.set_ylabel("fund return vs reference")
        ax.set_title("The mark walks down to the outcome (F5)", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_engine_smiles(d, *, ax=None):
    """Draw F6: each model engine's implied vol vs K/ref (fixed colour per engine identity), the
    buffer-put markers, the shaded plug zone and each engine's IVs at K_a, K_b and its plug.
    Returns the Figure."""
    plt = _pyplot()
    _require_data(d, EngineSmileData, "engine_smile_data")
    colors = _engine_colors(d.engine_kinds, d.series)
    with plt.rc_context(dict(RC_PARAMS)):
        fig, ax = _axes(plt, ax, 7.6, 4.8, d.caption)
        ax.axvspan(float(d.plug_zone[0]), float(d.plug_zone[1]), color=INK["neutral"], zorder=0,
                   gid="band:plug_zone", label="plug zone (span of the solved plugs)")
        for key, xr in (("K_b", d.put_ratios[0]), ("K_a", d.put_ratios[1])):
            ax.axvline(float(xr), color=INK["muted"], lw=0.9, zorder=1, gid=f"marker:put:{key}")
            ax.annotate(f"{key} put", xy=(float(xr), 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -10), textcoords="offset points", fontsize=7.5,
                        color=INK["secondary"], gid=f"label:put:{key}", parse_math=False)
        for s in d.series:
            ax.plot(d.ratios, d.iv[s], color=colors[s], lw=1.8, zorder=3, gid=f"line:{s}",
                    label=f"{s} ({d.measures[s][0]}): cap {d.caps[s]:.4%}")
            for key in ("K_a", "K_b", "K_plug"):
                _marker(ax, d.structure_strikes[s][key] / d.reference, d.structure_iv[s][key],
                        colors[s], f"point:{s}:{key}", size=6.0)
            _end_label(ax, d.ratios, d.iv[s], s, f"label:{s}")
        _percent_axis(ax, "x", 0)
        _percent_axis(ax, "y", 0)
        ax.set_xlabel("strike K / reference")
        ax.set_ylabel("Black-Scholes implied vol")
        ax.set_title("Smile per engine with the structure strikes marked (F6)", loc="left")
        ax.legend(loc="lower left")
    return fig


def plot_cap_curves(d):
    """Draw F7: the cap (vs L) over σ_ATM (left) and over the skew slope (right), each point a
    full re-solve, with the base marks' point; failed points are gaps (NaN). Returns the
    Figure."""
    plt = _pyplot()
    _require_data(d, CapCurvePanels, "cap_curve_panels")
    with plt.rc_context(dict(RC_PARAMS)):
        fig, main = _figure(plt, 10.5, 4.2, d.caption)
        axa, axs = main.subplots(1, 2, sharey=True)
        for ax, key, grid, cap, base_x, xlabel, title in (
                (axa, "atm", d.atm_grid, d.atm_cap, d.base_atm, "σ_ATM (absolute vol)",
                 f"cap vs vol level (slope {d.base_slope:g})"),
                (axs, "slope", d.slope_grid, d.slope_cap, d.base_slope, "skew slope s",
                 f"cap vs skew slope (σ_ATM {d.base_atm:g})")):
            ax.plot(grid, cap, color=PALETTE[0], lw=2.0, zorder=3, gid=f"line:{key}")
            _marker(ax, base_x, d.base_cap, PALETTE[0], f"point:base:{key}", size=7.0)
            ax.annotate(f"base {d.base_cap:.4%}", xy=(base_x, d.base_cap), xytext=(6, -12),
                        textcoords="offset points", fontsize=7.5, color=INK["primary"],
                        gid=f"label:base:{key}", parse_math=False)
            if key == "atm":
                _percent_axis(ax, "x", 0)
            ax.set_xlabel(xlabel)
            ax.set_title(title, loc="left", fontsize=9.5)
        _percent_axis(axa, "y", 1)
        axa.set_ylabel("cap = K_plug / L − 1")
        main.suptitle("Cap vs vol level and skew slope (F7): direction empirical (DO-13, DO-16)",
                      x=0.01, ha="left", fontsize=11.0, color=INK["primary"])
    return fig
