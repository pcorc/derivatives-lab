"""Recalibration P&L decomposition of a Heston-marked book: market move vs parameter refit.

Purpose
    A book of European options marked with Heston at parameters p0 on market state m0 is revalued
    at the next mark (market state m1, refitted parameters p1). The change of any Greek G (the
    price included) is split into two buckets (SPEC_heston_pq_box_rates §6 A6, §7 C8;
    SPEC_GREEK_PNL_ATTRIBUTION §7.3 #8, §10.3 #6; ERRATA HP-14):

    * "market": the block (S, r, q, t) moving from m0 to m1 (t enters through tau_i =
      year_fraction(asof, expiry_i), ACT/365F, at each state);
    * "calibration": the HestonParams change p0 -> p1 (kappa*, theta*, xi, rho, v0).

    With the four corner revaluations G(m_a, p_b) (a, b in {0, 1}):

        market-first        market = G(m1, p0) - G(m0, p0),   calibration = G(m1, p1) - G(m1, p0)
        calibration-first   calibration = G(m0, p1) - G(m0, p0),   market = G(m1, p1) - G(m0, p1)
        Shapley (2 players) the average of the two orders
        order gap           market_first.market - calibration_first.market
                            = -[G(m1, p1) - G(m1, p0) - G(m0, p1) + G(m0, p0)]
                            ~ -d2G/dS dv0 . dS . dv0 to first order for a (S, v0) move

    All three splits come from ``attribution.revaluation.stepwise_core`` / ``shapley_core`` over the
    factors ("market", "calibration") (no second attribution engine). Each bucket sums to the total
    G(m1, p1) - G(m0, p0) exactly up to rounding.

    Taylor explanation (opt-in, default on) of the market-first calibration component at (m1, p0):
        taylor = sum_p dG/dp(m1, p0) . dp,  p in (kappa, theta, xi, rho, v0),  dp = p1 - p0
        taylor_residual = market_first.calibration - taylor      (second order in dp)
    For G = "price" the partials are the ``heston.price_grid`` extras dkappa, dtheta, dxi, drho,
    dv0 (central bumps on the base nodes, the HE5 steps); for any other Greek they are central
    bumps of the parameter through ``price_grid(..., greeks=True)`` with the same HE5 steps
    (h = min(1e-4, 1% of the parameter), xi floor 1e-6, rho inside (-1, 1); the step actually taken
    is the denominator). A parameter that does not move contributes an exact 0 and is not bumped.

API
    RECAL_ORDERS = ("market_first", "calibration_first")
    RECAL_GREEKS = ("price", "delta", "gamma", "vega_sqrt_v0", "theta", "dv0", "dtheta", "drho",
                    "dxi", "dkappa")
    MarketState(*, S, r, q, asof)                       value type (eq=True; contract §0.5)
    RecalPositions(*, K, expiry, right, units, position_id=None)
    recalibration_decomposition(positions, market0, market1, params0, params1, *,
                                greeks=("price", "delta"), order="market_first", taylor=True,
                                allow_stale_params=False, quad_tol=1e-12) -> RecalibrationResult
    RecalibrationResult (frozen, eq=False; outside R1): greeks, position_id, order, G00, G11, total,
        market_first, calibration_first, shapley, order_gap, taylor, taylor_terms,
        taylor_residual, measure, units, diagnostics; ``components`` (the ``order`` split);
        ``to_record()``.

Inputs and point-in-time rules (RC2; contract §0.5 point-in-time rule 1)
    * params0 / params1: a Q-labelled ``models.heston.HestonParams`` or a JOINT ``HestonFit``
      (duck-typed: ``params``, ``scope``, ``asof``, ``measure``; its ``params`` is used). A
      "P"-labelled set, a per-slice fit (``params`` None) or anything else raises ValueError
      naming params0 / params1. A fit dated AFTER its market state's asof raises (look-ahead)
      whatever ``allow_stale_params`` says; a fit dated before it, or with no asof, raises unless
      ``allow_stale_params=True`` (then recorded in ``diagnostics["stale_params"]``).
    * market1.asof < market0.asof raises naming market1; a position with expiry <= asof at either
      state raises naming positions (expired; no payoff mode here).
    * greeks: a name or a sequence of unique names from RECAL_GREEKS (else ValueError naming
      greeks); order in RECAL_ORDERS (naming order); taylor / allow_stale_params bools; quad_tol
      finite > 0 (passed to ``price_grid``).
    * Contract terms refuse NaN, +/-inf and bools (D-inf): S > 0, r, q finite; K > 0, units finite.

Units
    Every component is currency for the WHOLE position: G = units x the per-share Greek, units =
    signed n·M (contracts x multiplier; negative = short). Per-Greek units in ``units`` (price:
    currency; delta: currency per unit of spot; gamma: per spot^2; vega_sqrt_v0: per 1.00 of
    sqrt(v0) (vega_kind "sqrt_v0", never summed with a sigma vega, L11); theta: per calendar year
    (dV/dt, raw calculus; display scaling only through ``dlab.greeks.units``); dv0 / dtheta: per
    1.00 of annualized variance; dxi, drho, dkappa: per 1.00 of the parameter). tau: ACT/365F.

Labels
    ``measure`` = "Q-model:heston" for every component (a Heston model value under the risk-neutral
    parameters). A genuine implied-vol move reaches G only through the refitted parameters and is
    therefore reported as "calibration", never as "market" (documented convention, RC1).

Tag [M]. Sources: SPEC_heston_pq_box_rates §2.3, §6 A6, §7 C8, §8 Phase 2; SPEC_GREEK_PNL_ATTRIBUTION
    §7.3 #8, §10.3 #6; catalog HP.C09, GP.C20; Phase 7 interface contract §0.3 RC1, RC2, §7;
    conventions §8 (model_state_frozen), §9; ERRATA HP-14, GP-11, GP-27, MS-27.

Limitations
    * Two buckets only; the three-bucket "surface moved" mode (market / smile / refit) is deferred
      (RC1, owner question 23). The "market" block is not split further into S, r, q, t here (use
      ``attribution.revaluation`` on a Book for that).
    * One parameter set per state: per-expiry (per-slice) recalibration is not a mode (RC2).
    * European options only, priced by ``heston.price_grid`` (adaptive quadrature, quad_tol): the
      decomposition inherits its accuracy (about quad_tol x scale per value). Greeks other than the
      price and delta are finite differences of the engine, and their Taylor partials are finite
      differences of finite differences: use them with the engine's error in mind.
    * Positions are not netted or aggregated: one row per position.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.validate import central_bump
from ..core.daycount import to_utc_instant, year_fraction
from .revaluation import shapley_core, stepwise_core

__all__ = ["RECAL_ORDERS", "RECAL_GREEKS", "MarketState", "RecalPositions", "RecalibrationResult",
           "recalibration_decomposition"]

RECAL_ORDERS: tuple[str, ...] = ("market_first", "calibration_first")
RECAL_GREEKS: tuple[str, ...] = ("price", "delta", "gamma", "vega_sqrt_v0", "theta", "dv0", "dtheta",
                                 "drho", "dxi", "dkappa")

_MEASURE = "Q-model:heston"
_FACTORS = ("market", "calibration")
_PARAMS = ("kappa", "theta", "xi", "rho", "v0")
_PRICE_PARTIAL = {"kappa": "dkappa", "theta": "dtheta", "xi": "dxi", "rho": "drho", "v0": "dv0"}
_XI_STEP_FLOOR = 1e-6          # the HE5 dxi floor (models.heston)
_RIGHTS = ("call", "put")
_WHOLE = "currency for the whole position (G = units x per-share value; units = signed n·M)"
_UNITS = MappingProxyType({
    "price": _WHOLE,
    "delta": "currency per 1.00 of spot (whole position; dV/dS)",
    "gamma": "currency per (1.00 of spot)^2 (whole position; d2V/dS2)",
    "vega_sqrt_v0": "currency per 1.00 of sqrt(v0) (whole position; vega_kind 'sqrt_v0')",
    "theta": "currency per calendar year (whole position; dV/dt, raw calculus)",
    "dv0": "currency per 1.00 of v0 (annualized variance; whole position)",
    "dtheta": "currency per 1.00 of theta* (annualized variance; whole position)",
    "drho": "currency per 1.00 of rho (whole position)",
    "dxi": "currency per 1.00 of xi (vol of variance per sqrt(year); whole position)",
    "dkappa": "currency per 1.00 of kappa* (per year; whole position)",
    "taylor_terms": "per Greek: the Greek's unit (dG/dp . dp per parameter)",
    "tau": "ACT/365F years",
})


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _real(x: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


def _flag(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _ro(a: Any) -> np.ndarray:
    out = np.array(a, dtype=np.float64, copy=True)
    out.setflags(write=False)
    return out


def _ro_map(d: Mapping) -> Mapping:
    return MappingProxyType({k: (_ro_map(v) if isinstance(v, Mapping) else v) for k, v in d.items()})


def _numeric_vector(x: Any, name: str, n: int | None = None) -> np.ndarray:
    if isinstance(x, np.ma.MaskedArray):
        raise ValueError(f"{name} must not be a masked array, got {_short(x)}")
    a = np.asarray(x)
    if a.dtype == np.bool_ or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real numbers, got {_short(x)}")
    a = np.atleast_1d(a.astype(np.float64))
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if n is not None and a.size != n:
        raise ValueError(f"{name} must have length {n} (one per position), got {a.size}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite (contract term), got {_short(a.tolist())}")
    return a


# --------------------------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class MarketState:
    """One market state of the decomposition: spot S (> 0, currency per share), continuous rates r
    and q (decimal per year, ACT/365F) and the UTC instant ``asof`` (``core.daycount.to_utc_instant``;
    a date without a time of day raises). A value type (eq=True, contract §0.5)."""

    S: float
    r: float
    q: float
    asof: np.datetime64

    def __post_init__(self) -> None:
        object.__setattr__(self, "S", _real(self.S, "MarketState.S", positive=True))
        object.__setattr__(self, "r", _real(self.r, "MarketState.r"))
        object.__setattr__(self, "q", _real(self.q, "MarketState.q"))
        object.__setattr__(self, "asof", to_utc_instant(self.asof, "MarketState.asof"))


@dataclass(frozen=True, kw_only=True, eq=False)
class RecalPositions:
    """European option positions: K (n,) strikes (> 0, currency per share), expiry (n,) UTC instants
    (``to_utc_instant`` per element; a scalar broadcasts), right (n,) "call" / "put" (a str
    broadcasts), units (n,) signed n·M (contracts x multiplier; finite), position_id an optional
    tuple of n unique non-empty strings (default "0", "1", ...). Arrays are read-only copies."""

    K: np.ndarray
    expiry: np.ndarray
    right: np.ndarray
    units: np.ndarray
    position_id: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        K = _numeric_vector(self.K, "RecalPositions.K")
        if not (K > 0.0).all():
            raise ValueError(f"RecalPositions.K must be > 0, got {_short(K.tolist())}")
        n = K.size
        if n < 1:
            raise ValueError("RecalPositions.K must hold at least one position")
        units = _numeric_vector(self.units, "RecalPositions.units", n)
        exp_in = self.expiry
        if isinstance(exp_in, (str, np.datetime64)) or not isinstance(exp_in, (Sequence, np.ndarray)):
            exp_in = [exp_in] * n
        exp_list = list(exp_in.ravel()) if isinstance(exp_in, np.ndarray) else list(exp_in)
        if len(exp_list) != n:
            raise ValueError(f"RecalPositions.expiry must have length {n}, got {len(exp_list)}")
        expiry = np.array([to_utc_instant(e, "RecalPositions.expiry") for e in exp_list],
                          dtype="datetime64[us]")
        if np.isnat(expiry).any():
            raise ValueError("RecalPositions.expiry must not contain NaT")
        rt = self.right
        if isinstance(rt, str):
            rt = [rt] * n
        rt = np.asarray(rt, dtype=object).ravel()
        if rt.size != n:
            raise ValueError(f"RecalPositions.right must have length {n}, got {rt.size}")
        bad = [x for x in rt.tolist() if not (isinstance(x, str) and x in _RIGHTS)]
        if bad:
            raise ValueError(f"RecalPositions.right must be 'call' or 'put', got {_short(bad[0])}")
        right = np.array(rt.tolist(), dtype="<U4")
        if self.position_id is None:
            pid = tuple(str(i) for i in range(n))
        else:
            if isinstance(self.position_id, (str, bytes)):
                raise ValueError("RecalPositions.position_id must be a sequence of strings, got a str")
            pid = tuple(self.position_id)
            if len(pid) != n or not all(isinstance(p, str) and p for p in pid) or len(set(pid)) != n:
                raise ValueError(f"RecalPositions.position_id must be {n} unique non-empty strings, got "
                                 f"{_short(pid)}")
        for arr in (K, units, expiry, right):
            arr.setflags(write=False)
        object.__setattr__(self, "K", K)
        object.__setattr__(self, "units", units)
        object.__setattr__(self, "expiry", expiry)
        object.__setattr__(self, "right", right)
        object.__setattr__(self, "position_id", pid)

    @property
    def n(self) -> int:
        return int(self.K.size)


# --------------------------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------------------------- #
def _json(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): _json(v) for k, v in x.items()}
    if isinstance(x, np.datetime64):
        return None if np.isnat(x) else str(np.datetime_as_string(x, unit="us")) + "Z"
    if isinstance(x, np.ndarray):
        if x.dtype.kind == "M":
            return [_json(v) for v in x.ravel()]
        return _json(x.tolist())
    if isinstance(x, (list, tuple)):
        return [_json(v) for v in x]
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        v = float(x)
        return v if math.isfinite(v) else None
    if x is None or isinstance(x, str):
        return x
    return repr(x)


@dataclass(frozen=True, kw_only=True, eq=False)
class RecalibrationResult:
    """The two-bucket decomposition (module docstring). Mappings are keyed by Greek name (in
    ``greeks`` order); every array has shape (n,) over ``position_id`` and is currency for the whole
    position in the Greek's unit (``units``). ``G00`` = G(m0, p0), ``G11`` = G(m1, p1), ``total`` =
    G11 - G00; ``market_first`` / ``calibration_first`` / ``shapley``: greek -> {"market",
    "calibration"}; ``order_gap`` = market_first.market - calibration_first.market; ``taylor``,
    ``taylor_terms`` (greek -> {parameter: dG/dp . dp}) and ``taylor_residual`` (market_first
    calibration - taylor) are None with ``taylor=False``. ``order`` names the headline split
    (``components``). measure "Q-model:heston". Outside R1 (result object; read-only arrays)."""

    greeks: tuple[str, ...]
    position_id: tuple[str, ...]
    order: str
    G00: Mapping[str, np.ndarray]
    G11: Mapping[str, np.ndarray]
    total: Mapping[str, np.ndarray]
    market_first: Mapping[str, Mapping[str, np.ndarray]]
    calibration_first: Mapping[str, Mapping[str, np.ndarray]]
    shapley: Mapping[str, Mapping[str, np.ndarray]]
    order_gap: Mapping[str, np.ndarray]
    taylor: Mapping[str, np.ndarray] | None
    taylor_terms: Mapping[str, Mapping[str, np.ndarray]] | None
    taylor_residual: Mapping[str, np.ndarray] | None
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    @property
    def components(self) -> Mapping[str, Mapping[str, np.ndarray]]:
        """The split of the headline ``order`` (market_first or calibration_first)."""
        return self.market_first if self.order == "market_first" else self.calibration_first

    def to_record(self) -> dict:
        """Plain JSON data (§0.5 persistence): arrays as lists, NaN as None, instants as ISO UTC text,
        with ``measure``."""
        rec: dict[str, Any] = {"record_type": "RecalibrationResult", "schema_version": 1,
                               "measure": self.measure}
        for name in ("greeks", "position_id", "order", "G00", "G11", "total", "market_first",
                     "calibration_first", "shapley", "order_gap", "taylor", "taylor_terms",
                     "taylor_residual", "units", "diagnostics"):
            rec[name] = _json(getattr(self, name))
        return rec


# --------------------------------------------------------------------------------------------- #
# validation of the decomposition arguments
# --------------------------------------------------------------------------------------------- #
def _greek_names(greeks: Any) -> tuple[str, ...]:
    if isinstance(greeks, str):
        greeks = (greeks,)
    if greeks is None or isinstance(greeks, bytes) or not isinstance(greeks, (Sequence, np.ndarray)):
        raise ValueError(f"greeks must be a name or a sequence of names from {RECAL_GREEKS}, got "
                         f"{_short(greeks)}")
    out = tuple(greeks)
    if not out:
        raise ValueError(f"greeks must name at least one of {RECAL_GREEKS}")
    for g in out:
        if not (isinstance(g, str) and g in RECAL_GREEKS):
            raise ValueError(f"greeks: unknown greek {_short(g)}; allowed {RECAL_GREEKS}")
    if len(set(out)) != len(out):
        raise ValueError(f"greeks must be unique, got {out}")
    return out


def _resolve_params(p: Any, name: str, market: MarketState, allow_stale: bool,
                    stale: list[str]) -> tuple[Any, Any]:
    """(HestonParams, asof of the fit or None) under RC2."""
    from ..models import heston as _heston

    if isinstance(p, _heston.HestonParams):
        if p.measure != _MEASURE:
            raise ValueError(f"{name} must be risk-neutral ({_MEASURE!r}) HestonParams, got measure "
                             f"{p.measure!r} (P parameters cannot mark a Q book)")
        return p, None
    if all(hasattr(p, a) for a in ("params", "scope", "asof", "measure")):
        if p.measure != _MEASURE:
            raise ValueError(f"{name}: the fit's measure must be {_MEASURE!r}, got {p.measure!r}")
        if p.params is None:
            raise ValueError(f"{name}: a per-slice (or failed) HestonFit has params None; the "
                             "decomposition needs one joint parameter set per state (RC2)")
        if not isinstance(p.params, _heston.HestonParams) or p.params.measure != _MEASURE:
            raise ValueError(f"{name}: the fit's params must be {_MEASURE!r} HestonParams")
        asof = p.asof
        if asof is not None:
            asof = to_utc_instant(asof, f"{name}.asof")
            if asof > market.asof:
                raise ValueError(f"{name} is dated {asof} after its market state ({market.asof}): a "
                                 "fit cannot use quotes from the future (point-in-time rule)")
        if asof is None or asof != market.asof:
            if not allow_stale:
                raise ValueError(f"{name} is dated {asof} but its market state is {market.asof}; pass "
                                 "allow_stale_params=True to use stale parameters (recorded)")
            stale.append(name)
        return p.params, asof
    raise ValueError(f"{name} must be a Q-labelled HestonParams or a joint HestonFit, got "
                     f"{type(p).__name__}")


def _taus(positions: RecalPositions, market: MarketState, label: str) -> np.ndarray:
    if (positions.expiry <= market.asof).any():
        i = int(np.argmax(positions.expiry <= market.asof))
        raise ValueError(f"positions: position {positions.position_id[i]!r} has expired (expiry "
                         f"{positions.expiry[i]} <= {label}.asof {market.asof})")
    return np.asarray(year_fraction(market.asof, positions.expiry), dtype=np.float64).reshape(-1)


# --------------------------------------------------------------------------------------------- #
# pricing
# --------------------------------------------------------------------------------------------- #
def _extract(res: Any, greek: str) -> np.ndarray:
    if greek == "price":
        v = res.price
    elif greek == "vega_sqrt_v0":
        v = res.greeks.vega
    elif greek in ("delta", "gamma", "theta"):
        v = getattr(res.greeks, greek)
    else:
        v = res.greeks.extras[greek]
    return np.asarray(v, dtype=np.float64).reshape(-1)


def _price(positions: RecalPositions, market: MarketState, tau: np.ndarray, params: Any,
           need_greeks: bool, quad_tol: float, log: dict) -> Any:
    from ..models import heston as _heston

    res = _heston.price_grid(market.S, positions.K, tau, market.r, market.q, positions.right,
                             params=params, greeks=need_greeks, quad_tol=quad_tol)
    log["n_price_grid_calls"] += 1
    conv = np.asarray(res.diagnostics["quad_converged"], dtype=bool).reshape(-1)
    log["quad_converged"] = log["quad_converged"] and bool(conv.all())
    return res


def _param_step(name: str, x: float) -> tuple[float, float, float]:
    """The HE5 central-bump schedule of ``heston.price_grid`` for one model parameter."""
    if name == "xi":
        return central_bump(x, max(min(1e-4, 1e-2 * x), _XI_STEP_FLOOR), lower=0.0)
    if name == "rho":
        return central_bump(x, min(1e-4, 0.25 * (1.0 - abs(x))), lower=-1.0 + 0.5 * (1.0 + x),
                            upper=1.0 - 0.5 * (1.0 - x))
    return central_bump(x, min(1e-4, 1e-2 * x), lower=0.5 * x)


# --------------------------------------------------------------------------------------------- #
# the decomposition
# --------------------------------------------------------------------------------------------- #
def recalibration_decomposition(positions, market0, market1, params0, params1, *, greeks=("price", "delta"),
                                order="market_first", taylor=True, allow_stale_params=False,
                                quad_tol=1e-12) -> RecalibrationResult:
    """Two-bucket (market / calibration) decomposition of the change of each requested Greek of a
    Heston-marked European book between (market0, params0) and (market1, params1) (module docstring;
    RC1, RC2). Returns a ``RecalibrationResult`` (outside R1); every component "Q-model:heston"."""
    if not isinstance(positions, RecalPositions):
        raise ValueError(f"positions must be RecalPositions, got {type(positions).__name__}")
    for nm, m in (("market0", market0), ("market1", market1)):
        if not isinstance(m, MarketState):
            raise ValueError(f"{nm} must be a MarketState, got {type(m).__name__}")
    gnames = _greek_names(greeks)
    if not (isinstance(order, str) and order in RECAL_ORDERS):
        raise ValueError(f"order must be one of {RECAL_ORDERS}, got {_short(order)}")
    taylor = _flag(taylor, "taylor")
    allow_stale = _flag(allow_stale_params, "allow_stale_params")
    quad_tol = _real(quad_tol, "quad_tol", positive=True)
    if market1.asof < market0.asof:
        raise ValueError(f"market1.asof {market1.asof} is before market0.asof {market0.asof}")
    stale: list[str] = []
    p0, asof_p0 = _resolve_params(params0, "params0", market0, allow_stale, stale)
    p1, asof_p1 = _resolve_params(params1, "params1", market1, allow_stale, stale)
    tau0 = _taus(positions, market0, "market0")
    tau1 = _taus(positions, market1, "market1")

    log = {"n_price_grid_calls": 0, "quad_converged": True}
    need_greeks = any(g != "price" for g in gnames)
    states = {False: (market0, tau0), True: (market1, tau1)}
    plist = {False: p0, True: p1}
    corners: dict[tuple[bool, bool], np.ndarray] = {}
    res_m1p0 = None
    for a in (False, True):
        for b in (False, True):
            m, tau = states[a]
            want = need_greeks or (taylor and a and not b)
            res = _price(positions, m, tau, plist[b], want, quad_tol, log)
            if a and not b:
                res_m1p0 = res
            corners[(a, b)] = np.stack([_extract(res, g) for g in gnames]) * positions.units

    def value_of(names: tuple[str, str]):
        def v(masks: np.ndarray) -> np.ndarray:
            out = []
            for row in masks:
                at = dict(zip(names, (bool(x) for x in row)))
                out.append(corners[(at["market"], at["calibration"])])
            return np.stack(out)
        return v

    mf = stepwise_core(value_of(("market", "calibration")), ("market", "calibration"))
    cf = stepwise_core(value_of(("calibration", "market")), ("calibration", "market"))
    sh = shapley_core(value_of(_FACTORS), _FACTORS)

    def per_greek(arr2d: np.ndarray) -> dict[str, np.ndarray]:
        return {g: _ro(arr2d[i]) for i, g in enumerate(gnames)}

    def split(d: Mapping[str, np.ndarray]) -> dict[str, Mapping[str, np.ndarray]]:
        return {g: MappingProxyType({f: _ro(d[f][i]) for f in _FACTORS}) for i, g in enumerate(gnames)}

    G00, G11 = corners[(False, False)], corners[(True, True)]
    gap = mf["market"] - cf["market"]

    taylor_map = terms_map = resid_map = None
    steps: dict[str, Any] = {}
    if taylor:
        dp = {n: getattr(p1, n) - getattr(p0, n) for n in _PARAMS}
        terms = {g: {} for g in gnames}
        for n in _PARAMS:
            if dp[n] == 0.0:
                for g in gnames:
                    terms[g][n] = np.zeros(positions.n)
                continue
            other = [g for g in gnames if g != "price"]
            if "price" in gnames:
                d_price = _extract(res_m1p0, _PRICE_PARTIAL[n]) * positions.units
                terms["price"][n] = d_price * dp[n]
            if other:
                up, dn, width = _param_step(n, getattr(p0, n))
                steps[n] = {"up": up, "dn": dn, "width": width}
                r_up = _price(positions, market1, tau1, p0.replace(**{n: up}), True, quad_tol, log)
                r_dn = _price(positions, market1, tau1, p0.replace(**{n: dn}), True, quad_tol, log)
                for g in other:
                    dG = (_extract(r_up, g) - _extract(r_dn, g)) / width * positions.units
                    terms[g][n] = dG * dp[n]
        tay = {g: sum(terms[g][n] for n in _PARAMS) for g in gnames}
        i_of = {g: i for i, g in enumerate(gnames)}
        taylor_map = MappingProxyType({g: _ro(tay[g]) for g in gnames})
        terms_map = MappingProxyType({g: MappingProxyType({n: _ro(terms[g][n]) for n in _PARAMS})
                                      for g in gnames})
        resid_map = MappingProxyType({g: _ro(mf["calibration"][i_of[g]] - tay[g]) for g in gnames})

    diag = {
        "factors": _FACTORS,
        "tau0": _ro(tau0), "tau1": _ro(tau1),
        "asof0": market0.asof, "asof1": market1.asof,
        "params0": MappingProxyType(p0.as_kwargs()), "params1": MappingProxyType(p1.as_kwargs()),
        "params0_asof": asof_p0, "params1_asof": asof_p1,
        "stale_params": tuple(stale), "allow_stale_params": allow_stale,
        "quad_tol": quad_tol, "quad_converged": log["quad_converged"],
        "n_price_grid_calls": log["n_price_grid_calls"],
        "taylor_point": "(market1, params0)" if taylor else None,
        "taylor_steps": MappingProxyType(steps),
        "taylor_price_partials": "price_grid extras (HE5 central bumps on the base nodes)",
        "convention": ("a genuine implied-vol move reaches G only through the refitted parameters "
                       "and is labelled 'calibration' (RC1)"),
        "engine": "models.heston.price_grid",
    }
    return RecalibrationResult(
        greeks=gnames, position_id=positions.position_id, order=order,
        G00=MappingProxyType(per_greek(G00)), G11=MappingProxyType(per_greek(G11)),
        total=MappingProxyType(per_greek(G11 - G00)),
        market_first=MappingProxyType(split(mf)), calibration_first=MappingProxyType(split(cf)),
        shapley=MappingProxyType(split(sh)), order_gap=MappingProxyType(per_greek(gap)),
        taylor=taylor_map, taylor_terms=terms_map, taylor_residual=resid_map,
        measure=_MEASURE, units=_UNITS, diagnostics=MappingProxyType(diag))
