"""The roll: solve the cap strike of a buffer / cap structure so that the package costs m x ref.

Purpose [X]
    ``solve_plug(terms, pricer)`` finds the cap strike K_plug of a four-leg defined-outcome
    structure (deep ITM call +1, buffer-start put +1, buffer-end put -1, cap call -1) such that
    the package value per share equals the budget m x ref (SPEC §3.3, §6.1 Algorithm A; catalog
    DO.C08; plan card ``structures.roll``). Every failure raises a ValueError subclass with a
    diagnosis (``dlab.structures._schema``): the solve never returns a root it could not verify.

Three levels (owner decision D6; contract S1)
    pricing spot S   the pricer's (``pricer.spot``), never inferred from the terms
    reference ref    the budget basis: budget = m ref (SPEC §7 open item 2 default)
    level L          ``terms.level`` (strike_setting_level, else ref): fixed strikes = ratio x L,
                     the bracket is bracket x L, and the cap is reported vs L (primary) and ref
Equations (in solve order; contract §6 steps 1-11)
    1. validate: 0 < deep_ratio < buffer_end < buffer_start < bracket[0] < bracket[1] <= 10
       (``BRACKET_EXPANSION_CAP``; any buffer_start, the default 1.00 included); the S3 clock
       |pricer.T - T_term| <= CLOCK_ATOL (T_term = term_years, else ACT/365F dates); pricer.T >
       1e-12 (else "no time value: plug undefined")
    2. K_d, K_a, K_b = (deep_ratio, buffer_start, buffer_end) x L, priced ONCE with their roles:
       C_d = C(K_d), P_a = P(K_a), P_b = P(K_b) (never re-priced inside the objective). A
       non-finite price here, in the S6 grid, a probe or g raises StructureError "pricer returned
       NaN at K=..."; for a dlab adapter the message quotes the wrapped engine's own diagnostic
       texts (e.g. Heston quadrature non-convergence, the PDE cell-Peclet refusal)
    3. S5 deep-leg check (``pricing.deep_leg_check``) before any cap is computed; a failure raises
       DeepLegError (default) or is flagged (on_deep_leg="flag": deep_leg_ok False). The check
       re-queries C(K_d); its price must equal the step-2 C_d (rtol 1e-15, else StructureError),
       so the checked number is the number used (review R3-06)
    4. fixed = C_d + P_a - P_b;  budget = m ref;  c* = fixed - budget (the required call credit)
    5. existence (ERRATA DO-06): c* <= 0 -> case "a" (no short call needed, cap unbounded);
       c* >= S e^{-qT} -> case "b" (unattainable)
    6. S6 uniqueness pre-check: for strike-dependent marks (``pricer.has_marks``) C(K, sigma(K)) on
       a MONOTONICITY_POINTS linspace over [K_lo, K_hi] may not increase by more than
       MONOTONICITY_RTOL x L between neighbours (else MarksArbitrageError); then, for every
       pricer, three probes at K_lo, (K_lo + K_hi)/2, K_hi with the same refusal threshold
    7. C(K_lo) <= c* -> case "c" (plug below K_lo: cap below the lower-bracket ratio)
    8. g(K) = fixed - C(K, role "cap") - budget (increasing); while g(hi) < 0: hi <- min(2 hi,
       10 L); g(10 L) < 0 -> case "d" (plug above 10 L). After an expansion the S6 grid reruns
       on the final [K_lo, hi] for strike-dependent marks.
    9. K_plug = brentq(g, K_lo, hi, xtol_eff) with the scale-aware strike tolerance
       xtol_eff = min(xtol, _XTOL_SCALE x BUDGET_RTOL x min(ref, L)), _XTOL_SCALE = 1/2
       (iterations and function calls recorded; the requested xtol and xtol_eff are both kept)
    10. adapter post-check |fixed - C(K_plug) - budget| <= BUDGET_RTOL ref (NaN-safe)
    11. structure = SetStructure.from_terms(terms, K_plug); Book path ``bridge.price_structure``
        at the trade instant (blotter, package value, opt-in Greeks); second post-check
        |package_value - budget| <= BUDGET_RTOL ref; cap_vs_level = K_plug/L - 1,
        cap_vs_reference = K_plug/ref - 1
    A non-finite price anywhere (fixed legs, grid, probes, g, post-check) raises
    "pricer returned NaN at K=...", so brentq never sees a NaN.
    Tolerance scale (review R3-01; refines ERRATA DO-12, which checked the bound at S0 = 745.38
    only). brentq stops with |K_plug - K*| < xtol_eff + 4 eps K, so the budget residual is
    <= |dC/dK| xtol_eff <= e^{-rT} x 0.5 x BUDGET_RTOL x ref (|dC/dK| <= e^{-rT} without
    call-spread arbitrage) and the cap error is <= 0.5 x BUDGET_RTOL (decimal) on both bases
    when ref and L are close. An absolute xtol alone is not scale-free: at the default 1e-6 the
    bound e^{-rT} x 1e-6 exceeds 1e-8 x ref below ref ~ 100, and the old solve refused
    well-posed plugs at ref = 1 or 2 ("budget identity failed") and missed the cap by xtol / L
    (2.3e-8 at ref 5). Above ref = L = 200, xtol_eff is the requested xtol (the mock and every
    Phase 4 anchor run at 1e-6: residual 0.214369e-6 vs 7.45e-6). A looser request (e.g. 5) is
    tightened, never refused; xtol stays an upper bound on the strike error.

Units
    Strikes, prices, c*, fixed, budget, residuals: currency per share (per reference share). Caps:
    decimal (0.157 = 15.7%). xtol, xtol_eff: strike units. T: ACT/365F years. Greeks (opt-in):
    raw per share in the engine's vega_kind; dollar Greeks from ``dlab.exposure.aggregate`` only.
Measures
    RollResult.measure is the pricer's label ("Q", "Q-model:merton", "Q-model:heston"); the
    deep-leg record in diagnostics carries its own mixed labels (forward intrinsic
    "Q-model-free"). Nothing here is P.
Quoted strike range (Phase 6, contract QL6)
    A pricer may expose ``strike_range`` = (K_min, K_max) (``structures.ladder.LadderPricer``;
    engines have none, ``getattr`` default None, and solve exactly as before). Then step 1 also
    requires [b0 L, b1 L] and the buffer strikes K_a, K_b inside the range (ValueError naming
    ``bracket`` / the role, before any pricing: no extrapolation), the step-8 expansion stops at
    K_max (g(K_max) < 0 is case "d" with detail reason "plug above the highest quoted strike (no
    extrapolation)"), the S6 grid runs on the in-range bracket, and diagnostics record
    ``strike_range`` and ``ladder`` (name, ladder_size, range, interpolant check, deep-put
    bounds).

Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §3.3, §3.4, §5.2 roll.py, §5.4, §6.1, §7 Proposed
    (bracket, tolerance) and items 1-2; specs/COMPONENT_CATALOG.md DO.C08 (and DO.C10 for the
    dollar Greeks); IMPLEMENTATION_PLAN §3 card ``structures.roll``, owner decision D6; Phase 4
    interface contract §0.3 S1, S3, S5, S6, S8, S15, §6; Phase 6 interface contract §10.2 (QL6);
    ERRATA DO-01, DO-02, DO-06, DO-11, DO-12, DO-14, DO-15, DO-24, DO-26 and the DO reader
    flag (no level argument; spot vs reference); Phase 4 review findings R3-01 (tolerance scale)
    and R3-06 (checked deep price).

Limitations
    * D6 is realized through the terms (``reference`` and ``strike_setting_level``), not
      ``solve_plug`` arguments (contract §15 #20); the budget basis is m ref (§15 #1).
    * Uniqueness is guaranteed only for call-spread-arbitrage-free marks (DO-06): the S6 grid
      checks strike-dependent marks on the bracket only (400 points), and engines without marks
      get three probes. A probe failure on a model engine is also reported as
      MarksArbitrageError (the engine's C(K) increases on the bracket).
    * The far-wing differences of C(K) underflow, so the refusal threshold is an increase above
      MONOTONICITY_RTOL x L, not strict negativity (ERRATA DO-06 clarification).
    * The Book path (``price_positions`` with ``pricer.pricer_spec()``) must reproduce the
      adapter's prices: an adapter whose spec prices differently fails the second post-check.
    * The engine must be continuous in K near the root: brentq brackets a sign change, and a
      jump in C(K) there is caught only by the step-10 post-check (refused, never returned).
    * ``pricing.deep_leg_check`` takes no precomputed price (frozen signature), so C(K_d) is
      queried twice; an engine that is not deterministic for one strike is refused (step 3).
    * The strike tolerance is relative to min(ref, L) below ref = L = 200 (xtol_eff). The cap is
      determined to 0.5e-8 only where |dC/dK| is not negligible at the plug: rounding in the
      prices (about eps x ref) moves the root of g by about eps x ref / |dC/dK|, which is large
      for an extremely out-of-the-money plug (conditioning, not the solver tolerance).
    * With on_deep_leg="flag" the cap of a failed deep-leg check is computed with the engine's
      deep price as given; it is reported, never an anchor (the legacy Heston 23.6158%, DO-01).
    * European legs only; no Monte Carlo (S12); one constant r, q per pricer.
    * Cost (measured on the mock, numpy 2.x): BS marks about 7-9 ms per solve (3 fixed legs,
      the 400-point S6 grid, 3 probes, about 12 brentq calls, the post-check and the Book path);
      CRR-801 about 70-75 ms, FDM 301x200 about 85-105 ms, Merton about 13 ms, Heston about
      50 ms (Greeks roughly double these). The earlier 10-12 ms for BS marks included the
      eagerly built error text of ``dlab._util.arrays.as_float_array`` (fixed upstream).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
from scipy.optimize import brentq

from ..greeks.units import ConventionSet
from ._schema import (
    BRACKET_EXPANSION_CAP,
    BUDGET_RTOL,
    CLOCK_ATOL,
    DEFAULT_BRACKET,
    DEFAULT_XTOL,
    LEG_ROLES,
    MONOTONICITY_POINTS,
    MONOTONICITY_RTOL,
    ON_DEEP_LEG,
    PRICER_KINDS,
    ClockError,
    DeepLegError,
    MarksArbitrageError,
    PlugExistenceError,
    StructureError,
)
from .bridge import price_structure
from .definitions import BufferCapTerms, RollResult, SetStructure
from .pricing import PackagePricer, _Adapter, deep_leg_check

__all__ = ["solve_plug"]

#: below this remaining term (years) a plug is undefined (the engines' T -> 0 branch)
_T_MIN = 1e-12
_ORDERS = (1, 2, 3)
_FIXED_ROLES = LEG_ROLES[:3]
_FIXED_RIGHTS = ("call", "put", "put")
#: brentq runs at min(xtol, _XTOL_SCALE x BUDGET_RTOL x min(ref, L)) (review R3-01): the factor
#: 1/2 keeps the budget residual inside the step-10 post-check while e^{-rT} < 2
_XTOL_SCALE = 0.5
#: the S5 check's re-queried C(K_d) must equal the solve's C_d to a few ulps (review R3-06)
_SAME_PRICE_RTOL = 1e-15


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _finite(x: Any, name: str, *, lo: float | None = None, lo_open: bool = False) -> float:
    """A finite real input as a Python float; bools, NaN, +/-inf and non-numbers raise."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer,
                                                               np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    if lo is not None and not (v > lo if lo_open else v >= lo):
        raise ValueError(f"{name} must be {'>' if lo_open else '>='} {lo:g}, got {v!r}")
    return v


def _validate_options(greeks: Any, order: Any, conventions: Any, on_deep_leg: Any,
                      xtol: Any) -> float:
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
    return _finite(xtol, "xtol (brentq tolerance, strike units)", lo=0.0, lo_open=True)


def _validate_pricer(pricer: Any) -> tuple[float, float, float, float]:
    if not isinstance(pricer, PackagePricer):
        raise ValueError(f"pricer must satisfy the PackagePricer protocol (name, kind, spot, r, "
                         f"q, T, labels, has_marks, deep_leg_tol, price, leg_sigma, "
                         f"pricer_spec, with_market), got {_short(pricer)}")
    if pricer.kind not in PRICER_KINDS:
        raise ValueError(f"pricer.kind must be one of {PRICER_KINDS}, got {_short(pricer.kind)}")
    S = _finite(pricer.spot, "pricer.spot", lo=0.0, lo_open=True)
    r = _finite(pricer.r, "pricer.r")
    q = _finite(pricer.q, "pricer.q")
    T = _finite(pricer.T, "pricer.T (years)", lo=0.0)
    return S, r, q, T


def _bracket_ratios(bracket: Any) -> tuple[float, float]:
    """The bracket as two floats (``BufferCapTerms.bracket_strikes`` validates the chain)."""
    if isinstance(bracket, (str, bytes)) or not isinstance(bracket, (tuple, list, np.ndarray)) \
            or len(bracket) != 2:
        raise ValueError(f"bracket must be a pair (lower, upper) of ratios of L, got "
                         f"{_short(bracket)}")
    return (_finite(bracket[0], "bracket[0]"), _finite(bracket[1], "bracket[1]"))


# --------------------------------------------------------------------------------------------- #
# pricing helpers (every price is checked; NaN never reaches brentq)
# --------------------------------------------------------------------------------------------- #
def _engine_texts(pricer: Any, K: float, right: str, role: str | None) -> tuple[str, ...]:
    """The wrapped engine's own diagnostic texts (warnings, then error) for a non-finite price:
    a dlab adapter is re-run through its engine (deterministic; failure path only), as
    ``pricing.deep_leg_check`` does (review R2-F2). Empty for any other pricer, and when the
    engine's own price is finite (the NaN came from an override of ``price``)."""
    if not isinstance(pricer, _Adapter):
        return ()
    value, texts = pricer._priced(K, right, role)
    if np.all(np.isfinite(np.asarray(value, dtype=np.float64))):
        return ()
    return tuple(str(t) for t in texts)


def _nan_error(pricer: Any, K: float, right: str, role: str | None, value: Any,
               where: str) -> StructureError:
    texts = _engine_texts(pricer, K, right, role)
    advice = (f"engine diagnostics: {'; '.join(texts)}" if texts else
              "check the engine diagnostics (e.g. quadrature convergence) or the marks at this "
              "strike")
    return StructureError(
        f"pricer returned NaN at K={K:.10g} ({right}, role {role!r}; {where}): got {value!r} "
        f"from pricer {pricer.name!r}. A non-finite leg price makes the plug unverifiable; "
        + advice)


def _price_one(pricer: Any, K: float, right: str, role: str | None, where: str) -> float:
    v = pricer.price(K, right, role=role)
    a = np.asarray(v, dtype=np.float64)
    if a.size != 1:
        raise ValueError(f"pricer.price({K!r}, {right!r}) returned {a.size} values for one "
                         f"strike (R1: a scalar strike gives one value)")
    x = float(a.reshape(-1)[0])
    if not math.isfinite(x):
        raise _nan_error(pricer, K, right, role, x, where)
    return x


def _price_grid(pricer: Any, grid: np.ndarray, where: str) -> np.ndarray:
    C = np.asarray(pricer.price(grid, "call", role="cap"), dtype=np.float64)
    if C.shape != grid.shape:
        raise ValueError(f"pricer.price(array of {grid.size} strikes) returned shape {C.shape} "
                         f"(R1: arrays keep their shape)")
    bad = ~np.isfinite(C)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        raise _nan_error(pricer, float(grid[i]), "call", "cap", float(C[i]), where)
    return C


def _grid_check(pricer: Any, lo: float, hi: float, tol: float) -> dict[str, Any]:
    """S6: C(K, sigma(K)) on MONOTONICITY_POINTS strikes over [lo, hi]; the largest increase
    between neighbours (at the right-hand strike of the pair) must not exceed ``tol``."""
    grid = np.linspace(lo, hi, MONOTONICITY_POINTS)
    C = _price_grid(pricer, grid, f"S6 monotonicity grid over [{lo:.10g}, {hi:.10g}]")
    d = np.diff(C)
    i = int(np.argmax(d))
    rec = {"range": (float(lo), float(hi)), "max_increase": float(d[i]),
           "at_K": float(grid[i + 1])}
    if not rec["max_increase"] <= tol:
        raise MarksArbitrageError(max_increase=rec["max_increase"], at_K=rec["at_K"],
                                  grid=(float(lo), float(hi)))
    return rec


# --------------------------------------------------------------------------------------------- #
# solve
# --------------------------------------------------------------------------------------------- #
def solve_plug(terms: BufferCapTerms, pricer: PackagePricer, *,
               bracket: tuple[float, float] = DEFAULT_BRACKET, xtol: float = DEFAULT_XTOL,
               greeks: bool = False, order: int = 1,
               conventions: ConventionSet = ConventionSet(),  # noqa: B008 (frozen value)
               on_deep_leg: str = "raise") -> RollResult:
    """Solve the cap strike K_plug with Pi(K_plug) = m ref (module docstring, steps 1-11).

    Parameters
        terms        BufferCapTerms (reference, multiplier, ratios, strike-setting level, dates
                     or term_years)
        pricer       a PackagePricer at the trade date: its T must equal the terms' T_term
                     (S3) and its spot is the pricing spot (S1)
        bracket      (b0, b1) ratios of L; buffer_start < b0 < b1 <= 10; the upper end doubles
                     up to 10 L while g(hi) < 0. A pricer with ``strike_range`` (K_min, K_max)
                     (LadderPricer; Phase 6 QL6): [b0 L, b1 L] must lie inside it (ValueError
                     naming bracket, before any pricing; the default (1.01, 3.0) exceeds a
                     1.5 L ladder), the buffer strikes too (ValueError naming the role), the
                     expansion stops at K_max and g(K_max) < 0 is PlugExistenceError case "d"
                     (detail "reason": plug above the highest quoted strike); the solve records
                     ``diagnostics["strike_range"]`` and ``diagnostics["ladder"]``
        xtol         requested strike tolerance (> 0; default 1e-6, DO-02 / DO-12); brentq runs
                     at min(xtol, _XTOL_SCALE x BUDGET_RTOL x min(ref, L)) so the budget
                     post-check holds at every scale (review R3-01)
        greeks       opt-in raw package Greeks and dollar Greeks (Book path; S8)
        order        Greek order passed to ``price_positions`` (needs greeks=True above 1)
        conventions  display conventions of the dollar Greeks (``dlab.greeks.units``)
        on_deep_leg  "raise" (DeepLegError on a failed S5 check) or "flag" (record and continue)
    Returns a RollResult (plug, both cap bases, c*, fixed cost, budget, Book-path package value
    and blotter, opt-in Greeks, deep_leg_ok, pricer labels, units, diagnostics).
    Raises ValueError (invalid input), ClockError (S3), DeepLegError (S5), PlugExistenceError
    (cases a-d, DO-06), MarksArbitrageError (S6), StructureError (NaN prices, non-convergence,
    a failed budget post-check).
    """
    # 1. validate ------------------------------------------------------------------------------
    if not isinstance(terms, BufferCapTerms):
        raise ValueError(f"terms must be a dlab.structures BufferCapTerms (ratio terms; a "
                         f"SetStructure is already solved), got {type(terms).__name__}")
    xtol = _validate_options(greeks, order, conventions, on_deep_leg, xtol)
    greeks, order = bool(greeks), int(order)
    S, r, q, T = _validate_pricer(pricer)
    b0, b1 = _bracket_ratios(bracket)
    K_lo, K_hi = terms.bracket_strikes((b0, b1))            # validates the bracket chain
    L, ref = float(terms.level), float(terms.reference)
    T_term, clock = terms.term()
    if not abs(T - T_term) <= CLOCK_ATOL:
        raise ClockError(kind="mismatch", clock=clock,
                         values={"pricer_T": T, "T_term": T_term,
                                 "trade_instant": terms.trade_instant,
                                 "expiry_instant": terms.expiry_instant})
    if not T > _T_MIN:
        raise ClockError(kind="no_time_value", clock=clock, values={"pricer_T": T})
    legs = terms.fixed_legs()
    # Phase 6 QL6: a pricer that quotes a strike range (LadderPricer) never extrapolates. The
    # bracket and the buffer legs must lie inside it, checked here before any pricing (the deep
    # leg may lie below K_min: the pricer prices it by parity). Engines have no strike_range.
    strike_range = getattr(pricer, "strike_range", None)
    if strike_range is not None:
        rng = (_finite(strike_range[0], "pricer.strike_range[0] (K_min)", lo=0.0, lo_open=True),
               _finite(strike_range[1], "pricer.strike_range[1] (K_max)", lo=0.0, lo_open=True))
        strike_range = rng
        if not (rng[0] <= K_lo and K_hi <= rng[1]):
            raise ValueError(
                f"bracket {(b0, b1)!r} x L = [{K_lo:.10g}, {K_hi:.10g}] is not inside the quoted "
                f"strike range [K_min, K_max] = [{rng[0]:.10g}, {rng[1]:.10g}] of pricer "
                f"{pricer.name!r}: the plug solve never extrapolates a quote ladder (contract "
                f"QL6); pass a bracket inside the range, e.g. ({b0!r}, {rng[1] / L!r})")
        for leg in legs[1:]:
            if not rng[0] <= leg.strike <= rng[1]:
                raise ValueError(
                    f"{leg.role} strike {leg.strike:.10g} is outside the quoted strike range "
                    f"[K_min, K_max] = [{rng[0]:.10g}, {rng[1]:.10g}] of pricer {pricer.name!r} "
                    "(no extrapolation, contract QL6)")

    # 2. fixed legs, priced once ---------------------------------------------------------------
    K_fixed = tuple(float(leg.strike) for leg in legs)
    V_fixed = tuple(_price_one(pricer, K, right, role, "fixed leg (step 2)")
                    for K, right, role in zip(K_fixed, _FIXED_RIGHTS, _FIXED_ROLES))
    C_d, P_a, P_b = V_fixed
    K_d = K_fixed[0]

    # 3. deep-leg check (S5) before anything else ----------------------------------------------
    # deep_leg_check re-queries C(K_d) (its frozen signature takes no price): the checked price
    # must be the C_d that enters `fixed`, else the check validated another number (R3-06)
    check = deep_leg_check(pricer, K_d, role="deep")
    if not abs(check.price - C_d) <= _SAME_PRICE_RTOL * max(1.0, abs(C_d)):
        raise StructureError(
            f"deep-leg check priced C(K_d={K_d:.10g}) = {check.price!r}, but the solve uses "
            f"C_d = {C_d!r} (|diff| {abs(check.price - C_d):.3e}; pricer {pricer.name!r}): the "
            "engine is not deterministic for one strike, so the S5 check would not cover the "
            "price used in the budget")
    check_dict = check.as_dict()
    if not check.ok and on_deep_leg == "raise":
        raise DeepLegError(kind=check.kind, check=check_dict, pricer=pricer.name)

    # 4. credit ----------------------------------------------------------------------------------
    fixed = C_d + P_a - P_b
    budget = float(terms.budget)
    c_star = fixed - budget
    s_fwd = S * math.exp(-q * T)

    # 5. existence (DO-06) -----------------------------------------------------------------------
    detail = {"fixed": fixed, "budget": budget}
    if not c_star > 0.0:
        raise PlugExistenceError(case="a", c_star=c_star, threshold=0.0, detail=detail)
    if not c_star < s_fwd:
        raise PlugExistenceError(case="b", c_star=c_star, threshold=s_fwd, detail=detail)

    def call(K: float, where: str) -> float:
        return _price_one(pricer, K, "call", "cap", where)

    def g(K: float) -> float:
        return fixed - call(float(K), "objective g (steps 8-9)") - budget

    # 6. S6 pre-check: grid (strike-dependent marks), then three probes (every pricer) --------
    tol = MONOTONICITY_RTOL * L
    has_marks = bool(pricer.has_marks)
    runs: list[dict[str, Any]] = []
    if has_marks:
        runs.append(_grid_check(pricer, K_lo, K_hi, tol))
    K3 = (K_lo, 0.5 * (K_lo + K_hi), K_hi)
    C3 = tuple(call(K, "S6 probe") for K in K3)
    g3 = tuple(fixed - c - budget for c in C3)
    inc = (C3[1] - C3[0], C3[2] - C3[1])
    j = 0 if inc[0] >= inc[1] else 1
    probes = {"K": K3, "C": C3, "g": g3, "max_increase": float(inc[j]),
              "at_K": float(K3[j + 1]), "tol": tol}
    if not probes["max_increase"] <= tol:
        raise MarksArbitrageError(max_increase=probes["max_increase"], at_K=probes["at_K"],
                                  grid=(K_lo, K_hi))

    # 7. case c: plug below K_lo -----------------------------------------------------------------
    if not C3[0] > c_star:
        raise PlugExistenceError(case="c", c_star=c_star, threshold=C3[0],
                                 detail={**detail, "K_lo": K_lo})

    # 8. upper-bracket expansion (capped at K_max for a quoted strike range, QL6) --------------
    K_cap = BRACKET_EXPANSION_CAP * L
    capped_by_range = strike_range is not None and strike_range[1] < K_cap
    if capped_by_range:
        K_cap = strike_range[1]
    hi, g_hi = K_hi, g3[2]
    n_exp = 0
    while g_hi < 0.0:
        if not hi < K_cap:
            extra = ({"K_max": K_cap, "reason": "plug above the highest quoted strike (no "
                      "extrapolation)"} if capped_by_range else {})
            raise PlugExistenceError(case="d", c_star=c_star, threshold=g_hi,
                                     detail={**detail, "hi": hi, **extra})
        hi = min(2.0 * hi, K_cap)
        g_hi = g(hi)
        n_exp += 1
    expanded = n_exp > 0
    if expanded and has_marks:
        runs.append(_grid_check(pricer, K_lo, hi, tol))

    # 9. solve (scale-aware strike tolerance; module docstring "Tolerance scale") ---------------
    xtol_eff = min(xtol, _XTOL_SCALE * BUDGET_RTOL * min(ref, L))
    K_plug, res = brentq(g, K_lo, hi, xtol=xtol_eff, full_output=True, disp=False)
    K_plug = float(K_plug)
    if not res.converged:
        raise StructureError(f"brentq did not converge on [{K_lo:.10g}, {hi:.10g}] "
                             f"({res.flag}; {res.iterations} iterations, {res.function_calls} "
                             f"calls) for pricer {pricer.name!r}")

    # 10. adapter post-check ---------------------------------------------------------------------
    C_plug = call(K_plug, "post-check (step 10)")
    residual = fixed - C_plug - budget
    budget_tol = BUDGET_RTOL * ref
    if not abs(residual) <= budget_tol:
        raise StructureError(f"budget identity failed at K_plug={K_plug:.10g}: |fixed - C(K_plug) "
                             f"- budget| = {abs(residual):.3e} > BUDGET_RTOL x ref = "
                             f"{budget_tol:.3e} (pricer {pricer.name!r}; xtol {xtol:g}, brentq "
                             f"xtol_eff {xtol_eff:.3e}): brentq bracketed a sign change of g "
                             f"that is not a budget solution; the pricer's C(K) is most likely "
                             f"discontinuous near K_plug")

    # 11. assemble (Book path) -------------------------------------------------------------------
    structure = SetStructure.from_terms(terms, K_plug)
    sp = price_structure(structure, pricer, as_of=terms.trade_instant, greeks=greeks,
                         order=order, conventions=conventions)
    residual_book = sp.package_value - budget
    if not abs(residual_book) <= budget_tol:
        raise StructureError(
            f"Book-path budget identity failed at K_plug={K_plug:.10g}: |package_value - "
            f"budget| = {abs(residual_book):.3e} > {budget_tol:.3e} (pricer {pricer.name!r}; "
            f"engine errors {sp.diagnostics.get('n_engine_errors')}); the Book path "
            "(price_positions with pricer.pricer_spec()) must reproduce the adapter's prices")
    adapter = np.array([C_d, P_a, P_b, C_plug])
    book_diff = float(np.max(np.abs(np.asarray(sp.values, dtype=float) - adapter)))

    mono = {"method": f"grid-{MONOTONICITY_POINTS}" if has_marks else "probes-3",
            "points": MONOTONICITY_POINTS if has_marks else 3, "tol": tol}
    if has_marks:
        worst = max(runs, key=lambda x: x["max_increase"])
        mono.update(max_increase=worst["max_increase"], at_K=worst["at_K"],
                    ranges=tuple(x["range"] for x in runs), runs=tuple(runs))
    else:
        mono.update(max_increase=probes["max_increase"], at_K=probes["at_K"],
                    ranges=((K_lo, K_hi),))
    marks = getattr(pricer, "marks", None)
    leg_marks = getattr(pricer, "leg_marks", None)
    diagnostics: dict[str, Any] = {
        "bracket_ratios": (b0, b1), "bracket": (K_lo, float(hi)), "bracket_initial": (K_lo, K_hi),
        "expanded": expanded, "expansions": n_exp,
        "iterations": int(res.iterations), "function_calls": int(res.function_calls),
        "converged": bool(res.converged), "xtol": xtol, "xtol_effective": xtol_eff,
        "budget_residual": residual, "budget_residual_book": residual_book,
        "budget_tol": budget_tol,
        "deep_leg": check_dict, "on_deep_leg": on_deep_leg,
        "monotonicity_check": mono, "probes": probes,
        "fixed_legs": {"roles": _FIXED_ROLES, "strikes": K_fixed, "prices": V_fixed},
        "C_plug": C_plug,
        "existence": {"c_star": c_star, "S_exp_minus_qT": s_fwd, "C_K_lo": C3[0],
                      "g_K_lo": g3[0], "g_hi": g_hi},
        "book_path_max_abs_diff": book_diff,
        "pricer_name": pricer.name, "pricer_kind": pricer.kind,
        "marks_name": getattr(marks, "name", None),
        "leg_marks_names": ({k: getattr(v, "name", None) for k, v in leg_marks.items()}
                            if isinstance(leg_marks, Mapping) else None),
        "spot": S, "reference": ref, "strike_setting_level": L,
        "level_source": ("strike_setting_level" if terms.strike_setting_level is not None
                         else "reference"),
        "T_source": clock, "T_term": T_term,
        "missing_dollar_keys": tuple(sp.diagnostics.get("missing_dollar_keys", ())),
        "dropped_extras": tuple(sp.diagnostics.get("dropped_extras", ())),
        "book_path": dict(sp.diagnostics),
    }
    if strike_range is not None:                      # QL6: the quote-ladder record
        ladder = getattr(pricer, "ladder", None)
        check_diag = check_dict.get("diagnostics") or {}
        diagnostics["strike_range"] = strike_range
        diagnostics["ladder"] = {
            "name": getattr(ladder, "name", None),
            "ladder_size": getattr(ladder, "ladder_size", None),
            "range": strike_range,
            "interp_check": dict(getattr(ladder, "interp_check", None) or {}),
            "deep_put_bounds": check_diag.get("deep_put_bounds"),
            "bounds_exceed_tolerance": check_diag.get("bounds_exceed_tolerance"),
            "quote_state": getattr(pricer, "quote_state", None),
        }
    return RollResult(
        terms=terms, structure=structure, pricer=pricer, plug_strike=K_plug,
        cap_vs_level=K_plug / L - 1.0, cap_vs_reference=K_plug / ref - 1.0,
        required_credit=c_star, fixed_cost=fixed, budget=budget,
        package_value=sp.package_value, blotter=sp.blotter, greeks=sp.package_greeks,
        dollar_greeks=sp.dollar_greeks, exposure=sp.exposure, spot=S, r=r, q=q, T=T,
        deep_leg_ok=bool(check.ok), pricer_name=pricer.name, pricer_kind=pricer.kind,
        measure=sp.measure, model_id=sp.model_id, vega_kind=sp.vega_kind,
        vol_basis=sp.vol_basis, diagnostics=diagnostics)
