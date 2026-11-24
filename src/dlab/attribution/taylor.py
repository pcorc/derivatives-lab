"""The single Taylor ("risk-based") P&L engine: Levels A, B, B+ at t0 Greeks, and the exclusive avg mode.

Purpose
    Explain the change in value of a position over one period by a truncated Taylor expansion in raw
    Greeks. Every Taylor number in dlab (attribution, scenario-grid Taylor surfaces, the infographic
    reproduction, the gamma–theta cross-check) comes from ``taylor_terms``; nothing else multiplies a
    Greek by a move (plan §1.5: one Taylor engine). The kernel is pure array math: it never prices,
    never reads a snapshot and imports nothing from ``dlab.exposure``. The residual (actual − Σ
    components) is the caller's: it needs an actual P&L (full revaluation or marks).

API
    taylor_terms(g0, *, dS, dsigma, dt, dr=0.0, dq=0.0, N=1.0, level="B", greek_eval="t0", g1=None,
                 theta_tt=None, measure="Q") -> TaylorTerms
    bsm_theta_tt(S, K, T, r, sigma, q=0.0, right="call") -> d2V/dt2 (central T difference)
    TAYLOR_LEVELS = ("A", "B", "B+"), GREEK_EVAL = ("t0", "avg")   (re-exported from _schema)
    TRUNCATION[level | "avg"]   truncation-order label stored on every result (ERRATA GP-16)
    DELTA_CONVEXITY_LABEL       label of the avg-mode info quantity (ERRATA GP-25)
    LEVEL_COMPONENTS[level], AVG_COMPONENTS   component names in summation / reporting order

Equations (N = n·M signed units of the underlying; Greeks raw, per unit of underlying; Θ, charm, veta
are d/dt per calendar year, so the time terms carry a + sign; components in this order)
    Level A  (t0)  delta  N·Δ·ΔS          gamma  N·½Γ·ΔS²          vega   N·ν·Δσ        theta  N·Θ·Δt
    Level B  (t0)  A + rho N·ρ·Δr         epsilon N·ε·Δq           vanna  N·Vanna·ΔS·Δσ
                       volga N·½Volga·Δσ²  charm  N·Charm·ΔS·Δt
    Level B+ (t0)  B + veta N·Veta·Δσ·Δt   theta_tt N·½Θ_tt·Δt²     (GV.C07 extension [X]; Θ_tt = d²V/dt²)
    avg            delta N·½(Δ0+Δ1)·ΔS   vega N·½(ν0+ν1)·Δσ   theta N·½(Θ0+Θ1)·Δt   rho N·½(ρ0+ρ1)·Δr
                   epsilon N·½(ε0+ε1)·Δq; NO second-order term (the trapezoid rule on ∫∇V·dx already
                   contains them: ERRATA GP-04, GP-13); info["delta_convexity"] = N·½(Δ1−Δ0)·ΔS
                   = gamma + ½vanna + ½charm + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq + O(3) (GP-25), never summed.
    total = Σ components (in the order above); only ``components`` are summed, never ``info``.
    Truncation orders (ERRATA GP-16, stored verbatim in TRUNCATION / TaylorTerms.truncation):
      A   O(‖Δx‖²) on joint moves; third order only for pure spot moves and under diffusive scaling
          Δt ∝ ΔS² (Δσ = Δr = Δq = 0); O(Δt²) for pure time moves;
      B   third order only along (S, σ) with Δt = Δr = Δq = 0, otherwise second order (it omits
          veta·ΔσΔt, ½Θ_tt·Δt² and the rate / dividend cross terms);
      B+  third order in (S, σ, t) when Δr = Δq = 0 (complete second order in S, σ, t);
      avg third order on joint moves of all five factors (uses t1 Greeks: ex-post only).
    bsm_theta_tt: Θ_tt = d²V/dt² = −dΘ/dT = −[Θ(T + h) − Θ(T − h)] / (2h), h = min(1e-5, T/10) years,
      Θ from ``dlab.greeks.bsm`` (central differences in τ: ERRATA GP-10, GP-15).

Rules
    * Combinations: ``greek_eval="avg"`` requires ``level=None`` and ``g1``; any level with avg raises
      (GP-04 / GP-13). ``greek_eval="t0"`` requires a level. ``g1`` is accepted only by avg,
      ``theta_tt`` only (and always) by B+.
    * avg results set ``uses_t1_information=True`` and ``point_in_time=False`` (docs/conventions.md
      §7): they are ex-post explains and must never feed ex-ante exposure.
    * vega_kind (ERRATA HP-28): ``g0.vega_kind != "sigma"`` with any Δσ ≠ 0 (NaN counts as possibly
      nonzero) raises; avg also needs ``g1.vega_kind == g0.vega_kind``. A sticky-strike Δσ is a move
      of the Black-Scholes implied vol; it has no meaning for a Heston sqrt(v0) or a normal vol. The
      kernel sees only vega_kind; callers enforce the vol_basis rule (contract L11) before calling.
    * Missing Greeks ("needed" = the level requires the term AND its move product — ΔS, ΔS², Δσ, Δt,
      Δr, Δq, ΔSΔσ, Δσ², ΔSΔt, ΔσΔt, Δt² — is nonzero): per cell, a Greek that is None (not computed
      by the engine) gives a component of exactly 0.0 where the product is exactly 0 and NaN (and a
      NaN total) where it is nonzero or NaN; such a Greek is listed in ``missing``. A Greek that is
      present but NaN (an R2 Dirac cell, an engine NaN) keeps NaN·0 = NaN: it is never treated as
      "not needed".
    * Equity rows never enter the kernel (callers book delta = E·ΔS, everything else 0.0).

Units
    Inputs: ΔS in currency per unit of underlying; Δσ decimal (0.01 = 1 vol point) of the vol named
    by vega_kind; Δt calendar years (ACT/365F); Δr, Δq decimal continuous rates; N signed units of
    the underlying (n·M); Greeks raw (``dlab.core.result.GREEK_UNITS``); Θ_tt per calendar year².
    Outputs: every component, the total and ``info["delta_convexity"]`` are "currency (N applied)".
    No display scaling happens here (docs/conventions.md §3; that is ``dlab.greeks.units``).

Shapes (owner decision R1)
    Every move, N, theta_tt and every Greek the level uses broadcast together (a book of n positions
    is (n,); a scenario grid is (cells, n) moves against (n,) Greeks). All inputs 0-d -> Python
    floats; any input with ndim >= 1 -> float64 arrays of the broadcast shape ((1,) stays (1,)).

Input policy
    ±inf in a move, N, theta_tt or any Greek field the level uses (g0 and, in avg mode, g1) raises
    ValueError naming it (D-inf), whether or not its move product is 0; NaN propagates as a missing
    cell; Δt < 0 raises (t1 is after t0); None, strings and booleans in moves / N raise. ``measure``
    is validated (``dlab.core.result.validate_measure``) and must be a pricer label: the caller
    passes its PricerSpec label through ("Q", "Q-model:merton", "Q-model-free", ...); a P label
    ("P", "P-forecast:<model>") raises, since Greek-based components are never real-world
    quantities (contract §0.4), and so does "traded", the label of observed marks, spots and cash
    (ERRATA GP-27; a callable PricerSpec may declare only a Q label; review R1-04).

Sources: Phase 3 interface contract §6, §0.4, §12.4; IMPLEMENTATION_PLAN.md §1.5, §3 card
    attribution.taylor; SPEC_GREEK_PNL_ATTRIBUTION §1.2, §3.6, §6 A4, §8 Phases 1-2, §9.3 #6;
    SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.4, §6 A5; specs/COMPONENT_CATALOG.md GP.C07, GV.C07;
    ERRATA GP-04, GP-07, GP-08, GP-09, GP-10, GP-13, GP-15, GP-16, GP-20, GP-22, GP-24, GP-25, GP-26,
    GP-27, HP-28. Tags: Levels A/B and t0/avg [M] (replication of SPEC §3.6 as corrected); B+ [X] (GV.C07
    extension, off by default; owner question §14 #3).

Limitations
    * Level B is second order once Δt > 0 (GP-16 / GP-26): it does not always beat Level A on
      realistic one-day moves, and SPEC §9.6 rows 2-3 are counterexamples. B+ is complete to second
      order in (S, σ, t) but still omits the rate / dividend cross terms (ρ- and ε-derivatives).
    * ``bsm_theta_tt`` is generalized-BSM only (the "BS policy only in P3" rule for B+). Its error
      is dominated by the O(h²) truncation term of the central difference (rounding, ~eps·|Θ|/h, is
      far smaller): relative error ≈ c·(h/τ)² with c of order 1 near the money and larger away from
      it. Measured against the exact PDE form (and 60-digit mpmath d²V/dτ²): 2.5e-8 at τ = 0.05 ATM,
      5e-8 at τ = 0.1 (put, K/S = 0.9), 1e-9 at τ = 0.25, 2e-11 at τ = 2; 4.9e-5 at τ = 0.005 (put,
      K/S = 0.9); and about 0.6% wherever h = τ/10 (τ ≤ 1e-4 years). Its effect on B+ (½Θ_tt·Δt²)
      is negligible at one-day moves. It is NaN where the stencil T − h would reach the 1e-12
      expiry threshold of ``dlab.greeks.bsm`` (T ≲ 1.1e-12) and at T = 0; T < 0 raises (dlab input
      policy; the contract's "NaN for T <= 0" is read as NaN at T = 0, invalid input below it).
    * Component arrays are fresh float64 arrays owned by the result; the mappings are read-only but
      the arrays are not write-protected.
    * The kernel cannot detect Greeks that are inconsistent with each other or with the moves (e.g.
      Greeks of a different contract): callers pass Greeks of the position the moves belong to.
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from .._util.arrays import all_scalar, as_float_array, to_output
from ..core.result import GreekVector, validate_measure
from ..greeks import bsm as _bsm
from ._schema import GREEK_EVAL, TAYLOR_LEVELS

__all__ = [
    "TAYLOR_LEVELS", "GREEK_EVAL", "TRUNCATION", "DELTA_CONVEXITY_LABEL", "LEVEL_COMPONENTS",
    "AVG_COMPONENTS", "TaylorTerms", "taylor_terms", "bsm_theta_tt",
]

#: truncation-order label per level (and "avg"), stored verbatim on every result (ERRATA GP-16)
TRUNCATION: Mapping[str, str] = MappingProxyType({
    "A": ("O(‖Δx‖²) on joint moves; O(ΔS³) for pure spot moves (Δσ=Δt=Δr=Δq=0) and under diffusive "
          "scaling Δt∝ΔS² with Δσ=Δr=Δq=0; O(Δt²) for pure time moves"),
    "B": ("O(‖(ΔS,Δσ)‖³) along (S,σ) with Δt=Δr=Δq=0; second order otherwise (omits veta·ΔσΔt, "
          "½Θ_tt·Δt², rate and dividend cross terms)"),
    "B+": "O(‖(ΔS,Δσ,Δt)‖³) with Δr=Δq=0 (complete second order in S, σ, t)",
    "avg": "trapezoid rule on ∫∇V·dx: O(‖Δx‖³) on joint moves of (S, σ, t, r, q)",
})

#: what N·½(Δ1−Δ0)·ΔS contains to second order (ERRATA GP-25; complete only with every term listed)
DELTA_CONVEXITY_LABEL = "gamma + ½vanna + ½charm + ½(∂Δ/∂r)ΔSΔr + ½(∂Δ/∂q)ΔSΔq (GP-25)"

#: components of each t0 level, in summation / reporting order
LEVEL_COMPONENTS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "A": ("delta", "gamma", "vega", "theta"),
    "B": ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm"),
    "B+": ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga", "charm", "veta",
           "theta_tt"),
})
#: components of the avg mode (first-order Greeks only)
AVG_COMPONENTS: tuple[str, ...] = ("delta", "vega", "theta", "rho", "epsilon")

# component -> (Greek source, coefficient, move factors); "theta_tt" comes from the theta_tt argument
_TERMS: dict[str, tuple[str, float, tuple[str, ...]]] = {
    "delta": ("delta", 1.0, ("dS",)),
    "gamma": ("gamma", 0.5, ("dS", "dS")),
    "vega": ("vega", 1.0, ("dsigma",)),
    "theta": ("theta", 1.0, ("dt",)),
    "rho": ("rho", 1.0, ("dr",)),
    "epsilon": ("epsilon", 1.0, ("dq",)),
    "vanna": ("vanna", 1.0, ("dS", "dsigma")),
    "volga": ("volga", 0.5, ("dsigma", "dsigma")),
    "charm": ("charm", 1.0, ("dS", "dt")),
    "veta": ("veta", 1.0, ("dsigma", "dt")),
    "theta_tt": ("theta_tt", 0.5, ("dt", "dt")),
}

_CURRENCY = "currency (N applied)"
_MOVE_UNITS = {
    "dS": "currency per unit of underlying (S1 − S0)",
    "dsigma": "decimal of the vol named by vega_kind (0.01 = 1 vol point; sticky-strike BS IV for 'sigma')",
    "dt": "calendar years (ACT/365F; t1 − t0 >= 0)",
    "dr": "decimal continuous rate (0.01 = 1%)",
    "dq": "decimal continuous dividend / borrow yield (0.01 = 1%)",
    "N": "signed units of the underlying (n·M: contracts x multiplier)",
}


# --------------------------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TaylorTerms:
    """Taylor components of one position (or book / grid of positions), in currency with N applied.

    components            ordered read-only mapping name -> value; these and only these are summed
    total                 Σ components
    info                  informational quantities, never summed (avg: "delta_convexity")
    level                 "A" | "B" | "B+" (None in avg mode)
    greek_eval            "t0" | "avg"
    truncation            the GP-16 order label of the level (TRUNCATION)
    vega_kind             what vega differentiates (g0.vega_kind)
    uses_t1_information   True in avg mode (t1 Greeks), else False
    point_in_time         not uses_t1_information (docs/conventions.md §7)
    missing               Greeks that were None and needed in at least one cell (NaN there)
    measure               the pricer's measure label (validated)
    units                 unit text of every component, total, info entry and move
    """

    components: Mapping[str, Any]
    total: Any
    info: Mapping[str, Any]
    level: str | None
    greek_eval: str
    truncation: str
    vega_kind: str
    uses_t1_information: bool
    point_in_time: bool
    missing: tuple[str, ...]
    measure: str
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        if self.greek_eval not in GREEK_EVAL:
            raise ValueError(f"greek_eval must be one of {GREEK_EVAL}, got {self.greek_eval!r}")
        if (self.level is None) != (self.greek_eval == "avg") or (
                self.level is not None and self.level not in TAYLOR_LEVELS):
            raise ValueError(f"inconsistent level {self.level!r} for greek_eval {self.greek_eval!r}")
        if bool(self.point_in_time) == bool(self.uses_t1_information):
            raise ValueError("point_in_time must equal not uses_t1_information")
        for name in ("components", "info", "units"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))
        object.__setattr__(self, "missing", tuple(self.missing))


# --------------------------------------------------------------------------------------------- #
# input handling
# --------------------------------------------------------------------------------------------- #
def _numeric(x: Any, name: str) -> np.ndarray:
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, got the boolean {x!r}")
    if isinstance(x, (list, tuple, np.ndarray)) and np.asarray(x).dtype.kind == "b":
        raise ValueError(f"{name} must hold real numbers, got a boolean array")
    a = as_float_array(x, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input; NaN marks a "
                         "missing value and propagates)")
    return a


def _greek(g: GreekVector, field: str, owner: str) -> np.ndarray | None:
    """A Greek field as a float array (None = not computed). ±inf raises naming it (D-inf); NaN
    is a missing cell and propagates."""
    v = getattr(g, field)
    if v is None:
        return None
    name = f"{owner}.{field}"
    a = as_float_array(v, name)
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid Greek; engines report "
                         "divergent or undefined Greeks as NaN, which propagates as a missing cell)")
    return a


def _pricer_measure(measure: Any, owner: str) -> str:
    """Validate the label of a Greek-based (model) quantity: the pricer's label passed through.

    ``validate_measure`` plus contract §0.4 and ERRATA GP-27: Taylor components and the gamma–theta
    kernel carry the pricer's Q label ("Q", "Q-model:<id>", "Q-model-free"; a callable PricerSpec
    declares one of these, which ``dlab.exposure.pricing`` enforces). A real-world label ("P",
    "P-forecast:<model>") raises, because P and Q are never mixed; so does "traded", which labels
    observed marks, spots and cash, never a Greek-based model quantity (review R1-04).
    """
    m = validate_measure(measure)
    if not (m == "Q" or m.startswith("Q-")):
        what = ("a real-world (P) label" if m.startswith("P") else
                "the label of observed marks, spots and cash (ERRATA GP-27)")
        raise ValueError(f"{owner}: measure {m!r} is {what}, but these are Greek-based model "
                         "quantities that carry the pricer's Q label ('Q', 'Q-model:<id>' or "
                         "'Q-model-free'); P and Q are never mixed (contract §0.4)")
    return m


def _check_combination(g0, level, greek_eval, g1, theta_tt) -> None:
    if not isinstance(g0, GreekVector):
        raise ValueError(f"g0 must be a GreekVector (raw Greeks), got {type(g0).__name__}")
    if greek_eval not in GREEK_EVAL:
        raise ValueError(f"greek_eval must be one of {GREEK_EVAL}, got {greek_eval!r}")
    if greek_eval == "avg":
        if level is not None:
            raise ValueError(
                f"greek_eval='avg' is exclusive with every Taylor level (got level={level!r}): averaged "
                "first-order Greeks already contain gamma, vanna, volga and charm, so adding Level "
                "A/B/B+ terms double counts them (ERRATA GP-04, GP-13); pass level=None")
        if g1 is None:
            raise ValueError("greek_eval='avg' needs g1 (the GreekVector at t1)")
        if not isinstance(g1, GreekVector):
            raise ValueError(f"g1 must be a GreekVector (raw Greeks at t1), got {type(g1).__name__}")
        if theta_tt is not None:
            raise ValueError("theta_tt is used only by level 'B+'; avg mode has no second-order term")
        if g1.vega_kind != g0.vega_kind:
            raise ValueError(f"avg mode needs g0 and g1 with the same vega_kind, got "
                             f"{g0.vega_kind!r} and {g1.vega_kind!r}")
        return
    if level is None:
        raise ValueError("greek_eval='t0' needs a level ('A', 'B' or 'B+'); level=None is the avg mode")
    if level not in TAYLOR_LEVELS:
        raise ValueError(f"level must be one of {TAYLOR_LEVELS} (or None with greek_eval='avg'), "
                         f"got {level!r}")
    if g1 is not None:
        raise ValueError("g1 (t1 Greeks) is used only by greek_eval='avg'; a t0 level must not see t1 "
                         "information")
    if level == "B+" and theta_tt is None:
        raise ValueError("level 'B+' requires theta_tt (d²V/dt² per calendar year², e.g. "
                         "bsm_theta_tt(S, K, T, r, sigma, q, right))")
    if level != "B+" and theta_tt is not None:
        raise ValueError(f"theta_tt is used only by level 'B+', got level={level!r}")


# --------------------------------------------------------------------------------------------- #
# the kernel
# --------------------------------------------------------------------------------------------- #
def taylor_terms(g0: GreekVector, *, dS: Any, dsigma: Any, dt: Any, dr: Any = 0.0, dq: Any = 0.0,
                 N: Any = 1.0, level: str | None = "B", greek_eval: str = "t0",
                 g1: GreekVector | None = None, theta_tt: Any = None, measure: str = "Q") -> TaylorTerms:
    """Taylor components of the P&L for moves (dS, dsigma, dt, dr, dq) on N units (see module docstring).

    ``g0`` holds raw Greeks at t0 (per unit of underlying); ``g1`` the raw Greeks at t1 (avg mode
    only). ``theta_tt`` is d²V/dt² (level "B+" only; ``bsm_theta_tt`` for Black-Scholes). Returns a
    ``TaylorTerms`` with the components of the level (or of the avg mode), their total, the avg-mode
    ``info["delta_convexity"]``, labels and units. R1 shapes; raises ValueError on invalid input.
    """
    measure = _pricer_measure(measure, "taylor_terms")
    _check_combination(g0, level, greek_eval, g1, theta_tt)
    raw_moves = {"dS": dS, "dsigma": dsigma, "dt": dt, "dr": dr, "dq": dq, "N": N}
    mv = {name: _numeric(x, name) for name, x in raw_moves.items()}
    if np.any(mv["dt"] < 0):
        raise ValueError("dt must be >= 0 (calendar years from t0 to t1; t1 is after t0)")
    vega_kind = g0.vega_kind
    if vega_kind != "sigma" and np.any(mv["dsigma"] != 0):
        raise ValueError(
            f"a Δσ move needs vega_kind 'sigma' (Black-Scholes implied vol); these Greeks have "
            f"vega_kind {vega_kind!r}: a sticky-strike implied-vol move has no meaning for that "
            "sensitivity (ERRATA HP-28). Pass dsigma = 0 for model-parameter vols.")

    avg = greek_eval == "avg"
    names = AVG_COMPONENTS if avg else LEVEL_COMPONENTS[level]
    # gather the Greek arrays each component uses (None = not computed by the engine)
    sources: dict[str, list[np.ndarray | None]] = {}
    tt_arr = None if theta_tt is None else _numeric(theta_tt, "theta_tt")
    for c in names:
        field = _TERMS[c][0]
        if c == "theta_tt":
            sources[c] = [tt_arr]
        elif avg:
            sources[c] = [_greek(g0, field, "g0"), _greek(g1, field, "g1")]
        else:
            sources[c] = [_greek(g0, field, "g0")]
    used = [raw_moves[k] for k in raw_moves] + [theta_tt]
    used += [getattr(g0, _TERMS[c][0]) for c in names if c != "theta_tt"]
    if avg:
        used += [getattr(g1, _TERMS[c][0]) for c in names]
    scalar = all_scalar(*used)
    arrays = list(mv.values()) + [a for lst in sources.values() for a in lst if a is not None]
    try:
        shape = np.broadcast_shapes(*(a.shape for a in arrays))
    except ValueError:
        raise ValueError("taylor_terms inputs do not broadcast to a common shape: "
                         f"{[a.shape for a in arrays]}") from None

    Nv = mv["N"]
    n_nan = np.isnan(Nv)
    components: dict[str, Any] = {}
    missing: list[str] = []
    with np.errstate(invalid="ignore", over="ignore"):
        for c in names:
            _, coef, factors = _TERMS[c]
            prod = mv[factors[0]] if len(factors) == 1 else mv[factors[0]] * mv[factors[1]]
            arrs = sources[c]
            if any(a is None for a in arrs):
                not_needed = prod == 0
                if not np.all(not_needed):
                    missing.append(c)
                val = np.where(not_needed, np.where(n_nan, np.nan, 0.0), np.nan)
            else:
                greek = arrs[0] if len(arrs) == 1 else 0.5 * (arrs[0] + arrs[1])
                term = greek * prod if coef == 1.0 else coef * greek * prod
                val = Nv * term
            components[c] = val
        total = None
        for c in names:
            total = components[c] if total is None else total + components[c]
        info: dict[str, Any] = {}
        if avg:
            d0, d1 = sources["delta"]
            if d0 is None or d1 is None:
                not_needed = mv["dS"] == 0
                conv = np.where(not_needed, np.where(n_nan, np.nan, 0.0), np.nan)
            else:
                conv = Nv * (0.5 * (d1 - d0) * mv["dS"])
            info["delta_convexity"] = conv

    out_components = {c: to_output(v, scalar, shape=shape) for c, v in components.items()}
    out_info = {k: to_output(v, scalar, shape=shape) for k, v in info.items()}
    units = {c: _CURRENCY for c in names}
    units["total"] = _CURRENCY
    if avg:
        units["delta_convexity"] = (f"{_CURRENCY}; informational, never summed: N·½(Δ1−Δ0)·ΔS = "
                                    f"{DELTA_CONVEXITY_LABEL}")
    units.update(_MOVE_UNITS)
    return TaylorTerms(
        components=out_components,
        total=to_output(total, scalar, shape=shape),
        info=out_info,
        level=None if avg else level,
        greek_eval=greek_eval,
        truncation=TRUNCATION["avg" if avg else level],
        vega_kind=vega_kind,
        uses_t1_information=avg,
        point_in_time=not avg,
        missing=tuple(missing),
        measure=measure,
        units=units,
    )


# --------------------------------------------------------------------------------------------- #
# Θ_tt for Level B+ (Black-Scholes policy)
# --------------------------------------------------------------------------------------------- #
_EXPIRY_TINY = 1e-12     # dlab.greeks.bsm treats T <= 1e-12 as expired


def bsm_theta_tt(S: Any, K: Any, T: Any, r: Any, sigma: Any, q: Any = 0.0, right: Any = "call") -> Any:
    """d²V/dt² = −dΘ/dT of the generalized-BSM value, per calendar year².

    Central difference of ``dlab.greeks.bsm`` theta in T with h = min(1e-5, T/10) years (ERRATA
    GP-10, GP-15). NaN at T = 0 and where T − h would reach the expiry threshold (T ≲ 1.1e-12); NaN
    inputs propagate. T < 0, ±inf and the other ``dlab.greeks.bsm`` input violations raise
    ValueError. R1 shapes; ``right`` may be an array.
    """
    Ta = _numeric(T, "T")
    if np.any(Ta < 0):
        raise ValueError("time to expiry T must be >= 0 (T = 0 gives NaN)")
    scalar = all_scalar(S, K, T, r, sigma, q, right)
    with np.errstate(invalid="ignore"):
        h = np.minimum(1e-5, Ta / 10.0)
        live = (Ta - h) > _EXPIRY_TINY
    hs = np.where(live, h, 1.0)
    Tp = np.where(live, Ta + hs, 1.0)
    Tm = np.where(live, Ta - hs, 1.0)
    up = _bsm.greeks(S, K, Tp, r, sigma, q, right).theta
    dn = _bsm.greeks(S, K, Tm, r, sigma, q, right).theta
    with np.errstate(invalid="ignore"):
        x = -(np.asarray(up, dtype=float) - np.asarray(dn, dtype=float)) / (2.0 * hs)
    out = np.where(live, x, np.nan)
    if scalar:
        return to_output(out, True)
    return to_output(out, False, shape=out.shape)
