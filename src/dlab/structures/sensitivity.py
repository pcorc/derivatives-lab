"""Cap sensitivities of a buffer / cap roll: cap curves, the leg-bump Jacobian, engine comparison.

Purpose [X]
    Every cap sensitivity here is a FULL re-solve of the plug equation under perturbed inputs
    (SPEC §3.9, §6.4: computed by re-solving, never by differentiating), through
    ``structures.roll.solve_plug``, so each point carries the solve's own guards: the S3 clock
    check, the S5 deep-leg check, the S6 marks pre-check, the existence diagnoses (ERRATA DO-06)
    and the budget post-checks.

    cap_curve(terms, marks, *, over, grid, spot, r, q, T, reanchor_forward=None, bracket, xtol)
        cap(x) for x on a grid of one input, BS marks only (contract §15 #19):
          over="atm"         LogMoneynessSkew.with_params(atm=x), or FlatVol(x) for flat marks
          over="slope"       LogMoneynessSkew.with_params(slope=x) (FlatVol raises)
          over="rate"        pricing rate r = x; ``reanchor_forward`` REQUIRED (bool, no default;
                             S9, ERRATA DO-17): True re-anchors the skew forward
                             F = spot e^{(x - q) T} at each rate, False keeps F frozen. For flat
                             marks it has no effect and is recorded "n/a (flat)".
          over="multiplier"  terms with multiplier m = x (budget m ref)
        Per-point typed failures (PlugExistenceError, MarksArbitrageError) give NaN plus
        diagnostics["failures"] = ((x, type name, case or at_K, message), ...). Everything else
        propagates: invalid input (ValueError, raised before any solve), ClockError and
        DeepLegError (impossible for BS marks, whose S5 reference is exact; if it happens it is
        a bug and must surface).
    leg_bump_jacobian(terms, marks, *, spot, r, q, T, bump=0.01, bracket, xtol)
        T2 (ERRATA DO-03 semantics): role rho bumped -> BSMarksPricer(..., marks,
        leg_marks={rho: marks.shifted(bump)}): a fixed leg (deep, buffer_start, buffer_end) sees
        sigma(K_i) + bump at its own strike only; role "cap" sees sigma(K) + bump at every trial
        strike of the short call; the deep call is never touched by the cap bump (keyed by role,
        not by right). Also the parallel all-leg shift (marks.shifted(bump) for every role) for
        contrast. dcap_i = cap_i - cap_base (decimal cap per +bump absolute vol). Explicit spot,
        r, q, T (the SPEC signature lacked them; ERRATA reader flag).
    compare_engines(terms, pricers, *, baseline=None, smile_strikes=None, bracket, xtol,
                    on_deep_leg="raise")
        Algorithm C (SPEC §6.3). ``pricers`` is a mapping key -> PackagePricer; the key is the
        row identity (EngineRow.name), the pricer's own name is kept as ``pricer_name`` (default
        names repeat). All pricers must share spot, r, q, T (and match the terms' clock). The S5
        deep-leg check runs FIRST for every pricer, before any solve. Then each row is solved;
        a method-check row is compared with a BS-flat solve at the row's own sigma (built
        internally, cached per sigma): dcap_bp_vs_bs_flat = (cap - cap_BSflat(sigma)) / BP.
        Model rows are reported, never asserted (their differences are findings). Each row
        carries implied_smile(pricer, smile_strikes or SMILE_RATIOS x ref) and the blotter IVs at
        K_a, K_b (the puts) and K_plug (the call) (F6). No Greeks are computed: Greeks are never
        summed across rows (S8).
    method_check(table, *, tol_bp=METHOD_CHECK_BP)
        The single criterion |dcap| < tol_bp on every method-check row (ERRATA DO-21: the SPEC's
        alternative "|dK| < 0.5" is 6.7 bp of cap at S0 745.38 and loosens the test; it is not
        offered). NaN fails.

Equations
    Cap differences use the primary basis cap_vs_level = K_plug / L - 1 (owner decision D6);
    both bases are reported. dcap_bp = dcap / BP, BP = 1e-4.
    Direction of the atm response (ERRATA DO-13, DO-16, DO-27): empirical, not a theorem. With
    g(K, atm) = fixed(atm) - C(K, atm) - m ref and dg/dK = -dC/dK > 0 (implicit function
    theorem),
        sign(dK_plug/dsigma_ATM) = sign(vega_C(K_c) ds_c - vega_P(K_a) ds_a + vega_P(K_b) ds_b),
        ds_i = dsigma(K_i)/dsigma_ATM = sigma(K_i)/sigma_ATM above the skew floor, 0 on it
    (the deep leg's vega, about 1e-13, is omitted). The DO-16 text writes
    sign(vega_C(K_plug) - [vega_P(K_a) sigma_a - vega_P(K_b) sigma_b]/sigma_ATM), which counts
    the call's vega in full: it differs in magnitude everywhere and has the WRONG sign where the
    floor binds at the cap strike (mock, atm 0.09: +35.51 vs the exact -168.03; the re-solve
    falls from 11.7830% to 11.3064% between atm 0.09 and 0.095); ERRATA DO-27 records the
    correction (it refines DO-16). Pinned values: the DO-13 grids
    (atm 0.12 / 0.16 / 0.20 -> 12.5529 / 15.6756 / 19.5877%; rate 0.02 / 0.042 / 0.06 ->
    11.0913 / 15.6756 / 19.6396% re-anchored, 11.2732 / 15.6756 / 19.4974% frozen; m 0.98 /
    0.9889 / 0.995 -> 12.0818 / 15.6756 / 18.9356%), the floor counter-example atm 0.085 / 0.09
    / 0.095 / 0.10 -> 11.6923 / 11.7830 / 11.3064 / 11.4898% (non-monotone), slope 0 / 0.25 /
    0.55 / 1 -> 16.2182 / 15.9449 / 15.6756 / 15.3695%, and T2 (base 15.6756%; +1 vol point:
    deep +0.0000, buffer_start 14.0154, buffer_end 17.0251, cap 17.1439, parallel 16.6261%).

Units
    Strikes and plugs: currency per share. Caps: decimal (0.157 = 15.7%); dcap decimal; dcap_bp
    basis points of cap. Vols, atm, bumps: absolute annualized decimals (0.01 = 1 vol point).
    slope: dimensionless. Rates: continuous annual decimals. T: ACT/365F years. m: fraction.
Measures (contract §0.5)
    CapCurve, LegJacobian and MethodCheck: "Q" (BS marks / BS-flat comparisons). EngineRow: the
    row's pricer label ("Q", "Q-model:merton", "Q-model:heston"); its deep_leg, smile and roll
    keep their own labels. EngineTable mixes labels: ``measures`` maps each row name to
    (row.measure,) and "bs_flat_caps" to ("Q",). Nothing here is P.

Sources: SPEC_DEFINED_OUTCOME_STRUCTURES §3.9, §4 F6/F7/T1/T2, §5.2 sensitivity.py, §6.3, §6.4,
    §9 items 3, 4, 8, 11; specs/COMPONENT_CATALOG.md DO.C11; IMPLEMENTATION_PLAN §3 card
    ``structures.sensitivity / scenarios`` (explicit S, r, q, T); owner decision D6; Phase 4
    interface contract §8, §0.3 S5, S8, S9, S15, §0.5; ERRATA DO-01, DO-02, DO-03, DO-06, DO-13,
    DO-15, DO-16, DO-27 (sign formula corrected), DO-17, DO-21,
    DO-26, and the DO reader flag (Jacobian lacks S, r, q, T).

Limitations
    * cap_curve and leg_bump_jacobian are BS-marks only (marks plus explicit spot, r, q, T; no
      SPEC ``pricer_factory`` for model-engine sweeps; contract §15 #19).
    * Each point is a full ``solve_plug`` (fixed legs re-priced conservatively, SPEC §6.4): about
      11-17 ms per BS-marks point (the S6 400-point grid and the Book path included; the F7
      panels, 61 + 41 points, about 1.7 s), the T2 Jacobian (6 solves) about 0.07 s,
      compare_engines on the seven mock pricers about 0.9 s (the FDM solve and its 61-strike
      smile dominate). Measured on numpy 2.x.
    * leg_bump_jacobian propagates a failure of the BASE solve; a bumped or parallel solve that
      fails with PlugExistenceError / MarksArbitrageError gives NaN plus a failures entry.
    * compare_engines propagates any solve failure (an engine table has no NaN rows); with
      on_deep_leg="flag" a failed deep-leg check is recorded and the row is reported, never an
      anchor. A method-check row must price at one flat sigma (checked at K_d, K_a, K_b, K_lo,
      K_hi; else ValueError).
    * Row keys may not be EngineTable field names ("rows", "bs_flat_caps", "measures", "units",
      "diagnostics"), because ``measures`` also names the "bs_flat_caps" field.
    * The atm direction rule above is a local statement at the solved plug; regime changes
      (floor binding at a strike) make the curve kinked and non-monotone.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import VEGA_KINDS
from ._schema import (
    BP,
    CLOCK_ATOL,
    DEFAULT_BRACKET,
    DEFAULT_XTOL,
    EMPTY,
    LEG_ROLES,
    METHOD_CHECK_BP,
    ON_DEEP_LEG,
    PRICER_KINDS,
    SMILE_RATIOS,
    UNITS,
    ClockError,
    DeepLegError,
    MarksArbitrageError,
    PlugExistenceError,
)
from .definitions import BufferCapTerms, RollResult, _measure, _real
from .marks import FlatVol, LogMoneynessSkew, ShiftedMarks, VolMarks
from .pricing import (
    BSMarksPricer,
    DeepLegCheck,
    PackagePricer,
    SmileResult,
    deep_leg_check,
    implied_smile,
)
from .roll import solve_plug

__all__ = ["cap_curve", "leg_bump_jacobian", "compare_engines", "method_check", "CapCurve",
           "LegJacobian", "EngineRow", "EngineTable", "MethodCheck"]

#: the inputs cap_curve can sweep
CAP_CURVE_OVERS: tuple[str, ...] = ("atm", "slope", "rate", "multiplier")
#: the cap basis of every cap difference here (owner decision D6: the strike level is primary)
CAP_BASIS = "cap_vs_level"
#: diagnostics["reanchor_forward"] of a rate sweep on flat marks (no forward to re-anchor)
REANCHOR_FLAT = "n/a (flat)"
#: EngineRow.structure_iv keys: blotter IVs of the put at K_a, the put at K_b, the call at K_plug
STRUCTURE_IV_KEYS: tuple[str, ...] = ("K_a", "K_b", "K_plug")
#: pricer keys refused by compare_engines (EngineTable field names; ``measures`` names a field)
RESERVED_ROW_NAMES: tuple[str, ...] = ("rows", "bs_flat_caps", "measures", "units",
                                       "diagnostics")
_BS_MEASURE = "Q"
_MARKET_FIELDS = ("spot", "r", "q", "T")
#: pricers share a market when |x_i - x_0| <= _MARKET_RTOL max(1, |x_0|)
_MARKET_RTOL = 1e-12
#: a method-check row is flat when leg_sigma agrees to this absolute tolerance at every strike
_FLAT_SIGMA_ATOL = 1e-14
_IV_ROLES = MappingProxyType({"K_a": "buffer_start", "K_b": "buffer_end", "K_plug": "cap"})
_DIRECTION = ("sign(dK/dsigma_ATM) = sign(vega_C(K_c) ds_c - vega_P(K_a) ds_a + vega_P(K_b) ds_b),"
              " ds_i = sigma(K_i)/sigma_ATM above the floor, 0 on it (empirical; DO-13, DO-16,"
              " DO-27)")


# --------------------------------------------------------------------------------------------- #
# validation helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _check_terms(terms: Any) -> BufferCapTerms:
    if not isinstance(terms, BufferCapTerms):
        raise ValueError(f"terms must be a dlab.structures BufferCapTerms (ratio terms whose cap "
                         f"strike is solved; a SetStructure is already solved), got "
                         f"{type(terms).__name__}")
    return terms


def _check_marks(marks: Any) -> VolMarks:
    if not isinstance(marks, VolMarks):
        raise ValueError(f"marks must be VolMarks (name, __call__(K), shifted(dv)), got "
                         f"{_short(marks)}")
    return marks


def _market(spot: Any, r: Any, q: Any, T: Any) -> tuple[float, float, float, float]:
    S = _real(spot, "spot (pricing spot, currency per share)", lo=0.0, lo_open=True)
    rr = _real(r, "r (pricing rate, continuous annual decimal)")
    qq = _real(q, "q (dividend yield, continuous annual decimal)")
    TT = _real(T, "T (years to expiry, ACT/365F)", lo=0.0)
    return float(S), float(rr), float(qq), float(TT)                  # type: ignore[arg-type]


def _xtol(xtol: Any) -> float:
    return float(_real(xtol, "xtol (brentq tolerance, strike units)", lo=0.0,  # type: ignore
                       lo_open=True))


def _bracket(terms: BufferCapTerms, bracket: Any) -> tuple[float, float]:
    """The bracket ratios as floats; ``terms.bracket_strikes`` validates the chain
    buffer_start < b0 < b1 <= BRACKET_EXPANSION_CAP (contract §6 step 1)."""
    if isinstance(bracket, np.ndarray):
        bracket = tuple(bracket.tolist())
    terms.bracket_strikes(bracket)
    return float(bracket[0]), float(bracket[1])


def _check_clock(terms: BufferCapTerms, T: float) -> tuple[float, str]:
    """S3: the pricing T must equal the terms' T_term (checked before any solve)."""
    T_term, clock = terms.term()
    if not abs(T - T_term) <= CLOCK_ATOL:
        raise ClockError(kind="mismatch", clock=clock,
                         values={"pricer_T": T, "T_term": T_term,
                                 "trade_instant": terms.trade_instant,
                                 "expiry_instant": terms.expiry_instant})
    return T_term, clock


def _grid(grid: Any, name: str = "grid") -> np.ndarray:
    """A sweep grid: real numbers, one-dimensional (a scalar is one point), non-empty, finite
    (grid values are inputs, so NaN raises); returned as a read-only float64 copy."""
    if grid is None or isinstance(grid, (str, bytes, Mapping)):
        raise ValueError(f"{name} must be a one-dimensional sequence of real numbers, got "
                         f"{_short(grid)}")
    try:
        a = np.asarray(grid)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must hold real numbers, got {_short(grid)}") from None
    if a.dtype == np.bool_ or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers (bools and objects are refused), got "
                         f"{_short(grid)}")
    a = np.array(a, dtype=np.float64)
    if a.ndim == 0:
        a = a.reshape(1)
    if a.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must hold at least one value")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} values must be finite (NaN and +/-inf are not valid sweep "
                         f"inputs), got {_short(a.tolist())}")
    a.setflags(write=False)
    return a


def _ro_vector(x: Any, name: str, n: int | None = None, *, finite: bool = False) -> np.ndarray:
    try:
        a = np.array(x, dtype=np.float64)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a numeric array, got {_short(x)}") from None
    if a.ndim != 1 or (n is not None and a.size != n):
        want = f"({n},)" if n is not None else "one-dimensional"
        raise ValueError(f"{name} must have shape {want}, got {a.shape}")
    if finite and not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite, got {_short(a.tolist())}")
    a.setflags(write=False)
    return a


def _value(x: Any, name: str) -> float:
    """A result number as a Python float; NaN marks a missing value (a failed solve)."""
    if isinstance(x, np.ndarray) and x.ndim == 0:
        x = x[()]
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer,
                                                             np.floating)):
        raise ValueError(f"{name} must be a number (NaN marks a missing value), got {_short(x)}")
    return float(x)


def _label(x: Any, name: str) -> str:
    if not (isinstance(x, str) and x.strip()):
        raise ValueError(f"{name} must be a non-empty string, got {_short(x)}")
    return x


def _ro_map(x: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(x, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(x).__name__}")
    return MappingProxyType(dict(x))


def _units(defaults: Mapping[str, str], given: Any, name: str) -> Mapping[str, str]:
    out = dict(defaults)
    out.update(_ro_map(given, name))
    return MappingProxyType(out)


# --------------------------------------------------------------------------------------------- #
# marks helpers
# --------------------------------------------------------------------------------------------- #
def _is_flat(m: Any) -> bool:
    """True for strike-independent marks: a FlatVol, or a ShiftedMarks of flat marks."""
    if isinstance(m, FlatVol):
        return True
    return isinstance(m, ShiftedMarks) and _is_flat(m.base)


def _forward_of(m: Any) -> float:
    """The marks' frozen forward (LogMoneynessSkew, also under a shift); NaN otherwise."""
    if isinstance(m, LogMoneynessSkew):
        return float(m.forward)
    if isinstance(m, ShiftedMarks):
        return _forward_of(m.base)
    return math.nan


def _reanchor(m: Any, forward: float) -> Any:
    """The marks with the skew forward re-anchored at ``forward`` (S9; ERRATA DO-17)."""
    if isinstance(m, LogMoneynessSkew):
        return m.with_forward(forward)
    if isinstance(m, ShiftedMarks):
        return ShiftedMarks(base=_reanchor(m.base, forward), dv=m.dv)
    raise ValueError(f"cannot re-anchor the forward of {type(m).__name__} marks: only a "
                     "LogMoneynessSkew carries a forward (pass reanchor_forward=False to keep "
                     "these strike-only marks unchanged across rates)")


def _curve_points(terms: BufferCapTerms, marks: Any, over: str, xs: np.ndarray, S: float,
                  r: float, q: float, T: float, reanchor: bool | None
                  ) -> list[tuple[BufferCapTerms, Any, float]]:
    """(terms_i, marks_i, r_i) per grid point; every input error raises here, before any solve."""
    pts = xs.tolist()
    if over == "atm":
        if isinstance(marks, LogMoneynessSkew):
            return [(terms, marks.with_params(atm=x), r) for x in pts]
        if isinstance(marks, FlatVol):
            return [(terms, FlatVol(x, name=marks.name), r) for x in pts]
        raise ValueError(f"over='atm' needs LogMoneynessSkew (sweeps atm) or FlatVol (sweeps the "
                         f"flat sigma) marks, got {type(marks).__name__}")
    if over == "slope":
        if not isinstance(marks, LogMoneynessSkew):
            raise ValueError(f"over='slope' needs LogMoneynessSkew marks (a {type(marks).__name__}"
                             " has no skew slope)")
        return [(terms, marks.with_params(slope=x), r) for x in pts]
    if over == "rate":
        if reanchor and not _is_flat(marks):
            return [(terms, _reanchor(marks, S * math.exp((x - q) * T)), x) for x in pts]
        return [(terms, marks, x) for x in pts]
    return [(dataclasses.replace(terms, multiplier=x), marks, r) for x in pts]


def _failure(x: Any, exc: PlugExistenceError | MarksArbitrageError) -> tuple[Any, str, Any, str]:
    """(x, type name, case or at_K, message): the per-point failure record of a sweep."""
    what = exc.case if isinstance(exc, PlugExistenceError) else exc.at_K
    return (x, type(exc).__name__, what, str(exc))


# --------------------------------------------------------------------------------------------- #
# CapCurve
# --------------------------------------------------------------------------------------------- #
_GRID_UNITS = MappingProxyType({
    "atm": ("atm = sigma_ATM of the LogMoneynessSkew marks, or the flat sigma of FlatVol marks "
            "(absolute annualized decimal)"),
    "slope": ("skew slope s of the LogMoneynessSkew marks (dimensionless: vol change per unit of "
              "log-moneyness, in units of atm)"),
    "rate": f"{UNITS['rate']}: the pricing rate r of each re-solve",
    "multiplier": "budget fraction m (dimensionless; budget = m x ref per share)",
})
_CURVE_UNITS = MappingProxyType({
    "plug": f"{UNITS['strike']}: the solved cap strike K_plug (NaN where the solve failed)",
    "cap_vs_level": f"{UNITS['cap']}: K_plug / L - 1 (primary basis, D6; NaN where failed)",
    "cap_vs_reference": f"{UNITS['cap']}: K_plug / ref - 1 (D6; NaN where failed)",
    "reanchor_forward": ("bool for over='rate' (True: skew forward re-anchored at each rate; "
                         "False: frozen); None for the other sweeps"),
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CapCurve:
    """Caps of full BS-marks re-solves over one input (``cap_curve``; module docstring).

    over (CAP_CURVE_OVERS), grid (n,), plug (n,), cap_vs_level (n,), cap_vs_reference (n,)
    (NaN where a point failed with PlugExistenceError / MarksArbitrageError; see
    diagnostics["failures"]), reanchor_forward (bool for "rate", else None), measure "Q",
    units, diagnostics. Arrays are read-only float64 copies.
    """

    over: str
    grid: np.ndarray
    plug: np.ndarray
    cap_vs_level: np.ndarray
    cap_vs_reference: np.ndarray
    reanchor_forward: bool | None
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if not (isinstance(self.over, str) and self.over in CAP_CURVE_OVERS):
            raise ValueError(f"CapCurve.over must be one of {CAP_CURVE_OVERS}, got "
                             f"{_short(self.over)}")
        grid = _ro_vector(self.grid, "CapCurve.grid", finite=True)
        put(self, "grid", grid)
        for f in ("plug", "cap_vs_level", "cap_vs_reference"):
            put(self, f, _ro_vector(getattr(self, f), f"CapCurve.{f}", grid.size))
        rf = self.reanchor_forward
        if self.over == "rate":
            if not isinstance(rf, (bool, np.bool_)):
                raise ValueError("CapCurve.reanchor_forward must be a bool for over='rate', got "
                                 f"{_short(rf)}")
            put(self, "reanchor_forward", bool(rf))
        elif rf is not None:
            raise ValueError(f"CapCurve.reanchor_forward must be None for over={self.over!r}, "
                             f"got {_short(rf)}")
        put(self, "measure", _measure(self.measure, "CapCurve.measure"))
        defaults = {"grid": _GRID_UNITS[self.over], **_CURVE_UNITS}
        put(self, "units", _units(defaults, self.units, "CapCurve.units"))
        put(self, "diagnostics", _ro_map(self.diagnostics, "CapCurve.diagnostics"))


def cap_curve(terms: BufferCapTerms, marks: VolMarks, *, over: str, grid: Any, spot: float,
              r: float, q: float, T: float, reanchor_forward: bool | None = None,
              bracket: tuple[float, float] = DEFAULT_BRACKET,
              xtol: float = DEFAULT_XTOL) -> CapCurve:
    """Caps of full BS-marks re-solves of ``terms`` over ``grid`` values of ``over`` (module
    docstring). spot, r, q, T: the pricing market (T must equal the terms' T_term, S3);
    reanchor_forward: required bool for over="rate", None otherwise; bracket, xtol: as
    ``solve_plug``. Per-point PlugExistenceError / MarksArbitrageError give NaN plus
    diagnostics["failures"]; every other error propagates."""
    _check_terms(terms)
    _check_marks(marks)
    if not (isinstance(over, str) and over in CAP_CURVE_OVERS):
        raise ValueError(f"over must be one of {CAP_CURVE_OVERS}, got {_short(over)}")
    if over == "rate":
        if not isinstance(reanchor_forward, (bool, np.bool_)):
            raise ValueError("reanchor_forward is required for over='rate' (True: re-anchor the "
                             "skew forward F = spot e^{(r - q) T} at each rate; False: keep F "
                             f"frozen); there is no default (S9, ERRATA DO-17), got "
                             f"{_short(reanchor_forward)}")
        reanchor_forward = bool(reanchor_forward)
    elif reanchor_forward is not None:
        raise ValueError(f"reanchor_forward applies only to over='rate', got "
                         f"{_short(reanchor_forward)} with over={over!r}")
    xs = _grid(grid)
    S, r_, q_, T_ = _market(spot, r, q, T)
    xt = _xtol(xtol)
    bk = _bracket(terms, bracket)
    T_term, clock = _check_clock(terms, T_)
    points = _curve_points(terms, marks, over, xs, S, r_, q_, T_, reanchor_forward)
    n = xs.size
    plug, cap_l, cap_r = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    rec: dict[str, list[Any]] = {k: [] for k in (
        "required_credit", "fixed_cost", "budget", "iterations", "function_calls", "expanded",
        "deep_leg_ok", "deep_put_value", "deep_leg_residual")}
    failures: list[tuple[Any, str, Any, str]] = []
    failed: list[bool] = []
    for i, (x, (t_i, m_i, r_i)) in enumerate(zip(xs.tolist(), points)):
        pricer = BSMarksPricer(spot=S, r=r_i, q=q_, T=T_, marks=m_i,
                               name=f"cap_curve[{over}={x!r}]")
        try:
            res = solve_plug(t_i, pricer, bracket=bk, xtol=xt)
        except (PlugExistenceError, MarksArbitrageError) as exc:
            failures.append(_failure(x, exc))
            failed.append(True)
            for k in rec:
                rec[k].append(None if k in ("iterations", "function_calls", "expanded",
                                            "deep_leg_ok") else math.nan)
            continue
        failed.append(False)
        plug[i], cap_l[i], cap_r[i] = res.plug_strike, res.cap_vs_level, res.cap_vs_reference
        dg, dl = res.diagnostics, res.diagnostics["deep_leg"]
        rec["required_credit"].append(res.required_credit)
        rec["fixed_cost"].append(res.fixed_cost)
        rec["budget"].append(res.budget)
        rec["iterations"].append(int(dg["iterations"]))
        rec["function_calls"].append(int(dg["function_calls"]))
        rec["expanded"].append(bool(dg["expanded"]))
        rec["deep_leg_ok"].append(bool(res.deep_leg_ok))
        rec["deep_put_value"].append(float(dl["deep_put_value"]))
        rec["deep_leg_residual"].append(float(dl["residual"]))
    flat = _is_flat(marks)
    diagnostics: dict[str, Any] = {
        "failures": tuple(failures), "n_failures": len(failures), "failed": tuple(failed),
        "reanchor_forward": (None if over != "rate" else
                             REANCHOR_FLAT if flat else reanchor_forward),
        **{k: tuple(v) for k, v in rec.items()},
        "forwards": tuple(_forward_of(m) for _, m, _ in points),
        "rates": tuple(float(r_i) for _, _, r_i in points),
        "multipliers": tuple(float(t.multiplier) for t, _, _ in points),
        "marks_names": tuple(str(m.name) for _, m, _ in points),
        "marks_name": str(marks.name), "marks_type": type(marks).__name__,
        "spot": S, "r": r_, "q": q_, "T": T_, "T_term": T_term, "clock": clock,
        "reference": float(terms.reference), "strike_setting_level": float(terms.level),
        "bracket_ratios": bk, "xtol": xt, "basis": CAP_BASIS,
        "measure": BSMarksPricer.measure, "model_id": BSMarksPricer.model_id,
        "vega_kind": BSMarksPricer.vega_kind, "vol_basis": BSMarksPricer.vol_basis,
        "method": "full re-solve per point (structures.roll.solve_plug); no derivatives",
        "direction_rule": _DIRECTION,
    }
    return CapCurve(over=over, grid=xs, plug=plug, cap_vs_level=cap_l, cap_vs_reference=cap_r,
                    reanchor_forward=reanchor_forward if over == "rate" else None,
                    measure=BSMarksPricer.measure, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# LegJacobian
# --------------------------------------------------------------------------------------------- #
_JACOBIAN_UNITS = MappingProxyType({
    "roles": f"leg roles {LEG_ROLES} (role order)",
    "cap_base": f"{UNITS['cap']}: base cap, K_plug / L - 1",
    "cap_bumped": f"{UNITS['cap']}: cap after +bump on one role (DO-03 semantics), per role",
    "dcap": (f"{UNITS['dcap']} (cap_vs_level) per +bump absolute vol on one role: "
             "cap_bumped - cap_base; NaN where the bumped solve failed"),
    "parallel_cap": f"{UNITS['cap']}: cap after +bump on every role (parallel shift, contrast)",
    "parallel_dcap": f"{UNITS['dcap']}: parallel_cap - cap_base",
    "bump": f"{UNITS['vol']}: the absolute vol bump",
    "basis": "the cap basis of every cap and difference (D6: cap_vs_level, the strike level)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class LegJacobian:
    """The per-leg mark-bump Jacobian (``leg_bump_jacobian``; SPEC §4 T2, ERRATA DO-03).

    roles (4,) in LEG_ROLES order, cap_base, cap_bumped (4,), dcap (4,) (decimal cap per +bump
    absolute vol), parallel_cap, parallel_dcap, bump, basis "cap_vs_level", measure "Q",
    units, diagnostics. Arrays are read-only.
    """

    roles: np.ndarray
    cap_base: float
    cap_bumped: np.ndarray
    dcap: np.ndarray
    parallel_cap: float
    parallel_dcap: float
    bump: float
    basis: str
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        roles = np.array(self.roles, dtype=str)
        if roles.shape != (len(LEG_ROLES),) or tuple(roles.tolist()) != LEG_ROLES:
            raise ValueError(f"LegJacobian.roles must be {LEG_ROLES}, got {_short(self.roles)}")
        roles.setflags(write=False)
        put(self, "roles", roles)
        put(self, "cap_base", _real(self.cap_base, "LegJacobian.cap_base"))
        for f in ("cap_bumped", "dcap"):
            put(self, f, _ro_vector(getattr(self, f), f"LegJacobian.{f}", len(LEG_ROLES)))
        for f in ("parallel_cap", "parallel_dcap"):
            put(self, f, _value(getattr(self, f), f"LegJacobian.{f}"))
        bump = _real(self.bump, "LegJacobian.bump")
        if bump == 0.0:
            raise ValueError("LegJacobian.bump must be non-zero")
        put(self, "bump", bump)
        if self.basis != CAP_BASIS:
            raise ValueError(f"LegJacobian.basis must be {CAP_BASIS!r}, got {_short(self.basis)}")
        put(self, "measure", _measure(self.measure, "LegJacobian.measure"))
        put(self, "units", _units(_JACOBIAN_UNITS, self.units, "LegJacobian.units"))
        put(self, "diagnostics", _ro_map(self.diagnostics, "LegJacobian.diagnostics"))


def leg_bump_jacobian(terms: BufferCapTerms, marks: VolMarks, *, spot: float, r: float, q: float,
                      T: float, bump: float = 0.01, bracket: tuple[float, float] = DEFAULT_BRACKET,
                      xtol: float = DEFAULT_XTOL) -> LegJacobian:
    """T2: re-solve with +``bump`` (absolute vol) on one role at a time (ERRATA DO-03: a fixed
    leg at its own strike only; the cap role at every trial strike; the deep call never sees the
    cap bump), plus the parallel all-leg shift for contrast. One ``marks.shifted(bump)`` per
    bumped solve. A failure of the base solve propagates; a bumped solve's PlugExistenceError /
    MarksArbitrageError gives NaN plus diagnostics["failures"]."""
    _check_terms(terms)
    _check_marks(marks)
    S, r_, q_, T_ = _market(spot, r, q, T)
    b = _real(bump, "bump (absolute vol, 0.01 = one vol point)")
    if b == 0.0:
        raise ValueError("bump (absolute vol) must be non-zero: a zero bump gives no Jacobian")
    xt = _xtol(xtol)
    bk = _bracket(terms, bracket)
    T_term, clock = _check_clock(terms, T_)

    def solve(label: str, base: Any, leg_marks: Mapping[str, Any] = EMPTY) -> RollResult:
        pricer = BSMarksPricer(spot=S, r=r_, q=q_, T=T_, marks=base, leg_marks=leg_marks,
                               name=f"leg_bump_jacobian[{label}]")
        return solve_plug(terms, pricer, bracket=bk, xtol=xt)

    base = solve("base", marks)                                    # failures propagate
    solved: dict[str, RollResult | None] = {}
    failures: list[tuple[Any, str, Any, str]] = []
    bumped_names: dict[str, str] = {}
    for label in (*LEG_ROLES, "parallel"):
        shifted = marks.shifted(b)
        bumped_names[label] = str(shifted.name)
        try:
            solved[label] = (solve("parallel", shifted) if label == "parallel"
                             else solve(f"{label}{b:+g}", marks, {label: shifted}))
        except (PlugExistenceError, MarksArbitrageError) as exc:
            solved[label] = None
            failures.append(_failure(label, exc))

    def field(label: str, name: str) -> float:
        res = solved[label]
        return math.nan if res is None else float(getattr(res, name))

    cap_base = float(base.cap_vs_level)
    cap_b = np.array([field(role, "cap_vs_level") for role in LEG_ROLES])
    dcap = cap_b - cap_base
    par_cap = field("parallel", "cap_vs_level")
    par_dcap = par_cap - cap_base
    labels = ("base", *LEG_ROLES, "parallel")
    results = (base, *(solved[x] for x in (*LEG_ROLES, "parallel")))
    diagnostics: dict[str, Any] = {
        "solves": labels,
        "plug_base": float(base.plug_strike),
        "plug_bumped": tuple(field(role, "plug_strike") for role in LEG_ROLES),
        "parallel_plug": field("parallel", "plug_strike"),
        "cap_vs_reference_base": float(base.cap_vs_reference),
        "cap_vs_reference_bumped": tuple(field(role, "cap_vs_reference") for role in LEG_ROLES),
        "parallel_cap_vs_reference": field("parallel", "cap_vs_reference"),
        "dcap_vs_reference": tuple(field(role, "cap_vs_reference") - base.cap_vs_reference
                                   for role in LEG_ROLES),
        "dcap_bp": tuple(float(d) / BP for d in dcap), "parallel_dcap_bp": par_dcap / BP,
        "failures": tuple(failures), "n_failures": len(failures),
        "deep_leg_ok": tuple(None if x is None else bool(x.deep_leg_ok) for x in results),
        "iterations": tuple(None if x is None else int(x.diagnostics["iterations"])
                            for x in results),
        "marks_name": str(marks.name), "bumped_marks_names": bumped_names,
        "spot": S, "r": r_, "q": q_, "T": T_, "T_term": T_term, "clock": clock,
        "reference": float(terms.reference), "strike_setting_level": float(terms.level),
        "bracket_ratios": bk, "xtol": xt,
        "semantics": ("ERRATA DO-03: a fixed role sees sigma(K_i) + bump at its own strike only; "
                      "role 'cap' sees sigma(K) + bump at every trial strike of the short call; "
                      "'parallel' shifts every role"),
        "measure": BSMarksPricer.measure, "vol_basis": BSMarksPricer.vol_basis,
    }
    return LegJacobian(roles=np.array(LEG_ROLES), cap_base=cap_base, cap_bumped=cap_b, dcap=dcap,
                       parallel_cap=par_cap, parallel_dcap=par_dcap, bump=b, basis=CAP_BASIS,
                       measure=BSMarksPricer.measure, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# engine comparison
# --------------------------------------------------------------------------------------------- #
_ROW_UNITS = MappingProxyType({
    "plug": f"{UNITS['strike']}: the solved cap strike K_plug",
    "cap_vs_level": f"{UNITS['cap']}: K_plug / L - 1 (primary basis, D6)",
    "cap_vs_reference": f"{UNITS['cap']}: K_plug / ref - 1 (D6)",
    "dcap_bp_vs_bs_flat": (f"{UNITS['dcap_bp']}: (cap_vs_level - the BS-flat cap at the row's own "
                           "sigma) / BP; NaN unless kind == 'method-check'"),
    "dcap_bp_vs_baseline": (f"{UNITS['dcap_bp']}: (cap_vs_level - the baseline row's "
                            "cap_vs_level) / BP; NaN without a baseline"),
    "structure_iv": (f"{UNITS['iv']}: blotter IV (S7) of the put at K_a ('K_a'), the put at K_b "
                     "('K_b') and the call at K_plug ('K_plug'); None where not inverted; "
                     "inherits the row's measure (GP-27)"),
    "deep_leg": "DeepLegCheck of the row's pricer (S5; units in deep_leg.units)",
    "smile": "SmileResult at the smile strikes (calls; units in smile.units)",
    "roll": "RollResult of the row's solve (units in roll.units)",
})
_TABLE_UNITS = MappingProxyType({
    "rows": "EngineRow per pricer key, in mapping order (units on each row)",
    "bs_flat_caps": (f"sigma (absolute annualized decimal) -> {UNITS['cap']}: cap_vs_level of the "
                     "internal BS-flat solve at that sigma (method-check reference)"),
    "measures": "row name -> (row.measure,); 'bs_flat_caps' -> ('Q',)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class EngineRow:
    """One row of ``compare_engines``: ``name`` is the mapping key (row identity) and
    ``pricer_name`` the pricer's own name; labels are the pricer's; plug and both caps; dcap vs
    BS flat at the row's own sigma (method-check rows; else NaN) and vs the baseline (NaN
    without one), in bp of cap_vs_level; the S5 check; the implied smile; the blotter IVs at
    K_a, K_b, K_plug; the RollResult."""

    name: str
    pricer_name: str
    kind: str
    measure: str
    model_id: str
    vega_kind: str
    vol_basis: str
    plug: float
    cap_vs_level: float
    cap_vs_reference: float
    dcap_bp_vs_bs_flat: float
    dcap_bp_vs_baseline: float
    deep_leg: DeepLegCheck
    smile: SmileResult
    structure_iv: Mapping[str, float | None]
    roll: RollResult
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "name", _label(self.name, "EngineRow.name"))
        put(self, "pricer_name", _label(self.pricer_name, "EngineRow.pricer_name"))
        if self.kind not in PRICER_KINDS:
            raise ValueError(f"EngineRow.kind must be one of {PRICER_KINDS}, got "
                             f"{_short(self.kind)}")
        put(self, "measure", _measure(self.measure, "EngineRow.measure"))
        put(self, "model_id", _label(self.model_id, "EngineRow.model_id"))
        if self.vega_kind not in VEGA_KINDS:
            raise ValueError(f"EngineRow.vega_kind must be one of {VEGA_KINDS}, got "
                             f"{_short(self.vega_kind)}")
        put(self, "vol_basis", _label(self.vol_basis, "EngineRow.vol_basis"))
        for f in ("plug", "cap_vs_level", "cap_vs_reference"):
            put(self, f, _real(getattr(self, f), f"EngineRow.{f}"))
        for f in ("dcap_bp_vs_bs_flat", "dcap_bp_vs_baseline"):
            put(self, f, _value(getattr(self, f), f"EngineRow.{f}"))
        if not isinstance(self.deep_leg, DeepLegCheck):
            raise ValueError(f"EngineRow.deep_leg must be a DeepLegCheck, got "
                             f"{type(self.deep_leg).__name__}")
        if not isinstance(self.smile, SmileResult):
            raise ValueError(f"EngineRow.smile must be a SmileResult, got "
                             f"{type(self.smile).__name__}")
        if not isinstance(self.roll, RollResult):
            raise ValueError(f"EngineRow.roll must be a RollResult, got "
                             f"{type(self.roll).__name__}")
        siv = _ro_map(self.structure_iv, "EngineRow.structure_iv")
        put(self, "structure_iv", MappingProxyType({
            str(k): (None if v is None else _value(v, f"EngineRow.structure_iv[{k!r}]"))
            for k, v in siv.items()}))
        roll = self.roll
        for f, mine, theirs in (("measure", self.measure, roll.measure),
                                ("kind", self.kind, roll.pricer_kind),
                                ("model_id", self.model_id, roll.model_id),
                                ("vega_kind", self.vega_kind, roll.vega_kind),
                                ("vol_basis", self.vol_basis, roll.vol_basis)):
            if mine != theirs:
                raise ValueError(f"EngineRow.{f} {mine!r} disagrees with the row's roll "
                                 f"({theirs!r}): a row carries one pricer's labels")
        if self.smile.measure != self.measure:
            raise ValueError(f"EngineRow.measure {self.measure!r} disagrees with smile.measure "
                             f"{self.smile.measure!r}")
        if tuple(self.deep_leg.measures.get("price", ())) != (self.measure,):
            raise ValueError(f"EngineRow.measure {self.measure!r} disagrees with the deep-leg "
                             f"check's price label {self.deep_leg.measures.get('price')!r}")
        put(self, "units", _units(_ROW_UNITS, self.units, "EngineRow.units"))


@dataclass(frozen=True, kw_only=True, eq=False)
class EngineTable:
    """``compare_engines`` result: rows (mapping order), bs_flat_caps (sigma -> cap_vs_level of
    the internal BS-flat solves), measures (row name -> (row.measure,), plus "bs_flat_caps" ->
    ("Q",); filled and validated), units, diagnostics."""

    rows: tuple[EngineRow, ...]
    bs_flat_caps: Mapping[float, float]
    measures: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: EMPTY)
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        rows = self.rows
        if isinstance(rows, (str, bytes)) or not isinstance(rows, (Sequence, np.ndarray)):
            raise ValueError(f"EngineTable.rows must be a sequence of EngineRow, got "
                             f"{type(rows).__name__}")
        rows = tuple(rows)
        if not rows or not all(isinstance(x, EngineRow) for x in rows):
            raise ValueError("EngineTable.rows must hold at least one EngineRow, and only rows")
        names = [x.name for x in rows]
        if len(set(names)) != len(names):
            raise ValueError(f"EngineTable row names must be unique, got {names}")
        reserved = sorted(set(names) & set(RESERVED_ROW_NAMES))
        if reserved:
            raise ValueError(f"EngineTable row names {reserved} are reserved (field names "
                             f"{RESERVED_ROW_NAMES})")
        put(self, "rows", rows)
        caps = _ro_map(self.bs_flat_caps, "EngineTable.bs_flat_caps")
        put(self, "bs_flat_caps", MappingProxyType({
            float(_real(k, "EngineTable.bs_flat_caps key (sigma)", lo=0.0)):   # type: ignore
            _value(v, f"EngineTable.bs_flat_caps[{k!r}]") for k, v in caps.items()}))
        expect = {x.name: (x.measure,) for x in rows}
        expect["bs_flat_caps"] = (_BS_MEASURE,)
        given = _ro_map(self.measures, "EngineTable.measures")
        for k, labels in given.items():
            if k not in expect:
                raise ValueError(f"EngineTable.measures key {k!r} names no row or field "
                                 f"({sorted(expect)})")
            if isinstance(labels, str) or tuple(labels) != expect[k]:
                raise ValueError(f"EngineTable.measures[{k!r}] must be {expect[k]!r} (the row's "
                                 f"own measure; contract §0.5), got {_short(labels)}")
        put(self, "measures", MappingProxyType(expect))
        put(self, "units", _units(_TABLE_UNITS, self.units, "EngineTable.units"))
        put(self, "diagnostics", _ro_map(self.diagnostics, "EngineTable.diagnostics"))


def _check_pricers(pricers: Any) -> dict[str, Any]:
    if not isinstance(pricers, Mapping):
        raise ValueError(f"pricers must be a mapping name → pricer (the key is the row identity; "
                         f"default pricer names repeat), got {type(pricers).__name__}")
    if not pricers:
        raise ValueError("pricers must hold at least one pricer")
    out: dict[str, Any] = {}
    for k, p in pricers.items():
        if not (isinstance(k, str) and k.strip()):
            raise ValueError(f"pricers key must be a non-empty string (the row name), got "
                             f"{_short(k)}")
        if k in RESERVED_ROW_NAMES:
            raise ValueError(f"pricers key {k!r} is reserved (an EngineTable field name; "
                             f"reserved: {RESERVED_ROW_NAMES})")
        if not isinstance(p, PackagePricer):
            raise ValueError(f"pricers[{k!r}] must satisfy the PackagePricer protocol, got "
                             f"{_short(p)}")
        out[k] = p
    return out


def _shared_market(pricers: Mapping[str, Any]) -> tuple[float, float, float, float]:
    items = list(pricers.items())
    k0, p0 = items[0]
    base = {f: float(_real(getattr(p0, f), f"pricers[{k0!r}].{f}"))   # type: ignore[arg-type]
            for f in _MARKET_FIELDS}
    for k, p in items[1:]:
        for f in _MARKET_FIELDS:
            v = float(_real(getattr(p, f), f"pricers[{k!r}].{f}"))     # type: ignore[arg-type]
            if not abs(v - base[f]) <= _MARKET_RTOL * max(1.0, abs(base[f])):
                raise ValueError(f"all pricers must share one market (spot, r, q, T): {f} of "
                                 f"{k!r} is {v!r}, {f} of {k0!r} is {base[f]!r}")
    return base["spot"], base["r"], base["q"], base["T"]


def _smile_strikes(x: Any, reference: float) -> np.ndarray:
    if x is None:
        return np.asarray(SMILE_RATIOS, dtype=np.float64) * reference
    a = _grid(x, "smile_strikes")
    if not (a > 0.0).all():
        raise ValueError(f"smile_strikes must be > 0 (currency per share), got "
                         f"{_short(a.tolist())}")
    return np.array(a)


def _flat_sigma(key: str, pricer: Any, strikes: Sequence[tuple[float, str]]) -> float:
    """The one sigma of a method-check pricer (compared with BS flat at that sigma)."""
    sig = [float(np.asarray(pricer.leg_sigma(K, role=role), dtype=np.float64).reshape(-1)[0])
           for K, role in strikes]
    if not all(math.isfinite(s) for s in sig) or max(sig) - min(sig) > _FLAT_SIGMA_ATOL:
        raise ValueError(f"method-check row {key!r} must price at one flat sigma (it is compared "
                         f"with BS flat at its own sigma), but leg_sigma gives {sig} at K = "
                         f"{[k for k, _ in strikes]}")
    return sig[0]


def compare_engines(terms: BufferCapTerms, pricers: Mapping[str, PackagePricer], *,
                    baseline: str | None = None, smile_strikes: Any = None,
                    bracket: tuple[float, float] = DEFAULT_BRACKET, xtol: float = DEFAULT_XTOL,
                    on_deep_leg: str = "raise") -> EngineTable:
    """Solve ``terms`` under every pricer and tabulate (module docstring; SPEC §6.3).

    pricers: mapping key -> PackagePricer sharing spot, r, q, T (= the terms' T_term); the key
    is the row name. baseline: a key (dcap_bp_vs_baseline) or None. smile_strikes: strikes of
    each row's implied smile (default SMILE_RATIOS x ref). on_deep_leg: "raise" (the first failed
    S5 check, in mapping order, raises DeepLegError naming the key, before any solve) or "flag".
    Greeks are not computed (never summed across rows, S8).
    """
    _check_terms(terms)
    prs = _check_pricers(pricers)
    keys = tuple(prs)
    if baseline is not None and baseline not in prs:
        raise ValueError(f"baseline must be one of the pricer keys {keys!r} or None, got "
                         f"{_short(baseline)}")
    if not (isinstance(on_deep_leg, str) and on_deep_leg in ON_DEEP_LEG):
        raise ValueError(f"on_deep_leg must be one of {ON_DEEP_LEG}, got {_short(on_deep_leg)}")
    xt = _xtol(xtol)
    bk = _bracket(terms, bracket)
    strikes = _smile_strikes(smile_strikes, float(terms.reference))
    S, r, q, T = _shared_market(prs)
    T_term, clock = _check_clock(terms, T)
    legs = terms.fixed_legs()
    K_d, K_a, K_b = (float(leg.strike) for leg in legs)
    K_lo, K_hi = terms.bracket_strikes(bk)

    # S5 first, for every pricer, before any solve
    checks: dict[str, DeepLegCheck] = {}
    for k, p in prs.items():
        c = deep_leg_check(p, K_d, role="deep")
        if not c.ok and on_deep_leg == "raise":
            raise DeepLegError(kind=c.kind, check=c.as_dict(), pricer=k)   # type: ignore[arg-type]
        checks[k] = c

    # method-check rows: one flat sigma each (validated before any solve)
    sigma_of = {k: _flat_sigma(k, p, ((K_d, "deep"), (K_a, "buffer_start"), (K_b, "buffer_end"),
                                      (K_lo, "cap"), (K_hi, "cap")))
                for k, p in prs.items() if p.kind == "method-check"}

    rolls = {k: solve_plug(terms, p, bracket=bk, xtol=xt, on_deep_leg=on_deep_leg)
             for k, p in prs.items()}
    flat_rolls: dict[float, RollResult] = {}
    for s in sigma_of.values():
        if s not in flat_rolls:
            ref_pricer = BSMarksPricer(spot=S, r=r, q=q, T=T, marks=FlatVol(s),
                                       name=f"bs_flat[sigma={s!r}]")
            flat_rolls[s] = solve_plug(terms, ref_pricer, bracket=bk, xtol=xt)
    base_cap = rolls[baseline].cap_vs_level if baseline is not None else math.nan

    rows = []
    for k, p in prs.items():
        roll = rolls[k]
        d_flat = ((roll.cap_vs_level - flat_rolls[sigma_of[k]].cap_vs_level) / BP
                  if k in sigma_of else math.nan)
        d_base = (roll.cap_vs_level - base_cap) / BP if baseline is not None else math.nan
        by_role = {leg.role: leg.iv for leg in roll.blotter}
        rows.append(EngineRow(
            name=k, pricer_name=str(p.name), kind=roll.pricer_kind, measure=roll.measure,
            model_id=roll.model_id, vega_kind=roll.vega_kind, vol_basis=roll.vol_basis,
            plug=roll.plug_strike, cap_vs_level=roll.cap_vs_level,
            cap_vs_reference=roll.cap_vs_reference, dcap_bp_vs_bs_flat=d_flat,
            dcap_bp_vs_baseline=d_base, deep_leg=checks[k], smile=implied_smile(p, strikes),
            structure_iv={key: by_role[role] for key, role in _IV_ROLES.items()}, roll=roll))
    diagnostics: dict[str, Any] = {
        "keys": keys, "baseline": baseline,
        "method_check_rows": tuple(k for k in keys if k in sigma_of),
        "model_rows": tuple(k for k in keys if prs[k].kind == "model"),
        "sigma_by_method_row": MappingProxyType(dict(sigma_of)),
        "bs_flat_plugs": MappingProxyType({s: x.plug_strike for s, x in flat_rolls.items()}),
        "bs_flat_cap_vs_reference": MappingProxyType({s: x.cap_vs_reference
                                                      for s, x in flat_rolls.items()}),
        "deep_leg_ok": MappingProxyType({k: bool(c.ok) for k, c in checks.items()}),
        "deep_leg_residuals": MappingProxyType({k: c.residual for k, c in checks.items()}),
        "spot": S, "r": r, "q": q, "T": T, "T_term": T_term, "clock": clock,
        "reference": float(terms.reference), "strike_setting_level": float(terms.level),
        "bracket_ratios": bk, "xtol": xt, "on_deep_leg": on_deep_leg, "basis": CAP_BASIS,
        "smile_strikes": tuple(float(x) for x in strikes),
        "greeks": "not computed: Greeks are never summed across engines (S8)",
        "method_check": f"single criterion |dcap| < {METHOD_CHECK_BP:g} bp (ERRATA DO-21)",
    }
    return EngineTable(rows=tuple(rows), bs_flat_caps={s: x.cap_vs_level
                                                       for s, x in flat_rolls.items()},
                       diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# method check
# --------------------------------------------------------------------------------------------- #
_CHECK_UNITS = MappingProxyType({
    "passed": "bool: every method-check row has |dcap_bp_vs_bs_flat| < tol_bp (NaN fails)",
    "tol_bp": f"{UNITS['dcap_bp']}: the single criterion (ERRATA DO-21; no |dK| alternative)",
    "max_abs_bp": f"{UNITS['dcap_bp']}: max |dcap_bp_vs_bs_flat| over the method-check rows "
                  "(NaN if any is NaN)",
    "rows": f"(row name, dcap_bp_vs_bs_flat in {UNITS['dcap_bp']}) per method-check row",
    "failures": "names of the method-check rows that fail the criterion",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MethodCheck:
    """``method_check`` result: passed, tol_bp, max_abs_bp, rows ((name, dcap_bp), ...) of the
    method-check rows, failures (names), measure "Q", units."""

    passed: bool
    tol_bp: float
    max_abs_bp: float
    rows: tuple[tuple[str, float], ...]
    failures: tuple[str, ...]
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if not isinstance(self.passed, (bool, np.bool_)):
            raise ValueError(f"MethodCheck.passed must be a bool, got {_short(self.passed)}")
        put(self, "passed", bool(self.passed))
        put(self, "tol_bp", _real(self.tol_bp, "MethodCheck.tol_bp", lo=0.0, lo_open=True))
        put(self, "max_abs_bp", _value(self.max_abs_bp, "MethodCheck.max_abs_bp"))
        rows = tuple((_label(n, "MethodCheck.rows name"), _value(d, f"MethodCheck.rows[{n!r}]"))
                     for n, d in self.rows)
        if not rows:
            raise ValueError("MethodCheck.rows must hold at least one method-check row")
        put(self, "rows", rows)
        names = {n for n, _ in rows}
        failures = tuple(self.failures)
        if not all(isinstance(f, str) and f in names for f in failures):
            raise ValueError(f"MethodCheck.failures must name method-check rows {sorted(names)}, "
                             f"got {_short(failures)}")
        put(self, "failures", failures)
        if self.passed != (not failures):
            raise ValueError("MethodCheck.passed must be True exactly when failures is empty")
        put(self, "measure", _measure(self.measure, "MethodCheck.measure"))
        put(self, "units", _units(_CHECK_UNITS, self.units, "MethodCheck.units"))


def method_check(table: EngineTable, *, tol_bp: float = METHOD_CHECK_BP) -> MethodCheck:
    """The method-check assertion of Algorithm C (SPEC §6.3): every row of kind "method-check"
    must lie within |dcap_bp_vs_bs_flat| < tol_bp of the BS-flat cap at its own sigma (single
    criterion, ERRATA DO-21; NaN fails). Model rows are not checked. A table without
    method-check rows raises ValueError (nothing to check)."""
    if not isinstance(table, EngineTable):
        raise ValueError(f"table must be an EngineTable (compare_engines), got "
                         f"{type(table).__name__}")
    tol = _real(tol_bp, "tol_bp (method-check tolerance, bp of cap)", lo=0.0, lo_open=True)
    method = [x for x in table.rows if x.kind == "method-check"]
    if not method:
        raise ValueError(f"table has no method-check rows (kinds "
                         f"{sorted({x.kind for x in table.rows})}): nothing to check")
    bad_measure = [x.name for x in method if x.measure != _BS_MEASURE]
    if bad_measure:
        raise ValueError(f"method-check rows {bad_measure} must carry measure {_BS_MEASURE!r} "
                         "(numerical methods for the BS model)")
    rows = tuple((x.name, float(x.dcap_bp_vs_bs_flat)) for x in method)
    failures = tuple(n for n, d in rows if not abs(d) < tol)
    max_abs = float(np.max(np.abs(np.array([d for _, d in rows]))))
    return MethodCheck(passed=not failures, tol_bp=float(tol), max_abs_bp=max_abs,  # type: ignore
                       rows=rows, failures=failures, measure=_BS_MEASURE)
