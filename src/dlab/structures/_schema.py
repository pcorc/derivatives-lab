"""Shared constants, unit texts and typed exceptions of the defined-outcome structures engine.

Purpose
    One leaf module that every ``dlab.structures`` module imports, so that no structures module
    needs another one for its vocabulary (contract §1.1, gate G0). It holds names, numeric
    policies, canonical unit texts and the typed exceptions, and nothing else. It imports numpy,
    ``dlab.core.result`` (``GREEK_UNITS``) and ``dlab.core.snapshot`` (``EMPTY``) only.

Vocabulary
    LEG_ROLES (deep, buffer_start, buffer_end, cap) is the role order of every per-leg array.
    ROLE_RIGHT / ROLE_SIDE fix each role's right and side (deep +1 call, buffer_start +1 put,
    buffer_end -1 put, cap -1 call); SIDES maps the ticket codes BYO / SLO to +1 / -1.
    PRICER_KINDS: "model", "method-check", "quotes" (reserved for the Phase 6 LadderPricer).
    CAP_BASES: "strike_level" (primary) and "reference" (owner decision D6).

Numeric policies (contract S1-S6, S15)
    Strikes come off the strike-setting level L. The plug bracket is DEFAULT_BRACKET x L; the upper
    end doubles up to BRACKET_EXPANSION_CAP x L. brentq uses xtol DEFAULT_XTOL (strike units),
    tightened by ``roll.solve_plug`` to 0.5 BUDGET_RTOL min(ref, L) for small references (review
    R3-01). The budget identity is |Pi(K_plug) - m ref| <= BUDGET_RTOL ref. The marks pre-check
    (S6) refuses an increase of C(K, sigma(K)) above MONOTONICITY_RTOL x L between neighbours of a
    MONOTONICITY_POINTS grid. Deep-leg guard (S5; ERRATA DO-14, DO-15, DO-26): DEEP_LEG_ATOL per
    share for the BS closed form, lattices and model engines; DEEP_LEG_RTOL_GRID x spot for PDE
    grids; the guard applies when ln(F/K_d) >= DEEP_LEG_MIN_LOG_MONEYNESS. Method-check rows must
    lie within METHOD_CHECK_BP of BS flat (ERRATA DO-21). CLOCK_ATOL is the agreement tolerance
    of every clock check (S3), in years.

Units (contract §0.5)
    Strikes, spots and per-share values: currency per share, where "per share" means per unit of
    the structure (one share-equivalent of each leg, i.e. per reference share of the fund).
    Caps and returns: decimal (0.157 = 15.7%); a cap difference in bp is dcap / BP with
    BP = 1e-4. Vols and vol bumps: absolute decimal (0.01 = 1 vol point). T and t: ACT/365F
    years. USD amounts use N = side x contracts x CONTRACT_MULTIPLIER. UNITS holds the canonical
    unit text per quantity plus the raw-Greek texts of ``dlab.core.result.GREEK_UNITS``.
    DOLLAR_KEYS are the ``dlab.greeks.units`` display keys a structure result copies from
    ``dlab.exposure.aggregate`` (never computed here; ERRATA DO-22: no ``gamma_usd``).

Typed exceptions (contract §1.1; all subclass ValueError, so "invalid input raises ValueError"
still holds)
    StructureError         base class.
    PlugExistenceError     .case in PLUG_EXISTENCE_CASES ("a": c* <= 0, no short call needed;
                           "b": c* >= S e^{-qT}, unattainable; "c": plug below K_lo; "d": plug
                           above 10 L), .c_star, .threshold (0, S e^{-qT}, C(K_lo) or g(10 L)),
                           .detail (ERRATA DO-06 diagnoses).
    DeepLegError           .kind in DEEP_LEG_FAILURE_KINDS ("vs_reference", "arbitrage",
                           "negligibility"), .check (the DeepLegCheck as a read-only mapping),
                           .pricer (name or None) (S5; ERRATA DO-26).
    MarksArbitrageError    .max_increase, .at_K, .grid = (lo, hi) of the checked range (S6; DO-06).
    ClockError             .kind in CLOCK_ERROR_KINDS, .clock ("dates" | "term_years" | None),
                           .values (read-only mapping of the numbers and instants involved) (S3).
    Each ``__init__`` takes its attributes as keywords and builds the message from them. Callers
    and tests read the attributes, never the message text. Mapping attributes are read-only
    copies; numeric attributes are Python floats. The exceptions pickle and copy.

Sources: Phase 4 interface contract §0.1 (D6, D7), §0.3 (S1-S7, S15), §0.5, §1.1, §6 (existence
    diagnoses), §13.4 (typed errors); SPEC_DEFINED_OUTCOME_STRUCTURES §2.1 (contract multiplier),
    §3.3, §4 T3, §6.1, §7 (bracket, tolerance); specs/COMPONENT_CATALOG.md DO.C01, DO.C04,
    DO.C08; IMPLEMENTATION_PLAN §2.4, owner decisions D6, D7; ERRATA DO-02, DO-06, DO-12,
    DO-14, DO-15, DO-21, DO-22, DO-26.

Limitations
    * Names, numbers and texts only: no behaviour beyond building exception messages.
    * CLOCK_ERROR_KINDS, ON_DEEP_LEG, DEEP_LEG_ASSUMPTIONS, CLOCKS, SLEEVE_RATE_SOURCES,
      IV_CODE_DEEP_SUPPRESSED and CLOCK_ATOL extend the contract §1.1 list (shared vocabularies
      that several builders validate against); ``ClockError.kind`` is an addition to the
      contract's ``.clock`` / ``.values``, so clock failures can be told apart without matching
      message text.
    * The mappings are read-only ``MappingProxyType`` views: copy them with ``dict(...)`` to
      pickle or modify.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np

from dlab.core.result import GREEK_UNITS
from dlab.core.snapshot import EMPTY

__all__ = [
    # roles and vocabularies
    "SIDES", "LEG_ROLES", "ROLE_RIGHT", "ROLE_SIDE", "PRICER_KINDS", "CAP_BASES",
    "DEEP_LEG_REFERENCES", "DEEP_LEG_ASSUMPTIONS", "DEEP_LEG_FAILURE_KINDS", "ON_DEEP_LEG",
    "PLUG_EXISTENCE_CASES", "CLOCK_ERROR_KINDS", "CLOCKS", "SLEEVE_RATE_SOURCES",
    "IV_CODE_DEEP_SUPPRESSED", "VOL_MOVE", "STRUCTURE_TIME_OF_DAY",
    # numbers
    "CONTRACT_MULTIPLIER", "BP", "DEFAULT_BRACKET", "BRACKET_EXPANSION_CAP", "DEFAULT_XTOL",
    "BUDGET_RTOL", "MONOTONICITY_POINTS", "MONOTONICITY_RTOL", "DEEP_LEG_ATOL",
    "DEEP_LEG_RTOL_GRID", "DEEP_LEG_MIN_LOG_MONEYNESS", "METHOD_CHECK_BP", "CLOCK_ATOL",
    "T3_SPOT_SHOCKS", "T3_VOL_SHOCKS", "SMILE_RATIOS",
    # keys and units
    "DOLLAR_KEYS", "UNITS", "EMPTY",
    # typed exceptions
    "StructureError", "PlugExistenceError", "DeepLegError", "MarksArbitrageError", "ClockError",
]

# --------------------------------------------------------------------------------------------- #
# roles and vocabularies
# --------------------------------------------------------------------------------------------- #
#: ticket side codes: BYO (bought) +1, SLO (sold) -1 (SPEC §2.1)
SIDES: Mapping[str, int] = MappingProxyType({"BYO": +1, "SLO": -1})
#: role order everywhere (per-leg arrays, blotters, books)
LEG_ROLES: tuple[str, ...] = ("deep", "buffer_start", "buffer_end", "cap")
#: the right each role carries
ROLE_RIGHT: Mapping[str, str] = MappingProxyType(
    {"deep": "call", "buffer_start": "put", "buffer_end": "put", "cap": "call"})
#: the side each role carries (+1 long, -1 short)
ROLE_SIDE: Mapping[str, int] = MappingProxyType(
    {"deep": +1, "buffer_start": +1, "buffer_end": -1, "cap": -1})
#: pricer kinds; "quotes" is reserved for the plan Phase 6 LadderPricer (unused in Phase 4)
PRICER_KINDS: tuple[str, ...] = ("model", "method-check", "quotes")
#: cap bases, primary first (owner decision D6): K_c/L - 1, then K_c/ref - 1
CAP_BASES: tuple[str, ...] = ("strike_level", "reference")
#: deep-leg references (S5): the BS closed form at the leg's sigma (vol_basis "bs_iv" engines) or
#: the forward intrinsic S e^{-qT} - K_d e^{-rT} (model-parameter engines)
DEEP_LEG_REFERENCES: tuple[str, ...] = ("bs_closed_form", "forward_intrinsic")
#: the nature of each reference (DeepLegCheck.assumption; ERRATA DO-26)
DEEP_LEG_ASSUMPTIONS: Mapping[str, str] = MappingProxyType(
    {"bs_closed_form": "exact reference", "forward_intrinsic": "negligible deep put"})
#: failure kinds of a deep-leg check (DeepLegCheck.kind, DeepLegError.kind; S5)
DEEP_LEG_FAILURE_KINDS: tuple[str, ...] = ("vs_reference", "arbitrage", "negligibility")
#: what a failed deep-leg check does: raise DeepLegError (default) or flag and continue
ON_DEEP_LEG: tuple[str, ...] = ("raise", "flag")
#: plug existence failures (contract §6 steps 5, 7, 8; ERRATA DO-06)
PLUG_EXISTENCE_CASES: tuple[str, ...] = ("a", "b", "c", "d")
#: clock failures (S3, contract §2.3 resolve_clock, §3.1 post-condition, §6 step 1)
CLOCK_ERROR_KINDS: tuple[str, ...] = (
    "mismatch", "before_trade", "after_expiry", "missing", "conflict", "no_time_value", "invalid")
#: the source of T_term (S3): explicit ``term_years`` or year_fraction(trade, expiry)
CLOCKS: tuple[str, ...] = ("dates", "term_years")
#: the source of the sleeve rate (S2): the structure's ``sleeve_rate`` or the pricing rate
SLEEVE_RATE_SOURCES: tuple[str, ...] = ("terms", "pricing_rate")
#: blotter ``iv_code`` of the deep leg under every engine (S7; the raw code is iv_engine_code)
IV_CODE_DEEP_SUPPRESSED = "deep_leg_suppressed"
#: vol move of every structures result (S9)
VOL_MOVE = "sticky_strike"
#: UTC time of day given to date-only valuation and expiry dates (S4; 16:00 New York in EDT)
STRUCTURE_TIME_OF_DAY = "20:00"

# --------------------------------------------------------------------------------------------- #
# numbers
# --------------------------------------------------------------------------------------------- #
#: shares per FLEX contract (SPEC §2.1); the only place the number appears in dlab/structures
CONTRACT_MULTIPLIER = 100.0
#: one basis point of cap (decimal)
BP = 1e-4
#: plug bracket as ratios of the strike-setting level L (SPEC §7 Proposed; S1)
DEFAULT_BRACKET: tuple[float, float] = (1.01, 3.0)
#: the upper bracket doubles while g(hi) < 0, up to this multiple of L
BRACKET_EXPANSION_CAP = 10.0
#: requested brentq xtol in strike units (ERRATA DO-02, DO-12); solve_plug runs brentq at
#: min(xtol, 0.5 BUDGET_RTOL min(ref, L)) (diagnostics["xtol_effective"])
DEFAULT_XTOL = 1e-6
#: budget identity |Pi(K_plug) - m ref| <= BUDGET_RTOL x ref
BUDGET_RTOL = 1e-8
#: points of the S6 monotonicity grid over [K_lo, K_hi]
MONOTONICITY_POINTS = 400
#: S6 refuses an increase of C(K, sigma(K)) above MONOTONICITY_RTOL x L between neighbours
MONOTONICITY_RTOL = 1e-12
#: deep-leg tolerance per share: BS marks and lattices vs the BS closed form; Merton / Heston vs
#: the forward intrinsic (ERRATA DO-26)
DEEP_LEG_ATOL = 1e-6
#: deep-leg tolerance of PDE grids, times spot (vs the BS closed form; ERRATA DO-26). The PDE
#: deep-leg error is spatial, eps = S e^{-qT} T dx^2 [(r - q)/6 - sigma^2/24]: it grows with the
#: carry (r - q) T and sigma^2 T and falls about 4x per doubling of n_space (n_time does not
#: matter), so sigma sqrt(T) alone does not bound it. Validated at the mock carry: 301x200 for
#: 0.05 <= sigma <= 0.5 and T <= 367/365; the automatic grid for sigma sqrt(T) <= 0.5 with
#: 0.25 <= T <= 5 (and <= 0.6 with 1 <= T <= 5). See pricing.FDMPricer.
DEEP_LEG_RTOL_GRID = 1e-5
#: the deep-leg guard applies when ln(F/K_d) >= this value (S5)
DEEP_LEG_MIN_LOG_MONEYNESS = 3.0
#: method-check rows must lie within this many bp of BS flat (single criterion; ERRATA DO-21)
METHOD_CHECK_BP = 5.0
#: agreement tolerance of every clock check, in years (S3)
CLOCK_ATOL = 1e-12
#: SPEC §4 T3 shock set: relative spot shocks and absolute vol shocks
T3_SPOT_SHOCKS: tuple[float, ...] = (-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10)
T3_VOL_SHOCKS: tuple[float, ...] = (-0.03, 0.0, 0.03)
#: smile strikes as ratios of the reference (F2, F6): 0.70, 0.71, ..., 1.30
SMILE_RATIOS: tuple[float, ...] = tuple(float(x) for x in np.linspace(0.70, 1.30, 61))

# --------------------------------------------------------------------------------------------- #
# keys and units
# --------------------------------------------------------------------------------------------- #
#: display keys copied from dlab.exposure.aggregate (dlab.greeks.units); ERRATA DO-22 key mapping:
#: delta_usd -> delta_dollars, gamma_usd_1pct -> gamma_pnl_1pct, vega_usd_pt -> vega,
#: theta_usd_day -> theta
DOLLAR_KEYS: tuple[str, ...] = ("delta_dollars", "gamma_pnl_1pct", "cash_gamma_1pct", "vega",
                                "theta", "rho", "rho_b", "epsilon")

_UNITS: dict[str, str] = {
    "strike": "currency per share (USD)",
    "spot": "currency per share (USD)",
    "price": "currency per share: value of one share-equivalent of the leg or package",
    "value_usd": "USD: side x price x contracts x CONTRACT_MULTIPLIER",
    "cap": "decimal return (0.157 = 15.7%)",
    "dcap": "decimal difference of caps",
    "dcap_bp": "basis points of cap (dcap / BP, BP = 1e-4)",
    "ratio": "strike / level or strike / reference (dimensionless)",
    "iv": "Black-Scholes implied volatility, annualized decimal (0.16 = 16%)",
    "vol": "volatility or vol shock, absolute annualized decimal (0.01 = 1 vol point)",
    "T": "years (ACT/365F)",
    "t_elapsed": "years since the trade instant (ACT/365F)",
    "rate": "continuously compounded annual rate, decimal",
    "sleeve": "currency per reference share (cash sleeve)",
    "nav": "currency per reference share",
    "return": "decimal return",
    "residual": "currency per share",
    "log_moneyness": "ln(F/K), dimensionless",
}
#: canonical unit texts per quantity, plus the raw-Greek texts of dlab.core.result.GREEK_UNITS
UNITS: Mapping[str, str] = MappingProxyType({**_UNITS, **GREEK_UNITS})


# --------------------------------------------------------------------------------------------- #
# typed exceptions
# --------------------------------------------------------------------------------------------- #
def _plain(x: Any) -> Any:
    """Picklable deep copy of mappings and sequences (MappingProxyType does not pickle)."""
    if isinstance(x, Mapping):
        return {k: _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(_plain(v) for v in x)
    return x


def _ro(m: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(m, Mapping):
        raise ValueError(f"{name} must be a mapping, got {type(m).__name__}")
    return MappingProxyType(dict(m))


def _fmt(v: Any) -> str:
    if isinstance(v, (float, np.floating)):
        return f"{float(v):.10g}"
    if isinstance(v, np.datetime64):
        return str(v)
    return repr(v)


def _items(m: Mapping[str, Any]) -> str:
    return "; ".join(f"{k}={_fmt(v)}" for k, v in m.items())


def _rebuild(cls: type, kwargs: dict[str, Any]) -> StructureError:
    return cls(**kwargs)


class StructureError(ValueError):
    """Base class of the structures failures (a ValueError; owner question §15 #21)."""

    _kwargs: dict[str, Any] | None = None

    def _store(self, message: str, **kwargs: Any) -> None:
        self._kwargs = _plain(kwargs)
        super().__init__(message)

    def __reduce__(self):
        if self._kwargs is None:                      # plain StructureError("message")
            return super().__reduce__()
        return (_rebuild, (type(self), self._kwargs))


_CASE_TEXT = MappingProxyType({
    "a": "budget ≥ fixed-leg cost: no short call needed (cap unbounded)",
    "b": "required credit unattainable (≥ S·e^{-qT})",
    "c": "plug below K_lo (cap < lower-bracket ratio): lower K_lo",
    "d": "plug above 10·L",
})
_COMPARISON = MappingProxyType({                 # (c*, threshold) -> the failed comparison
    "a": "c* = {c:.10g} <= 0",
    "b": "c* = {c:.10g} >= S·e^{{-qT}} = {t:.10g}",
    "c": "c* = {c:.10g} >= C(K_lo) = {t:.10g}",
    "d": "g(10·L) = {t:.10g} < 0 with c* = {c:.10g}",
})


class PlugExistenceError(StructureError):
    """No plug strike: ``case`` "a" (c* <= 0), "b" (c* >= S e^{-qT}), "c" (C(K_lo) <= c*) or "d"
    (g(10 L) < 0); ``threshold`` is the compared quantity (0, S e^{-qT}, C(K_lo), g(10 L))."""

    def __init__(self, *, case: str, c_star: float, threshold: float,
                 detail: Mapping[str, Any] = EMPTY) -> None:
        if case not in PLUG_EXISTENCE_CASES:
            raise ValueError(f"case must be one of {PLUG_EXISTENCE_CASES}, got {case!r}")
        self.case = case
        self.c_star = float(c_star)
        self.threshold = float(threshold)
        self.detail = _ro(detail, "detail")
        msg = (f"{_CASE_TEXT[case]} [case {case!r}: "
               f"{_COMPARISON[case].format(c=self.c_star, t=self.threshold)}]")
        if self.detail:
            msg += f" ({_items(self.detail)})"
        self._store(msg + " (ERRATA DO-06)", case=case, c_star=self.c_star,
                    threshold=self.threshold, detail=self.detail)


def _is_nan(v: Any) -> bool:
    return isinstance(v, (float, np.floating)) and bool(np.isnan(v))


_FLAG_WHERE = ("solve_plug, mark_structure and compare_engines accept on_deep_leg='flag' to "
               "record it and continue; mark_curve and structure_scenario_grid always refuse it")


def _vs_reference_tail(c: Mapping[str, Any]) -> str:
    """Explanation of a "vs_reference" failure, by cause (review R2-F1, R2-F2, R4-01):
    a NaN deep price is a numerical failure (quote the engine's own texts; never the BS / PDE
    hint, which is wrong for the forward-intrinsic reference of model engines); a finite miss
    against the BS closed form is a method error (PDE spatial error, lattice steps)."""
    diag = c.get("diagnostics")
    diag = diag if isinstance(diag, Mapping) else {}
    if diag.get("engine_nan") or _is_nan(c.get("price")) or _is_nan(c.get("residual")):
        texts = [str(t) for t in (diag.get("engine_warnings") or ())]
        cause = ("; ".join(texts) if texts
                 else "the pricer gave no diagnostic (not a dlab adapter, or none recorded)")
        return ("the engine returned NaN for the deep call: a numerical failure, not a price "
                f"(engine: {cause})")
    if c.get("reference") == "bs_closed_form":
        return ("the engine differs from the BS closed form at the leg's sigma by more than the "
                "tolerance: a method error, not model value. For a PDE grid it is the spatial "
                "truncation error of the deep call, about S e^{-qT} T dx^2 [(r - q)/6 - "
                "sigma^2/24] (carry and variance pull opposite ways, so sigma sqrt(T) alone does "
                "not bound it); it falls about 4x per doubling of n_space (raise n_space). For a "
                "lattice it grows with S (use more steps, or LR). " + _FLAG_WHERE)
    return ("the engine's deep call differs from its reference by more than the tolerance. "
            + _FLAG_WHERE)


class DeepLegError(StructureError):
    """A failed deep-leg check (S5; ERRATA DO-26). ``check`` is the DeepLegCheck as a mapping
    (strike, price, reference, reference_price, forward_intrinsic, deep_put_value, residual, tol,
    diagnostics, ...); ``pricer`` names the pricer when the caller knows it. The message explains
    the failure by its cause: for "vs_reference", a NaN deep price (with the engine's own texts
    from ``check["diagnostics"]["engine_warnings"]``) or a method error against the BS closed
    form (PDE grid resolution, lattice steps)."""

    def __init__(self, *, kind: str, check: Mapping[str, Any], pricer: str | None = None) -> None:
        if kind not in DEEP_LEG_FAILURE_KINDS:
            raise ValueError(f"kind must be one of {DEEP_LEG_FAILURE_KINDS}, got {kind!r}")
        if pricer is not None and not isinstance(pricer, str):
            raise ValueError(f"pricer must be a name (str) or None, got {type(pricer).__name__}")
        self.kind = kind
        self.check = _ro(check, "check")
        self.pricer = pricer
        c = self.check
        who = f" for pricer {pricer!r}" if pricer else ""
        head = (f"deep-leg check failed ({kind}){who}: C(K_d = {_fmt(c.get('strike'))}) = "
                f"{_fmt(c.get('price'))}, reference {c.get('reference')!r} = "
                f"{_fmt(c.get('reference_price'))}, residual {_fmt(c.get('residual'))}, "
                f"tolerance {_fmt(c.get('tol'))} per share")
        if kind == "vs_reference":
            tail = _vs_reference_tail(c)
        elif kind == "arbitrage":
            tail = ("C(K_d) is below the forward intrinsic S e^{-qT} - K_d e^{-rT}: this violates "
                    "the no-arbitrage bound (an engine error, ERRATA DO-01)")
        else:
            tail = ("C(K_d) exceeds the forward intrinsic: this may be genuine model put value "
                    "(fat left tail), not an error; forward intrinsic is only a negligibility "
                    "assumption for model-parameter engines. Pass on_deep_leg='flag' to continue "
                    "and record it")
        self._store(f"{head}; {tail} (ERRATA DO-26)", kind=kind, check=self.check, pricer=pricer)


class MarksArbitrageError(StructureError):
    """Strike-dependent marks whose C(K, sigma(K)) increases on the plug bracket (S6; DO-06)."""

    def __init__(self, *, max_increase: float, at_K: float, grid: Sequence[float]) -> None:
        g = tuple(float(x) for x in grid)
        if len(g) != 2:
            raise ValueError(f"grid must be (lo, hi), got {grid!r}")
        self.max_increase = float(max_increase)
        self.at_K = float(at_K)
        self.grid = g
        msg = ("marks admit call-spread arbitrage on the bracket; plug may not be unique: "
               f"C(K, sigma(K)) increases by {self.max_increase:.4e} at K = {self.at_K:.10g} on "
               f"the grid [{g[0]:.10g}, {g[1]:.10g}] (refusal above MONOTONICITY_RTOL x L; "
               "ERRATA DO-06)")
        self._store(msg, max_increase=self.max_increase, at_K=self.at_K, grid=g)


_CLOCK_TEXT = MappingProxyType({
    "mismatch": "pricer T does not match the structure clock",
    "before_trade": "valuation before trade_date",
    "after_expiry": "after expiry",
    "missing": "no valuation or t_elapsed given: the clock is undefined",
    "conflict": "valuation and t_elapsed disagree",
    "no_time_value": "no time value: plug undefined",
    "invalid": "invalid clock input",
})


class ClockError(StructureError):
    """A clock failure (S3): ``kind`` in CLOCK_ERROR_KINDS, ``clock`` "dates" / "term_years" /
    None, ``values`` the numbers and instants involved (e.g. pricer_T, T_term, t_elapsed,
    valuation, trade_instant, expiry_instant)."""

    def __init__(self, *, kind: str, clock: str | None = None,
                 values: Mapping[str, Any] = EMPTY) -> None:
        if kind not in CLOCK_ERROR_KINDS:
            raise ValueError(f"kind must be one of {CLOCK_ERROR_KINDS}, got {kind!r}")
        if clock is not None and clock not in CLOCKS:
            raise ValueError(f"clock must be one of {CLOCKS} or None, got {clock!r}")
        self.kind = kind
        self.clock = clock
        self.values = _ro(values, "values")
        msg = _CLOCK_TEXT[kind]
        bits = [f"clock={clock}"] if clock else []
        if self.values:
            bits.append(_items(self.values))
        if bits:
            msg += " [" + "; ".join(bits) + "]"
        tol = f"(tolerance CLOCK_ATOL = {CLOCK_ATOL:g} years)" if kind in ("mismatch",
                                                                             "conflict") else ""
        if tol:
            msg += " " + tol
        self._store(msg, kind=kind, clock=clock, values=self.values)
