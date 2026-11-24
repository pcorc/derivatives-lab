"""The SPEC_GREEK_PNL infographic: fixture mirror, reproduction, Taylor accuracy table and A11 inference.

Purpose
    The source infographic prints per-option Greeks of a long-100-call position (Figure F1) and four
    panels of portfolio arithmetic (F2). This module keeps the printed values verbatim
    (``INFOGRAPHIC_F1``, mirroring ``data/fixtures/greek_pnl_infographic.json``), reproduces every
    number of SPEC §9.4 through dlab's own display and Taylor layers (``reproduce_infographic``),
    regenerates the corrected §9.6 Taylor accuracy table (``taylor_accuracy_table``) and provides the
    A11 diagnostic that backs Black-Scholes parameters out of quoted display Greeks to catch unit
    mistakes (``infer_bs_parameters``). It never produces production Greeks.

API
    INFOGRAPHIC_F1            read-only mirror of the printed F1 fields (MappingProxyType; lists -> tuples)
    INFERRED_SIGMA, INFERRED_TAU   GP-05 step 1 parameters, computed from the fixture via from_display
    reproduce_infographic(conventions=ConventionSet()) -> InfographicTable
    taylor_accuracy_table(moves=((1,0),(1,.01),(5,.01),(-10,0),(-10,.05)), *, N=100,
                          dt=1/DAYS_PER_YEAR) -> TaylorAccuracyTable
    infer_bs_parameters(display, *, rel_tol=0.05, delta_tol=0.01) -> ParameterInference

Equations
    Reading of the printed numbers (findings F-2, F-3, F-4; ERRATA GP-05, GP-06, GV-09): multiplier 1,
    vega per vol point (raw ν = 0.15 / 0.01 = 15 per 1.00 σ), theta per calendar day (raw Θ = −0.08 ×
    365 = −29.2 per year). Route: printed per-option display values -> ``DisplayGreeks(quantity=1,
    multiplier=1, conventions)`` -> ``from_display`` (raw Greeks) -> portfolio display via
    ``to_display(quantity=100, multiplier=1)``; every P&L row is a ``taylor_terms`` Level A component
    or total on the raw Greeks with ΔS = $1, Δσ = one vol point (0.01), Δt = one calendar day
    (1/DAYS_PER_YEAR), N = 100. The display route of the combined fixture (delta_units × $1 +
    ½ gamma_units × $1² + display vega × Δσ in display vol units + display theta × Δt in display
    periods) is a separate row; it uses the same Δσ and Δt (one calendar day, contract L1), sized
    in display units through ``to_display``: 1 vp and 1 day under the default conventions, 252/365
    of a trading session under time_basis 252, 0.01 under vol_point 1.0. Both routes therefore agree
    under every ConventionSet (``InfographicTable.routes_agree``; e.g. 60.476712 under 252), and a
    non-default reading is flagged against the expected 58 in both rows. The unit text of the
    printed vega / theta rows follows the conventions' reading.
    GP-05 step 1 (r = q = 0, S = K): Θ = −½σ²S²Γ and ν = S²στΓ, so
        σ = √(−2Θ_raw / (S²Γ)),   τ = ν_raw / (S²σΓ)      -> σ = √0.292 = 0.540370, τ = 0.138794 y.
    GP-06 joint solve of Γ and ν (r = q = 0, S = K): with x = σ√τ, d1 = x/2 and SΓ = φ(x/2)/x, whose
    left side decreases strictly in x > 0 (unique root, brentq); y = ν/(S²Γ) = στ, then σ = x²/y,
    τ = y²/x²  -> σ = 0.525317, τ = 0.142771 y; implied Δ = N(x/2) = 0.53953.
    §9.6 table: full = N[V(S+ΔS, σ+Δσ, τ−Δt) − V(S, σ, τ)] (``dlab.greeks.bsm``), Level A / B totals
    from ``taylor_terms`` and "A + vanna + volga" = Level A + the vanna and volga components (GP-08).

Units
    Display rows carry ``dlab.greeks.units`` unit text (currency per vol point, per day, underlying
    units); P&L rows are currency (N applied); raw rows use ``dlab.core.result.GREEK_UNITS``; σ is a
    decimal per year^½, τ in years (ACT/365F). Display scaling happens only in ``dlab.greeks.units``.

Measure
    Every result is labelled "Q" with the note "inferred BS (display input)": the printed Greeks are
    read as Black-Scholes (risk-neutral) sensitivities; nothing here is a traded quote or a P number.

Sources: Phase 3 interface contract §9.6, §10, §6; SPEC_GREEK_PNL_ATTRIBUTION §4.1, §4.2 (F-1..F-5),
    §4.7, §6 A10, A11, §9.4, §9.6; specs/COMPONENT_CATALOG.md GP.C15, GP.C16; IMPLEMENTATION_PLAN.md §4
    Phase 3, §8; ERRATA GP-05, GP-06, GP-07, GP-08, GP-20, GP-22, GP-23, GV-09. Tags: the
    reproduction is a paper replication [R-exact arithmetic]; A11 is a heuristic diagnostic [H].

Limitations
    * The printed Greeks are stylized and jointly inconsistent under Black-Scholes (§4.7): Δ = 0.50 is
      incompatible with Γ, ν, Θ at any (σ, τ) with r = q = 0 (GP-23). The inferred parameters are
      illustrative display inputs, not market parameters; σ and τ from step 1 and from the joint
      solve differ by about 3%.
    * ``infer_bs_parameters`` assumes S = K = display.spot and r = q = 0 (stated on the result) and
      takes one option's display Greeks (quantity = multiplier = 1, scalar values only). Its
      ``theta_basis`` test uses a 10% band and its consistency flags the caller's tolerances; with 1-2
      significant figures in the inputs they are indications, not proofs.
    * ``taylor_accuracy_table`` is at the inferred parameters only (S = K = 100, r = q = 0, call).
    * The fixture lives at the repository root (``data/fixtures``), which is not packaged; the
      package mirror is the runtime source and a test keeps the two equal.
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Iterator, Mapping

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

from ..core.daycount import DAYS_PER_YEAR
from ..core.result import GREEK_UNITS, GreekVector, validate_measure
from ..greeks import bsm as _bsm
from ..greeks.units import ConventionSet, DisplayGreeks, from_display, to_display
from .taylor import taylor_terms

__all__ = [
    "INFOGRAPHIC_F1", "INFERRED_SIGMA", "INFERRED_TAU", "ONE_VOL_POINT", "ONE_DAY",
    "InfographicRow", "InfographicTable", "reproduce_infographic",
    "TaylorAccuracyTable", "taylor_accuracy_table",
    "ParameterInference", "infer_bs_parameters",
]

_MEASURE = "Q"
_NOTE = "inferred BS (display input)"
_TAGS = ("OBSERVED", "INFERRED", "PROPOSED")


# --------------------------------------------------------------------------------------------- #
# the fixture (verbatim mirror of data/fixtures/greek_pnl_infographic.json)
# --------------------------------------------------------------------------------------------- #
def _freeze(x: Any) -> Any:
    if isinstance(x, dict):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, list):
        return tuple(_freeze(v) for v in x)
    return x


#: the printed F1 fields, verbatim (SPEC §4.1; OBSERVED) plus the reading used here (INFERRED)
INFOGRAPHIC_F1: Mapping[str, Any] = _freeze({
    "id": "greek_pnl_infographic_F1",
    "source": "SPEC_GREEK_PNL_ATTRIBUTION.md §4.1 Figure F1 (OBSERVED, verbatim)",
    "position": "Long 100 Call Options", "quantity": 100, "right": "call", "strike": 100, "spot": 100,
    "delta": 0.50, "gamma": 0.02, "vega": 0.15, "theta": -0.08, "footnote": "(Greeks are per option)",
    "not_printed": ["time to expiry", "implied volatility", "interest rate", "dividend yield",
                    "contract multiplier", "units of vega and theta"],
    "reading": {"multiplier": 1, "vega": "per vol point (F-2)", "theta": "per calendar day (F-3; GP-05, GP-06)",
                "tag": "INFERRED"},
})

#: the infographic's moves: one vol point of σ ("σ up 0.01 (1 pp)", F2) and one calendar day
ONE_VOL_POINT: float = 0.01
ONE_DAY: float = 1.0 / DAYS_PER_YEAR


def _per_option_display(conventions: ConventionSet) -> DisplayGreeks:
    """The printed per-option Greeks as display values (quantity 1, the fixture's multiplier)."""
    f = INFOGRAPHIC_F1
    values = {"delta_units": f["delta"], "gamma_units": f["gamma"], "vega": f["vega"], "theta": f["theta"]}
    return DisplayGreeks(values, spot=float(f["spot"]), quantity=1.0,
                         multiplier=float(f["reading"]["multiplier"]), conventions=conventions)


def _closed_form(S: float, gamma: float, theta: float, vega: float) -> tuple[float, float, list[str]]:
    """GP-05 step 1: σ = √(−2Θ/(S²Γ)), τ = ν/(S²σΓ) (NaN plus a warning when unreachable)."""
    warnings: list[str] = []
    if not (math.isfinite(gamma) and gamma > 0):
        warnings.append(f"gamma = {gamma!r} is not > 0: no Black-Scholes (σ, τ) (closed form)")
        return math.nan, math.nan, warnings
    s2 = -2.0 * theta / (S * S * gamma)
    if not (math.isfinite(s2) and s2 > 0):
        warnings.append(f"raw theta = {theta!r} is not < 0: σ² = −2Θ/(S²Γ) has no positive root "
                        "(closed form)")
        return math.nan, math.nan, warnings
    sigma = math.sqrt(s2)
    tau = vega / (S * S * sigma * gamma)
    if not (math.isfinite(tau) and tau > 0):
        warnings.append(f"raw vega = {vega!r} is not > 0: τ = ν/(S²σΓ) is not positive (closed form)")
        return sigma, math.nan, warnings
    return sigma, tau, warnings


_F1_RAW = from_display(_per_option_display(ConventionSet()))
#: GP-05 step 1 σ = √(−2Θ_raw/(S²Γ)) from the fixture (= √0.292 = 0.540370243444252)
INFERRED_SIGMA: float
#: GP-05 step 1 τ = ν_raw/(S²σΓ) from the fixture (= 0.075/σ = 0.138793726912051 years)
INFERRED_TAU: float
INFERRED_SIGMA, INFERRED_TAU, _ = _closed_form(float(INFOGRAPHIC_F1["spot"]), float(_F1_RAW.gamma),
                                               float(_F1_RAW.theta), float(_F1_RAW.vega))


# --------------------------------------------------------------------------------------------- #
# reproduce_infographic
# --------------------------------------------------------------------------------------------- #
_MATCH_RTOL = 1e-12


@dataclass(frozen=True)
class InfographicRow:
    """One reproduced number: computed ``value`` against the SPEC §9.4 ``expected`` value."""

    key: str
    label: str
    value: float
    expected: float
    tag: str
    unit: str
    formula: str

    def __post_init__(self) -> None:
        if self.tag not in _TAGS:
            raise ValueError(f"tag must be one of {_TAGS}, got {self.tag!r}")

    @property
    def matches(self) -> bool:
        """value ≈ expected at rel 1e-12 (ERRATA GP-07 / GP-20: never exact equality)."""
        return bool(math.isclose(self.value, self.expected, rel_tol=_MATCH_RTOL, abs_tol=1e-300))


@dataclass(frozen=True)
class InfographicTable:
    """Every SPEC §9.4 number reproduced through dlab's display and Taylor layers.

    ``rows`` in display order; ``get(key)`` / ``table[key]`` return a row; ``mismatches`` lists the
    keys whose value does not match the expected value; ``moves`` are the moves used (ΔS, Δσ, Δt, N);
    ``units`` maps every row key to its unit text. Labelled "Q" (``note``: inferred BS, display input).
    """

    rows: tuple[InfographicRow, ...]
    conventions: ConventionSet
    moves: Mapping[str, float]
    measure: str = _MEASURE
    note: str = _NOTE
    units: Mapping[str, str] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "rows", tuple(self.rows))
        object.__setattr__(self, "measure", validate_measure(self.measure))
        keys = [r.key for r in self.rows]
        if len(keys) != len(set(keys)):
            raise ValueError("InfographicTable row keys must be unique")
        object.__setattr__(self, "moves", MappingProxyType(dict(self.moves)))
        object.__setattr__(self, "units", MappingProxyType({r.key: r.unit for r in self.rows}))

    def get(self, key: str, default: Any = None) -> InfographicRow | Any:
        for r in self.rows:
            if r.key == key:
                return r
        return default

    def __getitem__(self, key: str) -> InfographicRow:
        row = self.get(key)
        if row is None:
            raise KeyError(key)
        return row

    def keys(self) -> tuple[str, ...]:
        return tuple(r.key for r in self.rows)

    def __iter__(self) -> Iterator[InfographicRow]:
        return iter(self.rows)

    def __len__(self) -> int:
        return len(self.rows)

    @property
    def mismatches(self) -> tuple[str, ...]:
        return tuple(r.key for r in self.rows if not r.matches)

    @property
    def routes_agree(self) -> bool | None:
        """Raw route (``taylor_terms``) and display route of the combined fixture agree (rel 1e-12).

        Both use Δt = one calendar day and Δσ = one vol point, so they agree under every
        ConventionSet; False would mean an inconsistency in the display layer. None when either
        row is absent.
        """
        a, b = self.get("pnl_combined_raw"), self.get("pnl_combined_display")
        if a is None or b is None:
            return None
        return bool(math.isclose(a.value, b.value, rel_tol=_MATCH_RTOL, abs_tol=1e-300))

    def to_text(self) -> str:
        """A plain-text table (key, value, expected, match, tag, unit)."""
        head = (f"Infographic reproduction ({self.note}; measure {self.measure}; time_basis "
                f"{self.conventions.time_basis}, vol_point {self.conventions.vol_point:g})")
        lines = [head, f"{'key':<24}{'value':>22}{'expected':>12}  ok   {'tag':<9} unit"]
        for r in self.rows:
            lines.append(f"{r.key:<24}{r.value:>22.15g}{r.expected:>12.6g}  {'yes' if r.matches else 'NO ':<4} "
                         f"{r.tag:<9} {r.unit}")
        if self.mismatches:
            lines.append(f"MISMATCHES: {', '.join(self.mismatches)}")
        if self.routes_agree is not None:
            lines.append(f"raw and display routes agree: {'yes' if self.routes_agree else 'NO'}")
        return "\n".join(lines)

    def __str__(self) -> str:
        return self.to_text()


def reproduce_infographic(conventions: ConventionSet = ConventionSet()) -> InfographicTable:
    """Reproduce every SPEC §9.4 number (contract §10 keys) under ``conventions`` (default: D5).

    ``conventions`` states how the printed per-option display Greeks are read (vega per vol point,
    theta per calendar day by default). Under ``ConventionSet(time_basis=252)`` the printed theta is
    read per trading session, raw theta becomes −20.16/yr and the mismatch is flagged (both combined
    rows then give 60.476712: the display route charges theta for 252/365 of a session, the length
    of the one calendar day Δt of the raw route).
    """
    if not isinstance(conventions, ConventionSet):
        raise ValueError(f"conventions must be a ConventionSet, got {type(conventions).__name__}")
    f = INFOGRAPHIC_F1
    S = float(f["spot"])
    n = float(f["quantity"])
    M = float(f["reading"]["multiplier"])
    N = n * M
    per_option = _per_option_display(conventions)
    raw = from_display(per_option)
    port = to_display(raw, spot=S, quantity=n, multiplier=M, conventions=conventions)
    dS = 1.0                                     # the infographic's "$1" spot move
    up = taylor_terms(raw, dS=dS, dsigma=0.0, dt=0.0, N=N, level="A")
    down = taylor_terms(raw, dS=-dS, dsigma=0.0, dt=0.0, N=N, level="A")
    vup = taylor_terms(raw, dS=0.0, dsigma=ONE_VOL_POINT, dt=0.0, N=N, level="A")
    vdown = taylor_terms(raw, dS=0.0, dsigma=-ONE_VOL_POINT, dt=0.0, N=N, level="A")
    comb = taylor_terms(raw, dS=dS, dsigma=ONE_VOL_POINT, dt=ONE_DAY, N=N, level="A")
    # The display route uses the same moves as the raw route (Δσ = one vol point, Δt = one calendar
    # day, ACT/365F: contract L1), expressed in the display's own units through dlab.greeks.units:
    # one display vol unit is `vol_point` of σ and one display period is 1/time_basis years.
    vol_units, periods = _display_moves(S, conventions)
    display_combined = (port["delta_units"] * dS + 0.5 * port["gamma_units"] * dS * dS
                        + port["vega"] * vol_units + port["theta"] * periods)
    read_vega = per_option.unit("vega").rsplit(": ", 1)[0]     # "currency per +1 vol point (...)"
    read_theta = per_option.unit("theta").rsplit(": ", 1)[0]   # "currency per calendar day (1/365 year)"
    theta_reading = read_theta.replace("currency ", "", 1).split(" (")[0]   # "per calendar day"
    cur = "currency (N applied)"
    pos = f"position N = n·M = {n:g} × {M:g}"
    rows = [
        InfographicRow("printed_delta", "printed per-option delta (F1)", float(f["delta"]), 0.50, "OBSERVED",
                       "dV/dS per option", "INFOGRAPHIC_F1['delta']"),
        InfographicRow("printed_gamma", "printed per-option gamma (F1)", float(f["gamma"]), 0.02, "OBSERVED",
                       "d2V/dS2 per option", "INFOGRAPHIC_F1['gamma']"),
        InfographicRow("printed_vega", "printed per-option vega (F1; unit not printed)", float(f["vega"]), 0.15,
                       "OBSERVED", f"display vega per option (unit not printed; read as {read_vega}; F-2)",
                       "INFOGRAPHIC_F1['vega']"),
        InfographicRow("printed_theta", "printed per-option theta (F1; unit not printed)", float(f["theta"]),
                       -0.08, "OBSERVED",
                       f"display theta per option (unit not printed; read as {read_theta}; F-3)",
                       "INFOGRAPHIC_F1['theta']"),
        InfographicRow("portfolio_delta", "portfolio delta 100 × 0.50 (F2)", float(port["delta_units"]), 50.0,
                       "OBSERVED", port.unit("delta_units"), f"to_display(quantity=100).delta_units; {pos}"),
        InfographicRow("pnl_delta_up", "P&L, S +$1, delta only (F2)", float(up.components["delta"]), 50.0,
                       "OBSERVED", cur, "taylor_terms Level A delta component N·Δ·ΔS, ΔS = +1"),
        InfographicRow("pnl_delta_down", "P&L, S −$1, delta only (F2)", float(down.components["delta"]), -50.0,
                       "OBSERVED", cur, "taylor_terms Level A delta component N·Δ·ΔS, ΔS = −1"),
        InfographicRow("new_delta_up", "new delta after S +$1 (F2)", float(raw.delta + raw.gamma * dS), 0.52,
                       "OBSERVED", "dV/dS per option", "Δ + Γ·ΔS, ΔS = +1 (raw Greeks via from_display)"),
        InfographicRow("new_delta_down", "new delta after S −$1 (F-5, not printed)",
                       float(raw.delta - raw.gamma * dS), 0.48, "INFERRED", "dV/dS per option",
                       "Δ + Γ·ΔS, ΔS = −1 (raw Greeks via from_display)"),
        InfographicRow("new_portfolio_delta", "new portfolio delta 100 × 0.52 (F2)",
                       float(port["delta_units"] + port["gamma_units"] * dS), 52.0, "OBSERVED",
                       port.unit("delta_units"), "delta_units + gamma_units·ΔS, ΔS = +1"),
        InfographicRow("portfolio_vega", "portfolio vega 100 × 0.15 (F2)", float(port["vega"]), 15.0,
                       "OBSERVED", port.unit("vega"), f"to_display(quantity=100).vega; {pos}"),
        InfographicRow("pnl_vega_up", "P&L, σ +1 vol point (F2)", float(vup.components["vega"]), 15.0,
                       "OBSERVED", cur, "taylor_terms Level A vega component N·ν·Δσ, Δσ = +0.01"),
        InfographicRow("pnl_vega_down", "P&L, σ −1 vol point (F2)", float(vdown.components["vega"]), -15.0,
                       "OBSERVED", cur, "taylor_terms Level A vega component N·ν·Δσ, Δσ = −0.01"),
        InfographicRow("portfolio_theta", "portfolio theta 100 × (−0.08) (F2)", float(port["theta"]), -8.0,
                       "OBSERVED", port.unit("theta"), f"to_display(quantity=100).theta; {pos}"),
        InfographicRow("pnl_delta_gamma_up", "P&L, S +$1, delta + gamma (F-1)", float(up.total), 51.0,
                       "INFERRED", cur, "taylor_terms Level A total, ΔS = +1, Δσ = Δt = 0"),
        InfographicRow("pnl_delta_gamma_down", "P&L, S −$1, delta + gamma (F-1)", float(down.total), -49.0,
                       "INFERRED", cur, "taylor_terms Level A total, ΔS = −1, Δσ = Δt = 0"),
        InfographicRow("pnl_combined_raw", "combined fixture ΔS +$1, Δσ +1 vp, Δt 1 day (raw route)",
                       float(comb.total), 58.0, "PROPOSED", cur,
                       "taylor_terms Level A total on raw Greeks, ΔS = 1, Δσ = 0.01, Δt = 1/365 y"),
        InfographicRow("pnl_combined_display", "combined fixture (display route)", float(display_combined),
                       58.0, "PROPOSED", cur,
                       "delta_units×$1 + ½·gamma_units×$1² + vega(display)×Δσ in display vol units "
                       f"({vol_units:.6g}) + theta(display)×Δt in display periods ({periods:.6g}; Δt = "
                       "1 calendar day, as in the raw route)"),
        InfographicRow("raw_vega_per_option", "raw vega per option implied by the panel (F-2)", float(raw.vega),
                       15.0, "INFERRED", GREEK_UNITS["vega"], "from_display: printed vega / vol_point"),
        InfographicRow("raw_theta_per_option", f"raw theta per option (F-3; printed theta read {theta_reading})",
                       float(raw.theta), -29.2, "INFERRED", GREEK_UNITS["theta"],
                       "from_display: printed theta × time_basis"),
    ]
    return InfographicTable(tuple(rows), conventions,
                            {"dS": dS, "dsigma": ONE_VOL_POINT, "dt": ONE_DAY, "N": N,
                             "dsigma_display_units": vol_units, "dt_display_periods": periods})


def _display_moves(S: float, conventions: ConventionSet) -> tuple[float, float]:
    """(Δσ, Δt) of the infographic in display units: Δσ = ONE_VOL_POINT in display vol units and
    Δt = ONE_DAY in display periods. The size of one display unit comes from ``to_display`` of a
    unit raw vega / theta (the only display-scaling path): both are 1 under the default
    conventions; Δt is 252/365 of a trading session under time_basis 252 and Δσ is 0.01 under
    vol_point 1.0."""
    unit = to_display(GreekVector(vega=1.0, theta=1.0), spot=S, conventions=conventions)
    return ONE_VOL_POINT / float(unit["vega"]), ONE_DAY / float(unit["theta"])


# --------------------------------------------------------------------------------------------- #
# taylor_accuracy_table (§9.6 corrected)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TaylorAccuracyTable:
    """Full revaluation vs Taylor Levels at the inferred infographic parameters (SPEC §9.6, GP-08).

    Arrays (m,) over the moves: ``full``, ``level_a``, ``a_vanna_volga`` (Level A + vanna + volga,
    the spec's mislabelled "Level B" column), ``level_b`` (true Level B, with charm); residuals are
    ``full`` minus each. Currency, N applied. Call, S = K = 100, r = q = 0. Iterating yields the four
    arrays in that order, so ``full, a, avv, b = taylor_accuracy_table()`` also works.
    """

    dS: np.ndarray
    dsigma: np.ndarray
    dt: float
    N: float
    sigma: float
    tau: float
    full: np.ndarray
    level_a: np.ndarray
    a_vanna_volga: np.ndarray
    level_b: np.ndarray
    measure: str
    units: Mapping[str, str]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))

    def __iter__(self) -> Iterator[np.ndarray]:
        """Unpack as ``full, level_a, a_vanna_volga, level_b = taylor_accuracy_table()``."""
        return iter((self.full, self.level_a, self.a_vanna_volga, self.level_b))

    @property
    def residual_a(self) -> np.ndarray:
        return self.full - self.level_a

    @property
    def residual_a_vanna_volga(self) -> np.ndarray:
        return self.full - self.a_vanna_volga

    @property
    def residual_b(self) -> np.ndarray:
        return self.full - self.level_b


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _finite_scalar(x: Any, name: str) -> float:
    """A finite real 0-d number (int / float / numpy scalar / 0-d array); anything else raises."""
    if _is_bool(x) or isinstance(x, (str, bytes)) or x is None:
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    try:
        a = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real number, got {x!r}") from None
    if a.ndim != 0 or a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be a finite real scalar (0-d), got {x!r}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {x!r}")
    return v


def _move_pairs(moves: Any) -> np.ndarray:
    """(m, 2) float array of finite (ΔS, Δσ) pairs; strings, None, booleans and ragged input raise."""
    bad = "moves must be a non-empty sequence of (dS, dsigma) pairs of finite real numbers"
    if moves is None or isinstance(moves, (str, bytes)):
        raise ValueError(f"{bad}, got {moves!r}")
    try:
        obj = np.asarray(moves, dtype=object)
    except (TypeError, ValueError):
        raise ValueError(f"{bad}, got {moves!r}") from None
    if obj.ndim != 2 or obj.shape[1] != 2 or obj.shape[0] < 1:
        raise ValueError(f"{bad}, got shape {obj.shape}")
    for x in obj.ravel():
        if x is None or _is_bool(x) or isinstance(x, (str, bytes)) or np.ndim(x) != 0:
            raise ValueError(f"{bad}, got the element {x!r}")
    try:
        mv = np.asarray(obj.tolist(), dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{bad}, got {moves!r}") from None
    if not np.all(np.isfinite(mv)):
        raise ValueError(f"{bad}: moves must be finite")
    return mv


def taylor_accuracy_table(moves=((1.0, 0.0), (1.0, 0.01), (5.0, 0.01), (-10.0, 0.0), (-10.0, 0.05)), *,
                          N: float = 100.0, dt: float = 1.0 / DAYS_PER_YEAR) -> TaylorAccuracyTable:
    """The corrected §9.6 table at ``INFERRED_SIGMA`` / ``INFERRED_TAU`` (``greeks.bsm`` + ``taylor_terms``).

    ``moves`` is a sequence of (ΔS in currency, Δσ decimal) pairs of finite real numbers; ``dt`` in
    calendar years (default one day); ``N`` units; ``N`` and ``dt`` are finite real scalars. Strings,
    None, booleans, arrays for ``N`` / ``dt`` and non-finite values raise ValueError naming the
    argument. Goldens: contract §6 / ERRATA GP-08 clarification.
    """
    mv = _move_pairs(moves)
    N, dt = _finite_scalar(N, "N"), _finite_scalar(dt, "dt")
    S = K = float(INFOGRAPHIC_F1["spot"])
    sigma, tau = INFERRED_SIGMA, INFERRED_TAU
    if not (0.0 <= dt <= tau):
        raise ValueError(f"dt must be in [0, tau = {tau:.6g}] years, got {dt!r}")
    dS, dsig = mv[:, 0].copy(), mv[:, 1].copy()
    g0 = _bsm.greeks(S, K, tau, 0.0, sigma, 0.0, "call", order=2)
    v0 = _bsm.price(S, K, tau, 0.0, sigma, 0.0, "call").price
    v1 = _bsm.price(S + dS, K, tau - dt, 0.0, sigma + dsig, 0.0, "call").price
    full = N * (np.asarray(v1, dtype=float) - v0)
    a = taylor_terms(g0, dS=dS, dsigma=dsig, dt=dt, N=N, level="A")
    b = taylor_terms(g0, dS=dS, dsigma=dsig, dt=dt, N=N, level="B")
    avv = a.total + b.components["vanna"] + b.components["volga"]
    cur = "currency (N applied)"
    units = {"full": cur + "; N·[V(S+ΔS, σ+Δσ, τ−Δt) − V(S, σ, τ)]", "level_a": cur, "a_vanna_volga": cur,
             "level_b": cur, "residual_a": cur + "; full − level_a",
             "residual_a_vanna_volga": cur + "; full − a_vanna_volga", "residual_b": cur + "; full − level_b",
             "dS": "currency per unit of underlying", "dsigma": "decimal vol (0.01 = 1 vol point)",
             "dt": "calendar years (ACT/365F)", "N": "units of the underlying", "sigma": "decimal per year^½",
             "tau": "years"}
    return TaylorAccuracyTable(dS, dsig, dt, N, sigma, tau, full, np.asarray(a.total, dtype=float),
                               np.asarray(avv, dtype=float), np.asarray(b.total, dtype=float), _MEASURE, units)


# --------------------------------------------------------------------------------------------- #
# A11 parameter inference
# --------------------------------------------------------------------------------------------- #
_GP23_NOTE = "Δ = 0.5 at the money needs r = −σ²/2 with q = 0; via q it gives e^{−qτ}/2 ≈ 0.490 (GP-23)"
_PREMISES = "S = K = display.spot, r = q = 0 (Black-Scholes; one option, quantity = multiplier = 1)"
_THETA_BAND = 0.10


@dataclass(frozen=True)
class ParameterInference:
    """A11 diagnostic: Black-Scholes (σ, τ) backed out of one option's display Greeks (GP-05, GP-06).

    Closed form (step 1) and joint solve pairs, implied deltas N(σ√τ/2) for both against the quoted
    delta, BS theta at the joint parameters per calendar day and per trading day, step-1 (σ, τ) read
    under the 365 and 252 display bases, and the flags ``sigma_tau_consistent`` (both relative gaps ≤
    rel_tol), ``theta_basis`` ("calendar" | "trading" | "neither", 10% band) and
    ``delta_consistent`` (|Δ_implied(joint) − Δ_quoted| ≤ delta_tol; None without a quoted delta or
    with a NaN one).
    Diagnostic only: never a source of production Greeks.
    """

    spot: float
    sigma_closed_form: float
    tau_closed_form: float
    sigma_joint: float
    tau_joint: float
    delta_implied_closed_form: float
    delta_implied_joint: float
    delta_quoted: float | None
    theta_per_calendar_day: float
    theta_per_trading_day: float
    sigma_step1: Mapping[int, float]
    tau_step1: Mapping[int, float]
    sigma_tau_consistent: bool
    theta_basis: str
    delta_consistent: bool | None
    rel_tol: float
    delta_tol: float
    premises: str
    note_gp23: str
    note: str
    measure: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        object.__setattr__(self, "measure", validate_measure(self.measure))
        if self.theta_basis not in ("calendar", "trading", "neither"):
            raise ValueError(f"theta_basis must be calendar / trading / neither, got {self.theta_basis!r}")
        for name in ("sigma_step1", "tau_step1", "units", "diagnostics"):
            object.__setattr__(self, name, MappingProxyType(dict(getattr(self, name))))


def _joint_solve(S: float, gamma: float, vega: float) -> tuple[float, float, float, list[str]]:
    """GP-06: x = σ√τ solves φ(x/2)/x = SΓ (unique: the left side decreases strictly); y = ν/(S²Γ)."""
    warnings: list[str] = []
    target = S * gamma
    if not (math.isfinite(target) and target > 0):
        warnings.append(f"gamma = {gamma!r} is not > 0: no joint (σ, τ) solution")
        return math.nan, math.nan, math.nan, warnings
    y = vega / (S * S * gamma)
    if not (math.isfinite(y) and y > 0):
        warnings.append(f"raw vega = {vega!r} is not > 0: no joint (σ, τ) solution")
        return math.nan, math.nan, math.nan, warnings

    def f(x: float) -> float:
        return math.exp(-0.125 * x * x) / (math.sqrt(2.0 * math.pi) * x) - target

    lo, hi = 1.0, 1.0
    for _ in range(2000):
        if f(lo) > 0:
            break
        lo *= 0.5
    for _ in range(2000):
        if f(hi) < 0:
            break
        hi *= 2.0
    if not (f(lo) > 0 > f(hi)):                         # pragma: no cover - f spans (+inf, -target)
        warnings.append("joint solve: no sign change found")
        return math.nan, math.nan, math.nan, warnings
    x = brentq(f, lo, hi, xtol=1e-300, rtol=4.0 * np.finfo(float).eps, maxiter=500)
    return x * x / y, y * y / (x * x), x, warnings


def _implied_delta(sigma: float, tau: float) -> float:
    return float(ndtr(0.5 * sigma * math.sqrt(tau))) if math.isfinite(sigma) and math.isfinite(tau) else math.nan


def _rel_gap(a: float, b: float) -> float:
    return abs(a - b) / abs(b) if math.isfinite(a) and math.isfinite(b) and b != 0 else math.nan


def infer_bs_parameters(display: DisplayGreeks, *, rel_tol: float = 0.05,
                        delta_tol: float = 0.01) -> ParameterInference:
    """Back out Black-Scholes (σ, τ) from one option's display Greeks (SPEC §4.7, §6 A11; GP-05/06).

    ``display`` holds per-option display Greeks (quantity = multiplier = 1); keys ``gamma_units``,
    ``vega`` and ``theta`` are required, ``delta_units`` is optional. Raw values come only through
    ``from_display`` (the display object's own conventions state the units). Premises: S = K =
    display.spot, r = q = 0. Unreachable inputs (Γ ≤ 0, Θ ≥ 0, ν ≤ 0) give NaN parameters, False
    flags and a warning in ``diagnostics["warnings"]``. A missing (NaN) spot raises ValueError (the
    premise needs it); a NaN quoted delta is treated as absent (``delta_consistent`` None, with a
    warning).
    """
    if not isinstance(display, DisplayGreeks):
        raise ValueError(f"display must be a DisplayGreeks (per-option display Greeks), got {type(display).__name__}")
    for name, tol, lo_ok in (("rel_tol", rel_tol, False), ("delta_tol", delta_tol, True)):
        if isinstance(tol, (bool, np.bool_)) or not isinstance(tol, (int, float, np.integer, np.floating)) \
                or not math.isfinite(tol) or tol < 0 or (tol == 0 and not lo_ok):
            raise ValueError(f"{name} must be a finite number {'>=' if lo_ok else '>'} 0, got {tol!r}")
    for name in ("quantity", "multiplier"):
        v = getattr(display, name)
        if np.ndim(v) != 0 or float(v) != 1.0:
            raise ValueError(f"infer_bs_parameters needs per-option display Greeks: {name} must be 1, got {v!r}")
    for key in ("gamma_units", "vega", "theta"):
        if key not in display:
            raise ValueError(f"display Greeks must contain {key!r} (required keys: gamma_units, vega, theta)")
    if np.ndim(display.spot) != 0 or any(np.ndim(v) != 0 for v in display.values.values()):
        raise ValueError("infer_bs_parameters takes one option: spot and every display value must be scalar")
    if display.vega_kind != "sigma":
        raise ValueError(f"infer_bs_parameters infers Black-Scholes parameters; vega_kind must be 'sigma', "
                         f"got {display.vega_kind!r}")
    S = float(display.spot)
    if not (math.isfinite(S) and S > 0):
        raise ValueError(f"display.spot is {display.spot!r} (missing): infer_bs_parameters needs the spot "
                         "(premise S = K = display.spot); a missing input is never defaulted")
    raw = from_display(display)
    gamma, vega, theta = float(raw.gamma), float(raw.vega), float(raw.theta)
    warnings: list[str] = []
    sig_cf, tau_cf, w = _closed_form(S, gamma, theta, vega)
    warnings += w
    sig_j, tau_j, x_j, w = _joint_solve(S, gamma, vega)
    warnings += w
    d_cf = _implied_delta(sig_cf, tau_cf)
    d_j = _implied_delta(sig_j, tau_j)
    d_quoted = None if raw.delta is None else float(raw.delta)

    # BS theta at the joint parameters, displayed per calendar day and per trading session
    th_raw = float(_bsm.greeks(S, S, tau_j if math.isfinite(tau_j) else math.nan, 0.0,
                               sig_j if math.isfinite(sig_j) else math.nan).theta)
    th_disp = {}
    for basis in (365, 252):
        conv = dataclasses.replace(display.conventions, time_basis=basis)
        th_disp[basis] = float(to_display(GreekVector(theta=th_raw), spot=S, conventions=conv)["theta"])

    # step 1 with the printed theta read under each display basis
    sig_b, tau_b = {}, {}
    for basis in (365, 252):
        conv = dataclasses.replace(display.conventions, time_basis=basis)
        rb = from_display(DisplayGreeks(dict(display.values), spot=S, quantity=1.0, multiplier=1.0,
                                        conventions=conv, vega_kind=display.vega_kind))
        sig_b[basis], tau_b[basis], _ = _closed_form(S, float(rb.gamma), float(rb.theta), float(rb.vega))

    gap_s, gap_t = _rel_gap(sig_cf, sig_j), _rel_gap(tau_cf, tau_j)
    consistent = bool(math.isfinite(gap_s) and math.isfinite(gap_t) and gap_s <= rel_tol and gap_t <= rel_tol)
    printed_theta = float(display["theta"])
    theta_gaps = {"calendar": _rel_gap(printed_theta, th_disp[365]),
                  "trading": _rel_gap(printed_theta, th_disp[252])}
    within = {k: v for k, v in theta_gaps.items() if math.isfinite(v) and v <= _THETA_BAND}
    theta_basis = min(within, key=within.get) if within else "neither"
    if d_quoted is None:
        delta_ok = None
    elif not math.isfinite(d_quoted):
        delta_ok = None                         # a NaN quote is a missing quote, like an absent one
        warnings.append("quoted delta_units is NaN (missing): delta_consistent is not assessed (None)")
    else:
        delta_ok = bool(math.isfinite(d_j) and abs(d_j - d_quoted) <= delta_tol)

    units = {
        "spot": "currency per unit of underlying (S = K premise)",
        "sigma_closed_form": "decimal vol per year^½ (GP-05 step 1)", "tau_closed_form": "years (GP-05 step 1)",
        "sigma_joint": "decimal vol per year^½ (GP-06 joint solve of Γ and ν)",
        "tau_joint": "years (GP-06 joint solve)",
        "delta_implied_closed_form": "dV/dS per option, N(σ√τ/2) at the step-1 parameters",
        "delta_implied_joint": "dV/dS per option, N(σ√τ/2) at the joint parameters",
        "delta_quoted": "dV/dS per option (from display delta_units)",
        "theta_per_calendar_day": "currency per calendar day per option (BS theta at the joint parameters)",
        "theta_per_trading_day": "currency per trading session per option (BS theta at the joint parameters)",
        "sigma_step1": "decimal vol per year^½, keyed by display time_basis (365, 252)",
        "tau_step1": "years, keyed by display time_basis (365, 252)",
        "sigma_tau_consistent": "bool: both relative gaps step-1 vs joint <= rel_tol",
        "theta_basis": f"'calendar' | 'trading' | 'neither' (printed theta within {_THETA_BAND:.0%})",
        "delta_consistent": "bool | None: |Δ_implied(joint) − Δ_quoted| <= delta_tol",
        "rel_tol": "relative (dimensionless)", "delta_tol": "absolute delta",
    }
    diagnostics = {"warnings": tuple(warnings), "x_joint": x_j, "gap_sigma": gap_s, "gap_tau": gap_t,
                   "theta_gaps": dict(theta_gaps), "raw_greeks": {"gamma": gamma, "vega": vega, "theta": theta,
                                                                    "delta": d_quoted},
                   "conventions": display.conventions}
    return ParameterInference(
        spot=S, sigma_closed_form=sig_cf, tau_closed_form=tau_cf, sigma_joint=sig_j, tau_joint=tau_j,
        delta_implied_closed_form=d_cf, delta_implied_joint=d_j, delta_quoted=d_quoted,
        theta_per_calendar_day=th_disp[365], theta_per_trading_day=th_disp[252],
        sigma_step1=sig_b, tau_step1=tau_b, sigma_tau_consistent=consistent, theta_basis=theta_basis,
        delta_consistent=delta_ok, rel_tol=float(rel_tol), delta_tol=float(delta_tol), premises=_PREMISES,
        note_gp23=_GP23_NOTE, note=_NOTE, measure=_MEASURE, units=units, diagnostics=diagnostics)
