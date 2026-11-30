"""Merton (1973) "Theory of Rational Option Pricing": Figures 1-4 as plot data.

Purpose
    All four figures of the paper are schematic: labelled shapes and asymptotes with no numerical
    data (SPEC_MERTON_1973 §4). This module recomputes each one from dlab's own closed forms and
    engines at parameters of our own, recorded in every caption as chosen, as pure-numpy objects
    with a caption, a measure label and units. No number shown is typed in by hand.

API (Phase 5 interface contract §10)
    plot data (pure numpy; frozen, eq=False; caption, units and measure each):
    me73_figure1_data(*, K=100.0, r=0.05, sigma=0.30, taus=(0.25, 1.0, 5.0), S=None)
        -> Me73Figure1Data                                     (Figure 1; Eq. 21) [R-exact]
    me73_figure2_data(*, K=100.0, r=0.05, sigma=0.30, d=3.0, S=None)
        -> Me73Figure2Data                                     (Figure 2; Eq. 46) [R-exact]
    me73_figure3_data(*, K=100.0, r=0.05, sigma=0.30, taus=(1.0, 10.0), steps=500, S=None)
        -> Me73Figure3Data             (Figure 3; Eq. 52 [R-exact] + engine-dependent CRR curves)
    me73_figure4_data(*, K=100.0, r=0.05, sigma=0.30, b=0.7, S=None)
        -> Me73Figure4Data                                     (Figure 4; Eq. 57) [R-exact]
    figures (matplotlib through ``require_extra``, only inside these calls; save with
    ``dlab.viz.attribution.save_figure``): plot_me73_figure1 … plot_me73_figure4(d, *, ax=None)
    ``notebooks/merton1973.py`` writes the four figures to ``$DLAB_FIGURE_DIR`` or
    ``docs/figures/merton1973/``.

Equations (the paper's E is the strike, ``K`` here; q = 0; τ in years, ACT/365F)
    Eq. 21 (the Black-Scholes call): F(S, τ; E) = S N(d1) − E P(τ) N(d2), P(τ) = e^{−rτ},
        d1 = [ln(S/E) + (r + σ²/2)τ]/(σ√τ), d2 = d1 − σ√τ, for τ1 < τ2 < τ3 on S ∈ [0, 2.5E]
        (S = 0 is the limit F = 0).
    Bounding lines: τ = 0 gives the payoff max(S − E, 0) (also the floor of Theorem 1 / B3);
        τ = ∞ gives F = S (Theorem 3, which needs q = 0 and P(∞) = 0: ERRATA ME-17), the cap
        (B1); per τ the dashed floor max(S − E P(τ), 0) (B2 / Eq. 7). The paper's statements:
        floors ≤ F ≤ S, F convex in S, F increasing in τ (q = 0 ≤ r; for r < 0 the caption and
        diagnostics say the ordering is not guaranteed, cf. ERRATA BS-11).
    Figure 2, Eq. 46 (constant dollar dividend d, E > d/r by Eq. 13): W(S, ∞; E) =
        S·Q(γ+1, x) − (d/r)·Q(γ, x), x = 2d/(σ²S), γ = 2r/σ², Q = scipy gammaincc (ERRATA ME-01,
        ME-12; the Kummer form is banned). Lines: S (Theorem 3, d = 0), the asymptote S − d/r
        (dashed; intercept d/r) and S − E (intercept E); W(0⁺) = 0, W convex,
        W − (S − d/r) → 0 as S → ∞.
    Figure 3, Eq. 52 (r > 0): G(S, ∞; E) = (E − C*)(S/C*)^(−γ) for S > C*, E − S below,
        C* = γE/(1 + γ), γ = 2r/σ²; high contact G'(C*⁺) = −1. The finite-τ curves are CRR
        American puts (``dlab.models.binomial``): engine-dependent, not replicable from closed
        forms (SPEC_MERTON_1973 §4). Boundary markers are the engine's §7.4 keys
        (``boundary_at_valuation`` of a single-option run at S = E): S* at the earliest
        resolvable step, i.e. at τ − tau_gap. The put boundary lies above C* and falls toward
        it as τ grows, so C(τ_2) < C(τ_1) for τ_2 > τ_1 (raw CRR boundaries are monotone only
        within a step parity, §7.4; the markers differ by many node spacings).
    Figure 4, Eq. 57 (constant barrier bE, 0 < b ≤ 1): f(S) = S − bE·(S/(bE))^(−γ) for S > bE,
        0 at or below; concave (perpetual only, ERRATA ME-04), f ≥ max(S − E, 0), f < S.

Units
    S, E (``K``), d/r, warrant, put and barrier-call values and the lines: currency per share;
    d: currency per share per year. r: continuous decimal per year; σ: decimal per year^0.5;
    τ: years. Every object has a ``units`` entry for every numeric field.

Measure (contract §0.5)
    Merton-73 figure data are closed-form (and, in Figure 3, CRR) model values: measure "Q",
    copied from the pricing results (``dlab.greeks.bsm``, ``dlab.models.perpetuals``,
    ``barriers``, ``binomial``; the model_id is in ``diagnostics``). The lines and the S grid
    carry units only.

Parameters (SPEC_MERTON_1973 §4; owner question §14 #25)
    E 100, r 5%, σ 30% throughout; τ ∈ {0.25, 1, 5} and S ∈ [0, 250] (Figure 1); d 3 and
    S ∈ (0, 400] (Figure 2); τ ∈ {1, 10}, CRR 500 steps, S ∈ [0, 250] (Figure 3); b 0.7 and
    S ∈ [70, 400] (Figure 4): chosen (the paper's figures have no numbers); every caption says so.

Shared helpers
    Validation, sealing and grid helpers are the private ones of ``dlab.viz.bs1973`` (same
    package, same builder), so both paper modules refuse the same settings the same way.

Import rules (contract §10)
    The module level imports only the standard library, numpy and dlab (never matplotlib or
    pandas); matplotlib loads through ``require_extra`` inside the ``plot_*`` functions only, and
    ``dlab.models.perpetuals`` / ``barriers`` / ``binomial`` inside the data builders that use
    them; ``dlab/__init__`` never imports viz.

Sources: Phase 5 interface contract §10 (ME F1-F4 rows), §6.2, §6.3, §7.4, §0.3 M5-M8, §0.5;
    SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §4 Figures 1-4, §3.2 (B1-B4, B7), §3.7-§3.9,
    Theorem 1, Theorem 3, Eq. 13; specs/COMPONENT_CATALOG.md ME.C20 (the S = 0 gap is closed by
    the ``bsm`` S = 0 limit; F3 finite-τ curves from the CRR engine); ERRATA ME-01, ME-12
    (gammaincc, no Kummer), ME-04 (concavity is perpetual-only), ME-17 (Theorem 3 needs q = 0),
    ME-19 (b ≤ 1), ME-25 (no γ floor), BS-11 (maturity ordering needs q = 0 ≤ r), BS-21. Tags:
    Figures 1, 2, 4 and the Eq. 52 curve [R-exact] (exact formulas, chosen parameters,
    qualitative replication of schematic figures); Figure 3 finite-τ curves engine-dependent
    (CRR), boundary markers [X] (boundary diagnostics).

Limitations
    * q = 0 (the paper's setting); no dividend-yield argument (Figure 2's d is a dollar rate).
    * Settings are figure settings: NaN and ±inf raise instead of propagating; ``taus`` must be
      strictly increasing and > 0, S strictly increasing (≥ 0 for Figures 1 and 3, > 0 for
      Figures 2 and 4).
    * The τ = ∞ line of Figure 1 is drawn as the limit S (Theorem 3), not computed from a long
      maturity.
    * Figure 3's finite-τ curves cost one CRR solve per S point (the rollback is O(steps²); about
      10-30 ms at the default 500 steps, 35-90 ms at 1000 depending on load): the default
      101 points × 2 maturities take several seconds. The boundary markers are read at
      τ − tau_gap, not at τ (a CRR tree cannot resolve S*(τ) at step 0); ``boundary_delta`` is
      the engine's delta of a put started at S*, ≈ −1 only up to the node spacing.
    * Figures are static (no hover layer); every plotted number is in the data object.
"""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..greeks import bsm as _bsm
from .bs1973 import (
    EMPTY,
    _count,
    _hues,
    _maturities,
    _ordering_note,
    _plot_kit,
    _require_data,
    _scalar,
    _seal,
    _single_axes,
    _spot_grid,
    _vector,
    _years,
)

__all__ = [
    "Me73Figure1Data", "me73_figure1_data", "Me73Figure2Data", "me73_figure2_data",
    "Me73Figure3Data", "me73_figure3_data", "Me73Figure4Data", "me73_figure4_data",
    "plot_me73_figure1", "plot_me73_figure2", "plot_me73_figure3", "plot_me73_figure4",
]

#: default Figure 1 grid: S ∈ [0, 2.5E] with 1001 points (SPEC_MERTON_1973 §4: S ∈ [0, 2.5E])
_F1_S_MAX_OVER_K = 2.5
_F1_N_GRID = 1001
_PARAMS_NOTE = "chosen: the paper's figures are schematic and state no numbers"

_UNIT_PRICE = "currency per share"

_F1_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (stock price grid)",
    "taus": "years to expiry (ACT/365F): τ1 < τ2 < τ3",
    "warrant": f"{_UNIT_PRICE}: F(S, τ; E), Eq. 21 (European call, q = 0); row j = τ_j, "
               f"columns = S",
    "payoff": f"{_UNIT_PRICE}: τ = 0 curve max(S − E, 0) (also the floor B3)",
    "perpetual": f"{_UNIT_PRICE}: τ = ∞ curve S (Theorem 3, q = 0), also the cap B1",
    "floors": f"{_UNIT_PRICE}: max(S − E P(τ_j), 0), P(τ) = e^(−rτ); row j = τ_j",
    "discount_factors": "dimensionless: P(τ_j) = e^(−r τ_j) per maturity",
    "K": f"{_UNIT_PRICE}: exercise price E",
    "r": "continuous rate, decimal per year",
    "sigma": "Black-Scholes volatility, decimal per year^0.5",
    "q": "continuous dividend yield, decimal per year (0: the paper's Figure 1 setting)",
})


# --------------------------------------------------------------------------------------------- #
# Figure 1
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class Me73Figure1Data:
    """Merton (1973) Figure 1: rational warrant price vs stock price for several maturities.

    Grid arrays: ``S`` (n,); ``warrant`` and ``floors`` (m, n), row j = τ_j; ``payoff`` (τ = 0)
    and ``perpetual`` (τ = ∞, = S, the cap) (n,). Per maturity (m,): ``taus`` (increasing),
    ``discount_factors`` P(τ_j). ``K`` is the paper's exercise price E. ``curve_labels`` (one per
    τ) and ``series_labels`` (payoff, perpetual, floors, cap) are the legend texts. Measure "Q".
    Arrays and mappings are read-only; scalars are Python floats.
    """

    S: np.ndarray
    taus: np.ndarray
    warrant: np.ndarray
    payoff: np.ndarray
    perpetual: np.ndarray
    floors: np.ndarray
    discount_factors: np.ndarray
    K: float
    r: float
    sigma: float
    curve_labels: tuple[str, ...]
    series_labels: Mapping[str, str]
    caption: str
    q: float = 0.0
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _F1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("S", "taus", "warrant", "payoff", "perpetual", "floors", "discount_factors"),
              ("K", "r", "sigma", "q"))
        if self.S.ndim != 1 or self.taus.ndim != 1:
            raise ValueError("Me73Figure1Data.S and .taus must be one-dimensional")
        n, m = self.S.shape, self.taus.shape
        for name, shape in (("warrant", m + n), ("floors", m + n), ("payoff", n), ("perpetual", n),
                            ("discount_factors", m)):
            if getattr(self, name).shape != shape:
                raise ValueError(f"Me73Figure1Data.{name} must have shape {shape}, "
                                 f"got {getattr(self, name).shape}")
        object.__setattr__(self, "curve_labels", tuple(str(x) for x in self.curve_labels))
        if len(self.curve_labels) != m[0]:
            raise ValueError("Me73Figure1Data.curve_labels needs one label per maturity")
        object.__setattr__(self, "series_labels", MappingProxyType(
            {str(k): str(v) for k, v in self.series_labels.items()}))


def me73_figure1_data(*, K=100.0, r=0.05, sigma=0.30, taus=(0.25, 1.0, 5.0),
                      S=None) -> Me73Figure1Data:
    """Figure 1 plot data: Eq. 21 warrant values F(S, τ; E) with the paper's bounding lines.

    ``K`` is the exercise price E (> 0); ``taus`` are finite, > 0 and strictly increasing;
    ``S=None`` uses 1001 points on [0, 2.5E], otherwise a strictly increasing array of finite
    stock prices ≥ 0 (a scalar is one point). r is finite (r < 0 is allowed and flagged); σ > 0.
    Values come from ``dlab.greeks.bsm.price`` (q = 0). Raises ValueError naming the argument.
    """
    K = _scalar(K, "K", positive=True)
    r = _scalar(r, "r")
    sigma = _scalar(sigma, "sigma", positive=True)
    tau = _maturities(taus, "taus", increasing=True)
    grid, grid_note = _spot_grid(S, K, s_max_over_k=_F1_S_MAX_OVER_K, n=_F1_N_GRID)

    res = _bsm.price(grid[None, :], K, tau[:, None], r, sigma, 0.0, "call")
    warrant = np.asarray(res.price, dtype=np.float64).reshape(tau.size, grid.size)
    P = np.exp(-r * tau)
    floors = np.maximum(grid[None, :] - K * P[:, None], 0.0)
    payoff = np.maximum(grid - K, 0.0)
    ordering = _ordering_note(r, value="F", maturity="τ")

    curve_labels = tuple(f"τ{j + 1} = {_years(t)} y" for j, t in enumerate(tau))
    series_labels = {
        "payoff": "τ = 0: max(S − E, 0)",
        "perpetual": "τ = ∞: S (Theorem 3)",
        "floors": "max(S − E P(τ), 0) (dashed)",
        "cap": "S (upper bound)",
    }
    caption = (
        f"Merton (1973) Figure 1 (schematic; rational warrant price vs stock price): Eq. 21 "
        f"(Black-Scholes European call, q 0) F(S, τ; E) for τ "
        f"{', '.join(_years(t) for t in tau)} y "
        f"over S ∈ [{grid[0]:g}, {grid[-1]:g}] ({grid.size} points), E {K:g}, r {r:g}, σ {sigma:g} "
        f"({_PARAMS_NOTE}); τ = 0: max(S − E, 0); τ = ∞: S (Theorem 3, q = 0, ERRATA ME-17); "
        f"dashed floors max(S − E P(τ), 0) with P(τ) = e^(−rτ) = "
        f"{' / '.join(f'{p:.4f}' for p in P)}; cap S"
        + ("" if r >= 0.0 else f"; {ordering}"))
    diagnostics = {
        "engine": "dlab.greeks.bsm.price (q = 0)",
        "model_id": res.model_id,
        "parameters": _PARAMS_NOTE,
        "maturity_ordering": ordering,
        "s_grid": grid_note,
        "tag": "R-exact (exact formula, chosen parameters; schematic figure)",
    }
    return Me73Figure1Data(
        S=grid, taus=tau, warrant=warrant, payoff=payoff, perpetual=grid, floors=floors,
        discount_factors=P, K=K, r=r, sigma=sigma, curve_labels=curve_labels,
        series_labels=series_labels, caption=caption, measure=validate_measure(res.measure),
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Figure 2: perpetual warrant with a constant dollar dividend (Eq. 46)
# --------------------------------------------------------------------------------------------- #
_F2_N_GRID = 1000
_F2_S_MAX_OVER_K = 4.0

_F2_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (stock price grid, S > 0)",
    "warrant": f"{_UNIT_PRICE}: W(S, ∞; E), Eq. 46 (perpetual call, constant dividend d)",
    "line_S": f"{_UNIT_PRICE}: S (the d = 0 value, Theorem 3; the upper bound)",
    "asymptote": f"{_UNIT_PRICE}: S − d/r (the large-S asymptote of W; may be negative)",
    "exercise_line": f"{_UNIT_PRICE}: S − E (exercise value; may be negative)",
    "K": f"{_UNIT_PRICE}: exercise price E",
    "r": "continuous rate, decimal per year",
    "sigma": "Black-Scholes volatility, decimal per year^0.5",
    "d": f"{_UNIT_PRICE} per year: constant dollar dividend rate D = d",
    "d_over_r": f"{_UNIT_PRICE}: d/r, the asymptote's intercept on the S axis",
    "gamma_exponent": "dimensionless: γ = 2r/σ²",
    "asymptote_gap_at_max": f"{_UNIT_PRICE}: W(S_max) − (S_max − d/r) (→ 0 as S → ∞)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class Me73Figure2Data:
    """Merton (1973) Figure 2: the perpetual warrant with a constant dollar dividend (Eq. 46).

    Arrays (n,): ``S`` (> 0), ``warrant`` W(S, ∞; E), ``line_S`` (= S), ``asymptote`` (S − d/r),
    ``exercise_line`` (S − E). Scalars K (E), r, sigma, d, ``d_over_r`` and E are the two S-axis
    intercepts, ``gamma_exponent`` 2r/σ², ``asymptote_gap_at_max``. ``series_labels`` are the
    legend texts. Measure "Q". Arrays and mappings are read-only; scalars are Python floats.
    """

    S: np.ndarray
    warrant: np.ndarray
    line_S: np.ndarray
    asymptote: np.ndarray
    exercise_line: np.ndarray
    K: float
    r: float
    sigma: float
    d: float
    d_over_r: float
    gamma_exponent: float
    asymptote_gap_at_max: float
    series_labels: Mapping[str, str]
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _F2_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("S", "warrant", "line_S", "asymptote", "exercise_line"),
              ("K", "r", "sigma", "d", "d_over_r", "gamma_exponent", "asymptote_gap_at_max"))
        _one_d(self, ("S", "warrant", "line_S", "asymptote", "exercise_line"), "S")
        _labels(self)


def _one_d(obj: Any, names: tuple[str, ...], like: str) -> None:
    shape = getattr(obj, like).shape
    bad = [n for n in names if getattr(obj, n).ndim != 1 or getattr(obj, n).shape != shape]
    if bad:
        raise ValueError(f"{type(obj).__name__}: {bad} must be 1-D with the shape {shape} of "
                         f"{like}")


def _labels(obj: Any) -> None:
    object.__setattr__(obj, "series_labels", MappingProxyType(
        {str(k): str(v) for k, v in obj.series_labels.items()}))


def _positive_grid(S: Any, default: np.ndarray, note: str) -> tuple[np.ndarray, str]:
    """``None`` -> ``default``; else a strictly increasing 1-D array of finite prices > 0."""
    if S is None:
        return default, note
    a = _vector(S, "S")
    if not np.all(a > 0.0):
        raise ValueError(f"S must be > 0 (stock prices), got {a.tolist()}")
    if not np.all(np.diff(a) > 0.0):
        raise ValueError(f"S must be strictly increasing (a plot axis), got {a.tolist()}")
    return a, "caller"


def me73_figure2_data(*, K=100.0, r=0.05, sigma=0.30, d=3.0, S=None) -> Me73Figure2Data:
    """Figure 2 plot data: Eq. 46 W(S, ∞; E) with the lines S, S − d/r and S − E.

    ``K`` is the exercise price E; ``d`` the constant dollar dividend per year (finite > 0);
    r > 0 and σ > 0 finite; Eq. 13 needs E > d/r (no early exercise; otherwise ValueError naming
    ``d``: a numerical American engine is needed). ``S=None`` uses 1000 points on (0, 4E]
    (S_k = 4E·k/1000); otherwise a strictly increasing array of finite prices > 0. Values come from
    ``dlab.models.perpetuals.perpetual_call_constant_dividend`` (gammaincc form). Raises ValueError
    naming the argument.
    """
    K = _scalar(K, "K", positive=True)
    r = _scalar(r, "r", positive=True)
    sigma = _scalar(sigma, "sigma", positive=True)
    d = _scalar(d, "d", positive=True)
    if not K > d / r:
        raise ValueError(f"d: Eq. 46 needs E > d/r (Eq. 13: no early exercise), got E {K:g} and "
                         f"d/r = {d / r:g}; use a numerical American engine for this case")
    default = _F2_S_MAX_OVER_K * K * np.arange(1, _F2_N_GRID + 1) / _F2_N_GRID
    grid, grid_note = _positive_grid(
        S, default, f"default: {_F2_N_GRID} points on (0, {_F2_S_MAX_OVER_K:g}E]")
    from ..models import perpetuals as _perp

    res = _perp.perpetual_call_constant_dividend(grid, K, r, sigma, d)
    W = np.asarray(res.price, dtype=np.float64).reshape(grid.shape)
    dr = d / r
    gamma = 2.0 * r / (sigma * sigma)
    gap = float(W[-1] - (grid[-1] - dr))
    series_labels = {
        "warrant": "W(S, ∞; E), Eq. 46",
        "line_S": "S (d = 0, Theorem 3)",
        "asymptote": "S − d/r (asymptote)",
        "exercise_line": "S − E",
    }
    caption = (
        f"Merton (1973) Figure 2 (schematic; perpetual warrant with a constant dollar dividend): "
        f"Eq. 46 W(S, ∞; E) = S·Q(γ+1, x) − (d/r)·Q(γ, x), x = 2d/(σ²S), γ = 2r/σ² = {gamma:.4f} "
        f"(regularized upper incomplete gamma Q; ERRATA ME-01, ME-12: never the Kummer form) over "
        f"S ∈ [{grid[0]:g}, {grid[-1]:g}] ({grid.size} points), E {K:g}, d {d:g} per year, "
        f"r {r:g}, σ {sigma:g} ({_PARAMS_NOTE}); E > d/r (Eq. 13: no early exercise); W passes "
        f"through the origin, is convex, lies below S and above max(S − d/r, 0), and approaches "
        f"the dashed asymptote S − d/r (intercept d/r = {dr:g}): W({grid[-1]:g}) − "
        f"({grid[-1]:g} − {dr:g}) = {gap:.10f}; line S − E (intercept E = {K:g})")
    diagnostics = {
        "engine": "dlab.models.perpetuals.perpetual_call_constant_dividend (gammaincc form)",
        "model_id": res.model_id,
        "parameters": _PARAMS_NOTE,
        "s_grid": grid_note,
        "tag": "R-exact (Eq. 46; chosen parameters; schematic figure)",
    }
    return Me73Figure2Data(
        S=grid, warrant=W, line_S=grid, asymptote=grid - dr, exercise_line=grid - K, K=K, r=r,
        sigma=sigma, d=d, d_over_r=dr, gamma_exponent=gamma, asymptote_gap_at_max=gap,
        series_labels=series_labels, caption=caption, measure=validate_measure(res.measure),
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Figure 3: American put (Eq. 52 + CRR finite-τ curves with boundary markers)
# --------------------------------------------------------------------------------------------- #
_F3_N_GRID = 101
_F3_S_MAX_OVER_K = 2.5
_F3_STEPS = 500
_F3_FD_STEP = 1e-6

_F3_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (stock price grid)",
    "taus": "years to expiry (ACT/365F) of the finite-τ curves, increasing",
    "perpetual": f"{_UNIT_PRICE}: G(S, ∞; E), Eq. 52 (perpetual American put)",
    "finite": f"{_UNIT_PRICE}: CRR American put G(S, τ_j; E); row j = τ_j, columns = S",
    "intrinsic": f"{_UNIT_PRICE}: max(E − S, 0) (exercise value)",
    "C_star": f"{_UNIT_PRICE}: perpetual exercise boundary C* = γE/(1 + γ)",
    "gamma_exponent": "dimensionless: γ = 2r/σ²",
    "perpetual_slope_at_boundary": "dimensionless: ∂G/∂S at C* (continuation side), Eq. 52 delta",
    "perpetual_fd_slope": "dimensionless: one-sided difference [G(C*(1 + h)) − G(C*)]/(C* h), "
                          "h = 1e-6 (the high-contact check)",
    "boundary": f"{_UNIT_PRICE}: CRR exercise boundary S* at the earliest resolvable step, per τ",
    "boundary_tau": "years to expiry at which each S* is read (τ_j − tau_gap)",
    "boundary_tau_gap": "years: τ_j minus the τ of the step where S* is read",
    "boundary_step": "count: lattice step index of each S*",
    "boundary_spacing": f"{_UNIT_PRICE}: CRR node spacing 2·S*·σ·√Δt at that step",
    "boundary_value": f"{_UNIT_PRICE}: E − S* (value matching at the marker)",
    "boundary_delta": "dimensionless: CRR delta of a put started at S = S* (≈ −1: smooth pasting)",
    "K": f"{_UNIT_PRICE}: exercise price E",
    "r": "continuous rate, decimal per year",
    "sigma": "Black-Scholes volatility, decimal per year^0.5",
    "steps": "count: CRR lattice steps per curve",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class Me73Figure3Data:
    """Merton (1973) Figure 3: American put vs stock price (Eq. 52 and engine-dependent CRR curves).

    Arrays: ``S`` (n,); ``perpetual`` and ``intrinsic`` (n,); ``finite`` (m, n), row j = τ_j;
    per τ (m,): ``taus``, the boundary markers ``boundary``, ``boundary_tau``, ``boundary_tau_gap``,
    ``boundary_step`` (int), ``boundary_spacing``, ``boundary_value``, ``boundary_delta``.
    Scalars K (E), r, sigma, ``C_star``, ``gamma_exponent``, the perpetual slopes at C*;
    ``steps`` (int). ``curve_labels`` (one per τ) and ``series_labels`` are legend texts.
    ``diagnostics["boundary_curves"]`` holds the engine's per-step boundary curves. Measure "Q".
    """

    S: np.ndarray
    taus: np.ndarray
    perpetual: np.ndarray
    finite: np.ndarray
    intrinsic: np.ndarray
    boundary: np.ndarray
    boundary_tau: np.ndarray
    boundary_tau_gap: np.ndarray
    boundary_step: np.ndarray
    boundary_spacing: np.ndarray
    boundary_value: np.ndarray
    boundary_delta: np.ndarray
    C_star: float
    gamma_exponent: float
    perpetual_slope_at_boundary: float
    perpetual_fd_slope: float
    K: float
    r: float
    sigma: float
    steps: int
    curve_labels: tuple[str, ...]
    series_labels: Mapping[str, str]
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _F3_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("S", "taus", "perpetual", "finite", "intrinsic", "boundary", "boundary_tau",
                     "boundary_tau_gap", "boundary_spacing", "boundary_value", "boundary_delta"),
              ("C_star", "gamma_exponent", "perpetual_slope_at_boundary", "perpetual_fd_slope",
               "K", "r", "sigma"), ints=("steps",), int_arrays=("boundary_step",))
        _one_d(self, ("S", "perpetual", "intrinsic"), "S")
        _one_d(self, ("taus", "boundary", "boundary_tau", "boundary_tau_gap", "boundary_step",
                      "boundary_spacing", "boundary_value", "boundary_delta"), "taus")
        if self.finite.shape != self.taus.shape + self.S.shape:
            raise ValueError(f"Me73Figure3Data.finite must have shape "
                             f"{self.taus.shape + self.S.shape}, got {self.finite.shape}")
        object.__setattr__(self, "curve_labels", tuple(str(x) for x in self.curve_labels))
        if len(self.curve_labels) != self.taus.size:
            raise ValueError("Me73Figure3Data.curve_labels needs one label per τ")
        _labels(self)


def _boundary_marker(res: Any, tau: float) -> dict[str, Any]:
    """The §7.4 boundary keys of a single-option American CRR run (ValueError if absent)."""
    bv = res.diagnostics.get("boundary_at_valuation")
    curve = res.diagnostics.get("exercise_boundary_curve")
    if bv is None or curve is None:
        note = res.diagnostics.get("boundary_note", "no boundary diagnostics")
        raise ValueError(f"the CRR engine reports no exercise boundary at τ {tau:g} ({note}): "
                         f"Figure 3 needs an early-exercise region (r > 0)")
    step = int(bv["step"])
    return {
        "S_star": float(bv["S_star"]), "tau": float(bv["tau"]), "tau_gap": float(bv["tau_gap"]),
        "step": step, "spacing": float(np.asarray(curve["node_spacing"])[step]),
        "curve": {k: np.asarray(v) for k, v in curve.items()},
    }


def me73_figure3_data(*, K=100.0, r=0.05, sigma=0.30, taus=(1.0, 10.0), steps=_F3_STEPS,
                      S=None) -> Me73Figure3Data:
    """Figure 3 plot data: Eq. 52 perpetual put and CRR American puts at ``taus`` with markers.

    ``K`` is E; r > 0 (the perpetual put needs r > 0, M7) and σ > 0 finite; ``taus`` finite,
    > 0 and strictly increasing; ``steps`` an integer >= 10 (CRR steps per curve); ``S=None``
    uses 101 points on [0, 2.5E], otherwise a strictly increasing array of finite prices >= 0.
    The perpetual comes from ``dlab.models.perpetuals.perpetual_american_put`` and each finite-τ
    curve from ``dlab.models.binomial.price(style="american", steps=steps)`` (one scalar run at
    S = E per τ supplies the §7.4 boundary keys; the curves are engine-dependent and not
    replicable from closed forms). Raises ValueError naming the argument.
    """
    K = _scalar(K, "K", positive=True)
    r = _scalar(r, "r", positive=True)
    sigma = _scalar(sigma, "sigma", positive=True)
    tau = _maturities(taus, "taus", increasing=True)
    n = _count(steps, "steps", minimum=10)
    grid, grid_note = _spot_grid(S, K, s_max_over_k=_F3_S_MAX_OVER_K, n=_F3_N_GRID)
    from ..models import binomial as _binomial
    from ..models import perpetuals as _perp

    perp = _perp.perpetual_american_put(grid, K, r, sigma)
    G = np.asarray(perp.price, dtype=np.float64).reshape(grid.shape)
    C_star = float(_perp.perpetual_american_put(K, K, r, sigma).diagnostics["exercise_boundary"])
    at = _perp.perpetual_american_put(C_star, K, r, sigma, greeks=True)
    gamma = float(at.diagnostics["gamma_exponent"])
    slope = float(at.greeks.delta)
    h = _F3_FD_STEP
    G_up = float(_perp.perpetual_american_put(C_star * (1.0 + h), K, r, sigma).price)
    fd_slope = (G_up - float(at.price)) / (C_star * h)

    finite = np.empty((tau.size, grid.size))
    marks: list[dict[str, Any]] = []
    deltas = np.empty(tau.size)
    labels = {perp.measure}
    for j, t in enumerate(tau):
        res = _binomial.price(grid, K, float(t), r, sigma, 0.0, "put", style="american", steps=n)
        finite[j] = np.asarray(res.price, dtype=np.float64).reshape(grid.shape)
        one = _binomial.price(K, K, float(t), r, sigma, 0.0, "put", style="american", steps=n)
        m = _boundary_marker(one, float(t))
        marks.append(m)
        at_b = _binomial.price(m["S_star"], K, float(t), r, sigma, 0.0, "put", style="american",
                               steps=n, greeks=True)
        deltas[j] = float(at_b.greeks.delta)
        labels |= {res.measure, one.measure, at_b.measure}
    if len(labels) != 1:
        raise ValueError(f"the engines label their values differently: {sorted(labels)}")
    S_star = np.array([m["S_star"] for m in marks])
    curve_labels = tuple(f"τ = {_years(t)} y (CRR, {n} steps)" for t in tau)
    series_labels = {
        "perpetual": "τ = ∞: Eq. 52 (perpetual)",
        "intrinsic": "E − S (exercise value)",
        "C_star": "C* = γE/(1 + γ)",
        "boundary": "boundary S* (engine diagnostics)",
    }
    ordered = bool(np.all(np.diff(S_star) < 0.0))
    marker_text = "; ".join(
        f"S* {m['S_star']:.4f} at τ {m['tau']:.4g} (step {m['step']}, gap {m['tau_gap']:.3g}, node "
        f"spacing {m['spacing']:.3g})" for m in marks)
    caption = (
        f"Merton (1973) Figure 3 (schematic; American put vs stock price): the perpetual put "
        f"Eq. 52 G(S, ∞; E) = (E − C*)(S/C*)^(−γ), γ = 2r/σ² = {gamma:.6g}, tangent to E − S at "
        f"C* = γE/(1 + γ) = {C_star:.10f} (high contact: slope {slope:g} at C*); finite-τ curves "
        f"for τ {', '.join(_years(t) for t in tau)} y from the dlab CRR binomial American engine "
        f"(dlab.models.binomial.price, {n} steps): engine-dependent finite-τ curves (not "
        f"replicable from closed forms; SPEC_MERTON_1973 §4 Fig. 3); boundary markers from the "
        f"engine's boundary diagnostics at the earliest resolvable step of a run at S = E "
        f"(contract §7.4): {marker_text}"
        + ("; C(τ) falls toward C* as τ grows (C(τ_2) < C(τ_1)" if ordered
           else "; the boundary markers are not ordered in τ on this lattice (")
        + (", all markers above C*)" if bool(np.all(S_star > C_star))
           else ", a marker at or below C*: lattice nodes sit up to one node spacing below the "
                "boundary)")
        + f"; E {K:g}, r {r:g}, σ {sigma:g}, q 0 ({_PARAMS_NOTE}); S ∈ [{grid[0]:g}, "
        f"{grid[-1]:g}] ({grid.size} points)")
    diagnostics = {
        "engine": f"dlab.models.binomial.price(style='american', steps={n}) (CRR); "
                  f"dlab.models.perpetuals.perpetual_american_put (Eq. 52)",
        "model_id": perp.model_id,
        "parameters": _PARAMS_NOTE,
        "replicability": "engine-dependent finite-τ curves (not replicable from closed forms)",
        "boundary_source": "binomial diagnostics['boundary_at_valuation'] of a single-option run "
                           "at S = E (contract §7.4: the earliest finite-S* step; a CRR tree has "
                           "one node at step 0, so S*(τ) is read at τ − tau_gap)",
        "boundary_curves": tuple(m["curve"] for m in marks),
        "boundary_ordered": ordered,
        "s_grid": grid_note,
        "tag": "R-exact (Eq. 52) and engine-dependent CRR curves (schematic figure)",
    }
    return Me73Figure3Data(
        S=grid, taus=tau, perpetual=G, finite=finite, intrinsic=np.maximum(K - grid, 0.0),
        boundary=S_star, boundary_tau=np.array([m["tau"] for m in marks]),
        boundary_tau_gap=np.array([m["tau_gap"] for m in marks]),
        boundary_step=np.array([m["step"] for m in marks]),
        boundary_spacing=np.array([m["spacing"] for m in marks]), boundary_value=K - S_star,
        boundary_delta=deltas, C_star=C_star, gamma_exponent=gamma,
        perpetual_slope_at_boundary=slope, perpetual_fd_slope=fd_slope, K=K, r=r, sigma=sigma,
        steps=n, curve_labels=curve_labels, series_labels=series_labels, caption=caption,
        measure=validate_measure(perp.measure), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Figure 4: perpetual down-and-out call (Eq. 57)
# --------------------------------------------------------------------------------------------- #
_F4_N_GRID = 1001
_F4_S_MAX_OVER_K = 4.0

_F4_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (stock price grid on [bE, 4E], E inserted)",
    "down_and_out": f"{_UNIT_PRICE}: f(S) = S − bE·(S/(bE))^(−γ), Eq. 57",
    "line_S": f"{_UNIT_PRICE}: S (the standard perpetual call, Theorem 3)",
    "exercise_line": f"{_UNIT_PRICE}: S − E (exercise value; may be negative)",
    "barrier": f"{_UNIT_PRICE}: the constant barrier bE",
    "b": "dimensionless barrier fraction of the exercise price (0 < b <= 1)",
    "gamma_exponent": "dimensionless: γ = 2r/σ²",
    "value_at_K": f"{_UNIT_PRICE}: f(E)",
    "K": f"{_UNIT_PRICE}: exercise price E",
    "r": "continuous rate, decimal per year",
    "sigma": "Black-Scholes volatility, decimal per year^0.5",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class Me73Figure4Data:
    """Merton (1973) Figure 4: perpetual down-and-out call vs the standard call (Eq. 57).

    Arrays (n,): ``S`` (on [bE, 4E] with E inserted), ``down_and_out`` f(S), ``line_S`` (= S, the
    standard perpetual call), ``exercise_line`` (S − E). Scalars K (E), r, sigma, b, ``barrier``
    (bE), ``gamma_exponent``, ``value_at_K`` f(E). ``series_labels`` are legend texts. Measure
    "Q". Arrays and mappings are read-only; scalars are Python floats.
    """

    S: np.ndarray
    down_and_out: np.ndarray
    line_S: np.ndarray
    exercise_line: np.ndarray
    barrier: float
    b: float
    gamma_exponent: float
    value_at_K: float
    K: float
    r: float
    sigma: float
    series_labels: Mapping[str, str]
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _F4_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("S", "down_and_out", "line_S", "exercise_line"),
              ("barrier", "b", "gamma_exponent", "value_at_K", "K", "r", "sigma"))
        _one_d(self, ("S", "down_and_out", "line_S", "exercise_line"), "S")
        _labels(self)


def me73_figure4_data(*, K=100.0, r=0.05, sigma=0.30, b=0.7, S=None) -> Me73Figure4Data:
    """Figure 4 plot data: the Eq. 57 perpetual down-and-out call with the lines S and S − E.

    ``K`` is E; r > 0 and σ > 0 finite; ``b`` the barrier fraction in (0, 1] (the barrier is bE).
    ``S=None`` uses 1001 points on [bE, 4E] with E inserted exactly; otherwise a strictly
    increasing array of finite prices > 0 (points at or below bE are knocked out: f = 0). Values
    come from ``dlab.models.barriers.perpetual_down_and_out_call``. Raises ValueError naming the
    argument.
    """
    K = _scalar(K, "K", positive=True)
    r = _scalar(r, "r", positive=True)
    sigma = _scalar(sigma, "sigma", positive=True)
    b = _scalar(b, "b", positive=True)
    if b > 1.0:
        raise ValueError(f"b must lie in (0, 1] (the barrier bE at or below E; ERRATA ME-19), got "
                         f"{b!r}")
    lo = b * K
    default = np.union1d(np.linspace(lo, _F4_S_MAX_OVER_K * K, _F4_N_GRID), [K])
    grid, grid_note = _positive_grid(
        S, default, f"default: {_F4_N_GRID} points on [bE, {_F4_S_MAX_OVER_K:g}E] with E inserted")
    from ..models import barriers as _barriers

    res = _barriers.perpetual_down_and_out_call(grid, K, r, sigma, b=b)
    f = np.asarray(res.price, dtype=np.float64).reshape(grid.shape)
    at_K = float(_barriers.perpetual_down_and_out_call(K, K, r, sigma, b=b).price)
    gamma = 2.0 * r / (sigma * sigma)
    series_labels = {
        "down_and_out": "f(S), Eq. 57 (perpetual down-and-out call)",
        "line_S": "S (standard perpetual call)",
        "exercise_line": "S − E",
        "barrier": "barrier bE (knocked out: f = 0)",
    }
    caption = (
        f"Merton (1973) Figure 4 (schematic; down-and-out vs standard call): Eq. 57 perpetual "
        f"down-and-out call f(S) = S − bE·(S/(bE))^(−γ), γ = 2r/σ² = {gamma:.6g}, constant barrier "
        f"bE = {lo:g} (b {b:g}), over S ∈ [{grid[0]:g}, {grid[-1]:g}] ({grid.size} points), "
        f"E {K:g}, r {r:g}, σ {sigma:g}, q 0 ({_PARAMS_NOTE}); f starts at (bE, 0), is concave "
        f"(a perpetual-only property, ERRATA ME-04), stays above max(S − E, 0) and approaches the "
        f"standard perpetual call S from below (the knock-out discount); f(E) = {at_K:.12f}")
    diagnostics = {
        "engine": "dlab.models.barriers.perpetual_down_and_out_call",
        "model_id": res.model_id,
        "parameters": _PARAMS_NOTE,
        "s_grid": grid_note,
        "concavity": "perpetual Eq. 57 only; finite-τ Eq. 55 is not concave (ERRATA ME-04)",
        "tag": "R-exact (Eq. 57; chosen parameters; schematic figure)",
    }
    return Me73Figure4Data(
        S=grid, down_and_out=f, line_S=grid, exercise_line=grid - K, barrier=lo, b=b,
        gamma_exponent=gamma, value_at_K=at_K, K=K, r=r, sigma=sigma, series_labels=series_labels,
        caption=caption, measure=validate_measure(res.measure), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def plot_me73_figure1(d, *, ax=None):
    """Draw Figure 1: F(S, τ_j) for each τ (series slots in τ order), the τ = 0 payoff (secondary
    ink), the τ = ∞ line S (muted; also the cap) and the dashed floors max(S − E P(τ_j), 0) in
    each τ's hue. With ``ax=None`` a captioned figure is created. Returns the Figure."""
    _require_data(d, Me73Figure1Data, "me73_figure1_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.curve_labels), "maturities")
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.8, d.caption)
        ax.plot(d.S, d.perpetual, color=INK["muted"], lw=1.0, zorder=1, gid="line:perpetual",
                label=d.series_labels["perpetual"])
        ax.plot(d.S, d.payoff, color=INK["secondary"], lw=1.0, zorder=1, gid="line:payoff",
                label=d.series_labels["payoff"])
        for j in range(len(d.curve_labels)):
            ax.plot(d.S, d.floors[j], color=hues[j], lw=0.9, ls=(0, (4, 3)), zorder=2,
                    gid=f"line:floor:{j}", label=d.series_labels["floors"] if j == 0 else None)
        for j, label in enumerate(d.curve_labels):
            ax.plot(d.S, d.warrant[j], color=hues[j], lw=2.0, zorder=3, gid=f"line:warrant:{j}",
                    label=label)
        ax.axvline(d.K, color=INK["grid"], lw=1.0, zorder=0)
        ax.annotate(f"E = {d.K:g}", xy=(d.K, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(3, -4), textcoords="offset points", va="top", fontsize=7.5,
                    color=INK["muted"])
        ax.set_xlim(float(d.S[0]), float(d.S[-1]))
        ax.set_ylim(0.0, 1.08 * float(np.max(d.warrant)))
        ax.set_xlabel("stock price S")
        ax.set_ylabel("warrant value F (per share)")
        ax.set_title("Merton (1973) Figure 1: rational warrant price vs stock price", loc="left")
        ax.legend(loc="upper left")
    return fig


def _intercept(ax: Any, x: float, text: str, gid: str, ink: Mapping[str, str]) -> None:
    ax.plot([x], [0.0], "o", color=ink["secondary"], ms=6, mec=ink["surface"], mew=1.2,
            zorder=4, gid=gid, clip_on=False)
    ax.annotate(text, xy=(x, 0.0), xytext=(4, 6), textcoords="offset points", fontsize=7.5,
                color=ink["secondary"], gid=f"label:{gid}", parse_math=False, zorder=6,
                bbox={"boxstyle": "round,pad=0.15", "fc": ink["surface"], "ec": "none"})


def plot_me73_figure2(d, *, ax=None):
    """Draw Figure 2: W(S, ∞; E) (slot 1), the line S (muted), the dashed asymptote S − d/r and
    the line S − E (secondary ink), with the intercepts d/r and E marked. Returns the Figure."""
    _require_data(d, Me73Figure2Data, "me73_figure2_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.8, d.caption)
        ax.plot(d.S, d.line_S, color=INK["muted"], lw=1.0, zorder=1, gid="line:S",
                label=d.series_labels["line_S"])
        ax.plot(d.S, d.asymptote, color=INK["secondary"], lw=1.0, ls=(0, (4, 3)), zorder=1,
                gid="line:asymptote", label=d.series_labels["asymptote"])
        ax.plot(d.S, d.exercise_line, color=INK["secondary"], lw=1.0, zorder=1,
                gid="line:exercise", label=d.series_labels["exercise_line"])
        ax.plot(d.S, d.warrant, color=PALETTE[0], lw=2.0, zorder=3, gid="line:warrant",
                label=d.series_labels["warrant"])
        _intercept(ax, d.d_over_r, f"d/r = {d.d_over_r:g}", "point:d_over_r", INK)
        _intercept(ax, d.K, f"E = {d.K:g}", "point:E", INK)
        ax.set_xlim(0.0, float(d.S[-1]))
        ax.set_ylim(0.0, float(d.S[-1]))
        ax.set_xlabel("stock price S")
        ax.set_ylabel("warrant value W (per share)")
        ax.set_title("Merton (1973) Figure 2: perpetual warrant, constant dollar dividend",
                     loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_me73_figure3(d, *, ax=None):
    """Draw Figure 3: the CRR American puts for each τ and the Eq. 52 perpetual (series slots in
    τ order, perpetual last), the exercise value E − S (secondary ink), C* and the engine's
    boundary markers on each curve. Returns the Figure."""
    _require_data(d, Me73Figure3Data, "me73_figure3_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    m = len(d.curve_labels)
    hues = _hues(PALETTE, m + 1, "curves (τ values plus the perpetual)")
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.8, d.caption)
        ax.plot(d.S, d.intrinsic, color=INK["secondary"], lw=1.0, zorder=1, gid="line:intrinsic",
                label=d.series_labels["intrinsic"])
        for j, label in enumerate(d.curve_labels):
            ax.plot(d.S, d.finite[j], color=hues[j], lw=2.0, zorder=3, gid=f"line:finite:{j}",
                    label=label)
            ax.plot([d.boundary[j]], [d.boundary_value[j]], "o", color=hues[j], ms=7,
                    mec=INK["surface"], mew=1.4, zorder=5, gid=f"point:boundary:{j}")
            ax.annotate(f"S* {d.boundary[j]:.2f} (τ {d.boundary_tau[j]:.3g})",
                        xy=(d.boundary[j], d.boundary_value[j]), xytext=(8, 4 + 12 * j),
                        textcoords="offset points", fontsize=7.5, color=INK["secondary"],
                        gid=f"label:boundary:{j}", parse_math=False)
        ax.plot(d.S, d.perpetual, color=hues[m], lw=2.0, zorder=3, gid="line:perpetual",
                label=d.series_labels["perpetual"])
        ax.plot([d.C_star], [d.K - d.C_star], "o", color=hues[m], ms=7, mec=INK["surface"],
                mew=1.4, zorder=5, gid="point:C_star")
        ax.annotate(f"C* = {d.C_star:.4f}", xy=(d.C_star, d.K - d.C_star), xytext=(-8, -14),
                    textcoords="offset points", ha="right", fontsize=7.5,
                    color=INK["secondary"], gid="label:C_star", parse_math=False)
        ax.set_xlim(float(d.S[0]), float(d.S[-1]))
        ax.set_ylim(0.0, 1.05 * d.K)
        ax.set_xlabel("stock price S")
        ax.set_ylabel("American put value G (per share)")
        ax.set_title("Merton (1973) Figure 3: American put vs stock price", loc="left")
        ax.legend(loc="upper right")
    return fig


def plot_me73_figure4(d, *, ax=None):
    """Draw Figure 4: the Eq. 57 perpetual down-and-out call (slot 1), the standard perpetual
    call S (muted) and S − E (secondary ink), with the barrier point (bE, 0) marked. Returns the
    Figure."""
    _require_data(d, Me73Figure4Data, "me73_figure4_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.8, d.caption)
        ax.plot(d.S, d.line_S, color=INK["muted"], lw=1.0, zorder=1, gid="line:S",
                label=d.series_labels["line_S"])
        ax.plot(d.S, d.exercise_line, color=INK["secondary"], lw=1.0, zorder=1,
                gid="line:exercise", label=d.series_labels["exercise_line"])
        ax.plot(d.S, d.down_and_out, color=PALETTE[0], lw=2.0, zorder=3, gid="line:down_and_out",
                label=d.series_labels["down_and_out"])
        _intercept(ax, d.barrier, f"bE = {d.barrier:g}", "point:barrier", INK)
        ax.set_xlim(0.0, float(d.S[-1]))
        ax.set_ylim(0.0, float(d.S[-1]))
        ax.set_xlabel("stock price S")
        ax.set_ylabel("call value f (per share)")
        ax.set_title("Merton (1973) Figure 4: down-and-out vs standard call", loc="left")
        ax.legend(loc="upper left")
    return fig
