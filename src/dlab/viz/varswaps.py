"""Variance swaps: Figures 1-5 of SPEC_variance_swaps §4 as plot data.

Purpose
    SPEC_variance_swaps §4 proposes five figures that regenerate from module code alone (catalog
    VS.C16). This module computes their data from ``dlab.varswaps`` (and, in part B,
    ``dlab.measures`` and ``dlab.greeks.bsm``) as pure-numpy objects with a caption stating every
    parameter, a measure label and units. No number shown is typed in by hand. Figure 5 (the
    Jensen gap under Heston) was added in Phase 7 from ``dlab.varswaps.convexity``.

API (Phase 5 interface contract §10)
    plot data (pure numpy; frozen, eq=False; caption, units and measure each):
    vs_payoff_data(*, strike_vol_pts=20.0, notional_vega=100_000.0, vol_grid=None) -> VsPayoffData
                                                                   (Figure 1: payoff convexity) [M]
    vs_strip_weights_data(*, S=100.0, T=0.5, r=0.0, q=0.0, sigma=0.2, strikes=None)
        -> VsStripWeightsData            (Figure 2: strip weights, dollar gamma, VS-11 aggregate)
    vs_gamma_pnl_data(*, sigma_reals=(0.15, 0.2, 0.25), sigma_implied=0.2, mu=0.0, r=0.0, q=0.0,
                      n_paths=20_000, seed=DEFAULT_SEED, S0=100.0, K=100.0, T=0.25, n_steps=252)
        -> VsGammaPnLData                         (Figure 3: hedge P&L histograms + E[acc] lines)
    vs_replication_error_data(*, n_grid=(12, 52, 252, 2520), dK_grid=(5, 2.5, 1, .5, .25),
                              n_paths=2_000, sigma=0.2, T=1.0, mu=0.0, seed=DEFAULT_SEED, S=100.0,
                              strip_T=0.5, r=0.05, q=0.02, strike_range=(50.0, 200.0))
        -> VsReplicationErrorData          (Figure 4: log-contract rms vs Δt, strip error vs ΔK)
    figures (matplotlib through ``require_extra``, only inside these calls; save with
    ``dlab.viz.attribution.save_figure``): plot_vs_payoff(d, *, ax=None),
    plot_vs_strip_weights(d), plot_vs_gamma_pnl(d, *, ax=None), plot_vs_replication_error(d).
    ``notebooks/variance_swaps.py`` writes F1-F4 to ``$DLAB_FIGURE_DIR`` or
    ``docs/figures/variance_swaps/`` and prints the worked example.
    Figure 5 (Phase 7 interface contract §10.1):
    vs_jensen_gap_data(*, kappa=2.0, theta=0.04, v0=0.04, T=1.0, xi=None, atm_iv=True)
        -> VsJensenGapData           (K_var, exact K_vol, Brockhaus-Long K_vol vs ξ; ρ = 0 ATM IV)
    plot_vs_jensen_gap(data, *, ax=None, path=None); ``notebooks/variance_swaps.py`` writes
    ``vs_f5_jensen_gap.png``.

Equations
    Figure 1 (contract units: K and σ_R in vol pts, K² in var pts = vol pts²):
        N_var = N_vega / (2K)                         (currency per var pt; spec §3.2, claim VS1)
        payoff  = N_var (σ_R² − K²)                   (the exact expiry payoff, uncapped)
        tangent = N_vega (σ_R − K)                    (its first-order Taylor line at σ_R = K)
        gap     = N_var (σ_R − K)² = payoff − tangent (≥ 0 for a long, = 0 only at K; claim VS2)
        Each series is the corresponding ``dlab.varswaps.notional`` kernel (never re-implemented).
    Figure 2 (decimal units; synthetic flat-vol Black-Scholes chain priced by ``greeks.bsm``):
        weights w_i = ΔK_i/K_i² with the CBOE spacing ΔK_i of ``dlab.measures`` (ERRATA VS-03);
        contributions (2/T)ΔK_i Q(K_i)/(K_i² DF) and σ²_MF from ``measures.mfiv_from_prices``
        (never re-implemented); dollar gamma ΓS² = e^{−qT}φ(d1)S/(σ√T), homogeneous of degree 1
        in (S, K), so its ATM value is ∝ K (not flat); the aggregate
        ∫Γ(S; K)S²/K² dK = e^{−rT} for every S and q (ERRATA VS-11 and its Phase 5
        clarification), computed by quadrature over ln K and as Σ_i Γ(S; K_i)S²/K_i²·ΔK_i.
    Figure 3: ``varswaps.option_hedge_sim`` per σ_real (long call, BS delta at σ_I, the P3 ledger);
        per-step accumulator ½Γ_I S²[R² − σ_I²Δt]; E[acc] is ``varswaps.expected_accumulator``
        (exact, ERRATA VS-15 clarification) and its continuous limit
        ½∫e^{r(T−t)}E[Γ_I S²](σ_r² − σ_I²)dt (ERRATA VS-06).
    Figure 4: replicated = (2/T)[Σ ΔS_i/S_i − ln(S_T/S_0)] (``varswaps.log_contract_replication``
        on ``models.paths.simulate_paths``); per step x ~ N((μ − σ²/2)Δt, σ²Δt) iid, so the exact
        rms of a sum of n iid terms over T is √(n·Var(g)/T² + (n·E[g]/T − c)²) with
        g = 2(e^x − 1 − x) − x², c = 0 (vs the discrete RV, O(Δt)) or g = 2(e^x − 1 − x),
        c = σ² (vs σ², O(√Δt)) (ERRATA VS-07), by 96-node Gauss-Hermite with a cancellation-free
        Taylor tail; strip error σ²_MF − σ² of a flat chain on arange(lo, hi, ΔK): O(ΔK²),
        biased high (ERRATA VS-03, VS-14), with the strip's Richardson estimate (HP-20).
    Figure 5: X = (1/T)∫v dt under the Heston (CIR) variance; K_var = 100 √(E X), K_vol = 100 E√X
        (exact, by the CIR Laplace transform: ``varswaps.convexity.vol_swap_strike``), Brockhaus-Long
        K_var − Var(σ_R²)/(8 K_var³) with the exact Var X [H] (VS-08); gap K_var − K_vol ≥ 0 (Jensen,
        VS-19), ≈ c ξ² as ξ → 0 (VS-24); ATM IV of the ρ = 0 Heston call ≈ K_vol (Carr-Lee, VS-10).

Units
    Figure 1: vol_grid and the strike in vol pts; strike_var_pts in var pts; notional_vega
    currency per vol pt; notional_variance currency per var pt; payoff, tangent, gap currency
    (texts from ``dlab.varswaps.conventions.UNITS``). Figures 2-4 are in decimal units (variance
    per year, currency per share): no contract-unit conversion happens here. Every object has a
    ``units`` entry for every numeric field.

Measures (contract §0.5: VS figure data carry their source's labels)
    Figure 1: "Q-model-free" (a contractual expiry payoff profile over hypothetical realized
    vols, the conventions §4 label of the P4 contractual payoff). Figure 2 is mixed
    (``measures``): strip weights, chain prices and dollar gamma "Q" (Black-Scholes), the
    contributions and σ²_MF the MFIV label ("Q-model-free"). Figure 3: "P" (the hedge simulation
    runs on physical paths; the hedge Greeks are Q, ``diagnostics["greeks_measure"]``). Figure 4
    is mixed: the replication fields carry the paths' label ("P", chosen drift μ), the strip
    fields the MFIV labels ("Q-model-free"; the truncation estimate "Q-model:bs_flat_edge").
    Figure 5: "Q-model:heston" on every value field (``measures``; model-dependent strikes).

Parameters (owner question §14 #25)
    K 20 vol pts and N_vega 100,000 (F1, G05); S 100, T 0.5, σ 0.2, r = q = 0 (F2, G31); S0 = K
    = 100, T 0.25, σ_I 0.2, n 252, μ = r = q = 0 (F3, the contract §5.2 hedging market); σ 0.2,
    T 1, μ 0 (F4 replication, G30) and S 100, T 0.5, r 5%, q 2% on [50, 200) (F4 strip, G11 /
    G13): all chosen; the captions say so, and F3 records μ, r, q in ``diagnostics["chosen"]``.

Import rules (contract §10)
    The module level imports only the standard library, numpy, scipy and dlab (never matplotlib
    or pandas); ``dlab.measures``, ``dlab.models.paths`` and ``dlab.varswaps.hedging_sim`` load
    inside the builders that use them; ``dlab/__init__`` never imports viz. Validation, sealing
    and plot helpers are the private ones of ``dlab.viz.bs1973`` (same package, same builder).

Sources: Phase 5 interface contract §10 (VS F1-F4 rows), §3.1-§3.2, §4.2, §4.6, §5.1-§5.2, §0.5,
    §0.3 V5, V6, V8, V13, V14; SPEC_variance_swaps §4 Figures 1-4, §3.2-§3.5, §8 Phase 4;
    specs/COMPONENT_CATALOG.md VS.C16; ERRATA VS-03, VS-06, VS-07, VS-11 (with the Phase 5
    clarification: aggregate = e^{−rT}), VS-14, VS-15 (clarification: exact E[acc]), HP-20; Phase 7
    interface contract §10.1-§10.2 (F5), ERRATA VS-08, VS-10, VS-19, VS-24, HP-03 (F5);
    verified spec claims VS1, VS2, VS14. Tag [M] (contract math and the replication / hedging
    harnesses; the spec's figures are proposals, not paper figures); the exact rms line is
    derived (VS-07).

Limitations
    * Figure 1 is uncapped (a capped swap's payoff is flat beyond the cap, (2.5K)² var pts by
      default; V13). The default grid ends at 2.5K vol pts.
    * Settings are figure settings: NaN and ±inf raise; a strike below 1 vol pt raises (the V8
      transposed-units guard of the kernels); the notional must be non-zero; grids must be
      strictly increasing. The default F1 grid inserts K exactly; caller grids are used as given.
    * Figure 2's chain is synthetic flat vol (no smile); the discrete aggregate on a finite strike
      grid misses e^{−rT} by the wing truncation (≈ 3e-7 at S = 2·S0 on the default [0.2S, 4S]
      grid; ≤ 4.4e-16 on arange(10, 1000, .5) for S ∈ [50, 200]).
    * Figures 3 and 4 are Monte Carlo: their values are not pinned (only benchmarks, slopes and
      the exact lines are tested); the defaults (F3 3 × 2e4 × 252, F4 up to 2e3 × 2520 paths) are
      for the notebook. F3 uses independent streams per σ_real (no common random numbers).
    * Figure 5 assumes continuous monitoring (the discrete floor is ``discrete_monitoring_ratio``,
      VS-24) and Heston variance dynamics; its strikes are model-dependent.
    * Figures are static (no hover layer); every plotted number is in the data object.
"""
from __future__ import annotations

import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate

from .._util.rng import DEFAULT_SEED, make_rng
from ..core.result import validate_measure
from ..greeks import bsm as _bsm
from ..varswaps import notional as _notional
from ..varswaps.conventions import UNITS as _VS_UNITS
from .bs1973 import (
    EMPTY,
    _count,
    _counts,
    _hues,
    _plain_ticks,
    _plot_kit,
    _require_data,
    _ro,
    _scalar,
    _seal,
    _single_axes,
    _thousands,
    _vector,
    _years,
)

__all__ = [
    "VsPayoffData", "vs_payoff_data", "VsStripWeightsData", "vs_strip_weights_data",
    "VsGammaPnLData", "vs_gamma_pnl_data", "VsReplicationErrorData", "vs_replication_error_data",
    "plot_vs_payoff", "plot_vs_strip_weights", "plot_vs_gamma_pnl", "plot_vs_replication_error",
    "VsJensenGapData", "vs_jensen_gap_data", "plot_vs_jensen_gap",
]

#: default Figure 1 grid: σ_R ∈ [0, _F1_VOL_MAX_OVER_K · K] vol pts (the default cap level is 2.5K)
_F1_VOL_MAX_OVER_K = 2.5
_F1_N_GRID = 501
_PARAMS_NOTE = "chosen: the contract's G05 example, owner question §14 #25"

_F1_UNITS: Mapping[str, str] = MappingProxyType({
    "vol_grid": f"realized volatility σ_R in {_VS_UNITS['vol_pts']}",
    "payoff": f"{_VS_UNITS['usd']}: N_var (σ_R² − K²), the exact expiry payoff (uncapped)",
    "tangent": f"{_VS_UNITS['usd']}: N_vega (σ_R − K), the vega-notional tangent at K",
    "gap": f"{_VS_UNITS['usd']}: N_var (σ_R − K)² = payoff − tangent",
    "strike_vol_pts": f"strike K in {_VS_UNITS['vol_pts']}",
    "strike_var_pts": f"strike K² in {_VS_UNITS['var_pts']}",
    "notional_vega": _VS_UNITS["notional_vega"],
    "notional_variance": _VS_UNITS["notional_variance"],
})


# --------------------------------------------------------------------------------------------- #
# Figure 1: payoff convexity
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class VsPayoffData:
    """VS Figure 1: exact variance-swap payoff vs its vega-notional tangent, and the gap.

    Arrays (n,): ``vol_grid`` (σ_R, vol pts), ``payoff``, ``tangent``, ``gap`` (currency).
    Scalars: ``strike_vol_pts`` K, ``strike_var_pts`` K², ``notional_vega``, ``notional_variance``.
    ``series_labels`` are the legend texts. Measure "Q-model-free". Arrays and mappings are
    read-only; scalars are Python floats.
    """

    vol_grid: np.ndarray
    payoff: np.ndarray
    tangent: np.ndarray
    gap: np.ndarray
    strike_vol_pts: float
    strike_var_pts: float
    notional_vega: float
    notional_variance: float
    series_labels: Mapping[str, str]
    caption: str
    measure: str = "Q-model-free"
    units: Mapping[str, str] = field(default_factory=lambda: _F1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("vol_grid", "payoff", "tangent", "gap"),
              ("strike_vol_pts", "strike_var_pts", "notional_vega", "notional_variance"))
        shape = self.vol_grid.shape
        bad = [n for n in ("vol_grid", "payoff", "tangent", "gap")
               if getattr(self, n).ndim != 1 or getattr(self, n).shape != shape]
        if bad:
            raise ValueError(f"VsPayoffData: {bad} must be 1-D with the shape {shape} of vol_grid")
        object.__setattr__(self, "series_labels", MappingProxyType(
            {str(k): str(v) for k, v in self.series_labels.items()}))


def _vol_grid(vol_grid: Any, K: float) -> tuple[np.ndarray, str]:
    if vol_grid is None:
        grid = np.union1d(np.linspace(0.0, _F1_VOL_MAX_OVER_K * K, _F1_N_GRID), [K])
        return grid, f"default: {_F1_N_GRID} points on [0, {_F1_VOL_MAX_OVER_K:g}K] with K inserted"
    a = _vector(vol_grid, "vol_grid")
    if not np.all(a >= 0.0):
        raise ValueError(f"vol_grid must be >= 0 (realized vol in vol pts), got {a.tolist()}")
    if not np.all(np.diff(a) > 0.0):
        raise ValueError(f"vol_grid must be strictly increasing (a plot axis), got {a.tolist()}")
    return a, "caller"


def vs_payoff_data(*, strike_vol_pts=20.0, notional_vega=100_000.0, vol_grid=None) -> VsPayoffData:
    """Figure 1 plot data: N_var(σ_R² − K²) vs N_vega(σ_R − K) and the gap N_var(σ_R − K)².

    ``strike_vol_pts`` K: finite, ≥ 1 vol pt (V8 guard). ``notional_vega``: finite, non-zero
    (sign = side). ``vol_grid=None`` uses σ_R ∈ [0, 2.5K] (501 points, K inserted exactly);
    otherwise a strictly increasing array of finite realized vols ≥ 0 in vol pts. Every series
    comes from the ``dlab.varswaps.notional`` kernels. Raises ValueError naming the argument.
    """
    K = _scalar(strike_vol_pts, "strike_vol_pts", positive=True)
    n_vega = _scalar(notional_vega, "notional_vega")
    if n_vega == 0.0:
        raise ValueError("notional_vega must be non-zero (currency per vol pt; the sign is the "
                         "side)")
    n_var = float(_notional.vega_to_variance_notional(n_vega, K))   # V8 guard: K < 1 raises
    grid, grid_note = _vol_grid(vol_grid, K)
    kw = {"strike_vol_pts": K, "notional_variance": n_var}
    payoff = np.asarray(_notional.payoff(grid, **kw), dtype=np.float64)
    tangent = np.asarray(_notional.tangent_payoff(grid, **kw), dtype=np.float64)
    gap = np.asarray(_notional.linearization_gap(grid, **kw), dtype=np.float64)

    side = "long (receive realized variance)" if n_vega > 0.0 else "short (pay realized variance)"
    relation = "≥" if n_vega > 0.0 else "≤"
    series_labels = {
        "payoff": "exact payoff N_var (σ_R² − K²)",
        "tangent": "vega-notional tangent N_vega (σ_R − K)",
        "gap": "convexity gap N_var (σ_R − K)²",
    }
    caption = (
        f"Variance swaps Figure 1 (payoff convexity): expiry payoff N_var (σ_R² − K²) vs realized "
        f"vol σ_R ∈ [{grid[0]:g}, {grid[-1]:g}] vol pts ({grid.size} points), against its "
        f"vega-notional tangent N_vega (σ_R − K); the gap N_var (σ_R − K)² {relation} 0 is zero "
        f"only at K; {side}; K {K:g} vol pts ({K * K:g} var pts), N_vega {n_vega:,g} per vol pt, "
        f"N_var = N_vega/(2K) = {n_var:,g} per var pt ({_PARAMS_NOTE}); uncapped payoff "
        f"(a cap applies at expiry only)")
    diagnostics = {
        "kernels": "dlab.varswaps.notional.payoff / tangent_payoff / linearization_gap / "
                   "vega_to_variance_notional",
        "parameters": _PARAMS_NOTE,
        "side": side,
        "vol_grid": grid_note,
        "measure_note": "a contractual expiry payoff profile over hypothetical realized vols: "
                        "'Q-model-free' as for the P4 contractual payoff (docs/conventions.md §4)",
    }
    return VsPayoffData(
        vol_grid=grid, payoff=payoff, tangent=tangent, gap=gap, strike_vol_pts=K,
        strike_var_pts=K * K, notional_vega=n_vega, notional_variance=n_var,
        series_labels=series_labels, caption=caption, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Figure 2: strip weights, per-strike and aggregate dollar gamma (ERRATA VS-11)
# --------------------------------------------------------------------------------------------- #
_F2_K_LO, _F2_K_HI, _F2_K_PER_S = 8, 160, 40      # default strikes S·k/40, k = 8 … 160 (K/S ∈ [0.2, 4])
_F2_GAMMA_RATIOS = (0.5, 1.0, 2.0)                # gamma strikes K/S
_F2_GAMMA_POW = np.arange(-60, 61) / 30.0         # gamma spots S·2^p: S/4 … 4S (121 points)
_F2_AGG_POW = np.arange(-30, 31) / 30.0           # aggregate spots S·2^p: S/2 … 2S (61 points)
_F2_QUAD_SD = 20.0                                # quadrature range: ± 20 sd of ln K around the spots
_F2_QUAD_EPSABS = 1e-15
_F2_QUAD_EPSREL = 1e-13

_CUR = "currency per share"
_F2_UNITS: Mapping[str, str] = MappingProxyType({
    "strikes": f"{_CUR}: strike grid K_i of the strip",
    "dK": f"{_CUR}: CBOE strike spacing ΔK_i = (K_(i+1) − K_(i−1))/2, the full one-sided gap at "
          f"both ends (from dlab.measures, ERRATA VS-03)",
    "weight_density": "per currency²: 1/K_i² (the continuous strip weight density)",
    "weights": "per currency: ΔK_i/K_i² (the discrete strip weight of strike i)",
    "otm_price": f"{_CUR}: present-value OTM price Q(K_i) of the synthetic flat-vol chain (put "
                 f"below K0, call above, the average at K0)",
    "contributions": "decimal variance per year of T: (2/T)·ΔK_i·Q(K_i)/(K_i²·DF) per strike",
    "strip_variance": "decimal variance per year of T: σ²_MF = Σ contributions − (1/T)(F/K0 − 1)²",
    "gamma_spots": f"{_CUR}: spot grid S of the per-strike dollar gamma profiles",
    "gamma_strikes": f"{_CUR}: strikes K of the drawn dollar gamma profiles",
    "dollar_gamma": f"{_CUR}: Γ(S; K)·S² (raw Black-Scholes gamma × S²); row = gamma strike",
    "atm_dollar_gamma": f"{_CUR}: Γ(K; K)·K² at S = K per gamma strike (∝ K, ERRATA VS-11)",
    "aggregate_spots": f"{_CUR}: spot grid S of the aggregate",
    "aggregate_continuous": "dimensionless: ∫ Γ(S; K)·S²/K² dK by quadrature (scipy quad_vec "
                            "over ln K)",
    "aggregate_discrete": "dimensionless: Σ_i Γ(S; K_i)·S²/K_i²·ΔK_i on the strike grid",
    "aggregate_target": "dimensionless: e^(−rT), the exact aggregate (ERRATA VS-11 clarification)",
    "S": f"{_CUR}: spot of the synthetic chain",
    "T": "years (ACT/365F): option tenor",
    "r": "continuous rate, decimal per year",
    "q": "continuous dividend yield, decimal per year",
    "sigma": "Black-Scholes volatility of the flat chain, decimal per year^0.5",
    "sigma2": "decimal variance per year: σ² of the flat chain (the strip's target)",
    "F": f"{_CUR}: forward S e^((r − q)T)",
    "DF": "dimensionless: discount factor e^(−rT)",
    "K0": f"{_CUR}: largest strike ≤ F (the strip's ATM strike)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VsStripWeightsData:
    """VS Figure 2: the 1/K² strip weights, per-strike contributions, per-strike dollar gamma and
    the flat 1/K²-weighted aggregate dollar gamma (ERRATA VS-11).

    Per strike (n,): ``strikes``, ``dK``, ``weight_density`` (1/K²), ``weights`` (ΔK/K²),
    ``otm_price``, ``contributions``. Gamma panel: ``gamma_spots`` (m1,), ``gamma_strikes`` (k,),
    ``dollar_gamma`` (k, m1), ``atm_dollar_gamma`` (k,). Aggregate panel: ``aggregate_spots``
    (m2,), ``aggregate_continuous`` and ``aggregate_discrete`` (m2,), ``aggregate_target``
    (e^{−rT}). Scalars S, T, r, q, sigma, sigma2, F, DF, K0, ``strip_variance``. Mixed labels:
    ``measures`` maps each value field to its label(s) (strip weights, prices and gamma "Q", the
    MFIV contributions and strip the MFIV label). Read-only; scalars are Python floats.
    """

    strikes: np.ndarray
    dK: np.ndarray
    weight_density: np.ndarray
    weights: np.ndarray
    otm_price: np.ndarray
    contributions: np.ndarray
    strip_variance: float
    gamma_spots: np.ndarray
    gamma_strikes: np.ndarray
    dollar_gamma: np.ndarray
    atm_dollar_gamma: np.ndarray
    aggregate_spots: np.ndarray
    aggregate_continuous: np.ndarray
    aggregate_discrete: np.ndarray
    aggregate_target: float
    S: float
    T: float
    r: float
    q: float
    sigma: float
    sigma2: float
    F: float
    DF: float
    K0: float
    series_labels: Mapping[str, str]
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _F2_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("strikes", "dK", "weight_density", "weights", "otm_price", "contributions",
                     "gamma_spots", "gamma_strikes", "dollar_gamma", "atm_dollar_gamma",
                     "aggregate_spots", "aggregate_continuous", "aggregate_discrete"),
              ("strip_variance", "aggregate_target", "S", "T", "r", "q", "sigma", "sigma2", "F",
               "DF", "K0"))
        _same(self, ("strikes", "dK", "weight_density", "weights", "otm_price", "contributions"))
        _same(self, ("gamma_strikes", "atm_dollar_gamma"))
        _same(self, ("aggregate_spots", "aggregate_continuous", "aggregate_discrete"))
        want = self.gamma_strikes.shape + self.gamma_spots.shape
        if self.dollar_gamma.shape != want:
            raise ValueError(f"VsStripWeightsData.dollar_gamma must have shape {want}, got "
                             f"{self.dollar_gamma.shape}")
        _labels(self)


def _same(obj: Any, names: tuple[str, ...]) -> None:
    shape = getattr(obj, names[0]).shape
    bad = [n for n in names if getattr(obj, n).ndim != 1 or getattr(obj, n).shape != shape]
    if bad:
        raise ValueError(f"{type(obj).__name__}: {bad} must be 1-D with the shape {shape} of "
                         f"{names[0]}")


def _labels(obj: Any) -> None:
    object.__setattr__(obj, "series_labels", MappingProxyType(
        {str(k): str(v) for k, v in obj.series_labels.items()}))


def _strike_grid(strikes: Any, S: float, F: float) -> tuple[np.ndarray, str]:
    if strikes is None:
        K = S * np.arange(_F2_K_LO, _F2_K_HI + 1) / _F2_K_PER_S
        note = (f"default: S·k/{_F2_K_PER_S} for k = {_F2_K_LO} … {_F2_K_HI} (K/S ∈ "
                f"[{_F2_K_LO / _F2_K_PER_S:g}, {_F2_K_HI / _F2_K_PER_S:g}], {K.size} strikes)")
    else:
        K = _vector(strikes, "strikes")
        note = "caller"
        if not np.all(K > 0.0):
            raise ValueError(f"strikes must be > 0, got min {float(K.min())!r}")
        if not np.all(np.diff(K) > 0.0):
            raise ValueError("strikes must be strictly increasing")
        if K.size < 5:
            raise ValueError(f"strikes needs at least 5 strikes for a strip, got {K.size}")
    if not (K[0] <= F <= K[-1]):
        raise ValueError(f"strikes must bracket the forward F = S e^((r − q)T) = {F:.10g}, got "
                         f"[{K[0]:g}, {K[-1]:g}]")
    return K, note


def _gamma(S: Any, K: Any, T: float, r: float, sigma: float, q: float):
    res = _bsm.price(S, K, T, r, sigma, q, "call", True)
    return np.asarray(res.greeks.gamma, dtype=np.float64), res


def vs_strip_weights_data(*, S=100.0, T=0.5, r=0.0, q=0.0, sigma=0.2,
                          strikes=None) -> VsStripWeightsData:
    """Figure 2 plot data: strip weights 1/K² and ΔK/K², the strip contributions of a synthetic
    flat-vol chain, per-strike dollar gamma ΓS² and the aggregate ∫ΓS²/K² dK (= e^{−rT}, VS-11).

    S > 0, T > 0, σ > 0 and r, q finite (figure settings: NaN/inf raise). ``strikes=None`` uses
    S·k/40, k = 8 … 160 (K/S ∈ [0.2, 4]); otherwise a strictly increasing array of ≥ 5 finite
    strikes > 0 that brackets the forward F = S e^{(r−q)T} (ValueError naming ``strikes``). The
    chain is priced by ``dlab.greeks.bsm``; the spacing ΔK, OTM prices and contributions come from
    ``dlab.measures.mfiv_from_prices`` (wing "none"). Gamma strikes are S/2, S, 2S; the gamma
    spots S·2^p on [S/4, 4S] (121 points) and the aggregate spots on [S/2, 2S] (61 points, S/2, S
    and 2S exact). The continuous aggregate is scipy ``quad_vec`` over ln K, the discrete one the
    sum over the strike grid.
    """
    S = _scalar(S, "S", positive=True)
    T = _scalar(T, "T", positive=True)
    r = _scalar(r, "r")
    q = _scalar(q, "q")
    sigma = _scalar(sigma, "sigma", positive=True)
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    K, grid_note = _strike_grid(strikes, S, F)
    from .. import measures as _measures

    calls = _bsm.price(S, K, T, r, sigma, q, "call")
    puts = _bsm.price(S, K, T, r, sigma, q, "put")
    mf = _measures.mfiv_from_prices(K, np.asarray(calls.price, dtype=np.float64),
                                    np.asarray(puts.price, dtype=np.float64), T=T, F=F, DF=DF)
    if mf.diagnostics["status"] != "ok":
        raise ValueError(f"the strip of the synthetic chain failed: status "
                         f"{mf.diagnostics['status']!r} ({mf.diagnostics.get('nan_reason')})")
    Ks = np.asarray(mf.strikes, dtype=np.float64)
    dK = np.asarray(mf.dK, dtype=np.float64)
    density = 1.0 / (Ks * Ks)

    g_strikes = S * np.array(_F2_GAMMA_RATIOS)
    g_spots = S * 2.0 ** _F2_GAMMA_POW
    gam, res_g = _gamma(g_spots[None, :], g_strikes[:, None], T, r, sigma, q)
    dollar_gamma = gam * g_spots[None, :] ** 2
    gam_atm, res_atm = _gamma(g_strikes, g_strikes, T, r, sigma, q)
    atm = gam_atm * g_strikes ** 2

    a_spots = S * 2.0 ** _F2_AGG_POW
    gam_d, res_d = _gamma(a_spots[:, None], Ks[None, :], T, r, sigma, q)
    agg_disc = np.sum(gam_d * (a_spots[:, None] / Ks[None, :]) ** 2 * dK[None, :], axis=1)
    sd = sigma * math.sqrt(T)
    shift = abs(r - q) * T + sigma * sigma * T
    lo = max(math.log(a_spots[0]) - _F2_QUAD_SD * sd - shift, -700.0)
    hi = min(math.log(a_spots[-1]) + _F2_QUAD_SD * sd + shift, 700.0)

    def integrand(x: float) -> np.ndarray:           # Γ(S; K) S²/K² dK = Γ(S; K) S²/K d(ln K)
        k = math.exp(x)
        return _gamma(a_spots, k, T, r, sigma, q)[0] * a_spots * a_spots / k

    agg_cont, abserr = integrate.quad_vec(integrand, lo, hi, epsabs=_F2_QUAD_EPSABS,
                                          epsrel=_F2_QUAD_EPSREL, limit=4000)
    agg_cont = np.asarray(agg_cont, dtype=np.float64)
    q_label = {calls.measure, puts.measure, res_g.measure, res_atm.measure, res_d.measure}
    if len(q_label) != 1:
        raise ValueError(f"the Black-Scholes results disagree on their label: {sorted(q_label)}")
    lab = validate_measure(q_label.pop())
    mf_lab = tuple(mf.measures["strip_variance"])
    measures = {
        "weight_density": (lab,), "weights": (lab,), "otm_price": (lab,),
        "contributions": tuple(mf.measures["contributions"]), "strip_variance": mf_lab,
        "dollar_gamma": (lab,), "atm_dollar_gamma": (lab,), "aggregate_continuous": (lab,),
        "aggregate_discrete": (lab,), "aggregate_target": (lab,),
    }
    dev_c = float(np.max(np.abs(agg_cont / DF - 1.0)))
    dev_d = float(np.max(np.abs(agg_disc / DF - 1.0)))
    series_labels = {
        "weights": "strip weight: bar area ΔK/K², height 1/K²",
        "contributions": "contribution (2/T)ΔK·Q/(K²·DF)",
        "dollar_gamma": "per-strike dollar gamma ΓS²",
        "aggregate_continuous": "∫ΓS²/K² dK (quadrature)",
        "aggregate_discrete": "ΣΓS²/K²·ΔK (strike grid)",
        "aggregate_target": "e^(−rT)",
    }
    spacing = np.unique(np.round(np.diff(Ks), 12))
    spacing_text = (f"ΔK {spacing[0]:g}" if spacing.size == 1
                    else f"ΔK {float(np.diff(Ks).min()):g} … {float(np.diff(Ks).max()):g}")
    caption = (
        f"Variance swaps Figure 2 (strip weights and dollar gamma): the log-contract strip holds "
        f"each OTM option with weight ΔK/K² (bars: height 1/K², area ΔK/K²; CBOE spacing from "
        f"dlab.measures) on K ∈ [{Ks[0]:g}, {Ks[-1]:g}] ({Ks.size} strikes, {spacing_text}), so "
        f"the put wing dominates; contributions (2/T)ΔK·Q/(K²·DF) of a synthetic flat-vol "
        f"Black-Scholes chain (S {S:g}, T {_years(T)} y, r {r:g}, q {q:g}, σ {sigma:g}; chosen, "
        f"owner question §14 #25) sum to σ²_MF = {mf.strip_variance:.8f} (σ² = {sigma * sigma:g}; "
        f"discretization estimate {mf.discretization_estimate:+.3g}, truncation estimate "
        f"{mf.truncation_estimate:+.3g}). Per-strike dollar gamma ΓS² is not flat: its ATM value "
        f"grows ∝ K ({' / '.join(f'{v:.4f}' for v in atm)} at K = "
        f"{' / '.join(f'{v:g}' for v in g_strikes)}); only the 1/K²-weighted aggregate "
        f"∫ΓS²/K² dK is flat in S and equals e^(−rT) = {DF:.10f} (ERRATA VS-11: per-strike "
        f"flatness is wrong; the aggregate is e^(−rT), not 1 in general): max |aggregate/e^(−rT) − "
        f"1| over S ∈ [{a_spots[0]:g}, {a_spots[-1]:g}] is {dev_c:.1e} (quadrature) and "
        f"{dev_d:.1e} (sum over this strike grid; wing truncation)")
    diagnostics = {
        "engine": "dlab.greeks.bsm.price (prices, gamma); dlab.measures.mfiv_from_prices (ΔK, "
                  "OTM selection, contributions); scipy.integrate.quad_vec (continuous aggregate)",
        "mfiv_status": mf.diagnostics["status"],
        "mfiv_flags": tuple(mf.diagnostics["flags"]),
        "implied_variance": mf.implied_variance,
        "discretization_estimate": mf.discretization_estimate,
        "truncation_estimate": mf.truncation_estimate,
        "quadrature_abserr": float(np.max(np.abs(abserr))),
        "quadrature_range_ln_K": (lo, hi),
        "max_rel_deviation_continuous": dev_c,
        "max_rel_deviation_discrete": dev_d,
        "strike_grid": grid_note,
        "parameters": "chosen (owner question §14 #25: S 100, T 0.5, σ 0.2)",
        "vs11": "only the 1/K²-weighted aggregate dollar gamma is flat in S; per-strike ΓS² ∝ K",
        "tag": "M (strip weights); figure data",
    }
    return VsStripWeightsData(
        strikes=Ks, dK=dK, weight_density=density, weights=dK * density, otm_price=mf.otm_price,
        contributions=mf.contributions, strip_variance=mf.strip_variance, gamma_spots=g_spots,
        gamma_strikes=g_strikes, dollar_gamma=dollar_gamma, atm_dollar_gamma=atm,
        aggregate_spots=a_spots, aggregate_continuous=agg_cont, aggregate_discrete=agg_disc,
        aggregate_target=DF, S=S, T=T, r=r, q=q, sigma=sigma, sigma2=sigma * sigma, F=F, DF=DF,
        K0=mf.K0, series_labels=series_labels, caption=caption, measures=measures,
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Figure 3: delta-hedged option P&L histograms with the E[accumulator] benchmark
# --------------------------------------------------------------------------------------------- #
_F3_BINS = 60

_F3_UNITS: Mapping[str, str] = MappingProxyType({
    "sigma_reals": "decimal per year^0.5: realized (path) volatility σ_real of each row",
    "pnl": "currency per option (N = +1), future value at T: hedged P&L per path; row = σ_real",
    "bin_edges": "currency per option: common histogram bin edges",
    "counts": "count: paths per bin; row = σ_real",
    "pnl_mean": "currency per option, future value at T: mean hedged P&L",
    "pnl_stderr": "currency per option, future value at T: standard error of the mean",
    "pnl_sd": "currency per option, future value at T: sample sd of the P&L (ddof 1)",
    "accumulator_mean": "currency per option, future value at T: mean gamma-theta accumulator "
                        "Σ e^(r(T − t_(i+1)))·½Γ_I S_i²[R_i² − σ_I²Δt]",
    "accumulator_stderr": "currency per option, future value at T: its standard error",
    "expected_accumulator": "currency per option, future value at T: exact E^P[accumulator] "
                            "(dlab.varswaps.expected_accumulator)",
    "continuous_accumulator": "currency per option, future value at T: its Δt → 0 limit "
                              "½∫e^(r(T−t))E[Γ_I S²](σ_r² − σ_I²)dt",
    "accumulator_z": "dimensionless: (mean accumulator − E[acc]) / SE",
    "sigma_implied": "decimal per year^0.5: Black-Scholes hedge volatility σ_I",
    "mu": "decimal per year: physical (P) price drift μ (chosen)",
    "r": "continuous rate, decimal per year (cash financing; chosen)",
    "q": "continuous dividend yield, decimal per year (paid on the hedge; chosen)",
    "S0": "currency per share: initial spot",
    "K": "currency per share: strike of the long call",
    "T": "years (ACT/365F)",
    "n_steps": "count: hedge intervals (rebalancing at t_0 … t_(n−1))",
    "n_paths": "count: paths per σ_real",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VsGammaPnLData:
    """VS Figure 3: histograms of the delta-hedged long-call P&L at several realized vols, with
    the exact E[accumulator] benchmark (the variance-denominated gamma P&L).

    Per σ_real (k,): ``sigma_reals``, ``pnl_mean``, ``pnl_stderr``, ``pnl_sd``,
    ``accumulator_mean``, ``accumulator_stderr``, ``expected_accumulator``,
    ``continuous_accumulator``, ``accumulator_z``; samples ``pnl`` (k, n_paths); histogram
    ``bin_edges`` (b + 1,) and ``counts`` (k, b) (int). Scalars sigma_implied, mu, r, q, S0, K, T;
    ``n_steps``, ``n_paths`` (int). Measure "P" (the paths' label; Q Greeks in
    ``diagnostics["greeks_measure"]``). Read-only; scalars are Python floats / ints.
    """

    sigma_reals: np.ndarray
    pnl: np.ndarray
    bin_edges: np.ndarray
    counts: np.ndarray
    pnl_mean: np.ndarray
    pnl_stderr: np.ndarray
    pnl_sd: np.ndarray
    accumulator_mean: np.ndarray
    accumulator_stderr: np.ndarray
    expected_accumulator: np.ndarray
    continuous_accumulator: np.ndarray
    accumulator_z: np.ndarray
    sigma_implied: float
    mu: float
    r: float
    q: float
    S0: float
    K: float
    T: float
    n_steps: int
    n_paths: int
    curve_labels: tuple[str, ...]
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _F3_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("sigma_reals", "pnl", "bin_edges", "pnl_mean", "pnl_stderr", "pnl_sd",
                     "accumulator_mean", "accumulator_stderr", "expected_accumulator",
                     "continuous_accumulator", "accumulator_z"),
              ("sigma_implied", "mu", "r", "q", "S0", "K", "T"), ints=("n_steps", "n_paths"),
              int_arrays=("counts",))
        _same(self, ("sigma_reals", "pnl_mean", "pnl_stderr", "pnl_sd", "accumulator_mean",
                     "accumulator_stderr", "expected_accumulator", "continuous_accumulator",
                     "accumulator_z"))
        k = self.sigma_reals.size
        if self.pnl.shape != (k, self.n_paths):
            raise ValueError(f"VsGammaPnLData.pnl must have shape {(k, self.n_paths)}, got "
                             f"{self.pnl.shape}")
        if self.counts.shape != (k, self.bin_edges.size - 1):
            raise ValueError("VsGammaPnLData.counts must have one row per σ_real and one column "
                             "per bin")
        object.__setattr__(self, "curve_labels", tuple(str(x) for x in self.curve_labels))
        if len(self.curve_labels) != k:
            raise ValueError("VsGammaPnLData.curve_labels needs one label per σ_real")


def vs_gamma_pnl_data(*, sigma_reals=(0.15, 0.2, 0.25), sigma_implied=0.2, mu=0.0, r=0.0, q=0.0,
                      n_paths=20_000, seed=DEFAULT_SEED, S0=100.0, K=100.0, T=0.25,
                      n_steps=252) -> VsGammaPnLData:
    """Figure 3 plot data: delta-hedged long-call P&L per realized vol via ``option_hedge_sim``.

    One long call (N = +1) hedged with Black-Scholes deltas at ``sigma_implied``, rebalanced
    ``n_steps`` times, cash at ``r``, dividends ``q`` on the hedge, no costs, P&L future value at T,
    on GBM paths (explicit drift ``mu``, P label) at each σ_real in ``sigma_reals``. ``mu``, ``r``
    and ``q`` are chosen figure parameters (the caption says so; ``diagnostics["chosen"]``).
    ``seed`` per R3: ``make_rng(seed)`` spawns one independent stream per σ_real. ``S0``, ``K``,
    ``T``, ``n_steps`` are appended keyword-only settings (contract hedging market defaults).
    Raises ValueError naming the argument.
    """
    sig_r = _vector(sigma_reals, "sigma_reals")
    if not np.all(sig_r > 0.0):
        raise ValueError(f"sigma_reals must be > 0, got {sig_r.tolist()}")
    sig_i = _scalar(sigma_implied, "sigma_implied", positive=True)
    mu = _scalar(mu, "mu")
    r = _scalar(r, "r")
    q = _scalar(q, "q")
    P = _count(n_paths, "n_paths", minimum=2)
    n = _count(n_steps, "n_steps")
    S0 = _scalar(S0, "S0", positive=True)
    K = _scalar(K, "K", positive=True)
    T = _scalar(T, "T", positive=True)
    rng, info = make_rng(seed)
    children = rng.spawn(sig_r.size)
    from ..varswaps.hedging_sim import option_hedge_sim

    k = sig_r.size
    pnl = np.empty((k, P))
    stats = {name: np.empty(k) for name in ("pnl_mean", "pnl_stderr", "pnl_sd", "acc_mean",
                                            "acc_se", "ea", "ca", "z")}
    labels, flags = set(), []
    for i, s in enumerate(sig_r):
        res = option_hedge_sim(S0, K, T, r, q, sig_i, mu=mu, sigma_real=float(s), n_steps=n,
                               n_paths=P, right="call", N=1.0, cost_rate=0.0, discount="fv",
                               seed=children[i])
        led = res.ledger
        pnl[i] = np.asarray(led.pnl, dtype=np.float64)
        stats["pnl_mean"][i] = led.mean["pnl"]
        stats["pnl_stderr"][i] = led.stderr["pnl"]
        stats["pnl_sd"][i] = float(np.std(pnl[i], ddof=1))
        stats["acc_mean"][i] = led.mean["accumulator"]
        stats["acc_se"][i] = led.stderr["accumulator"]
        stats["ea"][i] = res.expected_accumulator
        stats["ca"][i] = res.continuous_accumulator
        stats["z"][i] = res.accumulator_z
        labels.add(res.measure)
        flags.extend(f for f in res.flags if f not in flags)
    if len(labels) != 1:
        raise ValueError(f"the hedge results disagree on their label: {sorted(labels)}")
    finite = np.isfinite(pnl)
    n_bad = int(np.count_nonzero(~finite))
    if not finite.any():
        raise ValueError("every simulated P&L is non-finite; no histogram can be drawn")
    lo, hi = float(pnl[finite].min()), float(pnl[finite].max())
    if not hi > lo:
        lo, hi = lo - 0.5, hi + 0.5
    edges = np.linspace(lo, hi, _F3_BINS + 1)
    counts = np.stack([np.histogram(row[np.isfinite(row)], bins=edges)[0] for row in pnl])
    curve_labels = tuple(f"σ_real = {s:g}" for s in sig_r)
    caption = (
        f"Variance swaps Figure 3 (gamma P&L): histograms of the delta-hedged P&L of one long call "
        f"(S0 {S0:g}, K {K:g}, T {_years(T)} y; Black-Scholes hedge at σ_I {sig_i:g} rebalanced "
        f"{n} times, cash at r, dividends q on the hedge, no costs, P&L future value at T) on GBM "
        f"paths at σ_real ∈ {{{', '.join(f'{s:g}' for s in sig_r)}}} with drift μ; μ {mu:g}, "
        f"r {r:g} and q {q:g} are chosen figure parameters (conventions §7: drift and financing "
        f"stated, never implicit); dashed lines: the exact E[accumulator] ½ΣΓS²(R² − σ_I²Δt) "
        f"(dlab.varswaps.expected_accumulator) = "
        f"{' / '.join(f'{v:+.4f}' for v in stats['ea'])} (continuous limit "
        f"{' / '.join(f'{v:+.4f}' for v in stats['ca'])}); P&L means "
        f"{' / '.join(f'{m:+.4f} ± {e:.4f}' for m, e in zip(stats['pnl_mean'], stats['pnl_stderr']))}"
        f" (SE); {P:,} paths per σ_real, independent streams (seed {info['seed']}); the P&L is "
        f"denominated in variance: its sign follows σ_real² − σ_I² (SPEC §3.5; ERRATA VS-06, "
        f"VS-15)")
    diagnostics = {
        "engine": "dlab.varswaps.hedging_sim.option_hedge_sim (N = +1, discount 'fv', cost 0)",
        "ledger": "dlab.attribution.variance.hedged_pnl_ledger (the only hedging ledger, V14)",
        "chosen": {"mu": mu, "r": r, "q": q},
        "parameters": "chosen (contract §5.2 hedging market; owner question §14 #25)",
        "seed": info["seed"],
        "seed_drawn": info["seed_drawn"],
        "streams": "make_rng(seed).spawn(len(sigma_reals)); child i drives σ_real i",
        "greeks_measure": "Q",
        "flags": tuple(flags),
        "n_nonfinite_pnl": n_bad,
        "bins": f"{_F3_BINS} equal bins on [min, max] of all finite P&L",
        "tag": "M (hedge simulation); figure data",
    }
    return VsGammaPnLData(
        sigma_reals=sig_r, pnl=pnl, bin_edges=edges, counts=counts, pnl_mean=stats["pnl_mean"],
        pnl_stderr=stats["pnl_stderr"], pnl_sd=stats["pnl_sd"],
        accumulator_mean=stats["acc_mean"], accumulator_stderr=stats["acc_se"],
        expected_accumulator=stats["ea"], continuous_accumulator=stats["ca"],
        accumulator_z=stats["z"], sigma_implied=sig_i, mu=mu, r=r, q=q, S0=S0, K=K, T=T,
        n_steps=n, n_paths=P, curve_labels=curve_labels, caption=caption,
        measure=validate_measure(labels.pop()), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Figure 4: log-contract replication error vs rebalancing and strip error vs ΔK
# --------------------------------------------------------------------------------------------- #
_HERMITE_NODES = 96
_TAIL_SERIES_MAX = 0.5          # |x| below this: e^x − 1 − x − x²/2 by its Taylor series


def _exp_tail3(x: np.ndarray) -> np.ndarray:
    """e^x − 1 − x − x²/2 without cancellation (Taylor series Σ_{k≥3} x^k/k! for |x| < 0.5)."""
    x = np.asarray(x, dtype=np.float64)
    out = np.empty_like(x)
    small = np.abs(x) < _TAIL_SERIES_MAX
    xs = x[small]
    term = xs * xs * xs / 6.0
    acc = term.copy()
    for k in range(4, 30):          # 0.5^30/30! < 1e-41: converged in double precision
        term = term * xs / k
        acc += term
    out[small] = acc
    xl = x[~small]
    out[~small] = np.expm1(xl) - xl - 0.5 * xl * xl
    return out


def _exact_log_contract_rms(sigma: float, T: float, n: int, mu: float) -> tuple[float, float]:
    """Exact rms of the spot log-contract replication error vs the discrete RV and vs σ² on n iid
    GBM steps (x ~ N((μ − σ²/2)Δt, σ²Δt)), by Gauss-Hermite quadrature of the per-step moments:
    per step g = 2(e^x − 1 − x) − x² (error vs RV) and y = 2(e^x − 1 − x) (replicated); for
    a sum of n iid terms divided by T, rms² = n·Var/T² + mean² (ERRATA VS-07)."""
    from scipy.special import roots_hermitenorm

    z, w = roots_hermitenorm(_HERMITE_NODES)
    w = w / w.sum()
    dt = T / n
    x = (mu - 0.5 * sigma * sigma) * dt + sigma * math.sqrt(dt) * z
    tail = 2.0 * _exp_tail3(x)
    g, y = tail, x * x + tail
    g1, g2 = float(w @ g), float(w @ (g * g))
    y1, y2 = float(w @ y), float(w @ (y * y))
    rms_rv = math.sqrt(max(n * (g2 - g1 * g1), 0.0) / T**2 + (n * g1 / T) ** 2)
    rms_s2 = math.sqrt(max(n * (y2 - y1 * y1), 0.0) / T**2 + (n * y1 / T - sigma * sigma) ** 2)
    return rms_rv, rms_s2


def _slope(h: np.ndarray, err: np.ndarray) -> float:
    """Least-squares slope of ln|err| on ln h (NaN if any value is not finite and positive)."""
    e = np.abs(err)
    if not (np.all(np.isfinite(e)) and np.all(e > 0.0) and h.size >= 2):
        return math.nan
    return float(np.polyfit(np.log(h), np.log(e), 1)[0])


_F4_UNITS: Mapping[str, str] = MappingProxyType({
    "n_grid": "count: rebalancing steps n over [0, T] (log-contract replication)",
    "dt": "years: Δt = T/n per n",
    "rms_vs_rv": "decimal variance per year: Monte Carlo rms of replicated − discrete RV "
                 "(1/T)Σx² (O(Δt), ERRATA VS-07)",
    "rms_vs_sigma2": "decimal variance per year: Monte Carlo rms of replicated − σ² (O(√Δt))",
    "exact_rms_vs_rv": "decimal variance per year: exact rms vs the discrete RV (Gauss-Hermite)",
    "exact_rms_vs_sigma2": "decimal variance per year: exact rms vs σ² (Gauss-Hermite)",
    "rms_slope_rv": "dimensionless: log-log slope of the Monte Carlo rms vs RV on Δt (≈ 1)",
    "rms_slope_sigma2": "dimensionless: log-log slope of the Monte Carlo rms vs σ² on Δt (≈ ½)",
    "exact_slope_rv": "dimensionless: log-log slope of the exact rms vs RV on Δt",
    "exact_slope_sigma2": "dimensionless: log-log slope of the exact rms vs σ² on Δt",
    "dK_grid": "currency per share: strike spacings ΔK of the strip",
    "n_strikes": "count: strikes per strip",
    "strip_variance": "decimal variance per year of strip_T: σ²_MF of the flat-vol chain per ΔK",
    "strip_error": "decimal variance per year: σ²_MF − σ² per ΔK (two-sided; ERRATA VS-03, VS-14)",
    "discretization_estimate": "decimal variance per year: the strip's own edge-consistent "
                               "Richardson discretization estimate per ΔK (HP-20)",
    "truncation_estimate": "decimal variance per year: the strip's flat-edge truncation estimate "
                           "per ΔK ([H], HP-20)",
    "strip_reference": "decimal variance per year: slope-2 guide strip_error[0]·(ΔK/ΔK_0)²",
    "strip_slope": "dimensionless: log-log slope of |strip_error| on ΔK (≈ 2)",
    "sigma": "decimal per year^0.5: volatility of the paths and of the flat chain",
    "T": "years: variance period of the replication",
    "mu": "decimal per year: physical drift of the replication paths (chosen)",
    "S": "currency per share: initial spot (paths) and chain spot",
    "strip_T": "years: option tenor of the strip",
    "r": "continuous rate of the strip chain, decimal per year",
    "q": "continuous dividend yield of the strip chain, decimal per year",
    "strike_lo": "currency per share: first strike of every strip",
    "strike_hi": "currency per share: strikes < strike_hi (numpy.arange end, excluded)",
    "n_paths": "count: Monte Carlo paths per n",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VsReplicationErrorData:
    """VS Figure 4: log-contract replication error vs rebalancing (Monte Carlo and exact) and the
    strip error vs strike spacing.

    Per n (a,): ``n_grid`` (int), ``dt``, ``rms_vs_rv``, ``rms_vs_sigma2``, ``exact_rms_vs_rv``,
    ``exact_rms_vs_sigma2``. Per ΔK (b,): ``dK_grid``, ``n_strikes`` (int), ``strip_variance``,
    ``strip_error``, ``discretization_estimate``, ``truncation_estimate``, ``strip_reference``.
    Slopes and settings are scalars. Mixed labels (``measures``): the replication fields carry the
    paths' label ("P"), the strip fields the MFIV labels. Read-only.
    """

    n_grid: np.ndarray
    dt: np.ndarray
    rms_vs_rv: np.ndarray
    rms_vs_sigma2: np.ndarray
    exact_rms_vs_rv: np.ndarray
    exact_rms_vs_sigma2: np.ndarray
    rms_slope_rv: float
    rms_slope_sigma2: float
    exact_slope_rv: float
    exact_slope_sigma2: float
    dK_grid: np.ndarray
    n_strikes: np.ndarray
    strip_variance: np.ndarray
    strip_error: np.ndarray
    discretization_estimate: np.ndarray
    truncation_estimate: np.ndarray
    strip_reference: np.ndarray
    strip_slope: float
    sigma: float
    T: float
    mu: float
    S: float
    strip_T: float
    r: float
    q: float
    strike_lo: float
    strike_hi: float
    n_paths: int
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _F4_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("dt", "rms_vs_rv", "rms_vs_sigma2", "exact_rms_vs_rv", "exact_rms_vs_sigma2",
                     "dK_grid", "strip_variance", "strip_error", "discretization_estimate",
                     "truncation_estimate", "strip_reference"),
              ("rms_slope_rv", "rms_slope_sigma2", "exact_slope_rv", "exact_slope_sigma2",
               "strip_slope", "sigma", "T", "mu", "S", "strip_T", "r", "q", "strike_lo",
               "strike_hi"), ints=("n_paths",), int_arrays=("n_grid", "n_strikes"))
        _same(self, ("n_grid", "dt", "rms_vs_rv", "rms_vs_sigma2", "exact_rms_vs_rv",
                     "exact_rms_vs_sigma2"))
        _same(self, ("dK_grid", "n_strikes", "strip_variance", "strip_error",
                     "discretization_estimate", "truncation_estimate", "strip_reference"))


def vs_replication_error_data(*, n_grid=(12, 52, 252, 2520), dK_grid=(5, 2.5, 1, .5, .25),
                              n_paths=2_000, sigma=0.2, T=1.0, mu=0.0, seed=DEFAULT_SEED,
                              S=100.0, strip_T=0.5, r=0.05, q=0.02,
                              strike_range=(50.0, 200.0)) -> VsReplicationErrorData:
    """Figure 4 plot data: (a) log-contract replication rms vs the rebalancing count, Monte Carlo
    (``dlab.models.paths.simulate_paths`` + ``dlab.varswaps.log_contract_replication``) and exact
    (Gauss-Hermite over the iid steps); (b) strip error σ²_MF − σ² vs ΔK on a flat-vol chain
    (``dlab.measures.mfiv_from_prices``; O(ΔK²)).

    ``n_grid``: strictly increasing counts >= 1; ``n_paths`` >= 2 (keep it ≤ 2e3 so n 2520 stays
    ≈ 40 MB); ``sigma``, ``T`` > 0; ``mu`` the chosen drift of the P-labelled paths; ``seed`` per
    R3 (one spawned stream per n). Strip: chain S, ``strip_T``, ``r``, ``q``, ``sigma``, strikes
    ``numpy.arange(lo, hi, ΔK)`` for ``strike_range`` = (lo, hi) and each distinct ΔK > 0 in
    ``dK_grid`` (each strip must bracket the forward and hold ≥ 5 strikes). Settings after
    ``n_paths`` are this function's choice (the contract leaves them open). Raises ValueError
    naming the argument.
    """
    ns = _counts(n_grid, "n_grid")
    if not np.all(np.diff(ns) > 0):
        raise ValueError(f"n_grid must be strictly increasing, got {ns.tolist()}")
    dks = _vector(dK_grid, "dK_grid")
    if not np.all(dks > 0.0) or np.unique(dks).size != dks.size:
        raise ValueError(f"dK_grid must hold distinct spacings > 0, got {dks.tolist()}")
    P = _count(n_paths, "n_paths", minimum=2)
    sigma = _scalar(sigma, "sigma", positive=True)
    T = _scalar(T, "T", positive=True)
    mu = _scalar(mu, "mu")
    S = _scalar(S, "S", positive=True)
    strip_T = _scalar(strip_T, "strip_T", positive=True)
    r = _scalar(r, "r")
    q = _scalar(q, "q")
    rng_ = _vector(strike_range, "strike_range")
    if rng_.size != 2 or not (0.0 < rng_[0] < rng_[1]):
        raise ValueError(f"strike_range must be (lo, hi) with 0 < lo < hi, got {rng_.tolist()}")
    k_lo, k_hi = float(rng_[0]), float(rng_[1])
    rng, info = make_rng(seed)
    children = rng.spawn(ns.size)
    from .. import measures as _measures
    from ..models.paths import simulate_paths
    from ..varswaps.hedging_sim import log_contract_replication

    a = ns.size
    rms_rv, rms_s2, ex_rv, ex_s2 = (np.empty(a) for _ in range(4))
    path_labels: set[str] = set()
    for i, n in enumerate(ns):
        paths = simulate_paths(S, T, int(n), P, model="gbm", mu=mu, sigma=sigma, seed=children[i],
                               measure="P")
        lc = log_contract_replication(paths, T)
        rms_rv[i], rms_s2[i] = lc.rms_vs_rv, lc.rms_vs_sigma2
        path_labels.add(lc.measure)
        ex_rv[i], ex_s2[i] = _exact_log_contract_rms(sigma, T, int(n), mu)
        del paths
    if len(path_labels) != 1:
        raise ValueError(f"the replication results disagree on their label: {sorted(path_labels)}")
    p_label = path_labels.pop()
    dts = T / ns.astype(np.float64)

    F = S * math.exp((r - q) * strip_T)
    DF = math.exp(-r * strip_T)
    b = dks.size
    sv, err, disc, trunc = (np.empty(b) for _ in range(4))
    n_k = np.empty(b, dtype=np.int64)
    mf_labels: dict[str, set] = {"strip_variance": set(), "discretization_estimate": set(),
                                 "truncation_estimate": set()}
    for j, dk in enumerate(dks):
        Kj = np.arange(k_lo, k_hi, dk)
        if Kj.size < 5 or not (Kj[0] <= F <= Kj[-1]):
            raise ValueError(f"strike_range / dK_grid: the strip arange({k_lo:g}, {k_hi:g}, {dk:g}) "
                             f"must hold >= 5 strikes and bracket the forward {F:.10g}")
        C = np.asarray(_bsm.price(S, Kj, strip_T, r, sigma, q, "call").price, dtype=np.float64)
        Pp = np.asarray(_bsm.price(S, Kj, strip_T, r, sigma, q, "put").price, dtype=np.float64)
        mf = _measures.mfiv_from_prices(Kj, C, Pp, T=strip_T, F=F, DF=DF)
        sv[j] = mf.implied_variance
        err[j] = mf.implied_variance - sigma * sigma
        disc[j] = mf.discretization_estimate
        trunc[j] = mf.truncation_estimate
        n_k[j] = mf.n_strikes
        for key in mf_labels:
            mf_labels[key].update(mf.measures[key])
    ref = err[0] * (dks / dks[0]) ** 2
    measures = {name: (p_label,) for name in (
        "rms_vs_rv", "rms_vs_sigma2", "exact_rms_vs_rv", "exact_rms_vs_sigma2", "rms_slope_rv",
        "rms_slope_sigma2", "exact_slope_rv", "exact_slope_sigma2")}
    measures.update({
        "strip_variance": tuple(sorted(mf_labels["strip_variance"])),
        "strip_error": tuple(sorted(mf_labels["strip_variance"])),
        "strip_reference": tuple(sorted(mf_labels["strip_variance"])),
        "strip_slope": tuple(sorted(mf_labels["strip_variance"])),
        "discretization_estimate": tuple(sorted(mf_labels["discretization_estimate"])),
        "truncation_estimate": tuple(sorted(mf_labels["truncation_estimate"])),
    })
    s_rv, s_s2 = _slope(dts, rms_rv), _slope(dts, rms_s2)
    e_rv, e_s2 = _slope(dts, ex_rv), _slope(dts, ex_s2)
    s_strip = _slope(dks, err)
    caption = (
        f"Variance swaps Figure 4 (replication convergence): (left) rms error of the log-contract "
        f"replication (2/T)[ΣΔS/S − ln(S_T/S_0)] on GBM paths (σ {sigma:g}, T {_years(T)} y, "
        f"drift μ {mu:g} chosen; {P:,} paths per n, seed {info['seed']}) vs the rebalancing count "
        f"n ∈ {{{', '.join(str(int(v)) for v in ns)}}}: against the swap's discrete realized "
        f"variance (1/T)Σx² it is O(Δt) (Monte Carlo slope {s_rv:.3f}), against σ² it is O(√Δt) "
        f"(slope {s_s2:.3f}) (ERRATA VS-07); lines: the exact rms (Gauss-Hermite over the iid "
        f"steps). (Right) strip error σ²_MF − σ² of a flat-vol Black-Scholes chain (S {S:g}, "
        f"T {_years(strip_T)} y, r {r:g}, q {q:g}, σ {sigma:g}; strikes arange({k_lo:g}, "
        f"{k_hi:g}, ΔK)) vs ΔK ∈ {{{', '.join(f'{v:g}' for v in dks)}}}: coarse spacing biases "
        f"the strip HIGH at O(ΔK²) (slope {s_strip:.3f}; ERRATA VS-03, VS-14: truncation biases "
        f"low, discretization high), with the strip's own Richardson discretization estimate; all "
        f"parameters chosen")
    diagnostics = {
        "engine": "dlab.models.paths.simulate_paths (gbm, P label) + "
                  "dlab.varswaps.log_contract_replication; dlab.greeks.bsm + "
                  "dlab.measures.mfiv_from_prices (strip)",
        "exact": f"Gauss-Hermite ({_HERMITE_NODES} nodes) over x ~ N((μ − σ²/2)Δt, σ²Δt); per step "
                 f"2(e^x − 1 − x) − x² (vs RV) and 2(e^x − 1 − x) (vs σ²), cancellation-free",
        "seed": info["seed"],
        "seed_drawn": info["seed_drawn"],
        "streams": "make_rng(seed).spawn(len(n_grid)); child i drives n_grid[i]",
        "forward": F,
        "discount_factor": DF,
        "parameters": "chosen (replication: G30 market σ 0.2, T 1, μ 0; strip: G11 market on "
                      "[50, 200))",
        "tag": "M (replication, strip); exact rms derived (VS-07)",
    }
    return VsReplicationErrorData(
        n_grid=ns, dt=dts, rms_vs_rv=rms_rv, rms_vs_sigma2=rms_s2, exact_rms_vs_rv=ex_rv,
        exact_rms_vs_sigma2=ex_s2, rms_slope_rv=s_rv, rms_slope_sigma2=s_s2, exact_slope_rv=e_rv,
        exact_slope_sigma2=e_s2, dK_grid=dks, n_strikes=n_k, strip_variance=sv, strip_error=err,
        discretization_estimate=disc, truncation_estimate=trunc, strip_reference=ref,
        strip_slope=s_strip, sigma=sigma, T=T, mu=mu, S=S, strip_T=strip_T, r=r, q=q,
        strike_lo=k_lo, strike_hi=k_hi, n_paths=P, caption=caption, measures=measures,
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def plot_vs_payoff(d, *, ax=None):
    """Draw VS Figure 1: the exact payoff (slot 1), the vega-notional tangent (slot 2) and the
    convexity gap between them (neutral band), with K marked. Returns the Figure."""
    _require_data(d, VsPayoffData, "vs_payoff_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.6, d.caption)
        ax.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        band = ax.fill_between(d.vol_grid, d.tangent, d.payoff, color=INK["neutral"], lw=0,
                               zorder=1, label=d.series_labels["gap"])
        band.set_gid("band:gap")
        ax.plot(d.vol_grid, d.tangent, color=PALETTE[1], lw=1.8, zorder=2, gid="line:tangent",
                label=d.series_labels["tangent"])
        ax.plot(d.vol_grid, d.payoff, color=PALETTE[0], lw=2.0, zorder=3, gid="line:payoff",
                label=d.series_labels["payoff"])
        ax.plot([d.strike_vol_pts], [0.0], "o", color=INK["secondary"], ms=6, mec=INK["surface"],
                mew=1.2, zorder=4, gid="point:K")
        i = int(np.argmax(d.vol_grid))
        ax.annotate(f"gap {d.gap[i]:,.0f} at σ_R {d.vol_grid[i]:g}",
                    xy=(d.vol_grid[i], 0.5 * (d.payoff[i] + d.tangent[i])), xytext=(-6, 0),
                    textcoords="offset points", ha="right", va="center", fontsize=7.5,
                    color=INK["secondary"], gid="label:gap", parse_math=False, zorder=6,
                    bbox={"boxstyle": "round,pad=0.15", "fc": INK["surface"], "ec": "none"})
        _thousands(ax)
        ax.annotate(f"K = {d.strike_vol_pts:g} vol pts", xy=(d.strike_vol_pts, 0.0),
                    xytext=(4, -12), textcoords="offset points", fontsize=7.5,
                    color=INK["secondary"], gid="label:K", parse_math=False)
        ax.set_xlim(float(d.vol_grid[0]), float(d.vol_grid[-1]))
        ax.set_xlabel("realized volatility σ_R (vol pts)")
        ax.set_ylabel("payoff at expiry (currency)")
        ax.set_title("Variance swap payoff vs its vega-notional tangent", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_vs_strip_weights(d):
    """Draw VS Figure 2 (2 × 2): (a) strip weights as bars of height 1/K² and width ΔK (area =
    weight) with the 1/K² curve; (b) per-strike contributions to σ²_MF; (c) per-strike dollar gamma
    ΓS² vs S for each gamma strike (direct-labelled with its ATM value); (d) the 1/K²-weighted
    aggregate vs S (quadrature and strike-grid sum) against e^{−rT}. Returns the Figure."""
    _require_data(d, VsStripWeightsData, "vs_strip_weights_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    k = d.gamma_strikes.size
    hues = _hues(PALETTE, 2 + k + 2, "series (weights, contributions, gamma strikes, aggregates)")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 7.4, d.caption)
        (axw, axc), (axg, axa) = main.subplots(2, 2)
        bars = axw.bar(d.strikes, d.weight_density, width=d.dK, color=hues[0], lw=0, zorder=2,
                       label=d.series_labels["weights"])
        for i, p in enumerate(bars.patches):
            p.set_gid(f"bar:weight:{i}")
        axw.plot(d.strikes, d.weight_density, color=INK["secondary"], lw=1.0, zorder=3,
                 gid="line:density", label="1/K²")
        axw.set_xlabel("strike K")
        axw.set_ylabel("weight density 1/K² (per currency²)")
        axw.set_title("(a) strip weights: the put wing dominates", loc="left", fontsize=9.5)
        axw.legend(loc="upper right")
        bars = axc.bar(d.strikes, d.contributions, width=d.dK, color=hues[1], lw=0, zorder=2,
                       label=d.series_labels["contributions"])
        for i, p in enumerate(bars.patches):
            p.set_gid(f"bar:contribution:{i}")
        axc.axvline(d.K0, color=INK["muted"], lw=0.9, zorder=1)
        axc.annotate(f"K0 = {d.K0:g}; σ²_MF = {d.strip_variance:.6f} (σ² = {d.sigma2:g})",
                     xy=(0.98, 0.95), xycoords="axes fraction", ha="right", va="top", fontsize=7.5,
                     color=INK["secondary"], gid="label:strip", parse_math=False)
        axc.set_xlabel("strike K")
        axc.set_ylabel("contribution to σ²_MF (decimal variance)")
        axc.set_title("(b) where the fair variance comes from", loc="left", fontsize=9.5)
        axc.legend(loc="center right")
        axg.set_xscale("log")
        for j in range(k):
            Kj = float(d.gamma_strikes[j])
            axg.plot(d.gamma_spots, d.dollar_gamma[j], color=hues[2 + j], lw=1.8, zorder=3,
                     gid=f"line:gamma:{j}", label=f"K = {Kj:g}")
            axg.plot([Kj], [d.atm_dollar_gamma[j]], "o", color=hues[2 + j], ms=6,
                     mec=INK["surface"], mew=1.2, zorder=4, gid=f"point:gamma:{j}")
            axg.annotate(f"ΓS² = {d.atm_dollar_gamma[j]:.1f} at S = K", xy=(Kj,
                         d.atm_dollar_gamma[j]), xytext=(0, 6), textcoords="offset points",
                         ha="center", fontsize=7.5, color=INK["secondary"],
                         gid=f"label:gamma:{j}", parse_math=False)
        axg.set_ylim(0.0, 1.15 * float(np.max(d.dollar_gamma)))
        _plain_ticks(axg, "x", np.r_[d.gamma_spots[0], d.gamma_strikes, d.gamma_spots[-1]])
        axg.set_xlabel("spot S (log scale)")
        axg.set_ylabel("dollar gamma ΓS² (currency)")
        axg.set_title("(c) per-strike dollar gamma is not flat (∝ K)", loc="left", fontsize=9.5)
        axg.legend(loc="upper left")
        axa.set_xscale("log")
        axa.axhline(d.aggregate_target, color=INK["muted"], lw=1.0, ls=(0, (4, 3)), zorder=1,
                    gid="line:target", label=f"{d.series_labels['aggregate_target']} = "
                                             f"{d.aggregate_target:.6f}")
        axa.plot(d.aggregate_spots, d.aggregate_continuous, color=hues[2 + k], lw=2.0, zorder=3,
                 gid="line:aggregate:continuous", label=d.series_labels["aggregate_continuous"])
        axa.plot(d.aggregate_spots, d.aggregate_discrete, "o", color=hues[3 + k], ms=4,
                 mec=INK["surface"], mew=0.8, zorder=4, gid="line:aggregate:discrete",
                 label=d.series_labels["aggregate_discrete"])
        axa.set_ylim(0.0, 1.25 * d.aggregate_target)
        _plain_ticks(axa, "x", np.r_[d.aggregate_spots[0], d.S, d.aggregate_spots[-1]])
        axa.set_xlabel("spot S (log scale)")
        axa.set_ylabel("∫ΓS²/K² dK (dimensionless)")
        axa.set_title("(d) the 1/K²-weighted aggregate is flat: e^(−rT)", loc="left",
                      fontsize=9.5)
        axa.legend(loc="lower center")
    return fig


def plot_vs_gamma_pnl(d, *, ax=None):
    """Draw VS Figure 3: one step histogram of the hedged P&L per σ_real (share of paths per bin;
    series slots in σ_real order) with its exact E[accumulator] as a dashed vertical line in the
    same hue. Returns the Figure."""
    _require_data(d, VsGammaPnLData, "vs_gamma_pnl_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.curve_labels), "realized vols")
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.6, 4.6, d.caption)
        ax.axvline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        for i, label in enumerate(d.curve_labels):
            share = d.counts[i] / float(d.n_paths)
            st = ax.stairs(share, d.bin_edges, color=hues[i], lw=1.6, zorder=3,
                           label=f"{label}: mean {d.pnl_mean[i]:+.3f} ± {d.pnl_stderr[i]:.3f}")
            st.set_gid(f"hist:{i}")
            ax.axvline(d.expected_accumulator[i], color=hues[i], lw=1.2, ls=(0, (4, 3)), zorder=2,
                       gid=f"line:expected:{i}",
                       label=f"E[acc] {d.expected_accumulator[i]:+.4f}")
        ax.set_xlabel("delta-hedged P&L of one long call (currency, future value at T)")
        ax.set_ylabel("share of paths per bin")
        ax.set_title("Gamma P&L is variance-denominated: sign of σ_real² − σ_I²", loc="left")
        ax.legend(loc="upper right", ncol=1)
    return fig


def plot_vs_replication_error(d):
    """Draw VS Figure 4 (1 × 2): (left) log-contract replication rms vs Δt on log-log axes, Monte
    Carlo points and exact lines against the discrete RV (slot 1) and σ² (slot 2); (right) the
    strip error |σ²_MF − σ²| vs ΔK (slot 3) with the Richardson discretization estimate (slot 4)
    and a slope-2 guide. Returns the Figure."""
    _require_data(d, VsReplicationErrorData, "vs_replication_error_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 4.4, d.caption)
        ax, axs = main.subplots(1, 2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for key, mc, ex, slope, hue, name in (
                ("rv", d.rms_vs_rv, d.exact_rms_vs_rv, d.rms_slope_rv, PALETTE[0],
                 "vs discrete RV (1/T)Σx²"),
                ("sigma2", d.rms_vs_sigma2, d.exact_rms_vs_sigma2, d.rms_slope_sigma2, PALETTE[1],
                 "vs σ²")):
            ax.plot(d.dt, ex, color=hue, lw=1.6, zorder=2, gid=f"line:exact:{key}",
                    label=f"exact rms {name}")
            ax.plot(d.dt, mc, "o", color=hue, ms=7, mec=INK["surface"], mew=1.4, zorder=3,
                    gid=f"point:mc:{key}", label=f"Monte Carlo (slope {slope:.3f})")
        ax.set_xlabel("rebalancing interval Δt = T/n (years)")
        ax.set_ylabel("rms replication error (decimal variance)")
        ax.set_title("log contract: O(Δt) vs RV, O(√Δt) vs σ²", loc="left", fontsize=9.5)
        ax.legend(loc="upper left")
        axs.set_xscale("log")
        axs.set_yscale("log")
        axs.plot(d.dK_grid, d.strip_reference, color=INK["muted"], lw=1.0, ls=(0, (4, 3)),
                 zorder=1, gid="line:reference", label="slope-2 guide")
        axs.plot(d.dK_grid, np.abs(d.strip_error), "o-", color=PALETTE[2], lw=1.6, ms=7,
                 mec=INK["surface"], mew=1.4, zorder=3, gid="line:strip_error",
                 label=f"|σ²_MF − σ²| (slope {d.strip_slope:.3f})")
        axs.plot(d.dK_grid, np.abs(d.discretization_estimate), "s", color=PALETTE[3], ms=6,
                 mec=INK["surface"], mew=1.2, zorder=4, gid="point:discretization",
                 label="Richardson discretization estimate")
        _plain_ticks(axs, "x", d.dK_grid)
        axs.set_xlabel("strike spacing ΔK")
        axs.set_ylabel("strip error (decimal variance)")
        axs.set_title("strip: O(ΔK²), biased high", loc="left", fontsize=9.5)
        axs.legend(loc="upper left")
    return fig


# --------------------------------------------------------------------------------------------- #
# Figure 5: the Jensen gap K_var − K_vol under Heston (Phase 7; contract §10.1, ERRATA VS-08, VS-19)
# --------------------------------------------------------------------------------------------- #
_F5_XI_LO, _F5_XI_HI, _F5_N_XI = 0.05, 1.2, 24        # default ξ grid: linspace(0.05, 1.2, 24)
_F5_S = 100.0                                         # ATM IV cell: S = K = 100, r = q = 0 (VC-G8)
_F5_MEASURE = "Q-model:heston"
_F5_PARAMS_NOTE = "chosen: the VC-G1 Heston cell of the Phase 7 contract, owner question §14 #25"
_F5_CALLER_NOTE = "caller-chosen parameters"
_F5_DEFAULT_CELL = (2.0, 0.04, 0.04, 1.0)            # (κ, θ, v0, T) of VC-G1 (contract §10.2)

_F5_UNITS: Mapping[str, str] = MappingProxyType({
    "xi": "Heston vol-of-vol ξ, variance-of-variance per sqrt(year) (decimal)",
    "k_var": f"{_VS_UNITS['vol_pts']}: K_var = 100 sqrt(E X), the fair variance-swap strike as a vol "
             f"(continuous QV, ACT/365F; ξ does not enter)",
    "k_vol_exact": f"{_VS_UNITS['vol_pts']}: K_vol = 100 E sqrt(X), the exact volatility-swap strike (CIR "
                   f"Laplace transform; varswaps.convexity.vol_swap_strike)",
    "k_vol_bl": f"{_VS_UNITS['vol_pts']}: the Brockhaus-Long Taylor strike K_var − Var(σ_R²)/(8 K_var³) "
                f"with the exact CIR variance [H]",
    "gap_exact": f"{_VS_UNITS['vol_pts']}: K_var − K_vol (exact), the Jensen / convexity gap (≥ 0)",
    "gap_bl": f"{_VS_UNITS['vol_pts']}: K_var − K_vol_BL (the Brockhaus-Long adjustment)",
    "sd_over_mean": "dimensionless: sd(X)/E(X), the Taylor-reliability ratio (unreliable from 0.5)",
    "taylor_unreliable": "bool per ξ: sd(X)/E(X) ≥ 0.5 (VolSwapStrike.taylor_unreliable)",
    "atm_iv": f"{_VS_UNITS['vol_pts']}: ATM (K = S = 100, r = q = 0) Black-Scholes implied vol of the "
              f"ρ = 0 Heston call (heston.price + vol.implied_vol)",
    "feller_xi": "Heston vol-of-vol at the Feller boundary sqrt(2 κ θ) (decimal per sqrt(year))",
    "kappa": "Heston mean-reversion speed κ, per year",
    "theta": "Heston long-run variance θ, decimal annualized variance",
    "v0": "Heston spot variance v0, decimal annualized variance",
    "T": "years (ACT/365F): swap tenor",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VsJensenGapData:
    """VS Figure 5: the exact volatility-swap strike K_vol, its Brockhaus-Long approximation and the
    variance-swap strike K_var against the Heston vol-of-vol ξ (the Jensen gap K_var − K_vol ≥ 0).

    Arrays (n,) over ``xi``: ``k_vol_exact``, ``k_vol_bl``, ``gap_exact``, ``gap_bl``, ``sd_over_mean``,
    ``taylor_unreliable`` (bool) and ``atm_iv`` (None when not requested). Scalars: ``k_var`` (ξ does
    not enter), ``feller_xi`` = sqrt(2κθ), ``kappa``, ``theta``, ``v0``, ``T``. Every strike is in vol pts.
    ``measures`` maps each value field to "Q-model:heston" (the strikes are model-dependent, VS §3.7).
    Read-only; scalars are Python floats.
    """

    xi: np.ndarray
    k_var: float
    k_vol_exact: np.ndarray
    k_vol_bl: np.ndarray
    gap_exact: np.ndarray
    gap_bl: np.ndarray
    sd_over_mean: np.ndarray
    taylor_unreliable: np.ndarray
    atm_iv: np.ndarray | None
    feller_xi: float
    kappa: float
    theta: float
    v0: float
    T: float
    series_labels: Mapping[str, str]
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _F5_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        arrays = ["xi", "k_vol_exact", "k_vol_bl", "gap_exact", "gap_bl", "sd_over_mean"]
        if self.atm_iv is not None:
            arrays.append("atm_iv")
        object.__setattr__(self, "taylor_unreliable", _ro(self.taylor_unreliable, bool))
        _seal(self, tuple(arrays), ("k_var", "feller_xi", "kappa", "theta", "v0", "T"))
        _same(self, tuple(arrays) + ("taylor_unreliable",))
        _labels(self)


def _f5_xi_grid(xi: Any) -> tuple[np.ndarray, str]:
    if xi is None:
        return (np.linspace(_F5_XI_LO, _F5_XI_HI, _F5_N_XI),
                f"default: linspace({_F5_XI_LO:g}, {_F5_XI_HI:g}, {_F5_N_XI})")
    a = _vector(xi, "xi")
    if not np.all(a >= 0.0):
        raise ValueError(f"xi must be >= 0 (Heston vol-of-vol), got {a.tolist()}")
    if not np.all(np.diff(a) > 0.0):
        raise ValueError(f"xi must be strictly increasing (a plot axis), got {a.tolist()}")
    return a, "caller"


def _f5_atm_iv(kappa: float, theta: float, v0: float, T: float, xi: np.ndarray) -> tuple[np.ndarray, list]:
    """ρ = 0 Heston ATM implied vols in vol pts (``heston.price`` + ``vol.implied_vol``) and their codes."""
    from ..models import heston as _heston
    from ..varswaps.conventions import to_vol_points
    from ..vol.implied import implied_vol

    out = np.empty(xi.size)
    codes = []
    for i, x in enumerate(xi):
        res = _heston.price(_F5_S, _F5_S, T, 0.0, 0.0, "call", kappa=kappa, theta=theta, xi=float(x), rho=0.0,
                            v0=v0)
        px = float(np.asarray(res.price, dtype=float).reshape(-1)[0])
        iv, info = implied_vol(px, _F5_S, _F5_S, T, 0.0, 0.0, "call", return_info=True)
        out[i] = float(np.asarray(iv, dtype=float).reshape(-1)[0])
        codes.append(str(np.asarray(info["code"]).reshape(-1)[0]))
    return np.asarray(to_vol_points(out), dtype=np.float64), codes


def vs_jensen_gap_data(*, kappa=2.0, theta=0.04, v0=0.04, T=1.0, xi=None, atm_iv=True) -> VsJensenGapData:
    """Figure 5 plot data: K_var, the exact K_vol and the Brockhaus-Long K_vol against ξ under Heston.

    ``kappa``, ``theta``, ``v0``, ``T``: finite and > 0 (figure settings; NaN, ±inf, bool, str and None
    raise ValueError naming the argument). ``xi=None`` uses linspace(0.05, 1.2, 24); otherwise a strictly
    increasing array of finite ξ ≥ 0 (ξ = 0 gives K_vol = K_var exactly). Every strike comes from
    ``dlab.varswaps.convexity.vol_swap_strike`` (exact K_vol by the CIR Laplace transform; its
    ``brockhaus_long`` field with the exact Var X), never re-implemented. ``atm_iv=True`` adds the ρ = 0
    Heston ATM implied vol (S = K = 100, r = q = 0) by ``models.heston.price`` + ``vol.implied_vol``
    (Carr-Lee: ATM IV ≈ K_vol, ERRATA VS-10). ρ does not enter the strikes (VC1). A strike whose
    quadrature warns is NaN (``diagnostics["status"]``), never a silent number.
    """
    from ..varswaps import convexity as _cx

    kappa = _scalar(kappa, "kappa", positive=True)
    theta = _scalar(theta, "theta", positive=True)
    v0 = _scalar(v0, "v0", positive=True)
    T = _scalar(T, "T", positive=True)
    if not isinstance(atm_iv, (bool, np.bool_)):
        raise ValueError(f"atm_iv must be True or False, got {atm_iv!r}")
    grid, grid_note = _f5_xi_grid(xi)
    params_note = _F5_PARAMS_NOTE if (kappa, theta, v0, T) == _F5_DEFAULT_CELL else _F5_CALLER_NOTE
    n = grid.size
    k_vol = np.empty(n)
    k_bl = np.empty(n)
    sdm = np.empty(n)
    unreliable = np.empty(n, dtype=bool)
    status: list[str] = []
    k_var = math.nan
    for i, x in enumerate(grid):
        vs = _cx.vol_swap_strike(T, kappa=kappa, theta=theta, xi=float(x), v0=v0)
        k_vol[i], k_bl[i], sdm[i] = vs.k_vol, vs.brockhaus_long, vs.sd_over_mean
        unreliable[i] = bool(vs.taylor_unreliable)
        k_var = vs.k_var                                 # ξ does not enter K_var
        status.append(str(vs.diagnostics["status"]))
    feller_xi = math.sqrt(2.0 * kappa * theta)
    if atm_iv:
        atm, atm_codes = _f5_atm_iv(kappa, theta, v0, T, grid)
    else:
        atm, atm_codes = None, []

    series_labels = {
        "k_var": "K_var = 100 sqrt(E X)",
        "k_vol_exact": "K_vol exact = 100 E sqrt(X)",
        "k_vol_bl": "Brockhaus-Long K_var − Var(σ_R²)/(8 K_var³) [H]",
        "atm_iv": "ρ = 0 Heston ATM implied vol",
        "feller_xi": "Feller boundary ξ = sqrt(2κθ)",
        "taylor_unreliable": "sd(X)/E(X) ≥ 0.5: Taylor unreliable",
    }
    i_max = n - 1
    caption = (
        f"Variance swaps Figure 5 (Jensen gap under Heston): variance-swap strike K_var = 100 sqrt(E X) "
        f"= {k_var:.6f} vol pts against the exact volatility-swap strike K_vol = 100 E sqrt(X) and its "
        f"Brockhaus-Long approximation, for vol-of-vol ξ ∈ [{grid[0]:g}, {grid[-1]:g}] ({n} points), "
        f"X = (1/T)∫v dt; Heston κ {kappa:g}, θ {theta:g}, v0 {v0:g}, T {_years(T)} y ({params_note}); ρ "
        f"does not enter the strikes; continuous monitoring, ACT/365F; the gap K_var − K_vol is "
        f"{k_var - k_vol[i_max]:.4f} vol pts at ξ {grid[i_max]:g} (Brockhaus-Long "
        f"{k_var - k_bl[i_max]:.4f}); Feller boundary ξ = sqrt(2κθ) = {feller_xi:.4g}"
        + ("; dots: the ρ = 0 Heston ATM implied vol (S = K = 100, r = q = 0)" if atm_iv else "")
        + "; measure Q-model:heston (model-dependent)")
    fields_q = ("k_var", "k_vol_exact", "k_vol_bl", "gap_exact", "gap_bl", "sd_over_mean")
    measures = {f: (_F5_MEASURE,) for f in fields_q + (("atm_iv",) if atm_iv else ())}
    diagnostics = {
        "kernels": "dlab.varswaps.convexity.vol_swap_strike (exact K_vol, K_var, Brockhaus-Long with exact "
                   "Var X); dlab.models.heston.price + dlab.vol.implied_vol (ATM IV)",
        "parameters": params_note,
        "xi_grid": grid_note,
        "status": tuple(status),
        "atm_iv_codes": tuple(atm_codes),
        "atm_cell": {"S": _F5_S, "K": _F5_S, "r": 0.0, "q": 0.0, "rho": 0.0} if atm_iv else None,
        "feller_satisfied": tuple(bool(x * x <= 2.0 * kappa * theta) for x in grid),
        "tags": {"k_vol_exact": "[M]", "k_vol_bl": "[H]"},
    }
    return VsJensenGapData(
        xi=grid, k_var=k_var, k_vol_exact=k_vol, k_vol_bl=k_bl, gap_exact=k_var - k_vol,
        gap_bl=k_var - k_bl, sd_over_mean=sdm, taylor_unreliable=unreliable, atm_iv=atm,
        feller_xi=feller_xi, kappa=kappa, theta=theta, v0=v0, T=T, series_labels=series_labels,
        caption=caption, measures=measures, diagnostics=diagnostics)


def _f5_band_start(d: VsJensenGapData) -> float | None:
    """Left edge of the Taylor-unreliable band: the ξ where sd(X)/E(X) crosses
    TAYLOR_UNRELIABLE_SD_OVER_MEAN, linearly interpolated between the last reliable and the first flagged
    node (exact for the CIR law, where sd(X)/E(X) is linear in ξ); the first grid node when it is already
    flagged or its neighbour is not finite; None when no node is flagged."""
    from ..varswaps.convexity import TAYLOR_UNRELIABLE_SD_OVER_MEAN as cut

    bad = np.flatnonzero(d.taylor_unreliable)
    if not bad.size:
        return None
    j = int(bad[0])
    if j == 0:
        return float(d.xi[0])
    x0, x1 = float(d.xi[j - 1]), float(d.xi[j])
    r0, r1 = float(d.sd_over_mean[j - 1]), float(d.sd_over_mean[j])
    if not (math.isfinite(r0) and math.isfinite(r1)) or not r0 < cut <= r1:
        return x1
    return x0 + (cut - r0) * (x1 - x0) / (r1 - r0)


def plot_vs_jensen_gap(data, *, ax=None, path=None):
    """Draw VS Figure 5: K_var (secondary ink, flat), the exact K_vol (slot 1), the Brockhaus-Long
    K_vol (slot 2, dashed) and the ρ = 0 ATM implied vol (slot 3 dots, when present) against ξ; the
    Feller boundary sqrt(2κθ) as a muted vertical marker and the Taylor-unreliable region (sd(X)/E(X)
    ≥ 0.5) as a neutral band from the interpolated crossing of 0.5; the end-of-grid gaps labelled directly. ``path``: also save the figure
    there (``viz.attribution.save_figure``; format from the suffix). Returns the Figure."""
    _require_data(data, VsJensenGapData, "vs_jensen_gap_data", "data")
    if path is not None and not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"path must be None, a str or path-like, got {type(path).__name__}")
    d = data
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.6, 4.8, d.caption)
        lo, hi = float(d.xi[0]), float(d.xi[-1])
        start = _f5_band_start(d)
        if start is not None:
            span = ax.axvspan(start, hi, color=INK["neutral"], lw=0, zorder=0,
                              label=d.series_labels["taylor_unreliable"])
            span.set_gid("band:taylor_unreliable")
        ax.axhline(d.k_var, color=INK["secondary"], lw=1.4, zorder=2, gid="line:k_var",
                   label=f"{d.series_labels['k_var']} = {d.k_var:.4f}")
        ax.plot(d.xi, d.k_vol_exact, color=PALETTE[0], lw=2.0, zorder=4, gid="line:k_vol_exact",
                label=d.series_labels["k_vol_exact"])
        ax.plot(d.xi, d.k_vol_bl, color=PALETTE[1], lw=1.6, ls=(0, (5, 3)), zorder=3, gid="line:k_vol_bl",
                label=d.series_labels["k_vol_bl"])
        if d.atm_iv is not None:
            ax.plot(d.xi, d.atm_iv, "o", color=PALETTE[2], ms=4.5, mec=INK["surface"], mew=0.8, zorder=5,
                    gid="point:atm_iv", label=d.series_labels["atm_iv"])
        if lo <= d.feller_xi <= hi:
            ax.axvline(d.feller_xi, color=INK["muted"], lw=1.0, ls=(0, (2, 2)), zorder=1, gid="line:feller",
                       label=f"{d.series_labels['feller_xi']} = {d.feller_xi:.4g}")
        i = d.xi.size - 1
        for key, y in (("gap_exact", d.k_vol_exact[i]), ("gap_bl", d.k_vol_bl[i])):
            gap = float(getattr(d, key)[i])
            if math.isfinite(gap) and math.isfinite(float(y)):
                ax.annotate(f"gap {gap:.3f}", xy=(d.xi[i], y), xytext=(6, 0), textcoords="offset points",
                            ha="left", va="center", fontsize=7.5, color=INK["secondary"],
                            gid=f"label:{key}", parse_math=False)
        ax.set_xlim(lo, hi + 0.12 * (hi - lo) if hi > lo else hi + 0.1)
        ax.set_xlabel("Heston vol-of-vol ξ")
        ax.set_ylabel("strike (vol pts)")
        ax.set_title("Volatility-swap strike below the variance-swap strike: the Jensen gap", loc="left")
        ax.legend(loc="lower left")
    if path is not None:
        from .attribution import save_figure

        save_figure(fig, path)
    return fig
