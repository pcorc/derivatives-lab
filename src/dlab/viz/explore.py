"""Chart data and figures added for the M02 dashboard (Should tier; prefix ``xp_`` / ``Xp``).

Each ``xp_*_data`` builder wraps library results (it computes nothing the library already provides) and returns a
frozen, labelled dataclass; each ``plot_xp_*`` draws it with matplotlib, imported inside the function. Added as a
new module so the pinned export lists of the Phase 4-8 viz modules stay unchanged.

* ``xp_model_prices_data``: one European option priced by the closed form and by three numerical engines (CRR and
  Leisen-Reimer lattices, Crank-Nicolson finite differences) and Monte Carlo, under the same Black-Scholes
  dynamics; errors against the closed form through ``dlab.analytics.quality.pricing_error_table`` (measure Q).
* ``xp_leg_jacobian_data``: cap sensitivity to a vol bump of each leg of the mock defined-outcome roll
  (``structures.sensitivity.leg_bump_jacobian``).
* ``xp_surface_data``: implied-vol slices and total variance of an arbitrage-checked surface
  (``vol.surface.build_surface`` on a synthetic chain), with the arbitrage findings; ``inverted=True`` builds the
  inverted term structure whose calendar finding has the closed-form size |0.14²·1 − 0.30²·0.25|.
* ``xp_calibration_residuals_data``: IV residuals of a joint Heston fit (``calibration.heston.fit_heston``) on a
  synthetic Heston chain with 0.2 vol-point noise, in vol points by expiry and strike.
* ``xp_frontier_weights_data``: weights along the Markowitz frontier (``meanvar.frontier.efficient_frontier``) with
  the effective number of holdings 1/Σx² (ERRATA MK-11).
* ``xp_heston_vega_data``: the four-way Heston vega across strikes (``models.heston.vega_report``).
* ``xp_return_stats_data``: the statistics panel (``dlab.analytics``) on a seeded Student-t return series: wealth
  and drawdown, return histogram with historical, normal and Cornish-Fisher VaR / ES, and the summary table.

Sources: project summary Part D.3; docs/milestones/M02_visualization/PLAN.md section 2.4 (Should tier) and WP5;
ERRATA DO-04, MK-11, HP-30; docs/conventions.md sections 4 and 14.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = [
    "XpModelPricesData", "xp_model_prices_data", "plot_xp_model_prices",
    "XpLegJacobianData", "xp_leg_jacobian_data", "plot_xp_leg_jacobian",
    "XpSurfaceData", "xp_surface_data", "plot_xp_surface",
    "XpCalibrationResidualsData", "xp_calibration_residuals_data", "plot_xp_calibration_residuals",
    "XpFrontierWeightsData", "xp_frontier_weights_data", "plot_xp_frontier_weights",
    "XpHestonVegaData", "xp_heston_vega_data", "plot_xp_heston_vega",
    "XpReturnStatsData", "xp_return_stats_data", "plot_xp_return_stats",
]

_CUR = "currency per share"


def _plt():
    from dlab._util.compat import require_extra
    return require_extra("matplotlib.pyplot")


def _labels(measures: Any) -> tuple[str, ...]:
    out: list[str] = []
    values = measures.values() if isinstance(measures, Mapping) else (measures,)
    for v in values:
        for lab in ((v,) if isinstance(v, str) else v):
            if lab not in out:
                out.append(lab)
    return tuple(out)


# ============================================================================ 1. model-vs-model prices

_MP_UNITS = MappingProxyType({
    "price": _CUR, "reference": _CUR + " (Black-Scholes closed form)", "abs_error": _CUR,
    "rel_error": "dimensionless", "mc_stderr": _CUR + " (Monte Carlo standard error)", "S": _CUR, "K": _CUR,
    "T": "years (ACT/365F)", "r": "decimal per year, continuous", "sigma": "decimal per sqrt(year)",
    "q": "decimal per year, continuous", "steps": "count of lattice steps", "n_paths": "count of paths",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class XpModelPricesData:
    """Prices of one European option by engine, with errors against the Black-Scholes closed form."""

    engines: tuple[str, ...]
    price: np.ndarray
    reference: float
    abs_error: np.ndarray
    rel_error: np.ndarray
    mc_stderr: float
    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float
    right: str
    steps: int
    n_paths: int
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _MP_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("price", "abs_error", "rel_error"), ("reference", "mc_stderr", "S", "K", "T", "r", "sigma", "q"),
              ("steps", "n_paths"))


def xp_model_prices_data(*, S: float = 100.0, K: float = 100.0, T: float = 0.5, r: float = 0.03, sigma: float = 0.2,
                         q: float = 0.01, right: str = "call", steps: int = 801, n_paths: int = 20_000,
                         seed: Any = 0) -> XpModelPricesData:
    """CRR, Leisen-Reimer, Crank-Nicolson and Monte Carlo prices against the Black-Scholes closed form."""
    from dlab.analytics.quality import pricing_error_table
    from dlab.models import binomial, black_scholes, finite_difference, monte_carlo
    ref = float(black_scholes.price(S, K, T, r, sigma, q, right).price)
    mc = monte_carlo.price(S, K, T, r, sigma, q, right, n_paths=n_paths, seed=seed)
    engines = ("CRR binomial", "Leisen-Reimer binomial", "Crank-Nicolson FD", "Monte Carlo (antithetic + CV)")
    prices = [float(binomial.price(S, K, T, r, sigma, q, right, steps=steps, method="crr").price),
              float(binomial.price(S, K, T, r, sigma, q, right, steps=steps, method="lr").price),
              float(finite_difference.price(S, K, T, r, sigma, q, right).price), float(mc.price)]
    table = pricing_error_table(prices, [ref] * 4, labels=engines, measure="Q",
                                reference_label="Black-Scholes closed form")
    se = float(mc.stderr)
    return XpModelPricesData(
        engines=engines, price=np.array(prices), reference=ref, abs_error=table.abs_error, rel_error=table.rel_error,
        mc_stderr=se, S=S, K=K, T=T, r=r, sigma=sigma, q=q, right=right, steps=steps, n_paths=n_paths,
        caption=(f"Same Black-Scholes dynamics, four engines: European {right} S {S:g}, K {K:g}, T {T:g} y, "
                 f"r {r:g}, q {q:g}, sigma {sigma:g}; closed form {ref:.6f}. Lattices at {steps} steps, FD at its "
                 f"default grid, Monte Carlo {n_paths} paths (SE {se:.2e})."),
        diagnostics={"seed": seed})


def plot_xp_model_prices(d: XpModelPricesData):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    err = np.maximum(d.abs_error, 1e-16)
    ax.barh(range(len(d.engines)), err, color="#4c72b0")
    ax.axvline(d.mc_stderr, color="#c44e52", ls="--", lw=1, label=f"Monte Carlo SE {d.mc_stderr:.1e}")
    ax.set_xscale("log")
    ax.set_yticks(range(len(d.engines)), d.engines)
    ax.set_xlabel("absolute price error vs Black-Scholes closed form (currency per share, log scale)")
    ax.set_ylabel("pricing engine")
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Engine agreement under one set of dynamics", fontsize=10)
    fig.text(0.01, 0.02, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


# ============================================================================ 2. leg-bump Jacobian

@dataclass(frozen=True, kw_only=True, eq=False)
class XpLegJacobianData:
    """Change of the solved cap per vol bump of each leg (the mock roll; structures.sensitivity)."""

    roles: tuple[str, ...]
    dcap: np.ndarray
    cap_base: float
    parallel_dcap: float
    bump: float
    caption: str
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("dcap",), ("cap_base", "parallel_dcap", "bump"))


@functools.lru_cache(maxsize=None)
def _mock_roll_inputs():
    from dlab.structures import fixtures
    terms = fixtures.ticket_a_terms(term_years=fixtures.MOCK_MARKET["term_years"])
    return terms, fixtures.mock_pricers()["bs_skew"]


def xp_leg_jacobian_data(*, bump: float = 0.01) -> XpLegJacobianData:
    """Cap change for a ``bump`` vol shift of each leg mark, and for a parallel shift (ERRATA DO-04 basis)."""
    from dlab.structures.sensitivity import leg_bump_jacobian
    terms, skew = _mock_roll_inputs()
    j = leg_bump_jacobian(terms, skew.marks, spot=skew.spot, r=skew.r, q=skew.q, T=skew.T, bump=bump)
    units = {"dcap": "decimal of cap per bump (cap measured vs the strike-setting level)",
             "cap_base": "decimal (cap vs level)", "parallel_dcap": "decimal of cap per parallel bump",
             "bump": "absolute vol shift (decimal per sqrt(year))"}
    return XpLegJacobianData(roles=tuple(str(x) for x in j.roles), dcap=np.asarray(j.dcap), cap_base=j.cap_base,
                             parallel_dcap=j.parallel_dcap, bump=bump, measure=j.measure, units=units,
                             caption=(f"Mock defined-outcome roll (bs_skew marks): cap {j.cap_base:.4%}; each leg's "
                                      f"mark bumped by {bump:g} in vol, cap re-solved; parallel bump "
                                      f"{j.parallel_dcap:+.4%}."))


def plot_xp_leg_jacobian(d: XpLegJacobianData):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    colors = ["#c44e52" if v < 0 else "#55a868" for v in d.dcap]
    ax.bar(range(len(d.roles)), d.dcap, color=colors)
    ax.axhline(d.parallel_dcap, color="#333333", ls="--", lw=1, label="parallel bump")
    ax.set_xticks(range(len(d.roles)), d.roles)
    ax.set_xlabel("leg of the structure")
    ax.set_ylabel(f"cap change per {d.bump:g} vol bump (decimal)")
    ax.legend(fontsize=8)
    ax.set_title("Leg-bump Jacobian of the cap", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig


# ============================================================================ 3. implied-vol surface slices

@dataclass(frozen=True, kw_only=True, eq=False)
class XpSurfaceData:
    """Implied vol and total variance per expiry slice of a checked surface, with its arbitrage findings."""

    taus: np.ndarray
    k_grid: np.ndarray
    iv_grid: np.ndarray
    w_grid: np.ndarray
    node_k: tuple[np.ndarray, ...]
    node_iv: tuple[np.ndarray, ...]
    passed: bool
    findings: tuple[str, ...]
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "taus": "years (ACT/365F)", "k_grid": "log-moneyness k = ln(K/F)",
        "iv_grid": "Black-Scholes implied vol, decimal per sqrt(year)", "w_grid": "total variance iv² τ",
        "passed": "flag: True when the arbitrage battery found nothing"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("taus", "k_grid", "iv_grid", "w_grid"), ())


def xp_surface_data(*, inverted: bool = False, atm: float = 0.20, skew: float = -0.10) -> XpSurfaceData:
    """Synthetic Black-Scholes chain with a quadratic smile; ``inverted`` builds a falling total-variance term."""
    from dlab.data.synthetic import bs_chain
    from dlab.vol.surface import build_surface
    S0, r0, q0 = 100.0, 0.03, 0.01
    if inverted:
        x = np.linspace(-0.2, 0.2, 9)
        taus = [0.25, 1.0]
        strikes = [S0 * math.exp((r0 - q0) * t) * np.exp(x) for t in taus]
        snap = bs_chain(S0, r0, q0, lambda K, t: np.where(t < 0.5, 0.30, 0.14), taus, strikes, rel_spread=0.0)
        surf = build_surface(snap, forward="snapshot")
    else:
        taus = [0.25, 0.5, 1.0]

        def smile(K, tau):
            k = np.log(K / (S0 * np.exp((r0 - q0) * tau)))
            return atm + skew * k + 0.15 * k ** 2

        snap = bs_chain(S0, r0, q0, smile, taus, np.arange(70.0, 131.0, 5.0), rel_spread=0.02)
        surf = build_surface(snap)
    # common log-moneyness range quoted on every slice (no extrapolation: the surface refuses it by default)
    k_lo = max(float(np.min(np.asarray(s.k, float))) for s in surf.slices)
    k_hi = min(float(np.max(np.asarray(s.k, float))) for s in surf.slices)
    k_grid = np.linspace(k_lo, k_hi, 101)
    iv = np.array([[float(surf.iv(s.F * math.exp(k), s.tau)) for k in k_grid] for s in surf.slices])
    t = np.array([s.tau for s in surf.slices])
    findings = tuple(f"{f.check}: slices {tuple(f.slices)} at k = {f.k:+.3f}, size {f.magnitude:.6f}"
                     for f in surf.arbitrage.findings)
    labels = _labels(surf.measures)
    return XpSurfaceData(
        taus=t, k_grid=k_grid, iv_grid=iv, w_grid=iv ** 2 * t[:, None],
        node_k=tuple(np.asarray(s.k, float) for s in surf.slices), node_iv=tuple(np.asarray(s.iv, float) for s in surf.slices),
        passed=bool(surf.arbitrage.passed), findings=findings,
        measures={"iv_grid": labels, "w_grid": labels},
        caption=("Inverted term structure (30% then 14%): total variance falls with maturity, a calendar arbitrage."
                 if inverted else f"Synthetic chain, smile {atm:g} {skew:+g}·k + 0.15·k² across three expiries; "
                 "parity forwards, PCHIP in total variance."))


def plot_xp_surface(d: XpSurfaceData):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.6))
    for i, tau in enumerate(d.taus):
        a1.plot(d.k_grid, d.iv_grid[i], label=f"τ = {tau:g}")
        a1.plot(d.node_k[i], d.node_iv[i], "o", ms=3, color=a1.lines[-1].get_color())
        a2.plot(d.k_grid, d.w_grid[i], label=f"τ = {tau:g}")
    a1.set_xlabel("log-moneyness k = ln(K/F)")
    a1.set_ylabel("implied vol (decimal per √year)")
    a2.set_xlabel("log-moneyness k = ln(K/F)")
    a2.set_ylabel("total variance w = σ²τ")
    a1.legend(fontsize=8)
    status = "no arbitrage found" if d.passed else "; ".join(d.findings)
    a2.set_title(f"arbitrage check: {status}"[:90], fontsize=8)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig


# ============================================================================ 4. calibration residual heat-map

@functools.lru_cache(maxsize=None)
def _heston_fit():
    """Joint Heston fit on a synthetic 4-expiry Heston chain with 0.2 vol-point noise (as the tour, section 5.4)."""
    from dlab.calibration.heston import fit_heston
    from dlab.calibration.least_squares import QuoteSet
    from dlab.models import heston
    from dlab.vol.implied import implied_vol
    S0, r0, q0 = 100.0, 0.03, 0.01
    truth = heston.HestonParams(kappa=1.5, theta=0.04, xi=0.6, rho=-0.7, v0=0.03)
    parts: dict[str, list] = {k: [] for k in ("tau", "K", "F", "DF", "right", "iv")}
    for t in (0.25, 0.5, 1.0, 2.0):
        F = S0 * math.exp((r0 - q0) * t)
        K = F * np.exp(np.linspace(-2.0, 1.5, 7) * 0.2 * math.sqrt(t))
        right = np.where(K >= F, "call", "put")
        px = np.asarray(heston.price_grid(S0, K, t, r0, q0, right, params=truth).price, float)
        iv = np.empty(K.size)
        for leg in ("call", "put"):
            m = right == leg
            iv[m] = np.asarray(implied_vol(px[m], S0, K[m], t, r0, q0, leg), float).reshape(-1)
        for key, val in (("tau", np.full(K.size, t)), ("K", K), ("F", np.full(K.size, F)),
                         ("DF", np.full(K.size, math.exp(-r0 * t))), ("right", right), ("iv", iv)):
            parts[key].append(val)
    noise = 0.002 * np.random.default_rng(7).standard_normal(28)
    quotes = QuoteSet.from_arrays(**{k: np.concatenate(v) for k, v in parts.items() if k != "iv"},
                                  iv=np.concatenate(parts["iv"]) + noise, S=S0, weights="unit",
                                  asof="2026-11-20T21:00:00Z", underlying="SYN", snapshot_id="synthetic:heston")
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # FellerWarning on the fitted parameters is expected and shown in the caption
        return fit_heston(quotes, n_starts=2, seed=11)


@dataclass(frozen=True, kw_only=True, eq=False)
class XpCalibrationResidualsData:
    """IV residuals (model − market) of a Heston fit, in vol points, by expiry and strike."""

    taus: np.ndarray
    k_index: np.ndarray
    residual_vol_pts: np.ndarray
    rmse_vol_pts: float
    params: Mapping[str, float]
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "taus": "years (ACT/365F)", "k_index": "strike index within the expiry (low to high)",
        "residual_vol_pts": "vol points (model IV − market IV)", "rmse_vol_pts": "vol points",
        "params": "fitted Heston parameters (kappa per year, theta and v0 variance, xi, rho dimensionless)"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("taus", "k_index", "residual_vol_pts"), ("rmse_vol_pts",))


def xp_calibration_residuals_data() -> XpCalibrationResidualsData:
    from dlab.analytics.quality import VOL_POINTS
    res = _heston_fit().result
    tau = np.asarray(res.tau, float)
    taus = np.unique(tau)
    grid = np.vstack([np.asarray(res.iv_error, float)[tau == t] for t in taus]) * VOL_POINTS
    labels = _labels(res.measures)
    return XpCalibrationResidualsData(
        taus=taus, k_index=np.arange(grid.shape[1]), residual_vol_pts=grid, rmse_vol_pts=res.rmse_vol_pts,
        params=MappingProxyType(dict(res.params)), measures={"residual_vol_pts": labels},
        caption=(f"Joint Heston fit (ERRATA HP-30) to a synthetic Heston chain with 0.2 vol-point noise: RMSE "
                 f"{res.rmse_vol_pts:.3f} vol points; fitted " + ", ".join(f"{k} {v:.3g}" for k, v in res.params.items())))


def plot_xp_calibration_residuals(d: XpCalibrationResidualsData):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    lim = float(np.nanmax(np.abs(d.residual_vol_pts))) or 1.0
    im = ax.imshow(d.residual_vol_pts, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_yticks(range(len(d.taus)), [f"{t:g}" for t in d.taus])
    ax.set_xticks(range(len(d.k_index)), [str(int(i)) for i in d.k_index])
    ax.set_xlabel("strike index within the expiry (low to high strike)")
    ax.set_ylabel("expiry τ (years)")
    fig.colorbar(im, ax=ax, label="model − market IV (vol points)")
    ax.set_title("Heston calibration residuals", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return fig


# ============================================================================ 5. frontier weights

@dataclass(frozen=True, kw_only=True, eq=False)
class XpFrontierWeightsData:
    """Long-only frontier weights by volatility, with the effective number of holdings 1/Σx² (ERRATA MK-11)."""

    assets: tuple[str, ...]
    sigma: np.ndarray
    E: np.ndarray
    x: np.ndarray
    effective_n: np.ndarray
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "sigma": "decimal per year (portfolio volatility)", "E": "decimal per year (expected return)",
        "x": "portfolio weight (fraction of capital)", "effective_n": "count (1 / Σ x²)"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("sigma", "E", "x", "effective_n"), ())


def xp_frontier_weights_data(*, n_points: int = 40) -> XpFrontierWeightsData:
    """The four-asset universe of notebooks/markowitz1952.py on a long-only SLSQP frontier."""
    from dlab.meanvar import MeanVarInputs
    from dlab.meanvar.frontier import efficient_frontier
    sd = np.array([0.12, 0.16, 0.20, 0.28])
    corr = np.array([(1.0, 0.30, 0.20, 0.10), (0.30, 1.0, 0.45, 0.35), (0.20, 0.45, 1.0, 0.55),
                     (0.10, 0.35, 0.55, 1.0)])
    u4 = MeanVarInputs.from_moments(np.array([0.06, 0.08, 0.10, 0.13]), np.outer(sd, sd) * corr,
                                    assets=("A1", "A2", "A3", "A4"), periodicity="annual")
    fr = efficient_frontier(u4, n_points=n_points)
    x = np.asarray(fr.x, float)
    return XpFrontierWeightsData(
        assets=tuple(fr.assets), sigma=np.sqrt(np.asarray(fr.V, float)), E=np.asarray(fr.E, float), x=x,
        effective_n=1.0 / np.sum(x * x, axis=1), measure=fr.measure,
        caption="Long-only frontier of four assets (annual moments); weights stacked by portfolio volatility.")


def plot_xp_frontier_weights(d: XpFrontierWeightsData):
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.stackplot(d.sigma, d.x.T, labels=d.assets, alpha=0.85)
    ax.set_xlabel("portfolio volatility (decimal per year)")
    ax.set_ylabel("weight (fraction of capital)")
    ax.set_ylim(0, 1)
    ax2 = ax.twinx()
    ax2.plot(d.sigma, d.effective_n, color="black", lw=1.5, label="effective N = 1/Σx²")
    ax2.set_ylabel("effective number of holdings")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=7, loc="upper right")
    ax.set_title("Frontier weights and diversification", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


# ============================================================================ 6. Heston four-way vega

@dataclass(frozen=True, kw_only=True, eq=False)
class XpHestonVegaData:
    """dV/dv0, dV/dθ, dV/dρ, dV/dξ of a call across strikes (models.heston.vega_report)."""

    K: np.ndarray
    dv0: np.ndarray
    dtheta: np.ndarray
    drho: np.ndarray
    dxi: np.ndarray
    caption: str
    measure: str = "Q-model:heston"
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "K": _CUR, "dv0": _CUR + " per unit of v0 (variance)", "dtheta": _CUR + " per unit of theta (variance)",
        "drho": _CUR + " per unit of rho", "dxi": _CUR + " per unit of xi"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("K", "dv0", "dtheta", "drho", "dxi"), ())


def xp_heston_vega_data(*, S: float = 100.0, T: float = 1.0, r: float = 0.03, q: float = 0.01, kappa: float = 1.5,
                        theta: float = 0.04, xi: float = 0.6, rho: float = -0.7, v0: float = 0.03) -> XpHestonVegaData:
    from dlab.models import heston
    K = np.linspace(70.0, 130.0, 25)
    rep = heston.vega_report(S, K, T, r, q, "call",
                             params=heston.HestonParams(kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0))
    return XpHestonVegaData(K=K, dv0=np.asarray(rep.dv0), dtheta=np.asarray(rep.dtheta), drho=np.asarray(rep.drho),
                            dxi=np.asarray(rep.dxi), measure=rep.measure,
                            caption=(f"Heston call, S {S:g}, T {T:g} y: kappa {kappa:g}, theta {theta:g}, xi {xi:g}, "
                                     f"rho {rho:g}, v0 {v0:g}. Raw derivatives; no display scaling."))


def plot_xp_heston_vega(d: XpHestonVegaData):
    plt = _plt()
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.4))
    a1.plot(d.K, d.dv0, label="dV/dv0")
    a1.plot(d.K, d.dtheta, label="dV/dθ")
    a1.set_xlabel("strike K (currency per share)")
    a1.set_ylabel("price change per unit of variance (currency)")
    a1.legend(fontsize=8)
    a2.plot(d.K, d.drho, label="dV/dρ")
    a2.plot(d.K, d.dxi, label="dV/dξ")
    a2.axhline(0, color="#999999", lw=0.8)
    a2.set_xlabel("strike K (currency per share)")
    a2.set_ylabel("price change per unit (currency)")
    a2.legend(fontsize=8)
    fig.suptitle("Heston four-way vega", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig


# ============================================================================ 7. statistics panel

@dataclass(frozen=True, kw_only=True, eq=False)
class XpReturnStatsData:
    """A seeded return series and its dlab.analytics statistics (drawdown, VaR / ES three ways, summary)."""

    returns: np.ndarray
    wealth: np.ndarray
    drawdown: np.ndarray
    summary: Mapping[str, float]
    var_table: Mapping[str, Mapping[str, float]]
    alpha: float
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "returns": "decimal per period", "wealth": "multiple of initial wealth", "drawdown": "decimal of peak wealth",
        "alpha": "tail probability", "summary": "see dlab.analytics.ReturnStats.units",
        "var_table": "decimal per period, losses positive"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("returns", "wealth", "drawdown"), ("alpha",))


def xp_return_stats_data(*, n: int = 1000, nu: float = 5.0, vol: float = 0.012, drift: float = 0.0004,
                         alpha: float = 0.025, seed: Any = 7) -> XpReturnStatsData:
    """Student-t daily returns (scaled to ``vol``) summarised by ``dlab.analytics`` (annualisation: sessions)."""
    from dlab._util.rng import make_rng
    from dlab.analytics import drawdown_path, historical_var_es, parametric_var_es, return_stats
    from dlab.core.daycount import SESSIONS_PER_YEAR
    rng, rng_diag = make_rng(seed)
    x = drift + vol * rng.standard_t(nu, size=n) / math.sqrt(nu / (nu - 2.0))
    s = return_stats(x, periods_per_year=SESSIONS_PER_YEAR, risk_free=0.0, target=0.0)
    dd = drawdown_path(x)
    var = {"historical": historical_var_es(x, alpha=(alpha,)),
           "normal": parametric_var_es(x, alpha=(alpha,), method="normal"),
           "Cornish-Fisher": parametric_var_es(x, alpha=(alpha,), method="cornish-fisher", n_boot=200, seed=seed)}
    table = {k: MappingProxyType({"VaR": float(v.var[0]), "ES": float(v.es[0]), "VaR lo": float(v.var_ci[0][0]),
                                  "VaR hi": float(v.var_ci[0][1])}) for k, v in var.items()}
    summary = {"ann. mean": s.ann_mean, "ann. vol": s.ann_vol, "Sharpe": s.sharpe, "Sortino": s.sortino,
               "max drawdown": s.max_drawdown, "drawdown periods": float(s.max_drawdown_duration),
               "Calmar": s.calmar, "skew G1": s.skewness_G1, "excess kurt. G2": s.excess_kurtosis_G2,
               "hit rate": s.hit_rate}
    return XpReturnStatsData(
        returns=x, wealth=dd.wealth, drawdown=dd.drawdown, summary=MappingProxyType(summary),
        var_table=MappingProxyType(table), alpha=alpha, measure="P", diagnostics={"seed": rng_diag.get("seed")},
        caption=(f"{n} seeded Student-t (nu {nu:g}) daily returns, vol {vol:g}, drift {drift:g}; statistics from "
                 f"dlab.analytics, annualised over {SESSIONS_PER_YEAR} sessions, risk-free 0; VaR / ES at alpha "
                 f"{alpha:g} (losses positive, bands at 95%)."))


def plot_xp_return_stats(d: XpReturnStatsData):
    plt = _plt()
    fig = plt.figure(figsize=(10.0, 3.8))
    g = fig.add_gridspec(1, 3, width_ratios=(1.3, 1.1, 0.9))
    a1, a2, a3 = fig.add_subplot(g[0]), fig.add_subplot(g[1]), fig.add_subplot(g[2])
    t = np.arange(1, d.wealth.size + 1)
    a1.plot(t, d.wealth, color="#4c72b0", label="wealth")
    a1.set_xlabel("period (session)")
    a1.set_ylabel("wealth (multiple of initial)")
    a1b = a1.twinx()
    a1b.fill_between(t, -d.drawdown, 0, color="#c44e52", alpha=0.3, label="drawdown")
    a1b.set_ylabel("drawdown (decimal of peak)")
    a2.hist(d.returns, bins=60, color="#8c8c8c", density=True)
    for (name, row), c in zip(d.var_table.items(), ("#c44e52", "#4c72b0", "#55a868")):
        a2.axvline(-row["VaR"], color=c, lw=1.2, label=f"{name} VaR {row['VaR']:.4f}")
        a2.axvline(-row["ES"], color=c, lw=1.0, ls=":")
    a2.set_xlabel("return per period (decimal)")
    a2.set_ylabel("density")
    a2.legend(fontsize=6, loc="upper left")
    a3.axis("off")
    rows = [[k, f"{v:.4g}"] for k, v in d.summary.items()]
    tbl = a3.table(cellText=rows, colLabels=["statistic", "value"], loc="center", cellLoc="left")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    fig.suptitle(f"Return and risk statistics (VaR dotted = ES, alpha {d.alpha:g})", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    return fig
