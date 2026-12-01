"""Variance-swap mark-to-market along one seeded price path (M03 chart ``vs_mtm_path``, tab "variance").

Purpose
    Show how a long variance swap struck at the fair strike is marked over its life: the realized variance accrued
    so far (a fixing of the simulated closes) plus the fair variance of the remaining period, discounted, minus the
    strike. Every mark comes from ``dlab.varswaps.mark_variance_swap``; the elapsed realized variance from
    ``dlab.varswaps.realized_variance``; the path from ``dlab.data.synthetic.gbm_paths``. Nothing the library
    provides is recomputed here.

Equations (var pts = 1e4 x decimal variance; n_t of N_exp returns elapsed; A sessions per year)
    S_i       exact log-Euler GBM, physical drift mu, realized vol sigma_real, dt = 1 / A        (measure P)
    sigma^2_{0,t} = 1e4 (A / n_t) sum_{i <= n_t} ln(S_i / S_{i-1})^2      (elapsed basis, ERRATA VS-04)
    K^2_{t,T} = 1e4 sigma_implied^2                                        (flat Black-Scholes implied vol: the
                fair variance of the remaining period on the realized basis, ERRATA VS-12, with the swap clock in
                sessions, tau_cal = N_rem / A, so the 1e4 sigma^2 tau_cal A / N_rem of VS-12 is 1e4 sigma^2)
    K         = 100 sigma_implied (vol pts): the swap is struck at the inception fair strike, so V_0 = 0
    DF_t      = exp(-r (N_exp - n_t) / A)                                   (settlement at expiry)
    V_t       = N_var DF_t [ (n_t / N_exp) sigma^2_{0,t} + ((N_exp - n_t) / N_exp) K^2_{t,T} - K^2 ]
    V_T       = N_var (sigma^2_{0,T} - K^2)      (DF_T = 1; the realized variance on the contract basis A / N_exp)
    N_var     = N_vega / (2 K)                                              (currency per var pt)

Units
    Prices in currency per share; V_t and its legs in currency; variances in var pts; vols in vol pts; time in
    sessions and in years (sessions / A).

Measures (mixed, ``measures``)
    ``price``: "P" (simulated with a physical drift). ``realized_vol_elapsed``: "P" (``realized_variance``).
    ``mtm``: ("traded", "Q-model:bs_flat") before expiry, as ``mark_variance_swap`` labels it (the realized leg is
    a traded fixing, the remaining leg a flat-BS fair variance); ``realized_leg`` and ``strike_leg``: "traded";
    ``remaining_leg`` and ``fair_vol_pts``: "Q-model:bs_flat". The final mark is ("traded",) in the library; the
    array label is the union.

Sources: SPEC_variance_swaps §3.1, §3.6; specs/COMPONENT_CATALOG.md VS.C03, VS.C07; ERRATA VS-04 (elapsed basis
    A/n_t), VS-05 (discounting), VS-12 (realized-basis remaining strike, annualization basis);
    docs/milestones/M03_visualization-complete/PLAN.md (chart 11, M02 Could tier).

Limitations
    The remaining fair variance is a flat Black-Scholes implied variance held constant along the path (no smile, no
    vol dynamics, no option-chain strip); the strike is that inception fair variance under continuous monitoring
    (no discrete-monitoring correction). Discounting uses one flat rate on the session clock (N_rem / A years), not a
    calendar ACT/365F curve. Uncapped swaps only. One path per call.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlVsMtmPathData", "gl_vs_mtm_path_data", "plot_gl_vs_mtm_path"]

FAIR_LABEL = "Q-model:bs_flat"

_UNITS = MappingProxyType({
    "n_obs": "count of elapsed close-to-close returns (sessions)",
    "t_years": "years (sessions / A)",
    "price": "currency per share",
    "mtm": "currency: V_t = N_var DF [w sigma^2_(0,t) + w_rem K^2_(t,T) - K^2]",
    "realized_leg": "currency: N_var DF (n_t / N_exp) sigma^2_(0,t)",
    "remaining_leg": "currency: N_var DF ((N_exp - n_t) / N_exp) K^2_(t,T)",
    "strike_leg": "currency: -N_var DF K^2",
    "discount_factor": "dimensionless discount factor to expiry",
    "realized_vol_elapsed": "vol pts (sqrt of 1e4 (A / n_t) sum r_i^2; NaN at n_t = 0)",
    "strike_vol_pts": "vol pts",
    "fair_vol_pts": "vol pts (flat Black-Scholes implied vol x 100)",
    "notional_vega": "currency per vol pt",
    "notional_variance": "currency per var pt",
    "final_mtm": "currency (payoff at expiry)",
    "S0": "currency per share",
    "sigma_real": "decimal per sqrt(year)",
    "sigma_implied": "decimal per sqrt(year)",
    "mu": "decimal per year, continuous (physical drift)",
    "r": "decimal per year, continuous",
    "N_exp": "count of expected returns",
    "A": "sessions per year",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlVsMtmPathData:
    """MTM path of a long variance swap on one simulated price path (module docstring)."""

    n_obs: np.ndarray
    t_years: np.ndarray
    price: np.ndarray
    mtm: np.ndarray
    realized_leg: np.ndarray
    remaining_leg: np.ndarray
    strike_leg: np.ndarray
    discount_factor: np.ndarray
    realized_vol_elapsed: np.ndarray
    strike_vol_pts: float
    fair_vol_pts: float
    notional_vega: float
    notional_variance: float
    final_mtm: float
    S0: float
    sigma_real: float
    sigma_implied: float
    mu: float
    r: float
    N_exp: int
    A: int
    caption: str
    measures: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({
        "price": ("P",), "realized_vol_elapsed": ("P",), "mtm": ("traded", FAIR_LABEL),
        "realized_leg": ("traded",), "remaining_leg": (FAIR_LABEL,), "strike_leg": ("traded",),
        "fair_vol_pts": (FAIR_LABEL,), "strike_vol_pts": ("traded",), "final_mtm": ("traded",)}))
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("t_years", "price", "mtm", "realized_leg", "remaining_leg", "strike_leg", "discount_factor",
                     "realized_vol_elapsed"),
              ("strike_vol_pts", "fair_vol_pts", "notional_vega", "notional_variance", "final_mtm", "S0",
               "sigma_real", "sigma_implied", "mu", "r"),
              ("N_exp", "A"), ("n_obs",))


def _pos(x: Any, name: str, *, strict: bool = True) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v) or (v <= 0.0 if strict else v < 0.0):
        raise ValueError(f"{name} must be finite and {'> 0' if strict else '>= 0'}, got {x!r}")
    return v


def _real(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    return v


def _int(x: Any, name: str, lo: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or int(x) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {x!r}")
    return int(x)


def gl_vs_mtm_path_data(*, S0: float = 100.0, sigma_real: float = 0.25, sigma_implied: float = 0.20,
                        mu: float = 0.05, r: float = 0.03, N_exp: int = 126, A: int = 252,
                        notional_vega: float = 100_000.0, seed: Any = 7) -> GlVsMtmPathData:
    """Mark a long variance swap (struck at the flat-BS fair strike 100 sigma_implied) at every close of one seeded
    GBM path with realized vol ``sigma_real``; see the module docstring for equations, units and labels."""
    from dlab.data.synthetic import gbm_paths
    from dlab.varswaps import VarSwapTerms, mark_variance_swap, realized_variance

    S0 = _pos(S0, "S0")
    sigma_real = _pos(sigma_real, "sigma_real", strict=False)
    sigma_implied = _pos(sigma_implied, "sigma_implied")
    mu, r = _real(mu, "mu"), _real(r, "r")
    N_exp = _int(N_exp, "N_exp", 2)
    A = _int(A, "A", 1)
    notional_vega = _pos(notional_vega, "notional_vega")

    K = 100.0 * sigma_implied
    fair_var = K * K                                   # 1e4 sigma_implied^2, realized basis (VS-12)
    terms = VarSwapTerms(strike_vol_pts=K, notional_vega=notional_vega, A=A, N_exp=N_exp)
    gp = gbm_paths(S0, mu, sigma_real, N_exp, 1.0 / A, 1, seed=seed, measure="P")
    price = np.asarray(gp.paths[0], dtype=float)

    n = N_exp + 1
    mtm, real_leg, rem_leg, strike_leg, dfs, rv = (np.empty(n) for _ in range(6))
    marks_measures: list[tuple[str, ...]] = []
    for k in range(n):
        df = math.exp(-r * (N_exp - k) / A)
        if k == 0:
            m = mark_variance_swap(terms, realized_elapsed=0.0, n_elapsed=0, fair_var_pts_remaining=fair_var,
                                   discount=df, fair_measure=FAIR_LABEL)
            rv[k] = math.nan
        else:
            rvar = realized_variance(price[:k + 1], A=A, N_exp=N_exp)
            m = mark_variance_swap(terms, realized_elapsed=rvar, fair_var_pts_remaining=fair_var, discount=df,
                                   fair_measure=FAIR_LABEL)
            rv[k] = rvar.vol_points_elapsed
        mtm[k], real_leg[k], rem_leg[k], strike_leg[k], dfs[k] = (
            m.value, m.realized_leg, m.remaining_leg, m.strike_leg, m.discount_factor)
        marks_measures.append(m.measures["value"])
    if not np.all(np.isfinite(mtm)):
        raise ValueError("mark_variance_swap returned a non-finite mark (unexpected for an uncapped swap)")

    n_obs = np.arange(n)
    final_vol = float(rv[-1])
    return GlVsMtmPathData(
        n_obs=n_obs, t_years=n_obs / A, price=price, mtm=mtm, realized_leg=real_leg, remaining_leg=rem_leg,
        strike_leg=strike_leg, discount_factor=dfs, realized_vol_elapsed=rv, strike_vol_pts=K,
        fair_vol_pts=K, notional_vega=notional_vega, notional_variance=terms.N_var, final_mtm=float(mtm[-1]),
        S0=S0, sigma_real=sigma_real, sigma_implied=sigma_implied, mu=mu, r=r, N_exp=N_exp, A=A,
        caption=(f"Long variance swap, vega notional {notional_vega:,.0f}, struck at the flat-BS fair strike "
                 f"{K:.2f} vol pts (sigma_I {sigma_implied:g}), {N_exp} sessions (A {A}), r {r:g}. One P path "
                 f"(mu {mu:g}, sigma {sigma_real:g}, seed {seed}); realized vol at expiry {final_vol:.2f} vol pts, "
                 f"payoff {mtm[-1]:,.0f}. Marks by dlab.varswaps.mark_variance_swap; the remaining fair variance "
                 f"is held at sigma_I^2 (no smile, no vol dynamics)."),
        diagnostics={"seed": seed, "path_seed_used": gp.diagnostics.get("seed"),
                     "mark_value_measures": tuple(dict.fromkeys(marks_measures)),
                     "engine": "dlab.varswaps.mark_variance_swap + realized_variance; dlab.data.synthetic.gbm_paths",
                     "assumptions": "flat BS fair variance; session clock for discounting; uncapped"})


def plot_gl_vs_mtm_path(d: GlVsMtmPathData):
    """Three stacked panels: the price path, elapsed realized vol against the strike, and the MTM (green above
    zero, red below) with the expiry payoff marked. Returns a new Figure."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (a1, a2, a3) = plt.subplots(3, 1, figsize=(7.5, 7.6), sharex=True,
                                     gridspec_kw={"height_ratios": (1.0, 1.0, 1.6)})
    x = d.n_obs
    a1.plot(x, d.price, color="#4c72b0", lw=1.2)
    a1.set_ylabel("spot (currency per share)")
    a1.set_xlabel("elapsed sessions n_t (count)")
    a1.set_title("Simulated price path (measure P)", fontsize=9)

    a2.plot(x, d.realized_vol_elapsed, color="#4c72b0", lw=1.2, label="realized vol to date")
    a2.axhline(d.strike_vol_pts, color="#c44e52", ls="--", lw=1, label=f"strike {d.strike_vol_pts:.2f}")
    a2.set_ylabel("vol (vol pts)")
    a2.legend(loc="upper right", fontsize=7)
    a2.set_xlabel("elapsed sessions n_t (count)")
    a2.set_title("Realized vol on the elapsed basis A/n_t", fontsize=9)

    a3.axhline(0.0, color="#888888", lw=0.8)
    a3.plot(x, d.mtm, color="#222222", lw=1.6, label="MTM V_t")
    a3.fill_between(x, 0.0, d.mtm, where=d.mtm >= 0, color="#55a868", alpha=0.18, lw=0)
    a3.fill_between(x, 0.0, d.mtm, where=d.mtm < 0, color="#c44e52", alpha=0.18, lw=0)
    a3.plot([x[-1]], [d.final_mtm], "o", color="#222222", ms=4, label=f"payoff at expiry {d.final_mtm:,.0f}")
    a3.set_xlabel(f"elapsed sessions n_t (of N_exp = {d.N_exp}; years = n_t / {d.A})")
    a3.set_ylabel("mark-to-market (currency)")
    a3.legend(loc="best", fontsize=7)
    a3.set_title("Long variance swap mark-to-market (traded fixing + Q-model:bs_flat fair variance)", fontsize=9)
    fig.suptitle("Variance-swap mark-to-market path", fontsize=11)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 0.97))
    return fig
