"""Fair variance strike against realised variance (M03 gallery chart ``fair_strike``; tab "variance").

A sweep of implied-vol levels sigma_k (k = 1..n_levels, evenly spaced on [sigma_low, sigma_high]). For each level:

* the **fair strike** (measure ``Q-model-free``) is replicated from a synthetic Black-Scholes chain at sigma_k
  (strikes F exp(z sigma_k sqrt(tau)), z on [-8, 8], ``n_strikes`` of them; calls and puts priced by
  ``dlab.models.black_scholes.price``) through ``dlab.varswaps.fair_strike_from_prices`` on the realised
  (session) basis: K_var = 1e4 sigma^2_MF tau A / N (ERRATA VS-12, VS-13). The closed form under the model,
  1e4 sigma_k^2 tau A / N (measure ``Q-model:bs``), is kept beside it;
* ``n_paths`` periods of ``n_sessions`` daily closes are simulated under P (``dlab.models.paths.simulate_paths``,
  exact GBM over the calendar tenor tau = calendar_days / 365, drift ``mu``, vol sigma_k - ``vol_premium``) and
  each period's realised variance is ``dlab.varswaps.realized_variance`` (log close-to-close, no mean,
  A / N_exp, var pts; measure ``P``).

The closed-form P expectation of the realised leg (exact GBM, log returns N((mu - s^2/2) dt, s^2 dt), dt = tau/N):
    E[RV] = 1e4 (A / N) N (s^2 dt + (mu - s^2/2)^2 dt^2) = 1e4 tau (A / N) (s^2 + (mu - s^2/2)^2 dt),
so with ``vol_premium = 0`` the mean of realised minus fair is only the small drift term (the Q-consistent case)
and with a vol premium it is about -1e4 tau (A/N) (sigma^2 - s^2): the variance risk premium of the simulation.
``mean_difference`` = mean over all periods of (realised - fair), var pts, with its standard error.

Sources: SPEC_variance_swaps §3.1, §3.3, §3.4; specs/COMPONENT_CATALOG.md VS.C03, VS.C04; ERRATA VS-04, VS-12,
VS-13; docs/milestones/M03_visualization-complete/PLAN.md (chart 12, M02 Could tier); docs/conventions.md §4, §10.

Limitations: flat Black-Scholes dynamics only (no smile, no jumps: the jump bias of the strip is
``dlab.varswaps.jump_bias``); one tenor; the periods of one level share the fair strike (a sweep, not a
time series of quotes); the strip's discretization error is in ``diagnostics["strip_error_var_pts"]``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlFairStrikeData", "gl_fair_strike_data", "plot_gl_fair_strike"]

_VP = "var pts (1e4 x decimal variance per year, session basis A/N)"
_UNITS = MappingProxyType({
    "sigma_implied": "decimal per sqrt(year)", "sigma_real": "decimal per sqrt(year)",
    "fair_var_pts": _VP, "fair_closed_form": _VP, "realised_var_pts": _VP, "realised_mean": _VP,
    "realised_se": _VP + " (Monte Carlo standard error)", "expected_realised": _VP,
    "mean_difference": _VP, "mean_difference_se": _VP + " (Monte Carlo standard error)",
    "tau": "years (ACT/365F)", "mu": "decimal per year, continuous", "r": "decimal per year, continuous",
    "q": "decimal per year, continuous", "vol_premium": "decimal per sqrt(year)",
    "n_sessions": "count of session returns", "A": "sessions per year", "n_paths": "count of periods per level",
    "n_strikes": "count of strikes",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlFairStrikeData:
    """Fair variance strikes (Q) and simulated realised variances (P) per implied-vol level."""

    sigma_implied: np.ndarray
    sigma_real: np.ndarray
    fair_var_pts: np.ndarray
    fair_closed_form: np.ndarray
    realised_var_pts: np.ndarray
    realised_mean: np.ndarray
    realised_se: np.ndarray
    expected_realised: np.ndarray
    mean_difference: float
    mean_difference_se: float
    tau: float
    mu: float
    r: float
    q: float
    vol_premium: float
    n_sessions: int
    A: int
    n_paths: int
    n_strikes: int
    caption: str
    measures: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({
        "fair_var_pts": "Q-model-free", "fair_closed_form": "Q-model:bs", "realised_var_pts": "P",
        "realised_mean": "P", "realised_se": "P", "expected_realised": "P", "sigma_real": "P",
        "sigma_implied": "Q-model:bs", "mean_difference": ("P", "Q-model-free"),
        "mean_difference_se": "P"}))
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("sigma_implied", "sigma_real", "fair_var_pts", "fair_closed_form", "realised_var_pts",
                     "realised_mean", "realised_se", "expected_realised"),
              ("mean_difference", "mean_difference_se", "tau", "mu", "r", "q", "vol_premium"),
              ("n_sessions", "A", "n_paths", "n_strikes"))


def _real(x: Any, name: str) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.integer, np.floating)) or not math.isfinite(x):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    return float(x)


def _int(x: Any, name: str, lo: int) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {x!r}")
    return int(x)


def gl_fair_strike_data(*, sigma_low: float = 0.12, sigma_high: float = 0.36, n_levels: int = 7,
                        vol_premium: float = 0.02, mu: float = 0.06, r: float = 0.03, q: float = 0.01,
                        n_sessions: int = 21, calendar_days: float = 30.0, n_paths: int = 60,
                        n_strikes: int = 121, seed: Any = 0) -> GlFairStrikeData:
    """Fair strike (model-free strip on a BS chain) against simulated realised variance, per vol level."""
    from dlab.models import black_scholes
    from dlab.models.paths import simulate_paths
    from dlab.varswaps import fair_strike_from_prices, realized_variance
    from dlab.varswaps.conventions import DEFAULT_ANNUALIZATION

    lo, hi = _real(sigma_low, "sigma_low"), _real(sigma_high, "sigma_high")
    if not 0.0 < lo < hi:
        raise ValueError(f"need 0 < sigma_low < sigma_high, got {lo!r}, {hi!r}")
    vp = _real(vol_premium, "vol_premium")
    if not 0.0 <= vp < lo:
        raise ValueError(f"vol_premium must lie in [0, sigma_low), got {vp!r}")
    mu, r, q = _real(mu, "mu"), _real(r, "r"), _real(q, "q")
    days = _real(calendar_days, "calendar_days")
    if days <= 0.0:
        raise ValueError(f"calendar_days must be > 0, got {days!r}")
    n_lv = _int(n_levels, "n_levels", 2)
    n_s = _int(n_sessions, "n_sessions", 2)
    n_p = _int(n_paths, "n_paths", 2)
    n_k = _int(n_strikes, "n_strikes", 11)
    A = int(DEFAULT_ANNUALIZATION)
    tau = days / 365.0
    dt = tau / n_s
    S0 = 100.0
    F, DF = S0 * math.exp((r - q) * tau), math.exp(-r * tau)
    child = [int(s) for s in np.random.default_rng(seed).integers(0, 2**63 - 1, size=n_lv)]

    sig = np.linspace(lo, hi, n_lv)
    s_real = sig - vp
    fair, closed, rv, exp_rv, err = (np.empty(n_lv), np.empty(n_lv), np.empty((n_lv, n_p)), np.empty(n_lv),
                                     np.empty(n_lv))
    for k, s in enumerate(sig):
        K = F * np.exp(np.linspace(-8.0, 8.0, n_k) * s * math.sqrt(tau))
        C = black_scholes.price(S0, K, tau, r, float(s), q, "call").price
        P = black_scholes.price(S0, K, tau, r, float(s), q, "put").price
        fs = fair_strike_from_prices(K, C, P, T_cal=tau, F=F, DF=DF, N_rem=n_s, A=A)
        fair[k] = fs.var_points
        err[k] = float(dict(fs.diagnostics.get("error_var_points", {})).get("discretization", float("nan")))
        closed[k] = 1e4 * s * s * tau * A / n_s
        paths = simulate_paths(S0, tau, n_s, n_p, model="gbm", mu=mu, sigma=float(s_real[k]), seed=child[k],
                               measure="P")
        rv[k] = [realized_variance(p, A=A, N_exp=n_s).var_points for p in paths.paths]
        sr = float(s_real[k])
        exp_rv[k] = 1e4 * tau * A / n_s * (sr * sr + (mu - 0.5 * sr * sr) ** 2 * dt)
    diff = rv - fair[:, None]
    md, md_se = float(diff.mean()), float(np.sqrt(np.sum(diff.var(axis=1, ddof=1) / n_p)) / n_lv)
    return GlFairStrikeData(
        sigma_implied=sig, sigma_real=s_real, fair_var_pts=fair, fair_closed_form=closed, realised_var_pts=rv,
        realised_mean=rv.mean(axis=1), realised_se=rv.std(axis=1, ddof=1) / math.sqrt(n_p),
        expected_realised=exp_rv, mean_difference=md, mean_difference_se=md_se, tau=tau, mu=mu, r=r, q=q,
        vol_premium=vp, n_sessions=n_s, A=A, n_paths=n_p, n_strikes=n_k,
        caption=(f"{n_lv} implied-vol levels {lo:g}-{hi:g}, {n_p} simulated periods each of {n_s} sessions over "
                 f"{days:g} calendar days. Fair strike: model-free strip on a Black-Scholes chain ({n_k} "
                 f"strikes; Q-model-free). Realised: P paths with drift {mu:g} and vol = implied - {vp:g} "
                 f"(measure P). Mean realised - fair = {md:.1f} var pts (SE {md_se:.1f}); 0 up to the drift "
                 f"term when vol_premium = 0."),
        diagnostics={"seed": seed, "child_seeds": tuple(child), "strip_error_var_pts": tuple(err.tolist()),
                     "S0": S0, "forward": F, "discount_factor": DF})


def plot_gl_fair_strike(d: GlFairStrikeData):
    """Scatter of realised (P) against fair (Q-model-free) variance per period, with the 45-degree line."""
    from dlab._util.compat import require_extra
    if not isinstance(d, GlFairStrikeData):
        raise ValueError(f"plot_gl_fair_strike needs a GlFairStrikeData, got {type(d).__name__}")
    plt = require_extra("matplotlib.pyplot")
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    n_lv, n_p = d.realised_var_pts.shape
    x = np.repeat(d.fair_var_pts, n_p)
    ax.scatter(x, d.realised_var_pts.ravel(), s=9, alpha=0.35, color="#4c72b0", label="realised, one period (P)")
    ax.errorbar(d.fair_var_pts, d.realised_mean, yerr=1.96 * d.realised_se, fmt="o", color="#c44e52", ms=5,
                capsize=3, label="mean realised +/- 1.96 SE")
    ax.plot(d.fair_var_pts, d.expected_realised, ls=":", color="#55a868", lw=1.4,
            label="E[realised] closed form (P)")
    top = float(max(d.fair_var_pts.max(), np.percentile(d.realised_var_pts, 99.5))) * 1.05
    ax.plot([0.0, top], [0.0, top], color="black", lw=1, label="45-degree line (realised = fair)")
    ax.set_xlim(0.0, top)
    ax.set_ylim(0.0, top)
    ax.set_xlabel("fair variance strike, model-free strip (var pts, Q-model-free)")
    ax.set_ylabel("realised variance (var pts, P)")
    ax.set_title(f"Fair variance strike against realised variance; mean realised - fair "
                 f"{d.mean_difference:.1f} var pts (SE {d.mean_difference_se:.1f})", fontsize=9)
    ax.legend(loc="upper left", fontsize=7)
    fig.text(0.01, 0.01, d.caption, fontsize=6.5, wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig
