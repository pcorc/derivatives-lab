"""VaR fan with the P-scenario sample (M03 gallery chart ``var_fan``; dashboard tab "labs").

Purpose
    The P-measure scenario P&L of a demo book drawn over horizons as a fan of quantile bands, with the VaR and
    ES markers of ``dlab.exposure.p_scenarios.var_report`` at every horizon, and, at the longest horizon, the
    tail view of ``dlab.viz.risk.risk_var_fan_data`` (the loss-quantile curve with the VaR CI). This module is
    the adapter docs/visualization.md asked for: ``risk_var_fan_data`` needs a ``VaRResult`` from
    ``var_report`` on a book, and the builder makes that book, snapshot and P sample.

Pipeline (every number comes from the library)
    1. ``volforecast.garch.simulate``: ``n_paths`` GARCH(1,1)-normal paths of ``horizon_max`` sessions under
       P, burn 0, started at σ²_0 = vol0² / 252 (per session), constant mean ``mu`` per session.
    2. For each horizon h = 1..horizon_max: ``p_scenarios.shocks_from_garch`` (ds = expm1(Σ_{i≤h} r_i)) with
       horizon_years = h · (7/5) / 365 (five sessions per seven calendar days, ACT/365F), then
       ``p_scenarios.var_report(book, snapshot, sample, financing="none", alpha=(alpha,), taylor_levels=())``:
       full revaluation of the book (sticky-strike IV held, τ rolled by horizon_years) under Q.
    3. Fan bands: lower P&L quantiles Q_p = −VaR_p via ``var_es`` (−X_(⌈np⌉)); upper quantiles Q_{1−p} via
       ``var_es`` of −P&L (the ⌈np⌉-th largest P&L); median by numpy.
    4. ``viz.risk.risk_var_fan_data`` on the longest-horizon ``VaRResult`` (field ``detail``).

Equations
    VaR_α = −X_(⌈nα⌉) (ascending order statistics of the finite P&L; losses positive, α the tail probability).
    ES_α (Acerbi-Tasche) = −(1/(nα)) [Σ_{i≤⌊nα⌋} X_(i) + (nα − ⌊nα⌋) X_(⌊nα⌋+1)].

Units
    P&L, quantiles, VaR, ES in currency for the whole position (multiplier 1: index points × units);
    horizons in sessions and ACT/365F years; probabilities dimensionless. ``units`` has an entry per numeric field.

Measures
    Mixed: the scenario law is P (GARCH simulation, label ``P``), every P&L is a revaluation under the pricing
    measures of ``var_report`` (``Q`` for options, ``traded`` for the equity leg). ``measures`` maps each P&L
    field to (P, *pricing measures); P and Q are never summed: the P law only selects the scenarios.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (Should chart 7); docs/visualization.md (VaR fan
    row); Phase 8 interface contract §10.1 (viz/risk.py); SPEC_heston_pq_box_rates §3.8, §6 A7; catalog
    HP.C15; ERRATA HP-21, GV-15 (as cited by dlab.exposure.p_scenarios / dlab.viz.risk);
    docs/conventions.md sections 4 and 7.

Limitations
    * Demo book fixed: 100 shares, +20 C105, −20 P95 (τ 0.25, IV 18% / 24% held), S 100, r 3%, q 1%.
    * The sample is not point in time (``reason`` "origin_state_unverified"): σ²_0 is a stated input, not a
      fitted ``sigma2_next``; the flag and reason are carried from ``var_report``.
    * Spot shocks only; r, q and implied vols held; financing "none"; transaction costs 0 (``var_report``).
    * The same simulated paths serve every horizon, so the fan is path-consistent, not independent per horizon.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlVarFanData", "gl_var_fan_data", "plot_gl_var_fan"]

_CUR = "currency for the whole position"
_BAND_PROBS = (0.01, 0.05, 0.25)
_ASOF = "2026-11-20T21:00:00Z"
_UND = "SPX"
_SESSIONS_PER_YEAR = 252.0
_DAYS_PER_SESSION = 7.0 / 5.0

_UNITS = MappingProxyType({
    "horizons": "sessions of the generator's clock",
    "horizon_years": "ACT/365F years (tau roll: sessions x 7/5 calendar days / 365)",
    "band_probs": "tail probability p of each band (lower edge Q_p, upper edge Q_(1-p))",
    "q_lower": f"{_CUR}: P&L quantile Q_p = -X_(ceil(np)) per band (rows) and horizon (columns)",
    "q_upper": f"{_CUR}: P&L quantile Q_(1-p) (ceil(np)-th largest) per band (rows) and horizon (columns)",
    "median": f"{_CUR}: median scenario P&L per horizon",
    "var": f"{_CUR}: VaR at alpha per horizon (losses positive)",
    "es": f"{_CUR}: ES at alpha per horizon (Acerbi-Tasche, losses positive)",
    "var_ci": f"{_CUR}: (lo, hi) binomial-rank VaR CI per horizon (rows = horizons)",
    "pnl": f"{_CUR}: full-revaluation scenario P&L (rows = horizons, columns = scenarios)",
    "base_value": f"{_CUR}: book value at the snapshot",
    "alpha": "tail probability of the VaR / ES markers (0.01 = 99% VaR)",
    "ci_level": "probability (confidence of the VaR CI)",
    "n_paths": "count of simulated paths",
    "vol0": "decimal per sqrt(year): start volatility sqrt(252 sigma2_0)",
    "mu": "log-return mean per session",
    "omega": "variance per session (GARCH constant)",
    "garch_alpha": "dimensionless (ARCH coefficient)",
    "garch_beta": "dimensionless (GARCH coefficient)",
    "point_in_time": "flag (bool)",
})

_PNL_FIELDS = ("q_lower", "q_upper", "median", "var", "es", "var_ci", "pnl", "base_value")


@dataclass(frozen=True, kw_only=True, eq=False)
class GlVarFanData:
    """Scenario P&L fan of the demo book over horizons, VaR / ES per horizon and the tail detail (risk view)."""

    horizons: np.ndarray
    horizon_years: np.ndarray
    band_probs: np.ndarray
    q_lower: np.ndarray
    q_upper: np.ndarray
    median: np.ndarray
    var: np.ndarray
    es: np.ndarray
    var_ci: np.ndarray
    pnl: np.ndarray
    base_value: float
    alpha: float
    ci_level: float
    n_paths: int
    vol0: float
    mu: float
    omega: float
    garch_alpha: float
    garch_beta: float
    model_id: str
    point_in_time: bool
    reason: str | None
    detail: Any
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("horizons", "horizon_years", "band_probs", "q_lower", "q_upper", "median", "var", "es",
                     "var_ci", "pnl"),
              ("base_value", "alpha", "ci_level", "vol0", "mu", "omega", "garch_alpha", "garch_beta"),
              ("n_paths",))


def _int_arg(x: Any, name: str, lo: int, hi: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or not lo <= int(x) <= hi:
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}], got {x!r}")
    return int(x)


def _float_arg(x: Any, name: str, lo: float, hi: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real number in ({lo:g}, {hi:g}), got {x!r}") from None
    if isinstance(x, (bool, np.bool_)) or not math.isfinite(v) or not lo < v < hi:
        raise ValueError(f"{name} must be a real number in ({lo:g}, {hi:g}), got {x!r}")
    return v


def gl_var_fan_data(*, horizon_max: int = 21, n_paths: int = 4000, alpha: float = 0.01, vol0: float = 0.20,
                    mu: float = 3e-4, garch_alpha: float = 0.08, garch_beta: float = 0.90,
                    seed: int = 0) -> GlVarFanData:
    """Fan of the demo book's P-scenario P&L over horizons 1..``horizon_max`` sessions (module docstring).

    ``vol0`` (annualised, sqrt(252 σ²_0)) sets the start variance and the GARCH constant
    ω = σ²_0 (1 − garch_alpha − garch_beta), so the long-run variance equals the start variance. Invalid input
    (horizon_max outside [1, 63], n_paths outside [200, 200000], alpha outside (0, 0.5), vol0 outside (0, 2),
    garch_alpha or garch_beta outside (0, 1), persistence ≥ 1, mu outside (-0.05, 0.05)) raises ValueError
    naming the argument.
    """
    from dlab.core.snapshot import MarketSnapshot
    from dlab.exposure.book import Book
    from dlab.exposure.p_scenarios import shocks_from_garch, var_es, var_report
    from dlab.viz.risk import risk_var_fan_data
    from dlab.volforecast import garch

    hmax = _int_arg(horizon_max, "horizon_max", 1, 63)
    n = _int_arg(n_paths, "n_paths", 200, 200_000)
    a = _float_arg(alpha, "alpha", 0.0, 0.5)
    v0 = _float_arg(vol0, "vol0", 0.0, 2.0)
    m = _float_arg(mu, "mu", -0.05, 0.05)
    ga = _float_arg(garch_alpha, "garch_alpha", 0.0, 1.0)
    gb = _float_arg(garch_beta, "garch_beta", 0.0, 1.0)
    if ga + gb >= 1.0:
        raise ValueError(f"garch_alpha + garch_beta must be < 1 (covariance stationary), got {ga + gb:g}")
    s2 = v0 * v0 / _SESSIONS_PER_YEAR
    omega = s2 * (1.0 - ga - gb)

    book = Book.from_arrays(position_id=["EQ", "C105", "P95"], instrument_id=["SPX-EQ", "C105", "P95"],
                            underlying_id=_UND, quantity=[100.0, 20.0, -20.0], multiplier=1.0, as_of=_ASOF,
                            kind=["equity", "option", "option"], right=["", "call", "put"],
                            style=["", "european", "european"], strike=[np.nan, 105.0, 95.0],
                            expiry=[np.nan, 0.25, 0.25])
    snap = MarketSnapshot(_ASOF, {_UND: 100.0}, 0.03, div_yield={_UND: 0.01},
                          implied_vol={"C105": 0.18, "P95": 0.24}, source="gl_var_fan demo (synthetic)")
    spec = garch.GarchSpec(p=1, o=0, q=1, dist="normal", mean="constant")
    sim = garch.simulate(spec, {"mu": m, "omega": omega, "alpha[1]": ga, "beta[1]": gb}, hmax, n_paths=n,
                         burn=0, sigma2_0=s2, seed=seed)

    horizons = np.arange(1, hmax + 1)
    years = horizons * _DAYS_PER_SESSION / 365.0
    bp = np.array(_BAND_PROBS)
    q_lo = np.full((bp.size, hmax), np.nan)
    q_hi = np.full((bp.size, hmax), np.nan)
    med = np.full(hmax, np.nan)
    var = np.full(hmax, np.nan)
    es = np.full(hmax, np.nan)
    ci = np.full((hmax, 2), np.nan)
    pnl = np.full((hmax, n), np.nan)
    res = None
    for j, h in enumerate(horizons):
        sample = shocks_from_garch(sim, underlying=_UND, horizon_sessions=int(h), horizon_years=float(years[j]))
        res = var_report(book, snap, sample, financing="none", alpha=(a,), taylor_levels=())
        x = np.asarray(res.pnl, dtype=np.float64)
        pnl[j, :x.size] = x
        fin = x[np.isfinite(x)]
        var[j], es[j] = res.var[a], res.es[a]
        ci[j] = res.var_ci[a]
        if fin.size:
            lo = var_es(fin, alpha=tuple(bp))
            hi = var_es(-fin, alpha=tuple(bp))
            q_lo[:, j] = [-lo["var"][p] for p in bp]
            q_hi[:, j] = [hi["var"][p] for p in bp]
            med[j] = float(np.median(fin))
    detail = risk_var_fan_data(res)
    label = (res.distribution_measure,) + tuple(res.pricing_measures)
    n_bad = int(np.count_nonzero(~np.isfinite(pnl)))
    caption = (f"Demo book (100 shares, +20 C105, -20 P95, tau 0.25 y, IV 18%/24% held, S 100, r 3%, q 1%) "
               f"revalued in full on {n} GARCH(1,1)-normal P paths (vol0 {v0:g}, mu {m:g}/session, alpha "
               f"{ga:g}, beta {gb:g}; seed {seed}); horizons 1..{hmax} sessions (7/5 calendar days each, "
               f"ACT/365F). Bands: P&L quantiles {', '.join(f'{p:g}/{1 - p:g}' for p in bp)}; markers: "
               f"-VaR and -ES at alpha {a:g} ({100 * (1 - a):g}%). At {hmax} sessions: VaR {var[-1]:.2f}, ES "
               f"{es[-1]:.2f}. Financing none, transaction costs 0, point in time {res.point_in_time}"
               + ("" if res.reason is None else f" ({res.reason})") + f". Units: {_CUR}.")
    return GlVarFanData(
        horizons=horizons, horizon_years=years, band_probs=bp, q_lower=q_lo, q_upper=q_hi, median=med, var=var,
        es=es, var_ci=ci, pnl=pnl, base_value=res.base_value, alpha=a, ci_level=res.ci_level, n_paths=n, vol0=v0,
        mu=m, omega=omega, garch_alpha=ga, garch_beta=gb, model_id=res.model_id, point_in_time=res.point_in_time,
        reason=res.reason, detail=detail, caption=caption, measures={k: label for k in _PNL_FIELDS},
        diagnostics={"source": "dlab.exposure.p_scenarios.var_report / var_es; dlab.viz.risk.risk_var_fan_data",
                     "seed": seed, "n_nonfinite_pnl": n_bad, "distribution_measure": res.distribution_measure,
                     "pricing_measures": tuple(res.pricing_measures)})


def plot_gl_var_fan(d: GlVarFanData):
    """Left: P&L fan over horizons (quantile bands, median, -VaR and -ES markers). Right: loss-quantile tail at
    the longest horizon from the ``risk_var_fan_data`` detail, with the VaR CI and ES. Returns the Figure."""
    if not isinstance(d, GlVarFanData):
        raise ValueError(f"d must be a GlVarFanData (from gl_var_fan_data), got {type(d).__name__}")
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (ax, tail) = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": (1.6, 1.0)})
    h = d.horizons
    shades = ("#c6dbef", "#9ecae1", "#6baed6")
    for i, p in enumerate(d.band_probs):
        ax.fill_between(h, d.q_lower[i], d.q_upper[i], color=shades[i % len(shades)], lw=0,
                        label=f"P&L {p:g}-{1 - p:g} quantile band")
    ax.plot(h, d.median, color="#08306b", lw=1.4, label="median P&L")
    ax.plot(h, -d.var, color="#c44e52", marker="o", ms=3, lw=1.2, label=f"-VaR (alpha {d.alpha:g})")
    ax.plot(h, -d.es, color="#8c2d04", marker="D", ms=3, lw=1.0, ls="--", label=f"-ES (alpha {d.alpha:g})")
    ax.axhline(0.0, color="0.5", lw=0.6)
    ax.set_xlabel("horizon (sessions; 7/5 calendar days each)")
    ax.set_ylabel(f"scenario P&L ({_CUR})")
    ax.set_title("P-scenario P&L fan of the demo book", fontsize=10)
    y0, y1 = ax.get_ylim()
    ax.set_ylim(y0, y1 + 0.45 * (y1 - y0))
    ax.legend(loc="upper left", ncol=2, fontsize=7, frameon=False)
    t = d.detail
    tail.plot(t.probs, t.loss_q_full, color="#4c72b0", lw=1.6, label="loss quantile -Q_p (full revaluation)")
    for j, a in enumerate(t.alpha):
        tail.errorbar([a], [t.var[j]], yerr=[[t.var[j] - t.var_ci[j, 0]], [t.var_ci[j, 1] - t.var[j]]], fmt="o",
                      color="#c44e52", ms=4, capsize=3, label=f"VaR {1 - a:.4g} with {t.ci_level:g} CI")
        tail.plot([a], [t.es[j]], marker="D", ls="none", color="#8c2d04", ms=4, label=f"ES {1 - a:.4g}")
    tail.set_xscale("log")
    tail.invert_xaxis()
    tail.set_xlabel("tail probability p (dimensionless, log scale)")
    tail.set_ylabel(f"loss quantile -Q_p ({_CUR})")
    tail.set_title(f"Tail at {int(d.horizons[-1])} sessions (viz.risk)", fontsize=10)
    tail.legend(fontsize=7, frameon=False)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    return fig
