"""Mincer-Zarnowitz scatter of variance forecasts against realised variance (M03 gallery, id ``mincer_zarnowitz``).

One seeded GARCH(1,1)-normal return series (``dlab.volforecast.garch.simulate``, measure P) is forecast one
session ahead by two forecasters of ``dlab.volforecast``:

* ``garch11-normal``: the true conditional variance sigma²_t of the simulation (the GARCH(1,1) forecast at the
  data-generating parameters; ``SimulatedGarch.sigma2``), an efficient forecast, so b should be near 1;
* ``ewma``: the RiskMetrics EWMA path (``volforecast.ewma.ewma_variance``, lambda ``lam``).

The realised-variance proxy is the squared return eps²_t (decimal² per session, label P). For each forecaster
the Mincer-Zarnowitz levels regression

    eps²_t = a + b * f_t + u_t,

and its Bartlett-HAC Wald test of (a, b) = (0, 1) come from the library
(``volforecast.evaluation.mincer_zarnowitz(form="ols")``); R² is the library's ``diagnostics["r2"]``. The
inferential Patton-Sheppard form (``form="gls"``) p-value is reported alongside, because the levels Wald test is
oversized with a squared-return proxy (ERRATA GV-26). Nothing is re-estimated in this module.

Point in time: the EWMA (and backcast) start uses the first min(75, n) returns (VF3), so the first ``WARMUP`` =
75 sessions are dropped from the regression; every remaining forecast uses only returns before its session.

Units: returns decimal per session; variances decimal² per session; a in decimal² per session; b and R²
dimensionless; Wald statistic chi²(2); p-values probabilities. Measures: forecasts ``P-forecast:<model_id>``,
proxy ``P``.

Limitations: one simulated path and a noisy squared-return proxy, so R² is small by construction (the proxy's
noise, not a bad forecast); the scatter is in levels, dominated by a few large squared returns.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (Should chart, Mincer-Zarnowitz scatter); Phase 6
contract section 6.1 (VF10); ERRATA GV-26; Mincer and Zarnowitz (1969); Patton and Sheppard (2009).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlMincerZarnowitzData", "gl_mincer_zarnowitz_data", "plot_gl_mincer_zarnowitz"]

#: sessions dropped at the start (the backcast window of VF3, so the remaining forecasts are point in time)
WARMUP = 75

_VAR = "decimal^2 per session"
_UNITS = MappingProxyType({
    "proxy": _VAR + " (squared return)", "forecasts": _VAR + " (one-session-ahead forecast, one row per forecaster)",
    "a": _VAR + " (MZ intercept, levels form)", "b": "dimensionless (MZ slope; 1 for an unbiased forecast)",
    "r2": "dimensionless (R² of the levels regression)", "wald": "chi-squared(2) statistic (HAC, levels form)",
    "pvalue": "probability (Wald test of a = 0, b = 1, levels form)",
    "pvalue_gls": "probability (Wald test of a = 0, b = 1, Patton-Sheppard form)",
    "n": "count of simulated sessions", "nobs": "count of sessions in the regression",
    "omega": _VAR, "alpha": "dimensionless", "beta": "dimensionless", "lam": "dimensionless (EWMA decay)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlMincerZarnowitzData:
    """Proxy, forecasts and the Mincer-Zarnowitz coefficients per forecaster (row i of every array)."""

    forecasters: tuple[str, ...]
    proxy: np.ndarray
    forecasts: np.ndarray
    a: np.ndarray
    b: np.ndarray
    r2: np.ndarray
    wald: np.ndarray
    pvalue: np.ndarray
    pvalue_gls: np.ndarray
    n: int
    nobs: int
    omega: float
    alpha: float
    beta: float
    lam: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("proxy", "forecasts", "a", "b", "r2", "wald", "pvalue", "pvalue_gls"),
              ("omega", "alpha", "beta", "lam"), ("n", "nobs"))


def gl_mincer_zarnowitz_data(*, n: int = 1000, omega: float = 2e-6, alpha: float = 0.08, beta: float = 0.90,
                             lam: float = 0.94, seed: Any = 11) -> GlMincerZarnowitzData:
    """Simulate GARCH(1,1)-normal returns, forecast them two ways, regress eps² on each forecast (library MZ).

    ``n`` sessions (int > ``WARMUP`` + 10); ``omega`` > 0 (decimal² per session), ``alpha``, ``beta`` >= 0 with
    alpha + beta < 1; ``lam`` in (0, 1); ``seed`` int or Generator. Invalid values raise ValueError.
    """
    from dlab.volforecast.evaluation import mincer_zarnowitz
    from dlab.volforecast.ewma import ewma_variance
    from dlab.volforecast.garch import GarchSpec, simulate

    if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or n < WARMUP + 10:
        raise ValueError(f"n must be an int >= {WARMUP + 10} (warm-up {WARMUP} plus a regression sample), got {n!r}")
    for name, v in (("omega", omega), ("alpha", alpha), ("beta", beta), ("lam", lam)):
        if isinstance(v, bool) or not isinstance(v, (int, float, np.floating, np.integer)) or not math.isfinite(v):
            raise ValueError(f"{name} must be a finite real number, got {v!r}")
    if not omega > 0.0:
        raise ValueError(f"omega must be > 0 (decimal^2 per session), got {omega!r}")
    if alpha < 0.0 or beta < 0.0 or not alpha + beta < 1.0:
        raise ValueError(f"alpha and beta must be >= 0 with alpha + beta < 1 (stationary), got {alpha!r}, {beta!r}")
    if not 0.0 < lam < 1.0:
        raise ValueError(f"lam must lie in (0, 1), got {lam!r}")
    n = int(n)

    spec = GarchSpec()
    sim = simulate(spec, {"omega": float(omega), "alpha[1]": float(alpha), "beta[1]": float(beta)}, n, seed=seed)
    ret = np.asarray(sim.returns[0], float)
    f_garch = np.asarray(sim.sigma2[0], float)
    ew = ewma_variance(ret, lam=float(lam))
    f_ewma = np.asarray(ew.sigma2, float)

    keep = slice(WARMUP, n)
    proxy = ret[keep] ** 2
    ids = (spec.model_id, ew.model_id)
    fc = np.vstack([f_garch[keep], f_ewma[keep]])
    rows: dict[str, list[float]] = {k: [] for k in ("a", "b", "r2", "wald", "pvalue", "pvalue_gls")}
    for mid, f in zip(ids, fc):
        mz = mincer_zarnowitz(proxy, f, form="ols", forecast_label="P-forecast:" + mid, proxy_label=sim.measure)
        gls = mincer_zarnowitz(proxy, f, form="gls", forecast_label="P-forecast:" + mid, proxy_label=sim.measure)
        rows["a"].append(mz.a)
        rows["b"].append(mz.b)
        rows["r2"].append(float(mz.diagnostics["r2"]))
        rows["wald"].append(mz.wald)
        rows["pvalue"].append(mz.pvalue)
        rows["pvalue_gls"].append(gls.pvalue)
    flabels = tuple("P-forecast:" + m for m in ids)
    per_forecaster = flabels + (sim.measure,)
    measures = {"proxy": (sim.measure,), "forecasts": flabels,
                **{k: per_forecaster for k in ("a", "b", "r2", "wald", "pvalue", "pvalue_gls")},
                "omega": (sim.measure,), "alpha": (sim.measure,), "beta": (sim.measure,), "lam": (flabels[1],)}
    fits = "; ".join(f"{m}: a {a:.2e}, b {b:.3f}, R² {r:.3f}, p {p:.3f} (PS p {pg:.3f})"
                     for m, a, b, r, p, pg in zip(ids, rows["a"], rows["b"], rows["r2"], rows["pvalue"],
                                                  rows["pvalue_gls"]))
    return GlMincerZarnowitzData(
        forecasters=ids, proxy=proxy, forecasts=fc, **{k: np.array(v) for k, v in rows.items()},
        n=n, nobs=n - WARMUP, omega=omega, alpha=alpha, beta=beta, lam=lam, measures=measures,
        diagnostics={"seed": sim.diagnostics.get("seed"), "warmup": WARMUP, "mz_lags": mz.lags},
        caption=(f"Seeded GARCH(1,1)-normal path, {n} sessions (omega {omega:g}, alpha {alpha:g}, beta {beta:g}); "
                 f"first {WARMUP} dropped (backcast window). Proxy eps² regressed on each forecast "
                 f"(dlab.volforecast.evaluation.mincer_zarnowitz, HAC Wald of a = 0, b = 1). {fits}. The levels "
                 "p-value is oversized with a squared-return proxy (GV-26); PS = Patton-Sheppard form."))


#: display scaling of the variance axes only (decimal² per session -> 1e-4 decimal² per session); data stay raw
_SCALE = 1e4


def plot_gl_mincer_zarnowitz(d: GlMincerZarnowitzData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    k = len(d.forecasters)
    fig, axes = plt.subplots(1, k, figsize=(4.6 * k, 4.0), squeeze=False)
    colors = ("#4c72b0", "#dd8452", "#55a868")
    for i, ax in enumerate(axes[0]):
        f, y = d.forecasts[i] * _SCALE, d.proxy * _SCALE
        ax.scatter(f, y, s=6, alpha=0.35, color=colors[i % 3], label="sessions")
        lo, hi = 0.0, float(np.max(f)) * 1.05
        x = np.array([lo, hi])
        ax.plot(x, x, color="#333333", ls="--", lw=1, label="45-degree line")
        ax.plot(x, d.a[i] * _SCALE + d.b[i] * x, color="#c44e52", lw=1.6,
                label=f"MZ fit a {d.a[i]:.1e} decimal²/session, b {d.b[i]:.2f}")
        top = float(np.quantile(y, 0.995)) * 1.1
        ax.set_ylim(0.0, top)
        clipped = int(np.sum(y > top))
        if clipped:  # say so rather than hide the largest squared returns silently (the fit uses all of them)
            ax.text(0.98, 0.98, f"{clipped} session(s) above the y-range (in the fit)", transform=ax.transAxes,
                    ha="right", va="top", fontsize=7, color="#555555")
        ax.set_xlim(lo, hi)
        ax.set_xlabel(f"{d.forecasters[i]} forecast variance (1e-4 decimal² / session)", fontsize=8)
        ax.set_ylabel("realised variance eps² (1e-4 decimal² / session)", fontsize=8)
        ax.set_title(f"{d.forecasters[i]}: R² {d.r2[i]:.3f}, Wald p {d.pvalue[i]:.3f} "
                     f"(PS p {d.pvalue_gls[i]:.3f})", fontsize=9)
        ax.legend(fontsize=7, loc="upper left")
    fig.suptitle("Mincer-Zarnowitz scatter of forecasts against realised variance", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=6.5, wrap=True)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    return fig
