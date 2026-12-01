"""Diebold-Mariano matrix and QLIKE / MSE loss table (M03 gallery chart ``gl_dm_matrix``; Should tier item 4).

``gl_dm_matrix_data`` simulates a seeded GARCH(1,1) return series (``volforecast.garch.simulate``, a known data
generating process, measure P), evaluates five forecasters point in time on a rolling origin
(``volforecast.evaluation.evaluate``) and collects

* the pairwise Diebold-Mariano matrix on the Patton QLIKE losses at one horizon (``EvaluationResult.dm[H]``:
  entry (i, j) tests loss_i - loss_j, negative = row model more accurate; antisymmetric, NaN diagonal; uniform
  kernel with L = H - 1 lags plus the Harvey-Leybourne-Newbold correction, two-sided p from t_{n-1});
* the mean-loss table (``analytics.quality.forecast_loss_table``): Patton QLIKE h/f + ln f, normalized QLIKE
  h/f - ln(h/f) - 1 and MSE (h - f)^2 on total variance over (t, t + H].

Forecasters (all library ``base.Forecaster`` objects except ``hist``):

* ``garch-true``  ``garch.ParamForecaster`` at the true simulation parameters (the oracle model);
* ``garch-fit``   ``garch.GarchForecaster`` (QMLE re-fitted every ``refit_every`` origins on the window);
* ``ewma``        ``ewma.EWMAForecaster`` (RiskMetrics lambda 0.94);
* ``har-var``     ``roughvol.benchmarks.HARForecaster`` in variance space on the squared-return series;
* ``hist``        the rolling sample second moment of the last ``hist_window`` returns, flat over the horizon,
  supplied through ``evaluation.PathForecaster`` (row t uses r[t - hist_window + 1 .. t] only: point in time).

The proxy is the squared return (passed as the ``rv`` series, so HAR sees the same proxy); the evaluator slices
every window at its origin, so no forecaster sees data after the origin (``point_in_time`` is reported).

Units: proxies, targets and forecasts decimal^2 (total variance over H sessions, unannualized); Patton QLIKE
ln(decimal^2) plus a ratio; normalized QLIKE dimensionless; MSE decimal^4; DM statistics dimensionless; p-values
probabilities. Labels: forecasts ``P-forecast:<model>``, the target series ``P`` (mixed on DM and losses).

Limitations: one simulated path, so the DM p-values are those of a single sample (no size study); the squared
return is a noisy proxy, so most pairs are not significantly different at 5% (that is the expected behaviour,
Patton 2011); ``ParamForecaster`` labels itself by the spec's model id (``P-forecast:garch11-normal``), so the
true-parameter and fitted GARCH models share one measure label although their ids differ.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (Should 5 / chart 4); dlab.volforecast.evaluation
(contract VF7-VF10); SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST Track V §3.9; ERRATA GV-24 (QLIKE forms), GV-25 (DM
kernel / HLN); docs/conventions.md §4 (labels) and VF8-VF10 evaluation defaults; Diebold and Mariano (1995);
Harvey, Leybourne and Newbold (1997); Patton (2011).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlDmMatrixData", "gl_dm_matrix_data", "plot_gl_dm_matrix"]

_UNITS = MappingProxyType({
    "dm_stat": "dimensionless (Diebold-Mariano statistic of loss_i - loss_j, Patton QLIKE)",
    "dm_stat_hln": "dimensionless (Harvey-Leybourne-Newbold corrected statistic of loss_i - loss_j)",
    "dm_pvalue": "probability (two-sided, t with n - 1 degrees of freedom on the HLN statistic)",
    "n_pairwise": "origins where both losses are finite",
    "qlike_patton": "ln(decimal^2) plus a dimensionless ratio (mean Patton QLIKE h/f + ln f on total variance)",
    "qlike_normalized": "dimensionless (mean normalized QLIKE h/f - ln(h/f) - 1)",
    "mse": "decimal^4 (mean squared error of total variance)",
    "n": "origins (finite rows used)",
    "returns": "decimal log return per session",
    "horizon": "sessions after the origin", "window": "sessions (rolling estimation window)",
    "hist_window": "sessions (rolling sample-variance window)", "refit_every": "origins between GARCH refits",
    "omega": "decimal^2 per session", "alpha": "dimensionless", "beta": "dimensionless",
    "ann_vol": "decimal per sqrt(year) (unconditional volatility of the simulation, 252 sessions)",
    "significance": "probability (two-sided test size for the marks)",
    "origins": "series index of each forecast origin",
    "target_tv": "decimal^2 (squared-return proxy summed over (t, t + H])",
    "forecast_tv": "decimal^2 (forecast total variance over (t, t + H]; rows follow models)",
    "loss_patton": "ln(decimal^2) plus a dimensionless ratio (Patton QLIKE per origin; rows follow models)",
    "point_in_time": "flag: True when every forecast used data up to its origin only",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlDmMatrixData:
    """Pairwise DM statistics and mean losses of five variance forecasters on a simulated GARCH(1,1) series."""

    models: tuple[str, ...]
    model_labels: tuple[str, ...]
    dm_stat: np.ndarray
    dm_stat_hln: np.ndarray
    dm_pvalue: np.ndarray
    n_pairwise: np.ndarray
    qlike_patton: np.ndarray
    qlike_normalized: np.ndarray
    mse: np.ndarray
    n: np.ndarray
    returns: np.ndarray
    origins: np.ndarray
    target_tv: np.ndarray
    forecast_tv: np.ndarray
    loss_patton: np.ndarray
    horizon: int
    window: int
    hist_window: int
    refit_every: int
    omega: float
    alpha: float
    beta: float
    ann_vol: float
    significance: float
    point_in_time: bool
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("dm_stat", "dm_stat_hln", "dm_pvalue", "n_pairwise", "qlike_patton", "qlike_normalized", "mse",
                     "n", "returns", "target_tv", "forecast_tv", "loss_patton"),
              ("omega", "alpha", "beta", "ann_vol", "significance"), ("horizon", "window", "hist_window", "refit_every"),
              ("origins",))


def _hist_table(r: np.ndarray, w: int, H: int) -> np.ndarray:
    """Row t: mean of r[t - w + 1 .. t]^2 (NaN before w observations), flat over horizons 1..H (point in time)."""
    c = np.concatenate(([0.0], np.cumsum(r * r)))
    tab = np.full((r.size, H), np.nan)
    t = np.arange(w - 1, r.size)
    tab[t, :] = ((c[t + 1] - c[t + 1 - w]) / w)[:, None]
    return tab


def _int_param(x: Any, name: str, lower: int) -> int:
    if isinstance(x, bool) or not isinstance(x, (int, np.integer)) or int(x) < lower:
        raise ValueError(f"{name} must be an int >= {lower}, got {x!r}")
    return int(x)


def _float_param(x: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(x, bool) or not isinstance(x, (int, float, np.floating, np.integer)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not (math.isfinite(v) and lo < v < hi):
        raise ValueError(f"{name} must lie in ({lo:g}, {hi:g}), got {v!r}")
    return v


def gl_dm_matrix_data(*, n: int = 750, alpha: float = 0.12, beta: float = 0.86, ann_vol: float = 0.20,
                      horizon: int = 1, window: int = 250, hist_window: int = 60, refit_every: int = 250,
                      significance: float = 0.05, seed: Any = 3) -> GlDmMatrixData:
    """Rolling-origin evaluation of five forecasters on a seeded GARCH(1,1) series (see the module docstring).

    ``alpha`` / ``beta`` the GARCH(1,1) ARCH and GARCH coefficients (alpha + beta < 1), ``ann_vol`` the
    unconditional annualised volatility (omega = ann_vol^2 / 252 (1 - alpha - beta)); ``n`` sessions simulated
    after a 500-session burn-in; origins t = window - 1, ..., n - 1 - horizon. Invalid input raises ValueError.
    """
    from dlab.analytics.quality import forecast_loss_table
    from dlab.core.daycount import SESSIONS_PER_YEAR
    from dlab.roughvol.benchmarks import HARForecaster
    from dlab.volforecast import evaluation, ewma, garch

    a = _float_param(alpha, "alpha", 0.0, 1.0)
    b = _float_param(beta, "beta", 0.0, 1.0)
    if not a + b < 1.0:
        raise ValueError(f"alpha + beta must be < 1 (covariance-stationary GARCH), got {a + b!r}")
    vol = _float_param(ann_vol, "ann_vol", 0.0, 5.0)
    sig = _float_param(significance, "significance", 0.0, 1.0)
    H = _int_param(horizon, "horizon", 1)
    W = _int_param(window, "window", 60)
    hw = _int_param(hist_window, "hist_window", 2)
    if hw > W:
        raise ValueError(f"hist_window must be <= window ({W}), got {hw}")
    re = _int_param(refit_every, "refit_every", 1)
    N = _int_param(n, "n", 1)
    if N < W + H + 50:
        raise ValueError(f"n must be >= window + horizon + 50 = {W + H + 50} (at least 50 origins), got {N}")

    spec = garch.GarchSpec()
    omega = vol * vol / SESSIONS_PER_YEAR * (1.0 - a - b)
    params = {"omega": omega, "alpha[1]": a, "beta[1]": b}
    sim = garch.simulate(spec, params, N, seed=seed)
    r = np.array(sim.returns[0])
    fcs = [garch.ParamForecaster(spec, params, forecaster_id="garch-true"),
           garch.GarchForecaster(spec, forecaster_id="garch-fit"),
           ewma.EWMAForecaster(),
           HARForecaster(window=W, space="var", refit_every=re),
           evaluation.PathForecaster(_hist_table(r, hw, H), forecaster_id="hist")]
    res = evaluation.evaluate(fcs, returns=r, rv=r * r, proxy="rv", horizons=(H,), window=W, refit_every=re)
    dm = res.dm[H]
    table = forecast_loss_table(res)
    models = tuple(dm.models)
    labels = tuple(res.diagnostics["rolling"]["measure_by_model"][m] for m in models)
    mixed = tuple(dict.fromkeys(labels)) + (res.diagnostics["proxy_measure"],)
    if tuple(table.model_id) != models:
        raise ValueError("internal: loss-table rows do not follow the DM model order")  # pragma: no cover
    best = models[int(np.argmin(table.qlike_patton))]
    n_sig = int(np.count_nonzero(np.triu(dm.pvalue < sig, 1)))
    return GlDmMatrixData(
        models=models, model_labels=labels, dm_stat=np.array(dm.stat), dm_stat_hln=np.array(dm.stat_hln),
        dm_pvalue=np.array(dm.pvalue), n_pairwise=np.array(dm.n_pairwise, dtype=float),
        qlike_patton=np.array(table.qlike_patton), qlike_normalized=np.array(table.qlike_normalized),
        mse=np.array(table.mse), n=np.array(table.n), returns=r, origins=np.array(res.origins),
        target_tv=np.array(res.target_tv[H]), forecast_tv=np.vstack([res.forecast_tv[k][H] for k in models]),
        loss_patton=np.vstack([res.loss[k][H]["patton"] for k in models]), horizon=H, window=W, hist_window=hw,
        refit_every=re, omega=omega, alpha=a, beta=b, ann_vol=vol, significance=sig,
        point_in_time=res.point_in_time,
        measures=MappingProxyType({k: mixed for k in ("dm_stat", "dm_stat_hln", "dm_pvalue", "qlike_patton",
                                                       "qlike_normalized", "mse", "forecast_tv", "loss_patton")}
                              | {"returns": ("P",), "target_tv": (res.diagnostics["proxy_measure"],)}),
        diagnostics={"seed": sim.diagnostics["seed"], "dm_pairs": dm.diagnostics["pairs"], "proxy": res.proxy,
                     "n_origins": int(res.origins.size), "first_origin": int(res.origins[0]),
                     "lookahead": res.lookahead, "refit_failures_garch": tuple(fcs[1].refit_failures)},
        caption=(f"Seeded GARCH(1,1) (alpha {a:g}, beta {b:g}, unconditional vol {vol:g}/yr), {N} sessions; "
                 f"rolling origin, window {W}, horizon {H}, {res.origins.size} origins, point in time "
                 f"{res.point_in_time}; proxy r^2. DM on Patton QLIKE (uniform kernel, HLN, t_(n-1)); "
                 f"{n_sig} of {len(models) * (len(models) - 1) // 2} pairs significant at {sig:g}; "
                 f"lowest mean QLIKE: {best}."))


def plot_gl_dm_matrix(d: GlDmMatrixData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    m = len(d.models)
    fig = plt.figure(figsize=(11.0, 4.4))
    g = fig.add_gridspec(1, 2, width_ratios=(1.0, 1.15))
    a1, a2 = fig.add_subplot(g[0]), fig.add_subplot(g[1])
    stat = d.dm_stat_hln
    finite = stat[np.isfinite(stat)]
    lim = max(float(np.max(np.abs(finite))) if finite.size else 1.0, 2.0)
    im = a1.imshow(np.ma.masked_invalid(stat), cmap="RdBu_r", vmin=-lim, vmax=lim)
    for i in range(m):
        for j in range(m):
            if i == j or not np.isfinite(stat[i, j]):
                a1.text(j, i, "—", ha="center", va="center", fontsize=8, color="#777777")
                continue
            p = d.dm_pvalue[i, j]
            mark = "**" if p < d.significance / 5 else ("*" if p < d.significance else "")
            a1.text(j, i, f"{stat[i, j]:+.2f}{mark}", ha="center", va="center", fontsize=7,
                    color="white" if abs(stat[i, j]) > 0.6 * lim else "black")
    a1.set_xticks(range(m), d.models, rotation=30, ha="right", fontsize=7)
    a1.set_yticks(range(m), d.models, fontsize=7)
    a1.set_xlabel("column model j (forecaster id)")
    a1.set_ylabel("row model i (forecaster id)")
    cb = fig.colorbar(im, ax=a1, shrink=0.85)
    cb.set_label("HLN statistic, loss_i − loss_j (dimensionless)", fontsize=7)
    a1.set_title(f"Diebold-Mariano on Patton QLIKE, H = {d.horizon}\n(negative: row model better; "
                 f"* p < {d.significance:g}, ** p < {d.significance / 5:g})", fontsize=8)
    a2.axis("off")
    order = np.argsort(d.qlike_patton)
    rows = [[d.models[k], f"{d.qlike_patton[k]:.5f}", f"{d.qlike_normalized[k]:.5f}", f"{d.mse[k]:.4e}",
             f"{int(d.n[k])}"] for k in order]
    tbl = a2.table(cellText=rows, colLabels=["model", "QLIKE Patton\n(ln dec² + ratio)", "QLIKE norm.\n(dimensionless)",
                                             "MSE\n(decimal⁴)", "n\n(origins)"], loc="center", cellLoc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(7)
    tbl.scale(1.0, 1.7)
    for (row, _col), cell in tbl.get_celld().items():
        if row == 0:
            cell.set_height(cell.get_height() * 1.8)
    a2.set_title(f"Mean losses on total variance over (t, t + {d.horizon}] (sorted by QLIKE)", fontsize=8)
    fig.suptitle("Diebold-Mariano matrix and QLIKE / MSE loss table", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95))
    return fig
