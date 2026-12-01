"""Rolling-origin loss paths of volatility forecasters (M03 gallery chart ``rolling_losses``; prefix ``gl_`` / ``Gl``).

Purpose
    Shows how the forecast-accuracy ranking of three ``dlab.volforecast`` forecasters builds up origin by origin on
    one seeded synthetic series, from the library rolling-origin evaluator (``volforecast.evaluation.evaluate``);
    this module computes no forecast, target or loss itself, only display aggregates of the library losses
    (cumulative sums, differences against the benchmark, trailing means).

    Data: one GJR(1,1)-normal path (``garch.simulate``, zero mean, parameters omega 1e-6, alpha 0.03, gamma
    ``gamma``, beta 0.90, seed ``seed``), measure P. Forecasters:
    * ``gjr11-true``  ``garch.ParamForecaster`` at the generating parameters (the oracle, no fitting);
    * ``garch11-qmle`` ``garch.GarchForecaster`` GARCH(1,1) refitted by QMLE every ``refit_every`` origins on the
      window (misspecified: no asymmetry);
    * ``ewma``        ``ewma.EWMAForecaster`` (RiskMetrics lambda 0.94), the benchmark.
    Proxy: squared returns; target TV(t, H) = sum_{s=t+1}^{t+H} r_s^2; rolling window of ``window`` sessions.

Equations (docs/conventions.md, Evaluation defaults VF8; ERRATA GV-24)
    Patton QLIKE per origin t:  L_t = h_t / f_t + ln f_t,  h = target TV, f = forecast TV (decimal^2).
    Cumulative loss C_m(k) = sum_{j<=k} L_{m, t_j}; differential D_m(k) = C_m(k) - C_ewma(k) (negative: model m
    has accumulated less loss than EWMA); trailing mean over the last ``roll_window`` origins.
    Diebold-Mariano HLN statistics against EWMA come from the library's ``DMMatrix`` (uniform kernel, lag H - 1).

Units
    Returns decimal log return per session; forecast and target TV decimal^2 over (t, t + H]; Patton QLIKE and its
    cumulative sums / differences / means in ln(decimal^2) plus a dimensionless ratio ("QLIKE units"); origins are
    series indices (sessions); DM statistics dimensionless.

Labels
    Mixed: forecast fields carry the models' ``P-forecast:<model_id>`` labels; the series and targets ``P``; the
    losses and their aggregates both.

Point in time
    The evaluator passes each forecaster a window that ends at its origin; ``diagnostics["point_in_time"]`` is the
    evaluator's flag (True here) and ``diagnostics["point_in_time_by_model"]`` the per-model flags.

Limitations
    One seeded path, so the ranking is one realisation (the DM statistics in the legend give its significance);
    the squared-return proxy is noisy, so per-origin losses are dominated by noise and only the cumulative path
    is informative. The QMLE forecaster is stale between refits (by design of ``GarchForecaster``).

Sources: docs/milestones/M03_visualization-complete/PLAN.md (Should chart "rolling losses"); Phase 6 contract
§0.3 VF7-VF9, §6.1; docs/conventions.md Evaluation defaults (VF8-VF10); ERRATA GV-24, GV-25.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _count, _seal

__all__ = ["GlRollingLossesData", "gl_rolling_losses_data", "plot_gl_rolling_losses"]

_QL = "QLIKE units: ln(decimal^2) + dimensionless ratio (Patton form h/f + ln f)"
_UNITS = MappingProxyType({
    "returns": "decimal log return per session",
    "origins": "series index of each forecast origin (sessions; the last observation the forecasts use)",
    "horizon": "sessions after the origin",
    "forecast_tv": "decimal^2 (forecast total variance over (t, t + H]), rows = models",
    "target_tv": "decimal^2 (squared returns summed over (t, t + H])",
    "loss": _QL + " per origin, rows = models",
    "cum_loss": _QL + ", cumulative over origins, rows = models",
    "cum_diff": _QL + ", cumulative loss minus the benchmark's, rows = models",
    "rolling_mean": _QL + ", trailing mean over roll_window origins, rows = models",
    "rolling_origins": "series index of the last origin of each trailing window",
    "mean_loss": _QL + ", mean over all origins (library SummaryRow.qlike_patton)",
    "dm_hln": "dimensionless (HLN-corrected DM statistic of model minus benchmark; NaN for the benchmark)",
    "dm_pvalue": "probability (two-sided, t_{n-1}; NaN for the benchmark)",
    "gamma": "dimensionless (GJR asymmetry of the generating process)",
    "n": "sessions", "window": "sessions", "refit_every": "origins", "roll_window": "origins",
})

_OMEGA, _ALPHA, _BETA = 1e-6, 0.03, 0.90
BENCHMARK = "ewma"


@dataclass(frozen=True, kw_only=True, eq=False)
class GlRollingLossesData:
    """Per-origin, cumulative and trailing-mean Patton QLIKE of three forecasters on one seeded GJR path."""

    models: tuple[str, ...]
    model_labels: tuple[str, ...]
    benchmark: str
    returns: np.ndarray
    origins: np.ndarray
    horizon: int
    forecast_tv: np.ndarray
    target_tv: np.ndarray
    loss: np.ndarray
    cum_loss: np.ndarray
    cum_diff: np.ndarray
    rolling_mean: np.ndarray
    rolling_origins: np.ndarray
    mean_loss: np.ndarray
    dm_hln: np.ndarray
    dm_pvalue: np.ndarray
    gamma: float
    n: int
    window: int
    refit_every: int
    roll_window: int
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("returns", "forecast_tv", "target_tv", "loss", "cum_loss", "cum_diff", "rolling_mean",
                     "mean_loss", "dm_hln", "dm_pvalue"), ("gamma",),
              ("horizon", "n", "window", "refit_every", "roll_window"), ("origins", "rolling_origins"))


def gl_rolling_losses_data(*, gamma: float = 0.09, horizon: int = 1, roll_window: int = 100, n: int = 1000,
                           window: int = 500, refit_every: int = 100, seed: Any = 20261201) -> GlRollingLossesData:
    """Rolling-origin Patton QLIKE paths of a true-parameter GJR, a refitted GARCH(1,1) and EWMA (library
    ``evaluate``) on a seeded GJR(1,1) series; ``roll_window`` origins for the trailing mean."""
    from numpy.lib.stride_tricks import sliding_window_view

    from dlab.volforecast import evaluation as E
    from dlab.volforecast import ewma as EW
    from dlab.volforecast import garch as G

    if isinstance(gamma, (bool, np.bool_)) or not isinstance(gamma, (int, float, np.floating, np.integer)) \
            or not np.isfinite(gamma) or gamma < 0.0:
        raise ValueError(f"gamma must be a finite float >= 0, got {gamma!r}")
    gamma = float(gamma)
    if not _ALPHA + 0.5 * gamma + _BETA < 1.0:
        raise ValueError(f"gamma must keep the GJR persistence alpha + gamma/2 + beta < 1 (alpha {_ALPHA}, beta "
                         f"{_BETA}), got gamma {gamma!r}")
    horizon = _count(horizon, "horizon")
    roll_window = _count(roll_window, "roll_window")
    n = _count(n, "n")
    window = _count(window, "window", minimum=100)
    refit_every = _count(refit_every, "refit_every")
    if window + horizon >= n:
        raise ValueError(f"n must exceed window + horizon (no origin otherwise), got n {n}, window {window}, "
                         f"horizon {horizon}")
    m_expected = n - window - horizon + 1             # origins window - 1, ..., n - 1 - H (step 1)
    if roll_window > m_expected:
        raise ValueError(f"roll_window must be <= the number of origins ({m_expected}), got {roll_window}")

    spec_gjr = G.GarchSpec(o=1)
    params = {"omega": _OMEGA, "alpha[1]": _ALPHA, "gamma[1]": gamma, "beta[1]": _BETA}
    sim = G.simulate(spec_gjr, params, n, seed=seed)
    r = sim.returns[0]
    fs = {"gjr11-true": G.ParamForecaster(spec_gjr, params, forecaster_id="gjr11-true"),
          "garch11-qmle": G.GarchForecaster(G.GarchSpec(), forecaster_id="garch11-qmle"),
          BENCHMARK: EW.EWMAForecaster()}
    res = E.evaluate(fs, returns=r, proxy="squared_returns", horizons=(horizon,), window=window,
                     refit_every=refit_every)
    models = tuple(res.forecast_tv)
    m = len(res.origins)
    if m != m_expected:                                 # library origin rule changed: refuse, never mislabel
        raise ValueError(f"evaluate returned {m} origins, expected {m_expected} (n - window - horizon + 1)")
    ftv = np.vstack([res.forecast_tv[k][horizon] for k in models])
    loss = np.vstack([res.loss[k][horizon]["patton"] for k in models])
    finite = np.isfinite(loss).all(axis=1)
    cum = np.cumsum(loss, axis=1)                       # NaN propagates: a model with a NaN loss is flagged below
    b = models.index(BENCHMARK)
    roll = sliding_window_view(loss, roll_window, axis=1).mean(axis=2)
    rows = {row.model_id: row for row in res.summary if row.horizon == horizon}
    dm = res.dm[horizon]
    j = dm.models.index(BENCHMARK)
    dm_hln = np.array([np.nan if k == BENCHMARK else dm.stat_hln[dm.models.index(k), j] for k in models])
    dm_p = np.array([np.nan if k == BENCHMARK else dm.pvalue[dm.models.index(k), j] for k in models])
    mlab = tuple(res.diagnostics["rolling"]["measure_by_model"][k] for k in models)
    plab = res.measures["target_tv"]
    diag = {"seed": sim.diagnostics["seed"], "point_in_time": res.point_in_time,
            "point_in_time_by_model": dict(res.diagnostics["point_in_time_by_model"]),
            "window_by_model": dict(res.diagnostics["rolling"]["window_by_model"]),
            "first_origin": res.diagnostics["rolling"]["first_origin"],
            "refit_log": {k: tuple(v) for k, v in res.refit_log.items()},
            "n_nan_by_model": {k: rows[k].n_nan for k in models}, "proxy": res.proxy}
    if not finite.all():
        diag["code"] = "nonfinite_loss"
        diag["models_with_nonfinite_loss"] = tuple(k for k, ok in zip(models, finite) if not ok)
    best = models[int(np.nanargmin(cum[:, -1]))]
    return GlRollingLossesData(
        models=models, model_labels=mlab, benchmark=BENCHMARK, returns=r, origins=res.origins, horizon=horizon,
        forecast_tv=ftv, target_tv=res.target_tv[horizon], loss=loss, cum_loss=cum, cum_diff=cum - cum[b],
        rolling_mean=roll, rolling_origins=res.origins[roll_window - 1:],
        mean_loss=np.array([rows[k].qlike_patton for k in models]), dm_hln=dm_hln, dm_pvalue=dm_p, gamma=gamma, n=n,
        window=window, refit_every=refit_every, roll_window=roll_window,
        measures={"forecast_tv": mlab, "returns": plab, "target_tv": plab, "loss": mlab + plab,
                  "cum_loss": mlab + plab, "cum_diff": mlab + plab, "rolling_mean": mlab + plab,
                  "mean_loss": mlab + plab, "dm_hln": mlab + plab, "dm_pvalue": mlab + plab},
        caption=(f"Seeded GJR(1,1) path (omega {_OMEGA:g}, alpha {_ALPHA}, gamma {gamma:g}, beta {_BETA}; n {n}, "
                 f"seed {sim.diagnostics['seed']}); rolling window {window} sessions, {m} origins, H {horizon}, "
                 f"proxy squared returns, QMLE refit every {refit_every} origins. Lowest cumulative QLIKE: {best}. "
                 f"Point in time: {res.point_in_time}."),
        diagnostics=diag)


def plot_gl_rolling_losses(d: GlRollingLossesData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    colors = ("#4c72b0", "#dd8452", "#55a868", "#c44e52")
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7.5, 6.0), sharex=True)
    for i, k in enumerate(d.models):
        c = colors[i % len(colors)]
        lab = k if k == d.benchmark else f"{k} (DM_HLN vs {d.benchmark} {d.dm_hln[i]:+.2f}, p {d.dm_pvalue[i]:.3f})"
        a1.plot(d.origins, d.cum_diff[i], color=c, lw=1.3, label=lab)
        a2.plot(d.rolling_origins, d.rolling_mean[i], color=c, lw=1.1, label=f"{k} (mean {d.mean_loss[i]:.3f})")
    a1.axhline(0.0, color="0.5", lw=0.8)
    a1.set_ylabel(f"cumulative QLIKE minus {d.benchmark}\n(QLIKE units)")
    a1.set_xlabel("forecast origin (series index, sessions)")
    a1.set_title(f"Cumulative QLIKE differential (negative = more accurate than {d.benchmark})", fontsize=10)
    a1.legend(fontsize=7, loc="best")
    a2.set_ylabel(f"trailing {d.roll_window}-origin mean QLIKE\n(QLIKE units: ln(decimal^2) + ratio)")
    a2.set_xlabel("forecast origin (series index, sessions)")
    a2.set_title(f"Trailing mean Patton QLIKE, H = {d.horizon}", fontsize=10)
    a2.legend(fontsize=7, loc="best")
    a1.tick_params(labelbottom=True)
    fig.suptitle("Rolling-origin loss paths of volatility forecasters", fontsize=11)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.06, 1, 0.97))
    return fig
