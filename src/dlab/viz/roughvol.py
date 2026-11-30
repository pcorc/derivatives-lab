"""Rough-volatility figure suite (synthetic data): the RFSV paper's Figs 2.4-4.2 and Appendix C analogues.

Purpose
    Pure-numpy plot-data objects plus lazy ``plot_rough_*`` functions for the synthetic figure suite of
    SPEC_ROUGH_VOLATILITY Phase 4 (catalog RV.C11; Phase 6 contract §8.3). Every plotted number comes from
    ``dlab.roughvol`` at run time (``fit_scaling``, ``covariance_structure``, ``m2_model``, ``daily_proxy``,
    ``vt_scan``, ``acf_bartlett``, ``fracdiff``, ``f_theta``, ``table_c1``, ``kernel_weights``,
    ``split_sample_H``) and is held in a frozen data object with a computed caption, a measure label (or
    none for a closed-form specification), units and diagnostics; no number is typed in by hand.
    The builders take series, so the same code draws real data; real-data panels are data-gated
    (``notebooks/rough_volatility.py`` reads an optional ``$DLAB_RV_CSV``) and every caption names its
    ``data`` source ("synthetic" by default).

API (prefix ``rough_``; plot data frozen, eq=False, read-only arrays)
    rough_scaling_data(x, *, input_scale=None, q_grid, deltas, data)       Figs 2.4 / 2.6   [M]
    rough_increments_data(log_sigma, *, lags=(1, 5, 25, 125), bins=60, data)   Fig 2.7     [M]
    rough_autocov_data(log_sigma, *, H, deltas=1..100, data)                Figs 3.1-3.3    [M]
    rough_fsv_m2_data(*, H=.53, alpha=.5, nu=.3, deltas=1..100, H_rfsv=.14, nu_rfsv=.3)
                                                                            Fig 3.4    [R-exact]
    rough_proxy_bias_data(paths, *, path=0, last_k=None, deltas=1..30, data)  Fig 3.5 RV branch [M]
    rough_sigma_path_data(paths, *, path=0, data)                           Fig 3.6         [M]
    rough_vt_data(series, *, t_max=100, data)                               Fig 4.1         [M]
    rough_acf_data(log_sigma, *, d=0.4, nlags=50, data)                     Fig 4.2         [M]
    rough_f_theta_data(*, H=.14, theta=None, marks=(1/24, 1/3, 1))          Fig C.1    [R-exact]
    rough_m_delta_data(*, H=.14, alpha=.3, windows=(0, 1/24, 1/3), deltas=1..100)
                                                                            Fig C.2 / Table C.1 [R-exact]
    rough_kernel_weights_data(*, H=.14, deltas=(1, 5, 20), K=1000)          [X] kernel weights [R-exact]
    rough_split_sample_data(series, *, n_splits=2, input_scale=None, deltas, data)
                                                                            Table B.2 analogue [X]
    format_rough_split_sample(d) -> str
    plot_rough_scaling, plot_rough_increments, plot_rough_autocov, plot_rough_fsv_m2,
    plot_rough_proxy_bias, plot_rough_sigma_path, plot_rough_vt, plot_rough_acf, plot_rough_f_theta,
    plot_rough_m_delta, plot_rough_kernel_weights (each ``(d) -> Figure``; save with
    ``dlab.viz.attribution.save_figure``). The synthetic P table is ``BacktestTable.table()`` (printed by
    the notebook for the targets ``log_var`` and ``total_var``).

Equations (paper / spec numbering; ``dlab.roughvol`` docstrings carry the detail)
    E3  m(q, Δ) = mean |log σ_{t+Δ} − log σ_t|^q;  log m(q, Δ) = b_q + ζ_q log Δ, Ĥ = ζ_2/2 (Fig 2.4);
        monofractal line ζ_q = qĤ (Fig 2.6).
    E8  Cov(log σ_{t+Δ}, log σ_t) ≈ A − ½ν²Δ^{2H}; E9 log E[σ_{t+Δ}σ_t] ≈ B − ½ν²Δ^{2H} (both linear in
        Δ^{2H}, Figs 3.1 / 3.2); a power law would make log Cov linear in log Δ (Fig 3.3: the log-log OLS
        line, its R² and the quadratic term in log Δ with its classical t, reported as computed).
    E10 FSV m(2, Δ) = 2(Var − Cov(Δ)) by the spectral form (H .53, α .5; Fig 3.4) against the RFSV
        (α → 0) line ν²Δ^{2H}.
    App. C  m^δ(Δ) = α²Δ^{2H} f(δ/Δ); Table C.1 = the OLS of log m^δ on log Δ (Figs C.1 / C.2).
    E11 w_k = Wc(k/Δ) − Wc((k+1)/Δ), renormalized over K buckets (kernel weights).
    §3.9 V(t) = Var of t-sums ∝ t^{2−γ} (Fig 4.1); (1 − L)^d of demeaned log σ with Bartlett bands
        SE_k = √((1 + 2Σ_{j<k} ρ_j²)/N) (Fig 4.2; ERRATA RV-20, RV-25).

Units
    Time in trading sessions (lags Δ, windows t, bucket k); δ (proxy window) in days; log σ and log RV
    in natural-log units (σ² decimal² per session, unannualized; σ decimal per session^½); H, ζ_q, f(θ),
    ACF dimensionless; ν per session^H on the log σ scale; kernel weights dimensionless per bucket.
    Every object carries a ``units`` entry for every numeric field.

Labels (contract §0.5)
    Simulation- and estimate-based objects carry ``measure = "P"`` (the series label, inherited from an
    ``RVSeries`` / ``RFSVPaths`` input). Closed-form specifications (``RoughFSVData``, ``RoughFThetaData``,
    ``RoughMDeltaData``, ``RoughKernelData``) carry ``measure = None`` (no label: units only, like
    ``KernelWeights`` / ``TableC1``).

Colours (``dlab.viz._style``; dataviz method)
    Series take the categorical slots in fixed order (never cycled); references (fitted lines of a single
    series, bands, model limits) are drawn in secondary / muted ink, dashed. Figures are static: every
    plotted number is in the data object, and the notebook prints the key rows.

Import rules
    Module level: the standard library, numpy and dlab only; matplotlib loads through ``require_extra``
    inside the ``plot_*`` functions (via ``dlab.viz.bs1973._plot_kit``); ``dlab/__init__`` never imports
    viz.

Sources: Phase 6 interface contract §8.3, §0.5, §7.1, §8.1; SPEC_ROUGH_VOLATILITY Phase 4 (synthetic
    figures), §3.2, §3.4, §3.8, §3.9, §6.3, §9.1; specs/COMPONENT_CATALOG.md RV.C11; Gatheral, Jaisson and
    Rosenbaum (2014) Figs 2.4, 2.6, 2.7, 3.1-3.6, 4.1, 4.2, C.1, C.2, Tables B.2, C.1; ERRATA RV-02 (E10
    exponent), RV-03 / RV-18 (f(θ)), RV-04 (Table C.1), RV-10 (proxy bias), RV-12 (log RV input), RV-13,
    RV-20 (Bartlett SE), RV-24 (E10 quadrature), RV-25 (demeaned fracdiff), RV-26 (V(t) on iid input),
    RV-27 (R² warning only). Tags: [R-approx] for the synthetic replications (shape), [R-exact] for the
    closed forms, [X] for the kernel-weight figure and the split-sample table.

Limitations
    * Synthetic data only in Phase 6; real-data panels are data-gated (runbook §1.5 (6)).
    * One path per figure (``path`` selects it); Monte Carlo spreads are the tests' business, not the
      figures'.
    * The Fig 3.3 log-log fit uses only the lags with a positive sample autocovariance (count recorded).
    * Settings are figure settings: NaN and ±inf raise; series are validated by the library functions
      they feed (ValueError naming the argument).
    * Static figures (no hover layer); colours validated for the light surface only.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..roughvol.bias import f_theta, m_delta, table_c1
from ..roughvol.bias import bias_context as _bias_context
from ..roughvol.forecast import DEFAULT_K, kernel_weights
from ..roughvol.longmemory import _ols_line, acf_bartlett, covariance_structure, fracdiff, vt_scan
from ..roughvol.rfsv import RFSVPaths, daily_proxy, fou_variance, m2_model
from ..roughvol.scaling import DEFAULT_DELTAS, DEFAULT_Q_GRID, fit_scaling, split_sample_H
from .bs1973 import EMPTY, _count, _freeze, _is_numeric, _plot_kit, _require_data, _ro, _scalar, _vector

__all__ = [
    "RoughScalingData", "rough_scaling_data", "RoughIncrementsData", "rough_increments_data",
    "RoughAutocovData", "rough_autocov_data", "RoughFSVData", "rough_fsv_m2_data",
    "RoughProxyBiasData", "rough_proxy_bias_data", "RoughSigmaPathData", "rough_sigma_path_data",
    "RoughVTData", "rough_vt_data", "RoughACFData", "rough_acf_data", "RoughFThetaData",
    "rough_f_theta_data", "RoughMDeltaData", "rough_m_delta_data", "RoughKernelData",
    "rough_kernel_weights_data", "RoughSplitSampleData", "rough_split_sample_data",
    "format_rough_split_sample",
    "plot_rough_scaling", "plot_rough_increments", "plot_rough_autocov", "plot_rough_fsv_m2",
    "plot_rough_proxy_bias", "plot_rough_sigma_path", "plot_rough_vt", "plot_rough_acf",
    "plot_rough_f_theta", "plot_rough_m_delta", "plot_rough_kernel_weights",
]

_LAGS_2_7 = (1, 5, 25, 125)                       # paper Fig 2.7
_DELTAS_100 = tuple(range(1, 101))
_LOG_UNIT = "natural log of the quantity named"
_LAG_UNIT = "sessions (lag Δ)"
_H_UNIT = "dimensionless (Hurst exponent)"
_NU_UNIT = "per session^H on the log σ scale"
_SIM = "a simulation or an estimate on a series: label 'P'"


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _seal(obj: Any, *, arrays: Sequence[str] = (), floats: Sequence[str] = (), ints: Sequence[str] = (),
          int_arrays: Sequence[str] = (), bool_arrays: Sequence[str] = (), names: Sequence[str] = ()) -> None:
    """Freeze a plot-data object in place: read-only array copies, Python scalars, read-only mappings, a valid
    ``measure`` or None (a closed-form specification), and a units entry for every numeric field."""
    put = object.__setattr__
    for n in arrays:
        put(obj, n, _ro(getattr(obj, n)))
    for n in int_arrays:
        put(obj, n, _ro(getattr(obj, n), np.int64))
    for n in bool_arrays:
        put(obj, n, _ro(getattr(obj, n), bool))
    for n in floats:
        put(obj, n, float(getattr(obj, n)))
    for n in ints:
        put(obj, n, int(getattr(obj, n)))
    for n in names:
        put(obj, n, tuple(str(x) for x in getattr(obj, n)))
    if obj.measure is not None:
        put(obj, "measure", validate_measure(obj.measure))
    put(obj, "units", MappingProxyType(dict(obj.units)))
    put(obj, "diagnostics", _freeze(dict(obj.diagnostics)))
    missing = [f.name for f in fields(obj) if f.name not in ("units", "diagnostics")
               and _is_numeric(getattr(obj, f.name)) and f.name not in obj.units]
    if missing:
        raise ValueError(f"{type(obj).__name__}.units has no entry for the numeric field(s) {missing}")


def _data(data: Any) -> str:
    if not isinstance(data, str) or not data.strip():
        raise ValueError(f"data must be a non-empty string naming the source (e.g. 'synthetic'), got {data!r}")
    return data.strip()


def _series_1d(x: Any, name: str, *, minimum: int) -> np.ndarray:
    a = _vector(x, name)
    if a.size < minimum:
        raise ValueError(f"{name} must hold at least {minimum} observations, got {a.size}")
    return a


def _ints(x: Any, name: str, *, minimum: int = 1, at_least: int = 1) -> tuple[int, ...]:
    """A sequence of distinct increasing ints >= ``minimum`` (at least ``at_least`` of them)."""
    if isinstance(x, (str, bytes)) or x is None or np.ndim(x) != 1 or len(x) < at_least:
        raise ValueError(f"{name} must be a sequence of at least {at_least} increasing ints >= {minimum}, "
                         f"got {x!r}")
    vals = tuple(_count(v, f"{name}[{i}]", minimum) for i, v in enumerate(list(x)))
    if any(b <= a for a, b in zip(vals[:-1], vals[1:])):
        raise ValueError(f"{name} must be strictly increasing, got {vals}")
    return vals


def _named_series(series: Any, name: str) -> tuple[tuple[str, ...], tuple[Any, ...]]:
    if not isinstance(series, Mapping) or len(series) == 0:
        raise ValueError(f"{name} must be a non-empty mapping name -> series, got {type(series).__name__}")
    keys = tuple(series)
    if not all(isinstance(k, str) and k for k in keys):
        raise ValueError(f"{name} keys must be non-empty strings, got {keys!r}")
    return keys, tuple(series[k] for k in keys)


def _measure_of(x: Any) -> str:
    """The input label (an RVSeries / PreparedRV carries one; arrays are taken as P)."""
    lab = getattr(x, "measure", "P")
    return "P" if lab in (None, "traded") else str(lab)


def _join(items: Sequence[str]) -> str:
    return "; ".join(items)


# --------------------------------------------------------------------------------------------- #
# Figs 2.4 / 2.6: scaling of m(q, Δ)
# --------------------------------------------------------------------------------------------- #
_SCALING_UNITS = MappingProxyType({
    "q_grid": "dimensionless moment orders q",
    "deltas": _LAG_UNIT,
    "log_delta": "log of Δ in sessions",
    "log_m": "log m(q, Δ) on the input scale (log σ or log RV); row i = q_grid[i]",
    "fitted": "b_q + ζ_q log Δ on the input scale (the per-q OLS line); row i = q_grid[i]",
    "zeta": "dimensionless: ζ_q, the OLS slope of log m(q, Δ) on log Δ",
    "zeta_se": "dimensionless: classical OLS SE of ζ_q (descriptive, ERRATA RV-23)",
    "intercept": "b_q on the input scale (log units)",
    "r2": "dimensionless: per-q R² (< 0.95 is a warning only, ERRATA RV-27)",
    "qH": "dimensionless: the monofractal line ζ_q = q·Ĥ",
    "H": _H_UNIT + ": Ĥ = ζ_2/2",
    "nu": _NU_UNIT + " (ν̂; ERRATA RV-12 for log RV input)",
    "n": "observations",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughScalingData:
    """Figs 2.4 / 2.6: log m(q, Δ) vs log Δ with the per-q OLS lines, and ζ_q vs q with the line qĤ.

    Arrays ``q_grid`` (Q,), ``deltas``, ``log_delta`` (D,), ``log_m``, ``fitted`` (Q, D), ``zeta``, ``zeta_se``,
    ``intercept`` (input scale), ``r2``, ``qH`` (Q,); scalars H, nu (log σ scale), n; ``input_scale``,
    ``estimator``, ``data``, ``caption``; label "P". Read-only.
    """

    q_grid: np.ndarray
    deltas: np.ndarray
    log_delta: np.ndarray
    log_m: np.ndarray
    fitted: np.ndarray
    zeta: np.ndarray
    zeta_se: np.ndarray
    intercept: np.ndarray
    r2: np.ndarray
    qH: np.ndarray
    H: float
    nu: float
    n: int
    input_scale: str
    estimator: str | None
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _SCALING_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("q_grid", "deltas", "log_delta", "log_m", "fitted", "zeta", "zeta_se", "intercept",
                            "r2", "qH"), floats=("H", "nu"), ints=("n",))


def rough_scaling_data(x, *, input_scale=None, q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS,
                       data="synthetic") -> RoughScalingData:
    """Figs 2.4 / 2.6 plot data from ``dlab.roughvol.scaling.fit_scaling(x, input_scale=..., q_grid=...,
    deltas=...)`` (paper-literal offset estimator): ``log_m = log(fit.m)``, ``fitted = b_q + ζ_q log Δ`` with
    the input-scale intercepts, ``qH = q·Ĥ``. ``x``: anything ``fit_scaling`` accepts (an ``RVSeries`` is fitted on
    log RV; an array needs ``input_scale``). Raises ValueError naming the argument."""
    data = _data(data)
    fit = fit_scaling(x, input_scale=input_scale, q_grid=q_grid, deltas=deltas)
    q = np.asarray(fit.q_grid, dtype=float)
    d = np.asarray(fit.deltas, dtype=float)
    ld = np.log(d)
    icpt = np.asarray(fit.diagnostics["intercept_input_scale"], dtype=float)
    zeta = np.asarray(fit.zeta, dtype=float)
    fitted = icpt[:, None] + zeta[:, None] * ld[None, :]
    lines = [f"q {qq:g}: ζ {z:.4f} (R² {r:.4f})" for qq, z, r in zip(q, zeta, fit.r2)]
    caption = (f"Figs 2.4 / 2.6 analogue ({data}): log m(q, Δ) of {fit.input_scale.replace('_', ' ')} vs log Δ, "
               f"Δ = {int(d[0])}..{int(d[-1])} sessions, n {fit.n} (paper-literal offset estimator, per-q OLS "
               f"lines); {_join(lines)}; Ĥ = ζ_2/2 = {fit.H:.4f}, ν̂ = {fit.nu:.4f} (log σ scale); right panel "
               f"ζ_q against the monofractal line qĤ; OLS SEs are descriptive (ERRATA RV-23)")
    diag = {"fit": "dlab.roughvol.scaling.fit_scaling (method 'offset')", "warnings": fit.diagnostics["warnings"],
            "monofractal": dict(fit.monofractal), "forecast_ok": fit.forecast_ok, "tag": "R-approx (synthetic)"}
    return RoughScalingData(q_grid=q, deltas=d, log_delta=ld, log_m=np.log(np.asarray(fit.m, dtype=float)),
                            fitted=fitted, zeta=zeta, zeta_se=fit.zeta_se, intercept=icpt, r2=fit.r2,
                            qH=q * fit.H, H=fit.H, nu=fit.nu, n=fit.n, input_scale=fit.input_scale,
                            estimator=fit.estimator, data=data, caption=caption, measure=fit.measure,
                            diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Fig 2.7: increment histograms
# --------------------------------------------------------------------------------------------- #
_INC_UNITS = MappingProxyType({
    "lags": _LAG_UNIT,
    "edges": "log units: histogram bin edges of log σ_{t+Δ} − log σ_t; row j = lags[j]",
    "density": "probability density per log unit (numpy.histogram density=True); row j = lags[j]",
    "centers": "log units: bin centres; row j = lags[j]",
    "normal_pdf": "probability density per log unit: the normal with the sample mean and sd at the centres",
    "mean": "log units: sample mean of the overlapping Δ-increments",
    "sd": "log units: sample sd (ddof 1) of the overlapping Δ-increments",
    "excess_kurtosis": "dimensionless: m4/m2² − 3 of the increments (0 for a normal)",
    "n_increments": "count of overlapping increments per lag",
    "n": "observations",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughIncrementsData:
    """Fig 2.7: histograms of log σ_{t+Δ} − log σ_t (overlapping) for several Δ with the moment-matched normal.

    Arrays ``lags`` (L,), ``edges`` (L, B + 1), ``density``, ``centers``, ``normal_pdf`` (L, B), ``mean``, ``sd``,
    ``excess_kurtosis``, ``n_increments`` (L,); n; ``data``, ``caption``; label "P". Read-only.
    """

    lags: np.ndarray
    edges: np.ndarray
    density: np.ndarray
    centers: np.ndarray
    normal_pdf: np.ndarray
    mean: np.ndarray
    sd: np.ndarray
    excess_kurtosis: np.ndarray
    n_increments: np.ndarray
    n: int
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _INC_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("edges", "density", "centers", "normal_pdf", "mean", "sd", "excess_kurtosis"),
              int_arrays=("lags", "n_increments"), ints=("n",))


def rough_increments_data(log_sigma, *, lags=_LAGS_2_7, bins=60, data="synthetic") -> RoughIncrementsData:
    """Fig 2.7 plot data: for each Δ in ``lags`` the overlapping increments x[t+Δ] − x[t] of ``log_sigma`` (1-D,
    finite), their ``numpy.histogram(density=True)`` on ``bins`` equal bins, the sample mean / sd (ddof 1), the
    excess kurtosis and the normal density with that mean and sd at the bin centres. Each lag needs at least 10
    increments. Raises ValueError naming the argument."""
    data = _data(data)
    L = _ints(lags, "lags")
    B = _count(bins, "bins", minimum=5)
    x = _series_1d(log_sigma, "log_sigma", minimum=L[-1] + 10)
    edges, dens, cent, npdf, mean, sd, kurt, cnt = [], [], [], [], [], [], [], []
    for lag in L:
        inc = x[lag:] - x[:-lag]
        mu, s = float(inc.mean()), float(inc.std(ddof=1))
        if not s > 0.0:
            raise ValueError(f"log_sigma has constant {lag}-increments: no histogram scale")
        h, e = np.histogram(inc, bins=B, density=True)
        c = 0.5 * (e[:-1] + e[1:])
        z = inc - inc.mean()
        m2 = float(np.mean(z * z))
        edges.append(e)
        dens.append(h)
        cent.append(c)
        npdf.append(np.exp(-0.5 * ((c - mu) / s) ** 2) / (s * math.sqrt(2.0 * math.pi)))
        mean.append(mu)
        sd.append(s)
        kurt.append(float(np.mean(z ** 4)) / (m2 * m2) - 3.0)
        cnt.append(inc.size)
    rows = [f"Δ {lag}: sd {s:.4f}, excess kurtosis {k:+.3f}" for lag, s, k in zip(L, sd, kurt)]
    caption = (f"Fig 2.7 analogue ({data}): histograms of log σ_(t+Δ) − log σ_t (overlapping increments, n "
               f"{x.size}) with the normal of the same mean and sd; {_join(rows)}; for log σ = νW^H the sd grows "
               f"as Δ^H and the increments are normal at every Δ")
    return RoughIncrementsData(lags=np.asarray(L), edges=np.vstack(edges), density=np.vstack(dens),
                               centers=np.vstack(cent), normal_pdf=np.vstack(npdf), mean=np.asarray(mean),
                               sd=np.asarray(sd), excess_kurtosis=np.asarray(kurt), n_increments=np.asarray(cnt),
                               n=x.size, data=data, caption=caption,
                               diagnostics={"increments": "overlapping x[t+Δ] − x[t]", "bins": B,
                                            "tag": "R-approx (synthetic)"})


# --------------------------------------------------------------------------------------------- #
# Figs 3.1-3.3: autocovariance structure
# --------------------------------------------------------------------------------------------- #
_AC_UNITS = MappingProxyType({
    "deltas": _LAG_UNIT,
    "x": "sessions^(2H): the regressor Δ^{2H}",
    "autocov": "(log units)²: biased sample autocovariance of log σ at Δ",
    "e8_fit": "(log units)²: E8 OLS line e8_intercept + e8_slope·Δ^{2H}",
    "log_mean_product": "log of the sample mean of σ_{t+Δ}σ_t (σ in decimal per session^½)",
    "e9_fit": "log units: E9 OLS line e9_intercept + e9_slope·Δ^{2H}",
    "log_delta": "log of Δ in sessions",
    "log_autocov": "log of autocov where autocov > 0 (NaN elsewhere): the Fig 3.3 log-log view",
    "loglog_fit": "log units: OLS line of log autocov on log Δ over the positive lags (NaN elsewhere)",
    "positive": "bool: autocov > 0 (the lags used in the log-log fit)",
    "H": _H_UNIT + ": the exponent of the regressor Δ^{2H}",
    "e8_slope": "(log units)² per sessions^(2H)", "e8_intercept": "(log units)²", "e8_r2": "dimensionless",
    "e9_slope": "log units per sessions^(2H)", "e9_intercept": "log units", "e9_r2": "dimensionless",
    "loglog_slope": "dimensionless: d log autocov / d log Δ", "loglog_intercept": "log units",
    "loglog_r2": "dimensionless", "nu_implied": _NU_UNIT + ": √(−2·e8_slope)",
    "loglog_curvature": "log units per (log sessions)²: coefficient of (log Δ)² in the OLS of log autocov on "
                        "[1, log Δ, (log Δ)²] over the positive lags (< 0: concave on log-log axes)",
    "loglog_curvature_t": "dimensionless: classical t of loglog_curvature (descriptive: the lags' autocovariances "
                          "overlap, so the errors are correlated)",
    "n": "observations", "n_positive": "count of lags with autocov > 0",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughAutocovData:
    """Figs 3.1-3.3: Cov(log σ_{t+Δ}, log σ_t) and log E[σ_{t+Δ}σ_t] vs Δ^{2H} (E8 / E9) and the log-log view of
    the autocovariance with its OLS line, R² and quadratic term in log Δ (``loglog_curvature`` and its classical t:
    the caption names the shape from these computed numbers only).

    Arrays (D,): ``deltas``, ``x``, ``autocov``, ``e8_fit``, ``log_mean_product``, ``e9_fit``, ``log_delta``,
    ``log_autocov``, ``loglog_fit``, ``positive``; regression scalars; H, n, n_positive; label "P".
    """

    deltas: np.ndarray
    x: np.ndarray
    autocov: np.ndarray
    e8_fit: np.ndarray
    log_mean_product: np.ndarray
    e9_fit: np.ndarray
    log_delta: np.ndarray
    log_autocov: np.ndarray
    loglog_fit: np.ndarray
    positive: np.ndarray
    H: float
    e8_slope: float
    e8_intercept: float
    e8_r2: float
    e9_slope: float
    e9_intercept: float
    e9_r2: float
    loglog_slope: float
    loglog_intercept: float
    loglog_r2: float
    loglog_curvature: float
    loglog_curvature_t: float
    nu_implied: float
    n: int
    n_positive: int
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _AC_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("x", "autocov", "e8_fit", "log_mean_product", "e9_fit", "log_delta", "log_autocov",
                            "loglog_fit"), int_arrays=("deltas",), bool_arrays=("positive",),
              floats=("H", "e8_slope", "e8_intercept", "e8_r2", "e9_slope", "e9_intercept", "e9_r2",
                      "loglog_slope", "loglog_intercept", "loglog_r2", "loglog_curvature", "loglog_curvature_t",
                      "nu_implied"), ints=("n", "n_positive"))


def rough_autocov_data(log_sigma, *, H, deltas=_DELTAS_100, data="synthetic") -> RoughAutocovData:
    """Figs 3.1-3.3 plot data from ``dlab.roughvol.longmemory.covariance_structure(log_sigma, H=H, deltas=...)``
    (E8 and E9 OLS on Δ^{2H}) plus the log-log OLS of the autocovariance on log Δ over the lags where it is
    positive (at least 3 needed, else the log-log fields are NaN) and the quadratic term in log Δ of the OLS on
    [1, log Δ, (log Δ)²] with its classical t (at least 4 positive lags, else NaN). Raises ValueError naming the
    argument."""
    data = _data(data)
    cs = covariance_structure(log_sigma, H=H, deltas=deltas)
    d = np.asarray(cs.deltas)
    x = np.asarray(cs.x)
    ac = np.asarray(cs.autocov)
    ld = np.log(d.astype(float))
    pos = ac > 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        lac = np.where(pos, np.log(np.where(pos, ac, 1.0)), np.nan)
    if int(pos.sum()) >= 3:
        s, i, _, _, r2 = _ols_line(ld[pos], lac[pos], ["log_delta"])
        llfit = np.where(pos, i + s * ld, np.nan)
    else:
        s = i = r2 = math.nan
        llfit = np.full(d.shape, np.nan)
    curv = curv_t = math.nan
    if int(pos.sum()) >= 4:
        from ..econometrics.regression import ols

        u = ld[pos] - ld[pos].mean()                   # centring changes only the lower-order terms
        q = ols(lac[pos], np.column_stack([u, u * u]), add_constant=True, names=["log_delta", "log_delta_sq"])
        curv, curv_t = float(q.params[2]), float(q.params[2] / q.bse[2])
    if not math.isfinite(curv_t):
        shape = "curvature undefined"
    elif abs(curv_t) >= 2.0:
        shape = (("concave" if curv < 0 else "convex") + " on log-log axes (a power law would be straight)")
    else:
        shape = "no curvature detectable at this sample size"
    caption = (f"Figs 3.1-3.3 analogue ({data}): sample autocovariance of log σ (left) and log of the mean "
               f"of σ_(t+Δ)σ_t (centre) against Δ^(2H) with H = {cs.H:.4f}, Δ = {int(d[0])}..{int(d[-1])}, "
               f"n {cs.n}: E8 slope {cs.e8_slope:.5g} (R² {cs.e8_r2:.4f}; ν implied "
               f"{cs.diagnostics['nu_implied']:.4f}), E9 slope {cs.e9_slope:.5g} (R² {cs.e9_r2:.4f}); "
               f"right: log autocovariance vs log Δ over the {int(pos.sum())} positive lags, OLS slope "
               f"{s:.4f} (R² {r2:.4f}); quadratic term in log Δ {curv:.4g} (classical t {curv_t:.1f}; lags "
               f"overlap, descriptive): {shape}")
    diag = {"source": "dlab.roughvol.longmemory.covariance_structure", "loglog": "OLS of log autocov on log Δ "
            "over autocov > 0 (econometrics.regression.ols)", "tag": "R-approx (synthetic)"}
    return RoughAutocovData(deltas=d, x=x, autocov=ac, e8_fit=cs.e8_intercept + cs.e8_slope * x,
                            log_mean_product=np.log(np.asarray(cs.mean_product)),
                            e9_fit=cs.e9_intercept + cs.e9_slope * x, log_delta=ld, log_autocov=lac, loglog_fit=llfit,
                            positive=pos, H=cs.H, e8_slope=cs.e8_slope, e8_intercept=cs.e8_intercept,
                            e8_r2=cs.e8_r2, e9_slope=cs.e9_slope, e9_intercept=cs.e9_intercept, e9_r2=cs.e9_r2,
                            loglog_slope=s, loglog_intercept=i, loglog_r2=r2, loglog_curvature=curv,
                            loglog_curvature_t=curv_t,
                            nu_implied=cs.diagnostics["nu_implied"], n=cs.n, n_positive=int(pos.sum()), data=data,
                            caption=caption, measure=_measure_of(log_sigma), diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Fig 3.4: FSV m2 vs the RFSV line
# --------------------------------------------------------------------------------------------- #
_FSV_UNITS = MappingProxyType({
    "deltas": _LAG_UNIT,
    "m2": "(log units)²: FSV model m(2, Δ) = 2(Var − Cov(Δ)) (spectral E10)",
    "rfsv_line": "(log units)²: the RFSV (α → 0) line ν_rfsv²·Δ^{2H_rfsv}",
    "two_var": "(log units)²: 2·Var X, the FSV plateau",
    "H": _H_UNIT + " (FSV)", "alpha": "per session (FSV mean reversion)", "nu": _NU_UNIT + " (FSV)",
    "H_rfsv": _H_UNIT + " (RFSV line)", "nu_rfsv": _NU_UNIT + " (RFSV line)",
    "n_nan": "count of Δ whose E10 quadrature failed (NaN)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughFSVData:
    """Fig 3.4: model m(2, Δ) of a long-memory FSV (H > ½, α > 0; spectral E10) against the RFSV line ν²Δ^{2H}.

    Arrays (D,) ``deltas``, ``m2``, ``rfsv_line``; scalars two_var, H, alpha, nu, H_rfsv, nu_rfsv, n_nan;
    ``caption``. A closed-form specification: ``measure`` None.
    """

    deltas: np.ndarray
    m2: np.ndarray
    rfsv_line: np.ndarray
    two_var: float
    H: float
    alpha: float
    nu: float
    H_rfsv: float
    nu_rfsv: float
    n_nan: int
    caption: str
    measure: str | None = None
    units: Mapping[str, str] = field(default_factory=lambda: _FSV_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("deltas", "m2", "rfsv_line"),
              floats=("two_var", "H", "alpha", "nu", "H_rfsv", "nu_rfsv"), ints=("n_nan",))


def rough_fsv_m2_data(*, H=0.53, alpha=0.5, nu=0.3, deltas=_DELTAS_100, H_rfsv=0.14,
                      nu_rfsv=0.3) -> RoughFSVData:
    """Fig 3.4 plot data: ``dlab.roughvol.rfsv.m2_model(deltas, H=H, nu=nu, alpha=alpha)`` (spectral E10, NaN plus a
    count on a failed quadrature), the plateau 2·``fou_variance`` and the RFSV line ν_rfsv²Δ^{2H_rfsv} (the α → 0
    limit of m2, E8). ``deltas``: increasing ints ≥ 1 (at least 2). Raises ValueError naming the argument."""
    H, alpha, nu = _scalar(H, "H", positive=True), _scalar(alpha, "alpha", positive=True), _scalar(nu, "nu",
                                                                                                    positive=True)
    Hr, nur = _scalar(H_rfsv, "H_rfsv", positive=True), _scalar(nu_rfsv, "nu_rfsv", positive=True)
    if not (H < 1.0 and Hr < 1.0):
        raise ValueError(f"H and H_rfsv must lie in (0, 1), got {H!r}, {Hr!r}")
    d = np.asarray(_ints(deltas, "deltas", at_least=2), dtype=float)
    m2, info = m2_model(d, H=H, nu=nu, alpha=alpha, return_info=True)
    m2 = np.asarray(m2, dtype=float)
    two_var = 2.0 * float(fou_variance(H=H, nu=nu, alpha=alpha))
    line = nur * nur * d ** (2.0 * Hr)
    n_nan = int(np.count_nonzero(~np.isfinite(m2)))
    picks = [k for k in (1, 2, 5, 10, 30, 100) if k in d]
    vals = [f"Δ {k}: {m2[int(np.flatnonzero(d == k)[0])]:.6f}" for k in picks]
    caption = (f"Fig 3.4 analogue (closed form, no data): FSV model m(2, Δ) = 2(Var − Cov(Δ)) by the spectral E10 "
               f"form at H {H:g}, α {alpha:g}, ν {nu:g} ({_join(vals)}; plateau 2Var = {two_var:.6f}) against "
               f"the RFSV line ν²Δ^(2H) at H {Hr:g}, ν {nur:g}; on log-log axes the FSV curve bends to its "
               f"plateau while the RFSV line stays straight with slope 2H = {2 * Hr:g}"
               + (f"; {n_nan} lags NaN (quadrature warning)" if n_nan else ""))
    diag = {"source": "dlab.roughvol.rfsv.m2_model (RF4 split quadrature)",
            "n_integration_warnings": info.get("n_integration_warnings", 0), "tag": "R-exact (E10, ERRATA RV-02, "
            "RV-24)"}
    return RoughFSVData(deltas=d, m2=m2, rfsv_line=line, two_var=two_var, H=H, alpha=alpha, nu=nu, H_rfsv=Hr,
                        nu_rfsv=nur, n_nan=n_nan, caption=caption, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Fig 3.5 (RV branch): proxy-averaging bias
# --------------------------------------------------------------------------------------------- #
_PB_UNITS = MappingProxyType({
    "delta_days": "days: the proxy averaging window δ per row (0 = point sample)",
    "deltas": _LAG_UNIT,
    "log_delta": "log of Δ in sessions",
    "log_m2": "log m(2, Δ) of log σ̂ = ½ log proxy; row j = kinds[j]",
    "fitted": "log units: the q = 2 OLS line on log Δ per row",
    "H_hat": _H_UNIT + ": Ĥ of fit_scaling on each proxy",
    "H_bias": "dimensionless: Ĥ − H (H the simulation's)",
    "H_theory": _H_UNIT + ": the Appendix C prediction (bias_context at the true H, fBM limit)",
    "nu_hat": _NU_UNIT,
    "H_true": _H_UNIT + ": the simulation's H",
    "steps_per_day": "simulation steps per session", "n_days": "sessions simulated", "path": "path index",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughProxyBiasData:
    """Fig 3.5 RV branch: log m(2, Δ) of point / last-k / full-day proxies of one simulated path, with the fitted Ĥ
    and the Appendix C prediction of the averaging bias.

    ``kinds`` (P,) proxy tags; arrays ``delta_days``, ``H_hat``, ``H_bias``, ``H_theory``, ``nu_hat`` (P,);
    ``deltas``, ``log_delta`` (D,); ``log_m2``, ``fitted`` (P, D); scalars H_true, steps_per_day, n_days, path.
    Label "P".
    """

    kinds: tuple[str, ...]
    delta_days: np.ndarray
    deltas: np.ndarray
    log_delta: np.ndarray
    log_m2: np.ndarray
    fitted: np.ndarray
    H_hat: np.ndarray
    H_bias: np.ndarray
    H_theory: np.ndarray
    nu_hat: np.ndarray
    H_true: float
    steps_per_day: int
    n_days: int
    path: int
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _PB_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("delta_days", "deltas", "log_delta", "log_m2", "fitted", "H_hat", "H_bias", "H_theory",
                            "nu_hat"), floats=("H_true",), ints=("steps_per_day", "n_days", "path"),
              names=("kinds",))


def _path_index(paths: RFSVPaths, path: Any) -> int:
    p = _count(path, "path", minimum=0)
    if p >= paths.log_sigma.shape[0]:
        raise ValueError(f"path must be an int in [0, {paths.log_sigma.shape[0]}), got {p}")
    return p


def rough_proxy_bias_data(paths, *, path=0, last_k=None, deltas=DEFAULT_DELTAS,
                          data="synthetic") -> RoughProxyBiasData:
    """Fig 3.5 RV-branch plot data on one path of ``paths`` (an ``RFSVPaths``): the ``daily_proxy`` kinds point,
    last_k (``last_k`` steps; default steps_per_day // 3, the paper's 8 hours of a 24-step day) and full day;
    for each, ``fit_scaling(½ log proxy, input_scale="log_sigma", deltas=deltas, proxy_window_days=δ)`` (Ĥ, ν̂,
    the q = 2 row of m and its line) and ``bias.bias_context(window=δ, deltas=deltas, H=paths.H)`` (the fBM-limit
    prediction). Raises ValueError naming the argument."""
    data = _data(data)
    _require_data(paths, RFSVPaths, "simulate_rfsv", "paths")
    p = _path_index(paths, path)
    spd = paths.steps_per_day
    k = max(1, spd // 3) if last_k is None else _count(last_k, "last_k")
    specs = (("point", None), ("last_k", k), ("full", None))
    kinds, dd, lm, fit_rows, hh, hth, nus, warn = [], [], [], [], [], [], [], []
    ld = None
    dg = None
    for kind, kk in specs:
        prox = daily_proxy(paths, kind=kind, k=kk)
        v = np.asarray(prox.values[p], dtype=float)
        if not np.all(np.isfinite(v)) or not np.all(v > 0.0):
            raise ValueError(f"paths: the {prox.estimator} proxy of path {p} has non-finite or zero values")
        fit = fit_scaling(0.5 * np.log(v), input_scale="log_sigma", deltas=deltas,
                          proxy_window_days=prox.delta, steps_per_day=spd)
        i2 = int(np.flatnonzero(np.asarray(fit.q_grid) == 2.0)[0])
        dg = np.asarray(fit.deltas, dtype=float)
        ld = np.log(dg)
        icpt = float(fit.diagnostics["intercept_input_scale"][i2])
        kinds.append(prox.estimator)
        dd.append(prox.delta)
        lm.append(np.log(np.asarray(fit.m, dtype=float)[i2]))
        fit_rows.append(icpt + float(fit.zeta[i2]) * ld)
        hh.append(fit.H)
        nus.append(fit.nu)
        hth.append(float(_bias_context(window=prox.delta, deltas=tuple(int(v) for v in dg), H=paths.H)["H_hat"]))
        warn.extend(f"{prox.estimator}: {w}" for w in fit.diagnostics["warnings"])
    hh_a = np.asarray(hh)
    rows = [f"{kd} (δ {de:.4g} d): Ĥ {h:.4f} (bias {h - paths.H:+.4f}; Appendix C {t:.4f})"
            for kd, de, h, t in zip(kinds, dd, hh, hth)]
    caption = (f"Fig 3.5 analogue, RV branch ({data}): log m(2, Δ) of ½ log of three daily proxies of one RFSV "
               f"path (H {paths.H:g}, ν {paths.nu:g}, α {paths.alpha:g}, {spd} steps per day, {paths.n_days} "
               f"days, path {p}) vs log Δ, Δ = {int(dg[0])}..{int(dg[-1])}; {_join(rows)}; averaging over the day "
               f"biases Ĥ upward (ERRATA RV-10; Appendix C gives the fBM-limit prediction)")
    diag = {"source": "dlab.roughvol.rfsv.daily_proxy + scaling.fit_scaling + bias.bias_context",
            "last_k": k, "warnings": tuple(warn), "seed": paths.diagnostics.get("seed"),
            "tag": "R-approx (synthetic)"}
    return RoughProxyBiasData(kinds=tuple(kinds), delta_days=np.asarray(dd), deltas=dg, log_delta=ld,
                              log_m2=np.vstack(lm), fitted=np.vstack(fit_rows), H_hat=hh_a, H_bias=hh_a - paths.H,
                              H_theory=np.asarray(hth), nu_hat=np.asarray(nus), H_true=paths.H, steps_per_day=spd,
                              n_days=paths.n_days, path=p, data=data, caption=caption, measure=paths.measure,
                              diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Fig 3.6: simulated σ path
# --------------------------------------------------------------------------------------------- #
_SP_UNITS = MappingProxyType({
    "times": "sessions (step grid; 0 = start)",
    "sigma": "decimal per session^½: σ = exp(X) on the step grid",
    "day": "sessions: day-end index 1..n_days",
    "sigma_eod": "decimal per session^½: σ at each day's last step",
    "H": _H_UNIT, "nu": _NU_UNIT, "alpha": "per session", "m": "log units (mean of log σ)",
    "steps_per_day": "simulation steps per session", "n_days": "sessions simulated", "path": "path index",
    "sigma_min": "decimal per session^½", "sigma_max": "decimal per session^½",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughSigmaPathData:
    """Fig 3.6: one simulated σ path (step grid and day ends). Label "P"."""

    times: np.ndarray
    sigma: np.ndarray
    day: np.ndarray
    sigma_eod: np.ndarray
    H: float
    nu: float
    alpha: float
    m: float
    sigma_min: float
    sigma_max: float
    steps_per_day: int
    n_days: int
    path: int
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _SP_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("times", "sigma", "sigma_eod"), int_arrays=("day",),
              floats=("H", "nu", "alpha", "m", "sigma_min", "sigma_max"), ints=("steps_per_day", "n_days", "path"))


def rough_sigma_path_data(paths, *, path=0, data="synthetic") -> RoughSigmaPathData:
    """Fig 3.6 plot data: σ = exp(log_sigma[path]) of an ``RFSVPaths`` on the step grid and at the day ends
    (step index d·steps_per_day). Raises ValueError naming the argument (non-finite σ included)."""
    data = _data(data)
    _require_data(paths, RFSVPaths, "simulate_rfsv", "paths")
    p = _path_index(paths, path)
    X = np.asarray(paths.log_sigma[p], dtype=float)
    with np.errstate(over="ignore"):
        sig = np.exp(X)
    if not np.all(np.isfinite(sig)):
        raise ValueError(f"paths: σ of path {p} is not finite everywhere")
    spd = paths.steps_per_day
    day = np.arange(1, paths.n_days + 1)
    eod = sig[day * spd]
    caption = (f"Fig 3.6 analogue ({data}): simulated σ = exp(X) of an RFSV path (H {paths.H:g}, ν {paths.nu:g}, "
               f"α {paths.alpha:g}, m {paths.m:g}; {paths.n_days} days × {spd} steps, path {p}, seed "
               f"{paths.diagnostics.get('seed')}); σ in decimal per session^½, range {sig.min():.5f} to "
               f"{sig.max():.5f}")
    return RoughSigmaPathData(times=paths.times, sigma=sig, day=day, sigma_eod=eod, H=paths.H, nu=paths.nu,
                              alpha=paths.alpha, m=paths.m, sigma_min=float(sig.min()), sigma_max=float(sig.max()),
                              steps_per_day=spd, n_days=paths.n_days, path=p, data=data, caption=caption,
                              measure=paths.measure,
                              diagnostics={"seed": paths.diagnostics.get("seed"), "tag": "R-approx (synthetic)"})


# --------------------------------------------------------------------------------------------- #
# Fig 4.1: V(t)
# --------------------------------------------------------------------------------------------- #
_VT_UNITS = MappingProxyType({
    "t": "sessions (window length t)",
    "V": "(units of the series)²: sample variance of the overlapping t-sums; row j = names[j]",
    "fitted": "(units of the series)²: exp(intercept)·t^slope per row",
    "slope": "dimensionless: OLS slope of log V(t) on log t (≈ 1 for iid input, ERRATA RV-26)",
    "intercept": "log units", "gamma": "dimensionless: 2 − slope", "r2": "dimensionless", "n": "observations",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughVTData:
    """Fig 4.1: V(t) on log-log axes for several series (e.g. RFSV RV and an iid reshuffle) with OLS lines.

    ``names`` (R,); ``t`` (T,); ``V``, ``fitted`` (R, T); ``slope``, ``intercept``, ``gamma``, ``r2``, ``n`` (R,).
    Label "P".
    """

    names: tuple[str, ...]
    t: np.ndarray
    V: np.ndarray
    fitted: np.ndarray
    slope: np.ndarray
    intercept: np.ndarray
    gamma: np.ndarray
    r2: np.ndarray
    n: np.ndarray
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _VT_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("t", "V", "fitted", "slope", "intercept", "gamma", "r2"), int_arrays=("n",),
              names=("names",))


def rough_vt_data(series, *, t_max=100, data="synthetic") -> RoughVTData:
    """Fig 4.1 plot data: ``dlab.roughvol.longmemory.vt_scan(s, t_max=t_max)`` for each named series of the
    mapping ``series`` (RVSeries or 1-D arrays ≥ 0), with the fitted lines exp(b)·t^slope. Raises ValueError
    naming the argument."""
    data = _data(data)
    names, vals = _named_series(series, "series")
    scans = [vt_scan(v, t_max=t_max) for v in vals]
    t = np.asarray(scans[0].t, dtype=float)
    V = np.vstack([np.asarray(s.V) for s in scans])
    sl = np.asarray([s.slope for s in scans])
    ic = np.asarray([s.intercept for s in scans])
    rows = [f"{nm}: slope {s.slope:.4f} (γ = 2 − slope = {s.gamma:.4f}, n {s.n})" for nm, s in zip(names, scans)]
    caption = (f"Fig 4.1 analogue ({data}): V(t), the sample variance of overlapping t-sums, t = 1..{int(t[-1])}, "
               f"on log-log axes with OLS lines; {_join(rows)}; iid input gives slope ≈ 1 (ERRATA RV-26: 0.9918 "
               f"expected at N 3500), long memory a slope above 1")
    labels = {_measure_of(v) for v in vals}
    return RoughVTData(names=names, t=t, V=V, fitted=np.exp(ic[:, None]) * t[None, :] ** sl[:, None], slope=sl,
                       intercept=ic, gamma=np.asarray([s.gamma for s in scans]),
                       r2=np.asarray([s.r2 for s in scans]), n=np.asarray([s.n for s in scans]), data=data,
                       caption=caption, measure=labels.pop() if len(labels) == 1 else "P",
                       diagnostics={"source": "dlab.roughvol.longmemory.vt_scan", "tag": "R-approx (synthetic)"})


# --------------------------------------------------------------------------------------------- #
# Fig 4.2: ACF and fractional differencing
# --------------------------------------------------------------------------------------------- #
_ACF_UNITS = MappingProxyType({
    "lags": _LAG_UNIT,
    "rho_level": "dimensionless: ACF of log σ", "se_level": "dimensionless: Bartlett SE of rho_level",
    "rho_fd": "dimensionless: ACF of (1 − L)^d of demeaned log σ",
    "se_fd": "dimensionless: Bartlett SE of rho_fd (ERRATA RV-20)",
    "z": "dimensionless: the band multiplier Φ⁻¹(0.975)", "iid_band": "dimensionless: z/√N",
    "d": "dimensionless: the fractional-differencing order",
    "share_outside_level": "dimensionless", "share_outside_fd": "dimensionless",
    "max_abs_fd": "dimensionless: max |rho_fd|", "n": "observations",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughACFData:
    """Fig 4.2: ACF of log σ and of its demeaned fractional difference (1 − L)^d, each with Bartlett bands ±z·SE.

    Arrays (L,) ``lags``, ``rho_level``, ``se_level``, ``rho_fd``, ``se_fd``; scalars z, iid_band, d, shares,
    max_abs_fd, n. Label "P".
    """

    lags: np.ndarray
    rho_level: np.ndarray
    se_level: np.ndarray
    rho_fd: np.ndarray
    se_fd: np.ndarray
    z: float
    iid_band: float
    d: float
    share_outside_level: float
    share_outside_fd: float
    max_abs_fd: float
    n: int
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _ACF_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("rho_level", "se_level", "rho_fd", "se_fd"), int_arrays=("lags",),
              floats=("z", "iid_band", "d", "share_outside_level", "share_outside_fd", "max_abs_fd"), ints=("n",))


def rough_acf_data(log_sigma, *, d=0.4, nlags=50, data="synthetic") -> RoughACFData:
    """Fig 4.2 plot data: ``acf_bartlett(log_sigma, nlags)`` and ``acf_bartlett(fracdiff(log_sigma, d,
    demean=True), nlags)`` (ERRATA RV-25: demean first; RV-20: Bartlett SEs). Raises ValueError naming the
    argument."""
    data = _data(data)
    x = _series_1d(log_sigma, "log_sigma", minimum=3)
    dv = _scalar(d, "d")
    lvl = acf_bartlett(x, nlags)
    fd = acf_bartlett(fracdiff(x, dv, demean=True), nlags)
    caption = (f"Fig 4.2 analogue ({data}): ACF of log σ (top; lag-1 {lvl.rho[0]:.4f}, {lvl.share_outside:.0%} of "
               f"lags outside the Bartlett bands) and of the demeaned fractional difference (1 − L)^{dv:g} log σ "
               f"(bottom; max |ACF| {fd.max_abs_rho:.4f} over lags 1..{int(fd.lags[-1])}, "
               f"{fd.share_outside:.0%} outside), n {x.size}; bands ±{lvl.z:.2f}·SE_k with SE_k = "
               f"√((1 + 2Σ_(j<k) ρ_j²)/N) (ERRATA RV-20); demeaning removes the truncation transient (RV-25)")
    return RoughACFData(lags=lvl.lags, rho_level=lvl.rho, se_level=lvl.se, rho_fd=fd.rho, se_fd=fd.se, z=lvl.z,
                        iid_band=lvl.iid_band, d=dv, share_outside_level=lvl.share_outside,
                        share_outside_fd=fd.share_outside, max_abs_fd=fd.max_abs_rho, n=x.size, data=data,
                        caption=caption, measure=_measure_of(log_sigma),
                        diagnostics={"source": "dlab.roughvol.longmemory.acf_bartlett / fracdiff (demean=True)",
                                     "tag": "R-approx (synthetic)"})


# --------------------------------------------------------------------------------------------- #
# Fig C.1: f(θ)
# --------------------------------------------------------------------------------------------- #
_FT_UNITS = MappingProxyType({
    "theta": "dimensionless: θ = δ/Δ", "f": "dimensionless: f(θ) (Appendix C)",
    "marks": "dimensionless: marked θ values", "f_marks": "dimensionless: f at the marks", "H": _H_UNIT,
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughFThetaData:
    """Fig C.1: f(θ) of Appendix C (m^δ(Δ) = α²Δ^{2H} f(δ/Δ)) with marked points. ``measure`` None."""

    theta: np.ndarray
    f: np.ndarray
    marks: np.ndarray
    f_marks: np.ndarray
    H: float
    caption: str
    measure: str | None = None
    units: Mapping[str, str] = field(default_factory=lambda: _FT_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("theta", "f", "marks", "f_marks"), floats=("H",))


def _theta_grid(x: Any, name: str) -> np.ndarray:
    a = _vector(x, name)
    if not np.all(a > 0.0) or not np.all(np.diff(a) > 0.0):
        raise ValueError(f"{name} must be strictly increasing and > 0, got {a.tolist()}")
    return a


def rough_f_theta_data(*, H=0.14, theta=None, marks=(1.0 / 24.0, 1.0 / 3.0, 1.0)) -> RoughFThetaData:
    """Fig C.1 plot data: ``dlab.roughvol.bias.f_theta(theta, H)`` (exact series below θ = 1e-2, ERRATA RV-18;
    |1 − θ| in the closed form, RV-03) on ``theta`` (default 241 points geomspace(1e-3, 4)) and at ``marks``.
    Raises ValueError naming the argument."""
    H = _scalar(H, "H", positive=True)
    if not H < 1.0:
        raise ValueError(f"H must lie in (0, 1), got {H!r}")
    th = np.geomspace(1e-3, 4.0, 241) if theta is None else _theta_grid(theta, "theta")
    mk = _theta_grid(marks, "marks")
    f = np.asarray(f_theta(th, H), dtype=float)
    fm = np.asarray(f_theta(mk, H), dtype=float)
    caption = (f"Fig C.1 (closed form, no data): f(θ) of Appendix C at H {H:g}, θ = δ/Δ ∈ [{th[0]:.3g}, "
               f"{th[-1]:.3g}] (log axis); "
               + _join([f"f({m:.4g}) = {v:.6f}" for m, v in zip(mk, fm)])
               + "; f(0) = 1 (point sampling), m^δ(Δ) = α²Δ^(2H) f(δ/Δ) (exact series below θ = 1e-2, ERRATA "
                 "RV-18)")
    return RoughFThetaData(theta=th, f=f, marks=mk, f_marks=fm, H=H, caption=caption,
                           diagnostics={"source": "dlab.roughvol.bias.f_theta", "tag": "R-exact"})


# --------------------------------------------------------------------------------------------- #
# Fig C.2 / Table C.1
# --------------------------------------------------------------------------------------------- #
_MD_UNITS = MappingProxyType({
    "windows": "days: proxy averaging windows δ", "deltas": _LAG_UNIT, "log_delta": "log of Δ in sessions",
    "log_m": "log m^δ(Δ) = log(α²Δ^{2H} f(δ/Δ)); row j = windows[j]",
    "fitted": "log units: 2 log α̂ + 2Ĥ log Δ per window (the Table C.1 OLS line)",
    "alpha_hat": "per session (α̂ = exp(b/2))", "H_hat": _H_UNIT + " (Ĥ = slope/2)", "H": _H_UNIT,
    "alpha": "per session (the scale α of m^δ)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughMDeltaData:
    """Fig C.2 / Table C.1: log m^δ(Δ) vs log Δ per window with the OLS lines whose (α̂, Ĥ) are Table C.1.

    Arrays ``windows`` (W,), ``deltas``, ``log_delta`` (D,), ``log_m``, ``fitted`` (W, D), ``alpha_hat``, ``H_hat``
    (W,); scalars H, alpha; ``table_text`` (``TableC1.table()``). ``measure`` None.
    """

    windows: np.ndarray
    deltas: np.ndarray
    log_delta: np.ndarray
    log_m: np.ndarray
    fitted: np.ndarray
    alpha_hat: np.ndarray
    H_hat: np.ndarray
    H: float
    alpha: float
    table_text: str
    caption: str
    measure: str | None = None
    units: Mapping[str, str] = field(default_factory=lambda: _MD_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("windows", "deltas", "log_delta", "log_m", "fitted", "alpha_hat", "H_hat"),
              floats=("H", "alpha"))


def rough_m_delta_data(*, H=0.14, alpha=0.3, windows=(0.0, 1.0 / 24.0, 1.0 / 3.0),
                       deltas=_DELTAS_100) -> RoughMDeltaData:
    """Fig C.2 plot data: ``dlab.roughvol.bias.m_delta(deltas, window=δ, H=H, alpha=alpha)`` per window and the
    ``table_c1(H=H, alpha=alpha, windows=windows, deltas=deltas)`` lines 2 log α̂ + 2Ĥ log Δ. Raises ValueError
    naming the argument."""
    t = table_c1(H=H, alpha=alpha, windows=windows, deltas=deltas)
    d = np.asarray(t.deltas, dtype=float)
    ld = np.log(d)
    lm = np.vstack([np.log(np.asarray(m_delta(d, window=float(w), H=t.H, alpha=t.alpha), dtype=float))
                    for w in t.windows])
    ah, hh = np.asarray(t.alpha_hat), np.asarray(t.H_hat)
    fitted = 2.0 * np.log(ah)[:, None] + 2.0 * hh[:, None] * ld[None, :]
    rows = [f"δ {w:.4g} d: α̂ {a:.6f}, Ĥ {h:.6f}" for w, a, h in zip(t.windows, ah, hh)]
    caption = (f"Fig C.2 (closed form, no data): log m^δ(Δ) = log(α²Δ^(2H) f(δ/Δ)) vs log Δ at H {t.H:g}, α "
               f"{t.alpha:g}, Δ = {int(d[0])}..{int(d[-1])}, with the OLS lines of Table C.1: {_join(rows)} "
               f"(ERRATA RV-04: the averaging window biases Ĥ up and α̂ down)")
    return RoughMDeltaData(windows=t.windows, deltas=d, log_delta=ld, log_m=lm, fitted=fitted, alpha_hat=ah,
                           H_hat=hh, H=t.H, alpha=t.alpha, table_text=t.table(), caption=caption,
                           diagnostics={"source": "dlab.roughvol.bias.table_c1 / m_delta", "tag": "R-exact"})


# --------------------------------------------------------------------------------------------- #
# [X] kernel weights
# --------------------------------------------------------------------------------------------- #
_KW_UNITS = MappingProxyType({
    "deltas": "sessions (forecast horizon Δ per row)", "k": "bucket index k = 0..K−1 (sessions back)",
    "weights": "dimensionless: renormalized E11 weights (sum 1 per row)",
    "cum_mass": "dimensionless: cumulative raw kernel mass Σ_{j≤k} w_j^raw = W((k+1)/Δ) per row",
    "raw_mass": "dimensionless: retained mass W(K/Δ) per row",
    "half_k": "buckets holding half the renormalized weight per row", "H": _H_UNIT, "K": "buckets (sessions)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughKernelData:
    """[X] E11 kernel weights per horizon Δ and their cumulative raw mass. ``measure`` None.

    ``deltas`` (R,), ``k`` (K,), ``weights``, ``cum_mass`` (R, K), ``raw_mass``, ``half_k`` (R,); H, K.
    """

    deltas: np.ndarray
    k: np.ndarray
    weights: np.ndarray
    cum_mass: np.ndarray
    raw_mass: np.ndarray
    half_k: np.ndarray
    H: float
    K: int
    caption: str
    measure: str | None = None
    units: Mapping[str, str] = field(default_factory=lambda: _KW_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("weights", "cum_mass", "raw_mass"), int_arrays=("deltas", "k", "half_k"),
              floats=("H",), ints=("K",))


def rough_kernel_weights_data(*, H=0.14, deltas=(1, 5, 20), K=DEFAULT_K) -> RoughKernelData:
    """[X] kernel-weight plot data: ``dlab.roughvol.forecast.kernel_weights(H, Δ, K=K)`` per Δ (renormalized
    weights; raw masses = weights·raw_mass, cumulated). ``half_k`` = 1 + the first k where the cumulative
    renormalized weight reaches ½. Raises ValueError naming the argument (H ∈ (0, ½), RF2)."""
    D = _ints(deltas, "deltas")
    Kc = _count(K, "K")
    kws = [kernel_weights(H, dd, K=Kc) for dd in D]
    W = np.vstack([np.asarray(kw.weights) for kw in kws])
    mass = np.asarray([kw.raw_mass for kw in kws])
    cum = np.cumsum(W, axis=1) * mass[:, None]
    half = np.asarray([int(np.searchsorted(np.cumsum(w), 0.5)) + 1 for w in W])
    rows = [f"Δ {dd}: w_0 {w[0]:.6f}, retained mass {m:.6f}, half the weight in {h} buckets"
            for dd, w, m, h in zip(D, W, mass, half)]
    caption = (f"E11 kernel weights (closed form, no data; [X]): left-bucket masses w_k = Wc(k/Δ) − Wc((k+1)/Δ) at "
               f"H {kws[0].H:g}, K {Kc} sessions, renormalized to sum 1 (log-log, left) and the cumulative raw "
               f"mass W((k+1)/Δ) (right); {_join(rows)}")
    return RoughKernelData(deltas=np.asarray(D), k=np.arange(Kc), weights=W, cum_mass=cum, raw_mass=mass,
                           half_k=half, H=kws[0].H, K=Kc, caption=caption,
                           diagnostics={"source": "dlab.roughvol.forecast.kernel_weights (alignment left)",
                                        "tag": "R-exact (E11); figure [X]"})


# --------------------------------------------------------------------------------------------- #
# Table B.2 analogue: split-sample H
# --------------------------------------------------------------------------------------------- #
_SS_UNITS = MappingProxyType({
    "H": _H_UNIT + ": Ĥ per block; row a = names[a]", "nu": _NU_UNIT + ": ν̂ per block",
    "H_full": _H_UNIT + ": Ĥ on the whole series", "nu_full": _NU_UNIT + ": ν̂ on the whole series",
    "block_bounds": "observation indices [start, stop) per block", "n": "observations per series",
    "n_splits": "blocks per series",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RoughSplitSampleData:
    """Table B.2 analogue [X]: Ĥ and ν̂ on contiguous blocks and on the whole series, one row per named series.

    ``names`` (A,); ``H``, ``nu`` (A, S); ``H_full``, ``nu_full``, ``n`` (A,); ``block_bounds`` (A, S, 2);
    n_splits. Label "P". ``format_rough_split_sample`` prints it.
    """

    names: tuple[str, ...]
    H: np.ndarray
    nu: np.ndarray
    H_full: np.ndarray
    nu_full: np.ndarray
    block_bounds: np.ndarray
    n: np.ndarray
    n_splits: int
    data: str
    caption: str
    measure: str | None = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _SS_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, arrays=("H", "nu", "H_full", "nu_full"), int_arrays=("block_bounds", "n"), ints=("n_splits",),
              names=("names",))


def rough_split_sample_data(series, *, n_splits=2, input_scale=None, deltas=DEFAULT_DELTAS,
                            data="synthetic") -> RoughSplitSampleData:
    """Table B.2-analogue data: ``dlab.roughvol.scaling.split_sample_H(s, n_splits=n_splits,
    input_scale=input_scale, deltas=deltas)`` for each named series of the mapping ``series`` (all of one
    length class; each block must satisfy RF14). Raises ValueError naming the argument."""
    data = _data(data)
    names, vals = _named_series(series, "series")
    res = [split_sample_H(v, n_splits=n_splits, input_scale=input_scale, deltas=deltas) for v in vals]
    S = res[0]["n_splits"]
    H = np.vstack([np.asarray(r["H"]) for r in res])
    nu = np.vstack([np.asarray(r["nu"]) for r in res])
    bb = np.asarray([[list(b) for b in r["block_bounds"]] for r in res], dtype=np.int64)
    n = bb[:, -1, 1]
    spread = float(np.max(np.ptp(H, axis=1))) if S > 1 else 0.0
    caption = (f"Table B.2 analogue ({data}; [X]): Ĥ and ν̂ of the scaling fit on {S} contiguous blocks and on the "
               f"whole series for {len(names)} series; largest within-series Ĥ spread {spread:.4f}")
    labels = {r["measure"] for r in res}
    return RoughSplitSampleData(names=names, H=H, nu=nu, H_full=np.asarray([r["H_full"] for r in res]),
                                nu_full=np.asarray([r["nu_full"] for r in res]), block_bounds=bb, n=n, n_splits=S,
                                data=data, caption=caption, measure=labels.pop() if len(labels) == 1 else "P",
                                diagnostics={"source": "dlab.roughvol.scaling.split_sample_H",
                                             "tag": "X (spec §6.3, Table B.2 analogue)"})


def format_rough_split_sample(d) -> str:
    """The split-sample table as text: one line per series with Ĥ (ν̂) per block and on the whole series."""
    _require_data(d, RoughSplitSampleData, "rough_split_sample_data")
    S = d.n_splits
    head = ("series".ljust(14) + "".join(f"block {j + 1} H (nu)".rjust(20) for j in range(S))
            + "whole H (nu)".rjust(20) + "n".rjust(7))
    lines = [f"Split-sample H ({d.data}; Table B.2 analogue)", head]
    for a, nm in enumerate(d.names):
        cells = "".join(f"{d.H[a, j]:.4f} ({d.nu[a, j]:.4f})".rjust(20) for j in range(S))
        lines.append(nm[:14].ljust(14) + cells + f"{d.H_full[a]:.4f} ({d.nu_full[a]:.4f})".rjust(20)
                     + str(int(d.n[a])).rjust(7))
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def _slots(PALETTE: Sequence[str], k: int, what: str) -> Sequence[str]:
    if k > len(PALETTE):
        raise ValueError(f"at most {len(PALETTE)} {what} can be coloured (hues are never cycled); got {k}")
    return PALETTE[:k]


def plot_rough_scaling(d):
    """Draw Figs 2.4 / 2.6: left, log m(q, Δ) points per q (categorical slots) with their OLS lines; right, ζ_q
    against q with the monofractal line qĤ (dashed secondary ink). Returns the captioned Figure."""
    _require_data(d, RoughScalingData, "rough_scaling_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _slots(PALETTE, d.q_grid.size, "moment orders q")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.0, 4.6, d.caption)
        left, right = main.subplots(1, 2, width_ratios=[1.6, 1.0])
        for i, (q, c) in enumerate(zip(d.q_grid, hues)):
            left.plot(d.log_delta, d.log_m[i], "o", ms=3.5, color=c, gid=f"points:logm:{i}",
                      label=f"q = {q:g}: ζ = {d.zeta[i]:.3f}")
            left.plot(d.log_delta, d.fitted[i], "-", lw=1.2, color=c, gid=f"line:fit:{i}")
        left.set_xlabel("log Δ (sessions)")
        left.set_ylabel(f"log m(q, Δ)  ({d.input_scale.replace('_', ' ')})")
        left.set_title("Fig 2.4 · log m(q, Δ) vs log Δ", loc="left")
        left.legend(loc="lower right")
        right.plot(d.q_grid, d.qH, color=INK["secondary"], lw=1.4, ls=(0, (5, 3)), gid="line:qH",
                   label=f"q·Ĥ, Ĥ = {d.H:.4f}")
        right.plot(d.q_grid, d.zeta, "o", color=PALETTE[0], ms=6, gid="points:zeta", label="ζ_q")
        right.set_xlabel("q")
        right.set_ylabel("ζ_q")
        right.set_title("Fig 2.6 · ζ_q vs q", loc="left")
        right.legend(loc="upper left")
    return fig


def plot_rough_increments(d):
    """Draw Fig 2.7: one panel per lag, the increment density as a step histogram (slot 1) and the moment-matched
    normal density (dashed secondary ink). Returns the captioned Figure."""
    _require_data(d, RoughIncrementsData, "rough_increments_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    L = d.lags.size
    ncol = min(L, 4)
    nrow = int(math.ceil(L / ncol))
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 2.6 * ncol + 0.6, 2.7 * nrow, d.caption)
        axes = np.atleast_1d(main.subplots(nrow, ncol, squeeze=False)).ravel()
        for j in range(L):
            ax = axes[j]
            art = ax.stairs(d.density[j], d.edges[j], color=PALETTE[0], lw=1.2, fill=False)
            art.set_gid(f"hist:{j}")
            ax.plot(d.centers[j], d.normal_pdf[j], color=INK["secondary"], lw=1.2, ls=(0, (5, 3)),
                    gid=f"line:normal:{j}")
            ax.set_title(f"Δ = {int(d.lags[j])}  (sd {d.sd[j]:.3f})", loc="left", fontsize=9.0)
            ax.set_xlabel("log σ_(t+Δ) − log σ_t")
        for ax in axes[L:]:
            ax.set_visible(False)
        axes[0].set_ylabel("density")
        main.suptitle("Fig 2.7 · increments of log σ with the normal fit", x=0.01, ha="left", fontsize=11.0,
                      color=INK["primary"])
    return fig


def plot_rough_autocov(d):
    """Draw Figs 3.1-3.3: autocovariance vs Δ^{2H} with the E8 line, log E[σσ] vs Δ^{2H} with the E9 line, and the
    log-log view (positive lags) with its OLS line. Returns the captioned Figure."""
    _require_data(d, RoughAutocovData, "rough_autocov_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    ref = dict(color=INK["secondary"], lw=1.3, ls=(0, (5, 3)))
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 12.0, 4.2, d.caption)
        a1, a2, a3 = main.subplots(1, 3)
        a1.plot(d.x, d.autocov, "o", ms=3, color=PALETTE[0], gid="points:autocov")
        a1.plot(d.x, d.e8_fit, gid="line:e8", **ref)
        a1.set_xlabel(f"Δ^(2H), H = {d.H:.3f}")
        a1.set_ylabel("Cov(log σ_(t+Δ), log σ_t)")
        a1.set_title(f"Fig 3.1 · E8 (R² {d.e8_r2:.3f})", loc="left")
        a2.plot(d.x, d.log_mean_product, "o", ms=3, color=PALETTE[0], gid="points:logmp")
        a2.plot(d.x, d.e9_fit, gid="line:e9", **ref)
        a2.set_xlabel(f"Δ^(2H), H = {d.H:.3f}")
        a2.set_ylabel("log mean σ_(t+Δ)σ_t")
        a2.set_title(f"Fig 3.2 · E9 (R² {d.e9_r2:.3f})", loc="left")
        a3.plot(d.log_delta, d.log_autocov, "o", ms=3, color=PALETTE[0], gid="points:loglog")
        a3.plot(d.log_delta, d.loglog_fit, gid="line:loglog", **ref)
        a3.set_xlabel("log Δ")
        a3.set_ylabel("log Cov (positive lags)")
        a3.set_title(f"Fig 3.3 · log-log (R² {d.loglog_r2:.3f})", loc="left")
    return fig


def plot_rough_fsv_m2(d):
    """Draw Fig 3.4 on log-log axes: the FSV m(2, Δ) curve (slot 1), its plateau 2Var (muted, dotted) and the
    RFSV line ν²Δ^{2H} (dashed secondary ink). Returns the captioned Figure."""
    _require_data(d, RoughFSVData, "rough_fsv_m2_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.6, d.caption)
        ax = main.add_subplot()
        ax.plot(d.deltas, d.m2, "o-", ms=3, lw=1.4, color=PALETTE[0], gid="line:fsv",
                label=f"FSV m(2, Δ): H {d.H:g}, α {d.alpha:g}, ν {d.nu:g}")
        ax.plot(d.deltas, np.full(d.deltas.shape, d.two_var), color=INK["muted"], lw=1.0, ls=":",
                gid="line:two_var", label=f"plateau 2Var = {d.two_var:.4f}")
        ax.plot(d.deltas, d.rfsv_line, color=INK["secondary"], lw=1.4, ls=(0, (5, 3)), gid="line:rfsv",
                label=f"RFSV line ν²Δ^(2H): H {d.H_rfsv:g}, ν {d.nu_rfsv:g}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("Δ (sessions, log scale)")
        ax.set_ylabel("m(2, Δ) (log scale)")
        ax.set_title("Fig 3.4 · FSV m(2, Δ) vs the RFSV line", loc="left")
        ax.legend(loc="lower right")
    return fig


def plot_rough_proxy_bias(d):
    """Draw Fig 3.5 (RV branch): log m(2, Δ) vs log Δ per proxy (categorical slots) with its OLS line. Returns the
    captioned Figure."""
    _require_data(d, RoughProxyBiasData, "rough_proxy_bias_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _slots(PALETTE, len(d.kinds), "proxies")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.6, d.caption)
        ax = main.add_subplot()
        for j, (kd, c) in enumerate(zip(d.kinds, hues)):
            ax.plot(d.log_delta, d.log_m2[j], "o", ms=3.5, color=c, gid=f"points:m2:{j}",
                    label=f"{kd} (δ {d.delta_days[j]:.3g} d): Ĥ {d.H_hat[j]:.3f}")
            ax.plot(d.log_delta, d.fitted[j], "-", lw=1.2, color=c, gid=f"line:fit:{j}")
        ax.set_xlabel("log Δ (sessions)")
        ax.set_ylabel("log m(2, Δ) of ½ log proxy")
        ax.set_title(f"Fig 3.5 · proxy averaging bias (true H {d.H_true:g})", loc="left")
        ax.legend(loc="lower right")
    return fig


def plot_rough_sigma_path(d):
    """Draw Fig 3.6: σ on the step grid (slot 1) against sessions. Returns the captioned Figure."""
    _require_data(d, RoughSigmaPathData, "rough_sigma_path_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 9.0, 3.6, d.caption)
        ax = main.add_subplot()
        ax.plot(d.times, d.sigma, color=PALETTE[0], lw=0.6, gid="line:sigma")
        ax.set_xlim(float(d.times[0]), float(d.times[-1]))
        ax.set_xlabel("sessions")
        ax.set_ylabel("σ (decimal per session^½)")
        ax.set_title(f"Fig 3.6 · simulated RFSV σ path (H {d.H:g}, ν {d.nu:g})", loc="left")
    return fig


def plot_rough_vt(d):
    """Draw Fig 4.1 on log-log axes: V(t) points per series (categorical slots) with their OLS lines. Returns the
    captioned Figure."""
    _require_data(d, RoughVTData, "rough_vt_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _slots(PALETTE, len(d.names), "series")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.6, d.caption)
        ax = main.add_subplot()
        for j, (nm, c) in enumerate(zip(d.names, hues)):
            ax.plot(d.t, d.V[j], "o", ms=3, color=c, gid=f"points:vt:{j}",
                    label=f"{nm}: slope {d.slope[j]:.3f}")
            ax.plot(d.t, d.fitted[j], "-", lw=1.2, color=c, gid=f"line:vtfit:{j}")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("t (sessions, log scale)")
        ax.set_ylabel("V(t) (log scale)")
        ax.set_title("Fig 4.1 · variance of t-sums", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_rough_acf(d):
    """Draw Fig 4.2: the ACF of log σ (top) and of its demeaned fractional difference (bottom) as points (slot 1),
    with the Bartlett bands ±z·SE (dashed secondary ink). Returns the captioned Figure."""
    _require_data(d, RoughACFData, "rough_acf_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    ref = dict(color=INK["secondary"], lw=1.0, ls=(0, (5, 3)))
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 6.0, d.caption)
        top, bottom = main.subplots(2, 1, sharex=True)
        for ax, key, rho, se, title in ((top, "level", d.rho_level, d.se_level, "log σ"),
                                        (bottom, "fd", d.rho_fd, d.se_fd, f"(1 − L)^{d.d:g} log σ, demeaned")):
            ax.axhline(0.0, color=INK["baseline"], lw=0.8)
            ax.plot(d.lags, rho, "o", ms=3, color=PALETTE[0], gid=f"points:acf_{key}")
            ax.plot(d.lags, d.z * se, gid=f"line:upper_{key}", **ref)
            ax.plot(d.lags, -d.z * se, gid=f"line:lower_{key}", **ref)
            ax.set_ylabel("ACF")
            ax.set_title(f"Fig 4.2 · ACF of {title}", loc="left", fontsize=10.0)
        bottom.set_xlabel("lag (sessions)")
    return fig


def plot_rough_f_theta(d):
    """Draw Fig C.1: f(θ) on a log θ axis (slot 1) with the marked points. Returns the captioned Figure."""
    _require_data(d, RoughFThetaData, "rough_f_theta_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.2, d.caption)
        ax = main.add_subplot()
        ax.plot(d.theta, d.f, color=PALETTE[0], lw=1.8, gid="line:f_theta")
        ax.plot(d.marks, d.f_marks, "o", color=INK["secondary"], ms=5, gid="points:marks")
        for m, v in zip(d.marks, d.f_marks):
            ax.annotate(f"θ {m:.3g}: {v:.4f}", xy=(m, v), xytext=(4, 4), textcoords="offset points", fontsize=7.5,
                        color=INK["muted"])
        ax.set_xscale("log")
        ax.set_xlabel("θ = δ / Δ (log scale)")
        ax.set_ylabel("f(θ)")
        ax.set_title(f"Fig C.1 · f(θ), H {d.H:g}", loc="left")
    return fig


def plot_rough_m_delta(d):
    """Draw Fig C.2: log m^δ(Δ) vs log Δ per window (categorical slots) with the Table C.1 OLS lines (dashed).
    Returns the captioned Figure."""
    _require_data(d, RoughMDeltaData, "rough_m_delta_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _slots(PALETTE, d.windows.size, "windows")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.6, d.caption)
        ax = main.add_subplot()
        for j, (w, c) in enumerate(zip(d.windows, hues)):
            ax.plot(d.log_delta, d.log_m[j], color=c, lw=2.0, gid=f"line:mdelta:{j}",
                    label=f"δ {w:.4g} d: α̂ {d.alpha_hat[j]:.4f}, Ĥ {d.H_hat[j]:.4f}")
            ax.plot(d.log_delta, d.fitted[j], color=c, lw=1.0, ls=(0, (5, 3)), gid=f"line:mfit:{j}")
        ax.set_xlabel("log Δ (sessions)")
        ax.set_ylabel("log m^δ(Δ)")
        ax.set_title(f"Fig C.2 · Table C.1 (H {d.H:g}, α {d.alpha:g})", loc="left")
        ax.legend(loc="lower right")
    return fig


def plot_rough_kernel_weights(d):
    """Draw the [X] kernel figure: renormalized weights vs bucket k + 1 on log-log axes (left) and the cumulative
    raw mass (right), one categorical slot per Δ. Returns the captioned Figure."""
    _require_data(d, RoughKernelData, "rough_kernel_weights_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _slots(PALETTE, d.deltas.size, "horizons")
    kk = d.k + 1.0
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.0, 4.4, d.caption)
        left, right = main.subplots(1, 2)
        for j, (dd, c) in enumerate(zip(d.deltas, hues)):
            left.plot(kk, d.weights[j], color=c, lw=1.6, gid=f"line:weights:{j}", label=f"Δ = {int(dd)}")
            right.plot(kk, d.cum_mass[j], color=c, lw=1.6, gid=f"line:mass:{j}",
                       label=f"Δ = {int(dd)}: W(K/Δ) = {d.raw_mass[j]:.4f}")
        left.set_xscale("log")
        left.set_yscale("log")
        right.set_xscale("log")
        left.set_xlabel("bucket k + 1 (sessions back, log scale)")
        left.set_ylabel("weight w_k (renormalized)")
        left.set_title(f"E11 weights, H {d.H:g}, K {d.K}", loc="left")
        left.legend(loc="lower left")
        right.set_xlabel("bucket k + 1 (log scale)")
        right.set_ylabel("cumulative raw mass")
        right.set_title("retained kernel mass", loc="left")
        right.legend(loc="lower right")
    return fig
