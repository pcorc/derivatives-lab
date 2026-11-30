"""Model-quality statistics: pricing error against a reference, convergence order, calibration fit, forecast losses.

* Pricing error: abs error |v − ref|, relative error |v − ref|/|ref| (NaN where ref = 0), max abs error and
  RMSE. The reference is passed in: an oracle or closed form, never the code under test (AGENTS.md).
* Convergence order: least-squares fit ln|err| = c + p·ln h; returns p (the order), c and R². Agrees with
  ``dlab.tests._helpers.loglog_slope``.
* Calibration fit: from a ``calibration.least_squares.CalibrationResult``: its own RMSE in vol points, the maximum
  absolute IV error in vol points and the count of finite quotes, with the result's labels.
* Forecast losses: from a ``volforecast.evaluation.EvaluationResult``: one row per (model, horizon) with QLIKE
  (Patton and normalised), MSE and n, labels carried through.

Sources: docs/conventions.md section 14; project summary Part D.3.2; docs/milestones/M02_visualization/PLAN.md WP3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from dlab._util.arrays import as_real_array
from dlab.analytics._result import EMPTY, AnalyticsResult, seal

__all__ = ["PricingErrorTable", "ConvergenceOrder", "CalibrationFit", "ForecastLossTable",
           "pricing_error_table", "convergence_order", "calibration_fit", "forecast_loss_table"]

VOL_POINTS = 100.0  # vol points per unit of decimal vol, as calibration.least_squares.VOL_POINTS

_PE_UNITS: Mapping[str, str] = {
    "values": "price units", "reference": "price units", "abs_error": "price units",
    "rel_error": "dimensionless (|value − reference| / |reference|)", "max_abs_error": "price units",
    "rmse": "price units",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class PricingErrorTable(AnalyticsResult):
    """Errors of ``values`` against ``reference`` per row, with max and RMSE."""

    labels: tuple[str, ...]
    values: np.ndarray
    reference: np.ndarray
    abs_error: np.ndarray
    rel_error: np.ndarray
    max_abs_error: float
    rmse: float
    reference_label: str
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: _PE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("values", "reference", "abs_error", "rel_error"), floats=("max_abs_error", "rmse"))


def pricing_error_table(values: Any, reference: Any, *, measure: str, labels: Any = None,
                        reference_label: str = "oracle") -> PricingErrorTable:
    """Error table of ``values`` against an independent ``reference`` (same shape, 1-D)."""
    v = as_real_array(values, "values").ravel()
    r = as_real_array(reference, "reference").ravel()
    if v.shape != r.shape:
        raise ValueError(f"reference must have the shape of values, got {r.shape} and {v.shape}")
    if not (np.isfinite(v).all() and np.isfinite(r).all()):
        raise ValueError("values and reference must be finite")
    labs = tuple(str(x) for x in labels) if labels is not None else tuple(str(i) for i in range(v.size))
    if len(labs) != v.size:
        raise ValueError(f"labels must have one entry per value, got {len(labs)} for {v.size}")
    err = np.abs(v - r)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(r != 0, err / np.abs(np.where(r != 0, r, 1.0)), math.nan)
    return PricingErrorTable(labels=labs, values=v, reference=r, abs_error=err, rel_error=rel,
                             max_abs_error=float(err.max()), rmse=float(np.sqrt(np.mean(err ** 2))),
                             reference_label=str(reference_label), measure=measure)


_CO_UNITS: Mapping[str, str] = {
    "h": "step size (grid spacing, 1/steps or 1/sqrt(paths))", "err": "absolute error (units of the quantity)",
    "order": "dimensionless (slope of ln|err| on ln h)", "intercept": "ln(units of the quantity)",
    "r_squared": "dimensionless",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class ConvergenceOrder(AnalyticsResult):
    """Empirical convergence order from errors at decreasing step sizes."""

    h: np.ndarray
    err: np.ndarray
    order: float
    intercept: float
    r_squared: float
    measure: str
    units: Mapping[str, str] = field(default_factory=lambda: _CO_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("h", "err"), floats=("order", "intercept", "r_squared"))


def convergence_order(h: Any, err: Any, *, measure: str) -> ConvergenceOrder:
    """Least-squares slope of ln|err| on ln h (h > 0, err ≠ 0, at least two points)."""
    hh = as_real_array(h, "h").ravel()
    ee = as_real_array(err, "err").ravel()
    if hh.size != ee.size or hh.size < 2:
        raise ValueError("h and err must have the same length, at least 2")
    if not (np.isfinite(hh).all() and (hh > 0).all()):
        raise ValueError("h must be finite and positive")
    if not (np.isfinite(ee).all() and (ee != 0).all()):
        raise ValueError("err must be finite and nonzero (a log-log fit needs ln|err|)")
    x, y = np.log(hh), np.log(np.abs(ee))
    A = np.column_stack([np.ones_like(x), x])
    (c, p), *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - (c + p * x)
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - float(np.sum(resid ** 2)) / ss_tot if ss_tot > 0 else math.nan
    return ConvergenceOrder(h=hh, err=ee, order=float(p), intercept=float(c), r_squared=r2, measure=measure)


_CF_UNITS: Mapping[str, str] = {
    "rmse_vol_pts": "vol points (the result's own rmse_vol_pts)", "max_abs_error_vol_pts": "vol points",
    "n_quotes": "count of quotes with a finite IV error",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationFit(AnalyticsResult):
    """Fit quality of a calibration in implied-vol points."""

    model_id: str
    rmse_vol_pts: float
    max_abs_error_vol_pts: float
    n_quotes: int
    measures: tuple[str, ...]
    units: Mapping[str, str] = field(default_factory=lambda: _CF_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, floats=("rmse_vol_pts", "max_abs_error_vol_pts"), ints=("n_quotes",))


def _labels(measures: Any) -> tuple[str, ...]:
    out: list[str] = []
    values = measures.values() if isinstance(measures, Mapping) else [measures]
    for labs in values:
        for lab in ((labs,) if isinstance(labs, str) else labs):
            if lab not in out:
                out.append(lab)
    return tuple(out)


def calibration_fit(result: Any) -> CalibrationFit:
    """RMSE (as reported by the result) and max abs IV error, in vol points, of a ``CalibrationResult``."""
    err = np.asarray(result.iv_error, dtype=float)
    finite = err[np.isfinite(err)]
    return CalibrationFit(model_id=str(result.model_id), rmse_vol_pts=float(result.rmse_vol_pts),
                          max_abs_error_vol_pts=float(np.abs(finite).max() * VOL_POINTS) if finite.size else math.nan,
                          n_quotes=int(finite.size), measures=_labels(result.measures))


_FL_UNITS: Mapping[str, str] = {
    "qlike_patton": "dimensionless loss (Patton QLIKE, mean)", "qlike_normalized": "dimensionless loss (mean)",
    "mse": "variance² (mean squared error of total variance)", "n": "count of forecast origins",
    "horizon": "sessions ahead",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class ForecastLossTable(AnalyticsResult):
    """Forecast losses per (model, horizon), aligned arrays."""

    model_id: tuple[str, ...]
    horizon: tuple[int, ...]
    n: np.ndarray
    qlike_patton: np.ndarray
    qlike_normalized: np.ndarray
    mse: np.ndarray
    measures: tuple[str, ...]
    units: Mapping[str, str] = field(default_factory=lambda: _FL_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("n", "qlike_patton", "qlike_normalized", "mse"))


def forecast_loss_table(evaluation: Any) -> ForecastLossTable:
    """One row per ``evaluation.summary`` entry (QLIKE, MSE, n), labels merged in row order."""
    rows = tuple(evaluation.summary)
    if not rows:
        raise ValueError("evaluation.summary is empty")
    labels: list[str] = []
    for r in rows:
        for lab in _labels(r.measures):
            if lab not in labels:
                labels.append(lab)
    return ForecastLossTable(model_id=tuple(str(r.model_id) for r in rows), horizon=tuple(int(r.horizon) for r in rows),
                             n=np.array([r.n for r in rows], dtype=float),
                             qlike_patton=np.array([r.qlike_patton for r in rows], dtype=float),
                             qlike_normalized=np.array([r.qlike_normalized for r in rows], dtype=float),
                             mse=np.array([r.mse for r in rows], dtype=float), measures=tuple(labels))
