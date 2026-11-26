"""dlab.volforecast — P-measure volatility forecasting, evaluation, the forecast bridge and the VRP.

Phase 6 subpackage (IMPLEMENTATION_PLAN.md §1.5, §2.2, §2.4, §4 Phase 6; Phase 6 interface contract §5–§6).
Submodules landed with builders B4 / B5; the exports below were added by the lead at gate G10.

Submodules (contract VF1):
    base         — ForecastResult, FitResult, FilterResult, ForecastInput, the VolModel / Forecaster /
                   PForecastProvider protocols, the session helpers and the only unit constants
                   (ANNUALIZATION_DEFAULT, PCT_SCALE, VOL_POINTS).
    innovations  — normal and standardized-t log-likelihood kernels.
    recursions   — the arch-compatible backcast and the ARCH / GARCH / GJR / EWMA filters.
    garch        — GarchSpec (`arch` index convention, ERRATA MS-32), fit, filter, forecast, simulate,
                   news impact; GarchModel, GarchForecaster, ParamForecaster.
    ewma         — EWMA (λ = 0.94 fixed) and EWMAModel.
    estimation   — the QMLE driver (SLSQP on RMS-scaled data) and standard errors.
    evaluation   — losses (QLIKE, MSE), Mincer-Zarnowitz, Diebold-Mariano, proxies and the
                   rolling-origin engine / evaluator (ERRATA GV-24, GV-25, GV-26).
    bridge       — ``forecast_value``: total-variance-matched BS pricing (ERRATA GV-15, GV-23).
    providers    — ConstantVarianceProvider, ArrayProvider, ModelProvider.
    vrp          — the variance risk premium on matched total variance (ERRATA HP-21).

Exports (contract §12, gate G10). Submodule names never appear in ``__all__``.

Units: returns are decimal log returns; variances are decimal² per session, unannualized; total variance is
the sum over the sessions in (t, t + H]; annualization by an explicit A for display only. Forecasts are
labelled "P-forecast:<model_id>".

Import rule: this package imports no ``dlab.roughvol``. statsmodels and the `arch` package are test oracles
only (owner decision D2). No module of this package is named ``arch``.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST Track V §3.9, §5.3, §6 A11–A13; SPEC_DERIVATIVES_LAB §3.10,
§6.10; SPEC_heston_pq_box_rates §3.6, §5, §6 A7; specs/COMPONENT_CATALOG.md GV.C17, GV.C18, GV.C21–GV.C23,
HP.C11; ERRATA GV-07, GV-10, GV-15, GV-23–GV-27, HP-21, MS-32.
"""

from . import base, innovations, recursions, estimation, garch, ewma  # noqa: I001  (VF1 order)
from . import evaluation, bridge, providers, vrp  # noqa: E402,I001
from .base import (
    FilterResult,
    FitResult,
    ForecastInput,
    Forecaster,
    ForecastResult,
    PForecastProvider,
    VolModel,
    expected_total_variance,
    session_date,
    session_dates,
)
from .bridge import forecast_value
from .evaluation import (
    DMResult,
    EvaluationResult,
    MZResult,
    RollingForecasts,
    diebold_mariano,
    evaluate,
    mincer_zarnowitz,
    mse,
    parkinson_variance,
    qlike,
    rolling_origin,
)
from .ewma import EWMAForecaster, EWMAModel, ewma_variance
from .garch import GarchForecaster, GarchModel, GarchSpec, ParamForecaster, SimulatedGarch
from .providers import ArrayProvider, ConstantVarianceProvider, ModelProvider
from .vrp import VRPResult, VRPRows, vrp_rows, vrp_term_structure

__all__ = [
    "ForecastResult", "FitResult", "FilterResult", "ForecastInput", "VolModel", "Forecaster",
    "PForecastProvider", "session_date", "expected_total_variance", "GarchSpec", "GarchForecaster",
    "ParamForecaster", "GarchModel", "EWMAModel", "SimulatedGarch", "EWMAForecaster",
    "ewma_variance", "session_dates", "qlike", "mse", "parkinson_variance", "mincer_zarnowitz",
    "MZResult", "diebold_mariano", "DMResult", "rolling_origin", "RollingForecasts", "evaluate",
    "EvaluationResult", "forecast_value", "ConstantVarianceProvider", "ArrayProvider",
    "ModelProvider", "vrp_term_structure", "VRPResult", "vrp_rows", "VRPRows",
]
