"""dlab.roughvol — rough fractional stochastic volatility (RFSV): simulation, estimation, forecasting.

Phase 6 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 6; Phase 6 interface contract §7–§8). The
submodules landed with builders B6 / B7; the exports below were added by the lead at gate G10.

Submodules (contract RF1):
    fbm         — fractional Gaussian noise / fBM simulators (Davies-Harte, Toeplitz-Cholesky).
    rfsv        — the RFSV / fOU simulator and daily proxies.
    scaling     — the moment-scaling (smoothness) regression for H and ν (ERRATA RV-23, RV-27).
    bias        — proxy-averaging bias (Table C.1) and the RV-noise extension.
    adapters    — numpy-side RV preparation (the pandas side is ``dlab.data.io``).
    forecast    — the RFSV kernel predictor (E11 / E12), RFSVForecaster, RFSVProvider.
    benchmarks  — AR (Yule-Walker) and HAR benchmarks.
    evaluate    — the P ratio, rolling H and ``backtest`` on the volforecast rolling-origin engine.
    longmemory  — long-memory diagnostics (fractional differencing, V(t) scans; ERRATA RV-25, RV-26).

Exports (contract §12, gate G10). Submodule names never appear in ``__all__``.

Units: time in trading sessions; H dimensionless; ν per session^H on the log σ scale unless a field says
log RV; variances decimal² per session. Every result carries a measure label ("P" for simulations and
estimates, "P-forecast:rfsv" for forecasts).

Sources: SPEC_ROUGH_VOLATILITY Phases 1–3 and §3.9; specs/COMPONENT_CATALOG.md RV.C01–RV.C13;
docs/papers/2014-gjr-volatility-is-rough.md; ERRATA RV-01–RV-27.
"""

from . import fbm, rfsv, scaling, bias, adapters  # noqa: I001  (RF1 order)
from . import forecast, benchmarks, evaluate, longmemory  # noqa: E402,I001
from .adapters import prepare_rv
from .benchmarks import ARForecaster, HARForecaster
from .bias import f_theta, table_c1
from .evaluate import BacktestTable, backtest, p_ratio
from .fbm import FGNPaths, fbm_cov, fgn_autocov, simulate_fgn
from .forecast import RFSVForecaster, RFSVProvider, c_H, kernel_weights
from .longmemory import acf_bartlett, fracdiff, vt_scan
from .rfsv import RFSVPaths, daily_proxy, fou_autocov, m2_model, simulate_rfsv
from .scaling import ScalingFit, fit_scaling, m_q_delta, split_sample_H

__all__ = [
    "simulate_fgn", "FGNPaths", "fbm_cov", "fgn_autocov", "simulate_rfsv", "RFSVPaths",
    "daily_proxy", "fou_autocov", "m2_model", "fit_scaling", "ScalingFit", "split_sample_H",
    "m_q_delta", "kernel_weights", "c_H", "RFSVForecaster", "RFSVProvider", "ARForecaster",
    "HARForecaster", "backtest", "BacktestTable", "p_ratio", "vt_scan", "fracdiff", "acf_bartlett",
    "f_theta", "table_c1", "prepare_rv",
]
