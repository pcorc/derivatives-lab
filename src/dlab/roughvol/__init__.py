"""dlab.roughvol — rough fractional stochastic volatility (RFSV): simulation, estimation, forecasting.

Phase 6 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 6; Phase 6 interface contract §7–§8). Gate G0
lands this package file only; the submodules arrive with builders B6 / B7 and the exports with the lead
at G10.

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

__all__: list[str] = []
