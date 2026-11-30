"""Performance, risk and model-quality statistics for tables and dashboards (M02 WP3).

``dlab.analytics`` is numpy + scipy only and is not part of the ``dlab`` facade: import it explicitly
(``import dlab.analytics``), like ``dlab.viz``. It never imports ``dlab.viz`` or ``dlab.tests`` and reuses the
library's estimators (historical VaR / ES from ``dlab.exposure.p_scenarios.var_es``; calibration and forecast
results are read, not recomputed).

* ``performance``: ``return_stats`` (mean, vol, Sharpe, Sortino, drawdown and duration, CAGR, Calmar, skewness,
  kurtosis, hit rate), ``drawdown_path``, ``pnl_drawdown``, ``turnover``.
* ``risk``: ``historical_var_es``, ``parametric_var_es`` (normal, Cornish-Fisher) with confidence bands,
  ``stress_summary``.
* ``quality``: ``pricing_error_table``, ``convergence_order``, ``calibration_fit``, ``forecast_loss_table``.

Every result carries a measure label, units and ``to_record()``. Definitions: docs/conventions.md section 14.
"""
from __future__ import annotations

from dlab.analytics.performance import (DrawdownPath, PnLDrawdown, ReturnStats, TurnoverStats, drawdown_path,
                                        pnl_drawdown, return_stats, turnover)
from dlab.analytics.quality import (CalibrationFit, ConvergenceOrder, ForecastLossTable, PricingErrorTable,
                                    calibration_fit, convergence_order, forecast_loss_table, pricing_error_table)
from dlab.analytics.risk import StressSummary, VaREstimate, historical_var_es, parametric_var_es, stress_summary

__all__ = [
    "ReturnStats", "DrawdownPath", "PnLDrawdown", "TurnoverStats",
    "return_stats", "drawdown_path", "pnl_drawdown", "turnover",
    "VaREstimate", "StressSummary", "historical_var_es", "parametric_var_es", "stress_summary",
    "PricingErrorTable", "ConvergenceOrder", "CalibrationFit", "ForecastLossTable",
    "pricing_error_table", "convergence_order", "calibration_fit", "forecast_loss_table",
]
