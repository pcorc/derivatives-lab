"""dlab.analytics.quality: pricing error, convergence order, calibration fit, forecast losses (M02 WP3).

Sources: docs/conventions.md section 14; docs/milestones/M02_visualization/PLAN.md WP3.
"""
from __future__ import annotations

import math
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

from dlab.analytics import quality as Q
from dlab.tests._helpers import assert_close, loglog_slope


def test_pricing_error_table_by_hand():
    t = Q.pricing_error_table([10.1, 4.95, 0.0], [10.0, 5.0, 0.0], labels=("a", "b", "c"), measure="Q")
    assert_close(t.abs_error, [0.1, 0.05, 0.0], rtol=1e-12, atol=1e-15)
    assert_close(t.rel_error[:2], [0.01, 0.01], rtol=1e-12)
    assert math.isnan(t.rel_error[2])
    assert_close(t.max_abs_error, 0.1, rtol=1e-12)
    assert_close(t.rmse, math.sqrt((0.01 + 0.0025) / 3), rtol=1e-12)
    assert t.labels == ("a", "b", "c") and t.measure == "Q" and t.reference_label == "oracle"


def test_pricing_error_table_refuses_mismatched_shapes_and_a_missing_label():
    with pytest.raises(ValueError, match="reference"):
        Q.pricing_error_table([1.0, 2.0], [1.0], measure="Q")
    with pytest.raises(TypeError):
        Q.pricing_error_table([1.0], [1.0])  # measure is required


def test_convergence_order_recovers_known_orders_and_agrees_with_the_test_helper():
    h = np.array([0.1, 0.05, 0.025, 0.0125])
    for p in (1.0, 2.0, 0.5):
        err = 3.0 * h ** p
        c = Q.convergence_order(h, err, measure="Q")
        assert_close(c.order, p, rtol=1e-12)
        assert_close(c.intercept, math.log(3.0), rtol=1e-12)
        assert_close(c.r_squared, 1.0, rtol=1e-12)
    noisy = h ** 2 * (1 + 0.05 * np.array([1, -1, 1, -1]))
    assert_close(Q.convergence_order(h, noisy, measure="Q").order, loglog_slope(h, noisy), rtol=1e-12)


def test_convergence_order_needs_positive_steps_and_nonzero_errors():
    with pytest.raises(ValueError, match="h"):
        Q.convergence_order([0.1, 0.0], [1.0, 2.0], measure="Q")
    with pytest.raises(ValueError, match="err"):
        Q.convergence_order([0.1, 0.05], [0.0, 0.0], measure="Q")


def test_calibration_fit_reads_the_result_in_vol_points():
    res = SimpleNamespace(model_id="heston", rmse_vol_pts=0.31, rmse_iv=0.0031,
                          iv_error=np.array([0.002, -0.004, np.nan, 0.001]),
                          measures=MappingProxyType({"model_iv": ("Q-model:heston",), "market_iv": ("traded",)}))
    f = Q.calibration_fit(res)
    assert (f.model_id, f.n_quotes) == ("heston", 3)
    assert_close([f.rmse_vol_pts, f.max_abs_error_vol_pts], [0.31, 0.4], rtol=1e-12)
    assert f.measures == ("Q-model:heston", "traded")


def test_forecast_loss_table_keeps_rows_and_labels():
    rows = tuple(SimpleNamespace(model_id=m, horizon=h, n=100, qlike_patton=q, qlike_normalized=q / 2, mse=q * 1e-6,
                                 measures=MappingProxyType({"qlike_patton": (f"P-forecast:{m}", "P")}))
                 for m, h, q in (("garch", 1, 0.2), ("ewma", 1, 0.3)))
    t = Q.forecast_loss_table(SimpleNamespace(summary=rows))
    assert t.model_id == ("garch", "ewma") and t.horizon == (1, 1)
    assert_close(t.qlike_patton, [0.2, 0.3], rtol=1e-15)
    assert t.measures == ("P-forecast:garch", "P", "P-forecast:ewma")
