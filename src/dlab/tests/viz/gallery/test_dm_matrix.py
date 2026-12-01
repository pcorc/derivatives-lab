"""Tests of the M03 gallery chart ``gl_dm_matrix`` (Diebold-Mariano matrix and QLIKE / MSE loss table).

Goldens are computed independently in this file from the builder's returns and per-origin forecasts: the target
(sum of squared returns after the origin), the rolling sample-variance forecast, the QLIKE / MSE formulas of
docs/conventions.md (VF8: Patton h/f + ln f, normalized h/f - ln(h/f) - 1, MSE (h - f)^2) and the DM statistic
mean(d) / sqrt(lrv / n) with the uniform-kernel long-run variance on L = H - 1 lags and the HLN factor
(ERRATA GV-25), p-values from scipy.stats.t.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.dm_matrix import GlDmMatrixData, gl_dm_matrix_data, plot_gl_dm_matrix


@pytest.fixture(scope="module")
def d() -> GlDmMatrixData:
    return gl_dm_matrix_data()


def _dm_independent(l1: np.ndarray, l2: np.ndarray, h: int) -> tuple[float, float, float]:
    x = l1 - l2
    n = x.size
    xc = x - x.mean()
    lrv = float(np.sum(xc * xc)) / n
    for lag in range(1, h):
        lrv += 2.0 * float(np.sum(xc[lag:] * xc[:-lag])) / n
    dm = x.mean() / math.sqrt(lrv / n)
    hln = dm * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    p = 2.0 * stats.t.sf(abs(hln), n - 1)
    return dm, hln, p


def test_dm_matrix_antisymmetric_with_nan_diagonal(d):
    m = len(d.models)
    assert d.dm_stat.shape == (m, m) and m == 5
    assert np.all(np.isnan(np.diag(d.dm_stat))) and np.all(np.isnan(np.diag(d.dm_stat_hln)))
    off = ~np.eye(m, dtype=bool)
    assert np.all(np.isfinite(d.dm_stat[off]))
    assert_close(d.dm_stat[off], -d.dm_stat.T[off], atol=1e-12, label="DM antisymmetry")
    assert_close(d.dm_stat_hln[off], -d.dm_stat_hln.T[off], atol=1e-12, label="HLN antisymmetry")
    assert_close(d.dm_pvalue[off], d.dm_pvalue.T[off], atol=1e-15, label="p symmetric")
    assert np.all((d.dm_pvalue[off] > 0.0) & (d.dm_pvalue[off] <= 1.0))


def test_dm_statistics_match_independent_computation(d):
    for i, j in ((0, 4), (0, 2), (1, 3)):
        dm, hln, p = _dm_independent(d.loss_patton[i], d.loss_patton[j], d.horizon)
        assert_close(d.dm_stat[i, j], dm, rtol=1e-9, label=f"DM {d.models[i]}|{d.models[j]}")
        assert_close(d.dm_stat_hln[i, j], hln, rtol=1e-9, label="HLN")
        assert_close(d.dm_pvalue[i, j], p, rtol=1e-8, atol=1e-14, label="p-value")


def test_dm_two_step_horizon_uses_one_hac_lag():
    d2 = gl_dm_matrix_data(horizon=2)
    pair = d2.diagnostics["dm_pairs"][f"{d2.models[0]}|{d2.models[4]}"]
    if pair["fallback"]:
        pytest.skip("uniform long-run variance non-positive: library used the flagged Bartlett fallback")
    assert pair["lags"] == 1
    r = d2.returns
    assert_close(d2.target_tv, r[d2.origins + 1] ** 2 + r[d2.origins + 2] ** 2, rtol=1e-12, atol=1e-18)
    dm, hln, p = _dm_independent(d2.loss_patton[0], d2.loss_patton[4], 2)
    assert_close(d2.dm_stat[0, 4], dm, rtol=1e-9, label="DM H=2")
    assert_close(d2.dm_pvalue[0, 4], p, rtol=1e-8, atol=1e-14, label="p H=2")


def test_target_and_historical_forecast_are_point_in_time(d):
    r = d.returns
    t = d.origins
    assert d.point_in_time and d.diagnostics["lookahead"] is None
    assert int(t[0]) == d.window - 1 and int(t[-1]) + d.horizon <= r.size - 1
    assert_close(d.target_tv, r[t + 1] ** 2, rtol=1e-12, atol=1e-18, label="target = next squared return")
    k = d.models.index("hist")
    hist = np.array([np.mean(r[s - d.hist_window + 1:s + 1] ** 2) for s in t])
    assert_close(d.forecast_tv[k], hist * d.horizon, rtol=1e-10, label="rolling sample variance")


def test_loss_table_matches_convention_formulas(d):
    h = d.target_tv
    for k in range(len(d.models)):
        f = d.forecast_tv[k]
        assert np.all(f > 0.0)
        patton = h / f + np.log(f)
        assert_close(d.loss_patton[k], patton, rtol=1e-12, label="Patton QLIKE per origin")
        assert_close(d.qlike_patton[k], patton.mean(), rtol=1e-12, label="mean Patton QLIKE")
        pos = h > 0.0
        x = h[pos] / f[pos]
        assert_close(d.qlike_normalized[k], np.mean(x - np.log(x) - 1.0), rtol=1e-9, label="normalized QLIKE")
        assert_close(d.mse[k], np.mean((h - f) ** 2), rtol=1e-12, label="MSE")
        assert_close(d.n[k], h.size, atol=0.5)
    # the two QLIKE forms differ by a function of the target only, so their model differences agree (GV-24)
    assert_close(np.diff(d.qlike_patton), np.diff(d.qlike_normalized), rtol=1e-8, atol=1e-12)


def test_dgp_parameters_closed_form(d):
    assert_close(d.omega, d.ann_vol ** 2 / 252.0 * (1.0 - d.alpha - d.beta), rtol=1e-14)
    assert d.returns.size == 750


def test_labels_and_units(d):
    assert all(lab.startswith("P-forecast:") for lab in d.model_labels)
    for key in ("dm_stat", "dm_pvalue", "qlike_patton", "mse"):
        assert d.measures[key][-1] == "P"
    assert d.measures["returns"] == ("P",)
    for key in ("dm_stat", "dm_pvalue", "qlike_patton", "qlike_normalized", "mse", "forecast_tv", "target_tv"):
        assert d.units[key]
    with pytest.raises(ValueError, match="read-only"):
        d.dm_stat[0, 1] = 0.0


def test_seed_reproducible():
    a = gl_dm_matrix_data(n=400, seed=11)
    b = gl_dm_matrix_data(n=400, seed=11)
    c = gl_dm_matrix_data(n=400, seed=12)
    assert_close(a.returns, b.returns, rtol=1e-15, atol=1e-18)
    off = ~np.eye(5, dtype=bool)
    assert_close(a.dm_stat[off], b.dm_stat[off], rtol=1e-12)
    assert np.max(np.abs(a.returns - c.returns)) > 1e-6


@pytest.mark.parametrize("kw", [
    {"alpha": 0.2, "beta": 0.8}, {"alpha": 0.0}, {"beta": True}, {"ann_vol": -0.1}, {"horizon": 0},
    {"hist_window": 300}, {"n": 260}, {"window": 30}, {"significance": 1.5}, {"refit_every": 0},
    {"n": 500.0},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_dm_matrix_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_dm_matrix(d)
    try:
        axes = [a for a in fig.axes if a.get_visible() and a.axison]
        assert axes
        for ax in axes:
            assert ax.get_ylabel().strip()
        heat = fig.axes[0]
        assert heat.get_xlabel().strip() and heat.get_title().strip()
        assert fig.axes[1].get_title().strip()  # the loss table (axis off)
    finally:
        plt.close(fig)
