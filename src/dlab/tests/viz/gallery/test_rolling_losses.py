"""Tests of the M03 gallery chart ``rolling_losses`` (dlab.viz._gallery.rolling_losses).

Goldens are recomputed in the test from the returns and forecasts the builder carries (QLIKE formula of
docs/conventions.md, Patton form h/f + ln f; targets as sums of squared returns), never read back from the builder's
own aggregates; the no-look-ahead check compares a full-length run with a truncated one.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.rolling_losses import GlRollingLossesData, gl_rolling_losses_data, plot_gl_rolling_losses


@pytest.fixture(scope="module")
def d() -> GlRollingLossesData:
    return gl_rolling_losses_data()


def _targets(r: np.ndarray, origins: np.ndarray, H: int) -> np.ndarray:
    return np.array([sum(r[s] ** 2 for s in range(t + 1, t + H + 1)) for t in origins])


def test_final_cumulative_loss_equals_the_independent_qlike_sum(d):
    h = _targets(d.returns, d.origins, d.horizon)
    assert_close(d.target_tv, h, rtol=1e-12, label="target TV")
    for i, k in enumerate(d.models):
        f = d.forecast_tv[i]
        assert np.all(f > 0.0)
        total = 0.0
        for hj, fj in zip(h, f):
            total += hj / fj + np.log(fj)
        assert_close(d.cum_loss[i, -1], total, rtol=1e-10, label=f"cumulative QLIKE {k}")
        assert_close(d.mean_loss[i], total / len(h), rtol=1e-10, label=f"mean QLIKE {k}")
    b = d.models.index(d.benchmark)
    assert_close(d.cum_diff[b], np.zeros(len(d.origins)), atol=1e-12, label="benchmark differential")


def test_trailing_mean_matches_an_independent_window_mean(d):
    W = d.roll_window
    for i in range(len(d.models)):
        for j in (0, len(d.rolling_origins) // 2, len(d.rolling_origins) - 1):
            ref = float(np.mean(d.loss[i, j:j + W]))
            assert_close(d.rolling_mean[i, j], ref, rtol=1e-12, label=f"trailing mean {i}, {j}")
    assert d.rolling_origins[0] == d.origins[W - 1] and d.rolling_origins[-1] == d.origins[-1]


def test_origins_strictly_increase_and_stay_inside_the_sample(d):
    o = d.origins
    assert np.all(np.diff(o) > 0)
    assert o[0] == d.window - 1                       # the first full window ends there
    assert o[-1] + d.horizon <= d.n - 1               # every target is observed
    assert len(o) == d.n - d.window - d.horizon + 1


def test_no_forecast_uses_data_after_its_origin(d):
    assert d.diagnostics["point_in_time"] is True
    assert all(d.diagnostics["point_in_time_by_model"].values())
    # truncating the series must leave every forecast at a common origin unchanged (the simulated path of a
    # shorter run is a prefix of the longer one; refits happen at the same origin ordinals)
    short = gl_rolling_losses_data(n=800)
    assert_close(short.returns, d.returns[:800], rtol=1e-15, atol=0.0, label="prefix path")
    m = len(short.origins)
    assert np.array_equal(short.origins, d.origins[:m])
    for i, k in enumerate(d.models):
        assert_close(short.forecast_tv[i], d.forecast_tv[i, :m], rtol=1e-10, label=f"forecast {k}")


def test_true_parameter_forecast_uses_only_the_window_ending_at_the_origin(d):
    from dlab.volforecast import garch as G
    i = d.models.index("gjr11-true")
    params = {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": d.gamma, "beta[1]": 0.90}
    for j in (0, len(d.origins) // 3, len(d.origins) - 1):
        t = int(d.origins[j])
        win = d.returns[t - d.window + 1:t + 1]
        fc = G.forecast_with_params(win, G.GarchSpec(o=1), params, d.horizon)
        assert_close(d.forecast_tv[i, j], fc.total_at(d.horizon), rtol=1e-12, label=f"oracle forecast at {t}")


def test_labels_units_and_ranking(d):
    assert d.models == ("gjr11-true", "garch11-qmle", "ewma")
    assert d.model_labels == ("P-forecast:gjr11-normal", "P-forecast:garch11-normal", "P-forecast:ewma")
    assert d.measures["target_tv"] == ("P",) and d.measures["returns"] == ("P",)
    assert set(d.measures["cum_loss"]) == set(d.model_labels) | {"P"}
    for name in ("returns", "origins", "forecast_tv", "target_tv", "loss", "cum_loss", "cum_diff", "rolling_mean",
                 "mean_loss", "dm_hln", "dm_pvalue", "horizon", "window"):
        assert d.units[name]
    assert "code" not in d.diagnostics
    assert np.isnan(d.dm_hln[2]) and np.isnan(d.dm_pvalue[2])
    # the true-parameter oracle beats EWMA on this path (stated DM significance)
    assert d.cum_diff[0, -1] < 0.0 and d.dm_hln[0] < 0.0 and d.dm_pvalue[0] < 0.05
    assert not d.loss.flags.writeable


def test_seed_reproducibility():
    a = gl_rolling_losses_data(n=700, window=500, roll_window=50, seed=3)
    b = gl_rolling_losses_data(n=700, window=500, roll_window=50, seed=3)
    c = gl_rolling_losses_data(n=700, window=500, roll_window=50, seed=4)
    assert_close(a.cum_loss, b.cum_loss, rtol=1e-14, label="same seed")
    assert not np.allclose(a.returns, c.returns)


@pytest.mark.parametrize("kw", [
    {"gamma": 0.2},                    # persistence 0.03 + 0.1 + 0.90 >= 1
    {"gamma": 0.14},                   # persistence exactly 1 (boundary)
    {"roll_window": 500, "horizon": 2},  # 499 origins at n 1000, window 500, H 2
    {"gamma": -0.01},
    {"gamma": float("nan")},
    {"gamma": True},
    {"horizon": 0},
    {"horizon": 1.0},
    {"roll_window": 10_000},
    {"window": 50},
    {"n": 500, "window": 500},
    {"refit_every": 0},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_rolling_losses_data(**kw)


def test_render_has_labelled_axes(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_rolling_losses(d)
    try:
        axes = fig.get_axes()
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
    finally:
        plt.close(fig)
