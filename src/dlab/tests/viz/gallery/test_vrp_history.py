"""Tests for the VRP-history gallery panel (``dlab.viz._gallery.vrp_history``).

Goldens are independent computations written here: the realized variance from the spot path's forward window,
the VRP as implied minus realized, and the closed-form P expectation of the lognormal AR(1) log-variance (with
the Black-Scholes MFIV limit sigma^2 for the implied leg).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close, independent_seeds
from dlab.viz._gallery.vrp_history import GlVrpHistoryData, gl_vrp_history_data, plot_gl_vrp_history

A = 252


@pytest.fixture(scope="module")
def d() -> GlVrpHistoryData:
    return gl_vrp_history_data()


def _rv_forward(spot: np.ndarray, t: int, h: int) -> float:
    r = np.diff(np.log(spot[t:t + h + 1]))
    assert r.size == h
    return float(A / h * np.sum(r * r))


def test_vrp_is_implied_minus_realized(d):
    vrp = np.array([d.implied_variance[i] - d.realized_variance[i] for i in range(d.n_dates)])
    assert_close(d.vrp, vrp, atol=1e-15, rtol=1e-12, label="vrp")
    vp = np.array([100.0 * (math.sqrt(d.implied_variance[i]) - math.sqrt(d.realized_variance[i]))
                   for i in range(d.n_dates)])
    assert_close(d.vrp_vol_points, vp, atol=1e-12, rtol=1e-12, label="vrp_vol_points")
    assert_close(d.mean_vrp_vol_points, float(np.mean(vp)), atol=1e-12, label="mean")


def test_realized_uses_forward_window_only(d):
    h = d.horizon
    assert d.spot.size == d.asof_index[-1] + h + 1  # every as-of has a complete forward window
    fwd = np.array([_rv_forward(d.spot, int(t), h) for t in d.asof_index])
    assert_close(d.realized_variance, fwd, atol=1e-15, rtol=1e-10, label="forward rv")
    # the trailing window (returns up to t) is a different number: the leg is not backward-looking
    i = d.n_dates - 1
    t = int(d.asof_index[i])
    back = _rv_forward(d.spot, t - h, h)
    assert abs(back - d.realized_variance[i]) > 1e-6


def test_point_in_time_longer_history_does_not_change_past():
    short = gl_vrp_history_data(n_dates=20, seed=7)
    long = gl_vrp_history_data(n_dates=35, seed=7)
    n = short.n_dates
    assert_close(long.spot[:short.spot.size], short.spot, rtol=1e-13, label="spot prefix")
    assert_close(long.implied_variance[:n], short.implied_variance, rtol=1e-12, label="implied prefix")
    assert_close(long.realized_variance[:n], short.realized_variance, rtol=1e-12, label="realized prefix")
    assert np.all(long.asof[:n] == short.asof)


def test_implied_leg_uses_only_state_at_asof_closed_form(d):
    # independent closed form: E_t[v_{t+j}] of the lognormal AR(1), j = 0..h-1, from v_t alone
    phi = math.exp(-d.kappa / A)
    xbar = math.log(d.vol_mean ** 2)
    s2 = d.logvar_sd ** 2
    pe = []
    for t in d.asof_index:
        xt = math.log(d.variance_state[int(t)])
        pe.append(sum(math.exp(xbar + phi ** j * (xt - xbar) + 0.5 * s2 * (1 - phi ** (2 * j)))
                      for j in range(d.horizon)) / d.horizon)
    pe = np.array(pe)
    assert_close(d.p_expected_variance, pe, rtol=1e-12, label="P expectation")
    # Black-Scholes flat smile: MFIV -> sigma_q^2 = (1 + premium) pe up to the O(dK^2) strip bias (+0.2%)
    assert_close(d.implied_variance, (1 + d.premium) * pe, rtol=5e-3, label="MFIV vs sigma_q^2")
    assert_close(d.quote_vol, np.sqrt((1 + d.premium) * pe), rtol=1e-12, label="quote vol")


def test_variance_state_matches_spot_returns(d):
    # returns r_k = sqrt(v_{k-1}/A) z_k - v_{k-1}/(2A): standardized residuals have unit variance
    r = np.diff(np.log(d.spot))
    v = d.variance_state
    z = (r + v / (2 * A)) / np.sqrt(v / A)
    n = z.size
    se = math.sqrt(2.0 / n)  # SE of the sample second moment of N(0,1)
    assert abs(float(np.mean(z * z)) - 1.0) < 4.0 * se


def test_labels_and_units(d):
    assert d.measures["implied_variance"] == ("Q-model-free",)
    assert d.measures["realized_variance"] == ("P",)
    assert d.measures["vrp"] == ("Q-model-free", "P")
    assert d.measures["p_expected_variance"][0].startswith("P-forecast:")
    for name in ("implied_variance", "realized_variance", "vrp", "vrp_vol_points", "spot", "horizon"):
        assert d.units[name]
    assert d.diagnostics["lookahead"] is False
    assert all(s == "ok" for s in d.diagnostics["mfiv_status"])


def test_seed_reproducible_and_seed_sensitive():
    a = gl_vrp_history_data(n_dates=10, seed=3)
    b = gl_vrp_history_data(n_dates=10, seed=3)
    assert_close(a.vrp, b.vrp, atol=1e-15, rtol=1e-13)
    g1, g2 = independent_seeds(2)
    c = gl_vrp_history_data(n_dates=10, seed=g1)
    e = gl_vrp_history_data(n_dates=10, seed=g2)
    assert np.max(np.abs(c.vrp - e.vrp)) > 1e-6
    assert "Generator" in c.caption and "object at" not in c.caption


def test_premium_zero_centres_ex_ante_gap():
    d0 = gl_vrp_history_data(n_dates=10, premium=0.0, seed=1)
    assert_close(d0.implied_variance, d0.p_expected_variance, rtol=5e-3, label="no premium")


@pytest.mark.parametrize("kw", [
    {"n_dates": 1}, {"n_dates": 2.5}, {"step": 0}, {"horizon": 1}, {"n_strikes": 5}, {"vol_mean": 0.0},
    {"vol_mean": float("nan")}, {"kappa": -1.0}, {"logvar_sd": 0.0}, {"premium": -1.0}, {"S0": -5.0},
    {"seed": None}, {"seed": "x"}, {"seed": True},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_vrp_history_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_vrp_history(d)
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
    finally:
        plt.close(fig)
