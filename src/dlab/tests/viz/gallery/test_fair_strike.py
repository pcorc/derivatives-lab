"""Tests of the M03 gallery chart ``fair_strike`` (dlab.viz._gallery.fair_strike).

Goldens are closed forms written here: the BS fair variance strike 1e4 sigma^2 tau A / N (session basis,
ERRATA VS-12) and the exact-GBM expectation of the no-mean realised variance
1e4 tau (A / N) (s^2 + (mu - s^2/2)^2 dt).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.viz._gallery.fair_strike import GlFairStrikeData, gl_fair_strike_data, plot_gl_fair_strike

A = 252


def _golden_fair(sig, tau, n):
    return 1e4 * np.asarray(sig) ** 2 * tau * A / n


def _golden_rv(s, mu, tau, n):
    s = np.asarray(s)
    return 1e4 * tau * A / n * (s**2 + (mu - 0.5 * s**2) ** 2 * (tau / n))


def test_fair_strike_matches_bs_closed_form():
    d = gl_fair_strike_data(n_paths=4)
    tau = 30.0 / 365.0
    sig = np.linspace(0.12, 0.36, 7)
    assert_close(d.sigma_implied, sig, atol=1e-12)
    assert_close(d.fair_var_pts, _golden_fair(sig, tau, 21), rtol=5e-3, label="strip vs sigma^2 tau A/N")
    assert_close(d.fair_closed_form, _golden_fair(sig, tau, 21), rtol=1e-12)
    # the strip's own discretization estimate accounts for the gap
    gap = d.fair_var_pts - _golden_fair(sig, tau, 21)
    assert_close(gap, np.array(d.diagnostics["strip_error_var_pts"]), rtol=0.05, atol=1e-3)


def test_realised_mean_converges_to_closed_form_expectation():
    mu = 0.06
    d = gl_fair_strike_data(n_paths=400, n_levels=4, vol_premium=0.02, mu=mu, seed=11)
    tau = 30.0 / 365.0
    s_real = np.linspace(0.12, 0.36, 4) - 0.02
    assert_close(d.sigma_real, s_real, atol=1e-12)
    assert_mc_within(d.realised_mean, d.realised_se, _golden_rv(s_real, mu, tau, 21), n_tests=4,
                     label="mean realised variance vs exact-GBM expectation")


def test_q_consistent_mean_difference_is_drift_term_only():
    # vol_premium = 0: realised variance is unbiased for sigma^2 up to the (mu - s^2/2)^2 dt term
    mu, tau, n = 0.06, 30.0 / 365.0, 21
    d = gl_fair_strike_data(vol_premium=0.0, mu=mu, n_paths=300, n_levels=3, seed=5)
    sig = np.linspace(0.12, 0.36, 3)
    expected = float(np.mean(_golden_rv(sig, mu, tau, n) - _golden_fair(sig, tau, n)))
    strip = float(np.max(np.abs(d.diagnostics["strip_error_var_pts"])))
    assert_mc_within(d.mean_difference, d.mean_difference_se, expected, abs_floor=strip,
                     label="Q-consistent mean realised - fair")


def test_vol_premium_gives_negative_mean_difference():
    mu, tau, n, vp = 0.06, 30.0 / 365.0, 21, 0.03
    d = gl_fair_strike_data(vol_premium=vp, mu=mu, n_paths=300, n_levels=3, seed=7)
    sig = np.linspace(0.12, 0.36, 3)
    expected = float(np.mean(_golden_rv(sig - vp, mu, tau, n) - _golden_fair(sig, tau, n)))
    assert expected < -50.0
    strip = float(np.max(np.abs(d.diagnostics["strip_error_var_pts"])))
    assert_mc_within(d.mean_difference, d.mean_difference_se, expected, abs_floor=strip,
                     label="variance risk premium")


def test_measures_units_and_shapes():
    d = gl_fair_strike_data(n_paths=5, n_levels=3)
    assert isinstance(d, GlFairStrikeData)
    assert d.measures["fair_var_pts"] == ("Q-model-free",)
    assert d.measures["realised_var_pts"] == ("P",)
    assert d.measures["fair_closed_form"] == ("Q-model:bs",)
    assert d.realised_var_pts.shape == (3, 5)
    for name in ("fair_var_pts", "realised_var_pts", "mean_difference", "tau", "mu", "n_sessions"):
        assert d.units[name]
    assert not d.realised_var_pts.flags.writeable


def test_seed_reproducible_and_seed_sensitive():
    a = gl_fair_strike_data(n_paths=6, seed=3)
    b = gl_fair_strike_data(n_paths=6, seed=3)
    c = gl_fair_strike_data(n_paths=6, seed=4)
    assert_close(a.realised_var_pts, b.realised_var_pts, atol=1e-12)
    assert np.max(np.abs(a.realised_var_pts - c.realised_var_pts)) > 1.0


@pytest.mark.parametrize("kw", [
    {"sigma_low": 0.4}, {"sigma_low": -0.1}, {"vol_premium": 0.2}, {"vol_premium": -0.01},
    {"n_levels": 1}, {"n_paths": 1}, {"n_sessions": True}, {"n_strikes": 5}, {"calendar_days": 0.0},
    {"mu": float("nan")}, {"r": "x"}, {"n_levels": 2.0},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_fair_strike_data(**kw)


def test_render_has_labelled_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plot_gl_fair_strike(gl_fair_strike_data())
    try:
        for ax in fig.axes:
            if ax.get_visible():
                assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
                assert "var pts" in ax.get_xlabel() and "var pts" in ax.get_ylabel()
    finally:
        plt.close(fig)


def test_plot_rejects_wrong_input():
    with pytest.raises(ValueError):
        plot_gl_fair_strike({"fair_var_pts": [1.0]})
