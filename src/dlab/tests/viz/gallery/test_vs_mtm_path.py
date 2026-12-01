"""Tests for the M03 chart ``vs_mtm_path`` (variance-swap mark-to-market along one seeded path).

Goldens are written here independently from the data's price path: log returns, the realized variance on the
contract / elapsed basis (1e4 A / N sum r^2, ERRATA VS-04), N_var = N_vega / (2 K), DF = exp(-r N_rem / A), and the
GBM closed form E[r^2] = sigma^2 dt + (mu - sigma^2 / 2)^2 dt^2 for the Monte Carlo check.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.viz._gallery.vs_mtm_path import GlVsMtmPathData, gl_vs_mtm_path_data, plot_gl_vs_mtm_path


def _indep_mark(d: GlVsMtmPathData, k: int) -> float:
    """V_t at n_t = k written from the definition (not from the library)."""
    r = np.diff(np.log(d.price[:k + 1]))
    K = 100.0 * d.sigma_implied
    n_var = d.notional_vega / (2.0 * K)
    df = math.exp(-d.r * (d.N_exp - k) / d.A)
    accrued = 1e4 * d.A / d.N_exp * float(np.sum(r * r))           # (k / N) x elapsed-basis variance
    remaining = (d.N_exp - k) / d.N_exp * K * K
    return n_var * df * (accrued + remaining - K * K)


def test_inception_mark_is_zero():
    d = gl_vs_mtm_path_data()
    assert_close(d.mtm[0], 0.0, atol=1e-6, label="V_0 at the fair strike")
    assert_close(d.strike_vol_pts, 100.0 * d.sigma_implied, rtol=1e-14)


@pytest.mark.parametrize("r", [0.0, 0.03, 0.08])
def test_expiry_mark_equals_payoff(r):
    d = gl_vs_mtm_path_data(r=r, sigma_real=0.3, sigma_implied=0.18, N_exp=63, seed=11)
    lr = np.diff(np.log(d.price))
    rv = 1e4 * d.A / d.N_exp * float(np.sum(lr * lr))
    K = 100.0 * 0.18
    payoff = d.notional_vega / (2.0 * K) * (rv - K * K)            # DF = 1 at expiry
    assert_close(d.final_mtm, payoff, rtol=1e-10, atol=1e-6)
    assert_close(d.mtm[-1], payoff, rtol=1e-10, atol=1e-6)
    assert_close(d.realized_vol_elapsed[-1], math.sqrt(rv), rtol=1e-12)
    assert_close(d.discount_factor[-1], 1.0, atol=1e-15)


def test_mid_life_marks_match_definition():
    d = gl_vs_mtm_path_data(r=0.05, seed=3)
    for k in (1, 17, 63, 100, d.N_exp - 1):
        assert_close(d.mtm[k], _indep_mark(d, k), rtol=1e-10, atol=1e-6, label=f"n_t={k}")
        assert_close(d.discount_factor[k], math.exp(-0.05 * (d.N_exp - k) / d.A), rtol=1e-14)
    # the legs sum to the mark
    assert_close(d.realized_leg + d.remaining_leg + d.strike_leg, d.mtm, rtol=1e-12, atol=1e-6)


def test_price_path_is_gbm_with_requested_start_and_length():
    d = gl_vs_mtm_path_data(S0=50.0, N_exp=20)
    assert d.price.shape == (21,) and d.mtm.shape == (21,) and d.n_obs[-1] == 20
    assert_close(d.price[0], 50.0, rtol=1e-15)
    assert_close(d.t_years, np.arange(21) / 252, rtol=1e-15)
    assert np.isnan(d.realized_vol_elapsed[0])


def test_measures_and_units():
    d = gl_vs_mtm_path_data()
    assert d.measures["price"] == ("P",)
    assert d.measures["mtm"] == ("traded", "Q-model:bs_flat")
    assert d.measures["final_mtm"] == ("traded",)
    assert d.diagnostics["mark_value_measures"] == (("traded", "Q-model:bs_flat"), ("traded",))
    for name in ("mtm", "price", "realized_vol_elapsed", "strike_vol_pts", "final_mtm", "t_years"):
        assert d.units[name]
    assert not d.mtm.flags.writeable


def test_seed_reproducible_and_distinct():
    a, b, c = gl_vs_mtm_path_data(seed=5), gl_vs_mtm_path_data(seed=5), gl_vs_mtm_path_data(seed=6)
    assert_close(a.mtm, b.mtm, rtol=1e-15, atol=1e-12)
    assert np.max(np.abs(a.price - c.price)) > 1e-6


def test_mean_payoff_matches_closed_form():
    """E^P[V_T] = N_var (1e4 A E[r^2] - K^2) with E[r^2] = sigma^2 dt + (mu - sigma^2/2)^2 dt^2."""
    mu, sig, sig_i, N, A, nv = 0.05, 0.25, 0.2, 42, 252, 100_000.0
    vals = np.array([gl_vs_mtm_path_data(mu=mu, sigma_real=sig, sigma_implied=sig_i, N_exp=N, A=A,
                                         notional_vega=nv, seed=g).final_mtm for g in independent_seeds(400)])
    dt = 1.0 / A
    er2 = sig * sig * dt + (mu - 0.5 * sig * sig) ** 2 * dt * dt
    K = 100.0 * sig_i
    truth = nv / (2.0 * K) * (1e4 * A * er2 - K * K)
    assert_mc_within(vals.mean(), vals.std(ddof=1) / math.sqrt(vals.size), truth, label="E[V_T]")


@pytest.mark.parametrize("kw", [
    {"sigma_implied": 0.0}, {"S0": -1.0}, {"N_exp": 1}, {"N_exp": 10.5}, {"A": 0},
    {"notional_vega": float("nan")}, {"sigma_real": -0.1}, {"r": float("inf")}, {"mu": float("nan")},
    {"seed": "x"}, {"mu": "0.1"}, {"r": "0.02"}, {"r": True}, {"sigma_implied": "0.2"},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_vs_mtm_path_data(**kw)


def test_render_has_labelled_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_vs_mtm_path(gl_vs_mtm_path_data())
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 3
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
    finally:
        plt.close(fig)
