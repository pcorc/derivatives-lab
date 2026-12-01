"""Book builder (dlab.viz._gallery.book_builder, M03 chart 21).

Goldens come from the Black-Scholes closed form written out in this file (scipy normal CDF / PDF), not from
dlab.models.black_scholes: leg values, delta dollars, gamma P&L for a 1% move, vega per vol point and theta per
calendar day, summed over the book; the P&L grid at today's spot is zero; at expiry the book pays intrinsic value.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.book_builder import GL_DEFAULT_LEGS, gl_book_builder_data, plot_gl_book_builder

S, SIG, R, Q, M = 100.0, 0.2, 0.03, 0.01, 100.0


def _bs(right, K, T, S=S, sig=SIG, r=R, q=Q):
    """Closed-form price, delta, gamma, vega (per 1.00 sigma) and theta (per year, dV/dt) of one option."""
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    dfq, dfr = math.exp(-q * T), math.exp(-r * T)
    gamma = dfq * norm.pdf(d1) / (S * sig * math.sqrt(T))
    vega = S * dfq * norm.pdf(d1) * math.sqrt(T)
    common = -S * dfq * norm.pdf(d1) * sig / (2 * math.sqrt(T))
    if right == "call":
        price = S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
        delta = dfq * norm.cdf(d1)
        theta = common + q * S * dfq * norm.cdf(d1) - r * K * dfr * norm.cdf(d2)
    else:
        price = K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)
        delta = -dfq * norm.cdf(-d1)
        theta = common - q * S * dfq * norm.cdf(-d1) + r * K * dfr * norm.cdf(-d2)
    return price, delta, gamma, vega, theta


def test_totals_match_closed_form_display_greeks():
    d = gl_book_builder_data()
    want = {"delta_dollars": 0.0, "gamma_pnl_1pct": 0.0, "vega": 0.0, "theta": 0.0}
    value = 0.0
    for right, K, T, n in GL_DEFAULT_LEGS:
        p, de, ga, ve, th = _bs(right, K, T)
        value += n * M * p
        want["delta_dollars"] += n * M * de * S
        want["gamma_pnl_1pct"] += n * M * 0.5 * ga * (0.01 * S) ** 2
        want["vega"] += n * M * ve * 0.01
        want["theta"] += n * M * th / 365.0
    assert_close(d.book_value, value, rtol=1e-10, atol=1e-8)
    for k, v in want.items():
        assert_close(d.total_greeks[k], v, rtol=1e-9, atol=1e-8)
        assert_close(float(np.sum(d.leg_greeks[k])), d.total_greeks[k], rtol=1e-12, atol=1e-10)


def test_pnl_is_zero_at_todays_spot_and_intrinsic_at_expiry():
    legs = (("call", 95.0, 0.5, 2.0), ("put", 105.0, 0.5, -3.0))
    d = gl_book_builder_data(legs=legs, n_grid=61)  # odd grid: the middle node is today's spot
    mid = len(d.spot_grid) // 2
    assert_close(d.spot_grid[mid], S, rtol=0, atol=1e-12)
    assert_close(d.pnl_today[mid], 0.0, rtol=0, atol=1e-8)
    base = sum(n * M * _bs(r_, K, T)[0] for r_, K, T, n in legs)
    payoff = (2 * M * np.maximum(d.spot_grid - 95.0, 0.0) - 3 * M * np.maximum(105.0 - d.spot_grid, 0.0))
    assert_close(d.pnl_at_horizon, payoff - base, rtol=1e-10, atol=1e-6)
    assert d.horizon == pytest.approx(0.5, abs=1e-15)


def test_horizon_reprices_legs_still_alive():
    legs = (("call", 100.0, 0.25, 1.0), ("call", 100.0, 1.0, 1.0))
    d = gl_book_builder_data(legs=legs, n_grid=5, spot_range=0.1)
    base = M * (_bs("call", 100.0, 0.25)[0] + _bs("call", 100.0, 1.0)[0])
    want = [M * (max(s - 100.0, 0.0) + _bs("call", 100.0, 0.75, S=s)[0]) - base for s in d.spot_grid]
    assert_close(d.pnl_at_horizon, np.array(want), rtol=1e-10, atol=1e-6)


def test_labels_units_and_measure():
    d = gl_book_builder_data()
    assert d.measure == "Q-model:black_scholes"
    for name in ("leg_value", "book_value", "spot_grid", "pnl_today", "pnl_at_horizon", "S", "sigma"):
        assert d.units[name]
    assert set(d.greek_units) == {"delta_dollars", "gamma_pnl_1pct", "vega", "theta"}
    assert all("currency" in u for u in d.greek_units.values())


@pytest.mark.parametrize("legs", [(), "call", [("call", 100.0, 0.5)], [("straddle", 100.0, 0.5, 1.0)],
                                  [("call", -1.0, 0.5, 1.0)], [("call", 100.0, 0.0, 1.0)],
                                  [("put", 100.0, 0.5, float("nan"))]])
def test_invalid_legs_raise(legs):
    with pytest.raises(ValueError):
        gl_book_builder_data(legs=legs)


@pytest.mark.parametrize("kw", [{"S": 0.0}, {"sigma": -0.1}, {"r": float("inf")}, {"spot_range": 1.0},
                                {"n_grid": 2}, {"multiplier": 0}])
def test_invalid_scalars_raise(kw):
    with pytest.raises(ValueError):
        gl_book_builder_data(**kw)


def test_plot_labels_every_axis():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_book_builder(gl_book_builder_data())
    try:
        for ax in fig.axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)
