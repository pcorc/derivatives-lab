"""Tests for the M03 gallery chart gl_dollar_greeks (dollar Greeks by underlying, structure and fund).

Golden values: every position's Greeks are recomputed here from the Black-Scholes closed form (scipy.stats.norm),
scaled by the documented dlab.greeks.units conventions (delta S, 1/2 gamma (0.01 S)^2, vega * 0.01, theta / 365,
each times n*M) and summed per group with plain Python dictionaries. Nothing is taken from the code under test
except the book's inputs (spot, strike, expiry, vol, dividend yield, quantity, multiplier).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.dollar_greeks import GlDollarGreeksData, gl_dollar_greeks_data, plot_gl_dollar_greeks


def _bs_display(S, K, T, r, sigma, q, right, N):
    """(delta dollars, 1% gamma P&L, vega per vol point, theta per calendar day) of N units, closed form."""
    sq = sigma * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / sq
    d2 = d1 - sq
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    gamma = dq * norm.pdf(d1) / (S * sq)
    vega = S * dq * norm.pdf(d1) * math.sqrt(T)
    decay = -S * dq * norm.pdf(d1) * sigma / (2.0 * math.sqrt(T))
    if right == "call":
        delta = dq * norm.cdf(d1)
        theta = decay - r * K * dr * norm.cdf(d2) + q * S * dq * norm.cdf(d1)
    else:
        delta = -dq * norm.cdf(-d1)
        theta = decay + r * K * dr * norm.cdf(-d2) - q * S * dq * norm.cdf(-d1)
    return np.array([N * delta * S, N * 0.5 * gamma * (0.01 * S) ** 2, N * vega * 0.01, N * theta / 365.0])


def _expected(d: GlDollarGreeksData):
    per = np.array([_bs_display(float(d.pos_spot[i]), float(d.pos_strike[i]), float(d.pos_expiry[i]), d.r,
                                float(d.pos_sigma[i]), float(d.pos_q[i]), d.pos_right[i],
                                float(d.pos_quantity[i] * d.pos_multiplier[i])) for i in range(len(d.pos_id))])
    groups = {}
    for lv, col in (("underlying", d.pos_underlying), ("structure", d.pos_structure), ("fund", d.pos_fund)):
        sums: dict[str, np.ndarray] = {}
        for i, g in enumerate(col):
            sums[g] = sums.get(g, np.zeros(4)) + per[i]
        groups[lv] = sums
    return per, groups


@pytest.mark.parametrize("kw", [{}, {"r": 0.05, "spot_shift": -0.1, "vol_shift": 0.05},
                                {"r": 0.0, "spot_shift": 0.15, "vol_shift": -0.05}])
def test_aggregates_match_closed_form_sums(kw):
    d = gl_dollar_greeks_data(**kw)
    per, groups = _expected(d)
    assert_close(d.position_values, per, rtol=1e-9, atol=1e-9, label="per-position dollar Greeks")
    for lv in ("underlying", "structure", "fund"):
        labels, vals = d.values(lv)
        assert set(labels) == set(groups[lv])
        for j, g in enumerate(labels):
            assert_close(vals[j], groups[lv][g], rtol=1e-9, atol=1e-8, label=f"{lv} {g}")
    assert_close(d.book_total, per.sum(axis=0), rtol=1e-9, atol=1e-8, label="book total")


def test_book_inputs_follow_the_documented_demo_book():
    d = gl_dollar_greeks_data()
    assert len(d.pos_id) == 13
    assert set(d.underlying_labels) == {"AAA", "BBB", "CCC"}
    assert set(d.fund_labels) == {"Growth", "Income", "Buffer"}
    assert "buffer package" in d.structure_labels and "call spread" in d.structure_labels
    i = d.pos_id.index("I1")                        # short 90% put on AAA: skew vol 0.20 - 0.10 ln 0.9
    assert_close(d.pos_strike[i], 90.0, rtol=1e-12)
    assert_close(d.pos_sigma[i], 0.20 - 0.10 * math.log(0.9), rtol=1e-12)
    assert_close(d.pos_quantity[i] * d.pos_multiplier[i], -2500.0, rtol=1e-12)
    # the buffer package's deep-ITM call carries close to e^{-qT} delta per unit
    b1 = d.pos_id.index("B1")
    assert_close(d.position_values[b1, 0] / (1000.0 * 100.0), math.exp(-0.01), rtol=1e-6)


def test_levels_partition_the_book():
    d = gl_dollar_greeks_data(spot_shift=0.05)
    for lv in ("underlying", "structure", "fund"):
        _, vals = d.values(lv)
        assert_close(vals.sum(axis=0), d.book_total, rtol=1e-10, atol=1e-8, label=lv)


def test_labels_units_and_determinism():
    a, b = gl_dollar_greeks_data(), gl_dollar_greeks_data()
    assert a.measure == "Q"
    assert a.greek_keys == ("delta_dollars", "gamma_pnl_1pct", "vega", "theta")
    assert "vol point" in a.greek_units["vega"] and "calendar day" in a.greek_units["theta"]
    assert "1%" in a.greek_units["gamma_pnl_1pct"]
    for name in ("underlying_values", "fund_values", "book_total", "pos_spot", "r"):
        assert name in a.units
    assert_close(a.position_values, b.position_values, rtol=1e-15, atol=1e-15)   # no randomness: reproducible
    assert not a.book_total.flags.writeable
    with pytest.raises(ValueError):
        a.values("desk")


@pytest.mark.parametrize("kw", [{"r": 0.5}, {"r": float("nan")}, {"spot_shift": -0.95}, {"spot_shift": 2.0},
                                {"vol_shift": -0.25}, {"r": True}, {"vol_shift": "0.1"}])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_dollar_greeks_data(**kw)


def test_render_has_labelled_axes():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_dollar_greeks(gl_dollar_greeks_data())
    try:
        axes = fig.get_axes()
        assert len(axes) == 12
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip()
            assert "(" in ax.get_ylabel() and "(" in ax.get_xlabel()
        assert fig._suptitle is not None and fig._suptitle.get_text().strip()
    finally:
        plt.close(fig)
