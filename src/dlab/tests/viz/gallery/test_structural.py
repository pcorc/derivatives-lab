"""Tests of the M03 gallery chart ``structural`` (dlab.viz._gallery.structural).

Goldens are independent closed forms written here with scipy.stats.norm: the Black-Scholes call
V N(d1) - F e^{-rT} N(d2) for equity (paper formula (13)), the risky debt V - E, the spread
-ln(D / (F e^{-rT})) / T, and the undiluted call BS(S, K). The warrant is checked against an independent
Brent solve of W = lam BS(S + (m/n) W, K) (ERRATA BS-02, BS-13) on [0, S].
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.structural import GlStructuralData, gl_structural_data, plot_gl_structural


def _bs_call(S, K, T, r, s):
    S = np.asarray(S, dtype=float)
    d1 = (np.log(S / K) + (r + 0.5 * s * s) * T) / (s * np.sqrt(T))
    d2 = d1 - s * np.sqrt(T)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def test_equity_plus_debt_equals_firm_value():
    d = gl_structural_data()
    assert isinstance(d, GlStructuralData)
    assert_close(d.equity + d.debt, d.firm_value, rtol=1e-12, atol=1e-12, label="E + D = V")
    assert_close(d.riskless_debt, d.face * math.exp(-d.r * d.T), rtol=1e-14)


def test_equity_is_independent_bs_call_on_firm_value():
    d = gl_structural_data()
    golden = _bs_call(d.firm_value, d.face, d.T, d.r, d.sigma_V)
    assert_close(d.equity, golden, rtol=1e-10, atol=1e-12, label="E = BS_call(V, F)")
    assert_close(d.debt, d.firm_value - golden, rtol=1e-9, atol=1e-10, label="D = V - E")


def test_spread_matches_independent_closed_form():
    d = gl_structural_data(n_maturities=8, n_levels=3)
    for i, lv in enumerate(d.leverage):
        F = lv * d.V
        E = _bs_call(d.V, F, d.maturities, d.r, d.sigma_V)
        D = d.V - E
        golden = -np.log(D / (F * np.exp(-d.r * d.maturities))) / d.maturities * 1e4
        # the subtraction route loses relative accuracy for tiny spreads (ERRATA BS-25): absolute band too
        assert_close(d.spread_bp[i], golden, rtol=1e-7, atol=1e-8, label=f"spread at F/V {lv}")
    assert np.all(d.spread_bp >= 0.0)


def test_spread_vanishes_as_asset_vol_vanishes_for_safe_debt():
    # F/V <= 0.5 with r >= 0: debt is safe in the limit sigma_V -> 0
    spreads = [float(np.max(gl_structural_data(sigma_V=s, lev_low=0.3, lev_high=0.5).spread_bp))
               for s in (0.2, 0.1, 0.05, 0.02)]
    assert all(b < a for a, b in zip(spreads, spreads[1:]))
    assert spreads[-1] < 1e-6
    # spread rises with leverage at every maturity
    d = gl_structural_data()
    assert np.all(np.diff(d.spread_bp, axis=0) > 0.0)


def test_warrant_below_undiluted_call_and_matches_independent_fixed_point():
    d = gl_structural_data(n_points=9)
    assert np.all(d.warrant < d.plain_call)
    assert_close(d.dilution_gap, d.plain_call - d.warrant, rtol=1e-14, atol=1e-14)
    golden_call = _bs_call(d.share_price, d.warrant_strike, d.warrant_T, d.r, d.sigma_E)
    assert_close(d.plain_call, golden_call, rtol=1e-10, atol=1e-12, label="plain call")
    a = d.dilution
    lam = 1.0 / (1.0 + a)
    golden_w = []
    for S in d.share_price:
        g = lambda W: W - lam * float(_bs_call(S + a * W, d.warrant_strike, d.warrant_T, d.r, d.sigma_E))  # noqa: E731
        golden_w.append(brentq(g, 0.0, S, xtol=1e-14, rtol=1e-14))
    assert_close(d.warrant, golden_w, rtol=1e-9, atol=1e-11, label="warrant fixed point")


def test_no_dilution_gives_plain_call():
    d = gl_structural_data(dilution=0.0, n_points=7)
    assert_close(d.warrant, d.plain_call, rtol=1e-12, atol=1e-12)


def test_labels_units_and_determinism():
    d1, d2 = gl_structural_data(), gl_structural_data()
    assert_close(d1.spread_bp, d2.spread_bp, rtol=1e-15, atol=1e-300)
    assert d1.measures["equity"][0].startswith("Q-model:")
    assert d1.measures["plain_call"] == ("Q-model:bs",)
    for name in ("spread_bp", "equity", "debt", "warrant", "plain_call", "maturities", "share_price"):
        assert d1.units[name]
    assert d1.diagnostics["warrant_n_not_ok"] == 0
    assert d1.diagnostics["spread_n_nonfinite"] == 0
    assert not d1.equity.flags.writeable


@pytest.mark.parametrize("kw", [{"V": 0.0}, {"face": -1.0}, {"sigma_V": 0.0}, {"T": float("nan")},
                                {"lev_low": 0.9, "lev_high": 0.3}, {"n_levels": 0}, {"dilution": -0.1},
                                {"sigma_E": True}, {"n_points": 2.5}])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_structural_data(**kw)


def test_render():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plot_gl_structural(gl_structural_data())
    try:
        axes = fig.get_axes()
        assert len(axes) == 3
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)
