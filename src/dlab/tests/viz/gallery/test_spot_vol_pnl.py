"""Tests of the M03 gallery chart ``spot_vol_pnl`` (dlab.viz._gallery.spot_vol_pnl).

Goldens are an in-test generalized Black-Scholes-Merton closed form (math.erf, written independently of
dlab): the single-call grid equals BS(S(1+ds), sigma+dv) - BS(S, sigma); the demo book is the N-weighted sum
over its three legs; the zero-shock cell is exactly zero P&L.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.spot_vol_pnl import GlSpotVolPnlData, gl_spot_vol_pnl_data, plot_gl_spot_vol_pnl


def _ncdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _bs(S, K, T, r, sig, q, right):
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    call = S * math.exp(-q * T) * _ncdf(d1) - K * math.exp(-r * T) * _ncdf(d2)
    return call if right == "call" else call - S * math.exp(-q * T) + K * math.exp(-r * T)


def _oracle(S, T, r, sig, q, legs, ds, dv):
    out = np.zeros((ds.size, dv.size))
    for n, K, right in legs:
        v0 = _bs(S, K, T, r, sig, q, right)
        for i, a in enumerate(ds):
            for j, b in enumerate(dv):
                out[i, j] += n * (_bs(S * (1 + a), K, T, r, sig + b, q, right) - v0)
    return out


def test_single_call_grid_matches_closed_form():
    S, T, r, sig, q = 100.0, 0.5, 0.05, 0.2, 0.02
    d = gl_spot_vol_pnl_data(S=S, T=T, r=r, sigma=sig, q=q, spot_range=0.2, vol_range=0.1, n_spot=9, n_vol=5,
                             book="single_call")
    ds, dv = np.linspace(-0.2, 0.2, 9), np.linspace(-0.1, 0.1, 5)
    assert_close(d.spot_shocks, ds, rtol=1e-15, atol=1e-15)
    assert_close(d.vol_shocks, dv, rtol=1e-15, atol=1e-15)
    assert d.pnl.shape == (9, 5)
    assert_close(d.pnl, _oracle(S, T, r, sig, q, [(1.0, S, "call")], ds, dv), rtol=1e-10, atol=1e-10)
    assert_close(d.base_value, _bs(S, S, T, r, sig, q, "call"), rtol=1e-12)
    assert abs(d.pnl[4, 2]) < 1e-12                                  # zero shock -> zero P&L
    assert abs(d.error[4, 2]) < 1e-12
    assert_close(d.error, d.pnl - d.taylor, rtol=1e-14, atol=1e-12)


def test_demo_book_matches_closed_form_sum():
    S, T, r, sig, q = 100.0, 0.25, 0.04, 0.25, 0.01
    d = gl_spot_vol_pnl_data()
    ds, dv = np.linspace(-0.2, 0.2, 9), np.linspace(-0.1, 0.1, 9)
    legs = [(-1000.0, 90.0, "put"), (1000.0, 100.0, "call"), (-1000.0, 110.0, "call")]
    assert_close(d.pnl, _oracle(S, T, r, sig, q, legs, ds, dv), rtol=1e-10, atol=1e-8)
    base = sum(n * _bs(S, K, T, r, sig, q, rt) for n, K, rt in legs)
    assert_close(d.base_value, base, rtol=1e-12)
    assert abs(d.pnl[4, 4]) < 1e-9
    # Taylor is exact to third order: the error shrinks toward the centre of the grid
    assert abs(d.error[5, 5]) < abs(d.error[8, 8])
    assert int(np.sum(d.n_invalid)) == 0


def test_labels_units_and_immutability():
    d = gl_spot_vol_pnl_data(n_spot=5, n_vol=3)
    assert isinstance(d, GlSpotVolPnlData)
    assert d.measure.startswith("Q")
    for name in ("pnl", "taylor", "error", "spot_shocks", "vol_shocks", "base_value", "S", "sigma"):
        assert d.units[name]
    assert not d.pnl.flags.writeable
    with pytest.raises(Exception):
        d.S = 1.0                                                    # frozen dataclass


def test_reproducible():
    a, b = gl_spot_vol_pnl_data(sigma=0.3), gl_spot_vol_pnl_data(sigma=0.3)
    assert_close(a.pnl, b.pnl, rtol=1e-15, atol=1e-15)
    assert_close(a.error, b.error, rtol=1e-15, atol=1e-15)


def test_vol_shock_below_minus_sigma_gives_nan_column_not_value():
    d = gl_spot_vol_pnl_data(sigma=0.08, vol_range=0.10, n_vol=3, n_spot=3, book="single_call")
    assert np.all(np.isnan(d.pnl[:, 0]))
    assert np.all(np.isfinite(d.pnl[:, 1:]))
    assert int(np.sum(d.n_invalid[:, 0])) == 3


@pytest.mark.parametrize("kw", [
    {"S": -1.0}, {"S": float("nan")}, {"T": 0.0}, {"sigma": 0.0}, {"sigma": "0.2"}, {"spot_range": 1.0},
    {"spot_range": 0.0}, {"vol_range": -0.1}, {"n_spot": 1}, {"n_vol": 2.5}, {"n_vol": True}, {"book": "other"},
    {"r": float("inf")},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_spot_vol_pnl_data(**kw)


def test_render_default():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_spot_vol_pnl(gl_spot_vol_pnl_data())
    try:
        main = fig.axes[:2]
        assert len(main) == 2
        for ax in main:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title(loc="left").strip()
        assert "vol" in main[0].get_xlabel() and "spot" in main[0].get_ylabel()
    finally:
        plt.close(fig)


def test_render_with_nan_column():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = gl_spot_vol_pnl_data(sigma=0.08, vol_range=0.10, n_vol=5, n_spot=5)
    assert np.all(np.isnan(d.pnl[:, 0])) and "NaN cells 5" in d.caption
    fig = plot_gl_spot_vol_pnl(d)
    try:
        texts = [t.get_text() for t in fig.axes[0].texts]
        assert texts.count("n/a") == 5                                 # NaN shown as n/a, not a number
    finally:
        plt.close(fig)
