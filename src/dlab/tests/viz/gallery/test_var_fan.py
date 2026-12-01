"""Tests of the M03 gallery chart ``var_fan`` (dlab.viz._gallery.var_fan).

Goldens are independent: VaR / ES from numpy's inverted-CDF quantile and a hand-written Acerbi-Tasche tail mean
of the same sample, and the scenario P&L itself from a Black-Scholes closed form written here on the GARCH
returns of ``volforecast.garch.simulate`` (the generator, not the code under test).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.stats import norm

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.var_fan import GlVarFanData, gl_var_fan_data, plot_gl_var_fan

SMALL = dict(horizon_max=5, n_paths=1000)


@pytest.fixture(scope="module")
def data() -> GlVarFanData:
    return gl_var_fan_data(**SMALL, seed=7)


def _bs(S, K, T, r, q, sigma, call):
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma * sigma) * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    if call:
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def _acerbi_tasche(x, a):
    xs = np.sort(x)
    m = xs.size * a
    fl = math.floor(m)
    acc = xs[:fl].sum() + (m - fl) * (xs[fl] if m > fl else 0.0)
    return -acc / m


def test_var_es_match_independent_quantile_and_tail_mean(data):
    for j in range(data.horizons.size):
        x = data.pnl[j]
        x = x[np.isfinite(x)]
        q = np.quantile(x, data.alpha, method="inverted_cdf")
        assert_close(data.var[j], -q, rtol=1e-12, atol=1e-9, label=f"VaR h={data.horizons[j]}")
        assert_close(data.es[j], _acerbi_tasche(x, data.alpha), rtol=1e-12, atol=1e-9, label="ES")
        assert data.es[j] >= data.var[j] - 1e-9
        for i, p in enumerate(data.band_probs):
            assert_close(data.q_lower[i, j], np.quantile(x, p, method="inverted_cdf"), rtol=1e-12, atol=1e-9)
            k = math.ceil(x.size * p)
            assert_close(data.q_upper[i, j], np.sort(x)[-k], rtol=1e-12, atol=1e-9)
        assert_close(data.median[j], np.median(x), rtol=1e-12, atol=1e-9)
        assert data.var_ci[j, 0] <= data.var[j] <= data.var_ci[j, 1]


def test_bands_nested(data):
    lo, hi = data.q_lower, data.q_upper
    assert np.all(np.diff(lo, axis=0) >= -1e-9) and np.all(np.diff(hi, axis=0) <= 1e-9)
    assert np.all(lo[-1] <= data.median + 1e-9) and np.all(data.median <= hi[-1] + 1e-9)


def test_pnl_matches_closed_form_revaluation(data):
    from dlab.volforecast import garch
    s2 = 0.2 ** 2 / 252.0
    sim = garch.simulate(garch.GarchSpec(p=1, o=0, q=1, dist="normal", mean="constant"),
                         {"mu": 3e-4, "omega": s2 * 0.02, "alpha[1]": 0.08, "beta[1]": 0.90}, 5, n_paths=1000,
                         burn=0, sigma2_0=s2, seed=7)
    S0, r, q = 100.0, 0.03, 0.01
    base = 100 * S0 + 20 * _bs(S0, 105, 0.25, r, q, 0.18, True) - 20 * _bs(S0, 95, 0.25, r, q, 0.24, False)
    assert_close(data.base_value, base, rtol=1e-10, label="base value")
    rows = [0, 1, 999]
    for j in (0, 4):
        h = j + 1
        tau = 0.25 - h * 1.4 / 365.0
        for i in rows:
            S = S0 * math.exp(sim.returns[i, :h].sum())
            v = 100 * S + 20 * _bs(S, 105, tau, r, q, 0.18, True) - 20 * _bs(S, 95, tau, r, q, 0.24, False)
            assert_close(data.pnl[j, i], v - base, rtol=1e-8, atol=1e-8, label=f"P&L h={h} path {i}")


def test_labels_units_and_detail(data):
    assert data.measures["var"][0] == "P"
    assert "Q" in data.measures["pnl"]
    assert data.horizons.tolist() == [1, 2, 3, 4, 5]
    assert_close(data.horizon_years, data.horizons * 1.4 / 365.0, rtol=1e-14)
    assert_close(data.detail.var[0], data.var[-1], rtol=1e-12)
    assert data.point_in_time is False and data.reason == "origin_state_unverified"
    for k in ("var", "es", "pnl", "q_lower", "alpha", "horizon_years"):
        assert data.units[k]
    with pytest.raises(ValueError):
        data.pnl[0, 0] = 1.0


def test_seed_reproducible(data):
    again = gl_var_fan_data(**SMALL, seed=7)
    assert_close(again.pnl, data.pnl, rtol=1e-15, atol=1e-12)
    other = gl_var_fan_data(**SMALL, seed=8)
    assert np.max(np.abs(other.pnl - data.pnl)) > 1.0


@pytest.mark.parametrize("kw", [
    {"horizon_max": 0}, {"horizon_max": 2.0}, {"horizon_max": True}, {"n_paths": 10}, {"alpha": 0.5},
    {"alpha": -0.01}, {"vol0": 0.0}, {"vol0": float("nan")}, {"garch_alpha": 0.3, "garch_beta": 0.75},
    {"garch_beta": -0.1}, {"mu": "x"},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_var_fan_data(**{**SMALL, **kw})


def test_render_has_labels(data):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_var_fan(gl_var_fan_data())
    try:
        axes = [a for a in fig.axes if a.get_visible()]
        assert len(axes) == 2
        for a in axes:
            assert a.get_xlabel() and a.get_ylabel() and a.get_title()
            assert "(" in a.get_xlabel() and "(" in a.get_ylabel()
    finally:
        plt.close(fig)


def test_plot_rejects_wrong_input():
    with pytest.raises(ValueError):
        plot_gl_var_fan({"var": [1.0]})
