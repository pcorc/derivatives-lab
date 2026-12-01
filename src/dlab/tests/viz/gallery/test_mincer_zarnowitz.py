"""Gallery chart ``mincer_zarnowitz`` (M03): Mincer-Zarnowitz scatter of variance forecasts against eps².

Golden sources (independent of the code under test): the explicit normal equations (X'X) beta = X'y and
numpy.polyfit for a, b, R²; the GARCH(1,1) and EWMA recursions written out in the test for the forecasts; the
identity forecast = proxy for a = 0, b = 1.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.mincer_zarnowitz import (
    WARMUP, GlMincerZarnowitzData, gl_mincer_zarnowitz_data, plot_gl_mincer_zarnowitz,
)


@pytest.fixture(scope="module")
def d() -> GlMincerZarnowitzData:
    return gl_mincer_zarnowitz_data()


def _normal_equations(y, f):
    X = np.column_stack([np.ones_like(f), f])
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    r2 = 1.0 - resid @ resid / np.sum((y - y.mean()) ** 2)
    return beta[0], beta[1], r2


def test_shapes_labels_units(d):
    assert d.forecasters == ("garch11-normal", "ewma")
    assert d.forecasts.shape == (2, d.nobs) and d.proxy.shape == (d.nobs,)
    assert d.nobs == d.n - WARMUP
    assert d.measures["proxy"] == ("P",)
    assert d.measures["forecasts"] == ("P-forecast:garch11-normal", "P-forecast:ewma")
    for k in ("proxy", "forecasts", "a", "b", "r2", "wald", "pvalue", "pvalue_gls", "n", "nobs"):
        assert d.units[k]
    assert not d.forecasts.flags.writeable


@pytest.mark.parametrize("i", [0, 1])
def test_coefficients_match_normal_equations_and_polyfit(d, i):
    a, b, r2 = _normal_equations(d.proxy, d.forecasts[i])
    assert_close(d.a[i], a, rtol=1e-8, atol=1e-14, label="a vs normal equations")
    assert_close(d.b[i], b, rtol=1e-8, label="b vs normal equations")
    assert_close(d.r2[i], r2, rtol=1e-8, label="R² vs normal equations")
    bp, ap = np.polyfit(d.forecasts[i], d.proxy, 1)
    assert_close(d.a[i], ap, rtol=1e-6, atol=1e-13, label="a vs polyfit")
    assert_close(d.b[i], bp, rtol=1e-6, label="b vs polyfit")
    r = np.corrcoef(d.forecasts[i], d.proxy)[0, 1]
    assert_close(d.r2[i], r * r, rtol=1e-8, label="R² = corr² for simple OLS")
    assert 0.0 <= d.pvalue[i] <= 1.0 and 0.0 <= d.pvalue_gls[i] <= 1.0
    assert_close(d.pvalue[i], np.exp(-0.5 * d.wald[i]), rtol=1e-12, label="chi2(2) p = exp(-W/2)")


def test_forecasts_follow_their_recursions(d):
    """sigma²_{t+1} = omega + alpha eps²_t + beta sigma²_t (true GARCH) and lam f_t + (1 - lam) eps²_t (EWMA)."""
    g, e, y = d.forecasts[0], d.forecasts[1], d.proxy
    assert_close(g[1:], d.omega + d.alpha * y[:-1] + d.beta * g[:-1], rtol=1e-10, label="GARCH(1,1) recursion")
    assert_close(e[1:], d.lam * e[:-1] + (1.0 - d.lam) * y[:-1], rtol=1e-10, label="EWMA recursion")


def test_perfect_forecast_gives_a0_b1():
    from dlab.volforecast.evaluation import mincer_zarnowitz
    f = np.random.default_rng(3).uniform(1e-5, 4e-4, 400)
    mz = mincer_zarnowitz(f, f, form="ols")
    assert_close(mz.a, 0.0, atol=1e-15, label="a")
    assert_close(mz.b, 1.0, rtol=1e-10, label="b")
    assert_close(mz.diagnostics["r2"], 1.0, rtol=1e-10, label="R²")


def test_seed_reproducible_and_seed_sensitive(d):
    again = gl_mincer_zarnowitz_data()
    assert_close(again.proxy, d.proxy, rtol=1e-15, atol=1e-300, label="same seed")
    assert_close(again.b, d.b, rtol=1e-15, label="same seed b")
    other = gl_mincer_zarnowitz_data(seed=12)
    assert np.max(np.abs(other.proxy - d.proxy)) > 1e-8


@pytest.mark.parametrize("kw", [
    {"n": 50}, {"n": 1000.0}, {"n": True}, {"omega": 0.0}, {"omega": float("nan")}, {"alpha": -0.1},
    {"alpha": 0.2, "beta": 0.85}, {"lam": 1.0}, {"lam": 0.0}, {"beta": "0.9"},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_mincer_zarnowitz_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_mincer_zarnowitz(d)
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
            assert "decimal" in ax.get_xlabel() and "decimal" in ax.get_ylabel()
        n_clip = int(np.sum(d.proxy * 1e4 > axes[0].get_ylim()[1]))
        if n_clip:
            assert any("above the y-range" in tx.get_text() for tx in axes[0].texts)
    finally:
        plt.close(fig)
