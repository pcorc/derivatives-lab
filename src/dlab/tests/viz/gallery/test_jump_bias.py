"""Tests for the M03 gallery chart ``jump_bias`` (dlab.viz._gallery.jump_bias).

Goldens: the jump bias 2 lambda E[e^Y - 1 - Y - Y^2/2] by Gauss-Hermite quadrature over Y ~ N(mu_J, delta^2),
computed here independently of the library's closed form; ERRATA VS-09 numbers.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.jump_bias import GlJumpBiasData, gl_jump_bias_data, plot_gl_jump_bias


def _bias_quadrature(lam, mu, delta, n=80):
    """2 lambda E[e^Y - 1 - Y - Y^2/2], Y ~ N(mu, delta^2), by probabilists' Gauss-Hermite quadrature."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    y = mu + delta * x
    g = np.expm1(y) - y - 0.5 * y * y
    return 2.0 * lam * float(np.sum(w * g) / np.sqrt(2.0 * np.pi))


@pytest.fixture(scope="module")
def d() -> GlJumpBiasData:
    return gl_jump_bias_data()


def test_measure_units_and_shapes(d):
    assert d.measure == "Q-model:merton"
    assert d.bias_vs_lam.shape == (3, d.n_grid)
    assert d.bias_vs_mu.shape == (d.n_grid,)
    for name in ("bias_vs_lam", "bias_vs_mu", "strip_variance", "qv_variance", "numerical_strip", "lam"):
        assert d.units[name]
    assert not d.bias_vs_mu.flags.writeable


def test_zero_intensity_gives_zero_bias(d):
    assert_close(d.lam_grid[0], 0.0, atol=1e-15)
    assert_close(d.bias_vs_lam[:, 0], 0.0, atol=1e-15, label="bias at lambda = 0")
    z = gl_jump_bias_data(lam=0.0)
    assert_close(z.bias, 0.0, atol=1e-15)
    assert_close(z.bias_vs_mu, 0.0, atol=1e-15)
    assert_close(z.strip_variance, 0.2 ** 2, rtol=1e-14)


def test_bias_matches_independent_quadrature(d):
    want_lam = np.array([[_bias_quadrature(la, mu, d.delta) for la in d.lam_grid] for mu in d.mu_set])
    assert_close(d.bias_vs_lam, want_lam, atol=1e-13, rtol=1e-9, label="bias vs lambda")
    want_mu = np.array([_bias_quadrature(d.lam, mu, d.delta) for mu in d.mu_grid])
    assert_close(d.bias_vs_mu, want_mu, atol=1e-13, rtol=1e-9, label="bias vs mu_J")


def test_errata_vs09_numbers_and_sign_rule(d):
    # VS-09: lambda .5, mu_J -.05, delta .15 -> bias -0.000509, E[QV]/T 0.0525, strip 0.051991
    assert_close(d.bias, -0.000509, atol=1e-6)
    assert_close(d.qv_variance, 0.2 ** 2 + 0.5 * (0.05 ** 2 + 0.15 ** 2), rtol=1e-13)
    assert_close(d.numerical_strip, d.strip_variance, atol=2e-6, label="model-free strip vs analytic")
    neg, zero, pos = d.bias_vs_lam[:, -1]
    assert neg < 0.0 < zero < pos          # negative jumps LOW, symmetric HIGH (4th order), positive HIGH
    # linear in lambda: bias(lam_max) = lam_max * bias(lam) / lam
    assert_close(d.bias_vs_lam[0, -1], d.lam_max * d.bias / d.lam, rtol=1e-12)


def test_expansions_independent():
    d = gl_jump_bias_data(lam=1.0, delta=0.1, mu_j_max=0.2, n_grid=11)
    mu = d.mu_grid
    ey3 = mu ** 3 + 3 * mu * 0.1 ** 2
    ey4 = mu ** 4 + 6 * mu ** 2 * 0.1 ** 2 + 3 * 0.1 ** 4
    assert_close(d.order3_vs_mu, ey3 / 3.0, atol=1e-15, rtol=1e-12)
    assert_close(d.order34_vs_mu, ey3 / 3.0 + ey4 / 12.0, atol=1e-15, rtol=1e-12)


def test_reproducible():
    a, b = gl_jump_bias_data(n_grid=7), gl_jump_bias_data(n_grid=7)
    assert_close(a.bias_vs_lam, b.bias_vs_lam, atol=1e-18, rtol=1e-15)
    assert_close(a.numerical_strip, b.numerical_strip, atol=1e-18, rtol=1e-15)


@pytest.mark.parametrize("kw", [{"lam": -0.1}, {"delta": -0.1}, {"T": 0.0}, {"sigma": float("nan")},
                                {"lam_max": 0.0}, {"mu_j_max": -1.0}, {"n_grid": 2}, {"n_grid": 5.0},
                                {"S": 0.0}])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_jump_bias_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_jump_bias(d)
    try:
        axes = fig.get_axes()
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)


@pytest.mark.parametrize("kw", [dict(sigma=0.4, lam=2.0, mu_j=0.2, delta=0.3, T=2.0),
                                dict(sigma=0.1, lam=2.0, mu_j=-0.2, delta=0.3, T=0.1),
                                dict(sigma=0.2, lam=0.5, mu_j=-0.05, delta=0.15, T=0.5, r=0.05, q=0.02)])
def test_numerical_strip_at_slider_corners(kw):
    # Regression: the fixed S*[0.02, 6) strike grid truncated the right tail at the first corner and put the
    # model-free strip 3.4e-3 below the truth. Golden: quadrature bias, E[QV]/T in closed form.
    d = gl_jump_bias_data(**kw)
    qv = kw["sigma"] ** 2 + kw["lam"] * (kw["mu_j"] ** 2 + kw["delta"] ** 2)
    want = _bias_quadrature(kw["lam"], kw["mu_j"], kw["delta"])
    assert_close(d.qv_variance, qv, rtol=1e-13)
    assert_close(d.numerical_bias, want, atol=2e-5, label="model-free strip on Merton prices minus E[QV]/T")
