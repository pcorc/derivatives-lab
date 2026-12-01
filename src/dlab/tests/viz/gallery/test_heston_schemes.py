"""Tests for the M04 gallery chart ``heston_schemes`` (dlab.viz._gallery.heston_schemes).

Goldens, independent of the code under test: the Heston call by a Gil-Pelaez integral of the Albrecher et al.
("little trap") characteristic function written here with scipy.integrate.quad; the Bates call as that integral
times the Merton jump factor; implied vols by inverting a Black-Scholes formula written here (scipy brentq).
MC prices are checked against the CF price with Bonferroni bands (``assert_mc_within``).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.stats import norm

from dlab.core.result import validate_measure
from dlab.tests._helpers import assert_close, assert_mc_within
from dlab.viz._gallery.heston_schemes import GlHestonSchemesData, gl_heston_schemes_data, plot_gl_heston_schemes


def _cf(u, T, kappa, theta, xi, rho, v0, lam=0.0, mu_j=0.0, delta=0.0):
    """E[exp(i u ln(S_T / F))] under Heston (little trap) times the compensated Merton jump factor."""
    b = kappa - 1j * rho * xi * u
    dd = np.sqrt(b * b + xi * xi * (1j * u + u * u))
    g = (b - dd) / (b + dd)
    e = np.exp(-dd * T)
    C = kappa * theta / xi ** 2 * ((b - dd) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g)))
    D = (b - dd) / xi ** 2 * (1.0 - e) / (1.0 - g * e)
    m = math.exp(mu_j + 0.5 * delta * delta) - 1.0
    jump = lam * T * (np.exp(1j * u * mu_j - 0.5 * delta * delta * u * u) - 1.0) - 1j * u * lam * m * T
    return np.exp(C + D * v0 + jump)


def _call(S, K, T, r, q, *, jumps=(0.0, 0.0, 0.0), **p):
    F = S * math.exp((r - q) * T)
    k = math.log(F / K)
    lam, mu_j, delta = jumps

    def integrand(u, shift):
        z = u - 1j * shift
        return (np.exp(1j * u * k) * _cf(z, T, lam=lam, mu_j=mu_j, delta=delta, **p)).imag / u

    P1 = 0.5 + quad(integrand, 0.0, 200.0, args=(1.0,), limit=400, epsabs=1e-12)[0] / math.pi
    P2 = 0.5 + quad(integrand, 0.0, 200.0, args=(0.0,), limit=400, epsabs=1e-12)[0] / math.pi
    return math.exp(-r * T) * (F * P1 - K * P2)


def _bs(S, K, T, r, q, s, call):
    sd = s * math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / sd
    c = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d1 - sd)
    return c if call else c - S * math.exp(-q * T) + K * math.exp(-r * T)


def _iv(price, S, K, T, r, q, call):
    return brentq(lambda s: _bs(S, K, T, r, q, s, call) - price, 1e-4, 3.0, xtol=1e-14)


P = dict(kappa=1.5, theta=0.04, xi=0.8, rho=-0.7, v0=0.04)


@pytest.fixture(scope="module")
def d() -> GlHestonSchemesData:
    return gl_heston_schemes_data()


def test_measures_units_and_shapes(d):
    k = d.n_steps.size
    for name in ("dt", "euler_price", "euler_stderr", "euler_bias", "qe_price", "qe_stderr", "qe_bias"):
        assert getattr(d, name).shape == (k,)
        assert d.units[name]
    assert d.measures["qe_price"] == ("Q-model:heston",) and d.measures["bates_iv"] == ("Q-model:bates",)
    assert d.measures["cf_price"] == ("Q-model:heston",)
    for labels in d.measures.values():
        for lab in labels:
            validate_measure(lab)
    assert_close(d.dt, d.T / d.n_steps, rtol=1e-15)
    assert d.feller_margin < 0.0 and not d.diagnostics["feller_satisfied"]       # 2 kappa theta < xi^2
    assert not d.qe_bias.flags.writeable


def test_cf_price_matches_independent_integral(d):
    assert_close(d.cf_price, _call(100.0, 100.0, 1.0, 0.03, 0.0, **P), atol=1e-7, label="Heston CF call")


def test_qe_within_mc_band_of_cf_at_every_step(d):
    # QE is near-unbiased in the Feller-violating case (Andersen 2008): every step count within the band
    assert_mc_within(d.qe_price, d.qe_stderr, d.cf_price, n_tests=d.n_steps.size, abs_floor=0.02,
                     label="QE vs CF")
    assert_close(d.qe_bias, d.qe_price - d.cf_price, atol=1e-14)
    assert_close(d.euler_bias, d.euler_price - d.cf_price, atol=1e-14)


def test_euler_biased_at_coarse_steps_and_converges(d):
    z = np.abs(d.euler_bias) / d.euler_stderr
    assert np.all(z[:3] > 6.0)                               # dt >= 0.25 y: many SEs off
    assert np.all(np.abs(d.euler_bias[:4]) > np.abs(d.qe_bias[:4]) + 2.0 * d.qe_stderr[:4])
    assert abs(d.euler_bias[-1]) < 0.25 * abs(d.euler_bias[0])


def test_smiles_match_independent_cf_and_inversion(d):
    F = d.diagnostics["smile_forward"]
    idx = [0, 7, 14]
    for i in idx:
        K = float(d.smile_strikes[i])
        call = K >= F
        for jumps, got in (((0.0, 0.0, 0.0), d.heston_iv[i]), ((d.lam, d.mu_j, d.delta), d.bates_iv[i])):
            c = _call(100.0, K, d.T_smile, 0.03, 0.0, jumps=jumps, **P)
            px = c if call else c - 100.0 + K * math.exp(-0.03 * d.T_smile)
            assert_close(got, _iv(px, 100.0, K, d.T_smile, 0.03, 0.0, call), atol=2e-6, label=f"iv K {K:.2f}")
    # the jumps add variance (lam (mu_j^2 + delta^2) per year): the Bates smile lies above Heston's everywhere
    assert np.all(d.bates_iv > d.heston_iv)


def test_no_jumps_gives_heston_smile():
    z = gl_heston_schemes_data(lam=0.0, steps=(1, 2), n_paths=200)
    assert_close(z.bates_iv, z.heston_iv, atol=1e-8, label="Bates at lam = 0")


def test_seed_reproducible_and_independent():
    kw = dict(steps=(2, 4), n_paths=500)
    a, b = gl_heston_schemes_data(seed=5, **kw), gl_heston_schemes_data(seed=5, **kw)
    assert_close(a.euler_price, b.euler_price, atol=1e-15, rtol=1e-15)
    assert_close(a.qe_price, b.qe_price, atol=1e-15, rtol=1e-15)
    c = gl_heston_schemes_data(seed=6, **kw)
    assert np.all(np.abs(c.qe_price - a.qe_price) > 1e-12)
    g = gl_heston_schemes_data(seed=np.random.default_rng(5), **kw)
    assert g.diagnostics["seed"] == "generator"


@pytest.mark.parametrize("kw", [{"S": 0.0}, {"T": 0.0}, {"T_smile": -1.0}, {"lam": -0.1}, {"delta": -0.1},
                                {"xi": float("nan")}, {"steps": (4, 2)}, {"steps": (1,)}, {"steps": (0, 2)},
                                {"steps": (1.0, 2.0)}, {"n_paths": 10}, {"seed": -1}, {"rho": 1.0},
                                {"kappa": 0.0}])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_heston_schemes_data(**{**dict(steps=(1, 2), n_paths=200), **kw})


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_heston_schemes(d)
    try:
        axes = fig.get_axes()
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)
