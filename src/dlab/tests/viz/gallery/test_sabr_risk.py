"""Tests for the M03 gallery chart ``sabr_risk`` (dlab.viz._gallery.sabr_risk).

Goldens: central finite differences, written here, of the library SABR price ``dlab.vol.sabr.price`` (a separate
code path from the library's own differences of sigma_B), with steps different from the library's; the
sigma_ATM-held quantities re-solve alpha through ``vol.sabr.alpha_from_atm``. The sticky-strike delta and vega_B
are the Black-76 closed forms at sigma_B, written here with ``math.erf``. The Bartlett delta is its library
docstring formula Delta_alpha + (dV/d alpha) rho nu / F^beta with both pieces from the test's own differences.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.sabr_risk import GlSabrRiskData, gl_sabr_risk_data, plot_gl_sabr_risk
from dlab.vol import sabr

P = dict(F=100.0, T=1.0, r=0.02, alpha=2.0, beta=0.5, rho=-0.3, nu=0.5)
RTOL = 2e-5          # two independent central differences, each O(h^2) ~ 1e-7 relative, plus rounding


@pytest.fixture(scope="module")
def d() -> GlSabrRiskData:
    return gl_sabr_risk_data()


def _V(K, *, F=P["F"], alpha=P["alpha"], rho=P["rho"], nu=P["nu"], right="call"):
    return np.asarray(sabr.price(F, K, P["T"], P["r"], alpha, P["beta"], rho, nu, right).price, float)


def _cd(f, x, h):
    return (f(x + h) - f(x - h)) / (2.0 * h)


def _alpha_atm(s_atm, F, rho=P["rho"], nu=P["nu"]):
    return float(sabr.alpha_from_atm(s_atm, F, P["T"], P["beta"], rho, nu))


def _ncdf(x):
    return 0.5 * (1.0 + np.vectorize(math.erf)(np.asarray(x) / math.sqrt(2.0)))


def test_measure_units_shapes(d):
    assert d.measure == "Q-model:sabr"
    assert d.diagnostics["risk_measure"] == "Q-model:sabr"
    assert d.K.shape == (5,) and d.n_strikes == 5
    assert_close(d.K, [90.0, 95.0, 100.0, 105.0, 110.0], rtol=1e-14)
    for name in ("K", "price", "delta_alpha_fixed", "delta_bartlett", "vega_black", "vega_hagan", "vega_alpha",
                 "rho_risk", "nu_risk", "sigma_atm", "F"):
        assert d.units[name]
    assert not d.rho_risk.flags.writeable
    assert d.diagnostics["codes"] == ("ok",) * 5


def test_delta_alpha_fixed_vs_fd_of_price(d):
    h = 1e-2
    fd = _cd(lambda f: _V(d.K, F=f), d.F, h)
    assert_close(d.delta_alpha_fixed, fd, rtol=RTOL, atol=1e-7, label="alpha-fixed delta")


def test_param_risks_vs_fd_of_price(d):
    assert_close(d.vega_alpha, _cd(lambda a: _V(d.K, alpha=a), d.alpha, 1e-3), rtol=RTOL, atol=1e-7,
                 label="dV/dalpha")
    assert_close(d.rho_risk, _cd(lambda p: _V(d.K, rho=p), d.rho, 1e-3), rtol=RTOL, atol=1e-6, label="dV/drho")
    assert_close(d.nu_risk, _cd(lambda v: _V(d.K, nu=v), d.nu, 1e-3), rtol=RTOL, atol=1e-6, label="dV/dnu")


def test_atm_held_quantities_vs_fd_with_alpha_resolve(d):
    s0 = d.sigma_atm
    # Hagan vega: dV/d sigma_ATM, alpha re-solved from sigma_ATM
    fd_vh = _cd(lambda s: _V(d.K, alpha=_alpha_atm(s, d.F)), s0, 1e-4)
    assert_close(d.vega_hagan, fd_vh, rtol=1e-4, atol=1e-6, label="Hagan vega")
    # sigma_ATM-fixed delta: bump F, re-solve alpha so sigma_ATM(F) stays s0
    fd_da = _cd(lambda f: _V(d.K, F=f, alpha=_alpha_atm(s0, f)), d.F, 1e-2)
    assert_close(d.delta_atm_fixed, fd_da, rtol=1e-4, atol=1e-6, label="ATM-fixed delta")
    # sigma_ATM-held rho / nu risks: alpha re-solved; zero at K = F
    h = gl_sabr_risk_data(hold="atm")
    fd_r = _cd(lambda p: _V(d.K, rho=p, alpha=_alpha_atm(s0, d.F, rho=p)), d.rho, 1e-3)
    fd_n = _cd(lambda v: _V(d.K, nu=v, alpha=_alpha_atm(s0, d.F, nu=v)), d.nu, 1e-3)
    assert_close(h.rho_risk, fd_r, rtol=1e-4, atol=1e-5, label="rho risk, sigma_ATM held")
    assert_close(h.nu_risk, fd_n, rtol=1e-4, atol=1e-5, label="nu risk, sigma_ATM held")
    assert_close(h.rho_risk[2], 0.0, atol=1e-6)
    assert_close(h.nu_risk[2], 0.0, atol=1e-6)
    assert_close(h.delta_alpha_fixed, d.delta_alpha_fixed, rtol=1e-12, atol=1e-15)


def test_sticky_delta_and_black_vega_closed_form(d):
    sig, K, F, T, r = d.sigma_b, d.K, d.F, d.T, d.r
    d1 = (np.log(F / K) + 0.5 * sig ** 2 * T) / (sig * math.sqrt(T))
    disc = math.exp(-r * T)
    assert_close(d.delta_sticky_strike, disc * _ncdf(d1), rtol=1e-10, atol=1e-12, label="Black-76 delta")
    phi = np.exp(-0.5 * d1 ** 2) / math.sqrt(2.0 * math.pi)
    assert_close(d.vega_black, disc * F * phi * math.sqrt(T), rtol=1e-10, label="Black-76 vega")
    # Black-76 price at sigma_B
    d2 = d1 - sig * math.sqrt(T)
    assert_close(d.price, disc * (F * _ncdf(d1) - K * _ncdf(d2)), rtol=1e-10, label="Black-76 price")


def test_bartlett_delta_formula(d):
    da = _cd(lambda f: _V(d.K, F=f), d.F, 1e-2)
    va = _cd(lambda a: _V(d.K, alpha=a), d.alpha, 1e-3)
    expected = da + va * d.rho * d.nu / d.F ** d.beta
    assert_close(d.delta_bartlett, expected, rtol=RTOL, atol=1e-7, label="Bartlett delta")


def test_put_call_parity_of_deltas():
    c = gl_sabr_risk_data(right="call")
    p = gl_sabr_risk_data(right="put")
    disc = math.exp(-c.r * c.T)
    for name in ("delta_alpha_fixed", "delta_atm_fixed", "delta_sticky_strike", "delta_bartlett"):
        assert_close(getattr(c, name) - getattr(p, name), disc, rtol=1e-6, label=name)
    for name in ("vega_black", "vega_alpha", "rho_risk", "nu_risk"):
        assert_close(getattr(p, name), getattr(c, name), rtol=1e-6, atol=1e-9, label=name)


def test_single_strike_is_forward_and_deterministic():
    a = gl_sabr_risk_data(n_strikes=1)
    assert_close(a.K, [100.0], rtol=1e-15)
    b = gl_sabr_risk_data(n_strikes=1)
    assert_close(a.nu_risk, b.nu_risk, rtol=1e-15, atol=1e-300)


@pytest.mark.parametrize("kw", [dict(n_strikes=0), dict(n_strikes=16), dict(n_strikes=2.0), dict(n_strikes=True),
                                dict(width=0.0), dict(width=1.0), dict(width=float("nan")), dict(F=-1.0),
                                dict(alpha=0.0), dict(rho=1.0), dict(nu=-0.1), dict(beta=1.5),
                                dict(right="straddle"), dict(hold="nope")])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_sabr_risk_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_sabr_risk(d)
    try:
        axes = fig.get_axes()
        assert len(axes) == 4
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)


def test_render_nan_cell_is_gap_not_zero(d):
    """A non-computable cell must not be drawn as a plausible zero-height bar."""
    import dataclasses
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bad = np.array(d.vega_alpha, float)
    bad[0] = np.nan
    e = dataclasses.replace(d, vega_alpha=bad)
    fig = plot_gl_sabr_risk(e)
    try:
        heights = [p.get_height() for p in fig.get_axes()[2].patches]
        assert math.isnan(heights[0])
        assert all(math.isfinite(h) for h in heights[1:])
    finally:
        plt.close(fig)
