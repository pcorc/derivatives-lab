"""Exact volatility-swap strike under the Heston variance law: ``vol_swap_strike`` (contract §10.1).

Checks VC-G1 (exact K_vol, base cell), VC-G4 (v0 != theta, T .25, kappa 1), VC-G5 (xi -> 0: gap / xi^2 ->
the closed-form limit, slope 2, xi = 0 exact), the Jensen / rho rows (VS-19, VC1), VC-G8 (Carr-Lee: rho = 0
ATM IV ~ K_vol, VS-10) and the result fields. Goldens are computed in the test by ``_p7_oracle.varswap``
(K_vol by its own u-form quadrature; ATM IV by its Lewis integral and brentq); the printed contract digits
are documentation only.

Sources: Phase 7 interface contract §0.3 VC1-VC5, VC7, §10.1, §10.2 VC-G1, VC-G4, VC-G5, VC-G8, Jensen row;
SPEC_variance_swaps §3.7, §6.6; catalog VS.C11; ERRATA VS-08, VS-10, VS-19, VS-24.
"""
from __future__ import annotations

import dataclasses
import math
import types
import warnings

import numpy as np
import pytest
from scipy.integrate import IntegrationWarning

from dlab.models import heston
from dlab.tests._helpers import assert_close, loglog_slope
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C

BASE = dict(kappa=2.0, theta=0.04, v0=0.04)


def _k(xi, T=1.0, **over):
    return C.vol_swap_strike(T, xi=xi, **{**BASE, **over})


@pytest.mark.replication
@pytest.mark.parametrize("xi", O.VC_G1_XI)
def test_vc_g1_exact_k_vol_base_cell(xi):
    """Exact (R-exact under the declared law): K_vol = 100 E sqrt(X), kappa 2, theta = v0 .04, T 1."""
    r = _k(xi)
    assert_close(r.k_vol, O.k_vol(xi=xi, T=1.0, **BASE), rtol=1e-9)
    assert_close(r.k_var, 20.0, rtol=1e-14)
    assert_close(r.e_sqrt_x * 100.0, r.k_vol, rtol=1e-14)
    assert_close(r.convexity, r.k_var - r.k_vol, rtol=1e-14)


@pytest.mark.parametrize("cell,xis", [
    (dict(v0=0.09, T=1.0), (0.1, 0.4, 0.8, 1.2)),
    (dict(T=0.25), (0.1, 0.4, 0.8, 1.2)),
    (dict(kappa=1.0, T=1.0), (0.4, 0.8)),
])
def test_vc_g4_other_cells(cell, xis):
    T = cell.pop("T")
    for xi in xis:
        r = _k(xi, T, **cell)
        ref = dict(BASE, **cell)
        assert_close(r.k_vol, O.k_vol(xi=xi, T=T, **ref), rtol=1e-9, label=f"xi={xi}")
        assert_close(r.k_var, O.k_var(T=T, **ref), rtol=1e-13)


def test_vc_g5_small_xi_limit_and_slope():
    limit = O.gap_over_xi2_limit(T=1.0, **BASE)
    xis = (0.025, 0.05, 0.1, 0.2)
    gaps = np.array([_k(x).convexity for x in xis])
    for x, g in zip(xis[:2], gaps[:2]):
        assert abs(g / x**2 - limit) <= 0.01 * limit, (x, g / x**2, limit)
    assert abs(loglog_slope(xis, gaps) - 2.0) <= 0.05


def test_xi_zero_returns_k_var_exactly_without_quadrature():
    r = _k(0.0, v0=0.09)
    assert_close(r.k_vol, r.k_var, rtol=1e-15)
    assert_close(r.k_var, O.k_var(T=1.0, **dict(BASE, v0=0.09)), rtol=1e-14)
    assert r.convexity == 0.0 and r.var_x == 0.0
    assert r.diagnostics["quadrature"] is False
    assert r.diagnostics["status"] == "ok"


def test_jensen_gap_on_the_sign_grid_and_small_xi_bounds():
    limit = O.gap_over_xi2_limit(T=1.0, **BASE)
    for xi in O.VC_G1_XI:
        r = _k(xi)
        assert r.k_vol <= r.k_var
        assert r.convexity >= 1.4e-2, (xi, r.convexity)
        if xi <= 0.2:
            assert r.convexity >= 0.95 * limit * xi**2, (xi, r.convexity)
    for (kappa, theta, v0, T) in O.VC_G2_SIGN_GRID:
        for xi in (0.05, 0.4, 1.2):
            r = C.vol_swap_strike(T, kappa=kappa, theta=theta, xi=xi, v0=v0)
            assert r.k_vol <= r.k_var
    for xi in (1e-3, 3e-3):
        assert _k(xi).convexity >= -1e-12


def test_rho_is_ignored():
    vals = [_k(0.8, rho=rho) for rho in (-0.9, 0.0, 0.9)]
    for r in vals[1:]:
        assert_close(r.k_vol, vals[0].k_vol, rtol=1e-15)
        assert_close(r.brockhaus_long, vals[0].brockhaus_long, rtol=1e-15)
    assert vals[0].diagnostics["rho_ignored"] == -0.9


def test_feller_violating_set_is_finite_with_a_feller_diagnostic():
    r = _k(1.2)                               # 2 kappa theta = 0.16 < xi^2 = 1.44
    assert math.isfinite(r.k_vol)
    d = r.diagnostics
    assert d["feller_satisfied"] is False
    assert_close(d["feller_margin"], 2 * 2.0 * 0.04 - 1.44, rtol=1e-14)
    assert _k(0.1).diagnostics["feller_satisfied"] is True


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
def test_vc_g8_carr_lee_rho_zero_atm_iv_is_close_to_k_vol(xi):
    """VS-10: with rho = 0, ATM IV ~ the vol-swap strike (oracle Lewis ATM IV and heston.price +
    implied_vol both checked); bounds 0.05 vol pts for xi <= .8, 0.06 at 1.2."""
    from dlab.vol import implied_vol
    r = _k(xi)
    bound = 0.05 if xi <= 0.8 else 0.06
    atm_oracle = 100.0 * O.atm_iv(xi=xi, T=1.0, **BASE)
    assert abs(atm_oracle - r.k_vol) <= bound
    p = heston.price(100.0, 100.0, 1.0, 0.0, 0.0, "call", kappa=2.0, theta=0.04, xi=xi, rho=0.0,
                     v0=0.04).price
    iv = float(np.asarray(implied_vol(p, 100.0, 100.0, 1.0, 0.0, 0.0, "call")).reshape(-1)[0])
    assert_close(100.0 * iv, atm_oracle, rtol=1e-6)
    assert abs(100.0 * iv - r.k_vol) <= bound


def test_brockhaus_long_comparison_field_and_flags():
    for xi, ref in zip((0.1, 0.4, 1.2), (O.brockhaus_long_heston(xi=x, T=1.0, **BASE) for x in (0.1, 0.4, 1.2))):
        r = _k(xi)
        assert_close(r.brockhaus_long, ref["k_vol_bl"], rtol=1e-9)
        assert_close(r.sd_over_mean, ref["sd_over_mean"], rtol=1e-12)
        assert r.taylor_unreliable is ref["taylor_unreliable"]


def test_result_fields_labels_units_and_params_route():
    r = _k(0.4)
    assert r.basis == "continuous_qv_act365f" == C.BASIS
    assert r.model_dependent is True
    assert r.measure == "Q-model:heston"
    for f in ("k_vol", "k_var", "convexity", "e_sqrt_x", "e_x", "var_x", "sd_over_mean", "brockhaus_long"):
        assert type(getattr(r, f)) is float, f
        assert f in r.units, f
    assert r.diagnostics["tag"] == "[M]"
    assert r.diagnostics["status"] == "ok"
    with pytest.raises(dataclasses.FrozenInstanceError):
        r.k_vol = 0.0                                    # type: ignore[misc]
    hp = heston.HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
    rp = C.vol_swap_strike(1.0, params=hp)
    assert_close(rp.k_vol, r.k_vol, rtol=1e-15)
    assert rp.diagnostics["params_source"] == "params"
    duck = types.SimpleNamespace(kappa=2.0, theta=0.04, xi=0.4, v0=0.04)     # no rho, no measure: Q
    assert_close(C.vol_swap_strike(1.0, params=duck).k_vol, r.k_vol, rtol=1e-15)


def test_integration_warning_turns_the_strike_into_nan_with_a_diagnostic(monkeypatch):
    """Contract §10.1: an IntegrationWarning from quad is caught and the result is NaN plus a reason."""
    from scipy import integrate as real

    def noisy_quad(*args, **kw):
        warnings.warn("The maximum number of subdivisions has been achieved.", IntegrationWarning)
        return real.quad(*args, **kw)

    monkeypatch.setattr(C, "integrate", types.SimpleNamespace(quad=noisy_quad))
    r = _k(0.4)
    assert math.isnan(r.k_vol) and math.isnan(r.convexity) and math.isnan(r.e_sqrt_x)
    assert_close(r.k_var, 20.0, rtol=1e-14)
    assert r.diagnostics["status"] == "integration_warning"
    assert any("subdivisions" in m for m in r.diagnostics["integration_warnings"])
