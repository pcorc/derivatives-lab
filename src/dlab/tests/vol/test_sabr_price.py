"""``dlab.vol.sabr.price``: Black-76 at the Hagan vol (SB-G6, gate G5a) and its Greeks (SB-G8, gate G5).

References: the oracle's complex-step-friendly Black-76 at the oracle Hagan vol, the 60-digit ``Decimal``
SABR price and the S1 closed form σ_B = α{1 + [ρνα/4 + (2 − 3ρ²)ν²/24]T} (β = 1, K = F) computed in the test.

Greeks (gate G5): the oracle's complex-step Greeks (through the series branch at K = F) and the 60-digit
``Decimal`` second difference of the price for the α-fixed gamma (Appendix C F6).

Sources: Phase 7 contract §0.1 R2, §0.3 SB2–SB4, SB6–SB8, §0.5 (labels), §6.1, §6.2 SB-G6, SB-G8, Appendix C
F6; Hagan et al. (2002) eq. (2.17a).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr


@pytest.mark.replication
def test_sb_g6_s1_atm_vol_and_call():
    """Exact replication: S1 (β = 1, K = F) σ_B = α{1 + [ρνα/4 + (2 − 3ρ²)ν²/24]T} and its Black-76 call."""
    F, T, r, a, b, rho, nu = O.S1
    closed = a * (1.0 + (rho * nu * a / 4.0 + (2.0 - 3.0 * rho**2) * nu**2 / 24.0) * T)
    res = sabr.price(F, F, T, r, a, b, rho, nu)
    assert isinstance(res.price, float)
    assert_close(res.diagnostics["sigma_b"], closed, rtol=1e-12, label="sigma_B S1")
    assert_close(res.price, O.black76(F, F, T, r, closed, "call"), rtol=1e-12, label="call S1")
    assert_close(res.price, float(O.price_decimal(F, F, T, r, a, b, rho, nu)), rtol=1e-12, label="Decimal S1")


@pytest.mark.replication
def test_sb_g6_s2_call():
    F, T, r, a, b, rho, nu = O.S2
    res = sabr.price(F, F, T, r, a, b, rho, nu, "call")
    assert_close(res.price, float(O.price_decimal(F, F, T, r, a, b, rho, nu)), rtol=1e-12, label="call S2")


@pytest.mark.parametrize("name, params", [("S1", O.S1), ("S2", O.S2)])
@pytest.mark.parametrize("right", ["call", "put"])
def test_prices_on_a_strike_grid_match_decimal(name, params, right):
    F, T, r, a, b, rho, nu = params
    K = F * np.array([0.8, 0.9, 1.0, 1.1, 1.25])
    got = sabr.price(F, K, T, r, a, b, rho, nu, right).price
    ref = np.array([float(O.price_decimal(F, k, T, r, a, b, rho, nu, right)) for k in K])
    assert_close(got, ref, rtol=1e-12, label=f"{name} {right}")


@pytest.mark.invariant
@pytest.mark.parametrize("name, params", [("S1", O.S1), ("S2", O.S2)])
def test_put_call_parity(name, params):
    """C − P = e^{−rT}(F − K) (one σ_B per strike for both rights)."""
    F, T, r, a, b, rho, nu = params
    K = F * np.linspace(0.5, 2.0, 16)
    c = sabr.price(F, K, T, r, a, b, rho, nu, "call").price
    p = sabr.price(F, K, T, r, a, b, rho, nu, "put").price
    assert_close(c - p, np.exp(-r * T) * (F - K), atol=1e-13 * F, label=f"parity {name}")


def test_labels_and_diagnostics():
    F, T, r, a, b, rho, nu = O.S1
    K = np.array([80.0, 100.0, 120.0])
    res = sabr.price(F, K, T, r, a, b, rho, nu, "put", delta_convention="sticky_strike")
    assert res.measure == "Q-model:sabr" and res.model_id == "sabr"
    assert res.greeks is None and res.stderr is None
    d = res.diagnostics
    assert d["formula"] == "hagan2002_lognormal"
    assert d["vol_basis"] == "model:sabr:sigma_b"
    assert d["delta_convention"] == "sticky_strike"
    assert d["codes"].tolist() == ["ok"] * 3 and d["n_breakdown"] == 0 and d["n_nan_input"] == 0
    assert_close(d["sigma_b"], O.hagan_vol(K, F, T, a, b, rho, nu), rtol=1e-14, label="sigma_b")


def test_wiring_sabr_params_as_kwargs():
    """Wiring: ``SABRParams.as_kwargs()`` feeds ``price`` / ``hagan_vol`` (oracle check above)."""
    F, T, r, a, b, rho, nu = O.S2
    p = sabr.SABRParams(alpha=a, beta=b, rho=rho, nu=nu)
    K = np.array([0.04, 0.05, 0.06])
    assert_close(sabr.price(F, K, T, r, **p.as_kwargs()).price, sabr.price(F, K, T, r, a, b, rho, nu).price,
                 rtol=1e-15, label="price")
    assert_close(sabr.hagan_vol(K, F, T, **p.as_kwargs()), sabr.hagan_vol(K, F, T, a, b, rho, nu), rtol=1e-15,
                 label="vol")


def test_breakdown_cells_give_nan_prices_without_warning():
    """SB4: NaN price and code ``hagan_expansion_breakdown`` in the breakdown cells, the others priced."""
    T = np.array([10.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = sabr.price(100.0, 100.0, T, 0.03, 0.2, 1.0, -0.9, 1.5)
    assert np.isnan(res.price[0]) and np.isfinite(res.price[1])
    assert res.diagnostics["codes"].tolist() == ["hagan_expansion_breakdown", "ok"]
    assert res.diagnostics["n_breakdown"] == 1
    sig = O.hagan_vol(100.0, 100.0, 1.0, 0.2, 1.0, -0.9, 1.5)
    assert_close(res.price[1], O.black76(100.0, 100.0, 1.0, 0.03, sig), rtol=1e-13, label="healthy cell")


def test_expiry_gives_the_payoff():
    """T = 0: Black-76 payoff max(w(F − K), 0) (DF = 1)."""
    K = np.array([80.0, 120.0])
    c = sabr.price(100.0, K, 0.0, 0.03, 0.2, 1.0, -0.5, 0.5, "call").price
    p = sabr.price(100.0, K, 0.0, 0.03, 0.2, 1.0, -0.5, 0.5, "put").price
    assert_close(c, np.array([20.0, 0.0]), atol=1e-14, label="call payoff")
    assert_close(p, np.array([0.0, 20.0]), atol=1e-14, label="put payoff")


def test_array_right_broadcasts():
    F, T, r, a, b, rho, nu = O.S1
    K = np.array([80.0, 120.0])
    res = sabr.price(F, K, T, r, a, b, rho, nu, np.array([["call"], ["put"]]))
    assert res.price.shape == (2, 2) and res.diagnostics["codes"].shape == (2, 2)
    assert_close(res.price[0], sabr.price(F, K, T, r, a, b, rho, nu, "call").price, rtol=1e-15, label="calls")
    assert_close(res.price[1], sabr.price(F, K, T, r, a, b, rho, nu, "put").price, rtol=1e-15, label="puts")


@pytest.mark.replication
def test_sb_g8_alpha_fixed_gamma_matches_the_decimal_second_difference():
    """Exact replication: S1, K 100, α-fixed gamma = central difference (h_F 1e-4·F) of the α-fixed delta, against
    the 60-digit ``Decimal`` second difference of the price (h_F 1e-5·F and 1e-7·F agree to about 1e-10)."""
    F, T, r, a, b, rho, nu = O.S1
    g = sabr.price(F, 100.0, T, r, a, b, rho, nu, greeks=True).greeks
    ref = O.gamma_alpha_fixed_decimal(F, 100.0, T, r, a, b, rho, nu, h_rel=1e-5)
    assert_close(ref, O.gamma_alpha_fixed_decimal(F, 100.0, T, r, a, b, rho, nu, h_rel=1e-7), rtol=1e-9,
                 label="Decimal step independence")
    assert_close(g.gamma, ref, rtol=1e-6, label="gamma alpha-fixed")


@pytest.mark.replication
def test_sb_g8_theta_and_rho():
    """theta = dV/dt at fixed F and parameters (σ_B's T-dependence included), per calendar year; rho = −T·V."""
    F, T, r, a, b, rho, nu = O.S1
    res = sabr.price(F, 100.0, T, r, a, b, rho, nu, greeks=True)
    cs = O.sabr_greeks_cs(F, 100.0, T, r, a, b, rho, nu)
    assert_close(res.greeks.theta, cs["theta"], rtol=1e-6, label="theta")
    assert_close(res.greeks.rho, -T * res.price, rtol=1e-10, label="rho = -T V")
    assert_close(res.greeks.rho, cs["rho"], rtol=1e-10, label="rho complex step")


@pytest.mark.parametrize("name, params", [("S1", O.S1), ("S2", O.S2)])
@pytest.mark.parametrize("right", ["call", "put"])
def test_theta_on_a_strike_grid(name, params, right):
    F, T, r, a, b, rho, nu = params
    K = F * np.array([0.8, 0.9, 1.0, 1.1, 1.25])
    th = sabr.price(F, K, T, r, a, b, rho, nu, right, True).greeks.theta
    ref = np.array([O.sabr_greeks_cs(F, k, T, r, a, b, rho, nu, right)["theta"] for k in K])
    assert_close(th, ref, rtol=1e-8, label=f"{name} {right} theta")


@pytest.mark.parametrize("conv", ["alpha_fixed", "atm_fixed", "bartlett"])
def test_gamma_is_the_central_difference_of_the_selected_delta(conv):
    """Gamma along the convention: (Δ(F + h) − Δ(F − h))/(2h), h = 1e-4·F, Δ from the oracle complex step."""
    F, T, r, a, b, rho, nu = O.S2
    key = {"alpha_fixed": "delta_alpha_fixed", "atm_fixed": "delta_atm_fixed", "bartlett": "delta_bartlett"}[conv]
    K = np.array([0.04, 0.05, 0.06])
    g = sabr.price(F, K, T, r, a, b, rho, nu, greeks=True, delta_convention=conv).greeks
    h = 1e-4 * F
    ref = np.array([(O.sabr_greeks_cs(F + h, k, T, r, a, b, rho, nu)[key]
                     - O.sabr_greeks_cs(F - h, k, T, r, a, b, rho, nu)[key]) / (2.0 * h) for k in K])
    assert_close(g.gamma, ref, rtol=1e-5, label=conv)


def test_sticky_strike_gamma_is_the_black_gamma_at_sigma_b():
    F, T, r, a, b, rho, nu = O.S1
    K = np.array([80.0, 100.0, 120.0])
    sig = O.hagan_vol(K, F, T, a, b, rho, nu)
    g = sabr.price(F, K, T, r, a, b, rho, nu, greeks=True, delta_convention="sticky_strike").greeks
    s = sig * np.sqrt(T)
    d1 = np.log(F / K) / s + 0.5 * s
    black_gamma = np.exp(-r * T) * np.exp(-0.5 * d1 * d1) / np.sqrt(2.0 * np.pi) / (F * s)
    assert_close(g.gamma, black_gamma, rtol=1e-12, label="Black gamma")


def test_greeks_labels_and_units():
    F, T, r, a, b, rho, nu = O.S1
    res = sabr.price(F, np.array([90.0, 110.0]), T, r, a, b, rho, nu, "put", True)
    assert res.measure == "Q-model:sabr" and res.model_id == "sabr"
    g = res.greeks
    assert g.vega_kind == "sigma" and g.epsilon is None
    for key in ("delta_alpha_fixed", "delta_atm_fixed", "delta_sticky_strike", "delta_bartlett", "vega_hagan",
                "vega_alpha", "vega_proportional", "rho_risk", "nu_risk"):
        assert g.extras[key].shape == (2,)
    units = res.diagnostics["sensitivity_units"]
    assert "per calendar year" in units["theta"] and "forward" in units["delta"]
    scalar = sabr.price(F, 90.0, T, r, a, b, rho, nu, greeks=True).greeks
    assert type(scalar.delta) is float and type(scalar.extras["nu_risk"]) is float


def test_expiry_greeks_follow_black76_with_a_dirac_warning():
    """R2: T = 0, K = F: gamma and theta are NaN (Dirac) with a diagnostics warning; other cells Black limits."""
    K = np.array([100.0, 90.0])
    res = sabr.price(100.0, K, 0.0, 0.03, 0.2, 1.0, -0.5, 0.5, greeks=True)
    g = res.greeks
    assert np.isnan(g.gamma[0]) and g.gamma[1] == pytest.approx(0.0, abs=1e-15)
    assert_close(g.delta, np.array([0.5, 1.0]), atol=1e-15, label="expiry delta")
    assert_close(g.vega, np.zeros(2), atol=1e-15, label="expiry vega")
    assert any("Dirac" in w for w in res.diagnostics["warnings"])


def test_breakdown_cells_give_nan_greeks_and_healthy_cells_are_unaffected():
    T = np.array([10.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = sabr.price(100.0, 100.0, T, 0.03, 0.2, 1.0, -0.9, 1.5, greeks=True)
    g = res.greeks
    for v in (g.delta, g.gamma, g.vega, g.theta, g.extras["rho_risk"], g.extras["vega_hagan"]):
        assert np.isnan(v[0]) and np.isfinite(v[1])
    ref = O.sabr_greeks_cs(100.0, 100.0, 1.0, 0.03, 0.2, 1.0, -0.9, 1.5)
    assert_close(g.delta[1], ref["delta_alpha_fixed"], rtol=1e-7, label="healthy delta")
