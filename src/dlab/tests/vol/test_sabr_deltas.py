"""SABR deltas under the four conventions (contract SB6, §6.2 SB-G7; gate G5).

References: the oracle's complex-step Greeks (``_p7_oracle.sabr.sabr_greeks_cs``, through the z-series branch at
K = F, SB3) and, independently, its real central differences (``sabr_greeks_fd``), both computed in the test.
Identities: β = 1 → Δ_atm = Δ_α; ρ = 0 → Δ_bartlett = Δ_α; ν → 0 → Δ_α = Δ_black; Δ_call − Δ_put = e^{−rT} for
every convention (one σ_B per strike for both rights).

Sources: Phase 7 contract §0.3 SB2, SB3, SB6, §6.1, §6.2 SB-G7; Hagan et al. (2002) §3 (α-fixed delta);
IMPLEMENTATION_PLAN §4 Phase 7 ("α-fixed delta default"); ERRATA MS-09.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

SETS = {"S1": (O.S1, (80.0, 100.0, 120.0)), "S2": (O.S2, (0.04, 0.05, 0.06))}
KEYS = {"alpha_fixed": "delta_alpha_fixed", "atm_fixed": "delta_atm_fixed", "sticky_strike": "delta_sticky_strike",
        "bartlett": "delta_bartlett"}


def _greeks(params, K, right="call", conv="alpha_fixed"):
    F, T, r, a, b, rho, nu = params
    return sabr.price(F, np.asarray(K, float), T, r, a, b, rho, nu, right, True, delta_convention=conv).greeks


@pytest.mark.replication
@pytest.mark.parametrize("name", list(SETS))
@pytest.mark.parametrize("right", ["call", "put"])
def test_sb_g7_deltas_match_the_complex_step_oracle(name, right):
    """Exact replication (to the SB3 finite-difference accuracy): all four deltas at three strikes."""
    params, Ks = SETS[name]
    F, T, r, a, b, rho, nu = params
    g = _greeks(params, Ks, right)
    for conv, key in KEYS.items():
        ref = np.array([O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, right)[key] for K in Ks])
        assert_close(g.extras[key], ref, rtol=1e-7, label=f"{name} {right} {conv}")


@pytest.mark.crossval
@pytest.mark.parametrize("name", list(SETS))
def test_deltas_match_the_real_central_difference_oracle(name):
    params, Ks = SETS[name]
    F, T, r, a, b, rho, nu = params
    g = _greeks(params, Ks)
    for key in KEYS.values():
        ref = np.array([O.sabr_greeks_fd(F, K, T, r, a, b, rho, nu)[key] for K in Ks])
        assert_close(g.extras[key], ref, rtol=1e-7, label=f"{name} {key} vs FD oracle")


@pytest.mark.parametrize("conv", sabr.DELTA_CONVENTIONS)
def test_greekvector_delta_is_the_selected_convention(conv):
    params, Ks = SETS["S2"]
    g = _greeks(params, Ks, "call", conv)
    assert_close(g.delta, g.extras[KEYS[conv]], rtol=1e-15, label=conv)


def test_default_convention_is_alpha_fixed():
    F, T, r, a, b, rho, nu = O.S1
    res = sabr.price(F, 90.0, T, r, a, b, rho, nu, greeks=True)
    assert res.diagnostics["delta_convention"] == "alpha_fixed"
    assert_close(res.greeks.delta, O.sabr_greeks_cs(F, 90.0, T, r, a, b, rho, nu)["delta_alpha_fixed"], rtol=1e-7,
                 label="default delta")


@pytest.mark.invariant
@pytest.mark.parametrize("name", list(SETS))
def test_call_minus_put_delta_is_the_discount_factor(name):
    params, _ = SETS[name]
    F, T, r = params[0], params[1], params[2]
    K = F * np.linspace(0.6, 1.6, 11)
    c = _greeks(params, K, "call")
    p = _greeks(params, K, "put")
    for key in KEYS.values():
        assert_close(c.extras[key] - p.extras[key], np.full(K.size, np.exp(-r * T)), atol=1e-12, label=key)


@pytest.mark.invariant
def test_identity_beta_one_atm_fixed_equals_alpha_fixed():
    """β = 1: σ_ATM does not depend on F, so holding σ_ATM is holding α."""
    K = np.linspace(70.0, 140.0, 8)
    g = sabr.price(100.0, K, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5, greeks=True).greeks
    assert_close(g.extras["delta_atm_fixed"], g.extras["delta_alpha_fixed"], atol=1e-12, label="beta 1")


@pytest.mark.invariant
def test_identity_rho_zero_bartlett_equals_alpha_fixed():
    K = np.linspace(0.03, 0.08, 8)
    g = sabr.price(0.05, K, 2.0, 0.0, 0.03, 0.5, 0.0, 0.4, greeks=True).greeks
    assert_close(g.extras["delta_bartlett"], g.extras["delta_alpha_fixed"], atol=1e-12, label="rho 0")


@pytest.mark.invariant
def test_identity_vanishing_nu_alpha_fixed_equals_black():
    """β = 1, ν = 1e-12: σ_B = α flat, so the α-fixed delta is the Black (sticky-strike) delta."""
    K = np.linspace(70.0, 140.0, 8)
    g = sabr.price(100.0, K, 1.0, 0.03, 0.2, 1.0, -0.5, 1e-12, greeks=True).greeks
    assert_close(g.extras["delta_alpha_fixed"], g.extras["delta_sticky_strike"], atol=1e-12, label="nu -> 0")


def test_identities_match_the_oracle_rows():
    """The oracle's SB-G7 identity rows (K 90) are reproduced by the library to atol 1e-12."""
    ident = O.recompute_golden("SB-G7")["identities"]
    g = sabr.price(100.0, 90.0, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5, greeks=True).greeks
    assert abs(ident["beta1_atm_minus_alpha"]) <= 1e-12
    assert abs(g.extras["delta_atm_fixed"] - g.extras["delta_alpha_fixed"]) <= 1e-12


def test_sticky_strike_delta_is_the_black_delta_at_sigma_b():
    params, Ks = SETS["S1"]
    F, T, r, a, b, rho, nu = params
    K = np.array(Ks)
    sig = O.hagan_vol(K, F, T, a, b, rho, nu)
    assert_close(_greeks(params, K).extras["delta_sticky_strike"], O.black76_delta(F, K, T, r, sig), rtol=1e-13,
                 label="Black delta")


def test_atm_cell_uses_the_series_branch_value():
    """SB3 warning case: at K = F the α-fixed delta is 0.5720710 (S1), not the 0.5817065 a complex step through
    the log form gives; the library's central differences never go through that form."""
    F, T, r, a, b, rho, nu = O.S1
    d = sabr.price(F, F, T, r, a, b, rho, nu, greeks=True).greeks.delta
    assert_close(d, O.sabr_greeks_cs(F, F, T, r, a, b, rho, nu)["delta_alpha_fixed"], rtol=1e-7, label="ATM")
    assert abs(d - 0.5817065) > 5e-3
