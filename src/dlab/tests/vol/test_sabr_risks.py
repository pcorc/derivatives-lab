"""SABR rho_risk / nu_risk and ``sabr_risks`` (contract SB8, §6.1, §6.2 SB-G10; gate G5).

∂V/∂ρ and ∂V/∂ν (never "vanna" / "volga", ERRATA MS-09) holding α fixed (the literal partials, the
``price(greeks=True)`` extras and ``sabr_risks(hold="alpha")``) or holding σ_ATM fixed with α re-solved
(``sabr_risks(hold="atm")``). References: the oracle's complex-step Greeks (implicit-function σ_ATM-held form)
and its real central differences with a brentq re-solve of α, both computed in the test.

Sources: Phase 7 contract §0.3 SB8, §0.5 (labels), §6.1, §6.2 SB-G10; ERRATA MS-09.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

SETS = {"S1": (O.S1, (80.0, 100.0, 120.0)), "S2": (O.S2, (0.04, 0.05, 0.06))}


def _risks(params, K, right="call", hold="alpha"):
    F, T, r, a, b, rho, nu = params
    return sabr.sabr_risks(F, np.asarray(K, float), T, r, a, b, rho, nu, right, hold=hold)


@pytest.mark.replication
@pytest.mark.parametrize("name", list(SETS))
@pytest.mark.parametrize("right", ["call", "put"])
def test_sb_g10_alpha_held_risks_match_the_oracle(name, right):
    params, Ks = SETS[name]
    F, T, r, a, b, rho, nu = params
    ref = [O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, right) for K in Ks]
    g = sabr.price(F, np.array(Ks), T, r, a, b, rho, nu, right, True).greeks
    rk = _risks(params, Ks, right)
    for key in ("rho_risk", "nu_risk"):
        want = np.array([d[key] for d in ref])
        assert_close(g.extras[key], want, rtol=1e-7, label=f"{name} {right} {key} extras")
        assert_close(getattr(rk, key), want, rtol=1e-7, label=f"{name} {right} {key} sabr_risks")


@pytest.mark.replication
@pytest.mark.parametrize("name", list(SETS))
@pytest.mark.parametrize("right", ["call", "put"])
def test_sb_g10_atm_held_risks_match_the_oracle(name, right):
    params, Ks = SETS[name]
    F, T, r, a, b, rho, nu = params
    rk = _risks(params, Ks, right, hold="atm")
    for key in ("rho_risk", "nu_risk"):
        cs = np.array([O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, right)[key + "_atm"] for K in Ks])
        fd = np.array([O.sabr_greeks_fd(F, K, T, r, a, b, rho, nu, right)[key + "_atm"] for K in Ks])
        got = np.asarray(getattr(rk, key))
        atm = np.isclose(np.array(Ks), F, rtol=1e-14)
        assert_close(got[~atm], cs[~atm], rtol=1e-7, label=f"{name} {right} {key} held atm (complex step)")
        assert_close(got[~atm], fd[~atm], rtol=1e-6, label=f"{name} {right} {key} held atm (brentq re-solve)")
        assert np.all(np.abs(got[atm]) <= 1e-9), f"{key} at K = F holding sigma_ATM must vanish: {got[atm]}"


@pytest.mark.invariant
@pytest.mark.parametrize("hold", sabr.RISK_HOLDS)
def test_call_and_put_risks_agree(hold):
    params, _ = SETS["S1"]
    K = np.linspace(70.0, 140.0, 8)
    c = _risks(params, K, "call", hold)
    p = _risks(params, K, "put", hold)
    for key in ("rho_risk", "nu_risk", "vega_black", "vega_hagan", "vega_alpha", "vega_proportional"):
        assert_close(getattr(p, key), getattr(c, key), rtol=1e-8, atol=1e-10, label=f"{hold} {key}")


def test_vanna_and_volga_keep_their_black_scholes_meanings():
    F, T, r, a, b, rho, nu = O.S1
    g = sabr.price(F, np.array([90.0, 110.0]), T, r, a, b, rho, nu, greeks=True).greeks
    assert g.vanna is None and g.volga is None and g.epsilon is None


def test_wiring_sabr_risks_agrees_with_price_extras():
    """Wiring: ``sabr_risks(hold="alpha")`` and ``price(greeks=True)`` share one engine (oracle checks above)."""
    params, Ks = SETS["S2"]
    F, T, r, a, b, rho, nu = params
    K = np.array(Ks)
    g = sabr.price(F, K, T, r, a, b, rho, nu, "put", True).greeks
    rk = _risks(params, K, "put")
    for conv, key in (("alpha_fixed", "delta_alpha_fixed"), ("atm_fixed", "delta_atm_fixed"),
                      ("sticky_strike", "delta_sticky_strike"), ("bartlett", "delta_bartlett")):
        assert_close(rk.deltas[conv], g.extras[key], rtol=1e-15, label=conv)
    assert_close(rk.vega_black, g.vega, rtol=1e-15, label="vega")
    for key in ("vega_hagan", "vega_alpha", "vega_proportional", "rho_risk", "nu_risk"):
        assert_close(getattr(rk, key), g.extras[key], rtol=1e-15, label=key)


def test_atm_hold_changes_only_the_risks():
    params, Ks = SETS["S1"]
    a_ = _risks(params, Ks, hold="alpha")
    m_ = _risks(params, Ks, hold="atm")
    assert_close(m_.vega_black, a_.vega_black, rtol=1e-15, label="vega")
    assert_close(m_.deltas["atm_fixed"], a_.deltas["atm_fixed"], rtol=1e-15, label="delta")
    assert not np.allclose(m_.rho_risk, a_.rho_risk)


def test_result_type_labels_units_and_shapes():
    F, T, r, a, b, rho, nu = O.S1
    rk = sabr.sabr_risks(F, 90.0, T, r, a, b, rho, nu)
    assert isinstance(rk, sabr.SABRRisks)
    assert rk.hold == "alpha" and rk.measure == "Q-model:sabr"
    assert type(rk.rho_risk) is float and type(rk.deltas["alpha_fixed"]) is float
    assert set(rk.deltas) == set(sabr.DELTA_CONVENTIONS)
    assert rk.units["rho_risk"] == "price per 1.00 of rho"
    assert rk.units["nu_risk"] == "price per 1.00 of nu (annualized vol-of-vol, decimal)"
    with pytest.raises(TypeError):
        rk.deltas["alpha_fixed"] = 0.0
    with pytest.raises((AttributeError, TypeError)):
        rk.hold = "atm"
    arr = sabr.sabr_risks(F, np.array([90.0]), T, r, a, b, rho, nu, hold="atm")
    assert arr.rho_risk.shape == (1,) and arr.deltas["bartlett"].shape == (1,)
    assert not arr.rho_risk.flags.writeable
    assert arr.diagnostics["codes"].tolist() == ["ok"]


@pytest.mark.parametrize("hold", ["sigma_atm", "ATM", None, 1])
def test_unknown_hold_raises_naming_hold(hold):
    F, T, r, a, b, rho, nu = O.S1
    with pytest.raises(ValueError, match="hold"):
        sabr.sabr_risks(F, 90.0, T, r, a, b, rho, nu, hold=hold)


def test_atm_hold_on_an_unreachable_branch_gives_nan_with_a_code():
    """σ_ATM-held risks need dα/dρ = −(∂σ_ATM/∂ρ)/(∂σ_ATM/∂α); at the SB-G4 breakdown cell the vol is NaN and the
    risks are NaN with the code, never a raise."""
    rk = sabr.sabr_risks(100.0, np.array([100.0, 90.0]), np.array([10.0, 1.0]), 0.03, 0.2, 1.0, -0.9, 1.5,
                         hold="atm")
    assert np.isnan(rk.rho_risk[0]) and np.isfinite(rk.rho_risk[1])
    assert rk.diagnostics["codes"].tolist() == ["hagan_expansion_breakdown", "ok"]
