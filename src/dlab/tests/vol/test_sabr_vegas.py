"""SABR vegas: Black, Hagan, ∂V/∂α and the proportional approximation (contract SB7, §6.2 SB-G9; gate G5).

``GreekVector.vega`` is the Black vega ∂V/∂σ_B at fixed σ_B (``vega_kind="sigma"``, per 1.00 of σ_B); the extras
``vega_hagan`` = (∂V/∂α)/(∂σ_ATM/∂α) (per 1.00 of σ_ATM), ``vega_alpha`` = ∂V/∂α (per 1.00 of α) and
``vega_proportional`` = vega_B·σ_B/σ_ATM (the paper's approximation, ERRATA MS-36). References: the oracle's
complex-step and real central-difference Greeks, computed in the test.

Sources: Phase 7 contract §0.3 SB7, §6.1, §6.2 SB-G9; Hagan et al. (2002) §3; ERRATA MS-36.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import sabr as O
from dlab.vol import sabr

SETS = {"S1": (O.S1, (80.0, 100.0, 120.0)), "S2": (O.S2, (0.04, 0.05, 0.06))}
EXTRAS = ("vega_hagan", "vega_alpha", "vega_proportional")


def _res(params, K, right="call"):
    F, T, r, a, b, rho, nu = params
    return sabr.price(F, np.asarray(K, float), T, r, a, b, rho, nu, right, True)


@pytest.mark.replication
@pytest.mark.parametrize("name", list(SETS))
@pytest.mark.parametrize("right", ["call", "put"])
def test_sb_g9_vegas_match_the_complex_step_oracle(name, right):
    params, Ks = SETS[name]
    F, T, r, a, b, rho, nu = params
    g = _res(params, Ks, right).greeks
    ref = [O.sabr_greeks_cs(F, K, T, r, a, b, rho, nu, right) for K in Ks]
    assert_close(g.vega, np.array([d["vega_black"] for d in ref]), rtol=1e-7, label=f"{name} {right} Black")
    for key in EXTRAS:
        assert_close(g.extras[key], np.array([d[key] for d in ref]), rtol=1e-7, label=f"{name} {right} {key}")


@pytest.mark.crossval
@pytest.mark.parametrize("name", list(SETS))
def test_vegas_match_the_real_central_difference_oracle(name):
    params, Ks = SETS[name]
    F, T, r, a, b, rho, nu = params
    g = _res(params, Ks).greeks
    ref = [O.sabr_greeks_fd(F, K, T, r, a, b, rho, nu) for K in Ks]
    for key in EXTRAS:
        assert_close(g.extras[key], np.array([d[key] for d in ref]), rtol=1e-7, label=f"{name} {key} FD")


def test_black_vega_is_the_closed_form_at_sigma_b():
    params, Ks = SETS["S2"]
    F, T, r, a, b, rho, nu = params
    K = np.array(Ks)
    sig = O.hagan_vol(K, F, T, a, b, rho, nu)
    assert_close(_res(params, K).greeks.vega, O.black76_vega(F, K, T, r, sig), rtol=1e-13, label="Black vega")


@pytest.mark.invariant
@pytest.mark.parametrize("name", list(SETS))
def test_call_and_put_vegas_agree(name):
    params, _ = SETS[name]
    K = params[0] * np.linspace(0.6, 1.6, 9)
    c = _res(params, K, "call").greeks
    p = _res(params, K, "put").greeks
    assert_close(p.vega, c.vega, rtol=1e-12, atol=1e-14, label="Black")
    for key in EXTRAS:
        assert_close(p.extras[key], c.extras[key], rtol=1e-9, atol=1e-12 * params[0], label=key)


@pytest.mark.invariant
def test_at_the_money_hagan_and_proportional_vegas_equal_the_black_vega():
    """K = F: σ_B = σ_ATM, so vega_hagan = vega_proportional = vega_B (MS-09 set; SB-G9 'K .05' row)."""
    F, T, r, a, b, rho, nu = O.S2
    g = sabr.price(F, F, T, r, a, b, rho, nu, greeks=True).greeks
    assert_close(g.extras["vega_hagan"], g.vega, rtol=1e-8, label="Hagan = Black at the money")
    assert_close(g.extras["vega_proportional"], g.vega, rtol=1e-12, label="proportional = Black at the money")


def test_vega_kind_units_and_basis():
    params, Ks = SETS["S1"]
    res = _res(params, Ks)
    assert res.greeks.vega_kind == "sigma"
    assert res.diagnostics["vol_basis"] == "model:sabr:sigma_b"
    units = res.diagnostics["sensitivity_units"]
    for key in ("delta", "gamma", "vega", "theta", "rho", *EXTRAS, "rho_risk", "nu_risk", "delta_alpha_fixed",
                "delta_atm_fixed", "delta_sticky_strike", "delta_bartlett"):
        assert isinstance(units[key], str) and units[key]
    assert "sigma_B" in units["vega"] and "sigma_ATM" in units["vega_hagan"]
    assert "approximation" in units["vega_proportional"]
