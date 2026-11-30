"""Degenerate branch sigma_T = 0 (Phase 8 contract §2.2 BA-G11, §0.3 BA5, owner decision R2; B1, gate G1a).

Expected values are exact limits (intrinsic value, indicator deltas, sqrt(T) phi(0) vega) and the BA-28
evidence from ``_p8_oracle.bachelier`` (the ATM gamma grows like phi(0)/sigma_T; vega -> sqrt(T) phi(0)).

Sources: catalog BA.C02 (corrected by ERRATA BA-28); contract §0.1 R2, §0.3 BA5.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

_PHI0 = 1.0 / math.sqrt(2.0 * math.pi)


@pytest.mark.parametrize("sig,T", [(0.0, 1.5), (0.7, 0.0), (0.0, 0.0)])
def test_ba_g11_forward_degenerate_branch(sig, T):
    F = np.array([1.2, 1.0, 0.8])
    K = 1.0
    c = bachelier.price_forward(F, K, T, sig, "call", greeks=True, higher_order=True)
    p = bachelier.price_forward(F, K, T, sig, "put", greeks=True, higher_order=True)
    assert list(c.diagnostics["codes"]) == ["degenerate"] * 3 and c.diagnostics["n_degenerate"] == 3
    assert_close(c.price, np.maximum(F - K, 0.0), atol=1e-15)
    assert_close(p.price, np.maximum(K - F, 0.0), atol=1e-15)
    assert list(c.greeks.delta) == [1.0, 0.5, 0.0] and list(p.greeks.delta) == [0.0, -0.5, -1.0]
    assert list(c.greeks.extras["dual_delta"]) == [-1.0, -0.5, -0.0]
    for g in (c.greeks, p.greeks):
        # off the money gamma = theta = vega = 0; at F = K gamma is NaN (Dirac, R2)
        assert g.gamma[0] == 0.0 and g.gamma[2] == 0.0 and math.isnan(g.gamma[1])
        assert g.theta[0] == 0.0 and g.theta[2] == 0.0
        assert g.vega[0] == 0.0 and g.vega[2] == 0.0
        assert_close(g.vega[1], math.sqrt(T) * _PHI0, atol=1e-15)
        if T == 0.0:
            assert math.isnan(g.theta[1])
        else:
            assert_close(g.theta[1], -sig * _PHI0 / (2.0 * math.sqrt(T)), atol=1e-15)
        assert np.all(g.vanna == 0.0) and np.all(g.volga == 0.0)
    warns = " ".join(c.diagnostics["warnings"])
    assert "gamma is NaN" in warns and "R2" in warns
    assert ("theta is NaN" in warns) == (T == 0.0)


def test_degenerate_without_greeks_has_no_warning():
    res = bachelier.price_forward(1.0, 1.0, 0.0, 0.3)
    assert res.price == 0.0 and res.diagnostics["codes"] == "degenerate" and "warnings" not in res.diagnostics


def test_ba_28_atm_gamma_grows_and_vega_tends_to_sqrt_T_phi0():
    ev = O.recompute("BA-28")
    for k, gam in ev["gamma_atm"].items():
        g = bachelier.price_forward(1.0, 1.0, 1.0, 10.0 ** -k, greeks=True).greeks
        assert_close(g.gamma, gam, rtol=1e-13)
        assert_close(g.vega, _PHI0, rtol=1e-13)
    assert_close(ev["vega_atm_limit"], _PHI0, rtol=1e-12)
    g0 = bachelier.price_forward(1.0, 1.0, 1.0, 0.0, greeks=True).greeks
    assert_close(g0.vega, _PHI0, rtol=1e-15)          # continuous with the sigma_n -> 0 limit


def test_continuity_of_price_and_delta_into_the_branch_off_the_money():
    for F in (1.3, 0.7):
        lim = bachelier.price_forward(F, 1.0, 1.0, 0.0, greeks=True)
        near = bachelier.price_forward(F, 1.0, 1.0, 1e-4, greeks=True)
        assert_close(near.price, lim.price, atol=1e-15)
        assert_close(near.greeks.delta, lim.greeks.delta, atol=1e-15)
        assert near.greeks.gamma == 0.0 and lim.greeks.gamma == 0.0


def test_spot_degenerate_branch():
    # T = 0: payoff on the spot; S = K: gamma and theta NaN with warnings (R2)
    res = bachelier.price(np.array([101.0, 100.0, 99.0]), 100.0, 0.0, 0.05, 12.0, 0.01, greeks=True)
    assert list(res.diagnostics["codes"]) == ["degenerate"] * 3
    assert_close(res.price, [1.0, 0.0, 0.0], atol=1e-15)
    g = res.greeks
    assert list(g.delta) == [1.0, 0.5, 0.0]
    assert math.isnan(g.gamma[1]) and math.isnan(g.theta[1]) and g.gamma[0] == 0.0 and g.gamma[2] == 0.0
    assert np.all(g.rho == 0.0) and np.all(g.epsilon == 0.0) and np.all(g.extras["rho_b"] == 0.0)
    assert len(res.diagnostics["warnings"]) >= 2
    # sigma_n = 0, T > 0: discounted forward intrinsic; delta e^{-qT} 1{F > K}
    S, K, T, r, q = 100.0, 100.5, 1.0, 0.05, 0.01
    F = S * math.exp((r - q) * T)
    res = bachelier.price(S, K, T, r, 0.0, q, greeks=True)
    assert res.diagnostics["codes"] == "degenerate"
    assert_close(res.price, math.exp(-r * T) * (F - K), rtol=1e-14)
    assert_close(res.greeks.delta, math.exp(-q * T), rtol=1e-15)
    assert res.greeks.gamma == 0.0 and res.greeks.vega == 0.0
    # theta of the discounted intrinsic DF (F - K) at F fixed in t except through carry
    assert_close(res.greeks.theta, r * res.price - math.exp(-r * T) * (r - q) * F, rtol=1e-13)
