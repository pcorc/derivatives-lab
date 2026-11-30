"""BL-G14: the normal <-> lognormal vol bridge (contract §3.2; spec §3.10, §9.4; ERRATA BA-10; catalog BA.C16).

sigma .2, T 1: sigma_n^exact/(F sigma) 0.9983358 (series 0.9983333); F-rule ATM price ratio 1.00167, S-rule with
r .05 0.95282; sigma .05, T .25: 0.9999740, 1.00003; the round trip sigma_ln -> sigma_n -> Bachelier ATM = Black-76
ATM; general strikes through ``implied_normal_vol`` of the Black-76 price; the convergence sweep (|ratio - 1|
strictly decreasing and ~ sigma^2 T/24) and the S-rule contrast (-> e^{-rT}). Black-76 values from the oracle.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G14; SPEC_bachelier_1900 §3.10, §9.4; catalog BA.C16; ERRATA
BA-10.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.bachelier.bridge import lognormal_from_normal, normal_from_lognormal
from dlab.models.bachelier import price_forward
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O
from dlab.vol.implied import implied_normal_vol


def _atm_ratio(sigma_ln, T, F, sigma_n):
    return price_forward(F, F, T, sigma_n).price / O.black76(F, F, T, sigma_ln)


@pytest.mark.replication
def test_bridge_ratios_reproduce_bl_g14():
    g = O.recompute("BL-G14")
    for (sig, T, r), row in g.items():
        F, S0 = row["F"], 100.0
        exact = normal_from_lognormal(sig, F, T)
        assert_close(exact / (F * sig), row["exact_over_first_order"], rtol=1e-13)
        assert_close(exact, O.normal_from_lognormal_exact(sig, F, T), rtol=1e-13)
        assert_close(normal_from_lognormal(sig, F, T, method="first_order"), F * sig, rtol=1e-15)
        assert abs(exact / (F * sig) - row["series"]) <= 3e-6
        assert_close(_atm_ratio(sig, T, F, normal_from_lognormal(sig, F, T, method="first_order")),
                     row["F_rule_ratio"], rtol=1e-12)
        assert_close(_atm_ratio(sig, T, F, S0 * sig), row["S_rule_ratio"], rtol=1e-12)
    assert_close(g[(0.2, 1.0, 0.0)]["exact_over_first_order"], 0.9983358, atol=1e-7)
    assert_close(g[(0.2, 1.0, 0.0)]["F_rule_ratio"], 1.00167, atol=1e-5)
    assert_close(g[(0.2, 1.0, 0.05)]["S_rule_ratio"], 0.95282, atol=1e-5)
    assert_close([g[(0.05, 0.25, 0.05)]["exact_over_first_order"], g[(0.05, 0.25, 0.05)]["F_rule_ratio"]],
                 [0.9999740, 1.00003], atol=1e-5)


def test_exact_round_trip_bachelier_atm_equals_black76_atm():
    for sig, F, T in ((0.2, 100.0, 1.0), (0.6, 3.0, 2.5), (0.01, 50.0, 0.1), (1.5, 1.0, 4.0)):
        sn = normal_from_lognormal(sig, F, T)
        assert_close(price_forward(F, F, T, sn).price, O.black76(F, F, T, sig), rtol=1e-13)
        assert_close(lognormal_from_normal(sn, F, T), sig, rtol=1e-12)
        assert_close(lognormal_from_normal(sn, F, T), O.lognormal_from_normal_exact(sn, F, T), rtol=1e-12)
        assert_close(lognormal_from_normal(F * sig, F, T, method="first_order"), sig, rtol=1e-15)


def test_general_strikes_through_the_normal_implied_vol():
    """Away from the money the translation is strike by strike: implied_normal_vol of the Black-76 price
    reprices it exactly; at K = F it equals the exact ATM rule."""
    F, T, sig = 100.0, 0.5, 0.25
    K = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
    b76 = O.black76(F, K, T, sig)
    sn = implied_normal_vol(b76, F, K, T)
    assert_close(price_forward(F, K, T, sn).price, b76, rtol=1e-10)
    assert_close(sn[2], normal_from_lognormal(sig, F, T), rtol=1e-10)
    assert np.all(np.abs(sn / normal_from_lognormal(sig, F, T) - 1.0) < 0.2)


@pytest.mark.replication
def test_f_rule_convergence_and_s_rule_contrast():
    """BA.C16: over sigma sqrt(T) 0.4 -> 1e-3 (12 points, r = q = 0) |ratio - 1| strictly decreases and matches
    sigma^2 T/24 within rtol 1e-2 for sigma sqrt(T) <= 0.1; with carry r .05 the S rule tends to e^{-rT}."""
    v = np.geomspace(0.4, 1e-3, 12)
    T, F = 1.0, 100.0
    ratio = np.array([_atm_ratio(x, T, F, normal_from_lognormal(x, F, T, method="first_order")) for x in v])
    dev = np.abs(ratio - 1.0)
    assert np.all(np.diff(dev) < 0)
    small = v <= 0.1
    assert_close(dev[small] / (v[small] ** 2 / 24.0), 1.0, rtol=1e-2)
    oracle = O.bridge_convergence(v, T=T)
    # both sides carry the Black-76 rounding (eps F / (F sigma sqrt T) ~ 3e-13 at sigma sqrt T = 1e-3)
    assert_close(ratio - 1.0, oracle["ratio_minus_1"], rtol=1e-6, atol=2e-12)
    r = 0.05
    Fc = F * math.exp(r * T)
    s_rule = [_atm_ratio(x, T, Fc, F * x) for x in v]
    assert_close(s_rule[-1], math.exp(-r * T), rtol=1e-6)
    assert_close(O.bridge_ratios(0.2, 1.0, 0.05)["S_rule_ratio"], math.exp(-0.05) * 1.0016669437170913, rtol=1e-12)


def test_r1_and_domain():
    assert type(normal_from_lognormal(0.2, 100.0, 1.0)) is float
    out = normal_from_lognormal(np.array([[0.1], [0.2]]), np.array([50.0, 100.0, 150.0]), 1.0)
    assert out.shape == (2, 3)
    assert normal_from_lognormal(np.array([0.2]), 100.0, 1.0).shape == (1,)
    nan = normal_from_lognormal(np.array([np.nan, 0.2]), 100.0, 1.0)
    assert np.isnan(nan[0]) and np.isfinite(nan[1])
    with pytest.raises(ValueError, match="sigma_n"):
        lognormal_from_normal(100.0 * math.sqrt(2 * math.pi), 100.0, 1.0)
    with pytest.raises(ValueError, match="F"):
        normal_from_lognormal(0.2, -1.0, 1.0)
    with pytest.raises(ValueError, match="method"):
        normal_from_lognormal(0.2, 1.0, 1.0, method="series")
