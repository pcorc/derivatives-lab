"""BL-G12, BL-G13: carry, directional probabilities and the buyer's advantage (contract §3.2; spec §3.11).

Directional probabilities (BA-07, BA-17, BA-19, BA-24): forward 1 m nb 7.92, a = 5 sqrt 30 -> 0.54593 (as printed
7.91 / 27.38 -> 0.54588); cash 30 d drift 25 -> 0.64214, drift 300 x 30/365 -> 0.64028; cash 1 y drift 300 ->
0.89488 (a = 5 sqrt 365) / 0.89494 (a 95.5); 25 x 365/30 -> 0.89801 (oracle 1e-10; the prose 0.55 / 0.64 / 0.89
soft +/- 0.005). Advantage exact / printed (BA-09): 0.5718 / 0.5632, 0.7142 / 0.6567, 0.9628 / 0.8055 (oracle 1e-10,
4-dp prints rtol 1e-4).

Sources: Phase 8 interface contract §3.1, §3.2 BL-G12, BL-G13; SPEC_bachelier_1900 §3.11, §9.6; catalog BA.C14;
ERRATA BA-07, BA-09, BA-17, BA-19, BA-24.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.bachelier import carry as C
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)
A30, A365 = 5.0 * math.sqrt(30.0), 5.0 * math.sqrt(365.0)


@pytest.mark.replication
def test_directional_probabilities_reproduce_bl_g12():
    g = O.recompute("BL-G12")
    inputs = O.reproduce_1900_tables()["directional_inputs"]
    for key, (mu, a) in inputs.items():
        assert_close(C.directional_probability(mu, a * SQ2PI), g[key], atol=1e-10, label=key)
    printed = {"fwd_1m_nb_computed": 0.54593, "fwd_1m_as_printed": 0.54588, "cash_30d_drift_25": 0.64214,
               "cash_30d_drift_coupon": 0.64028, "cash_1y_drift_300": 0.89488, "cash_1y_drift_300_a95.5": 0.89494,
               "cash_1y_drift_25n_over_30": 0.89801}
    for key, v in printed.items():
        assert_close(g[key], v, atol=5e-6, label=key)
    for key, prose in (("fwd_1m_nb_computed", 0.55), ("cash_30d_drift_25", 0.64), ("cash_1y_drift_300", 0.89)):
        assert abs(g[key] - prose) <= 0.005, key


def test_drifts_carry_and_true_price():
    assert_close(C.cash_drift(30), 300.0 * 30 / 365.0, rtol=1e-15)                 # 24.66 (BA-17)
    assert_close(C.cash_drift(365.0), 300.0, rtol=1e-15)
    assert_close(30 * C.B_1900, 7.92, rtol=1e-14)                                   # not 7.91 (BA-19)
    assert_close(C.carry_per_day(25.0, 17.08, 30), 0.264, rtol=1e-13)
    assert_close(C.true_price(np.array([100.0, 101.0]), 30, C.B_1900), [107.92, 108.92], rtol=1e-15)
    assert type(C.true_price(1.0, 2.0, 0.5)) is float


@pytest.mark.replication
def test_buyer_advantage_reproduces_bl_g13():
    g = O.recompute("BL-G13")
    rows = {"fwd_1m": (30 * C.B_1900, A30, 0.5718, 0.5632), "cash_30d": (25.0, A30, 0.7142, 0.6567),
            "cash_1y": (300.0, A365, 0.9628, 0.8055)}
    for key, (mu, a, ex4, pr4) in rows.items():
        exact = C.buyer_advantage(mu, a * SQ2PI)
        printed = C.buyer_advantage(mu, a * SQ2PI, form="as_printed")
        assert_close([exact, printed], g[key], atol=1e-10, label=key)
        assert_close(exact, O.buyer_advantage_exact(mu, a * SQ2PI), rtol=1e-13)
        assert_close(printed, O.buyer_advantage_printed(mu, a), rtol=1e-13)
        assert_close([exact, printed], [ex4, pr4], rtol=1e-4, label=key)


def test_exact_advantage_definition_and_first_order_agreement():
    """E+ / (E+ + |E-|) with E+ - |E-| = mu (BA-09); both forms are 1/2 + mu/(4a) + O(mu^2) for mu << a."""
    sT = 10.0
    a = sT / SQ2PI
    mu = np.array([-3.0, 0.0, 2.0, 7.0])
    z = mu / sT
    e_plus = mu * ndtr(z) + sT * np.exp(-0.5 * z * z) / SQ2PI
    e_minus = e_plus - mu
    assert_close(C.buyer_advantage(mu, sT), e_plus / (e_plus + e_minus), rtol=1e-14)
    small = np.array([1e-4, 1e-3, 1e-2]) * a
    ex = C.buyer_advantage(small, sT)
    pr = C.buyer_advantage(small, sT, form="as_printed")
    first = 0.5 + small / (4 * a)
    assert np.all(np.abs(ex - first) <= 0.5 * (small / a) ** 2)           # O(mu^2) remainder
    assert np.all(np.abs(pr - first) <= 0.5 * (small / a) ** 2)
    assert_close(C.buyer_advantage(0.0, sT), 0.5, rtol=1e-15)
    assert_close(C.directional_probability(0.0, sT), 0.5, rtol=1e-15)
