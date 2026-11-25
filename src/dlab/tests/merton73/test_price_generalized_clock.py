"""``price_generalized``: the price must not depend on the clock ``tau`` (review R3-F5; contract §6.1:
Eq. 38 / 40 is a function of S, K, P, T_eff and c only).

The pre-fix code mapped T_eff to sigma* = sqrt(T_eff / tau) and called bsm on the tau clock; bsm takes
its forward-intrinsic branch at sigma* <= 1e-12, so a tiny-T_eff cell was priced as live or as
intrinsic depending on tau (3.789956792843e-09 with tau None / 1 / 1e3, 0.0 with tau = 1e6: a 100%
error on that cell, 4e-11 x S absolute, above the 1e-12 x max(S, K) tolerance of GV-ME-01).

Goldens: an in-test scipy closed form of Eq. 38, V = S c N(d1) - K P N(d2) with
d1 = ln(S c / (K P)) / sqrt(T_eff) + sqrt(T_eff) / 2 (independent of the code under test), and the
oracle's ``gen_bsm_greeks`` for the clock Greeks.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.models.black_scholes import price_generalized
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close


def _eq38_call(S, K, DF, Teff, c=1.0):
    v = math.sqrt(Teff)
    d1 = math.log(S * c / (K * DF)) / v + 0.5 * v
    return S * c * float(ndtr(d1)) - K * DF * float(ndtr(d1 - v))


@pytest.mark.parametrize("S, Teff", [(95.0, 1e-20), (95.0 * (1.0 + 1e-12), 1e-22)])
@pytest.mark.parametrize("tau", [None, 1e-6, 1.0, 1e3, 1e6, 1e9])
def test_price_does_not_depend_on_tau(S, Teff, tau):
    ref = _eq38_call(S, 100.0, 0.95, Teff)
    assert ref > 0.0
    res = price_generalized(S, 100.0, 0.95, Teff, "call", 1.0, tau=tau)
    assert_close(res.price, ref, rtol=1e-12, label=f"tau={tau}")


def test_zero_variance_branch_is_decided_on_t_eff_alone():
    """The forward-intrinsic branch is T_eff = 0 (bsm's sigma <= 1e-12 on the unit clock, i.e.
    T_eff <= 1e-24) for every tau; a positive T_eff above that is live whatever the clock."""
    for tau in (None, 1e-6, 1.0, 1e6):
        live = price_generalized(95.0, 100.0, 0.95, 1e-20, tau=tau).price
        dead = price_generalized(95.0, 100.0, 0.95, 0.0, tau=tau).price
        assert live > 1e-9, tau                                    # 3.79e-9 (live branch)
        assert_close(dead, 0.0, atol=1e-300, label=f"T_eff = 0, tau={tau}")   # OTM forward intrinsic


@pytest.mark.parametrize("tau", [0.25, 1.5, 40.0])
def test_clock_greeks_unchanged_against_the_oracle(tau):
    """The clock Greeks (vega, rho, epsilon, theta at the flat equivalents) still match the oracle
    on a live cell for every tau (they are exact rescalings of the unit-clock Greeks)."""
    S, K, DF, Teff, c = 100.0, 105.0, 0.927092228421747, 0.07545, math.exp(-0.015 * 1.5)
    g = price_generalized(S, K, DF, Teff, "call", c, greeks=True, tau=tau).greeks
    ref = O.gen_bsm_greeks(S, K, DF, Teff, c, "call", tau=tau)
    ref["epsilon"] = -tau * c * ref["dV_dcarry"]          # dV/dq_eq, c = e^{-q_eq tau}
    for name in ("delta", "gamma", "vega", "rho", "epsilon", "theta"):
        assert_close(getattr(g, name), ref[name], rtol=1e-10, label=name)
    for name in ("dV_dDF", "dV_dTeff", "dV_dcarry"):
        assert_close(g.extras[name], ref[name], rtol=1e-10, label=name)
