"""Discounted spot-space Bachelier Greeks (Phase 8 contract §2.2 BA-G10; builder B1, gate G1a).

Goldens: ``_p8_oracle.bachelier.greeks_spot`` (closed forms) and ``fd_greeks_spot`` (central differences of the
oracle's spot price), never the code under test.

Sources: SPEC_bachelier_1900 §3.5, §5; ERRATA BA-18 (discounted Greeks), BA-27 (spot gamma vs d2V/dK2);
contract §0.3 BA6, §2.1, §2.2; conventions §2 (rho with q fixed, rho_b = -T V).
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

_NAMES = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "vanna", "volga")


def _g(S, K, T, r, q, s, right):
    return bachelier.price(S, K, T, r, s, q, right, greeks=True, higher_order=True).greeks


@pytest.mark.parametrize("right", ["call", "put"])
def test_ba_g10_closed_form_and_finite_differences(right):
    args = (100.0, 95.0, 0.5, 0.05, 0.02, 20.0)
    g = _g(*args, right)
    ref = O.greeks_spot(*args, right)
    for name in _NAMES:
        assert_close(getattr(g, name), ref[name], rtol=1e-11, label=name)
    assert_close(g.extras["rho_b"], ref["rho_b"], rtol=1e-11)
    assert_close(g.extras["dual_delta"], ref["dual_delta"], rtol=1e-11)
    assert g.vega_kind == "normal_sigma"
    fd = O.fd_greeks_spot(*args, right)
    for name in ("delta", "vega", "theta", "rho", "epsilon"):
        assert_close(getattr(g, name), fd[name], rtol=1e-6, label=f"FD {name}")
    assert_close(g.extras["rho_b"], fd["rho_b"], rtol=1e-6)
    assert_close(g.extras["dual_delta"], fd["dual_delta"], rtol=1e-6)
    for name in ("gamma", "vanna", "volga"):
        assert_close(getattr(g, name), fd[name], rtol=1e-5, label=f"FD {name}")


def test_ba_g10_printed_call_digits():
    # contract digits (documentation): 12 decimals (put theta / rho 11), so half a unit of the last printed place
    g = _g(100.0, 95.0, 0.5, 0.05, 0.02, 20.0, "call")
    printed = {"delta": 0.670652047597, "gamma": 0.025499664186, "vega": 0.247460352166, "theta": -6.498612458137,
               "rho": 28.907095100187, "epsilon": -33.532602379859, "vanna": -0.008178208614,
               "volga": 0.002622901056}
    for name, val in printed.items():
        assert_close(getattr(g, name), val, atol=5e-13, label=name)
    assert_close(g.extras["rho_b"], -4.625507279672, atol=5e-13)
    p = _g(100.0, 95.0, 0.5, 0.05, 0.02, 20.0, "put")
    assert_close(p.theta, -3.84599004350, atol=5e-12)
    assert_close(p.rho, -17.42012572116, atol=5e-12)


_CELLS = list(itertools.product((-10.0, 1.0, 100.0), (2.0, 99.0), (0.1, 3.0), (-0.02, 0.06), (0.0, 0.04),
                                (0.5, 15.0), ("call", "put")))


def test_closed_forms_on_a_lattice_and_rho_b_identity():
    S, K, T, r, q, s, rt = (np.array(c) for c in zip(*_CELLS))
    g = bachelier.price(S, K, T, r, s, q, rt, greeks=True, higher_order=True).greeks
    for i, cell in enumerate(_CELLS):
        ref = O.greeks_spot(cell[0], cell[1], cell[2], cell[3], cell[4], cell[5], cell[6])
        for name in _NAMES:
            assert_close(getattr(g, name)[i], ref[name], rtol=1e-11, atol=1e-300, label=f"{name} {cell}")
        assert_close(g.extras["dual_delta"][i], ref["dual_delta"], rtol=1e-11, atol=1e-300)
        assert_close(g.extras["rho_b"][i], ref["rho_b"], rtol=1e-11, atol=1e-300)
    # conventions §2: rho_b = rho + epsilon
    assert_close(g.extras["rho_b"], g.rho + g.epsilon, rtol=1e-10, atol=1e-12)


def test_ba_27_spot_gamma_over_strike_gamma_is_exp_2_r_minus_q_T():
    args = (100.0, 102.0, 0.5, 0.05, 0.02, 12.0)
    g = _g(*args, "call")
    fd = O.fd_greeks_spot(*args, "call")
    ratio = g.gamma / fd["dual_gamma"]
    assert_close(ratio, O.spot_strike_gamma_ratio(0.05, 0.02, 0.5), rtol=1e-5)
    assert_close(O.spot_strike_gamma_ratio(0.05, 0.02, 0.5), math.exp(0.03), rtol=1e-15)


def test_spot_delta_and_vega_relate_to_forward_greeks():
    S, K, T, r, q, s = 50.0, 48.0, 1.5, 0.03, 0.01, 6.0
    F, DF = S * math.exp((r - q) * T), math.exp(-r * T)
    gs = _g(S, K, T, r, q, s, "call")
    gf = bachelier.price_forward(F, K, T, s, greeks=True, higher_order=True).greeks
    assert_close(gs.delta, math.exp(-q * T) * gf.delta, rtol=1e-14)
    assert_close(gs.vega, DF * gf.vega, rtol=1e-14)
    assert_close(gs.gamma, math.exp((r - 2 * q) * T) * gf.gamma, rtol=1e-13)
