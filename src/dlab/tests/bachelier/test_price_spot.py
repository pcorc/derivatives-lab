"""Discounted spot-space Bachelier prices (Phase 8 contract §2.2 BA-G4 spot parity, BA-G10 prices; B1, G1a).

V = e^{-rT} c(F), F = S e^{(r - q)T}. Goldens: ``_p8_oracle.bachelier.price_spot`` / ``greeks_spot`` (closed
forms), ``price_quad`` on the forward (an independent quadrature) and ``_p5_oracle.bachelier``.

Sources: SPEC_bachelier_1900 §3.0, §5; ERRATA BA-18; contract §0.3 BA1-BA3, §2.1, §2.2.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.tests import _p5_oracle
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O


def test_ba_g10_spot_prices_and_forward():
    g = O.recompute("BA-G10")
    for right in ("call", "put"):
        res = bachelier.price(100.0, 95.0, 0.5, 0.05, 20.0, 0.02, right)
        assert_close(res.price, g[right]["price"], rtol=1e-13, label=right)
        assert_close(res.diagnostics["forward"], g[right]["forward"], rtol=1e-14)
        assert_close(res.diagnostics["discount_factor"], math.exp(-0.05 * 0.5), rtol=1e-15)
        # independent: quadrature of the payoff on the forward, discounted
        F = 100.0 * math.exp(0.03 * 0.5)
        assert_close(res.price, O.price_quad(F, 95.0, 0.5, 20.0, right, math.exp(-0.025)), rtol=1e-13)
        assert_close(res.price, _p5_oracle.bachelier(F, 95.0, 0.5, 0.05, 20.0, right), rtol=1e-12)


def test_labels_and_diagnostics():
    res = bachelier.price(100.0, 95.0, 0.5, 0.05, 20.0, 0.02)
    assert res.measure == "Q-model:bachelier" and res.model_id == "bachelier"
    d = res.diagnostics
    assert d["greek_space"] == "spot" and d["discounted"] is True and d["codes"] == "ok"
    assert isinstance(d["forward"], float) and isinstance(d["discount_factor"], float)
    arr = bachelier.price(np.array([100.0]), 95.0, 0.5, 0.05, 20.0, 0.02)
    assert arr.diagnostics["forward"].shape == (1,) and arr.diagnostics["discount_factor"].shape == (1,)
    assert arr.price.shape == (1,)


_CELLS = list(itertools.product((-20.0, 0.5, 100.0), (1.0, 50.0, 101.0), (0.0, 0.25, 2.0), (-0.01, 0.0, 0.07),
                                (0.0, 0.03), (0.0, 5.0, 30.0)))


def test_matches_the_oracle_on_a_lattice_and_spot_parity():
    S, K, T, r, q, s = (np.array(c) for c in zip(*_CELLS))
    C = bachelier.price(S, K, T, r, s, q, "call").price
    P = bachelier.price(S, K, T, r, s, q, "put").price
    assert_close(C, O.price_spot(S, K, T, r, q, s, "call"), rtol=1e-13, atol=1e-13)
    assert_close(P, O.price_spot(S, K, T, r, q, s, "put"), rtol=1e-13, atol=1e-13)
    F, DF = S * np.exp((r - q) * T), np.exp(-r * T)
    scale = np.maximum(1.0, np.maximum(np.abs(F), np.abs(K)))
    assert np.all(np.abs((C - P) - DF * (F - K)) <= 1e-12 * scale)


def test_wiring_spot_equals_discounted_forward_price():
    S, K, T, r, q, s = 87.0, 90.0, 1.3, 0.04, 0.01, 11.0
    F, DF = S * math.exp((r - q) * T), math.exp(-r * T)
    for right in ("call", "put"):
        v = bachelier.price(S, K, T, r, s, q, right).price
        assert_close(v, DF * bachelier.price_forward(F, K, T, s, right).price, rtol=1e-14)


def test_nonpositive_strike_and_negative_spot_with_the_flag():
    res = bachelier.price(np.array([-5.0, 3.0]), np.array([-10.0, 0.0]), 1.0, 0.02, 4.0, 0.0,
                          allow_nonpositive_strike=True)
    expected = O.price_spot(np.array([-5.0, 3.0]), np.array([-10.0, 0.0]), 1.0, 0.02, 0.0, 4.0)
    assert_close(res.price, expected, rtol=1e-13)
    # negative spot with a positive strike needs no flag
    assert_close(bachelier.price(-2.0, 1.0, 1.0, 0.0, 3.0).price, O.price_spot(-2.0, 1.0, 1.0, 0.0, 0.0, 3.0),
                 rtol=1e-13)


def test_forward_or_discount_factor_overflow_is_nan_with_code():
    res = bachelier.price(np.array([100.0, 100.0]), 95.0, np.array([1.0, 2.0]), np.array([0.05, -400.0]), 20.0,
                          greeks=True)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    assert list(res.diagnostics["codes"]) == ["ok", "overflow"]
    assert np.isnan(res.diagnostics["forward"][1]) and np.isnan(res.greeks.delta[1])


@pytest.mark.parametrize("right", ["call", "put"])
def test_nan_in_rate_propagates(right):
    res = bachelier.price(100.0, 95.0, 1.0, np.array([0.01, np.nan]), 20.0, right=right)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    assert list(res.diagnostics["codes"]) == ["ok", "nan_input"]
