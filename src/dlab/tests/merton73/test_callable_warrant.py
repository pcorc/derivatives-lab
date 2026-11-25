"""``dlab.models.perpetuals.callable_warrant_perpetual``: Merton (1973) Eq. 58-62, the perpetual
warrant the issuer may call back at ``call_price`` (paper's K, renamed to avoid the strike clash),
with the ERRATA ME-05 domain: F = call_price S / (call_price + K) for S <= S_bar = call_price + K,
and F = S - K above S_bar (the issuer calls at once and the holder converts).

Goldens: ``dlab.tests._p5_oracle.eq62_callable_warrant`` and exact arithmetic. Distinct from the
Black-Scholes (1973) dilution warrants in ``dlab.structural.warrants`` (builder B8).

Sources: contract §0.3 M1, §6.2, §6.4 (GV-ME-14); SPEC_MERTON_1973 §3.10, §6.7, §9.2, §9.5;
catalog ME.C09; ERRATA ME-05 (S > S_bar branch), ME-10 (homogeneity with call_price scaled; the
in-domain example F(120, 100, 50) = 40 vs 2 F(60, 50, 50) = 60).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models.perpetuals import callable_warrant_perpetual as eq62
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

G14 = O.GOLDENS["GV-ME-14"].values


@pytest.mark.replication
@pytest.mark.parametrize("key, value", list(G14.items()), ids=[str(k) for k in G14])
def test_gv_me_14_values(key, value):
    """Exact replication (rtol 1e-15)."""
    S, K, cp = key
    res = eq62(S, K, cp)
    assert isinstance(res.price, float)
    assert_close(res.price, O.eq62_callable_warrant(S, K, cp), rtol=1e-15, atol=1e-300, label="oracle")
    assert_close(res.price, value, rtol=1e-15, atol=1e-300, label="constant")
    assert res.measure == "Q" and res.model_id == "merton73:callable_warrant"
    assert res.greeks is None


@pytest.mark.replication
def test_me_10_in_domain_homogeneity_example():
    """F(120, 100, 50) = 40 is not 2 F(60, 50, 50) = 60; scaling the call price too gives 60."""
    assert_close(eq62(120.0, 100.0, 50.0).price, 40.0, rtol=1e-15, label="F(120,100,50)")
    assert_close(2 * eq62(60.0, 50.0, 50.0).price, 60.0, rtol=1e-15, label="2 F(60,50,50)")
    assert_close(eq62(120.0, 100.0, 100.0).price, 60.0, rtol=1e-15, label="F(120,100,100)")


def test_decomposition_regions_and_diagnostics():
    S = np.array([0.0, 40.0, 100.0, 150.0, 200.0, np.nan])
    res = eq62(S, 50.0, 50.0)
    d = res.diagnostics
    assert_close(d["S_bar"], 100.0, rtol=1e-15, label="S_bar = call_price + K")
    assert d["region"].tolist() == ["continuation", "continuation", "continuation", "called",
                                    "called", "undefined"]
    fin = slice(0, -1)                          # the last cell is the NaN (missing) spot
    assert_close((res.price + d["callable_value"])[fin], S[fin], rtol=1e-15, atol=1e-300,
                 label="F + C_prov = S")
    assert_close(d["noncallable_value"][fin], S[fin], rtol=1e-15, atol=1e-300, label="noncallable = S")
    assert np.isnan(res.price[-1]) and np.isnan(d["callable_value"][-1])
    assert d["n_called"] == 2


@pytest.mark.invariant
def test_continuity_at_s_bar_and_lower_bound():
    for K, cp in ((50.0, 50.0), (100.0, 20.0), (10.0, 300.0)):
        Sb = cp + K
        left = eq62(Sb * (1 - 1e-12), K, cp).price
        right = eq62(Sb * (1 + 1e-12), K, cp).price
        assert abs(right - left) <= 1e-9 * Sb
        S = np.linspace(0.0, 3 * Sb, 301)
        F = eq62(S, K, cp).price
        assert np.all(F >= np.maximum(S - K, 0.0) - 1e-12 * Sb)     # American lower bound
        assert np.all(F <= S + 1e-12 * Sb)
        assert np.all(np.diff(F) >= 0.0)


def test_limits_in_the_call_price():
    S = np.array([10.0, 100.0, 1e3])
    assert_close(eq62(S, 50.0, 1e12).price, S, rtol=1e-9, label="call_price -> inf: F -> S")
    zero = eq62(np.array([40.0, 50.0, 80.0]), 50.0, 0.0)
    assert_close(zero.price, [0.0, 0.0, 30.0], atol=1e-300, rtol=1e-15, label="call_price 0")


@pytest.mark.invariant
@pytest.mark.parametrize("k", [0.01, 7.0, 1e3])
def test_homogeneity_with_call_price_scaled(k):
    S = np.array([10.0, 60.0, 100.0, 150.0, 400.0])
    assert_close(eq62(k * S, k * 50.0, k * 50.0).price, k * eq62(S, 50.0, 50.0).price, rtol=1e-12,
                 label=f"k={k}")


def test_input_policy():
    one = eq62(np.array([60.0]), 50.0, 50.0)
    assert one.price.shape == (1,) and one.diagnostics["S_bar"].shape == (1,)
    assert one.diagnostics["region"].shape == (1,)
    sc = eq62(60.0, 50.0, 50.0)
    assert isinstance(sc.diagnostics["S_bar"], float) and sc.diagnostics["region"] == "continuation"
    for args, name in (((-1.0, 50.0, 50.0), "S"), ((60.0, 0.0, 50.0), "K"),
                       ((60.0, 50.0, -1.0), "call_price"), ((math.inf, 50.0, 50.0), "S"),
                       ((60.0, math.inf, 50.0), "K"), ((60.0, 50.0, math.inf), "call_price")):
        with pytest.raises(ValueError, match=name):
            eq62(*args)
