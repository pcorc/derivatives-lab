"""Structural limits (Phase 5 contract decision C3, §9.3; ERRATA BS-06).

V = 0: E 0, D 0, discount F e^{-rT}, spread +inf (the exact limit, flagged). T = 0: E (V - F)+, D min(V, F),
discount (F - V)+, spread 0 if V > F else +inf (flagged). sigma_V = 0: forward-moneyness limits
E (V - F e^{-rT})+, D min(V, F e^{-rT}), discount (F e^{-rT} - V)+ (BS-06: the discount does NOT go to 0 for an
insolvent firm). Every limit is evaluated with RuntimeWarnings turned into errors.

Sources: ERRATA BS-06, BS-25; SPEC_black_scholes_1973 v1 §6.2 edge cases, v2 §3.9, §6.3; catalog BS.C10;
Phase 5 interface contract §0.3 C3, §9.3.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.structural.bs1973 import structural_value
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

INF = math.inf


def _quiet(*args, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return structural_value(*args, **kw)


@pytest.mark.replication
def test_bs06_insolvent_discount_tends_to_the_shortfall_not_zero():
    """Exact (ERRATA BS-06): V 50, F 80, T 5, r 5%: discount 17.240622 (sigma .2), 12.361730 (.05),
    12.304063 (.01, .001, 1e-4) = F e^{-rT} - V (atol 1e-6; 1e-12 vs the limit at sigma <= .01)."""
    shortfall = 80.0 * math.exp(-0.25) - 50.0
    for s, printed in ((0.2, 17.240622), (0.05, 12.361730), (0.01, 12.304063), (0.001, 12.304063),
                       (1e-4, 12.304063)):
        res = _quiet(50.0, 80.0, 5.0, 0.05, s)
        assert_close(res.default_discount, printed, atol=1e-6, label=f"sigma {s}")
        assert_close(res.default_discount, O.structural(50.0, 80.0, 5.0, 0.05, s)["default_discount"],
                     rtol=1e-12, label=f"oracle sigma {s}")
        if s <= 0.01:
            assert_close(res.default_discount, shortfall, rtol=1e-12, label=f"limit sigma {s}")
    lim = _quiet(50.0, 80.0, 5.0, 0.05, 0.0)
    assert_close(lim.default_discount, shortfall, rtol=1e-14, label="sigma 0")
    assert_close(lim.debt, 50.0, rtol=1e-15, label="D = V")


@pytest.mark.replication
def test_solvent_discount_vanishes_as_sigma_goes_to_zero():
    """Exact: V 100, F 80, T 5, r 5%: discount 2.588 (sigma .2), 2.197e-5 (.05), 9.343e-101 (.01)."""
    for s, printed in ((0.2, 2.588), (0.05, 2.197e-5), (0.01, 9.343e-101)):
        res = _quiet(100.0, 80.0, 5.0, 0.05, s)
        ref = O.structural(100.0, 80.0, 5.0, 0.05, s)["default_discount"]
        assert_close(res.default_discount, ref, rtol=1e-6, label=f"oracle sigma {s}")
        assert_close(res.default_discount, printed, rtol=1e-3, label=f"printed sigma {s}")
    lim = _quiet(100.0, 80.0, 5.0, 0.05, 0.0, greeks=True)
    assert lim.default_discount == 0.0 and lim.credit_spread == 0.0
    assert_close(lim.debt, 80.0 * math.exp(-0.25), rtol=1e-15, label="D = F e^{-rT}")
    assert lim.greeks["q_default"] == 0.0 and lim.greeks["dE_dV"] == 1.0 and lim.greeks["gamma_E"] == 0.0


def test_short_maturity_debt():
    """T 1e-6, F 80 (r 5%, sigma .25): D = 60 at V 60; 79.999996 at V 120 (atol 1e-12 max(V, F))."""
    for V, want in ((60.0, 60.0), (120.0, 80.0 * math.exp(-0.05e-6))):
        res = _quiet(V, 80.0, 1e-6, 0.05, 0.25)
        assert_close(res.debt, want, atol=1e-12 * max(V, 80.0), label=f"V {V}")
        assert_close(res.debt, O.structural(V, 80.0, 1e-6, 0.05, 0.25)["debt"], atol=1e-12 * max(V, 80.0))
    assert_close(_quiet(120.0, 80.0, 1e-6, 0.05, 0.25).debt, 79.999996, atol=1e-6)


def test_tiny_firm_value_and_tiny_face():
    """V 1e-3 (F 80): D/V = 1; F 1e-3 (V 100): E 99.999221199, discount 9.6e-101 (rtol 1e-12 vs oracle)."""
    a = _quiet(1e-3, 80.0, 5.0, 0.05, 0.25)
    ref = O.structural(1e-3, 80.0, 5.0, 0.05, 0.25)
    assert_close(a.debt / 1e-3, ref["debt"] / 1e-3, rtol=1e-12, label="D/V")
    assert_close(a.debt / 1e-3, 1.0, rtol=1e-11, label="D/V = 1")
    b = _quiet(100.0, 1e-3, 5.0, 0.05, 0.25)
    ref = O.structural(100.0, 1e-3, 5.0, 0.05, 0.25)
    assert_close(b.equity, ref["equity"], rtol=1e-12, label="E")
    assert_close(b.equity, 99.999221199, rtol=1e-10, label="printed E")
    assert_close(b.default_discount, ref["default_discount"], rtol=1e-12, label="discount")
    assert_close(b.default_discount, 9.6e-101, rtol=0.01, label="printed discount")


# --------------------------------------------------------------------------- C3 exact limits

def test_zero_firm_value_limit():
    res = _quiet(np.array([0.0, 0.0]), 80.0, np.array([5.0, 0.0]), 0.05, 0.25, greeks=True)
    FD = np.array([80.0 * math.exp(-0.25), 80.0])
    assert np.all(res.equity == 0.0) and np.all(res.debt == 0.0)
    assert_close(res.default_discount, FD, rtol=1e-15, label="discount = F e^{-rT}")
    assert np.all(res.credit_spread == INF)
    d = res.diagnostics
    assert d["n_spread_infinite"] == 2 and d["n_zero_firm_value"] == 2
    assert any("infinite" in w and "spread" in w for w in d["warnings"])
    g = res.greeks
    assert np.all(g["dE_dV"] == 0.0) and np.all(g["dD_dV"] == 1.0) and np.all(g["q_default"] == 1.0)
    assert np.all(g["dD_dF"] == 0.0) and np.all(g["gamma_E"] == 0.0)
    assert np.all(g["elasticity_D_F"] == 0.0)
    s = _quiet(0.0, 80.0, 5.0, 0.05, 0.25)
    assert s.credit_spread == INF and type(s.credit_spread) is float


def test_zero_maturity_limit():
    V = np.array([60.0, 80.0, 120.0, 0.0])
    res = _quiet(V, 80.0, 0.0, 0.05, 0.25, greeks=True)
    assert_close(res.equity, np.maximum(V - 80.0, 0.0), atol=1e-300, label="E")
    assert_close(res.debt, np.minimum(V, 80.0), atol=1e-300, label="D")
    assert_close(res.default_discount, np.maximum(80.0 - V, 0.0), atol=1e-300, label="discount")
    assert_close(res.riskless_debt, 80.0, rtol=1e-15)
    assert res.credit_spread[2] == 0.0
    assert np.all(res.credit_spread[[0, 1, 3]] == INF)          # V <= F (V = F included)
    assert res.diagnostics["n_spread_infinite"] == 3 and res.diagnostics["warnings"]
    assert np.all(np.abs(res.equity + res.debt - V) <= 1e-14 * np.maximum(V, 80.0))
    g = res.greeks
    assert_close(g["dE_dV"], [0.0, 0.5, 1.0, 0.0], atol=1e-300, label="N(d1) at T = 0")
    assert_close(g["q_default"], [1.0, 0.5, 0.0, 1.0], atol=1e-300, label="N(-d2) at T = 0")
    assert np.isnan(g["gamma_E"][1]) and np.all(g["gamma_E"][[0, 2, 3]] == 0.0)   # Dirac (R2)
    # expiry-limit cells below the bsm threshold behave as T = 0
    tiny = _quiet(V, 80.0, 1e-13, 0.05, 0.25)
    assert_close(tiny.debt, np.minimum(V, 80.0), atol=1e-300, label="T 1e-13")
    assert tiny.diagnostics["n_expiry_limit"] == 3


def test_zero_volatility_limit_is_forward_moneyness():
    V = np.array([40.0, 60.0, 62.0, 70.0, 100.0])
    T, r = 5.0, 0.05
    FD = 80.0 * math.exp(-r * T)
    res = _quiet(V, 80.0, T, r, 0.0, greeks=True)
    assert_close(res.equity, np.maximum(V - FD, 0.0), atol=1e-13, label="E")
    assert_close(res.debt, np.minimum(V, FD), rtol=1e-15, label="D")
    assert_close(res.default_discount, np.maximum(FD - V, 0.0), atol=1e-13, label="discount")
    want_s = np.maximum(-np.log(V / FD), 0.0) / T
    assert_close(res.credit_spread, want_s, rtol=1e-12, atol=1e-300, label="spread")
    assert res.diagnostics["n_zero_vol_limit"] == V.size and res.diagnostics["n_spread_infinite"] == 0
    assert_close(res.greeks["dE_dV"], (V > FD).astype(float), atol=1e-300, label="indicator")
    assert np.all(res.greeks["gamma_E"] == 0.0)
    # continuity: sigma = 1e-13 is the same limit; a small live sigma is close to it
    assert_close(_quiet(V, 80.0, T, r, 1e-13).debt, res.debt, rtol=1e-15, label="1e-13")
    assert_close(_quiet(V, 80.0, T, r, 1e-4).debt, res.debt, rtol=1e-9, label="1e-4")


def test_limits_match_live_values_nearby():
    """The limit branches join the live formula: T -> 0+, V -> 0+ (no jump beyond the expected rates)."""
    near = _quiet(np.array([60.0, 120.0]), 80.0, 1e-10, 0.05, 0.25)
    assert_close(near.debt, [60.0, 80.0], rtol=1e-9, label="T 1e-10")
    small = _quiet(1e-300, 80.0, 5.0, 0.05, 0.25)
    assert small.debt > 0.0 and math.isfinite(small.credit_spread)
    assert_close(small.debt / 1e-300, 1.0, rtol=1e-12, label="D/V at V 1e-300")


def test_float_range_cells_are_nan_with_a_diagnostic():
    """e^{-rT} beyond the float range is not representable: NaN plus a diagnostic, no warning."""
    res = _quiet(np.array([100.0, 100.0]), 80.0, 1.0, np.array([-800.0, 0.05]), 0.25, greeks=True)
    for f in ("equity", "debt", "default_discount", "credit_spread", "riskless_debt"):
        a = getattr(res, f)
        assert np.isnan(a[0]) and np.isfinite(a[1]), f
    assert res.diagnostics["n_overflow"] == 1 and res.diagnostics["warnings"]
    und = _quiet(100.0, 80.0, 1.0, 800.0, 0.25)      # F e^{-rT} underflows to 0
    assert und.riskless_debt == 0.0
    assert math.isnan(und.credit_spread)
    assert und.diagnostics["n_riskless_underflow"] == 1
