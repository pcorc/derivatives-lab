"""Black-76 on the forward: dlab.models.black_scholes.black76_price (math: dlab.greeks.bsm.black76).

Cross-checks (contract §4; catalog MS.C05 'Black-76 helper'; ERRATA MS-15):
- price == black_scholes.price(F, K, T, r, sigma, q=r) (the q = r, S = F case);
- an independent Black-76 formula (erfc-based, written here);
- delta, gamma (and speed) are d/dF, theta is d/dt at fixed F, rho at fixed F = -T V: all by
  Richardson central differences of the independent formula;
- MS-15 golden: F = K = 100, T = 1, r = 5%, sigma = 20%: rho = -T V = -7.577 (the q-fixed table
  value 43.77 is the wrong rho for a futures option).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import black_scholes as bs
from dlab.tests._helpers import assert_close
from dlab.tests.greeks import _bsm_oracle as O
from dlab.tests.greeks.test_bsm_fd import _assert_mixed


def _b76(F, K, T, r, sigma, right):
    """Independent Black-76: e^{-rT} w [F N(w d1) - K N(w d2)], d1 = (ln(F/K) + sigma^2 T/2)/v."""
    w = O.wsign(right)
    v = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * v * v) / v
    return np.exp(-r * T) * w * (F * O.N(w * d1) - K * O.N(w * (d1 - v)))


F = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
CASES = [(0.25, 0.05, 0.2), (1.0, 0.03, 0.35), (2.0, -0.01, 0.15), (5 / 252, 0.04, 0.6)]


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("T, r, sigma", CASES)
def test_black76_equals_bsm_with_q_equal_r_and_independent_formula(T, r, sigma, right):
    K = 100.0
    res = bs.black76_price(F, K, T, r, sigma, right=right)
    ref = bs.price(F, K, T, r, sigma, r, right=right)
    assert_close(res.price, ref.price, rtol=1e-14, atol=1e-14, label="Black-76 == BSM(q=r)")
    assert_close(res.price, _b76(F, K, T, r, sigma, right), rtol=1e-12, atol=1e-12 * K,
                 label="Black-76 vs independent formula")
    assert res.measure == "Q" and res.model_id == "black76"
    assert res.diagnostics["model"] == "black76"


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("T, r, sigma", CASES)
def test_black76_greeks_are_forward_derivatives(T, r, sigma, right):
    """delta = dV/dF, gamma = d2V/dF2, speed = d3V/dF3, theta = dV/dt at fixed F, rho = dV/dr at
    fixed F = -T V (MS-15), vega = dV/dsigma; epsilon is None (no carry input)."""
    K = 100.0
    res = bs.black76_price(F, K, T, r, sigma, right=right, greeks=True, higher_order=True)
    g = res.greeks
    v = sigma * math.sqrt(T)
    hF, hT, hr, hs = 1e-2 * F * v, min(1e-5, T / 10), 1e-4, 1e-4

    def P(F_=F, T_=T, r_=r, s_=sigma):
        return _b76(F_, K, T_, r_, s_, right)

    def fd(f, x, h):
        return O.fd1(f, x, h)

    assert_close(g.delta, fd(lambda x: P(F_=x), F, hF), rtol=1e-8, atol=1e-10, label="delta dV/dF")
    _assert_mixed(g.gamma, O.fd2(lambda x: P(F_=x), F, 3 * hF), 1e-8 / (F * v), 1e-5,
                  "gamma d2V/dF2")
    _assert_mixed(g.speed, O.fd3(lambda x: P(F_=x), F, 0.2 * F * v), 1e-5 / (F * v) ** 2, 1e-3,
                  "speed d3V/dF3")
    assert_close(g.theta, -fd(lambda x: P(T_=x), T, hT), rtol=1e-8, atol=1e-8 * K / T,
                 label="theta at fixed F")
    assert_close(g.rho, fd(lambda x: P(r_=x), r, hr), rtol=1e-9, atol=1e-10 * K, label="rho at F")
    assert_close(g.rho, -T * np.asarray(res.price), rtol=1e-14, atol=1e-300, label="rho = -T V")
    assert_close(g.extras["rho_b"], g.rho, rtol=1e-15, atol=1e-300, label="extras rho_b")
    assert_close(g.vega, fd(lambda x: P(s_=x), sigma, hs), rtol=1e-8, atol=1e-10 * K,
                 label="vega")
    assert g.epsilon is None
    assert g.vanna is not None and g.ultima is not None


def _b76_delta(F_, K, T, r, sigma, right):
    """Independent Black-76 dV/dF = e^{-rT} w N(w d1)."""
    w = O.wsign(right)
    v = sigma * np.sqrt(T)
    d1 = (np.log(F_ / K) + 0.5 * v * v) / v
    return np.exp(-r * T) * w * O.N(w * d1)


def _b76_vega(F_, K, T, r, sigma):
    """Independent Black-76 dV/dsigma = e^{-rT} F phi(d1) sqrt(T)."""
    v = sigma * np.sqrt(T)
    d1 = (np.log(F_ / K) + 0.5 * v * v) / v
    return np.exp(-r * T) * F_ * O.pdf(d1) * np.sqrt(T)


def _b76_gamma(F_, K, T, r, sigma):
    """Independent Black-76 d2V/dF2 = e^{-rT} phi(d1) / (F v)."""
    v = sigma * np.sqrt(T)
    d1 = (np.log(F_ / K) + 0.5 * v * v) / v
    return np.exp(-r * T) * O.pdf(d1) / (F_ * v)


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("T, r, sigma", CASES)
def test_black76_higher_order_greeks_match_fd(T, r, sigma, right):
    """Review m5: black76 vanna, volga, charm, veta, zomma, color, ultima (all at fixed F) are
    central differences (Richardson) of independent erfc-based Black-76 delta / vega / gamma, and
    vanna / volga also from the price (Schwarz). Tolerances: mixed, per-order natural scale as
    test_bsm_fd (atol 1e-9 x scale, rtol 1e-7 second order; 1e-8 / 1e-6 third order)."""
    K = 100.0
    g = bs.black76_price(F, K, T, r, sigma, right=right, greeks=True, higher_order=True).greeks
    v = sigma * math.sqrt(T)
    sq = math.sqrt(T)
    hF = 1e-2 * F * v
    hs = 1e-2 * sigma / (1.0 + np.abs(np.log(F / K) / v) + v)
    hT = min(1e-5, T / 10)
    ref = {
        "vanna": O.fd1(lambda x: _b76_delta(F, K, T, r, x, right), sigma, hs),
        "volga": O.fd1(lambda x: _b76_vega(F, K, T, r, x), sigma, hs),
        "charm": -O.fd1(lambda x: _b76_delta(F, K, x, r, sigma, right), T, hT),
        "veta": -O.fd1(lambda x: _b76_vega(F, K, x, r, sigma), T, hT),
        "zomma": O.fd1(lambda x: _b76_gamma(F, K, T, r, x), sigma, hs),
        "color": -O.fd1(lambda x: _b76_gamma(F, K, x, r, sigma), T, hT),
        "ultima": O.fd2(lambda x: _b76_vega(F, K, T, r, x), sigma, 2 * hs),
    }
    scale = {"vanna": sq / v, "volga": F * sq / sigma, "charm": 1.0 / T, "veta": F * sq / T,
             "zomma": 1.0 / (F * v * sigma), "color": 1.0 / (F * v * T),
             "ultima": F * sq / sigma**2}
    tol = {"vanna": (1e-9, 1e-7), "volga": (1e-9, 1e-7), "charm": (1e-9, 1e-7),
           "veta": (1e-9, 1e-7), "zomma": (1e-8, 1e-6), "color": (1e-8, 1e-6),
           "ultima": (1e-8, 1e-6)}
    for name, (atol_frac, rtol) in tol.items():
        _assert_mixed(getattr(g, name), ref[name], atol_frac * scale[name], rtol,
                      f"black76 {name} vs FD")
    # second order straight from the independent price (no oracle Greek formula needed)
    _assert_mixed(g.vanna, O.fd1(lambda x: _b76_vega(x, K, T, r, sigma), F, hF),
                  1e-9 * scale["vanna"], 1e-7, "black76 vanna = d(vega)/dF (Schwarz)")
    _assert_mixed(g.volga, O.fd2(lambda x: _b76(F, K, T, r, x, right), sigma, 5 * hs),
                  1e-7 * scale["volga"], 1e-5, "black76 volga = d2V/dsigma2")


@pytest.mark.replication
def test_ms15_black76_rho_golden():
    """MS-15: F = K = 100, T = 1, r = 5%, sigma = 20% call: rho = -T V = -7.577 (V = 7.577), not
    the q-fixed 43.77."""
    res = bs.black76_price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=True)
    assert_close(res.price, 7.577, atol=5e-4, label="V as quoted")
    assert_close(res.greeks.rho, -7.577, atol=5e-4, label="rho as quoted")
    q_fixed = bs.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.05, greeks=True).greeks.rho
    assert_close(q_fixed, 43.77, atol=5e-3, label="the q-fixed value the spec table printed")


def test_black76_limits_and_input_policy():
    """F = 0 and sigma = 0 / T = 0 limits use forward moneyness F vs K (b = 0); invalid F raises
    naming 'forward F'; NaN propagates; R1 shapes."""
    # sigma = 0: V = e^{-rT} (w (F - K))^+, delta = e^{-rT} 1[ITM]
    res = bs.black76_price(np.array([90.0, 110.0]), 100.0, 1.0, 0.05, 0.0, greeks=True)
    assert_close(res.price, [0.0, 10.0 * math.exp(-0.05)], atol=1e-13, label="sigma=0 price")
    assert_close(res.greeks.delta, [0.0, math.exp(-0.05)], atol=1e-15, label="sigma=0 delta")
    assert res.diagnostics["n_zero_vol_limit"] == 2 and "n_zero_forward_limit" in res.diagnostics
    put0 = bs.black76_price(0.0, 100.0, 1.0, 0.05, 0.2, right="put")
    assert_close(put0.price, 100.0 * math.exp(-0.05), rtol=1e-15, label="F = 0 put")
    # F = K at sigma = 0 is a true forward kink (b = 0): gamma NaN (R2), charm finite
    kink = bs.black76_price(100.0, 100.0, 1.0, 0.05, 0.0, greeks=True, higher_order=True)
    assert np.isnan(kink.greeks.gamma) and np.isfinite(kink.greeks.charm)
    for bad, msg in ((-1.0, "forward F must be >= 0"), (math.inf, "forward F must be finite"),
                     (None, "F must not be None")):
        with pytest.raises(ValueError, match=msg):
            bs.black76_price(bad, 100.0, 1.0, 0.05, 0.2)
    with pytest.raises(ValueError, match="rate r must be finite"):
        bs.black76_price(100.0, 100.0, 1.0, math.inf, 0.2)
    assert isinstance(bs.black76_price(100.0, 100.0, 1.0, 0.05, 0.2).price, float)
    arr = bs.black76_price([100.0], 100.0, 1.0, 0.05, 0.2, greeks=True)
    assert arr.price.shape == (1,) and arr.greeks.rho.shape == (1,)
    nan = bs.black76_price([100.0, math.nan], 100.0, 1.0, 0.05, 0.2, greeks=True)
    assert np.isnan(nan.price[1]) and np.isfinite(nan.price[0]) and np.isnan(nan.greeks.rho[1])
    with pytest.raises(ValueError, match="higher_order=True needs greeks=True"):
        bs.black76_price(100.0, 100.0, 1.0, 0.05, 0.2, higher_order=True)
