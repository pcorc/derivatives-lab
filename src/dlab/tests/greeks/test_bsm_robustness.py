"""dlab.greeks.bsm numerical robustness (Phase 2 review fix round: M1, m2, m3, m6).

Regression tests written from the independent review's repros, each failing on the code before the
fix. Expected values are closed forms written out here, the LIVE branch just above the sigma
threshold (an independent code path), or an exact-arithmetic oracle (stdlib ``decimal`` at 60
digits; cross-checked against mpmath during the review) -- never the code under test.

- M1  forward-kink detection at sigma <= 1e-12 is robust: a cell whose forward moneyness
      x = ln(S/K) + (r - q) T is not resolvable in float arithmetic is a true kink (half
      convention, gamma NaN + warning, kink vega); every other cell gets the side of the EXACT x.
- m2  huge sigma (d1 = x / v + v / 2): call -> S e^{-qT}, put -> K e^{-rT}; no RuntimeWarning.
- m3  S / K under- or overflowing float: the S -> 0 (or S -> inf) limits, no RuntimeWarning;
      values beyond the float range are NaN with a diagnostic (never inf).
- m6  input-policy nits: greeks= must be a bool, right=[] with empty inputs, black76 kink text,
      exp(-rT) / exp(-qT) overflow (r = -800) guarded.
"""
from __future__ import annotations

import math
import warnings
from decimal import Decimal, getcontext

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.models import black_scholes as bs
from dlab.tests._helpers import assert_close

PHI0 = 1.0 / math.sqrt(2.0 * math.pi)
FIELDS3 = bsm.ORDER_FIELDS[3]
EPS = np.finfo(float).eps


def _exact_x(S, K, T, r, q) -> Decimal:
    """ln(S/K) + (r - q) T of the float inputs in 60-digit decimal arithmetic (exact oracle)."""
    getcontext().prec = 60
    return (Decimal(float(S)) / Decimal(float(K))).ln() + \
        (Decimal(float(r)) - Decimal(float(q))) * Decimal(float(T))


def _no_runtime_warning(fn, *a, **kw):
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return fn(*a, **kw)


def _kink_table(S, K, T, r, q, right):
    """Closed-form sigma -> 0+ values AT the forward kink (half convention; bsm docstring)."""
    w = 1.0 if right == "call" else -1.0
    eq, er = math.exp(-q * T), math.exp(-r * T)
    return {"delta": 0.5 * w * eq, "vega": S * eq * math.sqrt(T) * PHI0,
            "theta": 0.5 * w * (q * S * eq - r * K * er), "rho": 0.5 * w * K * T * er,
            "epsilon": -0.5 * w * S * T * eq, "vanna": 0.5 * eq * PHI0 * math.sqrt(T)}


# --------------------------------------------------------------------------- M1

# Review repro: K = S e^{(r-q)T} rounded; exact x = -7.49e-18 (decimal / mpmath), float x =
# -3.5e-17, float gap = 0. Phase 1/2 code: call delta 0, gamma 0, vega 0, no warning; put delta
# -0.990, theta 3.960, rho -99.0 (a full side decided by rounding noise).
_S, _r, _q, _T = 100.0, 0.05, 0.01, 1.0
_K = _S * math.exp((_r - _q) * _T)


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("sigma", [0.0, 1e-13, 1e-12])
def test_m1_rounded_atm_forward_strike_is_a_kink(sigma, right):
    res = bsm.price(_S, _K, _T, _r, sigma, _q, right, greeks=True, order=2)
    g = res.greeks
    exp = _kink_table(_S, _K, _T, _r, _q, right)
    for name, val in exp.items():
        assert_close(getattr(g, name), val, rtol=1e-13, atol=1e-13, label=f"kink {right} {name}")
    assert math.isnan(g.gamma)
    assert any("forward-ATM" in m and "gamma" in m for m in res.diagnostics.get("warnings", []))
    # the live branch just above the threshold (independent code path) agrees: no jump
    live = bsm.greeks(_S, _K, _T, _r, 1e-9, _q, right, order=1)
    for name in ("delta", "vega", "theta", "rho", "epsilon"):
        assert_close(getattr(live, name), exp[name], rtol=1e-6, atol=1e-9,
                     label=f"live sigma=1e-9 {right} {name}")
    # reviewer's numbers
    assert_close(g.vega, 39.497, atol=5e-4, label="kink vega as quoted by the review (mpmath)")


def test_m1_no_side_decided_by_rounding_noise():
    """Reviewer experiment: 4000 strikes K = S e^{bT} built in floats. Every sigma = 0 cell is
    either a kink (half delta, gamma NaN) or gets the side of the EXACT x (decimal oracle); the
    kink band is narrow (|x_exact| tiny relative to the inputs). Before the fix 632 cells had the
    side opposite to the exact x."""
    rng = np.random.default_rng(3)
    n = 4000
    S = rng.uniform(10, 500, n)
    T = rng.uniform(0.01, 5, n)
    r = rng.uniform(-0.03, 0.1, n)
    q = rng.uniform(0, 0.06, n)
    K = S * np.exp((r - q) * T)
    g = _no_runtime_warning(bsm.greeks, S, K, T, r, 0.0, q, "call")
    eq = np.exp(-q * T)
    wrong, kinks, too_wide = 0, 0, 0
    for i in range(n):
        xe = _exact_x(S[i], K[i], T[i], r[i], q[i])
        if math.isnan(g.gamma[i]):
            kinks += 1
            assert g.delta[i] == pytest.approx(0.5 * eq[i], rel=1e-15)
            scale = abs(math.log(S[i] / K[i])) + abs((r[i] - q[i]) * T[i])
            too_wide += abs(float(xe)) > 64 * EPS * scale
        else:
            assert g.gamma[i] == 0.0
            want = eq[i] if xe > 0 else 0.0
            wrong += not (g.delta[i] == want)
    assert wrong == 0, f"{wrong} cells got a side opposite to the exact forward moneyness"
    assert too_wide == 0
    assert 0 < kinks < n


@pytest.mark.parametrize("right", ["call", "put"])
def test_m1_resolvable_cells_keep_their_side(right):
    """Off the band the side is the exact one: S = K with T ~ 1e-15 (x = (r - q) T exactly
    resolvable; ln(S/K) = 0), strikes 1e-13 away from the forward, b = 0 with S != K by 1 ulp."""
    w = 1.0 if right == "call" else -1.0
    cases = [(100.0, 100.0, 1e-15, 0.05, 0.02), (100.0, 100.0, 1e-15, 0.02, 0.05),
             (100.0, _K * (1 + 1e-13), 1.0, _r, _q), (100.0, _K * (1 - 1e-13), 1.0, _r, _q),
             (100.0, np.nextafter(100.0, 200.0), 1.0, 0.03, 0.03),
             (100.0, np.nextafter(100.0, 0.0), 1.0, 0.03, 0.03),
             (100.0, np.nextafter(100.0, 200.0), 0.0, 0.03, 0.05)]
    for S, K, T, r, q in cases:
        res = bsm.price(S, K, T, r, 0.0, q, right, greeks=True)
        xe = _exact_x(S, K, T, r, q)
        assert xe != 0
        ind = 1.0 if w * float(np.sign(float(xe))) > 0 else 0.0
        assert_close(res.greeks.delta, w * math.exp(-q * T) * ind, rtol=1e-15, atol=0.0,
                     label=f"side S={S} K={K!r} T={T}")
        assert res.greeks.gamma == 0.0 and res.greeks.vega == 0.0
        assert "warnings" not in res.diagnostics


def test_m1_exact_kinks_still_kinks():
    """True kinks stay kinks: S = K with r = q (any T), S = K at T = 0 with r = q, and the
    KINK_B cell (S e^{-qT} == K e^{-rT} exactly in floats, b != 0)."""
    for S, K, T, r, q in [(100.0, 100.0, 1.0, 0.03, 0.03), (100.0, 100.0, 0.0, 0.03, 0.03),
                          (90.0, 100.0, 1.0, -math.log(0.9), 0.0)]:
        g = bsm.greeks(S, K, T, r, 0.0, q)
        assert math.isnan(g.gamma)
        assert_close(g.delta, 0.5 * math.exp(-q * T), rtol=1e-15, label="half delta")


# --------------------------------------------------------------------------- m2 huge sigma

@pytest.mark.parametrize("sigma", [1e100, 1e160, 1e300])
def test_m2_huge_sigma_limits_without_warnings(sigma):
    """sigma -> inf: call -> S e^{-qT}, put -> K e^{-rT} (N(d1) -> 1, N(d2) -> 0); every phi(d1)
    Greek -> 0 (phi decays faster than any power of sigma); delta call -> e^{-qT}. Phase 1/2 code:
    call 4.877 at 1e160 (sigma^2 overflow), put -0.0, ultima NaN + RuntimeWarning at 1e100."""
    S, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.02
    for right, px, delta in (("call", S * math.exp(-q * T), math.exp(-q * T)),
                             ("put", K * math.exp(-r * T), 0.0)):
        res = _no_runtime_warning(bsm.price, S, K, T, r, sigma, q, right, greeks=True, order=3)
        assert_close(res.price, px, rtol=1e-14, label=f"{right} sigma={sigma} price")
        assert_close(res.greeks.delta, delta, rtol=1e-14, atol=1e-300, label="delta")
        for name in ("gamma", "vega", "vanna", "volga", "veta", "speed", "zomma", "color",
                     "ultima"):
            assert getattr(res.greeks, name) == 0.0, (right, name, getattr(res.greeks, name))
        assert np.isfinite(res.greeks.theta) and np.isfinite(res.greeks.charm)
        assert "warnings" not in res.diagnostics


# --------------------------------------------------------------------------- m3 S/K range

@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("S, K", [(5e-324, 100.0), (1e-200, 1e200), (1e-300, 1e10)])
def test_m3_spot_ratio_underflow_gives_zero_spot_limits(S, K, right):
    """S / K underflowing to 0 with S > 0: the values are the S -> 0 limits (the S = 0 row of the
    table: price (w(-K e_r))^+, delta -e_q 1[put], theta w(-r K e_r) 1[put], ...); before the fix
    gamma..ultima were NaN with RuntimeWarnings (log(0) = -inf, 0 * inf)."""
    T, r, q, sigma = 1.0, 0.05, 0.02, 0.2
    w = 1.0 if right == "call" else -1.0
    ind = 0.0 if right == "call" else 1.0
    er, eq = math.exp(-r * T), math.exp(-q * T)
    res = _no_runtime_warning(bsm.price, S, K, T, r, sigma, q, right, greeks=True, order=3)
    g = res.greeks
    exp = {"delta": w * eq * ind, "theta": w * (-r * K * er) * ind, "rho": w * K * T * er * ind,
           "charm": w * q * eq * ind}
    assert_close(res.price, (K * er - S * eq) * ind, rtol=1e-15, atol=1e-300, label="price")
    for name, val in exp.items():
        assert_close(getattr(g, name), val, rtol=1e-14, atol=1e-300, label=f"{right} {name}")
    for name in ("gamma", "vega", "vanna", "volga", "veta", "speed", "zomma", "color", "ultima",
                 "epsilon"):
        assert_close(getattr(g, name), 0.0, atol=1e-200, label=f"{right} {name} -> 0")


@pytest.mark.parametrize("right", ["call", "put"])
def test_m3_spot_ratio_overflow_gives_deep_itm_limits(right):
    """S / K overflowing (S = 1e300, K = 1e-10): call = S e_q - K e_r, delta e_q; put 0."""
    S, K, T, r, q, sigma = 1e300, 1e-10, 1.0, 0.05, 0.02, 0.2
    res = _no_runtime_warning(bsm.price, S, K, T, r, sigma, q, right, greeks=True, order=3)
    eq = math.exp(-q * T)
    if right == "call":
        assert_close(res.price, S * eq, rtol=1e-14, label="call price")
        assert_close(res.greeks.delta, eq, rtol=1e-15, label="call delta")
    else:
        assert res.price == 0.0 and res.greeks.delta == 0.0
    assert all(np.isfinite(getattr(res.greeks, f)) for f in FIELDS3)


@pytest.mark.parametrize("K", [100.0, 2e19])
def test_m3_values_beyond_float_range_are_nan_with_diagnostic(K):
    """S = 1e-300, sigma = 5, T = 50: the true speed (~ -1e597) is beyond the float range ->
    NaN plus a diagnostics warning, never -inf and no RuntimeWarning; the representable fields
    stay finite (gamma ~ 1e297 checked against a log-space closed form). K = 2e19 makes S / K a
    subnormal (5e-320, ~4 significant digits): ln S - ln K keeps d1 accurate."""
    S, T, r, q, sigma = 1e-300, 50.0, 0.05, 0.0, 5.0
    res = _no_runtime_warning(bsm.price, S, K, T, r, sigma, q, "call", greeks=True, order=3)
    g = res.greeks
    assert math.isnan(g.speed)
    assert any("float range" in m for m in res.diagnostics["warnings"])
    assert res.diagnostics["n_overflow"] == 1
    v = sigma * math.sqrt(T)
    d1 = (math.log(S) - math.log(K) + (r - q) * T) / v + 0.5 * v
    log_gamma = -q * T - 0.5 * d1 * d1 - math.log(S) - math.log(v) - 0.5 * math.log(2 * math.pi)
    assert_close(math.log(g.gamma), log_gamma, rtol=1e-13, label="log gamma")
    for f in FIELDS3:
        if f != "speed":
            assert np.isfinite(getattr(g, f)), f


@pytest.mark.parametrize("right", ["call", "put"])
def test_m6_discount_factor_overflow_is_nan_with_diagnostic(right):
    """r = -800 (e^{-rT} = e^{800} overflows): the cell is NaN with a diagnostic, not an inf put
    / NaN call with RuntimeWarnings; other cells of the same call are unaffected."""
    r = np.array([-800.0, 0.05])
    res = _no_runtime_warning(bsm.price, 100.0, 100.0, 1.0, r, 0.2, 0.0, right, greeks=True,
                              order=3)
    assert math.isnan(res.price[0]) and np.isfinite(res.price[1])
    for f in FIELDS3:
        assert math.isnan(getattr(res.greeks, f)[0]) and np.isfinite(getattr(res.greeks, f)[1])
    assert res.diagnostics["n_overflow"] == 1
    assert any("float range" in m for m in res.diagnostics["warnings"])
    px = _no_runtime_warning(bsm.price, 100.0, 100.0, 1.0, r, 0.0, 0.0, right)
    assert math.isnan(px.price[0]) and px.diagnostics["n_overflow"] == 1


# --------------------------------------------------------------------------- m6 nits

def test_m6_black76_kink_warning_text():
    """At the Black-76 forward kink rho = -T V (F fixed) and epsilon is None: the warning must
    not claim 'rho and epsilon use the half convention'."""
    res = bs.black76_price(100.0, 100.0, 1.0, 0.05, 0.0, greeks=True)
    msg = " ".join(res.diagnostics["warnings"])
    assert "epsilon" not in msg and "rho = -T V" in msg
    assert res.greeks.epsilon is None
    assert_close(res.greeks.delta, 0.5 * math.exp(-0.05), rtol=1e-15, label="F kink delta")
    spot = bsm.price(100.0, 100.0, 1.0, 0.05, 0.0, 0.05, greeks=True).diagnostics["warnings"][0]
    assert "rho and epsilon use the half convention" in spot


@pytest.mark.parametrize("bad", ["no", "", 1, 0, None, [True], 1.0])
def test_m6_greeks_flag_must_be_bool(bad):
    with pytest.raises(ValueError, match="greeks must be True or False"):
        bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=bad)
    with pytest.raises(ValueError, match="greeks must be True or False"):
        bsm.black76(100.0, 100.0, 1.0, 0.05, 0.2, greeks=bad)
    with pytest.raises(ValueError, match="greeks must be True or False"):
        bs.price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=bad)


@pytest.mark.parametrize("bad", ["yes", 1, None])
def test_m6_higher_order_flag_must_be_bool(bad):
    with pytest.raises(ValueError, match="higher_order must be True or False"):
        bs.price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=True, higher_order=bad)
    with pytest.raises(ValueError, match="higher_order must be True or False"):
        bs.black76_price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=True, higher_order=bad)


def test_m6_numpy_bool_greeks_flag_accepted():
    res = bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=np.True_)
    assert res.greeks is not None
    assert bsm.price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=np.False_).greeks is None


def test_m6_empty_rights_with_empty_inputs():
    """right=[] broadcasts with empty S like any other empty array (was a ValueError)."""
    res = bsm.price(np.array([]), 100.0, 1.0, 0.05, 0.2, right=[], greeks=True)
    assert res.price.shape == (0,) and res.greeks.delta.shape == (0,)
    res2 = bsm.price(np.array([]), 100.0, 1.0, 0.05, 0.2, right=np.array([], dtype=str))
    assert res2.price.shape == (0,)
    with pytest.raises(ValueError, match="right must be"):
        bsm.price(np.array([]), 100.0, 1.0, 0.05, 0.2, right=[1.0])
