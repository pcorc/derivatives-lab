"""Warrant fixed point at large dilution (review finding R4-01; Phase 5 contract decision C5, §9.1).

g(W) = W - lam BS(S + a W, K), a = m/n, lam = n/(n + m), has g'(W) = lam + kap (1 - N(d1)) ~ lam =
1/(1 + a) in the money. An absolute residual test |g| <= 1e-12 S therefore admits values up to
1e-12 S (1 + a) away from the root, and the call-form residual cannot be evaluated finer than ~eps W
(the leading-order W terms cancel), so
the old solver returned plausible-looking wrong values with code "ok" once m/n >~ 1e7 (m/n 1e11, S = K = 10:
7.6e-7 instead of 0.4877). Every accepted cell must now be within 1e-12 S of the root, whatever m/n is.

Independent oracle (scipy only, never dlab): the reviewer's u-form. With u = S + a W (equity per old share)
and put-call parity BS(u, K) = u - K e^{-rT} + put(u, K), the fixed point is H(u) = lam u - S + kap K e^{-rT}
- kap put(u, K) = 0, kap = m/(n + m), with H'(u) = lam + kap N(-d1) > 0, H(S) = -kap BS(S, K) <= 0 and
H(S (1 + a)) = kap (K e^{-rT} - put) >= 0 (exact algebra). brentq solves it to rtol 4 eps; W = lam BS(u, K).
Its absolute error is ~eps (S + K e^{-rT}) (the H terms are of that size and lam N(d1) / H'(u) <= 1), far
below
the 1e-12 S asserted here for these cells. Cross-check: as m/n -> inf with the call deep in the money at u,
W -> S - K e^{-rT} (lam a -> 1), the analytic limit.

Sources: review finding R4-01 (<scratch>/review_p5/R4-bounds-structural/p_warr2.py); ERRATA BS-02 (solve the
fixed point, never a damped iteration); Phase 5 interface contract §0.3 C5, §9.1, §9.3.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import ndtr

from dlab.structural.warrants import warrant_price
from dlab.tests._helpers import assert_close

_EPS = float(np.finfo(float).eps)


def _bs(u: float, K: float, T: float, r: float, s: float, right: str) -> float:
    """scipy-only Black-Scholes (q = 0), u > 0, s, T > 0."""
    sq = s * math.sqrt(T)
    d1 = (math.log(u / K) + (r + 0.5 * s * s) * T) / sq
    d2 = d1 - sq
    Kd = K * math.exp(-r * T)
    if right == "call":
        return float(u * ndtr(d1) - Kd * ndtr(d2))
    return float(Kd * ndtr(-d2) - u * ndtr(-d1))


def _u_oracle(S: float, K: float, T: float, r: float, s: float, a: float) -> float:
    """W by brentq on the u-form H(u) = lam u - S + kap K e^{-rT} - kap put(u, K) over [S, S (1 + a)]."""
    lam, kap = 1.0 / (1.0 + a), a / (1.0 + a)
    Kd = K * math.exp(-r * T)

    def H(u: float) -> float:
        return lam * u - S + kap * Kd - kap * _bs(u, K, T, r, s, "put")

    lo, hi = S, S * (1.0 + a)
    if H(lo) >= 0.0:                    # BS(S, K) = 0 to rounding: the root is u = S
        return lam * _bs(S, K, T, r, s, "call")
    u = brentq(H, lo, hi, xtol=1e-300, rtol=4.0 * _EPS, maxiter=2000)
    return lam * _bs(u, K, T, r, s, "call")


#: (S, K, T, r, sigma): ATM, ITM, OTM, long-dated high vol, short low vol, deep ITM, OTM high vol, r < 0
CELLS = ((10.0, 10.0, 1.0, 0.05, 0.3), (20.0, 10.0, 1.0, 0.05, 0.3), (5.0, 10.0, 1.0, 0.05, 0.3),
         (10.0, 10.0, 30.0, 0.05, 2.0), (9.5, 10.0, 0.01, -0.02, 0.01), (100.0, 10.0, 1.0, 0.05, 0.3),
         (1.0, 10.0, 30.0, -0.02, 2.0), (10.0, 10.0, 1.0, -0.02, 0.3))
RATIOS = (1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12)


def test_oracle_self_check():
    """The u-form oracle reproduces the contract's BS-13 golden (m/n 3, S = K = 10: 0.815553) and the
    deep-ITM / large-m/n limit S - K e^{-rT} (contract §9.3 rows; analytic)."""
    assert_close(_u_oracle(10.0, 10.0, 1.0, 0.05, 0.3, 3.0), 0.815553, atol=5e-7, label="BS-13")
    assert_close(_u_oracle(20.0, 10.0, 1.0, 0.05, 0.3, 20.0), 20.0 - 10.0 * math.exp(-0.05), rtol=1e-12,
                 label="deep ITM")
    assert_close(_u_oracle(10.0, 10.0, 1.0, 0.05, 0.3, 1e11), 10.0 - 10.0 * math.exp(-0.05), rtol=1e-12,
                 label="m/n 1e11 limit")


@pytest.mark.parametrize("a", RATIOS)
def test_large_dilution_is_accurate_or_refused(a):
    """Regression R4-01: at m/n 1e6 ... 1e12 every cell is coded "ok" and within 1e-12 S of the u-form
    root (absolute, NOT 1e-12 S (1 + m/n)), with the contract's residual test still met. Before the fix the
    ATM cell was off by 1.1e-9 relative at m/n 1e7 and by 100% at m/n 1e11, all coded "ok"."""
    S = np.array([c[0] for c in CELLS])
    K = np.array([c[1] for c in CELLS])
    T = np.array([c[2] for c in CELLS])
    r = np.array([c[3] for c in CELLS])
    s = np.array([c[4] for c in CELLS])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = warrant_price(S, K, T, r, s, n_shares=1.0, n_warrants=a)
    ref = np.array([_u_oracle(*c, a) for c in CELLS])
    assert np.all(np.asarray(res.diagnostics["codes"]) == "ok"), res.diagnostics["codes"]
    assert_close(res.price / S, ref / S, atol=1e-12, label=f"m/n {a:g} vs u-form oracle (per unit S)")
    assert np.all(res.residual <= 1e-12 * S)


def test_reviewer_cells():
    """The two cells of finding R4-01: m/n 1e11, S = K = 10, T 1, r 5%, sigma 30% -> 0.48770575499286 = the
    analytic limit S - K e^{-rT} (was 7.5977e-07, code "ok"); m/n 1e12, T 30, sigma 2 -> 9.99257509652 (was
    8.9708, code "ok"; printed value from the reviewer's u-form, re-derived in-test)."""
    w = warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=1e11)
    assert w.diagnostics["codes"] == "ok"
    assert_close(w.price, 10.0 - 10.0 * math.exp(-0.05), rtol=1e-12, label="m/n 1e11 limit")
    w = warrant_price(10.0, 10.0, 30.0, 0.05, 2.0, n_shares=1.0, n_warrants=1e12)
    ref = _u_oracle(10.0, 10.0, 30.0, 0.05, 2.0, 1e12)
    assert_close(ref, 9.99257509652, atol=1e-10, label="oracle vs printed")
    assert w.diagnostics["codes"] == "ok"
    assert_close(w.price, ref, atol=1e-12 * 10.0, label="m/n 1e12, T 30, sigma 2")


def test_rounding_floor_cells_are_counted_and_warned():
    """Where K e^{-rT} is astronomically above S with huge m/n and sigma sqrt(T), neither residual form can
    be evaluated to 1e-12 S: the cell is accepted at the rounding floor, counted and warned. Analytic value
    (independent of dlab): S 1e-3, K 10, T 750, r -5%, sigma 10, m/n 1e14 has log N(-d1), log N(d2) < -700
    for every x in [S, S (1 + m/n)] (checked here with scipy), so BS(x, K) = x to float precision and the
    fixed point W = lam (S + a W) gives W = S."""
    from scipy.special import log_ndtr
    S, K, T, r, s, a = 1e-3, 10.0, 750.0, -0.05, 10.0, 1e14
    sq = s * math.sqrt(T)
    for x in (S, S * (1.0 + a)):
        d1 = (math.log(x / K) + (r + 0.5 * s * s) * T) / sq
        assert log_ndtr(-d1) < -700.0 and log_ndtr(d1 - sq) < -700.0
    w = warrant_price(S, K, T, r, s, n_shares=1.0, n_warrants=a)
    assert w.diagnostics["codes"] == "ok"
    assert_close(w.price, S, rtol=1e-12, label="W = S")
    assert w.diagnostics["n_rounding_floor"] == 1
    assert any("rounding floor" in t for t in w.diagnostics["warnings"])
    ordinary = warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, n_shares=1.0, n_warrants=1e11)
    assert ordinary.diagnostics["n_rounding_floor"] == 0 and not ordinary.diagnostics["warnings"]


def test_no_plausible_wrong_value_on_a_random_grid():
    """Property (AGENTS 'no plausible-looking wrong number'): 400 seeded cells with m/n log-uniform on
    [1e-3, 1e14], S/K on [0.2, 5], sigma on [0.05, 2], T on [0.05, 30], r on [-3%, 8%]: every cell is either
    "ok" and within 1e-12 S of the u-form root, or NaN with a failure code (none is expected here)."""
    rng = np.random.default_rng(20261124)
    n = 400
    a = 10.0 ** rng.uniform(-3.0, 14.0, n)
    S = 10.0 * np.exp(rng.uniform(math.log(0.2), math.log(5.0), n))
    s = rng.uniform(0.05, 2.0, n)
    T = rng.uniform(0.05, 30.0, n)
    r = rng.uniform(-0.03, 0.08, n)
    bad = []
    for i in range(n):
        res = warrant_price(S[i], 10.0, T[i], r[i], s[i], n_shares=1.0, n_warrants=a[i])
        code = res.diagnostics["codes"]
        if code != "ok":
            assert math.isnan(res.price), (i, code)
            bad.append((i, code))
            continue
        ref = _u_oracle(S[i], 10.0, T[i], r[i], s[i], a[i])
        err = abs(res.price - ref)
        assert err <= 1e-12 * S[i], (S[i], T[i], r[i], s[i], a[i], res.price, ref, err / S[i])
        assert res.residual <= 1e-12 * S[i]
    assert not bad, bad
