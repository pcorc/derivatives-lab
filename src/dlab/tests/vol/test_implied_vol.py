"""Vectorized implied volatility: acceptance, near-bound rule, reason codes, speed (plan Phase 1).

Defects reproduced first (they failed against the pre-Phase-1 ``vol/implied.py``):
- scalar-only S/T/r/q and a per-element Python ``brentq`` (~2 ms/option on the dev machine);
- prices within 1e-12 of the lower bound snapped to sigma = 0 (ERRATA BS-10);
- T < 0 silently returned NaN instead of raising (input policy, docs/conventions.md §5);
- no ``return_info`` reason codes (docs/conventions.md §5, plan "IV failure" decision).

Defects found by the Phase 1 review of the rewrite (each has a test that failed on it first):
- the normalized Black price cancelled for d1 < 0 near the money at small total vol
  (sigma error up to ~1e4 x eps*price/vega);
- an open (hi = inf) Newton bracket declared overflow at s > 25 without evaluating g at s = 50;
- an overflowing discount factor (|rT| > ~709) returned a value labelled ``ok``;
- one-element array input returned shape (1,) instead of a float (the pre-Phase-1 rule, kept
  until the Phase 2 owner decision on a unified return-shape rule);
- ``tol`` / ``max_iter`` accepted 1.0, inf and True.

Golden values come from an independent Black-Scholes oracle written here with ``math.erfc``
(no scipy, no dlab code), or, where double precision cannot produce them, from 60-digit mpmath
computations done offline and pasted in as literals (each block says how they were made). In-the-money oracle prices are built as forward intrinsic plus the
out-of-the-money price (put-call parity, an exact identity): the textbook form
A N(d1) - B N(d2) loses ~eps*max(A, B) to cancellation, which near the vega threshold would
move sigma by ~1e-10 and make the 1e-10 round-trip test measure the oracle, not the solver.
"""
from __future__ import annotations

import itertools
import math
import time
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import BASE_SEED, assert_close
from dlab.vol import REASON_CODES, implied_vol
from dlab.vol import implied as _implied

S0 = 100.0
_SQRT2 = math.sqrt(2.0)
_EPS = float(np.finfo(float).eps)


# ---------------------------------------------------------------------------
# independent oracle (scalar, math.erfc only)
# ---------------------------------------------------------------------------

def _ncdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT2)


def _bs_oracle(S, K, T, r, sigma, q, right):
    """Return (price, vega per 1.00 sigma). sigma = 0 / T = 0 give the limits."""
    A, B = S * math.exp(-q * T), K * math.exp(-r * T)
    if T == 0.0:
        return (max(S - K, 0.0) if right == "call" else max(K - S, 0.0)), 0.0
    if sigma == 0.0:
        return (max(A - B, 0.0) if right == "call" else max(B - A, 0.0)), 0.0
    v = sigma * math.sqrt(T)
    d1 = (math.log(A / B) + 0.5 * v * v) / v
    d2 = d1 - v
    otm_call = A * _ncdf(d1) - B * _ncdf(d2)  # accurate when A <= B
    otm_put = B * _ncdf(-d2) - A * _ncdf(-d1)  # accurate when A >= B
    if right == "call":
        px = otm_call if A <= B else (A - B) + otm_put
    else:
        px = otm_put if A >= B else (B - A) + otm_call
    vega = A * math.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi) * math.sqrt(T)
    return px, vega


def _conditioning_bound(S, K, T, r, q, sigma, p, vega):
    """eps x (sensitivity of sigma to the unavoidable roundings) for an OUT-of-the-money price p.

    Three roundings no double-precision solver avoids: the price itself (eps p); the log-space
    target ln beta = ln(p / sqrt(AB)), whose absolute rounding eps |ln beta| is a relative price
    error (for deep OTM |ln beta| ~ h^2/2 and this equals the rounding of the log-moneyness);
    and the log-moneyness x = ln(S/K) + (r - q)T, whose two terms each round at eps x their size
    (dp/dx = sqrt(AB)(e^{x/2} N(d1) + e^{-x/2} N(d2))/2 at x = -|x|). Over 36,000 random
    mpmath-priced cells the fixed solver stays within 4.9x this bound.
    """
    A, B = S * math.exp(-q * T), K * math.exp(-r * T)
    ln_sk = math.log(S) - math.log(K)
    x = -abs(ln_sk + (r - q) * T)
    v = sigma * math.sqrt(T)
    d1 = x / v + 0.5 * v
    dpdx = 0.5 * math.sqrt(A * B) * (math.exp(0.5 * x) * _ncdf(d1) + math.exp(-0.5 * x) * _ncdf(d1 - v))
    ln_beta = abs(math.log(p) - 0.5 * (math.log(A) + math.log(B)))
    return _EPS * ((1.0 + ln_beta) * p + dpdx * (abs(ln_sk) + abs((r - q) * T))) / vega


def _oracle_vec(S, K, T, r, sigma, q, right):
    S, K, T, r, sigma, q, right = np.broadcast_arrays(S, K, T, r, sigma, q, np.asarray(right))
    out = [_bs_oracle(float(a), float(b), float(c), float(d), float(e), float(f), str(g))
           for a, b, c, d, e, f, g in zip(S.ravel(), K.ravel(), T.ravel(), r.ravel(),
                                          sigma.ravel(), q.ravel(), right.ravel())]
    px = np.array([o[0] for o in out]).reshape(S.shape)
    vg = np.array([o[1] for o in out]).reshape(S.shape)
    return px, vg


def _acceptance_grid():
    """Plan acceptance grid: S/K x T x sigma x r x q x right (720 cells)."""
    rows = list(itertools.product([0.5, 0.8, 1.0, 1.25, 2.0], [1 / 365, 0.25, 1.0, 3.0],
                                  [0.05, 0.4, 1.5], [-0.01, 0.0, 0.05], [0.0, 0.03],
                                  ["call", "put"]))
    m, T, sig, r, q, right = (np.array(c) for c in zip(*rows))
    S = np.full(m.shape, S0)
    K = S0 / m.astype(float)
    return S, K, T.astype(float), r.astype(float), sig.astype(float), q.astype(float), right


def _round_trip_tol(S, K, T, r, q, vega):
    """Per-cell sigma tolerance: 1e-10, or 2 eps max(A, B) / vega where the rounding of the forward intrinsic alone
    exceeds it (4 in-the-money cells with vega ~ 1e-6 S; measured error <= 0.71 eps max(A, B) / vega there)."""
    big = np.maximum(S * np.exp(-q * T), K * np.exp(-r * T))
    return np.maximum(1e-10, 2.0 * _EPS * big / vega)


# ---------------------------------------------------------------------------
# acceptance: round trips on the plan grid (array S, T, r, q, right)
# ---------------------------------------------------------------------------

@pytest.mark.crossval
def test_sigma_round_trip_where_vega_is_material_on_acceptance_grid():
    """sigma round trip <= 1e-10 wherever vega > 1e-6*S (plan §4 acceptance; ERRATA BS-10), up to the rounding
    of an in-the-money price (``_round_trip_tol``)."""
    S, K, T, r, sig, q, right = _acceptance_grid()
    px, vega = _oracle_vec(S, K, T, r, sig, q, right)
    iv = implied_vol(px, S, K, T, r, q, right)
    assert iv.shape == px.shape
    well = vega > 1e-6 * S
    assert well.sum() == 500  # the grid has 500 well-conditioned cells (counted independently)
    tol = _round_trip_tol(S[well], K[well], T[well], r[well], q[well], vega[well])
    assert np.sum(tol > 1e-10) == 4 and tol.max() < 5e-10
    assert_close((iv[well] - sig[well]) / tol, 0.0, atol=1.0, label="sigma round trip / tol (vega > 1e-6 S)")


@pytest.mark.crossval
def test_price_round_trip_where_vega_is_negligible_on_acceptance_grid():
    """|BS(sigma_hat) - p| <= 1e-12*S where vega <= 1e-6*S, never NaN in the band (ERRATA BS-10)."""
    S, K, T, r, sig, q, right = _acceptance_grid()
    px, vega = _oracle_vec(S, K, T, r, sig, q, right)
    iv, info = implied_vol(px, S, K, T, r, q, right, return_info=True)
    flat = vega <= 1e-6 * S
    assert flat.sum() == 220
    assert not np.any(np.isnan(iv)), "every grid price lies inside the no-arbitrage band"
    repriced, _ = _oracle_vec(S[flat], K[flat], T[flat], r[flat], iv[flat], q[flat], right[flat])
    assert_close(repriced, px[flat], atol=1e-12 * S0, label="price round trip (vega <= 1e-6 S)")
    assert set(np.unique(info["code"][flat])) <= {"low_vega", "at_lower_bound"}
    assert set(np.unique(info["code"][~flat])) == {"ok"}


def test_scalar_loop_and_vectorized_call_agree():
    """The legacy scalar-loop usage (Merton/Heston smile tests) returns floats equal to the vector call."""
    S, K, T, r, sig, q, right = _acceptance_grid()
    sel = slice(0, 720, 37)
    px, _ = _oracle_vec(S[sel], K[sel], T[sel], r[sel], sig[sel], q[sel], right[sel])
    vec = implied_vol(px, S[sel], K[sel], T[sel], r[sel], q[sel], right[sel])
    loop = [implied_vol(float(p), float(s), float(k), float(t), float(rr), float(qq), str(w))
            for p, s, k, t, rr, qq, w in zip(px, S[sel], K[sel], T[sel], r[sel], q[sel], right[sel])]
    assert all(isinstance(v, float) for v in loop)
    assert_close(np.array(loop), vec, atol=1e-14, rtol=1e-14, label="scalar loop vs vector")


# ---------------------------------------------------------------------------
# near-bound rule (ERRATA BS-10)
# ---------------------------------------------------------------------------

def test_tiny_otm_price_is_solved_not_snapped_to_zero():
    """BS-10: a positive OTM price < 1e-12 must not return sigma = 0; it is solved and flagged low_vega."""
    S, K, T, r, q, sig = 100.0, 125.0, 1 / 365, 0.03, 0.0, 0.4
    px, vega = _bs_oracle(S, K, T, r, sig, q, "call")
    assert 0.0 < px < 1e-12 and vega < 1e-6 * S  # the regime the old code snapped to 0
    iv = implied_vol(px, S, K, T, r, q, "call")
    # log-space Newton keeps relative accuracy: d ln p / d ln sigma ~ d1^2 ~ 100 here
    assert_close(iv, sig, rtol=1e-9, label="tiny OTM price -> sigma")
    _, info = implied_vol(px, S, K, T, r, q, "call", return_info=True)
    assert info["code"] == "low_vega"


def test_price_exactly_at_lower_bound_returns_zero_with_code():
    """A price exactly at the lower bound returns 0 with code 'at_lower_bound' (OTM: p = 0; ITM: p = A - B)."""
    S, T, r, q = 100.0, 0.5, 0.05, 0.02
    A, B = S * math.exp(-q * T), 80.0 * math.exp(-r * T)
    iv, info = implied_vol(np.array([0.0, A - B, 0.0]), S, np.array([130.0, 80.0, 80.0]), T, r, q,
                           np.array(["call", "call", "put"]), return_info=True)
    assert_close(iv, [0.0, 0.0, 0.0], atol=1e-15, label="sigma at bound")
    assert list(info["code"]) == ["at_lower_bound"] * 3


def test_price_inside_old_snap_window_is_solved():
    """BS-10 guard: the old solver returned sigma = 0 for any price within 1e-12 of the lower bound.
    A positive OTM price of 5e-13 (inside that window: the pre-Phase-1 code returned 0.0) must be
    solved, reprice to itself, and be flagged low_vega."""
    S, K, T, r, p = 100.0, 130.0, 0.25, 0.01, 5e-13
    iv, info = implied_vol(p, S, K, T, r, 0.0, "call", return_info=True)
    assert iv > 0.0
    px, vega = _bs_oracle(S, K, T, r, iv, 0.0, "call")
    assert vega <= 1e-6 * S  # the regime the snap hit; the oracle loses ~200 eps here (rtol 1e-9 covers it)
    assert_close(px, p, rtol=1e-9, label="price round trip inside the old snap window")
    assert info["code"] == "low_vega"


# ---------------------------------------------------------------------------
# no-arbitrage band (ERRATA MS-12) and reason codes
# ---------------------------------------------------------------------------

def test_outside_band_is_nan_with_reason_codes():
    """NaN plus the right code below the lower bound and at/above the upper bound, per right (MS-12)."""
    S, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.02
    A, B = S * math.exp(-q * T), K * math.exp(-r * T)
    prices = np.array([A - B - 0.5, A, A + 1.0, B, B + 1.0, -1e-3])
    rights = np.array(["call", "call", "call", "put", "put", "put"])
    iv, info = implied_vol(prices, S, K, T, r, q, rights, return_info=True)
    assert np.all(np.isnan(iv))
    assert list(info["code"]) == ["below_lower_bound", "above_upper_bound", "above_upper_bound",
                                  "above_upper_bound", "above_upper_bound", "below_lower_bound"]


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("cell", [(100.0, 100.0, 1.0, 0.05, 0.02), (80.0, 120.0, 0.5, 0.03, 0.01),
                                  (150.0, 60.0, 2.0, 0.01, 0.0)], ids=lambda c: f"S{c[0]:g}-K{c[1]:g}")
def test_price_within_rounding_of_the_upper_bound_is_nan(cell, right):
    """A price 0, 1 or 2 ulps below S e^{-qT} (call) / K e^{-rT} (put) is the bound up to the rounding of the
    exponential (1 ulp between math.exp and np.exp on AVX-512): NaN, not the meaningless root s ~ 16. A price
    64 eps below the bound is inside the band: still solved, and reproduced."""
    S, K, T, r, q = cell
    up = S * math.exp(-q * T) if right == "call" else K * math.exp(-r * T)
    one = np.nextafter(up, 0.0)
    iv, info = implied_vol(np.array([up, one, np.nextafter(one, 0.0)]), S, K, T, r, q, right, return_info=True)
    assert np.all(np.isnan(iv)), iv
    assert list(info["code"]) == ["above_upper_bound"] * 3
    inside = up * (1.0 - 64.0 * _EPS)
    iv, info = implied_vol(inside, S, K, T, r, q, right, return_info=True)
    assert info["code"] == "low_vega" and 10.0 < iv * math.sqrt(T) < 25.0
    assert_close(_bs_oracle(S, K, T, r, iv, q, right)[0], inside, atol=1e-12 * S, label="reprice near the bound")


def test_deep_itm_put_above_spot_is_inside_put_band():
    """MS-12: the put upper bound is K e^{-rT}, so a put worth more than S e^{-qT} is still solvable."""
    S, K, T, r, q, sig = 40.0, 100.0, 1.0, 0.05, 0.0, 0.3
    px, _ = _bs_oracle(S, K, T, r, sig, q, "put")
    assert px > S * math.exp(-q * T)
    assert_close(implied_vol(px, S, K, T, r, q, "put"), sig, atol=1e-10, label="deep ITM put")


def test_expired_and_nan_inputs_have_codes():
    """T = 0 -> NaN 'expired'; NaN in any input -> NaN 'nan_input' (missing data stays visible)."""
    iv, info = implied_vol(np.array([5.0, np.nan, 5.0, 5.0]), np.array([100.0, 100.0, np.nan, 100.0]),
                           100.0, np.array([0.0, 1.0, 1.0, 1.0]), np.array([0.0, 0.0, 0.0, np.nan]),
                           return_info=True)
    assert np.all(np.isnan(iv))
    assert list(info["code"]) == ["expired", "nan_input", "nan_input", "nan_input"]


@pytest.mark.parametrize("kw,msg", [(dict(T=-0.1), "time to expiry T"), (dict(S=-1.0), "spot S"),
                                    (dict(K=0.0), "strike K"), (dict(K=-5.0), "strike K")])
def test_invalid_domain_raises(kw, msg):
    """Input policy (conventions §5): ValueError for T < 0 (old code returned NaN), S < 0, K <= 0."""
    args = dict(S=100.0, K=100.0, T=1.0)
    args.update(kw)
    with pytest.raises(ValueError, match=msg):
        implied_vol(5.0, args["S"], args["K"], args["T"], 0.01)


def test_invalid_right_raises_for_string_and_array():
    with pytest.raises(ValueError, match="right must be 'call' or 'put'"):
        implied_vol(5.0, 100.0, 100.0, 1.0, 0.01, 0.0, "straddle")
    with pytest.raises(ValueError, match="right must be 'call' or 'put'"):
        implied_vol(np.array([5.0, 5.0]), 100.0, 100.0, 1.0, 0.01, 0.0, np.array(["call", "Put"]))
    with pytest.raises(ValueError, match="right must be"):
        implied_vol(np.array([5.0, 5.0]), 100.0, 100.0, 1.0, 0.01, 0.0, np.array([1, 0]))


def test_discount_factor_overflow_returns_nan_with_code():
    """|rT| or |qT| beyond ~709 overflows S e^{-qT} or K e^{-rT}. The pre-fix code returned
    sigma = 0.7071 labelled 'ok' for the call (true sigma 1.3638, mpmath bisection) and 0.0
    labelled 'at_lower_bound' for the put (true lower bound ~100 e^1000). It must be NaN with the
    'overflow' code, and must not warn."""
    assert "overflow" in REASON_CODES
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        iv, info = implied_vol(np.array([5.0, 5.0, 5.0, 5.0]), 100.0, 100.0, 1000.0,
                               np.array([-1.0, -1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0, -1.0]),
                               np.array(["call", "put", "call", "put"]), return_info=True)
    assert np.all(np.isnan(iv))
    assert list(info["code"]) == ["overflow"] * 4
    assert np.all(np.isnan(info["vega"])) and np.all(np.isnan(info["price_residual"]))


def test_info_structure_for_scalar_and_array_inputs():
    """return_info gives per-element codes, iteration counts, method, vega and price residual."""
    px, vega = _bs_oracle(100.0, 105.0, 0.5, 0.02, 0.25, 0.01, "call")
    iv, info = implied_vol(px, 100.0, 105.0, 0.5, 0.02, 0.01, "call", return_info=True)
    assert isinstance(iv, float)
    assert info["code"] == "ok" and isinstance(info["code"], str)
    assert isinstance(info["iterations"], int) and 1 <= info["iterations"] <= 10
    assert info["method"] == "newton"
    assert_close(info["vega"], vega, rtol=1e-10, label="info vega (per 1.00 sigma)")
    assert abs(info["price_residual"]) <= 1e-12 * 100.0
    iv2, info2 = implied_vol(np.array([px, px]), 100.0, 105.0, 0.5, 0.02, 0.01, return_info=True)
    assert iv2.shape == (2,) and info2["code"].shape == (2,) and info2["iterations"].dtype.kind == "i"


# ---------------------------------------------------------------------------
# broadcasting
# ---------------------------------------------------------------------------

def test_array_S_T_r_q_broadcast_against_strikes():
    """Old code: float(T) on an array raised TypeError. Now (n,1) x (m,) broadcasts to (n, m)."""
    rng = np.random.default_rng(BASE_SEED)
    S = rng.uniform(85.0, 120.0, size=(6, 1))
    T = rng.uniform(0.25, 2.0, size=(6, 1))
    r = rng.uniform(-0.01, 0.06, size=(6, 1))
    q = rng.uniform(0.0, 0.04, size=(6, 1))
    K = np.array([80.0, 95.0, 100.0, 110.0, 125.0])
    sig = rng.uniform(0.1, 0.6, size=(6, 5))
    px, vega = _oracle_vec(S, K, T, r, sig, q, "put")
    iv = implied_vol(px, S, K, T, r, q, "put")
    assert iv.shape == (6, 5)
    assert np.all(vega > 1e-6 * S)
    assert_close(iv, sig, atol=1e-10, label="broadcast round trip")


def test_single_element_input_collapses_to_float_as_before_phase1():
    """Return-shape rule kept from the pre-Phase-1 code (``out if out.size > 1 else float(...)``)
    until the Phase 2 owner decision on one library-wide rule (docs/conventions.md §5): any
    one-element result is a Python float, info entries included; two or more elements stay an
    ndarray of the broadcast shape. (The Phase 1 rewrite returned shape (1,), which broke
    ``float(...)``-style callers on numpy 2.5.)"""
    px, _ = _bs_oracle(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, "call")
    for p in (px, np.float64(px), np.array(px), np.array([px]), np.array([[px]]), [px]):
        out = implied_vol(p, 100.0, 100.0, 1.0, 0.0)
        assert type(out) is float, type(p)
        assert_close(out, 0.2, atol=1e-12, label="one-element round trip")
    out, info = implied_vol(np.array([px]), np.array([100.0]), 100.0, 1.0, 0.0, return_info=True)
    assert type(out) is float
    assert info["code"] == "ok" and type(info["code"]) is str
    assert type(info["iterations"]) is int and type(info["method"]) is str
    assert type(info["vega"]) is float and type(info["price_residual"]) is float
    two = implied_vol(np.array([px, px]), 100.0, 100.0, 1.0, 0.0)
    assert isinstance(two, np.ndarray) and two.shape == (2,)
    col = implied_vol(np.array([[px], [px]]), 100.0, 100.0, 1.0, 0.0)
    assert isinstance(col, np.ndarray) and col.shape == (2, 1)
    empty = implied_vol(np.array([]), 100.0, 100.0, 1.0, 0.0)
    assert isinstance(empty, np.ndarray) and empty.shape == (0,)


# ---------------------------------------------------------------------------
# solver internals: safeguard / fallback path
# ---------------------------------------------------------------------------

def test_brent_fallback_recovers_when_newton_budget_exhausted():
    """With max_iter=1 the vectorized Newton cannot finish; the scalar Brent fallback must."""
    S, K, T, r, sig, q, right = _acceptance_grid()
    px, vega = _oracle_vec(S, K, T, r, sig, q, right)
    well = vega > 1e-6 * S
    iv, info = implied_vol(px, S, K, T, r, q, right, return_info=True, max_iter=1)
    assert np.any(info["method"] == "brent")
    tol = _round_trip_tol(S[well], K[well], T[well], r[well], q[well], vega[well])
    assert_close((iv[well] - sig[well]) / tol, 0.0, atol=1.0, label="fallback sigma round trip / tol")


@pytest.mark.crossval
def test_wide_random_inputs_meet_conditioning_bound():
    """Off-grid property check (4,000 random cells, sigma*sqrt(T) <= 6): no NaN inside the band;
    sigma error <= 1e-10 + 16 eps * price / vega (input-rounding conditioning; ITM prices near
    the vega threshold sit at this bound); price round trip <= 1e-12 S where vega <= 1e-6 S."""
    rng = np.random.default_rng(BASE_SEED + 2)
    n = 4000
    S = rng.uniform(1.0, 1000.0, n)
    K = S / np.exp(rng.uniform(-2.0, 2.0, n))
    T = np.exp(rng.uniform(np.log(1 / 365 / 24), np.log(10.0), n))
    r = rng.uniform(-0.05, 0.15, n)
    q = rng.uniform(0.0, 0.10, n)
    sig = np.minimum(np.exp(rng.uniform(np.log(0.005), np.log(2.0), n)), 6.0 / np.sqrt(T))
    right = np.where(rng.random(n) < 0.5, "call", "put")
    px, vega = _oracle_vec(S, K, T, r, sig, q, right)
    iv, info = implied_vol(px, S, K, T, r, q, right, return_info=True)
    neg = px < 0.0  # the oracle can round a subnormal OTM price below zero
    assert np.all(info["code"][neg] == "below_lower_bound")
    assert not np.any(np.isnan(iv[~neg]))
    well = ~neg & (vega > 1e-6 * S)
    bound = 1e-10 + 16.0 * np.finfo(float).eps * px[well] / vega[well]
    err = np.abs(iv[well] - sig[well])
    assert np.all(err <= bound), f"worst err/bound = {np.max(err / bound):.2f}"
    flat = ~neg & ~well
    rp, _ = _oracle_vec(S[flat], K[flat], T[flat], r[flat], iv[flat], q[flat], right[flat])
    assert_close((rp - px[flat]) / S[flat], 0.0, atol=1e-12, label="wide price round trip / S (low vega)")


@pytest.mark.parametrize("tol", [0.0, -1e-12, 1.0, 1e-3, math.inf, math.nan, "abc", "1e-6", None,
                                 True, [1e-6]])
def test_tol_is_validated(tol):
    """tol is a relative tolerance on sigma: finite and in (0, 1e-4]. The pre-fix code accepted
    tol=1.0 / inf and returned a one-step answer labelled 'ok'."""
    with pytest.raises(ValueError, match="tol must be"):
        implied_vol(5.0, 100.0, 100.0, 1.0, 0.0, tol=tol)


@pytest.mark.parametrize("max_iter", [0, -3, True, False, 2.5, "10", None])
def test_max_iter_is_validated(max_iter):
    """max_iter is an integer >= 1; a bool is not an integer here (the pre-fix code took True as 1)."""
    with pytest.raises(ValueError, match="max_iter must be"):
        implied_vol(5.0, 100.0, 100.0, 1.0, 0.0, max_iter=max_iter)


def test_valid_tol_and_max_iter_forms_are_accepted():
    px, _ = _bs_oracle(100.0, 100.0, 1.0, 0.0, 0.2, 0.0, "call")
    for kw in (dict(tol=1e-4), dict(tol=np.float32(1e-6)), dict(tol=np.array(1e-9)),
               dict(max_iter=np.int64(5)), dict(max_iter=1)):
        assert_close(implied_vol(px, 100.0, 100.0, 1.0, 0.0, **kw), 0.2, atol=1e-8, label=str(kw))


# ---------------------------------------------------------------------------
# accuracy where the normalized Black price used to cancel (Phase 1 review, finding 1)
# ---------------------------------------------------------------------------

# ln b(x, s) for b = e^{x/2} N(x/s + s/2) - e^{-x/2} N(x/s - s/2), from 60-digit mpmath (ncdf, exp,
# log at the exact double inputs, rounded once). The first four sit in the d1 < 0, small-s
# region where the pre-fix erfcx difference lost ~eps/s (errors of 50, 35, 260457 and 31 units
# of eps*max(1, |ln b|)); the others guard the neighbouring branches.
_LNB_GOLDEN = [
    (-1.37e-4, 5.23e-3, -6.2053106757829655),
    (-1e-5, 1e-3, -7.839255565121236),
    (-2.08e-9, 2.53e-7, -16.119138114557842),
    (-1e-6, 1e-3, -7.827947453470733),
    (-1e-7, 2e-5, -11.744990526968298),
    (-0.05, 0.01, -21.349483053153858),
    (-1.5, 0.1, -121.15199499724876),
    (-2.0, 0.05, -811.2946127412473),
    (-0.3, 0.6, -2.154219679813116),
]


def test_normalized_black_matches_mpmath_at_small_total_vol():
    """ln b is accurate to a few eps*max(1, |ln b|) in the d1 < 0, small-s region (Jaeckel's
    small-t expansion) and in the neighbouring erfcx / erf branches."""
    x = np.array([g[0] for g in _LNB_GOLDEN])
    s = np.array([g[1] for g in _LNB_GOLDEN])
    ref = np.array([g[2] for g in _LNB_GOLDEN])
    lnb, dlnb = _implied._log_b(x, s)
    err_in_eps = np.abs(lnb - ref) / (_EPS * np.maximum(1.0, np.abs(ref)))
    assert_close(err_in_eps, 0.0, atol=4.0, label="ln b vs mpmath, in units of eps*max(1,|ln b|)")
    assert np.all(np.isfinite(dlnb) & (dlnb > 0.0))


# OTM cells near the money at small total vol s = sigma sqrt(T) (time value = price, no intrinsic
# to subtract). Made offline with 60-digit mpmath: price p = A N(d1) - B N(d2) (call) /
# B N(-d2) - A N(-d1) (put) at the generating sigma, rounded to double; sigma* = the mpmath root
# of BS(sigma) = p for that double p (rounded); vega = A phi(d1) sqrt(T) at sigma*. Pre-fix sigma
# errors, in units of eps*p/vega: 710, 577, 1704, 12644, 358, 136, 72325 (14x to ~10,000x the
# _conditioning_bound below; after the fix all are <= 0.8x it).
_ATM_SMALL_S_GOLDEN = [  # S, K, T, r, q, right, p, sigma*, vega
    (100.0, 100.0, 1 / 365, 0.05, 0.0, "put", 0.20202405057861492, 0.1, 2.0872942133044203),
    (21.63, 21.999672, 0.04756, 0.1154, 0.0411, "call", 9.68543255471251e-05, 0.0224, 0.04361887666524009),
    (100.0, 100.001, 1 / 8760, 0.0, 0.0, "call", 0.0208160270221354, 0.05, 0.42617118396806586),
    (100.0, 100.0, 1 / 8760, 0.03, 0.0, "put", 0.00409338692229489, 0.01, 0.4260241042497385),
    (100.0, 103.0, 1 / 52, 0.01, 0.0, "call", 0.0014173402451643342, 0.08, 0.16894436998719461),
    (100.0, 99.5, 1 / 365, 0.02, 0.01, "put", 0.1233175539636749, 0.15, 1.6950253291760524),
    (100.0, 100.0001, 1 / 8760, 0.0, 0.0, "call", 0.0008034212071182074, 0.002, 0.42577747082762224),
]


@pytest.mark.parametrize("cell", _ATM_SMALL_S_GOLDEN, ids=lambda c: f"K{c[1]}-T{c[2]:.2g}-{c[5]}")
def test_near_the_money_small_total_vol_meets_conditioning_bound(cell):
    """Phase 1 review finding 1: |sigma_hat - sigma*| <= 8 x the rounding-conditioning bound near
    the money at small s, where the pre-fix erfcx cancellation put it 14x to ~10,000x over."""
    S, K, T, r, q, right, p, sig_star, vega = cell
    iv, info = implied_vol(p, S, K, T, r, q, right, return_info=True)
    assert info["code"] == "ok"
    bound = _conditioning_bound(S, K, T, r, q, sig_star, p, vega)
    assert bound <= 32.0 * _EPS * p / vega  # near the money the bound is a small multiple of eps*p/vega
    assert_close(iv, sig_star, atol=8.0 * bound, label="sigma vs mpmath root")


# ---------------------------------------------------------------------------
# large total volatility (Phase 1 review findings 2 and 4)
# ---------------------------------------------------------------------------

# Call, T = 1, r = q = 0, S = exp(-|x|/2), K = exp(|x|/2), |x| = s (s/2 - d1) so that d1 is
# moderate and the price sits well below the upper bound S (well-conditioned roots at s >= 25).
# Made offline with 60-digit mpmath as for _ATM_SMALL_S_GOLDEN. The last cell has |x| = 787.5, so
# S/K underflows in double: it also guards the log(S/K) evaluation (pre-fix: divide-by-zero and
# invalid-value RuntimeWarnings). Pre-fix result for every cell: NaN 'near_upper_bound'.
_LARGE_S_GOLDEN = [  # s, S, K, p, sigma*, vega/S
    (26.0, 7.868448159078602e-63, 1.2708986318302189e+62, 7.671769450820433e-63, 26.0, 5.399e-02),
    (30.0, 2.0538845540408258e-85, 4.8688228266413195e+84, 2.0032030413186164e-85, 30.0, 5.399e-02),
    (36.0, 8.378942533819369e-126, 1.1934680253072109e+125, 8.175026459748653e-126, 36.0, 5.399e-02),
    (45.0, 9.920824125127515e-172, 1.0079807759792806e+171, 9.920820912800645e-172, 44.99999999998764,
     1.487e-06),
]


@pytest.mark.parametrize("cell", _LARGE_S_GOLDEN, ids=lambda c: f"s{c[0]:g}")
def test_large_total_vol_root_with_open_bracket_is_solved(cell):
    """Roots with s in (25, 50) were returned as NaN 'near_upper_bound' because the open-bracket
    doubling jumped past s = 50 without evaluating g there. They are solved, code 'ok', no warning."""
    s, S, K, p, sig_star, vega_over_S = cell
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        iv, info = implied_vol(p, S, K, 1.0, 0.0, 0.0, "call", return_info=True)
    assert info["code"] == "ok"
    # |x| = 286..787 here, so the log-moneyness rounding (eps |x|) dominates the bound
    bound = _conditioning_bound(S, K, 1.0, 0.0, 0.0, sig_star, p, vega_over_S * S)
    assert_close(iv, sig_star, atol=8.0 * bound, label=f"sigma at s={s}")
    # s = 45 has vega 1.5e-6 S: bound / sigma = 2.6e-9 (measured 2.0e-9 under 1-ulp noise); 1e-9 holds elsewhere
    assert_close(iv, sig_star, rtol=max(1e-9, 4.0 * bound / sig_star), label=f"sigma at s={s} (relative)")


@pytest.mark.parametrize("sig", [12.0, 15.0, 25.0])
@pytest.mark.parametrize("T", [1 / 365, 1 / 52])
def test_sigma_above_ten_is_solved(sig, T):
    """The pre-Phase-1 solver capped sigma at 10 and returned NaN above it (e.g. sigma = 15 at
    T = 1/365). The search now runs on s = sigma sqrt(T) up to 50."""
    S, K, r = 100.0, 110.0, 0.02
    px, vega = _bs_oracle(S, K, T, r, sig, 0.0, "call")
    assert vega > 1e-6 * S
    assert_close(implied_vol(px, S, K, T, r, 0.0, "call"), sig, atol=1e-10, label=f"sigma={sig} T={T:.4f}")


# ---------------------------------------------------------------------------
# speed
# ---------------------------------------------------------------------------

# Measured before the rewrite on the dev machine (10,000 calls, scalar S/T/r/q): 18.8 s and 21.6 s,
# i.e. 1.9-2.2 ms/option. The plan asks for >= 50x: 1.9 ms / 50 = 38 us/option. The new solver
# runs at ~1-3 us/option there, so the 38 us budget leaves >10x slack for slow CI machines.
_OLD_MS_PER_OPTION = 1.9
_BUDGET_S_PER_OPTION = _OLD_MS_PER_OPTION * 1e-3 / 50.0


def test_vectorized_speed_at_least_50x_old_on_10k_options():
    """>= 50x faster than the per-element brentq implementation on 10,000 options (plan §4)."""
    rng = np.random.default_rng(BASE_SEED + 1)
    n = 10_000
    K = rng.uniform(70.0, 140.0, n)
    sig = rng.uniform(0.1, 0.6, n)
    px, _ = _oracle_vec(100.0, K, 0.5, 0.03, sig, 0.01, "call")
    implied_vol(px[:10], 100.0, K[:10], 0.5, 0.03, 0.01)  # warm-up (imports, caches)
    best = math.inf
    for _ in range(3):
        t0 = time.perf_counter()
        iv = implied_vol(px, 100.0, K, 0.5, 0.03, 0.01)
        best = min(best, time.perf_counter() - t0)
    assert_close(iv, sig, atol=1e-10, label="speed-test round trip")
    assert best / n <= _BUDGET_S_PER_OPTION, (
        f"{best / n * 1e6:.1f} us/option exceeds the {_BUDGET_S_PER_OPTION * 1e6:.0f} us budget")
