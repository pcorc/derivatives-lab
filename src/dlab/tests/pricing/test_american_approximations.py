"""BAW (1987) and Bjerksund-Stensland (1993) American approximations — Phase 1 regression battery.

Defects reproduced here (each test failed on the pre-fix code; see the docstrings):
  MS-14  BAW call at r = 0 (0/0 in M/K(T)) silently returned intrinsic (0.0 for an ATM call).
  ME-08  "b >= r => European" fired for r < 0 (call below intrinsic); the put gate "r <= 0 =>
         European" ignored q < 0.
  MS-07  no bracket fallback for the BAW critical price: Newton from Haug's seed went negative
         and raised (sigma = 3%, q >> r); non-converged boundaries were never detected.
  ---    BjS-1993 NaN at sigma = 3% (inf * 0 in S**beta * I**-beta and (I/S)**kappa * N) and
         negative prices when the h(T) trigger falls below K.
  ---    sigma = 0 / S = 0 returned the European (or raised) instead of the American limit.
  ---    Greeks: clipped bump legs divided by 2h instead of the step actually taken.

Phase-1 review round (section at the end; each test failed on the first-round code unless its
docstring says otherwise):
  r4[0]  rho NaN (status 'ok', no note) when an r-leg entered the band regime: puts with q < 0
         and 0 <= r < 1e-4, and the gate diagonal r = q < 0.
  r4[1]  NaN for sigma sqrt(T) in ~(1.6e-10, 2.5e-9) (Haug seed / BjS h(T) divided by zero).
  r4[2]  greeks=True with NaN/inf T, r, sigma raised (passes on the first-round module since
         validate.central_bump started returning NaN; kept as the policy pin).
  r4[8]  'All-NaN slice' RuntimeWarning at S = 0 with all-NaN K.
  r7[6]  T = 0 and sigma = 0 Greeks were bump artefacts (gamma 1/h, theta -799, vega 4e4).
  MS-27  theta step h_T <= 0.01 T.

Golden values: closed forms and independent implementations written in this file, and the
separate CRR lattice engine (dlab.models.binomial, 1000 steps) — never the code under test.
The American upper bounds used in the stress tests are ERRATA MS-28.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.stats import norm

from dlab.models import approximations as apx
from dlab.models import binomial
from dlab.tests._helpers import assert_close

METHODS = ("baw", "bjs")


# ---------------------------------------------------------------------------
# independent references (written here, not taken from the code under test)
# ---------------------------------------------------------------------------

def _bsm_ref(S, K, T, r, q, sigma, right):
    """Generalized Black-Scholes-Merton European value (vectorized over K)."""
    K = np.asarray(K, dtype=float)
    s = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / s
    d2 = d1 - s
    if right == "call":
        return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    return K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)


def _crr(S, K, T, r, sigma, q, right, steps=1000, style="american"):
    return np.asarray(
        binomial.price(S, K, T, r, sigma, q, right, style=style, steps=steps).price, dtype=float
    )


def _baw_call_ref(S, K, T, r, q, sigma):
    """Direct BAW call (Haug's value-matching form) with the r -> 0 limit M/K(T) = 2/(sigma^2 T).

    Returns (value, S*). Uses scipy's norm and a plain Brent solve on [K, 1e4 K].
    """
    b = r - q
    n_ = 2.0 * b / sigma**2
    mk = 2.0 / (sigma**2 * T) if r == 0.0 else 2.0 * r / (sigma**2 * (1.0 - np.exp(-r * T)))
    disc = np.sqrt((n_ - 1.0) ** 2 + 4.0 * mk)
    # q2 = (-(N-1) + disc)/2; for N - 1 > 0 use the equal form 2 (M/K)/((N-1) + disc), which
    # avoids cancellation at tiny sigma (N ~ 1e7 at sigma = 5e-5)
    q2 = (-(n_ - 1.0) + disc) / 2.0 if n_ <= 1.0 else 2.0 * mk / ((n_ - 1.0) + disc)
    ebr = np.exp((b - r) * T)

    def d1(x):
        return (np.log(x / K) + (b + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))

    def vm(x):  # LHS - RHS of value matching
        c = float(_bsm_ref(x, K, T, r, q, sigma, "call"))
        return x - K - c - (1.0 - ebr * norm.cdf(d1(x))) * x / q2

    s_star = brentq(vm, K * (1.0 + 1e-12), 1e4 * K, xtol=1e-12, rtol=1e-15, maxiter=500)
    if S >= s_star:
        return S - K, s_star
    a2 = (s_star / q2) * (1.0 - ebr * norm.cdf(d1(s_star)))
    return float(_bsm_ref(S, K, T, r, q, sigma, "call")) + a2 * (S / s_star) ** q2, s_star


def _bjs_call_direct(S, K, T, r, q, sigma):
    """Bjerksund-Stensland (1993) flat-boundary call in Haug's presentation (§3.1; h(T) with
    K^2/((B_inf - B0) B0), the same form as the code, unverified against the paper), direct
    (non-log) evaluation."""
    b = r - q
    beta = (0.5 - b / sigma**2) + np.sqrt((b / sigma**2 - 0.5) ** 2 + 2.0 * r / sigma**2)
    b_inf = beta / (beta - 1.0) * K
    b0 = max(K, r / (r - b) * K)
    ht = -(b * T + 2.0 * sigma * np.sqrt(T)) * K**2 / ((b_inf - b0) * b0)
    i_ = b0 + (b_inf - b0) * (1.0 - np.exp(ht))
    if S >= i_:
        return S - K

    sq = sigma * np.sqrt(T)

    def phi(g, h):
        lam = (-r + g * b + 0.5 * g * (g - 1.0) * sigma**2) * T
        kap = 2.0 * b / sigma**2 + (2.0 * g - 1.0)
        d = -(np.log(S / h) + (b + (g - 0.5) * sigma**2) * T) / sq
        return np.exp(lam) * S**g * (
            norm.cdf(d) - (i_ / S) ** kap * norm.cdf(d - 2.0 * np.log(i_ / S) / sq)
        )

    alpha = (i_ - K) * i_ ** (-beta)
    return (alpha * S**beta - alpha * phi(beta, i_) + phi(1.0, i_) - phi(1.0, K)
            - K * phi(0.0, i_) + K * phi(0.0, K))


def _deterministic_ref(S, K, T, r, q, right, n=200_001):
    """sigma = 0 American value by brute force over exercise dates t in [0, T]."""
    t = np.linspace(0.0, T, n)
    sign = 1.0 if right == "call" else -1.0
    return float(max(0.0, np.max(sign * (S * np.exp(-q * t) - K * np.exp(-r * t)))))


def _price(*args, **kw):
    return apx.price(*args, **kw)


def _upper_bound(S, K, T, r, q, right):
    """American upper bounds valid for any sign of r, q (ERRATA MS-28): call <= S max(1, e^{-qT}),
    put <= K max(1, e^{-rT}) (the textbook 'K' bound needs r >= 0)."""
    if right == "call":
        return S * max(1.0, np.exp(-q * T)) * np.ones_like(np.asarray(K, dtype=float))
    return np.asarray(K, dtype=float) * max(1.0, np.exp(-r * T))


# ---------------------------------------------------------------------------
# MS-14: r = 0 limit
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.replication
@pytest.mark.parametrize(
    "sigma,q,crr_quoted,rtol",
    [(0.25, 0.05, 7.9734, 2e-3),   # ERRATA MS-14 cell
     (0.20, 0.03, 6.742, 3e-3)],   # IMPLEMENTATION_PLAN quote "CRR 6.742" (params identified)
)
def test_baw_call_zero_rate_positive_yield_matches_crr_ms14(sigma, q, crr_quoted, rtol):
    """MS-14: BAW call at r = 0, q > 0 returned 0.0 (S* = NaN -> exercise branch). Approximate
    replication: CRR-1000 reproduces the quoted figure to 4 d.p.; BAW must sit within rtol."""
    S = K = 100.0
    T = 1.0
    crr = float(_crr(S, K, T, 0.0, sigma, q, "call"))
    assert_close(crr, crr_quoted, atol=6e-4, label="CRR-1000 reproduces the quoted value")
    v = _price(S, K, T, 0.0, sigma, q, right="call", method="baw").price
    assert_close(v, crr, rtol=rtol, label="BAW at r=0 vs CRR-1000")
    v_bjs = _price(S, K, T, 0.0, sigma, q, right="call", method="bjs").price
    assert v_bjs <= crr * (1.0 + 2e-3), "BjS is a lower bound"
    assert_close(v_bjs, crr, rtol=0.03, label="BjS at r=0 vs CRR-1000")


@pytest.mark.invariant
def test_baw_r_zero_is_the_continuous_limit_ms14():
    """MS-14: M/K(T) -> 2/(sigma^2 T) as r -> 0, so the price must be continuous through r = 0
    (old: r = 0 gave 0.0 while r = 1e-8 gave 7.9727). The put at r = 0 needs q < 0 to be
    non-European; for that put r < 0 is the band regime (NaN), so only r -> 0+ is checked."""
    for right, q, rs in (("call", 0.05, (1e-8, -1e-8)), ("put", -0.05, (1e-8,))):
        v0 = _price(100.0, 100.0, 1.0, 0.0, 0.25, q, right=right, method="baw").price
        for r in rs:
            vr = _price(100.0, 100.0, 1.0, r, 0.25, q, right=right, method="baw").price
            assert_close(v0, vr, atol=1e-5, label=f"BAW {right} r=0 vs r={r}")


@pytest.mark.replication
def test_baw_r_zero_matches_independent_limit_implementation_ms14():
    """MS-14 (exact replication of the corrected math): the r = 0 price and boundary equal an
    independent BAW implementation that uses M/K(T) = 2/(sigma^2 T)."""
    for S in (80.0, 100.0, 120.0, 140.0):
        ref_v, ref_b = _baw_call_ref(S, 100.0, 1.0, 0.0, 0.05, 0.25)
        res = _price(S, 100.0, 1.0, 0.0, 0.25, 0.05, right="call", method="baw")
        assert_close(res.price, ref_v, rtol=1e-9, atol=1e-10, label=f"BAW r=0 price S={S}")
        assert_close(res.diagnostics["exercise_boundary"], ref_b, rtol=1e-8,
                     label="BAW r=0 critical price")
    # ERRATA MS-14 quotes BAW at r = 1e-8 as 7.9727
    assert_close(_baw_call_ref(100.0, 100.0, 1.0, 0.0, 0.05, 0.25)[0], 7.9727, atol=5e-5,
                 label="reference reproduces the ERRATA figure")


# ---------------------------------------------------------------------------
# ME-08: structural gates for r <= 0
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("sigma,r", [(0.2, -0.02), (0.2, -0.05), (0.3, -0.02), (0.3, -0.05)])
def test_negative_rate_call_is_not_european_me08(method, sigma, r):
    """ME-08: with q = 0 the old gate 'b >= r' returned the European for r < 0: 47.54 / 42.07
    (sigma=.2) and 51.55 / 46.93 (sigma=.3) vs CRR 50.00 / 50.00 / 52.60 / 50.72."""
    S, K, T, q = 150.0, 100.0, 2.0, 0.0
    v = _price(S, K, T, r, sigma, q, right="call", method=method).price
    crr = float(_crr(S, K, T, r, sigma, q, "call"))
    assert v >= S - K - 1e-12, f"{method} below intrinsic: {v}"
    assert v >= float(_bsm_ref(S, K, T, r, q, sigma, "call")) - 1e-12
    assert_close(v, crr, rtol=0.015, label=f"{method} r={r} sigma={sigma} vs CRR-1000")
    if method == "bjs":
        assert v <= crr * (1.0 + 1e-3), "BjS is a lower bound"


@pytest.mark.crossval
@pytest.mark.parametrize("method", METHODS)
def test_put_zero_rate_negative_yield_is_not_european_me08(method):
    """ME-08 (put mirror): the old 'r <= 0 => European put' gate ignored q < 0. S=80, K=100,
    r=0, q=-5%: the European (17.6) is below intrinsic 20; CRR American is ~20.1."""
    S, K, T, r, q, sigma = 80.0, 100.0, 1.0, 0.0, -0.05, 0.2
    v = _price(S, K, T, r, sigma, q, right="put", method=method).price
    crr = float(_crr(S, K, T, r, sigma, q, "put"))
    assert v >= K - S - 1e-12, f"{method} put below intrinsic: {v}"
    assert_close(v, crr, rtol=0.02, label=f"{method} put r=0 q<0 vs CRR-1000")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "right,r,q",
    [("call", 0.05, 0.0), ("call", 0.05, -0.02), ("call", 0.0, 0.0), ("call", -0.02, -0.03),
     ("call", -0.03, -0.03),
     ("put", 0.0, 0.0), ("put", -0.02, 0.0), ("put", -0.02, 0.03), ("put", -0.03, -0.02),
     ("put", -0.03, -0.03)],
)
def test_exact_european_gates(method, right, r, q):
    """ME-08 / ERRATA ME-26, "if" direction: the call is exactly European iff q <= min(r, 0)
    (then S e^{-q tau} - K e^{-r tau} >= S - K for S >= K, every tau); the put iff
    r <= min(q, 0). Checked against the closed form and, independently, American == European on
    one CRR lattice. NOT a regression test for the ME-08 defect: every cell here is European
    under the old gates as well (on HEAD it failed only through the new 'boundary_solver' key).
    The defect is pinned by the ME-08 tests above and the "only if" direction by
    test_gates_are_sharp_outside_the_gate."""
    S, T, sigma = 100.0, 1.5, 0.25
    K = np.array([80.0, 100.0, 125.0])
    res = _price(S, K, T, r, sigma, q, right=right, method=method)
    assert_close(res.price, _bsm_ref(S, K, T, r, q, sigma, right), atol=1e-11, rtol=1e-12,
                 label=f"{method} {right} gate r={r} q={q}")
    assert all(s == "gate_european" for s in res.diagnostics["boundary_solver"])
    am = _crr(S, K, T, r, sigma, q, right, steps=400)
    eu = _crr(S, K, T, r, sigma, q, right, steps=400, style="european")
    assert_close(am, eu, atol=1e-10, label="theorem check on the CRR lattice")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("right,S,r,q",
                         [("call", 120.0, -0.05, -0.02), ("put", 80.0, -0.02, -0.05)])
def test_band_regime_returns_nan_with_reason(method, right, S, r, q):
    """Call with r < q < 0 (put: q < r < 0) has a bounded exercise band neither approximation
    represents; the old code returned the European, which is below the CRR American value."""
    K, T, sigma = 100.0, 2.0, 0.2
    am = float(_crr(S, K, T, r, sigma, q, right))
    eu = float(_bsm_ref(S, K, T, r, q, sigma, right))
    assert am - eu > 0.05, "early exercise has value here, so the European is wrong"
    res = _price(S, K, T, r, sigma, q, right=right, method=method)
    assert np.isnan(res.price), f"expected NaN, got {res.price}"
    assert res.diagnostics["status"] == "band_regime"
    assert res.diagnostics["notes"], "a human-readable note must explain the NaN"


# ---------------------------------------------------------------------------
# MS-07: critical-price solve
# ---------------------------------------------------------------------------

@pytest.mark.crossval
@pytest.mark.parametrize(
    "right,T,r,q",
    [("call", 1.0, 0.03, 0.12), ("call", 5.0, -0.05, 0.02), ("put", 5.0, 0.10, 0.0),
     ("put", 5.0, 0.10, 0.02)],
)
def test_baw_bad_newton_seed_falls_back_to_bracket_ms07(right, T, r, q):
    """MS-07: at sigma = 3% Haug's seed lies below K (call) / above K (put); Newton wandered to
    S < 0 and raised ValueError('spot must be positive') in 55/1800 BAW stress cells."""
    S, K, sigma = 100.0, 100.0, 0.03
    res = _price(S, K, T, r, sigma, q, right=right, method="baw")
    v = res.price
    eu = float(_bsm_ref(S, K, T, r, q, sigma, right))
    intr = max(S - K, 0.0) if right == "call" else max(K - S, 0.0)
    assert np.isfinite(v) and v >= max(eu, intr) - 1e-12
    crr = float(_crr(S, K, T, r, sigma, q, right))
    assert_close(v, crr, atol=0.02, label="BAW vs CRR-1000 (low-vol cell)")
    assert res.diagnostics["boundary_solver"] == "brent"
    bnd = res.diagnostics["exercise_boundary"]
    assert (bnd > K) if right == "call" else (0.0 < bnd < K)


@pytest.mark.replication
@pytest.mark.parametrize(
    "T,r,q,sigma,ratio",
    [(1.0, 0.05, 0.001, 0.2, 57.7), (5.0, 0.05, 0.001, 0.2, 70.2), (3.0, 0.10, 0.002, 0.3, 74.3)],
)
def test_baw_boundary_far_above_strike_ms07(T, r, q, sigma, ratio):
    """MS-07 (approximate replication of the ERRATA ratios S*/K = 57.7 / 70.2 / 74.3): b -> r-
    pushes S* far beyond [K, 10K]; the boundary must equal an independent Brent solve."""
    K = 100.0
    res = _price(100.0, K, T, r, sigma, q, right="call", method="baw")
    _, ref_b = _baw_call_ref(100.0, K, T, r, q, sigma)
    assert_close(res.diagnostics["exercise_boundary"], ref_b, rtol=1e-8, label="S* vs ref")
    assert_close(ref_b / K, ratio, atol=0.05, label="ERRATA S*/K")


@pytest.mark.crossval
def test_brent_fallback_agrees_with_newton(monkeypatch):
    """The bracketed Brent solve (forced by _MAXIT = 0) finds the same unique root as Newton."""
    cells = [("call", 100.0, 1.0, 0.06, 0.02, 0.25), ("call", 100.0, 1.0, 0.0, 0.05, 0.25),
             ("put", 100.0, 1.0, 0.06, 0.02, 0.25), ("put", 80.0, 1.0, 0.0, -0.05, 0.2),
             ("call", 100.0, 1.0, 0.05, 0.001, 0.2)]
    newton = []
    for right, S, T, r, q, sig in cells:
        res = _price(S, 100.0, T, r, sig, q, right=right, method="baw")
        assert res.diagnostics["boundary_solver"] == "newton"
        newton.append((res.price, res.diagnostics["exercise_boundary"]))
    monkeypatch.setattr(apx, "_MAXIT", 0)
    for (right, S, T, r, q, sig), (v_n, b_n) in zip(cells, newton):
        res = _price(S, 100.0, T, r, sig, q, right=right, method="baw")
        assert res.diagnostics["boundary_solver"] == "brent"
        assert_close(res.diagnostics["exercise_boundary"], b_n, rtol=1e-8, label="boundary")
        assert_close(res.price, v_n, rtol=1e-9, atol=1e-10, label="price")


@pytest.mark.invariant
def test_no_root_in_bracket_returns_nan_not_unconverged_boundary(monkeypatch):
    """MS-07: if the expanded bracket holds no sign change the result is NaN plus a reason,
    never a non-converged boundary (forced here by shrinking the bracket caps)."""
    monkeypatch.setattr(apx, "_MAXIT", 0)
    monkeypatch.setattr(apx, "_NEGLIGIBLE", 0.0)
    monkeypatch.setattr(apx, "_CAP_HI", 1.0)
    monkeypatch.setattr(apx, "_CAP_LO", 1.0)
    # root S*/K ~ 400 (r -> 0-, q = 0): not inside [K, 10K]
    res = _price(100.0, 100.0, 4.0, -1e-9, 0.5, 0.0, right="call", method="baw")
    assert np.isnan(res.price) and res.diagnostics["status"] == "no_boundary_root"
    assert np.isnan(res.diagnostics["exercise_boundary"])
    # put at r = 0, q = -0.2% (no Haug seed: |q| < sigma^2/2): S** ~ 0.05 K, below 0.1 K
    res = _price(100.0, 100.0, 4.0, 0.0, 0.5, -0.002, right="put", method="baw")
    assert np.isnan(res.price) and res.diagnostics["status"] == "no_boundary_root"
    monkeypatch.undo()
    # unpatched: the call's premium is provably < 1e-12 K (dropped), the put's root is bracketed
    for right, r, q, solver in (("call", -1e-9, 0.0, "beyond_bracket"),
                                ("put", 0.0, -0.002, "brent")):
        res = _price(100.0, 100.0, 4.0, r, 0.5, q, right=right, method="baw")
        assert np.isfinite(res.price) and res.diagnostics["status"] == "ok"
        assert res.diagnostics["boundary_solver"] == solver
    eu = float(_bsm_ref(100.0, 100.0, 4.0, -1e-9, 0.0, 0.5, "call"))
    assert_close(_price(100.0, 100.0, 4.0, -1e-9, 0.5, 0.0, "call", "baw").price, eu, atol=1e-9)


# ---------------------------------------------------------------------------
# Bjerksund-Stensland 1993
# ---------------------------------------------------------------------------

@pytest.mark.replication
def test_bjs_log_space_equals_direct_evaluation():
    """The log-space rewrite equals a direct (non-log) evaluation of the same BjS-1993 formula
    wherever the direct form is finite. This checks the rewrite only: the oracle shares the
    code's h(T) = -(bT + 2 sigma sqrt T) K^2/((B_inf - B0) B0) (Haug's presentation), which has
    NOT been checked against the 1993 paper (review r4[4] recalls B0/(B_inf - B0) there; the
    forms differ only for calls with r > q > 0, e.g. S=110, K=100, T=3, r=8%, q=4%, sigma=20%:
    23.83799 vs 23.82060, CRR 23.84088). A primary-source check is pending."""
    for K, T in itertools.product((80.0, 100.0, 120.0), (0.25, 1.0, 3.0)):
        for S in (70.0, 100.0, 130.0):
            ref = max(_bjs_call_direct(S, K, T, 0.06, 0.02, 0.25),
                      float(_bsm_ref(S, K, T, 0.06, 0.02, 0.25, "call")))
            v = _price(S, K, T, 0.06, 0.25, 0.02, right="call", method="bjs").price
            assert_close(v, ref, rtol=1e-10, atol=1e-11, label=f"BjS S={S} K={K} T={T}")
            # put-call transformation P(S, K, T, r, q) = C(K, S, T, q, r)
            ref_p = max(_bjs_call_direct(K, S, T, 0.02, 0.06, 0.25),
                        float(_bsm_ref(S, K, T, 0.06, 0.02, 0.25, "put")))
            vp = _price(S, K, T, 0.06, 0.25, 0.02, right="put", method="bjs").price
            assert_close(vp, ref_p, rtol=1e-10, atol=1e-11, label=f"BjS put S={S} K={K} T={T}")


@pytest.mark.crossval
@pytest.mark.parametrize(
    "right,x,T,r,q",
    [("call", 0.5, 0.01, -0.05, 0.02), ("call", 1.0, 0.25, 0.03, 0.12),
     ("call", 0.8, 0.25, -0.01, 0.12), ("put", 1.0, 0.01, 0.10, 0.0),
     ("put", 2.0, 0.25, 0.10, 0.0), ("put", 1.2, 0.25, 0.10, 0.02)],
)
def test_bjs_low_vol_corners_are_finite(right, x, T, r, q):
    """BjS-1993 returned NaN at sigma = 3% (38/1800 stress cells): S**beta overflowed while
    I**-beta underflowed (inf * 0), and (I/S)**kappa * N(d) did the same."""
    S, sigma = 100.0, 0.03
    K = S / x
    v = _price(S, K, T, r, sigma, q, right=right, method="bjs").price
    eu = float(_bsm_ref(S, K, T, r, q, sigma, right))
    intr = max(S - K, 0.0) if right == "call" else max(K - S, 0.0)
    assert np.isfinite(v), "BjS NaN at a low-vol corner"
    assert v >= max(eu, intr) - 1e-12
    crr = float(_crr(S, K, T, r, sigma, q, right))
    assert v <= crr + 5e-3 * max(crr, 1.0), "BjS is a lower bound (CRR-1000 + discretization)"


@pytest.mark.invariant
@pytest.mark.parametrize("x", [1.0, 1.2, 2.0])
def test_bjs_degenerate_trigger_never_negative(x):
    """When bT + 2 sigma sqrt(T) <= 0 the h(T) trigger falls below K: the old BjS put returned
    -16.67 (x=1.2) and -50.0 (x=2) at S=100, T=1, r=10%, q=0, sigma=3%."""
    S, T, r, q, sigma = 100.0, 1.0, 0.10, 0.0, 0.03
    K = S / x
    res = _price(S, K, T, r, sigma, q, right="put", method="bjs")
    floor = max(float(_bsm_ref(S, K, T, r, q, sigma, "put")), K - S, 0.0)
    assert res.price >= floor - 1e-12
    assert res.diagnostics["boundary_solver"] == "perpetual"


@pytest.mark.invariant
def test_bjs_put_boundary_is_in_spot_units():
    """The BjS put reported the transformed call's trigger (a number above K) as its exercise
    boundary; the put boundary is S** = K S / I < K, and exercise is immediate below it."""
    K, T, r, q, sigma = 100.0, 1.0, 0.06, 0.02, 0.25
    res = _price(100.0, K, T, r, sigma, q, right="put", method="bjs")
    bnd = res.diagnostics["exercise_boundary"]
    assert 0.0 < bnd < K
    below = _price(0.99 * bnd, K, T, r, sigma, q, right="put", method="bjs")
    assert_close(below.price, K - 0.99 * bnd, atol=1e-12, label="exercise region")
    above = _price(1.05 * bnd, K, T, r, sigma, q, right="put", method="bjs")
    assert above.price > K - 1.05 * bnd


@pytest.mark.crossval
@pytest.mark.parametrize("method,tol", [("baw", 0.01), ("bjs", 0.025)])
def test_accuracy_envelope_at_nonpositive_rates(method, tol):
    """Documented envelope for r <= 0 (T <= 1y, sigma = 25%): BAW within 1%, BjS within 2.5%
    (and below) of CRR-1000; measured worst cases 0.7% (BAW) and 2.1% (BjS)."""
    KS = np.array([90.0, 100.0, 110.0])
    for (r, q), T, right in itertools.product(
            ((0.0, 0.03), (-0.02, 0.03), (-0.02, 0.0), (0.0, -0.03)), (0.25, 1.0), ("call", "put")):
        v = np.asarray(_price(100.0, KS, T, r, 0.25, q, right=right, method=method).price)
        crr = _crr(100.0, KS, T, r, 0.25, q, right)
        rel = (v - crr) / np.maximum(crr, 0.5)
        assert np.all(np.abs(rel) <= tol), f"{method} {right} r={r} q={q} T={T}: {rel}"
        if method == "bjs":
            assert np.all(rel <= 2e-3), "BjS lower bound"


# ---------------------------------------------------------------------------
# stress grid (both rights, both methods)
# ---------------------------------------------------------------------------

@pytest.mark.invariant
def test_stress_grid_no_exception_no_nan_and_american_bounds():
    """3600 cells: S/K x T x r x q x sigma x right x method. Before the fix (HEAD code): 55
    raises (BAW), 38 NaN (BjS) and 180 values below max(intrinsic, European)."""
    S = 100.0
    xs = np.array([0.5, 0.8, 1.0, 1.2, 2.0])
    KS = S / xs
    grid = itertools.product((0.01, 0.25, 1.0, 5.0), (-0.05, -0.01, 0.0, 0.03, 0.10),
                             (0.0, 0.02, 0.12), (0.03, 0.25, 0.8), ("call", "put"), METHODS)
    n = 0
    for T, r, q, sigma, right, method in grid:
        v = np.asarray(_price(S, KS, T, r, sigma, q, right=right, method=method).price)
        n += v.size
        tag = f"{method} {right} T={T} r={r} q={q} sigma={sigma}"
        assert np.all(np.isfinite(v)), f"NaN in {tag}: {v}"
        intr = np.maximum(S - KS, 0.0) if right == "call" else np.maximum(KS - S, 0.0)
        lo = np.maximum(intr, _bsm_ref(S, KS, T, r, q, sigma, right))
        assert np.all(v >= lo - 1e-9 * np.maximum(lo, 1.0)), f"below max(intrinsic, EU): {tag}"
        hi = _upper_bound(S, KS, T, r, q, right)
        assert np.all(v <= hi * (1.0 + 1e-12)), f"above upper bound: {tag}"
    assert n >= 1000


# ---------------------------------------------------------------------------
# degenerate inputs and validation
# ---------------------------------------------------------------------------

@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "right,S,K,T,r,q",
    [("put", 90.0, 100.0, 1.0, 0.05, 0.0),      # exercise now (old: European 5.12 < 10)
     ("call", 110.0, 100.0, 1.0, 0.01, 0.05),   # exercise now (old: European 5.6 < 10)
     ("call", 100.0, 90.0, 30.0, 0.10, 0.05),   # interior optimal date t* = ln(1.8)/0.05
     ("put", 100.0, 100.0, 2.0, -0.02, 0.0)],   # never exercise early (r < 0)
)
def test_sigma_zero_is_the_deterministic_american_limit(method, right, S, K, T, r, q):
    """sigma = 0: the American value is max_t e^{-rt} payoff(S e^{(r-q)t}); the old code returned
    the European forward intrinsic, which is below intrinsic for the first two cells."""
    v = _price(S, K, T, r, 0.0, q, right=right, method=method).price
    assert_close(v, _deterministic_ref(S, K, T, r, q, right), atol=1e-6, label="sigma=0 limit")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_spot_zero_and_expiry_zero_limits(method):
    """S = 0 is a valid input (conventions §5): call 0, put K (r >= 0) or K e^{-rT} (r < 0);
    T = 0 returns the payoff. The old code raised at S = 0."""
    K = np.array([90.0, 110.0])
    assert_close(_price(0.0, K, 1.0, 0.05, 0.2, 0.0, "call", method).price, 0.0, atol=1e-15)
    assert_close(_price(0.0, K, 1.0, 0.05, 0.2, 0.0, "put", method).price, K, atol=1e-12)
    assert_close(_price(0.0, K, 1.0, -0.02, 0.2, 0.0, "put", method).price, K * np.exp(0.02),
                 atol=1e-12)
    assert_close(_price(100.0, K, 0.0, 0.05, 0.2, 0.0, "call", method).price, [10.0, 0.0],
                 atol=1e-15)
    assert_close(_price(100.0, K, 0.0, 0.05, 0.2, 0.0, "put", method).price, [0.0, 10.0],
                 atol=1e-15)


@pytest.mark.parametrize(
    "kwargs,match",
    [(dict(right="straddle"), "right"), (dict(method="lsm"), "method"), (dict(S=-1.0), "S must"),
     (dict(K=0.0), "K must"), (dict(K=np.array([100.0, -5.0])), "K must"),
     (dict(T=-0.1), "T must"), (dict(sigma=-0.2), "sigma must")],
)
def test_invalid_inputs_raise(kwargs, match):
    """Input policy (conventions §5): ValueError for S < 0, K <= 0, T < 0, sigma < 0 and unknown
    right / method."""
    args = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.0, right="call", method="baw")
    args.update(kwargs)
    with pytest.raises(ValueError, match=match):
        apx.price(**args)


@pytest.mark.parametrize("method", METHODS)
def test_nan_inputs_propagate(method):
    """NaN inputs give NaN prices with a reason; other strikes are unaffected."""
    res = _price(np.nan, 100.0, 1.0, 0.05, 0.2, 0.02, "put", method)
    assert np.isnan(res.price) and res.diagnostics["status"] == "nonfinite_input"
    res = _price(100.0, np.array([100.0, np.nan]), 1.0, 0.05, 0.2, 0.02, "put", method)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    assert list(res.diagnostics["status"]) == ["ok", "nonfinite_input"]


# ---------------------------------------------------------------------------
# Greeks
# ---------------------------------------------------------------------------

def _bsm_greeks_ref(S, K, T, r, q, sigma):
    s = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / s
    d2 = d1 - s
    eq, er = np.exp(-q * T), np.exp(-r * T)
    return dict(
        delta=eq * norm.cdf(d1),
        gamma=eq * norm.pdf(d1) / (S * s),
        vega=S * eq * norm.pdf(d1) * np.sqrt(T),
        theta=-S * eq * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T)) - r * K * er * norm.cdf(d2)
        + q * S * eq * norm.cdf(d1),
        rho=K * T * er * norm.cdf(d2),
    )


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_greeks_match_bsm_closed_form_under_the_gate(method):
    """Units and signs: in the exactly-European regime (call, q = 0, r > 0) the Greeks equal the
    BSM closed forms (theta = dV/dt per year, vega per 1.00 sigma, rho per 1.00 r). Gated cells
    now return the closed form directly; units and signs of the bump path are checked against
    the independent BAW and the lattice in the tests below."""
    S, K, T, r, q, sigma = 100.0, 105.0, 1.0, 0.05, 0.0, 0.25
    g = _price(S, K, T, r, sigma, q, "call", method, greeks=True).greeks
    ref = _bsm_greeks_ref(S, K, T, r, q, sigma)
    for name in ("delta", "gamma", "vega", "theta", "rho"):
        assert_close(getattr(g, name), ref[name], rtol=1e-5, label=name)


@pytest.mark.invariant
def test_vega_clipped_leg_divides_by_actual_width():
    """The old vega divided (V(sigma+h) - V(max(sigma-h, 1e-8))) by 2h: at sigma = 5e-5 (< h) it
    was 25% low (29.92 vs 39.89). This cell is exactly European (call, q = 0), whose Greeks are
    now the BSM closed form; the bump path at sigma < h on a non-gated cell is pinned by
    test_vega_near_the_deterministic_threshold_is_one_sided."""
    S, T, r, q, sigma = 100.0, 1.0, 0.05, 0.0, 5e-5
    K = S * np.exp(r * T)  # ATM forward: the price is linear in sigma near 0
    g = _price(S, K, T, r, sigma, q, "call", "baw", greeks=True).greeks
    assert_close(g.vega, _bsm_greeks_ref(S, K, T, r, q, sigma)["vega"], rtol=1e-3, label="vega")


@pytest.mark.invariant
def test_theta_near_expiry_divides_by_actual_width():
    """The old theta at T = 5e-5 (< hT = 1e-4) clipped the lower leg to 1e-8 and divided by 2h
    (about 14% low). This cell is exactly European (call, q = 0), whose Greeks are now the BSM
    closed form; the near-expiry T-stencil on a non-gated cell (h_T <= 0.01 T, ERRATA MS-27) is
    pinned by test_theta_step_is_at_most_one_percent_of_T_ms27."""
    S, K, T, r, q, sigma = 100.0, 100.0, 5e-5, 0.05, 0.0, 0.25
    g = _price(S, K, T, r, sigma, q, "call", "baw", greeks=True).greeks
    assert_close(g.theta, _bsm_greeks_ref(S, K, T, r, q, sigma)["theta"], rtol=5e-3, label="theta")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_greeks_in_the_exercise_region(method):
    """Deep ITM American put inside the exercise region: V = K - S, so delta = -1 and gamma,
    vega, theta, rho vanish."""
    g = _price(50.0, 100.0, 1.0, 0.06, 0.25, 0.0, "put", method, greeks=True).greeks
    assert_close(g.delta, -1.0, atol=1e-8, label="delta")
    for name in ("gamma", "vega", "theta", "rho"):
        assert_close(getattr(g, name), 0.0, atol=1e-6, label=name)


@pytest.mark.crossval
def test_rho_through_zero_rate_matches_lattice():
    """New coverage, not a regression test (it passes on HEAD: the old rho never evaluated the
    r = 0 base price). At r = 0 the rho bump straddles the old 0/0 point; BAW rho matches a
    central difference of CRR-1000 prices (same lattice both legs) within the BAW approximation
    error. The put mirror (q < 0) is test_rho_put_negative_yield_near_zero_rate_is_finite_r4_0."""
    S = K = 100.0
    T, q, sigma, h = 1.0, 0.05, 0.25, 1e-3
    g = _price(S, K, T, 0.0, sigma, q, "call", "baw", greeks=True).greeks
    ref = (_crr(S, K, T, h, sigma, q, "call") - _crr(S, K, T, -h, sigma, q, "call")) / (2.0 * h)
    assert_close(g.rho, float(ref), rtol=0.05, label="rho at r=0")


def test_array_strikes_diagnostics_shape():
    """Vector K: one price, boundary, solver and status per strike."""
    K = np.array([80.0, 100.0, 120.0])
    res = _price(100.0, K, 1.0, 0.06, 0.25, 0.02, "put", "baw")
    for key in ("exercise_boundary", "boundary_solver", "status"):
        assert np.asarray(res.diagnostics[key]).shape == K.shape
    assert res.diagnostics["measure"] == "Q"


# ---------------------------------------------------------------------------
# Phase-1 review fixes (reviewer american-approx r4[*], consistency r7[5], r7[6])
# ---------------------------------------------------------------------------

_GREEKS = ("delta", "gamma", "vega", "theta", "rho")


def _bsm_greeks_any(S, K, T, r, q, sigma, right):
    """Generalized BSM Greeks for either right (closed form, written here)."""
    w = 1.0 if right == "call" else -1.0
    s = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / s
    d2 = d1 - s
    eq, er = np.exp(-q * T), np.exp(-r * T)
    return dict(
        delta=w * eq * norm.cdf(w * d1),
        gamma=eq * norm.pdf(d1) / (S * s),
        vega=S * eq * norm.pdf(d1) * np.sqrt(T),
        theta=-S * eq * norm.pdf(d1) * sigma / (2.0 * np.sqrt(T))
        + w * (q * S * eq * norm.cdf(w * d1) - r * K * er * norm.cdf(w * d2)),
        rho=w * K * T * er * norm.cdf(w * d2),
    )


@pytest.mark.crossval
@pytest.mark.parametrize("method,rtol", [("baw", 0.05), ("bjs", 0.07)])
@pytest.mark.parametrize("r", [0.0, 5e-5])
def test_rho_put_negative_yield_near_zero_rate_is_finite_r4_0(method, rtol, r):
    """Review r4[0] (MAJOR): put with q < 0 and 0 <= r < 1e-4. The central r-bump's lower leg
    (r - 1e-4 < 0, q < r - 1e-4) is the band regime, so rho came out NaN with status 'ok' and no
    note. The stencil must go one-sided on the valid side. Reference: CRR-2000 central difference
    in r (the lattice has no band restriction): -32.10. Measured approximation error of the
    resulting rho: BAW -3.0% (its price is 0.5% low here), BjS -4.7%."""
    S = K = 100.0
    T, q, sigma, h = 1.0, -0.05, 0.2, 1e-3
    res = _price(S, K, T, r, sigma, q, "put", method, greeks=True)
    assert np.isfinite(res.price) and res.diagnostics["status"] == "ok"
    ref = (_crr(S, K, T, r + h, sigma, q, "put", steps=2000)
           - _crr(S, K, T, r - h, sigma, q, "put", steps=2000)) / (2.0 * h)
    assert_close(res.greeks.rho, float(ref), rtol=rtol, label=f"{method} put rho r={r} q<0")
    assert any("one-sided" in n for n in res.diagnostics["notes"]), res.diagnostics["notes"]
    for name in _GREEKS:
        assert np.isfinite(getattr(res.greeks, name)), name


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_one_sided_rho_continues_the_central_rho(method):
    """Invariant (stencil, not approximation, accuracy): the one-sided rho at r = 0 equals the
    linear extrapolation of the central-stencil rho at r = 2.5e-4 and 5e-4 (no band leg there),
    so switching stencils does not move rho (the lattice check above cannot see a 1% error)."""
    def rho(r):
        return _price(100.0, 100.0, 1.0, r, 0.2, -0.05, "put", method, greeks=True).greeks.rho
    assert_close(rho(0.0), 2.0 * rho(2.5e-4) - rho(5e-4), rtol=2e-4, label="rho continuity")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("right,r,q", [("call", -0.03, -0.03), ("put", -0.03, -0.03),
                                       ("call", 0.0, 0.0), ("put", 0.0, 0.0),
                                       ("call", -0.02, -0.02 - 5e-5), ("put", -0.02 - 5e-5, -0.02)])
def test_gated_cell_greeks_are_the_bsm_closed_form_r4_0(method, right, r, q):
    """Review r4[0]: on the gate diagonal r = q < 0 (and next to it on the gated side) one r-leg
    is in the band regime, so rho was NaN; at r = q = 0 the r - 1e-4 leg is a non-gated BAW/BjS
    price, so rho mixed the approximation's premium into an exactly European cell (call 45.80 /
    46.02 vs 46.02). In an exactly-European cell every Greek is the BSM closed form."""
    S, K, T, sigma = 100.0, np.array([90.0, 100.0, 110.0]), 1.0, 0.2
    res = _price(S, K, T, r, sigma, q, right, method, greeks=True)
    assert all(s == "gate_european" for s in res.diagnostics["boundary_solver"])
    ref = _bsm_greeks_any(S, K, T, r, q, sigma, right)
    for name in _GREEKS:
        assert_close(getattr(res.greeks, name), ref[name], rtol=1e-9, atol=1e-12,
                     label=f"{method} {right} r={r} q={q} {name}")


def _tiny_vol_cells():
    # (right, S, K, T, r, q): reviewer r4[1] cells, the r7[5] cell, the long-dated r4[5] cell
    return [("put", 90.0, 100.0, 1.0, 0.05, 0.0), ("call", 100.0, 100.0, 1.0, 0.0, 0.05),
            ("call", 95.0, 100.0, 1.0, -0.02, 0.0), ("put", 95.0, 100.0, 1.0, 0.05, 0.01),
            ("call", 100.0, 100.0, 1.0, 0.03, 0.12), ("put", 100.0, 100.0, 5.0, 0.10, 0.0),
            ("put", 105.0, 100.0, 1.0, 0.0, -0.05), ("call", 110.0, 100.0, 1.0, 0.01, 0.05),
            ("call", 100.0, 90.0, 30.0, 0.10, 0.05)]


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("cell", _tiny_vol_cells())
def test_tiny_vol_band_above_deterministic_threshold_is_finite_r4_1(method, cell):
    """Review r4[1] / r7[5]: for sigma sqrt(T) roughly in (1.6e-10, 2.5e-9) ordinary cells
    returned NaN (BAW: Haug's seed divided by S*_inf - K == 0; BjS: B_inf rounded to K, giving
    'no_boundary_root' or a ZeroDivisionError in h(T)). HEAD (pre-Phase-1) returned 5.0 for the
    r7[5] put. The value must be finite, inside the American bounds, and (except BAW on the
    long-dated cell, whose own sigma -> 0 limit is not the deterministic value: documented) within
    1e-6 K of the deterministic sigma = 0 limit."""
    right, S, K, T, r, q = cell
    det = _deterministic_ref(S, K, T, r, q, right)
    for sigma in np.geomspace(1e-11, 1e-6, 26):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            res = _price(S, K, T, r, float(sigma), q, right=right, method=method)
        tag = f"{method} {cell} sigma={sigma:.2e}"
        assert np.isfinite(res.price), f"NaN at {tag}: {res.diagnostics}"
        assert res.diagnostics["status"] == "ok", tag
        intr = max(S - K, 0.0) if right == "call" else max(K - S, 0.0)
        eu = float(_bsm_ref(S, K, T, r, q, float(sigma), right))
        assert res.price >= max(intr, eu) - 1e-9 * K, tag
        assert res.price <= float(_upper_bound(S, K, T, r, q, right)) * (1.0 + 1e-12), tag
        if not (method == "baw" and T == 30.0):
            assert_close(res.price, det, atol=1e-6 * K, label=tag)


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("name", ["S", "T", "r", "sigma", "q"])
@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_nonfinite_inputs_with_greeks_give_nan_greeks_r4_2(method, name, bad):
    """Review r4[2]: with greeks=True a NaN/inf T, r or sigma (or an inf S) raised
    ValueError('bump stencil collapsed') while greeks=False returned NaN. Policy: NaN price AND
    NaN Greeks, status 'nonfinite_input', no exception and no RuntimeWarning."""
    args = dict(S=100.0, K=np.array([90.0, 100.0]), T=1.0, r=0.05, sigma=0.2, q=0.0,
                right="put", method=method)
    args[name] = bad
    if np.isinf(bad):
        # Phase 2 D-inf: +/-inf in any input (S, T, r, sigma, q) now raises ValueError naming
        # the argument (was NaN + status 'nonfinite_input').
        with pytest.raises(ValueError, match=rf"\b{name} must be finite or NaN"):
            apx.price(**args, greeks=True)
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = apx.price(**args, greeks=True)
    assert np.all(np.isnan(res.price))
    assert all(s == "nonfinite_input" for s in res.diagnostics["status"])
    for g in _GREEKS:
        assert np.all(np.isnan(getattr(res.greeks, g))), g


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_nan_strike_with_greeks_is_isolated(method):
    """A NaN strike gives NaN price and Greeks in its own cell only, without warnings."""
    K = np.array([90.0, np.nan, 110.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _price(100.0, K, 1.0, 0.05, 0.2, 0.0, "put", method, greeks=True)
    for g in _GREEKS:
        v = getattr(res.greeks, g)
        assert np.isnan(v[1]) and np.all(np.isfinite(v[[0, 2]])), g


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_spot_zero_greeks_all_nan_strike_no_warning_r4_8(method):
    """Review r4[8]: at S = 0 an all-NaN K made np.nanmin warn 'All-NaN slice encountered'
    (an exception under -W error)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = _price(0.0, np.nan, 1.0, 0.05, 0.2, 0.0, "put", method, greeks=True)
        res2 = _price(0.0, np.array([np.nan, np.nan]), 1.0, 0.05, 0.2, 0.0, "put", method,
                      greeks=True)
    for g in _GREEKS:
        assert np.isnan(getattr(res.greeks, g)) and np.all(np.isnan(getattr(res2.greeks, g)))


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("r,q", [(0.05, 0.0), (-0.02, 0.0), (-0.02, -0.05)])
def test_spot_zero_put_greeks_are_the_stopped_stock_limits(method, r, q):
    """S = 0: the stock stays at 0, so the American put is max_t K e^{-rt}: exercise now for
    r > 0 (delta -1, theta = rho = 0); hold to expiry for r < 0 (delta -e^{-qT}, theta
    r K e^{-rT}, rho -T K e^{-rT}). The (r, q) = (-2%, -5%) cell is a band regime for S > 0, and
    the old S-stencil (S = h > 0) made its delta NaN."""
    K, T = np.array([90.0, 110.0]), 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = _price(0.0, K, T, r, 0.2, q, "put", method, greeks=True).greeks
    if r > 0.0:
        ref = dict(delta=-np.ones(2), gamma=0 * K, vega=0 * K, theta=0 * K, rho=0 * K)
    else:
        er = np.exp(-r * T)
        ref = dict(delta=-np.exp(-q * T) * np.ones(2), gamma=0 * K, vega=0 * K,
                   theta=r * K * er, rho=-T * K * er)
    for name in _GREEKS:
        assert_close(getattr(g, name), ref[name], atol=1e-12, rtol=1e-12, label=name)
    gc = _price(0.0, K, T, r, 0.2, q, "call", method, greeks=True).greeks
    for name in _GREEKS:
        assert_close(getattr(gc, name), 0.0 * K, atol=1e-15, label=f"call {name}")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("right", ["call", "put"])
def test_expiry_greeks_are_the_payoff_limits_r7_6(method, right):
    """Review r7[6]: at T = 0 the Greeks were stencil artefacts (S = K call: gamma 100 = 1/h,
    theta -798.9 from a forward T-step). The payoff limits used by the other pricers:
    delta = w 1[w(S-K) > 0] (1/2 at S = K), gamma = vega = rho = 0, theta NaN at S = K with a
    diagnostic warning. Off the strike theta is the American T -> 0+ limit
    min(w (q S - r K), 0) 1[w(S-K) > 0] (= the European w (qS - rK) unless exercising now is
    optimal, where it is 0; checked against CRR in the next test)."""
    w = 1.0 if right == "call" else -1.0
    K, r, q, sigma = 100.0, 0.03, 0.01, 0.2
    S = np.array([80.0, 100.0, 120.0])
    gs = []
    for s in S:
        res = _price(float(s), K, 0.0, r, sigma, q, right, method, greeks=True)
        gs.append(res.greeks)
        if s == K:
            assert any("T=0" in x for x in res.diagnostics.get("warnings", [])), res.diagnostics
    itm = (w * (S - K) > 0).astype(float)
    ind = np.where(S == K, 0.5, itm)
    theta_ref = np.where(S == K, np.nan, np.minimum(w * (q * S - r * K), 0.0) * itm)
    got = {n: np.array([getattr(g, n) for g in gs]) for n in _GREEKS}
    assert_close(got["delta"], w * ind, atol=1e-15, label="delta")
    for name in ("vega", "rho"):
        assert_close(got[name], 0.0 * S, atol=1e-15, label=name)
    # Phase 2 owner decision R2: gamma at the T = 0, S = K Dirac cell is NaN (was 0)
    assert np.isnan(got["gamma"][1])
    assert_close(got["gamma"][[0, 2]], 0.0, atol=1e-15, label="gamma off the strike")
    assert np.isnan(got["theta"][1])
    assert_close(got["theta"][[0, 2]], theta_ref[[0, 2]], atol=1e-12, label="theta")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("right,r,q,delta_ref", [("call", 0.05, 0.02, 1.0),   # waiting strictly better
                                                 ("put", 0.05, 0.02, -0.5),   # kink: exercise now / never
                                                 ("put", 0.01, 0.05, -1.0),   # waiting strictly better
                                                 ("call", 0.01, 0.05, 0.5),   # kink
                                                 ("call", 0.03, 0.03, 0.5),   # r = q: tie
                                                 ("put", 0.03, 0.03, -0.5)])
def test_sigma0_expiry_on_strike_delta_is_the_T_to_0_limit(method, right, r, q, delta_ref):
    """Verifier follow-up (Phase 1 fix round): at sigma = 0, T = 0, S = K the call delta was the
    half value 0.5 while theta was already the T -> 0+ limit and delta at T = 1e-9 was 1.0.
    The deterministic American value is V = max(0, max_{t<=T} w(S e^{-qt} - K e^{-rt})); at
    S = K the slope dg/dt|_0 = w K (r - q), so if w(r - q) > 0 waiting is strictly better and
    delta -> w e^{-qT} -> w as T -> 0+; otherwise S = K is an exercise-now/never kink and the
    half convention applies (as at every T > 0 in the deterministic branch). Same rule as
    black_scholes at sigma = 0 (I = 1[w(r - q) > 0])."""
    w = 1.0 if right == "call" else -1.0
    K = 100.0
    g0 = _price(K, K, 0.0, r, 0.0, q, right, method, greeks=True).greeks
    assert_close(g0.delta, delta_ref, atol=1e-15, label="delta at T=0")
    assert_close(g0.theta, min(w * K * (q - r), 0.0), atol=1e-12, label="theta at T=0")
    g1 = _price(K, K, 1e-9, r, 0.0, q, right, method, greeks=True).greeks
    assert_close(g1.delta, g0.delta, atol=1e-9, label="delta continuous in T")
    assert_close(g1.theta, g0.theta, atol=1e-6, label="theta continuous in T")


@pytest.mark.crossval
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("right,S,r,q,expect", [("call", 110.0, 0.03, 0.01, -1.9),
                                                ("call", 110.0, 0.01, 0.05, 0.0),
                                                ("put", 90.0, 0.05, 0.0, 0.0),
                                                ("put", 90.0, 0.01, 0.05, -3.5)])
def test_expiry_theta_is_the_american_short_maturity_limit(method, right, S, r, q, expect):
    """The T = 0 theta is the T -> 0+ limit of the AMERICAN value: CRR American at T = 1e-3 and
    2e-3 (500 steps) gives the slope; the European limit w(qS - rK) would be +4.5 / +5.0 in the
    two immediate-exercise cells."""
    K, sigma = 100.0, 0.2
    g = _price(S, K, 0.0, r, sigma, q, right, method, greeks=True).greeks
    crr_slope = (_crr(S, K, 2e-3, r, sigma, q, right, steps=500)
                 - _crr(S, K, 1e-3, r, sigma, q, right, steps=500)) / 1e-3
    assert_close(g.theta, -float(crr_slope), atol=0.02, label="theta vs CRR short-maturity slope")
    assert_close(g.theta, expect, atol=1e-12, label="closed-form limit")


@pytest.mark.crossval
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    "right,S,K,T,r,q",
    [("put", 90.0, 100.0, 1.0, 0.05, 0.0),      # exercise now
     ("call", 100.0, 90.0, 30.0, 0.10, 0.05),   # interior optimal date
     ("call", 100.0, 103.0, 1.0, 0.05, 0.02),   # hold to expiry (forward ITM)
     ("put", 100.0, 100.0, 2.0, -0.02, 0.0)],   # hold to expiry, r < 0 (gated)
)
def test_sigma_zero_greeks_match_the_envelope_theorem_r7_6(method, right, S, K, T, r, q):
    """sigma = 0: Greeks of V = max_t e^{-rt} payoff(S e^{bt}) by the envelope theorem, as the
    binomial engine's independent sigma = 0 American branch computes them; delta and gamma also
    against finite differences of the brute-force max over a time grid written in this file
    (on the interior-optimum cell the date moves with S, so gamma = q e^{-q t*}/(S (r - q))
    = 0.005556, not 0). Old: the vega stencil straddled the deterministic threshold (BAW vega
    6.3e4 on the T = 30 cell, where BAW's own sigma -> 0+ limit is 34.12 vs the deterministic
    27.78)."""
    g = _price(S, K, T, r, 0.0, q, right, method, greeks=True).greeks
    ref = binomial.price(S, K, T, r, 0.0, q, right, style="american", steps=50, greeks=True).greeks
    for name in _GREEKS:
        assert_close(getattr(g, name), getattr(ref, name), atol=1e-9, rtol=1e-9, label=name)
    h = 0.01  # every cell is linear or smooth within +-h of S (nearest kink 0.044 away)
    vu, v0, vd = (_deterministic_ref(x, K, T, r, q, right) for x in (S + h, S, S - h))
    assert_close(g.delta, (vu - vd) / (2.0 * h), rtol=1e-6, atol=1e-8, label="delta vs brute force")
    assert_close(g.gamma, (vu - 2.0 * v0 + vd) / h**2, rtol=1e-3, atol=1e-5,
                 label="gamma vs brute force")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
def test_sigma_zero_spot_kink_greeks_are_not_bump_artefacts_r7_6(method):
    """Review r7[6]: BAW/BjS put at sigma = 0, S = K = 100, T = .5, r = 3%, q = 1% gave gamma 100
    (1/h) and vega 0.092 (V(h)/h with V = O(sigma^2)); binomial/FDM give 0 and 0. Delta at the
    kink uses the half convention and the cell carries a diagnostic warning."""
    res = _price(100.0, 100.0, 0.5, 0.03, 0.0, 0.01, "put", method, greeks=True)
    # Phase 2 owner decision R2: the kink's Dirac gamma is NaN (was 0; binomial/FDM agree)
    assert np.isnan(res.greeks.gamma), res.greeks.gamma
    assert_close(res.greeks.vega, 0.0, atol=1e-15, label="vega")
    assert_close(res.greeks.delta, -0.5, atol=1e-15, label="delta (half convention)")
    assert any("kink" in x for x in res.diagnostics.get("warnings", [])), res.diagnostics


@pytest.mark.crossval
def test_vega_near_the_deterministic_threshold_is_one_sided():
    """sigma = 5e-5 < h = 1e-4 on a non-gated cell: the old clipped stencil used V(0) (the
    deterministic 27.78) against V(1.5e-4) (BAW 34.12): vega ~ 4e4. The stencil must stay on the
    sigma > 0 side. Reference: central difference of the independent BAW in this file."""
    S, K, T, r, q, sigma, d = 100.0, 90.0, 30.0, 0.10, 0.05, 5e-5, 1e-5
    g = _price(S, K, T, r, sigma, q, "call", "baw", greeks=True).greeks
    ref = (_baw_call_ref(S, K, T, r, q, sigma + d)[0]
           - _baw_call_ref(S, K, T, r, q, sigma - d)[0]) / (2.0 * d)
    assert_close(g.vega, ref, rtol=1e-3, atol=1e-3, label="vega at sigma=5e-5")


@pytest.mark.crossval
def test_theta_step_is_at_most_one_percent_of_T_ms27():
    """ERRATA MS-27: near expiry the T-step must be <= 0.01 T. The old rule min(max(1e-4,
    1e-3 T), 0.1 T) used h = 0.1 T at T = 1e-3 (relative bias ~h^2/(8T^2) = 1.3e-3 for the
    sqrt(T) at-the-money value). Non-gated cell (call, r = 0, q = 5%), reference: central
    difference of the independent BAW with h = 1e-3 T."""
    S = K = 100.0
    T, r, q, sigma = 1e-3, 0.0, 0.05, 0.25
    g = _price(S, K, T, r, sigma, q, "call", "baw", greeks=True).greeks
    d = 1e-3 * T
    ref = -(_baw_call_ref(S, K, T + d, r, q, sigma)[0]
            - _baw_call_ref(S, K, T - d, r, q, sigma)[0]) / (2.0 * d)
    assert_close(g.theta, ref, rtol=2e-4, label="theta at T=1e-3")


@pytest.mark.invariant
@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("right,r,q", [("call", 0.05, 0.03), ("call", -0.02, 0.0),
                                       ("call", 0.0, 0.03), ("put", 0.03, 0.0),
                                       ("put", 0.0, -0.03), ("put", 0.02, 0.05)])
def test_gates_are_sharp_outside_the_gate(method, right, r, q):
    """The 'only if' direction of the exact-European gates (ME-08): just outside them
    early exercise has value on an independent CRR lattice, and the code does not take the
    European shortcut."""
    S, T, sigma = 100.0, 1.5, 0.25
    K = np.array([80.0, 100.0, 125.0])
    am = _crr(S, K, T, r, sigma, q, right, steps=400)
    eu = _crr(S, K, T, r, sigma, q, right, steps=400, style="european")
    assert np.max(am - eu) > 1e-3, "lattice: early exercise has value outside the gate"
    res = _price(S, K, T, r, sigma, q, right=right, method=method)
    assert all(s != "gate_european" for s in res.diagnostics["boundary_solver"])
    assert np.all(np.asarray(res.price) > _bsm_ref(S, K, T, r, q, sigma, right) - 1e-12)
