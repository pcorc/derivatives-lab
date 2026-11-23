"""Rational-bounds report: non-uniform convexity, optional S/T, duplicate strikes (plan Phase 1).

Defects reproduced first (they failed against the pre-Phase-1 ``dlab/diagnostics.py``):
- ``np.diff(C, 2)`` convexity is wrong on non-uniform strikes: false positive on an arbitrage-free
  BSM chain (ERRATA ME-11) and false negative on a real butterfly arbitrage;
- S and T defaulted to NaN, so omitting them produced false bound/parity violations;
- duplicate strikes divided by zero instead of raising.

Golden prices come from an independent Black-Scholes oracle written here with ``math.erfc``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.diagnostics import rational_bounds_report
from dlab.tests._helpers import assert_close

_SQRT2 = math.sqrt(2.0)


def _ncdf(z: float) -> float:
    return 0.5 * math.erfc(-z / _SQRT2)


def _bs(S, K, T, r, sigma, q, right):
    A, B = S * math.exp(-q * T), K * math.exp(-r * T)
    v = sigma * math.sqrt(T)
    d1 = (math.log(A / B) + 0.5 * v * v) / v
    d2 = d1 - v
    if right == "call":
        return A * _ncdf(d1) - B * _ncdf(d2)
    return B * _ncdf(-d2) - A * _ncdf(-d1)


def _chain(K, S=100.0, T=1.0, r=0.05, sigma=0.20, q=0.0):
    C = np.array([_bs(S, k, T, r, sigma, q, "call") for k in K])
    P = np.array([_bs(S, k, T, r, sigma, q, "put") for k in K])
    return C, P


ME11_K = np.array([80.0, 81.0, 100.0, 101.0, 130.0])


# ---------------------------------------------------------------------------
# ME-11: convexity on non-uniform strikes
# ---------------------------------------------------------------------------

@pytest.mark.replication
def test_me11_nonuniform_bsm_chain_is_not_flagged():
    """ME-11 (exact reproduction): BSM S=100, r=5%, sigma=20%, T=1, K=[80,81,100,101,130] is
    arbitrage-free; the old np.diff(C,2) check flagged 'call_convex_in_K'."""
    C, P = _chain(ME11_K)
    # Re-verify the ERRATA numbers independently: raw second differences are [-12.44, 12.77, -7.77]
    assert_close(np.diff(C, 2), [-12.44, 12.77, -7.77], atol=6e-3, label="ME-11 raw 2nd differences")
    # ... while the divided-difference slopes are non-decreasing (the chain is convex in K)
    assert np.all(np.diff(np.diff(C) / np.diff(ME11_K)) > 0)
    rep = rational_bounds_report(ME11_K, C, P, S=100.0, T=1.0, r=0.05, q=0.0)
    assert rep["passed"], rep["violations"]
    assert any(c.startswith("call_convex_in_K") for c in rep["checks_run"])
    assert any(c.startswith("put_convex_in_K") for c in rep["checks_run"])


def test_nonuniform_put_chain_is_not_flagged():
    """ME-11 applies to the put convexity check too (old code used np.diff(P, 2))."""
    _, P = _chain(ME11_K)
    assert np.any(np.diff(P, 2) < 0)  # the old check's failure mode is present in the data
    rep = rational_bounds_report(ME11_K, put_prices=P, S=100.0, T=1.0, r=0.05)
    assert rep["passed"], rep["violations"]


def test_nonuniform_butterfly_arbitrage_is_caught():
    """False negative of np.diff(C,2): K=[80,100,101], slopes -0.5 then -0.6 (concave) but
    C2 - 2 C1 + C0 = +9.4 > 0. The divided-difference check must flag it."""
    K = np.array([80.0, 100.0, 101.0])
    C = np.array([25.0, 15.0, 14.4])
    assert np.diff(C, 2)[0] > 0  # the old check would pass
    rep = rational_bounds_report(K, C, S=100.0, T=1.0, r=0.05)
    assert not rep["passed"]
    assert rep["violations"] == ["call_convex_in_K (no butterfly arb)"]


def test_put_butterfly_arbitrage_is_caught_on_nonuniform_ladder():
    K = np.array([80.0, 100.0, 101.0])
    P = np.array([1.0, 6.0, 6.2])  # slopes 0.25 then 0.20: concave -> butterfly arbitrage
    rep = rational_bounds_report(K, put_prices=P, S=100.0, T=1.0, r=0.05)
    assert rep["violations"] == ["put_convex_in_K"]


def test_convexity_tolerance_is_in_slope_units():
    """tol is compared with the change in divided-difference slope (dimensionless)."""
    K = np.array([90.0, 100.0, 110.0])
    C = np.array([15.0, 10.0, 5.0])  # linear: slope change 0
    C_bad = C.copy()
    C_bad[1] += 1e-3  # slope change = -2e-4
    assert rational_bounds_report(K, C_bad, tol=1e-3)["passed"]
    rep = rational_bounds_report(K, C_bad, tol=1e-5)
    assert rep["violations"] == ["call_convex_in_K (no butterfly arb)"]


# ---------------------------------------------------------------------------
# optional S and T
# ---------------------------------------------------------------------------

def test_omitted_S_and_T_skip_dependent_checks_instead_of_failing():
    """Old defaults S = T = NaN made every bound/parity check fail. Now they are skipped and listed."""
    C, P = _chain(ME11_K)
    rep = rational_bounds_report(ME11_K, C, P)
    assert rep["passed"], rep["violations"]
    assert "checks_skipped" in rep
    run, skipped = rep["checks_run"], rep["checks_skipped"]
    assert not set(run) & set(skipped)
    model_free = {"call_monotone_decreasing_in_K", "call_convex_in_K (no butterfly arb)",
                  "put_monotone_increasing_in_K", "put_convex_in_K"}
    assert set(run) == model_free
    assert len(skipped) == 7
    assert any(s.startswith("call_lower_bound") for s in skipped)
    assert "european_put_call_parity" in skipped


def test_omitted_T_with_S_given_skips_discounted_checks():
    """Every check that uses e^{-rT} or e^{-qT} needs T; S alone runs nothing extra."""
    C, P = _chain(ME11_K)
    rep_none = rational_bounds_report(ME11_K, C, P)
    rep_S = rational_bounds_report(ME11_K, C, P, S=100.0)
    assert rep_S["passed"]
    assert set(rep_S["checks_run"]) == set(rep_none["checks_run"])


def test_T_without_S_runs_strike_only_discounted_checks():
    C, P = _chain(ME11_K)
    rep = rational_bounds_report(ME11_K, C, P, T=1.0, r=0.05)
    assert rep["passed"], rep["violations"]
    assert "call_strike_slope >= -e^-rT" in rep["checks_run"]
    assert "put_upper_bound P <= K e^-rT" in rep["checks_run"]
    assert "european_put_call_parity" in rep["checks_skipped"]


def test_all_checks_run_when_S_and_T_given():
    C, P = _chain(ME11_K)
    rep = rational_bounds_report(ME11_K, C, P, S=100.0, T=1.0, r=0.05)
    assert rep["checks_skipped"] == []
    assert len(rep["checks_run"]) == 11


def test_parity_uses_carry_with_dividend_yield():
    """ME-15 guard: residual is C - P - (S e^{-qT} - K e^{-rT}); a q > 0 chain passes."""
    K = np.linspace(70.0, 130.0, 9)
    C, P = _chain(K, q=0.04)
    rep = rational_bounds_report(K, C, P, S=100.0, T=1.0, r=0.05, q=0.04)
    assert rep["passed"], rep["violations"]


def test_lower_bound_violation_is_caught_when_S_T_given():
    K = np.array([80.0, 100.0, 120.0])
    C, _ = _chain(K)
    C[0] = 15.0  # below S - K e^{-rT} = 23.90
    rep = rational_bounds_report(K, C, S=100.0, T=1.0, r=0.05)
    assert "call_lower_bound C >= max(0, S e^-qT - K e^-rT)" in rep["violations"]


# ---------------------------------------------------------------------------
# input validation
# ---------------------------------------------------------------------------

def test_duplicate_strikes_raise():
    """Old code divided by zero (inf/NaN slopes). Duplicate strikes are ambiguous input: ValueError."""
    K = np.array([90.0, 100.0, 100.0, 110.0])
    C = np.array([12.0, 6.0, 6.0, 2.0])
    with pytest.raises(ValueError, match="duplicate"):
        rational_bounds_report(K, C)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        rational_bounds_report(np.array([90.0, 100.0, 110.0]), np.array([1.0, 2.0]))


@pytest.mark.parametrize("kw", [dict(S=-1.0), dict(T=-0.5)])
def test_negative_S_or_T_raise(kw):
    with pytest.raises(ValueError):
        rational_bounds_report(np.array([90.0, 100.0]), np.array([12.0, 6.0]), **kw)


def test_unsorted_strikes_are_sorted_with_their_prices():
    K = np.linspace(60.0, 140.0, 9)
    C, P = _chain(K)
    perm = np.array([4, 0, 8, 2, 6, 1, 7, 3, 5])
    rep = rational_bounds_report(K[perm], C[perm], P[perm], S=100.0, T=1.0, r=0.05)
    assert rep["passed"], rep["violations"]
