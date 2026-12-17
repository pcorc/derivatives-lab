"""Phase 2 fix round (independent engine review E1, E2, E3, E8): regression tests.

- E1: implicit / explicit finite differences near the forward at low volatility. Their first-order
  time error is (theta_s - 1/2) dt T d2V/dtau2 (theta_s the scheme weight; for a strike at the
  forward d2V/dtau2 ~ (nu/sigma)^2 V / T^2, i.e. numerical diffusion nu^2 dt): the default grid
  left implicit +7.5% / explicit -1.2% at sigma = 0.5% with no diagnostic. Now the default n_time
  is sized for it within the work budget, and a ``diagnostics["warnings"]`` entry naming the
  n_time needed is attached whenever the grid still under-resolves it (any n_time).
- E2: the Courant / resolution gates run before the solve (an all-NaN chain solves nothing), the
  Greek legs are skipped when the base is all NaN, and the low-vol solve no longer spends ~80% of
  its time in subnormal arithmetic inside the LAPACK back-substitution.
- E3: American sigma = 0 vega / rho at the zero-value kink (V = 0 = max_t g(t)): the sigma -> 0+
  limit where it is known in closed form (American = European to first order in sigma), NaN plus a
  warning where it is not (r = q > 0 at S = K); never the plausible 0 of Phase 2 draft.
- E8: heston.price_mc at T = 0 returns the payoff exactly.

Golden values: closed-form Black-Scholes (written here, scipy only) and closed-form sigma -> 0+
limits; lattice slopes are used only as independent-algorithm cross-checks.
"""
from __future__ import annotations

import math
import time

import numpy as np
import pytest
from scipy.stats import norm

from dlab.models import binomial, heston
from dlab.models import finite_difference as fdm
from dlab.tests._helpers import assert_close

PHI0 = 1.0 / math.sqrt(2.0 * math.pi)


def _bsm(S, K, T, r, sigma, q, right):
    """Closed-form generalized BSM price (independent of dlab)."""
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    v = sigma * math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / v
    d2 = d1 - v
    c = S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    if right == "call":
        return c
    return c - S * math.exp(-q * T) + K * math.exp(-r * T)


def _warn_text(res):
    return " | ".join(res.diagnostics.get("warnings", []) or [])


# ---------------------------------------------------------------------------------------------
# E1: implicit / explicit time error near the forward
# ---------------------------------------------------------------------------------------------

S0, T0, R0 = 100.0, 1.0, 0.05
F0 = S0 * math.exp(R0 * T0)
E1_K = np.array([95.0, 100.0, F0, 110.0])


def _e1_check(scheme, sigma, right="call", K=E1_K):
    """Each strike is either within 1e-3 of max(V, 1e-2 A) of BSM (A = 0.4 S sigma sqrt(T), the
    at-the-forward price scale; deep out-of-the-money prices below 1e-2 A are judged absolutely)
    or the call carries a warning naming the n_time needed. Returns (res, rel_err, warned)."""
    res = fdm.price(S0, K, T0, R0, sigma, 0.0, right, scheme=scheme)
    ref = _bsm(S0, K, T0, R0, sigma, 0.0, right)
    A = 0.4 * S0 * sigma * math.sqrt(T0)
    rel = np.abs(np.asarray(res.price) - ref) / np.maximum(ref, 1e-2 * A)
    text = _warn_text(res)
    warned = "n_time" in text and "time error" in text
    return res, rel, warned


@pytest.mark.parametrize("scheme", ["implicit", "explicit"])
@pytest.mark.parametrize("sigma", [0.005, 0.01, 0.02, 0.05, 0.2])
def test_e1_theta_scheme_never_silently_off_by_more_than_1e3(scheme, sigma):
    """Review repro (single strike at the forward): implicit +7.5% (sigma 0.5%), +5.3% (1%),
    +1.4% (2%); explicit -1.2% (0.5%), -0.6% (1%) with no warning on the default grid."""
    for K in (F0, E1_K):
        try:
            res, rel, warned = _e1_check(scheme, sigma, K=K)
        except ValueError as exc:
            # explicit only: the stability bound needs more steps than the work budget allows
            # on this chain (pre-existing, loud, names the n_time needed)
            assert scheme == "explicit" and "n_time >=" in str(exc), exc
            continue
        assert np.all(np.isfinite(rel)), res.diagnostics
        assert warned or np.all(rel <= 1e-3), (scheme, sigma, K, rel, res.diagnostics)


@pytest.mark.parametrize("scheme", ["implicit", "explicit"])
@pytest.mark.parametrize("sigma,K", [(0.01, F0), (0.02, F0), (0.05, E1_K[:3])])
def test_e1_default_grid_resolves_moderate_low_vol_without_warning(scheme, sigma, K):
    """Where the budget allows, the default n_time is sized for the first-order time error at
    the at-the-forward strike (so n_time does not depend on the other strikes of a chain): no
    warning and every strike within 1e-3 (relative to max(V, 1e-2 A)). Out-of-the-money strikes
    can need more (sigma = 5%, K = 110: ~4800 steps; sigma = 2%: ~1e5) and are warned."""
    res, rel, warned = _e1_check(scheme, sigma, K=K)
    assert not warned, res.diagnostics
    assert np.all(rel <= 1e-3), (rel, res.diagnostics)


@pytest.mark.parametrize("right", ["call", "put"])
def test_e1_wide_chain_at_ordinary_vol_is_warned_where_off(right):
    """Implicit, sigma = 20%, K = 50..200: the out-of-the-money wing was up to 2.6% off (K = 165
    call) with no diagnostic on the default grid. Each strike is within 1e-3 or warned."""
    K = np.linspace(50.0, 200.0, 31)
    res = fdm.price(S0, K, T0, R0, 0.2, 0.01, right, scheme="implicit")
    ref = _bsm(S0, K, T0, R0, 0.2, 0.01, right)
    A = 0.4 * S0 * math.exp(-0.01) * 0.2
    rel = np.abs(np.asarray(res.price) - ref) / np.maximum(ref, 1e-2 * A)
    if np.any(rel > 1e-3):
        assert "time error" in _warn_text(res), (rel.max(), res.diagnostics)


def test_e1_chain_and_single_strike_share_n_time():
    """The automatic n_time of implicit / explicit is sized at the at-the-forward strike, so a
    strike priced in a chain (same domain) equals the strike priced alone (R1: the container
    changes, never the number)."""
    K = np.array([90.0, 100.0, 110.0])
    for scheme in ("implicit", "explicit"):
        chain = fdm.price(S0, K, 0.5, R0, 0.25, 0.01, "put", scheme=scheme)
        for i, k in enumerate(K):
            one = fdm.price(S0, k, 0.5, R0, 0.25, 0.01, "put", scheme=scheme)
            assert one.diagnostics["n_time"] == chain.diagnostics["n_time"]
            assert_close(chain.price[i], one.price, rtol=1e-12, atol=1e-12, label=scheme)


def test_e1_warning_names_the_n_time_needed_and_it_suffices():
    """A caller-fixed coarse n_time with the implicit scheme: the warning names an n_time, and
    re-pricing with it removes the warning and the error."""
    sigma = 0.02
    res = fdm.price(S0, F0, T0, R0, sigma, scheme="implicit", n_space=801, n_time=200)
    text = [w for w in res.diagnostics.get("warnings", []) if "time error" in w]
    assert len(text) == 1, res.diagnostics
    n_need = int(text[0].split("n_time >= ")[1].split()[0].rstrip(",;.)"))
    ref = float(_bsm(S0, F0, T0, R0, sigma, 0.0, "call"))
    assert abs(res.price - ref) / ref > 1e-3            # the warned grid is really off
    res2 = fdm.price(S0, F0, T0, R0, sigma, scheme="implicit", n_space=801, n_time=n_need)
    assert "time error" not in _warn_text(res2), res2.diagnostics
    assert abs(res2.price - ref) / ref <= 1e-3


def test_e1_crank_nicolson_default_unchanged_and_unwarned():
    """CN is second order in time: no time-error warning, and the near-forward low-vol cell keeps
    its accuracy (review table: 1.96e-4 at sigma = 0.5%)."""
    res = fdm.price(S0, F0, T0, R0, 0.005)
    assert "time error" not in _warn_text(res)
    ref = float(_bsm(S0, F0, T0, R0, 0.005, 0.0, "call"))
    assert abs(res.price - ref) / ref < 5e-4


# ---------------------------------------------------------------------------------------------
# E2: gates before the solve, no Greek legs on an all-NaN base, subnormal-free solves
# ---------------------------------------------------------------------------------------------


def _count_solves(monkeypatch):
    calls = []
    orig = fdm._solve

    def counted(*a, **k):
        calls.append(1)
        return orig(*a, **k)

    monkeypatch.setattr(fdm, "_solve", counted)
    return calls


def test_e2_courant_gate_rejects_before_solving(monkeypatch):
    """Review repro: sigma = 4e-4 at the forward, greeks=True took ~14 s (five solves on a
    20001 x 1999 grid) to return NaN that the drift-Courant gate knew before solving."""
    calls = _count_solves(monkeypatch)
    t0 = time.perf_counter()
    res = fdm.price(100.0, F0, 1.0, 0.05, 4e-4, greeks=True)
    dt = time.perf_counter() - t0
    assert math.isnan(res.price) and "Courant" in res.diagnostics.get("error", "")
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        assert math.isnan(getattr(res.greeks, f)), f
    assert calls == [], "no grid may be solved when every strike fails a pre-solve gate"
    assert dt < 2.0, dt


def test_e2_greek_legs_skipped_when_every_strike_is_nan(monkeypatch):
    """A chain whose strikes all fail the resolution gate (dx > sigma sqrt(T) near the forward):
    zero solves, NaN Greeks, the gate's error text."""
    calls = _count_solves(monkeypatch)
    res = fdm.price(100.0, np.array([100.0 * math.exp(0.05 * 0.01)]), 0.01, 0.05, 0.01,
                    n_space=5, n_time=10, greeks=True)
    assert np.all(np.isnan(res.price)), res.diagnostics
    assert np.all(np.isnan(res.greeks.vega)) and np.all(np.isnan(res.greeks.rho))
    assert "error" in res.diagnostics
    assert calls == []


def test_e2_no_greek_legs_when_the_solved_base_is_all_nan(monkeypatch):
    """Non-monotone cell (test_fdm_binomial's bounds-gate market, single strike, n_space = 61:
    cell Peclet 2.9): the put 2 sd out of the money comes back outside the static bounds and is
    NaN after the solve; with greeks=True its four Greek legs used to be solved anyway. Now one
    solve."""
    calls = _count_solves(monkeypatch)
    S, T, r, sigma = 100.0, 5.0, 0.20, 0.05
    K = S * math.exp(r * T) * math.exp(-2.0 * sigma * math.sqrt(T))
    res = fdm.price(S, np.array([K]), T, r, sigma, 0.0, "put", n_space=61, n_time=50,
                    greeks=True)
    assert np.isnan(res.price[0]) and "no-arbitrage" in res.diagnostics["error"]
    assert all(np.isnan(getattr(res.greeks, f)[0]) for f in ("delta", "vega", "rho", "theta"))
    assert len(calls) == 1


def test_e2_partial_gate_still_solves_the_resolved_strikes(monkeypatch):
    """Only the gated strikes are NaN; the others are solved (one base solve + four legs)."""
    calls = _count_solves(monkeypatch)
    K = np.array([100.0 * math.exp(0.05), 300.0])
    res = fdm.price(100.0, K, 1.0, 0.05, 0.05, n_space=41, n_time=50, greeks=True)
    assert math.isnan(res.price[0]) and math.isfinite(res.price[1]), res.diagnostics
    assert len(calls) == 5


@pytest.fixture(scope="module")
def low_vol_forward_run():
    """(result, seconds) of fdm.price(100, 100 e^0.05, 1, 0.05, 1e-3, greeks=True), solved once."""
    t0 = time.perf_counter()
    res = fdm.price(100.0, F0, 1.0, 0.05, 1e-3, greeks=True)
    return res, time.perf_counter() - t0


@pytest.mark.slow
def test_e2_low_vol_forward_greeks_values(low_vol_forward_run):
    """Review repro on the 9117 x 4300 grid: same grid, same numbers (vs BSM) after the subnormal fix."""
    res, _ = low_vol_forward_run
    assert res.diagnostics["n_space"] == 9117 and res.diagnostics["n_time"] == 4300
    ref = float(_bsm(100.0, F0, 1.0, 0.05, 1e-3, 0.0, "call"))
    assert abs(res.price - ref) < 1e-5


@pytest.mark.slow
@pytest.mark.performance
def test_e2_low_vol_forward_greeks_runtime(low_vol_forward_run):
    """The same call took 13.8 s (35 s on a loaded CI box), ~80% of it subnormal arithmetic in the LAPACK
    back-substitution; now about 6 s on the development machine, so the bound is report-only on shared runners."""
    _, dt = low_vol_forward_run
    assert dt < 8.0, dt


def test_e2_subnormal_free_solve_matches_phase2_values():
    """The solve carries a tiny constant offset (an exact discrete solution) so the Gaussian
    tails never enter subnormal range; prices are unchanged to rounding and never negative from
    the offset (deep out-of-the-money cells are exact zeros or positive)."""
    K = np.array([90.0, 100.0, F0, 110.0, 130.0])
    res = fdm.price(100.0, K, 1.0, 0.05, 0.01)
    ref = _bsm(100.0, K, 1.0, 0.05, 0.01, 0.0, "call")
    assert np.all(np.asarray(res.price) >= 0.0)
    assert_close(res.price, ref, atol=2e-3 * 0.4 * 100 * 0.01, label="chain vs BSM")


# ---------------------------------------------------------------------------------------------
# E3: American sigma = 0 at the zero-value kink
# ---------------------------------------------------------------------------------------------


def _crr(*a, **k):
    return binomial.price(*a, style="american", steps=51, method="crr", greeks=True, **k)


def _lr(*a, **k):
    return binomial.price(*a, style="american", steps=51, method="lr", greeks=True, **k)


def _fdm(*a, **k):
    return fdm.price(*a, style="american", greeks=True, **k)


_AM = {"crr": _crr, "lr": _lr, "fdm": _fdm}


def _lr_slope(S, K, T, r, q, right, sigma=1e-3):
    """Independent-algorithm cross-check: LR lattice American value / sigma at small sigma."""
    return binomial.price(S, K, T, r, sigma, q, right, style="american", steps=2001,
                          method="lr").price / sigma


@pytest.mark.parametrize("eng", sorted(_AM))
@pytest.mark.parametrize("right", ["call", "put"])
def test_e3_r_eq_q_zero_vega_rho_are_the_sigma0_plus_limits(eng, right):
    """Review repro: binomial.price(100, 100, 0.5, 0, 0, 0, call, american).greeks.vega was 0;
    with r = q = 0 the American equals the European, so the sigma -> 0+ limits are the BSM
    forward-kink ones: vega S sqrt(T) phi(0) = 28.209, rho w K T/2, delta w/2, theta 0."""
    w = 1.0 if right == "call" else -1.0
    S = K = 100.0
    T = 0.5
    res = _AM[eng](S, K, T, 0.0, 0.0, 0.0, right)
    g = res.greeks
    vega = S * math.sqrt(T) * PHI0
    assert_close(g.vega, vega, rtol=1e-12, label="vega")
    assert_close(g.rho, w * K * T / 2.0, rtol=1e-12, label="rho")
    assert_close(g.delta, w * 0.5, rtol=1e-12, label="delta")
    assert_close(g.theta, 0.0, atol=1e-12, label="theta")
    assert math.isnan(g.gamma)
    assert res.price == 0.0
    if eng == "lr":
        assert_close(_lr_slope(S, K, T, 0.0, 0.0, right), vega, rtol=1e-4, label="LR slope")


@pytest.mark.parametrize("eng", sorted(_AM))
def test_e3_forward_kink_at_expiry_call_q0_is_european(eng):
    """Call, q = 0, r = 5% (never exercised early: American = European), S e^{-qT} = K e^{-rT}:
    the zero-value kink at t* = T. sigma -> 0+ limits: vega S sqrt(T) phi(0), delta 1/2,
    rho K T e^{-rT}/2, theta -r K e^{-rT}/2 (= -g'(T)/2)."""
    T, r = 0.5, 0.05
    K = 100.0
    S = K * math.exp(-r * T)
    g = _AM[eng](S, K, T, r, 0.0, 0.0, "call").greeks
    assert_close(g.vega, S * math.sqrt(T) * PHI0, rtol=1e-12, label="vega")
    assert_close(g.delta, 0.5, rtol=1e-12, label="delta")
    assert_close(g.rho, K * T * math.exp(-r * T) / 2.0, rtol=1e-12, label="rho")
    assert_close(g.theta, -r * K * math.exp(-r * T) / 2.0, rtol=1e-12, label="theta")
    assert math.isnan(g.gamma)


@pytest.mark.parametrize("eng", sorted(_AM))
def test_e3_forward_kink_at_expiry_put_r0_is_european(eng):
    """Put, r = 0, q = 4% (never exercised early), S e^{-qT} = K: vega K sqrt(T) phi(0),
    delta -e^{-qT}/2, rho -K T/2, theta -q S e^{-qT}/2."""
    T, q, K = 0.5, 0.04, 100.0
    S = K * math.exp(q * T)
    res = _AM[eng](S, K, T, 0.0, 0.0, q, "put")
    g = res.greeks
    assert_close(g.vega, K * math.sqrt(T) * PHI0, rtol=1e-12, label="vega")
    assert_close(g.delta, -math.exp(-q * T) / 2.0, rtol=1e-12, label="delta")
    assert_close(g.rho, -K * T / 2.0, rtol=1e-12, label="rho")
    assert_close(g.theta, -q * S * math.exp(-q * T) / 2.0, rtol=1e-12, label="theta")
    if eng == "lr":
        assert_close(_lr_slope(S, K, T, 0.0, q, "put"), K * math.sqrt(T) * PHI0, rtol=1e-3,
                     label="LR slope")


@pytest.mark.parametrize("eng", sorted(_AM))
@pytest.mark.parametrize("right", ["call", "put"])
def test_e3_r_eq_q_positive_has_no_closed_form_limit_nan_and_warning(eng, right):
    """r = q = 3% at S = K: g(t) = 0 for every t; the sigma -> 0+ value is sigma S
    sup_tau E[e^{-q tau} W_tau^+], an optimal-stopping constant with an early-exercise premium
    (LR slope 27.864 vs the European 27.789, review: BAW ~27.8). No closed form: vega and rho are
    NaN with a warning (Phase 2 draft: 0)."""
    res = _AM[eng](100.0, 100.0, 0.5, 0.03, 0.0, 0.03, right)
    assert math.isnan(res.greeks.vega) and math.isnan(res.greeks.rho), res.greeks
    text = _warn_text(res)
    assert "vega" in text and "rho" in text and "NaN" in text, text
    if eng == "lr":   # the European value would indeed be wrong
        euro = 100.0 * math.exp(-0.015) * math.sqrt(0.5) * PHI0
        slope = _lr_slope(100.0, 100.0, 0.5, 0.03, 0.03, right)
        assert slope - euro > 0.05, (slope, euro)


def test_e3_dead_side_exercise_kink_vega_stays_zero():
    """Put S = K, r = 3% > q = 1%: g(0) = 0 > g(t) for t > 0 (g'(0) < 0); the value is O(sigma^2)
    so the sigma -> 0+ vega is 0 (V/sigma -> 0 linearly in sigma on the LR lattice)."""
    res = binomial.price(100.0, 100.0, 0.5, 0.03, 0.0, 0.01, "put", style="american",
                         greeks=True)
    assert res.greeks.vega == 0.0 and res.greeks.rho == 0.0
    s1 = _lr_slope(100.0, 100.0, 0.5, 0.03, 0.01, "put", sigma=2e-3)
    s2 = _lr_slope(100.0, 100.0, 0.5, 0.03, 0.01, "put", sigma=1e-3)
    assert s2 < 0.6 * s1 and s2 < 1.0, (s1, s2)


# ---------------------------------------------------------------------------------------------
# E8: heston.price_mc at expiry
# ---------------------------------------------------------------------------------------------

HP = dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)


@pytest.mark.parametrize("right", ["call", "put"])
def test_e8_heston_mc_expiry_is_the_exact_payoff(right):
    """Review repro: heston.price_mc(T=0, S=K) returned 4.3e-14 (exp(log S) != S)."""
    K = np.array([90.0, 100.0, 110.0])
    res = heston.price_mc(100.0, K, 0.0, 0.05, 0.01, right, n_paths=1000, n_steps=4, **HP)
    w = 1.0 if right == "call" else -1.0
    assert np.array_equal(res.price, np.maximum(w * (100.0 - K), 0.0)), res.price
    assert np.array_equal(res.stderr, np.zeros(3))
    scalar = heston.price_mc(100.0, 100.0, 0.0, 0.05, 0.01, right, n_paths=1000, **HP)
    assert scalar.price == 0.0 and type(scalar.price) is float
    assert scalar.measure == "Q-model:heston" and scalar.model_id == "heston_mc"
