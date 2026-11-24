"""Phase-1 regression and validation tests: finite-difference (Model 4) and binomial (Model 2).

Defects covered (IMPLEMENTATION_PLAN §1.2; ERRATA MS-06, MS-22, MS-23, MS-27, MS-30):
- FDM Dirichlet boundary evaluated at calendar time T - tau instead of time-to-expiry tau (MS-22).
- FDM explicit scheme silently returned ~-8e232 when unstable (MS-06 positivity condition), and
  still diverged when an off-diagonal weight was negative (MS-30: all of p_u, p_m, p_d >= 0).
- FDM tiny sigma: negative / wall-driven prices; drift-dominated American cells whose domain
  missed the early-exercise boundary.
- FDM / binomial vega bump: a clipped sigma leg was divided by 2h instead of the step taken.
- FDM grid-read theta: first-order, and silently 0 when n_time = 1.
- Binomial: non-scalar S/T/r/sigma/q raised an obscure TypeError; steps < 3 crashed the tree
  Greeks; a typo in ``style`` silently priced European; the CRR minimum-steps search looped
  forever for tiny sigma; LR theta used h_T up to T/2 (MS-27); LR Greek legs in the
  no-arbitrage dead zone raised although the price succeeded.
- Both: input policy (docs/conventions.md §5), S = 0 limits, sigma = 0 and T = 0 American limits,
  NaN propagation, the pre-Phase-1 return-shape rule (one element -> Python float).

Golden values come from the closed-form generalized BSM written below (``_bsm``), from a
brute-force deterministic-exercise search (``_american_zero_vol``) and from an independent CRR
lattice written here (``_crr_american``), never from the code under test.
"""
from __future__ import annotations

import json
import math
import os
import pathlib
import re
import subprocess
import sys
import warnings

import numpy as np
import pytest
from scipy.stats import norm

from dlab.models import binomial
from dlab.models import finite_difference as fdm
from dlab.tests._helpers import assert_close, loglog_slope

# ---------------------------------------------------------------------------
# independent oracles (written here, not imported from dlab)
# ---------------------------------------------------------------------------


def _bsm(S, K, T, r, sigma, q, right):
    """Closed-form generalized BSM price and raw-calculus Greeks (theta = dV/dt per year)."""
    S, K = np.asarray(S, dtype=float), np.asarray(K, dtype=float)
    sq = math.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sq)
    d2 = d1 - sigma * sq
    dfq, dfr = math.exp(-q * T), math.exp(-r * T)
    phi = norm.pdf(d1)
    if right == "call":
        price = S * dfq * norm.cdf(d1) - K * dfr * norm.cdf(d2)
        delta = dfq * norm.cdf(d1)
        theta = (-S * dfq * phi * sigma / (2 * sq) - r * K * dfr * norm.cdf(d2)
                 + q * S * dfq * norm.cdf(d1))
        rho = K * T * dfr * norm.cdf(d2)
    else:
        price = K * dfr * norm.cdf(-d2) - S * dfq * norm.cdf(-d1)
        delta = -dfq * norm.cdf(-d1)
        theta = (-S * dfq * phi * sigma / (2 * sq) + r * K * dfr * norm.cdf(-d2)
                 - q * S * dfq * norm.cdf(-d1))
        rho = -K * T * dfr * norm.cdf(-d2)
    gamma = dfq * phi / (S * sigma * sq)
    vega = S * dfq * phi * sq
    return {"price": price, "delta": delta, "gamma": gamma, "vega": vega, "theta": theta,
            "rho": rho}


def _american_zero_vol(S, K, T, r, q, right, n=400_001):
    """sigma = 0 American value by brute-force search over the exercise time on a fine grid:
    max_t e^{-rt} payoff(S e^{(r-q)t})."""
    t = np.linspace(0.0, T, n)
    fwd = S * np.exp((r - q) * t)
    pay = np.maximum(fwd - K, 0.0) if right == "call" else np.maximum(K - fwd, 0.0)
    return float(np.max(np.exp(-r * t) * pay))


def _crr_american(S, K, T, r, sigma, q, right, n):
    """Independent textbook CRR American lattice (no dlab code)."""
    dt = T / n
    u = math.exp(sigma * math.sqrt(dt))
    d = 1.0 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    assert 0.0 < p < 1.0, p
    disc = math.exp(-r * dt)
    w = 1.0 if right == "call" else -1.0
    V = np.maximum(w * (S * u ** (2 * np.arange(n + 1) - n) - K), 0.0)
    for i in range(n - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])
        V = np.maximum(V, w * (S * u ** (2 * np.arange(i + 1) - i) - K))
    return float(V[0])


def _american_reference(S, K, T, r, sigma, q, right, n=2000):
    """CRR American, odd/even averaged and Richardson-extrapolated in 1/n (n and n/2 steps)."""
    def avg(m):
        return 0.5 * (_crr_american(S, K, T, r, sigma, q, right, m)
                      + _crr_american(S, K, T, r, sigma, q, right, m + 1))
    return 2.0 * avg(n) - avg(n // 2)


def _f(x):
    return float(np.asarray(x))


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_oracle_theta_is_minus_dV_dT(right):
    """The oracle itself: theta = dV/dt = -dV/dT (conventions §2), by a central FD in T."""
    T, h = 0.8, 1e-5
    o = _bsm(100.0, 105.0, T, 0.05, 0.25, 0.02, right)
    up = _bsm(100.0, 105.0, T + h, 0.05, 0.25, 0.02, right)["price"]
    dn = _bsm(100.0, 105.0, T - h, 0.05, 0.25, 0.02, right)["price"]
    assert_close(o["theta"], -(up - dn) / (2 * h), atol=1e-6, rtol=1e-6, label="oracle theta")


# ---------------------------------------------------------------------------
# FDM defect 1 — Dirichlet boundary at time-to-expiry tau (MS-22)
# ---------------------------------------------------------------------------

_BC_CASES = [
    # (right, T, r, q, sigma): drift-dominated, long-dated cells where the walls carry value
    ("call", 10.0, 0.15, 0.00, 0.10),  # original code: max |err| 8.85 over the chain
    ("put", 10.0, 0.05, 0.20, 0.10),   # original code: max |err| 10.59
    ("call", 5.0, 0.10, 0.00, 0.15),   # original code: max |err| 6.9e-3
]


@pytest.mark.crossval
@pytest.mark.parametrize("right,T,r,q,sigma", _BC_CASES)
def test_fdm_boundary_uses_time_to_expiry_chain(right, T, r, q, sigma):
    """MS-22: the wall values must use remaining time tau, not calendar time T - tau."""
    KS = np.array([60.0, 80.0, 100.0, 125.0, 160.0])
    got = np.asarray(fdm.price(100.0, KS, T, r, sigma, q, right, n_space=401, n_time=200).price)
    ref = _bsm(100.0, KS, T, r, sigma, q, right)["price"]
    assert_close(got, ref, atol=2e-3, rtol=1e-4, label=f"FDM {right} T={T} vs BSM")


@pytest.mark.crossval
def test_fdm_boundary_uses_time_to_expiry_single_strike():
    """MS-22: T=2, r=15%, sigma=10% ATM call; original code was off by 3.8e-2."""
    got = _f(fdm.price(100.0, 100.0, 2.0, 0.15, 0.10, 0.0, "call", n_space=401, n_time=200).price)
    ref = float(_bsm(100.0, 100.0, 2.0, 0.15, 0.10, 0.0, "call")["price"])
    assert_close(got, ref, atol=2e-3, label="FDM T=2 ATM call vs BSM")


# ---------------------------------------------------------------------------
# FDM defect 2 — explicit-scheme stability guard (MS-06)
# ---------------------------------------------------------------------------


def test_fdm_explicit_unstable_raises_with_min_n_time():
    """MS-06: dt*(sigma^2/dx^2 + r) > 1 must raise (original returned -8.0e232 at n_time=200)."""
    S = K = 100.0
    T, r, sigma = 1.0, 0.05, 0.20
    n_space = 401
    # independent grid arithmetic: ATM half-width 5 sigma sqrt(T), dx = 2*half/(n_space-1)
    dx = 2 * 5 * sigma * math.sqrt(T) / (n_space - 1)
    n_min = math.ceil(T * (sigma**2 / dx**2 + r) - 1e-9)
    assert n_min == 1601
    with pytest.raises(ValueError, match=r"n_time") as exc:
        fdm.price(S, K, T, r, sigma, 0.0, "call", n_space=n_space, n_time=200, scheme="explicit")
    m = re.search(r"n_time\s*>=\s*(\d+)", str(exc.value))
    assert m is not None, str(exc.value)
    assert int(m.group(1)) == n_min


def test_fdm_explicit_at_min_n_time_is_stable_and_accurate():
    """MS-06: at the minimum n_time the explicit scheme is positive and converges to BSM."""
    got = _f(fdm.price(100.0, 100.0, 1.0, 0.05, 0.20, 0.0, "call", n_space=401, n_time=1601,
                       scheme="explicit").price)
    ref = float(_bsm(100.0, 100.0, 1.0, 0.05, 0.20, 0.0, "call")["price"])
    assert_close(got, ref, atol=1e-3, label="explicit at n_time_min")


@pytest.mark.parametrize("r,q,weight", [(0.10, 0.0, "p_d"), (0.0, 0.10, "p_u")])
def test_fdm_monotonicity_warning_names_the_negative_weight(r, q, weight):
    """MS-06/MS-30: dx > sigma^2/|nu| makes a central weight negative. Implicit/CN flag it (and
    name the weight: p_d when nu > 0, p_u when nu < 0); the explicit scheme refuses (ValueError)."""
    sigma = 0.10
    nu = r - q - 0.5 * sigma**2
    dx = 2 * 5 * sigma * 1.0 / (9 - 1)  # n_space=9, ATM half-width 5 sigma sqrt(T)
    assert 1.0 < abs(nu) * dx / sigma**2 <= 3.0  # premise (computed independently): 1.19 / 1.31
    res = fdm.price(100.0, 100.0, 1.0, r, sigma, q, "call", n_space=9, n_time=10)
    msg = res.diagnostics["monotonicity_warning"]
    assert weight in msg and ({"p_d", "p_u"} - {weight}).pop() not in msg, msg
    with pytest.raises(ValueError, match=r"n_space\s*>=\s*\d+"):
        fdm.price(100.0, 100.0, 1.0, r, sigma, q, "call", n_space=9, n_time=10,
                  scheme="explicit")
    fine = fdm.price(100.0, 100.0, 1.0, r, sigma, q, "call", n_space=401, n_time=200)
    assert "monotonicity_warning" not in fine.diagnostics


def _atm_half(T, sigma, KS=(100.0,), S=100.0):
    """Independent half-width of the European grid: max(5 w, max|ln K/S| + 3 w), w = sigma sqrt T."""
    w = sigma * math.sqrt(T)
    return max(5.0 * w, max(abs(math.log(k / S)) for k in KS) + 3.0 * w)


# Cells the centre-weight-only guard accepted (n_time = its own minimum) although p_d < 0; the
# original scheme returned garbage there (review evidence, ERRATA MS-30):
#   n_space=401, T=1, r=5%, sigma=0.1%: -7.762e10 (BSM 4.87706)
#   n_space=41,  T=1, r=20%, sigma=4%:  18.22417 (BSM 18.12692)
#   n_space=41,  T=.5, r=5%, sigma=.5%: put -1.52691 (BSM 0)
#   n_space=201, T=2, r=20%, sigma=.5%: -3.70e172
_MS30_CELLS = [
    (401, 1.0, 0.05, 0.001, "call"),
    (41, 1.0, 0.20, 0.04, "call"),
    (41, 0.5, 0.05, 0.005, "put"),
    (201, 2.0, 0.20, 0.005, "call"),
]


@pytest.mark.parametrize("n_space,T,r,sigma,right", _MS30_CELLS)
def test_fdm_explicit_refuses_negative_off_diagonal_weight(n_space, T, r, sigma, right):
    """MS-30: explicit needs ALL of p_u, p_m, p_d >= 0, i.e. also dx <= sigma^2/|nu|. The old guard
    only checked the centre weight and returned the garbage listed above. The error must name the
    minimum n_space (ceil(2 L |nu| / sigma^2) + 1, odd)."""
    half = _atm_half(T, sigma)
    dx = 2.0 * half / (n_space - 1)
    nu = r - 0.5 * sigma**2
    n_time = math.ceil(T * (sigma**2 / dx**2 + r))  # the old guard's own minimum: it passed
    assert abs(nu) * dx > sigma**2  # premise: p_d < 0
    with pytest.raises(ValueError, match=r"n_space\s*>=\s*\d+") as exc:
        fdm.price(100.0, 100.0, T, r, sigma, 0.0, right, n_space=n_space, n_time=n_time,
                  scheme="explicit")
    ns_min = math.ceil(2.0 * half * abs(nu) / sigma**2) + 1
    ns_min += 1 - ns_min % 2
    got = int(re.search(r"n_space\s*>=\s*(\d+)", str(exc.value)).group(1))
    assert got == ns_min, (got, ns_min, str(exc.value))


def test_fdm_explicit_at_the_ms30_minimum_grid_converges():
    """At the grid the MS-30 message asks for, the explicit scheme is monotone (no garbage: the
    old answer at n_space=41 was 18.22417 vs BSM 18.12692) and converges to BSM at first order in
    dt (measured errors 6.2e-2 at the minimum n_time = 26, 7.8e-3 at 8x that)."""
    T, r, sigma = 1.0, 0.20, 0.04
    with pytest.raises(ValueError, match="n_space") as exc:
        fdm.price(100.0, 100.0, T, r, sigma, 0.0, "call", n_space=41, n_time=17, scheme="explicit")
    msg = str(exc.value)
    ns = int(re.search(r"n_space\s*>=\s*(\d+)", msg).group(1))
    nt = int(re.search(r"n_time\s*>=\s*(\d+)", msg).group(1))
    ref = float(_bsm(100.0, 100.0, T, r, sigma, 0.0, "call")["price"])
    mult = [1, 2, 4, 8]
    errs = [_f(fdm.price(100.0, 100.0, T, r, sigma, 0.0, "call", n_space=ns, n_time=m * nt,
                         scheme="explicit").price) - ref for m in mult]
    assert abs(errs[0]) < 0.1 and abs(errs[-1]) < 1e-2, errs
    slope = loglog_slope([T / (m * nt) for m in mult], errs)
    assert 0.8 <= slope <= 1.2, (slope, errs)
    with pytest.raises(ValueError, match="n_time"):  # one step fewer violates p_m >= 0
        fdm.price(100.0, 100.0, T, r, sigma, 0.0, "call", n_space=ns, n_time=nt - 1,
                  scheme="explicit")


def test_fdm_explicit_greeks_check_every_bump_leg():
    """The sigma-down vega leg has the smallest sigma, hence the largest cell Peclet number on the
    shared grid: with greeks=True the MS-30 check must cover it, not only the sigma-up / r-up legs
    (else that leg is non-monotone and the vega silently wrong)."""
    T, r, sigma, n_space, n_time = 1.0, 0.05, 0.01, 51, 30
    dx = 2.0 * _atm_half(T, sigma) / (n_space - 1)  # 0.002
    s_dn = sigma - max(1e-4, 1e-3 * sigma)
    pe = lambda s, rr: abs(rr - 0.5 * s**2) * dx / s**2
    assert pe(sigma, r) <= 1.0 < pe(s_dn, r)  # premise: 0.999 and 1.019
    s_up = sigma + 1e-4
    assert (T / n_time) * (s_up**2 / dx**2 + r + 1e-4) <= 1.0  # centre weights fine on every leg
    fdm.price(100.0, 100.0, T, r, sigma, 0.0, "call", n_space=n_space, n_time=n_time,
              scheme="explicit")  # price alone: monotone, runs
    with pytest.raises(ValueError, match=r"n_space\s*>=\s*\d+"):
        fdm.price(100.0, 100.0, T, r, sigma, 0.0, "call", n_space=n_space, n_time=n_time,
                  scheme="explicit", greeks=True)


# ---------------------------------------------------------------------------
# FDM defect 3 — bump denominators; vega/rho accuracy
# ---------------------------------------------------------------------------


def test_fdm_vega_clipped_bump_divides_by_actual_width():
    """Clipped sigma leg: sigma=5e-5 < h=1e-4. Original divided by 2h -> 29.88 vs 39.89 (x0.75)."""
    sigma = 5e-5
    res = fdm.price(100.0, 100.0, 1.0, 0.0, sigma, 0.0, "call", n_space=101, n_time=50, greeks=True)
    ref = float(_bsm(100.0, 100.0, 1.0, 0.0, sigma, 0.0, "call")["vega"])  # 100*phi(~0) = 39.894
    assert_close(res.greeks.vega, ref, rtol=1e-2, label="FDM vega at tiny sigma")


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
def test_fdm_vega_rho_match_bsm_off_grid_strikes(right):
    """Vega/rho re-solve on the same grid (original re-gridded: vega off by 0.21 at K=120)."""
    KS = np.array([80.0, 95.0, 100.0, 105.0, 120.0])
    res = fdm.price(100.0, KS, 1.0, 0.05, 0.25, 0.02, right, n_space=401, n_time=200, greeks=True)
    o = _bsm(100.0, KS, 1.0, 0.05, 0.25, 0.02, right)
    assert_close(res.greeks.vega, o["vega"], atol=2e-2, label="FDM vega")
    assert_close(res.greeks.rho, o["rho"], atol=2e-2, label="FDM rho")
    assert_close(res.greeks.delta, o["delta"], atol=1e-3, label="FDM delta")
    assert_close(res.greeks.gamma, o["gamma"], atol=1e-4, label="FDM gamma")


# ---------------------------------------------------------------------------
# FDM item 4 — empirical convergence orders
# ---------------------------------------------------------------------------


@pytest.mark.crossval
def test_fdm_crank_nicolson_rannacher_second_order_in_dx():
    """CN + Rannacher: |err| = O(dx^2) with n_time scaled with n_space (ATM strike on a node)."""
    S = K = 100.0
    T, r, q, sigma = 1.0, 0.05, 0.02, 0.25
    ref = float(_bsm(S, K, T, r, sigma, q, "call")["price"])
    ns = [51, 101, 201, 401]
    errs, dxs = [], []
    for n in ns:
        res = fdm.price(S, K, T, r, sigma, q, "call", n_space=n, n_time=n - 1)
        errs.append(_f(res.price) - ref)
        dxs.append(2 * res.diagnostics["domain_halfwidth"] / (n - 1))
    slope = loglog_slope(dxs, errs)
    assert 1.7 <= slope <= 2.3, (slope, errs)


@pytest.mark.crossval
def test_fdm_implicit_first_order_in_dt():
    """Fully implicit: |err| = O(dt) on a fine space grid."""
    S = K = 100.0
    T, r, q, sigma = 1.0, 0.05, 0.02, 0.25
    ref = float(_bsm(S, K, T, r, sigma, q, "call")["price"])
    nts = [10, 20, 40, 80]
    errs = [_f(fdm.price(S, K, T, r, sigma, q, "call", n_space=2001, n_time=nt,
                         scheme="implicit").price) - ref for nt in nts]
    slope = loglog_slope([T / nt for nt in nts], errs)
    assert 0.8 <= slope <= 1.2, (slope, errs)


# ---------------------------------------------------------------------------
# FDM item 5 — grid-read theta = dV/dt = -dV/dT
# ---------------------------------------------------------------------------


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("K", [80.0, 100.0, 120.0])
def test_fdm_theta_matches_bsm_and_minus_dV_dT(right, K):
    """Grid-read theta equals the BSM theta and -dV/dT from re-solves in T (sign and size)."""
    args = (100.0, K)
    T, r, q, sigma = 1.0, 0.05, 0.02, 0.25
    res = fdm.price(*args, T, r, sigma, q, right, n_space=401, n_time=200, greeks=True)
    ref = float(_bsm(*args, T, r, sigma, q, right)["theta"])
    assert_close(res.greeks.theta, ref, atol=1e-3, rtol=2e-4, label="FDM theta vs BSM")
    h = 0.01
    up = _f(fdm.price(*args, T + h, r, sigma, q, right, n_space=801, n_time=400).price)
    dn = _f(fdm.price(*args, T - h, r, sigma, q, right, n_space=801, n_time=400).price)
    assert_close(res.greeks.theta, -(up - dn) / (2 * h), atol=1e-2, label="FDM theta vs -dV/dT")


def test_fdm_theta_positive_for_deep_itm_put():
    """Sign check where BSM theta > 0 (deep ITM European put, r=10%)."""
    ref = float(_bsm(50.0, 100.0, 1.0, 0.10, 0.20, 0.0, "put")["theta"])
    assert ref > 0
    res = fdm.price(50.0, 100.0, 1.0, 0.10, 0.20, 0.0, "put", n_space=401, n_time=200, greeks=True)
    assert_close(res.greeks.theta, ref, atol=2e-3, rtol=1e-3, label="deep ITM put theta")


def test_fdm_greeks_need_three_time_steps():
    """n_time=1 with greeks returned theta = 0 silently; the grid read needs >= 3 slices."""
    with pytest.raises(ValueError, match="n_time"):
        fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call", n_space=101, n_time=1, greeks=True)
    # pricing alone with one step stays allowed
    fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "call", n_space=101, n_time=1)


# ---------------------------------------------------------------------------
# Input policy, labels and limits — both engines
# ---------------------------------------------------------------------------


def _bin(*a, **k):
    return binomial.price(*a, **k)


def _fd(*a, **k):
    k.setdefault("n_space", 201)
    k.setdefault("n_time", 100)
    return fdm.price(*a, **k)


_ENGINES = [pytest.param(_bin, id="binomial"), pytest.param(_fd, id="fdm")]


@pytest.mark.parametrize("eng", _ENGINES)
def test_style_typo_raises(eng):
    """A misspelt style silently priced European; it must raise."""
    with pytest.raises(ValueError, match="style"):
        eng(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "put", style="amercian")


@pytest.mark.parametrize("eng", _ENGINES)
def test_right_typo_raises(eng):
    with pytest.raises(ValueError, match="right"):
        eng(100.0, 100.0, 1.0, 0.05, 0.2, 0.0, "Call")


def test_fdm_scheme_typo_raises_value_error():
    """Unknown scheme raised KeyError; it must be a ValueError."""
    with pytest.raises(ValueError, match="scheme"):
        fdm.price(100.0, 100.0, 1.0, 0.05, 0.2, scheme="cn")


@pytest.mark.parametrize("eng", _ENGINES)
@pytest.mark.parametrize("bad", [
    dict(S=-1.0), dict(K=0.0), dict(K=-5.0), dict(T=-0.1), dict(sigma=-0.2),
])
def test_input_policy_raises(eng, bad):
    """conventions §5: ValueError for S<0, K<=0, T<0, sigma<0 -- the policy message, not an
    incidental scipy error (the original FDM raised 'array must not contain infs or NaNs')."""
    a = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2)
    a.update(bad)
    with pytest.raises(ValueError, match=r"spot S|strike K|time to expiry T|volatility sigma"):
        eng(a["S"], a["K"], a["T"], a["r"], a["sigma"], 0.0, "put")


@pytest.mark.parametrize("eng", _ENGINES)
def test_spot_zero_limits(eng):
    """S = 0: call 0; European put K e^{-rT} with BSM-limit Greeks; American put K (r > 0)."""
    K, T, r, q = 100.0, 1.5, 0.05, 0.03
    lim = _bsm(1e-9, K, T, r, 0.2, q, "put")  # independent limit S -> 0+
    p = eng(0.0, K, T, r, 0.2, q, "put", greeks=True)
    assert_close(p.price, K * math.exp(-r * T), atol=1e-10, label="S=0 put")
    for f in ("delta", "theta", "rho"):
        assert_close(getattr(p.greeks, f), lim[f], atol=1e-6, label=f"S=0 put {f}")
    assert_close(p.greeks.gamma, 0.0, atol=1e-12, label="S=0 gamma")
    assert_close(p.greeks.vega, 0.0, atol=1e-12, label="S=0 vega")
    c = eng(0.0, K, T, r, 0.2, q, "call", greeks=True)
    assert_close(c.price, 0.0, atol=1e-12, label="S=0 call")
    assert_close(c.greeks.delta, 0.0, atol=1e-12, label="S=0 call delta")
    am = eng(0.0, K, T, r, 0.2, q, "put", style="american", greeks=True)
    assert_close(am.price, K, atol=1e-10, label="S=0 American put = K")
    assert_close(am.greeks.delta, -1.0, atol=1e-12, label="S=0 American put delta")


_ZERO_VOL_AM = [
    # (right, S, K, T, r, q): immediate, interior and at-expiry optimal exercise
    ("put", 90.0, 100.0, 1.0, 0.05, 0.00),   # t* = 0: K - S = 10 (European limit 5.12)
    ("put", 90.0, 100.0, 5.0, 0.20, 0.30),   # interior t* = 3
    ("call", 110.0, 100.0, 1.0, 0.00, 0.05),  # t* = 0: S - K = 10
    ("put", 90.0, 100.0, 2.0, 0.05, 0.08),   # t* = T: equals the European limit
]


@pytest.mark.parametrize("eng", _ENGINES)
@pytest.mark.parametrize("right,S,K,T,r,q", _ZERO_VOL_AM)
def test_american_zero_vol_is_deterministic_optimal_exercise(eng, right, S, K, T, r, q):
    """sigma = 0 American returned the European limit (e.g. 5.12 instead of 10)."""
    res = eng(S, K, T, r, 0.0, q, right, style="american", greeks=True)
    ref = _american_zero_vol(S, K, T, r, q, right)
    assert_close(res.price, ref, atol=1e-6, rtol=1e-8, label="sigma=0 American price")
    hS, hT, hr = 1e-3, 1e-4, 1e-5
    o = _american_zero_vol
    dlt = (o(S + hS, K, T, r, q, right) - o(S - hS, K, T, r, q, right)) / (2 * hS)
    tht = -(o(S, K, T + hT, r, q, right) - o(S, K, T - hT, r, q, right)) / (2 * hT)
    rho = (o(S, K, T, r + hr, q, right) - o(S, K, T, r - hr, q, right)) / (2 * hr)
    assert_close(res.greeks.delta, dlt, atol=1e-4, label="sigma=0 American delta")
    assert_close(res.greeks.theta, tht, atol=2e-3, label="sigma=0 American theta")
    assert_close(res.greeks.rho, rho, atol=2e-3, label="sigma=0 American rho")


@pytest.mark.parametrize("eng", _ENGINES)
def test_nan_inputs_propagate(eng):
    """conventions §5: NaN inputs give NaN outputs, not an exception or a number."""
    for bad in (dict(T=np.nan), dict(sigma=np.nan), dict(r=np.nan), dict(S=np.nan)):
        a = dict(S=100.0, T=1.0, r=0.05, sigma=0.2)
        a.update(bad)
        res = eng(a["S"], 100.0, a["T"], a["r"], a["sigma"], 0.0, "call")
        assert np.isnan(res.price), bad
    res = eng(100.0, np.array([90.0, np.nan, 110.0]), 1.0, 0.05, 0.2, 0.0, "call")
    px = np.asarray(res.price)
    assert np.isnan(px[1]) and np.all(np.isfinite(px[[0, 2]]))


# ---------------------------------------------------------------------------
# Binomial defect 6 — broadcasting
# ---------------------------------------------------------------------------

_GF = ("delta", "gamma", "vega", "theta", "rho")


@pytest.mark.invariant
@pytest.mark.parametrize("method", ["crr", "lr"])
def test_binomial_broadcast_spot_vector_equals_scalar_loop(method):
    """Non-scalar S raised TypeError; the result must equal a scalar loop, Greeks included."""
    Ss = np.array([90.0, 100.0, 110.0])
    vec = binomial.price(Ss, 100.0, 0.75, 0.05, 0.25, 0.02, "put", steps=101, method=method,
                         greeks=True)
    assert np.shape(vec.price) == (3,)
    for i, s in enumerate(Ss):
        one = binomial.price(float(s), 100.0, 0.75, 0.05, 0.25, 0.02, "put", steps=101,
                             method=method, greeks=True)
        assert_close(np.asarray(vec.price)[i], one.price, atol=1e-12, label="price")
        for f in _GF:
            assert_close(np.asarray(getattr(vec.greeks, f))[i], getattr(one.greeks, f),
                         atol=1e-9, label=f)


@pytest.mark.invariant
def test_binomial_broadcast_outer_shape():
    """S (3,1) x K (2,) x T (1,2) broadcasts to (3,2), elementwise equal to scalar calls."""
    Ss = np.array([[90.0], [100.0], [110.0]])
    KS = np.array([95.0, 105.0])
    Ts = np.array([[0.5, 1.0]])
    vec = binomial.price(Ss, KS, Ts, 0.05, 0.25, 0.0, "call", style="american", steps=81,
                         greeks=True)
    assert np.shape(vec.price) == (3, 2)
    for i in range(3):
        for j in range(2):
            one = binomial.price(float(Ss[i, 0]), float(KS[j]), float(Ts[0, j]), 0.05, 0.25,
                                 0.0, "call", style="american", steps=81, greeks=True)
            assert_close(np.asarray(vec.price)[i, j], one.price, atol=1e-12, label="price")
            assert_close(np.asarray(vec.greeks.delta)[i, j], one.greeks.delta, atol=1e-12,
                         label="delta")


@pytest.mark.parametrize("eng", _ENGINES)
@pytest.mark.parametrize("S,K,shape", [
    (100.0, 100.0, ()),
    (100.0, np.array([100.0]), (1,)),          # one-element strike: shape (1,) under R1
    (100.0, np.array(100.0), ()),              # 0-d strike
    (np.array([[100.0]]), np.array([100.0]), (1, 1)),  # all-size-1 broadcast keeps its shape
])
def test_one_element_result_collapses_to_float(eng, S, K, shape):
    """Phase 2 owner decision R1 (was: any one-element result collapsed to a Python float): all
    0-d inputs give Python floats (price and every Greek); any input with ndim >= 1 gives arrays
    of the broadcast shape, a one-element input included."""
    res = eng(S, K, 1.0, 0.05, 0.2, 0.0, "call", greeks=True)
    if shape == ():
        assert isinstance(res.price, float), type(res.price)
        assert all(isinstance(getattr(res.greeks, f), float) for f in _GF)
    else:
        assert isinstance(res.price, np.ndarray) and res.price.shape == shape
        assert all(np.shape(getattr(res.greeks, f)) == shape for f in _GF)
    chain = eng(100.0, np.array([90.0, 110.0]), 1.0, 0.05, 0.2, 0.0, "call")
    assert np.shape(chain.price) == (2,)
    grid = eng(np.array([[95.0], [105.0]]), np.array([100.0]), 1.0, 0.05, 0.2, 0.0, "call")
    assert np.shape(grid.price) == (2, 1)


@pytest.mark.invariant
def test_fdm_broadcast_spot_vector_equals_scalar_loop():
    Ss = np.array([95.0, 105.0])
    vec = fdm.price(Ss, 100.0, 1.0, 0.05, 0.2, 0.0, "call", n_space=201, n_time=100, greeks=True)
    assert np.shape(vec.price) == (2,)
    for i, s in enumerate(Ss):
        one = fdm.price(float(s), 100.0, 1.0, 0.05, 0.2, 0.0, "call", n_space=201, n_time=100,
                        greeks=True)
        assert_close(np.asarray(vec.price)[i], one.price, atol=1e-12, label="price")
        for f in _GF:
            assert_close(np.asarray(getattr(vec.greeks, f))[i], getattr(one.greeks, f),
                         atol=1e-9, label=f)


# ---------------------------------------------------------------------------
# Binomial defect 7 — steps validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("steps", [1, 2])
@pytest.mark.parametrize("method", ["crr", "lr"])
def test_binomial_greeks_need_three_steps(steps, method):
    """steps < 3 with greeks crashed with TypeError (tree slices were None)."""
    with pytest.raises(ValueError, match="steps"):
        binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, steps=steps, method=method, greeks=True)


def test_binomial_one_step_price_is_textbook():
    """steps=1 pricing (no Greeks) stays allowed; one-period CRR value computed by hand."""
    S, K, T, r, sigma = 100.0, 100.0, 1.0, 0.05, 0.2
    u = math.exp(sigma); d = 1 / u
    p = (math.exp(r) - d) / (u - d)
    ref = math.exp(-r) * p * (S * u - K)
    got = binomial.price(S, K, T, r, sigma, steps=1).price
    assert_close(got, ref, atol=1e-12, label="1-step CRR")


@pytest.mark.parametrize("steps", [0, -5, 10.5, "100"])
def test_binomial_steps_must_be_positive_integer(steps):
    with pytest.raises(ValueError, match="steps"):
        binomial.price(100.0, 100.0, 1.0, 0.05, 0.2, steps=steps)


def test_crr_no_arbitrage_error_gives_min_steps():
    """CRR needs |r-q| dt < sigma sqrt(dt), i.e. steps > T (r-q)^2 / sigma^2."""
    T, r, sigma = 1.0, 0.30, 0.05  # T (r-q)^2/sigma^2 = 36 -> need steps >= 37
    with pytest.raises(ValueError, match=r"steps\s*>=\s*37"):
        binomial.price(100.0, 100.0, T, r, sigma, steps=20)
    binomial.price(100.0, 100.0, T, r, sigma, steps=37)


# ---------------------------------------------------------------------------
# Binomial defect 8 — bump denominators, theta sign
# ---------------------------------------------------------------------------


def test_binomial_vega_clipped_bump_divides_by_actual_width():
    """sigma=5e-5 < h=1e-4: original divided by 2h, vega ~0.75 x the BSM value 39.89."""
    sigma = 5e-5
    res = binomial.price(100.0, 100.0, 1.0, 0.0, sigma, 0.0, "call", steps=501, greeks=True)
    ref = float(_bsm(100.0, 100.0, 1.0, 0.0, sigma, 0.0, "call")["vega"])
    assert_close(res.greeks.vega, ref, rtol=1e-2, label="CRR vega at tiny sigma")


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
def test_crr_theta_is_dV_dt_matches_bsm(right):
    """Tree-read theta = dV/dt (= -dV/dT) against the closed form, incl. a positive-theta put.

    CRR re-tree vega inherits the strike-position oscillation of CRR prices in sigma (documented
    limitation: -0.74 = 2.1% at K=120, steps=1001), hence the 3% envelope; LR is tested
    tightly below.
    """
    KS = np.array([80.0, 100.0, 120.0])
    res = binomial.price(100.0, KS, 1.0, 0.05, 0.25, 0.02, right, steps=1001, greeks=True)
    o = _bsm(100.0, KS, 1.0, 0.05, 0.25, 0.02, right)
    assert_close(res.greeks.theta, o["theta"], atol=5e-3, rtol=1e-3, label="CRR theta")
    assert_close(res.greeks.vega, o["vega"], rtol=3e-2, label="CRR vega (oscillation envelope)")
    assert_close(res.greeks.rho, o["rho"], atol=5e-2, label="CRR rho")
    deep = binomial.price(50.0, 100.0, 1.0, 0.10, 0.20, 0.0, "put", steps=1001, greeks=True)
    ref = float(_bsm(50.0, 100.0, 1.0, 0.10, 0.20, 0.0, "put")["theta"])
    assert ref > 0
    assert_close(deep.greeks.theta, ref, atol=5e-3, rtol=1e-3, label="CRR deep ITM put theta")


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
def test_lr_greeks_match_bsm(right):
    """LR (smooth in sigma, r, T): re-tree vega/rho and tree delta/gamma against the closed form."""
    KS = np.array([80.0, 100.0, 120.0])
    res = binomial.price(100.0, KS, 1.0, 0.05, 0.25, 0.02, right, steps=201, method="lr",
                         greeks=True)
    o = _bsm(100.0, KS, 1.0, 0.05, 0.25, 0.02, right)
    assert_close(res.greeks.vega, o["vega"], atol=2e-3, label="LR vega")
    assert_close(res.greeks.rho, o["rho"], atol=2e-3, label="LR rho")
    assert_close(res.greeks.delta, o["delta"], atol=1e-3, label="LR delta (read at t=dt)")
    assert_close(res.greeks.gamma, o["gamma"], atol=2e-4, label="LR gamma (read at t=2dt)")


@pytest.mark.crossval
@pytest.mark.parametrize("T", [1.0, 2e-3])
def test_lr_theta_central_T_bump_matches_bsm(T):
    """LR theta by a central T bump, h_T <= T/2 so the stencil never crosses expiry (MS-23)."""
    KS = np.array([95.0, 100.0, 105.0])
    res = binomial.price(100.0, KS, T, 0.05, 0.25, 0.02, "call", steps=201, method="lr",
                         greeks=True)
    o = _bsm(100.0, KS, T, 0.05, 0.25, 0.02, "call")
    assert_close(res.greeks.theta, o["theta"], rtol=2e-3, atol=2e-3, label=f"LR theta T={T}")


# ---------------------------------------------------------------------------
# Review round 1 — CRR minimum-steps search, LR dead zone, LR theta step (MS-27)
# ---------------------------------------------------------------------------

_HANG_SCRIPT = r"""
import json, time
from dlab.models import binomial
out = []
for sigma in (1e-7, 1e-9, 1e-11):
    t0 = time.perf_counter()
    try:
        binomial.price(100.0, 100.0, 1.0, 0.05, sigma, steps=501)
        msg = None
    except ValueError as exc:
        msg = str(exc)
    out.append([sigma, msg, time.perf_counter() - t0])
print(json.dumps(out))
"""


def test_crr_tiny_sigma_raises_at_once_instead_of_looping():
    """The CRR minimum-steps search incremented n by 1 until d < e^{b dt} < u held in floating
    point; for 1e-12 < sigma <~ 1e-7 (r != q) u and e^{b dt} both round to 1 and it never ended.
    Run in a child process with a hard timeout so a regression fails instead of hanging the suite."""
    env = dict(os.environ)
    src = str(pathlib.Path(binomial.__file__).resolve().parents[2])
    env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    try:
        cp = subprocess.run([sys.executable, "-c", _HANG_SCRIPT], capture_output=True, text=True,
                            timeout=60, env=env)
    except subprocess.TimeoutExpired:
        pytest.fail("binomial CRR with sigma in 1e-11..1e-7 did not return within 60 s")
    assert cp.returncode == 0, cp.stderr
    for sigma, msg, secs in json.loads(cp.stdout.strip().splitlines()[-1]):
        assert msg is not None, f"sigma={sigma}: expected ValueError"
        assert re.search(r"no-arbitrage", msg) and re.search(r"resolution", msg), msg
        assert secs < 5.0, (sigma, secs)


def test_crr_min_steps_is_the_analytic_bound():
    """sigma = 1e-6: the band needs n > T (r-q)^2 / sigma^2 = 2.5e9 exactly (computed here in exact
    decimal arithmetic). The unit-step search reported 2500013672 (13,672 float-rounding steps
    late); the message must give the analytic minimum."""
    from fractions import Fraction
    n_exact = math.floor(Fraction("0.05") ** 2 / Fraction("1e-6") ** 2) + 1  # 2500000001
    with pytest.raises(ValueError, match=r"no-arbitrage") as exc:
        binomial.price(100.0, 100.0, 1.0, 0.05, 1e-6, steps=501)
    m = re.search(r"steps\s*>=\s*(\d+)", str(exc.value))
    assert m is not None, str(exc.value)
    assert abs(int(m.group(1)) - n_exact) <= 1, (m.group(1), n_exact)


def test_crr_band_unrepresentable_at_r_equals_q_does_not_suggest_fewer_steps():
    """r = q: the band is d < 1 < u, which only fails when u rounds to 1 (sigma sqrt(dt) below
    resolution). The message must say so instead of asking for 'steps >= 1'."""
    with pytest.raises(ValueError, match=r"resolution"):
        binomial.price(100.0, 100.0, 1.0, 0.03, 2e-12, 0.03, steps=10**9)


def test_lr_tiny_sigma_raises_value_error_without_runtime_warning():
    """LR at sigma = 1e-4: p = h(d2) rounds to 0 and the old code divided by it (RuntimeWarning
    'invalid value encountered in scalar divide') before raising; under -W error the warning
    surfaced instead of the ValueError."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"Leisen-Reimer"):
            binomial.price(100.0, 100.0, 1.0, 0.05, 1e-4, method="lr", steps=201)


def test_lr_greeks_do_not_raise_where_the_price_succeeds():
    """sigma = 1e-4: the LR price exists but the rho leg r + 1e-4 falls in the LR no-arbitrage dead
    zone; greeks=True raised. The fallback is a one-sided difference on the valid side, recorded
    in diagnostics."""
    args = (95.0, 100.0, 1.0, 0.05, 1e-4, 0.01, "put", "european")
    px = binomial.price(*args, steps=501, method="lr").price
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = binomial.price(*args, steps=501, method="lr", greeks=True)
    assert_close(res.price, px, rtol=1e-14, label="price unchanged by greeks=True")
    o = _bsm(95.0, 100.0, 1.0, 0.05, 1e-4, 0.01, "put")
    assert_close(res.greeks.rho, o["rho"], atol=2e-2, label="one-sided LR rho")
    assert_close(res.greeks.delta, o["delta"], atol=1e-4, label="LR delta (read at t = dt)")
    assert any("one-sided" in w for w in res.diagnostics.get("warnings", [])), res.diagnostics


@pytest.mark.crossval
@pytest.mark.parametrize("T", [5e-5, 1e-4, 2e-4])
def test_lr_theta_step_capped_near_expiry(T):
    """MS-27: a theta bump h_T = T/2 leaves a ~3.5% bias (old: -415.516 vs -401.443 at T = 1e-4);
    h_T <= 0.01 T keeps it ~1e-5."""
    res = binomial.price(100.0, 100.0, T, 0.05, 0.2, 0.0, "call", steps=501, method="lr",
                         greeks=True)
    ref = float(_bsm(100.0, 100.0, T, 0.05, 0.2, 0.0, "call")["theta"])
    assert_close(res.greeks.theta, ref, rtol=1e-3, label=f"LR theta T={T}")


# ---------------------------------------------------------------------------
# Review round 1 — FDM tiny sigma, unresolvable drift, American drift-dominated domain
# ---------------------------------------------------------------------------


@pytest.mark.crossval
@pytest.mark.parametrize("sigma", [1e-11, 1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 3e-5, 1e-4, 1e-3])
@pytest.mark.parametrize("right", ["call", "put"])
def test_fdm_tiny_sigma_european_matches_bsm_or_is_nan(sigma, right):
    """Tiny positive sigma: the original put wall K e^{-r tau} - S_min e^{-q tau} went negative
    and the result came from the walls (sigma = 1e-8: call 2.442433, put -2.434625 vs 4.877058 / 0).
    Now: a finite price matches BSM, and the sigma -> 0 threshold returns the limit; a cell the grid
    cannot resolve is NaN with a diagnostic -- never a negative or plausible wrong number."""
    S = K = 100.0
    T, r = 1.0, 0.05
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = fdm.price(S, K, T, r, sigma, 0.0, right)
    ref = float(_bsm(S, K, T, r, sigma, 0.0, right)["price"])
    px = _f(res.price)
    if sigma * math.sqrt(T) <= 1e-6:
        assert math.isfinite(px), res.diagnostics  # documented sigma -> 0 threshold
    if math.isfinite(px):
        assert_close(px, ref, atol=1e-6 + 1e-2 * S * sigma * math.sqrt(T),
                     label=f"FDM sigma={sigma} {right}")
    else:
        assert "n_space" in res.diagnostics.get("error", ""), res.diagnostics


@pytest.mark.crossval
@pytest.mark.parametrize("sigma", [1e-6, 1e-4, 1e-3, 3e-3, 1e-2])
def test_fdm_small_sigma_chain_through_the_forward_matches_bsm_or_is_nan(sigma):
    """A chain with a strike AT the forward and a domain wide enough that dx >> sigma sqrt(T): the
    central scheme returned 8e-2 for a 4e-7 option (sigma = 1e-8) and 1.2e-2 for a 0.12 option
    (sigma = 3e-3). Finite prices must match BSM within 2% of S sigma sqrt(T); otherwise NaN plus a
    diagnostic naming the n_space needed."""
    S, T, r = 100.0, 1.0, 0.05
    KS = np.array([80.0, 100.0, 103.0, S * math.exp(r * T), 107.0, 120.0])
    res = fdm.price(S, KS, T, r, sigma, 0.0, "call")
    px = np.asarray(res.price)
    ref = _bsm(S, KS, T, r, sigma, 0.0, "call")["price"]
    ok = np.isfinite(px)
    assert np.all(px[ok] >= -1e-12)
    assert_close(px[ok], ref[ok], atol=1e-6 + 2e-2 * S * sigma * math.sqrt(T),
                 label=f"chain sigma={sigma}")
    if not ok.all():
        assert "n_space" in res.diagnostics.get("error", ""), res.diagnostics


def test_fdm_unresolvable_cell_nan_greeks_without_warnings_and_suggested_grid_works():
    """sigma = 0.3%, chain through the forward: cell Peclet 6.45 on the default grid (central
    scheme off by 10% of the ATM-forward price). NaN price and Greeks, no RuntimeWarning, and the
    n_space the diagnostic names (cell Peclet <= 1) reproduces BSM."""
    S, T, r, sigma = 100.0, 1.0, 0.05, 0.003
    KS = np.array([80.0, S * math.exp(r * T), 120.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # Phase 2: the default grid is now sized automatically and resolves this chain
        # (test_p2_engines_a1.py); the Phase 1 default n_space = 401 is passed explicitly.
        res = fdm.price(S, KS, T, r, sigma, 0.0, "call", n_space=401, n_time=200, greeks=True)
    assert np.all(np.isnan(np.asarray(res.price)))
    assert all(np.all(np.isnan(np.asarray(getattr(res.greeks, f)))) for f in _GF)
    ns = int(re.search(r"n_space\s*>=\s*(\d+)", res.diagnostics["error"]).group(1))
    half = _atm_half(T, sigma, KS)
    assert abs(r - 0.5 * sigma**2) * (2 * half / (ns - 1)) <= sigma**2  # Pe <= 1 there
    fine = fdm.price(S, KS, T, r, sigma, 0.0, "call", n_space=ns)
    assert_close(np.asarray(fine.price), _bsm(S, KS, T, r, sigma, 0.0, "call")["price"],
                 atol=1e-3, label="FDM at the suggested n_space")


@pytest.mark.crossval
@pytest.mark.parametrize("right", ["call", "put"])
def test_fdm_unresolved_kink_in_a_wide_chain_is_nan(right):
    """r = q = 0, sigma = 1e-5: the far strikes set dx = 1.1e-3 >> sigma sqrt(T) = 1e-5, so the ATM
    kink is not resolved (no drift: cell Peclet ~ 0). The old code returned the ATM option
    (worth 4.0e-4) wrong by ~100%. Strikes within 3 dx of the forward must be NaN with a
    diagnostic; far strikes stay exact."""
    S, T, sigma = 100.0, 1.0, 1e-5
    KS = np.array([80.0, 100.0, 125.0])
    res = fdm.price(S, KS, T, 0.0, sigma, 0.0, right)
    px = np.asarray(res.price)
    ref = _bsm(S, KS, T, 0.0, sigma, 0.0, right)["price"]
    assert np.isnan(px[1]) and "not resolved" in res.diagnostics["error"], res.diagnostics
    assert_close(px[[0, 2]], ref[[0, 2]], atol=1e-8, label="far strikes")
    alone = fdm.price(S, 100.0, T, 0.0, sigma, 0.0, right)  # own grid: L = 5 sigma sqrt(T)
    assert_close(alone.price, ref[1], rtol=1e-3, label="ATM on its own grid")


def test_fdm_non_monotone_cell_refuses_prices_outside_no_arbitrage_bounds():
    """Cell Peclet 2.48 (T = 5, r = 20%, sigma = 5%, n_space = 101): the central scheme oscillates
    and returned -0.0898 for a put worth +0.0848 (2 sd out of the money). A price outside the
    static bounds (here below 0) is NaN with a diagnostic; the other strikes stay finite and
    within the bounds; the n_space the message names (Pe <= 1) prices the strike correctly."""
    S, T, r, sigma = 100.0, 5.0, 0.20, 0.05
    w = sigma * math.sqrt(T)
    F = S * math.exp(r * T)
    KS = np.array([F * math.exp(k * w) for k in (-2, -1, 0, 1, 2)] + [S])
    res = fdm.price(S, KS, T, r, sigma, 0.0, "put", n_space=101, n_time=50)
    px = np.asarray(res.price)
    assert np.isnan(px[0]) and "no-arbitrage bounds" in res.diagnostics["error"], res.diagnostics
    assert np.all(px[1:] >= 0.0) and np.all(px[1:] <= KS[1:] * math.exp(-r * T))
    ns = int(re.search(r"n_space\s*>=\s*(\d+)", res.diagnostics["error"]).group(1))
    fine = fdm.price(S, KS, T, r, sigma, 0.0, "put", n_space=ns, n_time=200)
    ref = _bsm(S, KS, T, r, sigma, 0.0, "put")["price"]
    assert_close(np.asarray(fine.price)[0], ref[0], atol=2e-2, label="K = F e^{-2w} at Pe <= 1")


# American drift-dominated cells (q >> r for puts, r >> q for calls): the exercise boundary
# (~ K r/q for the put) lay outside the domain and the wall value max(European, intrinsic) was
# below the American value, so the premium was lost and refinement did not help.
# Original / Phase-1 errors vs CRR: -0.395 (put K=100), -0.393 (call), -0.0254 (put K=60).
_AM_DRIFT = [
    ("put", 100.0, 10.0, 0.05, 0.30, 0.10),
    ("call", 100.0, 10.0, 0.30, 0.05, 0.10),
    ("put", 60.0, 10.0, 0.05, 0.20, 0.10),
]


@pytest.mark.crossval
@pytest.mark.parametrize("right,K,T,r,q,sigma", _AM_DRIFT)
def test_fdm_american_drift_dominated_matches_crr(right, K, T, r, q, sigma):
    ref = _american_reference(100.0, K, T, r, sigma, q, right, n=2000)
    res = fdm.price(100.0, K, T, r, sigma, q, right, style="american", n_space=401, n_time=400)
    assert_close(res.price, ref, atol=1e-2, label=f"FDM American {right} K={K} vs CRR")
    # the domain now reaches past the early-exercise boundary (perpetual bound ~ K r/q)
    half = res.diagnostics["domain_halfwidth"]
    edge = 100.0 * math.exp(-half) if right == "put" else 100.0 * math.exp(half)
    assert (edge < K * r / q) if right == "put" else (edge > K * r / q), (edge, K * r / q)


# ---------------------------------------------------------------------------
# Review round 1 — American limits: T = 0 Greeks, sigma = 0 gamma with interior exercise
# ---------------------------------------------------------------------------

_AM_T0 = [
    # (right, S, K, r, q): exercise now (theta 0) or hold to expiry (theta = -(d/dt)(F-K)e^{-rt})
    ("put", 90.0, 100.0, 0.05, 0.00),   # g'(0) = -(rK - qS) = -5 < 0: exercise, theta 0
    ("call", 110.0, 100.0, 0.00, 0.05),  # g'(0) = rK - qS = -5.5 < 0: exercise, theta 0
    ("put", 90.0, 100.0, 0.02, 0.05),   # g'(0) = qS - rK = 2.5 > 0: hold, theta = -2.5
]


@pytest.mark.parametrize("eng", _ENGINES)
@pytest.mark.parametrize("T", [0.0, 1e-13])
@pytest.mark.parametrize("right,S,K,r,q", _AM_T0)
def test_american_expiry_greeks_are_american_limits(eng, T, right, S, K, r, q):
    """T = 0 American Greeks were the European limits (put theta +5.0 at T=0 but 0 at T=1e-9).
    ITM: delta = +-1, gamma = vega = rho = 0, theta = 0 in the exercise region (g'(0) <= 0 for
    g(t) = phi (S e^{-qt} - K e^{-rt})), else -g'(0)."""
    w = 1.0 if right == "call" else -1.0
    res = eng(S, K, T, r, 0.2, q, right, style="american", greeks=True)
    assert_close(res.price, max(w * (S - K), 0.0), atol=1e-9, label="price = intrinsic")
    gp0 = w * (r * K - q * S)
    th = -gp0 if gp0 > 0 else 0.0
    assert_close(res.greeks.theta, th, atol=1e-9, label="theta")
    assert_close(res.greeks.delta, w, atol=1e-9, label="delta")
    for f in ("gamma", "vega", "rho"):
        assert_close(getattr(res.greeks, f), 0.0, atol=1e-9, label=f)


_ZV_INTERIOR = [
    # interior optimal exercise time t* = ln(rK/(qS))/(r-q): q < r < 0 puts, r < q < 0 calls
    ("put", 50.0, 100.0, 20.0, -0.03, -0.05),
    ("call", 200.0, 100.0, 20.0, -0.05, -0.03),
]


@pytest.mark.parametrize("eng", _ENGINES)
@pytest.mark.parametrize("right,S,K,T,r,q", _ZV_INTERIOR)
def test_zero_vol_american_gamma_with_interior_exercise(eng, right, S, K, T, r, q):
    """sigma = 0, interior t*: t* moves with S, so gamma = phi q e^{-q t*}/((r-q) S) != 0
    (envelope theorem: delta = phi e^{-q t*}, then differentiate t*(S) = ln(rK/(qS))/(r-q)).
    The code returned 0 (put: 0.0789 expected), a jump against the sigma -> 0+ limit."""
    w = 1.0 if right == "call" else -1.0
    t_star = math.log(r * K / (q * S)) / (r - q)
    assert 0.0 < t_star < T  # premise
    closed = w * q * math.exp(-q * t_star) / ((r - q) * S)
    h = 0.5
    o = _american_zero_vol
    brute = (o(S + h, K, T, r, q, right) - 2 * o(S, K, T, r, q, right)
             + o(S - h, K, T, r, q, right)) / h**2
    assert_close(brute, closed, rtol=2e-3, label="oracle self-check")
    res = eng(S, K, T, r, 0.0, q, right, style="american", greeks=True)
    assert_close(res.greeks.gamma, closed, rtol=1e-9, label="sigma=0 American gamma")
    assert_close(res.greeks.delta, w * math.exp(-q * t_star), rtol=1e-9, label="delta")
