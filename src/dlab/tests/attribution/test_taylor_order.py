"""Truncation-order tests for ``dlab.attribution.taylor`` (Phase 3 interface contract §6 acceptance).

A slope is the least-squares fit of log|residual| on log h (``loglog_slope``); residual = full
revaluation − Taylor total. Full values and every Greek come from the independent oracle
``dlab.tests._p3_oracle``. Windows, points and bands are the contract's (measured with that oracle):

- pure-spot Level A: slope 3 ± 0.15 over ΔS = 1% -> 0.125% of S, up and down fitted separately
  (ERRATA GP-24 refines GP-09: GP-09's 2% -> 0.25% window fails a regular point);
- Level B on joint (S, σ) rays with Δt = Δr = Δq = 0: slope 3 ± 0.15; Level A ≤ 2.6 there;
  SPEC §8 Phase 1 "B beats A" asserted only at h = .125 (ERRATA GP-26), both residuals reported;
- B+ on rays with Δt > 0: 3 ± 0.15, while Level B is only second order there (≤ 2.6; GP-16);
- Level A under diffusive scaling Δt = (ΔS/S)²/σ²: 3 ± 0.15 (h from .5; from 1 it fails, 2.824);
- avg mode (trapezoid rule) on 5-factor paths: 3 ± 0.15, and no double counting (GP-04, GP-13).

Sources: Phase 3 interface contract §6; SPEC_GREEK_PNL_ATTRIBUTION §3.6, §8 Phase 1-2, §9.3 #6;
SPEC_GREEKS_DISTRIBUTIONS §3.4, §6 A5; ERRATA GP-04, GP-09, GP-13, GP-16, GP-24, GP-25, GP-26.
"""
from __future__ import annotations

import itertools

import numpy as np
import pytest

from dlab.attribution import taylor as T
from dlab.core.result import GreekVector
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

_FIELDS = ("epsilon", "vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima")
SIG_I = 0.540370243444252
TAU_I = 0.138793726912051


def oracle_gv(S, K, tau, r, sigma, q=0.0, right="call"):
    d = O.greeks(S, K, tau, r, sigma, q, right)
    return GreekVector(d["delta"], d["gamma"], d["vega"], d["theta"], d["rho"], {"rho_b": d["rho_b"]},
                       **{f: d[f] for f in _FIELDS}), d


def residual(pt, move, *, level, N=1.0):
    """full − Taylor for one move (dS, dsigma, dt[, dr, dq]) at point pt = (sigma, K, tau, r, q[, right])."""
    sigma, K, tau, r, q, *rest = pt
    right = rest[0] if rest else "call"
    dS, dsig, dt, dr, dq = (tuple(move) + (0.0, 0.0))[:5]
    g, d = oracle_gv(100.0, K, tau, r, sigma, q, right)
    full = N * (O.price(100.0 + dS, K, tau - dt, r + dr, sigma + dsig, q + dq, right) - d["value"])
    kw = dict(theta_tt=O.theta_tt_pde(100.0, K, tau, r, sigma, q, right)) if level == "B+" else {}
    tt = T.taylor_terms(g, dS=dS, dsigma=dsig, dt=dt, dr=dr, dq=dq, N=N, level=level, **kw)
    return full - tt.total


# --------------------------------------------------------------------------------------------- #
# pure spot, Level A (GP-09 / GP-24)
# --------------------------------------------------------------------------------------------- #
SPOT_POINTS = [(0.2, 100.0, 0.25, 0.0, 0.0), (0.2, 105.0, 0.25, 0.05, 0.0), (SIG_I, 100.0, 0.25, 0.0, 0.0)]


@pytest.mark.parametrize("pt", SPOT_POINTS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_pure_spot_level_a_third_order(pt, sign):
    pct = np.array([0.01, 0.005, 0.0025, 0.00125])
    res = [residual(pt, (sign * 100.0 * p, 0.0, 0.0), level="A") for p in pct]
    slope = loglog_slope(pct, res)
    ratio = residual(pt, (sign * 2.0, 0.0, 0.0), level="A") / residual(pt, (sign * 1.0, 0.0, 0.0), level="A")
    print(f"pure-spot A {pt} sign {sign:+.0f}: slope {slope:.3f} (measured 2.926-3.060), "
          f"2%->1% ratio {ratio:.3f} (measured 6.407-9.051)")
    assert 2.85 <= slope <= 3.15
    assert 6.0 <= ratio <= 10.0


# --------------------------------------------------------------------------------------------- #
# Level B on joint (S, σ) rays; GP-26 acceptance at h = .125
# --------------------------------------------------------------------------------------------- #
JOINT_POINTS = [(0.2, 100.0, 0.25, 0.0, 0.0), (0.2, 105.0, 0.25, 0.05, 0.02), (0.3, 95.0, 0.5, 0.05, 0.02),
                (SIG_I, 100.0, TAU_I, 0.0, 0.0)]
H = np.array([1.0, 0.5, 0.25, 0.125])
RAYS = list(itertools.product([1.0, -1.0], [1.0, -1.0]))


def test_level_b_joint_rays_third_order_and_gp26():
    slopes_a, slopes_b, wins = [], [], {h: 0 for h in H}
    report = []
    for pt in JOINT_POINTS:
        for sS, sv in RAYS:
            ra = np.array([residual(pt, (sS * 2.0 * h, sv * 0.01 * h, 0.0), level="A") for h in H])
            rb = np.array([residual(pt, (sS * 2.0 * h, sv * 0.01 * h, 0.0), level="B") for h in H])
            slopes_a.append(loglog_slope(H, ra))
            slopes_b.append(loglog_slope(H, rb))
            for h, a, b in zip(H, ra, rb):
                wins[h] += int(abs(b) < abs(a))
            report.append((pt[:3], sS, sv, ra, rb))
    for pt, sS, sv, ra, rb in report:      # both residuals reported at every h (GP-26)
        print(f"{pt} ray ({sS:+.0f},{sv:+.0f}): res_A {np.array2string(ra, precision=3)} "
              f"res_B {np.array2string(rb, precision=3)}")
    print(f"B slopes {min(slopes_b):.3f}-{max(slopes_b):.3f} (measured 2.927-3.047); "
          f"A slopes {min(slopes_a):.3f}-{max(slopes_a):.3f} (measured 1.358-2.460); "
          f"|res_B|<|res_A| count per h {dict(wins)} (measured 13/14/15/16)")
    assert all(2.85 <= s <= 3.15 for s in slopes_b)
    assert all(s <= 2.6 for s in slopes_a)
    assert wins[0.125] == 16                 # SPEC §8 Phase 1 acceptance, only here (GP-26)


def test_gp26_b_does_not_always_beat_a_with_time():
    """With Δt = 1/365 on the same rays Level B loses on several rays (measured 12/12/10/9 of 16)."""
    wins = 0
    for pt in JOINT_POINTS:
        for sS, sv in RAYS:
            move = (sS * 2.0 * 0.125, sv * 0.01 * 0.125, 1 / 365)
            wins += int(abs(residual(pt, move, level="B")) < abs(residual(pt, move, level="A")))
    print(f"dt = 1/365, h = .125: B beats A on {wins}/16 rays (measured 9)")
    assert wins < 16


# --------------------------------------------------------------------------------------------- #
# B+ (GV.C07 extension) on rays with Δt > 0
# --------------------------------------------------------------------------------------------- #
BPLUS_POINTS = [(0.2, 100.0, 0.25, 0.05, 0.02), (0.3, 95.0, 0.5, 0.05, 0.02)]


@pytest.mark.parametrize("pt", BPLUS_POINTS)
def test_b_plus_third_order_with_time(pt):
    sb, sbp = [], []
    for sS, sv in RAYS:
        moves = [(sS * 2.0 * h, sv * 0.01 * h, 5 / 365 * h) for h in H]
        sbp.append(loglog_slope(H, [residual(pt, m, level="B+") for m in moves]))
        sb.append(loglog_slope(H, [residual(pt, m, level="B") for m in moves]))
    print(f"{pt}: B+ slopes {np.round(sbp, 3)} (measured 2.987-3.057); B slopes {np.round(sb, 3)} "
          "(measured 2.01-2.43)")
    assert all(2.85 <= s <= 3.15 for s in sbp)
    assert all(s <= 2.6 for s in sb)


# --------------------------------------------------------------------------------------------- #
# Level A under diffusive scaling Δt = (ΔS/S)²/σ²
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("pt", JOINT_POINTS)
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_diffusive_level_a_third_order(pt, sign):
    h = np.array([0.5, 0.25, 0.125, 0.0625])
    sigma = pt[0]
    res = [residual(pt, (sign * 2.0 * x, 0.0, (2.0 * x / 100.0) ** 2 / sigma**2), level="A") for x in h]
    slope = loglog_slope(h, res)
    print(f"diffusive A {pt[:3]} sign {sign:+.0f}: slope {slope:.3f} (measured 2.923-3.066)")
    assert 2.85 <= slope <= 3.15


# --------------------------------------------------------------------------------------------- #
# avg mode (trapezoid rule): third order, no double counting (GP-04, GP-13, GP-25)
# --------------------------------------------------------------------------------------------- #
AVG_PATHS = [
    ((2.0, 0.02, 5 / 365, 0.001, 0.0005), ("call", 100.0, 0.25, 0.05, 0.02, 0.2)),
    ((-2.0, 0.01, 3 / 365, -0.001, 0.0005), ("put", 105.0, 0.25, 0.05, 0.02, 0.2)),
    ((1.5, -0.015, 7 / 365, 0.0005, -0.0003), ("call", 95.0, 0.5, 0.05, 0.02, 0.3)),
]


def _avg_parts(direction, base, h):
    right, K, tau, r, q, sigma = base
    dS, dsig, dt, dr, dq = (h * x for x in direction)
    g0, d0 = oracle_gv(100.0, K, tau, r, sigma, q, right)
    g1, d1 = oracle_gv(100.0 + dS, K, tau - dt, r + dr, sigma + dsig, q + dq, right)
    full = O.price(100.0 + dS, K, tau - dt, r + dr, sigma + dsig, q + dq, right) - d0["value"]
    avg = T.taylor_terms(g0, dS=dS, dsigma=dsig, dt=dt, dr=dr, dq=dq, level=None, greek_eval="avg", g1=g1)
    b = T.taylor_terms(g0, dS=dS, dsigma=dsig, dt=dt, dr=dr, dq=dq, level="B")
    return full, avg, b, d0


@pytest.mark.parametrize("direction,base", AVG_PATHS)
def test_avg_mode_third_order(direction, base):
    res = [(lambda f, a, b, d: f - a.total)(*_avg_parts(direction, base, h)) for h in H]
    slope = loglog_slope(H, res)
    print(f"avg {base[:2]}: slope {slope:.3f} (measured 2.936, 2.991, 3.023)")
    assert 2.85 <= slope <= 3.15


def test_avg_mode_no_double_counting_path1():
    full, avg, b, d0 = _avg_parts(*AVG_PATHS[0], 1.0)
    gamma_term = 0.5 * d0["gamma"] * 2.0**2
    assert_close(full, 1.42297148, atol=5e-9)
    assert_close(avg.total, 1.42016105, atol=5e-9)
    assert_close(avg.total + gamma_term, 1.49893374, atol=5e-9)
    assert abs(full - avg.total) < 0.1 * abs(full - (avg.total + gamma_term))
    # Level B at t0 Greeks is only second order on this joint 5-factor path (slope ≈ 2.17)
    res_b = [(lambda f, a, bb, d: f - bb.total)(*_avg_parts(*AVG_PATHS[0], h)) for h in H]
    slope_b = loglog_slope(H, res_b)
    print(f"Level B(t0) on avg path 1: slope {slope_b:.3f} (measured approx 2.17)")
    assert slope_b <= 2.5
