"""Flip heuristic kernels of ``dlab.greeks.regimes`` (Phase 8 contract §8.2 GR-G1, GR-G2, GR-G3; [HEUR]).

* GR-G1: sigma_sigma = vp d sqrt(A), tau* = sigma sqrt(dt) / (2 sigma_sigma); at sigma .18, dt 1/252: tau* =
  9/d sessions (mean-vs-sd), x sqrt 2 for sd-vs-sd (ERRATA GV-04(a)); d for a 4-session flip 2.25 / 3.181981;
  sigma_sigma(2.25) 0.357176. Goldens from ``dlab.tests._p8_oracle.greeks`` recomputed in-test, rtol 1e-12.
* GR-G2: strike independence of the single-option ratio on the Helvia S grid (R(2 s) 2, R(4 s) 1, R(10 s) 0.4;
  1e-15 absolute against the oracle's own Greek-built R plus the closed form).
* GR-G3: multi-leg positions at 4 sessions, d 2.25 (GV-04(c) clarification): a flat-sigma common-expiry spread
  gives R = 1 at every S (a plane); per-leg sigma and a calendar do not. Position Gamma and nu come from
  ``dlab.greeks.bsm`` (library), R from ``regimes.flip_ratio``; the reference is the oracle's
  ``position_flip_ratio`` (rtol 1e-9).

Sources: Phase 8 contract §0.3 GR1, §8.1, §8.2; SPEC_GREEKS §3.5.3; ERRATA GV-04.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR
from dlab.greeks import bsm
from dlab.greeks import regimes as R
from dlab.greeks.units import ConventionSet
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import greeks as O

A = float(SESSIONS_PER_YEAR)
DT = 1.0 / A
SIG = 0.18


def test_flip_bases_constant():
    assert R.FLIP_BASES == ("mean_vs_sd", "sd_vs_sd")


def test_gr_g1_sigma_sigma_and_tau_star():
    ds = np.array([1.0, 2.25, 3.0])
    ss = R.sigma_sigma_from_d(ds)
    assert_close(ss, O.sigma_sigma_from_d(ds), rtol=1e-12, label="sigma_sigma")
    assert_close(R.sigma_sigma_from_d(2.25), float(O.sigma_sigma_from_d(2.25)), rtol=1e-12)
    for basis in R.FLIP_BASES:
        tau = R.flip_tau(SIG, sigma_sigma=ss, dt=DT, basis=basis)
        assert_close(tau, O.flip_tau(SIG, sigma_sigma=O.sigma_sigma_from_d(ds), dt=DT, basis=basis),
                     rtol=1e-12, label=f"tau* years {basis}")
        assert_close(tau * A, O.flip_tau_sessions(SIG, ds, basis=basis), rtol=1e-12,
                     label=f"tau* sessions {basis}")
    # the documented digits (9/d and the sqrt 2 factor) are what the oracle reproduces
    assert_close(R.flip_tau(SIG, sigma_sigma=ss, dt=DT) * A, 9.0 / ds, rtol=1e-12)
    assert_close(R.flip_tau(SIG, sigma_sigma=ss, dt=DT, basis="sd_vs_sd") * A, math.sqrt(2.0) * 9.0 / ds,
                 rtol=1e-12)
    # d for a 4-session flip: the flip at 4 sessions holds at d = 2.25 (mean) / 3.181981 (sd)
    for basis in R.FLIP_BASES:
        d4 = float(O.d_from_tau_star(SIG, 4.0, basis=basis))
        assert_close(R.flip_tau(SIG, sigma_sigma=R.sigma_sigma_from_d(d4), dt=DT, basis=basis) * A, 4.0,
                     rtol=1e-12)


def test_gr_g1_stored_goldens_agree():
    g = O.GOLDENS["GR-G1"].values
    assert_close(R.sigma_sigma_from_d(np.array([1.0, 2.25, 3.0])), g["sigma_sigma"], rtol=1e-11)
    assert_close(R.flip_tau(SIG, sigma_sigma=R.sigma_sigma_from_d(np.array([1.0, 2.25, 3.0])), dt=DT,
                            basis="sd_vs_sd") * A, g["tau_star_sessions_sd"], rtol=1e-11)


def test_sigma_sigma_vol_point_from_conventions():
    # the vol-point size comes from ConventionSet (GR1): with vol_point 1.0, d is in 1.00 vol units
    assert_close(R.sigma_sigma_from_d(0.0225, conventions=ConventionSet(vol_point=1.0)),
                 R.sigma_sigma_from_d(2.25), rtol=1e-14)
    assert_close(R.sigma_sigma_from_d(2.25, sessions_per_year=365.0),
                 float(O.sigma_sigma_from_d(2.25, sessions_per_year=365.0)), rtol=1e-12)


def test_flip_ratio_single_option_equals_closed_form():
    S = np.linspace(7200.0, 7800.0, 241)
    for n in (2.0, 4.0, 10.0):
        g = O.bsm_greeks(S, 7500.0, n / A, 0.0, 0.0, SIG)
        ss = R.sigma_sigma_from_d(2.25)
        r = R.flip_ratio(g["gamma"], g["vega"], S, SIG, sigma_sigma=ss, dt=DT)
        assert_close(r, O.option_flip_ratio(S, 7500.0, n, 0.0, 0.0, SIG, d=2.25), rtol=1e-13)
        closed = SIG * math.sqrt(DT) / (2.0 * (n / A) * ss)
        assert_close(r, closed, rtol=1e-13, label=f"closed form at {n} sessions")
        r2 = R.flip_ratio(g["gamma"], g["vega"], S, SIG, sigma_sigma=ss, dt=DT, basis="sd_vs_sd")
        assert_close(r2, math.sqrt(2.0) * r, rtol=1e-14)


def test_gr_g2_strike_independence_on_helvia_grid():
    S = np.linspace(7200.0, 7800.0, 241)
    g = O.GOLDENS["GR-G2"].values
    for n, expect in ((2.0, 2.0), (4.0, 1.0), (10.0, 0.4)):
        m = R.regime_map(S, 7500.0, 0.0, SIG, sessions_grid=[n, n + 1.0], d=2.25)
        row = m.R[0]
        assert_close(row, expect, atol=1e-15 + 4e-15 * expect, label=f"R({n:g} s)")
        lo, hi = g[f"R_{n:g}s"]
        assert_close([row.min(), row.max()], [lo, hi], atol=1e-14)


@pytest.mark.parametrize("name", ["spread_flat", "spread_per_leg", "calendar"])
def test_gr_g3_multi_leg_positions(name):
    S = np.linspace(7200.0, 7800.0, 241)
    legs = O._G3_POSITIONS[name]
    G = np.zeros_like(S)
    nu = np.zeros_like(S)
    for K, s_leg, wt, sess in legs:
        gv = bsm.greeks(S, K, sess / A, 0.0, s_leg, 0.0, "call")
        G += wt * np.asarray(gv.gamma)
        nu += wt * np.asarray(gv.vega)
    ratio = R.flip_ratio(G, nu, S, SIG, sigma_sigma=R.sigma_sigma_from_d(2.25), dt=DT)
    ref = O.position_flip_ratio(S, legs, sigma=SIG, d=2.25)
    assert_close(ratio, ref, rtol=1e-9, label=name)
    idx = [int(np.argmin(np.abs(S - x))) for x in O._G3_S]
    assert_close(ratio[idx], O.GOLDENS["GR-G3"].values[name], rtol=1e-9)
    if name == "spread_flat":
        assert_close(ratio, 1.0, rtol=1e-9, label="flat-sigma common-expiry spread is a plane")
    else:
        assert float(ratio.max() - ratio.min()) > 0.25      # not a plane (GV-04(c))


def test_flip_ratio_zero_vega_is_nan():
    r = R.flip_ratio([0.01, 0.02], [0.0, 3.0], 100.0, 0.2, sigma_sigma=0.3, dt=DT)
    assert np.isnan(r[0]) and np.isfinite(r[1])
    assert math.isnan(R.flip_ratio(0.0, 0.0, 100.0, 0.2, sigma_sigma=0.3, dt=DT))


def test_flip_ratio_takes_absolute_values():
    a = R.flip_ratio(-0.01, -5.0, 100.0, 0.2, sigma_sigma=0.3, dt=DT)
    b = R.flip_ratio(0.01, 5.0, 100.0, 0.2, sigma_sigma=0.3, dt=DT)
    assert_close(a, b, rtol=1e-15)
    expect = 0.5 * 0.01 * 100.0 ** 2 * 0.2 ** 2 * DT / (5.0 * 0.3 * math.sqrt(DT))
    assert_close(b, expect, rtol=1e-14)
