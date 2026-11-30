"""R2 bucket gamma with carry (r != 0, q != 0): regression for review finding R4-IG-01.

Spec §3.7 R2 writes the residual as ``y - vega dsigma - Theta dt`` with the *financed* y = dV - Delta dS -
r (V0 - Delta S0) dt. The BSM Theta already holds the carry term (Theta = rV - b S Delta - 1/2 sigma^2 S^2 Gamma,
ERRATA GP-03), so subtracting both counts the financing twice: resid ~ 1/2 Gamma dS^2 - r (V0 - Delta S0) dt and
Gamma_hat is biased by ~ -(2/3) r (V - Delta S) / (sigma^2 S^2) -- positive for a call and not shrinking with the
horizon. The corrected residual is the unfinanced one, dV - Delta dS - vega dsigma - Theta dt.

Expected values here come from the oracle's own BSM (``_p8_oracle.ident.bs_greeks``) and explicit sums, never from
the code under test:

* deterministic world (eta = 0, s = 0, r .05, q .02, the ID-G4 grid): per-bucket Gamma_hat equals the through-origin
  slope of the unfinanced residual on 1/2 dS^2 (rtol 1e-8), and Gamma_hat / Gamma_BS - 1 stays within 5e-3 of the
  same quantity at r = q = 0 (the Taylor-remainder bias only; the spec residual is off by +0.08 ... +0.20);
* BS world MC (n 20000, seed 12345, r .05, q .02, 1 h and 1 d): median |Gamma_hat / Gamma_BS - 1| <= 0.02 and
  max <= 0.10 (r = 0 run: 0.004 / 0.065; spec residual: 0.11 / 0.50) and at most one Bonferroni rejection of the
  true H0 gamma_hat = gamma_bs (r = 0 run: 0 of 24; spec residual: 18 of 24).

Sources: review finding R4-IG-01; SPEC_GREEKS §3.7 R2; ERRATA GP-03, GV-14.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.attribution.identification import identify
from dlab.attribution.panel import build_pairs
from dlab.attribution.synthetic import simulate_bs_world, simulate_linear_spot_vol_world
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import ident as O

A = 252.0
M_EDGES = [0.875, 0.925, 0.975, 1.025, 1.075, 1.125]
T_EDGES = np.array([0.0, 20.0, 60.0, 120.0]) / A


def _oracle_gamma_hat(r, q, *, S0=100.0, sigma0=0.18, dt=1.0 / A):
    """Through-origin slope of dV - Delta dS - Theta dt on 1/2 dS^2 (s = 0, so dsigma = 0), own BSM."""
    dS = S0 * np.asarray(O.LINEAR_MOVES, dtype=float)
    x = 0.5 * dS ** 2
    gh, gb = [], []
    for m in O.LINEAR_MONEYNESS:
        for ns in O.TAUS_SESSIONS:
            tau = float(ns) / A
            g0 = O.bs_greeks(S0, S0 * float(m), tau, r, r - q, sigma0)
            V1 = O.bs_greeks(S0 + dS, S0 * float(m), tau - dt, r, r - q, sigma0)["V"]
            resid = V1 - float(g0["V"]) - float(g0["delta"]) * dS - float(g0["theta"]) * dt
            gh.append(float(np.sum(resid * x) / np.sum(x * x)))
            gb.append(float(g0["gamma"]))
    return np.array(gh), np.array(gb)


def _det_report(r, q):
    w = simulate_linear_spot_vol_world(s=0.0, sigma0=0.18, eta_sd=0.0, r=r, q=q, S0=100.0, moves=O.LINEAR_MOVES,
                                       moneyness=O.LINEAR_MONEYNESS, taus_sessions=O.TAUS_SESSIONS, dt=1 / A)
    ps = build_pairs(w, horizons=("1d",), moneyness_edges=M_EDGES, maturity_edges=T_EDGES)
    return identify(ps, regressions=("R2",), cov="classical").r2["1d"]


@pytest.mark.parametrize("r,q", [(0.05, 0.0), (0.05, 0.02), (0.0, 0.03)])
def test_deterministic_gamma_hat_with_carry_matches_unfinanced_oracle(r, q):
    r2 = _det_report(r, q)
    gh_ref, gb_ref = _oracle_gamma_hat(r, q)
    assert_close(r2["gamma_bs"], gb_ref, rtol=1e-10, label="gamma_bs")
    assert_close(r2["gamma_hat"], gh_ref, rtol=1e-8, label="gamma_hat")
    # carry leaves only the Taylor-remainder bias of the r = q = 0 world (observed max shift 2.3e-3, in the
    # deep-OTM 10-session buckets); the spec residual's double-counted financing shifts it by +0.08 ... +0.20
    gh0, gb0 = _oracle_gamma_hat(0.0, 0.0)
    rel = np.asarray(r2["gamma_hat"]) / np.asarray(r2["gamma_bs"]) - 1.0
    assert np.max(np.abs(rel - (gh0 / gb0 - 1.0))) <= 5e-3, rel


def _bs_world_r2(r, q):
    w = simulate_bs_world(n=20000, sigma=0.2, mu=0.0, r=r, q=q, S0=100.0, moneyness=(0.9, 1.1),
                          taus_sessions=(10, 30, 90), horizons=("1h", "1d"), steps_per_session=78, seed=12345)
    ps = build_pairs(w, horizons=("1h", "1d"), moneyness_edges=[0.9, 0.95, 1.0, 1.05, 1.1],
                     maturity_edges=np.array([0.0, 20.0, 60.0, 120.0]) / A)
    return identify(ps, regressions=("R1", "R2"), cov="HAC")


@pytest.mark.parametrize("r,q", [(0.05, 0.0), (0.05, 0.02)])
def test_bs_world_with_carry_has_no_spurious_gamma_rejections(r, q):
    rep = _bs_world_r2(r, q)
    for h in ("1h", "1d"):
        r2 = rep.r2[h]
        rel = np.asarray(r2["gamma_hat"]) / np.asarray(r2["gamma_bs"]) - 1.0
        assert np.all(np.isfinite(rel))
        assert np.median(np.abs(rel)) <= 0.02, (h, rel)
        assert np.max(np.abs(rel)) <= 0.10, (h, rel)
    assert rep.testing["m"] == 24
    assert rep.testing["n_reject"] <= 1, rep.testing["n_reject"]
