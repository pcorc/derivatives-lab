"""Phase 2 fix round (independent engine review E7): non-tautological time-Greek checks.

The Heston and Merton numerical-Greek tests compared the bump engine with each pricer's own
same-step bumps (theta, rho), which cannot catch a shared time-convention error. Here the time
derivative is checked against the pricing equation itself:

- Heston PDE (v the variance, s = sqrt(v) the engine's sigma slot, vega_kind "sqrt_v0"):
    V_t + 1/2 v S^2 V_SS + rho xi v S V_Sv + 1/2 xi^2 v V_vv + (r - q) S V_S + kappa (theta - v) V_v
      - r V = 0,
  with V_v = V_s / (2 s), V_Sv = V_Ss / (2 s), V_vv = (V_ss - V_s / s) / (4 s^2).
- Merton PIDE (log jump Y ~ N(mu_j, delta^2), k = E[e^Y] - 1):
    V_t + 1/2 sigma^2 S^2 V_SS + (r - q - lam k) S V_S - (r + lam) V + lam E[V(S e^Y)] = 0,
  the expectation by 60-node Gauss-Hermite quadrature over merton.price itself.
- Merton at lam = 0 (and lam -> 0+ on the series path) against the closed-form BSM theta.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.greeks.numerical import numerical_greeks
from dlab.models import merton

HP = dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7)
MP = dict(lam=0.5, mu_j=-0.05, delta=0.15)
S3 = np.array([90.0, 100.0, 110.0])


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("T", [0.5, 1.0])
@pytest.mark.parametrize("v0", [0.04, 0.09])
def test_heston_numerical_greeks_satisfy_the_pde(right, T, v0):
    r, q = 0.05, 0.02
    s = np.sqrt(v0)
    g = numerical_greeks("heston", S3, 100.0, T, r, s, q, right,
                         names=("delta", "gamma", "vega", "theta", "vanna", "volga"),
                         model_kwargs=HP)
    assert g.vega_kind == "sqrt_v0"
    V = g.extras["price"]
    kap, th, xi, rho = HP["kappa"], HP["theta"], HP["xi"], HP["rho"]
    V_v = g.vega / (2.0 * s)
    V_Sv = g.vanna / (2.0 * s)
    V_vv = (g.volga - g.vega / s) / (4.0 * v0)
    res = (g.theta + 0.5 * v0 * S3**2 * g.gamma + rho * xi * v0 * S3 * V_Sv
           + 0.5 * xi**2 * v0 * V_vv + (r - q) * S3 * g.delta + kap * (th - v0) * V_v - r * V)
    # measured max |res| / max(V, 1) = 2.8e-7 (prices 1.6-22); the terms are O(1-10)
    assert np.all(np.abs(res) <= 1e-6 * np.maximum(V, 1.0)), (res, V)
    # a sign error in theta would leave a residual of 2|theta| ~ O(1)
    assert np.all(np.abs(g.theta) > 100 * np.abs(res))


def _jump_expectation(S, K, T, r, sigma, q, right, n=60):
    x, w = np.polynomial.hermite_e.hermegauss(n)   # probabilists' Hermite: weight e^{-x^2/2}
    w = w / np.sqrt(2.0 * np.pi)
    out = np.zeros_like(np.asarray(S, dtype=float))
    for xi, wi in zip(x, w):
        y = MP["mu_j"] + MP["delta"] * xi
        px = np.array([merton.price(s * np.exp(y), K, T, r, sigma, q, right, **MP).price
                       for s in np.atleast_1d(S)])
        out = out + wi * px
    return out


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("T", [0.25, 1.0])
def test_merton_time_greek_satisfies_the_pide(right, T):
    r, sigma, q = 0.05, 0.2, 0.02
    lam = MP["lam"]
    k = np.exp(MP["mu_j"] + 0.5 * MP["delta"] ** 2) - 1.0
    EJ = _jump_expectation(S3, 100.0, T, r, sigma, q, right)
    for i, S in enumerate(S3):   # merton.price vectorizes over K only
        res_own = merton.price(S, 100.0, T, r, sigma, q, right, greeks=True, **MP)
        g = res_own.greeks
        V = res_own.price
        resid = (g.theta + 0.5 * sigma**2 * S**2 * g.gamma + (r - q - lam * k) * S * g.delta
                 - (r + lam) * V + lam * EJ[i])
        assert abs(resid) <= 2e-6 * max(V, 1.0), ("merton own theta", S, resid)  # measured 5.3e-7
    gn = numerical_greeks("merton", S3, 100.0, T, r, sigma, q, right,
                          names=("delta", "gamma", "theta"), model_kwargs=MP)
    V = gn.extras["price"]
    resid = (gn.theta + 0.5 * sigma**2 * S3**2 * gn.gamma + (r - q - lam * k) * S3 * gn.delta
             - (r + lam) * V + lam * EJ)
    assert np.all(np.abs(resid) <= 2e-6 * np.maximum(V, 1.0)), resid  # measured 5.2e-7


@pytest.mark.parametrize("lam", [0.0, 1e-10])
@pytest.mark.parametrize("right", ["call", "put"])
def test_merton_at_lam_zero_matches_bsm_theta(lam, right):
    """lam = 0 delegates to black_scholes; lam = 1e-10 runs the series path. Both theta's (the
    pricer's own and the bump engine's) equal the closed-form BSM theta."""
    T, r, sigma, q = 0.75, 0.04, 0.25, 0.01
    ref = bsm.greeks(S3, 100.0, T, r, sigma, q, right)
    kw = dict(lam=lam, mu_j=-0.05, delta=0.15)
    for i, S in enumerate(S3):
        th = merton.price(S, 100.0, T, r, sigma, q, right, greeks=True, **kw).greeks.theta
        assert abs(th - ref.theta[i]) <= 5e-7 * max(1.0, abs(ref.theta[i])), (S, th)
    gn = numerical_greeks("merton", S3, 100.0, T, r, sigma, q, right, names=("theta", "rho"),
                          model_kwargs=kw)
    assert np.all(np.abs(gn.theta - ref.theta) <= 2e-6 * np.maximum(1.0, np.abs(ref.theta)))
    assert np.all(np.abs(gn.rho - ref.rho) <= 2e-6 * np.maximum(1.0, np.abs(ref.rho)))
