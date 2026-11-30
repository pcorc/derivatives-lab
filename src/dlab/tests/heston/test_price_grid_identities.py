"""HE-G2: exact identities of ``heston.price_grid`` (Phase 7 contract §4.2).

- Homogeneity V(S_i, K) = (S_i/S0) V(S0, K S0/S_i) on 241 spots (a pure identity of the model; both sides
  from the grid engine on different node sets, so it is a check of the quadrature, not a tautology).
- Time scaling V(tau, r, q; kappa, theta, xi, rho, v0) = V(c tau, r/c, q/c; kappa/c, theta/c, xi/c, rho,
  v0/c) at c in {0.25, 3, 4, 12}, also against the independent ``_p7_oracle`` GL Lewis prices.
- rho_r + epsilon = -tau V with analytic epsilon and the HE5 bump rho_r, asserted as |rho_r + epsilon +
  tau V| <= 2e-6 (|rho_r| + |epsilon|) (Appendix C F4).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as orc

PT = orc.G5_POINT
P5 = HestonParams(**{k: PT[k] for k in orc.PARAM_NAMES})
K5 = np.array(PT["K"])


def _scale(S, K, T, r, q):
    return np.asarray(S) * np.exp(-q * T) + np.asarray(K) * np.exp(-r * T)


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_homogeneity_on_241_spots(right):
    S0, K, T, r, q = 100.0, 100.0, 0.5, 0.03, 0.01
    S = np.linspace(70.0, 140.0, 241)
    left = heston.price_grid(S, K, T, r, q, right, params=P5).price
    right_side = (S / S0) * heston.price_grid(S0, K * S0 / S, T, r, q, right, params=P5).price
    tol = 1e-11 * _scale(S, K, T, r, q)
    assert np.all(np.abs(left - right_side) <= tol), float(np.max(np.abs(left - right_side) / tol))


@pytest.mark.invariant
@pytest.mark.parametrize("c", orc.G2_SCALES)
def test_time_scaling_identity(c):
    S, T, r, q = PT["S"], PT["T"], PT["r"], PT["q"]
    base = heston.price_grid(S, K5, T, r, q, params=P5).price
    sp = orc.time_scaled_params(c, **P5.as_kwargs())
    scaled = heston.price_grid(S, K5, c * T, r / c, q / c, params=HestonParams(**sp)).price
    tol = 1e-11 * _scale(S, K5, T, r, q)
    assert np.all(np.abs(base - scaled) <= tol)
    # both against the independent oracle values (GL Lewis, recomputed by the oracle self-test)
    want = np.array(orc.GOLDENS["HE-G2"].values["V"])
    assert np.all(np.abs(base - want) <= tol)
    want_c = np.array(orc.GOLDENS["HE-G2"].values["V_time_scaled"][c])
    assert np.all(np.abs(scaled - want_c) <= tol)


@pytest.mark.invariant
@pytest.mark.parametrize("right", ["call", "put"])
def test_rho_r_plus_epsilon_equals_minus_tau_v(right):
    S, T, r, q = PT["S"], PT["T"], PT["r"], PT["q"]
    res = heston.price_grid(S, K5, T, r, q, right, params=P5, greeks=True)
    g = res.greeks
    resid = np.abs(g.rho + g.epsilon + T * res.price)
    assert np.all(resid <= 2e-6 * (np.abs(g.rho) + np.abs(g.epsilon))), resid
    # rho_b is -tau V exactly (GV-02)
    assert_close(g.extras["rho_b"], -T * res.price, rtol=1e-15, atol=1e-15)


@pytest.mark.invariant
def test_epsilon_is_minus_tau_s_delta_on_a_grid():
    S = np.array([[90.0], [100.0], [110.0]])
    K = np.array([[80.0, 100.0, 120.0]])
    T, r, q = 0.4, 0.02, 0.03
    res = heston.price_grid(S, K, T, r, q, params=P5, greeks=True)
    assert_close(res.greeks.epsilon, -T * S * res.greeks.delta, rtol=1e-15, atol=1e-15)
    resid = np.abs(res.greeks.rho + res.greeks.epsilon + T * res.price)
    assert np.all(resid <= 2e-6 * (np.abs(res.greeks.rho) + np.abs(res.greeks.epsilon)))
