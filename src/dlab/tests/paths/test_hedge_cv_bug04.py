"""Bug #4 regression: the hedge control variates work for puts as well as calls (contract §9.2 "bug #4").

SPEC_DERIVATIVES_LAB §3.3: "Both call and put branches must be implemented and tested (fixes bug #4)". The put
delta is Delta_put = e^{-q tau}(N(d1) - 1). A put priced with the call delta would still be unbiased (any
adapted hedge has E[cv] = 0) but would lose the variance reduction, so the tests check both:

* unbiasedness: calls and puts through every estimator and both beta modes, each mean within z_B(cells, .01)
  of the oracle's Black-Scholes price (independent seeds per cell);
* the put hedge: on identical draws the library's put delta-CV matches the oracle loop built with
  e^{-q tau}(N(d1) - 1) (rtol 1e-9), and NOT the same loop built with the call delta (negative control:
  its sd is many times larger); the put VRF of delta-CV stays >= 20 at N 52 (oracle golden 92);
* put-call parity on common paths: C - P = S e^{-qT} - K e^{-rT} holds for the delta-gamma estimators within
  the SE of the difference (the controls cancel the common noise).

Measured runtime (numpy 2.5.5): about 4 s in all.

Sources: Phase 7 contract §9.2; SPEC_DERIVATIVES_LAB §3.3 (bug #4, bug #5); catalog MS.C09; ERRATA MS-05.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.models import paths as pe
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p7_oracle import mc as O

C = O.CELL
CELL = (C["S"], C["K"], C["T"], C["r"], C["sigma"], C["q"])


def test_every_estimator_and_beta_mode_is_unbiased_for_calls_and_puts():
    cells = [(right, est, beta) for right in ("call", "put") for est in pe.CV_ESTIMATORS
             for beta in pe.CV_BETAS]
    seeds = independent_seeds(len(cells), base=20261241)
    z_b = bonferroni_z(len(cells), 0.01)
    for (right, est, beta), g in zip(cells, seeds):
        K = 105.0 if right == "put" else 95.0
        res = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], right, n_steps=12,
                                n_paths=10_000, estimator=est, beta=beta, seed=g)
        bs = O.bs_price(C["S"], K, C["T"], C["r"], C["q"], C["sigma"], right)
        z = (res.price - bs) / res.stderr
        assert abs(z) <= z_b, (right, est, beta, z)


def _put_loop_with(delta_fn, Z, n_steps):
    """Oracle-style per-path delta-CV loop with a chosen delta (numpy / scipy only)."""
    S0, K, T, r, q, sigma = C["S"], C["K"], C["T"], C["r"], C["q"], C["sigma"]
    b, dt = r - q, T / n_steps
    S = np.full(Z.shape[0], S0)
    cv1 = np.zeros(Z.shape[0])
    for i in range(n_steps):
        tau = T - i * dt
        d1 = (np.log(S / K) + (b + 0.5 * sigma ** 2) * tau) / (sigma * math.sqrt(tau))
        Sn = S * np.exp((b - 0.5 * sigma ** 2) * dt + sigma * math.sqrt(dt) * Z[:, i])
        cv1 += delta_fn(d1, tau) * (Sn - S * math.exp(b * dt)) * math.exp(r * (T - (i + 1) * dt))
        S = Sn
    y = math.exp(-r * T) * (np.maximum(K - S, 0.0) - cv1)
    return float(y.mean()), float(y.std(ddof=1) / math.sqrt(y.size))


def test_put_hedge_uses_the_put_delta_on_identical_draws():
    M, N, seed = 5000, 12, 404
    res = pe.hedge_cv_price(*CELL, "put", n_steps=N, n_paths=M, estimator="delta_cv", seed=seed)
    Z = np.random.default_rng(seed).standard_normal((M, N))
    q = C["q"]
    put = _put_loop_with(lambda d1, tau: math.exp(-q * tau) * (ndtr(d1) - 1.0), Z, N)
    wrong = _put_loop_with(lambda d1, tau: math.exp(-q * tau) * ndtr(d1), Z, N)
    assert_close(res.price, put[0], rtol=1e-9, label="put delta-CV mean")
    assert_close(res.stderr, put[1], rtol=1e-8, label="put delta-CV se")
    assert wrong[1] > 5.0 * put[1], (wrong, put)          # bug #4 shape: the call delta on a put


def test_put_delta_cv_variance_reduction_holds():
    lad = pe.se_ladder(*CELL, "put", n_steps=52, n_paths=20_000, estimators=("plain", "delta_cv",
                                                                             "delta_gamma_cv"),
                       seed=20261242)
    vrf = dict(zip(lad.estimators, lad.vrf))
    assert vrf["delta_cv"] >= 20.0 and vrf["delta_gamma_cv"] >= 2.0 * vrf["delta_cv"], vrf
    assert O.GOLDENS["CV-G3"].values[(100.0, "put")]["vrf"]["delta_cv"] >= 20.0


@pytest.mark.parametrize("estimator", ["delta_gamma_cv", "combined"])
def test_put_call_parity_on_common_paths(estimator):
    K = [90.0, 100.0, 110.0]
    kw = dict(n_steps=26, n_paths=20_000, estimator=estimator, seed=55)
    c = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], "call", **kw)
    p = pe.hedge_cv_price(C["S"], K, C["T"], C["r"], C["sigma"], C["q"], "put", **kw)
    fwd = C["S"] * math.exp(-C["q"] * C["T"]) - np.array(K) * math.exp(-C["r"] * C["T"])
    # common paths: the SE of the difference is at most the sum of the SEs
    band = bonferroni_z(3, 0.01) * (c.stderr + p.stderr)
    assert np.all(np.abs(c.price - p.price - fwd) <= band), (c.price - p.price - fwd, band)
