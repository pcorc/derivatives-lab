"""The ledger's dividend credit keeps the self-financed hedge a Q-martingale (Phase 5 review R2-VS-01).

``hedged_pnl_ledger`` books the dividend owed on the short hedge of step i at the step END price,
−N·Δ_i·S_(i+1)·(e^(qΔt) − 1): the short position pays the dividend yield in kind (it grows to
Δ_i e^(qΔt) shares over the step) and the extra shares are bought back at S_(i+1) when the hedge is
rebalanced, so the strategy is exactly self-financing at every Δt and point-in-time (S_(i+1) is known
when the cash is updated). Then, under Q (μ = r − q) with σ_real = σ_implied and no costs,

    E[Π_(i+1) | F_i] = e^(rΔt) Π_i,   Π_0 = 0   ⇒   E^Q[P&L] = 0 exactly, for every n, q and r.

Pre-fix the credit used the step START price S_i (left point), whose Q expectation differs from the
continuous-yield credit S_i(e^(rΔt) − e^((r−q)Δt)) by S_i(e^(qΔt) − 1)(e^((r−q)Δt) − 1): an O(Δt) mean
P&L for every q ≠ 0, r ≠ q (−0.3626 at r 10%, q 5%, T 2, n 2 in the Phase 5 hedge-error study).

The expectation is computed exactly (no Monte Carlo): the paths are the tensor Gauss-Hermite nodes of
the Q log-normal increments, weighted by the normalized Hermite weights. The position is closed
before expiry (T > t_n, BS value at t_n) so the integrand is smooth and the quadrature converges
spectrally; the q = 0 and r = q cells (zero under both conventions) check the quadrature itself, and
``test_quadrature_reproduces_the_closed_form_of_e_delta_s`` checks it against the closed form
E^Q[Δ_i S_i] = e^(−q(T−t_i)) S_0 e^((r−q)t_i) N(d1(S_0, T)) (share-measure argument).

Sources: Phase 5 interface contract §0.3 C7 ("E^Q[P&L] = 0 at μ = r − q"); review finding R2-VS-01
(fix escalated to the ledger); Phase 3 interface contract §8; ERRATA BS-07 (Phase 5 clarification).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from numpy.polynomial.hermite_e import hermegauss
from scipy.stats import norm

from dlab.attribution import variance as V
from dlab.tests._helpers import assert_close

S0, K, SIG = 100.0, 100.0, 0.2
N_NODES = 48


def _q_paths(r, q, times, n_nodes=N_NODES):
    """Tensor Gauss-Hermite 'paths' of the Q log-normal (drift r − q, vol SIG) on ``times`` and their
    normalized weights (sum 1)."""
    x, w = hermegauss(n_nodes)
    w = w / math.sqrt(2.0 * math.pi)
    n = len(times) - 1
    grids = np.meshgrid(*([x] * n), indexing="ij")
    wts = np.ones_like(grids[0])
    for g in np.meshgrid(*([w] * n), indexing="ij"):
        wts = wts * g
    Z = np.stack([g.ravel() for g in grids], axis=1)
    dts = np.diff(times)
    logS = np.cumsum((r - q - 0.5 * SIG * SIG) * dts + SIG * np.sqrt(dts) * Z, axis=1)
    paths = S0 * np.exp(np.concatenate([np.zeros((Z.shape[0], 1)), logS], axis=1))
    return paths, wts.ravel()


def _ns(paths, times, mu):
    return SimpleNamespace(paths=paths, times=np.asarray(times, float), measure="P", mu=mu,
                           sigma=SIG, dt=None, diagnostics={})


@pytest.mark.parametrize("right", ["call", "put"])
@pytest.mark.parametrize("N", [1.0, -1.0])
@pytest.mark.parametrize("r, q", [(0.10, 0.05), (0.03, 0.08), (-0.01, 0.02),   # q != 0, r != q
                                  (0.05, 0.0), (0.05, 0.05)])                  # controls
def test_expected_pnl_is_zero_under_q_for_any_carry(r, q, N, right):
    """E^Q[P&L] = 0 at μ = r − q, σ_real = σ_implied, no costs: exact Gauss-Hermite expectation over
    two hedge intervals (times 0, .5, 1; option T 1.5, closed at t_n with its BS value)."""
    times = np.array([0.0, 0.5, 1.0])
    paths, w = _q_paths(r, q, times)
    res = V.hedged_pnl_ledger(_ns(paths, times, r - q), K=K, T=1.5, r=r, q=q, sigma_implied=SIG,
                              right=right, N=N)
    assert "closed_before_expiry" in res.flags
    mean = float(w @ res.pnl)
    assert abs(mean) <= 1e-11 * S0, (r, q, N, right, mean)


def test_three_unequal_intervals():
    """The same identity on three unequal steps (times 0, .2, .7, 1; T 1.25) at r 8%, q 3%."""
    times = np.array([0.0, 0.2, 0.7, 1.0])
    r, q = 0.08, 0.03
    paths, w = _q_paths(r, q, times, n_nodes=24)
    res = V.hedged_pnl_ledger(_ns(paths, times, r - q), K=95.0, T=1.25, r=r, q=q, sigma_implied=SIG,
                              N=-1.0)
    assert abs(float(w @ res.pnl)) <= 1e-11 * S0


def test_quadrature_reproduces_the_closed_form_of_e_delta_s():
    """Check of the test's own quadrature: E^Q[Δ_i S_i] for a call equals
    e^(−q(T−t_i))·S_0·e^((r−q)t_i)·N(d1(S_0, T)) (rtol 1e-12) at t_1 = .5, T 1.5, r 10%, q 5%."""
    r, q, T, t1 = 0.10, 0.05, 1.5, 0.5
    times = np.array([0.0, t1, 1.0])
    paths, w = _q_paths(r, q, times)
    s1 = paths[:, 1]
    tau = T - t1
    d1 = (np.log(s1 / K) + (r - q + 0.5 * SIG * SIG) * tau) / (SIG * math.sqrt(tau))
    delta = math.exp(-q * tau) * norm.cdf(d1)
    d1_0 = (math.log(S0 / K) + (r - q + 0.5 * SIG * SIG) * T) / (SIG * math.sqrt(T))
    expected = math.exp(-q * tau) * S0 * math.exp((r - q) * t1) * norm.cdf(d1_0)
    assert_close(float(w @ (delta * s1)), expected, rtol=1e-12)


def test_dividend_credit_is_booked_on_the_step_end_price():
    """Pathwise: one step from t_0 to t_1 = T (payoff), N = 1. The ledger's P&L equals the in-test
    recurrence with the credit −Δ_0 S_1 (e^(qΔt) − 1), not −Δ_0 S_0 (e^(qΔt) − 1)."""
    r, q, T = 0.04, 0.06, 0.25
    S = np.array([[100.0, 92.0], [100.0, 100.0], [100.0, 111.0]])
    res = V.hedged_pnl_ledger(_ns(S, [0.0, T], 0.0), K=K, T=T, r=r, q=q, sigma_implied=SIG)
    d1 = (math.log(S0 / K) + (r - q + 0.5 * SIG * SIG) * T) / (SIG * math.sqrt(T))
    d2 = d1 - SIG * math.sqrt(T)
    v0 = S0 * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    delta0 = math.exp(-q * T) * norm.cdf(d1)
    s1 = S[:, 1]
    cash = (-v0 + delta0 * S0) * math.exp(r * T) - delta0 * s1 * math.expm1(q * T)
    expected = np.maximum(s1 - K, 0.0) - delta0 * s1 + cash
    assert_close(res.pnl, expected, rtol=1e-13, atol=1e-13)
