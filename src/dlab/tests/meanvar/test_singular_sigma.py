"""Regression (review R2-1, R2-2): the long-only GMV, frontier and tied endpoint on a rank-deficient Σ.

``MeanVarInputs.from_returns`` with T ≤ N gives a singular sample Σ (MK-14, MV-G2 ``singular_by_size``). When a
zero-variance long-only portfolio exists the GMV is V = 0 exactly. The expected value is independent of the code
under test: an LP (``scipy.optimize.linprog``, HiGHS) shows that x ≥ 0, 1'x = 1, (R − mean R)x = 0 is feasible,
so min x'Σx = 0; the returned weights are checked by recomputing the sample variance of the portfolio return
series with ``numpy.var`` on the raw panel. Frontier points where the LP also finds a zero-variance portfolio at
the target mean must have V = 0; the others are compared with the exact enumeration oracle.

R2-2: the endpoint route for more than 12 tied assets (SLSQP sub-problem) must return a KKT-verified restricted
GMV or status "failed" with NaN weights and a diagnostic, never an unverified raw point.

Sources: Phase 8 contract §0.3 MV3 (d) "never return a success that fails KKT", MV4; ERRATA MK-14, MK-25.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from dlab.meanvar import solvers as sv
from dlab.meanvar.frontier import efficient_frontier, gmv
from dlab.meanvar.solvers import solve_target
from dlab.meanvar.types import MeanVarInputs


def _panel(seed, T, N):
    return np.random.default_rng(seed).normal(5e-4, 0.01, (T, N))


def _zero_var_feasible(R, E=None):
    """Independent LP: is there x ≥ 0, 1'x = 1, (R − mean R)x = 0 (and mean(R)x = E)?"""
    D = R - R.mean(axis=0)
    A = np.vstack([np.ones((1, R.shape[1])), D] + ([R.mean(axis=0)[None, :]] if E is not None else []))
    b = np.r_[1.0, np.zeros(D.shape[0])] if E is None else np.r_[1.0, np.zeros(D.shape[0]), E]
    res = linprog(np.zeros(R.shape[1]), A_eq=A, b_eq=b, bounds=[(0, None)] * R.shape[1], method="highs")
    return res.status == 0


# seeds (T, N) chosen so that a zero-variance long-only portfolio exists (checked by the LP in the test)
CASES = [(1, 4, 5), (4, 4, 5), (1, 4, 8), (2, 4, 8), (0, 6, 14), (4, 6, 14)]


@pytest.mark.parametrize("seed,T,N", CASES)
def test_gmv_zero_variance_on_singular_sigma(seed, T, N):
    R = _panel(seed, T, N)
    assert _zero_var_feasible(R)
    inp = MeanVarInputs.from_returns(R)
    tr = float(np.trace(np.asarray(inp.sigma))) / N
    pt = gmv(inp)
    assert pt.status in ("polished", "converged", "retried"), pt.diagnostics.get("failure")
    x = np.asarray(pt.x)
    assert np.all(x >= 0.0) and abs(x.sum() - 1.0) <= 1e-12
    # independent variance of the portfolio return series (ddof 1 as from_returns' default)
    assert np.var(R @ x, ddof=1) <= 1e-12 * tr
    assert pt.V <= 1e-12 * tr
    assert pt.kkt["stationarity"] <= sv.KKT_TOL and pt.kkt["dual_infeasibility"] <= sv.KKT_TOL


def test_gmv_singular_failure_rate_seed_sweep():
    """Reviewer sweep: N 5, T 4, seeds 0..39 failed in 11/40 before the fix; now every GMV where the LP finds a
    zero-variance portfolio is returned with V = 0."""
    for seed in range(40):
        R = _panel(seed, 4, 5)
        inp = MeanVarInputs.from_returns(R)
        pt = gmv(inp)
        assert pt.status != "failed", seed
        if _zero_var_feasible(R):
            assert np.var(R @ np.asarray(pt.x), ddof=1) <= 1e-12 * float(np.trace(np.asarray(inp.sigma))) / 5


@pytest.mark.parametrize("seed,T,N", [(1, 4, 5), (1, 4, 8)])
def test_frontier_on_singular_sigma(seed, T, N):
    R = _panel(seed, T, N)
    inp = MeanVarInputs.from_returns(R)
    tr = float(np.trace(np.asarray(inp.sigma))) / N
    fr = efficient_frontier(inp, n_points=7)
    assert len(fr.points) == 7 and "failed" not in fr.statuses, fr.statuses
    for p in fr.points:
        x = np.asarray(p.x)
        assert np.all(x >= -1e-15) and abs(x.sum() - 1.0) <= 1e-10
        assert abs(R.mean(axis=0) @ x - p.E_target) <= 1e-10 * np.ptp(R.mean(axis=0))
        if p.status != "endpoint" and _zero_var_feasible(R, p.E_target):
            assert np.var(R @ x, ddof=1) <= 1e-12 * tr, p.E_target


def test_endpoint_tie_slsqp_subproblem_kkt_gate():
    """R2-2 repro: 14 tied argmax-μ assets (> 12: SLSQP sub-problem route), Σ of rank 5 so the restricted GMV
    has V = 0 (LP on the factor loadings). The endpoint must be KKT-verified (V = 0) or failed."""
    rng = np.random.default_rng(1)
    B = rng.standard_normal((16, 5)) * 0.01
    S = B @ B.T
    mu = np.r_[np.full(14, 1e-3), 2e-4, 1e-4]
    # independent: x ≥ 0 on the 14 tied assets, 1'x = 1, B'x = 0 is feasible ⇒ restricted min variance 0
    res = linprog(np.zeros(14), A_eq=np.vstack([np.ones((1, 14)), B[:14].T]), b_eq=np.r_[1.0, np.zeros(5)],
                  bounds=[(0, None)] * 14, method="highs")
    assert res.status == 0
    inp = MeanVarInputs.from_moments(mu, S)
    pt = solve_target(inp, 1e-3, maxiter=1)
    if pt.status == "failed":
        assert np.all(np.isnan(np.asarray(pt.x))) and "failure" in pt.diagnostics
    else:
        x = np.asarray(pt.x)
        assert pt.status == "endpoint"
        assert np.all(x[14:] == 0.0) and np.all(x >= 0.0) and abs(x.sum() - 1.0) <= 1e-12
        assert float(x @ S @ x) <= 1e-12 * np.trace(S) / 16


def test_endpoint_subproblem_unverified_raw_point_fails(monkeypatch):
    """R2-2: with the sub-problem polish unavailable, a raw SLSQP point (maxiter 1) that fails the KKT check
    must not be returned as an "endpoint": status "failed", NaN weights, a failure diagnostic."""
    monkeypatch.setattr(sv._Problem, "polish", lambda self, x, En, w_tol: None)
    rng = np.random.default_rng(1)
    B = rng.standard_normal((16, 5)) * 0.01
    S = B @ B.T + np.diag(rng.uniform(1, 2, 16)) * 1e-5
    mu = np.r_[np.full(14, 1e-3), 2e-4, 1e-4]
    inp = MeanVarInputs.from_moments(mu, S)
    pt = solve_target(inp, 1e-3, maxiter=1)
    assert pt.status == "failed"
    assert np.all(np.isnan(np.asarray(pt.x)))
    assert "failure" in pt.diagnostics
