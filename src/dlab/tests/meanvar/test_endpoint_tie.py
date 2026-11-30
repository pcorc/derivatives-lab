"""MV-G12: the E = max μ endpoint is the GMV restricted to argmax μ, never a target-equality solve (MK-13, MK-25).

Tie universe μ (.10, .10, .05), Σ [[.04, .002, .001], [.002, .04, .001], [.001, .001, .02]]: the endpoint is
(.5, .5, 0), V 0.021, status "endpoint", tie flagged (oracle ``max_e_endpoint``; 1e-12). The scipy 1.18.1 SLSQP
false success (0.4149…, 0.5851…, 0) is version dependent (documentation only). The SLSQP runner is monkeypatched
to raise if it is ever called with the target equality at normalized max μ.

Sources: Phase 8 contract §0.3 MV3, MV4, §0.4 MK-25, §4.2 MV-G12; ERRATA MK-13, MK-25.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar import solvers
from dlab.meanvar.frontier import efficient_frontier
from dlab.meanvar.solvers import solve_target
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


@pytest.fixture
def guarded(monkeypatch):
    """The SLSQP runner raising when called with the target equality at max μ̃ (normalized max = 1 − mean)."""
    real = solvers._run_slsqp
    calls = []

    def guard(Sn, mun, En, x0, ftol, maxiter):
        calls.append(En)
        if En is not None and abs(En - float(mun.max())) <= 1e-12:
            raise AssertionError("SLSQP called with the target equality at E = max mu (MK-25)")
        return real(Sn, mun, En, x0, ftol, maxiter)

    monkeypatch.setattr(solvers, "_run_slsqp", guard)
    return calls


def test_tie_endpoint_mv_g12(guarded):
    g = om.recompute_golden("MV-G12")
    mu, S = om.universe("TIE")
    fr = efficient_frontier(MeanVarInputs.from_moments(mu, S), n_points=20)
    ep = fr.endpoint
    assert ep.status == "endpoint" and fr.tie is True
    assert ep.diagnostics["tied"] == tuple(g["tied"]) == (0, 1)
    assert_close(ep.x, g["x"], atol=1e-12)
    assert_close(ep.V, g["V"], rtol=1e-12)
    assert_close(ep.V, 0.021, rtol=1e-12)
    for i in ep.diagnostics["tied"]:
        assert ep.V <= S[i, i]                           # V ≤ V of every tied vertex (MK-13)
    assert fr.diagnostics["tied_assets"] == (0, 1)
    assert len(guarded) > 0                              # the sweep did use SLSQP, never at max μ


def test_solve_target_at_max_mu_is_the_endpoint(guarded):
    mu, S = om.universe("TIE")
    pt = solve_target(MeanVarInputs.from_moments(mu, S), 0.10)
    assert pt.status == "endpoint" and pt.efficient is True
    assert_close(pt.x, om.max_e_endpoint(mu, S)["x"], atol=1e-12)
    assert pt.kkt["stationarity"] <= 1e-13 and pt.kkt["dual_infeasibility"] <= 1e-13
    assert pt.diagnostics["route"]["route"] == "enumeration"


def test_unique_argmax_is_the_vertex(guarded):
    mu, S = om.universe("U4")
    pt = solve_target(MeanVarInputs.from_moments(mu, S), 0.13)
    assert pt.status == "endpoint" and pt.diagnostics["tie"] is False
    assert_close(pt.x, [0, 0, 0, 1], atol=1e-300)
    assert_close(pt.V, 0.0784, rtol=1e-14)


def test_min_mu_endpoint_is_inefficient_unless_it_is_the_gmv():
    mu, S = om.universe("U4")
    pt = solve_target(MeanVarInputs.from_moments(mu, S), 0.06)
    assert pt.status == "endpoint" and pt.efficient is False
    assert_close(pt.x, [1, 0, 0, 0], atol=1e-300)
    S2 = np.diag([0.01, 0.04, 0.09])                         # argmin μ asset is also the GMV vertex
    pt2 = solve_target(MeanVarInputs.from_moments(np.array([0.02, 0.05, 0.1]), S2), 0.02)
    assert pt2.status == "endpoint"


def test_large_tie_uses_the_subproblem_route():
    rng = np.random.default_rng(9)
    _, S = om.random_universe(rng, 14)
    mu = np.r_[np.full(13, 0.001), 0.0002]
    pt = solve_target(MeanVarInputs.from_moments(mu, S), 0.001)
    assert pt.status == "endpoint" and pt.diagnostics["route"]["route"] == "slsqp_subproblem"
    assert pt.diagnostics["route"]["polished"] is True
    x_ref, V_ref, _ = om.gmv_enumeration(S[:13, :13])
    assert_close(pt.x[:13], x_ref, atol=1e-10)
    assert_close(pt.x[13], 0.0, atol=1e-300)


def test_false_success_point_fails_the_kkt_threshold():
    mu, S = om.universe("TIE")
    k = solvers.kkt_residuals(om.MK25_FALSE_SUCCESS_X, MeanVarInputs.from_moments(mu, S), E=0.10)
    assert k["stationarity"] > solvers.KKT_TOL
    fs = np.asarray(om.MK25_FALSE_SUCCESS_X)
    assert_close(float(fs @ S @ fs), om.recompute_golden("MV-G12")["false_success_V"], rtol=1e-11)
