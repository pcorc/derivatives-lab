"""Input policy of the meanvar public functions (contract §0.2 D-inf, §0.5 Validation, MV2).

Bools are refused wherever a number is required; ±inf raises naming the argument; contract terms (targets,
tolerances, counts, configuration) also refuse NaN; invalid choices raise ValueError naming the argument. No
RuntimeWarning is ever emitted (the suite runs with ``-W error::RuntimeWarning``).

Sources: Phase 8 contract §0.2 (D-inf), §0.3 MV2, §0.5, §13.4.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.meanvar.analytic import two_asset, unconstrained_frontier
from dlab.meanvar.estimators import annualize
from dlab.meanvar.frontier import efficient_frontier, gmv
from dlab.meanvar.portfolio import portfolio_stats, segment_variance
from dlab.meanvar.solvers import exact_frontier, kkt_residuals, solve_target
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._p8_oracle import meanvar as om


@pytest.fixture(scope="module")
def u4():
    mu, S = om.universe("U4")
    return MeanVarInputs.from_moments(mu, S)


@pytest.mark.parametrize("bad", [True, np.bool_(False), float("inf"), float("-inf"), float("nan"), "0.1", None,
                                 [0.08]])
def test_solve_target_E(u4, bad):
    with pytest.raises(ValueError, match="E"):
        solve_target(u4, bad)


@pytest.mark.parametrize("kw", [{"w_tol": True}, {"ftol": float("inf")}, {"kkt_tol": float("nan")},
                                {"maxiter": True}, {"x0": [True, False, False, False]},
                                {"x0": [np.inf, 0, 0, 0]}])
def test_solve_target_options(u4, kw):
    with pytest.raises(ValueError):
        solve_target(u4, 0.09, **kw)


@pytest.mark.parametrize("kw", [{"n_points": True}, {"n_points": 10.0}, {"e_grid": [0.08, np.nan]},
                                {"e_grid": [0.08, np.inf]}, {"e_grid": [True, False]}, {"method": "SLSQP"}])
def test_efficient_frontier_options(u4, kw):
    with pytest.raises(ValueError):
        efficient_frontier(u4, **kw)


def test_inputs_must_be_meanvar_inputs(u4):
    mu, S = om.universe("U4")
    for fn in (gmv, exact_frontier, efficient_frontier, unconstrained_frontier):
        with pytest.raises(ValueError, match="inputs"):
            fn((mu, S))
    with pytest.raises(ValueError, match="inputs"):
        solve_target({"mu": mu}, 0.09)
    with pytest.raises(ValueError, match="inputs"):
        kkt_residuals(np.ones(4) / 4, None)
    with pytest.raises(ValueError, match="inputs"):
        segment_variance(np.ones(4) / 4, np.ones(4) / 4, None, 0.5)


def test_weights_refuse_bools_and_infinities(u4):
    with pytest.raises(ValueError, match="x"):
        portfolio_stats([True, False, False, False], u4)
    with pytest.raises(ValueError, match="x"):
        portfolio_stats([np.inf, 0, 0, 0], u4)
    with pytest.raises(ValueError, match="x"):
        portfolio_stats([np.nan, 0, 0, 1], u4)
    with pytest.raises(ValueError, match="x"):
        kkt_residuals([True, False, False, False], u4)


@pytest.mark.parametrize("args, kw", [((True, 1e-4, 252), {"method": "linear"}),
                                      ((4e-4, np.inf, 252), {"method": "linear"}),
                                      ((4e-4, 1e-4, True), {"method": "compound"}),
                                      ((4e-4, 1e-4, np.nan), {"method": "linear"})])
def test_annualize_policy(args, kw):
    with pytest.raises(ValueError):
        annualize(*args, **kw)


@pytest.mark.parametrize("args", [(True, 0.3, 0.1), (0.2, np.inf, 0.1), (0.2, 0.3, np.nan), (0.2, 0.3, "0.1")])
def test_two_asset_policy(args):
    with pytest.raises(ValueError):
        two_asset(*args)


def test_from_returns_policy_choices():
    R = np.random.default_rng(1).normal(0, 0.01, (20, 3))
    with pytest.raises(ValueError, match="kind"):
        MeanVarInputs.from_returns(R, kind="pct")
    with pytest.raises(ValueError, match="ddof"):
        MeanVarInputs.from_returns(R, ddof=True)
    with pytest.raises(ValueError, match="ddof"):
        MeanVarInputs.from_returns(R, ddof=20)
    with pytest.raises(ValueError, match="allow_large"):
        MeanVarInputs.from_returns(R, allow_large="yes")
    with pytest.raises(ValueError, match="psd_floor"):
        MeanVarInputs.from_returns(R, psd_policy="clip_warn", psd_floor=np.inf)


def test_no_runtime_warning_on_degenerate_inputs():
    S = np.array([[0.01, 0.02, 0.0], [0.02, 0.04, 0.0], [0.0, 0.0, 0.04]])     # singular Σ
    inp = MeanVarInputs.from_moments(np.array([0.05, 0.09, 0.14]), S)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        g = gmv(inp)
        fr = efficient_frontier(inp, n_points=6)
        st = portfolio_stats([2.0, -1.0, 0.0], inp)
    assert g.status in ("polished", "converged", "retried")
    assert fr.points[-1].status == "endpoint"
    assert np.isnan(st.enb)
