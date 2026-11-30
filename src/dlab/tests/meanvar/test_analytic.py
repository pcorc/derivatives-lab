"""MV-G14: the unconstrained analytic frontier by Cholesky solves ("standard extension, not in the 1952 paper").

MV-G14 (closed form; rtol 1e-12): A, B, C, D of U4 (``_p8_oracle.meanvar.analytic_abcd``), V(B/A) = 1/A,
dV/dE = 0 at B/A, symmetry about B/A, weights x(E) budget-feasible with mean E; cond(Σ) > cond_max and D ≤ tol
raise naming inputs (MV5). Singular Σ (the MK-04 R₂ = 2R₁ case) has cond inf and raises.

Sources: Phase 8 contract §0.3 MV5, §4.2 MV-G14; catalog MK.C10; ERRATA MK-01.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.analytic import unconstrained_frontier
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


@pytest.fixture(scope="module")
def af():
    mu, S = om.universe("U4")
    return unconstrained_frontier(MeanVarInputs.from_moments(mu, S))


def test_abcd_and_gmv_mv_g14(af):
    g = om.recompute_golden("MV-G7")
    assert_close([af.A, af.B, af.C, af.D], [g["A"], g["B"], g["C"], g["D"]], rtol=1e-12)
    assert_close(af.E_gmv, g["E_gmv_unconstrained"], rtol=1e-12)
    assert_close(af.V_gmv, g["V_gmv_unconstrained"], rtol=1e-12)
    assert_close(af.x_gmv, g["x_gmv_unconstrained"], rtol=1e-12)
    assert "standard extension, not in the 1952 paper" in af.tag
    assert af.measure == "P"


def test_parabola_vertex_and_symmetry(af):
    g = om.recompute_golden("MV-G14")
    assert_close(af.variance(af.B / af.A), g["V_at_B_over_A"], rtol=1e-12)
    assert_close(af.variance(af.B / af.A), 1.0 / af.A, rtol=1e-12)
    h = 0.01
    e0 = af.B / af.A
    assert_close(af.variance(e0 + h), af.variance(e0 - h), rtol=1e-12)
    slope = (af.variance(e0 + 1e-6) - af.variance(e0 - 1e-6)) / 2e-6           # analytic: 2(AE − B)/D = 0
    assert_close(slope, 0.0, atol=1e-9)


@pytest.mark.parametrize("E", [0.05, 0.08, 0.10, 0.2])
def test_weights_match_the_oracle_and_hit_the_target(af, E):
    mu, S = om.universe("U4")
    x = af.weights(E)
    assert_close(x, om.analytic_weights(mu, S, E), rtol=1e-12, atol=1e-14)
    assert_close(x.sum(), 1.0, rtol=1e-13)
    assert_close(float(mu @ x), E, rtol=1e-13)
    assert_close(float(x @ S @ x), af.variance(E), rtol=1e-12)
    assert_close(af.variance(E), om.analytic_variance(mu, S, E), rtol=1e-12)


def test_vectorized_evaluation(af):
    E = np.array([0.07, 0.09, 0.11])
    assert af.weights(E).shape == (3, 4)
    assert af.variance(E).shape == (3,)
    assert isinstance(af.variance(0.07), float)


def test_ill_conditioned_and_degenerate_inputs_raise():
    mu, S = om.universe("U4")
    with pytest.raises(ValueError, match="cond_max"):
        unconstrained_frontier(MeanVarInputs.from_moments(mu, S), cond_max=5.0)
    with pytest.raises(ValueError, match="D = AC - B"):
        unconstrained_frontier(MeanVarInputs.from_moments(np.full(4, 0.07), S))
    with pytest.raises(ValueError, match="cond"):
        unconstrained_frontier(MeanVarInputs.from_moments(np.array([0.05, 0.09, 0.14]), np.array(om.MK19_SIGMA)))
    with pytest.raises(ValueError, match="inputs"):
        unconstrained_frontier((mu, S))
    with pytest.raises(ValueError, match="cond_max"):
        unconstrained_frontier(MeanVarInputs.from_moments(mu, S), cond_max=float("inf"))
