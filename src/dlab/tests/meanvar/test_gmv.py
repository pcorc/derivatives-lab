"""MV-G7 (numerical GMV) and MV-G11: the long-only GMV by SLSQP + polish, its Dirichlet dominance and the advisory
conditioning warning.

MV-G7 (oracle; rtol 1e-12 on the polished GMV); MV-G11: V_GMV ≤ V(x)(1 + 1e-9) over 10 000 flat Dirichlet draws
(the test's own fixed seed; ERRATA MK-16) and the oracle enumeration; cond(Σ) > 1e10 records an advisory warning.
Two assets: the GMV weight is clip(w*, 0, 1) (MK-02 oracle).

Sources: Phase 8 contract §0.3 MV3, MV5, §4.2 MV-G7, MV-G11; catalog MK.C08; ERRATA MK-01, MK-02, MK-16.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.frontier import gmv
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


@pytest.mark.parametrize("method", ["slsqp", "active_set"])
def test_u4_gmv_mv_g7(method):
    g = om.recompute_golden("MV-G7")
    mu, S = om.universe("U4")
    pt = gmv(MeanVarInputs.from_moments(mu, S), method=method)
    assert pt.status == "polished" and pt.E_target is None and pt.efficient is True
    assert_close(pt.x, g["x_gmv_long_only"], rtol=1e-12)
    assert_close(pt.V, g["V_gmv_long_only"], rtol=1e-12)
    assert_close(pt.E, g["E_gmv_long_only"], rtol=1e-12)


@pytest.mark.parametrize("name", ["FIG2", "FIG3", "TIE"])
def test_boundary_gmv_matches_enumeration(name):
    mu, S = om.universe(name)
    x, V, sup = om.gmv_enumeration(S)
    pt = gmv(MeanVarInputs.from_moments(mu, S))
    assert pt.support == sup
    assert_close(pt.x, x, atol=1e-12)
    assert_close(pt.V, V, rtol=1e-12)


def test_gmv_dominates_dirichlet_draws_mv_g11():
    mu, S = om.universe("U4")
    pt = gmv(MeanVarInputs.from_moments(mu, S))
    rng = np.random.default_rng(20261130)
    X = rng.dirichlet(np.ones(4), size=10_000)
    V = np.einsum("ij,jk,ik->i", X, S, X)
    assert np.all(pt.V <= V * (1.0 + 1e-9))
    assert_close(pt.V, om.gmv_enumeration(S)[1], rtol=1e-12)


@pytest.mark.parametrize("seed", [3, 4, 5])
def test_random_daily_gmv_matches_enumeration(seed):
    mu, S = om.random_universe(np.random.default_rng(seed), 8)
    x, V, sup = om.gmv_enumeration(S)
    pt = gmv(MeanVarInputs.from_moments(mu, S))
    assert pt.status == "polished" and pt.support == sup
    assert_close(pt.x, x, atol=1e-10)
    assert_close(pt.V, V, rtol=1e-12)


@pytest.mark.parametrize("s1, s2, rho", [(0.2, 0.3, 0.4), (0.1, 0.3, 0.6), (0.3, 0.2, 0.9)])
def test_two_asset_gmv_is_the_clipped_closed_form(s1, s2, rho):
    S = np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])
    pt = gmv(MeanVarInputs.from_moments(np.array([0.05, 0.08]), S))
    w = om.two_asset_long_only(s1, s2, rho)
    assert_close(pt.x, [w, 1.0 - w], atol=1e-12)


def test_ill_conditioned_sigma_records_an_advisory_warning():
    mu, S = om.universe("U4")
    S5 = np.zeros((5, 5))
    S5[:4, :4] = S
    S5[4, :4] = S5[:4, 4] = S[3]
    S5[4, 4] = S[3, 3] * (1.0 + 1e-12)                       # near-duplicate of asset 4: cond ≈ 1e13
    inp = MeanVarInputs.from_moments(np.r_[mu, 0.131], S5)
    assert inp.diagnostics["cond"] > 1e10
    pt = gmv(inp)
    assert any("cond(Sigma)" in w for w in pt.diagnostics["warnings"])
    assert pt.status in ("polished", "converged")
    assert_close(pt.V, om.gmv_enumeration(S)[1], rtol=1e-8)
    quiet = gmv(MeanVarInputs.from_moments(mu, S))
    assert quiet.diagnostics["warnings"] == ()
    loud = gmv(MeanVarInputs.from_moments(mu, S), cond_warn=2.0)
    assert any("cond(Sigma)" in w for w in loud.diagnostics["warnings"])
    loud_exact = gmv(MeanVarInputs.from_moments(mu, S), method="active_set", cond_warn=2.0)
    assert any("cond(Sigma)" in w for w in loud_exact.diagnostics["warnings"])


def test_gmv_validates_its_options():
    mu, S = om.universe("U4")
    inp = MeanVarInputs.from_moments(mu, S)
    with pytest.raises(ValueError, match="method"):
        gmv(inp, method="osqp")
    with pytest.raises(ValueError, match="cond_warn"):
        gmv(inp, cond_warn=0.0)
    with pytest.raises(ValueError, match="inputs"):
        gmv((mu, S))
