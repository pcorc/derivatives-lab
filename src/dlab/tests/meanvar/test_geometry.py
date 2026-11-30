"""MV-G16 … MV-G19: three-asset geometry (Figs. 2 / 3), the critical line and the degeneracy guard.

MV-G16 (Fig-2 universe, X̄ inside) and MV-G17 (Fig-3 universe, X̄ outside: initial edge leg {1, 2}, then
{1, 2, 3}, then {2, 3}; ERRATA MK-12) against ``_p8_oracle.meanvar.geometry3`` at 1e-10. MV-G18: the tangency
points are collinear (second singular value ≤ 1e-12, MK-20), X̄ lies on the line, the path vertices equal the
exact frontier corners, path V non-decreasing. MV-G19 (MK-04 / MK-17 with the 2H clarification): Σ singular
(R₂ = 2R₁) but eig(2H) = (0.006306831231, 0.253693168769), X̄ = (2, −1), V(X̄) ≈ 0; a duplicate R₂ = R₁ + c gives
eig(2H) (0, .2) → the guard raises.

Sources: Phase 8 contract §0.3 MV5, §4.2 MV-G16 … MV-G19; catalog MK.C12; ERRATA MK-03, MK-04, MK-12, MK-17, MK-20.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.geometry import three_asset
from dlab.meanvar.solvers import exact_frontier
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


def _geo(name):
    mu, S = om.universe(name)
    inp = MeanVarInputs.from_moments(mu, S)
    return three_asset(inp), om.geometry3(mu, S), inp


@pytest.mark.parametrize("name, gid", [("FIG2", "MV-G16"), ("FIG3", "MV-G17")])
def test_geometry_matches_the_oracle(name, gid):
    geo, ref, _ = _geo(name)
    g = om.recompute_golden(gid)
    assert_close(geo.H, np.array(g["H"]).reshape(2, 2), atol=1e-15)
    assert_close(geo.b, g["b"], atol=1e-15)
    assert_close(geo.x_bar, g["x_bar"], atol=1e-10)
    assert_close(geo.x3_bar, g["x3_bar"], atol=1e-10)
    assert geo.inside is g["inside"]
    assert geo.regime == ("inside" if g["inside"] else "outside")
    assert_close(geo.E_bar, g["E_bar"], atol=1e-10)
    assert_close(geo.V_bar, ref["V_bar"], rtol=1e-10)
    assert_close(geo.isomean_slope, g["isomean_slope"], atol=1e-10)
    assert_close(geo.critical_direction, g["critical_direction"], atol=1e-10)
    assert_close(geo.eig_2H, ref["eig_2H"], rtol=1e-12)
    assert_close(geo.gmv_x, g["gmv_x"], atol=1e-10)
    assert_close(geo.path_E, g["path_E"], atol=1e-10)
    assert_close(geo.path_x, np.array(g["path_x"]), atol=1e-10)
    assert geo.path_supports == g["path_supports"]


def test_fig2_printed_values():
    geo, _, _ = _geo("FIG2")
    assert_close(geo.H, [[0.094, 0.069], [0.069, 0.0792]], atol=1e-15)
    assert_close(geo.b, [-0.087, -0.0684], atol=1e-15)
    assert_close(geo.x_bar, [0.808853118712, 0.158953722334], atol=1e-10)
    assert_close(geo.isomean_slope, -1.8, rtol=1e-12)
    assert geo.path_supports == ((0, 1, 2), (1, 2))


def test_fig3_initial_edge_leg_mk12():
    geo, _, _ = _geo("FIG3")
    assert geo.inside is False and geo.x3_bar < 0
    assert_close(geo.x3_bar, -0.0876, atol=1e-4)
    assert_close(geo.gmv_x, [0.738872403561, 0.261127596439, 0.0], atol=1e-10)
    assert geo.path_supports == ((0, 1), (0, 1, 2), (1, 2))
    assert_close(geo.path_E, [0.0478338279, 0.0492994846, 0.0932775274, 0.12], atol=1e-10)


@pytest.mark.parametrize("name", ["FIG2", "FIG3"])
def test_critical_line_is_straight_through_x_bar_mv_g18(name):
    geo, _, inp = _geo(name)
    mu, S = om.universe(name)
    E0 = np.linspace(0.03, 0.15, 9)
    P = geo.critical_point(E0)
    assert_close(P, om.tangency_points(mu, S, E0), atol=1e-12)
    sv = np.linalg.svd(P - P.mean(axis=0), compute_uv=False)
    assert sv[1] <= 1e-12
    d = geo.critical_direction / np.linalg.norm(geo.critical_direction)
    off = (geo.x_bar - P[0]) - ((geo.x_bar - P[0]) @ d) * d
    assert np.linalg.norm(off) <= 1e-12
    assert_close(geo.critical_point(geo.E_bar), geo.x_bar, atol=1e-14)
    fr = exact_frontier(inp)
    assert_close(geo.path_E, fr.corners_E, atol=1e-15)
    pv = np.einsum("ij,jk,ik->i", geo.path_x, S, geo.path_x)
    assert np.all(np.diff(pv) >= -1e-15)


def test_isomeans_and_the_footnote8_polynomial():
    geo, _, _ = _geo("FIG2")
    mu, S = om.universe("FIG2")
    rng = np.random.default_rng(4)
    X = rng.dirichlet(np.ones(3), size=20)
    assert_close(geo.variance_at(X[:, 0], X[:, 1]), np.einsum("ij,jk,ik->i", X, S, X), rtol=1e-12)
    E0 = 0.09
    x1 = np.array([0.0, 0.2, 0.4])
    x2 = geo.isomean_intercept(E0) + geo.isomean_slope * x1
    E = mu[2] + x1 * (mu[0] - mu[2]) + x2 * (mu[1] - mu[2])
    assert_close(E, E0, rtol=1e-13)
    assert isinstance(geo.variance_at(0.3, 0.3), float)


def test_vertical_isomeans_when_mu2_equals_mu3():
    _, S = om.universe("FIG2")
    geo = three_asset(MeanVarInputs.from_moments(np.array([0.05, 0.12, 0.12]), S))
    assert np.isnan(geo.isomean_slope)
    assert "vertical" in geo.diagnostics["isomean_form"]
    assert_close(geo.isomean_intercept(0.09), (0.09 - 0.12) / (0.05 - 0.12), rtol=1e-13)


def test_degeneracy_guard_uses_eig_2h_not_cond_sigma_mv_g19():
    g = om.recompute_golden("MV-G19")
    mu = np.array([0.05, 0.09, 0.14])
    geo = three_asset(MeanVarInputs.from_moments(mu, np.array(om.MK19_SIGMA)))
    assert_close(geo.eig_2H, g["eig_2H"], rtol=1e-12)
    assert_close(geo.eig_2H, [0.006306831231, 0.253693168769], atol=1e-12)
    assert_close(geo.x_bar, [2.0, -1.0], atol=1e-12)
    assert_close(geo.V_bar, 0.0, atol=1e-15)
    with pytest.raises(ValueError, match="inputs: the reduced footnote-8 matrix is not positive definite"):
        three_asset(MeanVarInputs.from_moments(mu, np.array(om.MK19_DUP_SIGMA)))
    assert_close(om.eig_2h(om.MK19_DUP_SIGMA), g["dup_eig_2H"], atol=1e-15)


def test_three_assets_required():
    mu, S = om.universe("U4")
    with pytest.raises(ValueError, match="N = 3"):
        three_asset(MeanVarInputs.from_moments(mu, S))
    with pytest.raises(ValueError, match="inputs"):
        three_asset(None)


def test_result_is_labelled_and_read_only():
    geo, _, _ = _geo("FIG3")
    assert geo.measure == "P"
    with pytest.raises(ValueError):
        geo.H[0, 0] = 1.0
