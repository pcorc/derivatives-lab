"""MV-G24 (data part): the ``viz.meanvar`` plot-data builders, checked numerically against ``_p8_oracle.meanvar``.

Structural assertions of the paper's schematic figures (contract §4.2 MV-G24): Fig. 1 — every random long-only
portfolio lies on or above the exact frontier, seed recorded and replayable (R3); Figs. 2 / 3 — parallel isomeans
with one slope, ellipses centred at X̄ (the contour grid equals the footnote-8 polynomial of the oracle), a straight
critical line through X̄, the exact efficient path, monotone in E; Fig. 6 — a monotone convex frontier, the corners
of the enumeration, the analytic parabola on the interior stretch and the unconstrained frontier weakly below;
Fig. 7 — V(λ) ≤ V at the ends for equal-variance ends (ERRATA MK-05, MK-15). numpy only (runs on the 1.26 floor).

Sources: Phase 8 contract §0.3 FG1, §4.1 (viz/meanvar.py), §4.2 MV-G24; catalog MK.C13.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.meanvar.frontier import efficient_frontier
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om
from dlab.viz import meanvar as vm


def _inp(name, measure="P"):
    mu, S = om.universe(name)
    return MeanVarInputs.from_moments(mu, S, measure=measure)


# ------------------------------------------------------------------ Fig. 1
def test_cloud_lies_above_the_exact_frontier_and_records_its_seed():
    d = vm.mv_cloud_data(_inp("U4"), n_draws=1500, n_points=20, seed=11)
    mu, S = om.universe("U4")
    assert d.diagnostics["seed"] == 11 and d.diagnostics["seed_drawn"] is False
    assert d.cloud_E.shape == d.cloud_V.shape == (1500,)
    assert np.all(d.cloud_E >= mu.min() - 1e-15) and np.all(d.cloud_E <= mu.max() + 1e-15)
    pieces = om.parametric_pieces(mu, S)
    x_g, V_g, _ = om.gmv_enumeration(S)
    assert np.all(d.cloud_V >= V_g * (1.0 - 1e-12))
    eff = np.flatnonzero((d.cloud_E >= float(x_g @ mu)) & (d.cloud_E < mu.max() - 1e-9))
    for i in eff[:300]:
        x, _ = om.exact_target(mu, S, float(d.cloud_E[i]), pieces)
        assert d.cloud_V[i] >= float(x @ S @ x) * (1.0 - 1e-12)
    c = om.exact_corners(mu, S)
    assert_close(d.corners_E, c["E"], atol=1e-12)
    assert_close([d.gmv_E, d.gmv_V], [float(x_g @ mu), V_g], rtol=1e-12)
    assert d.method == "active_set" and "seed 11" in d.caption


def test_cloud_replays_bitwise_and_records_fresh_entropy():
    a = vm.mv_cloud_data(_inp("FIG2"), n_draws=200, n_points=5, seed=None)
    assert a.diagnostics["seed_drawn"] is True
    b = vm.mv_cloud_data(_inp("FIG2"), n_draws=200, n_points=5, seed=a.diagnostics["seed"])
    assert np.array_equal(a.cloud_V, b.cloud_V)
    g = vm.mv_cloud_data(_inp("FIG2"), n_draws=10, n_points=5, seed=np.random.default_rng(1))
    assert g.diagnostics["seed"] == "generator"


# ------------------------------------------------------------------ Figs. 2 / 3
@pytest.mark.parametrize("name", ["FIG2", "FIG3"])
def test_geometry_structure(name):
    d = vm.mv_geometry_data(_inp(name), grid_n=41)
    mu, S = om.universe(name)
    ref = om.geometry3(mu, S)
    # parallel isomeans, one slope (G2)
    slopes = (d.isomean_X2[:, 1] - d.isomean_X2[:, 0]) / (d.isomean_X1[:, 1] - d.isomean_X1[:, 0])
    assert_close(slopes, -(mu[0] - mu[2]) / (mu[1] - mu[2]), rtol=1e-12)
    for k, E0 in enumerate(d.isomean_E):
        Ek = mu[2] + d.isomean_X1[k] * (mu[0] - mu[2]) + d.isomean_X2[k] * (mu[1] - mu[2])
        assert_close(Ek, E0, rtol=1e-12, atol=1e-15)
    # ellipses: the contour grid is the footnote-8 polynomial, centred at X̄
    H, b, s33 = om.reduced_hessian(S)
    G1, G2 = np.meshgrid(d.X1, d.X2, indexing="xy")
    P = np.stack([G1, G2], axis=-1)
    Vref = np.einsum("...i,ij,...j->...", P, H, P) + 2.0 * (P @ b) + s33
    assert_close(d.V_grid, Vref, rtol=1e-12, atol=1e-15)
    assert_close(d.x_bar, ref["x_bar"], atol=1e-12)
    grad = 2.0 * H @ d.x_bar + 2.0 * b
    assert_close(grad, 0.0, atol=1e-14)
    assert np.all(d.levels > ref["V_bar"]) and np.all(np.diff(d.levels) > 0)
    # straight critical line through X̄ along H⁻¹g
    u = d.critical_X[1] - d.critical_X[0]
    w = d.x_bar - d.critical_X[0]
    assert abs(u[0] * w[1] - u[1] * w[0]) <= 1e-12 * np.linalg.norm(u) * max(1.0, np.linalg.norm(w))
    dir_ref = np.asarray(ref["critical_direction"])
    assert abs(u[0] * dir_ref[1] - u[1] * dir_ref[0]) <= 1e-12 * np.linalg.norm(u) * np.linalg.norm(dir_ref)
    # the exact efficient path, monotone in E
    assert_close(d.path_X, np.array(ref["path_x"])[:, :2], atol=1e-10)
    assert_close(d.path_E, ref["path_E"], atol=1e-10)
    assert np.all(np.diff(d.path_E) > 0)
    pv = [float(np.r_[p, 1 - p.sum()] @ S @ np.r_[p, 1 - p.sum()]) for p in d.path_X]
    assert np.all(np.diff(pv) >= -1e-15)
    assert d.inside is ref["inside"] and d.regime == ("inside" if ref["inside"] else "outside")
    assert_close(d.triangle, [[0, 0], [1, 0], [0, 1], [0, 0]], atol=1e-300)


def test_geometry_needs_three_assets():
    with pytest.raises(ValueError, match="N = 3"):
        vm.mv_geometry_data(_inp("U4"))
    with pytest.raises(ValueError, match="n_isomeans"):
        vm.mv_geometry_data(_inp("FIG2"), n_isomeans=1)
    with pytest.raises(ValueError, match="inputs"):
        vm.mv_geometry_data(om.universe("FIG2"))


# ------------------------------------------------------------------ Fig. 6
def test_frontier_data_convex_monotone_with_exact_corners_and_parabola():
    d = vm.mv_frontier_data(_inp("U4"), n_points=30, method="slsqp")
    mu, S = om.universe("U4")
    assert np.all(np.diff(d.V) > 0)
    slopes = np.diff(d.V) / np.diff(d.E)
    assert np.all(np.diff(slopes) >= -1e-9 * np.max(np.abs(slopes)))
    c = om.exact_corners(mu, S)
    assert_close(d.corners_E, c["E"], atol=1e-10)
    assert d.corner_supports == c["supports"]
    assert_close(d.parabola_E[[0, -1]], c["E"][:2], atol=1e-10)
    assert_close(d.parabola_V, om.analytic_variance(mu, S, d.parabola_E), rtol=1e-12)
    inside = (d.E >= d.parabola_E[0]) & (d.E <= d.parabola_E[-1])
    assert_close(d.V[inside], om.analytic_variance(mu, S, d.E[inside]), rtol=1e-12)
    assert np.all(om.analytic_variance(mu, S, d.E) <= d.V * (1.0 + 1e-12))     # long / short weakly below
    assert_close(d.unconstrained_V, om.analytic_variance(mu, S, d.unconstrained_E), rtol=1e-12)
    assert d.statuses[-1] == "endpoint"


def test_frontier_data_without_a_full_support_stretch():
    d = vm.mv_frontier_data(_inp("FIG3"), n_points=12)
    assert d.parabola_E.size == 0 and "no full-support stretch" in d.diagnostics["note"]
    assert d.method == "active_set"


# ------------------------------------------------------------------ Fig. 7
def test_segment_data_equal_variance_ends():
    inp = _inp("FIG2")
    mu, S = om.universe("FIG2")
    x = np.array([0.4, 0.1, 0.5])
    dd = np.array([-0.4, 0.9, -0.5])
    y = x - 2.0 * float(x @ S @ dd) / float(dd @ S @ dd) * dd
    d = vm.mv_segment_data(inp, x, y, n=21, grid_n=31)
    assert_close(d.V, om.segment_variance(x, y, S, d.lam), rtol=1e-12)
    assert_close(d.V_x, d.V_y, rtol=1e-12)
    assert np.all(d.V <= d.V_x * (1.0 + 1e-12))
    rho = float(x @ S @ y) / np.sqrt(float(x @ S @ x) * float(y @ S @ y))
    assert_close(d.rho, rho, rtol=1e-12)
    assert_close(d.V, d.V_x * (1.0 - 2.0 * d.lam * (1.0 - d.lam) * (1.0 - rho)), rtol=1e-12)
    assert d.V_grid.shape == (31, 31) and d.segment_X.shape == (21, 2)


def test_segment_data_beyond_three_assets_has_no_plane():
    d = vm.mv_segment_data(_inp("U4"), [0.25] * 4, [0.1, 0.2, 0.3, 0.4], n=5)
    assert d.V_grid.size == 0 and d.segment_X.shape == (0, 2)


# ------------------------------------------------------------------ corner table
def test_corner_table_and_text():
    fr = efficient_frontier(_inp("U4", "P-forecast:sample"), n_points=20)
    d = vm.mv_corner_table_data(fr)
    assert_close(d.E, fr.corners_E, rtol=1e-15)
    assert_close(d.sd, np.sqrt(fr.corners_V), rtol=1e-15)
    assert d.stretches == (("a0", "a1", "a2", "a3"), ("a1", "a2", "a3"), ("a2", "a3"))
    text = vm.mv_corner_table_text(d)
    assert "stretch 1 -> 2: support {a1, a2, a3}" in text and "P-forecast:sample" in text
    assert len(text.splitlines()) == 2 + 4 + 3 + 1
    with pytest.raises(ValueError, match="frontier"):
        vm.mv_corner_table_data(None)
    with pytest.raises(ValueError, match="mv_corner_table_data"):
        vm.mv_corner_table_text(fr)


# ------------------------------------------------------------------ FG1: labels, units, read-only
@pytest.mark.parametrize("label", ["P", "P-forecast:ewma"])
def test_every_data_object_is_labelled_frozen_and_has_units(label):
    objs = [vm.mv_cloud_data(_inp("FIG2", label), n_draws=50, n_points=5),
            vm.mv_geometry_data(_inp("FIG2", label), grid_n=21),
            vm.mv_frontier_data(_inp("FIG2", label), n_points=6),
            vm.mv_segment_data(_inp("FIG2", label), [1, 0, 0], [0, 1, 0], n=5, grid_n=11),
            vm.mv_corner_table_data(efficient_frontier(_inp("FIG2", label), n_points=5))]
    for o in objs:
        assert o.measure == label
        assert type(o).__dataclass_params__.frozen and not type(o).__dataclass_params__.eq
        assert o.caption and "Sources:" in o.caption
        for name, v in vars(o).items():
            if isinstance(v, np.ndarray):
                assert name in o.units, (type(o).__name__, name)
                if v.size:
                    with pytest.raises(ValueError):
                        v.flat[0] = 0.0


def test_names_are_prefixed():
    for n in vm.__all__:
        assert n.startswith(("mv_", "Mv", "plot_mv_")), n
