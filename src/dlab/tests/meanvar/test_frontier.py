"""MV-G13: frontier sweep invariants, exact corner localization and the degenerate / out-of-range cases.

MV-G13 (identities): V strictly increasing on (E_GMV, max μ] for PD Σ; second divided differences ≥ −tol (ERRATA
MK-21: the grid is not uniform after corners); every constant-support stretch fits one parabola (residual
1e-12·V on polished points); the interior (full-support) stretch equals the analytic V(E) (``_p8_oracle``
Cholesky form); corners localized exactly (vs the oracle enumeration; MV-G8 corner E 1e-10); E outside
[min μ, max μ] raises; E ∈ [min μ, E_GMV) is feasible but ``efficient=False``; equal μ → a single degenerate point.

Sources: Phase 8 contract §0.3 MV4, §4.2 MV-G8, MV-G13; catalog MK.C09; ERRATA MK-07, MK-21, MK-23.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from dlab.meanvar.frontier import efficient_frontier
from dlab.meanvar.types import MeanVarInputs
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


@pytest.fixture(scope="module")
def u4():
    mu, S = om.universe("U4")
    return MeanVarInputs.from_moments(mu, S)


@pytest.fixture(scope="module")
def u4_front(u4):
    return efficient_frontier(u4)


def test_grid_endpoints_and_statuses(u4_front):
    g = om.recompute_golden("MV-G7")
    assert len(u4_front.points) == 50
    assert_close(u4_front.E_target[0], g["E_gmv_long_only"], rtol=1e-12)
    assert_close(u4_front.E_target[-1], 0.13, rtol=1e-15)
    assert u4_front.statuses[-1] == "endpoint"
    assert set(u4_front.statuses[:-1]) == {"polished"}
    assert u4_front.endpoint is u4_front.points[-1]
    assert_close(u4_front.endpoint.x, [0, 0, 0, 1], atol=1e-300)
    assert all(p.efficient for p in u4_front.points)
    assert u4_front.diagnostics["corners_complete"] is True


def test_v_strictly_increasing_and_convex_by_divided_differences(u4_front):
    E, V = u4_front.E, u4_front.V
    assert np.all(np.diff(V) > 0.0)
    slopes = np.diff(V) / np.diff(E)
    dd = np.diff(slopes) / (E[2:] - E[:-2])
    assert np.all(dd >= -1e-9 * np.max(np.abs(dd)))


def test_corners_are_localized_exactly_mv_g8(u4_front):
    g = om.recompute_golden("MV-G8")
    assert u4_front.corner_supports == g["supports"]
    assert_close(u4_front.corners_E, g["corners_E"], atol=1e-10)
    assert_close(u4_front.corners_V, g["corners_V"], rtol=1e-10)
    assert_close(u4_front.corners_x, g["corners_x"], atol=1e-10)


def test_each_constant_support_stretch_is_one_parabola(u4_front):
    E, V = u4_front.E, u4_front.V
    sup = [p.support for p in u4_front.points]
    for s in set(sup):
        idx = [i for i, t in enumerate(sup) if t == s and u4_front.statuses[i] == "polished"]
        if len(idx) < 4:
            continue
        c = np.polyfit(E[idx], V[idx], 2)
        resid = np.polyval(c, E[idx]) - V[idx]
        assert np.max(np.abs(resid)) <= 1e-12 * np.max(V[idx]), (s, np.max(np.abs(resid)))


def test_interior_stretch_equals_the_analytic_parabola(u4_front):
    mu, S = om.universe("U4")
    full = [i for i, p in enumerate(u4_front.points) if p.support == (0, 1, 2, 3)]
    assert len(full) >= 10
    E = u4_front.E[full]
    assert_close(u4_front.V[full], om.analytic_variance(mu, S, E), rtol=1e-12)
    for i in full[::5]:
        assert_close(u4_front.x[i], om.analytic_weights(mu, S, float(u4_front.E[i])), atol=1e-12)


@pytest.mark.parametrize("name", ["FIG2", "FIG3", "TIE"])
def test_three_asset_corners_match_the_oracle(name):
    mu, S = om.universe(name)
    fr = efficient_frontier(MeanVarInputs.from_moments(mu, S), n_points=30)
    c = om.exact_corners(mu, S)
    assert fr.corner_supports == c["supports"]
    assert_close(fr.corners_E, c["E"], atol=1e-10)
    assert_close(fr.corners_x, np.array(c["x"]), atol=1e-10)


def test_ten_asset_frontier_sweep_matches_the_enumeration():
    mu, S = om.random_universe(np.random.default_rng(2026), 10)
    inp = MeanVarInputs.from_moments(mu, S)
    fr = efficient_frontier(inp, n_points=25)
    c = om.exact_corners(mu, S)
    assert fr.diagnostics["corners_complete"] is True
    assert fr.corner_supports == c["supports"]
    assert_close(fr.corners_E, c["E"], atol=1e-10 * np.ptp(mu))
    ex = efficient_frontier(inp, n_points=25, method="active_set")
    assert_close(fr.x, ex.x, atol=1e-10)
    assert ex.corner_supports == c["supports"]


def test_e_grid_below_gmv_is_feasible_but_inefficient(u4):
    g = om.recompute_golden("MV-G7")
    fr = efficient_frontier(u4, e_grid=[0.062, 0.066, g["E_gmv_long_only"], 0.09, 0.13])
    assert [p.efficient for p in fr.points] == [False, False, True, True, True]
    mu, S = om.universe("U4")
    for E, p in zip((0.062, 0.066), fr.points[:2]):
        x, _ = om.exact_target(mu, S, E)
        assert_close(p.x, x, atol=1e-10)
        assert p.V > g["V_gmv_long_only"]
    assert fr.points[2].diagnostics["reused"] == "gmv"


def test_e_grid_at_min_mu_is_the_argmin_endpoint(u4):
    fr = efficient_frontier(u4, e_grid=[0.06, 0.1])
    p = fr.points[0]
    assert p.status == "endpoint" and p.efficient is False
    assert_close(p.x, [1, 0, 0, 0], atol=1e-300)


@pytest.mark.parametrize("grid", [[0.05, 0.1], [0.08, 0.131], [0.1, 0.08], [0.08, 0.08], [], [[0.08, 0.09]]])
def test_bad_e_grids_raise_naming_e_grid(u4, grid):
    with pytest.raises(ValueError, match="e_grid"):
        efficient_frontier(u4, e_grid=grid)


def test_out_of_range_message_names_the_range(u4):
    with pytest.raises(ValueError, match=r"\[min mu, max mu\] = \[0.06, 0.13\]"):
        efficient_frontier(u4, e_grid=[0.08, 0.2])


def test_equal_mu_gives_a_single_degenerate_point():
    _, S = om.universe("U4")
    fr = efficient_frontier(MeanVarInputs.from_moments(np.full(4, 0.07), S))
    assert fr.degenerate is True and len(fr.points) == 1 and fr.endpoint is None
    x, V, _ = om.gmv_enumeration(S)
    assert_close(fr.points[0].x, x, atol=1e-12)
    assert "footnote 9" in fr.diagnostics["degenerate"]


def test_gmv_with_the_maximal_mean_is_a_single_point():
    S = np.array([[0.01, 0.018], [0.018, 0.09]])           # σ (.1, .3), ρ .6: w* = 1.125, GMV = vertex 1
    fr = efficient_frontier(MeanVarInputs.from_moments(np.array([0.1, 0.05]), S))
    assert len(fr.points) == 1 and fr.points[0].status == "endpoint"
    assert "single_point" in fr.diagnostics


def test_long_short_is_out_of_scope(u4):
    with pytest.raises(ValueError, match="long_only"):
        efficient_frontier(u4, long_only=False)
    with pytest.raises(ValueError, match="long_only"):
        efficient_frontier(u4, long_only=0)
    with pytest.raises(ValueError, match="n_points"):
        efficient_frontier(u4, n_points=1)


def test_to_record_is_json_serializable_with_its_label(u4_front):
    rec = u4_front.to_record()
    text = json.dumps(rec, allow_nan=False)
    back = json.loads(text)
    assert back["measure"] == "P" and back["method"] == "slsqp" and back["n_points"] == 50
    assert back["corner_supports"] == [list(s) for s in u4_front.corner_supports]
    assert_close(back["corners_E"], u4_front.corners_E, rtol=1e-15)


def test_result_arrays_are_read_only(u4_front):
    for a in (u4_front.E, u4_front.V, u4_front.x, u4_front.corners_E, u4_front.corners_x):
        with pytest.raises(ValueError):
            a[0] = 0.0
