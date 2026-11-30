"""MV-G9 and MV-G10: the normalized SLSQP + polish + KKT target solver against the exact enumeration.

MV-G9 (U4 frontier points E .08 / .10; oracle ``exact_target``): polished x 1e-10, V 1e-12 relative — a
**support-identification** check (polish and the enumeration solve the same KKT system on the support); raw SLSQP
x 1e-5, V 1e-9 relative — solver accuracy. MV-G10: SLSQP vs exact on seeded 6-asset daily-scale universes (seed
20261129): raw |Δx| ≤ 1e-5, |ΔV|/V ≤ 1e-9, stationarity ≤ 1e-4, no failure, no support mismatch (w_tol 1e-8);
polished ≤ 1e-10 / 1e-12. Non-slow: 5 universes × 5 points; slow: 40 × 23 as a warm-started sweep.
MV3 (d): a point that fails the KKT check is never reported as a success (retry, then "failed" with NaN weights).

Sources: Phase 8 contract §0.3 MV3, §4.2 MV-G9, MV-G10; catalog MK.C07; ERRATA MK-07, MK-08, MK-25.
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


@pytest.fixture(scope="module")
def u4():
    mu, S = om.universe("U4")
    return MeanVarInputs.from_moments(mu, S)


@pytest.mark.parametrize("E", [0.08, 0.10])
def test_u4_points_mv_g9(u4, E):
    g = om.recompute_golden("MV-G9")[f"E{E}"]
    pt = solve_target(u4, E)
    assert pt.status == "polished" and pt.efficient is True
    assert pt.support == tuple(g["support"])
    assert_close(pt.x, g["x"], atol=1e-10)                     # support identification (polish = exact KKT)
    assert_close(pt.V, g["V"], rtol=1e-12)
    assert_close(pt.E, E, rtol=1e-13)
    raw = np.asarray(pt.diagnostics["raw_x"])                   # solver accuracy of the raw SLSQP point
    assert_close(raw, g["x"], atol=1e-5)
    assert_close(float(raw @ np.asarray(u4.sigma) @ raw), g["V"], rtol=1e-9)
    assert pt.kkt["stationarity"] <= 1e-12 and pt.kkt["dual_infeasibility"] <= 1e-12
    assert pt.measure == "P"


def _interior_targets(mu, S, k):
    c = om.exact_corners(mu, S)
    lo, hi = c["E"][0], c["E"][-1]
    return np.linspace(lo, hi, k + 2)[1:-1]


def _check_universe(mu, S, targets, sweep):
    inp = MeanVarInputs.from_moments(mu, S)
    if sweep:
        fr = efficient_frontier(inp, e_grid=targets)
        pts = fr.points
    else:
        pts = [solve_target(inp, E) for E in targets]
    pieces = om.parametric_pieces(mu, S)
    for E, pt in zip(targets, pts):
        x_ex, sup = om.exact_target(mu, S, E, pieces)
        V_ex = float(x_ex @ S @ x_ex)
        assert pt.status in ("polished", "converged", "retried"), pt.diagnostics
        assert pt.kkt["stationarity"] <= 1e-4
        assert pt.support == sup, (E, pt.support, sup)
        raw = np.asarray(pt.diagnostics.get("raw_x", pt.x))
        assert_close(raw, x_ex, atol=1e-5)
        assert_close(float(raw @ S @ raw), V_ex, rtol=1e-9)
        if pt.status == "polished":
            assert_close(pt.x, x_ex, atol=1e-10)
            assert_close(pt.V, V_ex, rtol=1e-12)


def test_slsqp_vs_exact_on_seeded_universes_mv_g10_quick():
    for mu, S in om.random_universes(om.MV_G10_SEED, 5):
        _check_universe(mu, S, _interior_targets(mu, S, 5), sweep=False)


@pytest.mark.slow
def test_slsqp_vs_exact_on_seeded_universes_mv_g10_full():
    for mu, S in om.random_universes(om.MV_G10_SEED, 40):
        _check_universe(mu, S, _interior_targets(mu, S, 23), sweep=True)


def test_methods_agree_on_u4(u4):
    for E in (0.075, 0.09, 0.115, 0.125):
        a = solve_target(u4, E, method="slsqp")
        b = solve_target(u4, E, method="active_set")
        x_ex, _ = om.exact_target(om.universe("U4")[0], om.universe("U4")[1], E)
        assert_close(b.x, x_ex, atol=1e-13)
        assert_close(a.x, b.x, atol=1e-10)
        assert b.status == "polished"


def test_below_gmv_targets_are_feasible_but_inefficient(u4):
    pt = solve_target(u4, 0.065)
    assert pt.status == "polished" and pt.efficient is False
    mu, S = om.universe("U4")
    x_ex, _ = om.exact_target(mu, S, 0.065)
    assert_close(pt.x, x_ex, atol=1e-10)
    assert pt.V > om.recompute_golden("MV-G7")["V_gmv_long_only"]


def test_e_outside_the_long_only_range_raises_with_the_range(u4):
    with pytest.raises(ValueError, match=r"E must lie in the feasible long-only range \[min mu, max mu\]"):
        solve_target(u4, 0.131)
    with pytest.raises(ValueError, match="E must lie"):
        solve_target(u4, 0.05)


def test_warm_start_and_options_are_validated(u4):
    pt = solve_target(u4, 0.09, x0=[0.25, 0.25, 0.25, 0.25])
    assert pt.status == "polished"
    with pytest.raises(ValueError, match="x0"):
        solve_target(u4, 0.09, x0=[0.5, 0.5])
    for kw in ({"w_tol": 0.0}, {"ftol": -1.0}, {"maxiter": 0}, {"kkt_tol": float("nan")}, {"maxiter": 2.5}):
        with pytest.raises(ValueError):
            solve_target(u4, 0.09, **kw)
    with pytest.raises(ValueError, match="method"):
        solve_target(u4, 0.09, method="clarabel")


def test_active_set_above_twelve_assets_raises_naming_method():
    rng = np.random.default_rng(5)
    mu, S = om.random_universe(rng, 13)
    inp = MeanVarInputs.from_moments(mu, S)
    with pytest.raises(ValueError, match="method='active_set'"):
        solve_target(inp, float(np.median(mu)), method="active_set")


def test_a_kkt_failing_point_is_never_a_success(u4, monkeypatch):
    """MV3 (d): every SLSQP attempt returns a bad point and the polish is disabled → "failed", NaN weights."""
    bad = np.array([0.0, 0.3, 0.7, 0.0])                       # feasible-looking, far from optimal

    def fake(Sn, mun, En, x0, ftol, maxiter):
        x = bad.copy()
        x[0] = (En - mun[1:] @ x[1:]) / mun[0] if mun[0] != 0 else 0.0
        return x, {"success": True, "message": "Optimization terminated successfully", "warnings": ()}

    monkeypatch.setattr(solvers, "_run_slsqp", fake)
    monkeypatch.setattr(solvers._Problem, "polish", lambda self, x, En, w: None)
    pt = solve_target(u4, 0.10, x0=[0.25] * 4)
    assert pt.status == "failed"
    assert np.all(np.isnan(pt.x)) and np.isnan(pt.V) and np.isnan(pt.E)
    assert len(pt.diagnostics["attempts"]) == 2
    assert all(a["outcome"] in ("kkt_rejected", "non_finite") for a in pt.diagnostics["attempts"])


def test_a_retry_from_equal_weights_is_reported(u4, monkeypatch):
    real = solvers._run_slsqp
    calls = []

    def flaky(Sn, mun, En, x0, ftol, maxiter):
        calls.append(1)
        if len(calls) == 1:
            return np.array([0.0, 0.0, 1.0, 0.0]), {"success": True, "message": "fake", "warnings": ()}
        return real(Sn, mun, En, x0, ftol, maxiter)

    monkeypatch.setattr(solvers, "_run_slsqp", flaky)
    monkeypatch.setattr(solvers._Problem, "polish", lambda self, x, En, w: None)
    pt = solve_target(u4, 0.10, x0=[0.25] * 4)
    assert pt.status == "retried"
    assert pt.diagnostics["retries"] == 1 and pt.diagnostics["polished"] is False
    x_ex, _ = om.exact_target(*om.universe("U4"), 0.10)
    assert_close(pt.x, x_ex, atol=1e-5)
    assert pt.kkt["stationarity"] <= 1e-4


def test_raw_point_without_polish_is_converged(u4, monkeypatch):
    monkeypatch.setattr(solvers._Problem, "polish", lambda self, x, En, w: None)
    pt = solve_target(u4, 0.09)
    assert pt.status == "converged"
    x_ex, _ = om.exact_target(*om.universe("U4"), 0.09)
    assert_close(pt.x, x_ex, atol=1e-5)


def test_optimizer_messages_are_recorded_not_emitted(u4):
    pt = solve_target(u4, 0.11)
    att = pt.diagnostics["attempts"][0]
    assert {"start", "success", "message", "warnings", "outcome"} <= set(att)
