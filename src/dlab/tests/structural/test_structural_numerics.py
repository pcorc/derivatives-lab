"""Structural numerics (ERRATA BS-15, BS-19, BS-25; Phase 5 contract decision C2, §9.3).

The corrected routes: discount = BS_put(V, F) directly (>= 0), D = F e^{-rT} N(d2) + V N(-d1) (a sum of
non-negative terms), s = -log1p(-discount/(F e^{-rT}))/T when discount <= F e^{-rT}/2, else
-ln(D/(F e^{-rT}))/T. Tests assert signs, the E + D = V identity and agreement with the independent
oracle on the BS-25 grid (14,400 cells), never grid counts (ERRATA BS-15 / BS-12 clarification). The
naive routes are rebuilt in-test from oracle pieces to show what the corrected route fixes.

Sources: ERRATA BS-15, BS-19, BS-25 (and the BS-15/BS-12 clarification); SPEC_black_scholes_1973 v1 §3.5,
§6.2; v2 §3.7, §6.3; catalog BS.C10; Phase 5 interface contract §0.4, §9.3.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.structural.bs1973 import structural_value
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

F_GRID = 100.0
V_OVER_F = np.geomspace(0.05, 20.0, 30)
T_GRID = np.array([0.05, 0.25, 0.5, 1.0, 2.0, 5.0, 10.0, 30.0])
R_GRID = np.array([-0.03, -0.01, 0.0, 0.02, 0.05, 0.10])
S_GRID = np.array([0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2])


def bs25_grid():
    """The ERRATA BS-25 grid: V/F x T x r x sigma with F = 100 (14,400 cells), as (V, T, r, sigma)."""
    return np.meshgrid(V_OVER_F * F_GRID, T_GRID, R_GRID, S_GRID, indexing="ij")


@pytest.fixture(scope="module")
def grid():
    V, T, r, s = bs25_grid()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = structural_value(V, F_GRID, T, r, s, greeks=True)
    return V, T, r, s, res, O.structural(V, F_GRID, T, r, s)


def test_bs25_grid_has_no_negative_discount_debt_or_spread(grid):
    V, T, r, s, res, _ = grid
    assert V.size == 14_400
    for f in ("equity", "debt", "default_discount", "credit_spread"):
        a = getattr(res, f)
        assert np.all(np.isfinite(a)), f
        assert not np.any(a < 0.0), (f, float(a.min()))
    # tiny spreads exist on the grid (the regime BS-25 is about) and are resolved, not rounded to 0
    tiny = (res.credit_spread > 0.0) & (res.credit_spread < 1e-6)
    assert tiny.sum() > 1000
    assert res.diagnostics["n_spread_infinite"] == 0


def test_bs25_grid_identity_and_bounds(grid):
    V, T, r, s, res, _ = grid
    FD = F_GRID * np.exp(-r * T)
    scale = np.maximum(V, FD)
    gap = np.abs(res.equity + res.debt - V)
    assert np.all(gap <= 1e-14 * scale), float((gap / scale).max())
    # 0 <= discount <= F e^{-rT}; min(V,F e^{-rT})-type bounds on D: D <= V and D <= F e^{-rT}
    assert np.all(res.default_discount <= FD * (1.0 + 1e-15))
    assert np.all(res.debt <= V + 1e-14 * scale) and np.all(res.debt <= FD + 1e-14 * scale)
    assert_close(res.riskless_debt, FD, rtol=1e-15, label="riskless")


def test_bs25_grid_matches_the_oracle(grid):
    V, T, r, s, res, ref = grid
    for f in ("equity", "debt", "default_discount", "riskless_debt"):
        assert_close(getattr(res, f), ref[f], rtol=1e-12, atol=1e-14 * F_GRID, label=f)
    # discounts and spreads span 300 orders of magnitude: relative agreement where they are normal
    for f in ("default_discount", "credit_spread"):
        a, b = getattr(res, f), ref[f]
        big = np.abs(b) > 1e-290
        assert_close(a[big], b[big], rtol=1e-11, label=f"relative {f}")
    g = res.greeks
    assert_close(g["dE_dV"], ref["N_d1"], rtol=1e-12, atol=1e-300, label="N(d1)")
    assert_close(g["dD_dV"], ref["N_minus_d1"], rtol=1e-12, atol=1e-300, label="N(-d1)")
    assert_close(g["q_default"], ref["q_default"], rtol=1e-12, atol=1e-300, label="N(-d2)")
    assert_close(g["dD_dF"], ref["dD_dF"], rtol=1e-12, atol=1e-300, label="dD/dF")


def test_spread_routes_are_counted(grid):
    *_, res, _ = grid
    d = res.diagnostics
    assert d["n_spread_log1p"] + d["n_spread_log_ratio"] == res.credit_spread.size
    assert d["n_spread_log1p"] > 0 and d["n_spread_log_ratio"] > 0


def test_naive_routes_fail_where_the_corrected_route_does_not(grid):
    """BS-15 / BS-25: D = V - E gives negative discounts and v1's -ln(D/F)/T - r negative spreads on
    this grid (rebuilt from oracle pieces); the shipped values have none (asserted above)."""
    V, T, r, s, res, ref = grid
    FD = F_GRID * np.exp(-r * T)
    with np.errstate(divide="ignore", invalid="ignore"):
        disc_sub = FD - (V - ref["equity"])
        s_v1 = -np.log((V - ref["equity"]) / F_GRID) / T - r
    assert np.any(disc_sub < 0.0)
    assert np.any(s_v1 < 0.0)


@pytest.mark.replication
def test_tiny_spread_bs25_example():
    """Exact (ERRATA BS-25): V 100, F 50, T 1, r 5%, sigma 12%: put 3.757213e-10, s 7.899700e-12."""
    res = structural_value(100.0, 50.0, 1.0, 0.05, 0.12)
    gold = O.GOLDENS["BS-structural"].values["tiny_spread"]
    assert_close(res.default_discount, gold["put"], rtol=1e-9, label="put")
    assert_close(res.credit_spread, gold["spread"], rtol=1e-9, label="spread")
    ref = O.structural(100.0, 50.0, 1.0, 0.05, 0.12)
    assert_close(res.credit_spread, ref["credit_spread"], rtol=1e-12, label="oracle spread")
    assert_close(res.default_discount, 3.757213e-10, rtol=1e-6, label="printed put")
    assert_close(res.credit_spread, 7.899700e-12, rtol=1e-6, label="printed spread")
    # v1's form loses ~1.6e-5 relative here (ERRATA BS-25 evidence 7.899577e-12)
    v1 = -np.log(ref["debt"] / 50.0) / 1.0 - 0.05
    assert abs(v1 / ref["credit_spread"] - 1.0) > 1e-6


@pytest.mark.replication
@pytest.mark.parametrize("V", [1e-9, 1e-12, 1e-100])
def test_deep_insolvency_spread_and_debt(V):
    """Exact (ERRATA BS-25): F 80, T 5, r 5%, sigma .25: spread 4.9710584943 / 6.3526095501 /
    46.8781071868 at V 1e-9 / 1e-12 / 1e-100; D/V = 1 to 1e-12 (the subtraction route D = F e^{-rT} -
    put loses 3.5e-6 / 1.9e-3 / 100%)."""
    res = structural_value(V, 80.0, 5.0, 0.05, 0.25, greeks=True)
    gold = O.GOLDENS["BS-structural"].values["insolvent_spread"][V]
    ref = O.structural(V, 80.0, 5.0, 0.05, 0.25)
    assert_close(res.credit_spread, gold, rtol=1e-12, label="spread golden")
    assert_close(res.credit_spread, ref["credit_spread"], rtol=1e-12, label="spread oracle")
    assert_close(res.debt / V, 1.0, rtol=1e-12, label="D/V")
    assert_close(res.debt, ref["debt"], rtol=1e-12, label="D oracle")
    assert res.equity >= 0.0 and res.equity < 1e-12 * V
    sub = ref["riskless_debt"] - ref["default_discount"]
    assert abs(sub / V - 1.0) > 1e-6          # what the corrected sum route fixes
    assert res.diagnostics["n_spread_infinite"] == 0
