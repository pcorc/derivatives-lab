"""Golden values of ``dlab.exposure.scenarios.revalue_grid`` (contract §3 acceptance).

Every golden is an independent closed form: the contract's hard-coded values and an in-test
regeneration from ``tests/_p3_oracle`` (generalized BSM written separately from dlab). Tolerances: P&L
rtol 1e-12 (atol 1e-9 near 0); the Level B error samples are quoted to 7 significant figures, so
rtol 1e-6 against the quotes and 1e-9 absolute against the oracle regeneration.

Sources: Phase 3 interface contract §3 (Single long call, Book A grid, Centre cell, Additivity,
Order, Scenario list); SPEC_GREEK_PNL_ATTRIBUTION §3.11, §6 A9; SPEC_DEFINED_OUTCOME_STRUCTURES T3;
catalog GP.C13, DO.C12, MS.C34; ERRATA GP-09, GP-16, GP-24, DO-17.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.scenarios import GridResult, ScenarioResult, revalue_grid, revalue_scenarios
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

DS = np.array([-0.10, -0.05, 0.0, 0.05, 0.10])
DV = np.array([-0.05, 0.0, 0.05])

CALL_PNL = np.array([
    [-5.2249410537, -4.2242799163, -3.1108097278],
    [-3.7596179872, -2.4691953320, -1.1575760243],
    [-1.3730013995, 0.0, 1.3754056729],
    [1.9125135184, 3.1505197711, 4.4556607728],
    [5.9095328422, 6.8788051306, 8.0153772613],
])
CALL_ERR_SAMPLES = {(4, 1): -1.408339e-01, (2, 2): -4.581021e-04, (0, 0): +4.532040e-01,
                    (1, 1): +9.531910e-03}
BOOK_A_PNL = np.array([
    [-9756.00828222, -9369.05874764, -8877.78221104],
    [-5515.95337546, -4878.37270653, -4220.15250548],
    [-773.77640172, 0.0, 750.45624565],
    [4528.52368939, 5281.29096672, 6034.52035194],
    [10307.97836908, 10923.81102806, 11605.08722274],
])
BOOK_A_ERR = np.array([
    [261.2781, -19.44958, -173.4623],
    [82.13398, 0.3652060, -38.37609],
    [-2.754764, 0.0, 1.822555],
    [64.61296, -5.313599, -52.39010],
    [201.2686, -57.26476, -227.9666],
])
BOOK_A_BASE = 34659.55596101823


def _single_call_book(K=100.0, tau=0.5, right="call", N=1.0, pid="C1", iid="C-100", und="A"):
    return Book.from_arrays(position_id=[pid], instrument_id=[iid], underlying_id=und, quantity=N,
                            multiplier=1.0, as_of=B.T_FRI, right=right, strike=K, expiry=tau)


def _snap(S=100.0, r=0.05, q=0.02, iv=None, und="A"):
    return MarketSnapshot(B.T_FRI, {und: S}, r, div_yield={und: q}, implied_vol=iv or {"C-100": 0.20},
                          source="scenario goldens")


def _oracle_grid(S, K, tau, r, q, sig, right, N, ds=DS, dv=DV):
    """(pnl, level-B Taylor) on the ds x dv grid from the independent oracle."""
    V0 = O.price(S, K, tau, r, sig, q, right)
    g = O.greeks(S, K, tau, r, sig, q, right)
    S1 = S * (1.0 + ds)[:, None]
    dS = S1 - S
    dvv = dv[None, :]
    pnl = N * (O.price(S1, K, tau, r, sig + dvv, q, right) - V0)
    tay = N * (g["delta"] * dS + 0.5 * g["gamma"] * dS**2 + g["vega"] * dvv + g["vanna"] * dS * dvv
               + 0.5 * g["volga"] * dvv**2)
    return pnl, tay


# --------------------------------------------------------------------------------------------- #
def test_single_long_call_grid():
    grid = revalue_grid(_single_call_book(), _snap(), spot_shocks=DS, vol_shocks=DV)
    assert isinstance(grid, GridResult)
    assert grid.pnl.shape == (5, 3)
    assert_close(grid.pnl, CALL_PNL, rtol=1e-12, atol=1e-9)
    pnl, tay = _oracle_grid(100.0, 100.0, 0.5, 0.05, 0.02, 0.20, "call", 1.0)
    assert_close(grid.pnl, pnl, rtol=1e-12, atol=1e-12)
    assert grid.taylor_level == "B"
    assert_close(grid.error, pnl - tay, atol=1e-11)
    for (i, j), v in CALL_ERR_SAMPLES.items():
        assert_close(grid.error[i, j], v, rtol=1e-6, label=f"error[{i},{j}]")
    assert_close(grid.error, grid.pnl - grid.taylor, rtol=1e-15, atol=1e-15)
    assert_close(grid.base_value, O.price(100.0, 100.0, 0.5, 0.05, 0.20, 0.02, "call"), rtol=1e-13)


def test_book_a_grid():
    book = B.book_a(B.T_FRI)
    snap = B.snapshot_a(B.T_FRI)
    grid = revalue_grid(book, snap, spot_shocks=DS, vol_shocks=DV)
    # the contract quotes these to 8 decimals: compare at half a unit of the last quoted digit;
    # the in-test oracle regeneration below carries the 1e-12 relative check
    assert_close(grid.pnl, BOOK_A_PNL, atol=5e-9)
    p1, t1 = _oracle_grid(100.0, 100.0, 0.5, 0.05, 0.02, 0.20, "call", 1000.0)
    p2, t2 = _oracle_grid(100.0, 95.0, 0.5, 0.05, 0.02, 0.22, "put", -500.0)
    eq = 300.0 * 100.0 * DS[:, None] * np.ones((1, 3))
    assert_close(grid.pnl, p1 + p2 + eq, rtol=1e-12, atol=1e-9)
    assert_close(grid.error, BOOK_A_ERR, rtol=1e-6, atol=1e-9)
    assert_close(grid.error, (p1 + p2) - (t1 + t2), atol=1e-8)
    assert_close(grid.base_value, BOOK_A_BASE, rtol=1e-12)
    assert isinstance(grid.base_value, float)


def test_centre_cell_is_zero():
    book = B.fund_b(B.T_FRI)
    snap = B.snapshot_fund_b(B.T_FRI)
    grid = revalue_grid(book, snap)                         # default 9 x 9 grid, centre (4, 4)
    assert grid.pnl.shape == (9, 9)
    assert_close(grid.spot_shocks, np.linspace(-0.1, 0.1, 9), rtol=1e-15, atol=1e-17)
    scale = float(np.sum(np.abs(book.units * np.array(
        [O.price(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call"),
         O.price(100.0, 95.0, 0.5, 0.05, 0.22, 0.02, "put"), 100.0,
         O.price(400.0, 420.0, 0.25, 0.05, 0.25, 0.0, "call")]))))
    assert abs(float(grid.pnl[4, 4])) <= 1e-12 * scale
    assert abs(float(grid.taylor[4, 4])) <= 1e-12 * scale


def test_additivity_book_equals_sum_of_position_grids():
    book = B.fund_b(B.T_FRI)
    snap = B.snapshot_fund_b(B.T_FRI)
    grid = revalue_grid(book, snap, group_by=("position_id",))
    assert grid.group_keys == ("position_id",)
    assert grid.group_labels.shape == (4, 1)
    assert grid.pnl_by_group.shape == (4, 9, 9)
    tot = grid.pnl_by_group.sum(axis=0)
    assert np.all(np.abs(tot - grid.pnl) <= 1e-12 * np.sum(np.abs(grid.pnl_by_group), axis=0) + 1e-300)
    assert_close(grid.taylor_by_group.sum(axis=0), grid.taylor, rtol=1e-12, atol=1e-9)
    assert_close(grid.error_by_group, grid.pnl_by_group - grid.taylor_by_group, rtol=1e-15, atol=1e-12)
    # per-position grids equal one-position books
    for g, pid in enumerate(grid.group_labels[:, 0].tolist()):
        i = book.position_id.tolist().index(pid)
        one = revalue_grid(book.select([i]), snap)
        assert_close(grid.pnl_by_group[g], one.pnl, rtol=1e-13, atol=1e-9)


ORDER_POINTS = [
    dict(K=100.0, tau=0.25, r=0.0, q=0.0, sig=0.2),
    dict(K=100.0, tau=0.5, r=0.05, q=0.02, sig=0.2),
    dict(K=110.0, tau=0.25, r=0.05, q=0.0, sig=0.2),
    dict(K=100.0, tau=0.138793726912051, r=0.0, q=0.0, sig=0.540370243444252),
]


@pytest.mark.parametrize("pt", ORDER_POINTS, ids=lambda p: f"K{p['K']:g}-tau{p['tau']:.3g}-sig{p['sig']:.3g}")
def test_level_b_error_is_third_order_on_joint_rays(pt):
    hs = np.array([0.01, 0.005, 0.0025, 0.00125])
    book = _single_call_book(K=pt["K"], tau=pt["tau"])
    snap = _snap(r=pt["r"], q=pt["q"], iv={"C-100": pt["sig"]})
    worst = []
    for h in hs:
        res = revalue_scenarios(book, snap, spot_shocks=[h, h, -h, -h], vol_shocks=[h, -h, h, -h])
        assert isinstance(res, ScenarioResult) and res.pnl.shape == (4,)
        worst.append(np.max(np.abs(res.error)))
    slope = loglog_slope(hs, worst)
    print(f"Level B scenario error slope at {pt}: {slope:.3f}")
    assert 2.85 <= slope <= 3.15


def test_do_t3_scenario_list_is_accepted():
    ds = np.array([-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10])
    dv = np.array([-0.03, 0.0, 0.03])
    book = B.book_a(B.T_FRI)
    grid = revalue_grid(book, B.snapshot_a(B.T_FRI), spot_shocks=ds, vol_shocks=dv)
    assert grid.pnl.shape == (7, 3)
    p1, _ = _oracle_grid(100.0, 100.0, 0.5, 0.05, 0.02, 0.20, "call", 1000.0, ds=ds, dv=dv)
    p2, _ = _oracle_grid(100.0, 95.0, 0.5, 0.05, 0.02, 0.22, "put", -500.0, ds=ds, dv=dv)
    eq = 300.0 * 100.0 * ds[:, None] * np.ones((1, 3))
    assert_close(grid.pnl, p1 + p2 + eq, rtol=1e-12, atol=1e-9)
