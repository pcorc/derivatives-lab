"""Behaviour of ``dlab.exposure.scenarios`` (contract §3): shocks, guards, mixed engines, seeds, chunking.

Goldens are independent: the oracle ``tests/_p3_oracle`` for Black-Scholes cells, ``dlab.price``
(the public pricing API, not the scenario module) for the binomial / Monte Carlo legs, and the
engine's own Greeks for the Taylor columns of a first-order-only spec.

Sources: Phase 3 interface contract §0.2 (L4a, L10, L11, L12, L14), §1.7 (engine failures), §3
(Input guards, Mixed engines, Chunking); SPEC_GREEK_PNL_ATTRIBUTION §3.11, §6 A9; catalog GP.C13,
MS.C34, HP.C15 (mechanism), DO.C12; ERRATA GP-16, DO-17, MS-10, HP-28.
"""
from __future__ import annotations

import numpy as np
import pytest

import dlab
from dlab.core.instruments import Option
from dlab.core.market import Market
from dlab.core.result import validate_measure
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.exposure.scenarios import (
    DEFAULT_SPOT_SHOCKS,
    DEFAULT_VOL_SHOCKS,
    GridResult,
    ScenarioResult,
    revalue_grid,
    revalue_scenarios,
)
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close


def _book(K=100.0, tau=0.5, right="call", style="european", N=1.0, pid="C1", iid="C-1", und="A",
          mult=1.0):
    return Book.from_arrays(position_id=[pid], instrument_id=[iid], underlying_id=und, quantity=N,
                            multiplier=mult, as_of=B.T_FRI, right=right, style=style, strike=K,
                            expiry=tau)


def _snap(iv, S=100.0, r=0.05, q=0.02, und="A"):
    return MarketSnapshot(B.T_FRI, {und: S}, r, div_yield={und: q}, implied_vol=iv, source="t")


# --------------------------------------------------------------------------------------------- #
# result structure
# --------------------------------------------------------------------------------------------- #
def test_default_shocks():
    assert_close(DEFAULT_SPOT_SHOCKS, np.linspace(-0.10, 0.10, 9), rtol=1e-15, atol=1e-18)
    assert_close(DEFAULT_VOL_SHOCKS, np.linspace(-0.10, 0.10, 9), rtol=1e-15, atol=1e-18)


def test_grid_result_fields_labels_and_units():
    book = B.book_a(B.T_FRI)
    grid = revalue_grid(book, B.snapshot_a(B.T_FRI), spot_shocks=[-0.05, 0.0, 0.05],
                        vol_shocks=[-0.01, 0.0, 0.01])
    assert isinstance(grid, GridResult)
    assert grid.vol_move == "sticky_strike" and grid.shock_source == "deterministic"
    assert grid.horizon == 0.0 and grid.taylor_level == "B"
    assert grid.pnl.shape == grid.taylor.shape == grid.error.shape == (3, 3)
    assert grid.stderr_shocked_value.shape == (3, 3) and grid.n_invalid.shape == (3, 3)
    assert grid.n_engine_error.dtype.kind == "i" and grid.n_invalid.dtype.kind == "i"
    assert grid.group_keys is None and grid.pnl_by_group is None and grid.group_labels is None
    assert set(grid.measures) == {"Q", "traded"}
    for m in grid.measures:
        assert validate_measure(m) == m
    for key in ("pnl", "taylor", "error", "base_value", "spot_shocks", "vol_shocks", "horizon",
                "stderr_shocked_value", "n_invalid", "n_engine_error"):
        assert key in grid.units, key
    assert "currency" in grid.units["pnl"]
    assert_close(grid.stderr_shocked_value, 0.0, atol=1e-300)        # deterministic engines
    assert grid.diagnostics["seed"] == 0 and grid.diagnostics["crn"] is True


def test_revalue_scenarios_zips_the_shocks_and_matches_grid_cells():
    book = B.book_a(B.T_FRI)
    snap = B.snapshot_a(B.T_FRI)
    ds, dv = np.array([-0.05, 0.0, 0.05]), np.array([-0.01, 0.0, 0.01])
    grid = revalue_grid(book, snap, spot_shocks=ds, vol_shocks=dv)
    sc = revalue_scenarios(book, snap, spot_shocks=[0.05, -0.05, 0.0], vol_shocks=[-0.01, 0.01, 0.0])
    assert isinstance(sc, ScenarioResult) and not isinstance(sc, GridResult)
    assert sc.pnl.shape == (3,) and sc.n_invalid.shape == (3,)
    assert_close(sc.pnl, [grid.pnl[2, 0], grid.pnl[0, 2], grid.pnl[1, 1]], rtol=1e-14, atol=1e-9)
    assert_close(sc.error, [grid.error[2, 0], grid.error[0, 2], grid.error[1, 1]], rtol=1e-12, atol=1e-9)
    with pytest.raises(ValueError, match="length"):
        revalue_scenarios(book, snap, spot_shocks=[0.0, 0.1], vol_shocks=[0.0])


def test_per_underlying_spot_shocks():
    book = B.fund_b(B.T_FRI)
    snap = B.snapshot_fund_b(B.T_FRI)
    shocks = {"A": np.array([-0.02, 0.0, 0.03]), "B": np.array([0.05, 0.0, -0.01])}
    grid = revalue_grid(book, snap, spot_shocks=shocks, vol_shocks=[0.0], group_by=("position_id",))
    assert grid.spot_shocks.shape == (2, 3)
    assert grid.diagnostics["spot_shock_underlyings"] == ("A", "B")
    pid = grid.group_labels[:, 0].tolist()
    p4 = pid.index("P4")
    ref = 200.0 * (O.price(400.0 * (1 + shocks["B"]), 420.0, 0.25, 0.05, 0.25, 0.0, "call")
                   - O.price(400.0, 420.0, 0.25, 0.05, 0.25, 0.0, "call"))
    assert_close(grid.pnl_by_group[p4][:, 0], ref, rtol=1e-12, atol=1e-9)
    p3 = pid.index("P3")
    assert_close(grid.pnl_by_group[p3][:, 0], 300.0 * 100.0 * shocks["A"], rtol=1e-12, atol=1e-9)
    with pytest.raises(ValueError, match="'B'"):
        revalue_grid(book, snap, spot_shocks={"A": [0.0, 0.01]}, vol_shocks=[0.0])


def test_group_by_structure_and_fund():
    book = B.fund_b(B.T_FRI)
    snap = B.snapshot_fund_b(B.T_FRI)
    grid = revalue_grid(book, snap, spot_shocks=[-0.05, 0.05], vol_shocks=[0.0, 0.02],
                        group_by=("fund_id", "structure_id"))
    assert grid.group_labels.tolist() == [["F1", "<unstructured>"], ["F1", "S-A"], ["F1", "S-B"]]
    assert_close(grid.pnl_by_group.sum(axis=0), grid.pnl, rtol=1e-13, atol=1e-9)


# --------------------------------------------------------------------------------------------- #
# equity rows (exact)
# --------------------------------------------------------------------------------------------- #
def test_equity_rows_are_exact():
    book = Book.from_arrays(position_id=["E1", "E2"], instrument_id=["A-SH", "A-SH2"], underlying_id="A",
                            quantity=[300.0, -120.0], as_of=B.T_FRI, kind="equity", right="",
                            strike=np.nan, expiry=np.nan)
    snap = MarketSnapshot(B.T_FRI, {"A": 100.0}, 0.05)
    grid = revalue_grid(book, snap, vol_shocks=[-0.05, 0.0, 0.05])
    ds = DEFAULT_SPOT_SHOCKS
    assert_close(grid.pnl, (180.0 * 100.0 * ds)[:, None] * np.ones((1, 3)), rtol=1e-13, atol=1e-10)
    assert_close(grid.error, 0.0, atol=1e-300)
    assert grid.measures == ("traded",)


# --------------------------------------------------------------------------------------------- #
# input guards
# --------------------------------------------------------------------------------------------- #
def test_negative_shocked_vol_gives_nan_and_n_invalid_and_zero_uses_the_limit():
    book = _book(K=95.0)
    snap = _snap({"C-1": 0.03})
    grid = revalue_grid(book, snap, spot_shocks=[0.0, 0.02], vol_shocks=[-0.05, -0.03, 0.0])
    assert np.isnan(grid.pnl[:, 0]).all() and np.isnan(grid.taylor[:, 0]).all()
    assert grid.n_invalid.tolist() == [[1, 0, 0], [1, 0, 0]]
    base = O.price(100.0, 95.0, 0.5, 0.05, 0.03, 0.02, "call")
    lim = O.price(np.array([100.0, 102.0]), 95.0, 0.5, 0.05, 0.0, 0.02, "call")   # sigma = 0 limit
    assert_close(grid.pnl[:, 1], lim - base, rtol=1e-12, atol=1e-12)
    assert np.isfinite(grid.pnl[:, 2]).all()


def test_tiny_negative_shocked_vol_is_rounded_to_zero():
    book = _book(K=95.0)
    snap = _snap({"C-1": 0.03})
    dv = -0.03 - 5e-13                                      # within the 1e-12 rounding tolerance
    grid = revalue_grid(book, snap, spot_shocks=[0.0], vol_shocks=[dv])
    base = O.price(100.0, 95.0, 0.5, 0.05, 0.03, 0.02, "call")
    lim = O.price(100.0, 95.0, 0.5, 0.05, 0.0, 0.02, "call")
    assert_close(grid.pnl[0, 0], lim - base, rtol=1e-12)
    assert grid.n_invalid[0, 0] == 0


def test_vol_shocks_given_in_points_raise_unless_allowed():
    book = _book()
    snap = _snap({"C-1": 0.2})
    with pytest.raises(ValueError, match="vol"):
        revalue_grid(book, snap, vol_shocks=[-3.0, 0.0, 3.0])
    with pytest.raises(ValueError, match="vol"):
        revalue_grid(book, snap, vol_shocks=[1.0])
    grid = revalue_grid(book, snap, spot_shocks=[0.0], vol_shocks=[0.0, 1.5], allow_large_vol_shocks=True)
    assert np.isfinite(grid.pnl).all()


def test_spot_shock_bounds():
    book = _book()
    snap = _snap({"C-1": 0.2})
    with pytest.raises(ValueError, match="spot"):
        revalue_grid(book, snap, spot_shocks=[-1.5, 0.0], vol_shocks=[0.0])
    grid = revalue_grid(book, snap, spot_shocks=[-1.0, 0.0], vol_shocks=[0.0])
    base = O.price(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call")
    assert_close(grid.pnl[0, 0], -base, rtol=1e-12)          # S = 0: the call is worthless


@pytest.mark.parametrize("bad", [[np.nan], [np.inf], [], [[0.0, 0.1]], "0.1", None])
def test_invalid_shock_arrays_raise(bad):
    book = _book()
    snap = _snap({"C-1": 0.2})
    with pytest.raises(ValueError):
        revalue_grid(book, snap, spot_shocks=bad, vol_shocks=[0.0])
    with pytest.raises(ValueError):
        revalue_grid(book, snap, spot_shocks=[0.0], vol_shocks=bad)


@pytest.mark.parametrize("kw", [dict(taylor_level="C"), dict(taylor_level=None), dict(horizon=-0.01),
                                dict(horizon=np.inf), dict(chunk_elements=0), dict(chunk_elements=1.5),
                                dict(shock_source="Q"), dict(shock_source=""), dict(group_by=("nope",)),
                                dict(tau_source="roll"), dict(allow_large_vol_shocks="no")])
def test_invalid_options_raise(kw):
    with pytest.raises(ValueError):
        revalue_grid(_book(), _snap({"C-1": 0.2}), spot_shocks=[0.0], vol_shocks=[0.0], **kw)


def test_shock_source_accepts_a_p_label():
    grid = revalue_grid(_book(), _snap({"C-1": 0.2}), spot_shocks=[0.0, 0.01], vol_shocks=[0.0],
                        shock_source="P-forecast:garch")
    assert grid.shock_source == "P-forecast:garch"
    assert grid.measures == ("Q",)


def test_model_parameter_rows_refuse_vol_shocks_but_run_spot_only():
    at = B.instant_after(B.T_FRI, 0.5)
    book = Book.from_arrays(position_id=["BS", "HE", "ME"], instrument_id=["I-BS", "I-HE", "I-ME"],
                            underlying_id="A", quantity=1.0, as_of=B.T_FRI, right="call",
                            strike=[100.0, 100.0, 105.0], expiry_at=[at] * 3)
    snap = _snap({"I-BS": 0.2})
    for pid, spec, basis, kind in (("HE", B.heston_spec(), "model:heston:sqrt_v0", "sqrt_v0"),
                                   ("ME", B.merton_spec(), "model:merton:sigma", "sigma")):
        pol = PricingPolicy(by_position={pid: spec})
        sub = book.select([0, 1 if pid == "HE" else 2])
        with pytest.raises(ValueError, match=basis) as exc:
            revalue_grid(sub, snap, policy=pol, spot_shocks=[0.0], vol_shocks=[-0.01, 0.0])
        assert kind in str(exc.value)
        grid = revalue_grid(sub, snap, policy=pol, spot_shocks=[-0.02, 0.0, 0.02], vol_shocks=[0.0])
        assert np.isfinite(grid.pnl).all() and np.isfinite(grid.taylor).all()
        assert set(grid.measures) == {"Q", spec.measure}


def test_first_order_only_spec_nan_taylor_where_a_missing_greek_is_needed():
    book = _book(K=100.0, right="put", style="american")
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}, greeks="analytic"))
    snap = _snap({"C-1": 0.25})
    ds, dv = np.array([-0.02, 0.0, 0.02]), np.array([-0.01, 0.0, 0.01])
    grid = revalue_grid(book, snap, policy=pol, spot_shocks=ds, vol_shocks=dv)
    assert np.isfinite(grid.pnl).all()
    assert np.isnan(grid.taylor[:, [0, 2]]).all()
    assert set(grid.diagnostics["taylor_missing"]) >= {"vanna", "volga"}
    res = dlab.price(Option("put", 100.0, 0.5, "american", multiplier=1.0),
                     Market(100.0, 0.05, div_yield=0.02, sigma=0.25), model="binomial", steps=201,
                     greeks=True)
    g = res.greeks
    dS = 100.0 * ds
    assert_close(grid.taylor[:, 1], g.delta * dS + 0.5 * g.gamma * dS**2, rtol=1e-12, atol=1e-12)
    # horizon > 0 with Level A: the dv = 0 column adds theta * horizon
    h = 2.0 / 365.0
    grid_a = revalue_grid(book, snap, policy=pol, spot_shocks=ds, vol_shocks=[0.0], horizon=h,
                          taylor_level="A")
    assert_close(grid_a.taylor[:, 0], g.delta * dS + 0.5 * g.gamma * dS**2 + g.theta * h, rtol=1e-12,
                 atol=1e-12)
    assert np.isfinite(grid_a.pnl).all()


def test_rows_with_different_missing_greeks_are_handled_per_row():
    # one BS European row (every Greek) and one analytic-binomial American row (no vanna / volga)
    book = Book.from_arrays(position_id=["EU", "AM"], instrument_id=["I-EU", "I-AM"], underlying_id="A",
                            quantity=[2.0, -1.0], multiplier=1.0, as_of=B.T_FRI, right=["call", "put"],
                            style=["european", "american"], strike=[100.0, 95.0], expiry=[0.5, 0.25])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 101}, greeks="analytic"))
    snap = _snap({"I-EU": 0.2, "I-AM": 0.25})
    ds, dv = [-0.02, 0.0, 0.02], [-0.01, 0.0, 0.01]
    grid = revalue_grid(book, snap, policy=pol, spot_shocks=ds, vol_shocks=dv, group_by=("position_id",))
    eu = grid.group_labels[:, 0].tolist().index("EU")
    am = 1 - eu
    alone = revalue_grid(book.select([0]), snap, policy=pol, spot_shocks=ds, vol_shocks=dv)
    assert_close(grid.taylor_by_group[eu], alone.taylor, rtol=1e-14, atol=1e-14)
    assert np.isfinite(grid.taylor_by_group[eu]).all()
    assert np.isnan(grid.taylor_by_group[am][:, [0, 2]]).all()
    assert np.isfinite(grid.taylor_by_group[am][:, 1]).all()
    assert np.isnan(grid.taylor[:, [0, 2]]).all() and np.isfinite(grid.taylor[:, 1]).all()
    # the flat scenario list carries (g, m) group arrays
    sc = revalue_scenarios(book, snap, policy=pol, spot_shocks=[0.02, -0.02], vol_shocks=[0.0, 0.0],
                           group_by="position_id")
    assert sc.pnl_by_group.shape == (2, 2) and sc.group_keys == ("position_id",)
    assert_close(sc.pnl_by_group[:, 0], grid.pnl_by_group[:, 2, 1], rtol=1e-13, atol=1e-12)


def test_dirac_cell_gives_nan_taylor_and_finite_pnl():
    book = _book(K=100.0, tau=0.0)
    grid = revalue_grid(book, _snap({"C-1": 0.2}), spot_shocks=[-0.02, 0.0, 0.02], vol_shocks=[0.0])
    assert np.isfinite(grid.pnl).all()
    assert np.isnan(grid.taylor).all()
    assert_close(grid.pnl[:, 0], [0.0, 0.0, 2.0], atol=1e-12)
    assert grid.diagnostics["dirac_positions"] == ["C1"]


def test_engine_failure_in_one_cell_is_isolated():
    book = _book(K=95.0, right="put", style="american")
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}))
    grid = revalue_grid(book, _snap({"C-1": 0.051}), policy=pol, spot_shocks=[-0.01, 0.0, 0.01],
                        vol_shocks=[-0.05, 0.0, 0.05])
    assert np.isnan(grid.pnl[:, 0]).all()
    assert grid.n_engine_error[:, 0].tolist() == [1, 1, 1]
    assert grid.n_engine_error[:, 1:].sum() == 0
    assert np.isfinite(grid.pnl[:, 1:]).all()
    errs = grid.diagnostics["engine_errors"]
    assert len(errs) == 3 and errs[0][0] == "C1" and errs[0][1] == (0, 0)
    assert grid.diagnostics["n_engine_errors"] == 3


# --------------------------------------------------------------------------------------------- #
# mixed engines, seeds, horizon, chunking
# --------------------------------------------------------------------------------------------- #
def test_mixed_bs_and_crr_american_book_on_the_default_grid():
    book = Book.from_arrays(position_id=["EU", "AM"], instrument_id=["I-EU", "I-AM"], underlying_id="A",
                            quantity=[2.0, -3.0], as_of=B.T_FRI, right=["call", "put"],
                            style=["european", "american"], strike=[100.0, 95.0], expiry=[0.5, 0.25])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 101}))
    snap = _snap({"I-EU": 0.2, "I-AM": 0.25})
    grid = revalue_grid(book, snap, policy=pol, group_by=("position_id",))
    assert grid.pnl.shape == (9, 9) and np.isfinite(grid.pnl).all()
    am = grid.group_labels[:, 0].tolist().index("AM")
    N = -300.0

    def px(S, sig):
        return dlab.price(Option("put", 95.0, 0.25, "american"),
                          Market(S, 0.05, div_yield=0.02, sigma=sig), model="binomial", steps=101).price

    base = px(100.0, 0.25)
    for i in (0, 4, 8):
        for j in (0, 3, 8):
            ref = N * (px(100.0 * (1 + DEFAULT_SPOT_SHOCKS[i]), 0.25 + DEFAULT_VOL_SHOCKS[j]) - base)
            assert_close(grid.pnl_by_group[am, i, j], ref, rtol=1e-12, atol=1e-12)
    # add a Merton row: the book runs on a spot-only grid
    book3 = Book.from_arrays(position_id=["EU", "AM", "ME"], instrument_id=["I-EU", "I-AM", "I-ME"],
                             underlying_id="A", quantity=[2.0, -3.0, 1.0], as_of=B.T_FRI,
                             right=["call", "put", "call"], style=["european", "american", "european"],
                             strike=[100.0, 95.0, 105.0], expiry=[0.5, 0.25, 0.5])
    pol3 = PricingPolicy(american=PricerSpec("binomial", {"steps": 101}),
                         by_position={"ME": B.merton_spec()})
    g3 = revalue_grid(book3, snap, policy=pol3, vol_shocks=[0.0])
    assert g3.pnl.shape == (9, 1) and np.isfinite(g3.pnl).all()


def test_monte_carlo_position_reproducible_and_centre_zero():
    book = _book()
    pol = PricingPolicy(european=PricerSpec("monte_carlo", {"n_paths": 2000}))
    snap = _snap({"C-1": 0.2})
    a = revalue_grid(book, snap, policy=pol, spot_shocks=[-0.01, 0.0, 0.01], vol_shocks=[0.0],
                     taylor_level="none", seed=7)
    b = revalue_grid(book, snap, policy=pol, spot_shocks=[-0.01, 0.0, 0.01], vol_shocks=[0.0],
                     taylor_level="none", seed=7)
    assert_close(b.pnl, a.pnl, rtol=1e-15, atol=1e-300)
    assert abs(float(a.pnl[1, 0])) <= 1e-12 * abs(a.base_value)
    assert a.taylor is None and a.error is None and a.taylor_level == "none"
    assert np.all(a.stderr_shocked_value > 0.0)
    assert "C1" in a.diagnostics["position_seeds"]
    c = revalue_grid(book, snap, policy=pol, spot_shocks=[0.0, 0.01], vol_shocks=[0.0],
                     taylor_level="none", seed=None)
    assert c.diagnostics["seed_drawn"] is True
    d = revalue_grid(book, snap, policy=pol, spot_shocks=[0.0, 0.01], vol_shocks=[0.0],
                     taylor_level="none", seed=c.diagnostics["seed"])
    assert_close(d.pnl, c.pnl, rtol=1e-15, atol=1e-300)


def test_horizon_rolls_tau_and_feeds_the_taylor_time_move():
    book = _book(K=100.0, tau=0.5)
    snap = _snap({"C-1": 0.2})
    h = 5.0 / 365.0
    grid = revalue_grid(book, snap, spot_shocks=[-0.02, 0.0, 0.02], vol_shocks=[0.0, 0.01], horizon=h,
                        taylor_level="B+")
    base = O.price(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call")
    ref = O.price(100.0 * np.array([0.98, 1.0, 1.02])[:, None], 100.0, 0.5 - h, 0.05,
                  0.2 + np.array([0.0, 0.01])[None, :], 0.02, "call") - base
    assert_close(grid.pnl, ref, rtol=1e-12, atol=1e-12)
    assert grid.horizon == h and grid.taylor_level == "B+"
    g = O.greeks(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call")
    assert_close(grid.taylor[1, 0], g["theta"] * h + 0.5 * g["theta_tt"] * h * h, rtol=1e-7)
    with pytest.raises(ValueError, match="horizon"):
        revalue_grid(book, snap, spot_shocks=[0.0], vol_shocks=[0.0], horizon=0.6)


def test_b_plus_requires_black_scholes_european_rows():
    book = _book(K=100.0, right="put", style="american")
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 51}))
    with pytest.raises(ValueError, match="B\\+"):
        revalue_grid(book, _snap({"C-1": 0.2}), policy=pol, spot_shocks=[0.0], vol_shocks=[0.0],
                     taylor_level="B+")


def test_chunking_does_not_change_results():
    book = B.fund_b(B.T_FRI)
    snap = B.snapshot_fund_b(B.T_FRI)
    one = revalue_grid(book, snap, group_by=("underlying_id",))
    many = revalue_grid(book, snap, group_by=("underlying_id",), chunk_elements=7)
    assert many.diagnostics["n_chunks"] > one.diagnostics["n_chunks"] == 1
    assert_close(many.pnl, one.pnl, rtol=1e-15, atol=1e-12)
    assert_close(many.taylor, one.taylor, rtol=1e-15, atol=1e-12)
    assert_close(many.pnl_by_group, one.pnl_by_group, rtol=1e-15, atol=1e-12)


def test_missing_iv_raises_naming_the_instrument():
    with pytest.raises(ValueError, match="C-1"):
        revalue_grid(_book(), _snap({}), spot_shocks=[0.0], vol_shocks=[0.0])


def test_nan_spot_propagates_to_the_whole_book_grid():
    book = B.fund_b(B.T_FRI)
    s = B.snapshot_fund_b(B.T_FRI)
    snap = MarketSnapshot(s.as_of, {"A": 100.0, "B": np.nan}, s.rate, div_yield=s.div_yield,
                          implied_vol=s.implied_vol)
    grid = revalue_grid(book, snap, spot_shocks=[0.0, 0.01], vol_shocks=[0.0], group_by=("underlying_id",))
    assert np.isnan(grid.pnl).all() and np.isnan(grid.base_value)
    a = grid.group_labels[:, 0].tolist().index("A")
    assert np.isfinite(grid.pnl_by_group[a]).all()
