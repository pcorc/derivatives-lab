"""Regression tests for review findings R2-F1, R2-F2 and R2-F5 on ``dlab.exposure.scenarios``.

* R2-F1: a base-Greek engine failure (the Greek call fails while the value call succeeds) made the
  Taylor / error surfaces NaN with no diagnostic. It must be named in the diagnostics.
* R2-F2: a book whose option rows carry only a year-fraction expiry (tau_source "option.expiry"),
  revalued on a snapshot at another as_of, was priced at a stale tau with no error. It must raise,
  as ``translate`` / ``exposure`` do.
* R2-F5: Level "B+" evaluated theta_tt at tau = 0 (NaN) and made the whole book's Taylor NaN at
  horizon 0, where the theta_tt and veta move products are exactly 0 (so B+ = B).

Goldens are independent: ``tests/_p3_oracle`` (generalized BSM closed form) and the public
``dlab.exposure.pricing.price_positions`` adapter (not the scenario module) for the engine
diagnostics the scenario result must carry.

Sources: Phase 3 interface contract §0.2 (L7, L10), §1.7 (engine failures), §3 (Input guards,
missing-Greek rule), §6 (B+ = B + veta·Δσ·Δt + ½Θ_tt·Δt²); AGENTS.md (NaN only with a diagnostic;
point-in-time by default).
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy, price_positions
from dlab.exposure.scenarios import revalue_grid, revalue_scenarios
from dlab.greeks import bsm
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

T0 = B.T_FRI


# --------------------------------------------------------------------------------------------- #
# R2-F1: base-Greek engine failure is diagnosed
# --------------------------------------------------------------------------------------------- #
def _fdm_book_policy():
    book = Book.from_arrays(position_id=["EU", "FD"], instrument_id=["I-EU", "I-FD"], underlying_id="A",
                            quantity=[1.0, 1.0], multiplier=1.0, as_of=T0, right="call", strike=100.0,
                            expiry=0.5)
    pol = PricingPolicy(by_position={"FD": PricerSpec("finite_difference")})
    snap = MarketSnapshot(T0, {"A": 100.0}, 0.05, div_yield={"A": 0.02},
                          implied_vol={"I-EU": 0.2, "I-FD": 2e-4})
    return book, pol, snap


def test_base_greek_engine_failure_is_named_in_the_diagnostics():
    book, pol, snap = _fdm_book_policy()
    ds = np.array([-0.01, 0.0, 0.01])
    grid = revalue_grid(book, snap, policy=pol, spot_shocks=ds, vol_shocks=[0.0], group_by="position_id")
    # independent reference: the pricing adapter's own Greek call at the base state
    ref = price_positions(book, S=100.0, tau=0.5, r=0.05, sigma=np.array([0.2, 2e-4]), q=0.02,
                          policy=pol, greeks=True, order=2)
    assert ref.flags["engine_error"].tolist() == [False, True]
    ref_msg = ref.diagnostics["engine_errors"][0][2]
    assert "vanna" in ref_msg
    # the P&L is finite (the value calls succeed), so no cell counts as an engine error
    assert np.isfinite(grid.pnl).all()
    assert grid.n_engine_error.sum() == 0
    # the FD row's Taylor is NaN in every cell, and that NaN now carries a diagnostic
    labels = grid.group_labels[:, 0].tolist()
    fd, eu = labels.index("FD"), labels.index("EU")
    assert np.isnan(grid.taylor_by_group[fd]).all() and np.isnan(grid.taylor).all()
    assert grid.diagnostics["greek_engine_errors"] == [("FD", ref_msg)]
    assert grid.diagnostics["n_greek_engine_errors"] == 1
    assert grid.diagnostics["taylor_nan_positions"] == ["FD"]
    assert grid.diagnostics["base_engine_errors"] == []
    # the healthy row is unaffected: Level B at dv = 0, horizon 0 is delta dS + 1/2 gamma dS^2
    g = O.greeks(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call")
    dS = 100.0 * ds
    assert_close(grid.taylor_by_group[eu][:, 0], g["delta"] * dS + 0.5 * g["gamma"] * dS**2,
                 rtol=1e-12, atol=1e-12)
    # the flat scenario list shares the engine and the diagnostic
    sc = revalue_scenarios(book, snap, policy=pol, spot_shocks=[0.01, -0.01], vol_shocks=[0.0, 0.0])
    assert sc.diagnostics["greek_engine_errors"] == [("FD", ref_msg)]
    assert sc.diagnostics["taylor_nan_positions"] == ["FD"]


def _capped_bs(S, K, T, r, sigma, q, right):
    """A BS-IV callable that refuses sigma < 0.1, so the numerical vega bump below the base fails."""
    if np.any(np.asarray(sigma) < 0.1):
        raise ValueError("toy engine: sigma below 0.1 is outside its calibrated range")
    return bsm.price(S, K, T, r, sigma, q, right)


def test_base_greek_failure_of_a_callable_spec_is_named_in_the_diagnostics():
    book = Book.from_arrays(position_id=["X"], instrument_id=["I-X"], underlying_id="A", quantity=1.0,
                            multiplier=1.0, as_of=T0, right="call", style="european", strike=100.0,
                            expiry=0.5)
    pol = PricingPolicy(european=PricerSpec(_capped_bs, model_id="capped_bs", measure="Q"))
    sig = 0.10005
    snap = MarketSnapshot(T0, {"A": 100.0}, 0.05, div_yield={"A": 0.02}, implied_vol={"I-X": sig})
    grid = revalue_grid(book, snap, policy=pol, spot_shocks=[-0.01, 0.0, 0.01], vol_shocks=[0.0, 0.01])
    # P&L: the callable is BS, so the oracle is the golden
    base = O.price(100.0, 100.0, 0.5, 0.05, sig, 0.02, "call")
    ref = O.price(100.0 * np.array([0.99, 1.0, 1.01])[:, None], 100.0, 0.5, 0.05,
                  sig + np.array([0.0, 0.01])[None, :], 0.02, "call") - base
    assert_close(grid.pnl, ref, rtol=1e-10, atol=1e-12)
    assert np.isnan(grid.taylor).all()
    errs = grid.diagnostics["greek_engine_errors"]
    assert len(errs) == 1 and errs[0][0] == "X" and "vega" in errs[0][1]
    assert grid.diagnostics["taylor_nan_positions"] == ["X"]
    assert grid.n_engine_error.sum() == 0


def test_healthy_book_has_empty_greek_failure_diagnostics():
    grid = revalue_grid(B.book_a(T0), B.snapshot_a(T0), spot_shocks=[-0.05, 0.0, 0.05],
                        vol_shocks=[-0.01, 0.0, 0.01])
    assert np.isfinite(grid.taylor).all()
    assert grid.diagnostics["greek_engine_errors"] == []
    assert grid.diagnostics["n_greek_engine_errors"] == 0
    assert grid.diagnostics["taylor_nan_positions"] == []


# --------------------------------------------------------------------------------------------- #
# R2-F2: a stale year-fraction tau raises (point in time)
# --------------------------------------------------------------------------------------------- #
def test_stale_year_fraction_tau_raises_like_translate():
    book = Book.from_arrays(position_id=["C1"], instrument_id=["C-100"], underlying_id="A", quantity=1.0,
                            multiplier=1.0, as_of=B.T_FRI, right="call", strike=100.0, expiry=0.5)
    mon = MarketSnapshot(B.T_MON, {"A": 100.0}, 0.05, div_yield={"A": 0.02}, implied_vol={"C-100": 0.2})
    with pytest.raises(ValueError, match=r"(?s)(?=.*'C1').*stale"):
        revalue_grid(book, mon, spot_shocks=[0.0, 0.05], vol_shocks=[0.0])
    with pytest.raises(ValueError, match=r"(?s)(?=.*'C1').*stale"):
        revalue_scenarios(book, mon, spot_shocks=[0.05], vol_shocks=[0.0])
    with pytest.raises(ValueError, match=r"(?s)(?=.*'C1').*stale"):
        revalue_grid(book, mon, spot_shocks=[0.0], vol_shocks=[0.0], tau_source="option.expiry")
    # the same book on its own as_of runs and is priced at tau = 0.5
    fri = MarketSnapshot(B.T_FRI, {"A": 100.0}, 0.05, div_yield={"A": 0.02}, implied_vol={"C-100": 0.2})
    g = revalue_grid(book, fri, spot_shocks=[0.0, 0.05], vol_shocks=[0.0])
    assert_close(g.base_value, O.price(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call"), rtol=1e-12)
    assert g.diagnostics["as_of_mismatch"] == []


def test_expiry_instant_rows_revalue_on_a_later_snapshot_at_the_true_tau():
    at = B.instant_after(B.T_FRI, 0.5)
    book = Book.from_arrays(position_id=["C1", "SH"], instrument_id=["C-100", "A-SH"], underlying_id="A",
                            quantity=[1.0, 10.0], multiplier=1.0, as_of=B.T_FRI,
                            kind=["option", "equity"], right=["call", ""], strike=[100.0, np.nan],
                            expiry=[0.5, np.nan], expiry_at=[at, None])
    mon = MarketSnapshot(B.T_MON, {"A": 100.0}, 0.05, div_yield={"A": 0.02}, implied_vol={"C-100": 0.2})
    g = revalue_grid(book, mon, spot_shocks=[0.0, 0.05], vol_shocks=[0.0], group_by="position_id")
    tau = 0.5 - 3.0 / 365.0                       # Fri -> Mon is 3/365 ACT/365F years
    v0 = O.price(100.0, 100.0, tau, 0.05, 0.2, 0.02, "call")
    assert_close(g.base_value, v0 + 10.0 * 100.0, rtol=1e-12)
    c1 = g.group_labels[:, 0].tolist().index("C1")
    assert_close(g.pnl_by_group[c1][1, 0], O.price(105.0, 100.0, tau, 0.05, 0.2, 0.02, "call") - v0,
                 rtol=1e-12)
    assert sorted(g.diagnostics["as_of_mismatch"]) == ["C1", "SH"]
    # a mixed book: the row without expiry_at is named
    bad = Book.from_arrays(position_id=["C1", "C2"], instrument_id=["C-100", "C-105"], underlying_id="A",
                           quantity=1.0, multiplier=1.0, as_of=B.T_FRI, right="call",
                           strike=[100.0, 105.0], expiry=[0.5, 0.5], expiry_at=[at, None])
    mon2 = MarketSnapshot(B.T_MON, {"A": 100.0}, 0.05, div_yield={"A": 0.02},
                          implied_vol={"C-100": 0.2, "C-105": 0.2})
    with pytest.raises(ValueError, match=r"(?s)(?=.*'C2').*stale"):
        revalue_grid(bad, mon2, spot_shocks=[0.0], vol_shocks=[0.0])


# --------------------------------------------------------------------------------------------- #
# R2-F5: B+ with an expired (tau = 0) row at horizon 0 equals Level B
# --------------------------------------------------------------------------------------------- #
def test_b_plus_with_an_expired_row_at_horizon_zero_equals_level_b():
    book = Book.from_arrays(position_id=["T0", "LIVE"], instrument_id=["I0", "I1"], underlying_id="A",
                            quantity=1.0, multiplier=1.0, as_of=T0, right="call", strike=[110.0, 100.0],
                            expiry=[0.0, 0.5])
    snap = MarketSnapshot(T0, {"A": 100.0}, 0.05, div_yield={"A": 0.02}, implied_vol={"I0": 0.2, "I1": 0.2})
    ds, dv = np.array([-0.02, 0.0, 0.02]), np.array([0.0, 0.01])
    bp = revalue_grid(book, snap, spot_shocks=ds, vol_shocks=dv, taylor_level="B+", group_by="position_id")
    b = revalue_grid(book, snap, spot_shocks=ds, vol_shocks=dv, taylor_level="B", group_by="position_id")
    # independent golden: the expired OTM call (S in [98, 102] < K = 110) is identically 0 in a
    # neighbourhood of (S, sigma), so all its S / sigma Greeks are 0; at horizon 0 every time term
    # (theta, charm, veta, theta_tt) has a zero move product. LIVE: Level B along (S, sigma).
    g = O.greeks(100.0, 100.0, 0.5, 0.05, 0.2, 0.02, "call")
    dS = (100.0 * ds)[:, None]
    dsig = dv[None, :]
    ref = (g["delta"] * dS + 0.5 * g["gamma"] * dS**2 + g["vega"] * dsig + g["vanna"] * dS * dsig
           + 0.5 * g["volga"] * dsig**2)
    assert_close(bp.taylor, ref, rtol=1e-11, atol=1e-12)
    assert_close(bp.taylor, b.taylor, rtol=1e-15, atol=1e-15)
    assert_close(bp.error, b.error, rtol=1e-15, atol=1e-15)
    t0 = bp.group_labels[:, 0].tolist().index("T0")
    assert_close(bp.taylor_by_group[t0], 0.0, atol=1e-300)
    assert_close(bp.pnl_by_group[t0], 0.0, atol=1e-300)
    assert bp.diagnostics["taylor_nan_positions"] == []
    assert bp.diagnostics["theta_tt_unavailable"] == ["T0"]
    assert bp.diagnostics["dirac_positions"] == [] and bp.diagnostics["taylor_missing"] == []


# --------------------------------------------------------------------------------------------- #
# R3-EXP-01 (integration): revalue_grid / revalue_scenarios are whole-book entry points, so a
# PricingPolicy key that routes no option row raises, as in price_snapshot / exposure / translate
# --------------------------------------------------------------------------------------------- #
def test_policy_key_naming_no_option_row_raises_in_both_scenario_entry_points():
    book, snap = B.book_a(), B.snapshot_a()
    typo = PricingPolicy(by_instrument={"A-C-1OO": B.merton_spec()})       # letter O, not zero
    calls = {"grid": lambda pol: revalue_grid(book, snap, policy=pol, spot_shocks=[0.0, 0.01],
                                              vol_shocks=[0.0]),
             "scenarios": lambda pol: revalue_scenarios(book, snap, policy=pol, spot_shocks=[0.01],
                                                        vol_shocks=[0.0])}
    for name, call in calls.items():
        with pytest.raises(ValueError, match=r"PricingPolicy keys name no option row.*'A-C-1OO'"):
            call(typo)
        # the explicit superset opt-in runs, and equals the default policy (the key routed nothing)
        ok = call(typo.restricted_to(book))
        ref = call(PricingPolicy())
        assert_close(ok.pnl, ref.pnl, rtol=1e-15, atol=0.0, label=name)
