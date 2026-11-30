"""Box payoff, rate and convention identities (Phase 7 contract §8.2: BX-G10, BX-G1, BX-G2, BX-G3, BX-G5).

Goldens come from ``dlab.tests._p7_oracle.rates`` (own numpy formulas) or exact arithmetic computed in the
test, never from ``dlab.rates``. Display conventions are a wiring check: ``rates`` has no second formula,
it goes through ``dlab.core.curves.convert_rate`` (BX2, BX9).

Sources: contract §0.3 BX2, BX3, BX4, BX9, §8.2; ERRATA HP-10, HP-29.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.curves import convert_rate
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

DAY = 1.0 / DAYS_PER_YEAR
ASOF = O.instant("2026-11-20T21:00")


def _quote(price, premium, payoff, *, timestamp=None, side="mid", k1=90.0, k2=110.0, **kw):
    return bx.BoxQuote(k1=k1, k2=k2, side=side, package_price=price, source="complex_order_book",
                       firmness="firm", timestamp=premium if timestamp is None else timestamp,
                       premium_settlement=premium, payoff_settlement=payoff, **kw)


# ------------------------------------------------------------------------------------------- BX-G10
@pytest.mark.invariant
def test_bx_g10_payoff_identity_on_a_dense_grid():
    S = np.linspace(0.0, 400.0, 400001)
    got = bx.box_payoff(S, 90.0, 110.0)
    assert isinstance(got, np.ndarray) and got.shape == S.shape
    assert_close(got, 20.0, atol=1e-12 * 20.0, label="box payoff = D")
    assert_close(got, O.box_payoff(S, 90.0, 110.0), atol=1e-12 * 20.0, label="oracle payoff")


def test_box_payoff_r1_and_broadcast():
    v = bx.box_payoff(105.0, 90.0, 110.0)
    assert isinstance(v, float)
    assert_close(v, 20.0, atol=1e-12)
    one = bx.box_payoff([105.0], 90.0, 110.0)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = bx.box_payoff(np.array([[50.0], [150.0]]), np.array([80.0, 90.0]), 120.0)
    assert grid.shape == (2, 2)
    assert_close(grid, np.array([[40.0, 30.0], [40.0, 30.0]]), atol=1e-12)
    assert math.isnan(bx.box_payoff(math.nan, 90.0, 110.0))


@pytest.mark.parametrize("args, name", [
    ((100.0, 110.0, 90.0), "k1"), ((100.0, 100.0, 100.0), "k1"), ((math.inf, 90.0, 110.0), "S_T"),
    ((100.0, -math.inf, 110.0), "k1"), ((100.0, 90.0, math.inf), "k2"), ((None, 90.0, 110.0), "S_T"),
    ((100.0, None, 110.0), "k1"), ((100.0, 90.0, None), "k2"), ((-1.0, 90.0, 110.0), "S_T"),
    ((True, 90.0, 110.0), "S_T"),
])
def test_box_payoff_refusals_name_the_argument(args, name):
    with pytest.raises(ValueError, match=name):
        bx.box_payoff(*args)


# ------------------------------------------------------------------------------------------- BX-G1
@pytest.mark.replication
def test_bx_g1_two_sided_rates_and_display_conversion():
    """Exact replication (HP-10): D 20, tau .5, bid 19.50 -> borrow, ask 19.52 -> lend."""
    borrow = bx.box_rate(19.50, 20.0, 0.5)
    lend = bx.box_rate(19.52, 20.0, 0.5)
    assert isinstance(borrow, float)
    assert_close(borrow, -2.0 * math.log(0.975), rtol=1e-12, label="borrow")
    assert_close(lend, -2.0 * math.log(0.976), rtol=1e-12, label="lend")
    assert_close(borrow, O.box_rate(19.50, 20.0, 0.5), rtol=1e-12)
    assert_close(borrow - lend, O.box_rate(19.50, 20.0, 0.5) - O.box_rate(19.52, 20.0, 0.5), rtol=1e-12)
    # display ACT/360 simple over 182.5 days, through core.curves (wiring)
    for r in (borrow, lend):
        assert_close(convert_rate(r, 0.5, "continuous", "simple_act360"),
                     O.convert_rate(r, 0.5, "continuous", "simple_act360"), rtol=1e-12)
    assert_close(convert_rate(borrow, 0.5, "continuous", "simple_act360"),
                 (20.0 / 19.50 - 1.0) * 360.0 / 182.5, rtol=1e-12, label="ACT/360 from the price")


@pytest.mark.invariant
def test_borrow_at_least_lend_on_random_valid_quote_sets():
    rng = np.random.default_rng(20261127)
    n = 2000
    D = rng.uniform(1.0, 500.0, n)
    tau = rng.uniform(1.0, 1000.0, n) * DAY
    bid = D * rng.uniform(0.80, 1.02, n)
    ask = bid + D * rng.uniform(0.0, 0.01, n)
    borrow = bx.box_rate(bid, D, tau)
    lend = bx.box_rate(ask, D, tau)
    assert np.all(borrow >= lend)
    assert_close(borrow, O.box_rate(bid, D, tau), rtol=1e-12, atol=1e-15)


# ------------------------------------------------------------------------------------------- BX-G2
@pytest.mark.replication
@pytest.mark.parametrize("to", ["simple_act360", "simple_act365"])
@pytest.mark.parametrize("days", [30, 91, 182, 365, 730])
def test_bx_g2_display_conventions_go_through_core_curves(to, days):
    """Exact replication of the HP-10 convention table (wiring: core.curves vs the oracle's own forms)."""
    tau = days * DAY
    got = convert_rate(0.05, tau, "continuous", to)
    assert_close(got, O.convert_rate(0.05, tau, "continuous", to), rtol=1e-12)
    assert_close(got, O.convert_rate_direct(0.05, tau, to), rtol=1e-12)


@pytest.mark.replication
def test_bx_g2_semiannual_bey_and_rates_has_no_second_formula():
    assert_close(convert_rate(0.05, 1.0, "continuous", "bey"), O.convert_rate(0.05, 1.0, "continuous", "semiannual"),
                 rtol=1e-12)
    assert_close(convert_rate(0.05, 1.0, "continuous", "semiannual"), 2.0 * math.expm1(0.025), rtol=1e-12)
    names = set(dir(bx))
    assert not names & {"convert_rate", "rate_to_df", "df_to_rate", "simple_act360"}


# ------------------------------------------------------------------------------------------- BX-G3
@pytest.mark.replication
@pytest.mark.parametrize("days_read, days_true", [(29, 30), (31, 30), (30, 29), (30, 28)])
def test_bx_g3_tau_between_instants_misread_errors(days_read, days_true):
    """Exact (HP-10): a box priced over tau_true and read with tau_read is off by r (tau_true/tau_read - 1)."""
    D = 20.0
    B = O.box_price(0.05, D, days_true * DAY)
    prem = ASOF
    pay = prem + np.timedelta64(days_read, "D")
    q = _quote(B, prem, pay, k1=90.0, k2=110.0)
    assert_close(q.tau, days_read * DAY, rtol=1e-15)
    (pt,) = bx.box_rate_points([q], asof=ASOF)
    want = O.tau_misread_error(0.05, days_true * DAY, days_read * DAY)
    assert_close(pt.rate_mid - 0.05, want, rtol=1e-10, label="misread error")
    assert pt.tau_source == "cash_flow_instants"


@pytest.mark.replication
def test_bx_g3_am_vs_pm_payoff_settlement():
    """Derived: a box whose payoff fixes at the 09:30 ET open, read at 16:00 ET, is -4.5139 bp off."""
    inst = O.bx_g3_instants()["am_pm"]
    prem, am, pm = inst["premium"], inst["payoff_am"], inst["payoff_pm"]
    B = O.box_price(0.05, 20.0, O.tau_between(prem, am))
    (wrong,) = bx.box_rate_points([_quote(B, prem, pm)], asof=prem)
    (right,) = bx.box_rate_points([_quote(B, prem, am)], asof=prem)
    assert_close(wrong.rate_mid - 0.05, O.tau_misread_error(0.05, O.tau_between(prem, am), O.tau_between(prem, pm)),
                 rtol=1e-9, label="AM vs PM")
    assert_close(wrong.rate_mid - 0.05, -0.05 * 6.5 / (30 * 24), rtol=1e-9, label="-4.5139 bp")
    assert_close(right.rate_mid, 0.05, rtol=1e-12)
    assert right.payoff_settlement == am and right.premium_settlement == prem


@pytest.mark.replication
def test_bx_g3_premium_leg_t_plus_1():
    """Exact (HP-10): premium settling T+1 (29 d) read from the trade instant (30 d) is -16.6667 bp; with both
    BoxQuote instants set the rate is exactly 5%."""
    inst = O.bx_g3_instants()["t_plus_1"]
    trade, prem, pay = inst["trade"], inst["premium"], inst["payoff"]
    B = O.box_price(0.05, 20.0, O.tau_between(prem, pay))
    (from_trade,) = bx.box_rate_points([_quote(B, trade, pay, timestamp=trade)], asof=trade)
    (cash_flow,) = bx.box_rate_points([_quote(B, prem, pay, timestamp=trade)], asof=trade)
    assert_close(from_trade.rate_mid - 0.05, -0.05 / 30.0, rtol=1e-10, label="-16.667 bp")
    assert_close(cash_flow.rate_mid, 0.05, rtol=1e-12)
    assert cash_flow.tau_source == "cash_flow_instants"
    assert cash_flow.premium_settlement == prem and cash_flow.payoff_settlement == pay
    assert_close(cash_flow.tau, 29 * DAY, rtol=1e-15)


@pytest.mark.replication
def test_bx_g3_weekend_two_day_error():
    """Exact: the stylized 28 vs 30 d case (-33.333 bp) and the calendar instance (Mon trade, Fri expiry, Tue
    premium, Mon payoff cash: 25 vs 27 d) built with numpy.busday_offset."""
    prem = ASOF
    B = O.box_price(0.05, 20.0, 28 * DAY)
    (pt,) = bx.box_rate_points([_quote(B, prem, prem + np.timedelta64(30, "D"))], asof=prem)
    assert_close(pt.rate_mid - 0.05, -0.05 / 15.0, rtol=1e-10, label="-33.333 bp")
    w = O.bx_g3_instants()["weekend"]
    tau_inst = O.tau_between(w["trade"], w["expiry"])
    tau_cash = O.tau_between(w["premium"], w["payoff_cash"])
    B = O.box_price(0.05, 20.0, tau_inst)
    q = _quote(B, w["premium"], w["payoff_cash"], timestamp=w["trade"])
    assert_close(q.tau, tau_cash, rtol=1e-15)
    (pt,) = bx.box_rate_points([q], asof=w["trade"])
    assert_close(pt.rate_mid - 0.05, O.tau_misread_error(0.05, tau_inst, tau_cash), rtol=1e-10)


@pytest.mark.parametrize("field, prem_off, pay_off", [
    ("premium_settlement", -1, 30), ("payoff_settlement", 0, 0), ("payoff_settlement", 5, 3),
])
def test_bx_g3_instant_order_is_enforced(field, prem_off, pay_off):
    ts = ASOF
    with pytest.raises(ValueError, match=field):
        _quote(19.9, ts + np.timedelta64(prem_off, "h"), ts + np.timedelta64(pay_off, "h"), timestamp=ts)


# ------------------------------------------------------------------------------------------- BX-G5
@pytest.mark.replication
def test_bx_g5_nonpositive_rates_kernel():
    """Exact (HP-29): B >= D gives a finite non-positive rate."""
    assert_close(bx.box_rate(20.05, 20.0, 0.5), -2.0 * math.log(20.05 / 20.0), rtol=1e-12)
    assert_close(bx.box_rate(20.05, 20.0, 0.5), O.box_rate(20.05, 20.0, 0.5), rtol=1e-12)
    assert_close(bx.box_rate(20.0, 20.0, 0.5), 0.0, atol=1e-300)
    assert_close(bx.box_rate(19.999, 20.0, 0.5), O.box_rate(19.999, 20.0, 0.5), rtol=1e-12)
    B = O.box_price(-0.005, 20.0, 0.5)
    assert_close(bx.box_rate(B, 20.0, 0.5), -0.005, rtol=1e-12, label="r -0.5% round trip")
    assert_close(B, 20.0 * math.exp(0.0025), rtol=1e-15)


@pytest.mark.replication
def test_bx_g5_nonpositive_rate_flagged_kept_or_excluded_by_regime():
    prem = ASOF
    pay = prem + np.timedelta64(int(0.5 * DAYS_PER_YEAR * 24), "h")
    q = _quote(20.05, prem, pay)
    (kept,) = bx.box_rate_points([q], asof=prem)
    assert "nonpositive_rate" in kept.qc_flags and kept.tier == "firm"
    assert_close(kept.rate_mid, O.box_rate(20.05, 20.0, 0.5), rtol=1e-12)
    (gone,) = bx.box_rate_points([q], asof=prem, config=bx.BoxConfig(positive_rate_regime=True))
    assert math.isnan(gone.rate_mid) and gone.tier == "none"
    assert gone.diagnostics["excluded_counts"]["nonpositive_rate"] == 1
    assert gone.diagnostics["status"] == "no_valid_quote"


# ------------------------------------------------------------------------------------------- kernels
def test_box_rate_r1_shapes_and_nan_policy():
    assert isinstance(bx.box_rate(19.5, 20.0, 0.5), float)
    one = bx.box_rate([19.5], 20.0, 0.5)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    grid = bx.box_rate(np.array([[19.5], [19.6]]), 20.0, np.array([0.5, 1.0]))
    assert grid.shape == (2, 2)
    assert_close(grid, O.box_rate(np.array([[19.5], [19.6]]), 20.0, np.array([0.5, 1.0])), rtol=1e-12)
    assert math.isnan(bx.box_rate(math.nan, 20.0, 0.5))
    assert math.isnan(bx.box_rate(-1.0, 20.0, 0.5))
    assert math.isnan(bx.box_rate(0.0, 20.0, 0.5))
    assert math.isnan(bx.box_rate(19.5, math.nan, 0.5))
    assert math.isnan(bx.box_rate(19.5, 20.0, math.nan))
    mixed = bx.box_rate(np.array([19.5, -1.0, math.nan]), 20.0, 0.5)
    assert np.isfinite(mixed[0]) and np.isnan(mixed[1:]).all()
