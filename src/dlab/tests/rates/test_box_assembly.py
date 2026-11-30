"""Leg-combined package assembly and spread rates (Phase 7 contract §8.2: BX3, BX-G4, BX-G9).

Black-Scholes legs come from ``dlab.tests._p7_oracle.rates`` (own ndtr pricer); the expected package
prices follow the BX3 formulas written in the test.

Sources: contract §0.3 BX3, BX4, §8.2; ERRATA HP-10.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

DAY = 1.0 / DAYS_PER_YEAR
ASOF = O.instant("2026-11-20T21:00")
EPS = np.finfo(float).eps


def test_package_formula_bx3_and_r1():
    leg = dict(c1_bid=12.6, c1_ask=12.8, c2_bid=2.5, c2_ask=2.7, p1_bid=1.4, p1_ask=1.5, p2_bid=10.8, p2_ask=11.0)
    bid, ask, mid = bx.box_package_from_legs(**leg)
    assert all(isinstance(x, float) for x in (bid, ask, mid))
    assert_close(ask, 12.8 - 2.5 - 1.4 + 11.0, rtol=1e-15)
    assert_close(bid, 12.6 - 2.7 - 1.5 + 10.8, rtol=1e-15)
    assert_close(mid, 12.7 - 2.6 - 1.45 + 10.9, rtol=1e-14)
    ob, oa, om = O.box_package_from_legs(*leg.values())
    assert_close((bid, ask, mid), (ob, oa, om), rtol=1e-15)
    arr = bx.box_package_from_legs(*[np.array([v, v]) for v in leg.values()])
    assert all(isinstance(x, np.ndarray) and x.shape == (2,) for x in arr)
    one = bx.box_package_from_legs(*[[v] for v in leg.values()])
    assert all(x.shape == (1,) for x in one)
    nan = bx.box_package_from_legs(math.nan, *list(leg.values())[1:])
    assert math.isnan(nan[0]) and math.isnan(nan[2]) and math.isfinite(nan[1])


@pytest.mark.invariant
def test_borrow_at_least_lend_whenever_every_leg_bid_le_ask():
    rng = np.random.default_rng(7)
    mids = rng.uniform(0.5, 30.0, (4, 500))
    h = rng.uniform(0.0, 0.2, (4, 500))
    bid, ask, _ = bx.box_package_from_legs(mids[0] - h[0], mids[0] + h[0], mids[1] - h[1], mids[1] + h[1],
                                           np.maximum(mids[2] - h[2], 0.0), mids[2] + h[2],
                                           np.maximum(mids[3] - h[3], 0.0), mids[3] + h[3])
    assert np.all(bid <= ask)


@pytest.mark.replication
def test_bx_g4_synthetic_round_trip_legs_and_spread_rates():
    """Exact (BX-G4): oracle BS legs S 100, K 90/110, tau .5, r 4.5%, q 1.5%, sigma 20%."""
    S, k1, k2, tau, r, q, sig, h = 100.0, 90.0, 110.0, 0.5, 0.045, 0.015, 0.2, 0.05
    L = O.box_legs(S, k1, k2, tau, r, q, sig)
    bid, ask, mid = bx.box_package_from_legs(L["C1"] - h, L["C1"] + h, L["C2"] - h, L["C2"] + h,
                                             L["P1"] - h, L["P1"] + h, L["P2"] - h, L["P2"] + h)
    assert_close(mid, 20.0 * math.exp(-0.0225), rtol=1e-12, label="mid = D e^{-r tau}")
    assert_close(ask, 20.0 * math.exp(-0.0225) + 4 * h, rtol=1e-12)
    assert_close(bid, 20.0 * math.exp(-0.0225) - 4 * h, rtol=1e-12)
    ref = O.leg_combined_box(S, k1, k2, tau, r, q, sig, h)
    assert_close(bx.box_rate(mid, 20.0, tau), r, atol=1e-13, label="|r_box - r|")
    assert_close(bx.box_rate(ask, 20.0, tau), ref["rate_lend"], rtol=1e-10, label="lend")
    assert_close(bx.box_rate(bid, 20.0, tau), ref["rate_borrow"], rtol=1e-10, label="borrow")
    # independent of q and sigma
    L5 = O.box_legs(S, k1, k2, tau, r, 0.05, 0.35)
    _, _, mid5 = bx.box_package_from_legs(*[L5[k] for k in ("C1", "C1", "C2", "C2", "P1", "P1", "P2", "P2")])
    assert_close(mid5, mid, rtol=1e-12)


@pytest.mark.replication
@pytest.mark.parametrize("days", [30, 91, 182, 365, 730])
def test_bx_g4_round_trip_over_tenors(days):
    """Exact: leg-combined quotes through box_rate_points recover r at tenors >= 30 d (atol 1e-13)."""
    tau_days = days
    prem = ASOF
    pay = prem + np.timedelta64(tau_days, "D")
    tau = O.tau_between(prem, pay)
    L = O.box_legs(100.0, 90.0, 110.0, tau, 0.045, 0.015, 0.2)
    _, _, mid = bx.box_package_from_legs(*[L[k] for k in ("C1", "C1", "C2", "C2", "P1", "P1", "P2", "P2")])
    q = bx.BoxQuote(k1=90.0, k2=110.0, side="mid", package_price=mid, source="quoted_spread_book",
                    firmness="firm", timestamp=prem, premium_settlement=prem, payoff_settlement=pay,
                    assembly="leg_combined")
    (pt,) = bx.box_rate_points([q], asof=prem)
    assert_close(pt.rate_mid, 0.045, atol=1e-13)
    assert pt.assembly == ("leg_combined",)


@pytest.mark.parametrize("days", [1, 2])
def test_short_tenor_round_trip_uses_the_cancellation_tolerance(days):
    """Below 30 days the four-leg cancellation dominates: atol 1e-13 + 8 eps max(leg) / (D tau)."""
    tau = days * DAY
    L = O.box_legs(100.0, 50.0, 150.0, tau, 0.045, 0.015, 0.2)
    _, _, mid = bx.box_package_from_legs(*[L[k] for k in ("C1", "C1", "C2", "C2", "P1", "P1", "P2", "P2")])
    tol = 1e-13 + 8 * EPS * max(L["C1"], L["C2"], L["P1"], L["P2"]) / (100.0 * tau)
    assert_close(bx.box_rate(mid, 100.0, tau), 0.045, atol=tol)


@pytest.mark.replication
@pytest.mark.parametrize("days", [30, 91, 365])
def test_bx_g9_leg_combined_widths_are_flagged_wide(days):
    """Derived (BX-G9): D 20, r 4.5%, four legs x half-spread .05 -> rate widths 2442.4 / 811.3 / 209.2 bp."""
    prem = ASOF
    pay = prem + np.timedelta64(days, "D")
    tau = O.tau_between(prem, pay)
    B = O.box_price(0.045, 20.0, tau)
    quotes = [bx.BoxQuote(k1=90.0, k2=110.0, side=s, package_price=B + sgn * 4 * 0.05, source="option_chain",
                          firmness="firm", timestamp=prem, premium_settlement=prem, payoff_settlement=pay,
                          assembly="leg_combined") for s, sgn in (("bid", -1), ("ask", 1))]
    # at 30 d the ask B + 0.2 exceeds D (a -7.7% lend rate): keep it by lowering r_min (BX4 below_r_min)
    (pt,) = bx.box_rate_points(quotes, asof=prem, config=bx.BoxConfig(r_min=-1.0))
    assert_close(pt.rate_bid - pt.rate_ask, O.leg_combined_width(20.0, 0.045, tau, 0.05), rtol=1e-10)
    assert "wide" in pt.qc_flags and pt.diagnostics["flag_counts"]["wide"] == 1
    assert pt.rate_bid >= pt.rate_ask
    assert_close(pt.rate_mid, 0.045, rtol=1e-12, label="mid between the sides")
