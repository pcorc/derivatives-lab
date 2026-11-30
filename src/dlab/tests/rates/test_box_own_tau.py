"""Within-tier combination when quotes at one payoff settlement carry different premium settlements.

Contract §8.1: "quotes with different premium settlements each use their own τ before the tier rule
combines rates" (BX2, BX5). Expected values are hand computations r = -ln(B / D) / τ with τ in whole
ACT/365F days (math.log in the test), never the code under test. Also the BX4 crossed-count unit
(per quote, with a separate per-pair counter) and the crossed-tier diagnostic of BX5.

Regression tests for review findings R4-1, R4-2, R4-3 and R4-5 (Phase 7 review round).

Sources: contract §0.3 BX2, BX4, BX5, §8.1, §8.2.
"""
from __future__ import annotations

import math

import numpy as np

from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close

A = np.datetime64("2026-03-02T15:00:00", "us")
DAY = np.timedelta64(1, "D")
HOUR = np.timedelta64(1, "h")
PAY = A + 30 * DAY
ASOF = A + 2 * DAY
D = 20.0
T30, T20 = 30.0 / 365.0, 20.0 / 365.0          # premium at A (30 days) and at A + 10 days (20 days)


def r(price, tau):
    return -math.log(price / D) / tau


def q(side, price, *, prem, ts=A, source="quoted_spread_book", firmness="firm", k1=90.0, k2=110.0):
    return bx.BoxQuote(k1=k1, k2=k2, side=side, package_price=price, source=source, firmness=firmness,
                       timestamp=ts, premium_settlement=prem, payoff_settlement=PAY)


def run(side, price, prem, ts=A):
    return q(side, price, prem=prem, ts=ts, source="dealer_run", firmness="indicative")


# ------------------------------------------------------------------ R4-1: dealer_run median by rate
def test_dealer_run_median_uses_each_quotes_own_tau():
    quotes = [run("bid", 19.90, A), run("bid", 19.90, A + 10 * DAY, ts=A + HOUR)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert pt.tier == "dealer_run"
    expected = 0.5 * (r(19.90, T30) + r(19.90, T20))          # median of two = mean of the two rates
    assert_close(expected, 0.07623240689973773, rtol=1e-12, label="hand value")
    assert_close(pt.rate_bid, expected, rtol=1e-12, label="median of own-tau rates")


def test_dealer_run_median_odd_count_mixed_tau():
    quotes = [run("ask", 19.95, A), run("ask", 19.93, A + 10 * DAY), run("ask", 19.80, A)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    rates = sorted([r(19.95, T30), r(19.93, T20), r(19.80, T30)])
    assert_close(pt.rate_ask, rates[1], rtol=1e-12)


def test_dealer_run_mid_only_median_uses_own_tau():
    quotes = [run("mid", 19.90, A), run("mid", 19.90, A + 10 * DAY)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert_close(pt.rate_mid, 0.5 * (r(19.90, T30) + r(19.90, T20)), rtol=1e-12)


def test_dealer_run_two_sided_mixed_tau_mid_is_mean_of_side_rates():
    quotes = [run("bid", 19.90, A), run("bid", 19.92, A + 10 * DAY), run("ask", 19.95, A + 10 * DAY)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    rb = 0.5 * (r(19.90, T30) + r(19.92, T20))
    ra = r(19.95, T20)
    assert_close(pt.rate_bid, rb, rtol=1e-12)
    assert_close(pt.rate_ask, ra, rtol=1e-12)
    assert_close(pt.rate_mid, 0.5 * (rb + ra), rtol=1e-12)


def test_dealer_run_equal_tau_keeps_the_median_price():
    # equal tau: the median price (even count: mean of the two middle prices), as the contract wording
    quotes = [run("bid", 19.90, A), run("bid", 19.80, A)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert_close(pt.rate_bid, r(19.85, T30), rtol=1e-12)


# ------------------------------------------------------------------ R4-2: firm best by rate
def test_firm_best_bid_is_the_lowest_borrow_rate_when_tau_differs():
    cfg = bx.BoxConfig(stale_after_s=None)
    quotes = [q("bid", 19.90, prem=A), q("bid", 19.91, prem=A + 10 * DAY, ts=A + HOUR),
              q("ask", 19.95, prem=A + 10 * DAY, ts=A + HOUR)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF, config=cfg)
    assert pt.tier == "firm"
    assert_close(pt.rate_bid, r(19.90, T30), rtol=1e-12, label="lowest borrow rate (19.90 at 30 d)")
    assert_close(pt.rate_ask, r(19.95, T20), rtol=1e-12)
    assert_close(pt.rate_mid, 0.5 * (r(19.90, T30) + r(19.95, T20)), rtol=1e-12)
    assert pt.diagnostics["quote_indices"] == (0, 2)


def test_firm_best_ask_is_the_highest_lend_rate_when_tau_differs():
    cfg = bx.BoxConfig(stale_after_s=None)
    # ask 19.97 at 20 d lends at 5.48%; ask 19.96 at 30 d lends at 2.43%: the higher price lends higher
    quotes = [q("ask", 19.96, prem=A), q("ask", 19.97, prem=A + 10 * DAY, ts=A + HOUR)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF, config=cfg)
    assert r(19.97, T20) > r(19.96, T30)
    assert_close(pt.rate_ask, r(19.97, T20), rtol=1e-12)


def test_firm_crossing_is_judged_in_rate_terms_when_tau_differs():
    cfg = bx.BoxConfig(stale_after_s=None, wide_threshold=1.0)
    # bid price 19.91 (20 d) above ask price 19.90 (30 d), but borrow 8.23% > lend 6.10%: not crossed
    quotes = [q("bid", 19.91, prem=A + 10 * DAY, ts=A + HOUR), q("ask", 19.90, prem=A)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF, config=cfg)
    assert pt.diagnostics["status"] == "ok" and "crossed" not in pt.qc_flags
    assert_close(pt.rate_bid, r(19.91, T20), rtol=1e-12)
    assert_close(pt.rate_ask, r(19.90, T30), rtol=1e-12)
    # borrow below lend across different tau is crossed
    quotes = [q("bid", 19.97, prem=A + 10 * DAY, ts=A + HOUR), q("ask", 19.90, prem=A)]
    assert r(19.97, T20) < r(19.90, T30)
    (pt,) = bx.box_rate_points(quotes, asof=ASOF, config=cfg)
    assert pt.diagnostics["status"] == "all_pairs_crossed" and math.isnan(pt.rate_mid)


# ------------------------------------------------------------------ R4-5: crossed counts per quote
def test_crossed_counts_are_per_quote_with_a_pair_counter():
    asof = A + HOUR
    quotes = [q("bid", 19.95, prem=A), q("bid", 19.94, prem=A), q("ask", 19.90, prem=A),
              q("mid", 19.92, prem=A, k1=80.0, k2=100.0), q("mid", 19.93, prem=A, k1=80.0, k2=100.0)]
    quotes[3] = bx.BoxQuote(k1=80.0, k2=100.0, side="mid", package_price=19.92, source="quoted_spread_book",
                            firmness="firm", timestamp=A, premium_settlement=A, payoff_settlement=PAY,
                            flags=("crossed",))
    (pt,) = bx.box_rate_points(quotes, asof=asof)
    # three quotes in the crossed 90/110 pair + one quote carrying the crossed flag = 4 quotes; 1 pair
    assert pt.diagnostics["flag_counts"]["crossed"] == 4
    assert pt.diagnostics["excluded_counts"]["crossed"] == 4
    assert pt.diagnostics["excluded_counts"]["crossed_pairs"] == 1
    assert_close(pt.rate_mid, r(19.93, T30), rtol=1e-12)


# ------------------------------------------------------------------ R4-3: crossed tier diagnostic
def test_all_crossed_firm_tier_records_the_next_valid_tier():
    asof = A + HOUR
    quotes = [q("bid", 19.95, prem=A), q("ask", 19.90, prem=A), q("trade", 19.92, prem=A, firmness="last_sale")]
    (pt,) = bx.box_rate_points(quotes, asof=asof)
    # owner default (documented): the crossed firm tier wins and blocks the waterfall, never silently
    assert pt.tier == "firm" and pt.diagnostics["status"] == "all_pairs_crossed"
    assert math.isnan(pt.rate_mid)
    assert pt.diagnostics["next_valid_tier"] == "last_sale"
    (ok,) = bx.box_rate_points(quotes[2:], asof=asof)
    assert ok.diagnostics["next_valid_tier"] is None
    assert_close(ok.rate_mid, r(19.92, T30), rtol=1e-12)
