"""The box source waterfall and pair aggregation (Phase 7 contract §0.3 BX5, BX6; §8.2; HP §9 Group 4).

Hand cases state the within-tier rules; the randomized property compares ``box_rate_points`` with the
oracle's ``reference_waterfall`` (``dlab.tests._p7_oracle.rates``, own code on plain mappings) and checks
tier non-mixing with a tier rule written in this test.

Sources: contract §0.3 BX2, BX4, BX5, BX6, §8.2; SPEC_heston_pq_box_rates §6 A8.4, §7 Proposed 5, §9 Group 4.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

ASOF = O.instant("2026-11-20T21:00")
PAY = O.instant("2027-02-19T14:30")
PAY2 = O.instant("2027-08-20T14:30")
H = 1800.0


def mk(price, side="mid", *, k1=90.0, k2=110.0, source="complex_order_book", firmness="firm", age_s=0.0,
       pay=PAY, prem_age_s=None, flags=()):
    ts = ASOF - np.timedelta64(int(round(age_s * 1e6)), "us")
    prem = ASOF if prem_age_s is None else ASOF - np.timedelta64(int(round(prem_age_s * 1e6)), "us")
    return bx.BoxQuote(k1=k1, k2=k2, side=side, package_price=price, source=source, firmness=firmness,
                       timestamp=ts, premium_settlement=max(prem, ts), payoff_settlement=pay, flags=flags)


def as_oracle(qt: bx.BoxQuote) -> dict:
    return O.quote(qt.k1, qt.k2, qt.side, qt.package_price, source=qt.source, firmness=qt.firmness,
                   timestamp=qt.timestamp, premium_settlement=qt.premium_settlement,
                   payoff_settlement=qt.payoff_settlement, assembly=qt.assembly, style=qt.style,
                   multiplier=qt.multiplier, flags=qt.flags)


def tier_rule(qt: bx.BoxQuote) -> str:
    """BX5 tier mapping, written from the contract text."""
    if qt.source in ("box_index", "dealer_run"):
        return qt.source
    return {"firm": "firm", "last_sale": "last_sale"}.get(qt.firmness, "none")


def price(r, qt_tau, d=20.0):
    return O.box_price(r, d, qt_tau)


def tau_of(pay=PAY, prem=ASOF):
    return O.tau_between(prem, pay)


# --------------------------------------------------------------------------------- within-tier rules
def test_firm_best_bid_best_ask_and_mid():
    t = tau_of()
    quotes = [mk(price(0.047, t), "bid"), mk(price(0.046, t), "bid", source="quoted_spread_book"),
              mk(price(0.043, t), "ask"), mk(price(0.044, t), "ask", source="quoted_spread_book")]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert pt.tier == "firm"
    assert_close(pt.rate_bid, 0.046, rtol=1e-12, label="best bid = highest price = lowest borrow rate")
    assert_close(pt.rate_ask, 0.044, rtol=1e-12, label="best ask = lowest price")
    mid_price = 0.5 * (price(0.046, t) + price(0.044, t))
    assert_close(pt.rate_mid, O.box_rate(mid_price, 20.0, t), rtol=1e-12)
    assert pt.sources_used == ("quoted_spread_book",) and pt.n_quotes == 2
    assert pt.diagnostics["quote_indices"] == (1, 3)


def test_firm_ties_take_the_latest_quote():
    t = tau_of()
    old = mk(price(0.046, t), "bid", source="quoted_spread_book", age_s=60.0)
    new = mk(price(0.046, t), "bid", source="complex_order_book", age_s=10.0)
    (pt,) = bx.box_rate_points([old, new], asof=ASOF)
    assert pt.sources_used == ("complex_order_book",)


def test_firm_mid_only_pair_takes_the_median_mid():
    t = tau_of()
    quotes = [mk(price(r, t), "mid") for r in (0.041, 0.045, 0.044)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert_close(pt.rate_mid, O.box_rate(np.median([price(r, t) for r in (0.041, 0.045, 0.044)]), 20.0, t),
                 rtol=1e-12)
    assert math.isnan(pt.rate_bid) and math.isnan(pt.rate_ask)


@pytest.mark.replication
def test_last_sale_half_life_weights():
    """Exact: w(0) = 1, w(h) = 0.5, w(2h) = 0.25 (normalized in diagnostics)."""
    t = tau_of()
    rates = (0.040, 0.044, 0.050)
    quotes = [mk(price(r, t), "trade", firmness="last_sale", age_s=a) for r, a in zip(rates, (0.0, H, 2 * H))]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert pt.tier == "last_sale"
    w = np.array([1.0, 0.5, 0.25])
    assert_close(pt.diagnostics["pairs"][0]["weights"], w / w.sum(), rtol=1e-12)
    assert_close(pt.rate_mid, float(np.dot(w, rates) / w.sum()), rtol=1e-12)
    assert math.isnan(pt.rate_bid) and math.isnan(pt.rate_ask)
    (pt2,) = bx.box_rate_points(quotes, asof=ASOF, config=bx.BoxConfig(half_life_s=2 * H))
    w2 = np.array([1.0, 2 ** -0.5, 0.5])
    assert_close(pt2.rate_mid, float(np.dot(w2, rates) / w2.sum()), rtol=1e-12)


def test_box_index_takes_the_latest_level_mid_only():
    t = tau_of()
    quotes = [mk(price(0.041, t), "mid", source="box_index", firmness="indicative", age_s=300.0),
              mk(price(0.043, t), "mid", source="box_index", firmness="indicative", age_s=60.0),
              mk(price(0.039, t), "mid", source="box_index", firmness="indicative", age_s=900.0)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert pt.tier == "box_index"
    assert_close(pt.rate_mid, 0.043, rtol=1e-12)
    assert math.isnan(pt.rate_bid) and pt.n_quotes == 1


def test_dealer_run_takes_median_bid_and_ask():
    t = tau_of()
    kw = dict(source="dealer_run", firmness="indicative")
    quotes = [mk(price(r, t), "bid", **kw) for r in (0.050, 0.047, 0.049)]
    quotes += [mk(price(r, t), "ask", **kw) for r in (0.041, 0.044)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert pt.tier == "dealer_run" and pt.measure == "traded"
    pb = float(np.median([price(r, t) for r in (0.050, 0.047, 0.049)]))
    pa = float(np.median([price(r, t) for r in (0.041, 0.044)]))
    assert_close(pt.rate_bid, O.box_rate(pb, 20.0, t), rtol=1e-12)
    assert_close(pt.rate_ask, O.box_rate(pa, 20.0, t), rtol=1e-12)
    assert_close(pt.rate_mid, O.box_rate(0.5 * (pb + pa), 20.0, t), rtol=1e-12)


def test_tiers_never_mix_and_the_first_valid_tier_wins():
    t = tau_of()
    firm = mk(price(0.045, t), "mid")
    sale = mk(price(0.030, t), "trade", firmness="last_sale")
    idx = mk(price(0.020, t), "mid", source="box_index", firmness="indicative")
    run = mk(price(0.010, t), "mid", source="dealer_run", firmness="indicative")
    for quotes, tier, r in (([run, idx, sale, firm], "firm", 0.045), ([run, idx, sale], "last_sale", 0.030),
                            ([run, idx], "box_index", 0.020), ([run], "dealer_run", 0.010)):
        (pt,) = bx.box_rate_points(quotes, asof=ASOF)
        assert pt.tier == tier
        assert_close(pt.rate_mid, r, rtol=1e-12)
        used = [quotes[i] for i in pt.diagnostics["quote_indices"]]
        assert {tier_rule(u) for u in used} == {tier}


def test_trade_side_never_feeds_the_firm_tier_and_untiered_quotes_are_counted():
    t = tau_of()
    stray = mk(price(0.045, t), "trade")                                      # firm firmness, trade side
    indicative = mk(price(0.045, t), "mid", source="quoted_spread_book", firmness="indicative")
    sale = mk(price(0.031, t), "trade", firmness="last_sale")
    (pt,) = bx.box_rate_points([stray, indicative, sale], asof=ASOF)
    assert pt.tier == "last_sale"
    assert pt.diagnostics["n_unusable_side"] == 1 and pt.diagnostics["n_no_tier"] == 1


# ----------------------------------------------------------------------------- pair aggregation (BX6)
def test_pair_aggregation_median_and_tightest():
    t = tau_of()
    a = [mk(price(0.046, t), "bid"), mk(price(0.044, t), "ask")]                                   # 20 bp
    b = [mk(price(0.050, t, 40.0), "bid", k1=80.0, k2=120.0), mk(price(0.040, t, 40.0), "ask", k1=80.0, k2=120.0)]
    (med,) = bx.box_rate_points(a + b, asof=ASOF)
    assert med.diagnostics["pair_aggregation"] == "median"
    assert_close(med.rate_bid, np.median([0.046, 0.050]), rtol=1e-12)
    assert_close(med.rate_ask, np.median([0.044, 0.040]), rtol=1e-12)
    (tight,) = bx.box_rate_points(a + b, asof=ASOF, config=bx.BoxConfig(pair_aggregation="tightest"))
    assert tight.diagnostics["pair_aggregation"] == "tightest"
    assert_close(tight.rate_bid, 0.046, rtol=1e-12)
    assert_close(tight.rate_ask, 0.044, rtol=1e-12)
    # no pair with a finite width: tightest falls back to the median rule
    mids = [mk(price(0.046, t), "mid"), mk(price(0.040, t, 40.0), "mid", k1=80.0, k2=120.0)]
    (fb,) = bx.box_rate_points(mids, asof=ASOF, config=bx.BoxConfig(pair_aggregation="tightest"))
    assert fb.diagnostics["pair_aggregation"] == "median"
    assert_close(fb.rate_mid, 0.043, rtol=1e-12)


# --------------------------------------------------------------------------- own tau per quote (BX2)
def test_each_quote_uses_its_own_premium_settlement():
    """Two last sales across a day boundary: each rate uses its own tau; the point records the latest premium
    settlement and lists both."""
    prem_new = ASOF
    prem_old = ASOF - np.timedelta64(1, "D")
    q_old = bx.BoxQuote(k1=90.0, k2=110.0, side="trade", package_price=19.80, source="complex_order_book",
                        firmness="last_sale", timestamp=prem_old - np.timedelta64(1, "D"),
                        premium_settlement=prem_old, payoff_settlement=PAY)
    q_new = bx.BoxQuote(k1=90.0, k2=110.0, side="trade", package_price=19.80, source="complex_order_book",
                        firmness="last_sale", timestamp=ASOF - np.timedelta64(5, "m"),
                        premium_settlement=prem_new, payoff_settlement=PAY)
    (pt,) = bx.box_rate_points([q_old, q_new], asof=ASOF, config=bx.BoxConfig(stale_after_s=None))
    r_old = O.box_rate(19.80, 20.0, O.tau_between(prem_old, PAY))
    r_new = O.box_rate(19.80, 20.0, O.tau_between(prem_new, PAY))
    ages = np.array([2 * 86400.0, 300.0])
    w = 2.0 ** (-ages / H)
    assert_close(pt.rate_mid, float((w[0] * r_old + w[1] * r_new) / w.sum()), rtol=1e-12)
    assert pt.premium_settlement == prem_new
    assert_close(pt.tau, O.tau_between(prem_new, PAY), rtol=1e-15)
    assert pt.diagnostics["premium_settlements"] == (prem_old, prem_new)


def test_points_are_sorted_by_payoff_settlement():
    t1, t2 = tau_of(PAY), tau_of(PAY2)
    quotes = [mk(price(0.05, t2), pay=PAY2), mk(price(0.04, t1), pay=PAY)]
    pts = bx.box_rate_points(quotes, asof=ASOF)
    assert [p.payoff_settlement for p in pts] == [PAY, PAY2]
    assert_close([p.rate_mid for p in pts], [0.04, 0.05], rtol=1e-12)


# ------------------------------------------------------------------------- randomized vs the oracle
SOURCES_FIRMNESS = [("quoted_spread_book", "firm"), ("complex_order_book", "firm"), ("option_chain", "firm"),
                    ("complex_order_book", "last_sale"), ("quoted_spread_book", "last_sale"),
                    ("box_index", "indicative"), ("dealer_run", "indicative"), ("quoted_spread_book", "indicative")]


def random_quotes(rng, n):
    out = []
    pays = (PAY, PAY2)
    pairs = ((90.0, 110.0), (80.0, 120.0), (95.0, 105.0))
    for _ in range(n):
        src, firm = SOURCES_FIRMNESS[rng.integers(len(SOURCES_FIRMNESS))]
        k1, k2 = pairs[rng.integers(len(pairs))]
        pay = pays[rng.integers(2)]
        age = float(rng.choice([rng.uniform(0, 7200.0), rng.uniform(80000.0, 200000.0)]))
        prem_age = float(rng.choice([age, max(age - 86400.0, 0.0), 0.0]))
        ts = ASOF - np.timedelta64(int(age * 1e6), "us")
        prem = max(ts, ASOF - np.timedelta64(int(prem_age * 1e6), "us"))
        if rng.uniform() < 0.08:
            ts = ASOF + np.timedelta64(int(rng.uniform(1, 3600) * 1e6), "us")       # future dated
            prem = ts
        tau = O.tau_between(prem, pay)
        u = rng.uniform()
        r = rng.uniform(0.02, 0.06)
        p = O.box_price(r, k2 - k1, tau)
        flags = ()
        if u < 0.05:
            p = -1.0
        elif u < 0.10:
            p, flags = math.nan, ("missing_leg",)
        elif u < 0.14:
            p = O.box_price(-0.08, k2 - k1, tau)
        elif u < 0.18:
            p = O.box_price(-0.01, k2 - k1, tau)
        side = ["bid", "ask", "mid", "trade"][rng.integers(4)]
        assembly = "leg_combined" if src == "option_chain" else "native_package"
        out.append(bx.BoxQuote(k1=k1, k2=k2, side=side, package_price=p, source=src, firmness=firm, timestamp=ts,
                               premium_settlement=prem, payoff_settlement=pay, flags=flags, assembly=assembly))
    return out


@pytest.mark.crossval
@pytest.mark.parametrize("agg", ["median", "tightest"])
def test_randomized_sets_match_the_reference_waterfall_and_never_mix_tiers(agg):
    rng = np.random.default_rng(20261128)
    cfg = bx.BoxConfig(pair_aggregation=agg)
    ref_cfg = {**O.DEFAULT_CONFIG, "pair_aggregation": agg}
    n_tiers = set()
    for trial in range(150):
        quotes = random_quotes(rng, int(rng.integers(1, 25)))
        pts = bx.box_rate_points(quotes, asof=ASOF, config=cfg)
        ref = O.reference_waterfall([as_oracle(x) for x in quotes], ASOF, ref_cfg)
        assert len(pts) == len(ref["points"]), trial
        for pt in pts:
            r = ref["points"][pt.payoff_settlement]
            assert pt.tier == (r["tier"] or "none"), trial
            n_tiers.add(pt.tier)
            for side in ("rate_bid", "rate_mid", "rate_ask"):
                a, e = getattr(pt, side), r[side]
                assert math.isnan(a) == math.isnan(e), (trial, side)
                if not math.isnan(e):
                    assert_close(a, e, rtol=1e-12, atol=1e-15, label=f"trial {trial} {side}")
            assert dict(pt.diagnostics["flag_counts"]) == r["flag_counts"], trial
            assert pt.diagnostics["excluded_counts"]["crossed_pairs"] == r["crossed_pairs"], trial
            assert pt.diagnostics["n_future_dated"] == ref["n_future_dated"]
            used = [quotes[i] for i in pt.diagnostics["quote_indices"]]
            assert all(u.timestamp <= ASOF for u in used)
            if used:
                assert {tier_rule(u) for u in used} == {pt.tier}, trial
                assert set(pt.sources_used) == {u.source for u in used}
    assert n_tiers >= {"firm", "last_sale", "box_index", "dealer_run"}
