"""Box QC flags, exclusions, counts and the point-in-time rule (Phase 7 contract §0.3 BX1, BX4; §8.2).

Each flag fires on a constructed case and the BX4 exclusion rule applies; expected rates come from the
oracle (``dlab.tests._p7_oracle.rates``) or exact arithmetic in the test.

Sources: contract §0.3 BX1, BX4, BX5, §0.5 (point-in-time rule 2), §8.2; ERRATA HP-29, HP-10.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

ASOF = O.instant("2026-11-20T21:00")
PREM = ASOF
PAY = O.instant("2027-05-21T21:00")           # 182 days
TAU = O.tau_between(PREM, PAY)
D = 20.0


def q(price, side="mid", *, k1=90.0, k2=110.0, source="complex_order_book", firmness="firm", age_s=0.0,
      pay=PAY, prem=None, flags=(), style="european", assembly="native_package"):
    ts = ASOF - np.timedelta64(int(round(age_s * 1e6)), "us")
    return bx.BoxQuote(k1=k1, k2=k2, side=side, package_price=price, source=source, firmness=firmness,
                       timestamp=ts, premium_settlement=PREM if prem is None else prem, payoff_settlement=pay,
                       flags=flags, style=style, assembly=assembly)


def B(r, tau=TAU, d=D):
    return O.box_price(r, d, tau)


def test_clean_native_package_set_raises_no_flag():
    quotes = [q(B(0.0452), "bid"), q(B(0.0448), "ask"), q(B(0.0451, d=40.0), "bid", k1=80.0, k2=120.0),
              q(B(0.0449, d=40.0), "ask", k1=80.0, k2=120.0)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert pt.qc_flags == ()
    assert all(v == 0 for v in pt.diagnostics["flag_counts"].values())
    assert pt.diagnostics["n_excluded"] == 0 and pt.n_quotes == 4
    assert pt.tier == "firm" and pt.sources_used == ("complex_order_book",)
    assert pt.diagnostics["status"] == "ok"


@pytest.mark.parametrize("price", [0.0, -1.0, math.inf, -math.inf])
def test_invalid_price_is_flagged_and_excluded(price):
    good = q(B(0.045), "mid", k1=80.0, k2=100.0)
    (pt,) = bx.box_rate_points([q(price, "bid"), good], asof=ASOF)
    assert "invalid_price" in pt.qc_flags
    assert pt.diagnostics["flag_counts"]["invalid_price"] == 1
    assert pt.diagnostics["excluded_counts"]["invalid_price"] == 1
    assert [(p["k1"], p["k2"]) for p in pt.diagnostics["pairs"]] == [(80.0, 100.0)]
    assert_close(pt.rate_mid, 0.045, rtol=1e-12)
    assert math.isnan(pt.rate_bid)
    assert pt.diagnostics["quote_indices"] == (1,)


def test_missing_leg_is_flagged_and_excluded():
    (pt,) = bx.box_rate_points([q(math.nan, "bid", flags=("missing_leg",)), q(B(0.044), "ask")], asof=ASOF)
    assert "missing_leg" in pt.qc_flags and pt.diagnostics["excluded_counts"]["missing_leg"] == 1
    assert math.isnan(pt.rate_bid)
    assert_close(pt.rate_ask, 0.044, rtol=1e-12)
    with pytest.raises(ValueError, match="missing_leg"):
        q(math.nan, "bid")


def test_crossed_pair_is_excluded_from_blending():
    crossed = [q(B(0.040), "bid"), q(B(0.046), "ask")]              # bid price above ask price
    clean = [q(B(0.0452, d=40.0), "bid", k1=80.0, k2=120.0), q(B(0.0448, d=40.0), "ask", k1=80.0, k2=120.0)]
    (pt,) = bx.box_rate_points(crossed + clean, asof=ASOF)
    assert "crossed" in pt.qc_flags and pt.diagnostics["flag_counts"]["crossed"] == 2   # per quote (R4-5)
    assert pt.diagnostics["excluded_counts"]["crossed_pairs"] == 1
    assert_close(pt.rate_bid, 0.0452, rtol=1e-12)
    assert_close(pt.rate_ask, 0.0448, rtol=1e-12)
    assert pt.diagnostics["quote_indices"] == (2, 3)
    (only,) = bx.box_rate_points(crossed, asof=ASOF)
    assert only.diagnostics["status"] == "all_pairs_crossed" and math.isnan(only.rate_mid)


def test_crossed_quote_flag_excludes_the_quote():
    (pt,) = bx.box_rate_points([q(B(0.045), "mid", flags=("crossed",)), q(B(0.047), "mid", k1=80.0, k2=100.0)],
                               asof=ASOF)
    assert pt.diagnostics["excluded_counts"]["crossed"] == 1
    assert_close(pt.rate_mid, 0.047, rtol=1e-12)


def test_below_r_min_is_excluded_and_nonpositive_kept():
    quotes = [q(B(-0.06), "mid"), q(B(-0.01), "mid", k1=80.0, k2=100.0)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    c = pt.diagnostics["flag_counts"]
    assert c["below_r_min"] == 1 and c["nonpositive_rate"] == 2
    assert pt.diagnostics["excluded_counts"]["below_r_min"] == 1
    assert_close(pt.rate_mid, -0.01, rtol=1e-10)
    # the boundary B = D e^{-r_min tau} is not below r_min
    (edge,) = bx.box_rate_points([q(B(-0.05) * (1 - 1e-12), "mid")], asof=ASOF)
    assert "below_r_min" not in edge.qc_flags
    (low,) = bx.box_rate_points(quotes, asof=ASOF, config=bx.BoxConfig(r_min=-0.07))
    assert "below_r_min" not in low.qc_flags
    assert_close(low.rate_mid, np.median([-0.06, -0.01]), rtol=1e-10)


def test_wide_is_flagged_only():
    cfg = bx.BoxConfig(wide_threshold=0.001)
    quotes = [q(B(0.046), "bid"), q(B(0.044), "ask")]              # width 20 bp
    (pt,) = bx.box_rate_points(quotes, asof=ASOF, config=cfg)
    assert "wide" in pt.qc_flags and pt.diagnostics["flag_counts"]["wide"] == 1
    assert_close(pt.rate_bid, 0.046, rtol=1e-12)
    (ok,) = bx.box_rate_points(quotes, asof=ASOF)                     # default threshold .005
    assert "wide" not in ok.qc_flags


def test_stale_firm_is_excluded_from_the_firm_tier_and_falls_through():
    old = q(B(0.045), "mid", age_s=86400.0 + 1.0)
    trade = q(B(0.043), "trade", firmness="last_sale", age_s=600.0)
    (pt,) = bx.box_rate_points([old, trade], asof=ASOF)
    assert "stale" in pt.qc_flags and pt.tier == "last_sale"
    assert pt.diagnostics["excluded_counts"]["stale_firm"] == 1
    assert_close(pt.rate_mid, 0.043, rtol=1e-12)
    (fresh,) = bx.box_rate_points([q(B(0.045), "mid", age_s=86400.0), trade], asof=ASOF)
    assert fresh.tier == "firm" and "stale" not in fresh.qc_flags
    (never,) = bx.box_rate_points([old, trade], asof=ASOF, config=bx.BoxConfig(stale_after_s=None))
    assert never.tier == "firm"
    # a stale dealer run stays usable (stale excludes from the firm tier only)
    run = q(B(0.05), "mid", source="dealer_run", firmness="indicative", age_s=10 * 86400.0)
    (dr,) = bx.box_rate_points([run], asof=ASOF)
    assert dr.tier == "dealer_run" and "stale" in dr.qc_flags
    assert_close(dr.rate_mid, 0.05, rtol=1e-12)


def test_american_quotes_raise_naming_style_unless_allowed():
    am = q(B(0.045), "mid", style="american")
    with pytest.raises(ValueError, match="style"):
        bx.box_rate_points([am], asof=ASOF)
    (pt,) = bx.box_rate_points([am, q(B(0.045), "mid", k1=80.0, k2=100.0)], asof=ASOF,
                               config=bx.BoxConfig(allow_american=True))
    assert "american_early_exercise" in pt.qc_flags
    assert pt.diagnostics["flag_counts"]["american_early_exercise"] == 1


def test_counts_cover_every_flag_and_no_quote_is_dropped_silently():
    quotes = [q(-1.0, "bid"), q(math.nan, "ask", flags=("missing_leg",)), q(B(-0.08), "mid"),
              q(B(0.045), "mid", age_s=2 * 86400.0), q(B(0.044), "trade", firmness="last_sale")]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    d = pt.diagnostics
    assert set(d["flag_counts"]) == set(bx.QC_FLAGS)
    assert d["n_quotes_at_settlement"] == 5
    assert d["n_excluded"] == 4 and pt.n_quotes == 1
    assert pt.qc_flags == ("invalid_price", "nonpositive_rate", "below_r_min", "stale", "missing_leg")


# ---------------------------------------------------------------------------------------- point-in-time
def test_future_dated_quotes_are_ignored_counted_and_cannot_move_outputs():
    base = [q(B(0.0452), "bid"), q(B(0.0448), "ask"), q(B(0.046), "mid", pay=O.instant("2027-11-19T21:00"))]
    later = ASOF + np.timedelta64(30, "m")
    fut = bx.BoxQuote(k1=90.0, k2=110.0, side="bid", package_price=B(0.03), source="complex_order_book",
                      firmness="firm", timestamp=later, premium_settlement=later, payoff_settlement=PAY)
    fut_new_settle = dataclasses.replace(fut, payoff_settlement=O.instant("2028-01-21T21:00"))
    a = bx.box_rate_points(base + [fut, fut_new_settle], asof=ASOF)
    b = bx.box_rate_points(base + [dataclasses.replace(fut, package_price=B(0.09)),
                                   dataclasses.replace(fut_new_settle, package_price=-5.0)], asof=ASOF)
    assert len(a) == len(b) == 2
    for pa, pb in zip(a, b):
        assert pa.diagnostics["n_future_dated"] == 2
        for k in ("rate_bid", "rate_mid", "rate_ask", "tau", "staleness_s"):
            x, y = getattr(pa, k), getattr(pb, k)
            assert math.isnan(x) == math.isnan(y)
            if not math.isnan(x):
                assert_close(y, x, atol=1e-15, label=k)
        assert pa.to_record() == pb.to_record()
    assert_close(a[0].rate_bid, 0.0452, rtol=1e-12)


def test_payoff_at_or_before_asof_raises_naming_the_quote():
    past = bx.BoxQuote(k1=90.0, k2=110.0, side="mid", package_price=19.0, source="complex_order_book",
                       firmness="firm", timestamp=ASOF - np.timedelta64(10, "D"),
                       premium_settlement=ASOF - np.timedelta64(9, "D"), payoff_settlement=ASOF)
    with pytest.raises(ValueError, match=r"quotes\[1\]"):
        bx.box_rate_points([q(B(0.045)), past], asof=ASOF)


def test_staleness_and_tau_are_recorded():
    quotes = [q(B(0.045), "bid", age_s=120.0), q(B(0.044), "ask", age_s=30.0)]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    assert_close(pt.staleness_s, 30.0, rtol=1e-15)
    assert_close(pt.tau, 182.0 / DAYS_PER_YEAR, rtol=1e-15)
    assert pt.premium_settlement == PREM and pt.payoff_settlement == PAY
