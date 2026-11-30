"""Box-minus-curve deviations on one basis (Phase 7 contract §8.2 BX-G7; ERRATA HP-10, HP-15).

Expected deviations come from the oracle's own curve and conversion formulas
(``dlab.tests._p7_oracle.rates``). HP-15: the sign and size of box minus OIS / SOFR are never test targets;
these are synthetic curves.

Sources: contract §0.3 BX2, BX7, BX8, §8.1 ``theo_deviation``, §8.2; ERRATA HP-10, HP-15.
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

ASOF = O.instant("2026-11-20T21:00")                     # Friday 16:00 ET
PREM = np.datetime64(np.busday_offset(np.datetime64("2026-11-20"), 1, roll="forward"), "us") + np.timedelta64(
    21, "h")                                             # Monday 2026-11-23T21:00Z (T+1 business day)


def _point(r, days, *, prem=ASOF, side_spread=0.0, D=20.0):
    pay = prem + np.timedelta64(days, "D")
    tau = O.tau_between(prem, pay)
    quotes = [bx.BoxQuote(k1=100.0, k2=100.0 + D, side=s, package_price=O.box_price(r + sgn * side_spread, D, tau),
                          source="complex_order_book", firmness="firm", timestamp=ASOF, premium_settlement=prem,
                          payoff_settlement=pay) for s, sgn in (("bid", 1), ("ask", -1))]
    (pt,) = bx.box_rate_points(quotes, asof=ASOF)
    return pt


@pytest.mark.replication
def test_bx_g7_theo_basis_on_one_convention():
    """Exact (HP-10): a 4.30% simple ACT/360 91-day curve is 4.3362% continuous; a 4.40% box sits +6.3801 bp
    above it; the naive mixed-basis +10 bp is the negative control."""
    t91 = 91 / DAYS_PER_YEAR
    curve = DiscountCurve.from_zero_rates([t91], [0.0430], convention="simple_act360")
    assert_close(curve.zero(t91), O.simple_act360_to_continuous(0.0430, 91), rtol=1e-12)
    pt = _point(0.0440, 91)
    rep = bx.theo_deviation([pt], {"cash": curve})
    ref = O.LogLinearCurve.from_zero_rates([t91], [0.0430], convention="simple_act360")
    want = O.theo_deviation_spot(0.0440, ref, t91)
    assert rep.delta_mid.shape == (1, 1)
    assert_close(rep.delta_mid[0, 0], want, rtol=1e-12, label="+6.3801 bp")
    assert_close(rep.delta_bid, want, rtol=1e-10)
    naive = 0.0440 - 0.0430
    assert abs(rep.delta_mid[0, 0] - naive) > 3e-4, "the mixed-basis difference must not be what is reported"
    assert rep.diagnostics["mode"] == "spot"


@pytest.mark.replication
def test_forward_starting_read_with_a_curve_origin():
    """Exact: curves dated one business day before the premium settles are read forward, t_p -> t_T."""
    days = (30, 91, 182, 365, 730)
    zeros = (0.0430, 0.0440, 0.0445, 0.0435, 0.0410)
    taus = np.array(days) / DAYS_PER_YEAR
    curve = DiscountCurve.from_zero_rates(taus, zeros)
    ref = O.LogLinearCurve.from_zero_rates(taus, zeros)
    origin = ASOF                                  # Friday; the box premium settles Monday (3 calendar days)
    pts = [_point(r, d, prem=PREM) for r, d in ((0.0450, 91), (0.0440, 182))]
    rep = bx.theo_deviation(pts, {"ois": curve}, curve_origin=origin)
    for j, p in enumerate(pts):
        want = O.theo_deviation_forward(p.rate_mid, ref, origin, p.premium_settlement, p.payoff_settlement)
        assert_close(rep.delta_mid[0, j], want, rtol=1e-11, atol=1e-15)
    spot = bx.theo_deviation(pts, {"ois": curve})
    assert np.all(np.abs(rep.delta_mid - spot.delta_mid) > 1e-7)   # the origin matters on a sloped curve
    assert rep.diagnostics["mode"] == "forward_starting"
    assert_close(rep.diagnostics["t_premium"], O.tau_between(origin, PREM), rtol=1e-15)


def test_flat_curve_gives_the_same_deviation_under_both_origins():
    pts = [_point(0.0450, 91, prem=PREM), _point(0.0470, 365, prem=PREM)]
    flat = DiscountCurve.flat(0.0420)
    a = bx.theo_deviation(pts, {"flat": flat})
    b = bx.theo_deviation(pts, {"flat": flat}, curve_origin=ASOF)
    assert_close(b.delta_mid, a.delta_mid, rtol=1e-12, atol=1e-15)
    assert_close(a.delta_mid[0], np.array([0.0450, 0.0470]) - 0.0420, rtol=1e-12)


def test_curve_origin_after_the_premium_settlement_raises():
    pts = [_point(0.0450, 91, prem=PREM)]
    with pytest.raises(ValueError, match="curve_origin"):
        bx.theo_deviation(pts, {"flat": DiscountCurve.flat(0.04)}, curve_origin=PREM + np.timedelta64(1, "h"))
    with pytest.raises(ValueError, match="curve_origin"):
        bx.theo_deviation(pts, {"flat": DiscountCurve.flat(0.04)}, curve_origin="2026-11-23")   # no time of day


def test_several_curves_shapes_labels_and_record():
    pts = [_point(0.0450, 91, side_spread=0.0005), _point(0.0440, 182, side_spread=0.0005)]
    curves = {"sofr": DiscountCurve.flat(0.0430), "box_mid": bx.box_curves(pts).mid}
    rep = bx.theo_deviation(pts, curves, curve_measures={"box_mid": "Q-model-free"})
    assert rep.curve_names == ("sofr", "box_mid")
    assert rep.delta_bid.shape == rep.delta_ask.shape == (2, 2)
    assert_close(rep.delta_bid[0], np.array([0.0455, 0.0445]) - 0.0430, rtol=1e-10)
    assert_close(rep.delta_mid[1], 0.0, atol=1e-14, label="box curve vs its own pillars")
    assert np.all(rep.delta_bid >= rep.delta_ask)
    assert rep.measures["rate_mid"] == ("traded",)
    assert rep.measures["delta_mid"] == ("traded", "Q-model-free")
    assert dict(rep.diagnostics["curve_measures"]) == {"sofr": "traded", "box_mid": "Q-model-free"}
    assert not rep.delta_mid.flags.writeable
    rec = json.loads(json.dumps(rep.to_record()))
    assert rec["measures"]["delta_mid"] == ["traded", "Q-model-free"]
    assert rec["curve_names"] == ["sofr", "box_mid"]


def test_nan_rates_give_nan_deviations():
    pay = ASOF + np.timedelta64(91, "D")
    q = bx.BoxQuote(k1=90.0, k2=110.0, side="bid", package_price=-1.0, source="complex_order_book",
                    firmness="firm", timestamp=ASOF, premium_settlement=ASOF, payoff_settlement=pay)
    pts = bx.box_rate_points([q], asof=ASOF)
    rep = bx.theo_deviation(pts, {"flat": DiscountCurve.flat(0.04)})
    assert math.isnan(rep.delta_mid[0, 0]) and math.isnan(rep.rate_bid[0])


@pytest.mark.parametrize("curves, kw, name", [
    ({}, {}, "curves"), ({"x": 0.04}, {}, "curves"), ({"": DiscountCurve.flat(0.04)}, {}, "curves"),
    ({"x": DiscountCurve.flat(0.04)}, {"curve_measures": {"y": "traded"}}, "curve_measures"),
    ({"x": DiscountCurve.flat(0.04)}, {"curve_measures": {"x": "risk-neutral"}}, "curve_measures"),
])
def test_invalid_curve_arguments_raise_naming_them(curves, kw, name):
    with pytest.raises(ValueError, match=name):
        bx.theo_deviation([_point(0.045, 91)], curves, **kw)
