"""Box discount curves (Phase 7 contract §0.3 BX8; §8.2 BX-G6).

Expected values come from the oracle's own log-linear curve (``dlab.tests._p7_oracle.rates.LogLinearCurve``)
and exact arithmetic; ``rates`` builds its curves through ``dlab.core.curves.DiscountCurve`` only.

Sources: contract §0.3 BX7, BX8, §8.2; IMPLEMENTATION_PLAN §1.5 (curves in core/curves.py); ERRATA HP-10, HP-29.
"""
from __future__ import annotations

import json
import math
import warnings

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve, NegativeForwardWarning
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

ASOF = O.instant("2026-11-20T21:00")
DAYS = (30, 91, 182, 365, 730)
ZEROS = (0.0430, 0.0440, 0.0445, 0.0435, 0.0410)
D = 25.0


def _quotes(prices_by_days, *, sides=("mid",), d=D, prem=ASOF):
    out = []
    for days, prices in prices_by_days.items():
        pay = prem + np.timedelta64(days, "D")
        for side, p in zip(sides, np.atleast_1d(prices)):
            out.append(bx.BoxQuote(k1=100.0, k2=100.0 + d, side=side, package_price=float(p),
                                   source="complex_order_book", firmness="firm", timestamp=prem,
                                   premium_settlement=prem, payoff_settlement=pay))
    return out


def _bx_g6_points():
    mids = {days: O.box_price(z, D, days / DAYS_PER_YEAR) for days, z in zip(DAYS, ZEROS)}
    return bx.box_rate_points(_quotes(mids), asof=ASOF)


@pytest.mark.replication
def test_bx_g6_pillar_round_trip_interpolation_and_forward():
    """Exact (BX-G6): box mids from zero rates, curve round trip, the 120-day zero and the 91 -> 182 d forward."""
    pts = _bx_g6_points()
    taus = np.array(DAYS) / DAYS_PER_YEAR
    assert_close([p.rate_mid for p in pts], ZEROS, rtol=1e-12)
    curves = bx.box_curves(pts)
    assert isinstance(curves.mid, DiscountCurve)
    assert_close(curves.pillars, taus, rtol=1e-15)
    assert_close(curves.mid.zero(taus), [p.rate_mid for p in pts], atol=1e-14, label="zero(tau_i) = r_box,i")
    ref = O.LogLinearCurve(taus, [O.box_price(z, D, t) / D for z, t in zip(ZEROS, taus)])
    t120 = 120 / DAYS_PER_YEAR
    assert_close(curves.mid.zero(t120), ref.zero(t120), rtol=1e-12, label="120-day zero")
    z1t1, z2t2 = 0.0440 * 91, 0.0445 * 182                    # log-linear DF: z t linear in t between pillars
    assert_close(curves.mid.zero(t120), (z1t1 + (120 - 91) / (182 - 91) * (z2t2 - z1t1)) / 120, rtol=1e-12)
    f = curves.mid.forward_rate(91 / DAYS_PER_YEAR, 182 / DAYS_PER_YEAR, "continuous")
    assert_close(f, ref.forward(91 / DAYS_PER_YEAR, 182 / DAYS_PER_YEAR), rtol=1e-12)
    assert_close(f, (0.0445 * 182 - 0.0440 * 91) / (182 - 91), rtol=1e-12, label="(z2 t2 - z1 t1)/(t2 - t1)")
    assert curves.bid is None and curves.ask is None          # mid-only quotes
    assert curves.origin == ASOF


def test_bid_curve_zero_at_least_ask_curve_zero():
    taus = np.array(DAYS) / DAYS_PER_YEAR
    prices = {days: [O.box_price(z + 0.001, D, t), O.box_price(z - 0.001, D, t)]
              for days, z, t in zip(DAYS, ZEROS, taus)}
    curves = bx.box_curves(bx.box_rate_points(_quotes(prices, sides=("bid", "ask")), asof=ASOF))
    zb, za, zm = curves.bid.zero(taus), curves.ask.zero(taus), curves.mid.zero(taus)
    assert np.all(zb >= za)
    assert np.all((zb >= zm) & (zm >= za))
    assert_close(zb, np.array(ZEROS) + 0.001, rtol=1e-12)


def test_pillar_above_d_warns_and_b_equal_d_does_not():
    prices = {91: O.box_price(0.04, 20.0, 91 / DAYS_PER_YEAR), 182: 20.05}
    pts = bx.box_rate_points(_quotes(prices, d=20.0), asof=ASOF)
    assert "nonpositive_rate" in pts[1].qc_flags
    with pytest.warns(NegativeForwardWarning):
        c = bx.box_curves(pts)
    assert c.mid.negative_forward_segments
    prices = {91: 20.0, 182: O.box_price(0.04, 20.0, 182 / DAYS_PER_YEAR)}
    pts = bx.box_rate_points(_quotes(prices, d=20.0), asof=ASOF)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        c = bx.box_curves(pts)
    assert_close(c.mid.zero(91 / DAYS_PER_YEAR), 0.0, atol=1e-300)


def test_points_must_share_one_premium_settlement():
    a = _quotes({91: 24.7})
    b = _quotes({182: 24.4}, prem=ASOF - np.timedelta64(1, "D"))
    pts = bx.box_rate_points(a + b, asof=ASOF)
    with pytest.raises(ValueError, match="points"):
        bx.box_curves(pts)
    with pytest.raises(ValueError, match="points"):
        bx.box_curves([])
    with pytest.raises(ValueError, match="extrapolation"):
        bx.box_curves(_bx_g6_points(), extrapolation="linear")


def test_nan_side_pillars_are_dropped_and_recorded():
    prices = {91: [O.box_price(0.045, D, 91 / DAYS_PER_YEAR), O.box_price(0.043, D, 91 / DAYS_PER_YEAR)],
              182: [O.box_price(0.046, D, 182 / DAYS_PER_YEAR), math.nan]}
    quotes = _quotes({91: prices[91]}, sides=("bid", "ask")) + _quotes({182: prices[182][:1]}, sides=("bid",))
    curves = bx.box_curves(bx.box_rate_points(quotes, asof=ASOF))
    assert curves.ask.times.size == 1 and curves.bid.times.size == 2
    assert_close(curves.diagnostics["dropped_pillars"]["ask"], [182 / DAYS_PER_YEAR], rtol=1e-15)


def test_extrapolation_follows_core_curves():
    pts = _bx_g6_points()
    taus = np.array(DAYS) / DAYS_PER_YEAR
    dfs = [O.box_price(z, D, t) / D for z, t in zip(ZEROS, taus)]
    for ext in ("flat_forward", "flat_zero"):
        c = bx.box_curves(pts, extrapolation=ext)
        ref = O.LogLinearCurve(taus, dfs, extrapolation=ext)
        assert_close(c.mid.zero(3.0), ref.zero(3.0), rtol=1e-12, label=ext)


def test_curve_labels_and_record():
    c = bx.box_curves(_bx_g6_points())
    assert dict(c.measures) == {"pillars": ("traded",), "interpolated": ("Q-model-free",)}
    assert not c.pillars.flags.writeable
    rec = json.loads(json.dumps(c.to_record()))
    assert rec["measures"]["pillars"] == ["traded"] and rec["origin"].endswith("Z")
    assert_close(rec["curves"]["mid"]["dfs"], c.mid.dfs, rtol=1e-15)
    assert rec["curves"]["bid"] is None
