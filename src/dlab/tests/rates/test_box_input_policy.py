"""Input policy, labels and persistence records of ``dlab.rates.box_spreads`` (Phase 7 contract §8.2
"labels and input policy"; §0.2 D-inf; §0.5 labels, dataclasses, persistence records).

Sources: contract §0.2 (D-inf: no named exemption), §0.3 BX4, BX7, §0.5, §8.1, §8.2.
"""
from __future__ import annotations

import dataclasses
import json
import math

import numpy as np
import pytest

from dlab.core.result import validate_measure
from dlab.rates import box_spreads as bx
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import rates as O

ASOF = O.instant("2026-11-20T21:00")
PAY = O.instant("2027-02-19T14:30")
BASE = dict(k1=90.0, k2=110.0, side="mid", package_price=19.8, source="complex_order_book", firmness="firm",
            timestamp=ASOF, premium_settlement=ASOF, payoff_settlement=PAY)


def test_contract_constants():
    assert bx.BOX_SOURCES == ("quoted_spread_book", "complex_order_book", "box_index", "dealer_run", "option_chain")
    assert bx.FIRMNESS == ("firm", "last_sale", "indicative")
    assert bx.QUOTE_SIDES == ("bid", "ask", "mid", "trade")
    assert bx.TIERS == O.TIERS and bx.QC_FLAGS == O.QC_FLAGS
    assert bx.ASSEMBLIES == ("native_package", "leg_combined")
    assert bx.TAU_SOURCES == ("cash_flow_instants", "snapshot_tau")
    assert bx.PAIR_AGGREGATIONS == ("median", "tightest")
    assert bx.RATE_CONVENTION == "continuous_act365f"
    assert bx.BOX_RECORD_FIELDS == O.BOX_RECORD_FIELDS
    cfg = bx.BoxConfig()
    for k, v in O.DEFAULT_CONFIG.items():
        assert getattr(cfg, k) == v, k
    assert cfg.allow_american is False


# --------------------------------------------------------------------------------------- kernels (D-inf)
@pytest.mark.parametrize("args, name", [
    ((math.inf, 20.0, 0.5), "B"), ((-math.inf, 20.0, 0.5), "B"), ((19.5, math.inf, 0.5), "D"),
    ((19.5, 20.0, math.inf), "tau"), ((19.5, 0.0, 0.5), "D"), ((19.5, -20.0, 0.5), "D"),
    ((19.5, 20.0, 0.0), "tau"), ((19.5, 20.0, -0.5), "tau"), ((None, 20.0, 0.5), "B"),
    ((True, 20.0, 0.5), "B"), ((19.5, "20", 0.5), "D"), (([19.5, math.inf], 20.0, 0.5), "B"),
])
def test_box_rate_refusals_name_the_argument(args, name):
    with pytest.raises(ValueError, match=name):
        bx.box_rate(*args)


def test_box_rate_nan_and_nonpositive_price_give_nan():
    assert math.isnan(bx.box_rate(math.nan, 20.0, 0.5))
    assert math.isnan(bx.box_rate(-1.0, 20.0, 0.5))


@pytest.mark.parametrize("pos, name", list(enumerate(["c1_bid", "c1_ask", "c2_bid", "c2_ask", "p1_bid", "p1_ask",
                                                      "p2_bid", "p2_ask"])))
@pytest.mark.parametrize("bad", [math.inf, -1.0, None])
def test_box_package_from_legs_refusals(pos, name, bad):
    legs = [1.0] * 8
    legs[pos] = bad
    with pytest.raises(ValueError, match=name):
        bx.box_package_from_legs(*legs)


def test_infinite_package_price_is_flagged_not_raised():
    q = bx.BoxQuote(**{**BASE, "package_price": math.inf})
    (pt,) = bx.box_rate_points([q], asof=ASOF)
    assert "invalid_price" in pt.qc_flags and math.isnan(pt.rate_mid)


# --------------------------------------------------------------------------------------- BoxQuote
@pytest.mark.parametrize("change, name", [
    ({"k1": 110.0}, "k1"), ({"k1": 120.0}, "k1"), ({"k1": None}, "k1"), ({"k2": math.inf}, "k2"),
    ({"k1": math.nan}, "k1"), ({"k1": True}, "k1"), ({"k1": -5.0}, "k1"), ({"side": "offer"}, "side"),
    ({"source": "otc"}, "source"), ({"firmness": "soft"}, "firmness"), ({"assembly": "legs"}, "assembly"),
    ({"style": "bermudan"}, "style"), ({"tau_source": "asof"}, "tau_source"), ({"flags": ("odd",)}, "flags"),
    ({"flags": "missing_leg"}, "flags"), ({"package_price": math.nan}, "missing_leg"),
    ({"package_price": None}, "package_price"), ({"multiplier": 0.0}, "multiplier"),
    ({"multiplier": math.inf}, "multiplier"), ({"timestamp": None}, "timestamp"),
    ({"timestamp": "2026-11-20"}, "timestamp"), ({"payoff_settlement": np.datetime64("NaT", "us")}, "payoff_settlement"),
    ({"premium_settlement": ASOF - np.timedelta64(1, "s")}, "premium_settlement"),
    ({"payoff_settlement": ASOF}, "payoff_settlement"), ({"source": "option_chain"}, "option_chain"),
    ({"source": "option_chain", "assembly": "leg_combined", "firmness": "last_sale"}, "option_chain"),
    ({"tau_source": "snapshot_tau"}, "snapshot_tau"), ({"snapshot_tau": 0.25}, "snapshot_tau"),
    ({"tau_source": "snapshot_tau", "snapshot_tau": 0.5}, "snapshot_tau"),
])
def test_box_quote_refusals_name_the_field(change, name):
    with pytest.raises(ValueError, match=name):
        bx.BoxQuote(**{**BASE, **change})


def test_box_quote_value_type_and_normalization():
    q = bx.BoxQuote(**{**BASE, "k1": 90, "timestamp": "2026-11-20T16:00:00-05:00", "flags": ["stale", "stale"]})
    assert isinstance(q.k1, float) and q.timestamp == ASOF and q.flags == ("stale",)
    assert q.measure == "traded" and q.tau_source == "cash_flow_instants"
    assert_close(q.D, 20.0, rtol=1e-15)
    assert_close(q.tau, O.tau_between(ASOF, PAY), rtol=1e-15)
    assert q == bx.BoxQuote(**{**BASE, "flags": ("stale",)}) and hash(q) == hash(bx.BoxQuote(**{**BASE, "flags": ("stale",)}))
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.k1 = 1.0
    with pytest.raises(TypeError):
        bx.BoxQuote(90.0, 110.0, "mid", 19.8, "complex_order_book", "firm", ASOF, ASOF, PAY)   # kw_only


# --------------------------------------------------------------------------------------- BoxConfig
@pytest.mark.parametrize("change, name", [
    ({"half_life_s": 0.0}, "half_life_s"), ({"half_life_s": math.inf}, "half_life_s"),
    ({"half_life_s": None}, "half_life_s"), ({"stale_after_s": -1.0}, "stale_after_s"),
    ({"stale_after_s": math.nan}, "stale_after_s"), ({"wide_threshold": -0.001}, "wide_threshold"),
    ({"r_min": math.inf}, "r_min"), ({"r_min": math.nan}, "r_min"), ({"r_min": True}, "r_min"),
    ({"positive_rate_regime": 1}, "positive_rate_regime"), ({"pair_aggregation": "mean"}, "pair_aggregation"),
    ({"allow_american": "yes"}, "allow_american"),
])
def test_invalid_config_values_raise_naming_the_field(change, name):
    with pytest.raises(ValueError, match=name):
        bx.BoxConfig(**change)


def test_box_rate_points_argument_policy():
    q = bx.BoxQuote(**BASE)
    with pytest.raises(ValueError, match="config"):
        bx.box_rate_points([q], asof=ASOF, config={"r_min": 0.0})
    with pytest.raises(ValueError, match=r"quotes\[1\]"):
        bx.box_rate_points([q, {"k1": 90.0}], asof=ASOF)
    with pytest.raises(ValueError, match="asof"):
        bx.box_rate_points([q], asof="2026-11-20")
    with pytest.raises(ValueError, match="quotes"):
        bx.box_rate_points(q, asof=ASOF)
    assert bx.box_rate_points([], asof=ASOF) == ()


# --------------------------------------------------------------------------------------- labels, records
def _points():
    quotes = [bx.BoxQuote(**{**BASE, "side": "bid", "package_price": 19.79}),
              bx.BoxQuote(**{**BASE, "side": "ask", "package_price": 19.81}),
              bx.BoxQuote(**{**BASE, "side": "mid", "package_price": -1.0, "payoff_settlement": O.instant(
                  "2027-05-21T14:30")})]
    return bx.box_rate_points(quotes, asof=ASOF)


def test_every_rate_is_traded_and_results_are_read_only():
    pts = _points()
    assert all(p.measure == "traded" and p.convention == "continuous_act365f" for p in pts)
    p = pts[0]
    assert isinstance(p.rate_mid, float) and isinstance(p.n_quotes, int) and isinstance(p.tau, float)
    with pytest.raises(TypeError):
        p.diagnostics["status"] = "x"
    with pytest.raises(TypeError):
        p.diagnostics["flag_counts"]["wide"] = 3
    with pytest.raises(dataclasses.FrozenInstanceError):
        p.rate_mid = 0.0
    assert pts[1].tier == "none" and math.isnan(pts[1].rate_mid)
    assert pts[1].diagnostics["status"] == "no_valid_quote"


def test_to_record_is_plain_json_with_measure_and_both_instants():
    for p in _points():
        rec = p.to_record()
        back = json.loads(json.dumps(rec, allow_nan=False))
        assert validate_measure(back["measure"]) == "traded"
        assert back["payoff_settlement"].endswith("Z") and back["premium_settlement"].endswith("Z")
        assert np.datetime64(back["payoff_settlement"][:-1], "us") == p.payoff_settlement
        assert back["tau_source"] == "cash_flow_instants"
        for k in ("rate_bid", "rate_mid", "rate_ask"):
            v = getattr(p, k)
            assert (back[k] is None) == math.isnan(v)
    curves = bx.box_curves([_points()[0]])
    rec = json.loads(json.dumps(curves.to_record(), allow_nan=False))
    for labels in rec["measures"].values():
        assert all(validate_measure(x) for x in labels)
    with pytest.raises(ValueError):
        bx.BoxRatePoint(**{**{f.name: getattr(_points()[0], f.name) for f in dataclasses.fields(bx.BoxRatePoint)},
                           "measure": "market"})


def test_module_exports():
    assert set(bx.__all__) >= {"BoxQuote", "BoxConfig", "BoxRatePoint", "BoxCurves", "DeviationReport",
                               "box_payoff", "box_rate", "box_package_from_legs", "box_quotes_from_records",
                               "boxes_from_snapshot", "box_rate_points", "box_curves", "theo_deviation"}
    for name in bx.__all__:
        assert hasattr(bx, name), name
    assert "Sources:" in bx.__doc__ and "HP-10" in bx.__doc__ and "HP-29" in bx.__doc__
