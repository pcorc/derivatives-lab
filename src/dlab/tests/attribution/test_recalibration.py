"""Recalibration decomposition: RC-G1 goldens, wiring, refusals (RC2), labels and persistence
(Phase 7 contract §7.2; ERRATA HP-14).

Goldens come from ``dlab.tests._p7_oracle.heston`` (an independent Lewis / Gauss-Legendre Heston pricer,
deltas by a 4-point central stencil; ``GOLDENS["RC-G1"]`` holds its full-precision values, re-derived on
both venvs by ``infra/test_p7_oracle_heston.py``), never from the code under test.

Delta tolerance: the oracle's FD delta carries about 1e-11 absolute error (its docstring), so the delta
values and components are compared with atol 1e-9 x max|delta| (the contract's rtol 1e-9 on the small
four-corner differences would test the stencil's rounding, not the library).
"""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from dlab.attribution.recalibration import (RECAL_GREEKS, RECAL_ORDERS, MarketState, RecalibrationResult,
                                            RecalPositions, recalibration_decomposition)
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import heston as oh

A0 = np.datetime64("2026-01-02T21:00:00", "us")
HALF_YEAR = np.timedelta64(int(round(0.5 * 365.0 * 86400e6)), "us")   # tau .5 exactly (ACT/365F)
ONE_DAY = np.timedelta64(1, "D")
GOLD = oh.GOLDENS["RC-G1"].values


def rc_positions(units=(1.0, 1.0, 1.0), right="call") -> RecalPositions:
    return RecalPositions(K=list(oh.RC_K), expiry=[A0 + HALF_YEAR] * 3, right=right, units=list(units))


def rc_markets() -> tuple[MarketState, MarketState]:
    m0 = MarketState(S=oh.RC_M0[0], r=oh.RC_R, q=oh.RC_Q, asof=A0)
    m1 = MarketState(S=oh.RC_M1[0], r=oh.RC_R, q=oh.RC_Q, asof=A0 + ONE_DAY)
    return m0, m1


def rc_params() -> tuple[HestonParams, HestonParams]:
    return (HestonParams(**dict(zip(oh.PARAM_NAMES, oh.RC_P0))),
            HestonParams(**dict(zip(oh.PARAM_NAMES, oh.RC_P1))))


@pytest.fixture(scope="module")
def rc_result() -> RecalibrationResult:
    m0, m1 = rc_markets()
    p0, p1 = rc_params()
    return recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks=("price", "delta"))


class _FakeFit:
    """A duck-typed joint HestonFit (params / scope / asof / measure), for the RC2 date rules."""

    def __init__(self, params, asof, scope="joint", measure="Q-model:heston"):
        self.params, self.asof, self.scope, self.measure = params, asof, scope, measure


# --------------------------------------------------------------------------------------------- #
# RC-G1
# --------------------------------------------------------------------------------------------- #
def test_rc_g1_taus_follow_the_market_instants(rc_result):
    assert_close(rc_result.diagnostics["tau0"], np.full(3, 0.5), rtol=1e-15)
    assert_close(rc_result.diagnostics["tau1"], np.full(3, 0.5 - 1.0 / 365.0), rtol=1e-15)


def test_rc_g1_price_corners_and_components(rc_result):
    g = GOLD["price"]
    r = rc_result
    assert_close(r.G00["price"], np.array(g["V"]["m0,p0"]), rtol=1e-9, label="V(m0,p0)")
    assert_close(r.G11["price"], np.array(g["V"]["m1,p1"]), rtol=1e-9, label="V(m1,p1)")
    assert_close(r.total["price"], np.array(g["total"]), rtol=1e-9)
    for f in ("market", "calibration"):
        assert_close(r.market_first["price"][f], np.array(g["market_first"][f]), rtol=1e-9, label=f)
        assert_close(r.calibration_first["price"][f], np.array(g["calibration_first"][f]), rtol=1e-9,
                     label=f)
        assert_close(r.shapley["price"][f], np.array(g["shapley"][f]), rtol=1e-9, label=f)
    assert_close(r.order_gap["price"], np.array(g["order_gap"]), rtol=1e-9)


def test_rc_g1_contract_printed_values_match_the_oracle():
    """Documentation cross-check: the contract's printed RC-G1 numbers equal the oracle's (rtol 1e-11)."""
    g = GOLD["price"]
    assert_close(np.array(g["V"]["m0,p0"]), [12.775487646912, 5.729386845231, 1.484657728583], rtol=1e-11)
    assert_close(np.array(g["market_first"]["market"]), [1.706855467628, 1.324578058685, 0.655030091205],
                 rtol=1e-11)
    assert_close(np.array(g["order_gap"]), [0.016188377496, 0.025030692444, -0.017865211770], rtol=1e-9)


def test_rc_g1_delta_corners_and_components(rc_result):
    g = GOLD["delta"]
    r = rc_result
    scale = max(np.max(np.abs(np.array(v))) for v in g["V"].values())
    atol = 1e-9 * scale
    for key, field in (("m0,p0", r.G00), ("m1,p1", r.G11)):
        assert_close(field["delta"], np.array(g["V"][key]), atol=atol, rtol=0.0, label=key)
    for f in ("market", "calibration"):
        assert_close(r.market_first["delta"][f], np.array(g["market_first"][f]), atol=atol, rtol=0.0)
        assert_close(r.calibration_first["delta"][f], np.array(g["calibration_first"][f]), atol=atol,
                     rtol=0.0)
        assert_close(r.shapley["delta"][f], np.array(g["shapley"][f]), atol=atol, rtol=0.0)
    assert_close(r.order_gap["delta"], np.array(g["order_gap"]), atol=atol, rtol=0.0)


def test_units_scale_every_component_linearly():
    """G = units x per-share Greek: a short 2 x 100 position is -200 x the unit position (3 eps of |G|)."""
    m0, m1 = rc_markets()
    p0, p1 = rc_params()
    one = recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks=("price",), taylor=False)
    big = recalibration_decomposition(rc_positions(units=(-200.0, -200.0, -200.0)), m0, m1, p0, p1,
                                      greeks=("price",), taylor=False)
    # components are differences of corner values |G| up to 160 x larger, each -200 x V rounded to half an ulp:
    # compare on the |G| scale (0.75 eps measured under 1-ulp noise)
    scale, atol = np.abs(np.asarray(big.G11["price"])), 3.0 * np.finfo(float).eps
    for f in ("market", "calibration"):
        assert_close(big.shapley["price"][f] / scale, -200.0 * np.asarray(one.shapley["price"][f]) / scale, atol=atol)
    assert_close(big.total["price"] / scale, -200.0 * np.asarray(one.total["price"]) / scale, atol=atol)


# --------------------------------------------------------------------------------------------- #
# wiring (not the acceptance: the components are differences of the same corners)
# --------------------------------------------------------------------------------------------- #
def test_wiring_components_telescope_to_the_total(rc_result):
    r = rc_result
    for g in r.greeks:
        tot = np.asarray(r.total[g])
        for split in (r.market_first, r.calibration_first, r.shapley):
            assert_close(np.asarray(split[g]["market"]) + np.asarray(split[g]["calibration"]), tot,
                         rtol=1e-12, atol=1e-15 * float(np.max(np.abs(r.G11[g]))), label=g)
        assert_close(np.asarray(r.order_gap[g]),
                     np.asarray(r.market_first[g]["market"]) - np.asarray(r.calibration_first[g]["market"]),
                     rtol=1e-15, atol=1e-18)


def test_wiring_headline_order_selects_the_split():
    m0, m1 = rc_markets()
    p0, p1 = rc_params()
    a = recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks="price", taylor=False)
    b = recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks="price", taylor=False,
                                    order="calibration_first")
    assert a.order == "market_first" and b.order == "calibration_first"
    assert a.components is a.market_first and b.components is b.calibration_first
    assert_close(a.market_first["price"]["market"], b.market_first["price"]["market"], rtol=1e-15)


def test_every_greek_is_available_and_finite():
    m0, m1 = rc_markets()
    p0, p1 = rc_params()
    r = recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks=RECAL_GREEKS, taylor=False)
    assert r.greeks == RECAL_GREEKS
    for g in RECAL_GREEKS:
        assert np.asarray(r.total[g]).shape == (3,)
        assert np.isfinite(r.total[g]).all(), g
        assert g in r.units
    assert r.taylor is None and r.taylor_terms is None and r.taylor_residual is None


def test_put_positions_follow_put_call_parity():
    """Calls minus puts on the same strikes: total price change = forward-contract change (closed form)."""
    m0, m1 = rc_markets()
    p0, p1 = rc_params()
    c = recalibration_decomposition(rc_positions(), m0, m1, p0, p1, greeks="price", taylor=False)
    p = recalibration_decomposition(rc_positions(right="put"), m0, m1, p0, p1, greeks="price", taylor=False)
    K = np.array(oh.RC_K)

    def fwd(S, tau):
        return S * math.exp(-oh.RC_Q * tau) - K * math.exp(-oh.RC_R * tau)

    expected = fwd(m1.S, 0.5 - 1.0 / 365.0) - fwd(m0.S, 0.5)
    assert_close(np.asarray(c.total["price"]) - np.asarray(p.total["price"]), expected, atol=1e-10, rtol=0.0)
    # parameters do not move the forward: the calibration bucket of C - P is zero
    assert_close(np.asarray(c.market_first["price"]["calibration"]) -
                 np.asarray(p.market_first["price"]["calibration"]), np.zeros(3), atol=1e-10, rtol=0.0)


# --------------------------------------------------------------------------------------------- #
# refusals (RC2) and input policy
# --------------------------------------------------------------------------------------------- #
def _call(**kw):
    m0, m1 = rc_markets()
    p0, p1 = rc_params()
    args = {"positions": rc_positions(), "market0": m0, "market1": m1, "params0": p0, "params1": p1}
    args.update(kw)
    return recalibration_decomposition(args.pop("positions"), args.pop("market0"), args.pop("market1"),
                                       args.pop("params0"), args.pop("params1"), **args)


def test_p_labelled_params_are_refused():
    p0, _ = rc_params()
    pp = p0.to_p(0.5, provenance="test")
    with pytest.raises(ValueError, match="params0"):
        _call(params0=pp)
    with pytest.raises(ValueError, match="params1"):
        _call(params1=pp)


def test_non_heston_params_are_refused():
    p0, _ = rc_params()
    with pytest.raises(ValueError, match="params0"):
        _call(params0=p0.as_kwargs())
    with pytest.raises(ValueError, match="params1"):
        _call(params1=None)


def test_per_slice_fit_is_refused():
    with pytest.raises(ValueError, match="params0"):
        _call(params0=_FakeFit(None, A0, scope="per_slice"))
    with pytest.raises(ValueError, match="params1"):
        _call(params1=_FakeFit(None, A0 + ONE_DAY, scope="per_slice"))


def test_fit_dated_at_its_market_state_is_accepted():
    p0, p1 = rc_params()
    ref = _call(greeks="price", taylor=False)
    r = _call(params0=_FakeFit(p0, A0), params1=_FakeFit(p1, A0 + ONE_DAY), greeks="price", taylor=False)
    assert r.diagnostics["stale_params"] == ()
    assert_close(r.total["price"], ref.total["price"], rtol=1e-15)


def test_stale_fit_needs_allow_stale_params_and_is_recorded():
    p0, p1 = rc_params()
    stale = _FakeFit(p1, A0)                 # fitted on market0's date, used at market1
    with pytest.raises(ValueError, match="allow_stale_params"):
        _call(params1=stale)
    r = _call(params1=stale, allow_stale_params=True, greeks="price", taylor=False)
    assert r.diagnostics["stale_params"] == ("params1",)
    with pytest.raises(ValueError, match="allow_stale_params"):
        _call(params0=_FakeFit(p0, None))    # undated fit: unknown, so stale


def test_fit_dated_after_its_market_state_always_raises():
    """Point-in-time rule 1: a fit from the future raises even with allow_stale_params=True."""
    p0, _ = rc_params()
    with pytest.raises(ValueError, match="params0"):
        _call(params0=_FakeFit(p0, A0 + ONE_DAY), allow_stale_params=True)


def test_market1_before_market0_raises():
    m0, _ = rc_markets()
    early = MarketState(S=101.0, r=0.03, q=0.01, asof=A0 - ONE_DAY)
    with pytest.raises(ValueError, match="market1"):
        _call(market0=m0, market1=early)


def test_expired_position_raises():
    _, m1 = rc_markets()
    pos = RecalPositions(K=[100.0], expiry=[A0 + np.timedelta64(12, "h")], right="call", units=[1.0])
    with pytest.raises(ValueError, match="positions"):
        _call(positions=pos)


@pytest.mark.parametrize("greeks", ["vega", ("price", "price"), (), ("price", 3), None])
def test_unknown_greek_raises(greeks):
    with pytest.raises(ValueError, match="greeks"):
        _call(greeks=greeks)


@pytest.mark.parametrize("order", ["shapley", "market", None, 1])
def test_unknown_order_raises(order):
    with pytest.raises(ValueError, match="order"):
        _call(order=order)


@pytest.mark.parametrize("kw,name", [({"taylor": 1}, "taylor"), ({"allow_stale_params": "yes"}, "allow_stale_params"),
                                     ({"quad_tol": 0.0}, "quad_tol"), ({"quad_tol": math.inf}, "quad_tol")])
def test_option_validation(kw, name):
    with pytest.raises(ValueError, match=name):
        _call(**kw)


def test_wrong_argument_types_raise():
    m0, _ = rc_markets()
    with pytest.raises(ValueError, match="positions"):
        _call(positions={"K": [100.0]})
    with pytest.raises(ValueError, match="market0"):
        _call(market0=(100.0, 0.03, 0.01))


@pytest.mark.parametrize("field,value", [("S", 0.0), ("S", math.inf), ("S", math.nan), ("r", math.inf),
                                         ("q", True), ("S", "100")])
def test_market_state_refuses_bad_terms(field, value):
    kw = {"S": 100.0, "r": 0.03, "q": 0.01, "asof": A0}
    kw[field] = value
    with pytest.raises(ValueError, match=f"MarketState.{field}"):
        MarketState(**kw)


def test_market_state_needs_a_time_of_day():
    with pytest.raises(ValueError, match="asof"):
        MarketState(S=100.0, r=0.03, q=0.01, asof="2026-01-02")
    m = MarketState(S=100, r=0, q=0, asof="2026-01-02T21:00:00Z")
    assert m.asof == A0 and isinstance(m.S, float)
    assert m == MarketState(S=100.0, r=0.0, q=0.0, asof=A0)      # value type (eq=True)


@pytest.mark.parametrize("kw,name", [
    ({"K": [100.0, -1.0]}, "K"), ({"K": [100.0, math.nan]}, "K"), ({"K": [100.0, math.inf]}, "K"),
    ({"units": [1.0, math.nan]}, "units"), ({"units": [1.0]}, "units"), ({"right": ["call", "straddle"]}, "right"),
    ({"expiry": ["2026-07-03"] * 2}, "expiry"), ({"position_id": ("a", "a")}, "position_id"),
    ({"K": [True, False]}, "K"), ({"K": np.ma.array([100.0, 110.0], mask=[0, 1])}, "K")])
def test_positions_refuse_bad_terms(kw, name):
    base = {"K": [100.0, 110.0], "expiry": [A0 + HALF_YEAR] * 2, "right": "call", "units": [1.0, 1.0]}
    base.update(kw)
    with pytest.raises(ValueError, match=name):
        RecalPositions(**base)


def test_positions_store_read_only_copies():
    K = np.array([100.0, 110.0])
    p = RecalPositions(K=K, expiry=A0 + HALF_YEAR, right=["call", "put"], units=[1.0, -2.0],
                       position_id=("a", "b"))
    K[0] = 1.0
    assert p.K[0] == 100.0 and p.n == 2 and p.position_id == ("a", "b")
    assert p.expiry.dtype == np.dtype("datetime64[us]") and p.right.tolist() == ["call", "put"]
    for arr in (p.K, p.units, p.expiry, p.right):
        assert not arr.flags.writeable
    assert RecalPositions(K=[100.0], expiry=["2026-07-03T21:00:00Z"], right="put",
                          units=[1.0]).position_id == ("0",)


# --------------------------------------------------------------------------------------------- #
# labels, persistence, result shape
# --------------------------------------------------------------------------------------------- #
def test_labels_and_record(rc_result):
    r = rc_result
    assert r.measure == "Q-model:heston"
    rec = r.to_record()
    text = json.dumps(rec)                    # plain JSON data
    back = json.loads(text)
    assert back["measure"] == "Q-model:heston" and back["record_type"] == "RecalibrationResult"
    assert back["greeks"] == ["price", "delta"] and back["position_id"] == ["0", "1", "2"]
    assert_close(np.array(back["shapley"]["price"]["market"]), np.asarray(r.shapley["price"]["market"]),
                 rtol=1e-15)
    assert back["diagnostics"]["asof0"].startswith("2026-01-02T21:00:00")


def test_result_is_read_only(rc_result):
    r = rc_result
    assert RECAL_ORDERS == ("market_first", "calibration_first")
    with pytest.raises((AttributeError, TypeError)):
        r.order = "calibration_first"
    with pytest.raises(TypeError):
        r.total["price"] = None
    with pytest.raises(TypeError):
        r.market_first["price"]["market"] = None
    assert not np.asarray(r.G00["price"]).flags.writeable
    assert not r.taylor_terms["price"]["v0"].flags.writeable
    assert set(r.taylor_terms["price"]) == {"kappa", "theta", "xi", "rho", "v0"}
