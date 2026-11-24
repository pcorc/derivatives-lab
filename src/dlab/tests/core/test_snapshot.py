"""dlab.core.snapshot.MarketSnapshot (Phase 3 contract §1.4; catalog GP.C05; ERRATA GP-27).

Acceptance (contract §1.4): Fri 21:00Z -> Mon 21:00Z is 3/365; a missing spot, q, IV or mark raises
with the id in the message; borrow adds to q; ``market_for(Option)`` round-trips into ``dlab.price``
and an IV of 0.0 gives the sigma = 0 limit price; the ``as_of`` parser is
``dlab.core.daycount.to_utc_instant`` and ``dlab.data.schemas.to_utc_instant`` is the same object.
Golden prices come from the independent oracle ``dlab.tests._p3_oracle`` (never from dlab.greeks).
"""
from __future__ import annotations

import copy
import dataclasses
import math
import pickle
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import dlab
from dlab.core import Equity, Market, MarketSnapshot, Option
from dlab.core.result import validate_measure
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

FRI = "2026-11-20T21:00:00Z"
MON = "2026-11-23T21:00:00Z"
EXPIRY = "2027-02-19T21:00:00Z"          # 91 days after FRI
TAU = 91.0 / 365.0


def _snap(**over):
    kw = dict(as_of=FRI, spot={"U": 100.0, "V": 400.0}, rate=0.05,
              div_yield={"U": 0.02, "V": 0.0}, implied_vol={"C95": 0.2, "P105": 0.25},
              option_mark={"C95": 7.5}, source="test")
    kw.update(over)
    return MarketSnapshot(**kw)


def _opt(right="call", K=95.0, iid="C95", uid="U"):
    return Option(right, K, np.nan, instrument_id=iid, underlying_id=uid, expiry_at=EXPIRY)


# ------------------------------------------------------------------------------ acceptance
def test_fri_to_mon_dt_is_three_calendar_days():
    s0, s1 = _snap(), _snap(as_of=MON)
    assert_close(s0.dt_to(s1), 3.0 / 365.0, rtol=1e-15)
    assert type(s0.dt_to(s1)) is float


@pytest.mark.parametrize("later", [FRI, "2026-11-19T21:00:00Z"])
def test_dt_to_requires_a_later_snapshot(later):
    with pytest.raises(ValueError, match="t1 must be after t0"):
        _snap().dt_to(_snap(as_of=later))


def test_dt_to_rejects_a_non_snapshot():
    with pytest.raises(ValueError, match="MarketSnapshot"):
        _snap().dt_to(MON)


def test_as_of_parser_is_core_daycount_to_utc_instant():
    import dlab.core.daycount as dc
    import dlab.data
    import dlab.data.schemas as sch

    assert sch.to_utc_instant is dc.to_utc_instant
    assert dlab.data.to_utc_instant is dc.to_utc_instant
    est = timezone(timedelta(hours=-5))
    s = _snap(as_of=datetime(2026, 11, 20, 16, 0, tzinfo=est))       # 16:00 EST = 21:00Z
    assert s.as_of == np.datetime64("2026-11-20T21:00:00", "us")
    assert s.as_of.dtype == np.dtype("datetime64[us]")
    assert _snap(as_of="2026-11-20T16:00:00-05:00").as_of == s.as_of
    assert _snap(as_of=np.datetime64("2026-11-20T21:00", "m")).as_of == s.as_of


@pytest.mark.parametrize("bad, match", [
    ("2026-11-20", "time of day"),
    (np.datetime64("2026-11-20"), "time of day"),
    (np.datetime64("NaT", "us"), "as_of"),
    (None, "as_of"),
    (1.5, "as_of"),
])
def test_as_of_must_be_an_instant(bad, match):
    with pytest.raises(ValueError, match=match):
        _snap(as_of=bad)


@pytest.mark.parametrize("call, ident", [
    (lambda s: s.spot_of("ZZZ"), "ZZZ"),
    (lambda s: s.q_of("ZZZ"), "ZZZ"),
    (lambda s: s.iv_of("NOIV"), "NOIV"),
    (lambda s: s.mark_of("NOMARK"), "NOMARK"),
    (lambda s: s.spot_of(["U", "ZZZ"]), "ZZZ"),
    (lambda s: s.iv_of(np.array(["C95", "NOIV"])), "NOIV"),
])
def test_missing_lookups_raise_naming_the_id(call, ident):
    with pytest.raises(ValueError, match=ident):
        call(_snap())


def test_missing_div_yield_says_pass_zero_explicitly():
    s = _snap(div_yield={"U": 0.02})
    with pytest.raises(ValueError, match=r"V.*pass 0\.0 explicitly"):
        s.q_of("V")


def test_missing_error_lists_at_most_ten_ids():
    ids = [f"X{i:02d}" for i in range(15)]
    with pytest.raises(ValueError) as exc:
        _snap().spot_of(ids + ids)            # duplicates are reported once
    msg = str(exc.value)
    for i in range(10):
        assert f"X{i:02d}" in msg
    for i in range(10, 15):
        assert f"X{i:02d}" not in msg
    assert "15 missing" in msg


def test_borrow_adds_to_q_and_never_replaces_a_missing_div_yield():
    s = _snap(borrow={"U": 0.0075})
    assert_close(s.q_of("U"), 0.02 + 0.0075, rtol=1e-15)
    assert_close(s.q_of("V"), 0.0, atol=1e-300)            # no borrow entry -> 0 (plan §7)
    assert_close(s.q_of(["U", "V", "U"]), [0.0275, 0.0, 0.0275], rtol=1e-15, atol=1e-300)
    only_borrow = _snap(div_yield={"V": 0.0}, borrow={"U": 0.01})
    with pytest.raises(ValueError, match="U"):
        only_borrow.q_of("U")


def test_market_for_option_round_trips_into_dlab_price():
    s = _snap(borrow={"U": 0.01})
    opt = _opt()
    mkt = s.market_for(opt)
    assert isinstance(mkt, Market)
    assert_close([mkt.spot, mkt.rate, mkt.div_yield, mkt.sigma], [100.0, 0.05, 0.03, 0.2],
                 rtol=1e-15)
    res = dlab.price(opt.at(s.as_of), mkt)
    want = orc.price(100.0, 95.0, TAU, 0.05, 0.2, 0.03, "call")
    assert_close(res.price, want, rtol=1e-12, label="BS via market_for vs oracle")


def test_iv_of_zero_stays_zero_and_prices_the_sigma_zero_limit():
    s = _snap(implied_vol={"C95": 0.0})
    mkt = s.market_for(_opt())
    assert mkt.sigma is not None                         # 0.0 is a value, not "missing"
    assert_close(mkt.sigma, 0.0, atol=1e-300)
    res = dlab.price(_opt().at(s.as_of), mkt)
    want = orc.price(100.0, 95.0, TAU, 0.05, 0.0, 0.02, "call")     # discounted forward intrinsic
    assert want > 1.0
    assert_close(res.price, want, rtol=1e-14, label="sigma = 0 limit")


def test_market_for_without_iv_gives_none_and_explicit_sigma_overrides():
    s = _snap()
    assert s.market_for(_opt(iid="NOIV")).sigma is None
    assert_close(s.market_for(_opt(), sigma=0.3).sigma, 0.3, rtol=1e-15)
    assert s.market_for(_opt(), sigma=None).sigma is None       # explicit None (heston route)
    with pytest.raises(ValueError, match="sigma"):
        s.market_for(_opt(), sigma=-0.1)


def test_market_for_equity_has_no_sigma():
    mkt = _snap().market_for(Equity("V"))
    assert mkt.sigma is None
    assert_close([mkt.spot, mkt.div_yield], [400.0, 0.0], rtol=1e-15, atol=1e-300)


def test_market_for_rejects_other_instruments_and_missing_ids():
    s = _snap()
    with pytest.raises(ValueError, match="instrument"):
        s.market_for("C95")
    with pytest.raises(ValueError, match="underlying_id"):
        s.market_for(Option("call", 95.0, 0.5, instrument_id="C95"))
    with pytest.raises(ValueError, match="instrument_id"):
        s.market_for(Option("call", 95.0, 0.5, underlying_id="U"))
    # an explicit sigma needs no instrument_id
    assert_close(s.market_for(Option("call", 95.0, 0.5, underlying_id="U"), sigma=0.2).sigma,
                 0.2, rtol=1e-15)
    with pytest.raises(ValueError, match="ZZZ"):
        s.market_for(_opt(uid="ZZZ"))


# ------------------------------------------------------------------------------ lookups
def test_lookup_shapes_follow_the_input():
    s = _snap()
    x = s.spot_of("U")
    assert type(x) is float
    assert_close(x, 100.0, rtol=1e-15)
    a = s.spot_of(["U", "V"])
    assert isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == (2,)
    assert_close(a, [100.0, 400.0], rtol=1e-15)
    assert s.spot_of(["U"]).shape == (1,)
    assert s.spot_of(np.array([["U", "V"], ["V", "U"]])).shape == (2, 2)
    assert s.spot_of(()).shape == (0,)
    assert type(s.spot_of(np.str_("U"))) is float


@pytest.mark.parametrize("ids", [5, None, ["U", 5], [b"U"], [["U"], ["V", "U"]]])
def test_lookup_rejects_non_string_ids(ids):
    with pytest.raises(ValueError, match="ids"):
        _snap().spot_of(ids)


def test_missing_nan_mode_for_iv_and_marks():
    s = _snap()
    iv = s.iv_of(["C95", "NOIV"], missing="nan")
    assert_close(iv[0], 0.2, rtol=1e-15)
    assert np.isnan(iv[1])
    assert math.isnan(s.mark_of("NOMARK", missing="nan"))
    assert_close(s.mark_of("C95"), 7.5, rtol=1e-15)
    with pytest.raises(ValueError, match="missing"):
        s.iv_of("C95", missing="zero")


def test_nan_values_are_allowed_where_the_contract_says_and_propagate():
    s = _snap(spot={"U": np.nan, "V": 400.0}, implied_vol={"C95": np.nan},
              option_mark={"C95": np.nan})
    assert math.isnan(s.spot_of("U"))
    assert math.isnan(s.iv_of("C95"))
    assert math.isnan(s.mark_of("C95"))
    res = dlab.price(_opt().at(s.as_of), s.market_for(_opt()))
    assert math.isnan(res.price)


# ------------------------------------------------------------------------------ validation
@pytest.mark.parametrize("over, match", [
    (dict(spot=None), "spot"),
    (dict(spot=[("U", 100.0)]), "spot"),
    (dict(spot={"": 100.0}), "spot"),
    (dict(spot={5: 100.0}), "spot"),
    (dict(spot={"U": None}), "spot"),
    (dict(spot={"U": np.inf}), "spot"),
    (dict(spot={"U": -1.0}), "spot"),
    (dict(spot={"U": True}), "spot"),
    (dict(spot={"U": "100"}), "spot"),
    (dict(spot={"U": np.array([1.0, 2.0])}), "spot"),
    (dict(rate=np.nan), "rate"),
    (dict(rate=np.inf), "rate"),
    (dict(rate=None), "rate"),
    (dict(rate="0.05"), "rate"),
    (dict(rate=True), "rate"),
    (dict(rate=np.array([0.01, 0.02])), "rate"),
    (dict(div_yield={"U": np.nan}), "div_yield"),
    (dict(div_yield={"U": -np.inf}), "div_yield"),
    (dict(div_yield=None), "div_yield"),
    (dict(implied_vol={"C95": -0.2}), "implied_vol"),
    (dict(implied_vol={"C95": np.inf}), "implied_vol"),
    (dict(option_mark={"C95": -0.01}), "option_mark"),
    (dict(option_mark={"C95": None}), "option_mark"),
    (dict(borrow={"U": np.nan}), "borrow"),
    (dict(source=""), "source"),
    (dict(source=5), "source"),
])
def test_snapshot_validation(over, match):
    with pytest.raises(ValueError, match=match):
        _snap(**over)


def test_negative_rates_and_yields_are_valid():
    s = _snap(rate=-0.005, div_yield={"U": -0.01, "V": 0.0}, borrow={"U": -0.002})
    assert_close(s.q_of("U"), -0.012, rtol=1e-14)


def test_mappings_are_read_only_copies_of_python_floats():
    spot = {"U": np.float32(100.5), "V": 400}
    s = _snap(spot=spot)
    spot["U"] = 1.0
    spot["W"] = 2.0
    assert_close(s.spot_of("U"), 100.5, rtol=1e-15)
    assert "W" not in s.spot
    assert all(type(v) is float for v in s.spot.values())
    with pytest.raises(TypeError):
        s.spot["U"] = 3.0                               # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        s.rate = 0.1                                    # type: ignore[misc]
    assert type(s.rate) is float


def test_defaults_are_empty_read_only_mappings():
    s = MarketSnapshot(FRI, {"U": 100.0}, 0.01)
    assert len(s.div_yield) == len(s.implied_vol) == len(s.option_mark) == len(s.borrow) == 0
    assert s.source == "unspecified"
    with pytest.raises(TypeError):
        s.borrow["U"] = 0.1                             # type: ignore[index]
    with pytest.raises(TypeError):
        MarketSnapshot(FRI, {"U": 100.0}, 0.01, {"U": 0.0})   # mappings after rate are keyword-only


def test_marks_are_traded_and_the_snapshot_has_no_measure_field():
    """GP-27: nothing in a snapshot is labelled "Q"; marks are traded quotes."""
    assert MarketSnapshot.MARK_MEASURE == "traded"
    assert validate_measure(MarketSnapshot.MARK_MEASURE) == "traded"
    assert "measure" not in {f.name for f in dataclasses.fields(MarketSnapshot)}


def test_snapshot_pickles_and_copies():
    s = _snap(borrow={"U": 0.001})
    for back in (pickle.loads(pickle.dumps(s)), copy.deepcopy(s), copy.copy(s)):
        assert isinstance(back, MarketSnapshot)
        assert back == s
        assert back.as_of == s.as_of
        assert_close(back.q_of("U"), s.q_of("U"), rtol=1e-15)
        with pytest.raises(TypeError):
            back.spot["U"] = 1.0                         # type: ignore[index]


def test_large_snapshot_builds_and_looks_up_quickly():
    """1e5 IVs: construction and a vector lookup stay well under a second (columnar books)."""
    import time

    n = 100_000
    ids = [f"I{i}" for i in range(n)]
    ivs = dict(zip(ids, np.linspace(0.1, 0.5, n).tolist()))
    t = time.perf_counter()
    s = MarketSnapshot(FRI, {"U": 100.0}, 0.01, implied_vol=ivs)
    out = s.iv_of(np.array(ids))
    elapsed = time.perf_counter() - t
    assert_close(out[[0, -1]], [0.1, 0.5], rtol=1e-15)
    assert elapsed < 1.0, f"{elapsed:.3f} s"
