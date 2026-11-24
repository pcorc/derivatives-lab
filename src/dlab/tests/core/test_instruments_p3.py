"""Phase 3 instrument layer: Option ids / expiry_at / tau_at / at / revalue, Equity, Instrument.

Contract §1.1-§1.3 (catalog GP.C04; ERRATA GP stale-claims table: the multiplier already exists;
GP reader flag on right / expiry conventions: dlab keeps "call"/"put" and a year-fraction expiry,
the instant lives in the new keyword-only ``expiry_at``). Golden prices come from the independent
oracle ``dlab.tests._p3_oracle`` (Black-Scholes) and an in-test Merton (1976) series built on it;
the Heston and Monte Carlo cases are routing identities against ``dlab.price``.
"""
from __future__ import annotations

import dataclasses
import math
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest
from scipy.stats import poisson

import dlab
import dlab.core
from dlab.core import Equity, Instrument, Market, MarketSnapshot, Option, Position
from dlab.core.instruments import INSTRUMENT_TYPES
from dlab.core.result import GREEK_FIELDS, GreekVector, PricingResult
from dlab.tests import _p3_oracle as orc
from dlab.tests._helpers import assert_close

FRI = "2026-11-20T21:00:00Z"
EXPIRY = "2027-02-19T21:00:00Z"            # 91 calendar days after FRI
TAU = 91.0 / 365.0
S0, R, Q, BORROW = 100.0, 0.05, 0.02, 0.01
HESTON = dict(kappa=2.0, theta=0.04, xi=0.3, rho=-0.7, v0=0.04)
MERTON = dict(lam=0.5, mu_j=-0.1, delta=0.15)


def _snap(**over):
    kw = dict(as_of=FRI, spot={"U": S0}, rate=R, div_yield={"U": Q}, borrow={"U": BORROW},
              implied_vol={"C105": 0.22, "P95": 0.25}, option_mark={"C105": 4.0})
    kw.update(over)
    return MarketSnapshot(**kw)


def _call(**over):
    kw = dict(right="call", strike=105.0, expiry=np.nan, instrument_id="C105", underlying_id="U",
              expiry_at=EXPIRY)
    kw.update(over)
    return Option(**kw)


# =============================================================================== Option fields
def test_legacy_positional_construction_is_unchanged():
    o = Option("put", 95.0, 0.5, "american", 10.0)
    assert (o.right, o.style) == ("put", "american")
    assert_close([o.strike, o.expiry, o.multiplier], [95.0, 0.5, 10.0], rtol=1e-15)
    assert o.instrument_id is None and o.underlying_id is None and o.expiry_at is None
    assert [f.name for f in dataclasses.fields(Option)][:5] == [
        "right", "strike", "expiry", "style", "multiplier"]


def test_new_fields_are_keyword_only_and_the_dataclass_stays_frozen_with_slots():
    with pytest.raises(TypeError):
        Option("call", 100.0, 0.5, "european", 100.0, "C100")    # type: ignore[misc]
    o = _call()
    assert {"instrument_id", "underlying_id", "expiry_at"} <= set(Option.__slots__)
    assert not hasattr(o, "__dict__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        o.instrument_id = "X"                                     # type: ignore[misc]


@pytest.mark.parametrize("field", ["instrument_id", "underlying_id"])
@pytest.mark.parametrize("bad", ["", " C105", "C105 ", "\tX", "<cash>", "<unstructured>", 5,
                                 b"C105", ["C105"]])
def test_option_ids_follow_the_id_rules(field, bad):
    with pytest.raises(ValueError, match=rf"^invalid Option: {field}"):
        Option("call", 100.0, 0.5, **{field: bad})


def test_option_ids_accept_inner_spaces_and_punctuation():
    o = Option("call", 100.0, 0.5, instrument_id="SPY 2027-02-19 C105", underlying_id="SPY")
    assert o.instrument_id == "SPY 2027-02-19 C105" and o.underlying_id == "SPY"


@pytest.mark.parametrize("value", [
    "2027-02-19T21:00:00Z",
    "2027-02-19T16:00:00-05:00",
    "2027-02-19 21:00Z",
    datetime(2027, 2, 19, 16, 0, tzinfo=timezone(timedelta(hours=-5))),
    datetime(2027, 2, 19, 21, 0),                         # naive = UTC
    np.datetime64("2027-02-19T21", "h"),
    np.datetime64("2027-02-19T21:00:00", "s"),
    np.datetime64("2027-02-19T21:00:00.000000000", "ns"),
    np.array(np.datetime64("2027-02-19T21:00", "m")),     # 0-d array
])
def test_expiry_at_is_stored_as_a_utc_microsecond_instant(value):
    o = Option("call", 105.0, 0.25, expiry_at=value)
    assert isinstance(o.expiry_at, np.datetime64)
    assert o.expiry_at.dtype == np.dtype("datetime64[us]")
    assert o.expiry_at == np.datetime64("2027-02-19T21:00:00", "us")


@pytest.mark.parametrize("value", ["2027-02-19", date(2027, 2, 19), np.datetime64("2027-02-19"),
                                   np.datetime64("2027-02", "M")])
def test_date_only_expiry_at_raises(value):
    with pytest.raises(ValueError, match=r"invalid Option: expiry_at must include a time of day "
                                         r"\(UTC\)"):
        Option("call", 105.0, 0.25, expiry_at=value)


@pytest.mark.parametrize("value", [np.datetime64("NaT", "us"), "NaT", 1.5, "tomorrow", [EXPIRY]])
def test_bad_expiry_at_raises_naming_the_field(value):
    with pytest.raises(ValueError, match="invalid Option: expiry_at"):
        Option("call", 105.0, 0.25, expiry_at=value)


def test_option_replace_keeps_and_revalidates_the_new_fields():
    o = _call()
    r = dataclasses.replace(o, expiry=0.1)
    assert (r.instrument_id, r.underlying_id, r.expiry_at) == (o.instrument_id, o.underlying_id,
                                                              o.expiry_at)
    with pytest.raises(ValueError, match="instrument_id"):
        dataclasses.replace(o, instrument_id="<cash>")


# =============================================================================== tau_at / at
def test_tau_at_is_act365f_from_as_of_to_expiry_at():
    o = _call()
    tau = o.tau_at(FRI)
    assert type(tau) is float
    assert_close(tau, TAU, rtol=1e-15)
    assert_close(o.tau_at("2027-02-19T09:00:00Z"), 0.5 / 365.0, rtol=1e-12)
    assert_close(o.tau_at(np.datetime64("2027-02-20T21:00:00", "us")), -1.0 / 365.0, rtol=1e-12)
    assert_close(o.tau_at(EXPIRY) + 1.0, 1.0, rtol=1e-15)       # exactly at the expiry instant


def test_tau_at_needs_expiry_at_and_a_time_of_day():
    with pytest.raises(ValueError, match="expiry_at"):
        Option("call", 105.0, 0.25).tau_at(FRI)
    with pytest.raises(ValueError, match="time of day"):
        _call().tau_at("2026-11-20")


def test_at_rolls_expiry_to_tau_and_refuses_expired_options():
    o = _call()
    a = o.at(FRI)
    assert isinstance(a, Option)
    assert_close(a.expiry, TAU, rtol=1e-15)
    assert (a.right, a.instrument_id, a.underlying_id, a.expiry_at) == (
        o.right, o.instrument_id, o.underlying_id, o.expiry_at)
    assert_close(o.at(EXPIRY).expiry + 1.0, 1.0, rtol=1e-15)     # tau = 0 is allowed (payoff)
    with pytest.raises(ValueError, match="expired before as_of"):
        o.at("2027-02-19T21:00:01Z")


# =============================================================================== Option.revalue
def test_revalue_black_scholes_matches_the_oracle_and_records_the_tau_source():
    res = _call().revalue(_snap(), greeks=True)
    assert isinstance(res, PricingResult)
    q = Q + BORROW
    assert_close(res.price, orc.price(S0, 105.0, TAU, R, 0.22, q, "call"), rtol=1e-12)
    assert_close(res.greeks.delta, orc.delta(S0, 105.0, TAU, R, 0.22, q, "call"), rtol=1e-12)
    assert_close(res.greeks.theta, orc.theta(S0, 105.0, TAU, R, 0.22, q, "call"), rtol=1e-11)
    assert res.diagnostics["tau_source"] == "expiry_at"
    assert res.diagnostics["instrument_id"] == "C105"
    assert res.measure == "Q"
    assert type(res.price) is float


def test_revalue_without_expiry_at_uses_option_expiry():
    o = Option("put", 95.0, 0.5, instrument_id="P95", underlying_id="U")
    res = o.revalue(_snap())
    assert_close(res.price, orc.price(S0, 95.0, 0.5, R, 0.25, Q + BORROW, "put"), rtol=1e-12)
    assert res.diagnostics["tau_source"] == "option.expiry"
    assert res.greeks is None


@pytest.mark.parametrize("missing", ["instrument_id", "underlying_id"])
def test_revalue_requires_both_ids(missing):
    o = dataclasses.replace(_call(), **{missing: None})
    with pytest.raises(ValueError, match=missing):
        o.revalue(_snap())


def test_revalue_missing_iv_raises_naming_the_instrument():
    with pytest.raises(ValueError, match="C105"):
        _call().revalue(_snap(implied_vol={"P95": 0.25}))


def test_revalue_iv_zero_prices_the_sigma_zero_limit():
    o = _call(strike=90.0)
    res = o.revalue(_snap(implied_vol={"C105": 0.0}))
    want = orc.price(S0, 90.0, TAU, R, 0.0, Q + BORROW, "call")
    assert want > 5.0
    assert_close(res.price, want, rtol=1e-14)


def test_revalue_after_expiry_raises():
    with pytest.raises(ValueError, match="expired"):
        _call().revalue(_snap(as_of="2027-02-20T21:00:00Z"))


def test_revalue_at_the_expiry_instant_prices_the_payoff():
    res = _call(strike=90.0).revalue(_snap(as_of=EXPIRY))
    assert_close(res.price, 10.0, rtol=1e-14)


def _merton_series(S, K, T, r, sigma, q, lam, mu_j, delta, right):
    """Independent Merton (1976) series on the oracle BS price (eq. 19, model docstring form)."""
    m = math.exp(mu_j + 0.5 * delta * delta)
    lam_p = lam * m
    k = np.arange(0, 80)
    w = poisson.pmf(k, lam_p * T)
    sig_k = np.sqrt(sigma * sigma + k * delta * delta / T)
    r_k = r - lam * (m - 1.0) + k * math.log(m) / T
    return float(np.sum(w * np.asarray(orc.price(S, K, T, r_k, sig_k, q, right))))


def test_revalue_merton_takes_sigma_from_params_never_from_the_snapshot():
    o = _call()
    want = _merton_series(S0, 105.0, TAU, R, 0.18, Q + BORROW, right="call", **MERTON)
    for snap in (_snap(), _snap(implied_vol={"C105": 0.9}), _snap(implied_vol={})):
        res = o.revalue(snap, model="merton", sigma=0.18, **MERTON)
        assert_close(res.price, want, rtol=1e-10, label="merton vs independent series")
        assert res.measure == "Q-model:merton"
    with pytest.raises(ValueError, match="sigma"):
        o.revalue(_snap(), model="merton", **MERTON)
    for bad in (-0.1, np.nan, np.inf, None, "0.2"):
        with pytest.raises(ValueError, match="sigma"):
            o.revalue(_snap(), model="merton", sigma=bad, **MERTON)


def test_revalue_heston_keeps_v0_in_params_and_ignores_the_snapshot_iv():
    o = _call()
    want = dlab.price(o.at(FRI), Market(S0, R, Q + BORROW), model="heston", **HESTON).price
    prices = [o.revalue(snap, model="heston", **HESTON).price
              for snap in (_snap(), _snap(implied_vol={"C105": 0.9}), _snap(implied_vol={}))]
    assert_close(prices, [want] * 3, rtol=1e-14, label="heston routing")
    assert o.revalue(_snap(), model="heston", **HESTON).measure == "Q-model:heston"
    with pytest.raises(ValueError, match="sigma"):
        o.revalue(_snap(), model="heston", sigma=0.2, **HESTON)


@pytest.mark.parametrize("model", ["black_scholes", "binomial", "finite_difference",
                                   "monte_carlo"])
def test_revalue_refuses_a_sigma_param_on_snapshot_iv_models(model):
    with pytest.raises(ValueError, match="sigma"):
        _call().revalue(_snap(), model=model, sigma=0.3)


def test_revalue_routes_american_style_and_passes_model_params():
    o = Option("put", 95.0, np.nan, "american", instrument_id="P95", underlying_id="U",
               expiry_at=EXPIRY)
    got = o.revalue(_snap(), model="binomial", steps=201)
    want = dlab.price(o.at(FRI), Market(S0, R, Q + BORROW, sigma=0.25), model="binomial",
                      steps=201)
    assert_close(got.price, want.price, rtol=1e-14)
    assert got.price > orc.price(S0, 95.0, TAU, R, 0.25, Q + BORROW, "put")   # early exercise
    with pytest.raises(ValueError, match="European"):
        o.revalue(_snap())                                        # black_scholes is European-only


def test_revalue_monte_carlo_is_seeded_and_reproducible():
    o = _call()
    a = o.revalue(_snap(), model="monte_carlo", n_paths=20_000, seed=7)
    b = o.revalue(_snap(), model="monte_carlo", n_paths=20_000, seed=7)
    assert_close(a.price, b.price, rtol=1e-15)
    assert a.stderr is not None and a.stderr > 0


@pytest.mark.parametrize("model", ["bogus", lambda *a, **k: 1.0, None])
def test_revalue_rejects_unknown_models(model):
    with pytest.raises(ValueError, match="model"):
        _call().revalue(_snap(), model=model)


def test_revalue_needs_a_market_snapshot():
    with pytest.raises(ValueError, match="MarketSnapshot"):
        _call().revalue(Market(S0, R, sigma=0.2))


# =============================================================================== Equity
def test_equity_fields_key_and_validation():
    e = Equity("SPY")
    assert (e.underlying_id, e.instrument_id, e.key) == ("SPY", None, "SPY")
    assert_close(e.multiplier, 1.0, rtol=1e-15)
    e2 = Equity("SPY", instrument_id="SPY.US", multiplier=10)
    assert e2.key == "SPY.US" and type(e2.multiplier) is float
    with pytest.raises(TypeError):
        Equity("SPY", "SPY.US")                                   # type: ignore[misc]
    with pytest.raises(dataclasses.FrozenInstanceError):
        e.multiplier = 2.0                                        # type: ignore[misc]
    assert not hasattr(e, "__dict__")


@pytest.mark.parametrize("kw, match", [
    (dict(underlying_id=""), "underlying_id"),
    (dict(underlying_id=None), "underlying_id"),
    (dict(underlying_id=" SPY"), "underlying_id"),
    (dict(underlying_id="<cash>"), "underlying_id"),
    (dict(underlying_id="SPY", instrument_id=""), "instrument_id"),
    (dict(underlying_id="SPY", instrument_id="<no fund>"), "instrument_id"),
    (dict(underlying_id="SPY", multiplier=0.0), "multiplier"),
    (dict(underlying_id="SPY", multiplier=-1.0), "multiplier"),
    (dict(underlying_id="SPY", multiplier=np.inf), "multiplier"),
    (dict(underlying_id="SPY", multiplier=np.nan), "multiplier"),
    (dict(underlying_id="SPY", multiplier=True), "multiplier"),
    (dict(underlying_id="SPY", multiplier="1"), "multiplier"),
    (dict(underlying_id="SPY", multiplier=None), "multiplier"),
])
def test_equity_rejects_bad_fields(kw, match):
    with pytest.raises(ValueError, match=match):
        Equity(**kw)


def test_equity_revalue_is_spot_with_identity_greeks_labelled_traded():
    res = Equity("U").revalue(_snap(), greeks=True)
    assert_close(res.price, S0, rtol=1e-15)
    assert type(res.price) is float
    assert (res.measure, res.model_id, res.stderr) == ("traded", "equity", None)
    g = res.greeks
    assert isinstance(g, GreekVector)
    for f in GREEK_FIELDS:
        assert getattr(g, f) is not None, f                       # real zeros, never None
    assert_close(g.delta, 1.0, rtol=1e-15)
    assert_close([getattr(g, f) for f in GREEK_FIELDS if f != "delta"] + [g.extras["rho_b"]],
                 0.0, atol=1e-300)
    # a fresh vector per call: mutating one result never leaks into the next
    g.delta = 99.0
    g.extras["rho_b"] = 5.0
    g2 = Equity("U").revalue(_snap(), greeks=True).greeks
    assert_close([g2.delta, g2.extras["rho_b"]], [1.0, 0.0], rtol=1e-15, atol=1e-300)
    assert Equity("U").revalue(_snap()).greeks is None
    assert Equity("U").revalue(_snap(), model="equity").measure == "traded"


def test_equity_revalue_rejects_models_and_params():
    with pytest.raises(ValueError, match="model"):
        Equity("U").revalue(_snap(), model="black_scholes")
    with pytest.raises(ValueError, match="steps"):
        Equity("U").revalue(_snap(), steps=10)
    with pytest.raises(ValueError, match="MarketSnapshot"):
        Equity("U").revalue({"U": 100.0})


def test_equity_revalue_nan_spot_propagates_and_missing_spot_raises():
    assert math.isnan(Equity("U").revalue(_snap(spot={"U": np.nan})).price)
    with pytest.raises(ValueError, match="ZZZ"):
        Equity("ZZZ").revalue(_snap())


def test_equity_pnl_is_exposure_times_spot_move():
    """SPEC_GREEK_PNL §3.9: equity P&L over a period is exactly E * dS (dividends via cash only)."""
    e, n = Equity("U", multiplier=1.0), 300.0
    v0 = e.revalue(_snap()).price
    v1 = e.revalue(_snap(as_of="2026-11-23T21:00:00Z", spot={"U": 101.7})).price
    assert_close(n * e.multiplier * (v1 - v0), n * 1.7, rtol=1e-12)


# =============================================================================== protocol / exports
def test_instrument_protocol_is_runtime_checkable():
    assert isinstance(_call(), Instrument)
    assert isinstance(Equity("U"), Instrument)
    assert not isinstance(Market(S0, R), Instrument)
    assert not isinstance("C105", Instrument)
    assert INSTRUMENT_TYPES == (Option, Equity)


def test_core_exports_the_phase3_types():
    for name in ("Equity", "Instrument", "MarketSnapshot"):
        assert hasattr(dlab.core, name) and name in dlab.core.__all__, name
    assert dlab.core.MarketSnapshot is MarketSnapshot


def test_position_is_unchanged_and_accepts_equity():
    """L6: Position(quantity, instrument=None) gains no ids; ids live on BookRow and Book."""
    assert [f.name for f in dataclasses.fields(Position)] == ["quantity", "instrument"]
    assert Position(5.0).instrument is None
    assert isinstance(Position(3.0, Equity("U")).instrument, Equity)
    assert isinstance(Position(-2.0, _call()).instrument, Option)
