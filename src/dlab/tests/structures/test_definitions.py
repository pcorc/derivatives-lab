"""``dlab.structures.definitions``: legs, ticket terms, set structures, instants, the clock and the
result types (Phase 4 interface contract §2; gate G1).

Goldens come from integer-day arithmetic (364/365, 367/365, 60/365, 307/365), in-test closed forms
(ratio x L, K/L) and ``dlab.tests._p4_oracle`` constants; never from ``dlab.structures``.

Sources: contract §0.3 S1, S3, S4, S16, §0.5, §2.1-§2.5; SPEC_DEFINED_OUTCOME_STRUCTURES §2.1, §3.1,
§5.2, §5.4, §7 items 2, 5; specs/COMPONENT_CATALOG.md DO.C01; ERRATA DO-11, DO-22, DO-24 and the DO
reader flags (kw_only, three levels, Literal side, ACT/365 vs T = 1.0).
"""
from __future__ import annotations

import dataclasses
import datetime as dt
import math
import pickle
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.result import GreekVector
from dlab.structures import _schema as S
from dlab.structures.definitions import (
    BufferCapTerms,
    Clock,
    Leg,
    LegRow,
    MarkResult,
    RollResult,
    SetStructure,
    sleeve_value,
    structure_instant,
)
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close
from dlab.tests._p4_structures import assert_same_fields

UTC = dt.timezone.utc
TA, TB = O.TICKET_A, O.TICKET_B


def _us(text: str) -> np.datetime64:
    return np.datetime64(text, "us")


def ticket_a_terms(**kw) -> BufferCapTerms:
    args = dict(reference=TA["reference"], multiplier=TA["multiplier"], contracts=TA["contracts"],
                trade_date=TA["trade_date"], expiry=TA["expiry"])
    args.update(kw)
    return BufferCapTerms(**args)


def ticket_b_legs() -> tuple[Leg, ...]:
    return tuple(Leg(K, r, s) for K, r, s in zip(TB["strikes"], TB["rights"], TB["sides"]))


def ticket_b(**kw) -> SetStructure:
    args = dict(legs=ticket_b_legs(), reference=TB["reference"], multiplier=TB["multiplier"],
                contracts=TB["contracts"], trade_date=TB["trade_date"], expiry=TB["expiry"],
                strike_setting_level=TB["strike_setting_level"])
    args.update(kw)
    return SetStructure(**args)


# --------------------------------------------------------------------------------------------- #
# Leg
# --------------------------------------------------------------------------------------------- #
def test_leg_normalizes_and_is_a_value_type():
    leg = Leg(np.float64(7.39), "call", np.int64(1), role="deep")
    assert type(leg.strike) is float and type(leg.side) is int and leg.side == 1
    assert leg.role == "deep" and leg.right == "call"
    assert Leg(745.38, "put", -1) == Leg(745.38, "put", np.int32(-1))
    assert hash(Leg(745.38, "put", -1)) == hash(Leg(745.38, "put", -1))
    again = dataclasses.replace(leg)                        # round trip through replace
    assert again == leg and type(again.side) is int
    assert_close(dataclasses.replace(Leg(700.0, "put", -1), strike=665.25).strike, 665.25,
                 rtol=1e-15)
    with pytest.raises(dataclasses.FrozenInstanceError):
        leg.strike = 1.0                                    # type: ignore[misc]


@pytest.mark.parametrize("side", [True, False, np.bool_(True), 0, 2, -2, 1.0, -1.0, np.float64(1.0),
                                  "1", "BYO", None])
def test_leg_rejects_invalid_side_naming_the_field(side):
    with pytest.raises(ValueError, match="side"):
        Leg(745.38, "put", side)


@pytest.mark.parametrize("right", ["CALL", "c", "Put", "", None, 1])
def test_leg_rejects_invalid_right_naming_the_field(right):
    with pytest.raises(ValueError, match="right"):
        Leg(745.38, right, 1)


@pytest.mark.parametrize("strike", [True, np.bool_(False), 0.0, -1.0, math.inf, -math.inf, math.nan,
                                    "7.39", None, np.array([1.0, 2.0])])
def test_leg_rejects_invalid_strike_naming_the_field(strike):
    with pytest.raises(ValueError, match="strike"):
        Leg(strike, "call", 1)


def test_leg_role_must_carry_the_role_right_and_side():
    for role in S.LEG_ROLES:
        Leg(100.0, S.ROLE_RIGHT[role], S.ROLE_SIDE[role], role=role)
    with pytest.raises(ValueError, match="role"):
        Leg(100.0, "call", 1, role="plug")
    with pytest.raises(ValueError, match="right"):
        Leg(100.0, "put", 1, role="deep")
    with pytest.raises(ValueError, match="side"):
        Leg(100.0, "call", 1, role="cap")


# --------------------------------------------------------------------------------------------- #
# BufferCapTerms
# --------------------------------------------------------------------------------------------- #
def test_ticket_a_fixed_legs_in_dollars():
    legs = ticket_a_terms().fixed_legs()
    ref = TA["reference"]
    assert_close([leg.strike for leg in legs], [0.01 * ref, 1.00 * ref, 0.90 * ref], rtol=1e-12)
    assert_close([leg.strike for leg in legs], [7.4538, 745.38, 670.842], rtol=1e-12)
    assert [leg.role for leg in legs] == ["deep", "buffer_start", "buffer_end"]
    assert [leg.right for leg in legs] == ["call", "put", "put"]
    assert [leg.side for leg in legs] == [1, 1, -1]


def test_terms_levels_budget_and_value_semantics():
    t = ticket_a_terms()
    assert_close(t.level, TA["reference"], rtol=1e-15)
    assert t.strike_setting_level is None
    assert_close(t.budget, O.MOCK_BUDGET, rtol=1e-15)            # m ref (S1)
    tb = BufferCapTerms(reference=734.53, multiplier=0.9889, contracts=206,
                        trade_date="2026-05-19", expiry="2027-05-21",
                        strike_setting_level=739.17)
    assert_close(tb.level, 739.17, rtol=1e-15)
    assert_close(tb.budget, 0.9889 * 734.53, rtol=1e-15)        # budget on ref, not L (S1)
    assert_close([leg.strike for leg in tb.fixed_legs()], [7.3917, 739.17, 665.253], rtol=1e-12)
    assert ticket_a_terms() == ticket_a_terms()
    assert type(ticket_a_terms(contracts=np.int64(15997)).contracts) is int
    with pytest.raises(TypeError):
        BufferCapTerms(745.38, 0.9889, 1, "2026-07-17", "2027-07-16")    # kw_only (reader flag)


@pytest.mark.parametrize("field, value", [
    ("reference", 0.0), ("reference", -1.0), ("reference", math.nan), ("reference", math.inf),
    ("reference", True), ("reference", "745.38"), ("reference", None),
    ("multiplier", 0.0), ("multiplier", math.nan), ("multiplier", -math.inf),
    ("contracts", 0), ("contracts", -5), ("contracts", 1.5), ("contracts", 206.0),
    ("contracts", True),
    ("strike_setting_level", 0.0), ("strike_setting_level", math.nan),
    ("strike_setting_level", math.inf),
    ("term_years", 0.0), ("term_years", -1.0), ("term_years", math.nan),
    ("deep_ratio", 0.0), ("deep_ratio", -0.01), ("deep_ratio", 0.95), ("deep_ratio", math.nan),
    ("buffer_end", 1.0), ("buffer_end", 1.2), ("buffer_end", math.inf),
    ("buffer_start", 0.9), ("buffer_start", math.nan),
    ("sleeve_rate", math.nan), ("sleeve_rate", math.inf), ("sleeve_rate", True),
    ("expense_rate", -0.001), ("expense_rate", math.nan), ("expense_rate", None),
    ("underlying_id", " SPY"), ("underlying_id", ""), ("underlying_id", "<x>"),
    ("underlying_id", None), ("fund_id", "<no fund>"), ("structure_id", "a "),
])
def test_terms_reject_invalid_inputs_naming_the_field(field, value):
    with pytest.raises(ValueError, match=field):
        ticket_a_terms(**{field: value})


@pytest.mark.parametrize("trade, expiry", [
    ("2026-07-17", "2026-07-17"), ("2026-07-17", "2026-07-16"),
    ("2026-07-17T21:00Z", "2026-07-17"),                     # expiry 20:00 < trade 21:00
])
def test_terms_reject_expiry_not_after_trade(trade, expiry):
    with pytest.raises(ValueError, match="expiry"):
        ticket_a_terms(trade_date=trade, expiry=expiry)


@pytest.mark.parametrize("field, value", [("trade_date", "2026-07"), ("trade_date", None),
                                          ("expiry", 3.0), ("expiry", np.datetime64("NaT", "D")),
                                          ("expiry", "not a date")])
def test_terms_reject_invalid_dates_naming_the_field(field, value):
    with pytest.raises(ValueError, match=field):
        ticket_a_terms(**{field: value})


def test_bracket_strikes_default_terms_pass_and_bracket_must_exceed_buffer_start():
    """Regression for the revision-1 blocker: default terms (buffer_start = 1.00) with the default
    bracket pass; a bracket starting at buffer_start raises naming both."""
    t = ticket_a_terms()
    assert_close(t.buffer_start, 1.0, rtol=1e-15)
    lo, hi = t.bracket_strikes()
    assert_close([lo, hi], [1.01 * TA["reference"], 3.0 * TA["reference"]], rtol=1e-15)
    assert type(lo) is float and type(hi) is float
    lo, hi = t.bracket_strikes((1.0001, 10.0))
    assert_close([lo, hi], [1.0001 * TA["reference"], 10.0 * TA["reference"]], rtol=1e-15)
    with pytest.raises(ValueError) as exc:
        t.bracket_strikes((1.00, 3))
    assert "bracket[0]" in str(exc.value) and "buffer_start" in str(exc.value)
    lvl = BufferCapTerms(reference=734.53, multiplier=0.9889, contracts=206,
                         trade_date="2026-05-19", expiry="2027-05-21", strike_setting_level=739.17)
    assert_close(lvl.bracket_strikes(), [1.01 * 739.17, 3.0 * 739.17], rtol=1e-15)   # off L (S1)


@pytest.mark.parametrize("bracket", [(1.5, 1.2), (1.01, 1.01), (1.01, 10.5), (math.nan, 3.0),
                                     (1.01, math.inf), (1.01,), (1.01, 2.0, 3.0), "1.01,3",
                                     (True, 3.0)])
def test_bracket_strikes_reject_invalid_brackets(bracket):
    with pytest.raises(ValueError, match="bracket"):
        ticket_a_terms().bracket_strikes(bracket)


def test_term_clock_by_dates_and_override():
    """S3: T_term by dates is whole days / 365 (asserted against integer-day arithmetic, not
    against year_fraction); term_years overrides and is recorded."""
    T, clock = ticket_a_terms().term()
    assert clock == "dates" and type(T) is float
    assert_close(T, 364 / 365, rtol=1e-12)
    assert_close(T, 0.9972602740, rtol=1e-10)
    Tb, clock_b = ticket_b().term()
    assert clock_b == "dates"
    assert_close(Tb, 367 / 365, rtol=1e-12)
    assert_close(Tb, 1.0054794521, rtol=1e-10)
    for T, clock in (ticket_a_terms(term_years=1.0).term(), ticket_b(term_years=1.0).term()):
        assert clock == "term_years" and type(T) is float
        assert_close(T, 1.0, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# structure_instant (S4)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("x", ["2026-05-19", dt.date(2026, 5, 19), np.datetime64("2026-05-19"),
                               np.datetime64("2026-05-19", "D"),
                               np.array(np.datetime64("2026-05-19"))])
def test_structure_instant_dates_get_20_00_utc(x):
    v = structure_instant(x, "trade_date")
    assert isinstance(v, np.datetime64) and np.datetime_data(v.dtype)[0] == "us"
    assert v == _us("2026-05-19T20:00")


@pytest.mark.parametrize("x, expected", [
    ("2027-05-21T20:00:00Z", "2027-05-21T20:00"),
    ("2027-05-21T15:00:00-04:00", "2027-05-21T19:00"),
    ("2027-05-21T16:30", "2027-05-21T16:30"),                 # no suffix: already UTC
    (dt.datetime(2027, 5, 21, tzinfo=UTC), "2027-05-21T00:00"),     # midnight stays midnight
    (dt.datetime(2027, 5, 21), "2027-05-21T00:00"),                 # naive = UTC
    (dt.datetime(2027, 5, 21, 12, tzinfo=dt.timezone(dt.timedelta(hours=-5))),
     "2027-05-21T17:00"),
    (np.datetime64("2027-05-21T19:30"), "2027-05-21T19:30"),
    (np.datetime64("2027-05-21T00:00:00.000001"), "2027-05-21T00:00:00.000001"),
])
def test_structure_instant_instants_pass_unchanged(x, expected):
    v = structure_instant(x, "expiry")
    assert np.datetime_data(v.dtype)[0] == "us"
    assert v == _us(expected)


def test_midnight_utc_datetime_is_an_instant_and_its_tau_is_reported():
    """A midnight-UTC datetime is an instant (00:00), never moved to 20:00 by at_time: the term it
    implies is 367 days - 20 hours (reported, so the caller sees the 20 h difference)."""
    s = ticket_b(expiry=dt.datetime(2027, 5, 21, tzinfo=UTC))
    assert s.expiry_instant == _us("2027-05-21T00:00")
    T, clock = s.term()
    assert clock == "dates"
    assert_close(T, (367 - 20 / 24) / 365, rtol=1e-12)
    assert abs(T - 367 / 365) > 2e-3                               # 20 h = 2.28e-3 years


@pytest.mark.parametrize("x", [None, 3.0, True, 20260519, "2026-05", "May 19 2026", "",
                               np.datetime64("2026-05"), np.datetime64("2026"),
                               np.datetime64("NaT", "D"), np.datetime64("NaT", "us"), [2026, 5, 19],
                               np.array(["2026-05-19", "2026-05-20"])])
def test_structure_instant_rejects_non_dates_naming_the_argument(x):
    with pytest.raises(ValueError, match="valuation"):
        structure_instant(x, "valuation")


def test_terms_and_structure_expose_instants_and_accept_any_date_type():
    for expiry in ("2027-05-21", dt.date(2027, 5, 21), np.datetime64("2027-05-21"),
                   "2027-05-21T20:00:00Z"):
        s = ticket_b(expiry=expiry)
        assert s.expiry_instant == _us("2027-05-21T20:00")
        assert s.trade_instant == _us("2026-05-19T20:00")
        assert_close(s.term()[0], 367 / 365, rtol=1e-12)
    t = ticket_a_terms()
    assert t.trade_instant == _us("2026-07-17T20:00")
    assert t.expiry_instant == _us("2027-07-16T20:00")
    assert t.expiry_instant > t.trade_instant


# --------------------------------------------------------------------------------------------- #
# SetStructure (Ticket B)
# --------------------------------------------------------------------------------------------- #
def test_ticket_b_validates_ratios_and_caps():
    s = ticket_b()
    K = np.array(TB["strikes"])
    assert_close(s.strikes, K, rtol=1e-15)
    assert s.rights.tolist() == ["call", "put", "put", "call"]
    assert s.sides.tolist() == [1, 1, -1, -1]
    assert s.roles.tolist() == list(S.LEG_ROLES)
    for arr in (s.strikes, s.rights, s.sides, s.roles):
        assert arr.shape == (4,) and not arr.flags.writeable
    assert_close([s.level, s.reference], [739.17, 734.53], rtol=1e-15)
    assert_close(s.budget, 0.9889 * 734.53, rtol=1e-15)
    rat = s.ratios()
    assert isinstance(rat, MappingProxyType) and set(rat) == {"vs_level", "vs_reference"}
    assert not rat["vs_level"].flags.writeable
    assert_close(rat["vs_level"], K / 739.17, rtol=1e-15)
    assert_close(rat["vs_reference"], K / 734.53, rtol=1e-15)
    assert_close(rat["vs_level"], [0.009998, 1.000000, 0.899996, 1.170894], atol=1e-6)    # DO-11
    assert_close(rat["vs_reference"], [0.010061, 1.006317, 0.905681, 1.178291], atol=1e-6)
    assert_close(s.cap_vs_reference, O.TICKET_B_CAP_VS_REFERENCE, rtol=1e-13)
    assert_close(s.cap_vs_level, O.TICKET_B_CAP_VS_LEVEL, rtol=1e-13)
    assert_close([s.cap_vs_reference, s.cap_vs_level], [0.178291, 0.170894], atol=1e-6)
    assert f"{s.cap_vs_reference:.4%}" == "17.8291%" and f"{s.cap_vs_level:.4%}" == "17.0894%"
    assert type(s.cap_vs_level) is float


def test_ticket_b_fixed_strikes_round_trip_to_spec_ratios_off_L():
    """The three fixed strikes are 0.01 / 1.00 / 0.90 x 739.17 to the ticket's rounding (DO-11)."""
    s = ticket_b()
    for role, ratio in (("deep", 0.01), ("buffer_start", 1.00), ("buffer_end", 0.90)):
        assert abs(s.leg(role).strike - ratio * 739.17) <= 0.005, role
    assert abs(s.leg("deep").strike - 7.3917) <= 0.005
    assert abs(s.leg("buffer_end").strike - 665.253) <= 0.005


def test_set_structure_orders_legs_and_infers_roles():
    legs = ticket_b_legs()
    shuffled = (legs[3], legs[1], legs[0], legs[2])
    s = ticket_b(legs=list(shuffled))
    assert isinstance(s.legs, tuple) and [leg.role for leg in s.legs] == list(S.LEG_ROLES)
    assert_same_fields(s, ticket_b())                               # fields, not objects (§0.5)
    assert_close(s.leg("cap").strike, 865.49, rtol=1e-15)
    assert s.leg("buffer_end").side == -1
    with pytest.raises(ValueError, match="role"):
        s.leg("plug")
    with_roles = tuple(dataclasses.replace(leg, role=role) for leg, role in zip(legs, S.LEG_ROLES))
    assert_same_fields(ticket_b(legs=with_roles), s)
    assert_same_fields(pickle.loads(pickle.dumps(s)), s)


@pytest.mark.parametrize("legs", [
    # swapped side: the cap call bought (a second +1 call = a second deep leg)
    (Leg(7.39, "call", 1), Leg(739.17, "put", 1), Leg(665.25, "put", -1), Leg(865.49, "call", 1)),
    # out-of-order strikes: cap below buffer_start
    (Leg(7.39, "call", 1), Leg(739.17, "put", 1), Leg(665.25, "put", -1), Leg(700.0, "call", -1)),
    # buffer_end above buffer_start
    (Leg(7.39, "call", 1), Leg(665.25, "put", 1), Leg(739.17, "put", -1), Leg(865.49, "call", -1)),
    # deep above buffer_end
    (Leg(670.0, "call", 1), Leg(739.17, "put", 1), Leg(665.25, "put", -1), Leg(865.49, "call", -1)),
    # three legs
    (Leg(7.39, "call", 1), Leg(739.17, "put", 1), Leg(665.25, "put", -1)),
    # five legs
    (Leg(7.39, "call", 1), Leg(739.17, "put", 1), Leg(665.25, "put", -1), Leg(865.49, "call", -1),
     Leg(900.0, "call", -1)),
])
def test_set_structure_rejects_invalid_legs(legs):
    with pytest.raises(ValueError, match="leg"):
        ticket_b(legs=legs)


def test_set_structure_rejects_non_legs_and_bad_scalars():
    with pytest.raises(ValueError, match="legs"):
        ticket_b(legs=(7.39, 739.17, 665.25, 865.49))
    with pytest.raises(ValueError, match="legs"):
        ticket_b(legs=None)
    for field, value in (("reference", math.nan), ("multiplier", math.inf), ("contracts", 0),
                         ("strike_setting_level", -1.0), ("expense_rate", -0.1),
                         ("term_years", 0.0), ("sleeve_rate", math.nan)):
        with pytest.raises(ValueError, match=field):
            ticket_b(**{field: value})
    with pytest.raises(ValueError, match="expiry"):
        ticket_b(expiry="2026-05-19")


def test_from_terms_and_from_dollar_strikes():
    terms = ticket_a_terms(term_years=1.0, sleeve_rate=0.0, expense_rate=0.001, fund_id="XFA",
                           structure_id="FJUL")
    plug = O.T1["bs_skew"]["plug"]
    s = SetStructure.from_terms(terms, plug)
    assert_close(s.strikes, [0.01 * 745.38, 745.38, 0.9 * 745.38, plug], rtol=1e-15)
    for name in ("reference", "multiplier", "contracts", "trade_date", "expiry",
                 "strike_setting_level", "term_years", "sleeve_rate", "expense_rate",
                 "underlying_id", "fund_id", "structure_id"):
        assert getattr(s, name) == getattr(terms, name), name
    assert_close(s.cap_vs_level, O.T1["bs_skew"]["cap"], rtol=1e-12)
    with pytest.raises(ValueError, match="leg"):
        SetStructure.from_terms(terms, 700.0)                       # plug below K_a
    with pytest.raises(ValueError, match="strike"):
        SetStructure.from_terms(terms, math.nan)
    with pytest.raises(ValueError, match="terms"):
        SetStructure.from_terms("terms", plug)
    d = SetStructure.from_dollar_strikes(deep=7.39, buffer_start=739.17, buffer_end=665.25,
                                         cap=865.49, reference=734.53, multiplier=0.9889,
                                         contracts=206, trade_date="2026-05-19",
                                         expiry="2027-05-21", strike_setting_level=739.17)
    assert_same_fields(d, ticket_b())


# --------------------------------------------------------------------------------------------- #
# the clock (S3, §2.3)
# --------------------------------------------------------------------------------------------- #
def test_elapsed_and_remaining_at_by_integer_days():
    s = ticket_b()
    assert_close(s.elapsed("2026-07-18"), 60 / 365, rtol=1e-14)
    assert_close(s.remaining_at("2026-07-18"), 307 / 365, rtol=1e-14)
    assert_close(s.remaining_at(dt.date(2026, 7, 18)), 307 / 365, rtol=1e-14)
    assert type(s.remaining_at("2026-07-18")) is float          # not Book.tau_at's tuple
    assert_close(s.elapsed("2026-05-19"), 0.0, atol=1e-300)
    assert_close(s.remaining_at("2027-05-21"), 0.0, atol=1e-15)
    with pytest.raises(S.ClockError) as exc:
        s.elapsed("2026-05-18")
    assert exc.value.kind == "before_trade"
    assert exc.value.values["valuation"] == _us("2026-05-18T20:00")
    assert exc.value.values["trade_instant"] == _us("2026-05-19T20:00")
    with pytest.raises(S.ClockError) as exc:
        s.remaining_at("2027-05-22")
    assert exc.value.kind == "after_expiry"


def test_resolve_clock_f5_is_consistent():
    s = ticket_b()
    c = s.resolve_clock(307 / 365, valuation="2026-07-18")
    assert isinstance(c, Clock) and c.clock == "dates"
    assert_close([c.t_elapsed, c.T_remaining, c.T_term], [60 / 365, 307 / 365, 367 / 365],
                 rtol=1e-14)
    assert_close(c.T_remaining, 0.8410958904, rtol=1e-10)
    assert c.as_of == _us("2026-07-18T20:00") and c.valuation == _us("2026-07-18T20:00")
    assert all(type(x) is float for x in (c.t_elapsed, c.T_remaining, c.T_term))
    assert {"t_elapsed", "T_remaining", "T_term", "as_of"} <= set(c.units)


def test_resolve_clock_pricer_mismatch_raises():
    with pytest.raises(S.ClockError) as exc:
        ticket_b().resolve_clock(0.85, valuation="2026-07-18")
    e = exc.value
    assert e.kind == "mismatch" and e.clock == "dates"
    assert_close(e.values["pricer_T"], 0.85, rtol=1e-15)
    assert_close(e.values["T_remaining"], 307 / 365, rtol=1e-14)
    with pytest.raises(S.ClockError) as exc:
        ticket_b().resolve_clock(307 / 365 + 2e-12, valuation="2026-07-18")
    assert exc.value.kind == "mismatch"
    c = ticket_b().resolve_clock(307 / 365 + 5e-13, valuation="2026-07-18")    # inside 1e-12
    assert_close(c.T_remaining, 307 / 365, rtol=1e-14)


def test_resolve_clock_mock_term_years_at_trade_date():
    s = SetStructure.from_terms(ticket_a_terms(term_years=1.0), O.T1["bs_skew"]["plug"])
    c = s.resolve_clock(1.0, valuation=TA["trade_date"])
    assert c.clock == "term_years"
    assert_close(c.t_elapsed, 0.0, atol=1e-300)
    assert_close([c.T_remaining, c.T_term], [1.0, 1.0], rtol=1e-15)
    assert c.as_of == _us("2026-07-17T20:00")
    c0 = s.resolve_clock(1.0, t_elapsed=0.0)
    assert c0.as_of == _us("2026-07-17T20:00") and c0.valuation is None
    with pytest.raises(S.ClockError) as exc:                       # Ticket A by dates vs T = 1
        SetStructure.from_terms(ticket_a_terms(), 866.0).resolve_clock(1.0, t_elapsed=0.0)
    assert exc.value.kind == "mismatch" and exc.value.clock == "dates"


def test_t_elapsed_only_clock_stamps_trade_plus_t_not_the_trade_instant():
    """Revision-2 blocker regression: as_of = trade_instant + t (us-rounded), identical to the
    valuation path at whole days."""
    s = ticket_b()
    by_val = s.resolve_clock(307 / 365, valuation="2026-07-18")
    by_t = s.resolve_clock(307 / 365, t_elapsed=60 / 365)
    assert by_t.as_of == _us("2026-07-18T20:00") and by_t.as_of == by_val.as_of
    assert by_t.valuation is None and by_t.clock == by_val.clock
    for name in ("t_elapsed", "T_remaining", "T_term"):
        assert_close(getattr(by_t, name), getattr(by_val, name), rtol=1e-15, atol=1e-300)
    both = s.resolve_clock(307 / 365, valuation="2026-07-18", t_elapsed=60 / 365)
    assert both.as_of == by_val.as_of and both.valuation == by_val.valuation
    half = s.resolve_clock(306.5 / 365, t_elapsed=60.5 / 365)         # not a whole day
    assert half.as_of == _us("2026-07-19T08:00")
    yf_error = abs((half.as_of - s.trade_instant) / np.timedelta64(1, "us") / 86_400e6 / 365
                   - 60.5 / 365)
    assert yf_error <= 1.6e-14


def test_resolve_clock_before_trade_and_after_expiry():
    s = ticket_b()
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(1.0, valuation="2026-05-18")
    assert exc.value.kind == "before_trade"
    assert exc.value.values["valuation"] == _us("2026-05-18T20:00")
    assert exc.value.values["trade_instant"] == _us("2026-05-19T20:00")
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(0.0, valuation="2027-05-22")
    assert exc.value.kind == "after_expiry"
    assert exc.value.values["valuation"] == _us("2027-05-22T20:00")
    assert exc.value.values["expiry_instant"] == _us("2027-05-21T20:00")
    T_term = 367 / 365
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(0.0, t_elapsed=T_term + 1e-9)
    assert exc.value.kind == "after_expiry"
    assert_close(exc.value.values["T_term"], T_term, rtol=1e-14)
    assert exc.value.values["expiry_instant"] == _us("2027-05-21T20:00")
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(T_term, t_elapsed=-1e-9)
    assert exc.value.kind == "before_trade"


def test_resolve_clock_at_expiry_with_pricer_T_zero_is_consistent():
    s = ticket_b()
    c = s.resolve_clock(0.0, valuation="2027-05-21")
    assert_close(c.t_elapsed, c.T_term, rtol=1e-15)
    assert_close(c.T_remaining, 0.0, atol=1e-300)
    c2 = s.resolve_clock(0.0, t_elapsed=367 / 365)
    assert_close(c2.T_remaining, 0.0, atol=1e-300)
    assert c2.as_of == _us("2027-05-21T20:00")


def test_term_years_clock_one_end_rule_on_every_path_shared_mock():
    """Review R1-02 regression. On the term-years clock the term ends at trade_instant + T_term on
    every path (valuation, t_elapsed, remaining_at), as contract §2.3 states for remaining_at
    (raise only when elapsed > T_term + CLOCK_ATOL). The shared mock (term_years 1.0 on Ticket
    A's 364-day dates) used to accept t_elapsed = 1.0 (as_of 2027-07-17T20:00) but refuse the same
    instant as a valuation and in remaining_at. Integer days: 2026-07-17 -> 2027-07-17 is 365
    days, so t = 365/365 = T_term and T_remaining = 0; one day later t = 366/365 > T_term."""
    s = SetStructure.from_terms(ticket_a_terms(term_years=1.0), O.T1["bs_skew"]["plug"])
    assert s.expiry_instant == _us("2027-07-16T20:00")          # the dated expiry (364 days)
    assert_close(s.remaining_at("2027-07-16"), 1.0 - 364 / 365, rtol=1e-12)
    assert_close(s.remaining_at("2027-07-17"), 1.0 - 365 / 365, atol=1e-15)
    by_val = s.resolve_clock(0.0, valuation="2027-07-17")
    by_t = s.resolve_clock(0.0, t_elapsed=1.0)
    for c in (by_val, by_t):
        assert c.clock == "term_years"
        assert c.as_of == _us("2027-07-17T20:00")
        assert_close([c.t_elapsed, c.T_term], [365 / 365, 1.0], rtol=1e-15)
        assert_close(c.T_remaining, 0.0, atol=1e-15)
    assert by_val.valuation == _us("2027-07-17T20:00")
    with pytest.raises(S.ClockError) as exc:
        s.remaining_at("2027-07-18")
    assert exc.value.kind == "after_expiry"
    assert exc.value.clock == "term_years"
    assert_close(exc.value.values["elapsed"], 366 / 365, rtol=1e-14)
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(0.0, valuation="2027-07-18")
    assert exc.value.kind == "after_expiry"
    assert exc.value.clock == "term_years"
    assert exc.value.values["valuation"] == _us("2027-07-18T20:00")
    assert_close(exc.value.values["T_term"], 1.0, rtol=1e-15)
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(0.0, t_elapsed=366 / 365)
    assert exc.value.kind == "after_expiry"


def test_term_years_clock_shorter_than_the_dated_term_ends_first_on_every_path():
    """R1-02 companion: Ticket B with term_years 1.0 (dated term 367/365) ends at 2027-05-19T20:00
    (365 days after the trade), before the dated expiry, on all three paths."""
    s = ticket_b(term_years=1.0)
    assert_close(s.remaining_at("2027-05-19"), 1.0 - 365 / 365, atol=1e-15)
    by_val = s.resolve_clock(0.0, valuation="2027-05-19")
    by_t = s.resolve_clock(0.0, t_elapsed=1.0)
    assert by_val.as_of == by_t.as_of
    assert by_t.as_of == _us("2027-05-19T20:00")
    with pytest.raises(S.ClockError) as exc:
        s.remaining_at("2027-05-20")
    assert exc.value.kind == "after_expiry"
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(0.0, valuation="2027-05-20")
    assert exc.value.kind == "after_expiry"
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(0.0, t_elapsed=366 / 365)
    assert exc.value.kind == "after_expiry"


def test_resolve_clock_missing_conflict_and_invalid_inputs():
    s = ticket_b()
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(307 / 365)
    assert exc.value.kind == "missing"
    with pytest.raises(S.ClockError) as exc:
        s.resolve_clock(307 / 365, valuation="2026-07-18", t_elapsed=61 / 365)
    assert exc.value.kind == "conflict"
    for bad in (math.nan, math.inf, True, "0.1", np.array([0.1, 0.2])):
        with pytest.raises(S.ClockError) as exc:
            s.resolve_clock(307 / 365, t_elapsed=bad)
        assert exc.value.kind == "invalid"
    for bad in (math.nan, -0.1, True, None):
        with pytest.raises(S.ClockError) as exc:
            s.resolve_clock(bad, t_elapsed=60 / 365)
        assert exc.value.kind == "invalid"
    with pytest.raises(ValueError, match="valuation"):
        s.resolve_clock(307 / 365, valuation="2026-07")


def test_clock_is_a_validated_value_type():
    c = ticket_b().resolve_clock(307 / 365, valuation="2026-07-18")
    c2 = ticket_b().resolve_clock(307 / 365, valuation="2026-07-18")
    assert c == c2 and hash(c) == hash(c2)
    assert isinstance(c.units, MappingProxyType)
    with pytest.raises(ValueError, match="clock"):
        Clock(t_elapsed=0.0, T_remaining=1.0, T_term=1.0, as_of="2026-01-01T20:00", clock="x")
    with pytest.raises(ValueError, match="as_of"):
        Clock(t_elapsed=0.0, T_remaining=1.0, T_term=1.0, as_of="2026-01-01", clock="dates")
    with pytest.raises(ValueError, match="T_remaining"):
        Clock(t_elapsed=0.0, T_remaining=-1.0, T_term=1.0, as_of="2026-01-01T20:00",
              clock="dates")


def test_clock_enforces_the_relations_between_its_fields():
    """Review R1-03 regression: T_remaining = max(T_term - t_elapsed, 0) within CLOCK_ATOL,
    t_elapsed <= T_term + CLOCK_ATOL, and a given valuation is the as_of instant (the Clock
    field definitions; contract §2.3). Each used to construct silently."""
    at = "2026-01-01T20:00"
    with pytest.raises(ValueError, match=r"Clock\.T_remaining .* must equal"):
        Clock(t_elapsed=0.5, T_remaining=0.9, T_term=1.0, as_of=at, clock="dates")
    with pytest.raises(ValueError, match=r"Clock\.t_elapsed .* must not exceed T_term"):
        Clock(t_elapsed=2.0, T_remaining=0.0, T_term=1.0, as_of=at, clock="dates")
    with pytest.raises(ValueError, match=r"Clock\.T_remaining .* must equal"):
        Clock(t_elapsed=0.5, T_remaining=0.5 + 2e-12, T_term=1.0, as_of=at, clock="term_years")
    with pytest.raises(ValueError, match=r"Clock\.valuation .* must equal as_of"):
        Clock(t_elapsed=0.5, T_remaining=0.5, T_term=1.0, as_of=at,
              valuation="2026-01-02T20:00", clock="dates")
    ok = Clock(t_elapsed=0.5, T_remaining=0.5 + 5e-13, T_term=1.0, as_of=at, valuation=at,
               clock="dates")                                    # inside CLOCK_ATOL
    assert_close(ok.T_remaining, 0.5 + 5e-13, rtol=1e-15)           # stored as given
    end = Clock(t_elapsed=1.0 + 5e-13, T_remaining=0.0, T_term=1.0, as_of=at, clock="dates")
    assert_close(end.T_remaining, 0.0, atol=1e-300)


# --------------------------------------------------------------------------------------------- #
# result types (§2.5)
# --------------------------------------------------------------------------------------------- #
def _leg_rows(measure="Q", model_id="black_scholes"):
    s = ticket_b()
    rows = []
    for leg, price in zip(s.legs, O.F5_LEG_VALUES):
        rows.append(LegRow(role=leg.role, strike=leg.strike, right=leg.right, side=leg.side,
                           ratio_vs_level=leg.strike / s.level,
                           ratio_vs_reference=leg.strike / s.reference,
                           price=np.float64(price), vol_input=0.2, iv=None,
                           iv_code="ok", iv_engine_code="ok",
                           value_usd=leg.side * price * 206 * 100.0, measure=measure,
                           model_id=model_id, units={}))
    return tuple(rows)


def test_leg_row_normalizes_validates_and_is_eq_false():
    row = _leg_rows()[0]
    assert type(row.price) is float and type(row.side) is int
    assert isinstance(row.units, MappingProxyType)
    for key in ("strike", "price", "value_usd", "iv", "vol_input", "ratio_vs_level",
                "ratio_vs_reference"):
        assert key in row.units, key
    twin = _leg_rows()[0]
    assert row != twin and row == row                               # eq=False: identity
    with pytest.raises(ValueError, match="measure"):
        _leg_rows(measure="Q-model: heston")
    with pytest.raises(ValueError, match="role"):
        dataclasses.replace(row, role="plug")
    with pytest.raises(ValueError, match="iv"):
        dataclasses.replace(row, iv="0.2")
    assert_close(dataclasses.replace(row, iv=np.float64(0.55)).iv, 0.55, rtol=1e-15)


def _roll_result(**kw):
    terms = ticket_a_terms(term_years=1.0)
    s = SetStructure.from_terms(terms, O.T1["bs_skew"]["plug"])
    rows = []
    for leg in s.legs:
        rows.append(LegRow(role=leg.role, strike=leg.strike, right=leg.right, side=leg.side,
                           ratio_vs_level=1.0, ratio_vs_reference=1.0, price=1.0,
                           vol_input=0.16, iv=0.16, iv_code="ok", iv_engine_code="ok",
                           value_usd=1.0, measure="Q-model:heston", model_id="heston",
                           units={}))
    args = dict(terms=terms, structure=s, pricer=object(), plug_strike=np.float64(862.0),
                cap_vs_level=0.15, cap_vs_reference=0.15, required_credit=14.0,
                fixed_cost=751.0, budget=737.0, package_value=737.0, blotter=rows,
                greeks=GreekVector(delta=0.5, vega=-1.0, vega_kind="sqrt_v0"),
                dollar_greeks={"delta_dollars": np.float64(1.0), "vega": None},
                exposure=None, spot=745.38, r=0.042, q=0.0118, T=1.0, deep_leg_ok=np.bool_(True),
                pricer_name="heston", pricer_kind="model", measure="Q-model:heston",
                model_id="heston", vega_kind="sqrt_v0", vol_basis="model:heston:sqrt_v0",
                units={"plug_strike": "custom"}, diagnostics={"iterations": 9})
    args.update(kw)
    return RollResult(**args)


def test_roll_result_normalizes_and_fills_units():
    r = _roll_result()
    assert type(r.plug_strike) is float and r.deep_leg_ok is True
    assert isinstance(r.blotter, tuple) and len(r.blotter) == 4
    assert isinstance(r.units, MappingProxyType) and isinstance(r.diagnostics, MappingProxyType)
    assert r.units["plug_strike"] == "custom"                       # given entries win
    for key in ("cap_vs_level", "cap_vs_reference", "required_credit", "fixed_cost", "budget",
                "package_value", "spot", "r", "q", "T", "delta", "vega", "rho_b"):
        assert key in r.units, key
    assert "sqrt_v0" in r.units["vega"]                             # names the vega kind
    assert "sqrt_v0" in r.units["dollar_greeks.vega"]
    assert isinstance(r.dollar_greeks, MappingProxyType)
    assert type(r.dollar_greeks["delta_dollars"]) is float and math.isnan(r.dollar_greeks["vega"])
    assert r != _roll_result()
    for bad in (dict(measure="P"), dict(measure="Q-model:"), dict(pricer_kind="engine"),
                dict(vega_kind="sigma2"), dict(blotter=()), dict(terms="x"),
                dict(greeks={"delta": 1.0}), dict(cap_vs_level=math.inf)):
        with pytest.raises(ValueError):
            _roll_result(**bad)
    assert _roll_result(greeks=None, dollar_greeks=None).greeks is None


def _mark_result(**kw):
    s = ticket_b()
    args = dict(structure=s, valuation="2026-07-18", as_of="2026-07-18T20:00Z",
                T_years=307 / 365, t_elapsed=60 / 365, clock="dates", deep_leg_ok=True,
                blotter=_leg_rows(), package_value_share=741.5, options_nav_usd=15e6,
                sleeve_per_share=8.2, cash_sleeve_usd=169e3, fund_nav_per_ref_share=749.7,
                fund_nav_usd=15.4e6, sleeve_rate=0.042, sleeve_rate_source="pricing_rate",
                expense_rate=0.0, greeks=None, dollar_greeks=None, exposure=None,
                outcome={"cap_vs_level": np.float64(0.17), "T_remaining": 307 / 365},
                spot=745.38, r=0.042, q=0.0118, pricer_name="f5", pricer_kind="model",
                model_id="black_scholes", vega_kind="sigma", vol_basis="bs_iv",
                measures={"cash_sleeve_usd": ("traded",)}, units={}, diagnostics={})
    args.update(kw)
    return MarkResult(**args)


def test_mark_result_measures_default_per_contract_table():
    m = _mark_result()
    assert m.vol_move == "sticky_strike"
    assert m.valuation == _us("2026-07-18T20:00") and m.as_of == _us("2026-07-18T20:00")
    assert isinstance(m.measures, MappingProxyType) and not hasattr(m, "measure")
    assert m.measures["cash_sleeve_usd"] == ("traded",)
    assert m.measures["sleeve_per_share"] == ("traded",)
    assert m.measures["fund_nav_usd"] == ("Q", "traded")
    assert m.measures["fund_nav_per_ref_share"] == ("Q", "traded")
    assert m.measures["package_value_share"] == ("Q",)
    assert m.measures["options_nav_usd"] == ("Q",)
    assert not any("P" in labels for labels in m.measures.values())
    assert type(m.outcome["cap_vs_level"]) is float
    for key in ("T_years", "t_elapsed", "package_value_share", "options_nav_usd",
                "sleeve_per_share", "cash_sleeve_usd", "fund_nav_per_ref_share", "fund_nav_usd",
                "sleeve_rate", "expense_rate", "spot", "r", "q", "outcome.cap_vs_level",
                "outcome.T_remaining"):
        assert key in m.units, key
    for bad in (dict(measures={"cash_sleeve_usd": ("cash",)}),
                dict(measures={"no_such_field": ("Q",)}),
                dict(measures={"fund_nav_usd": "Q"}),
                dict(clock="calendar"), dict(sleeve_rate_source="curve"),
                dict(as_of="2026-07-18"), dict(T_years=math.nan), dict(vol_move="sticky_delta")):
        with pytest.raises(ValueError):
            _mark_result(**bad)
    assert _mark_result(valuation=None).valuation is None
    nan = _mark_result(package_value_share=math.nan, fund_nav_usd=np.float64(math.nan))
    assert math.isnan(nan.package_value_share) and type(nan.fund_nav_usd) is float   # L10
    for bad in (dict(package_value_share="741.5"), dict(options_nav_usd=None),
                dict(sleeve_per_share=math.nan), dict(spot=math.nan)):
        with pytest.raises(ValueError):
            _mark_result(**bad)


def test_sleeve_value_is_exported_from_definitions():
    assert_close(sleeve_value(reference=745.38, multiplier=0.9889, t=1.0, rate=0.042),
                 O.MOCK_SLEEVE_D7, rtol=1e-12)
