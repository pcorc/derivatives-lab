"""The cash sleeve (owner decision D7; Phase 4 interface contract S2, §2.3, §2.4; gate G1).

sleeve_t = (1 - m) ref exp((r_s - e) t) per reference share: r_s the structure's ``sleeve_rate`` or,
when that is None, the pricing rate of the call (recorded as the source); e the continuous expense
drag (>= 0); t in ACT/365F years. Goldens: ``dlab.tests._p4_oracle`` (``sleeve``,
``MOCK_SLEEVE_D7``, ``TICKET_B_SLEEVE_60D``, ``PLATEAUS``) and in-test closed forms.

Sources: contract §0.1 (D7; S0 := ref), §0.3 S2, §2.3, §2.4; SPEC_DEFINED_OUTCOME_STRUCTURES §3.3,
§7 item 4; ERRATA DO-04, DO-18 (sleeve accrual).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.structures.definitions import Leg, SetStructure, sleeve_value
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close

TB = O.TICKET_B


def ticket_b(**kw) -> SetStructure:
    legs = tuple(Leg(K, r, s) for K, r, s in zip(TB["strikes"], TB["rights"], TB["sides"]))
    args = dict(legs=legs,
                reference=TB["reference"], multiplier=TB["multiplier"], contracts=TB["contracts"],
                trade_date=TB["trade_date"], expiry=TB["expiry"],
                strike_setting_level=TB["strike_setting_level"])
    args.update(kw)
    return SetStructure(**args)


def test_mock_sleeve_accrues_at_the_pricing_rate():
    v = sleeve_value(reference=745.38, multiplier=0.9889, t=1.0, rate=0.042)
    assert type(v) is float
    assert_close(v, (1 - 0.9889) * 745.38 * math.exp(0.042), rtol=1e-12)
    assert_close(v, O.MOCK_SLEEVE_D7, rtol=1e-12)
    assert_close(v, 8.62861482, rtol=1e-9)
    static = sleeve_value(reference=745.38, multiplier=0.9889, t=1.0, rate=0.0)
    assert_close(static, O.MOCK_SLEEVE_STATIC, rtol=1e-12)              # DO-04's r_s = 0 case
    assert_close(sleeve_value(reference=745.38, multiplier=0.9889, t=0.0, rate=0.042),
                 O.MOCK_SLEEVE_STATIC, rtol=1e-15)                        # (1 - m) ref at t = 0


def test_ticket_b_sleeve_at_60_days():
    v = sleeve_value(reference=734.53, multiplier=0.9889, t=60 / 365, rate=0.042)
    assert_close(v, O.TICKET_B_SLEEVE_60D, rtol=1e-12)
    assert_close(v, 8.209769, atol=1e-6)
    s0 = sleeve_value(reference=734.53, multiplier=0.9889, t=60 / 365, rate=0.0)
    assert_close(s0, O.TICKET_B_SLEEVE_STATIC, rtol=1e-12)
    assert_close(s0, 8.153283, atol=1e-6)


def test_expense_rate_reduces_growth():
    for e in (0.0, 0.005, 0.042, 0.1):
        v = sleeve_value(reference=734.53, multiplier=0.9889, t=1.5, rate=0.042, expense_rate=e)
        assert_close(v, O.sleeve(734.53, 0.9889, 1.5, 0.042, e), rtol=1e-14)
        assert_close(v, (1 - 0.9889) * 734.53 * math.exp((0.042 - e) * 1.5), rtol=1e-14)
    a = sleeve_value(reference=734.53, multiplier=0.9889, t=1.0, rate=0.042, expense_rate=0.0)
    b = sleeve_value(reference=734.53, multiplier=0.9889, t=1.0, rate=0.042, expense_rate=0.01)
    assert b < a


def test_sleeve_value_r1_shapes():
    assert type(sleeve_value(reference=1.0, multiplier=0.5, t=np.float64(1.0), rate=0.0)) is float
    assert type(sleeve_value(reference=1.0, multiplier=0.5, t=np.array(1.0), rate=0.0)) is float
    one = sleeve_value(reference=1.0, multiplier=0.5, t=[1.0], rate=0.0)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    t = np.linspace(0.0, 1.0, 6).reshape(2, 3)
    grid = sleeve_value(reference=734.53, multiplier=0.9889, t=t, rate=0.042)
    assert grid.shape == (2, 3)
    assert_close(grid, O.sleeve(734.53, 0.9889, t, 0.042), rtol=1e-14)


@pytest.mark.parametrize("kw, name", [
    (dict(t=-1e-9), "t"), (dict(t=[0.1, -0.1]), "t"), (dict(t=math.nan), "t"),
    (dict(t=math.inf), "t"), (dict(t=True), "t"), (dict(t="1"), "t"), (dict(t=None), "t"),
    (dict(reference=0.0), "reference"), (dict(reference=math.nan), "reference"),
    (dict(multiplier=-0.1), "multiplier"), (dict(multiplier=math.inf), "multiplier"),
    (dict(rate=math.nan), "rate"), (dict(rate=True), "rate"), (dict(rate=None), "rate"),
    (dict(expense_rate=-0.01), "expense_rate"), (dict(expense_rate=math.nan), "expense_rate"),
])
def test_sleeve_value_rejects_invalid_inputs(kw, name):
    args = dict(reference=734.53, multiplier=0.9889, t=1.0, rate=0.042)
    args.update(kw)
    with pytest.raises(ValueError, match=name):
        sleeve_value(**args)


@pytest.mark.parametrize("t", [
    [True, 0.5], (0.5, np.bool_(False)), [[0.1, True]], [0.1, [0.2, False]],
    np.array([True, 0.5], dtype=object), [np.bool_(True)],
])
def test_sleeve_value_refuses_booleans_inside_t(t):
    """Review R1-04 regression: a bool inside a mixed sequence used to be read as 1.0 / 0.0 years
    ((1 - m) ref e^{0.042} = 8.50301382 for [True, 0.5]); the input policy refuses bools."""
    with pytest.raises(ValueError, match=r"^t must be real years >= 0, got a boolean"):
        sleeve_value(reference=734.53, multiplier=0.9889, t=t, rate=0.042)
    with pytest.raises(ValueError, match=r"^t must be real years >= 0, got a boolean"):
        ticket_b().sleeve_at(t, pricing_rate=0.042)


def test_sleeve_value_accepts_integer_and_float_years():
    """The R1-04 guard refuses bools only: integer years and numpy scalars stay valid."""
    v = sleeve_value(reference=734.53, multiplier=0.9889, t=[1, np.int64(0), 0.5], rate=0.042)
    assert_close(v, O.sleeve(734.53, 0.9889, np.array([1.0, 0.0, 0.5]), 0.042), rtol=1e-14)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, True, np.bool_(False), "0.042",
                                 np.array([0.042, 0.03])])
def test_sleeve_at_validates_pricing_rate_even_when_the_terms_rate_wins(bad):
    """Review R1-05 regression: with a ``sleeve_rate`` on the structure, an invalid pricing_rate
    used to be ignored silently ((8.17777957549, 0.03, 'terms') for NaN); invalid input raises
    even when unused (contract §0.2 D-inf)."""
    s = ticket_b(sleeve_rate=0.03)
    with pytest.raises(ValueError, match="pricing_rate"):
        s.sleeve_at(0.1, pricing_rate=bad)
    v, r_s, src = s.sleeve_at(0.1, pricing_rate=0.042)             # a valid rate: the terms win
    assert src == "terms"
    assert_close(r_s, 0.03, rtol=1e-15)
    assert_close(v, O.sleeve(734.53, 0.9889, 0.1, 0.03), rtol=1e-14)


def test_sleeve_at_rate_source():
    s = ticket_b()
    v, r_s, src = s.sleeve_at(60 / 365, pricing_rate=0.042)
    assert src == "pricing_rate"
    assert type(v) is float
    assert_close(r_s, 0.042, rtol=1e-15)
    assert_close(v, O.TICKET_B_SLEEVE_60D, rtol=1e-12)
    v0, r0, src0 = ticket_b(sleeve_rate=0.0).sleeve_at(60 / 365, pricing_rate=0.042)
    assert src0 == "terms"                                           # the terms win
    assert_close(r0, 0.0, atol=1e-300)
    assert_close(v0, O.TICKET_B_SLEEVE_STATIC, rtol=1e-12)
    v1, r1, src1 = ticket_b(sleeve_rate=0.03).sleeve_at(60 / 365)
    assert src1 == "terms"
    assert_close(r1, 0.03, rtol=1e-15)
    assert_close(v1, O.sleeve(734.53, 0.9889, 60 / 365, 0.03), rtol=1e-14)
    ve, _, _ = ticket_b(expense_rate=0.01).sleeve_at(60 / 365, pricing_rate=0.042)
    assert_close(ve, O.sleeve(734.53, 0.9889, 60 / 365, 0.042, 0.01), rtol=1e-14)
    with pytest.raises(ValueError, match="pricing_rate"):
        s.sleeve_at(60 / 365)
    with pytest.raises(ValueError, match="pricing_rate"):
        s.sleeve_at(60 / 365, pricing_rate=math.nan)
    with pytest.raises(ValueError, match="t"):
        s.sleeve_at(-0.1, pricing_rate=0.042)


def test_sleeve_at_term_matches_d7_plateau_sleeve():
    """sleeve_T over the full Ticket-B term (367/365) at r_s = r = 4.2% (ERRATA DO-04 under D7)."""
    s = ticket_b()
    T, _ = s.term()
    v, _, _ = s.sleeve_at(T, pricing_rate=0.042)
    assert_close(v, O.PLATEAUS[("ticket_b", 0.042)]["sleeve_T"], rtol=1e-12)
    assert_close(v, 8.50497091, rtol=1e-9)
    v0, _, _ = ticket_b(sleeve_rate=0.0).sleeve_at(T)
    assert_close(v0, O.PLATEAUS[("ticket_b", 0.0)]["sleeve_T"], rtol=1e-12)
