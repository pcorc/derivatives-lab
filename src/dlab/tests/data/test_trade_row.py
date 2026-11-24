"""TradeRow (Phase 3 contract §1.5, consumed by the §9.4 events buckets).

``TradeRow(position_id, quantity, price, *, time, instrument_id, fees=0.0, link_id=None,
kind="trade")``: signed quantity (+ = buy, finite, != 0), price per unit of underlying (finite,
>= 0), fees in currency (finite, >= 0), a UTC instant, and kind "trade" only (assignment,
exercise and corporate actions are out of scope in Phase 3).
"""
from __future__ import annotations

import dataclasses
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from dlab.data import TradeRow
from dlab.data.schemas import TRADE_KINDS
from dlab.tests._helpers import assert_close

T = "2026-11-23T15:30:00Z"


def _trade(**over):
    kw = dict(position_id="F1|S1|C105", quantity=-4, price=3.25, time=T, instrument_id="C105")
    kw.update(over)
    return TradeRow(**kw)


def test_trade_row_fields_and_normalization():
    t = _trade(fees=1.5, link_id="roll-1")
    assert (t.position_id, t.instrument_id, t.link_id, t.kind) == ("F1|S1|C105", "C105",
                                                                   "roll-1", "trade")
    assert all(type(x) is float for x in (t.quantity, t.price, t.fees))
    assert_close([t.quantity, t.price, t.fees], [-4.0, 3.25, 1.5], rtol=1e-15)
    assert t.time == np.datetime64("2026-11-23T15:30:00", "us")
    assert t.time.dtype == np.dtype("datetime64[us]")
    d = _trade()
    assert_close(d.fees, 0.0, atol=1e-300)
    assert d.link_id is None and d.kind == "trade"
    est = timezone(timedelta(hours=-5))
    assert _trade(time=datetime(2026, 11, 23, 10, 30, tzinfo=est)).time == t.time


def test_trade_row_signature_and_immutability():
    assert [f.name for f in dataclasses.fields(TradeRow)] == [
        "position_id", "quantity", "price", "time", "instrument_id", "fees", "link_id", "kind"]
    TradeRow("p", 5, 1.2, time=T, instrument_id="X")
    with pytest.raises(TypeError):
        TradeRow("p", 5, 1.2, T, "X")                             # type: ignore[misc]
    t = _trade()
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.price = 1.0                                             # type: ignore[misc]
    assert not hasattr(t, "__dict__")


def test_zero_price_is_allowed():
    assert_close(_trade(price=0.0).price, 0.0, atol=1e-300)


@pytest.mark.parametrize("over, match", [
    (dict(quantity=0.0), "quantity"),
    (dict(quantity=np.nan), "quantity"),
    (dict(quantity=np.inf), "quantity"),
    (dict(quantity="5"), "quantity"),
    (dict(quantity=None), "quantity"),
    (dict(quantity=True), "quantity"),
    (dict(quantity=np.array([1.0, 2.0])), "quantity"),
    (dict(price=-0.01), "price"),
    (dict(price=np.nan), "price"),
    (dict(price=np.inf), "price"),
    (dict(price=None), "price"),
    (dict(fees=-1.0), "fees"),
    (dict(fees=np.nan), "fees"),
    (dict(fees=np.inf), "fees"),
    (dict(time="2026-11-23"), "time of day"),
    (dict(time=None), "time"),
    (dict(time=np.datetime64("NaT", "us")), "time"),
    (dict(position_id=""), "position_id"),
    (dict(position_id=None), "position_id"),
    (dict(position_id="<cash>"), "position_id"),
    (dict(instrument_id=None), "instrument_id"),
    (dict(instrument_id=" C105"), "instrument_id"),
    (dict(link_id=""), "link_id"),
    (dict(link_id=5), "link_id"),
    (dict(kind="bogus"), "kind"),
    (dict(kind=None), "kind"),
])
def test_trade_row_validation(over, match):
    with pytest.raises(ValueError, match=match):
        _trade(**over)


@pytest.mark.parametrize("kind", ["assignment", "exercise", "corporate_action"])
def test_non_trade_kinds_are_out_of_scope_in_phase_3(kind):
    assert kind in TRADE_KINDS
    with pytest.raises(ValueError, match="out of scope in Phase 3"):
        _trade(kind=kind)
