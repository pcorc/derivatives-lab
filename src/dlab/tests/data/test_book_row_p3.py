"""Phase 3 BookRow widening (contract §1.5; catalog GP.C04; plan §2.4; L6).

BookRow gains the trailing keyword ``position_id``; ``instrument`` may be an Option, an Equity or
None (shares); ids on the instrument must agree with the row's; ids starting with "<" are reserved
for the sentinels "<unstructured>", "<no fund>" and "<cash>"; ``resolved_instrument()`` always
returns an Option or Equity carrying the row's ids; ``resolved_position_id`` is
``position_id`` or "fund|structure|instrument".
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dlab.core import Equity, Option, Position
from dlab.data import BookRow
from dlab.tests._helpers import assert_close

ASOF = "2026-11-20T21:00:00Z"
EXP_AT = "2027-02-19T21:00:00Z"
KW = dict(instrument_id="C105", underlying_id="U", as_of=ASOF)


def _opt(**over):
    kw = dict(right="call", strike=105.0, expiry=0.25)
    kw.update(over)
    return Option(**kw)


def test_signature_adds_one_trailing_keyword_field():
    names = [f.name for f in dataclasses.fields(BookRow)]
    assert names[-1] == "position_id"
    assert names[:-1] == ["instrument", "quantity", "instrument_id", "underlying_id", "as_of",
                          "multiplier", "fund_id", "structure_id", "beta_u", "beta_source",
                          "beta_measure"]
    row = BookRow(_opt(), 2.0, **KW)
    assert row.position_id is None
    with pytest.raises(TypeError):
        BookRow(_opt(), 2.0, "C105", "U", ASOF)                   # type: ignore[misc]


# ------------------------------------------------------------------------------ equity rows
def test_equity_row_takes_its_multiplier_from_the_equity():
    row = BookRow(Equity("U"), 300.0, instrument_id="U", underlying_id="U", as_of=ASOF)
    assert isinstance(row.instrument, Equity)
    assert_close([row.multiplier, row.units], [1.0, 300.0], rtol=1e-15)
    row10 = BookRow(Equity("U", multiplier=10.0), 3.0, instrument_id="U", underlying_id="U",
                    as_of=ASOF, multiplier=10.0)
    assert_close(row10.units, 30.0, rtol=1e-15)


def test_equity_row_conflicts_raise():
    kw = dict(instrument_id="U.US", underlying_id="U", as_of=ASOF)
    with pytest.raises(ValueError, match="multiplier"):
        BookRow(Equity("U"), 1.0, multiplier=100.0, **kw)
    with pytest.raises(ValueError, match="conflicts"):
        BookRow(Equity("V"), 1.0, **kw)
    with pytest.raises(ValueError, match="conflicts"):
        BookRow(Equity("U", instrument_id="OTHER"), 1.0, **kw)
    ok = BookRow(Equity("U", instrument_id="U.US"), 1.0, **kw)
    assert ok.instrument.key == "U.US"


# ------------------------------------------------------------------------------ option rows
def test_option_ids_must_agree_with_the_row():
    BookRow(_opt(instrument_id="C105", underlying_id="U"), 1.0, **KW)
    with pytest.raises(ValueError, match="instrument_id.*conflicts"):
        BookRow(_opt(instrument_id="C110"), 1.0, **KW)
    with pytest.raises(ValueError, match="underlying_id.*conflicts"):
        BookRow(_opt(underlying_id="V"), 1.0, **KW)


@pytest.mark.parametrize("field", ["position_id", "instrument_id", "underlying_id", "fund_id",
                                   "structure_id"])
@pytest.mark.parametrize("sentinel", ["<unstructured>", "<no fund>", "<cash>", "<x"])
def test_ids_starting_with_angle_bracket_are_reserved(field, sentinel):
    kw = dict(KW)
    kw[field] = sentinel
    with pytest.raises(ValueError, match=field):
        BookRow(None, 1.0, **kw)


@pytest.mark.parametrize("field", ["position_id", "instrument_id", "underlying_id", "fund_id",
                                   "structure_id"])
@pytest.mark.parametrize("bad", ["", " X", "X ", 5])
def test_ids_follow_the_core_id_rules(field, bad):
    """Behaviour change (Phase 3): surrounding whitespace is refused like on Option / Equity ids,
    so ``resolved_instrument()`` can never fail on a row that constructed."""
    kw = dict(KW)
    kw[field] = bad
    with pytest.raises(ValueError, match=field):
        BookRow(None, 1.0, **kw)


@pytest.mark.parametrize("inst", ["SPY", Position(1.0), 3.0, (_opt(),)])
def test_other_instrument_types_raise_instrument_must_be(inst):
    with pytest.raises(ValueError, match=r"^instrument must be"):
        BookRow(inst, 1.0, **KW)


# ------------------------------------------------------------------------------ resolution
def test_resolved_instrument_for_shares_is_an_equity_with_the_row_ids():
    row = BookRow(None, 250.0, instrument_id="SPY.US", underlying_id="SPY", as_of=ASOF,
                  multiplier=1.0)
    inst = row.resolved_instrument()
    assert isinstance(inst, Equity)
    assert (inst.underlying_id, inst.instrument_id, inst.key) == ("SPY", "SPY.US", "SPY.US")
    assert_close(inst.multiplier, 1.0, rtol=1e-15)
    row10 = BookRow(None, 2.0, instrument_id="X", underlying_id="X", as_of=ASOF, multiplier=10.0)
    assert_close(row10.resolved_instrument().multiplier, 10.0, rtol=1e-15)


def test_resolved_instrument_for_an_option_fills_missing_ids_only():
    o = _opt(expiry=np.nan, expiry_at=EXP_AT, style="american", multiplier=10.0)
    row = BookRow(o, -3.0, **KW)
    r = row.resolved_instrument()
    assert isinstance(r, Option)
    assert (r.instrument_id, r.underlying_id) == ("C105", "U")
    assert (r.right, r.style, r.expiry_at) == (o.right, o.style, o.expiry_at)
    assert_close([r.strike, r.multiplier], [105.0, 10.0], rtol=1e-15)
    assert row.instrument.instrument_id is None                  # the row keeps what was given
    ref = dataclasses.replace(o, instrument_id="C105", underlying_id="U")   # full re-validation
    for f in ("right", "style", "instrument_id", "underlying_id", "expiry_at"):
        assert getattr(r, f) == getattr(ref, f), f
    assert_close([r.strike, r.multiplier], [ref.strike, ref.multiplier], rtol=1e-15)
    assert np.isnan(r.expiry) and np.isnan(ref.expiry)
    with_ids = _opt(instrument_id="C105", underlying_id="U")
    assert BookRow(with_ids, 1.0, **KW).resolved_instrument() == with_ids


def test_resolved_instrument_for_an_equity_without_instrument_id_gets_the_row_id():
    row = BookRow(Equity("U"), 1.0, instrument_id="U.US", underlying_id="U", as_of=ASOF)
    r = row.resolved_instrument()
    assert isinstance(r, Equity) and r.instrument_id == "U.US" and r.key == "U.US"


@pytest.mark.parametrize("kw, want", [
    (dict(position_id="pos-1", fund_id="F1", structure_id="S1"), "pos-1"),
    (dict(fund_id="F1", structure_id="S1"), "F1|S1|C105"),
    (dict(fund_id="F1"), "F1|-|C105"),
    (dict(structure_id="S1"), "-|S1|C105"),
    (dict(), "-|-|C105"),
])
def test_resolved_position_id(kw, want):
    row = BookRow(_opt(), 1.0, **KW, **kw)
    assert row.resolved_position_id == want


def test_book_row_is_still_frozen():
    row = BookRow(_opt(), 1.0, position_id="p", **KW)
    with pytest.raises(dataclasses.FrozenInstanceError):
        row.position_id = "q"                                     # type: ignore[misc]
