"""Phase 3 data-schema review fixes (R5): NaT instants on BookRow / TradeRow, ``matched_pairs`` flag.

Regression tests for the independent review of the Phase 3 substrate, each written to fail before
its fix:

- R5-4: a pandas ``NaT`` ``as_of`` (BookRow) or ``time`` (TradeRow) raised a TypeError from the
  shared UTC-instant parser; it now raises ValueError("<name> must not be NaT"), as
  ``numpy.datetime64("NaT")`` always did. A datetime subclass that is not equal to itself stands in
  for pandas NaT where pandas is not installed.
- R5-10 (4): ``OptionChainSnapshot.matched_pairs(finite_only=...)`` took any truthy value (e.g. the
  string "no" meant True); it now requires a bool.

Sources: Phase 3 interface contract §1.5 (BookRow, TradeRow, ``matched_pairs``); docs/conventions.md
§5 (invalid input raises ValueError naming the argument); AGENTS.md hard rules.
"""
from __future__ import annotations

import datetime as _dt

import numpy as np
import pytest

from dlab.data import BookRow, OptionChainSnapshot, TradeRow

ASOF = "2026-11-20T21:00:00Z"


class _NaTLike(_dt.datetime):
    """A datetime that is not equal to itself, as ``pandas.NaT`` is (runs without pandas)."""

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = _dt.datetime.__hash__


def _nat_values():
    out = [_NaTLike(2026, 11, 20, 21, 0)]
    try:
        import pandas as pd
    except ImportError:
        return out
    return out + [pd.NaT]


# --------------------------------------------------------------------------------------------- #
# R5-4
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("nat", _nat_values(), ids=lambda v: type(v).__name__)
def test_book_row_and_trade_row_refuse_nat_with_a_value_error(nat):
    with pytest.raises(ValueError, match="as_of must not be NaT"):
        BookRow(None, 1.0, instrument_id="U", underlying_id="U", as_of=nat)
    with pytest.raises(ValueError, match="time must not be NaT"):
        TradeRow("p", 1.0, 1.0, time=nat, instrument_id="X")


# --------------------------------------------------------------------------------------------- #
# R5-10 (4)
# --------------------------------------------------------------------------------------------- #
def _chain():
    tau = [0.5, 0.5, 0.5, 0.5]
    K = [100.0, 100.0, 110.0, 110.0]
    right = ["call", "put", "call", "put"]
    bid = [5.0, 4.0, 1.0, np.nan]                      # the K = 110 put has no mid
    ask = [5.4, 4.4, 1.2, 9.9]
    return OptionChainSnapshot(ASOF, "U", 100.0, tau, K, right, bid, ask, r=0.01, q=0.0)


@pytest.mark.parametrize("bad", ["no", "False", 0, 1, None, np.array([True])])
def test_matched_pairs_finite_only_must_be_a_bool(bad):
    with pytest.raises(ValueError, match="finite_only"):
        _chain().matched_pairs(finite_only=bad)


def test_matched_pairs_finite_only_accepts_python_and_numpy_bools():
    c = _chain()
    for flag, pairs in ((True, ([0], [1])), (np.bool_(True), ([0], [1])),
                        (False, ([0, 2], [1, 3])), (np.bool_(False), ([0, 2], [1, 3]))):
        ci, pi = c.matched_pairs(finite_only=flag)
        assert (ci.tolist(), pi.tolist()) == pairs, flag


@pytest.mark.parametrize("strike, expiry, what", [
    ([90.0, 100.0], 0.5, "strike"),
    (100.0, [0.5, 1.0], "expiry"),
    (np.array([[100.0]]), 0.5, "strike"),
])
def test_book_row_refuses_an_option_with_an_array_strike_or_expiry(strike, expiry, what):
    """R5-7: a BookRow is one signed holding of ONE contract. An Option carrying an array strike or
    expiry (valid for pricing a strip) is refused at the record that owns the rule, naming the
    field, instead of later in ``Book.from_rows`` / ``book_to_frame``."""
    from dlab.core import Option

    with pytest.raises(ValueError, match=rf"instrument: .*array {what}.*one contract per row"):
        BookRow(Option("call", strike, expiry), 1.0, instrument_id="C", underlying_id="A", as_of=ASOF)


def test_book_row_accepts_scalar_and_zero_d_array_contracts():
    """R5-7 positive control: scalar and 0-d array strike / expiry are one contract."""
    from dlab.core import Option

    for strike, expiry in ((100.0, 0.5), (np.float64(100.0), np.array(0.5)), (np.array(95.0), 1)):
        row = BookRow(Option("put", strike, expiry), -2.0, instrument_id="P", underlying_id="A",
                      as_of=ASOF)
        assert row.units == -2.0 * row.multiplier
