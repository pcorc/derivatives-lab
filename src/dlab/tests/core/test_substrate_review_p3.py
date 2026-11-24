"""Phase 3 substrate review fixes (R5): input policy of the UTC-instant parser and MarketSnapshot.

Regression tests for the independent review of the Phase 3 substrate (findings R5-4, R5-5 and
R5-10), each written to fail before its fix:

- R5-4: a pandas ``NaT`` (a ``datetime.datetime`` subclass that is not equal to itself) raised a
  TypeError ("'float' object cannot be interpreted as an integer") from
  ``dlab.core.daycount.to_utc_instant``, which escaped ``Option.__post_init__`` (it re-wraps
  ValueError only) and every other constructor that parses an instant. It now raises the same
  ValueError as ``numpy.datetime64("NaT")``: "<name> must not be NaT".
- R5-5: a 0-d unicode (or object) ndarray id was refused by the ``MarketSnapshot`` lookups; R1 says
  all-0-d input gives a Python float, as for ``numpy.str_``.
- R5-10: ``MarketSnapshot(rate=None)`` suggested passing NaN (which also raises); snapshot keys now
  follow the id rule of ``dlab.core.instruments.check_id`` (no surrounding whitespace, no "<"
  sentinel prefix), so a key that can never match a valid book id raises at construction instead
  of surfacing later as a "missing id".

Expected values are the inputs themselves (spot 100, q 0.01 + borrow 0.002) and the existing
numpy-NaT message, never the code under test.

Sources: Phase 3 interface contract §0.1 (R1), §1.1 (ids, ``expiry_at``), §1.4 (MarketSnapshot
validation and lookups); docs/conventions.md §5 (invalid input raises ValueError naming the
argument); AGENTS.md hard rules.
"""
from __future__ import annotations

import datetime as _dt
import math

import numpy as np
import pytest

from dlab.core import MarketSnapshot, Option
from dlab.core.daycount import to_utc_instant
from dlab.tests._helpers import assert_close

FRI = "2026-11-20T21:00:00Z"


class _NaTLike(_dt.datetime):
    """A datetime that is not equal to itself, as ``pandas.NaT`` is (runs without pandas)."""

    def __eq__(self, other):
        return False

    def __ne__(self, other):
        return True

    __hash__ = _dt.datetime.__hash__


def _nat_like():
    return _NaTLike(2026, 11, 20, 21, 0)


def _snap(**over):
    kw = dict(as_of=FRI, spot={"U": 100.0}, rate=0.05, div_yield={"U": 0.01},
              implied_vol={"C": 0.2}, option_mark={"C": 7.5}, borrow={"U": 0.002}, source="test")
    kw.update(over)
    return MarketSnapshot(**kw)


# --------------------------------------------------------------------------------------------- #
# R5-4: a pandas NaT raises ValueError, not TypeError
# --------------------------------------------------------------------------------------------- #
def test_a_datetime_not_equal_to_itself_is_nat_and_raises_a_named_value_error():
    with pytest.raises(ValueError, match="as_of must not be NaT"):
        to_utc_instant(_nat_like(), "as_of")
    with pytest.raises(ValueError, match=r"^invalid Option: expiry_at must not be NaT"):
        Option("call", 100.0, 0.5, expiry_at=_nat_like())
    with pytest.raises(ValueError, match="as_of must not be NaT"):
        MarketSnapshot(_nat_like(), {"U": 1.0}, 0.0)


def test_pandas_nat_raises_the_numpy_nat_message():
    pd = pytest.importorskip("pandas")
    with pytest.raises(ValueError, match="as_of must not be NaT") as numpy_nat:
        to_utc_instant(np.datetime64("NaT", "us"), "as_of")
    with pytest.raises(ValueError, match="as_of must not be NaT") as pandas_nat:
        to_utc_instant(pd.NaT, "as_of")
    assert str(pandas_nat.value) == str(numpy_nat.value)
    with pytest.raises(ValueError, match=r"^invalid Option: expiry_at must not be NaT"):
        Option("call", 100.0, 0.5, expiry_at=pd.NaT)
    with pytest.raises(ValueError, match="as_of must not be NaT"):
        MarketSnapshot(pd.NaT, {"U": 1.0}, 0.0)
    with pytest.raises(ValueError, match="as_of must not be NaT"):
        Option("call", 100.0, np.nan, expiry_at=FRI).tau_at(pd.NaT)


def test_pandas_timestamps_still_convert_to_utc():
    pd = pytest.importorskip("pandas")
    ny = pd.Timestamp("2026-11-20 16:00", tz="America/New_York")       # EST: 21:00Z
    assert to_utc_instant(ny, "as_of") == np.datetime64("2026-11-20T21:00:00", "us")
    naive = pd.Timestamp("2026-11-20 21:00")                             # naive = UTC
    assert to_utc_instant(naive, "as_of") == np.datetime64("2026-11-20T21:00:00", "us")


# --------------------------------------------------------------------------------------------- #
# R5-5: a 0-d ndarray id is a scalar id (R1: all-0-d input gives a Python float)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("make", [lambda s: np.array(s), lambda s: np.array(s, dtype=object),
                                  lambda s: np.str_(s)], ids=["0d-unicode", "0d-object", "np.str_"])
def test_zero_d_array_ids_give_python_floats(make):
    s = _snap()
    out = {"spot": s.spot_of(make("U")), "q": s.q_of(make("U")), "iv": s.iv_of(make("C")),
           "mark": s.mark_of(make("C"))}
    for name, v in out.items():
        assert type(v) is float, (name, type(v))
    assert_close([out["spot"], out["q"], out["iv"], out["mark"]], [100.0, 0.012, 0.2, 7.5],
                 rtol=1e-15)
    assert math.isnan(s.iv_of(make("D"), missing="nan"))
    assert type(s.iv_of(make("D"), missing="nan")) is float
    with pytest.raises(ValueError, match="'W'"):
        s.spot_of(make("W"))


def test_zero_d_array_id_without_borrow_and_shape_one_still_an_array():
    s = _snap(borrow={})
    q = s.q_of(np.array("U"))
    assert type(q) is float
    assert_close(q, 0.01, rtol=1e-15)
    one = s.spot_of(np.array(["U"]))
    assert isinstance(one, np.ndarray) and one.shape == (1,)


@pytest.mark.parametrize("bad", [np.array(1.0), np.array(3), np.array(b"U"), np.array(None)])
def test_zero_d_non_str_ids_raise(bad):
    with pytest.raises(ValueError, match="ids must be a str"):
        _snap().spot_of(bad)


# --------------------------------------------------------------------------------------------- #
# R5-10: rate None message; snapshot keys follow the id rule
# --------------------------------------------------------------------------------------------- #
def test_rate_none_message_does_not_suggest_nan():
    with pytest.raises(ValueError, match="rate") as exc:
        MarketSnapshot(FRI, {"U": 1.0}, None)
    assert "pass NaN" not in str(exc.value)
    with pytest.raises(ValueError, match="finite"):
        MarketSnapshot(FRI, {"U": 1.0}, math.nan)        # NaN raises too (Market rule)


@pytest.mark.parametrize("field, nan_ok", [("spot", True), ("implied_vol", True),
                                           ("option_mark", True), ("div_yield", False),
                                           ("borrow", False)])
def test_none_value_hint_matches_whether_nan_is_allowed(field, nan_ok):
    """A None value says "pass NaN" only where NaN is a valid missing marker (spot, IV, mark);
    div_yield and borrow must be finite, so the hint would lead to a second error."""
    with pytest.raises(ValueError, match=rf"MarketSnapshot\.{field}\['U'\] must not be None") as e:
        _snap(**{field: {"U": None}})
    assert ("pass NaN" in str(e.value)) is nan_ok


@pytest.mark.parametrize("field", ["spot", "div_yield", "implied_vol", "option_mark", "borrow"])
@pytest.mark.parametrize("key",["<cash>", " SPY", "SPY ", "\tSPY"])
@pytest.mark.parametrize("value", [1.0, 1], ids=["float-fast-path", "int-slow-path"])
def test_snapshot_keys_follow_the_id_rule(field, key, value):
    with pytest.raises(ValueError, match=rf"MarketSnapshot\.{field} keys") as exc:
        _snap(**{field: {key: value}})
    assert repr(key) in str(exc.value)


def test_valid_keys_still_accepted_on_both_paths():
    s = _snap(spot={"U": 100, "V.US": 2.5, "BRK-B": 400.0}, div_yield={"U": 0, "V.US": 0.0,
                                                                       "BRK-B": 0.0})
    assert_close(s.spot_of(["U", "V.US", "BRK-B"]), [100.0, 2.5, 400.0], rtol=1e-15)
