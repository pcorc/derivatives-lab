"""Phase 3 additions to dlab.data.io (contract §1.5): book columns and ``attribution_to_frame``.

``_BOOK_COLUMNS`` gains ``position_id``, ``kind`` ("option" | "equity" | "shares") and ``expiry_at``
(a UTC Timestamp or empty). Legacy frames without them still load; shares rows round-trip as
``instrument=None``. ``attribution_to_frame(result)`` is ``pd.DataFrame(result.columns())`` with
datetime64 columns made UTC-aware (the module's time convention), tested on a duck-typed fake.
pandas is optional: the round trips skip without it (``pytest.importorskip``).
"""
from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import subprocess
import sys
import textwrap

import numpy as np
import pytest

from dlab.tests._helpers import assert_close

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
ASOF = "2026-11-20T21:00:00Z"
EXP_AT = "2027-02-19T21:00:00Z"


class _FakeResult:
    """Duck-typed stand-in for AttributionResult: only ``columns()`` is used."""

    def __init__(self):
        self.calls = 0

    def columns(self):
        self.calls += 1
        return {
            "position_id": np.array(["p1", "p1", "p2"]),
            "component": np.array(["delta", "residual", "delta"]),
            "value": np.array([1.5, -0.25, 3.0]),
            "flags": np.array([0, 2, 0], dtype=np.uint32),
            "period_start": np.array(["2026-11-20T21:00"] * 3, dtype="datetime64[us]"),
        }


def _rows():
    from dlab.core import Equity, Option
    from dlab.data import BookRow

    return [
        BookRow(Option("put", 95.0, np.nan, expiry_at=EXP_AT), -3.0, instrument_id="P95",
                underlying_id="U", as_of=ASOF, fund_id="F", structure_id="S",
                position_id="pos-1"),
        BookRow(Option("call", 105.0, 0.25, style="american", multiplier=10.0), 2.0,
                instrument_id="C105", underlying_id="U", as_of=ASOF),
        BookRow(Equity("U"), 120.0, instrument_id="U", underlying_id="U", as_of=ASOF,
                beta_u=1.0, beta_source="identity"),
        BookRow(None, 50.0, instrument_id="V", underlying_id="V", as_of=ASOF, multiplier=1.0),
        # R5-2: an Equity and a shares row whose multiplier is not 1 (the frame's multiplier must
        # reach the Equity on read, or BookRow raises a multiplier conflict)
        BookRow(Equity("W", instrument_id="W.US", multiplier=10.0), 3.0, instrument_id="W.US",
                underlying_id="W", as_of=ASOF),
        BookRow(None, 2.0, instrument_id="V100", underlying_id="V", as_of=ASOF, multiplier=100.0),
    ]


def _num_same(a, b):
    """NaN-aware equality of two scalars (NaN == NaN; finite values to rtol 1e-15)."""
    a, b = float(a), float(b)
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-15 * abs(b)


def _same_instrument(a, b):
    """Field-by-field, NaN-aware comparison of two resolved instruments (an Option whose expiry
    is NaN is not == to an equal copy unless both hold the same NaN object, R5-9 (d))."""
    from dlab.core import Equity, Option

    assert type(a) is type(b), (a, b)
    assert (a.instrument_id, a.underlying_id) == (b.instrument_id, b.underlying_id)
    assert _num_same(a.multiplier, b.multiplier), (a.multiplier, b.multiplier)
    if isinstance(a, Option):
        assert (a.right, a.style) == (b.right, b.style)
        assert _num_same(a.strike, b.strike) and _num_same(a.expiry, b.expiry), (a, b)
        assert (a.expiry_at is None) == (b.expiry_at is None)
        if a.expiry_at is not None:
            assert a.expiry_at == b.expiry_at                    # datetime64[us] instants
    else:
        assert isinstance(a, Equity)


def test_book_columns_gain_position_id_kind_and_expiry_at():
    from dlab.data import io as dio

    cols = dio._BOOK_COLUMNS
    assert {"position_id", "kind", "expiry_at"} <= set(cols)
    assert cols[:14] == ("instrument_id", "underlying_id", "quantity", "multiplier", "as_of",
                         "fund_id", "structure_id", "beta_u", "beta_source", "beta_measure",
                         "right", "strike", "expiry", "style")
    assert "attribution_to_frame" in dio.__all__


def test_importing_io_never_tries_to_import_pandas():
    """R5-9 (c): a fresh interpreter with a meta-path spy records every attempt to import pandas;
    importing dlab, dlab.data and dlab.data.io must make none, whether or not pandas is installed."""
    import dlab

    src = str(pathlib.Path(dlab.__file__).resolve().parents[1])
    code = textwrap.dedent("""
        import sys
        attempts = []

        class _Spy:
            def find_spec(self, name, path=None, target=None):
                if name == "pandas" or name.startswith("pandas."):
                    attempts.append(name)
                return None

        sys.meta_path.insert(0, _Spy())
        import dlab
        import dlab.data
        import dlab.data.io
        assert not attempts, attempts
        assert "pandas" not in sys.modules
        print("lazy-ok")
    """)
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (src, env.get("PYTHONPATH", "")) if p)
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120,
                         env=env)
    assert res.returncode == 0 and "lazy-ok" in res.stdout, res.stderr[-2000:]


@pytest.mark.skipif(HAS_PANDAS, reason="checks the error raised when pandas is missing")
def test_attribution_to_frame_raises_actionable_import_error_without_pandas():
    from dlab.data import io as dio

    with pytest.raises(ImportError, match=r"\[data\]"):
        dio.attribution_to_frame(_FakeResult())


def test_book_frame_round_trip_with_kinds_ids_and_expiry_at():
    pd = pytest.importorskip("pandas")
    from dlab.core import Equity, Option
    from dlab.data import io as dio

    rows = _rows()
    df = dio.book_to_frame(rows)
    assert list(df.columns) == list(dio._BOOK_COLUMNS)
    assert df["kind"].tolist() == ["option", "option", "equity", "shares", "equity", "shares"]
    assert df["position_id"].tolist()[0] == "pos-1"
    assert pd.isna(df["position_id"].iloc[1])
    assert df["expiry_at"].iloc[0] == pd.Timestamp(EXP_AT)
    assert pd.isna(df["expiry_at"].iloc[1]) and pd.isna(df["expiry_at"].iloc[2])
    back = dio.book_from_frame(df)
    assert len(back) == 6
    assert isinstance(back[0].instrument, Option)
    assert back[0].instrument.expiry_at == np.datetime64("2027-02-19T21:00:00", "us")
    assert np.isnan(back[0].instrument.expiry)
    assert back[0].position_id == "pos-1" and back[1].position_id is None
    assert back[0].resolved_position_id == "pos-1"
    assert back[1].resolved_position_id == "-|-|C105"
    assert back[1].instrument.style == "american" and back[1].instrument.expiry_at is None
    assert_close([back[1].instrument.multiplier, back[1].multiplier], [10.0, 10.0], rtol=1e-15)
    assert isinstance(back[2].instrument, Equity) and back[2].instrument.underlying_id == "U"
    assert back[2].beta_u == 1.0 and back[2].beta_source == "identity"
    assert back[3].instrument is None
    assert isinstance(back[4].instrument, Equity) and back[4].instrument.underlying_id == "W"
    assert_close([back[4].instrument.multiplier, back[4].multiplier, back[4].units],
                 [10.0, 10.0, 30.0], rtol=1e-15)
    assert back[4].resolved_instrument().instrument_id == "W.US"
    assert back[5].instrument is None
    assert_close([back[5].multiplier, back[5].units], [100.0, 200.0], rtol=1e-15)
    for a, b in zip(rows, back):
        _same_instrument(a.resolved_instrument(), b.resolved_instrument())
        assert a.resolved_position_id == b.resolved_position_id
        assert a.as_of == b.as_of
        assert_close([a.quantity, a.multiplier], [b.quantity, b.multiplier], rtol=1e-15)


def test_legacy_frames_without_the_new_columns_still_load():
    pd = pytest.importorskip("pandas")
    from dlab.data import io as dio

    df = pd.DataFrame({
        "instrument_id": ["P95", "U"], "underlying_id": ["U", "U"], "quantity": [-3.0, 120.0],
        "multiplier": [100.0, 1.0], "as_of": [pd.Timestamp(ASOF)] * 2,
        "right": ["put", None], "strike": [95.0, None], "expiry": [0.5, None],
        "style": ["european", None],
    })
    back = dio.book_from_frame(df)
    assert back[0].instrument.right == "put" and back[0].position_id is None
    assert back[0].instrument.expiry_at is None
    assert back[1].instrument is None                          # shares stay shares


def test_legacy_shares_row_with_stray_option_fields_is_refused():
    """R5-6: a legacy row (no ``kind``) without ``right`` reads as shares; if it carries a strike,
    expiry or expiry_at it is ambiguous (an option row that lost its right would become
    quantity x multiplier shares), so it raises naming the fields. Phase 2 silently loaded it as
    shares and ignored the option fields (a deliberate behaviour change, CHANGELOG)."""
    pd = pytest.importorskip("pandas")
    from dlab.data import io as dio

    legacy = pd.DataFrame({"instrument_id": ["X"], "underlying_id": ["U"], "quantity": [1.0],
                           "as_of": [ASOF], "right": [None], "strike": [100.0], "expiry": [0.5]})
    with pytest.raises(ValueError, match=r"row 0: no 'right'.*\['strike', 'expiry'\]"):
        dio.book_from_frame(legacy)
    empty_kind = legacy.assign(kind=[None], strike=[None], expiry=[None],
                               expiry_at=[pd.Timestamp(EXP_AT)])
    with pytest.raises(ValueError, match=r"no 'right'.*\['expiry_at'\]"):
        dio.book_from_frame(empty_kind)
    clean = legacy.assign(strike=[None], expiry=[None], multiplier=[1.0])
    assert dio.book_from_frame(clean)[0].instrument is None         # well-formed legacy shares


@pytest.mark.parametrize("kind, extra, match", [
    ("bond", {}, "kind"),
    ("shares", {"right": "call", "strike": 100.0, "expiry": 0.5}, "kind"),
    ("equity", {"right": "call", "strike": 100.0, "expiry": 0.5}, "kind"),
    ("option", {}, "right"),
])
def test_book_from_frame_checks_the_kind_column(kind, extra, match):
    pd = pytest.importorskip("pandas")
    from dlab.data import io as dio

    rec = {"instrument_id": "X", "underlying_id": "U", "quantity": 1.0, "as_of": ASOF,
           "kind": kind}
    rec.update(extra)
    with pytest.raises(ValueError, match=match):
        dio.book_from_frame(pd.DataFrame([rec]))


def test_attribution_to_frame_uses_columns_of_any_result():
    pd = pytest.importorskip("pandas")
    from dlab.data import io as dio

    fake = _FakeResult()
    df = dio.attribution_to_frame(fake)
    assert fake.calls == 1
    assert isinstance(df, pd.DataFrame) and len(df) == 3
    assert list(df.columns) == ["position_id", "component", "value", "flags", "period_start"]
    assert_close(df["value"].to_numpy(), [1.5, -0.25, 3.0], rtol=1e-15)
    assert df["position_id"].tolist() == ["p1", "p1", "p2"]
    assert str(df["period_start"].dt.tz) == "UTC"
    assert df["period_start"].iloc[0] == pd.Timestamp("2026-11-20T21:00:00Z")


@pytest.mark.parametrize("bad", [object(), {"value": [1.0]}, None])
def test_attribution_to_frame_rejects_objects_without_columns(bad):
    pytest.importorskip("pandas")
    from dlab.data import io as dio

    with pytest.raises(ValueError, match="columns"):
        dio.attribution_to_frame(bad)
