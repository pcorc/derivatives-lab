"""pandas adapters in dlab.data.io (the only module allowed to use pandas).

pandas is an optional extra ([data]) and is not installed in the default test venv: the adapter
round trips skip there (pytest.importorskip). The lazy-import contract is tested without pandas:
importing dlab.data.io must work, and calling an adapter must raise an ImportError naming the extra.
"""
from __future__ import annotations

import importlib.util
import sys

import numpy as np
import pytest

from dlab.tests._helpers import assert_close

HAS_PANDAS = importlib.util.find_spec("pandas") is not None
ASOF = "2026-11-20T21:00:00Z"


def test_io_imports_without_pandas_and_does_not_import_it():
    import dlab.data.io as dio  # noqa: F401  (must not raise even without pandas)
    if not HAS_PANDAS:
        assert "pandas" not in sys.modules


@pytest.mark.skipif(HAS_PANDAS, reason="checks the error raised when pandas is missing")
def test_io_adapters_raise_actionable_import_error_without_pandas():
    import dlab.data.io as dio
    from dlab.data import PriceSeries

    ps = PriceSeries(np.array(["2026-01-02", "2026-01-05"], dtype="datetime64[D]"), [1.0, 2.0])
    with pytest.raises(ImportError, match=r"\[data\]"):
        dio.price_series_to_pandas(ps)


def test_io_module_is_the_only_pandas_user_in_data():
    import pathlib
    import re

    import dlab.data

    uses = re.compile(r"(^\s*(import|from)\s+pandas\b)|require_extra\(\s*['\"]pandas", re.M)
    root = pathlib.Path(dlab.data.__file__).parent
    users = sorted(p.name for p in root.glob("*.py") if uses.search(p.read_text(encoding="utf-8")))
    assert users == ["io.py"]


# ------------------------------------------------------------------ round trips (need pandas)

def _chain():
    from dlab.data.synthetic import bs_chain

    return bs_chain(100.0, 0.03, 0.01, 0.2, [0.25, 1.0], [90.0, 100.0, 110.0])


def test_chain_frame_round_trip():
    pd = pytest.importorskip("pandas")
    from dlab.data import io as dio

    snap = _chain()
    df = dio.chain_to_frame(snap)
    assert isinstance(df, pd.DataFrame) and len(df) == snap.n
    assert {"tau", "K", "right", "bid", "ask", "mid", "r", "q"} <= set(df.columns)
    back = dio.chain_from_frame(df, asof=snap.asof, underlying=snap.underlying, S=snap.S)
    for name in ("tau", "K", "bid", "ask", "mid", "r", "q"):
        assert_close(getattr(back, name), getattr(snap, name), rtol=1e-15, atol=1e-300)
    assert back.right.tolist() == snap.right.tolist()
    assert back.asof == snap.asof


def test_chain_from_frame_column_mapping_and_missing_columns():
    pd = pytest.importorskip("pandas")
    from dlab.data import io as dio

    df = pd.DataFrame({"expiry_years": [0.5, 0.5], "strike": [100.0, 100.0],
                       "cp": ["call", "put"], "b": [5.0, 4.0], "a": [5.2, 4.2]})
    snap = dio.chain_from_frame(df, asof=ASOF, underlying="X", S=100.0, r=0.01, q=0.0,
                                columns={"tau": "expiry_years", "K": "strike", "right": "cp",
                                         "bid": "b", "ask": "a"})
    assert snap.n == 2 and snap.r.tolist() == [0.01, 0.01]
    with pytest.raises(ValueError, match="bid"):
        dio.chain_from_frame(df, asof=ASOF, underlying="X", S=100.0, r=0.01, q=0.0)


def test_series_round_trips_and_timezones():
    pd = pytest.importorskip("pandas")
    from dlab.data import PriceSeries, RVSeries
    from dlab.data import io as dio

    idx = pd.DatetimeIndex(["2026-01-02 16:00", "2026-01-05 16:00"], tz="America/New_York")
    s = pd.Series([100.0, 101.0], index=idx, name="SPY")
    ps = dio.price_series_from_pandas(s)
    assert isinstance(ps, PriceSeries) and ps.name == "SPY"
    assert ps.dates[0] == np.datetime64("2026-01-02T21:00")
    back = dio.price_series_to_pandas(ps)
    assert str(back.index.tz) == "UTC"
    assert_close(back.to_numpy(), [100.0, 101.0], rtol=1e-15)
    rv = dio.rv_series_from_pandas(pd.Series([1e-4, 2e-4], index=idx), estimator="rv5min")
    assert isinstance(rv, RVSeries) and rv.estimator == "rv5min"
    daily = PriceSeries(np.array(["2026-01-02", "2026-01-05"], dtype="datetime64[D]"), [1.0, 2.0])
    again = dio.price_series_from_pandas(dio.price_series_to_pandas(daily))
    assert again.dates.dtype == np.dtype("datetime64[D]")
    assert again.dates.tolist() == daily.dates.tolist()
    with pytest.raises(ValueError, match="DatetimeIndex"):
        dio.price_series_from_pandas(pd.Series([1.0, 2.0]))


def test_book_frame_round_trip():
    pd = pytest.importorskip("pandas")
    from dlab.core import Option
    from dlab.data import BookRow
    from dlab.data import io as dio

    rows = [BookRow(Option("put", 95.0, 0.5), -3.0, instrument_id="P95", underlying_id="U",
                    as_of=ASOF, fund_id="F"),
            BookRow(None, 120.0, instrument_id="U", underlying_id="U", as_of=ASOF,
                    beta_u=1.0, beta_source="identity")]
    df = dio.book_to_frame(rows)
    assert len(df) == 2
    back = dio.book_from_frame(df)
    assert [r.instrument_id for r in back] == ["P95", "U"]
    assert back[0].instrument.right == "put" and back[0].quantity == -3.0
    assert back[1].instrument is None and back[1].beta_u == 1.0


def test_chain_from_frame_rejects_unknown_canonical_column_keys():
    """Review m2: a typo in a ``columns`` key is an error, even when the frame is otherwise fine."""
    pytest.importorskip("pandas")
    from dlab.data import io as dio

    df = dio.chain_to_frame(_chain())
    with pytest.raises(ValueError, match="unknown"):
        dio.chain_from_frame(df, columns={"strik": "K"})
    with pytest.raises(ValueError, match="unknown"):
        dio.chain_from_frame(df, columns={"strike": "K"})


def test_chain_frame_round_trip_keeps_snapshot_diagnostics():
    pytest.importorskip("pandas")
    from dlab.data import io as dio
    from dlab.data.synthetic import bs_chain

    snap = bs_chain(100.0, 0.03, 0.01, 0.2, [0.5], [90.0, 110.0], noise=0.01, seed=None)
    back = dio.chain_from_frame(dio.chain_to_frame(snap))
    assert back.diagnostics["seed"] == snap.diagnostics["seed"]
    assert back.diagnostics["seed_drawn"] is True
