"""``dlab.roughvol.adapters.prepare_rv``: the numpy side of RV preparation, NaN / zero policies, gaps (Phase 6 contract
RF11, §7.1, §7.2 "adapters"; gate G6).

Expected values are exact arithmetic on the inputs (drops, ½ log RV) and session counts written out by hand or with
``numpy.busday_count`` in the test. The pandas round trip goes through ``dlab.data.io.rv_series_from_pandas`` and
skips when pandas (the ``[data]`` extra) is not installed.

Sources: SPEC_ROUGH_VOLATILITY §3.0 (σ = √RV, log σ = ½ log RV), §5.2, §6.1, §9.3; catalog RV.C09; Phase 6 contract
RF11 (NaN raises by default: recorded deviation §12 (22)), §7.1, §7.2, §13.4 (date gaps via ``busdays_between``).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.data.schemas import RVSeries
from dlab.roughvol import adapters
from dlab.tests._helpers import assert_close


def _days(n, start="2026-11-02"):
    return np.busday_offset(np.datetime64(start), np.arange(n), roll="forward")


RV = np.array([1.0e-4, 2.0e-4, 0.0, 1.5e-4, 3.0e-4, 0.0, 2.5e-4])


def test_basic_transformations_and_object():
    rv = RVSeries(_days(5), RV[[0, 1, 3, 4, 6]], "rv5", name="SPY")
    p = adapters.prepare_rv(rv, proxy_window_days=1.0 / 3.0)
    assert_close(p.rv, rv.values, rtol=1e-15, label="rv")
    assert_close(p.sigma, np.sqrt(rv.values), rtol=1e-15, label="sigma")
    assert_close(p.log_rv, np.log(rv.values), rtol=1e-15, label="log rv")
    assert_close(p.log_sigma, 0.5 * np.log(rv.values), rtol=1e-15, label="log sigma = 1/2 log rv")
    assert np.all(p.dates == rv.dates)
    assert p.estimator == "rv5" and p.measure == "P" and p.n_dropped == 0 and p.n_gap_sessions == 0
    assert p.dropped_dates.size == 0
    assert_close(p.proxy_window_days, 1.0 / 3.0, rtol=1e-15, label="window")
    for a in (p.rv, p.sigma, p.log_sigma, p.log_rv, p.dates):
        assert not a.flags.writeable
    assert {"rv", "sigma", "log_sigma", "log_rv"} <= set(p.units)
    with pytest.raises(TypeError):
        p.diagnostics["n"] = 1
    assert adapters.prepare_rv(RVSeries(_days(3), RV[:2].tolist() + [1e-4], "rv5", measure="Q")).measure == "Q"


def test_zero_rv_is_dropped_with_count_dates_and_warning():
    d = _days(7)
    rv = RVSeries(d, RV, "rv5")
    with pytest.warns(UserWarning, match="zero"):
        p = adapters.prepare_rv(rv)
    keep = RV > 0
    assert p.n_dropped == 2 and p.diagnostics["n_zero_dropped"] == 2 and p.diagnostics["n_nan_dropped"] == 0
    assert np.all(p.dropped_dates == d[~keep])
    assert np.all(p.dates == d[keep])
    assert_close(p.rv, RV[keep], rtol=1e-15, label="kept")
    assert tuple(p.diagnostics["dropped_index"]) == (2, 5)
    # lags are positional: the two dropped sessions are reported as gaps
    assert p.n_gap_sessions == 2
    with pytest.raises(ValueError, match=r"\brv\b"):
        adapters.prepare_rv(rv, zero_policy="raise")


def test_nan_raw_arrays_raise_by_default_or_drop():
    raw = np.array([1e-4, np.nan, 2e-4, 3e-4])
    with pytest.raises(ValueError, match=r"\brv\b"):
        adapters.prepare_rv(raw, estimator="rv5")
    with pytest.warns(UserWarning, match="NaN"):
        p = adapters.prepare_rv(raw, estimator="rv5", nan_policy="drop", dates=_days(4))
    assert p.n_dropped == 1 and p.diagnostics["n_nan_dropped"] == 1
    assert_close(p.rv, [1e-4, 2e-4, 3e-4], rtol=1e-15, label="kept")
    assert np.all(p.dropped_dates == _days(4)[[1]])
    assert p.n_gap_sessions == 1


def test_raw_array_without_dates():
    with pytest.warns(UserWarning, match="zero"):
        p = adapters.prepare_rv(np.array([1e-4, 0.0, 2e-4]), estimator="rv5", zero_policy="drop")
    assert p.dates is None and p.dropped_dates.size == 0
    assert tuple(p.diagnostics["dropped_index"]) == (1,)
    assert p.n_gap_sessions == 0 and p.diagnostics["gaps_checked"] is False
    with pytest.raises(ValueError, match="estimator"):
        adapters.prepare_rv(np.array([1e-4, 2e-4]))


def test_duplicate_and_unsorted_dates_raise():
    d = _days(3)
    with pytest.raises(ValueError, match="dates"):
        adapters.prepare_rv(np.array([1e-4, 2e-4, 3e-4]), estimator="rv5", dates=d[[0, 0, 1]])
    with pytest.raises(ValueError, match="dates"):
        adapters.prepare_rv(np.array([1e-4, 2e-4, 3e-4]), estimator="rv5", dates=d[[1, 0, 2]])
    with pytest.raises(ValueError, match="dates"):
        adapters.prepare_rv(np.array([1e-4, 2e-4, 3e-4]), estimator="rv5", dates=d[:2])
    with pytest.raises(ValueError, match="dates"):
        RVSeries(d[[1, 0, 2]], [1e-4, 2e-4, 3e-4], "rv5")             # the RVSeries schema refuses them too


def test_gap_sessions_with_an_explicit_holiday_list():
    """Thanksgiving 2026-11-26 is a holiday: Wed 25 → Fri 27 is one session apart, no gap with the holiday list
    and a one-session gap without it. A missing Monday (Fri 20 → Tue 24) is a one-session gap either way."""
    dates = np.array(["2026-11-19", "2026-11-20", "2026-11-24", "2026-11-25", "2026-11-27", "2026-11-30"],
                     dtype="datetime64[D]")
    rv = RVSeries(dates, np.full(6, 1e-4), "rv5")
    with_h = adapters.prepare_rv(rv, holidays=(np.datetime64("2026-11-26"),))
    without = adapters.prepare_rv(rv)
    assert with_h.n_gap_sessions == 1 and without.n_gap_sessions == 2
    assert tuple(with_h.diagnostics["gap_index"]) == (2,)
    expected = sum(int(np.busday_count(a + np.timedelta64(1, "D"), b, holidays=["2026-11-26"])) for a, b in zip(dates[:-1], dates[1:]))
    assert with_h.n_gap_sessions == expected


def test_intraday_stamps_map_to_their_session_dates():
    stamps = np.array(["2026-11-23T21:00", "2026-11-24T21:00", "2026-11-26T21:00"], dtype="datetime64[us]")
    p = adapters.prepare_rv(RVSeries(stamps, [1e-4, 2e-4, 3e-4], "rv5"))
    assert p.n_gap_sessions == 1                                       # Wed 25 is missing
    assert p.dates.dtype == np.dtype("datetime64[us]")


def test_input_conflicts_and_values():
    rv = RVSeries(_days(3), [1e-4, 2e-4, 3e-4], "rv5")
    with pytest.raises(ValueError, match="dates"):
        adapters.prepare_rv(rv, dates=_days(3))
    with pytest.raises(ValueError, match="estimator"):
        adapters.prepare_rv(rv, estimator="other")
    adapters.prepare_rv(rv, estimator="rv5")
    for bad in ([1e-4, -1e-5], [1e-4, np.inf]):
        with pytest.raises(ValueError, match=r"\brv\b"):
            adapters.prepare_rv(np.array(bad), estimator="rv5")
    with pytest.raises(ValueError, match=r"\brv\b"):
        adapters.prepare_rv(np.array([0.0, 0.0]), estimator="rv5")    # nothing left
    with pytest.raises(ValueError, match=r"\brv\b"):
        adapters.prepare_rv(np.array([0.04, 0.05]), estimator="rv5")  # looks annualized
    adapters.prepare_rv(np.array([0.04, 0.05]), estimator="rv5", allow_large=True)
    with pytest.raises(ValueError, match="zero_policy"):
        adapters.prepare_rv(rv, zero_policy="floor")
    with pytest.raises(ValueError, match="nan_policy"):
        adapters.prepare_rv(rv, nan_policy="ffill")
    with pytest.raises(ValueError, match="proxy_window_days"):
        adapters.prepare_rv(rv, proxy_window_days=-0.5)
    with pytest.raises(ValueError, match=r"\brv\b"):
        adapters.prepare_rv(np.ones((2, 2)) * 1e-4, estimator="rv5")


def test_no_warning_when_nothing_is_dropped():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        adapters.prepare_rv(RVSeries(_days(4), [1e-4, 2e-4, 3e-4, 4e-4], "rv5"))


def test_pandas_round_trip():
    pd = pytest.importorskip("pandas")
    from dlab.data.io import rv_series_from_pandas

    idx = pd.DatetimeIndex(_days(5).astype("datetime64[ns]"), tz="UTC")
    s = pd.Series([1e-4, 2e-4, 0.0, 3e-4, 4e-4], index=idx, name="SPY")
    rv = rv_series_from_pandas(s, estimator="rv5")
    with pytest.warns(UserWarning, match="zero"):
        p = adapters.prepare_rv(rv)
    assert_close(p.rv, [1e-4, 2e-4, 3e-4, 4e-4], rtol=1e-15, label="values")
    assert p.n_dropped == 1 and p.estimator == "rv5"
    assert np.all(p.dates.astype("datetime64[D]") == _days(5)[[0, 1, 3, 4]])
