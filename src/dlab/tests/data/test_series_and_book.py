"""PriceSeries / ReturnSeries / RVSeries and BookRow schemas (IMPLEMENTATION_PLAN §2.4).

Series rules: dates sorted and unique (never silently sorted), no NaT, finite values; prices > 0;
returns are decimal log returns (a percent-looking series is rejected unless explicitly allowed);
realized variance is daily, unannualized, >= 0 and carries an estimator tag.
"""
from __future__ import annotations

import dataclasses
from datetime import date, datetime, timedelta, timezone

import numpy as np
import pytest

from dlab.core import Option
from dlab.data import BookRow, PriceSeries, ReturnSeries, RVSeries
from dlab.tests._helpers import assert_close

DAYS = np.array(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], dtype="datetime64[D]")


# ---------------------------------------------------------------- PriceSeries

def test_price_series_basic_and_read_only():
    ps = PriceSeries(DAYS, [100.0, 101.0, 99.0, 100.0], name="SPY")
    assert ps.n == 4 and ps.name == "SPY" and ps.measure == "traded"
    assert ps.dates.dtype == np.dtype("datetime64[D]")
    assert ps.values.dtype == np.float64
    assert not ps.values.flags.writeable and not ps.dates.flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        ps.name = "x"  # type: ignore[misc]


def test_price_series_log_returns_are_decimal_log_returns():
    v = np.array([100.0, 101.0, 99.0, 100.0])
    rs = PriceSeries(DAYS, v).log_returns()
    assert isinstance(rs, ReturnSeries)
    assert rs.dates.tolist() == DAYS[1:].tolist()
    assert_close(rs.values, [np.log(1.01), np.log(99 / 101), np.log(100 / 99)],
                 rtol=1e-12, atol=1e-15)
    # VS-01 golden: [100,101,99,100] with A = 252, N = 3 -> 504.0378 var pts
    assert_close(1e4 * 252 / 3 * np.sum(rs.values**2), 504.0378, atol=5e-5)


def test_price_series_accepts_dates_datetimes_and_strings():
    ps = PriceSeries([date(2026, 1, 2), date(2026, 1, 5)], [1.0, 2.0])
    assert ps.dates.dtype == np.dtype("datetime64[D]")
    est = timezone(timedelta(hours=-5))
    ps2 = PriceSeries([datetime(2026, 1, 2, 16, tzinfo=est), datetime(2026, 1, 5, 16, tzinfo=est)],
                      [1.0, 2.0])
    assert ps2.dates[0] == np.datetime64("2026-01-02T21:00")
    ps3 = PriceSeries(["2026-01-02T21:00:00Z", "2026-01-05T21:00:00Z"], [1.0, 2.0])
    assert ps3.dates[1] == np.datetime64("2026-01-05T21:00")


@pytest.mark.parametrize("dates, values, match", [
    (DAYS[::-1], [1.0, 2.0, 3.0, 4.0], "increasing"),
    (DAYS[[0, 1, 1, 2]], [1.0, 2.0, 3.0, 4.0], "increasing"),
    (np.array(["2026-01-02", "NaT"], dtype="datetime64[D]"), [1.0, 2.0], "NaT"),
    (DAYS, [1.0, 2.0, np.nan, 4.0], "finite"),
    (DAYS, [1.0, 2.0, np.inf, 4.0], "finite"),
    (DAYS, [1.0, 2.0, 0.0, 4.0], "> 0"),
    (DAYS, [1.0, 2.0, 3.0], "length"),
    (DAYS, [[1.0, 2.0], [3.0, 4.0]], "1-D"),
    ([1, 2, 3, 4], [1.0, 2.0, 3.0, 4.0], "dates"),
    (["nope", "2026-01-05"], [1.0, 2.0], "dates"),
    (DAYS, ["a", "b", "c", "d"], "values"),
    (DAYS, [1.0, None, 3.0, 4.0], "values"),
])
def test_price_series_validation(dates, values, match):
    with pytest.raises(ValueError, match=match):
        PriceSeries(dates, values)


def test_price_series_rejects_bad_name_and_measure():
    with pytest.raises(ValueError, match="name"):
        PriceSeries(DAYS, [1.0, 2.0, 3.0, 4.0], name="")
    with pytest.raises(ValueError, match="measure"):
        PriceSeries(DAYS, [1.0, 2.0, 3.0, 4.0], measure="real")


# ---------------------------------------------------------------- ReturnSeries

def test_return_series_accepts_decimal_log_returns_including_negative():
    rs = ReturnSeries(DAYS, [0.01, -0.02, 0.0, 0.005])
    assert rs.n == 4 and rs.kind == "log" and rs.measure == "P"


def test_return_series_rejects_percent_looking_values_unless_allowed():
    with pytest.raises(ValueError, match="percent"):
        ReturnSeries(DAYS, [1.2, -0.8, 2.5, 0.3])
    rs = ReturnSeries(DAYS, [1.2, -0.8, 2.5, 0.3], allow_large=True)
    assert rs.allow_large


@pytest.mark.parametrize("values, match", [([0.01, np.nan, 0.0, 0.0], "finite"),
                                           ([0.01, -np.inf, 0.0, 0.0], "finite")])
def test_return_series_finite(values, match):
    with pytest.raises(ValueError, match=match):
        ReturnSeries(DAYS, values)


def test_return_series_squared_gives_rv_series():
    rs = ReturnSeries(DAYS, [0.01, -0.02, 0.0, 0.005])
    rv = rs.squared()
    assert isinstance(rv, RVSeries)
    assert rv.estimator == "squared_log_return"
    assert_close(rv.values, [1e-4, 4e-4, 0.0, 2.5e-5], rtol=1e-12, atol=1e-20)


# ---------------------------------------------------------------- RVSeries

def test_rv_series_requires_estimator_tag_and_nonnegative_finite_values():
    rv = RVSeries(DAYS, [1e-4, 2e-4, 0.0, 3e-4], estimator="rv5min")
    assert rv.estimator == "rv5min" and rv.annualized is False and rv.measure == "P"
    with pytest.raises(ValueError, match=">= 0"):
        RVSeries(DAYS, [1e-4, -2e-4, 0.0, 3e-4], estimator="rv5min")
    with pytest.raises(ValueError, match="finite"):
        RVSeries(DAYS, [1e-4, np.nan, 0.0, 3e-4], estimator="rv5min")
    with pytest.raises(ValueError, match="estimator"):
        RVSeries(DAYS, [1e-4, 2e-4, 0.0, 3e-4], estimator="")
    with pytest.raises(TypeError):
        RVSeries(DAYS, [1e-4, 2e-4, 0.0, 3e-4])  # estimator is required


def test_rv_series_rejects_annualized_looking_values():
    """Daily unannualized variance of 0.04 is a 20%-per-DAY vol: almost surely annualized input."""
    with pytest.raises(ValueError, match="annualized"):
        RVSeries(DAYS, [0.04, 0.05, 0.03, 0.04], estimator="rv5min")
    rv = RVSeries(DAYS, [0.04, 0.05, 0.03, 0.04], estimator="rv5min", allow_large=True)
    assert rv.n == 4


# ---------------------------------------------------------------- BookRow

def _opt(**kw):
    return Option(right=kw.get("right", "call"), strike=kw.get("strike", 100.0),
                  expiry=kw.get("expiry", 0.5), multiplier=kw.get("multiplier", 100.0))


def test_book_row_option_takes_its_multiplier_from_the_instrument():
    row = BookRow(_opt(), -5.0, instrument_id="SPY 2027-05 C100", underlying_id="SPY",
                  as_of="2026-11-20T21:00:00Z", fund_id="F1", structure_id="S1")
    assert row.multiplier == 100.0 and row.quantity == -5.0
    assert row.as_of == np.datetime64("2026-11-20T21:00")
    assert row.beta_u is None and row.beta_source is None and row.beta_measure == "P"
    assert row.units == -500.0          # signed quantity x multiplier


def test_book_row_shares_of_the_underlying():
    row = BookRow(None, 250.0, instrument_id="SPY", underlying_id="SPY",
                  as_of=np.datetime64("2026-11-20T21:00"))
    assert row.multiplier == 1.0 and row.units == 250.0


def test_book_row_beta_needs_provenance():
    kw = dict(instrument_id="QQQ", underlying_id="QQQ", as_of="2026-11-20T21:00:00Z")
    row = BookRow(None, 10.0, beta_u=1.12, beta_source="rolling_ols:252d:2026-11-19", **kw)
    assert row.beta_u == 1.12 and row.beta_measure == "P"
    with pytest.raises(ValueError, match="provenance"):
        BookRow(None, 10.0, beta_u=1.12, **kw)
    with pytest.raises(ValueError, match="beta_measure"):
        BookRow(None, 10.0, beta_u=1.1, beta_source="x", beta_measure="Q", **kw)
    row2 = BookRow(None, 10.0, beta_u=1.1, beta_source="garch", beta_measure="P-forecast:garch",
                   **kw)
    assert row2.beta_measure == "P-forecast:garch"


@pytest.mark.parametrize("over, match", [
    (dict(quantity=np.inf), "quantity"),
    (dict(quantity=np.nan), "quantity"),
    (dict(quantity="5"), "quantity"),
    (dict(quantity=np.array([1.0, 2.0])), "quantity"),
    (dict(instrument="SPY"), "instrument"),
    (dict(instrument_id=""), "instrument_id"),
    (dict(underlying_id=None), "underlying_id"),
    (dict(fund_id=""), "fund_id"),
    (dict(structure_id=3), "structure_id"),
    (dict(as_of="2026-11-20"), "time of day"),
    (dict(multiplier=50.0), "multiplier"),
    (dict(beta_u=np.inf, beta_source="x"), "beta_u"),
])
def test_book_row_validation(over, match):
    kw = dict(instrument=_opt(), quantity=1.0, instrument_id="X", underlying_id="U",
              as_of="2026-11-20T21:00:00Z")
    kw.update(over)
    with pytest.raises(ValueError, match=match):
        BookRow(**kw)


def test_book_row_shares_multiplier_override_must_be_positive():
    kw = dict(instrument_id="X", underlying_id="X", as_of="2026-11-20T21:00:00Z")
    assert BookRow(None, 1.0, multiplier=10.0, **kw).multiplier == 10.0
    with pytest.raises(ValueError, match="multiplier"):
        BookRow(None, 1.0, multiplier=0.0, **kw)
