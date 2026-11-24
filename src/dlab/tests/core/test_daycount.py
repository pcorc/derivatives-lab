"""Validation tests for dlab.core.daycount (Phase 2 contract §7; catalog MS.C40; ERRATA DO-11, GV-15,
HP-10, VS-04).

Golden values are hand-counted calendars (days between two dates, business days in a listed week)
or closed-form arithmetic, never output of the code under test.
"""
from __future__ import annotations

import datetime as dt
import warnings

import numpy as np
import pytest

from dlab.core import daycount as dc
from dlab.tests._helpers import assert_close


# --------------------------------------------------------------------------------------------- #
# year_fraction: ACT/365F
# --------------------------------------------------------------------------------------------- #
def test_ticket_b_tau_is_367_over_365():
    """DO spec §2 / ERRATA DO-11: Ticket B 2026-05-19 -> 2027-05-21 is 367 days, tau = 1.0055."""
    tau = dc.year_fraction("2026-05-19", "2027-05-21")
    assert isinstance(tau, float)
    assert_close(tau, 367.0 / 365.0, rtol=1e-15)
    assert_close(tau, 1.0055, atol=5e-5)


def test_ticket_a_tau_is_364_over_365():
    """ERRATA DO (Ticket A, 2026-07-17 -> 2027-07-16): 364 days, not the mock's T = 1.0."""
    assert_close(dc.year_fraction(dt.date(2026, 7, 17), dt.date(2027, 7, 16)), 364 / 365, rtol=1e-15)


@pytest.mark.parametrize("start, end, days", [
    ("2026-01-01", "2026-12-31", 364),
    ("2027-12-31", "2028-12-31", 366),        # leap year: ACT/365F is not ACT/ACT
    ("2028-02-28", "2028-03-01", 2),
    ("2026-11-23", "2026-11-23", 0),
])
def test_actual_days_over_365(start, end, days):
    assert_close(dc.year_fraction(start, end), days / 365.0, rtol=1e-15, atol=1e-300)


def test_accepted_input_types_agree():
    want = 367 / 365
    for s, e in [
        ("2026-05-19", "2027-05-21"),
        (dt.date(2026, 5, 19), dt.date(2027, 5, 21)),
        (dt.datetime(2026, 5, 19), dt.datetime(2027, 5, 21)),
        (np.datetime64("2026-05-19"), np.datetime64("2027-05-21")),
        (np.datetime64("2026-05-19T00:00:00.000000000"), np.datetime64("2027-05-21", "s")),
    ]:
        assert_close(dc.year_fraction(s, e), want, rtol=1e-15)


def test_time_of_day_is_respected():
    # 2026-05-19 16:00 -> 2027-05-21 09:30 = 366 days + 17.5 h
    tau = dc.year_fraction("2026-05-19T16:00", "2027-05-21T09:30")
    assert_close(tau, (366 + 17.5 / 24) / 365, rtol=1e-15)
    # minute resolution intraday: 1 hour
    assert_close(dc.year_fraction(dt.datetime(2026, 11, 23, 9, 30), dt.datetime(2026, 11, 23, 10, 30)),
                 1 / (24 * 365), rtol=1e-14)


def test_one_day_tau_error_on_30d_rate_is_about_17bp():
    """ERRATA HP-10: a one-day tau error on a 30-day box/curve rate biases it by ~+17.2bp."""
    df = np.exp(-0.05 * 30 / 365)
    r_right = -np.log(df) / dc.year_fraction("2026-01-01", "2026-01-31")
    r_wrong = -np.log(df) / dc.year_fraction("2026-01-01", "2026-01-30")
    assert_close((r_wrong - r_right) * 1e4, 17.24, atol=0.05)


def test_at_time_sets_explicit_expiry_time_of_day():
    # SPX PM-settled expiry at 16:00 vs AM-settled at 09:30 on the same date
    pm = dc.at_time("2027-05-21", "16:00")
    am = dc.at_time("2027-05-21", dt.time(9, 30))
    assert pm == np.datetime64("2027-05-21T16:00")
    assert am == np.datetime64("2027-05-21T09:30")
    val = dc.at_time("2026-05-19", "16:00")
    assert_close(dc.year_fraction(val, pm) - dc.year_fraction(val, am), 6.5 / 24 / 365, rtol=1e-12)
    arr = dc.at_time(["2027-05-21", "2027-06-18"], np.timedelta64(16, "h"))
    assert arr.shape == (2,)
    assert arr[1] == np.datetime64("2027-06-18T16:00")
    assert dc.at_time("2027-05-21", "16:00:30.5") == np.datetime64("2027-05-21T16:00:30.500")


@pytest.mark.parametrize("bad", ["24:00", "-01:00", "9h30", np.timedelta64(25, "h"), 16, None])
def test_at_time_rejects_bad_time_of_day(bad):
    with pytest.raises(ValueError, match="time_of_day"):
        dc.at_time("2027-05-21", bad)


def test_at_time_rejects_dates_that_already_carry_a_time():
    with pytest.raises(ValueError, match="already"):
        dc.at_time("2027-05-21T09:30", "16:00")


def test_act360_basis():
    assert_close(dc.year_fraction("2026-01-01", "2026-01-31", basis="ACT/360"), 30 / 360, rtol=1e-15)
    with pytest.raises(ValueError, match="basis"):
        dc.year_fraction("2026-01-01", "2026-01-31", basis="30/360")


def test_vectorized_broadcasting_and_r1_shapes():
    starts = np.array(["2026-05-19", "2026-07-17"], dtype="datetime64[D]")
    ends = np.array([["2027-05-21"], ["2027-07-16"]], dtype="datetime64[D]")
    out = dc.year_fraction(starts, ends)
    assert isinstance(out, np.ndarray) and out.shape == (2, 2) and out.dtype == np.float64
    assert_close(out, [[367 / 365, 308 / 365], [423 / 365, 364 / 365]], rtol=1e-15)
    one = dc.year_fraction(["2026-05-19"], "2027-05-21")
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    assert isinstance(dc.year_fraction(np.datetime64("2026-05-19"), "2027-05-21"), float)


def test_nat_propagates_to_nan_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = dc.year_fraction(np.array(["2026-05-19", "NaT"], dtype="datetime64[D]"), "2027-05-21")
        assert_close(out[0], 367 / 365, rtol=1e-15)
        assert np.isnan(out[1])
        assert np.isnan(dc.year_fraction(np.datetime64("NaT", "D"), "2027-05-21"))


def test_negative_interval_raises_unless_allowed():
    with pytest.raises(ValueError, match="end .* before start"):
        dc.year_fraction("2027-05-21", "2026-05-19")
    with pytest.raises(ValueError, match="end .* before start"):
        dc.year_fraction(["2026-01-01", "2027-05-21"], "2026-05-19")
    assert_close(dc.year_fraction("2027-05-21", "2026-05-19", allow_negative=True), -367 / 365,
                 rtol=1e-15)


@pytest.mark.parametrize("bad", [
    None, 5, 3.5, True, np.int64(7), np.timedelta64(3, "D"), ["2026-01-01", None],
    "not a date", object(),
])
def test_non_date_input_raises_naming_argument(bad):
    with pytest.raises(ValueError, match="start"):
        dc.year_fraction(bad, "2027-05-21")


@pytest.mark.parametrize("coarse", ["2026", "2026-05", np.datetime64("2026-05"), np.datetime64(2940, "W")])
def test_coarser_than_day_units_raise(coarse):
    with pytest.raises(ValueError, match="day"):
        dc.year_fraction(coarse, "2027-05-21")


def test_timezone_aware_datetime_and_offset_strings_converted_to_utc():
    ny = dt.timezone(dt.timedelta(hours=-5))
    # 16:00 New York (UTC-5) is 21:00 UTC; the naive end is read as UTC.
    tau = dc.year_fraction(dt.datetime(2026, 11, 23, 16, 0, tzinfo=ny), "2026-11-24T21:00")
    assert_close(tau, 1 / 365, rtol=1e-14)
    with warnings.catch_warnings():
        warnings.simplefilter("error")      # the numpy timezone deprecation path is never hit
        dc.year_fraction(dt.datetime(2026, 11, 23, tzinfo=dt.timezone.utc), "2026-11-24")
    # review m5 (behaviour change): offset / Z strings are converted to UTC, as in dlab.data
    # (they used to raise). 16:00-05:00 = 21:00Z; 16:00Z -> 2026-11-24T00:00 is 8 hours.
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert_close(dc.year_fraction("2026-11-23T16:00-05:00", "2026-11-24T21:00"), 1 / 365,
                     rtol=1e-14)
        assert_close(dc.year_fraction("2026-11-23T16:00Z", "2026-11-24"), 8 / 24 / 365,
                     rtol=1e-14)


def test_to_datetime64_helper():
    out = dc.to_datetime64(["2026-05-19", dt.date(2026, 5, 20), np.datetime64("NaT", "D")])
    assert out.dtype == np.dtype("datetime64[us]") and out.shape == (3,)
    assert np.isnat(out[2])


# --------------------------------------------------------------------------------------------- #
# busdays_between / session_year_fraction
# --------------------------------------------------------------------------------------------- #
def test_busdays_week_hand_counted():
    # Mon 2026-11-23 ... Mon 2026-11-30.  Sessions in (Mon, Mon]: Tue Wed Thu Fri Mon = 5
    # (float so that NaT can propagate as NaN; Python float for scalar inputs, R1)
    assert isinstance(dc.busdays_between("2026-11-23", "2026-11-30"), float)
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30"), 5, atol=1e-12)
    # numpy convention [start, end): Mon Tue Wed Thu Fri = 5
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30", inclusive="start"), 5, atol=1e-12)
    # Sat -> Mon: (Sat, Mon] holds Monday's session; [Sat, Mon) holds none
    assert_close(dc.busdays_between("2026-11-28", "2026-11-30"), 1, atol=1e-12)
    assert_close(dc.busdays_between("2026-11-28", "2026-11-30", inclusive="start"), 0, atol=1e-12)


def test_busdays_explicit_holidays_only():
    # US Thanksgiving 2026-11-26 is NOT known unless listed (no built-in calendar)
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30"), 5, atol=1e-12)
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30", holidays=["2026-11-26"]), 4, atol=1e-12)
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30",
                              holidays=[dt.date(2026, 11, 26), "2026-11-27"]), 3, atol=1e-12)
    # a holiday on a weekend changes nothing
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30", holidays=["2026-11-28"]), 5, atol=1e-12)


def test_busdays_ignore_time_of_day_and_vectorize():
    out = dc.busdays_between("2026-11-23T16:00", ["2026-11-24T09:30", "2026-11-30T16:00", "NaT"])
    assert isinstance(out, np.ndarray) and out.shape == (3,) and out.dtype == np.float64
    assert_close(out[:2], [1.0, 5.0], atol=1e-12)
    assert np.isnan(out[2])


def test_busdays_full_year_against_independent_count():
    start, end = np.datetime64("2026-05-19"), np.datetime64("2027-05-21")
    days = np.arange(start + np.timedelta64(1, "D"), end + np.timedelta64(1, "D"))          # (start, end]
    weekday = (days.astype("datetime64[D]").view("int64") - 4) % 7   # 1970-01-01 is a Thursday
    want = int(np.sum(weekday < 5))
    assert_close(dc.busdays_between(start, end), want, atol=1e-12)
    assert_close(dc.session_year_fraction(start, end), want / 252, rtol=1e-15)
    assert_close(dc.session_year_fraction(start, end, sessions_per_year=260), want / 260, rtol=1e-15)


def test_busdays_negative_interval_and_bad_inputs():
    with pytest.raises(ValueError, match="before start"):
        dc.busdays_between("2026-11-30", "2026-11-23")
    assert_close(dc.busdays_between("2026-11-30", "2026-11-23", allow_negative=True), -5, atol=1e-12)
    with pytest.raises(ValueError, match="inclusive"):
        dc.busdays_between("2026-11-23", "2026-11-30", inclusive="both")
    with pytest.raises(ValueError, match="holidays"):
        dc.busdays_between("2026-11-23", "2026-11-30", holidays=["NaT"])
    with pytest.raises(ValueError, match="holidays"):
        dc.busdays_between("2026-11-23", "2026-11-30", holidays=[20261126])
    for bad in (0, -252, np.inf, np.nan, "252"):
        with pytest.raises(ValueError, match="sessions_per_year"):
            dc.session_year_fraction("2026-11-23", "2026-11-30", sessions_per_year=bad)


def test_weekmask_passthrough():
    # 6-day week (Mon-Sat): (Mon, Mon] = Tue..Sat + Mon = 6
    assert_close(dc.busdays_between("2026-11-23", "2026-11-30", weekmask="1111110"), 6, atol=1e-12)


# --------------------------------------------------------------------------------------------- #
# total_variance_match (ERRATA GV-15)
# --------------------------------------------------------------------------------------------- #
def test_total_variance_match_preserves_integrated_variance():
    """GV-15: sigma_BS^2 * tau_cal must equal the forecast total variance, not sigma_fcst^2 * tau_cal."""
    sig_fcst, n, A = 0.20, 21, 252            # 21-session forecast at 20% on a 252 basis
    tau_cal = 30 / 365
    total = sig_fcst**2 * n / A
    sig = dc.total_variance_match(tau=tau_cal, sigma_annualized=sig_fcst, sessions=n,
                                  sessions_per_year=A)
    assert_close(sig**2 * tau_cal, total, rtol=1e-14)
    assert_close(sig, np.sqrt(0.04 * (21 / 252) / (30 / 365)), rtol=1e-14)
    # same answer from the total variance directly
    assert_close(dc.total_variance_match(total, tau=tau_cal), sig, rtol=1e-15)
    # the naive plug-in is off by the basis ratio (21/252)/(30/365) - 1 = +1.389% (ERRATA VS-04)
    assert_close(sig**2 / sig_fcst**2 - 1, (21 / 252) / (30 / 365) - 1, rtol=1e-12)
    assert_close((21 / 252) / (30 / 365) - 1, 0.01389, atol=5e-6)


def test_total_variance_match_vectorized_and_edges():
    out = dc.total_variance_match(np.array([0.04, 0.0, np.nan]), tau=np.array([1.0, 0.5, 1.0]))
    assert isinstance(out, np.ndarray)
    assert_close(out[:2], [0.2, 0.0], atol=1e-15)
    assert np.isnan(out[2])
    # tau = 0 with zero variance: any sigma prices the payoff; 0 is returned (documented)
    zero = dc.total_variance_match(0.0, tau=0.0)
    assert isinstance(zero, float)
    assert_close(zero, 0.0, atol=1e-300)
    with pytest.raises(ValueError, match="tau = 0"):
        dc.total_variance_match(0.01, tau=0.0)
    with pytest.raises(ValueError, match="total_variance"):
        dc.total_variance_match(-1e-4, tau=1.0)
    with pytest.raises(ValueError, match="tau"):
        dc.total_variance_match(0.04, tau=-1.0)
    with pytest.raises(ValueError, match="finite"):
        dc.total_variance_match(np.inf, tau=1.0)
    with pytest.raises(ValueError, match="exactly one"):
        dc.total_variance_match(0.04, tau=1.0, sigma_annualized=0.2, sessions=21)
    with pytest.raises(ValueError, match="exactly one"):
        dc.total_variance_match(tau=1.0)
    with pytest.raises(ValueError, match="sessions"):
        dc.total_variance_match(tau=1.0, sigma_annualized=0.2)


# --------------------------------------------------------------------------------------------- #
# Phase 2 review fix round
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("dates", [
    ["2026", "2026-06-01"],                                    # the review repro (m1)
    ["2026-06-01", "2026-07"],
    np.array(["2026-06-01", "2026-07"]),
    np.array(["2026-06-01", "2026"], dtype=object),
    [np.datetime64("2026", "Y"), "2026-06-01"],
    [dt.date(2026, 6, 1), np.datetime64("2026-07", "M")],
    ("2026-W23", "2026-06-01"),
])
def test_coarse_dates_rejected_element_by_element(dates):
    """Review m1: one coarse element must not be widened to a day by its neighbours."""
    with pytest.raises(ValueError, match="start"):
        dc.year_fraction(dates, "2027-01-01")


@pytest.mark.parametrize("text, utc", [
    ("2026-11-20T21:00:00Z", "2026-11-20T21:00:00"),
    ("2026-11-20T21:00:00z", "2026-11-20T21:00:00"),
    ("2026-11-20T16:00:00-05:00", "2026-11-20T21:00:00"),
    ("2026-11-20T22:30+01:30", "2026-11-20T21:00:00"),
    ("2026-11-21T02:00:00.250000+05:00", "2026-11-20T21:00:00.25"),
    ("2026-11-20 21:00Z", "2026-11-20T21:00:00"),
])
def test_offset_and_z_strings_convert_to_utc_like_the_data_schemas(text, utc):
    """Review m5: one UTC parser. daycount reads 'Z' / offset strings exactly as
    dlab.data.schemas.to_utc_instant does (expected UTC instants computed by hand)."""
    from dlab.data.schemas import to_utc_instant

    want = np.datetime64(utc, "us")
    assert dc.to_datetime64(text) == want
    assert to_utc_instant(text) == want
    arr = dc.to_datetime64(np.array([text, "2026-11-21T21:00:00"]))
    assert arr[0] == want
    assert_close(dc.year_fraction(text, "2026-11-21T21:00:00Z"),
                 (dt.datetime(2026, 11, 21, 21) - dt.datetime.fromisoformat(utc)).total_seconds()
                 / 86400.0 / 365.0, rtol=1e-14)


def test_dividend_schedule_from_dates_accepts_z_and_offset_strings():
    """Review m5: DividendSchedule.from_dates works with the schema-style UTC strings."""
    from dlab.core.curves import DividendSchedule

    ds = DividendSchedule.from_dates("2026-01-02T21:00:00Z",
                                     ["2026-03-15T00:00:00Z", "2026-06-15T09:00-04:00"],
                                     [0.5, 0.5])
    t0 = dt.datetime(2026, 1, 2, 21)
    want = [(dt.datetime(2026, 3, 15) - t0).total_seconds() / 86400 / 365,
            (dt.datetime(2026, 6, 15, 13) - t0).total_seconds() / 86400 / 365]
    assert_close(ds.times, want, rtol=1e-14)


@pytest.mark.parametrize("bad", [None, np.True_, True, "252", 0, -252.0, np.inf, np.nan])
def test_total_variance_match_sessions_per_year_validated_like_session_year_fraction(bad):
    """Review m3: the same type / value check (incl. numpy bools) in both functions."""
    with pytest.raises(ValueError, match="sessions_per_year"):
        dc.total_variance_match(sigma_annualized=0.2, sessions=21, tau=30 / 365,
                                sessions_per_year=bad)
    with pytest.raises(ValueError, match="sessions_per_year"):
        dc.session_year_fraction("2026-05-19", "2027-05-21", sessions_per_year=bad)
