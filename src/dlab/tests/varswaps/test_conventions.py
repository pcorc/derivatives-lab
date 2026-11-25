"""Tests for ``dlab.varswaps.conventions``: unit factors, unit helpers, expected observations and
``VarSwapTerms`` (Phase 5 contract §4.1, §4.6; decision V8).

Goldens: exact arithmetic (0.04 decimal variance = 400 var pts = 20 vol pts), the ``_p5_oracle``
G05 / G10 constants (N_var 2,500 from N_vega 100,000 at K 20; cap level (2.5 K)^2 = 2,500 var pts)
and business-day counts from an independent stdlib weekday loop (``_weekday_count``), never from
the code under test. ``expected_observations`` vs ``core.daycount.busdays_between`` is a wiring
test.

Sources: SPEC_variance_swaps §3.0, §3.8; catalog VS.C01, VS.C13; ERRATA VS-12, VS14 (verified
claim); contract §0.3 V8, V10, §0.5, §4.1, §4.6.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import math
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.daycount import SESSIONS_PER_YEAR, busdays_between
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.varswaps import conventions as cv
from dlab.varswaps.conventions import (
    CAP_MULTIPLE, DEFAULT_ANNUALIZATION, UNITS, VAR_POINTS_PER_UNIT, VOL_POINTS_PER_UNIT,
    VarSwapTerms, expected_observations, from_var_points, from_vol_points, to_var_points,
    to_vol_points,
)

G05 = O.GOLDENS["G05,G10"].values


def _weekday_count(start: str, end: str, holidays=(), weekdays=(0, 1, 2, 3, 4)) -> int:
    """Independent count of sessions d with start < d <= end (stdlib dates only)."""
    s, e = _dt.date.fromisoformat(start), _dt.date.fromisoformat(end)
    hol = {_dt.date.fromisoformat(h) for h in holidays}
    n, d = 0, s + _dt.timedelta(days=1)
    while d <= e:
        if d.weekday() in weekdays and d not in hol:
            n += 1
        d += _dt.timedelta(days=1)
    return n


def _terms(**kw):
    base = dict(strike_vol_pts=20.0, notional_vega=100_000.0)
    base.update(kw)
    return VarSwapTerms(**base)


# --------------------------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------------------------- #
def test_constants_values_and_types():
    assert_close(VAR_POINTS_PER_UNIT, 1e4, rtol=1e-15)
    assert_close(VOL_POINTS_PER_UNIT, 100.0, rtol=1e-15)
    assert_close(CAP_MULTIPLE, 2.5, rtol=1e-15)
    assert type(DEFAULT_ANNUALIZATION) is int and DEFAULT_ANNUALIZATION == 252
    # the variance-swap annualization agrees with the library's session count (conventions §1)
    assert DEFAULT_ANNUALIZATION == SESSIONS_PER_YEAR
    # var pts are vol pts squared: 1e4 = 100^2 (exact)
    assert_close(VAR_POINTS_PER_UNIT, VOL_POINTS_PER_UNIT**2, rtol=1e-15)


def test_units_mapping_is_read_only_and_names_the_contract_units():
    assert isinstance(UNITS, MappingProxyType)
    for key in ("var_pts", "vol_pts", "usd", "notional_vega", "notional_variance", "var_vega",
                "vol_vega_raw"):
        assert key in UNITS and isinstance(UNITS[key], str) and UNITS[key].strip(), key
    with pytest.raises(TypeError):
        UNITS["var_pts"] = "x"  # type: ignore[index]


# --------------------------------------------------------------------------------------------- #
# unit helpers (R1)
# --------------------------------------------------------------------------------------------- #
def test_unit_round_trip_decimal_var_points_vol_points():
    assert_close(to_var_points(0.04), 400.0, rtol=1e-15, label="0.04 -> 400 var pts")
    assert_close(from_var_points(400.0), 0.04, rtol=1e-15, label="400 var pts -> 0.04")
    assert_close(to_vol_points(math.sqrt(0.04)), 20.0, rtol=1e-15, label="0.2 -> 20 vol pts")
    assert_close(from_vol_points(20.0), 0.2, rtol=1e-15, label="20 vol pts -> 0.2")
    # var pts = vol pts squared through both routes
    assert_close(to_var_points(0.04), to_vol_points(0.2) ** 2, rtol=1e-15)
    x = np.array([0.0, 0.0123, 0.04, 0.25, 1.7])
    assert_close(from_var_points(to_var_points(x)), x, rtol=1e-15, atol=1e-300)
    assert_close(from_vol_points(to_vol_points(x)), x, rtol=1e-15, atol=1e-300)


def test_asymmetric_magnitudes_catch_transposed_units():
    """A decimal variance and a var-pt value differ by 1e4, a vol and a vol pt by 100: a
    transposition fails loudly (spec §10 risk)."""
    assert_close(to_var_points(0.04) / to_vol_points(0.04), 100.0, rtol=1e-14)
    # a decimal variance read as a vol (0.04 -> 4 vol pts -> 16 var pts) is 25x off, not close
    assert to_var_points(0.04) > 20.0 * to_vol_points(0.04) ** 2


def test_unit_helpers_follow_r1():
    for f in (to_var_points, from_var_points, to_vol_points, from_vol_points):
        assert type(f(0.5)) is float
        assert type(f(np.float64(0.5))) is float
        out1 = f(np.array([0.5]))
        assert isinstance(out1, np.ndarray) and out1.shape == (1,)
        out2 = f(np.full((2, 3), 0.5))
        assert out2.shape == (2, 3) and out2.dtype == np.float64


def test_unit_helpers_input_policy():
    for f, name in ((to_var_points, "var_decimal"), (from_var_points, "var_pts"),
                    (to_vol_points, "vol_decimal"), (from_vol_points, "vol_pts")):
        for bad in (math.inf, -math.inf, np.array([1.0, np.inf])):
            with pytest.raises(ValueError, match=name):
                f(bad)
        with pytest.raises(ValueError, match=name):
            f(None)
        with pytest.raises(ValueError, match=name):
            f("0.04")
        # missing values propagate (L10); signed differences are allowed (e.g. a bias in var pts)
        assert math.isnan(f(math.nan))
        assert f(-0.01) < 0.0


# --------------------------------------------------------------------------------------------- #
# expected observations
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("start,end,holidays", [
    ("2026-01-02", "2026-01-09", ()),
    ("2026-01-02", "2026-01-09", ("2026-01-07",)),
    ("2026-11-24", "2026-12-24", ()),
    ("2026-11-24", "2026-12-24", ("2026-11-26",)),
    ("2026-11-24", "2026-12-24", ("2026-11-26", "2026-11-28")),   # a Saturday holiday: no effect
    ("2026-01-02", "2026-01-02", ()),
])
def test_expected_observations_counts_closes_in_half_open_interval(start, end, holidays):
    n = expected_observations(start, end, holidays)
    assert type(n) is int
    assert n == _weekday_count(start, end, holidays)


def test_expected_observations_hand_values_and_weekmask():
    assert expected_observations("2026-01-02", "2026-01-09") == 5            # Mon 5 .. Fri 9
    assert expected_observations("2026-01-02", "2026-01-09", ("2026-01-07",)) == 4
    assert expected_observations("2026-11-24", "2026-12-24", ("2026-11-26",)) == 21
    # Monday-Saturday sessions add Saturday 2026-01-03
    assert expected_observations("2026-01-02", "2026-01-09", weekmask="1111110") == 6
    assert expected_observations("2026-01-02", "2026-01-09", weekmask="1111110") == \
        _weekday_count("2026-01-02", "2026-01-09", weekdays=(0, 1, 2, 3, 4, 5))


def test_wiring_expected_observations_equals_busdays_between_inclusive_end():
    s, e, h = "2026-11-24", "2027-05-21", ("2026-11-26", "2026-12-25", "2027-01-01")
    assert expected_observations(s, e, h) == int(busdays_between(s, e, h, inclusive="end"))


def test_expected_observations_refuses_bad_intervals():
    with pytest.raises(ValueError):
        expected_observations("2026-01-09", "2026-01-02")
    with pytest.raises(ValueError):
        expected_observations("NaT", "2026-01-02")
    with pytest.raises(ValueError):
        expected_observations(["2026-01-02", "2026-01-05"], "2026-01-09")


# --------------------------------------------------------------------------------------------- #
# VarSwapTerms
# --------------------------------------------------------------------------------------------- #
def test_terms_from_vega_notional_g05():
    t = _terms()
    assert_close(t.N_var, G05["notional_variance"], rtol=1e-12, label="N_var (G05)")
    assert_close(t.N_vega, G05["notional_vega"], rtol=1e-12, label="N_vega")
    assert_close(t.strike_var_pts, 400.0, rtol=1e-15)
    assert t.cap_level_var_pts is None
    assert t.n_expected is None
    assert t.A == 252 and t.capped is False
    for v in (t.N_var, t.N_vega, t.strike_var_pts):
        assert type(v) is float


def test_terms_from_variance_notional_and_sign_is_the_side():
    t = VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0)
    assert_close(t.N_vega, 100_000.0, rtol=1e-12)          # N_vega = 2 K N_var (VS1)
    assert_close(t.N_var, 2500.0, rtol=1e-15)
    short = VarSwapTerms(strike_vol_pts=20.0, notional_variance=-2500.0)
    assert_close(short.N_vega, -100_000.0, rtol=1e-12)
    short_v = VarSwapTerms(strike_vol_pts=20.0, notional_vega=-100_000.0)
    assert_close(short_v.N_var, -2500.0, rtol=1e-12)


def test_terms_asymmetric_notional_round_trip():
    t = VarSwapTerms(strike_vol_pts=37.5, notional_vega=123_456.7)
    assert_close(t.N_var, 123_456.7 / 75.0, rtol=1e-15)
    back = VarSwapTerms(strike_vol_pts=37.5, notional_variance=t.N_var)
    assert_close(back.N_vega, 123_456.7, rtol=1e-15)


def test_cap_level_g10():
    t = _terms(capped=True)
    assert_close(t.cap_level_var_pts, G05["cap_level_var_pts"], rtol=1e-15, label="(2.5K)^2")
    t2 = _terms(capped=True, cap_multiple=3.0)
    assert_close(t2.cap_level_var_pts, 3600.0, rtol=1e-15)
    assert _terms(cap_multiple=3.0).cap_level_var_pts is None    # not capped: no level


def test_transposed_units_guard():
    with pytest.raises(ValueError, match="strike_vol_pts"):
        VarSwapTerms(strike_vol_pts=0.2, notional_vega=100_000.0)
    t = VarSwapTerms(strike_vol_pts=0.2, notional_vega=100_000.0, allow_small_strike=True)
    assert_close(t.strike_var_pts, 0.04, rtol=1e-15)
    with pytest.raises(ValueError, match="allow_small_strike"):
        VarSwapTerms(strike_vol_pts=20.0, notional_vega=1.0, allow_small_strike=1)


@pytest.mark.parametrize("K", [0.0, -20.0, math.nan, math.inf, -math.inf, None, "20", True])
def test_terms_refuse_bad_strike(K):
    with pytest.raises(ValueError, match="strike_vol_pts"):
        VarSwapTerms(strike_vol_pts=K, notional_vega=100_000.0)


def test_terms_need_exactly_one_nonzero_finite_notional():
    with pytest.raises(ValueError, match="notional"):
        VarSwapTerms(strike_vol_pts=20.0)
    with pytest.raises(ValueError, match="notional"):
        VarSwapTerms(strike_vol_pts=20.0, notional_vega=100_000.0, notional_variance=2500.0)
    for name in ("notional_vega", "notional_variance"):
        for bad in (0.0, math.nan, math.inf, -math.inf, "1", True, np.array([1.0, 2.0])):
            with pytest.raises(ValueError, match=name):
                VarSwapTerms(strike_vol_pts=20.0, **{name: bad})


@pytest.mark.parametrize("A", [0, -252, 252.0, 252.5, True, None, math.inf])
def test_terms_refuse_bad_annualization(A):
    with pytest.raises(ValueError, match="A"):
        _terms(A=A)


def test_terms_accept_numpy_integers():
    t = _terms(A=np.int64(260), N_exp=np.int32(21))
    assert type(t.A) is int and t.A == 260
    assert type(t.n_expected) is int and t.n_expected == 21


@pytest.mark.parametrize("N_exp", [0, -3, 21.0, True, math.nan])
def test_terms_refuse_bad_n_exp(N_exp):
    with pytest.raises(ValueError, match="N_exp"):
        _terms(N_exp=N_exp)


def test_terms_n_exp_from_dates_and_agreement():
    t = _terms(start="2026-11-24", end="2026-12-24", holidays=("2026-11-26",))
    assert t.n_expected == 21 == _weekday_count("2026-11-24", "2026-12-24", ("2026-11-26",))
    assert t.N_exp == 21
    t2 = _terms(N_exp=21, start="2026-11-24", end="2026-12-24", holidays=["2026-11-26"])
    assert t2.n_expected == 21
    assert isinstance(t2.holidays, tuple)
    with pytest.raises(ValueError, match="N_exp"):
        _terms(N_exp=22, start="2026-11-24", end="2026-12-24", holidays=("2026-11-26",))
    # no holiday list: 22 sessions
    assert _terms(start="2026-11-24", end="2026-12-24").n_expected == 22


def test_terms_dates_need_both_ends_and_a_positive_count():
    with pytest.raises(ValueError, match="end"):
        _terms(start="2026-11-24")
    with pytest.raises(ValueError, match="start"):
        _terms(end="2026-12-24")
    with pytest.raises(ValueError):
        _terms(start="2026-12-24", end="2026-11-24")
    with pytest.raises(ValueError, match="N_exp"):        # Saturday -> Sunday: 0 sessions
        _terms(start="2026-11-28", end="2026-11-29")
    with pytest.raises(ValueError, match="holidays"):
        _terms(N_exp=3, holidays=("2026-11-26",))                     # holidays without dates


@pytest.mark.parametrize("cm", [0.5, 0.0, -2.5, math.nan, math.inf, "2.5", True])
def test_terms_refuse_bad_cap_multiple(cm):
    with pytest.raises(ValueError, match="cap_multiple"):
        _terms(cap_multiple=cm)


def test_terms_refuse_non_bool_capped():
    with pytest.raises(ValueError, match="capped"):
        _terms(capped="yes")


def test_terms_are_frozen_keyword_only_value_types():
    t = _terms(N_exp=21)
    with pytest.raises(dataclasses.FrozenInstanceError):
        t.strike_vol_pts = 25.0  # type: ignore[misc]
    with pytest.raises(TypeError):
        VarSwapTerms(20.0, 100_000.0)  # type: ignore[misc]
    # a value / specification type keeps eq=True (contract §0.5) and is hashable
    assert t == _terms(N_exp=21)
    assert hash(t) == hash(_terms(N_exp=21))
    assert t != _terms(N_exp=22)
    assert type(t.strike_vol_pts) is float and type(t.notional_vega) is float
    assert t.notional_variance is None


def test_module_exports():
    for name in ("VAR_POINTS_PER_UNIT", "VOL_POINTS_PER_UNIT", "DEFAULT_ANNUALIZATION",
                 "CAP_MULTIPLE", "UNITS", "to_var_points", "from_var_points", "to_vol_points",
                 "from_vol_points", "expected_observations", "VarSwapTerms"):
        assert name in cv.__all__, name
