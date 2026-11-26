"""Phase 6 review fixes, area R3-volforecast: regression tests written before the fixes.

* R3-VF-01: ``bridge.forecast_value`` with (asof, expiry) applies the VF12 origin rule: a stale origin (g sessions
  before asof, 0 < g <= ``max_stale_sessions``) uses TV = total_at(g + n) - total_at(g) and flags it; an origin
  after asof raises naming ``forecast``; a gap above the maximum raises naming ``asof``.
* R3-VF-02: a constant NON-zero return series (zero sample variance) raises naming ``returns`` (SPEC_GREEKS §6 edge
  cases; contract §5.3), as the all-zero series already did; so does |r| constant under the zero-mean equation
  (r^2 constant: the variance dynamics are unidentified).
* R3-VF-03: the VF3 look-ahead count follows ``init`` (n for ``"sample_var"``) in ``EWMAForecaster`` and in the
  non-finite-optimizer ``FitResult``.

Expected values are computed by hand from the VF12 / VF3 definitions (contract §0.3, §5.1 stale-origin golden: a
per-session path v_h = h·1e-6, Friday data, Monday asof, Wednesday expiry gives 5e-6), never by the code under test.

Sources: Phase 6 interface contract §0.3 VF3, VF11, VF12, §5.1, §5.3, §6.2; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §6
edge cases; ERRATA GV-15.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core.daycount import year_fraction
from dlab.tests._helpers import assert_close
from dlab.volforecast import bridge as B
from dlab.volforecast import estimation as EST
from dlab.volforecast import garch as G
from dlab.volforecast.base import ForecastInput, ForecastResult
from dlab.volforecast.ewma import EWMAForecaster


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _ramp(origin, H=10):
    """Per-session path v_h = h·1e-6 (so total_at(k) = k(k+1)/2 · 1e-6)."""
    path = np.arange(1, H + 1) * 1e-6
    org = origin if isinstance(origin, int) else np.datetime64(origin)
    return ForecastResult(origin=org, horizons=np.arange(1, H + 1), variance=path, method="provider",
                          model_id="ramp", measure="P-forecast:ramp", n_obs=0, point_in_time=True, lookahead=None,
                          params={})


def _price(fr, asof, expiry, holidays=(), **kw):
    T = float(year_fraction(np.datetime64(asof), np.datetime64(expiry)))
    return B.forecast_value(100.0, 100.0, T, 0.0, fr, asof=asof, expiry=expiry, holidays=holidays, **kw)


# ------------------------------------------------------------------------------------------- R3-VF-01
def test_stale_origin_fri_data_mon_asof_wed_expiry():
    """Contract §5.1 stale-origin golden: g = 1, n = 2, TV = (2 + 3)·1e-6 = 5e-6 (by hand)."""
    d = _price(_ramp("2026-11-20"), "2026-11-23", "2026-11-25").diagnostics
    assert d["n_sessions"] == 2 and d["gap_sessions"] == 1 and d["stale_origin"] is True
    assert_close(d["total_variance"], 5e-6, rtol=1e-15, label="stale-origin TV")
    assert_close(d["sigma_bs"], math.sqrt(5e-6 / (2 / 365)), rtol=1e-14, label="sigma_BS at the stale TV")


def test_origin_equal_to_asof_is_not_stale():
    d = _price(_ramp("2026-11-23"), "2026-11-23", "2026-11-25").diagnostics
    assert d["gap_sessions"] == 0 and d["stale_origin"] is False
    assert_close(d["total_variance"], 3e-6, rtol=1e-15, label="TV = (1 + 2)e-6")


def test_stale_origin_over_a_holiday_gap():
    """Origin Wed 2026-11-25, Thanksgiving Thu 2026-11-26 a holiday, asof Mon 2026-11-30 -> g = 2 (Fri, Mon);
    expiry Wed 2026-12-02 -> n = 2: TV = v_3 + v_4 = 7e-6."""
    d = _price(_ramp("2026-11-25"), "2026-11-30", "2026-12-02", holidays=("2026-11-26",)).diagnostics
    assert d["gap_sessions"] == 2 and d["n_sessions"] == 2
    assert_close(d["total_variance"], 7e-6, rtol=1e-15, label="TV over the holiday gap")


@pytest.mark.parametrize("origin", ["2026-11-24", "2026-12-15"])
def test_origin_after_asof_raises_naming_forecast(origin):
    with pytest.raises(ValueError, match="forecast"):
        _price(_ramp(origin), "2026-11-23", "2026-11-25")


def test_gap_above_max_stale_sessions_raises_naming_asof():
    # origin Mon 2026-11-16, asof Fri 2026-11-20 -> g = 4 > 3
    with pytest.raises(ValueError, match="asof"):
        _price(_ramp("2026-11-16"), "2026-11-20", "2026-11-24")
    d = _price(_ramp("2026-11-16"), "2026-11-20", "2026-11-24", max_stale_sessions=4).diagnostics
    # g = 4, n = 2 (Mon 23, Tue 24): v_5 + v_6 = 11e-6
    assert d["gap_sessions"] == 4
    assert_close(d["total_variance"], 11e-6, rtol=1e-15, label="TV with max_stale_sessions=4")


def test_stale_origin_needs_horizon_g_plus_n():
    # H = 2 covers n = 2 but not g + n = 3
    with pytest.raises(ValueError, match="sessions"):
        _price(_ramp("2026-11-20", H=2), "2026-11-23", "2026-11-25")


def test_max_stale_sessions_validated():
    with pytest.raises(ValueError, match="max_stale_sessions"):
        _price(_ramp("2026-11-23"), "2026-11-23", "2026-11-25", max_stale_sessions=-1)


def test_integer_origin_counts_from_asof():
    """An ordinal origin carries no date: g = 0 (as in base.provider_total_variance)."""
    d = _price(_ramp(499), "2026-11-23", "2026-11-25").diagnostics
    assert d["gap_sessions"] == 0 and d["stale_origin"] is False
    assert_close(d["total_variance"], 3e-6, rtol=1e-15, label="TV for an int origin")


def test_sessions_branch_counts_from_the_origin():
    """sessions=n keeps its documented meaning: n sessions after the forecast's own origin."""
    res = B.forecast_value(100.0, 100.0, 2 / 365, 0.0, _ramp("2026-11-20"), sessions=2)
    assert_close(res.diagnostics["total_variance"], 3e-6, rtol=1e-15, label="TV(2) from the origin")


# ------------------------------------------------------------------------------------------- R3-VF-02
@pytest.mark.parametrize("mean", ["zero", "constant"])
@pytest.mark.parametrize("c", [0.01, -0.02])
def test_constant_nonzero_series_raises_naming_returns(mean, c):
    with pytest.raises(ValueError, match="returns"):
        G.fit(np.full(200, c), G.GarchSpec(mean=mean))


def test_constant_absolute_returns_zero_mean_raises_naming_returns():
    """mean='zero' and r^2 = c^2 for every t: sigma^2_t = c^2 for every (omega, alpha, beta) on the line
    omega = c^2 (1 - alpha - beta), so the likelihood is flat along it (unidentified)."""
    r = np.r_[np.full(100, 0.01), np.full(100, -0.01)]
    with pytest.raises(ValueError, match="returns"):
        G.fit(r, G.GarchSpec(mean="zero"))


# ------------------------------------------------------------------------------------------- R3-VF-03
def test_ewma_forecaster_lookahead_follows_init():
    r = np.random.default_rng(0).normal(0.0, 0.01, 300)
    w = ForecastInput(origin_index=299, returns=r)
    sv = EWMAForecaster(init="sample_var").forecast(w, 1, refit=False)
    bc = EWMAForecaster(init="backcast").forecast(w, 1, refit=False)
    assert sv.diagnostics["n_backcast_lookahead"] == 300          # sample_var: the mean of all n squares
    assert bc.diagnostics["n_backcast_lookahead"] == 75           # backcast: its first 75 returns


@pytest.mark.parametrize("init,expected", [("sample_var", 300), ("backcast", 75)])
def test_nonfinite_fit_lookahead_follows_init(monkeypatch, init, expected):
    r = np.random.default_rng(1).normal(0.0, 0.01, 300)
    real = EST.qmle

    def nonfinite(*a, **k):
        res = dict(real(*a, **k))
        res["params"] = {name: math.nan for name in res["params"]}
        return res

    monkeypatch.setattr(G._est, "qmle", nonfinite)
    f = G.fit(r, init=init)
    assert f.converged is False and f.diagnostics["code"] == "optimizer_nonfinite"
    assert f.diagnostics["n_backcast_lookahead"] == expected
