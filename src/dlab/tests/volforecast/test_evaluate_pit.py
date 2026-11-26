"""Point-in-time behaviour of ``dlab.volforecast.evaluation.evaluate`` (Phase 6 contract §0.5 PIT rules, §6.3, VF7).

Rows covered (the evaluator part of PIT rule (6): every point-in-time component has a future-perturbation and an
append test):

* **future perturbation:** replace the returns after t₀. Every forecast with origin ≤ t₀ is unchanged
  (atol 1e-15, rtol 0). Targets and losses are realized quantities over (t, t + H]: those whose target window
  ends at or before t₀ (t + H ≤ t₀) are unchanged, the others legitimately move. The refit log is unchanged.
* **append:** extending the sample leaves every forecast, target and loss of the earlier origins unchanged, and
  the refit ordinals (anchored to the first origin) too.
* the evaluation ``point_in_time`` flag (VF7): False under ``lookahead="full_sample"`` / ``"paper"`` and under
  ``lookahead=None`` when one forecaster's results are not point in time (per-model flags recorded); True only
  when lookahead is None and every forecast is point in time.
* a series stamped 21:00Z (VF12): the forecast at origin date d uses d's return, and the H = 1 target at d is
  the next session's squared return.

Forecasters: B5 test doubles with stale parameters between refits (``_oracle_b5``).

Sources: Phase 6 interface contract §0.3 VF7, VF12, §0.5 (PIT rules (1)–(6)), §6.1, §6.3; plan §5.3.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.tests._helpers import assert_close
from dlab.tests.volforecast._oracle_b5 import ConstantForecaster, TrailingForecaster, garch_returns
from dlab.volforecast import evaluation as E

N, W, HS = 320, 100, (1, 5)
R = garch_returns(N, seed=(2026, 509))


def _dates(n: int) -> np.ndarray:
    return np.busday_offset("2021-06-01", np.arange(n), roll="forward").astype("datetime64[D]")


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _run(r, **kw):
    f = {"trail": TrailingForecaster(), "slow": TrailingForecaster("slow", phi=0.97, refit_every=35)}
    return E.evaluate(f, returns=ReturnSeries(_dates(r.size), r), proxy="squared_returns", horizons=HS,
                      window=W, refit_every=15, **kw)


@pytest.mark.parametrize("t0", [W - 1, 180, 300])
def test_future_perturbation(t0):
    base = _run(R)
    r2 = R.copy()
    r2[t0 + 1:] = np.random.default_rng([2026, 510]).normal(0.0, 0.025, N - t0 - 1)
    pert = _run(r2)
    o = base.origins
    assert np.array_equal(o, pert.origins)
    assert base.refit_log == pert.refit_log
    for H in HS:
        fc = o <= t0
        realized = o + H <= t0
        for m in ("trail", "slow"):
            assert_close(pert.forecast_tv[m][H][fc], base.forecast_tv[m][H][fc], atol=1e-15,
                         label=f"forecast {m} H {H}")
            for form in ("patton", "normalized", "mse"):
                a, b = pert.loss[m][H][form][realized], base.loss[m][H][form][realized]
                fin = np.isfinite(b)
                assert np.array_equal(np.isfinite(a), fin)
                assert_close(a[fin], b[fin], atol=1e-15, label=f"{form} {m} H {H}")
        assert_close(pert.target_tv[H][realized], base.target_tv[H][realized], atol=1e-15, label=f"target H {H}")
        if (~fc).any():
            assert not np.allclose(pert.forecast_tv["trail"][H][~fc], base.forecast_tv["trail"][H][~fc],
                                   rtol=1e-6, atol=0)


def test_append():
    base = _run(R)
    ext = _run(np.concatenate([R, garch_returns(45, seed=(2026, 511))]))
    m = base.origins.size
    assert np.array_equal(ext.origins[:m], base.origins) and ext.origins.size == m + 45
    for key in ("trail", "slow"):
        assert ext.refit_log[key][:len(base.refit_log[key])] == base.refit_log[key]
    for H in HS:
        assert_close(ext.target_tv[H][:m], base.target_tv[H], atol=1e-15, label=f"target H {H}")
        for key in ("trail", "slow"):
            assert_close(ext.forecast_tv[key][H][:m], base.forecast_tv[key][H], atol=1e-15)
            for form in ("patton", "mse"):
                assert_close(ext.loss[key][H][form][:m], base.loss[key][H][form], atol=1e-15)


@pytest.mark.parametrize("mode", ["full_sample", "paper"])
def test_lookahead_modes_are_never_point_in_time(mode):
    res = _run(R, lookahead=mode)
    assert res.point_in_time is False and res.lookahead == mode
    assert res.diagnostics["point_in_time_by_model"] == {"trail": True, "slow": True}


def test_point_in_time_needs_every_forecast_point_in_time():
    rs = ReturnSeries(_dates(N), R)
    res = E.evaluate({"trail": TrailingForecaster(), "fs": ConstantForecaster(1e-4, "fs", point_in_time=False)},
                     returns=rs, proxy="squared_returns", horizons=HS, window=W)
    assert res.lookahead is None and res.point_in_time is False
    assert res.diagnostics["point_in_time_by_model"] == {"trail": True, "fs": False}
    assert _run(R).point_in_time is True


def test_21z_stamped_series_uses_the_origin_sessions_return():
    dates = _dates(N)
    stamps = dates.astype("datetime64[us]") + np.timedelta64(21, "h")
    spy = ConstantForecaster(1e-4, "spy")
    res = E.evaluate({"spy": spy}, returns=ReturnSeries(stamps, R), proxy="squared_returns", horizons=(1,),
                     window=W)
    assert np.array_equal(res.origin_dates, dates[res.origins])
    for c, t in zip(spy.calls, res.origins):
        assert c["last_date"] == dates[t]
        assert_close(c["returns_last"], R[t], rtol=1e-15)
    assert_close(res.target_tv[1], R[res.origins + 1] ** 2, rtol=1e-15)
