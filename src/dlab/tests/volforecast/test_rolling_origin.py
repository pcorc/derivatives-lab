"""The rolling-origin engine ``dlab.volforecast.evaluation.rolling_origin`` (Phase 6 contract §6.1, §6.3; VF7, VF12).

Rows covered (contract §6.3 "rolling engine (VF7)"):

* (a) future perturbation: replacing the data after t₀ leaves every forecast with origin ≤ t₀ unchanged
  (atol 1e-15, rtol 0); (b) append: extending the sample leaves the earlier origins unchanged;
* (d) refit ordinals 0, k, 2k, … anchored to the first origin, and a forecaster with its own
  ``refit_every = 1`` is refitted at every origin;
* (e) a forecaster never receives data after the origin (a spy records ``window.dates[-1]``, the origin index
  and the window bounds);
* (f) ``lookahead="full_sample"``: ``point_in_time=False`` and one initial refit whose window is [0, n − 1];
* (g) ``lookahead=None`` with a forecaster whose results carry ``point_in_time=False``: the run is not point in
  time and the per-model flag is recorded;
* (h) a series stamped 21:00Z: the forecast at origin date d uses d's return (VF12 session rule);
* the origin rule (first origin W − 1 or ``min_train`` − 1, ``step``, ``last_origin``, t + H ≤ n − 1), the
  expanding window, per-forecaster ``window`` / ``refit_every`` overrides, the failure policy (a forecaster that
  raises stops the run with the origin in the exception note), the result contract and the input policy.
  (c) — ``PathForecaster`` reproducing hand losses — is in ``test_evaluate.py``.

The forecasters are B5 test doubles (``_oracle_b5``): deterministic, data dependent, with stale parameters
between refits, so a look-ahead or a mis-sliced window changes their numbers.

Sources: Phase 6 interface contract §0.3 VF7, VF12, §0.5 (PIT rules), §6.1, §6.3; plan §5.3 (point in time).
"""
from __future__ import annotations

import dataclasses
import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries, RVSeries
from dlab.tests._helpers import assert_close
from dlab.tests.volforecast._oracle_b5 import (ConstantForecaster, RaisingForecaster, TrailingForecaster,
                                               garch_returns)
from dlab.volforecast import evaluation as E
from dlab.volforecast.base import ForecastResult

N, W, H = 300, 100, 5
R = garch_returns(N)


def _dates(n: int) -> np.ndarray:
    return np.busday_offset("2021-01-04", np.arange(n), roll="forward").astype("datetime64[D]")


DATES = _dates(N)


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


def _run(r, *, k=10, dates=None, **kw):
    rs = ReturnSeries(_dates(r.size) if dates is None else dates, r)
    f = {"trail": TrailingForecaster(refit_every=kw.pop("own_k", None))}
    return E.rolling_origin(f, returns=rs, horizon=H, window=W, refit_every=k, **kw), f["trail"]


# --------------------------------------------------------------------------------------------- #
# (a), (b): future perturbation and append
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("t0", [W - 1, 150, 237])
def test_future_perturbation_leaves_earlier_origins_unchanged(t0):
    base, _ = _run(R)
    r2 = R.copy()
    r2[t0 + 1:] = np.random.default_rng([2026, 505]).normal(0.0, 0.03, N - t0 - 1)
    pert, _ = _run(r2)
    assert np.array_equal(base.origins, pert.origins)
    keep = base.origins <= t0
    assert keep.any()
    for fld in ("variance", "total"):
        assert_close(getattr(pert, fld)["trail"][keep], getattr(base, fld)["trail"][keep], atol=1e-15,
                     label=f"{fld} with origin <= t0")
    later = ~keep
    if later.any():                                              # non-vacuity: later origins do move
        assert not np.allclose(pert.variance["trail"][later], base.variance["trail"][later], rtol=1e-6, atol=0)


def test_append_leaves_earlier_origins_unchanged():
    base, _ = _run(R)
    ext_r = np.concatenate([R, garch_returns(40, seed=(2026, 506))])
    ext, _ = _run(ext_r)
    m = base.origins.size
    assert np.array_equal(ext.origins[:m], base.origins)
    assert ext.origins.size > m
    for fld in ("variance", "total"):
        assert_close(getattr(ext, fld)["trail"][:m], getattr(base, fld)["trail"], atol=1e-15, label=fld)
    assert ext.refit_log["trail"][:len(base.refit_log["trail"])] == base.refit_log["trail"]
    assert np.array_equal(ext.origin_dates[:m], base.origin_dates)


# --------------------------------------------------------------------------------------------- #
# (d) refit schedule; (e) spy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 7, 20])
def test_refit_ordinals_are_anchored_to_the_first_origin(k):
    rf, spy = _run(R, k=k)
    m = rf.origins.size
    expected = tuple(i for i in range(m) if i % k == 0)
    assert rf.refit_log["trail"] == expected
    assert tuple(i for i, c in enumerate(spy.calls) if c["refit"]) == expected
    # a later first origin re-anchors the schedule there (never counted back from the sample end)
    rf2, _ = _run(R, k=k, first_origin=W + 3)
    assert rf2.origins[0] == W + 3 and rf2.refit_log["trail"][0] == 0


def test_forecaster_refit_every_attribute_overrides_the_evaluator():
    rf, spy = _run(R, k=20, own_k=1)
    assert rf.refit_log["trail"] == tuple(range(rf.origins.size))
    assert all(c["refit"] for c in spy.calls)
    assert rf.diagnostics["refit_every_by_model"]["trail"] == 1


def test_spy_never_sees_data_after_the_origin():
    rf, spy = _run(R)
    assert len(spy.calls) == rf.origins.size
    for c, t, d in zip(spy.calls, rf.origins, rf.origin_dates):
        assert c["origin_index"] == t and c["last_date"] == d == DATES[t]
        assert c["start_index"] == t - W + 1 and c["n"] == W
        assert_close(c["last_value"], R[t], rtol=1e-15)


def test_the_window_carries_the_series_label_and_a_q_series_makes_the_forecaster_raise():
    rs = ReturnSeries(DATES, R, measure="Q")
    with pytest.raises(ValueError, match="returns") as ei:
        E.rolling_origin({"trail": TrailingForecaster()}, returns=rs, horizon=H, window=W)
    assert any("origin index 99" in note for note in getattr(ei.value, "__notes__", ()))


# --------------------------------------------------------------------------------------------- #
# (f), (g): look-ahead modes and the point-in-time flag
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("mode", ["full_sample", "paper"])
def test_lookahead_mode_refits_once_on_the_whole_sample(mode):
    rf, spy = _run(R, lookahead=mode)
    assert rf.point_in_time is False and rf.lookahead == mode
    first = spy.calls[0]
    assert first["refit"] is True and first["start_index"] == 0 and first["origin_index"] == N - 1
    assert first["n"] == N
    assert not any(c["refit"] for c in spy.calls[1:])
    assert len(spy.calls) == rf.origins.size + 1
    assert rf.refit_log["trail"] == ()
    assert rf.diagnostics["initial_refit"]["trail"] == {"start_index": 0, "end_index": N - 1}
    # the full-sample parameter is visible in every forecast: theta = mean(r^2) over [0, n - 1]
    theta = float(np.mean(R * R))
    t = int(rf.origins[3])
    assert_close(rf.variance["trail"][3, 0], theta + 0.9 * (R[t] ** 2 - theta), rtol=1e-14)


def test_non_pit_forecasts_make_the_run_non_pit_and_are_recorded_per_model():
    rs = ReturnSeries(DATES, R)
    f = {"trail": TrailingForecaster(), "fs": ConstantForecaster(1e-4, "fs", point_in_time=False)}
    rf = E.rolling_origin(f, returns=rs, horizon=H, window=W)
    assert rf.lookahead is None and rf.point_in_time is False
    assert rf.diagnostics["point_in_time_by_model"] == {"trail": True, "fs": False}
    ok = E.rolling_origin({"trail": TrailingForecaster()}, returns=rs, horizon=H, window=W)
    assert ok.point_in_time is True


# --------------------------------------------------------------------------------------------- #
# (h) VF12 session rule on 21:00Z stamps
# --------------------------------------------------------------------------------------------- #
def test_21z_stamps_map_to_their_utc_session_and_the_origin_uses_that_return():
    stamps = DATES.astype("datetime64[us]") + np.timedelta64(21, "h")
    rs = ReturnSeries(stamps, R)
    spy = ConstantForecaster(1e-4, "spy")
    rf = E.rolling_origin({"spy": spy}, returns=rs, horizon=H, window=W)
    assert rf.origin_dates.dtype == np.dtype("datetime64[D]")
    assert np.array_equal(rf.origin_dates, DATES[rf.origins])
    for c, t in zip(spy.calls, rf.origins):
        assert c["last_date"] == DATES[t]
        assert_close(c["returns_last"], R[t], rtol=1e-15)


def test_two_stamps_on_one_utc_date_raise_naming_returns():
    stamps = DATES[:10].astype("datetime64[us]") + np.timedelta64(21, "h")
    stamps[5] = stamps[4] + np.timedelta64(2, "h")              # 23:00Z the same UTC date as index 4
    rs = ReturnSeries(stamps, R[:10])
    with pytest.raises(ValueError, match="returns"):
        E.rolling_origin({"c": ConstantForecaster(1e-4, "c")}, returns=rs, horizon=1, window=3)


# --------------------------------------------------------------------------------------------- #
# origins, windows, overrides
# --------------------------------------------------------------------------------------------- #
def test_origin_rule_first_step_last_and_horizon_bound():
    rf, _ = _run(R)
    assert np.array_equal(rf.origins, np.arange(W - 1, N - H))
    rf, _ = _run(R, step=4, first_origin=120, last_origin=250)
    assert np.array_equal(rf.origins, np.arange(120, 251, 4))
    assert rf.origins.dtype == np.int64
    assert rf.diagnostics["first_origin"] == 120 and rf.diagnostics["step"] == 4


def test_expanding_window_and_min_train():
    spy = ConstantForecaster(1e-4, "spy")
    rf = E.rolling_origin({"spy": spy}, returns=R, horizon=H, window="expanding", min_train=50)
    assert rf.origins[0] == 49
    for c, t in zip(spy.calls, rf.origins):
        assert c["start_index"] == 0 and c["n"] == t + 1
    with pytest.raises(ValueError, match="min_train"):
        E.rolling_origin({"spy": ConstantForecaster(1e-4, "spy")}, returns=R, horizon=H, window="expanding")


def test_int_window_with_min_train_starts_at_the_later_bound():
    rf = E.rolling_origin({"c": ConstantForecaster(1e-4, "c")}, returns=R, horizon=H, window=50, min_train=80)
    assert rf.origins[0] == 79


def test_forecaster_window_attribute_overrides_the_evaluator():
    short = ConstantForecaster(1e-4, "short", window=30)
    exp = ConstantForecaster(1e-4, "exp", window="expanding")
    rf = E.rolling_origin({"short": short, "exp": exp}, returns=R, horizon=H, window=W)
    assert rf.diagnostics["window_by_model"] == {"short": 30, "exp": "expanding"}
    for c, t in zip(short.calls, rf.origins):
        assert c["start_index"] == t - 29 and c["n"] == 30
    for c, t in zip(exp.calls, rf.origins):
        assert c["start_index"] == 0 and c["n"] == t + 1
    too_long = ConstantForecaster(1e-4, "long", window=W + 20)
    with pytest.raises(ValueError, match="window"):
        E.rolling_origin({"long": too_long}, returns=R, horizon=H, window=W)


def test_rv_input_and_both_series():
    rv = RVSeries(DATES, R * R, "squared_log_return")
    f = TrailingForecaster("rvtrail", use="rv")
    rf = E.rolling_origin({"rvtrail": f}, rv=rv, horizon=H, window=W)
    assert rf.diagnostics["series_measures"] == {"rv": "P"} and rf.diagnostics["rv_estimator"] == "squared_log_return"
    both = E.rolling_origin({"t": TrailingForecaster("t")}, returns=ReturnSeries(DATES, R), rv=rv, horizon=H,
                            window=W)
    assert both.diagnostics["series_measures"] == {"returns": "P", "rv": "P"}
    with pytest.raises(ValueError, match="rv"):
        E.rolling_origin({"t": TrailingForecaster("t")}, returns=ReturnSeries(DATES, R),
                         rv=RVSeries(_dates(N + 1)[1:], R * R, "x"), horizon=H, window=W)
    with pytest.raises(ValueError, match="rv"):
        E.rolling_origin({"t": TrailingForecaster("t")}, returns=R, rv=(R * R)[:-1], horizon=H, window=W)


# --------------------------------------------------------------------------------------------- #
# result contract
# --------------------------------------------------------------------------------------------- #
def test_result_contract_and_labels():
    rs = ReturnSeries(DATES, R)
    f = {"trail": TrailingForecaster(model_id="trail-model"), "c": ConstantForecaster(2e-4, "c")}
    rf = E.rolling_origin(f, returns=rs, horizon=H, window=W, refit_every=10)
    m = rf.origins.size
    assert rf.horizon == H and tuple(rf.variance) == ("trail", "c")
    for key in ("trail", "c"):
        v, tot = rf.variance[key], rf.total[key]
        assert v.shape == (m, H) and tot.shape == (m, H)
        assert not v.flags.writeable and not tot.flags.writeable
        assert_close(tot, np.cumsum(v, axis=1), rtol=1e-15)
        assert rf.log_variance[key] is None
    assert rf.measures["variance"] == ("P-forecast:trail-model", "P-forecast:c")
    assert rf.measures["total"] == rf.measures["variance"]
    assert rf.diagnostics["measure_by_model"] == {"trail": "P-forecast:trail-model", "c": "P-forecast:c"}
    assert rf.point_in_time is True and rf.lookahead is None
    for fld in ("origins", "origin_dates", "horizon", "variance", "total", "log_variance"):
        assert rf.units[fld]
    assert_close(rf.variance["c"], np.full((m, H), 2e-4), rtol=1e-15)
    with pytest.raises(dataclasses.FrozenInstanceError):
        rf.horizon = 2
    with pytest.raises(TypeError):
        rf.variance["c"] = None


def test_nan_forecasts_are_kept_and_counted_with_their_codes():
    f = TrailingForecaster(fail_refits=(0, 1, 2))            # no converged fit before the 4th refit
    rf = E.rolling_origin({"trail": f}, returns=R, horizon=H, window=W, refit_every=10)
    v = rf.variance["trail"]
    assert np.isnan(v[:30]).all() and np.isfinite(v[30:]).all()
    assert rf.diagnostics["n_nan_by_model"]["trail"] == 30
    assert rf.diagnostics["nan_codes_by_model"]["trail"] == {"no_converged_fit": 30}


def test_a_raising_forecaster_stops_the_run_with_the_origin_in_the_note():
    rs = ReturnSeries(DATES, R)
    with pytest.raises(RuntimeError, match="boom") as ei:
        E.rolling_origin({"raiser": RaisingForecaster(at=150)}, returns=rs, horizon=H, window=W)
    notes = getattr(ei.value, "__notes__", ())
    assert any("origin index 150" in n and "raiser" in n and str(DATES[150]) in n for n in notes), notes


class _Bad:
    forecaster_id = "bad"

    def __init__(self, mode):
        self.mode = mode

    def forecast(self, window, horizon, *, refit):
        if self.mode == "type":
            return {"variance": np.ones(horizon)}
        h = horizon - 1 if self.mode == "short" else horizon
        origin = window.origin_index - 1 if self.mode == "origin" else window.origin_index
        return ForecastResult(origin=origin, horizons=np.arange(1, h + 1), variance=np.full(h, 1e-4),
                              method="analytic", model_id="bad", measure="P-forecast:bad", n_obs=window.n,
                              point_in_time=True, lookahead=None, params={})


@pytest.mark.parametrize("mode,match", [("type", "ForecastResult"), ("short", "horizon"), ("origin", "origin")])
def test_invalid_forecaster_results_raise_naming_the_forecaster(mode, match):
    with pytest.raises(ValueError, match=match) as ei:
        E.rolling_origin({"bad": _Bad(mode)}, returns=R, horizon=3, window=W)
    assert "bad" in str(ei.value)


@pytest.mark.parametrize("kw,match", [
    ({"forecasters": {}}, "forecasters"),
    ({"forecasters": {"other": ConstantForecaster(1e-4, "c")}}, "forecasters"),
    ({"forecasters": {"c": object()}}, "forecasters"),
    ({"horizon": 0}, "horizon"),
    ({"horizon": 1.0}, "horizon"),
    ({"window": 0}, "window"),
    ({"window": "rolling"}, "window"),
    ({"window": W, "first_origin": W - 2}, "first_origin"),
    ({"step": 0}, "step"),
    ({"refit_every": 0}, "refit_every"),
    ({"lookahead": "future"}, "lookahead"),
    ({"last_origin": W - 2}, "last_origin"),
    ({"window": N}, "origin"),
    ({"returns": None}, "returns"),
    ({"returns": np.r_[R[:-1], np.nan]}, "returns"),
    ({"returns": RVSeries(DATES, R * R, "x")}, "returns"),
])
def test_input_policy(kw, match):
    args = {"forecasters": {"c": ConstantForecaster(1e-4, "c")}, "returns": R, "horizon": H, "window": W}
    args.update(kw)
    fc = args.pop("forecasters")
    with pytest.raises(ValueError, match=match):
        E.rolling_origin(fc, **args)


def test_forecasters_may_be_a_sequence_keyed_by_forecaster_id():
    rf = E.rolling_origin([ConstantForecaster(1e-4, "a"), ConstantForecaster(2e-4, "b")], returns=R, horizon=1,
                          window=W)
    assert tuple(rf.variance) == ("a", "b")
    with pytest.raises(ValueError, match="forecasters"):
        E.rolling_origin([ConstantForecaster(1e-4, "a"), ConstantForecaster(2e-4, "a")], returns=R, horizon=1,
                         window=W)
