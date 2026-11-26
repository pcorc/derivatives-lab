"""Rolling (trailing) H end to end with the real scaling fit (Phase 6 contract RF7, §8.2 rows "rolling-H
point-in-time (RV.C10)" and "RFSV forecaster / provider"; gate G7 part B).

The look-ahead-free rolling-H variant of the RFSV forecast (catalog RV.C10; spec §3.7 footnote 14, §6.7 "rolling-H
option", §7.3) is ``RFSVForecaster()`` with its defaults: Ĥ and ν̂ from ``roughvol.scaling.fit_scaling`` on log RV
over [max(0, a − 999), a] at the absolute anchors a = 299 + 20j. Rows covered:

* future-perturbation and append: forecasts at origins ≤ t₀ identical (atol 1e-15) through the evaluator;
* the anchors are the absolute indices 299 + 20j, unchanged by appending or by a later ``first_origin``; the
  diagnostics record ``h_anchor`` and the fit window; the (H, ν) used equal ``fit_scaling`` on that window (wiring);
* a trailing Ĥ outside (0.02, 0.45) gives NaN with code ``h_outside_guardrail`` for that origin and the run
  continues (VF7 (b)); this includes Ĥ ≤ 0 (regression: part A returned ``h_outside_domain`` there);
* ``backtest(lookahead="paper")`` gives ``point_in_time=False``, ``H_source="full_sample"``, the whole-sample
  (Ĥ, ν̂) of ``fit_scaling`` and unchanged AR / HAR rows; a whole-sample Ĥ outside the guardrail raises naming
  ``rv``; ``RFSVProvider`` with the trailing fit is call-order invariant;
* performance: a rolling-H backtest with refresh 20 on N 3500 within 20 s (``slow``; the default four models;
  best of at most two runs, the second only after a miss).

The scaling fit is B6's (gate G6); comparisons with it are wiring tests. Simulated inputs come from
``roughvol.rfsv`` (B6); the planted parameters are not goldens here.

Sources: Phase 6 interface contract §0.3 RF7, RF14, VF7, VF12, §0.5 (PIT rule 6), §8.1, §8.2;
SPEC_ROUGH_VOLATILITY §3.7, §6.3, §6.7, §7.3; catalog RV.C04, RV.C10; ERRATA RV-10, RV-27.
"""
from __future__ import annotations

import time
import warnings

import numpy as np
import pytest

from dlab.data.schemas import RVSeries
from dlab.roughvol import benchmarks as B
from dlab.roughvol import evaluate as E
from dlab.roughvol.forecast import HURST_GUARDRAIL, RFSVForecaster, RFSVProvider
from dlab.roughvol.rfsv import daily_proxy, simulate_rfsv
from dlab.roughvol.scaling import fit_scaling
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.volforecast.base import ForecastInput
from dlab.volforecast.evaluation import rolling_origin


def rough_rv(n_days: int, seed_index: int = 0, base: int = 7701) -> np.ndarray:
    seed = independent_seeds(4, base=base)[seed_index]
    paths = simulate_rfsv(n_days, H=0.14, nu=0.3, alpha=5e-4, m=-5.0, steps_per_day=8, seed=seed)
    return np.asarray(daily_proxy(paths, kind="full").values[0])


def iid_rv(n: int, seed: int) -> np.ndarray:
    return np.exp(np.log(1e-4) + 0.5 * np.random.default_rng(seed).standard_normal(n))


def scaling_H_nu(s: np.ndarray) -> tuple[float, float]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fit = fit_scaling(s, input_scale="log_rv")
    return float(fit.H), float(fit.nu)


def win(rv, t):
    return ForecastInput(origin_index=t, rv=np.asarray(rv)[:t + 1], rv_measure="P")


# --------------------------------------------------------------------------------------------- #
# anchors, windows and the fit used
# --------------------------------------------------------------------------------------------- #
def test_the_forecasters_default_delta_grid_is_the_scaling_default():
    """forecast.py keeps a local copy of the Δ grid so that it does not import scaling at module level (part A
    deviation); it must stay equal to ``roughvol.scaling.DEFAULT_DELTAS`` (contract §7.1)."""
    from dlab.roughvol import scaling
    assert RFSVForecaster().scaling_deltas == tuple(scaling.DEFAULT_DELTAS)


def test_anchor_window_and_fit_wiring():
    rv = rough_rv(1400)
    s = np.log(rv)
    f = RFSVForecaster()
    for t, a in ((299, 299), (318, 299), (319, 319), (777, 759), (1398, 1379), (1399, 1399)):
        fr = f.forecast(win(rv, t), 5, refit=False)
        lo = max(0, a - 999)
        assert fr.diagnostics["h_anchor"] == a and fr.diagnostics["h_window"] == (lo, a)
        H, nu = scaling_H_nu(s[lo:a + 1])
        assert_close(fr.params["H"], H, rtol=1e-15, label=f"H at anchor {a}")
        assert_close(fr.params["nu"], nu, rtol=1e-15, label=f"nu at anchor {a}")
        ref = RFSVForecaster(H=H, nu=nu, params_provenance="given_ex_ante").forecast(win(rv, t), 5, refit=False)
        assert_close(fr.variance, ref.variance, rtol=1e-15, label=f"forecast at {t}")
        assert fr.point_in_time is True and fr.diagnostics["params_provenance"] == "trailing"
    fr = f.forecast(win(rv, 298), 5, refit=False)
    assert fr.diagnostics["code"] == "insufficient_history" and np.isnan(fr.variance).all()


def test_anchors_are_absolute_and_survive_append_and_a_later_first_origin():
    rv = rough_rv(560, 1)
    longer = np.concatenate([rv, rough_rv(560, 2)[:60]])
    models = lambda: {"rfsv": RFSVForecaster()}                    # noqa: E731
    a = E.backtest(rv, horizons=(1, 5), window=300, models=models())
    b = E.backtest(longer, horizons=(1, 5), window=300, models=models())
    c = E.backtest(rv, horizons=(1, 5), window=300, models=models(), first_origin=337)
    for bt in (a, b, c):
        anchors = list(bt.diagnostics["h_refresh_log"]["rfsv"])
        assert anchors and all((k - 299) % 20 == 0 and k >= 299 for k in anchors), anchors
        assert bt.H_source == "trailing" and bt.point_in_time is True
    la, lb, lc = (bt.diagnostics["h_refresh_log"]["rfsv"] for bt in (a, b, c))
    for k, v in la.items():
        assert_close(lb[k], v, rtol=1e-15, label=f"append, anchor {k}")
        if k in lc:
            assert_close(lc[k], v, rtol=1e-15, label=f"first_origin, anchor {k}")
    assert min(lc) == 319                                           # origin 337 uses the anchor 319, not 337
    common = c.diagnostics["origins"]
    i0 = int(np.searchsorted(a.diagnostics["origins"], common[0]))
    for h in (1, 5):
        assert_close(c.diagnostics["forecasts"]["rfsv"][h], a.diagnostics["forecasts"]["rfsv"][h][i0:],
                     atol=1e-15, rtol=0.0)


@pytest.mark.parametrize("variant", ["perturb", "append"])
def test_trailing_h_future_perturbation_and_append_through_the_evaluator(variant):
    rv = rough_rv(600, 3)
    t0 = 470
    if variant == "perturb":
        other = rv.copy()
        other[t0 + 1:] = other[t0 + 1:][::-1] * 1.9
    else:
        other = np.concatenate([rv, rough_rv(600, 1)[:80]])
    kw = dict(horizon=5, window=300)
    base = rolling_origin({"rfsv": RFSVForecaster()}, rv=rv, **kw)
    res = rolling_origin({"rfsv": RFSVForecaster()}, rv=other, **kw)
    keep = base.origins <= t0
    k = int(keep.sum())
    assert np.array_equal(res.origins[:k], base.origins[keep])
    assert_close(res.variance["rfsv"][:k], base.variance["rfsv"][keep], atol=1e-15, rtol=0.0)
    assert res.point_in_time is True


# --------------------------------------------------------------------------------------------- #
# guardrail (VF7 (b)) with the real fit
# --------------------------------------------------------------------------------------------- #
def test_trailing_h_outside_the_guardrail_is_nan_and_the_run_continues():
    """iid log RV has Ĥ ≈ 0 (some windows Ĥ < 0): each origin whose trailing Ĥ lies outside (0.02, 0.45) is NaN with
    code ``h_outside_guardrail`` (also for Ĥ ≤ 0 — the part-A ordering defect), every other origin is finite."""
    rv = iid_rv(700, 1)
    s = np.log(rv)
    f = RFSVForecaster()
    seen = set()
    lo_g, hi_g = HURST_GUARDRAIL
    for t in range(299, 700, 20):
        fr = f.forecast(win(rv, t), 3, refit=False)
        H, _ = scaling_H_nu(s[max(0, t - 999):t + 1])
        outside = not lo_g < H < hi_g
        seen.add((outside, H <= 0.0))
        if outside:
            assert fr.diagnostics["code"] == "h_outside_guardrail" and np.isnan(fr.variance).all(), (t, H)
        else:
            assert np.isfinite(fr.variance).all() and "code" not in fr.diagnostics
    assert (True, True) in seen                                     # the fixture reaches Ĥ <= 0
    bt = E.backtest(rv, horizons=(1,), window=300, models={"rfsv": RFSVForecaster(),
                                                           "ar5": B.ARForecaster(5, window=300)})
    i = bt.model_id.index("rfsv")
    assert bt.diagnostics["n_nan_by_row"][i] > 0
    assert set(bt.diagnostics["nan_codes_by_model"]["rfsv"]) == {"h_outside_guardrail"}
    assert bt.n_origins[bt.model_id.index("ar5")] == bt.n_origins[i] + bt.diagnostics["n_nan_by_row"][i]


# --------------------------------------------------------------------------------------------- #
# the paper look-ahead
# --------------------------------------------------------------------------------------------- #
def test_backtest_lookahead_paper():
    rv = rough_rv(900, 0, base=7702)
    H, nu = scaling_H_nu(np.log(rv))
    models = lambda: {"rfsv": RFSVForecaster(), "ar5": B.ARForecaster(5), "har": B.HARForecaster()}   # noqa: E731
    paper = E.backtest(rv, horizons=(1, 5), models=models(), lookahead="paper")
    live = E.backtest(rv, horizons=(1, 5), models=models())
    assert paper.point_in_time is False and paper.lookahead == "paper" and paper.H_source == "full_sample"
    assert live.point_in_time is True and live.H_source == "trailing"
    assert_close(paper.diagnostics["paper_fit"]["H_hat"], H, rtol=1e-15)
    assert_close(paper.diagnostics["paper_fit"]["nu_hat"], nu, rtol=1e-15)
    fixed = E.backtest(rv, horizons=(1, 5), models={"rfsv": RFSVForecaster(H=H, nu=nu,
                                                                            params_provenance="full_sample")})
    for h in (1, 5):
        assert_close(paper.p_for("rfsv", h), fixed.p_for("rfsv", h), rtol=1e-15)
        for m in ("ar5", "har"):
            assert_close(paper.p_for(m, h), live.p_for(m, h), rtol=1e-15, label=f"{m} stays rolling")
    assert paper.diagnostics["point_in_time_by_model"]["rfsv"] is False


def test_whole_sample_h_outside_the_guardrail_raises_naming_rv():
    rv = iid_rv(700, 1)
    H, _ = scaling_H_nu(np.log(rv))
    assert not HURST_GUARDRAIL[0] < H < HURST_GUARDRAIL[1]
    with pytest.raises(ValueError, match=r"^rv"):
        E.backtest(rv, horizons=(1,), window=300, models={"rfsv": RFSVForecaster()}, lookahead="paper")
    dates = np.busday_offset("2010-01-04", np.arange(700), roll="forward").astype("datetime64[D]")
    with pytest.raises(ValueError, match=r"^rv"):
        RFSVProvider(RVSeries(dates, rv, "iid"), lookahead="paper")


def test_provider_trailing_h_call_order_invariance_and_stamps():
    rv = rough_rv(700, 2, base=7703)
    stamps = (np.busday_offset("2012-01-02", np.arange(700), roll="forward").astype("datetime64[D]")
              + np.timedelta64(21, "h"))
    p_fwd = RFSVProvider(RVSeries(stamps, rv, "rfsv_full_day"))
    days = stamps.astype("datetime64[D]")
    asofs = [days[i] for i in (650, 320, 699, 299, 455)]
    first = {str(a): p_fwd.forecast(a, 5).variance for a in asofs}
    p_rev = RFSVProvider(RVSeries(stamps, rv, "rfsv_full_day"))
    for a in asofs[::-1]:
        assert_close(p_rev.forecast(a, 5).variance, first[str(a)], rtol=1e-15, label=str(a))
    fr = p_fwd.forecast(days[455], 5)                               # a 21:00Z stamp belongs to its UTC date (VF12)
    assert fr.origin == days[455] and fr.diagnostics["h_anchor"] == 439


# --------------------------------------------------------------------------------------------- #
# performance
# --------------------------------------------------------------------------------------------- #
@pytest.mark.slow
@pytest.mark.performance
def test_rolling_h_backtest_n3500_within_20_seconds():
    """Contract §8.2 performance row: the default backtest (trailing-H RFSV, AR(5), AR(10), HAR, refit_every 1,
    2981 origins) on N 3500 within 20 s; scope and bound unchanged.

    Review R4-01: the run takes about 10 s on a quiet machine (2026-11-26, with the per-origin Yule-Walker fast
    path), but wall time doubles or triples under concurrent load (25.8-29.3 s in the G10 serial suite while other
    jobs ran). The time is therefore the best of at most two runs, the second only after a miss (the repo's pattern
    for load-sensitive guards, e.g. distributions/test_law_perf.py); both times are printed. Each run builds fresh
    forecasters, so nothing is cached between runs.
    """
    rv = rough_rv(3500, 3, base=7704)
    times = []
    for _ in range(2):
        t = time.perf_counter()
        bt = E.backtest(rv)
        times.append(time.perf_counter() - t)
        if times[-1] <= 20.0:
            break
    print(f"\nrolling-H backtest N 3500 (rfsv trailing, ar5, ar10, har; refit_every 1): "
          f"{', '.join(f'{x:.2f} s' for x in times)}; {len(bt.diagnostics['h_refresh_log']['rfsv'])} H refreshes\n"
          + bt.table())
    assert min(times) <= 20.0, f"rolling-H backtest took {times} s (budget 20 s, contract §8.2)"
