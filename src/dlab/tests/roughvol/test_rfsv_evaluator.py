"""G30: the RFSV forecaster through the volforecast evaluator on the integrated-variance target (Phase 6 contract
§8.2 row G30; IMPLEMENTATION_PLAN §4 Phase 6 "target = integrated variance over (t, t + Δ]"; gate G7 part B).

One seeded ``simulate_rfsv`` path (N 1500, H .14, ν .3, m −5, α 5e-4, steps_per_day 8, S0 100, ``mu=0.0``):
``returns`` are the daily log returns of the session closes, ``rv`` the full-day proxy via
``DailyProxy.to_rvseries`` (same dates). ``volforecast.evaluate({"rfsv": RFSVForecaster(H=.14, nu=.3,
params_provenance="given_ex_ante"), "ewma": EWMAForecaster(), "garch11-normal": GarchForecaster()}, returns=...,
rv=..., horizons=(1, 5, 20), window=500)``:

* targets are Σ proxy over (t, t + H] (checked against an in-test hand sum);
* every forecast label is ``P-forecast:<id>``; ``point_in_time`` is True;
* the RFSV forecast totals equal the forecaster's ``total_at(H)`` on the same window (wiring);
* future-perturbation and append leave every forecast, target and loss with origin ≤ t₀ unchanged (atol 1e-15);
* every loss is finite where the forecast is finite;
* the summary table is printed (no ranking asserted).

The full G30 run (three evaluations including two GARCH refit schedules) is ``slow``; the non-slow version runs the
same checks on N 900 with a GARCH refit every 50 origins.

Sources: Phase 6 interface contract §0.3 RF7, VF6, VF7, VF12, §0.5 (PIT rule 6), §6.1, §8.2 G30;
SPEC_ROUGH_VOLATILITY §3.6, §6.7; catalog RV.C04, RV.C06; ERRATA RV-01, RV-16.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.data.schemas import ReturnSeries
from dlab.roughvol.forecast import RFSVForecaster
from dlab.roughvol.rfsv import daily_proxy, simulate_rfsv
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.volforecast.base import ForecastInput
from dlab.volforecast.evaluation import evaluate
from dlab.volforecast.ewma import EWMAForecaster
from dlab.volforecast.garch import GarchForecaster

HS = (1, 5, 20)


def simulated(n_days: int, seed_index: int = 0):
    """(ReturnSeries, RVSeries) of one seeded RFSV path: closes every 8 steps, full-day σ² proxy, same dates."""
    seed = independent_seeds(2, base=7501)[seed_index]
    paths = simulate_rfsv(n_days, H=0.14, nu=0.3, alpha=5e-4, m=-5.0, steps_per_day=8, S0=100.0, mu=0.0,
                          seed=seed)
    closes = paths.prices[0, ::8]
    assert closes.size == n_days + 1
    rv = daily_proxy(paths, kind="full").to_rvseries()
    returns = ReturnSeries(rv.dates, np.diff(np.log(closes)))
    return returns, rv


def models():
    return {"rfsv": RFSVForecaster(H=0.14, nu=0.3, params_provenance="given_ex_ante"), "ewma": EWMAForecaster(),
            "garch11-normal": GarchForecaster()}


def run(returns, rv, *, garch_refit=None):
    """The evaluator's refit cadence (default 20) drives the GARCH refits; RFSV and EWMA have nothing to refit."""
    return evaluate(models(), returns=returns, rv=rv, horizons=HS, window=500,
                    refit_every=20 if garch_refit is None else garch_refit)


def check_g30(returns, rv, res, *, t0, garch_refit=None):
    proxy = np.asarray(rv.values)
    o = res.origins
    for h in HS:
        hand = np.array([proxy[t + 1:t + 1 + h].sum() for t in o])
        assert_close(res.target_tv[h], hand, rtol=1e-14, label=f"target H {h}")
    assert res.point_in_time is True
    assert res.measures["forecast_tv"] == ("P-forecast:rfsv", "P-forecast:ewma", "P-forecast:garch11-normal")
    for m in ("rfsv", "ewma", "garch11-normal"):
        for h in HS:
            fc = res.forecast_tv[m][h]
            ok = np.isfinite(fc)
            assert ok.all(), (m, h)
            for kind in ("patton", "normalized", "mse"):
                loss = res.loss[m][h][kind]
                good = ok & (res.target_tv[h] > 0.0) if kind == "normalized" else ok
                assert np.isfinite(loss[good]).all(), (m, h, kind)
    # wiring: the RFSV totals are the forecaster's total_at(H) on the expanding window ending at the origin
    f = RFSVForecaster(H=0.14, nu=0.3, params_provenance="given_ex_ante")
    for i in (0, o.size // 2, o.size - 1):
        t = int(o[i])
        fr = f.forecast(ForecastInput(origin_index=t, rv=np.asarray(rv.values)[:t + 1], rv_measure="P"), 20,
                        refit=False)
        for h in HS:
            assert_close(res.forecast_tv["rfsv"][h][i], fr.total_at(h), rtol=1e-14, label=f"rfsv total {t} {h}")
    # future-perturbation and append
    n = proxy.size
    r_val = np.asarray(returns.values)
    pert_r = r_val.copy()
    pert_r[t0 + 1:] *= -1.7
    pert_v = proxy.copy()
    pert_v[t0 + 1:] *= 2.5
    extra_r, extra_v = simulated(n + 40, 1)
    from dlab.data.schemas import RVSeries
    dates_long = np.busday_offset("2000-01-03", np.arange(n + 40), roll="forward").astype("datetime64[D]")
    longer_r = ReturnSeries(dates_long, np.concatenate([r_val, np.asarray(extra_r.values)[:40]]))
    longer_v = RVSeries(dates_long, np.concatenate([proxy, np.asarray(extra_v.values)[:40]]), rv.estimator)
    variants = ((ReturnSeries(returns.dates, pert_r), RVSeries(rv.dates, pert_v, rv.estimator)),
                (longer_r, longer_v))
    for r2, v2 in variants:
        res2 = run(r2, v2, garch_refit=garch_refit)
        keep = o <= t0
        k = int(keep.sum())
        assert np.array_equal(res2.origins[:k], o[keep])
        for h in HS:
            for m in ("rfsv", "ewma", "garch11-normal"):
                assert_close(res2.forecast_tv[m][h][:k], res.forecast_tv[m][h][keep], atol=1e-15, rtol=0.0,
                             label=f"forecast {m} {h}")
                assert_close(res2.loss[m][h]["patton"][:k][o[keep] + h <= t0],
                             res.loss[m][h]["patton"][keep][o[keep] + h <= t0], atol=1e-15, rtol=0.0,
                             label=f"loss {m} {h}")
            fully = o[keep] + h <= t0                              # targets entirely before the perturbation
            assert_close(res2.target_tv[h][:k][fully], res.target_tv[h][keep][fully], atol=1e-15, rtol=0.0)


def test_g30_reduced_rfsv_through_the_volforecast_evaluator():
    returns, rv = simulated(900)
    res = run(returns, rv, garch_refit=50)
    check_g30(returns, rv, res, t0=760, garch_refit=50)
    print("\nG30 (reduced, N 900; synthetic RFSV, full-day proxy, integrated-variance target):\n"
          + res.summary_table())


@pytest.mark.slow
def test_g30_rfsv_through_the_volforecast_evaluator():
    returns, rv = simulated(1500)
    res = run(returns, rv)
    check_g30(returns, rv, res, t0=1300)
    print("\nG30 (N 1500; synthetic RFSV, full-day proxy, integrated-variance target):\n" + res.summary_table())
