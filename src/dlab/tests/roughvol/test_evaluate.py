"""The P ratio and ``backtest`` of ``dlab.roughvol.evaluate`` (Phase 6 contract §8.1, §8.2 rows "P ratio",
"backtest targets", G28 "white noise … P ≈ 1"; gate G7 part B).

Rows covered:

* ``p_ratio``: perfect foresight gives P = 0 and the forecast ȳ gives P = 1 (both 1e-14); the whole-sample and the
  expanding denominators against the oracle's ``p_ratio`` (spec §3.7: ȳ the whole-period mean, an evaluation
  normalizer that is labelled, §6.7);
* ``BacktestTable``: shape (one row per horizon × model), per-row labels ("P-forecast:<model>", "P"), ``table()``
  in the Table 5.1 layout, the recorded ``refit_every`` / ``window`` / ``K`` / ``H_source`` / ``lookahead`` /
  ``point_in_time``, and the diagnostics (origins, forecasts, targets, ȳ);
* targets: ``"total_var"`` targets equal Σ_{s=t+1}^{t+Δ} RV_s and the forecasts equal ``total_at(Δ)`` (wiring,
  rtol 1e-14); ``"var"`` uses the point RV and ``variance[Δ−1]``; ``"log_var"`` with a model whose
  ``ForecastResult.log_variance`` is None raises ValueError naming the model;
* point in time: replacing y after origin k leaves every forecast at origins ≤ k bitwise unchanged;
* white noise: AR P ≈ 1 out of sample (spec §6.6);
* input policy (ValueError naming the argument).

The independent per-origin oracle comparison (rtol 1e-10) is ``test_backtest_wiring.py``.

Golden sources: ``dlab.tests._p6_oracle.evaluation.p_ratio`` and in-test numpy sums.

Sources: Phase 6 interface contract §0.3 RF7, RF8, VF7, §0.5, §8.1, §8.2; SPEC_ROUGH_VOLATILITY §3.7, §6.6, §6.7;
catalog RV.C06; ERRATA RV-07, RV-11.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data.schemas import RVSeries
from dlab.roughvol import benchmarks as B
from dlab.roughvol import evaluate as E
from dlab.roughvol.forecast import RFSVForecaster
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import evaluation as OE
from dlab.volforecast.evaluation import PathForecaster

H14 = dict(H=0.14, nu=0.3, params_provenance="given_ex_ante")


def rv_fixture(n: int, seed: int = 20261126) -> np.ndarray:
    return np.exp(OE.horse_race_fixture(n, seed=seed))


def small_models(window: int = 300) -> dict:
    return {"rfsv": RFSVForecaster(**H14), "ar5": B.ARForecaster(5, window=window),
            "har": B.HARForecaster(window=window)}


# --------------------------------------------------------------------------------------------- #
# p_ratio
# --------------------------------------------------------------------------------------------- #
def test_p_ratio_perfect_foresight_and_the_mean_forecast():
    rng = independent_seeds(1, base=7401)[0]
    y = rng.standard_normal(400)
    tgt = y[100:]
    assert_close(E.p_ratio(tgt, tgt.copy()), 0.0, atol=1e-14)
    assert_close(E.p_ratio(tgt, np.full(tgt.size, tgt.mean())), 1.0, rtol=1e-14)
    assert_close(E.p_ratio(tgt, np.full(tgt.size, y.mean()), y_all=y), 1.0, rtol=1e-14)


def test_p_ratio_against_the_oracle_both_denominators():
    rng = independent_seeds(1, base=7402)[0]
    y = rng.standard_normal(600).cumsum() * 0.1
    delta = 5
    origins = np.arange(300, 600 - delta)
    fc = y[origins] + 0.05 * rng.standard_normal(origins.size)
    tgt = y[origins + delta]
    for ybar in ("whole_sample", "expanding"):
        want = OE.p_ratio(y, fc, origins, delta, ybar=ybar)
        got = E.p_ratio(tgt, fc, ybar=ybar, y_all=y, origins=origins)
        assert_close(got, want, rtol=1e-12, label=ybar)


def test_p_ratio_input_policy():
    a = np.arange(5.0)
    with pytest.raises(ValueError, match=r"^y_forecast"):
        E.p_ratio(a, a[:4])
    bad = a.copy()
    bad[2] = np.nan
    with pytest.raises(ValueError, match=r"^y_forecast"):
        E.p_ratio(a, bad)
    with pytest.raises(ValueError, match=r"^y_target"):
        E.p_ratio(bad, a)
    with pytest.raises(ValueError, match=r"^ybar"):
        E.p_ratio(a, a, ybar="sample")
    with pytest.raises(ValueError, match=r"^origins"):
        E.p_ratio(a, a, ybar="expanding", y_all=a)
    with pytest.raises(ValueError, match=r"^y_target"):
        E.p_ratio(np.ones(4), np.zeros(4))                       # targets equal their mean: P undefined


# --------------------------------------------------------------------------------------------- #
# BacktestTable
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def small_run():
    rv = rv_fixture(420)
    return rv, E.backtest(rv, horizons=(1, 5), window=300, models=small_models(), asset="SYN")


def test_table_shape_labels_and_metadata(small_run):
    rv, bt = small_run
    assert bt.model_id == ("rfsv", "ar5", "har", "rfsv", "ar5", "har")
    assert bt.horizon.tolist() == [1, 1, 1, 5, 5, 5] and bt.asset == ("SYN",) * 6
    assert bt.target == ("log_var",) * 6 and bt.p.shape == (6,) and bt.n_origins.tolist() == [420 - 5 - 299] * 6
    assert bt.ybar == "whole_sample" and bt.window == 300 and bt.refit_every == 1 and bt.K == 1000
    assert bt.H_source == "given_ex_ante" and bt.lookahead is None and bt.point_in_time is True
    assert bt.data == "synthetic"
    assert set(bt.measures["p"]) == {"P-forecast:rfsv", "P-forecast:ar5", "P-forecast:har", "P"}
    assert bt.diagnostics["measure_by_row"][1] == ("P-forecast:ar5", "P")
    assert bt.diagnostics["ybar_lookahead"] is True
    for arr in (bt.p, bt.horizon, bt.n_origins):
        assert not arr.flags.writeable
    text = bt.table()
    assert "rfsv" in text and "ar5" in text and "har" in text and "log_var" in text and "synthetic" in text
    assert bt.p_for("ar5", 5) == float(bt.p[4])


def test_log_var_p_equals_the_oracle_p_on_the_recorded_forecasts(small_run):
    rv, bt = small_run
    y = np.log(rv)
    o = bt.diagnostics["origins"]
    for i, (m, h) in enumerate(zip(bt.model_id, bt.horizon.tolist())):
        fc = bt.diagnostics["forecasts"][m][h]
        assert np.array_equal(bt.diagnostics["targets"][h], y[o + h]), "targets"
        assert_close(bt.p[i], OE.p_ratio(y, fc, o, h), rtol=1e-12, label=f"{m} {h}")


def test_total_var_and_var_targets_wiring():
    rv = rv_fixture(400, 7)
    models = small_models()
    bt = E.backtest(rv, horizons=(1, 5), window=300, models=models, target="total_var")
    o = bt.diagnostics["origins"]
    from dlab.volforecast.evaluation import rolling_origin
    roll = rolling_origin(small_models(), rv=rv, horizon=5, window=300, refit_every=1)
    for h in (1, 5):
        want = np.array([rv[t + 1:t + 1 + h].sum() for t in o])
        assert_close(bt.diagnostics["targets"][h], want, rtol=1e-14, label="sum of RV over (t, t + h]")
        for m in ("rfsv", "ar5", "har"):
            assert_close(bt.diagnostics["forecasts"][m][h], roll.total[m][:, h - 1], rtol=1e-14, label=m)
            # whole-sample ȳ of the total target: the mean of every observed (t, t + h] sum
            sums = np.array([rv[k + 1:k + 1 + h].sum() for k in range(rv.size - h)])
            fc = bt.diagnostics["forecasts"][m][h]
            tgt = bt.diagnostics["targets"][h]
            assert_close(bt.p_for(m, h), float(np.sum((tgt - fc) ** 2) / np.sum((tgt - sums.mean()) ** 2)),
                         rtol=1e-12)
    bt = E.backtest(rv, horizons=(5,), window=300, models=small_models(), target="var")
    for m in ("rfsv", "har"):
        assert_close(bt.diagnostics["forecasts"][m][5], roll.variance[m][:, 4], rtol=1e-14)
        assert np.array_equal(bt.diagnostics["targets"][5], rv[o + 5])


def test_log_var_target_refuses_a_model_without_log_variance():
    rv = rv_fixture(360)
    table = np.full((360, 5), 1e-4)
    models = {"ar5": B.ARForecaster(5, window=300), "garch-wrap": PathForecaster(table, forecaster_id="garch-wrap")}
    with pytest.raises(ValueError, match="garch-wrap"):
        E.backtest(rv, horizons=(1, 5), window=300, models=models)
    bt = E.backtest(rv, horizons=(1, 5), window=300, models=models, target="var")   # variance targets are fine
    assert bt.model_id == ("ar5", "garch-wrap", "ar5", "garch-wrap")


def test_future_perturbation_leaves_earlier_forecasts_bitwise_unchanged():
    rv = rv_fixture(420, 3)
    k = 360
    pert = rv.copy()
    pert[k + 1:] *= 3.0
    a = E.backtest(rv, horizons=(1, 5), window=300, models=small_models())
    b = E.backtest(pert, horizons=(1, 5), window=300, models=small_models())
    keep = a.diagnostics["origins"] <= k
    for m in ("rfsv", "ar5", "har"):
        for h in (1, 5):
            fa, fb = a.diagnostics["forecasts"][m][h][keep], b.diagnostics["forecasts"][m][h][keep]
            assert np.array_equal(fa, fb), (m, h)


def test_white_noise_ar_p_is_near_one():
    """Spec §6.6: on white-noise log RV the AR benchmark is no better than the mean out of sample (P ≈ 1; the
    in-window estimation noise lifts it by about p/W)."""
    rng = independent_seeds(1, base=7403)[0]
    rv = np.exp(math.log(1e-4) + 0.5 * rng.standard_normal(1400))
    bt = E.backtest(rv, horizons=(1, 5), window=500, models={"ar5": B.ARForecaster(5)})
    for p in bt.p:
        assert 0.97 <= p <= 1.06, bt.p


def test_rvseries_input_and_the_asset_default():
    rv = rv_fixture(360)
    dates = np.busday_offset("2010-01-04", np.arange(360), roll="forward").astype("datetime64[D]")
    series = RVSeries(dates, rv, "rfsv_full_day", name="SPX")
    bt = E.backtest(series, horizons=(1,), window=300, models={"ar5": B.ARForecaster(5, window=300)})
    assert bt.asset == ("SPX",)
    assert bt.diagnostics["origin_dates"][0] == dates[299]
    bt2 = E.backtest(rv, horizons=(1,), window=300, models={"ar5": B.ARForecaster(5, window=300)})
    assert_close(bt.p, bt2.p, rtol=1e-15)


def test_backtest_input_policy():
    rv = rv_fixture(360)
    m = {"ar5": B.ARForecaster(5, window=300)}
    for kw, name in (({"horizons": ()}, "horizons"), ({"horizons": (0,)}, "horizons"),
                     ({"horizons": (1, 1)}, "horizons"), ({"horizons": (True,)}, "horizons"),
                     ({"target": "level"}, "target"), ({"ybar": "x"}, "ybar"), ({"lookahead": "full_sample"},
                                                                                "lookahead"),
                     ({"refit_every": 0}, "refit_every"), ({"window": 0}, "window"), ({"asset": 3}, "asset"),
                     ({"data": ""}, "data")):
        with pytest.raises(ValueError, match=rf"^{name}"):
            E.backtest(rv, models=m, **{"horizons": (1,), "window": 300, **kw})
    zero = rv.copy()
    zero[5] = 0.0
    with pytest.raises(ValueError, match=r"^rv"):
        E.backtest(zero, horizons=(1,), window=300, models=m)
    with pytest.raises(ValueError, match=r"^rv"):
        E.backtest(RVSeries(np.busday_offset("2010-01-04", np.arange(360), roll="forward"), rv, "x", measure="Q"),
                   horizons=(1,), window=300, models=m)
    with pytest.raises(ValueError, match=r"^lookahead"):
        E.backtest(rv_fixture(700), horizons=(1,), window=300, models=m, lookahead="paper")   # no rfsv model
