"""``backtest`` against an independent per-origin horse-race loop (Phase 6 contract §8.2 row "backtest wiring
(refit cadence)"; gate G7 part B).

N 1200, one seed, window 500, H fixed (``params_provenance="given_ex_ante"``) on both sides: every P of the
``BacktestTable`` (models rfsv, ar5, ar10, har; horizons 1 / 5 / 20; log-RV target, whole-sample ȳ) equals
``_p6_oracle.evaluation.horse_race_P`` (an independent per-origin loop: AR by its own Yule-Walker / Levinson-Durbin,
HAR by ``numpy.linalg.lstsq`` on the spec-literal regressors, the RFSV left-bucket kernel by ``np.convolve``,
refitting at every origin, origins shared across horizons) to rtol 1e-10. ``BacktestTable.refit_every == 1``
(spec §3.7 "Rolling protocol", §6.7 "re-fit for AR/HAR at each step"); with ``refit_every=20`` the AR / HAR P
values differ (stale coefficients are not what the paper measured) while the RFSV row, whose kernel has no
coefficients to refit, does not.

The direct-OLS AR (``ar5-ols``) and the Corsi HAR are pinned the same way at one horizon set.

Sources: Phase 6 interface contract §0.3 RF7, RF8, VF7, §1.4 (``horse_race_P``), §8.1, §8.2; SPEC_ROUGH_VOLATILITY
§3.7, §6.7; catalog RV.C05, RV.C06; ERRATA RV-06, RV-21.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.roughvol import benchmarks as B
from dlab.roughvol import evaluate as E
from dlab.roughvol.forecast import RFSVForecaster
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import evaluation as OE

N = 1200
W = 500
HS = (1, 5, 20)


@pytest.fixture(scope="module")
def log_rv():
    return OE.horse_race_fixture(N, seed=20261124)


def paper_models():
    return {"rfsv": RFSVForecaster(H=0.14, nu=0.3, params_provenance="given_ex_ante"), "ar5": B.ARForecaster(5),
            "ar10": B.ARForecaster(10), "har": B.HARForecaster()}


@pytest.fixture(scope="module")
def table(log_rv):
    return E.backtest(np.exp(log_rv), horizons=HS, window=W, models=paper_models())


def test_every_p_equals_the_independent_per_origin_loop(log_rv, table):
    ref = OE.horse_race_P(log_rv, horizons=HS, window=W, H=0.14, K=1000, models=("rfsv", "ar5", "ar10", "har"),
                          ybar="whole_sample", origins="shared")
    assert table.refit_every == 1 and table.H_source == "given_ex_ante" and table.point_in_time is True
    assert np.array_equal(table.diagnostics["origins"], ref["origins"][1])
    for i, (m, h) in enumerate(zip(table.model_id, table.horizon.tolist())):
        assert table.n_origins[i] == ref["n_origins"][(m, h)]
        assert_close(table.diagnostics["forecasts"][m][h], ref["forecasts"][(m, h)], rtol=1e-10,
                     label=f"forecasts {m} {h}")
        assert_close(table.p[i], ref["P"][(m, h)], rtol=1e-10, label=f"P {m} {h}")
    print("\nbacktest wiring (log-RV P, N 1200, W 500):\n" + table.table())


def test_ols_ar_and_corsi_har_against_the_loop(log_rv):
    models = {"ar5-ols": B.ARForecaster(5, method="direct_ols"), "har-corsi": B.HARForecaster(convention="corsi")}
    bt = E.backtest(np.exp(log_rv[:800]), horizons=(1, 5), window=W, models=models)
    ref = OE.horse_race_P(log_rv[:800], horizons=(1, 5), window=W, models=("ar5-ols", "har-corsi"))
    for i, (m, h) in enumerate(zip(bt.model_id, bt.horizon.tolist())):
        assert_close(bt.p[i], ref["P"][(m, h)], rtol=1e-10, label=f"{m} {h}")


def test_refit_every_20_changes_the_benchmarks_but_not_the_kernel(log_rv, table):
    models = {"rfsv": RFSVForecaster(H=0.14, nu=0.3, params_provenance="given_ex_ante"), "ar5": B.ARForecaster(5),
              "har": B.HARForecaster()}
    stale = E.backtest(np.exp(log_rv), horizons=HS, window=W, models=models, refit_every=20)
    assert stale.refit_every == 20
    for m in ("ar5", "har"):
        for h in HS:
            assert abs(stale.p_for(m, h) / table.p_for(m, h) - 1.0) > 1e-6, (m, h)
    for h in HS:
        assert_close(stale.p_for("rfsv", h), table.p_for("rfsv", h), rtol=1e-15, label=f"rfsv {h}")
    assert stale.diagnostics["refit_log"]["ar5"] == tuple(range(0, stale.n_origins[0], 20))
