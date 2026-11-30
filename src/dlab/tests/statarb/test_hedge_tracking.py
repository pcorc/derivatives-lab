"""MASTER Phase 4 Kalman-vs-OLS β tracking demo: ``dlab.viz.statarb.sa_hedge_tracking_data`` (Phase 8 contract
§6.1, §6.2 SA-G19; SPEC_DERIVATIVES_LAB §8 Phase 4, §4 item 14, §6.11).

Fixture: the oracle's drifting-β pair ``_p8_oracle.statarb.drifting_beta_pair`` (β 0.8 → 1.3 linear over n 1500,
seed 20261129, x0 100, noise 0.5; the oracle's design, see its G0 report). Checks:

* wiring (rtol 1e-12): the data arrays are the wrapped functions' outputs (``ols_hedge_ratio``, ``rolling_ols``,
  ``KalmanHedgeRatio(q_scale, n_init=n_init).fit(y, x)["beta"]``, ``quantile_hedge_ratio`` per tau);
* oracle (rtol 1e-10): the Kalman series equals the oracle's loop-form filter ``kalman_loop``; NaN before n_init;
  the rolling β equals the frozen legacy loop within SA-G11; the static β the frozen legacy OLS within SA-G10;
* RMSE inequalities (strict): Kalman < rolling OLS (w 60) < static OLS on the common valid range; the values equal
  the oracle's ``tracking_rmse`` of the oracle series (stored 0.0197 / 0.1043 / 0.2314).

Sources: Phase 8 interface contract §6.1 (viz/statarb.py), §6.2 SA-G19; §15 q34; ERRATA MS-24.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.statarb.hedge_ratios import KalmanHedgeRatio, ols_hedge_ratio, quantile_hedge_ratio, rolling_ols
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O
from dlab.viz.statarb import SaHedgeTrackingData, sa_hedge_tracking_data

G19 = O.GOLDENS["SA-G19"].values
TAUS = (0.1, 0.25, 0.5, 0.75, 0.9)


@pytest.fixture(scope="module")
def demo():
    y, x, beta = O.drifting_beta_pair()
    return y, x, beta, sa_hedge_tracking_data(y, x, beta_true=beta)


def test_wiring_arrays_are_the_wrapped_outputs(demo):
    y, x, beta, d = demo
    assert isinstance(d, SaHedgeTrackingData) and d.measure == "P"
    kf = KalmanHedgeRatio(q_scale=1e-5, n_init=60).fit(y, x)
    assert_close(d.beta_kalman[60:], kf["beta"][60:], rtol=1e-12, label="Kalman wiring")
    ro = rolling_ols(y, x, window=60)
    assert_close(d.beta_rolling[59:], ro["beta"][59:], rtol=1e-12, label="rolling wiring")
    st = ols_hedge_ratio(y, x, cointegration_test=False)
    assert_close((d.beta_static, d.alpha_static), (st.beta, st.alpha), rtol=1e-12, label="static wiring")
    qb = [quantile_hedge_ratio(y, x, tau=t)["beta"] for t in TAUS]
    assert_close(d.beta_quantile, qb, rtol=1e-12, label="quantile wiring")
    assert_close(d.taus, TAUS, rtol=1e-15)
    assert_close(d.beta_true, beta, rtol=1e-15)


def test_kalman_equals_the_oracle_loop_and_nan_before_n_init(demo):
    y, x, _, d = demo
    ref = O.kalman_loop(y, x, q_scale=1e-5, n_init=60)
    assert np.isnan(d.beta_kalman[:60]).all() and np.isfinite(d.beta_kalman[60:]).all()
    assert_close(d.beta_kalman[60:], ref["beta"][60:], rtol=1e-10, label="Kalman vs oracle loop")
    leg = O.legacy_rolling_ols(y, x, 60)
    scale = 1e-13 * (np.max(np.abs(y)) + np.abs(leg["beta"][59:]) * np.max(np.abs(x)))
    assert np.all(np.abs(d.beta_rolling[59:] - leg["beta"][59:]) <= scale + 1e-10 * np.abs(leg["beta"][59:]))
    assert np.isnan(d.beta_rolling[:59]).all()
    st = O.legacy_ols_hedge_ratio(y, x)
    assert_close(d.beta_static, st["beta"], rtol=1e-12, atol=1e-13 * float(np.max(np.abs(y))))


def test_sa_g19_rmse_ordering_and_values(demo):
    y, x, beta, d = demo
    start = d.common_start
    assert start == 60
    r = d.rmse
    assert r["kalman"] < r["rolling_ols"] < r["static_ols"], dict(r)
    ref = O.kalman_loop(y, x, q_scale=1e-5, n_init=60)
    assert_close(r["kalman"], O.tracking_rmse(ref["beta"], beta, start), rtol=1e-9, label="Kalman RMSE")
    assert_close(r["rolling_ols"], O.tracking_rmse(O.legacy_rolling_ols(y, x, 60)["beta"], beta, start),
                 rtol=1e-9, label="rolling RMSE")
    assert_close(r["static_ols"], O.tracking_rmse(O.legacy_ols_hedge_ratio(y, x)["beta"], beta, start),
                 rtol=1e-9, label="static RMSE")
    assert_close((r["kalman"], r["rolling_ols"], r["static_ols"]),
                 (G19["rmse_kalman"], G19["rmse_rolling_ols_60"], G19["rmse_static_ols"]), rtol=1e-8,
                 label="stored RMSEs")
    for t in TAUS:
        assert r[f"quantile_tau={t:g}"] > r["kalman"]


def test_caption_names_in_sample_and_point_in_time_rungs(demo):
    d = demo[3]
    assert d.in_sample == ("static_ols", "quantile") and d.point_in_time == ("rolling_ols", "kalman")
    for needle in ("Point-in-time rungs", "In-sample rungs", "MS-24", "Label P"):
        assert needle in d.caption, needle
    for f in ("t", "beta_rolling", "beta_kalman", "beta_true", "beta_quantile", "taus", "rmse"):
        assert f in d.units, f
    assert not d.beta_kalman.flags.writeable


def test_without_beta_true_and_input_policy(demo):
    y, x, beta, _ = demo
    d = sa_hedge_tracking_data(y[:300], x[:300], window=40, n_init=50, taus=(0.5,))
    assert d.beta_true is None and dict(d.rmse) == {} and d.common_start == 50
    with pytest.raises(ValueError, match="beta_true"):
        sa_hedge_tracking_data(y, x, beta_true=beta[:-1])
    with pytest.raises(ValueError, match="taus"):
        sa_hedge_tracking_data(y[:300], x[:300], taus=(0.5, 1.0))
    with pytest.raises(ValueError, match="x"):
        sa_hedge_tracking_data(y[:300], x[:299])
    with pytest.raises(ValueError, match="window"):
        sa_hedge_tracking_data(y[:300], x[:300], window=7)
    yy = y.copy()
    yy[5] = np.inf
    with pytest.raises(ValueError, match="y"):
        sa_hedge_tracking_data(yy, x)
