"""AR (Yule-Walker) and HAR benchmarks of ``dlab.roughvol.benchmarks`` (Phase 6 contract RF8, VF6, VF7, §8.1, §8.2
row G28; gate G7 part B).

Rows covered:

* G28 / G-YW: the Yule-Walker fixtures through ``fit_ar`` (p lags, ERRATA RV-06; biased autocovariance on the
  demeaned window, via ``econometrics.timeseries_tests.yule_walker``); iterated YW(2) forecasts at Δ 1/2/3 on
  y = [1, 2, 3, 4, 5, 4, 3, 2, 1, 2] (2.95189957 / 3.31505327 / 3.14673558); the horizon coefficients K₀^Δ, C_i^Δ of
  the spec form (i = 0..p−1); the h-step error variance σ²Σ_{i<h}ψ_i² (VF6); ``method="direct_ols"``;
* the HAR regressors (RF8, spec-literal): paper (1/5)Σ_{i=0..5} = 31.8, (1/20)Σ_{i=0..20} = 19.95, Corsi
  (1/5)Σ_{i=0..4} = 27.0, (1/22)Σ_{i=0..21} = 18.5 on y = 0..29 at t 29; paper-literal forecasts equal those of the
  6/21-term means (26.5 / 19.0) to rtol 1e-12 (ERRATA RV-21: the divisors rescale C only); direct per-horizon OLS
  (``econometrics.regression.ols``) equal to the oracle's lstsq; a noise-free synthetic HAR recovers its
  coefficients; white noise gives AR coefficients ≈ 0 (P ≈ 1 is in ``test_evaluate.py``);
* a near-unit-root window records ``yw_condition_warning`` with the condition number (RF8, spec §6.6);
* ``ARForecaster`` / ``HARForecaster``: ids, labels, log-space variance exp(m_h + v_h/2) with ``variance_rule`` and
  ``bias_correction=False`` → exp(m_h) with the flag (VF6), variance space (``-var``), stale coefficients between
  refits and the ``refit_every`` override (VF7), and the point-in-time pair through the evaluator (§0.5 PIT 6).

Golden sources: ``dlab.tests._p6_oracle.roughvol`` (``yule_walker_solve``, ``ar_iterated_forecast``,
``ar_forecast_error_variance``, ``ar_psi_weights``, ``ar_direct_ols_forecast``, ``har_regressors``,
``har_direct``) and ``_p6_oracle.evaluation`` (``yule_walker``, ``ar_iterated_path``), computed inside each test.
Forecaster-vs-function comparisons are wiring tests (``test_wiring_*``).

Sources: Phase 6 interface contract §0.3 RF8, VF6, VF7, §0.5, §8.1, §8.2 G28; SPEC_ROUGH_VOLATILITY §3.7, §6.6;
catalog RV.C05; ERRATA RV-06, RV-21.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.roughvol import benchmarks as B
from dlab.tests._helpers import assert_close, bonferroni_z, independent_seeds
from dlab.tests._p6_oracle import evaluation as OE
from dlab.tests._p6_oracle import roughvol as O
from dlab.volforecast.base import ForecastInput, ForecastResult
from dlab.volforecast.evaluation import rolling_origin

Y_YW = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 2.0])


def log_rv_series(n: int, seed_index: int = 0) -> np.ndarray:
    """A persistent log-RV series (the oracle's horse-race fixture: AR(1) .97 plus measurement noise)."""
    return OE.horse_race_fixture(n, seed=20261125 + seed_index)


def window(rv, *, measure=None, origin_index=None) -> ForecastInput:
    rv = np.asarray(rv, dtype=float)
    idx = rv.size - 1 if origin_index is None else origin_index
    return ForecastInput(origin_index=idx, rv=rv, rv_estimator="test", rv_measure=measure)


# --------------------------------------------------------------------------------------------- #
# fit_ar / forecast_ar (G28, G-YW)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("p", [1, 2, 3])
def test_g28_yule_walker_fixtures_through_fit_ar(p):
    ref = O.yule_walker_solve(Y_YW, p)
    fit = B.fit_ar(Y_YW, p)
    assert fit.p == p and fit.method == "iterated_yw" and fit.phi.shape == (p,)
    assert_close(fit.phi, ref["phi"], rtol=1e-12, label="phi")
    assert_close(fit.sigma2, ref["sigma2"], rtol=1e-12, label="sigma2")
    assert_close(fit.mean, ref["mean"], rtol=1e-15, label="mean")
    assert fit.measure == "P" and fit.nobs == Y_YW.size


def test_g28_iterated_yw2_forecasts():
    ref_phi = O.yule_walker_solve(Y_YW, 2)["phi"]
    expected = O.ar_iterated_forecast(Y_YW, ref_phi, 3)            # 2.95189957 / 3.31505327 / 3.14673558
    fit = B.fit_ar(Y_YW, 2, horizon=3)
    assert_close(B.forecast_ar(fit, Y_YW, 3), expected, rtol=1e-12, label="iterated YW(2)")
    # the evaluation oracle's independent loop gives the same path
    yw = OE.yule_walker(Y_YW, 2)
    assert_close(B.forecast_ar(fit, Y_YW, 3), yw["mu"] + OE.ar_iterated_path(Y_YW - yw["mu"], yw["phi"], 3),
                 rtol=1e-12, label="second oracle")


def test_rv06_p_lags_and_the_horizon_coefficients_of_the_spec_form():
    """ERRATA RV-06: AR(p) has p lag coefficients C_0..C_{p−1}; the Δ-step iterated forecast is linear in them."""
    y = log_rv_series(400)
    fit = B.fit_ar(y, 5, horizon=7)
    assert fit.coef.shape == (7, 6)
    hist = y[-5:][::-1]
    by_coef = fit.coef[:, 0] + fit.coef[:, 1:] @ hist
    assert_close(by_coef, B.forecast_ar(fit, y, 7), rtol=1e-12, label="K0 + sum C_i y_{t-i}")
    ref = O.ar_iterated_forecast(y, O.yule_walker_solve(y, 5)["phi"], 7)
    assert_close(B.forecast_ar(fit, y, 7), ref, rtol=1e-12)
    # a longer path than the fit's horizon iterates the same recursion
    assert_close(B.forecast_ar(fit, y, 12), O.ar_iterated_forecast(y, O.yule_walker_solve(y, 5)["phi"], 12),
                 rtol=1e-12)


def test_vf6_iterated_error_variance():
    y = log_rv_series(500, 1)
    ref = O.yule_walker_solve(y, 10)
    fit = B.fit_ar(y, 10, horizon=20)
    assert_close(fit.err_var, O.ar_forecast_error_variance(ref["phi"], ref["sigma2"], 20), rtol=1e-11,
                 label="sigma^2 sum psi^2")


def test_direct_ols_ar_against_the_oracle():
    y = log_rv_series(300, 2)
    fit = B.fit_ar(y, 5, method="direct_ols", horizon=4)
    assert fit.method == "direct_ols" and fit.coef.shape == (4, 6)
    for h in range(1, 5):
        ref = O.ar_direct_ols_forecast(y, 5, h)
        assert_close(fit.coef[h - 1], ref["params"], rtol=1e-10, atol=1e-12, label=f"coef h {h}")
        assert_close(B.forecast_ar(fit, y, 4)[h - 1], ref["forecast"], rtol=1e-12, label=f"forecast h {h}")
        assert_close(fit.err_var[h - 1], ref["ssr"] / (ref["nobs"] - 6), rtol=1e-10, label=f"err_var h {h}")
    with pytest.raises(ValueError, match=r"^horizon"):
        B.forecast_ar(fit, y, 5)


def test_white_noise_gives_ar_coefficients_near_zero():
    rng = independent_seeds(1, base=7311)[0]
    y = rng.standard_normal(5000)
    fit = B.fit_ar(y, 5)
    z = bonferroni_z(5, 0.01)
    assert np.all(np.abs(fit.phi) <= z / math.sqrt(y.size)), fit.phi
    assert not fit.yw_condition_warning


def test_rf8_near_unit_root_window_records_the_condition_warning():
    """One slow sine period over the window is an exact AR(2): with p = 10 the Toeplitz autocovariance matrix has
    λmin < 1e-8·λmax (B2's RF8 rule; measured condition 1.19e8), so the fit warns and records the condition."""
    y = np.sin(2.0 * np.pi * np.arange(500) / 500.0)
    fit = B.fit_ar(y, 10)
    assert fit.yw_condition_warning is True
    assert fit.diagnostics["condition_number"] > 1e8 or math.isinf(fit.diagnostics["condition_number"])
    clean = B.fit_ar(log_rv_series(500), 10)
    assert clean.yw_condition_warning is False and math.isfinite(clean.diagnostics["condition_number"])
    fr = B.ARForecaster(10).forecast(window(np.exp(y)), 3, refit=True)
    assert fr.diagnostics["yw_condition_warning"] is True and fr.diagnostics["condition_number"] > 1e8


# --------------------------------------------------------------------------------------------- #
# HAR (RF8, RV-21)
# --------------------------------------------------------------------------------------------- #
def test_g28_har_regressors_on_a_ramp():
    yy = np.arange(30.0)
    for conv, want in (("paper", (29.0, 31.8, 19.95)), ("corsi", (29.0, 27.0, 18.5))):
        reg = B.har_regressors(yy, convention=conv)
        ref = O.har_regressors(yy, 29, conv)
        assert_close(reg[-1], ref, rtol=1e-12, label=conv)
        assert_close(reg[-1], want, rtol=1e-12, label=f"{conv} printed")
        n_month = 21 if conv == "paper" else 22
        assert reg.shape == (30 - n_month + 1, 3)


@pytest.mark.parametrize("conv", ["paper", "corsi"])
def test_harfit_stores_the_regressors_and_matches_the_oracle(conv):
    y = log_rv_series(400, 3)
    fit = B.fit_har(y, convention=conv, horizon=5)
    n_month = 21 if conv == "paper" else 22
    assert fit.first_index == n_month - 1 and fit.regressors.shape == (400 - n_month + 1, 3)
    for t in (n_month - 1, 200, 399):
        assert_close(fit.regressors[t - fit.first_index], O.har_regressors(y, t, conv), rtol=1e-12, label=str(t))
    for h in range(1, 6):
        ref = O.har_direct(y, h, conv)
        assert_close(fit.coef[h - 1], ref["params"], rtol=1e-9, atol=1e-11, label=f"coef h {h}")
        assert_close(B.forecast_har(fit, y, 5)[h - 1], ref["forecast"], rtol=1e-12, label=f"forecast h {h}")
        assert_close(fit.err_var[h - 1], ref["ssr"] / (ref["nobs"] - 4), rtol=1e-10, label=f"err_var h {h}")


def test_rv21_paper_literal_forecasts_equal_the_6_21_term_means():
    y = log_rv_series(500, 4)
    fit = B.fit_har(y, horizon=3)
    for h in (1, 2, 3):
        means = O.har_direct(y, h, "paper_means")
        assert_close(B.forecast_har(fit, y, 3)[h - 1], means["forecast"], rtol=1e-12, label=f"h {h}")
        # the divisors rescale C only: C5(paper) = C5(means) * 5/6, C20(paper) = C20(means) * 20/21
        assert_close(fit.coef[h - 1, 2:], means["params"][2:] * np.array([5.0 / 6.0, 20.0 / 21.0]), rtol=1e-8)


def test_noise_free_synthetic_har_recovers_its_coefficients():
    K0, C0, C5, C20 = -0.05, 0.35, 0.40, 0.20
    rng = independent_seeds(1, base=7312)[0]
    y = list(rng.standard_normal(21) * 2.0 - 9.0)
    for t in range(20, 79):
        w = sum(y[t - 5:t + 1]) / 5.0
        m = sum(y[t - 20:t + 1]) / 20.0
        y.append(K0 + C0 * y[t] + C5 * w + C20 * m)
    fit = B.fit_har(np.asarray(y), horizon=1)
    assert_close(fit.coef[0], [K0, C0, C5, C20], rtol=1e-7, atol=1e-8, label="planted HAR")


def test_fit_validation():
    y = log_rv_series(100)
    for bad in (0, -1, 1.5, True, None):
        with pytest.raises(ValueError, match=r"^p"):
            B.fit_ar(y, bad)
    with pytest.raises(ValueError, match=r"^p"):
        B.fit_ar(y[:5], 5)
    with pytest.raises(ValueError, match=r"^method"):
        B.fit_ar(y, 2, method="burg")
    with pytest.raises(ValueError, match=r"^horizon"):
        B.fit_ar(y, 2, horizon=0)
    with pytest.raises(ValueError, match=r"^convention"):
        B.fit_har(y, convention="means")
    bad_y = y.copy()
    bad_y[7] = np.nan
    for f in (lambda v: B.fit_ar(v, 2), lambda v: B.fit_har(v)):
        with pytest.raises(ValueError, match=r"^y"):
            f(bad_y)
    with pytest.raises(ValueError, match=r"^y"):
        B.fit_har(y[:25], horizon=1)                               # 4 regression rows for 4 coefficients
    with pytest.raises(ValueError, match=r"^y_hist"):
        B.forecast_ar(B.fit_ar(y, 5), y[:3], 1)


# --------------------------------------------------------------------------------------------- #
# forecasters (VF6, VF7)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("make,fid", [
    (lambda: B.ARForecaster(5), "ar5"), (lambda: B.ARForecaster(10), "ar10"),
    (lambda: B.ARForecaster(5, method="direct_ols"), "ar5-ols"), (lambda: B.ARForecaster(5, space="var"), "ar5-var"),
    (lambda: B.HARForecaster(), "har"), (lambda: B.HARForecaster(convention="corsi"), "har-corsi"),
    (lambda: B.HARForecaster(space="var"), "har-var")])
def test_forecaster_ids_labels_and_protocol(make, fid):
    f = make()
    assert f.forecaster_id == fid and f.window == 500 and f.refit_every is None
    rv = np.exp(log_rv_series(500))
    fr = f.forecast(window(rv), 5, refit=True)
    assert isinstance(fr, ForecastResult) and fr.model_id == fid and fr.measure == "P-forecast:" + fid
    assert fr.method == "regression" and fr.point_in_time is True and fr.lookahead is None
    assert fr.horizon == 5 and fr.n_obs == 500 and fr.origin == 499
    assert (fr.log_variance is None) == fid.endswith("-var")


def test_ar_log_space_variance_rule_against_the_oracle():
    rv = np.exp(log_rv_series(500, 5))
    y = np.log(rv)
    ref = O.yule_walker_solve(y, 5)
    m = O.ar_iterated_forecast(y, ref["phi"], 20)
    v = O.ar_forecast_error_variance(ref["phi"], ref["sigma2"], 20)
    fr = B.ARForecaster(5).forecast(window(rv), 20, refit=True)
    assert_close(fr.log_variance, m, rtol=1e-12, label="m_h")
    assert_close(fr.variance, np.exp(m + v / 2.0), rtol=1e-11, label="exp(m + v/2)")
    assert fr.diagnostics["variance_rule"] == "lognormal: exp(m + v/2)"
    assert fr.diagnostics["jensen_uncorrected"] is False
    low = B.ARForecaster(5, bias_correction=False).forecast(window(rv), 20, refit=True)
    assert_close(low.variance, np.exp(m), rtol=1e-12, label="exp(m)")
    assert low.diagnostics["variance_rule"] == "exp(m), biased low" and low.diagnostics["jensen_uncorrected"] is True


@pytest.mark.parametrize("conv", ["paper", "corsi"])
def test_har_log_space_variance_rule_against_the_oracle(conv):
    rv = np.exp(log_rv_series(500, 6))
    y = np.log(rv)
    fr = B.HARForecaster(convention=conv).forecast(window(rv), 20, refit=True)
    for h in (1, 5, 13, 20):
        ref = O.har_direct(y, h, conv)
        v = ref["ssr"] / (ref["nobs"] - 4)
        assert_close(fr.log_variance[h - 1], ref["forecast"], rtol=1e-12, label=f"m h {h}")
        assert_close(fr.variance[h - 1], math.exp(ref["forecast"] + v / 2.0), rtol=1e-11, label=f"var h {h}")


def test_variance_space_forecasts_rv_directly():
    rv = np.exp(log_rv_series(500, 7))
    fr = B.ARForecaster(5, space="var").forecast(window(rv), 4, refit=True)
    assert_close(fr.variance, O.ar_iterated_forecast(rv, O.yule_walker_solve(rv, 5)["phi"], 4), rtol=1e-11)
    fr = B.HARForecaster(space="var").forecast(window(rv), 4, refit=True)
    assert_close(fr.variance, [O.har_direct(rv, h, "paper")["forecast"] for h in range(1, 5)], rtol=1e-10)
    assert fr.diagnostics["space"] == "var"


@pytest.mark.parametrize("make,fit", [
    (lambda: B.ARForecaster(5, method="direct_ols"), lambda y, H: B.forecast_ar(B.fit_ar(y, 5, method="direct_ols",
                                                                                            horizon=H), y, H)),
    (lambda: B.HARForecaster(), lambda y, H: B.forecast_har(B.fit_har(y, horizon=H), y, H)),
    (lambda: B.HARForecaster(convention="corsi"),
     lambda y, H: B.forecast_har(B.fit_har(y, convention="corsi", horizon=H), y, H))])
def test_wiring_forecaster_direct_regressions_equal_the_ols_fits(make, fit):
    """The forecasters' batched QR per-horizon regressions equal ``fit_ar`` / ``fit_har`` (``econometrics.ols``)."""
    rv = np.exp(log_rv_series(500, 8))
    fr = make().forecast(window(rv), 20, refit=True)
    assert_close(fr.log_variance, fit(np.log(rv), 20), rtol=1e-12)


def test_stale_coefficients_between_refits():
    rv = np.exp(log_rv_series(800, 9))
    y = np.log(rv)
    for f, fit, fc in ((B.ARForecaster(5), lambda v: B.fit_ar(v, 5, horizon=3), B.forecast_ar),
                       (B.HARForecaster(), lambda v: B.fit_har(v, horizon=3), B.forecast_har)):
        f.forecast(ForecastInput(origin_index=499, rv=rv[:500]), 3, refit=True)
        stale = f.forecast(ForecastInput(origin_index=599, rv=rv[100:600]), 3, refit=False)
        assert_close(stale.log_variance, fc(fit(y[:500]), y[100:600], 3), rtol=1e-11, label="stale")
        assert stale.diagnostics["fit_origin"] == 499 and stale.diagnostics["refit"] is False
        fresh = f.forecast(ForecastInput(origin_index=599, rv=rv[100:600]), 3, refit=True)
        assert_close(fresh.log_variance, fc(fit(y[100:600]), y[100:600], 3), rtol=1e-11, label="fresh")
        assert fresh.diagnostics["fit_origin"] == 599


def test_a_longer_horizon_without_refit_extends_yw_but_refits_direct_regressions():
    """Stale Yule-Walker coefficients extend to any horizon (the recursion needs no data); a direct regression has
    no coefficients for an unseen horizon, so the forecaster refits on the current window and records why."""
    rv = np.exp(log_rv_series(700, 13))
    y = np.log(rv)
    ar = B.ARForecaster(5)
    ar.forecast(ForecastInput(origin_index=499, rv=rv[:500]), 3, refit=True)
    fr = ar.forecast(ForecastInput(origin_index=549, rv=rv[50:550]), 8, refit=False)
    assert fr.diagnostics["refit"] is False and fr.diagnostics["fit_origin"] == 499
    assert_close(fr.log_variance, B.forecast_ar(B.fit_ar(y[:500], 5), y[50:550], 8), rtol=1e-11)
    ref = O.yule_walker_solve(y[:500], 5)
    assert_close(fr.diagnostics["err_var"], O.ar_forecast_error_variance(ref["phi"], ref["sigma2"], 8), rtol=1e-11)
    har = B.HARForecaster()
    har.forecast(ForecastInput(origin_index=499, rv=rv[:500]), 3, refit=True)
    fr = har.forecast(ForecastInput(origin_index=549, rv=rv[50:550]), 8, refit=False)
    assert fr.diagnostics["refit"] is True and fr.diagnostics["fit_reason"] == "horizon_extended"
    assert fr.diagnostics["fit_origin"] == 549


def test_vf7_refit_every_override_through_the_evaluator():
    rv = np.exp(log_rv_series(560, 10))
    f = {"ar5": B.ARForecaster(5, window=500, refit_every=1), "har": B.HARForecaster(window=500)}
    roll = rolling_origin(f, rv=rv, horizon=5, window=500, refit_every=20)
    n = roll.origins.size
    assert roll.refit_log["ar5"] == tuple(range(n))
    assert roll.refit_log["har"] == tuple(range(0, n, 20))


@pytest.mark.parametrize("make", [lambda: B.ARForecaster(5), lambda: B.ARForecaster(10, method="direct_ols"),
                                  lambda: B.HARForecaster(), lambda: B.HARForecaster(space="var")])
def test_pit_future_perturbation_and_append_through_the_evaluator(make):
    """§0.5 PIT rule 6 for the AR / HAR forecasters: data after t₀ never reaches a forecast with origin ≤ t₀."""
    rv = np.exp(log_rv_series(640, 11))
    t0 = 590
    pert = rv.copy()
    pert[t0 + 1:] *= np.exp(np.linspace(0.5, -0.7, pert.size - t0 - 1))
    longer = np.concatenate([rv, np.exp(log_rv_series(60, 12))])
    kw = dict(horizon=5, window=500, refit_every=7)
    base = rolling_origin({make().forecaster_id: make()}, rv=rv, **kw)
    fid = next(iter(base.variance))
    for other in (pert, longer):
        res = rolling_origin({fid: make()}, rv=other, **kw)
        keep = base.origins <= t0
        assert np.array_equal(res.origins[:keep.sum()], base.origins[keep])
        assert_close(res.variance[fid][:keep.sum()], base.variance[fid][keep], atol=1e-15, rtol=0.0)


def test_forecaster_input_policy():
    rv = np.exp(log_rv_series(500))
    for bad in (0, 1.0, True):
        with pytest.raises(ValueError, match=r"^p"):
            B.ARForecaster(bad)
    for kw, name in (({"method": "x"}, "method"), ({"space": "level"}, "space"), ({"window": 3}, "window"),
                     ({"window": True}, "window"), ({"refit_every": 0}, "refit_every"),
                     ({"bias_correction": 1}, "bias_correction")):
        with pytest.raises(ValueError, match=rf"^{name}"):
            B.ARForecaster(5, **kw)
    for kw, name in (({"convention": "x"}, "convention"), ({"window": 10}, "window"), ({"space": "x"}, "space")):
        with pytest.raises(ValueError, match=rf"^{name}"):
            B.HARForecaster(**kw)
    zero = rv.copy()
    zero[3] = 0.0
    for f in (B.ARForecaster(5), B.HARForecaster()):
        with pytest.raises(ValueError, match=r"^rv"):
            f.forecast(window(zero), 1, refit=True)
        with pytest.raises(ValueError, match=r"^rv"):
            f.forecast(window(rv, measure="Q"), 1, refit=True)
    with pytest.raises(ValueError, match=r"^window"):
        B.ARForecaster(5).forecast(rv, 1, refit=True)
