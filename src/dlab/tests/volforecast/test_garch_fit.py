"""QMLE fit of the GARCH family, its ``FitResult`` and the GARCH forecasters (Phase 6 contract VF3, VF4, VF7, VF14,
§5.3, §5.4; gate G4).

Rows covered (contract §5.4):

* **optimum vs the oracle QMLE**: on oracle-simulated samples the library's log-likelihood is at least the
  ``_p6_oracle.garch.qmle`` optimum (minus stopping noise, 1e-7 relative), and the parameters agree within
  0.05·SE where the likelihood is well identified (GV-27: fits are compared through log-likelihoods and SE bands,
  never parameters at 1e-10);
* **FitResult internals vs the oracle at the library's estimate** (exact mapping checks): ``loglik``, the in-sample
  σ² path, ``sigma2_next``, ``std_resid`` and ``backcast`` equal ``O.filter_variance`` at ``fit.params`` (loop
  recursion; rtol 1e-12); AIC / BIC / ``bic_pct`` equal ``O.information_criteria`` (GV-10); persistence, σ̄²,
  half-life, κ⁻ equal ``O.moments`` (GV-07);
* **VF3 constant-mean backcast**: ``fit.backcast`` is the backcast of r − r̄ (fixed at the starting μ), not of
  r − μ̂;
* **fit behaviour**: converged flag; boundary flags (α̂ = 0 on iid data, ω at its bound on the trending sample) and
  ``near_integrated`` / ``persistence_at_bound`` on the IGARCH-like sample; ``n_backcast_lookahead`` = min(75, n)
  (n for ``init="sample_var"``); constant series, n < 100 and non-P input raise naming ``returns``; a
  non-converged fit (``maxiter`` monkeypatched to 1) returns ``converged=False`` with the optimizer message and
  its forecast is NaN with code ``no_converged_fit``;
* **warning safety (VF4)**: every fit here also runs under ``warnings.simplefilter("error", RuntimeWarning)``; the
  objective at a trial point with σ² ≤ 0 (or ν ≤ 2, or a non-finite θ) returns the finite ``_PENALTY`` without a
  warning; a monkeypatched ``minimize`` that emits scipy's clip warning yields ``optimizer_warnings`` with count 1
  and no exception;
* **backcast look-ahead (VF3)**: perturbing ε_60 ×3 moves σ²_1 by 1.14% and σ²_11 by 0.42% (oracle-recomputed,
  rel 1e-3 on the printed digits, rtol 1e-10 on the oracle values); perturbing index 100 moves nothing at
  indices ≤ 100 (atol 1e-15); the origin one-step forecast uses only the window;
* **forecasters (VF7)**: ``GarchForecaster`` refits on the window, keeps stale parameters between refits, equals
  ``forecast_with_params`` at the refit parameters (wiring) and the oracle forecast at those parameters (rtol
  1e-12); a forced non-converged second refit keeps the first refit's parameters and records its origin in
  ``refit_failures``; a failed first refit gives NaN with code ``no_converged_fit`` (still point in time); a
  non-P window raises naming ``returns``. ``ParamForecaster`` equals the oracle forecast at its fixed parameters
  and labels ``lookahead``.
* **performance**: fit at n 5000 within the contract's guards (GARCH 0.5 s, GJR 0.5 s, std-t 1 s).

Golden sources: ``dlab.tests._p6_oracle.garch`` (loop filter, likelihoods, its own SLSQP QMLE, moments,
information criteria, forecasts) and in-test numpy; samples from the oracle simulator (``_oracle_b4``).

Sources: Phase 6 interface contract §0.3 VF3, VF4, VF5, VF7, VF14, §5.3, §5.4; SPEC_GREEKS §3.9, §6 A11, §9.3;
ERRATA GV-07, GV-10, GV-27, MS-32.
"""
from __future__ import annotations

import math
import time
import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as O
from dlab.tests.volforecast._oracle_b4 import okw, sample
from dlab.volforecast import estimation as E
from dlab.volforecast import garch as G
from dlab.volforecast.base import FitResult, ForecastInput

SPEC_CASES = [
    (G.GarchSpec(), "garch"),
    (G.GarchSpec(o=1), "gjr"),
    (G.GarchSpec(dist="t"), "t6"),
    (G.GarchSpec(mean="constant"), "garch"),
    (G.GarchSpec(q=0), "garch"),
    (G.GarchSpec(p=2, q=1), "garch"),
]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    """VF4 warning safety: every test in this file runs with RuntimeWarning as an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


@pytest.fixture(scope="module")
def fits():
    """One library fit per (spec, sample) case (computed once)."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        return {(spec, name): G.fit(sample(name), spec) for spec, name in SPEC_CASES}


@pytest.fixture(scope="module")
def oracle_fits():
    return {(spec, name): O.qmle(sample(name), **okw(spec)) for spec, name in SPEC_CASES}


def _id(case):
    spec, name = case
    return f"{spec.model_id}-{spec.mean}-{name}"


# --------------------------------------------------------------------------------------------- #
# the optimum and the FitResult internals
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", SPEC_CASES, ids=_id)
def test_fit_reaches_the_oracle_optimum(case, fits, oracle_fits):
    """ℓ_lib ≥ ℓ_oracle − 1e-7·|ℓ| (both maximize the same likelihood; the library may stop higher), and the
    parameters agree within 0.05·SE where both converge to the same interior optimum (GV-27)."""
    spec, name = case
    f, o = fits[case], oracle_fits[case]
    assert f.converged and o["converged"]
    assert f.loglik >= o["loglik"] - 1e-7 * abs(o["loglik"]), (f.loglik, o["loglik"])
    if abs(f.loglik - o["loglik"]) < 1e-6 * abs(o["loglik"]):
        for k in f.params:
            se = f.se_nonrobust[k]
            if math.isfinite(se) and se > 0:
                assert abs(f.params[k] - o["params"][k]) <= 0.05 * se, (k, f.params[k], o["params"][k], se)


@pytest.mark.parametrize("case", SPEC_CASES, ids=_id)
def test_fit_internals_equal_the_oracle_at_the_estimate(case, fits):
    spec, name = case
    r = sample(name)
    f = fits[case]
    of = O.filter_variance(r, f.params, **okw(spec))
    assert_close(f.loglik, of["loglik"], rtol=1e-12, label="loglik")
    assert_close(f.sigma2, of["sigma2"], rtol=1e-12, label="sigma2")
    assert_close(f.sigma2_next, of["sigma2_next"], rtol=1e-12, label="sigma2_next")
    assert_close(f.std_resid, of["std_resid"], rtol=1e-12, atol=1e-14, label="std_resid")
    assert_close(f.backcast, of["backcast"], rtol=1e-13, label="backcast")
    ic = O.information_criteria(of["loglik"], len(spec.param_names), r.size)
    assert_close(f.aic, ic["aic"], rtol=1e-12, label="aic")
    assert_close(f.bic, ic["bic"], rtol=1e-12, label="bic")
    assert_close(f.diagnostics["bic_pct"], ic["bic_pct"], rtol=1e-12, label="bic_pct")
    mom = O.moments(f.params, **okw(spec))
    for key in ("persistence", "unconditional_variance", "half_life", "kappa_minus"):
        assert_close(getattr(f, key), mom[key], rtol=1e-13, label=key)
    assert f.k == len(spec.param_names) == len(f.params)
    assert tuple(f.params) == spec.param_names
    assert f.nobs == r.size


def test_fit_result_labels_fields_and_read_only_arrays(fits):
    f = fits[(G.GarchSpec(), "garch")]
    assert isinstance(f, FitResult)
    assert f.measure == "P" and f.model_id == "garch11-normal" and f.spec == G.GarchSpec()
    assert f.origin == 4999 and f.point_in_time is True and f.lookahead is None
    assert f.cov_type == "robust" and dict(f.se) == dict(f.se_robust)
    assert f.diagnostics["n_backcast_lookahead"] == 75
    assert f.diagnostics["init"] == "backcast"
    assert f.diagnostics["n_starts"] == 9 and f.diagnostics["n_optimized_starts"] == 2
    assert f.diagnostics["se_status"] == "ok"
    assert isinstance(f.loglik, float) and isinstance(f.scale, float) and isinstance(f.sigma2_next, float)
    for arr in (f.sigma2, f.std_resid):
        with pytest.raises(ValueError):
            arr[0] = 1.0
    with pytest.raises(TypeError):
        f.params["omega"] = 1.0


def test_fit_on_a_return_series_and_lookahead_label():
    r = sample("garch")[:600]
    dates = np.datetime64("2024-01-02") + np.arange(600)
    stamps = dates.astype("datetime64[us]") + np.timedelta64(21, "h")
    f = G.fit(ReturnSeries(stamps, r), cov_type="nonrobust", lookahead="full_sample")
    assert f.origin == dates[-1] and f.origin.dtype == np.dtype("datetime64[D]")
    assert f.point_in_time is False and f.lookahead == "full_sample"
    assert f.cov_type == "nonrobust" and dict(f.se) == dict(f.se_nonrobust)
    a = G.fit(r)
    assert_close(f.loglik, a.loglik, rtol=1e-15)


def test_constant_mean_backcast_is_fixed_at_the_sample_mean(fits):
    """VF3: with ``mean="constant"`` the backcast comes from r − r̄ (the starting μ) and is held fixed while μ is
    optimized (as the ``arch`` package does); it is NOT the backcast of r − μ̂."""
    r = sample("garch")
    f = fits[(G.GarchSpec(mean="constant"), "garch")]
    assert_close(f.backcast, O.backcast(r - r.mean()), rtol=1e-14, label="bc(r - rbar)")
    other = O.backcast(r - f.params["mu"])
    assert abs(f.backcast - other) > 1e-9 * f.backcast
    assert_close(f.params["mu"], O.qmle(r, mean="constant")["params"]["mu"], atol=0.05 * f.se_nonrobust["mu"])


def test_init_sample_var():
    r = sample("vf3")
    f = G.fit(r, init="sample_var")
    assert_close(f.backcast, float(np.mean(r * r)), rtol=1e-14)
    assert f.diagnostics["n_backcast_lookahead"] == r.size
    of = O.filter_variance(r, f.params, bc=float(np.mean(r * r)))
    assert_close(f.sigma2, of["sigma2"], rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# fit behaviour: flags, refusals, non-convergence
# --------------------------------------------------------------------------------------------- #
def test_boundary_flag_on_iid_data():
    """iid returns carry no ARCH effect: α̂ sits on its lower bound and is flagged; the information matrix is then
    singular in β, so the SEs are NaN with a status (never a silent number)."""
    iid = np.random.default_rng(3).standard_normal(2000) * 0.01
    f = G.fit(iid)
    assert f.converged
    assert f.boundary["alpha[1]"] is True and f.params["alpha[1]"] <= 1e-6
    assert f.diagnostics["se_status"] == "hessian_not_negative_definite"
    assert all(math.isnan(v) for v in f.se.values())


def test_near_integrated_and_persistence_bound_on_an_igarch_like_sample():
    f = G.fit(sample("trend"))
    assert f.converged
    assert f.near_integrated is True and f.persistence > 1.0 - 1e-4
    assert f.diagnostics["persistence_at_bound"] is True
    assert f.persistence <= 1.0 - 1e-6 + 1e-12
    assert f.boundary["omega"] is True
    assert_close(f.unconditional_variance, f.params["omega"] / (1.0 - f.persistence), rtol=1e-9)


def test_a_well_specified_fit_is_not_flagged(fits):
    f = fits[(G.GarchSpec(), "garch")]
    assert f.near_integrated is False and f.diagnostics["persistence_at_bound"] is False
    assert not any(f.boundary.values())


def test_constant_series_raises_naming_returns():
    with pytest.raises(ValueError, match="returns"):
        G.fit(np.full(500, 0.01) * 0.0)
    with pytest.raises(ValueError, match="returns"):
        G.fit(np.zeros(500))


def test_short_series_raises_naming_returns():
    r = sample("vf3")
    with pytest.raises(ValueError, match="returns"):
        G.fit(r[:99])
    assert G.fit(r[:100]).nobs == 100


def test_non_p_input_raises_naming_returns():
    dates = np.datetime64("2024-01-02") + np.arange(300)
    with pytest.raises(ValueError, match="returns"):
        G.fit(ReturnSeries(dates, sample("vf3")[:300], measure="Q"))


def test_non_converged_fit_is_reported(monkeypatch):
    monkeypatch.setattr(E, "_SLSQP_MAXITER", 1)
    f = G.fit(sample("vf3"))
    assert f.converged is False
    assert "Iteration limit" in f.diagnostics["message"]
    assert f.diagnostics["code"] == "not_converged"
    fr = G.forecast(f, 5)
    assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == "no_converged_fit"
    assert fr.point_in_time is True


def test_non_finite_optimizer_point_gives_a_nan_fit(monkeypatch):
    """An optimizer that returns a non-finite point (never observed; defensive) yields a non-converged FitResult
    with NaN parameters, path and statistics and code ``optimizer_nonfinite``: never a plausible number."""
    real = E._minimize

    def broken(*args, **kwargs):
        res = real(*args, **kwargs)
        res.x = np.full_like(res.x, np.nan)
        return res

    monkeypatch.setattr(E, "_minimize", broken)
    f = G.fit(sample("vf3"))
    assert f.converged is False and f.diagnostics["code"] == "optimizer_nonfinite"
    assert all(math.isnan(v) for v in f.params.values()) and np.isnan(f.sigma2).all() and math.isnan(f.loglik)
    fr = G.forecast(f, 4)
    assert np.isnan(fr.variance).all() and fr.diagnostics["code"] == "no_converged_fit"


# --------------------------------------------------------------------------------------------- #
# warning safety (VF4)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("spec", [G.GarchSpec(), G.GarchSpec(dist="t", mean="constant")],
                         ids=["garch", "t-const"])
def test_objective_penalty_is_finite_and_silent(spec):
    prob = E._Problem(np.asarray(sample("vf3")), spec, init="backcast", kappa=0.5)
    th = np.array(prob.start_grid()[0], dtype=float)
    good = prob.objective(th)
    assert math.isfinite(good) and good < E._PENALTY
    bad = th.copy()
    bad[prob.i_omega] = -1.0                              # σ² ≤ 0 at every step
    assert prob.objective(bad) == E._PENALTY
    nan = th.copy()
    nan[prob.i_omega] = np.nan
    assert prob.objective(nan) == E._PENALTY
    if prob.i_nu is not None:
        low = th.copy()
        low[prob.i_nu] = 1.5
        assert prob.objective(low) == E._PENALTY


def test_optimizer_warnings_are_recorded_not_raised(monkeypatch):
    real = E._minimize
    calls = {"n": 0}

    def noisy(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 1:
            warnings.warn("Values in x were outside bounds during a minimize step, clipping to bounds",
                          RuntimeWarning)
        return real(*args, **kwargs)

    monkeypatch.setattr(E, "_minimize", noisy)
    f = G.fit(sample("vf3"))
    rec = dict(f.diagnostics["optimizer_warnings"])
    key = ("RuntimeWarning: Values in x were outside bounds during a minimize step, clipping to bounds")
    assert rec == {key: 1}
    assert f.converged


# --------------------------------------------------------------------------------------------- #
# backcast look-ahead (VF3)
# --------------------------------------------------------------------------------------------- #
def test_backcast_lookahead_row():
    g = O.GOLDENS["VF3-LOOKAHEAD"]
    r = np.array(sample("vf3"))
    params = dict(g.setup["params"])
    base = G.filter_variance(r, G.GarchSpec(), params)
    assert base.diagnostics["n_backcast_lookahead"] == 75
    r60 = r.copy()
    r60[60] *= 3.0
    moved = G.filter_variance(r60, G.GarchSpec(), params)
    rel = (moved.sigma2 - base.sigma2) / base.sigma2
    o_base = O.garch_loop(r, 1e-6, (0.08,), (), (0.90,))
    o_moved = O.garch_loop(r60, 1e-6, (0.08,), (), (0.90,))
    o_rel = (o_moved - o_base) / o_base
    assert_close(rel[[0, 10, 40, 60]], o_rel[[0, 10, 40, 60]], rtol=1e-9, label="oracle relative moves")
    assert_close(rel[0], g.values["rel_change_sigma2_0"], rtol=1e-9)
    assert_close(rel[10], g.values["rel_change_sigma2_10"], rtol=1e-9)
    assert_close(rel[0], float(g.printed["rel_change_sigma2_0"]), rtol=1e-2, label="printed 1.14%")
    assert_close(rel[10], float(g.printed["rel_change_sigma2_10"]), rtol=2e-2, label="printed 0.42%")
    r100 = r.copy()
    r100[100] *= 3.0
    far = G.filter_variance(r100, G.GarchSpec(), params)
    assert_close(far.sigma2[:101], base.sigma2[:101], atol=1e-15, rtol=0.0, label="nothing <= 100 moves")
    assert far.sigma2[101] != base.sigma2[101]


def test_origin_forecast_uses_only_the_window():
    r = np.array(sample("vf3"))
    params = dict(O.GOLDENS["VF3-LOOKAHEAD"].setup["params"])
    a = G.forecast_with_params(r[:300], G.GarchSpec(), params, 10)
    r2 = r.copy()
    r2[300:] = -r2[300:] * 5.0
    b = G.forecast_with_params(r2[:300], G.GarchSpec(), params, 10)
    assert_close(a.variance, b.variance, atol=1e-15, rtol=0.0)
    assert a.origin == 299 and a.n_obs == 300


# --------------------------------------------------------------------------------------------- #
# forecasters (VF7)
# --------------------------------------------------------------------------------------------- #
def _window(r, end, W, measure=None):
    seg = np.asarray(r[end - W + 1: end + 1])
    return ForecastInput(origin_index=end, returns=seg, returns_measure=measure)


def test_garch_forecaster_refits_then_keeps_stale_parameters():
    r = sample("garch")
    fc = G.GarchForecaster()
    assert fc.forecaster_id == "garch11-normal" and fc.model_id == "garch11-normal"
    w0 = _window(r, 999, 1000)
    f0 = fc.forecast(w0, 5, refit=True)
    p0 = dict(fc.params)
    expected = O.qmle(np.asarray(w0.returns))
    assert fc.params is not None
    lib_fit = G.fit(np.asarray(w0.returns))
    for k in p0:                                            # wiring: the refit is garch.fit's optimum
        assert_close(p0[k], lib_fit.params[k], rtol=1e-15, label=f"refit = fit {k}")
    assert_close(O.loglik(w0.returns, p0), expected["loglik"], rtol=1e-9, label="refit optimum")
    ref = O.forecast_from_returns(w0.returns, p0, 5)
    assert_close(f0.variance, ref["variance"], rtol=1e-12, label="oracle forecast at the refit params")
    wired = G.forecast_with_params(np.asarray(w0.returns), G.GarchSpec(), p0, 5)
    assert_close(f0.variance, wired.variance, rtol=1e-15, label="wiring")
    assert f0.origin == 999 and f0.n_obs == 1000 and f0.measure == "P-forecast:garch11-normal"
    assert f0.point_in_time is True and f0.diagnostics["refit"] is True
    w1 = _window(r, 1010, 1000)
    f1 = fc.forecast(w1, 5, refit=False)
    assert dict(fc.params) == p0
    assert_close(f1.variance, O.forecast_from_returns(w1.returns, p0, 5)["variance"], rtol=1e-12)
    assert f1.diagnostics["params_origin"] == 999 and f1.diagnostics["refit"] is False


def test_garch_forecaster_failure_policy(monkeypatch):
    r = sample("garch")
    fc = G.GarchForecaster()
    fc.forecast(_window(r, 999, 1000), 3, refit=True)
    p0 = dict(fc.params)
    monkeypatch.setattr(E, "_SLSQP_MAXITER", 1)
    f = fc.forecast(_window(r, 1049, 1000), 3, refit=True)
    assert dict(fc.params) == p0
    assert fc.refit_failures == [1049]
    assert f.diagnostics["refit_failures"] == (1049,)
    assert [e["converged"] for e in fc.refit_log] == [True, False]
    assert_close(f.variance, O.forecast_from_returns(r[50:1050], p0, 3)["variance"], rtol=1e-12)
    first = G.GarchForecaster(forecaster_id="g")
    nan = first.forecast(_window(r, 999, 1000), 3, refit=True)
    assert np.isnan(nan.variance).all() and nan.diagnostics["code"] == "no_converged_fit"
    assert nan.point_in_time is True and nan.lookahead is None
    assert first.refit_failures == [999]


def test_garch_forecaster_refuses_non_p_windows_and_short_refits():
    r = sample("garch")
    fc = G.GarchForecaster()
    with pytest.raises(ValueError, match="returns"):
        fc.forecast(_window(r, 999, 1000, measure="Q"), 3, refit=True)
    with pytest.raises(ValueError, match="returns"):
        fc.forecast(_window(r, 99, 50), 3, refit=True)
    with pytest.raises(ValueError, match="window"):
        fc.forecast(np.asarray(r[:500]), 3, refit=True)


def test_garch_forecaster_on_dated_windows_uses_the_session_origin():
    r = np.asarray(sample("garch")[:400])
    dates = (np.datetime64("2025-01-01") + np.arange(400)).astype("datetime64[us]") + np.timedelta64(21, "h")
    w = ForecastInput(origin_index=399, dates=dates, returns=r)
    f = G.GarchForecaster().forecast(w, 2, refit=True)
    assert f.origin == np.datetime64("2025-01-01") + np.timedelta64(399, "D")


@pytest.mark.parametrize("spec, params", [
    (G.GarchSpec(), {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}),
    (G.GarchSpec(o=1, dist="t"), {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90, "nu": 6.0}),
    (G.GarchSpec(p=2, q=2, mean="constant"),
     {"mu": 1e-4, "omega": 1e-6, "alpha[1]": 0.05, "alpha[2]": 0.03, "beta[1]": 0.5, "beta[2]": 0.4}),
], ids=["garch11", "gjr11-t", "garch22-const"])
def test_param_forecaster_equals_the_oracle_forecast(spec, params):
    r = sample("garch")
    pf = G.ParamForecaster(spec, params)
    w = _window(r, 1499, 500)
    f = pf.forecast(w, 21, refit=True)
    ref = O.forecast_from_returns(w.returns, params, 21, **okw(spec))
    assert_close(f.variance, ref["variance"], rtol=1e-12)
    assert_close(f.total_variance, ref["total_variance"], rtol=1e-12)
    assert f.point_in_time is True and f.model_id == spec.model_id
    g = pf.forecast(w, 21, refit=False)
    assert_close(g.variance, f.variance, rtol=1e-15)
    full = G.ParamForecaster(spec, params, lookahead="full_sample", forecaster_id="fs")
    h = full.forecast(w, 3, refit=False)
    assert h.point_in_time is False and h.lookahead == "full_sample" and full.forecaster_id == "fs"


# --------------------------------------------------------------------------------------------- #
# performance
# --------------------------------------------------------------------------------------------- #
@pytest.mark.performance
@pytest.mark.parametrize("spec, name, guard", [(G.GarchSpec(), "garch", 0.5), (G.GarchSpec(o=1), "gjr", 0.5),
                                              (G.GarchSpec(dist="t"), "t6", 1.0)], ids=["garch", "gjr", "t"])
def test_fit_speed(spec, name, guard):
    """Contract §5.4 guards (n 5000, SEs included); measured 0.07–0.2 s (normal, GJR) and ≈ 0.3 s (std-t) on a
    shared machine. The best of three runs is compared with the guard."""
    r = np.asarray(sample(name))
    best = math.inf
    for _ in range(3):
        t0 = time.perf_counter()
        G.fit(r, spec)
        best = min(best, time.perf_counter() - t0)
    assert best < guard, best
