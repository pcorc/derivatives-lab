"""RiskMetrics EWMA: ``ewma_variance``, weights, window statistics, ``EWMAModel`` and ``EWMAForecaster`` (Phase 6
contract VF3, VF15, §5.2, §5.4; gate G4).

Rows covered:

* **G-EWMA** (λ .94): Σ of the first 10 / 75 / 250 weights 0.461384885905101 / 0.990348628784512 /
  0.999999808590539 = 1 − λⁿ; 1/(1 − λ) 16.666667, centre of mass 15.666667, weight half-life 11.202306
  (rtol 1e-14 against in-test arithmetic and the oracle's stored values); ``ewma_weights`` is R1 over the lag n;
* **G-REC EWMA path** and the filter on 5000 draws vs the oracle loop (``O.ewma_loop``; rtol 1e-13); σ²_1 = bc
  (VF3), ``init="sample_var"``;
* **long-run limit** (spec §9.4): after a constant squared return c², σ²_t − c² decays by exactly λ per session;
* **EWMAModel** (VolModel binding): fixed-λ ``FitResult`` (no estimation, ``cov_type`` "none"), ``filter`` =
  ``ewma_variance`` (wiring), flat ``forecast``, seeded IGARCH-type ``simulate`` reproducing the oracle loop
  with ω = 0, α = 1 − λ, β = λ (``sigma2_0`` required), ``news_impact`` λs² + (1 − λ)e² (R1; ``sigma2_prev``
  required);
* **EWMAForecaster**: flat σ²_{t+1} of the window's own filter (oracle loop), ``refit`` ignored, label
  ``P-forecast:ewma``, non-P windows raise naming ``returns``;
* input policy.

Golden sources: ``dlab.tests._p6_oracle.garch`` (``ewma_loop``, ``ewma_weights``, ``ewma_window_stats``, the
loop simulator, the Gaussian terms) and in-test arithmetic.

Sources: Phase 6 interface contract §0.3 VF3, VF6, VF14, VF15, §5.2, §5.4; SPEC_GREEKS §3.9 (EWMA), §9.4.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import garch as O
from dlab.tests.volforecast._oracle_b4 import sample
from dlab.volforecast import ewma as W
from dlab.volforecast.base import FilterResult, FitResult, ForecastInput

G_EWMA = O.GOLDENS["G-EWMA"]
G_REC = O.GOLDENS["G-REC"]


@pytest.fixture(autouse=True)
def _runtime_warnings_are_errors():
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        yield


# --------------------------------------------------------------------------------------------- #
# G-EWMA: weights and window statistics
# --------------------------------------------------------------------------------------------- #
def test_g_ewma_weight_sums():
    for N, stored in zip(G_EWMA.setup["n"], G_EWMA.values["weight_sums"]):
        w = W.ewma_weights(0.94, np.arange(1, N + 1))
        assert w.shape == (N,)
        assert_close(w, O.ewma_weights(0.94, N), rtol=1e-14, label=f"weights {N}")
        assert_close(w.sum(), 1.0 - 0.94 ** N, rtol=1e-14, label=f"1 - lam^{N}")
        assert_close(w.sum(), stored, rtol=1e-14, label=f"stored {N}")


def test_ewma_weights_is_r1_over_the_lag():
    v = W.ewma_weights(0.94, 1)
    assert isinstance(v, float)
    assert_close(v, 0.06, rtol=1e-15)
    assert_close(W.ewma_weights(0.94, 3), 0.06 * 0.94 ** 2, rtol=1e-15)
    one = W.ewma_weights(0.94, np.array([5]))
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    assert W.ewma_weights(0.97, np.ones((2, 3), dtype=int)).shape == (2, 3)
    for bad in (0, -1, 1.5, True, "3", np.array([1.0, 2.0])):
        with pytest.raises(ValueError, match="n"):
            W.ewma_weights(0.94, bad)
    for bad in (0.0, 1.0, np.nan, np.inf, True):
        with pytest.raises(ValueError, match="lam"):
            W.ewma_weights(bad, 3)


def test_g_ewma_window_stats():
    s = W.ewma_window_stats(0.94)
    o = O.ewma_window_stats(0.94)
    for key in ("effective_window", "centre_of_mass", "weight_half_life"):
        assert isinstance(s[key], float)
        assert_close(s[key], o[key], rtol=1e-14, label=key)
        assert_close(s[key], G_EWMA.values[key], rtol=1e-14, label=f"stored {key}")
        assert_close(s[key], float(G_EWMA.printed[key]), rtol=1e-6, label=f"printed {key}")
    with pytest.raises(TypeError):
        s["effective_window"] = 1.0


# --------------------------------------------------------------------------------------------- #
# the filter
# --------------------------------------------------------------------------------------------- #
def test_g_rec_ewma_path():
    eps = np.array(G_REC.setup["eps"])
    f = W.ewma_variance(eps)
    assert isinstance(f, FilterResult)
    assert_close(f.sigma2, G_REC.values["ewma_sigma2"], rtol=1e-13, label="stored")
    ref = O.ewma_loop(eps, 0.94, include_next=True)
    assert_close(f.sigma2, ref[:-1], rtol=1e-13)
    assert_close(f.sigma2_next, ref[-1], rtol=1e-13)
    assert_close(f.sigma2[0], O.backcast(eps), rtol=1e-15, label="sigma2_1 = bc")
    assert_close(f.backcast, G_REC.values["backcast"], rtol=1e-15)
    assert f.model_id == "ewma" and dict(f.params) == {"lam": 0.94} and f.measure == "P" and f.origin == 4


@pytest.mark.parametrize("lam", [0.94, 0.97, 0.5])
def test_filter_on_5000_draws_matches_the_oracle_loop(lam):
    r = np.asarray(sample("garch"))
    f = W.ewma_variance(r, lam=lam)
    ref = O.ewma_loop(r, lam, include_next=True)
    assert_close(f.sigma2, ref[:-1], rtol=1e-13)
    assert_close(f.sigma2_next, ref[-1], rtol=1e-13)
    assert_close(f.std_resid, r / np.sqrt(ref[:-1]), rtol=1e-12)
    assert_close(f.loglik, float(np.sum(O.normal_loglik_terms(r, ref[:-1]))), rtol=1e-12, label="Gaussian QL")
    assert f.diagnostics["n_backcast_lookahead"] == 75


def test_sample_var_init_and_dated_series():
    r = np.asarray(sample("vf3"))
    f = W.ewma_variance(r, init="sample_var")
    assert_close(f.sigma2[0], float(np.mean(r * r)), rtol=1e-15)
    assert f.diagnostics["n_backcast_lookahead"] == r.size
    dates = (np.datetime64("2026-01-01") + np.arange(r.size)).astype("datetime64[us]") + np.timedelta64(21, "h")
    g = W.ewma_variance(ReturnSeries(dates, r))
    assert g.origin == np.datetime64("2026-01-01") + np.timedelta64(r.size - 1, "D")


def test_long_run_limit_after_a_constant_squared_return():
    """Spec §9.4: with r_t² = c² from some t on, σ²_{t+1} − c² = λ(σ²_t − c²) exactly (geometric decay)."""
    lam, c = 0.94, 0.02
    r = np.concatenate([np.asarray(sample("vf3"))[:100], np.full(300, c)])
    s2 = np.append(W.ewma_variance(r, lam=lam).sigma2, W.ewma_variance(r, lam=lam).sigma2_next)
    d = s2[101:] - c * c
    k = np.arange(d.size)
    assert_close(d[:60], d[0] * lam ** k[:60], rtol=1e-11, label="geometric decay")
    # later cells: rounding of sigma2 (~c^2 * 1e-16 per step) dominates the shrinking difference
    assert_close(d, d[0] * lam ** k, atol=2e-17, rtol=1e-11, label="geometric decay (absolute)")


def test_zero_variance_is_flagged_not_silent():
    r = np.zeros(120)
    r[100] = 0.01
    f = W.ewma_variance(r)
    assert f.diagnostics["code"] == "zero_variance"
    assert math.isnan(f.loglik) and np.isnan(f.std_resid[:101]).all()
    assert f.sigma2_next > 0.0


# --------------------------------------------------------------------------------------------- #
# EWMAModel
# --------------------------------------------------------------------------------------------- #
def test_ewma_model_fit_is_the_fixed_lambda_filter():
    r = np.asarray(sample("garch"))
    m = W.EWMAModel()
    f = m.fit(r)
    assert isinstance(f, FitResult) and f.model_id == "ewma" and f.spec is None
    assert f.converged is True and f.cov_type == "none" and not f.se and not f.se_robust
    assert f.k == 0 and f.persistence == 1.0 and f.near_integrated is True
    assert math.isnan(f.unconditional_variance) and math.isnan(f.half_life) and math.isnan(f.scale)
    ref = O.ewma_loop(r, 0.94, include_next=True)
    assert_close(f.sigma2, ref[:-1], rtol=1e-13)
    assert_close(f.sigma2_next, ref[-1], rtol=1e-13)
    ll = float(np.sum(O.normal_loglik_terms(r, ref[:-1])))
    assert_close(f.loglik, ll, rtol=1e-12)
    assert_close(f.aic, -2.0 * ll, rtol=1e-12)
    assert f.point_in_time is True and f.measure == "P"
    assert m.fit(r, lookahead="paper").point_in_time is False
    with pytest.raises(ValueError, match="returns"):
        m.fit(ReturnSeries(np.datetime64("2026-01-01") + np.arange(10), r[:10], measure="Q"))


def test_wiring_ewma_model_filter_and_forecast():
    r = np.asarray(sample("vf3"))
    m = W.EWMAModel(lam=0.97)
    a = m.filter(r, {"lam": 0.97})
    b = W.ewma_variance(r, lam=0.97)
    assert_close(a.sigma2, b.sigma2, rtol=1e-15)
    fit = m.fit(r)
    fr = m.forecast(fit, 10)
    assert_close(fr.variance, np.full(10, O.ewma_loop(r, 0.97, include_next=True)[-1]), rtol=1e-13)
    assert fr.model_id == "ewma" and fr.measure == "P-forecast:ewma" and fr.diagnostics["forecast_rule"] == "flat"
    assert_close(fr.total_variance, np.arange(1, 11) * fr.variance[0], rtol=1e-14)
    assert fr.origin == r.size - 1 and dict(fr.params) == {"lam": 0.97}
    with pytest.raises(ValueError, match="lam"):
        m.filter(r, {})
    with pytest.raises(ValueError, match="fit"):
        m.forecast(object(), 3)


def test_ewma_model_simulate_reproduces_the_igarch_loop():
    m = W.EWMAModel()
    with pytest.raises(ValueError, match="sigma2_0"):
        m.simulate({"lam": 0.94}, 10)
    sim = m.simulate({"lam": 0.94}, 400, seed=9, sigma2_0=1e-4)
    eps, s2 = O.simulate(0.0, (1.0 - 0.94,), (), (0.94,), 400, rng=np.random.default_rng(9), burn=0,
                         sigma2_0=1e-4)
    assert_close(sim.sigma2[0], s2, rtol=1e-14)
    assert_close(sim.returns[0], eps, rtol=1e-14, atol=1e-300)
    assert_close(sim.sigma2[0, 1:], 0.94 * sim.sigma2[0, :-1] + 0.06 * sim.returns[0, :-1] ** 2, rtol=1e-14)
    assert sim.measure == "P" and sim.diagnostics["model_id"] == "ewma" and sim.diagnostics["seed"] == 9
    with pytest.raises(ValueError, match="measure"):
        m.simulate({"lam": 0.94}, 10, sigma2_0=1e-4, measure="Q")


def test_ewma_model_news_impact():
    m = W.EWMAModel()
    v = m.news_impact({"sigma2_prev": 2e-4}, 0.01)
    assert isinstance(v, float)
    assert_close(v, 0.94 * 2e-4 + 0.06 * 1e-4, rtol=1e-15)
    e = np.array([-0.02, 0.0, 0.03])
    assert_close(m.news_impact({"sigma2_prev": 1e-4, "lam": 0.9}, e), 0.9e-4 + 0.1 * e * e, rtol=1e-15)
    with pytest.raises(ValueError, match="sigma2_prev"):
        m.news_impact({"lam": 0.94}, 0.01)
    with pytest.raises(ValueError, match="eps"):
        m.news_impact({"sigma2_prev": 1e-4}, np.inf)


# --------------------------------------------------------------------------------------------- #
# EWMAForecaster
# --------------------------------------------------------------------------------------------- #
def test_ewma_forecaster_is_flat_from_the_window_filter():
    r = np.asarray(sample("garch"))
    fc = W.EWMAForecaster()
    assert fc.forecaster_id == "ewma"
    w = ForecastInput(origin_index=1499, returns=r[1000:1500])
    a = fc.forecast(w, 5, refit=True)
    b = fc.forecast(w, 5, refit=False)
    ref = O.ewma_loop(r[1000:1500], 0.94, include_next=True)[-1]
    assert_close(a.variance, np.full(5, ref), rtol=1e-13)
    assert_close(b.variance, a.variance, rtol=1e-15)
    assert a.origin == 1499 and a.n_obs == 500 and a.point_in_time is True and a.measure == "P-forecast:ewma"
    with pytest.raises(ValueError, match="returns"):
        fc.forecast(ForecastInput(origin_index=99, returns=r[:100], returns_measure="Q"), 3, refit=False)


def test_ewma_input_policy():
    r = np.asarray(sample("vf3"))
    for bad in (0.0, 1.0, -0.5, np.nan, True, "0.94", None):
        with pytest.raises(ValueError, match="lam"):
            W.ewma_variance(r, lam=bad)
        with pytest.raises(ValueError, match="lam"):
            W.EWMAForecaster(lam=bad)
    with pytest.raises(ValueError, match="init"):
        W.EWMAModel(init="zero")
    for bad in ([0.01, np.nan], [0.01, np.inf], [], [[0.01]], "x"):
        with pytest.raises(ValueError, match="returns"):
            W.ewma_variance(bad)
