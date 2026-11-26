"""Regression tests for the Phase 6 review findings on ``dlab.roughvol`` (R4-01, R4-02, R4-05, R4-06).

* R4-01 (performance of the rolling-H backtest): the per-origin AR refits were made cheaper. The Yule-Walker fit
  inside ``ARForecaster`` (Levinson-Durbin on Python floats) must equal ``fit_ar`` to rounding and an independent
  Toeplitz solve (``np.linalg.solve``, not Levinson-Durbin); ``_kernel_stack`` rows equal ``_kernel_table`` and an
  independent betainc evaluation.
* R4-02: ``backtest(target="var")`` is the Table 5.2 analogue, so its default benchmarks are the σ²-level
  regressions (spec §3.7: "Variance-level versions (Table 5.2) are the same regressions run on σ² rather than
  log σ²"): ids ``ar5-var``, ``ar10-var``, ``har-var``, with forecasts equal to an in-test Yule-Walker / OLS on RV.
* R4-05: ``RFSVForecaster(scaling_deltas=...)`` needs at least three lags (``fit_scaling`` does), checked at
  construction and naming ``scaling_deltas``.
* R4-06: a trailing H window on which the scaling fit is undefined (constant log RV) gives an all-NaN forecast
  with code ``scaling_fit_failed`` and the run continues (contract §8.1 RF7 / VF7 (b)); the whole-sample fit of
  ``lookahead="paper"`` still raises, now naming ``rv``.

Golden sources: in-test numpy / scipy (Toeplitz solve, ``np.linalg.lstsq``) and the spec text; never the code
under test.

Sources: Phase 6 interface contract §8.1, §8.2 (performance row, G28, RF7), §0.3 RF7, RF8, VF7; SPEC_ROUGH_VOLATILITY
§3.7; ERRATA RV-06, RV-21.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import linalg, special

from dlab.roughvol import benchmarks as B
from dlab.roughvol import evaluate as E
from dlab.roughvol import forecast as F
from dlab.roughvol.forecast import RFSVForecaster
from dlab.roughvol.rfsv import daily_proxy, simulate_rfsv
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import evaluation as OE
from dlab.volforecast.base import ForecastInput


def rv_fixture(n: int, seed: int = 20261126) -> np.ndarray:
    return np.exp(OE.horse_race_fixture(n, seed=seed))


# --------------------------------------------------------------------------------------------- #
# independent references (numpy / scipy only)
# --------------------------------------------------------------------------------------------- #
def yw_toeplitz(y: np.ndarray, p: int) -> tuple[float, np.ndarray, float]:
    """(mean, phi, sigma2) by solving the Yule-Walker system with the biased autocovariances directly."""
    n = y.size
    mu = y.mean()
    z = y - mu
    g = np.array([z[: n - k] @ z[k:] / n for k in range(p + 1)])
    phi = np.linalg.solve(linalg.toeplitz(g[:p]), g[1:])
    return mu, phi, g[0] - phi @ g[1:]


def ar_path(mu: float, phi: np.ndarray, y: np.ndarray, H: int) -> np.ndarray:
    hist = list(y[-phi.size:] - mu)
    out = []
    for _ in range(H):
        nxt = sum(phi[i] * hist[-1 - i] for i in range(phi.size))
        hist.append(nxt)
        out.append(nxt + mu)
    return np.array(out)


def ar_err_var(phi: np.ndarray, s2: float, H: int) -> np.ndarray:
    psi = [1.0]
    for j in range(1, H):
        psi.append(sum(phi[i] * psi[j - 1 - i] for i in range(min(phi.size, j))))
    return s2 * np.cumsum(np.square(psi))


def har_paper_forecast(y: np.ndarray, h: int) -> float:
    """Spec-literal HAR (6 / 21 terms over 5 / 20), OLS of y_{s+h} on (1, d, w, m) by ``np.linalg.lstsq``."""
    n = y.size
    rows = np.array([[1.0, y[s], y[s - 5:s + 1].sum() / 5.0, y[s - 20:s + 1].sum() / 20.0] for s in range(20, n)])
    X, tgt = rows[: n - 20 - h], y[20 + h:]
    beta = np.linalg.lstsq(X, tgt, rcond=None)[0]
    return float(rows[-1] @ beta)


# --------------------------------------------------------------------------------------------- #
# R4-01: the faster hot paths change numbers only at rounding level
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("H", [0.07, 0.14, 0.3])
def test_kernel_stack_rows_equal_kernel_table(H):
    F._kernel_stack.cache_clear()
    raw, cum = F._kernel_stack(H, 20, 1000)
    assert raw.shape == cum.shape == (20, 1000) and not raw.flags.writeable and not cum.flags.writeable
    for j in range(1, 21):
        r, c, _ = F._kernel_table(H, j, 1000)
        assert np.array_equal(raw[j - 1], r) and np.array_equal(cum[j - 1], c), j
        # and an independent betainc evaluation of the bucket masses
        x = np.arange(1001) / j
        wc = special.betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + x))
        assert_close(raw[j - 1], wc[:-1] - wc[1:], rtol=1e-14, atol=0.0)


@pytest.mark.parametrize("p", [5, 10])
@pytest.mark.parametrize("space", ["log", "var"])
def test_ar_forecaster_yw_equals_fit_ar_and_a_toeplitz_solve(p, space):
    rv = rv_fixture(500, 7)
    y = np.log(rv) if space == "log" else rv
    f = B.ARForecaster(p, space=space)
    fr = f.forecast(ForecastInput(origin_index=499, rv=rv, rv_measure="P"), 20, refit=True)
    fit = B.fit_ar(y, p, horizon=20)
    d = fr.diagnostics
    # the forecaster's per-origin Levinson-Durbin runs on Python floats: equal to fit_ar to rounding
    assert_close(d["coef"], fit.coef, rtol=1e-12, atol=1e-15 * float(np.abs(fit.coef).max()))
    assert_close([fr.params["mean"], fr.params["sigma2"]], [fit.mean, fit.sigma2], rtol=1e-12)
    assert_close([fr.params[f"phi[{i + 1}]"] for i in range(p)], fit.phi, rtol=1e-12, atol=1e-15)
    if space == "log":
        assert_close(d["err_var"], fit.err_var, rtol=1e-12)
    assert d["yw_condition_warning"] is fit.yw_condition_warning is False
    assert_close(d["condition_number"], fit.diagnostics["condition_number"], rtol=1e-10)
    mu, phi, s2 = yw_toeplitz(y, p)
    m = fr.log_variance if space == "log" else fr.variance
    assert_close(m, ar_path(mu, phi, y, 20), rtol=1e-10)
    assert_close(fr.params["mean"], mu, rtol=1e-13)
    assert_close([fr.params[f"phi[{i + 1}]"] for i in range(p)], phi, rtol=1e-9, atol=1e-12)
    assert_close(fr.params["sigma2"], s2, rtol=1e-10)
    if space == "log":
        assert_close(d["err_var"], ar_err_var(phi, s2, 20), rtol=1e-9)
        assert_close(fr.variance, np.exp(m + 0.5 * ar_err_var(phi, s2, 20)), rtol=1e-9)
    # stale coefficients extended to more horizons keep the same YW fit (VF7)
    fr40 = f.forecast(ForecastInput(origin_index=499, rv=rv, rv_measure="P"), 40, refit=False)
    m40 = fr40.log_variance if space == "log" else fr40.variance
    assert_close(m40, ar_path(mu, phi, y, 40), rtol=1e-10)
    assert fr40.diagnostics["refit"] is False


def test_ar_forecaster_constant_window_still_raises_naming_y():
    rv = np.full(400, 1e-4)
    with pytest.raises(ValueError, match=r"^y"):
        B.ARForecaster(5).forecast(ForecastInput(origin_index=399, rv=rv, rv_measure="P"), 5, refit=True)


def test_ar_forecaster_near_unit_root_window_keeps_the_rf8_warning():
    y = np.sin(2.0 * np.pi * np.arange(500) / 500.0)          # an exact AR(2): λmin < 1e-8 λmax at p = 10
    fr = B.ARForecaster(10).forecast(ForecastInput(origin_index=499, rv=np.exp(y), rv_measure="P"), 5, refit=True)
    fit = B.fit_ar(np.log(np.exp(y)), 10, horizon=5)          # the forecaster sees log(exp(y)), not y bitwise
    assert fit.yw_condition_warning is True
    assert fr.diagnostics["yw_condition_warning"] is True
    # λmin is ~1e-8 λmax: two LAPACK drivers agree on it to ~eps/1e-8 relative
    assert_close(fr.diagnostics["condition_number"], fit.diagnostics["condition_number"], rtol=1e-4)
    # an ill-conditioned system (cond ~1e8): rounding-order differences are amplified up to cond · eps
    assert_close(fr.diagnostics["coef"], fit.coef, rtol=1e-6, atol=1e-6)


# --------------------------------------------------------------------------------------------- #
# R4-02: target="var" benchmarks are the variance-level regressions (Table 5.2)
# --------------------------------------------------------------------------------------------- #
def test_var_target_default_benchmarks_are_variance_level_regressions():
    rv = rv_fixture(360, 11)
    W = 300
    bt = E.backtest(rv, horizons=(1, 5), window=W, target="var")
    assert tuple(dict.fromkeys(bt.model_id)) == ("rfsv", "ar5-var", "ar10-var", "har-var")
    origins = bt.diagnostics["origins"]
    for j in (0, 17, origins.size - 1):
        t = int(origins[j])
        y = rv[t - W + 1:t + 1]
        for p in (5, 10):
            mu, phi, _ = yw_toeplitz(y, p)
            path = ar_path(mu, phi, y, 5)
            for h in (1, 5):
                assert_close(bt.diagnostics["forecasts"][f"ar{p}-var"][h][j], path[h - 1], rtol=1e-10,
                             label=f"ar{p}-var t {t} h {h}")
        for h in (1, 5):
            assert_close(bt.diagnostics["forecasts"]["har-var"][h][j], har_paper_forecast(y, h), rtol=1e-9,
                         label=f"har-var t {t} h {h}")
    # the log-RV target (Table 5.1) keeps the log-space benchmarks
    lg = E.backtest(rv, horizons=(1,), window=W)
    assert tuple(dict.fromkeys(lg.model_id)) == ("rfsv", "ar5", "ar10", "har")
    assert "Table 5.2" in bt.table() and "Table 5.1" in lg.table()


# --------------------------------------------------------------------------------------------- #
# R4-05: scaling_deltas needs >= 3 lags, checked up front
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("deltas", [(1, 2), [3, 7]])
def test_two_scaling_deltas_raise_at_construction_naming_scaling_deltas(deltas):
    with pytest.raises(ValueError, match=r"^scaling_deltas"):
        RFSVForecaster(scaling_deltas=deltas)
    rv = rv_fixture(700, 3)
    with pytest.raises(ValueError, match=r"^scaling_deltas"):           # the paper look-ahead path too
        F._full_sample_forecaster(np.log(rv), {"scaling_deltas": deltas})


def test_three_scaling_deltas_are_accepted_and_used():
    f = RFSVForecaster(scaling_deltas=(1, 2, 3), min_hurst_obs=300)
    assert f.scaling_deltas == (1, 2, 3)
    rv = rv_fixture(400, 5)
    fr = f.forecast(ForecastInput(origin_index=399, rv=rv, rv_measure="P"), 5, refit=False)
    assert "code" not in fr.diagnostics or fr.diagnostics["code"] == "h_outside_guardrail"


# --------------------------------------------------------------------------------------------- #
# R4-06: a degenerate trailing window is a per-origin NaN, not an abort
# --------------------------------------------------------------------------------------------- #
def _stale_then_live(live: str = "iid") -> np.ndarray:
    """350 identical RV days (e.g. vendor-padded stale data), then 400 live days: iid lognormal (the reviewer's
    probe) or a seeded RFSV full-day proxy (rough, so the trailing Ĥ lies inside the guardrail)."""
    if live == "iid":
        rng = independent_seeds(1, base=7712)[0]
        tail = np.exp(np.log(1e-4) + 0.5 * rng.standard_normal(400))
    else:
        seed = independent_seeds(1, base=7713)[0]
        paths = simulate_rfsv(400, H=0.14, nu=0.3, alpha=5e-4, m=-5.0, steps_per_day=8, seed=seed)
        tail = np.asarray(daily_proxy(paths, kind="full").values[0])
    return np.r_[np.full(350, 1e-4), tail]


def test_constant_trailing_window_gives_nan_with_code():
    rv = _stale_then_live()
    f = RFSVForecaster()
    fr = f.forecast(ForecastInput(origin_index=320, rv=rv[:321], rv_measure="P"), 5, refit=False)
    assert fr.diagnostics["code"] == "scaling_fit_failed"
    assert np.isnan(fr.variance).all() and np.isnan(fr.log_variance).all()
    assert fr.diagnostics["h_anchor"] == 319 and "m(q, Delta) = 0" in fr.diagnostics["fit_error"]
    assert math.isnan(fr.params["H"]) and math.isnan(fr.params["nu"])
    # the failure is cached per anchor and repeated identically
    again = f.forecast(ForecastInput(origin_index=321, rv=rv[:322], rv_measure="P"), 5, refit=False)
    assert again.diagnostics["code"] == "scaling_fit_failed" and again.diagnostics["h_anchor"] == 319


def test_backtest_continues_past_degenerate_trailing_windows():
    rv = _stale_then_live("rough")
    bt = E.backtest(rv, horizons=(1,), window=300, models={"rfsv": RFSVForecaster()})
    o = bt.diagnostics["origins"]
    fc = bt.diagnostics["forecasts"]["rfsv"][1]
    codes = bt.diagnostics["nan_codes_by_model"]["rfsv"]
    assert "scaling_fit_failed" in codes
    early = o < 359                                    # anchors 299, 319, 339 see only the constant stretch
    assert np.isnan(fc[early]).all()
    # anchor 359 onwards the window holds live data and the fit is defined: no scaling_fit_failed there
    log = bt.diagnostics["h_refresh_log"]["rfsv"]
    assert all(math.isnan(log[a][0]) for a in (299, 319, 339))
    assert all(math.isfinite(log[a][0]) for a in log if a >= 359)
    assert np.isfinite(fc[o >= 359]).any()
    assert math.isfinite(bt.p_for("rfsv", 1))


def test_paper_lookahead_on_a_constant_series_raises_naming_rv():
    with pytest.raises(ValueError, match=r"^rv"):
        E.backtest(np.full(700, 1e-4), horizons=(1,), window=300, models={"rfsv": RFSVForecaster()},
                   lookahead="paper")
