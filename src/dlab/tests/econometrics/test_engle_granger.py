"""``timeseries_tests.engle_granger`` (contract §3.1, §3.2 G-EG-DET, EG size; EC7, EC8) [M].

u = y - a - (d t) - b x by OLS (``econometrics.regression.ols``); ADF("n") on u (fixed ``lags`` or autolag on the
common sample); p = MacKinnon (1994) N = 2 with regression = trend; critical values MacKinnon (2010) N = 2 at
T = len(y) - 1 (the statsmodels ``coint`` convention: at n 200 the critical values are at 199 for every lag,
NOT at the ADF regression nobs).

Golden G-EG-DET ("Derived"): z = 2 + 1.5y + 0.8 sin 0.9t + 0.4 cos 2.3t with y = the G-ADF-DET walk; every
expected value is computed by ``_p6_oracle.econ`` in the test (beta 1.498249124697; lags 0 -9.594760971740,
p 2.64e-15; lags 1 -11.928539305225; crit {-3.952321, -3.367006, -3.065831} are the printed documentation).
Autolag picks lag 15 on this fixture: the ols (QR) vs lstsq levels residuals differ at 2.7e-15, which the
cond-2.7e4 lag-15 design turns into <= 4.5e-11 absolute on a statistic of -0.2155 (numpy 1.26; G0-econ saw a
1.5e-11 relative cross-venv spread), so the end-to-end autolag rows use atol 1e-9 and the ADF step on the
oracle's own residual is checked at rtol 1e-12.

Size (master spec §9 "EG gate rejects independent random walks at nominal size"): two independent random walks,
n 500, fixed lag 0 (the exact Dickey-Fuller null of the residual regression), rejection at 5% within 3 SE of
0.05 over 2000 replications (``slow``); non-slow 400 replications within 4 SE.

Sources: Phase 6 interface contract §0.3 EC7, EC8, §0.5, §1.1 (coint critical values at len(y) - 1), §3.1,
§3.2; SPEC_DERIVATIVES_LAB §3.11 (rung 1), §9; catalog MS.C32, GV.C22; MacKinnon (1994, 2010).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import PriceSeries, ReturnSeries
from dlab.econometrics._result import StatTestResult
from dlab.econometrics.timeseries_tests import engle_granger
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import econ as O

Z, Y = O.fixture_eg()
DATES = np.arange("2021-01-01", "2021-07-20", dtype="datetime64[D]")[:200]


@pytest.mark.parametrize("lags", [0, 1, 3])
def test_g_eg_det_fixed_lags(lags):
    res = engle_granger(Z, Y, lags=lags)
    ora = O.engle_granger(Z, Y, trend="c", lags=lags)
    assert isinstance(res, StatTestResult) and res.name == "engle_granger" and res.regression == "c"
    assert_close(res.statistic, ora["stat"], rtol=1e-12, label="stat")
    assert_close(res.pvalue, ora["pvalue"], rtol=1e-10, atol=1e-300, label="p")
    assert res.lags == lags and res.nobs == ora["nobs"] == 199 - lags
    for lev in ("1%", "5%", "10%"):
        assert_close(res.critical_values[lev], ora["crit"][lev], rtol=1e-10, label=lev)
    d = res.diagnostics
    assert_close([d["alpha"], d["beta"]], [ora["alpha"], ora["beta"]], rtol=1e-12, label="levels")
    assert d["delta"] is None and d["n_vars"] == 2 and d["crit_nobs"] == 199
    assert_close(d["resid"], ora["resid"], rtol=1e-9, atol=1e-12, label="resid")
    g = O.GOLDENS["G-EG-DET"].values
    if lags in (0, 1):
        assert_close(res.statistic, g[f"stat_lags{lags}"], rtol=1e-11, label="stored golden")


def test_g_eg_det_critical_values_do_not_depend_on_the_lag():
    """Critical values at T = len(y) - 1 = 199 for every lag (statsmodels ``coint``), not at the ADF nobs."""
    c0 = engle_granger(Z, Y, lags=0).critical_values
    c3 = engle_granger(Z, Y, lags=3).critical_values
    crit = O.mackinnon_crit(regression="c", n_vars=2, nobs=199)
    for lev in ("1%", "5%", "10%"):
        assert_close([c0[lev], c3[lev]], [crit[lev]] * 2, rtol=1e-12, label=lev)
        assert_close(c0[lev], O.GOLDENS["G-EG-DET"].values["crit_T199"][lev], rtol=1e-11)


@pytest.mark.parametrize("method", ["AIC", "BIC", "t-stat"])
def test_autolag_equals_the_oracle(method):
    """Autolag picks lag 15 here. The levels residual of ``regression.ols`` (pivoted QR) and the oracle's
    ``lstsq`` differ by <= 2.7e-15 (u is O(1)); the lag-15 ADF design has cond 2.7e4, and the statistic
    (-0.2155) is a cancellation-limited small number, so the end-to-end gap is up to 4.5e-11 absolute on numpy
    1.26 (9e-13 on 2.x; measured). Hence atol 1e-9 end to end, and the ADF step itself on the oracle's own
    residual at rtol 1e-12 (it is bit-identical in the measurement)."""
    res = engle_granger(Z, Y, autolag=method)
    ora = O.engle_granger(Z, Y, trend="c", autolag=method)
    assert res.lags == ora["usedlag"] and res.nobs == ora["nobs"]
    assert_close(res.statistic, ora["stat"], rtol=1e-10, atol=1e-9, label="stat")
    assert_close(res.pvalue, ora["pvalue"], rtol=1e-9, atol=1e-10, label="p")
    assert res.diagnostics["autolag"] == method
    assert res.diagnostics["maxlag"] == O.adf_maxlag(200, "n")
    from dlab.econometrics.timeseries_tests import adf

    same_u = adf(ora["resid"], regression="n", autolag=method)
    ora_u = O.adf(ora["resid"], regression="n", autolag=method)
    assert same_u.lags == ora_u["usedlag"]
    assert_close(same_u.statistic, ora_u["stat"], rtol=1e-12, label="ADF step on the oracle residual")


def test_trend_ct_equals_the_oracle():
    for lags in (0, 2):
        res = engle_granger(Z, Y, trend="ct", lags=lags)
        ora = O.engle_granger(Z, Y, trend="ct", lags=lags)
        assert res.regression == "ct"
        assert_close(res.statistic, ora["stat"], rtol=1e-11, label="stat ct")
        assert_close(res.pvalue, ora["pvalue"], rtol=1e-10, atol=1e-300, label="p ct")
        assert_close(res.diagnostics["delta"], ora["delta"], rtol=1e-9, atol=1e-12, label="delta")
        crit = O.mackinnon_crit(regression="ct", n_vars=2, nobs=199)
        for lev in ("1%", "5%", "10%"):
            assert_close(res.critical_values[lev], crit[lev], rtol=1e-12, label=lev)


def test_levels_regression_uses_regression_ols():
    """Wiring: alpha / beta equal ``econometrics.regression.ols`` on [1, x] (contract §3: EG's levels
    regression uses ``regression.ols``)."""
    from dlab.econometrics.regression import ols

    fit = ols(Z, Y, add_constant=True)
    d = engle_granger(Z, Y, lags=0).diagnostics
    assert_close([d["alpha"], d["beta"]], list(fit.params), rtol=1e-15, label="wiring")
    assert_close(d["levels_r2"], fit.r2, rtol=1e-15)
    assert d["near_collinear"] is False


# --------------------------------------------------------------------------------------------- #
# labels and refusals
# --------------------------------------------------------------------------------------------- #
def test_labels_price_series_levels_give_p():
    py, px = PriceSeries(DATES, np.exp(0.01 * Z)), PriceSeries(DATES, np.exp(0.01 * Y))
    res = engle_granger(py, px, lags=1)
    assert res.measure == "P"
    assert_close(res.statistic, engle_granger(np.exp(0.01 * Z), np.exp(0.01 * Y), lags=1).statistic,
                 rtol=1e-15)
    q = ReturnSeries(DATES, 0.001 * np.sin(np.arange(200.0)), measure="Q")
    q2 = ReturnSeries(DATES, 0.001 * np.cos(0.3 * np.arange(200.0)) + 0.0005 * np.sin(np.arange(200.0)),
                      measure="Q")
    assert engle_granger(q, q2, lags=0).measure == "Q"
    with pytest.raises(ValueError, match="measure"):
        engle_granger(q, px, lags=0)                    # mixed labels Q / P
    with pytest.raises(ValueError, match="measure"):
        engle_granger(q, q2, lags=0, measure="P")
    assert engle_granger(Z, Y, lags=0, measure="traded").measure == "P"


@pytest.mark.parametrize("bad, name", [
    (dict(x=np.column_stack([Y, Y ** 2])), "x"),
    (dict(x=Y[:-1]), "x"),
    (dict(x=np.full(200, 4.0)), "x"),
    (dict(y=np.append(Z[:-1], np.nan)), "y"),
    (dict(x=np.append(Y[:-1], np.inf)), "x"),
    (dict(trend="n"), "trend"),
    (dict(trend="ctt"), "trend"),
    (dict(lags=-2), "lags"),
    (dict(autolag="aic"), "autolag"),
])
def test_refusals_name_the_argument(bad, name):
    kw = dict(y=Z, x=Y)
    kw.update(bad)
    y, x = kw.pop("y"), kw.pop("x")
    with pytest.raises(ValueError, match=name):
        engle_granger(y, x, **kw)


def test_exactly_collinear_levels_give_nan_with_a_code():
    """y an exact affine function of x: the residual is rounding noise, so the statistic is NaN with code
    "perfect_fit_levels" (statsmodels returns -inf with a CollinearityWarning; recorded deviation)."""
    y = 3.0 + 2.0 * Y
    res = engle_granger(y, Y, lags=1)
    assert math.isnan(res.statistic) and math.isnan(res.pvalue)
    assert res.diagnostics["code"] == "perfect_fit_levels"
    assert res.diagnostics["near_collinear"] is True


# --------------------------------------------------------------------------------------------- #
# size under the null (independent random walks)
# --------------------------------------------------------------------------------------------- #
def _rejection_rate(reps, rng, n=500):
    rej = 0
    for _ in range(reps):
        y = np.cumsum(rng.standard_normal(n))
        x = np.cumsum(rng.standard_normal(n))
        rej += engle_granger(y, x, lags=0).pvalue < 0.05
    return rej / reps


def test_eg_size_nonslow():
    """400 replications: rejection rate within 4 SE of 0.05 (non-slow reduced version)."""
    (rng,) = independent_seeds(1, base=20261127)
    rate = _rejection_rate(400, rng)
    se = math.sqrt(0.05 * 0.95 / 400)
    assert abs(rate - 0.05) <= 4.0 * se, rate


@pytest.mark.slow
def test_eg_size_slow():
    """2000 replications at n 500: rejection at 5% within 3 SE of 0.05 (master spec §9)."""
    (rng,) = independent_seeds(1, base=20261128)
    rate = _rejection_rate(2000, rng)
    se = math.sqrt(0.05 * 0.95 / 2000)
    print(f"EG size (n 500, lag 0, 2000 reps): {rate:.4f} (se {se:.4f})")
    assert abs(rate - 0.05) <= 3.0 * se, rate
