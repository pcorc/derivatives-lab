"""``timeseries_tests.adf`` and its shared kernel ``_adf_regression`` (contract EC6, §3.1, §3.2 G-ADF-DET) [M].

Goldens (G-ADF-DET, "Derived"): y = cumsum(sin 1.7t + 0.3 cos 0.4t + 0.05 sin 0.05t^2), t = 1..200, maxlag 15.
Every expected value is computed in the test by the independent oracle ``dlab.tests._p6_oracle.econ`` (fixed-lag
statistics at rtol 1e-12; p-values and critical values at rtol 1e-10). The contract's printed digits are
documentation: lags 2 n -2.890413525160 (nobs 197), c -2.987483373097, ct -3.001170646399; lags 0 n
-7.752273638546, c -8.124804211528, ct -8.178285134795 (nobs 199); autolag AIC -> 15 (c -1.436808007739, nobs
184), BIC -> 11, t-stat -> 15.

Conventions (statsmodels ``adfuller``-compatible, contract EC6 and the §1.1 confirmed list): every lag
0..maxlag is fitted on the common sample of n - 1 - maxlag rows, the chosen lag is refitted on its own sample
n - 1 - p; "t-stat" goes general-to-specific with the stop |t| >= Phi^-1(0.95); maxlag defaults to
ceil(12 (n/100)^(1/4)) capped at n//2 - n_trend - 1, and an explicit maxlag above the cap raises; p from
MacKinnon (1994) N = 1, critical values from MacKinnon (2010) at the final regression nobs.

Sources: Phase 6 interface contract §0.2 D-inf, §0.3 EC6, EC8, §0.5, §1.1, §3.1, §3.2 (G-ADF-DET, labels rows);
SPEC_DERIVATIVES_LAB §3.10, §6.10; catalog MS.C29, GV.C22; MacKinnon (1994, 2010).
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import PriceSeries, ReturnSeries, RVSeries
from dlab.econometrics._result import StatTestResult
from dlab.econometrics.timeseries_tests import _adf_design, _adf_regression, adf
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ as O

X = O.fixture_adf()
DATES = np.arange("2020-01-01", "2020-07-19", dtype="datetime64[D]")[:200]


def _check_against_oracle(res, ora, label):
    assert isinstance(res, StatTestResult)
    assert res.name == "adf"
    assert_close(res.statistic, ora["stat"], rtol=1e-12, label=f"{label} stat")
    assert_close(res.pvalue, ora["pvalue"], rtol=1e-10, atol=1e-300, label=f"{label} p")
    assert list(res.critical_values) == ["1%", "5%", "10%"]
    for lev in ("1%", "5%", "10%"):
        assert_close(res.critical_values[lev], ora["crit"][lev], rtol=1e-10, label=f"{label} {lev}")
    assert res.nobs == ora["nobs"] and res.lags == ora["usedlag"]


# --------------------------------------------------------------------------------------------- #
# G-ADF-DET
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("regression", ["n", "c", "ct"])
@pytest.mark.parametrize("lags", [0, 2])
def test_g_adf_det_fixed_lags(regression, lags):
    res = adf(X, regression=regression, lags=lags)
    ora = O.adf(X, regression=regression, lags=lags)
    _check_against_oracle(res, ora, f"{regression} lags {lags}")
    assert res.regression == regression
    assert res.nobs == 199 - lags
    assert res.diagnostics["autolag"] is None and res.diagnostics["maxlag"] is None
    assert res.diagnostics["autolag_ignored"] is True       # autolag="AIC" (default) is ignored with lags
    g = O.GOLDENS["G-ADF-DET"].values[f"{regression}_lags{lags}"]
    assert_close(res.statistic, g["stat"], rtol=1e-11, label="stored golden")


@pytest.mark.parametrize("method, used", [("AIC", 15), ("BIC", 11), ("t-stat", 15)])
def test_g_adf_det_autolag_common_sample_and_refit(method, used):
    res = adf(X, regression="c", autolag=method, maxlag=15)
    ora = O.adf(X, regression="c", autolag=method, maxlag=15)
    _check_against_oracle(res, ora, method)
    assert res.lags == used and res.nobs == 199 - used
    d = res.diagnostics
    assert d["autolag"] == method and d["maxlag"] == 15 and d["common_nobs"] == 184
    assert d["autolag_ignored"] is False
    sel = O.adf_autolag(X, 15, "c", method)
    assert_close(d["icbest"], sel["icbest"], rtol=1e-10, label="icbest")
    lags_tab = sorted(sel["table"])
    assert sorted(d["ic_table"]) == lags_tab
    assert_close([d["ic_table"][p] for p in lags_tab], [sel["table"][p] for p in lags_tab], rtol=1e-10,
                 label="ic table")


def test_default_maxlag_is_15_at_n_200_and_autolag_none_uses_it():
    res = adf(X)                                   # regression "c", autolag "AIC", default maxlag
    assert res.diagnostics["maxlag"] == O.GOLDENS["G-ADF-DET"].values["default_maxlag"] == 15
    assert res.lags == 15
    fixed = adf(X, autolag=None)                   # statsmodels: autolag=None fits maxlag itself
    ora = O.adf(X, regression="c", autolag=None)
    _check_against_oracle(fixed, ora, "autolag None")
    assert fixed.lags == 15 and fixed.diagnostics["autolag"] is None


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
@pytest.mark.parametrize("n", [12, 13, 20, 31, 50, 100, 101, 200, 1000, 1600, 5000])
def test_default_maxlag_rule(regression, n):
    """ceil(12 (n/100)^(1/4)) capped at n//2 - n_trend - 1, in exact integer arithmetic (equal to the oracle's
    floating formula on these n), with the extra df >= 1 cap for "n" on short even samples (recorded
    deviation: statsmodels would fit an exactly-determined regression there)."""
    rng = np.random.default_rng(n)
    x = np.cumsum(rng.standard_normal(n))
    res = adf(x, regression=regression)
    expect = O.adf_maxlag(n, regression)
    if regression == "n":
        expect = min(expect, (n - 3) // 2)
    assert res.diagnostics["maxlag"] == expect


def test_maxlag_ceiling_is_exact_at_integer_boundaries():
    """At n = 100 k^4 the rule is exactly 12k (no floating misrounding)."""
    for n, m in ((100, 12), (1600, 24), (8100, 36)):
        x = np.cumsum(np.random.default_rng(n).standard_normal(n))
        assert adf(x, regression="c").diagnostics["maxlag"] == m


# --------------------------------------------------------------------------------------------- #
# the shared kernel (also used by statarb._engle_granger)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("regression", ["n", "c", "ct"])
@pytest.mark.parametrize("lags, nobs", [(0, None), (2, None), (5, 150), (15, 184)])
def test_kernel_equals_the_oracle_regression(regression, lags, nobs):
    fit = _adf_regression(X, regression=regression, lags=lags, nobs=nobs)
    ora = O.adf_regression(X, lags, regression, nobs)
    assert fit.nobs == ora["nobs"] and fit.k == ora["k"]
    assert_close(fit.stat, ora["stat"], rtol=1e-12, label="stat")
    for key in ("params", "bse", "tvalues"):
        assert_close(getattr(fit, key), ora[key], rtol=1e-10, atol=1e-14, label=key)
    for key in ("ssr", "llf", "aic", "bic"):
        assert_close(getattr(fit, key), ora[key], rtol=1e-12, label=key)


@pytest.mark.parametrize("regression", ["n", "c", "ct"])
def test_kernel_design_layout(regression):
    """Columns [x_{t-1}, dx_{t-1} .. dx_{t-p}, 1 (c, ct), t = 1..nobs (ct)] on the last nobs rows."""
    for lags, nobs in ((0, None), (3, None), (3, 120)):
        Z, dy = _adf_design(X, regression, lags, nobs)
        Zo, dyo = O.adf_design(X, lags, regression, nobs)
        assert Z.shape == Zo.shape
        assert_close(Z, Zo, rtol=1e-15, atol=1e-300)
        assert_close(dy, dyo, rtol=1e-15, atol=1e-300)


def test_kernel_refuses_bad_input():
    with pytest.raises(ValueError, match="lags"):
        _adf_regression(X, regression="n", lags=-1)
    with pytest.raises(ValueError, match="nobs"):
        _adf_regression(X, regression="n", lags=2, nobs=500)
    with pytest.raises(ValueError, match="regression"):
        _adf_regression(X, regression="nc", lags=0)
    with pytest.raises(ValueError, match="degrees of freedom|too few"):
        _adf_regression(X[:6], regression="ct", lags=2)
    with pytest.raises(ValueError, match="rank"):
        _adf_regression(np.ones(30), regression="c", lags=1)


# --------------------------------------------------------------------------------------------- #
# options and refusals
# --------------------------------------------------------------------------------------------- #
def test_explicit_maxlag_above_the_cap_raises():
    with pytest.raises(ValueError, match="maxlag"):
        adf(X[:30], regression="ct", maxlag=13)          # cap 30 // 2 - 2 - 1 = 12
    adf(X[:30], regression="ct", maxlag=12)


def test_lags_and_maxlag_together_raise_and_lags_above_the_cap_raise():
    with pytest.raises(ValueError, match="maxlag"):
        adf(X, lags=2, maxlag=5)
    with pytest.raises(ValueError, match="lags"):
        adf(X[:30], regression="c", lags=14)             # cap 30 // 2 - 1 - 1 = 13


@pytest.mark.parametrize("kwargs, name", [
    (dict(regression="nc"), "regression"), (dict(regression="CT"), "regression"),
    (dict(autolag="aic"), "autolag"), (dict(autolag="HQIC"), "autolag"),
    (dict(lags=-1), "lags"), (dict(lags=1.0), "lags"), (dict(lags=True), "lags"),
    (dict(maxlag=-1), "maxlag"), (dict(maxlag=2.5), "maxlag"), (dict(maxlag=False), "maxlag"),
    (dict(measure="Q-model: x"), "measure"), (dict(measure=3), "measure"),
    (dict(lags=2, autolag="none"), "autolag"),
])
def test_option_refusals(kwargs, name):
    with pytest.raises(ValueError, match=name):
        adf(X, **kwargs)


@pytest.mark.parametrize("x", [
    np.append(X[:-1], np.nan), np.append(X[:-1], np.inf), np.append(X[:-1], -np.inf),
    np.vstack([X, X]), X > 0, None, "abc", [1.0, None, 2.0], np.array([1.0 + 1j] * 50),
])
def test_x_refusals_name_the_argument(x):
    with pytest.raises(ValueError, match="x"):
        adf(x)


def test_constant_and_too_short_series_raise():
    with pytest.raises(ValueError, match="constant"):
        adf(np.full(50, 3.5))
    with pytest.raises(ValueError, match="x"):
        adf(np.array([1.0, 2.0, 0.5]), regression="ct")


def test_perfect_fit_gives_nan_with_a_reason_code():
    """An exactly linear series: dx is constant and the "c" regression fits it exactly; the t-ratio would be
    rounding noise, so the statistic is NaN with code "perfect_fit" (never a plausible-looking number)."""
    x = 2.0 + 0.5 * np.arange(60.0)
    res = adf(x, regression="c", lags=1)
    assert math.isnan(res.statistic) and math.isnan(res.pvalue)
    assert res.diagnostics["code"] == "perfect_fit"
    assert res.conclusion_5pct == "undetermined at 5% (p-value is NaN)"


# --------------------------------------------------------------------------------------------- #
# labels (EC8) and the result object
# --------------------------------------------------------------------------------------------- #
def test_labels_are_inherited_and_traded_maps_to_p():
    prices = PriceSeries(DATES, np.exp(0.01 * X))
    assert adf(prices, lags=1).measure == "P"
    assert_close(adf(prices, lags=1).statistic, adf(np.exp(0.01 * X), lags=1).statistic, rtol=1e-15)
    r = np.diff(0.01 * X)
    assert adf(ReturnSeries(DATES[1:], r, measure="Q"), lags=1).measure == "Q"
    assert adf(ReturnSeries(DATES[1:], r), lags=1).measure == "P"
    rv = RVSeries(DATES, 1e-4 * (1.5 + np.sin(X)), "squared_log_return")
    assert adf(rv, lags=1).measure == "P"
    assert adf(X, lags=1).measure == "P"
    assert adf(X, lags=1, measure="Q").measure == "Q"
    assert adf(X, lags=1, measure="traded").measure == "P"
    assert adf(ReturnSeries(DATES[1:], r, measure="Q"), lags=1, measure="Q").measure == "Q"
    with pytest.raises(ValueError, match="measure"):
        adf(ReturnSeries(DATES[1:], r, measure="Q"), lags=1, measure="P")


def test_result_fields_and_diagnostics():
    res = adf(X, regression="ct", lags=2)
    assert res.null_hypothesis == "the series has a unit root (rho = 0 in the ADF regression)"
    assert res.conclusion_5pct == ("reject H0 at 5%" if res.pvalue < 0.05 else "do not reject H0 at 5%")
    d = res.diagnostics
    for key in ("n", "maxlag", "autolag", "autolag_ignored", "icbest", "ic_table", "common_nobs", "params",
                "param_names", "pvalue_source", "critical_values_source"):
        assert key in d, key
    assert d["n"] == 200
    assert d["param_names"] == ("x_lag1", "dx_lag1", "dx_lag2", "const", "trend")
    assert d["params"].shape == (5,) and not d["params"].flags.writeable
    assert_close(d["params"], O.adf_regression(X, 2, "ct")["params"], rtol=1e-10, atol=1e-14)
    assert "MacKinnon (1994)" in d["pvalue_source"] and "MacKinnon (2010)" in d["critical_values_source"]
