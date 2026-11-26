"""``timeseries_tests.prefit_ladder``: the house pre-fit ladder (SPEC_DERIVATIVES_LAB §3.10; contract §3.1,
§3.2 "prefit_ladder" and "labels" rows; EC10) [X].

ADF and KPSS run on the returns; Ljung-Box and ARCH-LM run on the mean residuals (r for ``mean="zero"``,
r - rbar for ``mean="constant"``; no ARMA mean in Phase 6, EC10). Each step's statistic is checked against the
independent oracle ``_p6_oracle.econ`` (adf with autolag AIC and the default maxlag, kpss with HFO lags,
Ljung-Box and ARCH-LM on the residuals the oracle forms itself), and against the standalone dlab test (wiring);
keys, labels and the 5% conclusions are exact.

Fixture: a deterministic GARCH(1,1)-like return path (omega 1e-6, alpha .08, beta .90; seed 20261125), so the
ARCH-LM step has something to find; the oracle comparisons do not depend on the path.

Sources: Phase 6 interface contract §0.3 EC8, EC10, §0.5 (labels), §3.1, §3.2; SPEC_DERIVATIVES_LAB §3.10,
§6.10; catalog MS.C29, GV.C22.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import PriceSeries, ReturnSeries, RVSeries
from dlab.econometrics._result import StatTestResult
from dlab.econometrics.timeseries_tests import adf, arch_lm, kpss, ljung_box, prefit_ladder
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ as O

KEYS = ("adf", "kpss", "ljung_box", "arch_lm")


def _garch_returns(n=600, seed=20261125):
    rng = np.random.default_rng(seed)
    z = rng.standard_normal(n)
    r = np.empty(n)
    h = 1e-6 / (1.0 - 0.98)
    for t in range(n):
        r[t] = 0.0004 + math.sqrt(h) * z[t]
        h = 1e-6 + 0.08 * (r[t] - 0.0004) ** 2 + 0.90 * h
    return r


R = _garch_returns()
DATES = np.arange("2020-01-01", "2022-01-01", dtype="datetime64[D]")[:R.size]


def test_keys_types_and_read_only_mapping():
    lad = prefit_ladder(R)
    assert tuple(lad) == KEYS
    for k in KEYS:
        assert isinstance(lad[k], StatTestResult)
    assert [lad[k].name for k in KEYS] == ["adf", "kpss", "ljung_box", "arch_lm"]
    with pytest.raises(TypeError):
        lad["adf"] = None  # type: ignore[index]


@pytest.mark.parametrize("mean", ["constant", "zero"])
def test_steps_equal_the_oracle(mean):
    lad = prefit_ladder(R, mean=mean)
    resid = R - R.mean() if mean == "constant" else R
    a = O.adf(R, regression="c")
    assert lad["adf"].lags == a["usedlag"] and lad["adf"].nobs == a["nobs"]
    assert_close(lad["adf"].statistic, a["stat"], rtol=1e-10, label="adf")
    assert_close(lad["adf"].pvalue, a["pvalue"], rtol=1e-9, atol=1e-300, label="adf p")
    k = O.kpss(R, regression="c", lags="auto")
    assert lad["kpss"].lags == k["lags"]
    assert_close(lad["kpss"].statistic, k["stat"], rtol=1e-12, label="kpss")
    lb = O.ljung_box(resid)
    assert lad["ljung_box"].lags == lb["lags"] == 10
    assert_close(lad["ljung_box"].statistic, lb["Q"], rtol=1e-12, label="ljung_box")
    al = O.arch_lm(resid)
    assert lad["arch_lm"].lags == al["nlags"] == 10
    assert_close(lad["arch_lm"].statistic, al["LM"], rtol=1e-10, label="arch_lm")


def test_wiring_each_step_is_the_standalone_test():
    lad = prefit_ladder(R, adf_regression="ct", kpss_regression="ct", lb_lags=5, arch_lags=3)
    e = R - R.mean()
    for key, ref in (("adf", adf(R, regression="ct")), ("kpss", kpss(R, regression="ct")),
                     ("ljung_box", ljung_box(e, lags=5)), ("arch_lm", arch_lm(e, nlags=3))):
        got = lad[key]
        assert_close(got.statistic, ref.statistic, rtol=1e-15, label=key)
        assert_close(got.pvalue, ref.pvalue, rtol=1e-15, atol=1e-300, label=key)
        assert got.lags == ref.lags and got.nobs == ref.nobs and got.regression == ref.regression
        assert dict(got.critical_values) == dict(ref.critical_values)
    assert lad["adf"].regression == "ct" and lad["kpss"].regression == "ct"


def test_mean_equation_choice_moves_only_arch_lm():
    """Ljung-Box demeans internally (acf), so it is the same on r and r - rbar; ARCH-LM uses the residuals as
    given (EC10), so a non-zero mean changes it."""
    z = prefit_ladder(R, mean="zero")
    c = prefit_ladder(R, mean="constant")
    for key in ("adf", "kpss", "ljung_box"):
        assert_close(z[key].statistic, c[key].statistic, rtol=1e-12, label=key)
    assert abs(z["arch_lm"].statistic - c["arch_lm"].statistic) > 1e-6
    assert z["arch_lm"].diagnostics["mean_equation"] == "zero"
    assert c["arch_lm"].diagnostics["mean_equation"] == "constant"


def test_ladder_diagnostics_and_conclusions():
    lad = prefit_ladder(R)
    for i, key in enumerate(KEYS, start=1):
        res = lad[key]
        d = res.diagnostics
        assert d["ladder_step"] == i
        assert d["ladder_input"] == ("returns" if key in ("adf", "kpss") else "mean residuals")
        assert res.conclusion_5pct == ("reject H0 at 5%" if res.pvalue < 0.05 else "do not reject H0 at 5%")
    # the planted GARCH(1,1) path has ARCH effects
    assert lad["arch_lm"].conclusion_5pct == "reject H0 at 5%"


def test_labels_are_inherited():
    lad_q = prefit_ladder(ReturnSeries(DATES, R, measure="Q"))
    assert {lad_q[k].measure for k in KEYS} == {"Q"}
    lad_p = prefit_ladder(ReturnSeries(DATES, R))
    assert {lad_p[k].measure for k in KEYS} == {"P"}
    assert {prefit_ladder(R)[k].measure for k in KEYS} == {"P"}


@pytest.mark.parametrize("kwargs, name", [
    (dict(mean="arma"), "mean"), (dict(mean=None), "mean"),
    (dict(adf_regression="nc"), "adf_regression"), (dict(kpss_regression="n"), "kpss_regression"),
    (dict(lb_lags=0), "lb_lags"), (dict(lb_lags=1.5), "lb_lags"), (dict(arch_lags=True), "arch_lags"),
])
def test_option_refusals(kwargs, name):
    with pytest.raises(ValueError, match=name):
        prefit_ladder(R, **kwargs)


@pytest.mark.parametrize("returns", [
    PriceSeries(DATES, 100.0 * np.exp(np.cumsum(R))), RVSeries(DATES, R ** 2, "squared_log_return"),
    np.append(R[:-1], np.nan), np.vstack([R, R]), np.full(50, 0.001), None, R[:3],
])
def test_returns_refusals(returns):
    with pytest.raises(ValueError, match="returns"):
        prefit_ladder(returns)


def test_a_failing_step_names_the_step():
    """lb_lags >= n is caught by the Ljung-Box step; the message names the step and the original argument."""
    with pytest.raises(ValueError, match="ljung_box.*lags"):
        prefit_ladder(R[:40], lb_lags=40)
