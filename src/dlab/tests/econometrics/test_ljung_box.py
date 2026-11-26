"""``timeseries_tests.ljung_box`` (Ljung-Box and Box-Pierce; contract §3.1, §3.2 G-LB and sizes) [M].

Q = n(n + 2) sum_{k<=h} rho_k^2/(n - k); BP = n sum rho_k^2; rho_k on the demeaned series with denominator
sum (x - xbar)^2 (``acf``); p from chi2(h - model_df); lags default min(10, n // 5). ``boxpierce=True`` returns
the Box-Pierce result (name "box_pierce"); both statistics are in the diagnostics either way.

Golden G-LB ("Derived"; x = cos 1.3t + 0.3 sin 0.2t, t = 1..50), recomputed by ``_p6_oracle.econ`` (printed:
Q(1) 4.703101816721 (p 0.030108), Q(5) 102.237689084905, Q(10) 188.792473185665, BP(1) 4.43176901960
(the contract's 12-dp padding "4.431769019600" is off by 2.5e-12, G0-econ note), rho_1..3 [0.29771695,
-0.70418402, -0.56221912]).

Sizes (G-SIZES, MC): iid N(0, 1) series of length T 1000, LB(10); rejection at 5% within 3 SE (``slow``, 4000
replications, measured 0.0545) and within 4 SE (non-slow, 500 replications).

Sources: Phase 6 interface contract §0.3 EC8, §1.1 (acorr_ljungbox default lags), §3.1, §3.2; Ljung and Box
(1978); Box and Pierce (1970); Li and Mak (1994) (the chi2 approximation on squared standardized GARCH
residuals); catalog MS.C29, GV.C22.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.econometrics.timeseries_tests import acf, ljung_box
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import econ as O

X = O.fixture_lb()


@pytest.mark.parametrize("h", [1, 5, 10])
def test_g_lb(h):
    res = ljung_box(X, lags=h)
    ora = O.ljung_box(X, h)
    assert res.name == "ljung_box" and res.regression is None and res.lags == h and res.nobs == 50
    assert_close(res.statistic, ora["Q"], rtol=1e-12, label="Q")
    assert_close(res.pvalue, ora["pvalue"], rtol=1e-10, atol=1e-300, label="p")
    d = res.diagnostics
    assert_close([d["lb_stat"], d["bp_stat"]], [ora["Q"], ora["BP"]], rtol=1e-12, label="both")
    assert_close([d["lb_pvalue"], d["bp_pvalue"]], [ora["pvalue"], ora["pvalue_bp"]], rtol=1e-10,
                 atol=1e-300, label="p both")
    assert_close(d["acf"], ora["rho"], rtol=1e-12, label="rho")
    assert d["df"] == h and d["model_df"] == 0
    assert res.critical_values == {} and len(res.critical_values) == 0
    g = O.GOLDENS["G-LB"].values[f"h{h}"]
    assert_close(res.statistic, g["Q"], rtol=1e-11, label="stored golden")


def test_g_lb_box_pierce_and_rho():
    bp = ljung_box(X, lags=1, boxpierce=True)
    assert bp.name == "box_pierce"
    assert_close(bp.statistic, O.ljung_box(X, 1)["BP"], rtol=1e-12)
    assert_close(bp.statistic, O.GOLDENS["G-LB"].values["h1"]["BP"], rtol=1e-11)
    assert_close(bp.pvalue, O.ljung_box(X, 1)["pvalue_bp"], rtol=1e-10)
    assert_close(ljung_box(X, lags=3).diagnostics["acf"], O.GOLDENS["G-LB"].values["rho_1_3"], rtol=1e-11)
    q, b = O.ljung_box_loop(X, 5)
    assert_close([ljung_box(X, lags=5).statistic, ljung_box(X, lags=5, boxpierce=True).statistic], [q, b],
                 rtol=1e-12, label="second route")


def test_acf_is_the_shared_kernel():
    """Wiring: the rho_k of the statistic are ``timeseries_tests.acf`` (contract EC1: one ACF)."""
    assert_close(ljung_box(X, lags=7).diagnostics["acf"], acf(X, 7)[1:], rtol=1e-15, label="acf wiring")


def test_default_lags_and_model_df():
    res = ljung_box(X)
    assert res.lags == min(10, 50 // 5) == O.GOLDENS["G-LB"].values["default_lags"]
    assert res.diagnostics["lags_rule"] == "min(10, n // 5)"
    short = ljung_box(X[:23])
    assert short.lags == 4
    m = ljung_box(X, lags=5, model_df=2)
    ora = O.ljung_box(X, 5, model_df=2)
    assert m.diagnostics["df"] == 3
    assert_close(m.pvalue, ora["pvalue"], rtol=1e-10, atol=1e-300)
    assert_close(m.statistic, ora["Q"], rtol=1e-12)


def test_chi2_approximate_flag():
    """``diagnostics["chi2_approximate"]`` is True only when the caller flags the input as squared standardized
    GARCH residuals (Li-Mak: the chi2 reference is then approximate); the statistic is unchanged."""
    plain = ljung_box(X, lags=4)
    flagged = ljung_box(X, lags=4, squared_std_resid=True)
    assert plain.diagnostics["chi2_approximate"] is False
    assert flagged.diagnostics["chi2_approximate"] is True
    assert_close(flagged.statistic, plain.statistic, rtol=1e-15)


@pytest.mark.parametrize("kwargs, name", [
    (dict(lags=0), "lags"), (dict(lags=50), "lags"), (dict(lags=2.0), "lags"), (dict(lags=True), "lags"),
    (dict(lags=3, model_df=3), "model_df"), (dict(lags=3, model_df=-1), "model_df"),
    (dict(model_df=1.5), "model_df"), (dict(boxpierce=1), "boxpierce"),
    (dict(squared_std_resid="yes"), "squared_std_resid"), (dict(measure="Z"), "measure"),
])
def test_option_refusals(kwargs, name):
    with pytest.raises(ValueError, match=name):
        ljung_box(X, **kwargs)


@pytest.mark.parametrize("x", [np.append(X[:-1], np.nan), np.append(X[:-1], -np.inf), np.vstack([X, X]),
                               X > 0, None, np.full(30, 2.0), X[:1]])
def test_x_refusals(x):
    with pytest.raises(ValueError, match="x"):
        ljung_box(x, lags=1)


def test_labels_and_conclusion():
    dates = np.arange("2022-01-03", "2022-02-22", dtype="datetime64[D]")
    assert ljung_box(ReturnSeries(dates, 0.01 * X, measure="Q"), lags=2).measure == "Q"
    res = ljung_box(X, lags=1)
    assert res.measure == "P" and res.conclusion_5pct == "reject H0 at 5%"
    assert "autocorrelation" in res.null_hypothesis


def _size(reps, rng):
    rej = 0
    for _ in range(reps):
        rej += ljung_box(rng.standard_normal(1000), lags=10).pvalue < 0.05
    return rej / reps


def test_lb_size_nonslow():
    (rng,) = independent_seeds(1, base=20261131)
    rate = _size(500, rng)
    assert abs(rate - 0.05) <= 4.0 * math.sqrt(0.05 * 0.95 / 500), rate


@pytest.mark.slow
def test_lb_size_slow():
    (rng,) = independent_seeds(1, base=20261132)
    rate = _size(4000, rng)
    se = math.sqrt(0.05 * 0.95 / 4000)
    print(f"LB(10) size T 1000, 4000 reps: {rate:.4f} (se {se:.4f})")
    assert abs(rate - 0.05) <= 3.0 * se, rate
