"""``timeseries_tests.arch_lm`` (Engle 1982 ARCH-LM; contract §3.1, §3.2 G-ARCHLM and sizes) [M].

Regress e_t^2 on [1, e_{t-1}^2 .. e_{t-q}^2] over the n - q rows t = q + 1..n (``econometrics.regression.ols``);
LM = (n - q) R^2 ~ chi2_q (the statistic); F = (R^2/q)/((1 - R^2)/(n - 2q - 1)) ~ F(q, n - 2q - 1) in the
diagnostics; the residuals are used as given (never demeaned); q defaults to min(10, n // 5).

Golden G-ARCHLM ("Derived"; e = sin 0.9t (1 + 0.5 cos 0.15t), t = 1..60), recomputed by ``_p6_oracle.econ``:
q 1 LM 2.988406756470 (nobs 59, p 0.083863), F 3.041141579 (p 0.086570); q 4 LM 52.020823202237 (nobs 56,
p 1.3657e-10), F 166.684098128 (printed documentation).

Sizes (G-SIZES, MC): iid N(0, 1), T 1000, ARCH-LM(5): within 3 SE of 0.05 over 4000 replications (``slow``;
measured 0.0467) and within 4 SE over 500 (non-slow).

Sources: Phase 6 interface contract §0.3 EC8, EC10, §1.1 (het_arch LM = (nobs - ddof) R^2, default lags),
§3.1, §3.2; Engle (1982); catalog MS.C29, GV.C22.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.econometrics.regression import ols
from dlab.econometrics.timeseries_tests import arch_lm
from dlab.tests._helpers import assert_close, independent_seeds
from dlab.tests._p6_oracle import econ as O

E = O.fixture_archlm()


@pytest.mark.parametrize("q", [1, 4])
def test_g_archlm(q):
    res = arch_lm(E, nlags=q)
    ora = O.arch_lm(E, q)
    assert res.name == "arch_lm" and res.regression is None and res.lags == q and res.nobs == 60 - q
    assert_close(res.statistic, ora["LM"], rtol=1e-12, label="LM")
    assert_close(res.pvalue, ora["pvalue"], rtol=1e-6, label="p")
    d = res.diagnostics
    assert_close(d["f_stat"], ora["F"], rtol=1e-11, label="F")
    assert_close(d["f_pvalue"], ora["pvalue_f"], rtol=1e-6, atol=1e-300, label="p F")
    assert d["f_df"] == (q, 60 - 2 * q - 1)
    assert_close(d["r2"], ora["r2"], rtol=1e-12, label="R2")
    assert d["demeaned"] is False
    g = O.GOLDENS["G-ARCHLM"].values[f"q{q}"]
    assert_close(res.statistic, g["LM"], rtol=1e-11, label="stored golden")
    assert_close(res.statistic, O.arch_lm_normal_eq(E, q), rtol=1e-10, label="normal equations route")


def test_auxiliary_regression_is_regression_ols_and_residuals_are_not_demeaned():
    """Wiring: R^2 is ``ols(e^2_t, [e^2_{t-1}..e^2_{t-q}], add_constant=True).r2``; shifting e by a constant
    changes the statistic (residuals are used as given, EC10)."""
    e2 = E ** 2
    q = 3
    fit = ols(e2[q:], np.column_stack([e2[q - i:60 - i] for i in range(1, q + 1)]), add_constant=True)
    res = arch_lm(E, nlags=q)
    assert_close(res.diagnostics["r2"], fit.r2, rtol=1e-15, label="wiring")
    assert_close(res.statistic, (60 - q) * fit.r2, rtol=1e-15)
    shifted = arch_lm(E + 0.3, nlags=q)
    assert abs(shifted.statistic - res.statistic) > 1e-3


def test_default_lags():
    res = arch_lm(E)
    assert res.lags == min(10, 60 // 5) == 10
    assert res.diagnostics["nlags_rule"] == "min(10, n // 5)"
    assert_close(res.statistic, O.arch_lm(E)["LM"], rtol=1e-12)


@pytest.mark.parametrize("kwargs, name", [
    (dict(nlags=0), "nlags"), (dict(nlags=30), "nlags"), (dict(nlags=2.0), "nlags"), (dict(nlags=True), "nlags"),
    (dict(measure="Q-model:"), "measure"),
])
def test_option_refusals(kwargs, name):
    with pytest.raises(ValueError, match=name):
        arch_lm(E, **kwargs)


@pytest.mark.parametrize("e", [np.append(E[:-1], np.nan), np.append(E[:-1], np.inf), np.vstack([E, E]), E > 0,
                               None, E[:4]])
def test_resid_refusals(e):
    with pytest.raises(ValueError, match="resid"):
        arch_lm(e, nlags=1)


def test_constant_squared_residuals_raise():
    """|e| constant (e.g. a +/- sign sequence): e^2 is constant, R^2 undefined -> ValueError naming resid."""
    with pytest.raises(ValueError, match="resid"):
        arch_lm(np.tile([0.01, -0.01], 30), nlags=2)


def test_labels():
    dates = np.arange("2022-01-03", "2022-03-04", dtype="datetime64[D]")
    assert arch_lm(ReturnSeries(dates, 0.01 * E, measure="Q"), nlags=2).measure == "Q"
    assert arch_lm(E, nlags=2).measure == "P"
    assert "ARCH" in arch_lm(E, nlags=2).null_hypothesis


def _size(reps, rng):
    rej = 0
    for _ in range(reps):
        rej += arch_lm(rng.standard_normal(1000), nlags=5).pvalue < 0.05
    return rej / reps


def test_archlm_size_nonslow():
    (rng,) = independent_seeds(1, base=20261133)
    rate = _size(500, rng)
    assert abs(rate - 0.05) <= 4.0 * math.sqrt(0.05 * 0.95 / 500), rate


@pytest.mark.slow
def test_archlm_size_slow():
    (rng,) = independent_seeds(1, base=20261134)
    rate = _size(4000, rng)
    se = math.sqrt(0.05 * 0.95 / 4000)
    print(f"ARCH-LM(5) size T 1000, 4000 reps: {rate:.4f} (se {se:.4f})")
    assert abs(rate - 0.05) <= 3.0 * se, rate
