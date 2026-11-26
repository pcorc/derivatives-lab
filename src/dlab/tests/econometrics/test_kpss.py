"""``timeseries_tests.kpss`` (contract §3.1, §3.2 G-KPSS, KPSS table MC; EC4) [M] / KPSS table [R-exact].

eta = sum S_t^2 / (n^2 sigma2_LR); S_t partial sums of the residuals (demeaned for "c"; OLS on [1, t], t = 1..n,
for "ct"); sigma2_LR = ``covariance.long_run_cov(resid, L, kernel="bartlett", demean=False).value``. Lags:
"auto" = Hobijn-Franses-Ooms (1998) by the statsmodels recipe (covlags = floor(n^(2/9)), s0, s1,
gamma = 1.1447 ((s1/s0)^2)^(1/3), L = floor(gamma n^(1/3)), capped at n - 1), "legacy" = ceil(12 (n/100)^(1/4))
capped at n - 1, or an int (>= n raises, statsmodels). p by linear interpolation in the KPSS (1992) table,
clamped to [0.01, 0.10] with the flag ``p_value_beyond_table``.

Golden G-KPSS ("Derived"; x = sin 0.7t + 0.05t, t = 1..40), recomputed by ``_p6_oracle.econ`` in the test (the
printed digits are documentation): c L 0 1.665651545061 (p clamped 0.01), L 2 0.682366752806 (p 0.0151), L 4
0.577430852862 (p 0.0247); ct L 0 0.086828240951, L 2 0.040295320088, L 4 0.048795630727 (p clamped 0.10); HFO
auto lags 3.

Table MC (KPSS table row): lag-0 statistics on iid N(0, 1) series from the oracle's vectorized generator;
the tail probabilities at the table values against the tabulated levels within a Bonferroni band (8 cells)
widened by abs_floor 0.003: the published table's own simulation error (the contract's printed ct 5% tail
0.0522 is 3.2 SE from 0.05 at 100k reps, G0-econ measured 0.0524; recorded deviation from "within 3 se").

Sources: Phase 6 interface contract §0.3 EC4, EC8, §1.1 (kpss "auto" = HFO, "legacy" = ceil), §3.1, §3.2;
Kwiatkowski, Phillips, Schmidt and Shin (1992) Table 1; Hobijn, Franses and Ooms (1998); catalog MS.C29, GV.C22.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.data import ReturnSeries
from dlab.econometrics.covariance import long_run_cov
from dlab.econometrics.timeseries_tests import KPSS_CRIT, kpss
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.tests._p6_oracle import econ as O

X = O.fixture_kpss()


@pytest.mark.parametrize("regression", ["c", "ct"])
@pytest.mark.parametrize("lags", [0, 2, 4])
def test_g_kpss_fixed_lags(regression, lags):
    res = kpss(X, regression=regression, lags=lags)
    ora = O.kpss(X, regression=regression, lags=lags)
    assert res.name == "kpss" and res.regression == regression and res.lags == lags and res.nobs == 40
    assert_close(res.statistic, ora["stat"], rtol=1e-12, label="stat")
    assert_close(res.pvalue, ora["pvalue"], rtol=1e-6, label="p")
    assert res.diagnostics["p_value_beyond_table"] is ora["beyond_table"]
    assert res.diagnostics["lag_rule"] == "given"
    g = O.GOLDENS["G-KPSS"].values[f"{regression}_lags{lags}"]
    assert_close(res.statistic, g["stat"], rtol=1e-11, label="stored golden")


@pytest.mark.parametrize("regression", ["c", "ct"])
def test_g_kpss_auto_and_legacy_lags(regression):
    res = kpss(X, regression=regression)
    assert res.lags == 3 == O.kpss_lags(X, regression, "auto")
    assert res.diagnostics["lag_rule"] == "auto"
    assert_close(res.statistic, O.kpss(X, regression=regression, lags="auto")["stat"], rtol=1e-12)
    leg = kpss(X, regression=regression, lags="legacy")
    assert leg.lags == 10 and leg.diagnostics["lag_rule"] == "legacy"
    assert_close(leg.statistic, O.kpss_stat(X, regression, 10), rtol=1e-12)


def test_g_kpss_clamped_p_values_and_conclusions():
    c0 = kpss(X, regression="c", lags=0)
    assert_close(c0.pvalue, 0.01, rtol=1e-15)
    assert c0.diagnostics["p_value_beyond_table"] is True
    assert c0.conclusion_5pct == "reject H0 at 5%"
    ct4 = kpss(X, regression="ct", lags=4)
    assert_close(ct4.pvalue, 0.10, rtol=1e-15)
    assert ct4.diagnostics["p_value_beyond_table"] is True
    assert ct4.conclusion_5pct == "do not reject H0 at 5%"
    c2 = kpss(X, regression="c", lags=2)
    assert c2.diagnostics["p_value_beyond_table"] is False


def test_long_run_variance_is_the_shared_kernel():
    """Wiring: sigma2_LR = covariance.long_run_cov(resid, L, kernel="bartlett", demean=False).value (EC4)."""
    for regression in ("c", "ct"):
        res = kpss(X, regression=regression, lags=3)
        e = O.kpss_residuals(X, regression)
        lrv = long_run_cov(e, 3, kernel="bartlett", demean=False).value
        assert_close(res.diagnostics["long_run_variance"], lrv, rtol=1e-12, label="lrv")
        S = np.cumsum(e)
        assert_close(res.statistic, float(S @ S) / 40 ** 2 / lrv, rtol=1e-12, label="eta")


def test_table_constants_and_critical_values():
    for reg, cv in (("c", (0.347, 0.463, 0.574, 0.739)), ("ct", (0.119, 0.146, 0.176, 0.216))):
        assert_close(list(KPSS_CRIT[reg].keys()), [0.10, 0.05, 0.025, 0.01], rtol=1e-15, label=reg)
        assert_close(list(KPSS_CRIT[reg].values()), cv, rtol=1e-15, label=reg)
    with pytest.raises(TypeError):
        KPSS_CRIT["c"][0.10] = 0.0  # type: ignore[index]
    for reg in ("c", "ct"):
        res = kpss(X, regression=reg, lags=2)
        assert list(res.critical_values) == ["10%", "5%", "2.5%", "1%"]
        ora = dict(O.KPSS_CRIT[reg])                   # (critical value, tail probability) pairs
        assert_close([res.critical_values[k] for k in ("10%", "5%", "2.5%", "1%")],
                     [c for c, _ in O.KPSS_CRIT[reg]], rtol=1e-15)
        assert len(ora) == 4


@pytest.mark.parametrize("regression", ["c", "ct"])
def test_pvalue_interpolation_equals_the_oracle_on_a_grid(regression):
    rng = np.random.default_rng(7)
    for scale in np.linspace(0.05, 3.0, 25):
        x = rng.standard_normal(60) * scale + np.cumsum(rng.standard_normal(60)) * 0.3
        res = kpss(x, regression=regression, lags=2)
        p, beyond = O.kpss_pvalue(res.statistic, regression)
        assert_close(res.pvalue, p, rtol=1e-13, label="p")
        assert res.diagnostics["p_value_beyond_table"] is beyond


def test_hfo_covlags_exact_at_n_equal_j_to_the_ninth():
    """covlags = floor(n^(2/9)) in exact integer arithmetic: at n = 512 (= 2^9) it is 4, where the floating
    formula gives 3 (512 ** (2/9) = 3.9999999999999996); recorded deviation from statsmodels at n = j^9."""
    x = np.sin(0.37 * np.arange(512.0)) + 0.01 * np.arange(512.0)
    res = kpss(x, regression="ct")
    assert res.diagnostics["hfo_covlags"] == 4
    e = O.kpss_residuals(x, "ct")
    n = 512
    s0 = float(e @ e) / n
    s1 = 0.0
    for i in range(1, 5):
        rp = 2.0 * float(e[i:] @ e[:n - i]) / n
        s0 += rp
        s1 += i * rp
    expect = min(int(math.floor(1.1447 * ((s1 / s0) ** 2) ** (1.0 / 3.0) * n ** (1.0 / 3.0))), n - 1)
    assert res.lags == expect


def test_lags_capped_at_n_minus_1_for_rules_and_refused_for_ints():
    x = np.cumsum(np.random.default_rng(3).standard_normal(8))
    leg = kpss(x, lags="legacy")                     # ceil(12 (0.08)^(1/4)) = 7 = n - 1
    assert leg.lags == 7
    with pytest.raises(ValueError, match="lags"):
        kpss(X, lags=40)
    with pytest.raises(ValueError, match="lags"):
        kpss(X, lags=-1)


@pytest.mark.parametrize("kwargs, name", [
    (dict(regression="n"), "regression"), (dict(lags="AUTO"), "lags"), (dict(lags=2.0), "lags"),
    (dict(lags=True), "lags"), (dict(lags=None), "lags"), (dict(measure="nope"), "measure"),
])
def test_option_refusals(kwargs, name):
    with pytest.raises(ValueError, match=name):
        kpss(X, **kwargs)


@pytest.mark.parametrize("x", [np.append(X[:-1], np.nan), np.append(X[:-1], np.inf), X[:, None] * [1, 1],
                               X > 0, None, X[:2]])
def test_x_refusals(x):
    with pytest.raises(ValueError, match="x"):
        kpss(x)


def test_degenerate_series_raise():
    with pytest.raises(ValueError, match="x"):
        kpss(np.full(30, 1.7), regression="c")
    with pytest.raises(ValueError, match="x"):
        kpss(0.3 + 0.2 * np.arange(30.0), regression="ct")


def test_labels():
    dates = np.arange("2022-01-03", "2022-02-12", dtype="datetime64[D]")
    assert kpss(ReturnSeries(dates, 0.001 * X, measure="Q")).measure == "Q"
    assert kpss(X).measure == "P"
    assert kpss(X, measure="traded").measure == "P"
    res = kpss(X, regression="ct")
    assert res.null_hypothesis == "the series is trend stationary"
    assert kpss(X).null_hypothesis == "the series is level stationary"


# --------------------------------------------------------------------------------------------- #
# the table against Monte Carlo (lag 0, iid N(0, 1); the oracle's generator, the library's table / p)
# --------------------------------------------------------------------------------------------- #
def _tail_check(T, reps, seeds):
    for k, reg in enumerate(("c", "ct")):
        rng = seeds[k]
        st = np.concatenate([O.kpss_null_stats(reg, T, 4000, rng) for _ in range(reps // 4000)])
        for q, c in KPSS_CRIT[reg].items():
            emp = float(np.mean(st > c))
            assert_mc_within(emp, math.sqrt(q * (1.0 - q) / st.size), q, n_tests=8, abs_floor=0.003,
                             label=f"KPSS {reg} {c}")
        x = np.random.default_rng(99).standard_normal(T)
        assert_close(kpss(x, regression=reg, lags=0).statistic, O.kpss_stat(x, reg, 0), rtol=1e-12)


def test_kpss_table_monte_carlo_nonslow():
    """20k statistics at T 500 per regression (independent seeds)."""
    _tail_check(500, 20_000, independent_seeds(2, base=20261129))


@pytest.mark.slow
def test_kpss_table_monte_carlo_slow():
    """100k statistics at T 1000 per regression (contract row: c 0.1005/0.0494/0.0260/0.0102, ct
    0.1017/0.0522/0.0260/0.0101 measured)."""
    _tail_check(1000, 100_000, independent_seeds(2, base=20261130))
