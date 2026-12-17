"""statsmodels cross-check of ``dlab.econometrics.timeseries_tests`` (``[stats]`` extra; contract §1.1, §3.2
"[stats] oracle" row, §13.4; gate G2).

statsmodels is a test oracle only (owner decision D2): skip-gated, never a golden source (the goldens of record
come from ``_p6_oracle.econ``). Every tuning keyword is passed explicitly, and every statsmodels call runs inside
``warnings.catch_warnings()`` with ``simplefilter("ignore")`` (its KPSS ``InterpolationWarning`` and
deprecation notes) so that only dlab code faces ``-W error::RuntimeWarning``. Tolerance rtol 1e-10 (p-values
1e-9 relative with an absolute floor for the far tails).

statsmodels conventions relied on (contract §1.1, confirmed on 0.14.2 by the Revision 2 critic and re-checked
on 0.15.0 at G0, runbook §4), each re-confirmed here on the installed version:
* ``adfuller``: default maxlag ⌈12(n/100)^{1/4}⌉ capped at n//2 − ntrend − 1; autolag fits every lag on the
  common sample of n − 1 − maxlag rows, then refits the chosen lag on its own sample (``test_adfuller_*``);
  the critical values are MacKinnon (2010) at the final regression nobs, the p-value MacKinnon (1994).
* ``kpss``: ``nlags="auto"`` is the Hobijn-Franses-Ooms recipe (lags 3 on G-KPSS); ``"legacy"`` is
  ⌈12(n/100)^{1/4}⌉ (10 at n 40). REFUTED detail (recorded deviation): statsmodels computes the HFO covlags
  as the floating ``int(n ** (2/9))``, one lower than the exact ⌊n^{2/9}⌋ at n = j⁹ (n 512: covlags 3 vs 4),
  so its automatic lag differs from dlab's there (``test_kpss_auto_lags_at_n_512_documents_the_deviation``).
* ``acorr_ljungbox`` / ``het_arch``: default lags min(n // 5, 10) (pinned in dlab's own tests; passed
  explicitly here); ``het_arch`` LM = (nobs − ddof)·R² over the n − q auxiliary rows.
* ``coint``: critical values at T = len(y) − 1 for every lag (G-EG-DET: −3.952321 / −3.367006 / −3.065831).
* ``yule_walker(method="mle")`` uses the biased (denominator n) autocovariances and returns sigma = √σ²;
  ``levinson_durbin(isacov=True)`` returns the pacf with a leading 1.

Sources: Phase 6 interface contract §0.1 D2, §1.1, §3.2, §13.4.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

st = pytest.importorskip("statsmodels.tsa.stattools")
dg = pytest.importorskip("statsmodels.stats.diagnostic")
lm_mod = pytest.importorskip("statsmodels.regression.linear_model")
adfv = pytest.importorskip("statsmodels.tsa.adfvalues")

from dlab.econometrics import timeseries_tests as ts  # noqa: E402
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p6_oracle import econ as O  # noqa: E402

pytestmark = pytest.mark.stats_oracle

X_ADF = O.fixture_adf()
X_KPSS = O.fixture_kpss()
X_LB = O.fixture_lb()
E_ARCH = O.fixture_archlm()
Z_EG, Y_EG = O.fixture_eg()
Y_YW = O.fixture_yw()


def _quiet(func, *args, **kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return func(*args, **kwargs)


def _field(res, name, index):
    """A named field of a statsmodels result (named result objects) or its tuple position."""
    return getattr(res, name) if hasattr(res, name) else res[index]


def _random_walk(n, seed):
    return np.cumsum(np.random.default_rng(seed).standard_normal(n))


SERIES = {"g_adf": X_ADF, "walk_300": _random_walk(300, 20261125),
          "ar1_250": O.fixture_statarb_ar1()[:250]}


# --------------------------------------------------------------------------------------------- #
# ADF
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("series", sorted(SERIES))
@pytest.mark.parametrize("regression", ["n", "c", "ct"])
@pytest.mark.parametrize("lags", [0, 2, 5])
def test_adfuller_fixed_lag(series, regression, lags):
    x = SERIES[series]
    r = _quiet(st.adfuller, x, maxlag=lags, regression=regression, autolag=None, store=False,
               regresults=False)
    res = ts.adf(x, regression=regression, lags=lags)
    assert_close(res.statistic, r[0], rtol=1e-10, label="stat")
    assert_close(res.pvalue, r[1], rtol=1e-9, atol=1e-300, label="p")
    assert res.lags == r[2] and res.nobs == r[3]
    for lev in ("1%", "5%", "10%"):
        assert_close(res.critical_values[lev], float(r[4][lev]), rtol=1e-10, label=lev)


@pytest.mark.parametrize("series", sorted(SERIES))
@pytest.mark.parametrize("method", ["AIC", "BIC", "t-stat"])
@pytest.mark.parametrize("regression", ["c", "ct"])
def test_adfuller_autolag_common_sample_and_refit(series, method, regression):
    """autolag on the common sample then a refit; the default maxlag (passed explicitly as None) is the
    ⌈12(n/100)^{1/4}⌉ rule capped at n//2 − ntrend − 1."""
    x = SERIES[series]
    r = _quiet(st.adfuller, x, maxlag=None, regression=regression, autolag=method, store=False,
               regresults=False)
    res = ts.adf(x, regression=regression, autolag=method)
    assert res.lags == r[2] and res.nobs == r[3]
    assert_close(res.statistic, r[0], rtol=1e-10, label="stat")
    assert_close(res.pvalue, r[1], rtol=1e-9, atol=1e-300, label="p")
    for lev in ("1%", "5%", "10%"):
        assert_close(res.critical_values[lev], float(r[4][lev]), rtol=1e-10, label=lev)
    assert_close(res.diagnostics["icbest"], float(r[5]), rtol=1e-10, label="icbest")


def test_adfuller_explicit_maxlag_above_the_cap_raises_in_both():
    x = X_ADF[:30]
    with pytest.raises(ValueError):
        _quiet(st.adfuller, x, maxlag=13, regression="ct", autolag="AIC", store=False, regresults=False)
    with pytest.raises(ValueError, match="maxlag"):
        ts.adf(x, regression="ct", maxlag=13)


@pytest.mark.parametrize("regression, n_vars", [("n", 1), ("c", 1), ("ct", 1), ("c", 2), ("ct", 2)])
def test_mackinnon_tables_equal_statsmodels(regression, n_vars):
    """The five embedded (regression, N) tables (EC5) against statsmodels' ``adfvalues`` transcription."""
    for tau in np.linspace(-6.0, 2.0, 81):
        assert_close(ts.mackinnon_pvalue(float(tau), regression=regression, n_vars=n_vars),
                     float(_quiet(adfv.mackinnonp, float(tau), regression=regression, N=n_vars, lags=None)),
                     rtol=1e-12, atol=1e-300, label=f"p {tau}")
    for nobs in (25, 199, 1000, np.inf):
        c = ts.mackinnon_crit(regression=regression, n_vars=n_vars, nobs=nobs)
        sm = _quiet(adfv.mackinnoncrit, N=n_vars, regression=regression, nobs=nobs)
        assert_close([c["1%"], c["5%"], c["10%"]], np.asarray(sm, dtype=float), rtol=1e-12, label=f"T {nobs}")


# --------------------------------------------------------------------------------------------- #
# Engle-Granger
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("trend", ["c", "ct"])
@pytest.mark.parametrize("lags", [0, 1, 3])
def test_coint_fixed_lag_critical_values_at_len_minus_one(trend, lags):
    r = _quiet(st.coint, Z_EG, Y_EG, trend=trend, method="aeg", maxlag=lags, autolag=None,
               return_results=False)
    res = ts.engle_granger(Z_EG, Y_EG, trend=trend, lags=lags)
    assert_close(res.statistic, float(_field(r, "coint_t", 0)), rtol=1e-10, label="stat")
    assert_close(res.pvalue, float(_field(r, "pvalue", 1)), rtol=1e-9, atol=1e-300, label="p")
    crit = np.asarray(_field(r, "critical_values", 2), dtype=float)
    assert_close([res.critical_values[k] for k in ("1%", "5%", "10%")], crit, rtol=1e-10, label="crit")
    assert res.diagnostics["crit_nobs"] == Z_EG.size - 1


def test_coint_on_independent_walks_with_autolag():
    y, x = _random_walk(400, 7), _random_walk(400, 8)
    r = _quiet(st.coint, y, x, trend="c", method="aeg", maxlag=None, autolag="aic", return_results=False)
    res = ts.engle_granger(y, x, trend="c", autolag="AIC")
    assert_close(res.statistic, float(_field(r, "coint_t", 0)), rtol=1e-10, label="stat")
    assert_close(res.pvalue, float(_field(r, "pvalue", 1)), rtol=1e-9, label="p")


# --------------------------------------------------------------------------------------------- #
# KPSS
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("regression", ["c", "ct"])
@pytest.mark.parametrize("nlags", [0, 2, 4, "auto", "legacy"])
def test_kpss(regression, nlags):
    r = _quiet(st.kpss, X_KPSS, regression=regression, nlags=nlags, store=False)
    res = ts.kpss(X_KPSS, regression=regression, lags=nlags)
    assert_close(res.statistic, float(r[0]), rtol=1e-10, label="stat")
    assert_close(res.pvalue, float(r[1]), rtol=1e-10, label="p")
    assert res.lags == int(r[2])
    if nlags == "auto":
        assert res.lags == 3
    if nlags == "legacy":
        assert res.lags == 10
    for k in ("10%", "5%", "2.5%", "1%"):
        assert_close(res.critical_values[k], float(r[3][k]), rtol=1e-15, label=k)


def test_kpss_auto_lags_at_n_512_documents_the_deviation():
    """statsmodels' floating covlags int(512 ** (2/9)) = 3, the exact floor 512^(2/9) = 4: dlab follows the
    exact rule (recorded deviation); with an explicit lag both agree. statsmodels calls np.power, whose last bit
    depends on the CPU (the correctly rounded value is 1 ulp below 4), so its covlags is recomputed here."""
    x = np.sin(0.37 * np.arange(512.0)) + 0.01 * np.arange(512.0)
    r = _quiet(st.kpss, x, regression="ct", nlags="auto", store=False)
    res = ts.kpss(x, regression="ct", lags="auto")
    assert int(512 ** (2.0 / 9.0)) == 3 and res.diagnostics["hfo_covlags"] == 4
    e = O.kpss_residuals(x, "ct")
    n = e.size

    def hfo(covlags):
        s0, s1 = float(e @ e) / n, 0.0
        for i in range(1, covlags + 1):
            rp = 2.0 * float(e[i:] @ e[:n - i]) / n
            s0, s1 = s0 + rp, s1 + i * rp
        return int(math.floor(1.1447 * ((s1 / s0) ** 2) ** (1.0 / 3.0) * n ** (1.0 / 3.0)))

    sm_covlags = int(np.power(n, 2.0 / 9.0))      # 3, or 4 where np.power rounds up to 4.0
    assert sm_covlags in (3, 4)
    assert int(r[2]) == hfo(sm_covlags)           # statsmodels: floating covlags
    assert res.lags == hfo(4)                     # dlab: exact covlags 4
    r_fixed = _quiet(st.kpss, x, regression="ct", nlags=res.lags, store=False)
    assert_close(ts.kpss(x, regression="ct", lags=res.lags).statistic, float(r_fixed[0]), rtol=1e-10)


# --------------------------------------------------------------------------------------------- #
# Ljung-Box, ARCH-LM
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("h, model_df", [(1, 0), (5, 0), (10, 0), (5, 1), (10, 2)])
def test_acorr_ljungbox(h, model_df):
    df = _quiet(dg.acorr_ljungbox, X_LB, lags=[h], boxpierce=True, model_df=model_df, period=None,
                return_df=True, auto_lag=False)
    row = df.iloc[-1]
    lb = ts.ljung_box(X_LB, lags=h, model_df=model_df)
    bp = ts.ljung_box(X_LB, lags=h, model_df=model_df, boxpierce=True)
    assert_close(lb.statistic, float(row["lb_stat"]), rtol=1e-10, label="Q")
    assert_close(lb.pvalue, float(row["lb_pvalue"]), rtol=1e-9, atol=1e-300, label="p Q")
    assert_close(bp.statistic, float(row["bp_stat"]), rtol=1e-10, label="BP")
    assert_close(bp.pvalue, float(row["bp_pvalue"]), rtol=1e-9, atol=1e-300, label="p BP")


@pytest.mark.parametrize("q", [1, 4, 10])
def test_het_arch(q):
    r = _quiet(dg.het_arch, E_ARCH, nlags=q, store=False, ddof=0)
    res = ts.arch_lm(E_ARCH, nlags=q)
    assert_close(res.statistic, float(r[0]), rtol=1e-10, label="LM")
    assert_close(res.pvalue, float(r[1]), rtol=1e-9, atol=1e-300, label="p")
    assert_close(res.diagnostics["f_stat"], float(r[2]), rtol=1e-10, label="F")
    assert_close(res.diagnostics["f_pvalue"], float(r[3]), rtol=1e-9, atol=1e-300, label="p F")
    assert res.nobs == E_ARCH.size - q


# --------------------------------------------------------------------------------------------- #
# ACF, Yule-Walker, Levinson-Durbin
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("demean", [True, False])
def test_acf_and_acovf(demean):
    a = _quiet(st.acovf, X_LB, adjusted=False, demean=demean, fft=False, missing="none", nlag=12)
    assert_close(ts.acovf(X_LB, 12, demean=demean), np.asarray(a, dtype=float), rtol=1e-10, atol=1e-15)
    if demean:
        r = _quiet(st.acf, X_LB, adjusted=False, nlags=12, qstat=False, fft=False, alpha=None,
                   bartlett_confint=True, missing="none")
        assert_close(ts.acf(X_LB, 12), np.asarray(r, dtype=float), rtol=1e-10, atol=1e-15)


@pytest.mark.parametrize("p", [1, 2, 3])
def test_yule_walker_mle_and_levinson_durbin(p):
    rho, sigma = _quiet(lm_mod.yule_walker, Y_YW, order=p, method="mle", df=None, inv=False, demean=True)
    res = ts.yule_walker(Y_YW, p)
    assert_close(res.phi, np.asarray(rho, dtype=float), rtol=1e-10, atol=1e-15, label="phi")
    assert_close(res.sigma2, float(sigma) ** 2, rtol=1e-10, label="sigma2 = sigma^2")
    ld = _quiet(st.levinson_durbin, ts.acovf(Y_YW, p), nlags=p, isacov=True)
    phi, s2, pacf = ts.levinson_durbin(ts.acovf(Y_YW, p), p)
    assert_close(phi, np.asarray(_field(ld, "arcoefs", 1), dtype=float), rtol=1e-10, atol=1e-15)
    assert_close(s2, float(_field(ld, "sigma_v", 0)), rtol=1e-10)
    assert_close(pacf, np.asarray(_field(ld, "pacf", 2), dtype=float)[1:], rtol=1e-10, atol=1e-15)
