"""statsmodels cross-check of ``dlab.econometrics.regression`` (``ols``, gate G1a; ``vif``,
``condition_number``, ``partial_r2``, ``wald_test``, gate G1) (``[stats]`` extra; contract §1.1, §2.4, §13.4).

statsmodels is a test oracle only (owner decision D2): skip-gated, never a golden source (the goldens of
record come from ``_p6_oracle.econ``). Every tuning keyword is passed explicitly, and every statsmodels call
runs inside ``warnings.catch_warnings()`` with ``simplefilter("ignore")`` so that only dlab code faces
``-W error::RuntimeWarning``.

statsmodels conventions relied on (contract §1.1, confirmed on 0.14.2 by the Revision 2 critic and re-checked
on 0.15.0 at G0, runbook §4): HAC ``use_correction=False`` is the plain (X'X)⁻¹·n·Ω̂·(X'X)⁻¹ and
``use_correction=True`` multiplies by n/(n − k) (dlab ``small_sample=True``); cluster ``use_correction=True``
is CR1 = G/(G − 1)·(n − 1)/(n − k) (dlab's default) and ``False`` is CR0. This file re-confirms them on
the installed version: HAC (Bartlett, L 0–3, both corrections; uniform), cluster (CR1, CR0), classical,
HC0, HC1 on G-OLS and on a seeded n 400, k 4 design; R² centred / uncentred. Tolerance rtol 1e-10.

Gate G1 diagnostics, with the conventions found on the installed version (reported, not assumed):
``variance_inflation_factor(exog, j)`` regresses column j on all the other columns of ``exog`` (so with a
constant column in ``exog`` it is the centred-R² VIF of contract §2.1); statsmodels 0.15 adds a keyword-only
``standardize`` (default True: non-constant columns standardized first, the same VIF when a constant is
present), passed explicitly as False where the keyword exists (0.14 has no such keyword). ``condition_number``
is √(λmax/λmin) of X'X (dlab's "raw"). ``wald_test((R, r), use_f=False, scalar=True)`` is the χ²_q form with
the fit's covariance (robust when the fit is); ``use_f=True`` is W/q against F(q, df_resid) (dlab's
``diagnostics["f_statistic"]``). Partial R² has no statsmodels function: the second route is the restricted
statsmodels fits, (SSR_r − SSR_f)/SSR_r. Tolerances rtol 1e-10 (1e-9 for the partial-R² difference of two
SSRs).

Gate G1b (``econometrics.garch_spec.spec_search``): the `arch` package (also in ``[stats]``; skip-gated inside
its one test, so the statsmodels rows run without it) is the cross-check of the GARCH index convention (ERRATA
MS-32) and of ``bic_pct`` (GV-10): its BIC of ``arch_model(100 r, p=p, q=q)`` at the library's estimate equals
``bic_pct`` cell by cell. `arch` 9.0.0 conventions found (reported, not assumed): ``p`` counts the ARCH ε²
lags and ``q`` the GARCH σ² lags (confirmed: the (1, 2) and (2, 1) cells, which differ by > 1 in BIC, match
at rtol 1e-10); the fixed-parameter result's ``bic`` is −2ℓ_pct + k ln n with ℓ on the ×100 data (confirmed).

Sources: Phase 6 contract §0.1 D2, §1.1, §2.1, §2.3, §2.4 ("[stats] oracle" row), §13.4; ERRATA MS-32, GV-10.
"""
from __future__ import annotations

import inspect
import warnings

import numpy as np
import pytest

sm = pytest.importorskip("statsmodels.api")

from dlab.econometrics.regression import (  # noqa: E402
    condition_number, ols, partial_r2, vif, wald_test,
)
from dlab.tests._helpers import assert_close  # noqa: E402
from dlab.tests._p6_oracle import econ  # noqa: E402

pytestmark = pytest.mark.stats_oracle

FIX = econ.fixture_ols()


def _designs():
    rng = np.random.default_rng(20261124)
    n = 400
    X = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    e = np.zeros(n)
    z = rng.standard_normal(n)
    for t in range(1, n):
        e[t] = 0.5 * e[t - 1] + z[t] * (1.0 + 0.5 * abs(X[t, 1]))
    y = X @ np.array([0.2, 1.0, -0.5, 0.0]) + e
    groups = np.repeat(np.arange(40), 10)
    return {"g_ols": (FIX["y"], FIX["X"], FIX["groups"]), "random": (y, X, groups)}


DESIGNS = _designs()


class _Fit:
    """The statsmodels outputs, read eagerly inside ``catch_warnings`` (its properties are lazy: the uniform
    kernel's negative variances warn in ``np.sqrt`` when ``bse`` is first read)."""

    def __init__(self, r):
        self.params = np.asarray(r.params, dtype=float)
        self.bse = np.asarray(r.bse, dtype=float)
        self.pvalues = np.asarray(r.pvalues, dtype=float)
        self.rsquared = float(r.rsquared)
        self.rsquared_adj = float(r.rsquared_adj)


def _sm_fit(y, X, cov_type, cov_kwds):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.OLS(y, X)
        if cov_type == "nonrobust":
            return _Fit(model.fit(cov_type="nonrobust"))
        return _Fit(model.fit(cov_type=cov_type, cov_kwds=cov_kwds, use_t=False))


@pytest.mark.parametrize("design", sorted(DESIGNS))
@pytest.mark.parametrize("L", [0, 1, 2, 3])
@pytest.mark.parametrize("correction", [False, True])
def test_hac_bartlett(design, L, correction):
    y, X, _ = DESIGNS[design]
    r = _sm_fit(y, X, "HAC", {"maxlags": L, "use_correction": correction, "kernel": "bartlett"})
    res = ols(y, X, cov="HAC", lags=L, kernel="bartlett", small_sample=correction)
    assert_close(res.bse, r.bse, rtol=1e-10)
    assert_close(res.params, r.params, rtol=1e-10, atol=1e-14)
    assert_close(res.pvalues, r.pvalues, rtol=1e-8, atol=1e-300)


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_hac_uniform(design):
    y, X, _ = DESIGNS[design]
    r = _sm_fit(y, X, "HAC", {"maxlags": 2, "use_correction": False, "kernel": "uniform"})
    res = ols(y, X, cov="HAC", lags=2, kernel="uniform")
    sm_bse = r.bse
    assert np.array_equal(np.isnan(res.bse), np.isnan(sm_bse))
    ok = ~np.isnan(sm_bse)
    assert_close(res.bse[ok], sm_bse[ok], rtol=1e-10)


@pytest.mark.parametrize("design", sorted(DESIGNS))
@pytest.mark.parametrize("correction", [True, False])
def test_cluster(design, correction):
    y, X, g = DESIGNS[design]
    r = _sm_fit(y, X, "cluster", {"groups": g, "use_correction": correction, "df_correction": True})
    res = ols(y, X, cov="cluster", groups=g, small_sample=correction)
    assert_close(res.bse, r.bse, rtol=1e-10)


@pytest.mark.parametrize("design", sorted(DESIGNS))
@pytest.mark.parametrize("cov", ["HC0", "HC1"])
def test_heteroskedasticity_robust(design, cov):
    y, X, _ = DESIGNS[design]
    r = _sm_fit(y, X, cov, {})
    assert_close(ols(y, X, cov=cov).bse, r.bse, rtol=1e-10)


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_classical_and_r2(design):
    y, X, _ = DESIGNS[design]
    r = _sm_fit(y, X, "nonrobust", None)
    res = ols(y, X)
    assert_close(res.bse, r.bse, rtol=1e-10)
    assert_close(res.pvalues, r.pvalues, rtol=1e-8, atol=1e-300)
    assert_close(res.r2, r.rsquared, rtol=1e-12)
    assert_close(res.r2_adj, r.rsquared_adj, rtol=1e-12)
    # no constant column: statsmodels' R² is uncentred, as dlab's
    r0 = _sm_fit(y, X[:, 1:], "nonrobust", None)
    res0 = ols(y, X[:, 1:])
    assert_close(res0.r2, r0.rsquared, rtol=1e-12)
    assert_close(res0.r2_adj, r0.rsquared_adj, rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# gate G1 diagnostics
# --------------------------------------------------------------------------------------------- #
def _sm_vif(X, j):
    from statsmodels.stats.outliers_influence import variance_inflation_factor

    params = inspect.signature(variance_inflation_factor).parameters
    kw = {"standardize": False} if "standardize" in params else {}    # 0.15 keyword; absent in 0.14
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return float(variance_inflation_factor(X, j, **kw))


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_vif_and_condition_number(design):
    _, X, _ = DESIGNS[design]
    nonconst = [j for j in range(X.shape[1]) if not np.all(X[:, j] == X[0, j])]
    assert_close(vif(X), [_sm_vif(X, j) for j in nonconst], rtol=1e-10, label="vif")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cn = float(sm.OLS(DESIGNS[design][0], X).fit(cov_type="nonrobust").condition_number)
    assert_close(condition_number(X)["raw"], cn, rtol=1e-10, label="raw condition number")


@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_partial_r2_by_restricted_statsmodels_fits(design):
    y, X, _ = DESIGNS[design]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ssr_f = float(sm.OLS(y, X).fit(cov_type="nonrobust").ssr)
        ssr_r = np.array([float(sm.OLS(y, np.delete(X, j, axis=1)).fit(cov_type="nonrobust").ssr)
                          for j in range(X.shape[1])])
    assert_close(partial_r2(ols(y, X)), (ssr_r - ssr_f) / ssr_r, rtol=1e-9)


_WALD_CASES = {
    "nonrobust": ("nonrobust", None, {}),
    "HC0": ("HC0", {}, {"cov": "HC0"}),
    "HAC2": ("HAC", {"maxlags": 2, "use_correction": False, "kernel": "bartlett"},
             {"cov": "HAC", "lags": 2, "kernel": "bartlett"}),
    "cluster": ("cluster", "groups", {"cov": "cluster", "small_sample": True}),
}


@pytest.mark.parametrize("design", sorted(DESIGNS))
@pytest.mark.parametrize("case", sorted(_WALD_CASES))
def test_wald_chi2_and_f_forms(design, case):
    y, X, g = DESIGNS[design]
    cov_type, cov_kwds, kw = _WALD_CASES[case]
    k = X.shape[1]
    R = np.zeros((2, k))
    R[0, 1] = 1.0
    R[1, 2] = 1.0
    R[1, k - 1] -= 0.5 if k > 3 else 0.0
    r = np.array([0.5, -0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = sm.OLS(y, X)
        if cov_type == "nonrobust":
            fit = model.fit(cov_type="nonrobust")
        else:
            if cov_kwds == "groups":
                kwds = {"groups": g, "use_correction": True, "df_correction": True}
            else:
                kwds = cov_kwds
            fit = model.fit(cov_type=cov_type, cov_kwds=kwds, use_t=False)
        wc = fit.wald_test((R, r), use_f=False, scalar=True)
        wf = fit.wald_test((R, r), use_f=True, scalar=True)
        chi2_stat, chi2_p = float(wc.statistic), float(wc.pvalue)
        f_stat, f_p, f_den = float(wf.statistic), float(wf.pvalue), float(wf.df_denom)
    res = ols(y, X, groups=g, **kw) if cov_type == "cluster" else ols(y, X, **kw)
    w = wald_test(res, R, r)
    assert_close(w.statistic, chi2_stat, rtol=1e-10, label="chi2 statistic")
    assert_close(w.pvalue, chi2_p, rtol=1e-8, atol=1e-300, label="chi2 p")
    assert_close(w.diagnostics["f_statistic"], f_stat, rtol=1e-10, label="F statistic")
    assert_close(w.diagnostics["f_pvalue"], f_p, rtol=1e-8, atol=1e-300, label="F p")
    assert w.diagnostics["f_df"][1] == int(f_den)


# --------------------------------------------------------------------------------------------- #
# gate G1b: the `arch` package as a cross-check of spec_search's index convention and bic_pct (MS-32, GV-10)
# --------------------------------------------------------------------------------------------- #
def test_spec_search_bic_pct_is_the_arch_package_bic_on_x100_returns():
    """For every cell of the default grid, the `arch` package's ``arch_model(100 r, mean="Zero", vol="GARCH",
    p=p, o=0, q=q, dist="normal", rescale=False)`` evaluated with ``fix`` at the library's estimate (ω × 100²)
    has BIC = dlab's ``bic_pct`` (rtol 1e-10; measured ≤ 5.5e-16): the `arch` package's p / q mean the same
    lags as dlab's (ERRATA MS-32), and BIC on ×100 returns is BIC + 2n ln 100 (GV-10). The (1, 2) and (2, 1)
    cells differ by more than 1 in BIC, so a swapped convention would fail. ``am.fit`` (its own optimizer)
    reaches the same BIC within rtol 1e-6 (measured ≤ 4.3e-7 absolute) and the same argmin. Seeded data:
    the G-BIC sample (oracle simulation, seed 0, n 5000). The `arch` package is a skip-gated oracle only."""
    arch_univariate = pytest.importorskip("arch.univariate")
    from dlab.econometrics.garch_spec import spec_search
    from dlab.tests._p6_oracle import garch as O

    pct = O.PCT_SCALE
    r = O.simulate(1e-6, (0.08,), (), (0.90,), 5000, rng=np.random.default_rng(0))[0]
    res = spec_search(r)
    fitted = []
    for i in range(res.p.size):
        p, q = int(res.p[i]), int(res.q[i])
        params = res.diagnostics["params"][i]
        theta = np.array([v * (pct * pct if k == "omega" else 1.0) for k, v in params.items()])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            am = arch_univariate.arch_model(pct * r, mean="Zero", vol="GARCH", p=p, o=0, q=q, dist="normal",
                                            rescale=False)
            names = tuple(am.fix(theta).params.index)
            fixed_bic = float(am.fix(theta).bic)
            fit = am.fit(disp="off")
            fitted_bic, flag = float(fit.bic), int(fit.convergence_flag)
        assert names == tuple(params), (names, tuple(params))
        assert_close(res.bic_pct[i], fixed_bic, rtol=1e-10, label=f"({p}, {q}) fixed")
        assert flag == 0
        assert_close(res.bic_pct[i], fitted_bic, rtol=1e-6, label=f"({p}, {q}) fitted by arch")
        fitted.append(fitted_bic)
    i12 = [(int(p), int(q)) for p, q in zip(res.p, res.q)].index((1, 2))
    i21 = [(int(p), int(q)) for p, q in zip(res.p, res.q)].index((2, 1))
    assert abs(res.bic_pct[i12] - res.bic_pct[i21]) > 1.0                 # the comparison discriminates p from q
    j = int(np.argmin(fitted))
    assert (res.argmin["p"], res.argmin["q"]) == (int(res.p[j]), int(res.q[j]))


# --------------------------------------------------------------------------------------------- #
# review fixes R1-ECON-01 / R1-ECON-02 (cluster with few groups)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("design", sorted(DESIGNS))
def test_cluster_use_t_pvalues_use_g_minus_1_df(design):
    """statsmodels' cluster fit with ``use_t=True`` takes its t reference from df_resid_inference = G − 1;
    dlab's ``use_t=True`` uses the same df (R1-ECON-02)."""
    y, X, g = DESIGNS[design]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": True,
                                                              "df_correction": True}, use_t=True)
        sm_p = np.asarray(fit.pvalues, dtype=float)
    res = ols(y, X, cov="cluster", groups=g, use_t=True)
    assert res.diagnostics["pvalue_df"] == len(np.unique(g)) - 1
    assert_close(res.pvalues, sm_p, rtol=1e-8, atol=1e-300)


def test_wald_singular_cluster_constraints_flagged_like_statsmodels():
    """G = 3 clusters and q = 3 restrictions. statsmodels warns that the covariance of the constraints does
    not have full rank (rank 2) and switches to a pseudo-inverse. dlab returns NaN with a code and reports the
    same rank (R1-ECON-01)."""
    rng = np.random.default_rng(1)
    n = 40
    Xc = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    y = Xc @ np.array([1.0, 0.5, -0.2, 0.3]) + rng.standard_normal(n)
    g = np.repeat([0, 1, 2], [13, 13, 14])
    R = np.column_stack([np.zeros(3), np.eye(3)])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = sm.OLS(y, Xc).fit(cov_type="cluster", cov_kwds={"groups": g, "use_correction": True,
                                                               "df_correction": True}, use_t=False)
        fit.wald_test(R, use_f=False, scalar=True)
    assert any("does not have full rank" in str(c.message) for c in caught)
    w = wald_test(ols(y, Xc, cov="cluster", groups=g), R)
    assert np.isnan(w.statistic) and w.diagnostics["code"] == "restriction_cov_not_positive_definite"
    assert w.diagnostics["rvr_rank"] == 2
