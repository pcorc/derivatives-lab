"""Regression diagnostics of ``dlab.econometrics.regression``: ``vif``, ``condition_number``, ``partial_r2`` and
``wald_test`` (Phase 6 contract §2.1, §2.4 rows "diagnostics on G-OLS" and "``wald_test``"; gate G1).

Equations
    VIF_j = 1/(1 − R²_j), R²_j the centred R² of the auxiliary OLS of the non-constant column x_j on a constant
    and the other non-constant columns (= diag(C⁻¹), C the correlation matrix of the non-constant columns).
    Condition numbers: raw √(λmax/λmin) of X'X (= s_max/s_min of X); Belsley s_max/s_min of X with unit-norm
    columns. Partial R²_j = (SSR_r − SSR_f)/SSR_r, SSR_r the SSR without column j (= t_j²/(t_j² + df) with the
    classical t). Wald: W = (Rβ − r)'(R V R')⁻¹(Rβ − r) ~ χ²_q, V = the result's covariance, q = rank R.

Goldens: G-OLS (contract §2.4; ``_p6_oracle.econ.fixture_ols``), recomputed in each test with the G0-econ
oracle (``econ.vif`` by auxiliary regressions and ``econ.vif_corr`` by the inverse-correlation identity;
``econ.condition_number`` by the eigenvalues of X'X; ``econ.partial_r2`` by restricted lstsq fits and
``econ.partial_r2_t`` by the t²/(t² + df) identity; ``econ.wald`` by ``numpy.linalg.solve``) or in-test
scipy (χ² and normal tails), never from the code under test. Tolerances: rtol 1e-12 against the oracle;
the partial-R² identity at atol 2e-15 (two routes of one algebraic quantity, values 0.33–0.72).

Sources: Phase 6 contract §2.1, §2.4, §3.1 (``StatTestResult``), §0.5 (labels); SPEC_GREEKS §3.7 (R4: VIF,
condition number), §6 A8; catalog GV.C09 (VIF, condition number, partial R²); ERRATA GV-12 (degenerate
column).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from scipy import stats

from dlab.econometrics._result import CONCLUSION_DO_NOT_REJECT, CONCLUSION_REJECT, StatTestResult
from dlab.econometrics.regression import condition_number, ols, partial_r2, vif, wald_test
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

FIX = econ.fixture_ols()
Y, X, G = FIX["y"], FIX["X"], FIX["groups"]
R_G = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
r_G = np.array([0.5, -0.3])


def _random_design(seed: int = 20261125, n: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """A correlated 4-regressor design with a constant (VIFs well above 1) and a response."""
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n, 4))
    x1 = z[:, 0]
    x2 = 0.8 * x1 + 0.6 * z[:, 1]
    x3 = 0.5 * x1 - 0.7 * x2 + 0.4 * z[:, 2]
    x4 = 3.0 + 0.1 * z[:, 3]
    Xr = np.column_stack([np.ones(n), x1, x2, x3, x4])
    y = Xr @ np.array([0.1, 0.5, -0.2, 0.3, 1.0]) + 0.5 * rng.standard_normal(n)
    return y, Xr


# --------------------------------------------------------------------------------------------- #
# vif
# --------------------------------------------------------------------------------------------- #
def test_g_ols_vif_matches_both_oracle_routes():
    v = vif(X)
    assert isinstance(v, np.ndarray) and v.shape == (2,) and v.dtype == np.float64
    assert_close(v, econ.vif(X), rtol=1e-12, label="vif vs auxiliary regressions")
    assert_close(v, econ.vif_corr(X), rtol=1e-12, label="vif vs diag(inverse correlation)")
    # documentation only: the contract's printed digits
    assert_close(v, [1.033650303832, 1.033650303832], atol=1e-12)


def test_vif_aux_regressions_add_a_constant():
    """Without a constant column the auxiliary regressions still include one: the VIF of [x1, x2] equals
    that of [1, x1, x2]."""
    assert_close(vif(X[:, 1:]), econ.vif(X), rtol=1e-12)
    assert_close(vif(X[:, 1:]), vif(X), rtol=1e-13)


def test_vif_on_a_correlated_random_design():
    _, Xr = _random_design()
    v = vif(Xr)
    assert v.shape == (4,)
    assert_close(v, econ.vif(Xr), rtol=1e-11)
    assert_close(v, econ.vif_corr(Xr), rtol=1e-11)
    assert np.all(v >= 1.0)
    # sanity against the planted design: x = B z (z iid N(0, 1)) gives the population VIFs diag(C^-1) of the
    # implied correlation matrix, (4.340, 5.840, 2.125) for x1..x3 and 1 for the independent x4; the
    # n = 300 sample sits within sampling error (fixed seed: deterministic)
    B = np.array([[1.0, 0.0, 0.0], [0.8, 0.6, 0.0], [0.5 - 0.7 * 0.8, -0.7 * 0.6, 0.4]])
    Sig = B @ B.T
    sd = np.sqrt(np.diag(Sig))
    pop = np.diag(np.linalg.inv(Sig / np.outer(sd, sd)))
    assert_close(v[:3], pop, rtol=0.35, label="population VIF of the planted design")
    assert v[3] < 1.1


def test_vif_single_regressor_is_one():
    assert_close(vif(X[:, :2]), [1.0], rtol=1e-15)
    assert_close(vif(X[:, 1]), [1.0], rtol=1e-15)          # a 1-D X is one column


def test_vif_is_invariant_to_column_scale_and_location():
    _, Xr = _random_design()
    Xs = Xr * np.array([1.0, 1e-6, 3.0, 1e5, 2.0]) + np.array([0.0, 4.0, -7.0, 0.5, 0.0])
    assert_close(vif(Xs), vif(Xr), rtol=1e-9)


def test_vif_refuses_perfect_collinearity_naming_the_columns():
    """An exact linear dependency among the non-constant columns makes the VIF infinite: the design is
    refused naming the degenerate column(s) (the rank rule of ``ols``, EC2)."""
    Xc = np.column_stack([X, X[:, 1] + 2.0 * X[:, 2]])
    with pytest.raises(ValueError, match=r"X.*(x1|x2|combo)") as ei:
        vif(Xc, names=["const", "x1", "x2", "combo"])
    assert "collinear" in str(ei.value) or "rank" in str(ei.value)


def test_vif_names_an_identically_zero_column_gv12():
    """ERRATA GV-12: the constant-σ BS world's ν·Δσ column is identically zero; VIF refuses it by name."""
    Xz = np.column_stack([X, np.zeros(20)])
    with pytest.raises(ValueError, match="nu_dsigma"):
        vif(Xz, names=["const", "delta_dS", "gamma_dS2", "nu_dsigma"])


def test_vif_refuses_a_design_without_regressors():
    with pytest.raises(ValueError, match=r"\bX\b"):
        vif(np.ones((20, 1)))


def test_vif_refuses_two_constant_columns_naming_them():
    with pytest.raises(ValueError, match="c2"):
        vif(np.column_stack([X, np.full(20, 2.0)]), names=["c1", "x1", "x2", "c2"])


_NAN_X = X.copy()
_NAN_X[3, 1] = np.nan
_INF_X = X.copy()
_INF_X[3, 1] = np.inf


@pytest.mark.parametrize("fn", [vif, condition_number])
@pytest.mark.parametrize("Xa", [None, _NAN_X, _INF_X, X > 0.5, X.reshape(20, 3, 1), np.empty((20, 0)),
                                np.empty((0, 3)), [["a", "b"], ["c", "d"]]])
def test_design_refusals_name_x(fn, Xa):
    with pytest.raises(ValueError, match=r"\bX\b"):
        fn(Xa)


@pytest.mark.parametrize("names", [["a", "b"], ["a", "a", "b"], ["a", "", "b"], "abc"])
def test_vif_names_refusals(names):
    with pytest.raises(ValueError, match=r"\bnames\b"):
        vif(X, names=names)


def test_vif_needs_rows_for_the_auxiliary_regressions():
    with pytest.raises(ValueError, match=r"\bX\b"):
        vif(X[:3])                                         # 2 regressors + constant need >= 4 rows
    assert_close(vif(X[:4]), econ.vif(X[:4]), rtol=1e-10)


# --------------------------------------------------------------------------------------------- #
# condition_number
# --------------------------------------------------------------------------------------------- #
def test_g_ols_condition_numbers_match_the_oracle():
    c = condition_number(X)
    o = econ.condition_number(X)
    assert list(c) == ["belsley", "raw"]
    assert type(c["raw"]) is float and type(c["belsley"]) is float
    assert_close(c["raw"], o["raw"], rtol=1e-12, label="raw")
    assert_close(c["belsley"], o["belsley"], rtol=1e-12, label="belsley")
    assert_close([c["raw"], c["belsley"]], [4.050519507616, 3.975694484592], atol=1e-12)  # documentation
    with pytest.raises(TypeError):
        c["raw"] = 0.0                                                          # read-only mapping
    # the OLSResult records the same raw condition number
    assert_close(ols(Y, X).diagnostics["condition"], c["raw"], rtol=1e-14)


def test_condition_numbers_on_a_random_design():
    _, Xr = _random_design()
    c = condition_number(Xr)
    o = econ.condition_number(Xr)
    assert_close(c["raw"], o["raw"], rtol=1e-10)
    assert_close(c["belsley"], o["belsley"], rtol=1e-11)


def test_belsley_is_scale_invariant_and_raw_is_not():
    D = np.array([1.0, 1e3, 1e-2])
    assert_close(condition_number(X * D)["belsley"], condition_number(X)["belsley"], rtol=1e-12)
    assert condition_number(X * D)["raw"] > 100.0 * condition_number(X)["raw"]


def test_zero_column_gives_infinite_condition_numbers():
    c = condition_number(np.column_stack([X, np.zeros(20)]))
    assert math.isinf(c["raw"]) and math.isinf(c["belsley"])


def test_fewer_rows_than_columns_gives_infinite_condition_numbers():
    c = condition_number(X[:2])
    assert math.isinf(c["raw"]) and math.isinf(c["belsley"])


def test_one_dimensional_design_is_one_column():
    c = condition_number(X[:, 1])
    assert_close([c["raw"], c["belsley"]], [1.0, 1.0], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# partial_r2
# --------------------------------------------------------------------------------------------- #
def test_g_ols_partial_r2_matches_the_restricted_ssr_oracle_and_the_t_identity():
    res = ols(Y, X)
    p = partial_r2(res)
    assert isinstance(p, np.ndarray) and p.shape == (3,)
    assert_close(p, econ.partial_r2(Y, X), rtol=1e-12, label="restricted-SSR oracle")
    assert_close(p, econ.partial_r2_t(Y, X), atol=2e-15, label="t^2/(t^2 + df) oracle identity")
    t2 = np.asarray(res.tvalues) ** 2
    assert_close(p, t2 / (t2 + res.df_resid), atol=2e-15, label="identity on the library t")
    assert_close(p[1:], [0.514251216061, 0.328613025001], atol=1e-12)           # documentation
    assert_close(res.tvalues[1:], [4.242347731508, -2.884565410687], atol=1e-11)


def test_partial_r2_depends_on_the_design_not_on_the_cov_type():
    base = partial_r2(ols(Y, X))
    for kw in ({"cov": "HC1"}, {"cov": "HAC", "lags": 2}, {"cov": "cluster", "groups": G}):
        assert_close(partial_r2(ols(Y, X, **kw)), base, rtol=1e-14, label=str(kw))


def test_partial_r2_on_a_random_design():
    y, Xr = _random_design()
    res = ols(y, Xr)
    assert_close(partial_r2(res), econ.partial_r2(y, Xr), rtol=1e-10)
    assert_close(partial_r2(res), econ.partial_r2_t(y, Xr), rtol=1e-10)


def test_partial_r2_with_one_column_is_the_uncentred_r2():
    res = ols(Y, X[:, 1])
    assert_close(partial_r2(res), [1.0 - res.ssr / float(Y @ Y)], rtol=1e-13)
    assert_close(partial_r2(res), [res.r2], rtol=1e-13)                         # uncentred R² (no constant)


def test_partial_r2_uses_the_rows_the_fit_used():
    y = Y.copy()
    y[4] = np.nan
    keep = np.arange(20) != 4
    assert_close(partial_r2(ols(y, X, missing="drop")), econ.partial_r2(Y[keep], X[keep]), rtol=1e-12)


def test_partial_r2_refuses_a_non_ols_result():
    with pytest.raises(ValueError, match="result"):
        partial_r2(X)


# --------------------------------------------------------------------------------------------- #
# wald_test
# --------------------------------------------------------------------------------------------- #
def test_g_ols_wald_classical_matches_the_oracle():
    res = ols(Y, X)
    w = wald_test(res, R_G, r_G)
    o = econ.wald(res.params, res.cov, R_G, r_G)
    assert isinstance(w, StatTestResult)
    assert w.name == "wald" and w.lags is None and w.regression is None and w.nobs == 20
    assert_close(w.statistic, o["statistic"], rtol=1e-12, label="W")
    assert_close(w.pvalue, stats.chi2.sf(o["statistic"], 2), rtol=1e-10, label="p")
    # the oracle's own covariance (loop form) gives the same W: the library cov is the classical one
    lo = econ.ols_loop(Y, X)
    assert_close(w.statistic, econ.wald(lo["params"], lo["cov"], R_G, r_G)["statistic"], rtol=1e-12)
    assert w.diagnostics["df"] == 2
    assert w.diagnostics["cov_type"] == "classical"
    assert w.conclusion_5pct == (CONCLUSION_REJECT if w.pvalue < 0.05 else CONCLUSION_DO_NOT_REJECT)
    assert w.measure == "P"
    assert dict(w.critical_values) == {}
    assert_close(w.statistic, 0.07469878944037794, rtol=1e-10)                   # G-OLS golden (documentation)


@pytest.mark.parametrize("kw", [{"cov": "HC0"}, {"cov": "HAC", "lags": 3},
                                {"cov": "HAC", "lags": 2, "small_sample": True},
                                {"cov": "cluster", "groups": G}])
def test_wald_uses_the_result_covariance(kw):
    res = ols(Y, X, **kw)
    o = econ.ols_loop(Y, X, **kw)
    w = wald_test(res, R_G, r_G)
    assert_close(w.statistic, econ.wald(o["params"], o["cov"], R_G, r_G)["statistic"], rtol=1e-11)
    assert w.diagnostics["cov_type"] == res.cov_type


def test_single_restriction_is_the_squared_t_ratio():
    """R = e_j, r = 0: W = t_j². With a normal-reference covariance the χ²₁ p-value is the two-sided
    normal p-value of the result (classical results use t(df) for their own p-values, so only W is compared
    there)."""
    hac = ols(Y, X, cov="HAC", lags=1)
    for j in range(3):
        w = wald_test(hac, np.eye(3)[j])
        assert_close(w.statistic, hac.tvalues[j] ** 2, rtol=1e-12)
        assert_close(w.pvalue, hac.pvalues[j], rtol=1e-10)
        assert w.diagnostics["df"] == 1
    cl = ols(Y, X)
    assert_close(wald_test(cl, [0.0, 1.0, 0.0]).statistic, cl.tvalues[1] ** 2, rtol=1e-12)


def test_default_r_is_zero_and_r_may_be_a_list():
    res = ols(Y, X)
    assert_close(wald_test(res, R_G).statistic, wald_test(res, R_G, [0.0, 0.0]).statistic, rtol=1e-15)
    assert_close(wald_test(res, R_G.tolist(), r_G.tolist()).statistic,
                 wald_test(res, R_G, r_G).statistic, rtol=1e-15)


def test_wald_f_form_is_reported_in_diagnostics():
    res = ols(Y, X)
    w = wald_test(res, R_G, r_G)
    F = w.statistic / 2.0
    assert_close(w.diagnostics["f_statistic"], F, rtol=1e-14)
    assert_close(w.diagnostics["f_pvalue"], stats.f.sf(F, 2, 17), rtol=1e-10)
    assert tuple(w.diagnostics["f_df"]) == (2, 17)


def test_wald_f_form_uses_g_minus_one_under_clustering():
    """Cluster covariance: the F form's denominator df is G − 1 (Cameron-Miller; statsmodels' convention),
    not n − k; the χ² form is unchanged."""
    res = ols(Y, X, cov="cluster", groups=G)
    w = wald_test(res, R_G, r_G)
    o = econ.ols_loop(Y, X, cov="cluster", groups=G)
    W = econ.wald(o["params"], o["cov"], R_G, r_G)["statistic"]
    assert_close(w.statistic, W, rtol=1e-11)
    assert tuple(w.diagnostics["f_df"]) == (2, 4)
    assert_close(w.diagnostics["f_pvalue"], stats.f.sf(W / 2.0, 2, 4), rtol=1e-10)
    assert_close(w.pvalue, stats.chi2.sf(W, 2), rtol=1e-10)


def test_wald_strong_rejection():
    res = ols(Y, X)
    w = wald_test(res, R_G, [0.0, 0.0])                    # slopes 0.53 and -0.30 with t 4.2 and -2.9
    assert w.pvalue < 1e-3 and w.conclusion_5pct == CONCLUSION_REJECT


def test_wald_label_is_inherited():
    assert wald_test(ols(Y, X, measure="Q"), R_G).measure == "Q"
    assert wald_test(ols(Y, X, measure="traded"), R_G).measure == "P"


def test_wald_on_a_non_positive_definite_restriction_covariance_is_nan_with_a_code():
    """The uniform HAC kernel can give a covariance with negative variances (G-OLS at L 2 has two, EC4):
    the Wald form is then undefined; the result is NaN with a reason code, never a plausible number."""
    res = ols(Y, X, cov="HAC", lags=2, kernel="uniform")
    neg = [res.names.index(n) for n in res.diagnostics["negative_variance"]]
    assert neg, "fixture: the uniform kernel at L 2 must give a negative variance"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = wald_test(res, np.eye(3)[neg[0]])
    assert math.isnan(w.statistic) and math.isnan(w.pvalue)
    assert w.diagnostics["code"] == "restriction_cov_not_positive_definite"
    assert w.diagnostics["rvr_min_eig"] < 0.0


@pytest.mark.parametrize("R, r, name", [
    (np.ones((1, 2)), None, "R"),                          # wrong width
    (np.ones((2, 3)), None, "R"),                          # linearly dependent rows
    (np.zeros((1, 3)), None, "R"),                         # a zero row
    (np.empty((0, 3)), None, "R"),                         # no restriction
    (np.ones((4, 3)), None, "R"),                          # more restrictions than parameters
    (np.array([[np.nan, 1.0, 0.0]]), None, "R"),
    (np.array([[np.inf, 1.0, 0.0]]), None, "R"),
    (np.array([[True, False, False]]), None, "R"),
    (np.ones((1, 3, 1)), None, "R"),
    (R_G, [0.5], "r"),
    (R_G, [0.5, np.nan], "r"),
    (R_G, [0.5, np.inf], "r"),
    (R_G, [[0.5, -0.3]], "r"),
    (R_G, [True, False], "r"),
])
def test_wald_refusals_name_the_argument(R, r, name):
    res = ols(Y, X)
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        wald_test(res, R, r)


def test_wald_refuses_a_non_ols_result():
    with pytest.raises(ValueError, match="result"):
        wald_test({"params": [1.0]}, [1.0])
