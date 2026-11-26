"""Phase 6 review fixes R1-ECON-01 and R1-ECON-02 in ``dlab.econometrics.regression`` (regression tests written
before the fixes).

R1-ECON-01: ``wald_test`` on a numerically singular R V R'. A cluster covariance has rank at most G − 1, because
the meat Σ_g X_g'e_g e_g'X_g is built from G score sums that add up to X'e = 0. A joint test of q ≥ G
restrictions is therefore singular. Rounding can leave the smallest eigenvalue slightly positive (about
1e-18), and the old strict "> 0" check then returned W ≈ 7e16 with p = 0. The expected result is NaN with the
code "restriction_cov_not_positive_definite". This follows from the rank argument itself, and statsmodels
flags the same fit as "covariance of constraints does not have full rank". The second case builds a restriction
row r = (X'X) v, with v in the null space of the cluster meat, so that R V R' is singular with q ≤ G − 1. The
null vector comes from an in-test SVD of the per-cluster score sums, computed with numpy lstsq residuals and
independent of the code under test.

R1-ECON-02: ``ols(cov="cluster", use_t=True)``. The t reference for the p-values has df = G − 1, as in
Cameron-Miller and in statsmodels' df_resid_inference, and the same df as ``wald_test``'s F form. The old code
used n − k. Expected p = 2·t.sf(|t|, G − 1) from scipy, with t taken from the independent loop oracle
``_p6_oracle.econ.ols_loop``.

Sources: Phase 6 contract §2.1, §2.4; SPEC_GREEKS §3.7 (date clustering); Cameron and Miller (2015) §VI;
AGENTS.md (no plausible-looking wrong number).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
from scipy import stats

from dlab.econometrics.regression import ols, wald_test
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ


def _few_cluster_design():
    rng = np.random.default_rng(1)
    n, k = 40, 3
    X = rng.standard_normal((n, k))
    Xc = np.column_stack([np.ones(n), X])
    y = Xc @ np.array([1.0, 0.5, -0.2, 0.3]) + rng.standard_normal(n)
    g = np.repeat([0, 1, 2], [13, 13, 14])                # G = 3 clusters, k = 4 parameters
    return y, Xc, g


def test_wald_with_more_restrictions_than_cluster_rank_is_nan_with_a_code():
    y, Xc, g = _few_cluster_design()
    res = ols(y, Xc, cov="cluster", groups=g)
    R = np.column_stack([np.zeros(3), np.eye(3)])         # q = 3 > G - 1 = 2: singular by construction
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = wald_test(res, R)
    assert math.isnan(w.statistic) and math.isnan(w.pvalue)
    assert w.diagnostics["code"] == "restriction_cov_not_positive_definite"
    assert w.diagnostics["rvr_rank"] <= 2
    assert math.isnan(w.diagnostics["f_statistic"]) and math.isnan(w.diagnostics["f_pvalue"])


def test_wald_on_a_rounding_singular_restriction_within_the_cluster_rank_is_nan():
    """q = 2 = G − 1, so the rank bound alone does not decide. The second row lies in the null space of
    V = A M A (A = (X'X)⁻¹), so R V R' is singular and only the relative eigenvalue threshold can catch it."""
    y, Xc, g = _few_cluster_design()
    beta = np.linalg.lstsq(Xc, y, rcond=None)[0]
    e = y - Xc @ beta
    S = np.array([(Xc[g == c] * e[g == c, None]).sum(axis=0) for c in range(3)])   # (G, k) score sums
    _, sv, Vt = np.linalg.svd(S)
    assert sv[-1] < 1e-12 * sv[0]                         # fixture: the sums are rank G - 1 = 2
    v_null = Vt[-2]                                       # null(M) = span(Vt[2:]); this one left +4e-19 (W 5e17)
    r_row = (Xc.T @ Xc) @ v_null                          # A r_row = v_null, so r_row' V r_row = 0
    R = np.vstack([np.array([0.0, 1.0, 0.0, 0.0]), r_row / np.max(np.abs(r_row))])
    res = ols(y, Xc, cov="cluster", groups=g)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        w = wald_test(res, R)
    assert math.isnan(w.statistic) and math.isnan(w.pvalue)
    assert w.diagnostics["code"] == "restriction_cov_not_positive_definite"
    assert w.diagnostics["rvr_rank"] == 1


def test_wald_with_restrictions_within_the_cluster_rank_is_unchanged():
    y, Xc, g = _few_cluster_design()
    res = ols(y, Xc, cov="cluster", groups=g)
    R = np.array([[0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]])
    w = wald_test(res, R)
    o = econ.ols_loop(y, Xc, cov="cluster", groups=g)
    d = R @ o["params"]
    W = float(d @ np.linalg.solve(R @ o["cov"] @ R.T, d))
    assert_close(w.statistic, W, rtol=1e-8)
    assert "code" not in w.diagnostics and w.diagnostics["rvr_rank"] == 2


def _cluster_t_design():
    rng = np.random.default_rng(2)
    n = 60
    X = rng.standard_normal((n, 2))
    y = X @ np.array([0.3, 0.1]) + rng.standard_normal(n)
    return y, np.column_stack([np.ones(n), X]), np.arange(n) // 12       # G = 5


def test_cluster_use_t_uses_g_minus_1_degrees_of_freedom():
    y, Xc, g = _cluster_t_design()
    res = ols(y, Xc, cov="cluster", groups=g, use_t=True)
    o = econ.ols_loop(y, Xc, cov="cluster", groups=g)
    assert res.pvalue_dist == "t"
    assert_close(res.pvalues, 2.0 * stats.t.sf(np.abs(o["tvalues"]), 4), rtol=1e-10)
    assert res.diagnostics["pvalue_df"] == 4
    # the same df as the F form of wald_test on the same fit
    assert wald_test(res, np.array([0.0, 1.0, 0.0])).diagnostics["f_df"][1] == res.diagnostics["pvalue_df"]


def test_pvalue_df_is_recorded_for_the_other_references():
    y, Xc, g = _cluster_t_design()
    assert ols(y, Xc).diagnostics["pvalue_df"] == 57
    assert ols(y, Xc, cov="HC0", use_t=True).diagnostics["pvalue_df"] == 57
    assert ols(y, Xc, cov="cluster", groups=g).diagnostics["pvalue_df"] is None      # normal reference
