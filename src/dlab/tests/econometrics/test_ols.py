"""``dlab.econometrics.regression.ols``: point estimates, classical / HC0 / HC1 covariances, the result
object, rank deficiency (ERRATA GV-12) and measure labels (Phase 6 contract §2.1, §2.4; gate G1a).

Goldens: G-OLS (contract §2.4, Appendix A; n 20, t = 1..20, x1 = t/10, x2 = cos t,
y = 1 + 0.5x1 − 0.3x2 + 0.4 sin(2.3t) + 0.1(−1)^t, X = [1, x1, x2]), recomputed in each test with the
loop-form oracle ``dlab.tests._p6_oracle.econ.ols_loop`` (explicit Python loops over observations; never
the code under test), compared at rtol 1e-12 (measured spread ≈ 1e-15). HAC and cluster covariances are in
``test_ols_hac.py`` / ``test_ols_cluster.py``; NaN / inf / bool policy in ``test_econometrics_input_policy.py``.

Sources: Phase 6 contract §0.3 EC2, EC3, §0.5 (labels, dataclasses), §2.1, §2.4; SPEC_GREEKS §3.7, §9.1;
catalog GV.C09; ERRATA GV-12.
"""
from __future__ import annotations

import dataclasses
import math
import warnings

import numpy as np
import pytest
from scipy import stats

from dlab.econometrics.regression import OLSResult, ols
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

FIX = econ.fixture_ols()
Y, X = FIX["y"], FIX["X"]
_NUMERIC_FIELDS = ("params", "bse", "cov", "tvalues", "pvalues", "resid", "fitted", "r2", "r2_adj",
                   "ssr", "nobs", "k", "df_resid", "y", "X")


def _covtol(c: np.ndarray) -> dict:
    """rtol 1e-12 plus an atol at 1e-14 of the largest entry (off-diagonals can be small)."""
    return {"rtol": 1e-12, "atol": 1e-14 * float(np.max(np.abs(c)))}


@pytest.mark.parametrize("cov", ["classical", "HC0", "HC1"])
def test_g_ols_matches_the_loop_oracle(cov):
    res = ols(Y, X, cov=cov)
    o = econ.ols_loop(Y, X, cov=cov)
    assert_close(res.params, o["params"], rtol=1e-12, label="params")
    assert_close(res.bse, o["bse"], rtol=1e-12, label=f"bse {cov}")
    assert_close(res.cov, o["cov"], **_covtol(o["cov"]), label=f"cov {cov}")
    assert_close(res.tvalues, o["tvalues"], rtol=1e-12, label="tvalues")
    assert_close(res.pvalues, o["pvalues"], rtol=1e-10, label="pvalues")
    assert_close(res.resid, o["resid"], rtol=1e-12, atol=1e-14, label="resid")
    assert_close(res.fitted, o["fitted"], rtol=1e-12, label="fitted")
    assert_close(res.r2, o["r2"], rtol=1e-12, label="r2")
    assert_close(res.r2_adj, o["r2_adj"], rtol=1e-12, label="r2_adj")
    assert_close(res.ssr, o["ssr"], rtol=1e-12, label="ssr")
    assert (res.nobs, res.k, res.df_resid) == (20, 3, 17)
    assert res.cov_type == cov
    assert res.lags is None and res.kernel is None and res.n_groups is None
    assert res.small_sample is False
    assert res.pvalue_dist == ("t" if cov == "classical" else "normal")


def test_g_ols_printed_digits_are_documentation_only():
    """The contract's printed G-OLS digits agree with the oracle at their printed precision (documentation,
    contract §13.4); the assertions of record are against the oracle recomputation above."""
    res = ols(Y, X)
    assert_close(res.params, [0.979746824414, 0.534002410530, -0.300818162052], atol=1e-12)
    assert_close(res.r2, 0.571132672086, atol=1e-12)
    assert_close(res.bse, [0.149795961660, 0.125874266874, 0.104285436183], atol=1e-12)


def test_classical_pvalues_use_t_with_df_resid_and_robust_use_normal():
    res = ols(Y, X)
    assert_close(res.pvalues, 2.0 * stats.t.sf(np.abs(res.tvalues), 17), rtol=1e-12)
    hc = ols(Y, X, cov="HC0")
    assert_close(hc.pvalues, 2.0 * stats.norm.sf(np.abs(hc.tvalues)), rtol=1e-12)
    # explicit use_t overrides both ways
    hc_t = ols(Y, X, cov="HC0", use_t=True)
    assert hc_t.pvalue_dist == "t"
    assert_close(hc_t.pvalues, 2.0 * stats.t.sf(np.abs(hc.tvalues), 17), rtol=1e-12)
    cl_n = ols(Y, X, use_t=False)
    assert cl_n.pvalue_dist == "normal"
    assert_close(cl_n.pvalues, 2.0 * stats.norm.sf(np.abs(res.tvalues)), rtol=1e-12)


def test_hc1_is_n_over_n_minus_k_times_hc0():
    h0, h1 = ols(Y, X, cov="HC0"), ols(Y, X, cov="HC1")
    assert_close(h1.cov, h0.cov * 20.0 / 17.0, **_covtol(h1.cov))


def test_add_constant_and_default_names():
    res = ols(Y, X[:, 1:], add_constant=True)
    ref = ols(Y, X)
    assert res.names == ("const", "x0", "x1")
    assert ref.names == ("x0", "x1", "x2")
    assert_close(res.params, ref.params, rtol=1e-13)
    assert_close(res.bse, ref.bse, rtol=1e-13)
    named = ols(Y, X[:, 1:], add_constant=True, names=["t_over_10", "cos_t"])
    assert named.names == ("const", "t_over_10", "cos_t")
    one = ols(Y, X[:, 1])          # a 1-D X is one column (no intercept)
    assert one.k == 1 and one.names == ("x0",)


def test_uncentred_r2_without_a_constant_column():
    """R² is centred when X holds a constant column and uncentred otherwise (statsmodels' rule; the
    oracle's ``has_constant``); adjusted R² uses (n − k_const)/(n − k)."""
    res = ols(Y, X[:, 1:])
    o = econ.ols_loop(Y, X[:, 1:])
    assert_close(res.r2, o["r2"], rtol=1e-12)
    assert_close(res.r2_adj, o["r2_adj"], rtol=1e-12)
    assert_close(res.r2, 1.0 - res.ssr / float(Y @ Y), rtol=1e-13)
    assert res.diagnostics["r2_kind"] == "uncentred"
    assert ols(Y, X).diagnostics["r2_kind"] == "centred"


def test_result_object_contract():
    res = ols(Y, X)
    assert isinstance(res, OLSResult)
    params = dataclasses.fields(OLSResult)
    assert {f.name for f in params} >= {
        "params", "bse", "cov", "tvalues", "pvalues", "pvalue_dist", "resid", "fitted", "r2", "r2_adj",
        "ssr", "nobs", "k", "df_resid", "cov_type", "lags", "kernel", "small_sample", "n_groups", "names",
        "measure", "units", "diagnostics"}
    assert OLSResult.__dataclass_params__.frozen and not OLSResult.__dataclass_params__.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.r2 = 0.0
    for name in ("params", "bse", "cov", "tvalues", "pvalues", "resid", "fitted", "y", "X"):
        arr = getattr(res, name)
        assert isinstance(arr, np.ndarray) and not arr.flags.writeable, name
    for name in ("r2", "r2_adj", "ssr"):
        assert type(getattr(res, name)) is float, name
    for name in ("nobs", "k", "df_resid"):
        assert type(getattr(res, name)) is int, name
    assert type(res.small_sample) is bool
    assert res.measure == "P"
    with pytest.raises(TypeError):
        res.units["params"] = "x"
    with pytest.raises(TypeError):
        res.diagnostics["rank"] = 0
    for name in _NUMERIC_FIELDS:
        assert name in res.units, name
    assert res.diagnostics["rank"] == 3
    assert res.diagnostics["n_dropped"] == 0
    assert res.diagnostics["dropped_rows"].size == 0
    # raw condition number of the design: sqrt(lmax / lmin) of X'X (oracle, eigenvalue route)
    assert_close(res.diagnostics["condition"], econ.condition_number(X)["raw"], rtol=1e-12)
    # the design and response the fit used are stored (read-only copies)
    assert_close(res.X, X, rtol=1e-15)
    assert_close(res.y, Y, rtol=1e-15)


def test_inputs_are_copied_not_aliased():
    y, Xc = Y.copy(), X.copy()
    res = ols(y, Xc)
    y[:] = 0.0
    Xc[:] = 0.0
    assert_close(res.y, Y, rtol=1e-15)
    assert_close(res.X, X, rtol=1e-15)


def test_rank_deficiency_names_the_zero_column_gv12():
    """ERRATA GV-12: in a constant-σ BS world the ν·Δσ regressor is identically zero; the fit refuses the
    design and names that column (EC2: trailing pivots of a pivoted QR beyond the numerical rank)."""
    Xz = np.column_stack([X, np.zeros(20)])
    with pytest.raises(ValueError, match=r"X.*nu_dsigma") as ei:
        ols(Y, Xz, names=["const", "delta_dS", "gamma_dS2", "nu_dsigma"])
    assert "rank" in str(ei.value)


def test_rank_deficiency_names_one_of_a_duplicated_pair():
    Xd = np.column_stack([X, X[:, 1]])
    with pytest.raises(ValueError) as ei:
        ols(Y, Xd, names=["const", "a", "b", "a_copy"])
    msg = str(ei.value)
    assert ("'a'" in msg) or ("'a_copy'" in msg)
    assert "'b'" not in msg and "'const'" not in msg
    # a second intercept from add_constant is a duplicated (constant) column
    with pytest.raises(ValueError, match="rank"):
        ols(Y, X, add_constant=True)


def test_rank_detection_is_scale_invariant():
    """Columns are equilibrated before the rank decision: a legitimate column on a tiny scale is kept."""
    Xs = X * np.array([1.0, 1e-9, 1e7])
    res = ols(Y, Xs)
    assert_close(res.params, ols(Y, X).params / np.array([1.0, 1e-9, 1e7]), rtol=1e-9)


def test_perfect_fit_is_warning_free():
    """A noiseless fit has ssr ≈ 0; the t statistics may be ±inf but no RuntimeWarning escapes."""
    y = X @ np.array([1.0, 0.5, -0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ols(y, X)
    assert_close(res.params, [1.0, 0.5, -0.3], rtol=1e-12, atol=1e-13)
    assert res.ssr < 1e-25


def test_constant_y_gives_nan_r2_without_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ols(np.full(20, 2.5), X)
    assert math.isnan(res.r2) and math.isnan(res.r2_adj)
    assert res.diagnostics["r2_undefined"] is True


def test_measure_labels_and_series_inheritance():
    from dlab.data import PriceSeries, ReturnSeries

    dates = np.datetime64("2026-01-01") + np.arange(20)
    assert ols(Y, X, measure="Q").measure == "Q"
    assert ols(Y, X, measure="traded").measure == "P"          # inference on observed data is P (EC8)
    rs = ReturnSeries(dates, Y / 100.0)
    assert ols(rs, X).measure == "P"
    qs = ReturnSeries(dates, Y / 100.0, measure="Q")
    assert ols(qs, X).measure == "Q"                             # inherited from the series
    ps = PriceSeries(dates, 100.0 + Y)
    assert ols(ps, X).measure == "P"                             # "traded" -> "P"
    assert_close(ols(ps, X).params[1:], ols(100.0 + Y, X).params[1:], rtol=1e-12)
    with pytest.raises(ValueError, match="measure"):
        ols(qs, X, measure="Q-model:heston")
    with pytest.raises(ValueError, match="measure"):
        ols(Y, X, measure="not-a-label")
