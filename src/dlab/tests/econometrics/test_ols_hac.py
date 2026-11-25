"""``ols(cov="HAC")``: Newey-West with the Bartlett and uniform kernels, the lag rules, the overlap rule and
the ``small_sample`` factor (Phase 6 contract §0.3 EC3, EC4, §2.1, §2.4; gate G1a).

Equations: V_HAC = (X'X)⁻¹ · n·Ω̂(x_t e_t) · (X'X)⁻¹ with Ω̂ the long-run covariance of the scores (not
demeaned; Γ_l divided by n), times n/(n − k) iff ``small_sample``; ``lags=None`` → NW (1994)
⌊4(n/100)^{2/9}⌋; ``overlap=h`` → L = max(L, h − 1).

Goldens: G-OLS NW L 1 / 2 / 3, L 2 small-sample (contract §2.4), recomputed in each test with the loop-form
oracle ``_p6_oracle.econ.ols_loop`` (an O(n²) double loop for the HAC meat), rtol 1e-12; identities NW(L = 0)
= HC0 and uniform = Bartlett at L = 0, rtol 1e-14. The uniform kernel can give a negative variance (G-OLS at
L 2: two coefficients): those SEs are NaN with a diagnostic, never floored, and no RuntimeWarning (EC4).

Sources: Phase 6 contract §0.3 EC3, EC4, §2.1, §2.4; SPEC_GREEKS §3.7 (Newey-West with the
overlapping-observation correction); catalog GV.C09; Newey and West (1987, 1994).
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest
from scipy import stats

from dlab.econometrics.covariance import nw_lags
from dlab.econometrics.regression import ols
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

FIX = econ.fixture_ols()
Y, X = FIX["y"], FIX["X"]


def _covtol(c: np.ndarray, rtol: float = 1e-12) -> dict:
    return {"rtol": rtol, "atol": rtol * 1e-2 * float(np.max(np.abs(c)))}


@pytest.mark.parametrize("L", [1, 2, 3])
def test_g_ols_newey_west_bartlett(L):
    res = ols(Y, X, cov="HAC", lags=L)
    o = econ.ols_loop(Y, X, cov="HAC", lags=L)
    assert_close(res.bse, o["bse"], rtol=1e-12, label=f"NW{L} bse")
    assert_close(res.cov, o["cov"], **_covtol(o["cov"]), label=f"NW{L} cov")
    assert_close(res.tvalues, o["tvalues"], rtol=1e-12)
    assert_close(res.pvalues, o["pvalues"], rtol=1e-10)
    assert res.pvalue_dist == "normal"
    assert res.lags == L and res.kernel == "bartlett" and res.small_sample is False
    assert res.diagnostics["lag_rule"] == "given"


def test_g_ols_newey_west_small_sample():
    res = ols(Y, X, cov="HAC", lags=2, small_sample=True)
    o = econ.ols_loop(Y, X, cov="HAC", lags=2, small_sample=True)
    assert_close(res.bse, o["bse"], rtol=1e-12)
    assert res.small_sample is True
    plain = ols(Y, X, cov="HAC", lags=2)
    assert_close(res.cov, plain.cov * 20.0 / 17.0, **_covtol(res.cov))
    assert_close(res.diagnostics["small_sample_factor"], 20.0 / 17.0, rtol=1e-15)


def test_nw_lag_zero_is_hc0_and_kernels_agree_at_lag_zero():
    hc0 = ols(Y, X, cov="HC0")
    nw0 = ols(Y, X, cov="HAC", lags=0)
    un0 = ols(Y, X, cov="HAC", lags=0, kernel="uniform")
    assert_close(nw0.cov, hc0.cov, **_covtol(hc0.cov, 1e-14))
    assert_close(un0.cov, nw0.cov, **_covtol(nw0.cov, 1e-14))


def test_default_lag_rule_is_newey_west_1994():
    res = ols(Y, X, cov="HAC")
    assert res.lags == nw_lags(20, "nw1994") == 2
    assert res.diagnostics["lag_rule"] == "nw1994"
    assert_close(res.bse, econ.ols_loop(Y, X, cov="HAC", lags=2)["bse"], rtol=1e-12)


def test_overlap_raises_the_lag_to_h_minus_one():
    """Contract §2.4 'overlap': overlap=5, lags None at n 20 → L = max(2, 4) = 4, recorded."""
    res = ols(Y, X, cov="HAC", overlap=5)
    assert res.lags == 4
    assert res.diagnostics["overlap"] == 5
    assert_close(res.bse, econ.ols_loop(Y, X, cov="HAC", overlap=5)["bse"], rtol=1e-12)
    keep = ols(Y, X, cov="HAC", lags=3, overlap=2)      # max(3, 1) = 3
    assert keep.lags == 3
    one = ols(Y, X, cov="HAC", overlap=1)               # h = 1: no overlap, NW94 lag kept
    assert one.lags == 2


@pytest.mark.parametrize("L", [1, 2, 3])
def test_uniform_kernel_matches_the_oracle_and_reports_negative_variances(L):
    o = econ.ols_loop(Y, X, cov="HAC", lags=L, kernel="uniform")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = ols(Y, X, cov="HAC", lags=L, kernel="uniform")
    assert res.kernel == "uniform"
    bad = np.diag(o["cov"]) < 0.0
    assert np.array_equal(np.isnan(res.bse), bad)
    assert np.array_equal(np.isnan(res.tvalues), bad)
    assert np.array_equal(np.isnan(res.pvalues), bad)
    assert_close(res.cov, o["cov"], **_covtol(o["cov"]))      # the matrix is reported, never floored
    if (~bad).any():
        assert_close(res.bse[~bad], o["bse"][~bad], rtol=1e-12)
    neg = tuple(n for n, b in zip(res.names, bad) if b)
    assert res.diagnostics["negative_variance"] == neg


def test_uniform_lag_two_on_g_ols_has_two_negative_variances():
    """The oracle hand-off (G0-econ): the uniform-kernel HAC on G-OLS at L 2 has two negative variances."""
    res = ols(Y, X, cov="HAC", lags=2, kernel="uniform")
    assert res.diagnostics["negative_variance"] == ("x0", "x1")
    assert np.isfinite(res.bse[2])


def test_use_t_with_hac():
    res = ols(Y, X, cov="HAC", lags=2, use_t=True)
    assert res.pvalue_dist == "t"
    assert_close(res.pvalues, 2.0 * stats.t.sf(np.abs(res.tvalues), 17), rtol=1e-12)


def test_hac_on_a_larger_random_design():
    """n 300, k 4, AR(1) errors: library vs the loop oracle at the default lag (NW94 → 5) and at L 12."""
    rng = np.random.default_rng(20261124)
    n = 300
    Xr = np.column_stack([np.ones(n), rng.standard_normal((n, 3))])
    e = np.zeros(n)
    z = rng.standard_normal(n)
    for t in range(1, n):
        e[t] = 0.6 * e[t - 1] + z[t]
    yr = Xr @ np.array([0.1, 1.0, -0.5, 0.25]) + e
    for L in (None, 12):
        res = ols(yr, Xr, cov="HAC", lags=L)
        o = econ.ols_matrix(yr, Xr, cov="HAC", lags=L)
        assert_close(res.bse, o["bse"], rtol=1e-12, label=f"L={L}")
    assert ols(yr, Xr, cov="HAC").lags == nw_lags(300) == 5


@pytest.mark.parametrize("kw, arg", [
    ({"cov": "classical", "lags": 2}, "lags"),
    ({"cov": "HC0", "overlap": 3}, "overlap"),
    ({"cov": "HC1", "kernel": "uniform"}, "kernel"),
    ({"cov": "HAC", "kernel": "parzen"}, "kernel"),
    ({"cov": "HAC", "lags": -1}, "lags"),
    ({"cov": "HAC", "lags": 20}, "lags"),
    ({"cov": "HAC", "lags": True}, "lags"),
    ({"cov": "HAC", "lags": 2.0}, "lags"),
    ({"cov": "HAC", "overlap": 0}, "overlap"),
    ({"cov": "HAC", "overlap": 21}, "overlap"),
    ({"cov": "HC0", "small_sample": True}, "small_sample"),
    ({"cov": "NW"}, "cov"),
])
def test_hac_argument_refusals(kw, arg):
    with pytest.raises(ValueError, match=rf"\b{arg}\b"):
        ols(Y, X, **kw)


def test_explicit_small_sample_false_is_accepted_where_no_factor_exists():
    res = ols(Y, X, cov="HC0", small_sample=False)
    assert res.small_sample is False
