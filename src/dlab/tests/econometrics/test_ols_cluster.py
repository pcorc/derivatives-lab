"""``ols(cov="cluster")``: CR1 by default, CR0 with ``small_sample=False`` (Phase 6 contract §0.3 EC3, §2.1,
§2.4; gate G1a).

Equations: V_CR1 = G/(G − 1)·(n − 1)/(n − k)·(X'X)⁻¹[Σ_g X_g'e_g e_g'X_g](X'X)⁻¹ (statsmodels
``use_correction=True``); the factor is dropped (CR0) when ``small_sample=False`` is explicit.

Goldens: G-OLS cluster (5 groups of 4 consecutive observations), CR0 and CR1, recomputed with the loop
oracle ``_p6_oracle.econ.ols_loop`` (within-cluster double loop), rtol 1e-12. Identities: singleton clusters
with CR0 equal HC0 (rtol 1e-14); the SEs do not depend on the group labels or the row order.

Sources: Phase 6 contract §0.3 EC3, §2.1, §2.4; SPEC_GREEKS §3.7 ("clustered by date for panels");
catalog GV.C09; Cameron, Gelbach and Miller (2011) CR1.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.econometrics.regression import ols
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import econ

FIX = econ.fixture_ols()
Y, X, G = FIX["y"], FIX["X"], FIX["groups"]


def _covtol(c: np.ndarray, rtol: float = 1e-12) -> dict:
    return {"rtol": rtol, "atol": rtol * 1e-2 * float(np.max(np.abs(c)))}


def test_g_ols_cr1_is_the_default():
    res = ols(Y, X, cov="cluster", groups=G)
    o = econ.ols_loop(Y, X, cov="cluster", groups=G)
    assert_close(res.bse, o["bse"], rtol=1e-12)
    assert_close(res.cov, o["cov"], **_covtol(o["cov"]))
    assert_close(res.pvalues, o["pvalues"], rtol=1e-10)
    assert res.small_sample is True and res.n_groups == 5 and res.pvalue_dist == "normal"
    assert_close(res.diagnostics["small_sample_factor"], 5.0 / 4.0 * 19.0 / 17.0, rtol=1e-15)


def test_g_ols_cr0_with_explicit_false():
    res = ols(Y, X, cov="cluster", groups=G, small_sample=False)
    o = econ.ols_loop(Y, X, cov="cluster", groups=G, small_sample=False)
    assert_close(res.bse, o["bse"], rtol=1e-12)
    assert res.small_sample is False
    cr1 = ols(Y, X, cov="cluster", groups=G)
    assert_close(cr1.cov, res.cov * (5.0 / 4.0) * (19.0 / 17.0), **_covtol(cr1.cov))


def test_printed_cluster_digits_are_documentation_only():
    res = ols(Y, X, cov="cluster", groups=G)
    assert_close(res.bse, [0.077828674054, 0.071821537429, 0.051799330060], atol=1e-12)


def test_singleton_clusters_with_cr0_equal_hc0():
    res = ols(Y, X, cov="cluster", groups=np.arange(20), small_sample=False)
    hc0 = ols(Y, X, cov="HC0")
    assert_close(res.cov, hc0.cov, **_covtol(hc0.cov, 1e-14))
    assert res.n_groups == 20


def test_labels_and_row_order_do_not_matter():
    ref = ols(Y, X, cov="cluster", groups=G)
    labels = np.array(["mon", "tue", "wed", "thu", "fri"])[G]
    by_str = ols(Y, X, cov="cluster", groups=labels)
    assert_close(by_str.bse, ref.bse, rtol=1e-13)
    perm = np.random.default_rng(3).permutation(20)
    shuffled = ols(Y[perm], X[perm], cov="cluster", groups=G[perm])
    assert_close(shuffled.bse, ref.bse, rtol=1e-12)
    assert_close(shuffled.params, ref.params, rtol=1e-12)


def test_cluster_on_a_random_panel_matches_the_matrix_oracle():
    rng = np.random.default_rng(20261125)
    n, g = 240, 12
    groups = rng.integers(0, g, n)
    Xr = np.column_stack([np.ones(n), rng.standard_normal((n, 2))])
    u = rng.standard_normal(g)[groups] + rng.standard_normal(n)
    yr = Xr @ np.array([0.5, 1.0, -2.0]) + u
    for ss in (None, False):
        res = ols(yr, Xr, cov="cluster", groups=groups, small_sample=ss)
        o = econ.ols_matrix(yr, Xr, cov="cluster", groups=groups, small_sample=ss)
        assert_close(res.bse, o["bse"], rtol=1e-12, label=f"small_sample={ss}")


@pytest.mark.parametrize("kw", [
    {"cov": "cluster"},                                   # groups missing
    {"cov": "cluster", "groups": np.zeros(20)},           # G = 1
    {"cov": "cluster", "groups": np.arange(19)},          # wrong length
    {"cov": "cluster", "groups": np.arange(40).reshape(20, 2)},
    {"cov": "HC0", "groups": G},                          # groups ignored by a non-cluster cov
    {"cov": "cluster", "groups": np.where(G == 2, np.nan, G)},
])
def test_group_refusals_name_groups(kw):
    with pytest.raises(ValueError, match="groups"):
        ols(Y, X, **kw)
