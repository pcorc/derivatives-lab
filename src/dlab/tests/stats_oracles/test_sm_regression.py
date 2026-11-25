"""statsmodels cross-check of ``dlab.econometrics.regression.ols`` (``[stats]`` extra; contract §1.1, §2.4,
§13.4; gate G1a).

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

Sources: Phase 6 contract §0.1 D2, §1.1, §2.4 ("[stats] oracle" row), §13.4.
"""
from __future__ import annotations

import warnings

import numpy as np
import pytest

sm = pytest.importorskip("statsmodels.api")

from dlab.econometrics.regression import ols  # noqa: E402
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
