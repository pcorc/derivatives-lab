"""dlab.analytics.risk: historical, parametric and Cornish-Fisher VaR / ES, bands, stress summary (M02 WP3).

Goldens: closed forms (normal; Student-t) and the independent M02 oracle; the historical estimator is the
library's ``exposure.p_scenarios.var_es`` and is checked for delegation, not re-derived.

Sources: docs/conventions.md sections 13 (VR6) and 14; docs/milestones/M02_visualization/PLAN.md WP3.
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats as sps

from dlab.analytics import risk as K
from dlab.exposure.p_scenarios import var_es
from dlab.tests import _m02_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds

ALPHA = (0.01, 0.025, 0.05)


def _exact_sample(mu, sigma, n=5000, seed=1):
    """A sample whose mean and sample standard deviation (n - 1) are exactly mu and sigma."""
    z = np.random.default_rng(seed).standard_normal(n)
    z = (z - z.mean()) / z.std(ddof=1)
    return mu + sigma * z


def test_parametric_normal_equals_the_closed_form_at_the_sample_moments():
    x = _exact_sample(0.002, 0.015)
    r = K.parametric_var_es(x, alpha=ALPHA, method="normal")
    for i, a in enumerate(ALPHA):
        v, e = O.normal_var_es(0.002, 0.015, a)
        assert_close([r.var[i], r.es[i]], [v, e], rtol=1e-12)
    assert r.method == "normal" and r.measure == "P" and r.n == 5000


def test_normal_var_band_is_the_delta_method():
    x = _exact_sample(0.0, 1.0, n=400)
    r = K.parametric_var_es(x, alpha=(0.05,), method="normal", ci_level=0.9)
    z, q = sps.norm.ppf(0.05), sps.norm.ppf(0.95)
    se = math.sqrt(1 / 400 + z * z / (2 * 399))
    assert_close(r.var_ci[0], [r.var[0] - q * se, r.var[0] + q * se], rtol=1e-12)


def test_cornish_fisher_matches_the_oracle_including_the_tail_integral():
    x = np.random.default_rng(7).standard_t(6, size=3000) * 0.01 + 0.0005
    r = K.parametric_var_es(x, alpha=ALPHA, method="cornish-fisher", n_boot=200, seed=11)
    mu, sd = x.mean(), x.std(ddof=1)
    s, k = sps.skew(x, bias=True), sps.kurtosis(x, bias=True)
    for i, a in enumerate(ALPHA):
        v, e = O.cornish_fisher_var_es(mu, sd, s, k, a)
        assert_close([r.var[i], r.es[i]], [v, e], rtol=1e-6)
    assert all(lo <= v <= hi for (lo, hi), v in zip(r.var_ci, r.var))
    assert r.diagnostics["ci_method"] == "bootstrap" and r.diagnostics["n_boot"] == 200


def test_bootstrap_band_is_reproducible_by_seed():
    x = np.random.default_rng(2).standard_normal(500)
    a = K.parametric_var_es(x, alpha=(0.05,), method="cornish-fisher", n_boot=100, seed=5)
    b = K.parametric_var_es(x, alpha=(0.05,), method="cornish-fisher", n_boot=100, seed=5)
    c = K.parametric_var_es(x, alpha=(0.05,), method="cornish-fisher", n_boot=100, seed=6)
    assert np.array_equal(a.var_ci, b.var_ci) and not np.array_equal(a.var_ci, c.var_ci)


def test_historical_delegates_to_var_es():
    x = np.random.default_rng(4).standard_normal(2000)
    r = K.historical_var_es(x, alpha=ALPHA)
    ref = var_es(x, alpha=ALPHA)
    for i, a in enumerate(ALPHA):
        assert_close([r.var[i], r.es[i]], [ref["var"][a], ref["es"][a]], rtol=1e-15)
        assert_close(r.var_ci[i], ref["var_ci"][a], rtol=1e-15)
    assert r.method == "historical" and r.ci_level == ref["ci_level"]


def test_historical_student_t_converges_to_the_closed_form():
    rngs = independent_seeds(2)
    nu, n = 5.0, 200_000
    for rng, a in zip(rngs, (0.01, 0.025)):
        x = rng.standard_t(nu, size=n)
        r = K.historical_var_es(x, alpha=(a,))
        v, e = O.student_t_var_es(nu, a)
        lo, hi = r.var_ci[0]
        assert lo <= v <= hi
        assert_mc_within(r.es[0], r.diagnostics["es_se"][0], e, n_tests=2)


def test_alpha_and_inputs_follow_the_var_es_conventions():
    x = np.random.default_rng(1).standard_normal(100)
    for bad in (0.0, 0.5, 0.95, -0.01):
        with pytest.raises(ValueError, match="alpha"):
            K.parametric_var_es(x, alpha=(bad,))
    with pytest.raises(ValueError, match="pnl"):
        K.parametric_var_es([1.0, float("inf"), 2.0])
    with pytest.raises(ValueError, match="method"):
        K.parametric_var_es(x, method="garch")
    with pytest.raises(ValueError, match="ci_level"):
        K.parametric_var_es(x, ci_level=1.0)


def test_stress_summary_of_a_grid_keeps_its_labels_and_finds_the_extremes():
    pnl = np.array([[1.0, -2.0, 0.5], [-7.0, float("nan"), 3.0]])
    grid = SimpleNamespace(pnl=pnl, spot_shocks=np.array([-0.1, 0.1]), vol_shocks=np.array([-0.05, 0.0, 0.05]),
                           base_value=100.0, measures=("Q-model:bsm",), taylor=None)
    s = K.stress_summary(grid)
    assert (s.worst_pnl, s.worst_spot_shock, s.worst_vol_shock) == (-7.0, 0.1, -0.05)
    assert (s.best_pnl, s.best_spot_shock, s.best_vol_shock) == (3.0, 0.1, 0.05)
    assert (s.n_cells, s.n_invalid) == (6, 1) and s.measures == ("Q-model:bsm",)


def test_stress_summary_of_a_real_revaluation_grid():
    from dlab.exposure import revalue_grid  # noqa: PLC0415
    from dlab.tests._p3_books import book_a, snapshot_a  # noqa: PLC0415 - Phase 3 fixture book
    book, snap = book_a(), snapshot_a()
    grid = revalue_grid(book, snap, spot_shocks=[-0.1, 0.0, 0.1], vol_shocks=[-0.02, 0.0, 0.02])
    s = K.stress_summary(grid)
    flat = np.asarray(grid.pnl).ravel()
    assert s.worst_pnl == np.nanmin(flat) and s.best_pnl == np.nanmax(flat)
    assert s.measures == tuple(grid.measures)
