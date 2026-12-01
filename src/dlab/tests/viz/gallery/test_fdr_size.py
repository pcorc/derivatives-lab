"""Tests of the M03 gallery chart ``fdr_size`` (BH discoveries and the size of the OLS slope t-test)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import stats

from dlab.tests._helpers import assert_close, assert_mc_within, independent_seeds
from dlab.viz._gallery.fdr_size import GlFdrSizeData, gl_fdr_size_data, plot_gl_fdr_size


def _bh_independent(p: np.ndarray, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Benjamini-Hochberg (1995) written from the paper: reject H_(1..k), k = max{i : p_(i) <= i q / m};
    adjusted p_(i) = min_{j >= i} min(1, m p_(j) / j), by explicit loops."""
    m = p.size
    idx = sorted(range(m), key=lambda i: (p[i], i))
    k = 0
    for i in range(1, m + 1):
        if p[idx[i - 1]] <= i * q / m:
            k = i
    reject = np.zeros(m, dtype=bool)
    for i in range(k):
        reject[idx[i]] = True
    adj = np.empty(m)
    for pos in range(m):
        adj[idx[pos]] = min(min(1.0, m * p[idx[j]] / (j + 1)) for j in range(pos, m))
    return reject, adj


@pytest.fixture(scope="module")
def default() -> GlFdrSizeData:
    return gl_fdr_size_data()


def test_bh_discoveries_match_independent_implementation(default):
    d = default
    reject, adj = _bh_independent(np.asarray(d.p_values), d.alpha)
    assert np.array_equal(d.reject, reject)
    assert_close(d.adjusted, adj, atol=1e-14, rtol=1e-12, label="BH adjusted p")
    assert d.n_discoveries == int(reject.sum())
    assert d.n_false_discoveries == int(np.sum(reject & ~d.is_alt))
    # sorted view is consistent with the input-order view
    assert np.all(np.diff(d.p_sorted) >= 0.0)
    assert_close(np.sort(d.p_values), d.p_sorted, atol=1e-15, label="sorted p")
    assert_close(d.bh_line, d.alpha * np.arange(1, d.m + 1) / d.m, atol=1e-15, label="BH line")
    assert int(d.reject_sorted.sum()) == d.n_discoveries
    # step-up: discoveries are exactly the k smallest p-values
    k = d.n_discoveries
    assert d.reject_sorted[:k].all() and not d.reject_sorted[k:].any()


@pytest.mark.parametrize("q", [0.05, 0.2])
def test_bh_at_other_levels_and_family_counts(q):
    d = gl_fdr_size_data(alpha=q, n_rep=10, seed=3)
    p = np.asarray(d.p_values)
    reject, _ = _bh_independent(p, q)
    assert np.array_equal(d.reject, reject)
    # Bonferroni count p <= q/m (independent); Holm lies between Bonferroni and BH
    assert d.n_bonferroni == int(np.sum(p <= q / d.m))
    assert d.n_bonferroni <= d.n_holm <= d.n_discoveries


def test_size_within_binomial_band_under_null():
    levels = None
    for g in independent_seeds(2):
        d = gl_fdr_size_data(n_rep=1000, seed=g)
        levels = d.levels
        # closed-form binomial SE of a rejection rate at level a
        se = np.sqrt(levels * (1.0 - levels) / d.n_rep)
        assert_close(d.size_se, se, rtol=1e-12, label="binomial SE")
        assert_mc_within(d.size, se, levels, n_tests=2 * levels.size, alpha=0.01, label="empirical size")
    assert levels is not None


def test_null_pvalues_uniform_ks():
    """With m_alt = 0 every family p-value is null: a KS test against U(0, 1) does not reject at 0.001."""
    d = gl_fdr_size_data(m=200, m_alt=0, n_rep=10, seed=11)
    assert stats.kstest(np.asarray(d.p_values), "uniform").pvalue > 1e-3
    assert not d.is_alt.any() and d.n_false_discoveries == d.n_discoveries


def test_strong_effect_is_discovered():
    d = gl_fdr_size_data(effect=12.0, n_rep=10, seed=5)
    assert d.reject[d.is_alt].all()


def test_seed_reproducible_and_labels(default):
    d2 = gl_fdr_size_data()
    assert_close(d2.p_values, default.p_values, atol=1e-15, label="p reproducible")
    assert_close(d2.size, default.size, atol=1e-15, label="size reproducible")
    d3 = gl_fdr_size_data(seed=1)
    assert not np.allclose(d3.p_values, default.p_values)
    assert default.measure == "P"
    for name in ("p_values", "adjusted", "p_sorted", "bh_line", "levels", "size", "size_se", "alpha", "m", "n_rep"):
        assert default.units[name]
    assert not default.p_values.flags.writeable and not default.reject.flags.writeable
    assert default.caption


@pytest.mark.parametrize("kw", [
    {"m": 0}, {"m": 2.5}, {"m_alt": 41}, {"m_alt": -1}, {"n_obs": 3}, {"n_rep": 5}, {"alpha": 0.0}, {"alpha": 1.0},
    {"alpha": True}, {"effect": float("nan")}, {"effect": "big"}, {"seed": -1}, {"m": True},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_fdr_size_data(**kw)


def test_render(default):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_fdr_size(default)
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
    finally:
        plt.close(fig)
