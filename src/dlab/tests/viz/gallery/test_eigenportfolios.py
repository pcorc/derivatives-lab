"""Tests of the eigenportfolio-weights gallery chart (M03 chart 14).

Goldens are independent: numpy.linalg.eigh of numpy.corrcoef of the simulated panel, sign-aligned, scaled by
1/sigma_i (ddof 1) as statarb.factors defines the Avellaneda-Lee weights.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.eigenportfolios import GlEigenportfoliosData, gl_eigenportfolios_data, plot_gl_eigenportfolios


def _independent(R: np.ndarray):
    C = np.corrcoef(R, rowvar=False)
    lam, V = np.linalg.eigh(C)
    order = np.argsort(lam)[::-1]
    return lam[order], V[:, order], R.std(axis=0, ddof=1)


def _align(V: np.ndarray) -> np.ndarray:
    """Independent sign alignment: each column flipped so its entries sum to > 0 (the documented library rule,
    applied here without using any output of the code under test). The sums must be clearly non-zero for the
    rule to be well defined."""
    s = V.sum(axis=0)
    assert np.all(np.abs(s) > 1e-6), "sign rule ill-defined for this seed (column sum near 0)"
    return V * np.where(s < 0.0, -1.0, 1.0)


@pytest.mark.parametrize("seed", [7, 11])
def test_weights_are_scaled_correlation_eigenvectors(seed):
    d = gl_eigenportfolios_data(seed=seed)
    lam, V, sd = _independent(d.returns)
    Vk = _align(V[:, : d.k])
    assert_close(d.vectors, Vk, atol=1e-9, label="eigenvectors")
    assert_close(d.sd, sd, rtol=1e-12, label="sd")
    assert_close(d.weights, Vk / sd[:, None], rtol=1e-8, atol=1e-8, label="AL weights v/sigma")
    assert_close(d.eigenvalues, lam[: d.eigenvalues.size], atol=1e-10, label="eigenvalues")


def test_eigenvector_preset_weights_equal_vectors():
    d = gl_eigenportfolios_data(weights="eigenvector")
    lam, V, _ = _independent(d.returns)
    assert_close(d.weights, _align(V[:, : d.k]), atol=1e-9)
    assert "dimensionless" in d.units["weights"]


def test_explained_shares():
    d = gl_eigenportfolios_data()
    lam, _, _ = _independent(d.returns)
    assert_close(d.share, lam / lam.sum(), atol=1e-12)
    assert_close(d.share, lam / d.n_assets, atol=1e-10)  # trace of a correlation matrix = N
    assert d.cum_share[-1] <= 1.0 + 1e-12
    assert d.cum_share[d.k - 1] < 1.0
    assert np.all(np.diff(d.cum_share) >= -1e-15)
    # three planted factors dominate: top-3 share well above the 3/N of an uncorrelated panel
    assert d.cum_share[2] > 3.0 / d.n_assets + 0.2


def test_labels_and_units():
    d = gl_eigenportfolios_data()
    assert isinstance(d, GlEigenportfoliosData)
    assert d.measure == "P"
    for name in ("weights", "vectors", "sd", "eigenvalues", "share", "cum_share", "returns", "k", "factor_vol"):
        assert d.units[name]
    assert d.weights.shape == (d.n_assets, d.k)
    assert not d.weights.flags.writeable
    # library sign rule: each eigenvector sums to > 0
    assert np.all(d.vectors.sum(axis=0) > 0.0)


def test_seed_reproducible():
    a = gl_eigenportfolios_data(seed=3)
    b = gl_eigenportfolios_data(seed=3)
    c = gl_eigenportfolios_data(seed=4)
    assert_close(a.weights, b.weights, atol=1e-15)
    assert not np.allclose(a.returns, c.returns)
    g = gl_eigenportfolios_data(seed=np.random.default_rng(5))
    h = gl_eigenportfolios_data(seed=np.random.default_rng(5))
    assert_close(g.returns, h.returns, atol=1e-15)


@pytest.mark.parametrize("kwargs", [
    {"k": 0}, {"k": 13}, {"n_assets": 1}, {"n_obs": 2}, {"n_planted": 0}, {"factor_vol": 0.0},
    {"idio_vol": -0.01}, {"idio_vol": float("nan")}, {"weights": "bogus"}, {"k": 2.0}, {"n_assets": True},
])
def test_invalid_input_raises(kwargs):
    with pytest.raises(ValueError):
        gl_eigenportfolios_data(**kwargs)


def test_k_capped_when_short_panel():
    d = gl_eigenportfolios_data(n_assets=8, n_obs=5, k=4)
    assert d.weights.shape == (8, 4)
    assert d.cum_share[-1] <= 1.0 + 1e-12
    with pytest.raises(ValueError):
        gl_eigenportfolios_data(n_assets=8, n_obs=5, k=5)


def test_render():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_eigenportfolios(gl_eigenportfolios_data())
    try:
        axes = fig.get_axes()
        assert len(axes) == 4
        for ax in axes:
            assert ax.get_xlabel() and ax.get_ylabel() and ax.get_title()
    finally:
        plt.close(fig)
