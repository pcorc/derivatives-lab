"""Tests for the M03 multistart chart (dlab.viz._gallery.multistart).

Goldens: the CH4 Latin-hypercube draw re-implemented here from numpy (default_rng / spawn / permutation /
random), an independent Hagan (2002) eq. (2.17a) smile for the noise-free quotes, and the generating SABR
parameters for the noise-free fit. Nothing is taken from the code under test.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.multistart import GlMultistartData, gl_multistart_data, plot_gl_multistart

VALID = {"Q", "Q-model-free", "P", "traded"}


@pytest.fixture(scope="module")
def default_data() -> GlMultistartData:
    return gl_multistart_data()


def _hagan(K, F, T, a, b, rho, nu):
    """Hagan et al. (2002) eq. (2.17a), written independently of dlab.vol.sabr."""
    K = np.asarray(K, float)
    fk = (F * K) ** ((1.0 - b) / 2.0)
    lfk = np.log(F / K)
    z = nu / a * fk * lfk
    with np.errstate(invalid="ignore", divide="ignore"):
        xz = np.log((np.sqrt(1.0 - 2.0 * rho * z + z * z) + z - rho) / (1.0 - rho))
        zx = np.where(np.abs(z) < 1e-12, 1.0, z / np.where(xz == 0.0, 1.0, xz))
    den = fk * (1.0 + (1.0 - b) ** 2 / 24.0 * lfk ** 2 + (1.0 - b) ** 4 / 1920.0 * lfk ** 4)
    corr = 1.0 + ((1.0 - b) ** 2 * a * a / (24.0 * fk ** 2) + rho * b * nu * a / (4.0 * fk)
                  + (2.0 - 3.0 * rho * rho) * nu * nu / 24.0) * T
    return a / den * zx * corr


def _lhs_u(seed: int, n: int, d: int) -> np.ndarray:
    """CH4 unit-cube LHS for the single slice: make_rng(seed).spawn(2)[1] seeds fit_smile, whose per-slice
    child is make_rng(that).spawn(1)[0]; perm_j = rng.permutation(n), U = rng.random((n, d))."""
    fit_rng = np.random.default_rng(seed).spawn(2)[1]
    child = fit_rng.spawn(1)[0]
    perms = np.stack([child.permutation(n) for _ in range(d)], axis=1)
    U = child.random((n, d))
    return (perms + U) / n


def test_best_start_is_minimum_objective(default_data):
    d = default_data
    costs = np.where(np.isfinite(d.cost), d.cost, np.inf)
    assert d.best_index == int(np.argmin(costs))
    assert_close(d.best_cost, float(np.min(costs)), rtol=1e-12)
    assert np.all(costs >= d.best_cost * (1.0 - 1e-12))
    # the default seed shows a genuine local minimum: some start ends at least 10x above the best
    assert np.nanmax(d.cost / d.best_cost) > 10.0


def test_starts_layout_and_lhs_strata(default_data):
    d = default_data
    n = d.n_starts
    assert d.kinds == ("seed",) + ("lhs",) * n
    assert d.lhs_u.shape == (n, len(d.param_names)) == (8, 3)
    assert d.param_names == ("alpha", "rho", "nu")
    for j in range(d.lhs_u.shape[1]):
        strata = np.floor(n * d.lhs_u[:, j]).astype(int)
        assert sorted(strata.tolist()) == list(range(n)), f"dimension {j} strata {strata}"


def test_lhs_points_match_independent_ch4_draw(default_data):
    d = default_data
    golden = _lhs_u(3, d.n_starts, 3)
    assert_close(d.lhs_u, golden, atol=1e-9, label="LHS unit-cube points")
    # and in model units, x0 = lb + u (ub - lb) on the LHS rows
    assert_close(d.x0[1:], d.lb + golden * (d.ub - d.lb), atol=1e-8, rtol=1e-9, label="LHS start points")


def test_seed_reproducible_and_seed_sensitive():
    a = gl_multistart_data(n_starts=4, seed=11)
    b = gl_multistart_data(n_starts=4, seed=11)
    c = gl_multistart_data(n_starts=4, seed=12)
    for name in ("x0", "x", "cost", "market_iv"):
        assert_close(getattr(a, name), getattr(b, name), rtol=1e-13, atol=1e-15, label=name)
    assert a.best_index == b.best_index
    assert np.max(np.abs(a.lhs_u - c.lhs_u)) > 1e-3
    assert np.max(np.abs(a.market_iv - c.market_iv)) > 1e-6
    assert a.diagnostics["seed"] == 11


def test_noise_free_quotes_and_fit_recover_truth():
    d = gl_multistart_data(noise_vol_pts=0.0, n_starts=3, seed=0)
    alpha = 0.2 * 100.0 ** 0.5
    assert_close(d.market_iv, _hagan(d.K, 100.0, 0.5, alpha, 0.5, -0.3, 0.6), rtol=1e-10, label="Hagan quotes")
    p = d.best_params
    assert_close([p["alpha"], p["rho"], p["nu"]], [alpha, -0.3, 0.6], rtol=1e-5, atol=1e-6, label="truth")
    assert d.rmse_vol_pts < 1e-4


def test_quote_noise_matches_independent_stream():
    d = gl_multistart_data(n_starts=2, seed=5, noise_vol_pts=0.5)
    eps = np.random.default_rng(5).spawn(2)[0].standard_normal(d.K.size)
    clean = _hagan(d.K, 100.0, 0.5, 0.2 * 10.0, 0.5, -0.3, 0.6)
    assert_close(d.market_iv, clean + 0.005 * eps, rtol=1e-10, atol=1e-12, label="noisy quotes")


def test_measures_units_and_bounds(default_data):
    d = default_data
    for key, labels in d.measures.items():
        for lab in labels:
            assert lab in VALID or lab.startswith("Q-model:") or lab.startswith("P-forecast:")
    assert d.measures["x"] == ("Q-model:sabr",)
    assert d.measures["market_iv"] == ("traded",)
    for name in ("x0", "x", "u", "u0", "lhs_u", "cost", "best_cost", "K", "market_iv", "rmse_vol_pts"):
        assert d.units[name]
    assert np.all(d.lb < d.ub)
    assert np.all(d.u >= -1e-12) and np.all(d.u <= 1.0 + 1e-12)
    assert_close(d.lb[1:], [-0.999, 0.0], atol=1e-12)
    assert_close(d.ub[1:], [0.999, 5.0], atol=1e-12)
    assert not d.x.flags.writeable


@pytest.mark.parametrize("kw", [
    {"n_starts": 0}, {"n_starts": 2.5}, {"n_starts": True}, {"beta": 1.5}, {"beta": -0.1}, {"atm_vol": 0.0},
    {"rho": 1.0}, {"rho": -1.0}, {"nu": 0.0}, {"nu": 6.0}, {"noise_vol_pts": -0.1}, {"noise_vol_pts": math.nan},
    {"seed": -1}, {"seed": "a"}, {"beta": "x"},
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_multistart_data(**kw)


def test_render(default_data):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_multistart(default_data)
    try:
        axes = [ax for ax in fig.axes if ax.get_visible()]
        assert len(axes) == 2
        for ax in axes:
            assert ax.get_xlabel().strip() and ax.get_ylabel().strip() and ax.get_title().strip()
    finally:
        plt.close(fig)


def test_render_zero_best_cost_and_bad_input(default_data):
    """An exact fit (best cost 0) must draw without a divide-by-zero; a non-data argument raises."""
    import dataclasses
    import warnings
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d0 = dataclasses.replace(default_data, best_cost=0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        fig = plot_gl_multistart(d0)
    try:
        assert "best cost" not in fig.axes[0].get_ylabel()
    finally:
        plt.close(fig)
    with pytest.raises(ValueError):
        plot_gl_multistart({"cost": [1.0]})
