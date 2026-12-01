"""Tests for the M03 3-D implied-vol surface chart (``dlab.viz._gallery.surface_3d``).

Goldens: the closed-form smile of the synthetic chain (node vols), an independent scipy PCHIP of the closed-form
node total variances (grid rows at the slice expiries), and the linear-in-tau total-variance formula between
expiries written out here.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.interpolate import PchipInterpolator

from dlab.tests._helpers import assert_close
from dlab.viz._gallery.surface_3d import GlSurface3dData, gl_surface_3d_data, plot_gl_surface_3d

S0, R0, Q0 = 100.0, 0.03, 0.01


@pytest.fixture(scope="module")
def d() -> GlSurface3dData:
    return gl_surface_3d_data()


def _smile(k, atm=0.20, skew=-0.10, curv=0.15):
    return atm + skew * k + curv * k ** 2


def test_forwards_match_carry_closed_form(d):
    expected = S0 * np.exp((R0 - Q0) * d.slice_taus)
    assert_close(d.forwards, expected, rtol=1e-8, label="parity forward vs S e^{(r-q)tau}")


def test_node_vols_equal_input_smile(d):
    # node k = ln(K/F) with the parity F equals the chain's k (F exact to 1e-8): the quotes' vol is the smile
    assert_close(d.node_iv, _smile(d.node_k), atol=1e-6, label="node iv vs input smile")


def test_grid_rows_at_slices_equal_independent_pchip(d):
    for tau in d.slice_taus:
        i = int(np.argmin(np.abs(d.tau_grid - tau)))
        assert abs(d.tau_grid[i] - tau) < 1e-12
        m = np.abs(d.node_tau - tau) < 1e-12
        k_nodes = d.node_k[m]
        order = np.argsort(k_nodes)
        k_nodes = k_nodes[order]
        w_nodes = _smile(k_nodes) ** 2 * tau                   # closed-form node total variance
        w_ref = PchipInterpolator(k_nodes, w_nodes, extrapolate=False)(d.k_grid)
        assert_close(d.w_grid[i], w_ref, atol=1e-8, label=f"w row at tau={tau}")
        assert_close(d.iv_grid[i], np.sqrt(w_ref / tau), atol=1e-6, label=f"iv row at tau={tau}")


def test_between_slices_linear_total_variance(d):
    st = d.slice_taus
    rows = {float(t): int(np.argmin(np.abs(d.tau_grid - t))) for t in st}
    n_checked = 0
    for i, t in enumerate(d.tau_grid):
        j = int(np.searchsorted(st, t))
        if j == 0 or j >= st.size or abs(st[j] - t) < 1e-12:
            continue
        t1, t2 = st[j - 1], st[j]
        a1 = (t2 - t) / (t2 - t1)
        w_ref = a1 * d.w_grid[rows[float(t1)]] + (1.0 - a1) * d.w_grid[rows[float(t2)]]
        assert_close(d.w_grid[i], w_ref, atol=1e-12, rtol=1e-10, label=f"w at tau={t}")
        n_checked += 1
    assert n_checked >= 10


def test_iv_is_sqrt_w_over_tau_and_grid_shape(d):
    assert d.iv_grid.shape == (d.tau_grid.size, d.k_grid.size)
    assert d.tau_grid.size >= 25 and d.k_grid.size == 41
    assert_close(d.iv_grid ** 2 * d.tau_grid[:, None], d.w_grid, rtol=1e-12)
    assert d.tau_grid[0] == pytest.approx(0.25, abs=1e-12) and d.tau_grid[-1] == pytest.approx(1.0, abs=1e-12)
    # grid stays inside the quoted strike range on every slice (no extrapolation)
    for tau in d.slice_taus:
        k = d.node_k[np.abs(d.node_tau - tau) < 1e-12]
        assert d.k_grid[0] >= k.min() - 1e-12 and d.k_grid[-1] <= k.max() + 1e-12


def test_measures_units_and_status(d):
    assert d.measures["iv_grid"] == ("Q-model-free",)
    assert d.measures["w_grid"] == ("Q-model-free",)
    assert d.measures["node_iv"] == ("traded",)
    assert d.measures["forwards"] == ("Q-model-free",)
    for name in ("tau_grid", "k_grid", "iv_grid", "w_grid", "node_iv", "node_k", "node_tau", "forwards"):
        assert d.units[name]
    assert "years" in d.units["tau_grid"] and "sqrt(year)" in d.units["iv_grid"]
    assert d.passed is True and d.findings == ()
    assert d.caption
    with pytest.raises(ValueError):
        d.iv_grid[0, 0] = 1.0                                 # read-only


def test_reproducible(d):
    e = gl_surface_3d_data()
    assert_close(e.iv_grid, d.iv_grid, atol=1e-15)
    assert_close(e.node_iv, d.node_iv, atol=1e-15)


def test_parameters_move_the_smile():
    e = gl_surface_3d_data(atm=0.30, skew=0.0, curvature=0.0, n_k=11, n_tau=4)
    assert e.iv_grid.shape == (e.tau_grid.size, 11)
    assert_close(e.iv_grid, 0.30, atol=1e-6, label="flat smile gives a flat surface")


@pytest.mark.parametrize("kw", [
    {"atm": 0.0}, {"atm": -0.1}, {"atm": math.nan}, {"skew": math.inf}, {"curvature": "x"},
    {"n_k": 1}, {"n_tau": 1}, {"n_k": 2.5}, {"n_tau": True},
    {"atm": 0.05, "skew": 0.5, "curvature": 0.0},             # smile negative at the low strikes
])
def test_invalid_input_raises(kw):
    with pytest.raises(ValueError):
        gl_surface_3d_data(**kw)


def test_render(d):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plot_gl_surface_3d(d)
    try:
        axes = fig.get_axes()
        assert axes
        ax = axes[0]
        assert ax.get_xlabel() and ax.get_ylabel() and ax.get_zlabel()
        assert ax.get_title()
        assert "(" in ax.get_xlabel() and "(" in ax.get_ylabel() and "(" in ax.get_zlabel()
    finally:
        plt.close(fig)
