"""HE-G1 / HE4 regression (review finding R3-HMC-01): a T group of ``price_grid`` whose v0 override spans a
wide range must not return NaN where ``heston.price`` prices the cell.

One shared node set per T group takes u_max from the smallest v0 and the panel width from the largest v0's
CF rate. At short tau with a deep strike that set used to hit ``max_nodes`` and the high-v0 deep cell came
back NaN although the scalar engine priced it. The grid now re-solves the cells that miss quad_tol on
their own (v0-clustered) node sets, so the NaN mask of the grid is no larger than the scalar loop's.

Expected values are independent of the code under test: the deep in-the-money call (K = 0.01 S) is the
forward intrinsic S e^{-q tau} - K e^{-r tau} (the put is below 1e-300 at these tau and vols), and every
other cell comes from the Lewis oracle ``tests/oracles/heston_lewis.py``.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams
from dlab.tests._helpers import assert_close
from dlab.tests.oracles.heston_lewis import heston_call_lewis

C = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7)
P = HestonParams(v0=0.04, **C)
S, R = 100.0, 0.03
K = np.array([1.0, 50.0, 100.0, 200.0])          # K = 0.01 S is the deep strike


CASES = [
    (1.0 / 8760, (1e-4, 0.5)),
    (1.0 / 365, (1e-4, 0.5)),
    (1.0 / 365, (1e-6, 1.0)),
]


@pytest.mark.slow
@pytest.mark.crossval
@pytest.mark.parametrize("T,vs", CASES, ids=["1h-1e-4-0.5", "1d-1e-4-0.5", "1d-1e-6-1"])
def test_v0_spread_nan_mask_is_no_worse_than_scalar_loop(T, vs):
    res = heston.price_grid(S, K[:, None], T, R, 0.0, "call", params=P, v0=np.array(vs)[None, :])
    assert res.price.shape == (4, 2)
    for j, v in enumerate(vs):
        scal = heston.price(S, K, T, R, 0.0, "call", v0=v, **C).price
        grid = res.price[:, j]
        # the grid is NaN only where the scalar engine is NaN too (HE-G1 cell-by-cell claim)
        assert not np.any(np.isnan(grid) & ~np.isnan(scal)), (v, grid, scal)
        fin = ~np.isnan(grid)
        want = heston_call_lewis(S, K, T, R, 0.0, v0=v, **C)
        assert_close(grid[fin], want[fin], atol=1e-11 * S, label=f"T={T} v0={v} vs Lewis")
    # the high-v0 deep cell: forward intrinsic (independent closed form)
    assert_close(res.price[0, 1], S - K[0] * math.exp(-R * T), atol=1e-11 * S, label="deep, high v0")
    assert bool(res.diagnostics["quad_converged"][0, 1])


@pytest.mark.slow
@pytest.mark.invariant
def test_v0_spread_resolved_cells_carry_greeks():
    """Cells re-solved on their own node set get Greeks from that set: the deep ITM call at 1d has
    delta e^{-q tau} = 1 and negligible gamma and v0 sensitivity."""
    T = 1.0 / 365
    res = heston.price_grid(S, K[:, None], T, R, 0.0, "call", params=P, v0=np.array([[1e-6, 1.0]]),
                            greeks=True)
    g = res.greeks
    assert_close(res.price[0, 1], S - K[0] * math.exp(-R * T), atol=1e-11 * S, label="price")
    assert_close(g.delta[0, 1], 1.0, atol=1e-9, label="delta")
    # gamma is a central S-bump of prices accurate to ~1e-12 (S + K): its noise floor is ~1e-9 (the
    # scalar engine shows 1.1e-9 at K = 50, v0 = 0.5), so 1e-8 separates noise from a wrong node set
    assert_close(g.gamma[0, 1], 0.0, atol=1e-8, label="gamma")
    assert_close(g.extras["dv0"][0, 1], 0.0, atol=1e-8, label="dv0")
    fin = ~np.isnan(res.price)
    assert np.all(np.isfinite(g.delta[fin])) and np.all(np.isnan(g.delta[~fin]))


def test_converged_group_is_not_split():
    """A group that converges on the shared set keeps one node set (no extra CF-table passes)."""
    res = heston.price_grid(S, np.array([[90.0], [110.0]]), 0.5, R, 0.0, "call", params=P,
                            v0=np.array([[0.01, 0.09]]))
    d = res.diagnostics
    assert d["n_cf_table_passes"] == sum(1 + v for v in d["n_refinements"].values())
    assert d.get("v0_clusters", {}) == {}
