"""CIR integrated-variance Laplace transform ``varswaps.convexity.cir_laplace`` (contract §10.1 VC2, R1).

Goldens: the ``_p7_oracle.varswap`` cancellation-free transform and the readers' naive form (a second
method, used only at xi >= 0.4, Appendix C F11), the deterministic xi = 0 limit exp(-s E int v) written
in the test, and the cumulant expansion ln L(s) = -m s + V s^2/2 + O(s^3) with the oracle's closed-form
moments.

Sources: Phase 7 interface contract §0.3 VC1, VC2, §0.5 (R1 scope), §10.2 (input policy row); ERRATA
VS-08, HP-03.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.tests._helpers import assert_close
from dlab.tests._p7_oracle import varswap as O
from dlab.varswaps import convexity as C

CELLS = [
    dict(kappa=2.0, theta=0.04, xi=0.4, v0=0.04, T=1.0),
    dict(kappa=2.0, theta=0.04, xi=0.05, v0=0.09, T=0.25),
    dict(kappa=1.0, theta=0.04, xi=1.2, v0=0.09, T=1.0),
    dict(kappa=0.5, theta=0.06, xi=0.8, v0=0.01, T=3.0),
]
S_GRID = np.array([0.0, 1e-9, 1e-6, 1e-3, 0.1, 1.0, 10.0, 100.0, 1e3, 1e5])


@pytest.mark.parametrize("cell", CELLS)
def test_cir_laplace_matches_the_oracle_transform(cell):
    got = C.cir_laplace(S_GRID, **cell)
    assert_close(got, O.cir_laplace(S_GRID, **cell), rtol=1e-12, atol=1e-300, label=str(cell))


@pytest.mark.parametrize("xi", [0.4, 0.8, 1.2])
def test_cir_laplace_matches_the_naive_form_at_large_xi(xi):
    """Second method (the readers' naive transform), only where its xi^-2 division is harmless."""
    cell = dict(kappa=2.0, theta=0.04, xi=xi, v0=0.04, T=1.0)
    s = S_GRID[1:]
    naive = np.exp(O.log_cir_laplace_naive(s, **cell)).real
    assert_close(C.cir_laplace(s, **cell), naive, rtol=1e-9, atol=1e-300)


def test_xi_zero_is_the_deterministic_limit():
    kappa, theta, v0, T = 2.0, 0.04, 0.09, 0.5
    m = theta * T + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / kappa
    got = C.cir_laplace(S_GRID, kappa=kappa, theta=theta, xi=0.0, v0=v0, T=T)
    assert_close(got, np.exp(-S_GRID * m), rtol=1e-14, atol=1e-300)


def test_s_zero_is_one_exactly_and_raises_no_runtime_warning():
    cell = CELLS[0]
    # contract §10.2: cir_laplace(0.0, ...) == 1.0 exactly (the removable singularity is explicit)
    assert C.cir_laplace(0.0, **cell) == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        arr = C.cir_laplace(np.array([0.0, 0.0, 1.0]), **cell)
    assert arr[0] == 1.0 and arr[1] == 1.0
    assert 0.0 < arr[2] < 1.0


@pytest.mark.parametrize("cell", CELLS)
def test_small_s_expansion_gives_the_closed_form_moments(cell):
    """ln L(s) = -m s + V s^2 / 2 - ...: -ln L(h)/h -> m, and the second difference -> V (wiring of the
    transform to the oracle's closed-form moments, through the library transform only)."""
    m = O.int_var_mean(kappa=cell["kappa"], theta=cell["theta"], v0=cell["v0"], T=cell["T"])
    V = O.int_var_var(**cell)
    h = 1e-4
    l1, l2 = (math.log(C.cir_laplace(x, **cell)) for x in (h, 2 * h))
    mean_est = -(4.0 * l1 - l2) / (2.0 * h)          # Richardson: kills the O(h) term
    assert_close(mean_est, m, rtol=1e-8)

    def var_at(hv):                                   # (ln L(2h) - 2 ln L(h))/h^2 = V - kappa_3 h + O(h^2)
        a, b = (math.log(C.cir_laplace(x, **cell)) for x in (hv, 2 * hv))
        return (b - 2.0 * a) / (hv * hv)

    hv = 1e-2                                         # larger step: log(L) carries ~1e-16 absolute noise
    var_est = 2.0 * var_at(hv / 2) - var_at(hv)       # Richardson
    assert_close(var_est, V, rtol=1e-3)


@pytest.mark.parametrize("cell", CELLS)
def test_transform_is_a_decreasing_function_into_the_unit_interval(cell):
    s = np.geomspace(1e-6, 1e6, 200)
    L = C.cir_laplace(s, **cell)
    assert np.all(L >= 0.0) and np.all(L < 1.0)
    assert np.all(np.diff(L) <= 0.0)
    pos = L > 1e-290                                  # strictly decreasing until it underflows to 0
    assert pos.sum() > 50 and np.all(np.diff(L[pos]) < 0.0)


def test_large_s_underflows_quietly_to_zero():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        v = C.cir_laplace(np.array([1e12, 1e300]), **CELLS[0])
    assert np.all(v >= 0.0) and np.all(v < 1e-100)


def test_r1_shapes():
    cell = CELLS[0]
    assert isinstance(C.cir_laplace(1.0, **cell), float)
    assert isinstance(C.cir_laplace(np.float64(1.0), **cell), float)
    one = C.cir_laplace([1.0], **cell)
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    two = C.cir_laplace(np.ones((2, 3)), **cell)
    assert two.shape == (2, 3)
    assert_close(two, np.full((2, 3), C.cir_laplace(1.0, **cell)), rtol=1e-15)


def test_nan_in_s_propagates_cell_by_cell():
    out = C.cir_laplace(np.array([1.0, np.nan, 2.0]), **CELLS[0])
    assert np.isnan(out[1]) and np.isfinite(out[0]) and np.isfinite(out[2])


def test_rho_does_not_enter_and_is_not_a_keyword():
    """VC1: the law of int v does not involve rho, so the transform takes no rho."""
    with pytest.raises(TypeError):
        C.cir_laplace(1.0, rho=0.0, **CELLS[0])
