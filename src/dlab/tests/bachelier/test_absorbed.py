"""BL-G8: the absorbed (no-touch) density by the method of images (contract §3.2; spec §3.8; Fig 11).

Mass = 1 - P_touch (closed form against the oracle, and in-test quadrature of the library density at 1e-12);
p_abs >= 0; zero beyond the barrier and for c = 0; reflection for c < 0; agreement with the oracle's image
difference and the expm1 form near the barrier.

Sources: Phase 8 interface contract §3.1, §3.2 BL-G8; SPEC_bachelier_1900 §3.8, §9.3; catalog BA.C10.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import integrate

from dlab.bachelier.first_passage import absorbed_density, no_touch_mass, touch_prob
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O

SQ2PI = math.sqrt(2.0 * math.pi)
A = 1.0 / SQ2PI


@pytest.mark.replication
def test_absorbed_mass_reproduces_bl_g8():
    """c = a 0.31006426544884, 2a 0.57506251631664, 1.7 0.91086907448291 = 1 - P_touch (1e-12)."""
    g = O.recompute("BL-G8")
    for name, c in (("a", A), ("2a", 2 * A), ("1.7", 1.7)):
        assert_close(no_touch_mass(c, 1.0, 1.0), g[name], atol=1e-12)
        assert_close(no_touch_mass(c, 1.0, 1.0), 1.0 - touch_prob(c, 1.0, 1.0), atol=1e-15)
    assert_close([g["a"], g["2a"], g["1.7"]], [0.31006426544884, 0.57506251631664, 0.91086907448291], atol=1e-13)


@pytest.mark.parametrize("c, s, T", [(A, 1.0, 1.0), (2 * A, 1.0, 1.0), (1.7, 1.0, 1.0), (-0.9, 2.0, 0.5),
                                     (25.0, 5.0 * SQ2PI, 30.0)])
def test_quadrature_of_the_library_density_is_the_no_touch_mass(c, s, T):
    sT = s * math.sqrt(T)
    f = lambda x: absorbed_density(x, c, s, T)  # noqa: E731
    lo, hi = (-40.0 * sT, c) if c > 0 else (c, 40.0 * sT)
    mass = integrate.quad(f, lo, hi, epsabs=1e-15, epsrel=1e-13, limit=400, points=[0.0])[0]
    assert_close(mass, no_touch_mass(c, s, T), atol=1e-12)
    assert_close(mass, O.absorbed_mass_quad(c, s, T), atol=1e-12)


def test_density_is_nonnegative_zero_beyond_the_barrier_and_matches_the_oracle():
    c, s, T = 0.6, 1.2, 0.8
    sT = s * math.sqrt(T)
    x = np.linspace(-6 * sT, 3.0, 2001)
    p = absorbed_density(x, c, s, T)
    assert np.all(p >= 0.0)
    assert_close(p[x >= c], 0.0, atol=1e-300)
    away = x < c - 0.05 * sT
    assert_close(p[away], O.absorbed_density(x[away], c, s, T), rtol=1e-12, atol=1e-300)
    near = (x < c) & ~away
    assert_close(p[near], O.absorbed_density(x[near], c, s, T), atol=1e-14 / sT)
    # near the barrier the density vanishes linearly: p ~ (2c/sigma_T^2) phi(c/sigma_T)/sigma_T (c - x)
    eps = 1e-9 * sT
    slope = 2.0 * c / sT ** 2 * math.exp(-0.5 * (c / sT) ** 2) / (SQ2PI * sT)
    assert_close(absorbed_density(c - eps, c, s, T) / eps, slope, rtol=1e-6)


def test_reflection_for_a_negative_barrier_and_zero_barrier():
    x = np.linspace(-3.0, 3.0, 61)
    assert_close(absorbed_density(x, -0.7, 1.0, 1.0), absorbed_density(-x, 0.7, 1.0, 1.0), rtol=1e-15, atol=1e-300)
    assert_close(absorbed_density(x, 0.0, 1.0, 1.0), 0.0, atol=1e-300)


def test_r1_shapes_and_nan():
    assert type(absorbed_density(0.1, 0.5, 1.0, 1.0)) is float
    assert absorbed_density(np.array([0.1]), 0.5, 1.0, 1.0).shape == (1,)
    out = absorbed_density(np.array([[0.1], [0.2]]), np.array([0.5, 1.0, -1.0]), 1.0, 1.0)
    assert out.shape == (2, 3)
    nan = absorbed_density(np.array([np.nan, 0.0]), 0.5, 1.0, 1.0)
    assert np.isnan(nan[0]) and nan[1] > 0
