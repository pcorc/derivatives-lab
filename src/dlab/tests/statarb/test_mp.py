"""Marchenko-Pastur edges, atom and density (Phase 8 contract §6.1, §6.2 SA-G3; ERRATA MS-40).

Goldens: closed forms (50-digit ``decimal`` edges in the test, the oracle ``mp_edges`` / ``mp_atom`` / ``mp_pdf``)
at the five SA-G3 cases (rtol 1e-14); the density's mass and mean by ``scipy.integrate.quad`` with the algebraic
end-point weight (independent of the code under test; 1e-9); q = 2 (N 200, T 100): continuous mass 1/q = 0.5 and
atom 0.5; R1 shapes; the input policy.

Sources: Phase 8 interface contract §0.3 SA4, §0.5 (R1 scope), §6.1, §6.2 SA-G3, SA-G18; ERRATA MS-40;
Marchenko & Pastur (1967).
"""
from __future__ import annotations

import math
from decimal import Decimal, getcontext

import numpy as np
import pytest
from scipy import integrate

from dlab.statarb.factors import marchenko_pastur_atom, marchenko_pastur_edges, marchenko_pastur_pdf
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import statarb as O

CASES = O._MP_CASES


def _edges_decimal(N: int, T: int) -> tuple[float, float]:
    getcontext().prec = 50
    r = (Decimal(N) / Decimal(T)).sqrt()
    return float((1 - r) ** 2), float((1 + r) ** 2)


@pytest.mark.parametrize("N,T", CASES)
def test_sa_g3_edges(N, T):
    lo, hi = marchenko_pastur_edges(N / T)
    assert type(lo) is float and type(hi) is float
    assert_close((lo, hi), _edges_decimal(N, T), rtol=1e-14, label="vs 50-digit decimal")
    assert_close((lo, hi), O.mp_edges(N / T), rtol=1e-14, label="vs oracle")
    assert_close(marchenko_pastur_edges(N / T, sigma2=2.5), (2.5 * lo, 2.5 * hi), rtol=1e-15)


@pytest.mark.parametrize("q", [0.2, 100 / 252, 50 / 60, 0.5, 0.1, 2.0])
def test_density_mass_mean_by_quad(q):
    lo, hi = marchenko_pastur_edges(q)
    mass = integrate.quad(lambda v: marchenko_pastur_pdf(v, q), lo, hi, limit=200)[0]
    mean = integrate.quad(lambda v: v * marchenko_pastur_pdf(v, q), lo, hi, limit=200)[0]
    c = 1.0 / (2.0 * math.pi * q)
    ref = [integrate.quad(lambda v, j=j: c * v ** (j - 1), lo, hi, weight="alg", wvar=(0.5, 0.5))[0]
           for j in range(2)]
    assert_close((mass, mean), ref, atol=1e-9, label="quad vs alg-weight quad")
    assert_close(mass, min(1.0, 1.0 / q), atol=1e-9, label="continuous mass")
    assert_close(mean, 1.0, atol=1e-9, label="first moment")
    assert_close(mass + marchenko_pastur_atom(q), 1.0, atol=1e-9, label="mass + atom")


def test_sa_g3_q2_atom_and_continuous_mass():
    q = 200 / 100
    assert_close(marchenko_pastur_atom(q), 0.5, rtol=1e-15)
    lo, hi = marchenko_pastur_edges(q)
    mass = integrate.quad(lambda v: marchenko_pastur_pdf(v, q), lo, hi, limit=200)[0]
    assert_close(mass, 0.5, atol=1e-9)
    assert_close(marchenko_pastur_atom(0.2), 0.0, atol=1e-300)


def test_pdf_matches_the_oracle_and_vanishes_outside_the_support():
    q = 0.2
    lo, hi = marchenko_pastur_edges(q)
    x = np.linspace(-0.5, 3.0, 701)
    assert_close(marchenko_pastur_pdf(x, q), O.mp_pdf(x, q), rtol=1e-13, atol=1e-300)
    assert_close(marchenko_pastur_pdf(np.array([lo, hi, -1.0, 0.0]), q), 0.0, atol=1e-300)
    assert np.all(marchenko_pastur_pdf(np.linspace(lo + 1e-9, hi - 1e-9, 50), q) > 0.0)
    assert_close(marchenko_pastur_pdf(1.0, q, sigma2=2.0), O.mp_pdf(1.0, q, 2.0)[()], rtol=1e-13)


def test_r1_shapes_and_nan_propagation():
    assert isinstance(marchenko_pastur_pdf(1.0, 0.2), float)
    assert marchenko_pastur_pdf([1.0], 0.2).shape == (1,)
    out = marchenko_pastur_pdf(np.ones((2, 3)), np.array([0.1, 0.2, 0.5]))
    assert out.shape == (2, 3)
    lo, hi = marchenko_pastur_edges(np.array([0.1, np.nan]))
    assert lo.shape == (2,) and np.isnan(hi[1]) and np.isfinite(hi[0])
    assert math.isnan(marchenko_pastur_pdf(np.nan, 0.2))
    assert np.isnan(marchenko_pastur_atom(np.array([np.nan, 2.0])))[0]
    assert_close(marchenko_pastur_atom(np.array([0.5, 4.0])), [0.0, 0.75], rtol=1e-15, atol=1e-300)


def test_input_policy():
    for bad, name in ((0.0, "q"), (-0.1, "q")):
        with pytest.raises(ValueError, match=name):
            marchenko_pastur_edges(bad)
    with pytest.raises(ValueError, match="q"):
        marchenko_pastur_edges(np.inf)
    with pytest.raises(ValueError, match="q"):
        marchenko_pastur_edges(True)
    with pytest.raises(ValueError, match="sigma2"):
        marchenko_pastur_edges(0.2, sigma2=0.0)
    with pytest.raises(ValueError, match="x"):
        marchenko_pastur_pdf(np.inf, 0.2)
    with pytest.raises(ValueError, match="q"):
        marchenko_pastur_atom(-1.0)
