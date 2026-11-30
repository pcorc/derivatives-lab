"""Regression (review R2-5): ``annualize(method="compound")`` against exact rational arithmetic.

Expected values come from ``fractions.Fraction`` on the float inputs (independent of the code under test):
μ_k = (1 + μ)^k − 1 and Σ_k,ij = ((1 + μ_i)(1 + μ_j) + σ_ij)^k − ((1 + μ_i)(1 + μ_j))^k, rounded once. The
subtraction of two powers of ≈ 1.22 in floating point cancels ≈ 3 digits (1.5e-13 relative before the fix; the
MV-G3 drafting golden 0.031192247903120363 is itself 9.9e-13 off). Exact MV-G3: 0.10603311665110604 /
0.031192247903151126.

Sources: Phase 8 contract §4.2 MV-G3; ERRATA MK-10.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np

from dlab.meanvar.estimators import annualize
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import meanvar as om


def _exact(mu, sigma, k):
    mu = np.atleast_1d(np.asarray(mu, dtype=float))
    sigma = np.atleast_2d(np.asarray(sigma, dtype=float))
    n = mu.size
    g = [1 + Fraction(float(v)) for v in mu]
    mk = np.array([float(gi ** k - 1) for gi in g])
    sk = np.array([[float((g[i] * g[j] + Fraction(float(sigma[i, j]))) ** k - (g[i] * g[j]) ** k)
                    for j in range(n)] for i in range(n)])
    return mk, sk


def test_mv_g3_scalar_exact():
    cm, cv = annualize(4e-4, 0.01 ** 2, 252, method="compound")
    em, ev = _exact(4e-4, 0.01 ** 2, 252)
    assert_close(cm, float(em[0]), rtol=1e-14)
    assert_close(cv, float(ev[0, 0]), rtol=1e-14)
    assert_close([cm, cv], [0.10603311665110604, 0.031192247903151126], rtol=1e-14)


def test_matrix_compound_exact():
    mu, S = om.universe("U4")
    md, Sd = mu / 252.0, S / 252.0
    em, eS = _exact(md, Sd, 252)
    am, aS = annualize(md, Sd, 252, method="compound")
    assert_close(am, em, rtol=1e-14)
    assert_close(aS, eS, rtol=1e-13)


def test_negative_cross_term_falls_back():
    """(1 + μ_i)(1 + μ_j) + σ_ij ≤ 0 (heavy losses, strongly negative covariance): the power form is still exact
    in rationals for integer k; the result must match it (no NaN, no RuntimeWarning)."""
    mu = np.array([-0.9, -0.9])
    S = np.array([[0.04, -0.02], [-0.02, 0.04]])
    em, eS = _exact(mu, S, 3)
    am, aS = annualize(mu, S, 3, method="compound")
    assert_close(am, em, rtol=1e-13)
    assert_close(aS, eS, rtol=1e-12)
