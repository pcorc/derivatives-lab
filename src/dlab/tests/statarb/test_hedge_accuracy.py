"""Regression (review R2-4): accuracy of the EC7-routed ``ols_hedge_ratio`` and ``half_life`` on level data.

Ground truth is exact rational arithmetic (``fractions.Fraction``) of the centred normal equations, independent of
the code under test: β = Σ(x − x̄)(y − ȳ)/Σ(x − x̄)², α = ȳ − βx̄; the AR(1) Δ-slope b = Σ(u_{t−1} − ū)(Δu_t − Δū)/
Σ(u_{t−1} − ū)², HL = −ln 2/ln(1 + b) evaluated with ``math.log1p`` on the exactly rounded b. Bounds: β to rtol
1e-14; α to 16·eps·(|ȳ| + |β||x̄|) (the conditioning of ȳ − βx̄ itself); HL to rtol 1e-14. Before the fix the
pivoted-QR route on uncentred levels missed α by 2.5e-11 relative at level 2000 and 1.4e-8 at level 1e5.

Sources: Phase 8 contract §0.3 SA1, §6.2 SA-G10, SA-G12.
"""
from __future__ import annotations

import math
from fractions import Fraction

import numpy as np
import pytest

from dlab.statarb.hedge_ratios import half_life, ols_hedge_ratio

EPS = float(np.finfo(np.float64).eps)


def _exact_ols(y, x):
    n = len(y)
    X = [Fraction(float(v)) for v in x]
    Y = [Fraction(float(v)) for v in y]
    xb = sum(X) / n
    yb = sum(Y) / n
    sxx = sum((a - xb) ** 2 for a in X)
    sxy = sum((a - xb) * (b - yb) for a, b in zip(X, Y))
    b = sxy / sxx
    return float(yb - b * xb), float(b), float(yb), float(xb)


@pytest.mark.parametrize("seed,level", [(12, 2000.0), (13, 1e5), (11, 100.0)])
def test_ols_hedge_ratio_exact_on_levels(seed, level):
    r = np.random.default_rng(seed)
    x = level + np.cumsum(r.standard_normal(800))
    y = 3.0 + 1.7 * x + 0.5 * r.standard_normal(800)
    a, b, yb, xb = _exact_ols(y, x)
    res = ols_hedge_ratio(y, x, cointegration_test=False)
    assert abs(res.beta - b) <= 1e-14 * abs(b)
    assert abs(res.alpha - a) <= 16.0 * EPS * (abs(yb) + abs(b * xb))


def test_half_life_slow_spread_exact():
    r = np.random.default_rng(7)
    n = 20000
    u = np.empty(n)
    u[0] = 0.0
    e = r.standard_normal(n)
    for t in range(1, n):
        u[t] = 0.9999 * u[t - 1] + e[t]
    U = [Fraction(float(v)) for v in u]
    lag = U[:-1]
    du = [U[t + 1] - U[t] for t in range(n - 1)]
    m = len(lag)
    lb = sum(lag) / m
    db = sum(du) / m
    b = float(sum((p - lb) * (q - db) for p, q in zip(lag, du)) / sum((p - lb) ** 2 for p in lag))
    assert -1.0 < b < 0.0
    hl = -math.log(2.0) / math.log1p(b)
    assert abs(half_life(u) - hl) <= 1e-14 * hl
