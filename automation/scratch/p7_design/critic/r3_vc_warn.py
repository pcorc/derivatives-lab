"""Round-3 critic: does the contract's cancellation-free u-form of E sqrt X raise IntegrationWarnings on the
VC grids (VC rules turn any IntegrationWarning into NaN)? Contract VC2 transform, numpy/scipy only."""
import warnings
import numpy as np
from scipy.integrate import quad, IntegrationWarning


def lnL(s, k, th, xi, v0, T):
    g_ = np.sqrt(k * k + 2 * xi * xi * s)
    e = np.exp(-g_ * T)
    gp = g_ + k
    g = 2 * xi * xi * s / gp**2
    ge = g * e
    l1 = np.log1p(g) / g if g > 0 else 1.0
    l2 = np.log1p(ge) / ge if ge > 0 else 1.0
    B = 2 * s * (1 - e) / (gp * (1 + ge))
    lnA = 2 * k * th * (l1 * 2 * s / gp**2 - l2 * 2 * s * e / gp**2 - s * T / gp)
    return lnA - B * v0


def esx(k, th, xi, v0, T, **kw):
    f = lambda u: -np.expm1(lnL(u * u / T, k, th, xi, v0, T)) / (u * u)
    return (quad(f, 0, 1, **kw)[0] + quad(f, 1, np.inf, **kw)[0]) / np.sqrt(np.pi)


cells = [(2, .04, xi, .04, 1) for xi in (0.05, .1, .2, .4, .6, .8, 1.0, 1.2)]
cells += [(2, .04, xi, .09, 1) for xi in (.1, .4, .8, 1.2)] + [(2, .04, xi, .04, .25) for xi in (.1, .4, .8, 1.2)]
cells += [(1, .04, xi, .04, 1) for xi in (.4, .8)] + [(2, .04, xi, .04, 1) for xi in (0.025, 1e-3, 1e-4)]
for kw in ({}, dict(epsabs=1e-14, epsrel=1e-12, limit=200), dict(epsabs=0.0, epsrel=1e-13, limit=400)):
    n_warn = []
    for c in cells:
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            v = esx(*c, **kw)
        if any(issubclass(x.category, IntegrationWarning) for x in w):
            n_warn.append((c, 100 * v))
    print(kw, "cells with IntegrationWarning:", n_warn)
