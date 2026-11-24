"""Independent generalized-BSM oracle for the dlab.greeks.bsm tests (never imports dlab math).

Textbook price and first-order Greeks written with ``scipy.special.erfc`` (dlab uses ``ndtr``),
plus Richardson-extrapolated central finite-difference helpers. Higher-order Greeks are never
written here: the tests obtain them as finite differences of these oracle functions.
"""
from __future__ import annotations

import numpy as np
from scipy.special import erfc

_SQ2 = np.sqrt(2.0)
_SQ2PI = np.sqrt(2.0 * np.pi)


def N(x):
    return 0.5 * erfc(-np.asarray(x, dtype=float) / _SQ2)


def pdf(x):
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / _SQ2PI


def wsign(right):
    return np.where(np.asarray(right) == "call", 1.0, -1.0)


def d1d2(S, K, T, r, sigma, q):
    v = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T) / v + 0.5 * v
    return d1, d1 - v


def price(S, K, T, r, sigma, q, right):
    w = wsign(right)
    d1, d2 = d1d2(S, K, T, r, sigma, q)
    return w * (S * np.exp(-q * T) * N(w * d1) - K * np.exp(-r * T) * N(w * d2))


def delta(S, K, T, r, sigma, q, right):
    w = wsign(right)
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return w * np.exp(-q * T) * N(w * d1)


def gamma(S, K, T, r, sigma, q, right=None):
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return np.exp(-q * T) * pdf(d1) / (S * sigma * np.sqrt(T))


def vega(S, K, T, r, sigma, q, right=None):
    d1, _ = d1d2(S, K, T, r, sigma, q)
    return S * np.exp(-q * T) * pdf(d1) * np.sqrt(T)


# --------------------------------------------------------------------------- finite differences

def fd1(f, x, h):
    """Richardson-extrapolated central first derivative, error O(h^4)."""
    def D(hh):
        return (f(x + hh) - f(x - hh)) / (2.0 * hh)
    return (4.0 * D(h / 2.0) - D(h)) / 3.0


def fd2(f, x, h):
    """Richardson-extrapolated central second derivative, error O(h^4)."""
    def D(hh):
        return (f(x + hh) - 2.0 * f(x) + f(x - hh)) / hh**2
    return (4.0 * D(h / 2.0) - D(h)) / 3.0


def fd3(f, x, h):
    """Richardson-extrapolated central third derivative, error O(h^4)."""
    def D(hh):
        return (f(x + 2 * hh) - 2.0 * f(x + hh) + 2.0 * f(x - hh) - f(x - 2 * hh)) / (2.0 * hh**3)
    return (4.0 * D(h / 2.0) - D(h)) / 3.0
