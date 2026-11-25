"""Eq. 46 relative accuracy far below d/r at low sigma (review R3-F6; contract §6.2, M5).

W = S Q(gamma + 1, x) - (d/r) Q(gamma, x) (``gammaincc``, mandated by M5: the hyp1f1 / hyperu forms
are banned) subtracts two nearly equal terms when S is well below d/r (S x / gamma = d/r) and sigma
is small (gamma = 2r/sigma^2 and x = 2d/(sigma^2 S) both large). The relative accuracy then degrades
(1.4e-8 at sigma 0.5%, S = 0.7 d/r) while the absolute error stays at rounding level; GV-ME-07's
2e-12 is a sigma 30% statement. The module's Limitations now say so; these tests pin the documented
behaviour.

Reference (independent of the code under test, in-test scipy + exact recurrences): with
Q(g + 1, x) = Q(g, x) + x^g e^{-x} / Gamma(g + 1) and Legendre's continued fraction
Q(g, x) = x^g e^{-x} / Gamma(g) R, 1/R = (x + 1 - g) + tail, tail = -1 (1 - g) / ((x + 3 - g) - ...),
    W = S x^g e^{-x} / Gamma(g + 1) (1 + tail) R    (x > g + 1),
which has no cancellation (1 + tail ~ 3 at sigma 0.5%); its accuracy is set by the prefactor
exp(g ln x - x - lnGamma(g + 1)), about |g ln x| eps (4e-12 at sigma 0.5%; agrees with an mpmath
60-digit value 6.49625912443786e-129 quoted by the reviewer to 3e-12).
"""
from __future__ import annotations

import math

import pytest
from scipy.special import gammaln

import dlab.models.perpetuals as perpetuals
from dlab.models.perpetuals import perpetual_call_constant_dividend as eq46

R, D = 0.05, 3.0


def _lentz(b0, a, b, nmax=200000, tol=1e-17):
    """b0 + a(1) / (b(1) + a(2) / (b(2) + ...)) by the modified Lentz method."""
    tiny = 1e-300
    f = b0 if b0 != 0.0 else tiny
    C, Dk = f, 0.0
    for k in range(1, nmax):
        Dk = b(k) + a(k) * Dk
        Dk = 1.0 / (Dk if Dk != 0.0 else tiny)
        C = b(k) + a(k) / C
        C = C if C != 0.0 else tiny
        delta = C * Dk
        f *= delta
        if abs(delta - 1.0) < tol:
            return f
    raise RuntimeError("continued fraction did not converge")


def _eq46_ref(S, r, sigma, d):
    g, x = 2.0 * r / sigma**2, 2.0 * d / (sigma**2 * S)
    assert x > g + 1.0
    r_inv = _lentz(x + 1.0 - g, lambda k: -k * (k - g), lambda k: x + 2.0 * k + 1.0 - g)
    inner = _lentz(x + 3.0 - g, lambda k: -(k + 1.0) * (k + 1.0 - g),
                   lambda k: x + 2.0 * (k + 1.0) + 1.0 - g)
    tail = -(1.0 - g) / inner
    return S * math.exp(g * math.log(x) - x - gammaln(g + 1.0)) * (1.0 + tail) / r_inv


@pytest.mark.parametrize("sigma, frac, rel_max", [
    (0.30, 0.05, 2e-12), (0.30, 0.2, 2e-12), (0.05, 0.5, 2e-12),       # GV-ME-07 accuracy
    (0.02, 0.7, 1e-7), (0.02, 0.2, 1e-7), (0.01, 0.7, 1e-7), (0.005, 0.7, 1e-7),
])
def test_relative_and_absolute_accuracy_far_below_d_over_r(sigma, frac, rel_max):
    S = frac * D / R
    ref = _eq46_ref(S, R, sigma, D)
    W = eq46(S, 2.0 * D / R, R, sigma, D).price
    assert ref > 0.0 and W > 0.0
    assert abs(W / ref - 1.0) <= rel_max, (W, ref, W / ref - 1.0)
    assert abs(W - ref) <= 1e-15 * S                       # absolute: rounding level


def test_reference_reproduces_the_independent_mpmath_value():
    """The reviewer's mpmath (60 digits, outside both venvs) value at sigma 0.5%, S = 42, d 3, r 5%."""
    assert abs(_eq46_ref(42.0, R, 0.005, D) / 6.49625912443786e-129 - 1.0) <= 1e-11


def test_low_sigma_cancellation_is_documented():
    doc = " ".join(perpetuals.__doc__.split())
    lim = doc[doc.index("Limitations"):]
    assert "relative accuracy" in lim and "sigma 0.5%" in lim and "absolute" in lim
