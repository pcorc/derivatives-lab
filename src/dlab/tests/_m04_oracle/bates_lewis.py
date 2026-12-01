"""Independent Bates (1996) oracle: Lewis (2001) alpha = 1/2 single-integral formula by scipy ``quad``.

Written from the textbook formulas, sharing no code with ``dlab.models.bates`` or ``dlab.models.heston``:

    phi(z) = phi_H(z) * phi_J(z),   x = ln(S_T / F),  F = S e^{(r - q) T}
    phi_H: Heston CF in the "little trap" form (Albrecher et al. 2007; Gatheral 2006 eq. 2.12 style)
    phi_J(z) = exp(lam T (exp(i z mu_j - delta^2 z^2 / 2) - 1) - i z lam m T),  m = e^{mu_j + delta^2/2} - 1
    Call = S e^{-qT} - sqrt(S K) e^{-(r + q) T / 2} / pi * Int_0^inf Re[e^{i u k} phi(u - i/2)] / (u^2 + 1/4) du,
    k = ln(S / K) + (r - q) T (Lewis 2001; Gatheral 2006 ch. 2, "Lewis formula").

The alpha = 1/2 contour needs kappa - rho xi / 2 > 0 (checked) and xi > 0. Put by parity.
Sources: Bates (1996) appendix (CF of ln S_T); Lewis (2001); catalog MS.C21 (test oracle only).
"""
from __future__ import annotations

import cmath
import math

from scipy.integrate import quad


def heston_cf(z: complex, T, kappa, theta, xi, rho, v0) -> complex:
    """E[exp(i z x)] for the Heston log-forward-return, little-trap form; scalar complex z, xi > 0."""
    b = kappa - 1j * rho * xi * z
    d = cmath.sqrt(b * b + xi * xi * (z * z + 1j * z))
    g = (b - d) / (b + d)
    e = cmath.exp(-d * T)
    D = (b - d) / (xi * xi) * (1.0 - e) / (1.0 - g * e)
    C = kappa * theta / (xi * xi) * ((b - d) * T - 2.0 * cmath.log((1.0 - g * e) / (1.0 - g)))
    return cmath.exp(C + D * v0)


def jump_cf(z: complex, T, lam, mu_j, delta) -> complex:
    """Compensated compound-Poisson lognormal jump CF (Merton 1976 jumps), scalar complex z."""
    m = math.exp(mu_j + 0.5 * delta * delta) - 1.0
    return cmath.exp(lam * T * (cmath.exp(1j * z * mu_j - 0.5 * delta * delta * z * z) - 1.0)
                     - 1j * z * lam * m * T)


def bates_price(S, K, T, r, q, right, kappa, theta, xi, rho, v0, lam, mu_j, delta) -> float:
    """Scalar Bates European price by Lewis alpha = 1/2 and adaptive quad on fixed breakpoints."""
    if not (xi > 0 and kappa - 0.5 * rho * xi > 0):
        raise ValueError("oracle needs xi > 0 and kappa - rho xi / 2 > 0")
    k = math.log(S / K) + (r - q) * T

    def f(u):
        z = u - 0.5j
        val = cmath.exp(1j * u * k) * heston_cf(z, T, kappa, theta, xi, rho, v0) * jump_cf(
            z, T, lam, mu_j, delta)
        return val.real / (u * u + 0.25)

    tot, a = 0.0, 0.0
    for b in (0.5, 2.0, 8.0, 32.0, 128.0, 512.0, 2048.0):
        val, _ = quad(f, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)
        tot += val
        a = b
    call = S * math.exp(-q * T) - math.sqrt(S * K) * math.exp(-(r + q) * T / 2.0) / math.pi * tot
    if right == "call":
        return call
    return call - S * math.exp(-q * T) + K * math.exp(-r * T)
