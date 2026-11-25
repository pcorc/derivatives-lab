"""Independent Heston helpers for the Phase 7 design probes (numpy/scipy only; never imports dlab).

CF of x = ln(S_T/F) under Q, derived from the affine Riccati system
    dD/dtau = -(z^2 + i z)/2 - (kappa - i rho xi z) D + xi^2 D^2 / 2,   D(0) = 0
    dC/dtau = kappa theta D,                                            C(0) = 0
phi(z) = exp(C + D v0). Closed form (Albrecher 'little trap' rotation) plus an ODE solver
(scipy solve_ivp) used as an algebra-free spot check.
Pricing: Lewis (2001) alpha = 1/2 contour,
    C = S e^{-q tau} - sqrt(S K) e^{-(r+q) tau/2} / pi * Int_0^inf Re[e^{i u k} phi(u - i/2)] / (u^2 + 1/4) du,
k = ln(F/K). Integration: composite Gauss-Legendre on (0, U] with fine panels (vectorized) or scipy quad.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.integrate import quad, solve_ivp
from scipy.optimize import brentq
from scipy.special import ndtr


def cf_closed(z, tau, kappa, theta, xi, rho, v0):
    z = np.asarray(z, dtype=complex)
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * tau)
    D = (beta - d) / xi**2 * (1 - e) / (1 - g * e)
    C = kappa * theta / xi**2 * ((beta - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    return np.exp(C + D * v0)


def cd_closed(z, tau, kappa, theta, xi, rho):
    """(C, D) without v0: phi = exp(C + D v0)."""
    z = np.asarray(z, dtype=complex)
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * tau)
    D = (beta - d) / xi**2 * (1 - e) / (1 - g * e)
    C = kappa * theta / xi**2 * ((beta - d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
    return C, D


def cf_ode(z, tau, kappa, theta, xi, rho, v0):
    z = complex(z)

    def rhs(t, y):
        D = y[0] + 1j * y[1]
        dD = -(z * z + 1j * z) / 2 - (kappa - 1j * rho * xi * z) * D + 0.5 * xi * xi * D * D
        dC = kappa * theta * D
        return [dD.real, dD.imag, dC.real, dC.imag]

    sol = solve_ivp(rhs, (0.0, tau), [0.0, 0.0, 0.0, 0.0], rtol=1e-12, atol=1e-14, method="DOP853")
    D = sol.y[0, -1] + 1j * sol.y[1, -1]
    C = sol.y[2, -1] + 1j * sol.y[3, -1]
    return np.exp(C + D * v0)


# ----------------------------------------------------------------- BS
def bs_call(S, K, T, r, q, sig):
    S, K, T, sig = map(np.asarray, (S, K, T, sig))
    sd = sig * np.sqrt(T)
    F = S * np.exp((r - q) * T)
    d1 = np.log(F / K) / sd + 0.5 * sd
    return np.exp(-r * T) * (F * ndtr(d1) - K * ndtr(d1 - sd))


def bs_vega(S, K, T, r, q, sig):
    sd = sig * math.sqrt(T)
    F = S * math.exp((r - q) * T)
    d1 = math.log(F / K) / sd + 0.5 * sd
    return S * math.exp(-q * T) * math.sqrt(T) * math.exp(-0.5 * d1 * d1) / math.sqrt(2 * math.pi)


def iv_call(price, S, K, T, r, q, lo=1e-6, hi=5.0):
    f = lambda s: float(bs_call(S, K, T, r, q, s)) - price
    return brentq(f, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)


# ----------------------------------------------------------------- Lewis pricing
_X16, _W16 = np.polynomial.legendre.leggauss(32)


def _nodes(U, n_panels, head=12):
    h = U / n_panels
    edges = np.concatenate(([0.0], h * 0.25 ** np.arange(head, 0, -1), h * np.arange(1, n_panels + 1)))
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = 0.5 * (edges[1:] - edges[:-1])
    u = (mid[:, None] + half[:, None] * _X16[None, :]).ravel()
    w = (half[:, None] * _W16[None, :]).ravel()
    return u, w


def heston_call_gl(S, K, T, r, q, kappa, theta, xi, rho, v0, U=400.0, n_panels=800):
    """Vectorized over K (array) for one (S, T, params). Composite 32-pt GL on (0, U]."""
    K = np.atleast_1d(np.asarray(K, float))
    u, w = _nodes(U, n_panels)
    phi = cf_closed(u - 0.5j, T, kappa, theta, xi, rho, v0)
    k = np.log(S / K) + (r - q) * T
    integrand = np.real(np.exp(1j * np.outer(k, u)) * phi[None, :]) / (u * u + 0.25)
    I = integrand @ w
    return S * math.exp(-q * T) - np.sqrt(S * K) * math.exp(-(r + q) * T / 2) / math.pi * I


def heston_call_quad(S, K, T, r, q, kappa, theta, xi, rho, v0, cf=cf_closed):
    k = math.log(S / K) + (r - q) * T

    def f(u):
        return (np.exp(1j * u * k) * cf(u - 0.5j, T, kappa, theta, xi, rho, v0)).real / (u * u + 0.25)

    tot = 0.0
    a = 0.0
    for b in (0.5, 2, 8, 32, 128, 512, 2048):
        val, err = quad(f, a, b, limit=2000, epsabs=1e-15, epsrel=1e-13)
        tot += val
        a = b
    return S * math.exp(-q * T) - math.sqrt(S * K) * math.exp(-(r + q) * T / 2) / math.pi * tot


def int_var(kappa, theta, v0, T):
    return theta * T + (v0 - theta) * (1 - math.exp(-kappa * T)) / kappa


def var_int_var(kappa, theta, xi, v0, T):
    """Var(Int_0^T v dt) for CIR (closed form via the Laplace exponent's second derivative)."""
    from numpy import exp
    k = kappa
    # Var = xi^2 * [ v0 * a(T) + theta * b(T) ]
    a = (1 - 2 * k * T * exp(-k * T) - exp(-2 * k * T)) / k**3
    b = (2 * k * T - 5 + 4 * exp(-k * T) * (2 + k * T) - 3 * exp(-2 * k * T) + 4 * exp(-k * T) * 0) / (2 * k**3)
    return xi**2 * (v0 * a + theta * b)
