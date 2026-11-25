"""Critic's own Heston reference (no dlab import): Gatheral CF of x = ln(S_T/F), Lewis u - i/2 contour,
scipy quad. Used to recheck the P7 contract's Heston goldens."""
import numpy as np
from scipy import integrate, optimize
from scipy.special import ndtr
from math import log, sqrt, exp, pi


def cf_x(u, T, kappa, theta, xi, rho, v0):
    """E[exp(i u x)], x = ln(S_T/F); Albrecher 'little trap' form. u complex."""
    iu = 1j * u
    b = kappa - rho * xi * iu
    d = np.sqrt(b * b + xi * xi * (u * u + iu))
    g = (b - d) / (b + d)
    e = np.exp(-d * T)
    C = kappa * theta / xi**2 * ((b - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (b - d) / xi**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


def call(S, K, T, r, q, kappa, theta, xi, rho, v0):
    F = S * exp((r - q) * T)
    k = log(K / F)

    def f(u):
        z = u - 0.5j
        val = np.exp(-1j * u * k) * cf_x(z, T, kappa, theta, xi, rho, v0) / (u * u + 0.25)
        return val.real

    I, err = integrate.quad(f, 0, np.inf, limit=2000, epsabs=1e-14, epsrel=1e-13)
    return exp(-r * T) * (F - sqrt(F * K) / pi * I)


def put(S, K, T, r, q, *p):
    return call(S, K, T, r, q, *p) - S * exp(-q * T) + K * exp(-r * T)


def bs(S, K, T, r, sig, q=0.0, right="call"):
    if sig <= 0:
        F = S * exp((r - q) * T)
        return exp(-r * T) * max(F - K, 0) if right == "call" else exp(-r * T) * max(K - F, 0)
    d1 = (log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * sqrt(T))
    d2 = d1 - sig * sqrt(T)
    c = S * exp(-q * T) * ndtr(d1) - K * exp(-r * T) * ndtr(d2)
    return c if right == "call" else c - S * exp(-q * T) + K * exp(-r * T)


def bs_vega(S, K, T, r, sig, q=0.0):
    d1 = (log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * sqrt(T))
    return S * exp(-q * T) * exp(-0.5 * d1 * d1) / sqrt(2 * pi) * sqrt(T)


def iv(price, S, K, T, r, q=0.0, right="call"):
    f = lambda s: bs(S, K, T, r, s, q, right) - price
    return optimize.brentq(f, 1e-6, 5.0, xtol=1e-15, rtol=1e-15, maxiter=500)


if __name__ == "__main__":
    # HE-G4 xi = 0 closed forms (S 100, K 110, T 1, r .03, q 0, kappa 1.5, theta .05, v0 .03)
    S, K, T, r, q, ka, th, v0 = 100.0, 110.0, 1.0, 0.03, 0.0, 1.5, 0.05, 0.03
    vbar = th + (v0 - th) * (1 - exp(-ka * T)) / (ka * T)
    sb = sqrt(vbar)
    p0 = bs(S, K, T, r, sb, q)
    vg = bs_vega(S, K, T, r, sb, q)
    dV_dvbar = vg / (2 * sb)
    w_v0 = (1 - exp(-ka * T)) / (ka * T)
    dv0 = dV_dvbar * w_v0
    dth = dV_dvbar * (1 - w_v0)
    print("HE-G4 price", repr(p0), "vbar", repr(vbar))
    print("  dv0", repr(dv0), "dtheta", repr(dth), "parallel_var", repr(dv0 + dth))
    print("  vega_sqrt_v0", repr(2 * sqrt(v0) * dv0), "d_sqrt_theta", repr(2 * sqrt(th) * dth),
          "parallel_vol", repr(2 * sqrt(v0) * dv0 + 2 * sqrt(th) * dth))
    # dkappa: dvbar/dkappa
    e = exp(-ka * T)
    dvbar_dk = (v0 - th) * (T * e * ka * T - (1 - e) * T) / (ka * T) ** 2
    print("  dkappa", repr(dV_dvbar * dvbar_dk))
    # one-sided dxi at xi -> 0+ with rho -.6: FD of the CF pricer at small xi vs xi = 0
    for h in (1e-3, 1e-4, 2e-5):
        ph = call(S, K, T, r, q, ka, th, h, -0.6, v0)
        print("  dxi one-sided h", h, (ph - p0) / h)
