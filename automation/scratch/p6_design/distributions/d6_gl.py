"""Fixed composite Gauss-Legendre law pricer (vectorized over strikes): accuracy + speed (numpy/scipy only).

OTM side integrated directly: call for k >= 0 on [z_k, z_hi], put for k < 0 on [z_lo, z_k]. Panels of
fixed width in z (deterministic node layout => smooth in S, K, sigma, T for FD Greeks).
"""
import math
import time
import numpy as np
from scipy import special

from d3_pricing import bs, laplace_price

xg, wg = np.polynomial.legendre.leggauss(32)
N = special.ndtr


def gl_integral(logf, a, b, panel=0.5):
    """sum over panels of int_a^b exp(logf(z)) dz; a, b arrays (n,), vectorized."""
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    L = np.maximum(b - a, 0.0)
    m = np.maximum(np.ceil(L / panel).astype(int), 1)
    M = int(m.max())
    j = np.arange(M)
    h = (L / m)[:, None]                              # panel width per strike
    lo = a[:, None] + j[None, :] * h                  # (n, M)
    z = lo[..., None] + 0.5 * h[..., None] * (xg + 1.0)  # (n, M, 32)
    w = 0.5 * h[..., None] * wg
    mask = (j[None, :] < m[:, None])[..., None]
    vals = np.where(mask, np.exp(logf(z)) * w, 0.0)
    return vals.sum(axis=(1, 2))


def normal_law_prices(S, K, T, r, sig, q, z_tail=8.5):
    K = np.asarray(K, float)
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sig * math.sqrt(T)
    mu = -0.5 * s * s
    k = np.log(K / F)
    zk = (k - mu) / s
    z_hi = s + z_tail    # share tail N(-(z_hi - s)) and Q tail both < ~1e-17
    z_lo = -z_tail
    logphi = lambda z: -0.5 * z * z - 0.5 * math.log(2 * math.pi)
    call = k >= 0
    a = np.where(call, zk, z_lo)
    b = np.where(call, z_hi, zk)
    I1 = gl_integral(lambda z: mu + s * z + logphi(z), a, b)
    P = gl_integral(logphi, a, b)
    otm = np.where(call, DF * (F * I1 - K * P), DF * (K * P - F * I1))
    callp = np.where(call, otm, otm + DF * (F - K))
    putp = np.where(call, otm - DF * (F - K), otm)
    return callp, putp


if __name__ == '__main__':
    S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
    K = np.linspace(40, 250, 1000)
    t0 = time.perf_counter()
    c, p = normal_law_prices(S, K, T, r, sig, q)
    t1 = time.perf_counter()
    cb = np.array([bs(S, k_, T, r, sig, q) for k_ in K])
    pb = np.array([bs(S, k_, T, r, sig, q, "put") for k_ in K])
    print(f"1000 strikes: {1e3*(t1-t0):.1f} ms; max|call-BS|={np.max(np.abs(c-cb)):.2e} max|put-BS|={np.max(np.abs(p-pb)):.2e}")
    F = S * math.exp((r - q) * T)
    otm = np.where(K >= F, c, p)
    otmb = np.where(K >= F, cb, pb)
    big = otmb > 1e-13 * F
    print(f"max rel err of OTM price where OTM >= 1e-13 F: {np.max(np.abs(otm[big]-otmb[big])/otmb[big]):.2e}")
    # long maturity / high vol
    for (TT, ss) in ((5.0, 0.6), (0.01, 0.2), (2.0, 1.2)):
        Kg = np.array([30.0, 80.0, 100.0, 125.0, 300.0])
        c2, p2 = normal_law_prices(S, Kg, TT, r, ss, q)
        cb2 = np.array([bs(S, k_, TT, r, ss, q) for k_ in Kg])
        print(f"T={TT} sig={ss}: max|call-BS|={np.max(np.abs(c2-cb2)):.2e}")
