"""Payoff-form OTM integral (no cancellation): call = DF*K*int_{z_k}^{z_hi} expm1(x - k) f_Z dz,
put = DF*K*int_{z_lo}^{z_k} -expm1(x - k) f_Z dz, x = mu + s z. IV via own brentq (numpy/scipy only)."""
import math
import numpy as np
from scipy import optimize, special
from d3_pricing import bs
from d6_gl import gl_integral

def normal_law_otm(S, K, T, r, sig, q, z_tail=8.5):
    K = np.asarray(K, float)
    F = S * math.exp((r - q) * T); DF = math.exp(-r * T); s = sig * math.sqrt(T); mu = -0.5 * s * s
    k = np.log(K / F); zk = (k - mu) / s
    logphi = lambda z: -0.5 * z * z - 0.5 * math.log(2 * math.pi)
    call = k >= 0
    a = np.where(call, zk, -z_tail); b = np.where(call, s + z_tail, zk)
    # integrate sign * expm1(mu + s z - k) * phi(z); positive integrand on the OTM side
    kk = k  # per strike
    def integ(a, b):
        out = np.empty(len(a))
        # vectorized: reuse gl_integral with a log of |expm1| (positive on the OTM side)
        return out
    xg, wg = np.polynomial.legendre.leggauss(32)
    L = b - a; m = np.maximum(np.ceil(L / 0.5).astype(int), 1); M = int(m.max()); j = np.arange(M)
    h = (L / m)[:, None]; lo = a[:, None] + j[None, :] * h
    z = lo[..., None] + 0.5 * h[..., None] * (xg + 1.0); w = 0.5 * h[..., None] * wg
    mask = (j[None, :] < m[:, None])[..., None]
    g = np.abs(np.expm1(mu + s * z - kk[:, None, None])) * np.exp(logphi(z))
    I = np.where(mask, g * w, 0.0).sum(axis=(1, 2))
    return DF * K * I, call, F

if __name__ == '__main__':
    S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
    K = np.linspace(30, 300, 541)
    otm, call, F = normal_law_otm(S, K, T, r, sig, q)
    ref = np.array([bs(S, k_, T, r, sig, q, "call" if c else "put") for k_, c in zip(K, call)])
    for floor in (1e-16, 1e-14, 1e-12, 1e-10):
        sel = ref >= floor * F
        print(f"OTM >= {floor:g} F ({sel.sum()} strikes): max rel err {np.max(np.abs(otm[sel]-ref[sel])/ref[sel]):.2e}")
    # IV round trip (own brentq on BS) on the payoff-form prices
    def iv(p, K_, right):
        lo, hi = 1e-4, 3.0
        f = lambda v: math.log(bs(S, K_, T, r, v, q, right)) - math.log(p)
        return optimize.brentq(f, lo, hi, xtol=1e-16, rtol=1e-15, maxiter=500)
    dev = []
    for p, k_, c in zip(otm, K, call):
        if p >= 1e-12 * F:
            dev.append(abs(iv(p, k_, "call" if c else "put") - sig))
    print("Normal-law smile max |IV - sigma| (OTM >= 1e-12 F):", max(dev), " n =", len(dev))
