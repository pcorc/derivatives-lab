"""x_max relative to the strike: z_hi = max(s + z_abs, z_k + z_rel); IV flatness of the Normal law (numpy/scipy only)."""
import math
import numpy as np
from scipy import optimize, special
from d8_otm_oracle import bs_otm

xg, wg = np.polynomial.legendre.leggauss(32)

def otm_price(S, K, T, r, sig, q, z_abs=8.5, z_rel=12.0, panel=0.5):
    K = np.asarray(K, float)
    F = S * math.exp((r - q) * T); DF = math.exp(-r * T); s = sig * math.sqrt(T); mu = -0.5 * s * s
    k = np.log(K / F); zk = (k - mu) / s; call = k >= 0
    a = np.where(call, zk, np.minimum(-z_abs, zk - z_rel))
    b = np.where(call, np.maximum(s + z_abs, zk + z_rel), zk)
    L = b - a; m = np.maximum(np.ceil(L / panel).astype(int), 1); M = int(m.max()); j = np.arange(M)
    h = (L / m)[:, None]; lo = a[:, None] + j[None, :] * h
    z = lo[..., None] + 0.5 * h[..., None] * (xg + 1.0); w = 0.5 * h[..., None] * wg
    mask = (j[None, :] < m[:, None])[..., None]
    g = np.abs(np.expm1(mu + s * z - k[:, None, None])) * np.exp(-0.5 * z * z - 0.5 * math.log(2 * math.pi))
    return DF * K * np.where(mask, g * w, 0.0).sum(axis=(1, 2)), call

S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
F = S * math.exp((r - q) * T)
K = np.linspace(30, 300, 541)
ref = np.array([bs_otm(S, k_, T, r, sig, q) for k_ in K])
for zr in (0.0, 12.0):
    otm, call = otm_price(S, K, T, r, sig, q, z_rel=zr if zr else -1e9)
    for floor in (1e-300, 1e-16, 1e-12):
        sel = ref >= floor * F
        print(f"z_rel={zr}: OTM >= {floor:g} F ({sel.sum()}): max rel err {np.max(np.abs(otm[sel]-ref[sel])/ref[sel]):.2e}")
otm, call = otm_price(S, K, T, r, sig, q)
dev = 0.0; n = 0
for pp, k_ in zip(otm, K):
    if pp >= 1e-14 * F:
        f = lambda v: math.log(bs_otm(S, k_, T, r, v, q)) - math.log(pp)
        dev = max(dev, abs(optimize.brentq(f, 0.05, 1.0, xtol=1e-17, rtol=1e-15, maxiter=500) - sig)); n += 1
print(f"Normal-law IV flatness, OTM >= 1e-14 F (n={n}): max |IV - sigma| = {dev:.2e}")
