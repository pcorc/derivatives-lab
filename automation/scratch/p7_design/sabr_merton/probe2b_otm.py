"""Probe 2b: same exact beta=1 mixing MC, OTM options (puts below f), n=256 vs 512 quadrature."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from sabr_ref import hagan

def black_und(F, K, s, w):
    d1 = np.log(F / K) / s + 0.5 * s
    return w * (F * ndtr(w * d1) - K * ndtr(w * (d1 - s)))

def implied(c, f, K, T, w):
    return brentq(lambda v: black_und(f, K, v * np.sqrt(T), w) - c, 1e-6, 5.0, xtol=1e-15)

def run(f, T, a0, rho, nu, Ks, M, n, seed, batch=20_000):
    rng = np.random.default_rng(seed)
    dt = T / n; w = np.where(Ks < f, -1.0, 1.0)
    acc = np.zeros(len(Ks)); acc2 = np.zeros(len(Ks)); cnt = 0
    for _ in range(M // batch):
        Z = rng.standard_normal((batch // 2, n)); Z = np.vstack([Z, -Z])
        W = np.cumsum(Z * np.sqrt(dt), axis=1); t = np.arange(1, n + 1) * dt
        al = np.hstack([np.full((batch, 1), a0), a0 * np.exp(nu * W - 0.5 * nu**2 * t)])
        a2 = al**2
        V = dt * (a2[:, 1:-1].sum(axis=1) + 0.5 * (a2[:, 0] + a2[:, -1]))
        Feff = f * np.exp(rho * (al[:, -1] - a0) / nu - 0.5 * rho**2 * V)
        s = np.sqrt((1 - rho**2) * V)
        pay = black_und(Feff[:, None], Ks[None, :], s[:, None], w[None, :])
        h = batch // 2; Y = 0.5 * (pay[:h] + pay[h:])
        acc += Y.sum(0); acc2 += (Y**2).sum(0); cnt += h
    m = acc / cnt
    return m, np.sqrt((acc2 / cnt - m**2) / (cnt - 1)), w

for (f, T, a0, rho, nu) in [(100.0, 1.0, 0.2, 0.0, 0.3), (100.0, 1.0, 0.2, -0.5, 0.5)]:
    Ks = np.array([70, 80, 90, 100, 110, 125, 140], float)
    m1, se1, w = run(f, T, a0, rho, nu, Ks, 200_000, 256, 7)
    m2, se2, _ = run(f, T, a0, rho, nu, Ks, 200_000, 512, 7)
    print(f"\nbeta=1 f={f} T={T} alpha={a0} rho={rho} nu={nu}")
    for i, K in enumerate(Ks):
        iv1 = implied(m1[i], f, K, T, w[i]); iv2 = implied(m2[i], f, K, T, w[i])
        s = iv2 * np.sqrt(T); d1 = np.log(f / K) / s + 0.5 * s
        vega = f * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(T)
        hv = float(hagan(K, f, T, a0, 1.0, rho, nu))
        print(f"K={K:4.0f} iv(n256)={iv1:.6f} iv(n512)={iv2:.6f} se_iv={se2[i]/vega:.1e} hagan={hv:.6f} "
              f"hagan-exact={hv-iv2:+.2e}")
