"""Probe 2: Hagan beta=1 vs exact SABR (Romano-Touzi conditional mixing MC).

beta = 1: conditional on the alpha path, ln F_T ~ N(ln f - V/2 + rho (alpha_T - alpha_0)/nu,
(1 - rho^2) V), V = int_0^T alpha_t^2 dt, so C = E[Black(F_eff, K, sqrt((1-rho^2)V/T))] with
F_eff = f exp(rho (alpha_T - alpha_0)/nu - rho^2 V / 2). Exact up to the quadrature of V.
"""
import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr
from sabr_ref import hagan

def black_und(F, K, s):  # undiscounted Black call, s = total std
    F = np.asarray(F); s = np.asarray(s)
    d1 = np.log(F / K) / s + 0.5 * s
    return F * ndtr(d1) - K * ndtr(d1 - s)

def implied(c, f, K, T):
    return brentq(lambda v: black_und(f, K, v * np.sqrt(T)) - c, 1e-6, 5.0, xtol=1e-14)

def run(f, T, a0, rho, nu, Ks, M=120_000, n=256, seed=1, batch=20_000):
    rng = np.random.default_rng(seed)
    dt = T / n
    acc = np.zeros((len(Ks),)); acc2 = np.zeros((len(Ks),)); cnt = 0
    for _ in range(M // batch):
        Z = rng.standard_normal((batch // 2, n))
        Z = np.vstack([Z, -Z])                      # antithetic in the alpha path
        W = np.cumsum(Z * np.sqrt(dt), axis=1)
        t = np.arange(1, n + 1) * dt
        al = a0 * np.exp(nu * W - 0.5 * nu**2 * t)
        al = np.hstack([np.full((batch, 1), a0), al])
        a2 = al**2
        V = dt * (a2[:, 1:-1].sum(axis=1) + 0.5 * (a2[:, 0] + a2[:, -1]))
        Feff = f * np.exp(rho * (al[:, -1] - a0) / nu - 0.5 * rho**2 * V)
        s = np.sqrt((1 - rho**2) * V)
        pay = black_und(Feff[:, None], np.asarray(Ks)[None, :], s[:, None])
        # pair-average for SE
        h = batch // 2
        Y = 0.5 * (pay[:h] + pay[h:])
        acc += Y.sum(axis=0); acc2 += (Y**2).sum(axis=0); cnt += h
    mean = acc / cnt
    se = np.sqrt((acc2 / cnt - mean**2) / (cnt - 1))
    return mean, se

for (f, T, a0, rho, nu) in [(100.0, 1.0, 0.2, -0.5, 0.5), (100.0, 1.0, 0.2, 0.0, 0.3),
                            (100.0, 5.0, 0.2, -0.5, 0.5)]:
    Ks = np.array([70, 80, 90, 100, 110, 125, 140], float)
    res = {}
    for n in (128, 256):
        res[n] = run(f, T, a0, rho, nu, Ks, n=n)
    mean, se = res[256]
    print(f"\nf={f} T={T} alpha={a0} rho={rho} nu={nu} beta=1   (nu*sqrt(T)={nu*np.sqrt(T):.3f})")
    for i, K in enumerate(Ks):
        iv = implied(mean[i], f, K, T)
        iv128 = implied(res[128][0][i], f, K, T)
        # vega (undiscounted) for SE in vol units
        s = iv * np.sqrt(T); d1 = np.log(f / K) / s + 0.5 * s
        vega = f * np.exp(-0.5 * d1**2) / np.sqrt(2 * np.pi) * np.sqrt(T)
        hv = float(hagan(K, f, T, a0, 1.0, rho, nu))
        print(f"K={K:5.0f} exact_iv={iv:.6f} (n128 {iv128:.6f}) se_iv={se[i]/vega:.1e} "
              f"hagan={hv:.6f} diff={hv-iv:+.2e}")
