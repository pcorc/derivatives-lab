"""G10: HP-01/HP-22 negative control - original (paper, +d) CF form vs stable form on tau in [0.1, 15] (300 pts).
Same Lewis alpha=1/2 integrator and nodes for both; second differences as the continuity statistic."""
import math
import numpy as np
from hlib import cf_closed, _nodes

def cf_orig(z, tau, kappa, theta, xi, rho, v0):
    z = np.asarray(z, dtype=complex)
    beta = kappa - 1j * rho * xi * z
    d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
    g = (beta + d) / (beta - d)
    with np.errstate(all="ignore"):
        e = np.exp(d * tau)
        D = (beta + d) / xi**2 * (1 - e) / (1 - g * e)
        C = kappa * theta / xi**2 * ((beta + d) * tau - 2.0 * np.log((1 - g * e) / (1 - g)))
        return np.exp(C + D * v0)

def price(cf, T, p, S=100.0, K=100.0):
    u, w = _nodes(300.0, 600)
    phi = cf(u - 0.5j, T, **p)
    I = np.sum(w * np.real(np.exp(1j * u * math.log(S / K)) * phi) / (u * u + 0.25))
    return S - math.sqrt(S * K) / math.pi * I

taus = np.linspace(0.1, 15.0, 300)
for p in (dict(kappa=0.5, theta=0.04, xi=1.0, rho=-0.9, v0=0.04),
          dict(kappa=1.5, theta=0.04, xi=1.5, rho=-0.7, v0=0.04),
          dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)):
    st = np.array([price(cf_closed, t, p) for t in taus])
    og = np.array([price(cf_orig, t, p) for t in taus])
    d2s = np.abs(np.diff(st, 2)); fin = np.isfinite(og)
    d2o = np.abs(np.diff(np.where(fin, og, np.nan), 2))
    print(f"{p}: stable max|d1| {np.max(np.abs(np.diff(st))):.3f} max|d2| {np.max(d2s):.2e}; "
          f"original NaN {np.count_nonzero(~fin)}, max|orig-stable| {np.nanmax(np.abs(og-st)):.3f}, "
          f"max|d2| {np.nanmax(d2o) if np.any(np.isfinite(d2o)) else float('nan'):.3f}")
