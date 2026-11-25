"""Probe 10: spec §6.6 'smile generation produces a convex IV smile for OTM wings' check; MFIV vs ATM start."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from merton_ref import merton, iv
S, r, q = 100.0, 0.03, 0.01
for th in ([0.15, 0.5, -0.10, 0.15], [0.2, 1.0, 0.0, 0.3], [0.1, 0.1, -0.3, 0.05], [0.2, 2.0, 0.05, 0.05]):
    for T in (0.1, 0.25, 1.0, 3.0):
        F = S * np.exp((r - q) * T)
        x = np.linspace(-0.4, 0.4, 81)
        K = F * np.exp(x)
        v = np.array([iv(merton(S, k, T, r, q, *th, "put" if k < F else "call")[0], S, k, T, r, q,
                         "put" if k < F else "call") for k in K])
        d2 = v[2:] - 2 * v[1:-1] + v[:-2]
        ok = np.isfinite(d2)
        neg = x[1:-1][ok & (d2 < -1e-9)]
        print(f"theta={th} T={T}: min IV {np.nanmin(v):.4f} at x={x[np.nanargmin(v)]:+.2f}; concave points (x in [-.4,.4]): "
              f"{neg.size} {'' if neg.size==0 else f'range [{neg.min():+.2f},{neg.max():+.2f}] min d2/dx2={np.nanmin(d2)/(x[1]-x[0])**2:.3g}'}")
