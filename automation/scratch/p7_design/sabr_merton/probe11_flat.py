"""Probe 11: Merton fit to a flat BS smile (no jumps): boundary lam -> 0, singular Jacobian."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import least_squares
from merton_ref import merton, iv, bs, bs_vega
S, r, q = 100.0, 0.03, 0.01
LB = np.array([0.01, 0.0, -1.0, 0.01]); UB = np.array([2.0, 5.0, 1.0, 1.0])
rows = []
for T in (0.25, 0.5, 1.0):
    F = S * np.exp((r - q) * T)
    for k in F * np.array([0.8, 0.9, 1.0, 1.1, 1.2]):
        rows.append((T, k, "put" if k < F else "call"))
mkt = np.full(len(rows), 0.2)
w = np.array([bs_vega(S, k, T, r, q, 0.2) for T, k, _ in rows]); w /= w.max()
def res(th):
    return np.sqrt(w) * (np.array([iv(merton(S, k, T, r, q, *th, rt)[0], S, k, T, r, q, rt) for T, k, rt in rows]) - mkt)
for x0 in ([0.1446, 0.5, -0.05, 0.15], [0.19, 0.1, 0.0, 0.05]):
    sol = least_squares(res, x0, bounds=(LB, UB), x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14, diff_step=1e-7)
    th = sol.x
    jv = th[1] * (th[2]**2 + th[3]**2)
    sv = np.linalg.svd(sol.jac, compute_uv=False)
    print(f"x0={x0}: theta={th}, lam*(mu^2+d^2)={jv:.2e}, max|res|={np.abs(sol.fun).max():.1e}, sv={sv}, active={sol.active_mask}, status {sol.status}")
