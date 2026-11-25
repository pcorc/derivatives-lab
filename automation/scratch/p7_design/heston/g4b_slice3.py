import math, time
import numpy as np
from scipy.optimize import least_squares
from g4_lib import TRUE, NAMES, grid, model_iv
def jac(p, g, idx, h=1e-6):
    J = []
    for i in idx:
        e = np.zeros(5); e[i] = h * max(1.0, abs(p[i]))
        J.append((model_iv(p + e, g) - model_iv(p - e, g)) / (2 * e[i]))
    return np.array(J).T
for T in (0.1, 0.5):
    g = grid([T]); idx = [2, 3, 4]
    J = jac(TRUE, g, idx)
    se = 0.0025 * np.sqrt(np.diag(np.linalg.inv(J.T @ J)))
    sv = np.linalg.svd(J, compute_uv=False)
    print(f"slice T={T}, kappa/theta frozen: cond(J) {sv[0]/sv[-1]:.2e}; SE @0.25vp: " +
          ", ".join(f"{NAMES[i]} {s:.3g} ({s/abs(TRUE[i])*100:.1f}%)" for i, s in zip(idx, se)))
# noise-free joint round trip
LB = np.array([0.01, 1e-4, 0.01, -0.999, 1e-4]); UB = np.array([20.0, 1.0, 3.0, 0.999, 1.0])
g = grid([0.1, 0.25, 0.5, 1.0, 2.0]); iv = model_iv(TRUE, g)
t0 = time.time()
res = least_squares(lambda p: model_iv(p, g) - iv, np.array([1.0, 0.06, 0.8, -0.3, 0.05]), bounds=(LB, UB),
                    x_scale=np.array([1, .01, .1, .1, .01]), xtol=1e-12, ftol=1e-14, gtol=1e-14, max_nfev=300)
print(f"noise-free joint round trip: {res.x}  rel err {np.abs(res.x/TRUE-1)}  max |res| {np.max(np.abs(res.fun)):.1e} "
      f"nfev {res.nfev} ({time.time()-t0:.1f}s)")
# Eq. 27 parametric VRP golden
kP, thP, lam, v0, tau = 3.0, 0.03, -1.0, 0.04, 1.0
kQ, thQ = kP + lam, kP * thP / (kP + lam)
EQ = thQ * tau + (v0 - thQ) * (-math.expm1(-kQ * tau)) / kQ
EP = thP * tau + (v0 - thP) * (-math.expm1(-kP * tau)) / kP
print(f"Eq.27: kappa*={kQ} theta*={thQ:.12f}; E^Q[Int v]={EQ:.12f} E^P[Int v]={EP:.12f} model VRP (per year) {(EQ-EP)/tau:.12f}")
