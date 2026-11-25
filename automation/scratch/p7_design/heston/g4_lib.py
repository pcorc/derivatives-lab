"""G4: Heston calibration identifiability (per-slice vs joint) and a small synthetic recovery check.
IV-space residuals, independent pricer (Lewis alpha=1/2, composite GL), brentq IV.
"""
import math
import time
import numpy as np
from scipy.optimize import least_squares
from hlib import heston_call_gl, heston_call_quad, iv_call, bs_vega

TRUE = np.array([2.0, 0.04, 0.5, -0.7, 0.03])   # kappa, theta, xi, rho, v0
NAMES = ("kappa", "theta", "xi", "rho", "v0")
S, r, q = 100.0, 0.03, 0.01
Z = np.array([-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5])


def grid(taus):
    out = []
    for T in taus:
        F = S * math.exp((r - q) * T)
        out.append((T, F * np.exp(Z * 0.2 * math.sqrt(T))))
    return out


def model_iv(p, g, U=250.0, n_panels=250):
    kap, th, xi, rho, v0 = p
    ivs = []
    for T, K in g:
        c = heston_call_gl(S, K, T, r, q, kap, th, xi, rho, v0, U=U, n_panels=n_panels)
        ivs.extend(iv_call(ci, S, ki, T, r, q) for ci, ki in zip(c, K))
    return np.array(ivs)


# accuracy of the light GL rule vs quad at the true params (T = 0.1 short end)
g0 = grid([0.1])
c_l = heston_call_gl(S, g0[0][1], 0.1, r, q, *TRUE, U=250.0, n_panels=250)
c_q = np.array([heston_call_quad(S, k, 0.1, r, q, *TRUE) for k in g0[0][1]])
print("light GL vs quad at T=0.1: max |diff| %.2e" % np.max(np.abs(c_l - c_q)))


def jac(p, g, h=1e-6):
    J = []
    for i in range(5):
        e = np.zeros(5); e[i] = h * max(1.0, abs(p[i]))
        J.append((model_iv(p + e, g) - model_iv(p - e, g)) / (2 * e[i]))
    return np.array(J).T
