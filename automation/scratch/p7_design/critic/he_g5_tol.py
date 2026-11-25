"""Critic probe: does the committed heston.price(greeks=True) bump scheme (the one HE5 says price_grid
reuses: h = min(h_abs, 1%), theta step 1e-3 T) meet the HE-G5 rtol 2e-6 against the contract's
oracle FD (h 1e-5) goldens?  Also the Euler identity and rho_r + eps = -tau V."""
import numpy as np
from dlab.models import heston as dh
S, T, r, q = 100.0, 0.75, 0.04, 0.015
p = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
K = np.array([80.0, 100.0, 120.0])
gold = {
 "dv0": [17.3256181, 44.62131987, 16.34236791], "dtheta": [13.87277584, 45.4569472, 18.31474414],
 "dxi": [0.6735585, -1.57528167, -0.92252641], "drho": [-0.5533418, 0.15697313, 1.59105235],
 "dkappa": [-0.03170626, 0.29211281, 0.14668483], "rho": [52.94870354, 44.82864434, 7.10561356],
 "theta": [-3.22922845, -5.32979874, -1.63688633], "vega": [6.00177017, 15.45727862, 5.66116231]}
res = dh.price(S, K, T, r, q, "call", **p, greeks=True)
g = res.greeks
vals = {"dv0": g.extras["dv0"], "dtheta": g.extras["dtheta"], "dxi": g.extras["dxi"], "drho": g.extras["drho"],
        "dkappa": g.extras["dkappa"], "rho": g.rho, "theta": g.theta, "vega": g.vega}
for k, v in vals.items():
    rel = np.abs(np.asarray(v) / np.array(gold[k]) - 1)
    print("%-7s lib %s  max rel vs golden %.2e %s" % (k, np.round(v, 8), rel.max(), "FAIL(2e-6)" if rel.max() > 2e-6 else "ok"))
V = np.asarray(res.price)
eps = -T * S * np.exp(-q*T) * 0 + (-T * S * np.asarray(g.delta))
print("rho + eps + tau V:", np.asarray(g.rho) + eps + T*V, " rel", (np.asarray(g.rho) + eps + T*V)/(T*V))
lhs = -T*np.asarray(g.theta)
rhs = r*np.asarray(g.rho) + q*eps + p["kappa"]*g.extras["dkappa"] + p["theta"]*g.extras["dtheta"] + p["xi"]*g.extras["dxi"] + p["v0"]*g.extras["dv0"]
print("Euler: lhs", lhs, "rhs", rhs, "resid", lhs - rhs)
