"""G9: BS-equivalent (sigma-kind) vega at the Heston-implied vol; HP-04 short-maturity ATM skew seed check."""
import math
import numpy as np
from hlib import heston_call_gl, heston_call_quad, iv_call, bs_vega
P = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
S, T, r, q = 100.0, 0.75, 0.04, 0.015
for K in (80.0, 100.0, 120.0):
    c = float(heston_call_gl(S, np.array([K]), T, r, q, **P)[0])
    iv = iv_call(c, S, K, T, r, q)
    print(f"K={K}: Heston price {c:.10f}  model IV {iv:.10f}  BS vega at model IV {bs_vega(S, K, T, r, q, iv):.10f}")
# HP-04: kappa 2, theta = v0 = .01, xi .25, rho -.7; slope d iv / dk at k = ln(K/F) = 0, target rho xi /(4 sqrt v0) = -0.4375
p = dict(kappa=2.0, theta=0.01, xi=0.25, rho=-0.7, v0=0.01)
for tau in (0.01, 0.05, 0.25):
    h = 0.002 * math.sqrt(tau / 0.01)
    ivs = [iv_call(heston_call_quad(100.0, 100.0 * math.exp(k), tau, 0, 0, **p), 100.0, 100.0 * math.exp(k), tau, 0, 0)
           for k in (-h, h)]
    print(f"tau={tau}: ATM skew d iv/dk = {(ivs[1]-ivs[0])/(2*h):.4f}  (rho xi/(4 sqrt v0) = {p['rho']*p['xi']/(4*math.sqrt(p['v0'])):.4f})")
