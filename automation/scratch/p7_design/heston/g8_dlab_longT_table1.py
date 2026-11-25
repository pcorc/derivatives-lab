"""G8: (a) read-only: dlab adaptive pricer at long T vs the independent pricer (FJ test feasibility);
(b) P8 Table-1 anchors re-derived (HP-05/MS-01) as a pricer cross-check; (c) rho=0 IV symmetry (HP-03)."""
import math, time
import numpy as np
from hlib import heston_call_quad, heston_call_gl, iv_call, bs_call, cf_closed
P = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
from dlab.models import heston as H
for T in (30.0, 60.0, 120.0, 240.0):
    t0 = time.time(); res = H.price(100.0, 100.0, T, 0.0, 0.0, "call", **P); dt = time.time() - t0
    mine = heston_call_quad(100.0, 100.0, T, 0.0, 0.0, **P)
    print(f"T={T}: dlab {res.price:.12f} mine {mine:.12f} diff {res.price-mine:+.2e} conv {res.diagnostics['quad_converged']} "
          f"n_nodes {res.diagnostics['n_nodes']} ({dt*1e3:.0f} ms)  IV {iv_call(mine,100,100,T,0,0):.10f}")
# (b) Table 1: kappa 2, theta .01, v0 .01, xi .1, T .5, r 0, K 100
for rho in (-0.5, 0.5):
    p = dict(kappa=2.0, theta=0.01, xi=0.1, rho=rho, v0=0.01)
    # var of ln S_T from CF cumulants: k2 = -(d2/du2) log phi at 0 via complex-step-free central difference
    h = 1e-3
    lp = lambda u: np.log(complex(cf_closed(u, 0.5, **p)))
    k1 = ((lp(h) - lp(-h)) / (2j * h)).real
    k2 = (-(lp(h) - 2 * lp(0.0 + 0j) + lp(-h)) / h**2).real
    sd = math.sqrt(k2)
    print(f"Table1 rho={rho:+}: sd(ln S_T) {sd*100:.4f}%  BS ATM at matched {float(bs_call(100,100,.5,0,0,sd/math.sqrt(.5))):.4f}  "
          f"Heston ATM {heston_call_quad(100,100,.5,0,0,**p):.4f}")
# (c) rho = 0 smile symmetry in k = ln(K/F) (HP-03), xi .4 Table-1 base
p = dict(kappa=2.0, theta=0.01, xi=0.4, rho=0.0, v0=0.01); T = 0.5; F = 100.0
for k in (0.05, 0.1, 0.2):
    a = iv_call(heston_call_quad(100, F*math.exp(k), T, 0, 0, **p), 100, F*math.exp(k), T, 0, 0)
    b = iv_call(heston_call_quad(100, F*math.exp(-k), T, 0, 0, **p), 100, F*math.exp(-k), T, 0, 0)
    print(f"rho=0 symmetry k=+-{k}: iv(+k) {a:.12f} iv(-k) {b:.12f} diff {a-b:+.2e}")
