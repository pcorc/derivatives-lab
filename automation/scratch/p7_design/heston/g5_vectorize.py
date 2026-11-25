"""G5: vectorization baselines (read-only timing of dlab) and exact identities usable as vectorization tests.
(i) homogeneity: V(S_i, K) = (S_i / S0) V(S0, K S0 / S_i)  (r, q, tau scalars)
(ii) CF factorization: phi(u; tau, v0) = exp(C(u; tau) + D(u; tau) v0): one (C, D) table per (tau, kappa, theta, xi, rho).
"""
import math, time
import numpy as np
from hlib import cd_closed, cf_closed, heston_call_gl
from dlab.models import heston as H
P = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
S_grid = np.linspace(70.0, 140.0, 241)
t0 = time.time()
loop = np.array([H.price(s, 100.0, 0.5, 0.03, 0.01, "call", **P).price for s in S_grid])
t_loop = time.time() - t0
t0 = time.time()
Kv = 100.0 * 100.0 / S_grid
via_k = S_grid / 100.0 * H.price(100.0, Kv, 0.5, 0.03, 0.01, "call", **P).price
t_k = time.time() - t0
print(f"241-spot loop (scalar dlab calls): {t_loop*1e3:.0f} ms; via homogeneity + one K-vector call: {t_k*1e3:.1f} ms; "
      f"max diff {np.max(np.abs(loop - via_k)):.2e}")
t0 = time.time()
loop_g = [H.price(100.0, 100.0, 0.5, 0.03, 0.01, "call", greeks=True, **P) for _ in range(20)]
print(f"scalar call with greeks=True: {(time.time()-t0)/20*1e3:.1f} ms/call")
# v0 grid: factorization exactness
u = np.linspace(0.01, 50, 7) - 0.5j
C, D = cd_closed(u, 0.5, 2.0, 0.04, 0.5, -0.7)
for v0 in (0.01, 0.03, 0.09):
    a = np.exp(C + D * v0); b = cf_closed(u, 0.5, 2.0, 0.04, 0.5, -0.7, v0)
    print(f"v0={v0}: |exp(C + D v0) - phi| max {np.max(np.abs(a-b)):.1e}")
# tau-scaling identity as a tau-vectorization test (exact), dlab read-only
T = np.array([0.1, 0.5, 2.0])
for c in (4.0,):
    a = np.array([H.price(100.0, 100.0, t, 0.03, 0.01, "call", **P).price for t in T])
    Ps = dict(kappa=P["kappa"]/c, theta=P["theta"]/c, xi=P["xi"]/c, rho=P["rho"], v0=P["v0"]/c)
    b = np.array([H.price(100.0, 100.0, c*t, 0.03/c, 0.01/c, "call", **Ps).price for t in T])
    print(f"dlab tau-scaling identity c={c}: max |diff| {np.max(np.abs(a-b)):.2e}")
