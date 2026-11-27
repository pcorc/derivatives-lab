import time, sys, numpy as np
sys.path.insert(0, r"<scratch>\p7_inventory\tree\src")
from dlab.models import heston
import dlab
print(dlab.__file__)
p = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
for T in (1/365, 0.25, 1.0):
    for n in (241, 2050, 6150):
        K = np.linspace(60, 140, n)
        t0 = time.perf_counter(); r = heston.price(100.0, K, T, 0.03, 0.01, "call", **p); t1 = time.perf_counter()
        rg = heston.price(100.0, K, T, 0.03, 0.01, "call", greeks=True, **p); t2 = time.perf_counter()
        d = r.diagnostics
        print(f"T={T:.4f} n={n}: price {1e3*(t1-t0):.1f} ms, greeks {1e3*(t2-t1):.1f} ms, nodes={d.get('n_nodes')}, nref={d.get('n_refinements')}")
