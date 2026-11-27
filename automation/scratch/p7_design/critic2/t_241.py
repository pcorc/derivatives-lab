import time, sys, numpy as np
sys.path.insert(0, r"<scratch>\p7_inventory\tree\src")
from dlab.models import heston
p = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
S = np.linspace(80, 120, 241)
heston.price(100.0, 100.0, 1.0, 0.03, 0.01, "call", **p)
for T in (1/365, 7/365, 0.25, 1.0, 5.0):
    K = 100.0 * 100.0 / S
    ts=[];tg=[]
    for _ in range(3):
        t0=time.perf_counter(); heston.price(100.0, K, T, 0.03, 0.01, "call", **p); t1=time.perf_counter()
        heston.price(100.0, K, T, 0.03, 0.01, "call", greeks=True, **p); t2=time.perf_counter()
        ts.append(t1-t0); tg.append(t2-t1)
    print(f"T={T:.4f}: price min {1e3*min(ts):.1f} ms, greeks min {1e3*min(tg):.1f} ms")
t0=time.perf_counter(); heston.price(100.0, 100.0, 1.0, 0.03, 0.01, "call", greeks=True, **p); print("1 strike greeks", 1e3*(time.perf_counter()-t0))
