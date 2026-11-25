import math, sys, time
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import heston_call_lewis
from dlab.models import heston as dh, merton as dm
from dlab.vol.implied import implied_vol
S, r, q = 100.0, 0.03, 0.01
TRUE = np.array([1.5, 0.04, 0.6, -0.7, 0.03])
# dlab timing per slice (11 strikes)
for t in (0.1, 0.5, 2.0):
    F = S*math.exp((r-q)*t); K = F*np.exp(np.linspace(-2.5, 1.5, 11)*0.2*math.sqrt(t))
    dh.price(S, K, t, r, q, "call", *TRUE)  # warm
    t0 = time.perf_counter(); n = 20
    for _ in range(n): res = dh.price(S, K, t, r, q, "call", *TRUE)
    th = (time.perf_counter()-t0)/n
    t0 = time.perf_counter()
    for _ in range(n): dm.price(S, K, t, r, 0.15, q, "call", lam=0.6, mu_j=-0.12, delta=0.10) if 'lam' in dm.price.__code__.co_varnames else None
    tm = (time.perf_counter()-t0)/n
    t0 = time.perf_counter()
    for _ in range(n): heston_call_lewis(S, K, t, r, q, *TRUE)
    tl = (time.perf_counter()-t0)/n
    print("tau %.2f: dlab heston %.2f ms/slice (nodes %s, quad_err %.1e) | own Lewis %.2f ms | dlab merton %.2f ms" % (
        t, 1e3*th, res.diagnostics.get("n_nodes"), res.diagnostics.get("quad_error_estimate"), 1e3*tl, 1e3*tm))
print("merton.price args:", dm.price.__code__.co_varnames[:dm.price.__code__.co_argcount])
# column-normalized condition numbers (units-invariant) for Heston per-slice vs joint
def model_iv(x, T, K, F, DF):
    px = np.empty(K.size)
    for t in np.unique(T):
        sel = T == t; px[sel] = heston_call_lewis(S, K[sel], t, r, q, *x)
    return implied_vol(px, F*DF, K, T, -np.log(DF)/T, 0.0, "call")
def grid(taus, n=11):
    T = np.repeat(taus, n); k = np.concatenate([np.linspace(-2.5, 1.5, n)*0.2*math.sqrt(t) for t in taus])
    F = S*np.exp((r-q)*T); return T, F*np.exp(k), F, np.exp(-r*T)
for lab, taus in [("slice 0.10", [0.1]), ("slice 0.50", [0.5]), ("slice 2.00", [2.0]), ("joint 5", [0.1, 0.25, 0.5, 1, 2]), ("joint 2 (0.25, 1)", [0.25, 1.0])]:
    a = grid(np.array(taus)); J = np.empty((a[0].size, 5))
    for j in range(5):
        h = 1e-5*max(abs(TRUE[j]), 1e-2); xp, xm = TRUE.copy(), TRUE.copy(); xp[j] += h; xm[j] -= h
        J[:, j] = (model_iv(xp, *a) - model_iv(xm, *a))/(2*h)
    Jn = J/np.linalg.norm(J, axis=0)
    sv = np.linalg.svd(Jn, compute_uv=False)
    print("%-18s column-normalized cond %.3e  (min sv %.2e)" % (lab, sv[0]/sv[-1], sv[-1]))
