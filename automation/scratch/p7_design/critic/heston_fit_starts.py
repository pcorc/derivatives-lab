"""Critic probe: runtime / outcome of the joint 5-slice Heston fit (FT-G1 design) from the three LHS
starts the readers did not run (1, 2, 4) plus the seed-like start, with the contract's max_nfev
200*(p+1) = 1200 and the CH3 keywords. Pricer: committed dlab.models.heston.price (read-only),
data: the readers' Lewis oracle (common.heston_call_lewis)."""
import math, sys, time
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import heston_call_lewis
from dlab.models import heston as dh
from dlab.vol.implied import implied_vol
S, r, q = 100.0, 0.03, 0.01
TRUE = np.array([1.5, 0.04, 0.6, -0.7, 0.03])
LB = np.array([0.01, 1e-4, 0.01, -0.999, 1e-4]); UB = np.array([20.0, 1.0, 3.0, 0.999, 1.0])
taus = np.array([0.1, 0.25, 0.5, 1.0, 2.0]); n = 11
T = np.repeat(taus, n); k = np.concatenate([np.linspace(-2.5, 1.5, n)*0.2*math.sqrt(t) for t in taus])
F = S*np.exp((r-q)*T); DF = np.exp(-r*T); K = F*np.exp(k); call = K >= F
right = np.where(call, "call", "put")
def to_iv(px): return np.asarray(implied_vol(px, F*DF, K, T, -np.log(DF)/T, 0.0, right))
px_true = np.empty(K.size)
for t in taus:
    s = T == t; c = heston_call_lewis(S, K[s], t, r, q, *TRUE); px_true[s] = np.where(call[s], c, c - DF[s]*(F[s]-K[s]))
iv_mkt = to_iv(px_true)
ncalls = [0]; npen = [0]
def resid(x):
    px = np.empty(K.size)
    for t in taus:
        s = T == t
        for rt in ("call", "put"):
            m = s & (right == rt)
            if m.any():
                px[m] = np.asarray(dh.price(S, K[m], t, r, q, rt, *x).price)
                ncalls[0] += 1
    iv = to_iv(px)
    npen[0] += int(np.sum(~np.isfinite(iv)))
    return np.nan_to_num(iv - iv_mkt, nan=1.0)
g = np.random.default_rng(0)
perms = np.stack([g.permutation(5) for _ in range(5)], axis=1)
U = (perms + g.random((5, 5))) / 5
starts = [int(a) for a in sys.argv[1:]] or [1, 2, 4]
for i in starts:
    x0 = LB + U[i]*(UB - LB); ncalls[0] = 0; npen[0] = 0; t0 = time.perf_counter()
    sol = least_squares(resid, x0, jac="2-point", bounds=(LB, UB), method="trf", x_scale="jac", loss="linear",
                        f_scale=1.0, xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=1200, diff_step=None, verbose=0)
    print("start %d: x=%s maxrel %.2e rmse_iv %.1e nfev %d status %d pricer calls %d penalized cells %d  %.1f s" % (
        i, np.round(sol.x, 5), np.max(np.abs(sol.x/TRUE - 1)), math.sqrt(2*sol.cost/K.size), sol.nfev, sol.status,
        ncalls[0], npen[0], time.perf_counter()-t0), flush=True)
