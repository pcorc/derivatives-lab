"""Heston joint 5-slice: MC sd of estimates (30 seeds, IV noise 0.002, unit weights) vs classical SE."""
import math, sys
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import heston_call_lewis
from dlab.vol.implied import implied_vol
S, r, q = 100.0, 0.03, 0.01
TRUE = np.array([1.5, 0.04, 0.6, -0.7, 0.03]); NAMES = ["kappa", "theta", "xi", "rho", "v0"]
LB = np.array([0.01, 1e-4, 0.01, -0.999, 1e-4]); UB = np.array([20.0, 1.0, 3.0, 0.999, 1.0])
taus = np.array([0.1, 0.25, 0.5, 1.0, 2.0]); n = 11
T = np.repeat(taus, n); k = np.concatenate([np.linspace(-2.5, 1.5, n)*0.2*math.sqrt(t) for t in taus])
F = S*np.exp((r-q)*T); DF = np.exp(-r*T); K = F*np.exp(k); call = K >= F
def miv(x):
    px = np.empty(K.size)
    for t in taus:
        s = T == t; c = heston_call_lewis(S, K[s], t, r, q, *x); px[s] = np.where(call[s], c, c - DF[s]*(F[s]-K[s]))
    return implied_vol(px, F*DF, K, T, -np.log(DF)/T, 0.0, np.where(call, "call", "put"))
iv0 = miv(TRUE)
J = np.empty((iv0.size, 5))
for j in range(5):
    h = 1e-5*max(abs(TRUE[j]), 1e-2); xp, xm = TRUE.copy(), TRUE.copy(); xp[j] += h; xm[j] -= h
    J[:, j] = (miv(xp) - miv(xm))/(2*h)
se = np.sqrt(np.diag(0.002**2*np.linalg.inv(J.T@J)))
est, ses = [], []
for s in range(30):
    g = np.random.default_rng(40_000 + s)
    y = iv0 + 0.002*g.standard_normal(iv0.size)
    sol = least_squares(lambda x: np.nan_to_num(miv(x) - y, nan=1.0), TRUE*np.array([1.3, 1.2, 0.8, 0.9, 1.2]),
                        bounds=(LB, UB), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=300)
    est.append(sol.x)
    s2 = 2*sol.cost/(iv0.size - 5); ses.append(np.sqrt(np.diag(s2*np.linalg.inv(sol.jac.T@sol.jac))))
est = np.array(est); mc = est.std(0, ddof=1); ses = np.array(ses).mean(0)
for i, nm in enumerate(NAMES):
    print("%-5s MC sd %.4e  SE(truth,sigma known) %.4e  mean SE(fit, s2 est) %.4e  ratio SEfit/MC %.2f  bias/MCsd %+.2f" % (
        nm, mc[i], se[i], ses[i], ses[i]/mc[i], (est[:, i].mean()-TRUE[i])/mc[i]))
z = (est - TRUE)/ses
print("max |z| over 30 seeds x 5 params: %.2f" % np.abs(z).max())
