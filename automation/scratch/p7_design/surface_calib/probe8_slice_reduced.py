"""Per-slice Heston with fixed parameters: which subsets are identifiable from one smile?"""
import math, sys
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import heston_call_lewis
from dlab.vol.implied import implied_vol
S, r, q = 100.0, 0.03, 0.01
NAMES = np.array(["kappa", "theta", "xi", "rho", "v0"])
TRUE = np.array([1.5, 0.04, 0.6, -0.7, 0.03])
def ivs(x, t, n=11):
    F = S*math.exp((r-q)*t); DF = math.exp(-r*t)
    K = F*np.exp(np.linspace(-2.5, 1.5, n)*0.2*math.sqrt(t))
    return implied_vol(heston_call_lewis(S, K, t, r, q, *x), F*DF, K, t, -math.log(DF)/t, 0.0, "call")
for t in (0.1, 0.5, 2.0):
    J = np.empty((11, 5))
    for j in range(5):
        h = 1e-5*max(abs(TRUE[j]), 1e-2); xp, xm = TRUE.copy(), TRUE.copy(); xp[j] += h; xm[j] -= h
        J[:, j] = (ivs(xp, t) - ivs(xm, t))/(2*h)
    for free in ([0,1,2,3,4], [1,2,3,4], [2,3,4]):
        Jf = J[:, free]; Jn = Jf/np.linalg.norm(Jf, axis=0); sv = np.linalg.svd(Jn, compute_uv=False)
        se = np.sqrt(np.diag(0.002**2*np.linalg.inv(Jf.T@Jf)))
        print("tau %.2f free %-28s cond_n %.2e  rel SE %s" % (t, ",".join(NAMES[free]), sv[0]/sv[-1],
              dict(zip(NAMES[free], np.round(se/np.abs(TRUE[free]), 3)))))
