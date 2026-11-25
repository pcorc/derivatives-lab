import math, sys
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import heston_call_lewis, iv_bisect
from scipy.stats import norm
# Heston Table 1 (kappa 2, theta 0.01, v0 0.01, xi 0.4, rho 0, T 0.5, r 0) ; symmetric k grid
S, r, q, T = 100.0, 0.0, 0.0, 0.5
F, DF = S, 1.0
k = np.linspace(0.02, 0.3, 15)
Kp, Km = F*np.exp(k), F*np.exp(-k)
cp = heston_call_lewis(S, Kp, T, r, q, 2.0, 0.01, 0.4, 0.0, 0.01)
cm = heston_call_lewis(S, Km, T, r, q, 2.0, 0.01, 0.4, 0.0, 0.01)
ivp = iv_bisect(cp, F, Kp, T, DF, True); ivm = iv_bisect(cm, F, Km, T, DF, True)
print("rho=0 smile symmetry max|iv(k)-iv(-k)| = %.2e (k up to 0.3)" % np.max(np.abs(ivp - ivm)))
# Gatheral-Jacquier SVI: verify Lee bound and slope b(1+|rho|) <= 2
b, rho = 0.1331, 0.3060
print("SVI wing slopes b(1+rho)=%.4f b(1-rho)=%.4f (Lee: <= 2)" % (b*(1+rho), b*(1-rho)))
