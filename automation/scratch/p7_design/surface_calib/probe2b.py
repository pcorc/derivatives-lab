import math, sys
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import black, iv_bisect, heston_call_lewis
p = dict(kappa=1.5, theta=0.04, xi=0.8, rho=-0.7, v0=0.03)
S, r, q, T = 100.0, 0.03, 0.01, 0.25
F = S * math.exp((r - q) * T); DF = math.exp(-r * T)
knodes = np.linspace(-0.35, 0.25, 9)
Kn = F * np.exp(knodes)
wn = iv_bisect(heston_call_lewis(S, Kn, T, r, q, **p), F, Kn, T, DF, True) ** 2 * T
print("node w:", np.round(wn, 6))
print("2nd diff of w:", np.round(np.diff(wn, 2), 7))
# linear-in-w: location of negative density
kf = np.linspace(knodes[0], knodes[-1], 4001); Kf = F * np.exp(kf)
wf = np.interp(kf, knodes, wn)
Cf = black(F, Kf, T, np.sqrt(wf / T), DF, True)
Km, K0, Kp = Kf[:-2], Kf[1:-1], Kf[2:]
d2 = 2 * (Cf[2:] * (K0 - Km) - Cf[1:-1] * (Kp - Km) + Cf[:-2] * (Kp - K0)) / ((Kp - Km) * (Kp - K0) * (K0 - Km))
neg = kf[1:-1][d2 < 0]
print("linear-w negative density at k:", np.unique(np.round(neg, 3))[:20], " count", neg.size)
# Durrleman g on a linear segment (w''=0): evaluate between nodes
for j in range(8):
    kk = np.linspace(knodes[j], knodes[j+1], 201)[1:-1]
    s = (wn[j+1]-wn[j])/(knodes[j+1]-knodes[j])
    ww = np.interp(kk, knodes, wn)
    g = (1 - kk*s/(2*ww))**2 - s*s/4*(1/ww + 0.25)
    print(" seg %d slope %.4f min g %.4f" % (j, s, g.min()))
