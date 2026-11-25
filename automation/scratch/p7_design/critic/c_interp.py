import sys, os, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")
import numpy as np
from math import exp, sqrt, log
from scipy.special import ndtr
from scipy.interpolate import PchipInterpolator, CubicSpline
from c_heston import call, iv
S, r, q, T = 100., .03, .01, .25
P = (1.5, .04, .8, -.7, .03)
F = S*exp((r - q)*T); DF = exp(-r*T)
def mkt_iv(k):
    K = F*exp(k); c = call(S, K, T, r, q, *P)
    if K < F:
        return iv(c - S*exp(-q*T) + K*DF, S, K, T, r, q, "put")
    return iv(c, S, K, T, r, q, "call")
kn = np.linspace(-.35, .25, 9); wn = np.array([mkt_iv(k) for k in kn])**2*T
kg = np.linspace(kn[0], kn[-1], 401)
truth = np.array([mkt_iv(k) for k in np.linspace(kn[0], kn[-1], 4001)])
kd = np.linspace(kn[0], kn[-1], 4001)
def c_und(K, s):
    d1 = (np.log(F/K) + .5*s*s*T)/(s*sqrt(T)); return F*ndtr(d1) - K*ndtr(d1 - s*sqrt(T))
for name, fn in (("linear", lambda k: np.interp(k, kn, wn)), ("pchip", PchipInterpolator(kn, wn)),
                 ("cubic", CubicSpline(kn, wn, bc_type="natural"))):
    err = np.max(np.abs(np.sqrt(fn(kd)/T) - truth))*100
    K = F*np.exp(kg); C = c_und(K, np.sqrt(fn(kg)/T))
    h1 = K[1:-1] - K[:-2]; h2 = K[2:] - K[1:-1]
    d2 = 2*(C[2:]*h1 - C[1:-1]*(h1 + h2) + C[:-2]*h2)/(h1*h2*(h1 + h2))
    neg = kg[1:-1][d2 < -1e-8/F]
    print(f"{name:6s} max IV err {err:.3f} vol pts  min d2C/dK2 {d2.min():.4g}  negative at k {np.round(neg, 4)}")
