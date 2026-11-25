"""Evidence for candidate ERRATA: PCHIP-on-calls slope-bound breach (DO-28 candidate) and
convexity failures with node-clean ladders (DO-20 clarification). Own PCHIP + own BSM."""
import numpy as np
from scipy.optimize import brentq
import bsm_oracle as O
from own_pchip import OwnPchip
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
L = S0; F = S0*np.exp((r-q)*T); DF = np.exp(-r*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
def study(start, step):
    K = np.round(np.arange(start, 1.50+1e-9, step), 10)*L; C = O.bs(S0, K, T, r, skew(K), q, 1)
    s = np.diff(C)/np.diff(K); own = OwnPchip(K, C)
    lf, rt = own.curvature_ends(); mn = np.minimum(lf, rt); i = int(np.argmin(mn)); h = K[i+1]-K[i]
    # slope on first interval: f'(x) quadratic; find where f' = -DF
    fp = lambda x: (float(own(min(x+1e-7, K[-1]))) - float(own(max(x-1e-7, K[0]))))/(min(x+1e-7, K[-1]) - max(x-1e-7, K[0]))
    breach_to = None
    if own.m[0] + DF < 0:
        breach_to = brentq(lambda x: fp(x) + DF, K[0] + 1e-6, K[1])
    print(f"ladder {start}..1.5 L step {step}: nodes min(secant)+DF {(s+DF).min():+.6e}, min slope increment "
          f"{np.diff(s).min():+.6e} | m0 {own.m[0]:+.6f} (+DF {own.m[0]+DF:+.6e}) breach on [{K[0]:.3f}, "
          f"{breach_to if breach_to is None else round(breach_to, 3)}] | min f'' {mn.min():+.6e} at K {K[i]:.3f} "
          f"(x h^2 {mn.min()*h*h:+.6e})")
for st in ((0.6, 0.1), (0.5, 0.1), (0.4, 0.2), (0.7, 0.1), (0.5, 0.05), (0.7, 0.05)):
    study(*st)
