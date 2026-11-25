import numpy as np
from scipy.optimize import brentq
import bsm_oracle as O
S0, r, q, T, m = 745.38, 0.042, 0.0118, 1.0, 0.9889
L = S0; F = S0*np.exp((r-q)*T); DF, DQ = np.exp(-r*T), np.exp(-q*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
C_bs = lambda K: O.bs(S0, K, T, r, skew(K), q, 1)
FI = S0*DQ - 0.01*L*DF
exact = 862.2231188134668
for step in (0.10, 0.05, 0.025):
    K = np.round(np.arange(0.70, 1.50+1e-9, step), 10)*L; C = C_bs(K)
    lin = lambda k: float(np.interp(k, K, C))
    P = lambda k: lin(k) - S0*DQ + k*DF
    fixed = FI + P(L) - P(0.9*L)
    plug = brentq(lambda k: fixed - lin(k) - m*S0, 1.01*L, K[-1], xtol=1e-12)
    print(f"linear step {step}: plug {plug:.6f} cap {plug/L-1:.9f} dcap {(plug-exact)/L*1e4:+.4f} bp")
