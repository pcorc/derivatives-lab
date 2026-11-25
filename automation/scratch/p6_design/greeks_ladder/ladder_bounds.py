"""No-arbitrage envelopes of a call ladder between nodes: chord (upper) and the extended adjacent
secants (lower); the plug / cap interval they imply. numpy/scipy only."""
import numpy as np
from scipy.optimize import brentq
import bsm_oracle as O
from own_pchip import OwnPchip
S0, r, q, T, m = 745.38, 0.042, 0.0118, 1.0, 0.9889
L = S0; F = S0*np.exp((r-q)*T); DF, DQ = np.exp(-r*T), np.exp(-q*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
C_bs = lambda K: O.bs(S0, K, T, r, skew(K), q, 1)
FI = S0*DQ - 0.01*L*DF
exact = 862.2231188134668
def lower_env(K, C, k):
    i = int(np.clip(np.searchsorted(K, k, side="right") - 1, 0, K.size - 2))
    cands = [max(S0*DQ - k*DF, 0.0)]
    if i >= 1:
        s = (C[i]-C[i-1])/(K[i]-K[i-1]); cands.append(C[i] + s*(k-K[i]))
    if i + 2 < K.size:
        s = (C[i+2]-C[i+1])/(K[i+2]-K[i+1]); cands.append(C[i+1] + s*(k-K[i+1]))
    return max(cands)
for step in (0.10, 0.05, 0.025):
    K = np.round(np.arange(0.70, 1.50+1e-9, step), 10)*L; C = C_bs(K)
    up = lambda k: float(np.interp(k, K, C)); lo = lambda k: lower_env(K, C, k)
    P = lambda k: up(k) - S0*DQ + k*DF   # K_a, K_b are nodes: exact
    fixed = FI + P(L) - P(0.9*L)
    p_hi = brentq(lambda k: fixed - up(k) - m*S0, 1.01*L, K[-1], xtol=1e-12)
    p_lo = brentq(lambda k: fixed - lo(k) - m*S0, 1.01*L, K[-1], xtol=1e-12)
    own = OwnPchip(K, C)
    p_pc = brentq(lambda k: fixed - float(own(k)) - m*S0, 1.01*L, K[-1], xtol=1e-12)
    print(f"step {step}: cap interval [{p_lo/L-1:.7%}, {p_hi/L-1:.7%}] (width {(p_hi-p_lo)/L*1e4:.2f} bp); "
          f"exact {exact/L-1:.7%}; pchip {p_pc/L-1:.7%}")
