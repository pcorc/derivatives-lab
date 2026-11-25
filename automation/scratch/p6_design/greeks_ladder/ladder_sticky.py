import numpy as np
import bsm_oracle as O
from own_pchip import OwnPchip
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
L = S0; F = S0*np.exp((r-q)*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
K = np.round(np.arange(0.70, 1.50+1e-9, 0.05), 10)*L; C = O.bs(S0, K, T, r, skew(K), q, 1)
own = OwnPchip(K, C)
S1 = 1.02*S0
for k in (1.10*L, 862.3117038433552, 1.17*L):
    c0 = float(own(k)); s_l = O.iv(c0, S0, k, T, r, q, 1)
    print(f"K={k:.7f}: ladder C {c0:.10f} sigma_L {s_l:.12f} (skew {float(skew(k)):.12f}); "
          f"sticky-strike at S'=1.02 S0: {float(O.bs(S1, k, T, r, s_l, q, 1)):.10f}; at T'=0.5: {float(O.bs(S0, k, 0.5, r, s_l, q, 1)):.10f}")
