"""Can a node-arbitrage-free ladder give a PCHIP slope below -e^{-rT} (B11) between nodes?"""
import numpy as np
import bsm_oracle as O
from own_pchip import OwnPchip
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
L = S0; F = S0*np.exp((r-q)*T); DF = np.exp(-r*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
for start, step in ((0.5, 0.1), (0.6, 0.1), (0.7, 0.1), (0.5, 0.05), (0.4, 0.2), (0.6, 0.2)):
    K = np.round(np.arange(start, 1.50+1e-9, step), 10)*L; C = O.bs(S0, K, T, r, skew(K), q, 1)
    s = np.diff(C)/np.diff(K)
    own = OwnPchip(K, C)
    kk = np.linspace(K[0], K[-1], 200001)
    h = 1e-6
    fp = (own(np.clip(kk+h, K[0], K[-1])) - own(np.clip(kk-h, K[0], K[-1])))/(np.clip(kk+h, K[0], K[-1]) - np.clip(kk-h, K[0], K[-1]))
    lf, rt = own.curvature_ends()
    print(f"start {start} step {step}: node secant min+DF {(s+DF).min():+.3e} (nodes ok: {(s+DF).min()>0 and np.diff(s).min()>0}); "
          f"m[0] {own.m[0]:.6f} vs -DF {-DF:.6f}: m0+DF {own.m[0]+DF:+.4e}; min f'+DF dense {(fp+DF).min():+.4e}; min f'' {min(lf.min(), rt.min()):+.3e}")
