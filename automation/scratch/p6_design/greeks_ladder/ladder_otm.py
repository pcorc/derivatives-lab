"""PCHIP on call prices vs PCHIP on put prices (parity-equivalent nodes): convexity of the interpolant."""
import numpy as np
import bsm_oracle as O
from own_pchip import OwnPchip
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
L = S0; F = S0*np.exp((r-q)*T); DF, DQ = np.exp(-r*T), np.exp(-q*T)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
for start, step in ((0.5, 0.05), (0.5, 0.1), (0.6, 0.1), (0.7, 0.1), (0.7, 0.05), (0.8, 0.05)):
    K = np.round(np.arange(start, 1.50+1e-9, step), 10)*L
    C = O.bs(S0, K, T, r, skew(K), q, 1); P = C - S0*DQ + K*DF
    oc, op = OwnPchip(K, C), OwnPchip(K, P)
    lc, rc = oc.curvature_ends(); lp, rp = op.curvature_ends()
    mc = np.minimum(lc, rc); mp = np.minimum(lp, rp)
    ic, ip = int(np.argmin(mc)), int(np.argmin(mp))
    # cap-relevant region error: max |C_pchip - C_bs| on [1.01L, 1.4L] for both
    kk = np.linspace(1.01*L, 1.4*L, 2001); cb = O.bs(S0, kk, T, r, skew(kk), q, 1)
    ec = np.max(np.abs(oc(kk) - cb)); ep = np.max(np.abs(op(kk) - S0*DQ + kk*DF - cb))
    print(f"[{start}L..1.5L step {step}]: calls min f'' {mc.min():+.3e} @[{K[ic]/L:.2f},{K[ic+1]/L:.2f}]L | "
          f"puts min f'' {mp.min():+.3e} @[{K[ip]/L:.2f},{K[ip+1]/L:.2f}]L | max err plug zone calls {ec:.2e} puts {ep:.2e}")
