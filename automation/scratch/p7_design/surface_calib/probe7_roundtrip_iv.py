"""HP.C06 acceptance: IV round trip on a noise-free synthetic smile chain with parity-implied F."""
import math, sys
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import black, black_vega
from dlab.vol.implied import implied_vol  # tool (the solver under test in P7 would be the surface, not IV)
S, r, q = 100.0, 0.04, 0.015
def sig(k, t):  # smile in k = ln K/F
    return 0.2 - 0.3 * k / (1 + 2 * t) + 0.5 * k * k
worst = {}
for t in (7/365, 30/365, 0.25, 1.0, 3.0):
    F = S * math.exp((r - q) * t); DF = math.exp(-r * t)
    sd = 0.2 * math.sqrt(t)
    K = np.round(F * np.exp(np.linspace(-3, 3, 41) * sd), 2)       # rounded listed-like strikes
    k = np.log(K / F); v = sig(k, t)
    C = black(F, K, t, v, DF, True); P = black(F, K, t, v, DF, False)
    Kb = K.mean(); x = K - Kb; y = C - P
    b = (x @ y) / (x @ x); a0 = y.mean(); DFh = -b; Fh = a0 / DFh + Kb
    otm_call = K >= Fh
    px = np.where(otm_call, C, P)
    for lab, (FF, DD) in {"F_par,DF_curve": (Fh, DF), "F_par,DF_par": (Fh, DFh), "F_true,DF_true": (F, DF)}.items():
        iv, info = implied_vol(px, FF * DD, K, t, -math.log(DD) / t, 0.0, np.where(otm_call, "call", "put"), return_info=True)
        ok = info["code"] == "ok"
        e = np.abs(iv[ok] - v[ok]).max()
        worst[lab] = max(worst.get(lab, 0), e)
        if lab == "F_par,DF_curve":
            print("tau %.4f: |F_par/F-1| %.1e |DF_par/DF-1| %.1e  max|dIV| %.2e  codes %s" % (
                t, abs(Fh / F - 1), abs(DFh / DF - 1), e, dict(zip(*np.unique(info['code'], return_counts=True)))))
print("worst over expiries:", {k: "%.2e" % v for k, v in worst.items()})
