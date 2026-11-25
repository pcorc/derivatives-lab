import math, sys
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import black
from dlab.vol.implied import implied_vol
for lab, args in [("price=inf", (math.inf, 100, 100, .5, 0.)), ("r=inf", (5., 100, 100, .5, math.inf)),
                  ("q=-inf", (5., 100, 100, .5, 0., -math.inf))]:
    try:
        print(lab, implied_vol(*args, return_info=True))
    except ValueError as e:
        print(lab, "raised:", str(e)[:80])
# known-DF one-parameter forward fit vs 2-parameter OLS / WLS (same synthetic as probe1 c)
S, r, q, T1, s0 = 100.0, 0.04, 0.015, 0.5, 0.2
DF1 = math.exp(-r * T1); F1 = S * math.exp((r - q) * T1)
Ks = np.arange(60.0, 140.01, 2.5)
vol = s0 - 0.25 * np.log(Ks / F1) + 0.4 * np.log(Ks / F1) ** 2
C = black(F1, Ks, T1, vol, DF1, True); P = black(F1, Ks, T1, vol, DF1, False)
spC = np.maximum(0.05, 0.04 * C); spP = np.maximum(0.05, 0.04 * P)
w = 1.0 / (spC**2 + spP**2)
e1, e2 = [], []
for s in range(400):
    g = np.random.default_rng(1000 + s)
    y = (C + g.uniform(-.5, .5, Ks.size) * spC) - (P + g.uniform(-.5, .5, Ks.size) * spP)
    Fk = y / DF1 + Ks                     # each pair's forward given the curve DF
    e1.append(np.sum(w * Fk) / w.sum() - F1)
    e2.append(Fk.mean() - F1)
print("known-DF WLS F rmse %.4f ; known-DF equal-weight F rmse %.4f" % (np.sqrt(np.mean(np.square(e1))), np.sqrt(np.mean(np.square(e2)))))
