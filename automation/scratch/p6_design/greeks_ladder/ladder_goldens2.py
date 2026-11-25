"""Ladder details: non-convex PCHIP example (10% ladder), injections, deep-put bound, IV at plug."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import bsm_oracle as O

S0, r, q, T, m = 745.38, 0.042, 0.0118, 1.0, 0.9889
L = ref = S0
atm, slope, floor = 0.16, 0.55, 0.09
F = S0 * np.exp((r - q) * T)
DF, DQ = np.exp(-r * T), np.exp(-q * T)
skew = lambda K: np.maximum(atm - slope * np.log(K / F) * atm, floor)
C_bs = lambda K: O.bs(S0, K, T, r, skew(K), q, 1)
Kd = 0.01 * L
FI = S0 * DQ - Kd * DF


def conv(p):
    c = p.c
    h = np.diff(p.x)
    return 2 * c[1], 6 * c[0] * h + 2 * c[1]


# ---- 10% ladder: nodes arbitrage-free, PCHIP not convex
ratios = np.round(np.arange(0.70, 1.50 + 1e-9, 0.10), 10)
K = ratios * L
C = C_bs(K)
p = PchipInterpolator(K, C, extrapolate=False)
lf, rt = conv(p)
s = np.diff(C) / np.diff(K)
print("10% ladder K", K.tolist())
print("C", C.tolist())
print("secant slopes", s.tolist())
print("node derivs (pchip)", p.derivative(1)(K).tolist())
for i in range(K.size - 1):
    print(f"  [{K[i]:.3f},{K[i+1]:.3f}] f''left {lf[i]:+.6e} right {rt[i]:+.6e}")
i = int(np.argmin(np.minimum(lf, rt)))
# where on the interval is f''<0 (linear): zero crossing
x0 = K[i] + (0 - lf[i]) / (rt[i] - lf[i]) * (K[i + 1] - K[i]) if lf[i] < 0 < rt[i] else None
print("negative f'' on interval", i, "from", K[i], "to", x0)
# a 3-point butterfly inside the interval that is negative: C(a) - 2C(b) + C(c), symmetric, small h
kk = np.linspace(K[i], K[i + 1], 2001)
h = 0.5
bf = p(kk[(kk - h > K[i]) & (kk + h < K[i + 1])] - h) - 2 * p(kk[(kk - h > K[i]) & (kk + h < K[i + 1])]) + p(kk[(kk - h > K[i]) & (kk + h < K[i + 1])] + h)
print("min dense butterfly (h=0.5) in that interval", bf.min())
# BL density from the interpolant: e^{rT} f''
print("min implied BL density e^{rT} f'' =", np.exp(r * T) * min(lf.min(), rt.min()))
# monotonicity between nodes
kk = np.linspace(K[0], K[-1], 200001)
print("max f' on dense grid (must be <= 0):", p.derivative(1)(kk).max(), " min f'+DF:", (p.derivative(1)(kk) + DF).min())

# ---- 5% ladder: injected butterfly and call spread
ratios = np.round(np.arange(0.70, 1.50 + 1e-9, 0.05), 10)
K = ratios * L
C = C_bs(K)
j = int(np.argmin(np.abs(ratios - 1.10)))
bfly = C[j - 1] - 2 * C[j] + C[j + 1]
print("\n5% ladder: butterfly at 1.10L", bfly)
Cb = C.copy(); Cb[j] += 3.0
s = np.diff(Cb) / np.diff(K)
print(" injected +3.0 at K", K[j], ": butterfly", Cb[j - 1] - 2 * Cb[j] + Cb[j + 1], " slopes increments min", np.diff(s).min(),
      " max slope", s.max(), " min slope+DF", (s + DF).min())
k2 = int(np.argmin(np.abs(ratios - 1.20)))
Cs = C.copy(); Cs[k2] = C[k2 - 1] + 0.5
s = np.diff(Cs) / np.diff(K)
print(" call-spread injection C(1.20L) = C(1.15L)+0.5 =", Cs[k2], " max slope", s.max())

# ---- deep leg by parity: bound from convexity of the put on [0, K_1]
P1 = C[0] - S0 * DQ + K[0] * DF
P2 = C[1] - S0 * DQ + K[1] * DF
ub = Kd / K[0] * P1
lb = max(0.0, P1 + (Kd - K[0]) * (P2 - P1) / (K[1] - K[0]))
print("\nput at K_min", K[0], "=", P1, " (BS put", float(O.bs(S0, K[0], T, r, skew(K[0]), q, -1)), ")")
print("deep put bounds [", lb, ",", ub, "]; true BS-skew deep put", float(O.bs(S0, Kd, T, r, skew(Kd), q, -1)))
for kmin in (0.5, 0.3, 0.2):
    k1 = kmin * L
    Pk = float(O.bs(S0, k1, T, r, skew(k1), q, -1))
    print(f"  ladder starting at {kmin}L: P(K_min)={Pk:.6e}, deep-put bound {Kd / k1 * Pk:.6e}")

# ---- IV of the ladder price at the 5% plug, vs skew
p5 = PchipInterpolator(K, C, extrapolate=False)
Pl = lambda k: float(p5(k)) - S0 * DQ + k * DF
fixed_l = FI + Pl(1.0 * L) - Pl(0.9 * L)
plug = brentq(lambda k: fixed_l - float(p5(k)) - m * ref, 1.01 * L, K[-1], xtol=1e-12)
ivp = O.iv(float(p5(plug)), S0, plug, T, r, q, 1)
print("\n5% ladder plug", plug, "price", float(p5(plug)), "ladder IV", ivp, "skew sigma", float(skew(plug)))
# put legs via parity equal BS puts exactly at nodes
print(" P(K_a) ladder", Pl(L), "BS", float(O.bs(S0, L, T, r, skew(L), q, -1)))
print(" P(K_b) ladder", Pl(0.9 * L), "BS", float(O.bs(S0, 0.9 * L, T, r, skew(0.9 * L), q, -1)))
# dC/dK at plug (ladder) vs BS-skew
h = 1e-3
print(" dC/dK ladder", (float(p5(plug + h)) - float(p5(plug - h))) / (2 * h))
