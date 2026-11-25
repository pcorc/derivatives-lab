"""P7 surface probe 2: total-variance time interpolation, butterfly (Durrleman g) and calendar checks,
strike-interpolation choice on a Heston slice."""
import math, sys
import numpy as np
from scipy.interpolate import PchipInterpolator, CubicSpline
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import black, iv_bisect, heston_call_lewis

# ---- (a) total-variance interpolation in time at fixed k
s1, t1, s2, t2, t = 0.25, 0.25, 0.20, 1.0, 0.5
w = s1**2 * t1 + (s2**2 * t2 - s1**2 * t1) * (t - t1) / (t2 - t1)
print("(a) w(0.5) = %.10f  sigma = %.10f" % (w, math.sqrt(w / t)))

# ---- (b) Durrleman g(k) on the SVI example (Gatheral-Jacquier 2014 Ex. 3.1 params, from memory)
a, b, rho, m, sig = -0.0410, 0.1331, 0.3060, 0.3586, 0.4153
def svi(k):
    x = k - m
    r = np.sqrt(x * x + sig * sig)
    w = a + b * (rho * x + r)
    w1 = b * (rho + x / r)
    w2 = b * sig * sig / r**3
    return w, w1, w2
def g_fun(k, w, w1, w2):
    return (1 - k * w1 / (2 * w)) ** 2 - w1 * w1 / 4 * (1 / w + 0.25) + w2 / 2
k = np.linspace(-1.5, 1.5, 30001)
W, W1, W2 = svi(k)
g = g_fun(k, W, W1, W2)
i = np.argmin(g)
neg = k[g < 0]
print("(b) SVI min g = %.6f at k = %.4f; g<0 on k in [%.4f, %.4f]; min w = %.5f" % (
    g[i], k[i], neg.min(), neg.max(), W.min()))
# cross-check by the density of BS call prices (tau = 1, F = 1, DF = 1): p(K) = d2C/dK2
K = np.exp(k)
Cp = black(1.0, K, 1.0, np.sqrt(W), 1.0, True)
h = k[1] - k[0]
# second derivative in K on a non-uniform K grid (central, 3-point)
Km, K0, Kp = K[:-2], K[1:-1], K[2:]
d2 = 2 * (Cp[2:] * (K0 - Km) - Cp[1:-1] * (Kp - Km) + Cp[:-2] * (Kp - K0)) / ((Kp - Km) * (Kp - K0) * (K0 - Km))
negd = k[1:-1][d2 < 0]
print("    BS-price density negative on k in [%.4f, %.4f]  (min d2C/dK2 = %.3e)" % (negd.min(), negd.max(), d2.min()))
# Durrleman density formula: p(k) = g/sqrt(2 pi w) exp(-d_-^2/2)  (density of ln K)
dm = -k / np.sqrt(W) - np.sqrt(W) / 2
pk = g / np.sqrt(2 * np.pi * W) * np.exp(-dm**2 / 2)
pK_from_k = pk / K       # density in K
j = np.argmin(np.abs(k[1:-1] - k[i]))
print("    density at k=%.4f: Durrleman %.6e vs FD %.6e" % (k[i], pK_from_k[i], d2[j]))

# ---- (c) calendar check example: sigma 0.30 at 0.25y, 0.14 at 1y (same k): w1 0.0225 > w2 0.0196
print("(c) calendar: w1 = %.4f, w2 = %.4f -> violation %s" % (0.3**2 * 0.25, 0.14**2 * 1.0, 0.3**2 * 0.25 > 0.14**2))

# ---- (d) Heston slice: verify own Lewis pricer vs dlab, then interpolate w(k) between 9 nodes
from dlab.models import heston as dh
p = dict(kappa=1.5, theta=0.04, xi=0.8, rho=-0.7, v0=0.03)
S, r, q, T = 100.0, 0.03, 0.01, 0.25
Kc = np.array([70., 85, 100, 115, 130])
mine = heston_call_lewis(S, Kc, T, r, q, **p)
ref = dh.price(S, Kc, T, r, q, "call", **p).price
print("(d) own Lewis vs dlab heston max |diff| = %.2e" % np.max(np.abs(mine - ref)))
F = S * math.exp((r - q) * T); DF = math.exp(-r * T)
knodes = np.linspace(-0.35, 0.25, 9)
Kn = F * np.exp(knodes)
civ = iv_bisect(heston_call_lewis(S, Kn, T, r, q, **p), F, Kn, T, DF, True)
wn = civ**2 * T
kf = np.linspace(knodes[0], knodes[-1], 4001)
Kf = F * np.exp(kf)
true_w = iv_bisect(heston_call_lewis(S, Kf, T, r, q, **p), F, Kf, T, DF, True) ** 2 * T
for name, f in [("linear", lambda x: np.interp(x, knodes, wn)),
                ("pchip", PchipInterpolator(knodes, wn)),
                ("natural_cubic", CubicSpline(knodes, wn, bc_type="natural"))]:
    wf = f(kf)
    err = np.max(np.abs(np.sqrt(wf / T) - np.sqrt(true_w / T)))
    # butterfly on the interpolant: density from BS prices via second differences in K
    Cf = black(F, Kf, T, np.sqrt(wf / T), DF, True)
    Km, K0, Kp = Kf[:-2], Kf[1:-1], Kf[2:]
    d2 = 2 * (Cf[2:] * (K0 - Km) - Cf[1:-1] * (Kp - Km) + Cf[:-2] * (Kp - K0)) / ((Kp - Km) * (Kp - K0) * (K0 - Km))
    print("    %-13s max|IV err| %.2e (vol pts %.3f); min d2C/dK2 %.3e" % (name, err, 100 * err, d2.min()))
