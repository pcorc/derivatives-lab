# Critic: GARCH recursion, evaluation, bridge goldens (numpy/scipy only).
import numpy as np
from scipy import special, stats

eps = np.array([0.01, -0.02, 0.015, -0.005, 0.03])
tau = 5
w = 0.94 ** np.arange(tau); w /= w.sum()
bc = np.sum(w * eps[:tau] ** 2)
print("bc", repr(bc))

def garch(om, a, b, g=0.0):
    s2 = np.empty(5)
    prev_e2, prev_neg, prev_s2 = bc, bc / 2, bc
    for t in range(5):
        s2[t] = om + a * prev_e2 + g * prev_neg + b * prev_s2
        prev_e2 = eps[t] ** 2; prev_neg = eps[t] ** 2 * (eps[t] < 0); prev_s2 = s2[t]
    return s2
g1 = garch(1e-6, .08, .90); print("garch", g1)
print("gjr", garch(1e-6, .04, .88, .10))
e = np.empty(5); prev = bc
for t in range(5):
    e[t] = prev if t == 0 else .94 * e[t - 1] + .06 * eps[t - 1] ** 2
print("ewma", e)
print("arch1", garch(2e-5, .5, 0.0))
ll = -0.5 * np.sum(np.log(2 * np.pi) + np.log(g1) + eps ** 2 / g1)
print("gauss ll", repr(ll))
nu = 6
z = eps / np.sqrt(g1)
llt = np.sum(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - .5 * np.log(np.pi * (nu - 2)) - .5 * np.log(g1) - (nu + 1) / 2 * np.log1p(z ** 2 / (nu - 2)))
print("std-t ll", repr(llt))

# QLIKE
h = np.array([1, 2, .5, 3]) * 1e-4
f1 = np.array([1.2, 1.5, .8, 2.0]) * 1e-4
f2 = np.array([.9, 2.5, .4, 2.6]) * 1e-4
qn = lambda h, f: h / f - np.log(h / f) - 1
qp = lambda h, f: h / f + np.log(f)
print("qlike norm means", repr(qn(h, f1).mean()), repr(qn(h, f2).mean()))
print("diff agree", np.max(np.abs((qn(h, f1) - qn(h, f2)) - (qp(h, f1) - qp(h, f2)))))
print("mse", repr(np.mean((h - f1) ** 2)), repr(np.mean((h - f2) ** 2)))

# DM
t = np.arange(1, 13, dtype=float)
L1 = 1 + 0.3 * np.sin(1.7 * t) + 0.05 * t
L2 = 1 + 0.25 * np.cos(1.1 * t)
d = L1 - L2; n = d.size; db = d.mean(); dc = d - db
def gam(l): return np.sum(dc[l:] * dc[:n - l]) / n
for hh, ker in ((1, "u"), (2, "u"), (2, "b"), (3, "u"), (3, "b")):
    L = hh - 1
    lrv = gam(0) + sum((1 if ker == "u" else 1 - l / (L + 1)) * 2 * gam(l) for l in range(1, L + 1))
    dm = db / np.sqrt(lrv / n)
    hln = dm * np.sqrt((n + 1 - 2 * hh + hh * (hh - 1) / n) / n)
    p = 2 * stats.t.sf(abs(hln), n - 1)
    print("DM h", hh, ker, repr(lrv), repr(dm), repr(hln), p)

# MZ ols
fc = np.array([1, 1.2, .8, 1.5, 1.1, .9, 1.3, 1, 1.4, .7]) * 1e-4
px = np.array([.8, 1.6, .5, 2.1, .9, 1.2, 1.1, .6, 1.9, .4]) * 1e-4
X = np.column_stack([np.ones(10), fc])
beta, *_ = np.linalg.lstsq(X, px, rcond=None)
print("MZ ols", beta)

# bridge
v = 0.18 ** 2 / 252
for nn, Tc in ((22, 30 / 365), (21, 30 / 365), (1, 3 / 365), (1, 2 / 365), (1, 1 / 365), (251, 1.0)):
    print("bridge", nn, Tc, repr(np.sqrt(nn * v / Tc)))
def bsc(S, K, T, r, q, s):
    d1 = (np.log(S / K) + (r - q + .5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    return S * np.exp(-q * T) * special.ndtr(d1) - K * np.exp(-r * T) * special.ndtr(d2)
print("ATM matched n22", repr(bsc(100, 100, 30 / 365, .04, .01, np.sqrt(22 * v / (30 / 365)))))
print("ATM matched n21", repr(bsc(100, 100, 30 / 365, .04, .01, np.sqrt(21 * v / (30 / 365)))))
print("ATM matched FriMon", repr(bsc(100, 100, 3 / 365, .04, .01, np.sqrt(1 * v / (3 / 365)))))
print("spec ATM n22", repr(bsc(100, 100, 30 / 365, .04, .01, np.sqrt(252 * v))), "weekend spec", repr(bsc(100, 100, 3 / 365, .04, .01, np.sqrt(252 * v))))
sb = 5e-5; P = .98
def TV(H, s1=2 * sb): return H * sb + (s1 - sb) * (1 - P ** H) / (1 - P)
for H, Tc in ((21, 30 / 365), (63, 91 / 365), (252, 1.0)):
    print("garch bridge", H, repr(TV(H)), repr(np.sqrt(TV(H) / Tc)))
print("garch bridge limit sqrt(sb*365)?", np.sqrt(sb * 252), np.sqrt(sb * 365))
# VRP
for nn, Tc in ((21, 30 / 365), (22, 30 / 365), (1, 3 / 365)):
    tv = nn * v
    print("VRP", nn, repr(0.04 - tv / Tc), repr(0.04 * Tc - tv), repr(100 * (0.2 - np.sqrt(tv / Tc))))
print("tau_min", repr(1 / (365 * 24 * 60)))
