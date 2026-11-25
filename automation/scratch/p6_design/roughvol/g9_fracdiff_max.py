"""Max |ACF| (lags 1..50) of demeaned (1-L)^0.4 log sigma on RFSV sims; fracdiff via FFT convolution."""
import sys
import numpy as np
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fou_paths  # noqa: E402
def fd(x, d=0.4):
    n = x.size; pi = np.empty(n); pi[0] = 1.0
    for j in range(1, n): pi[j] = pi[j-1]*(j-1-d)/j
    return np.convolve(x, pi)[:n]
def acf(x, L):
    z = x - x.mean(); return np.array([z[:-k] @ z[k:] for k in range(1, L+1)]) / (z @ z)
mx = []
for s in range(20):
    x = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(700 + s))[0][1:]
    a = acf(fd(x - x.mean()), 50); mx.append(np.max(np.abs(a)))
print("demeaned fracdiff max|acf| lags1..50 over 20 seeds: min %.3f median %.3f max %.3f" % (np.min(mx), np.median(mx), np.max(mx)))
x = fou_paths(3500, 0.14, 0.3, -5.0, 5e-4, -5.0, np.random.default_rng(700))[0][1:]
print("level acf lag1 seed0 %.3f" % acf(x, 1)[0])
