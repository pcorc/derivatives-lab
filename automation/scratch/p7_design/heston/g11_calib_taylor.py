"""G11: calibration-moved component explained by the four-way vega (+dkappa) Taylor terms at (m1, p0);
residual must shrink at second order when the parameter move is scaled by s."""
import numpy as np
from hlib import heston_call_gl
np.set_printoptions(precision=10, linewidth=200)
K = np.array([90.0, 100.0, 110.0]); r, q = 0.03, 0.01
S1, T1 = 102.0, 0.5 - 1 / 365
names = ("kappa", "theta", "xi", "rho", "v0")
p0 = np.array([2.0, 0.04, 0.5, -0.7, 0.04]); dp_full = np.array([0.3, 0.0, 0.0, 0.05, 0.005])
V = lambda p: heston_call_gl(S1, K, T1, r, q, *p)
g = []
for i in range(5):
    e = np.zeros(5); e[i] = 1e-5
    g.append((V(p0 + e) - V(p0 - e)) / 2e-5)
g = np.array(g)
print("sensitivities at (m1, p0):"); [print(f"  d{n:6s}", g[i]) for i, n in enumerate(names)]
prev = None
for s in (1.0, 0.5, 0.25):
    dp = s * dp_full
    calib = V(p0 + dp) - V(p0)
    taylor = g.T @ dp
    res = calib - taylor
    print(f"scale {s}: calib {calib}  four-way Taylor {taylor}  residual {res}" +
          ("" if prev is None else f"  residual ratio {prev / res}"))
    prev = res
