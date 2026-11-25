import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import brentq
from probe3_density import dens
f, T, a, b, rho, nu = 0.0325, 10.0, 0.0873, 0.7, -0.48, 0.47
g = lambda K: float(dens(np.array([K]), f, T, a, b, rho, nu, 1e-4)[0])
Kx = brentq(g, 0.005, 0.02, xtol=1e-12)
print("zero crossing K* =", Kx, "K*/f =", Kx / f, "dens(0.5K*)", g(0.5 * Kx), "dens(2K*)", g(2 * Kx), "dens(f)", g(f))
# uniform-grid BL density check with 2nd differences on K grid step dK (what a grid check would see)
for n in (51, 201, 1001):
    K = np.linspace(0.0005, 0.1, n)
    from probe3_density import C
    from sabr_ref import hagan
    c = C(f, K, T, hagan(K, f, T, a, b, rho, nu))
    d2 = (c[2:] - 2 * c[1:-1] + c[:-2]) / (K[1] - K[0])**2
    print(n, "grid min 2nd diff", d2.min(), "at", K[1:-1][d2.argmin()], "n_neg", (d2 < 0).sum())
