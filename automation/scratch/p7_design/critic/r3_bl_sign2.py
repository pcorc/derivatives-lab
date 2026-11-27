"""Round-3 critic: direct check of exact - BL in the cell kappa 1, theta .04, v0 .09, T .25 (u-space quadrature)."""
import numpy as np
from scipy.integrate import quad
from r3_bl_sign import lnL, cumulants

k, th, v0, T = 1.0, 0.04, 0.09, 0.25
kap = cumulants(k, th, 1.0, v0, T)
m, c2, c3 = kap[1] / T, kap[2] / T**2, kap[3] / T**3
print("terms: mu3 term", c3 / (16 * m**2.5), " -15V^2 term", -15 * c2**2 / (128 * m**3.5))
for xi in (0.05, 0.1, 0.15, 0.2, 0.3):
    f = lambda u: (-np.expm1(lnL(u * u / T, k, th, xi, v0, T))).real / (u * u)
    e = (quad(f, 0, 1, epsabs=0, epsrel=2e-14, limit=500)[0] + quad(f, 1, np.inf, epsabs=0, epsrel=2e-14, limit=500)[0]) / np.sqrt(np.pi)
    V = c2 * xi**2
    bl = np.sqrt(m) - V / (8 * m**1.5)
    print(f"xi {xi}: exact {100*e:.12f} BL {100*bl:.12f} exact-BL {100*(e-bl):+.3e} vol pts")
