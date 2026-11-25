import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sabr_ref import _zx_naive, _zx_stable
from decimal import Decimal as D
def zx_dec(z, rho):
    z, rho = D(repr(z)), D(repr(rho)); one = D(1)
    return float(z / (((one - 2 * rho * z + z * z).sqrt() + z - rho) / (one - rho)).ln())
for rho in (0.0, 0.999, -0.999):
    worst = (0, None)
    for z in [1e-7, 9.99e-7, 1.001e-6, 2e-6, 1e-5, 1e-3, -1e-3, 0.1, -0.1, 1.0, -1.0, 5.0, -5.0, 30.0, -30.0, -300.0, 300.0, -3000.0, 3000.0]:
        e = abs(float(_zx_naive(np.array(z), rho)) / zx_dec(z, rho) - 1)
        if e > worst[0]: worst = (e, z)
    print("rho", rho, "naive worst rel err", worst)
    for z in (1.001e-6, -1.001e-6, -3000.0):
        print("   z", z, "naive", abs(float(_zx_naive(np.array(z), rho)) / zx_dec(z, rho) - 1), "stable", abs(float(_zx_stable(np.array(z), rho)) / zx_dec(z, rho) - 1))
