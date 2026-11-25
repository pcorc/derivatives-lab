import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sabr_ref import hagan, hagan_atm, _zx_stable
from decimal import Decimal as D
print("neg correction ATM:", hagan_atm(100.0, 10.0, 0.2, 1.0, -0.9, 1.5), " K=80,125:", hagan(np.array([80.0, 125.0]), 100.0, 10.0, 0.2, 1.0, -0.9, 1.5))
def zx_dec(z, rho):
    z, rho = D(repr(z)), D(repr(rho)); one = D(1)
    return float(z / (((one - 2 * rho * z + z * z).sqrt() + z - rho) / (one - rho)).ln())
for z in [1e-5, -1e-5, 1e-3, -1e-3, 0.1, -0.1, 1.0, -1.0, 5.0, -5.0, 30.0, -30.0, -300.0, 300.0, -3000.0]:
    e = abs(float(_zx_stable(np.array(z), 0.999)) / zx_dec(z, 0.999) - 1)
    if e > 1e-15: print("rho=.999 z", z, "rel err", e)
# rho=0, beta=1 symmetry
print("rho=0,beta=1 symmetry:", hagan(80.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3), hagan(125.0, 100.0, 1.0, 0.2, 1.0, 0.0, 0.3))
