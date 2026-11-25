import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings, numpy as np
from math import exp, sqrt
warnings.simplefilter("ignore")
from c_heston import call, bs
S, K, T, r, q, ka, th, v0, rho = 100.0, 110.0, 1.0, 0.03, 0.0, 1.5, 0.05, 0.03, -0.6
vbar = th + (v0 - th) * (1 - exp(-ka * T)) / (ka * T)
V0 = bs(S, K, T, r, sqrt(vbar), q)
hs = np.array([0.04, 0.02, 0.01, 0.005, 0.0025])
D = np.array([(call(S, K, T, r, q, ka, th, h, rho, v0) - V0) / h for h in hs])
print("forward differences", D)
# fit D(h) = a + b h + c h^2 + d h^3
A = np.vander(hs, 4, increasing=True)
coef = np.linalg.lstsq(A, D, rcond=None)[0]
print("extrapolated dV/dxi at 0+:", coef[0])
# also the engine's own scheme at floor 1e-6 would give a + b*1e-6
print("value at h=1e-6 from the fit:", coef[0] + coef[1] * 1e-6)
print("contract golden -1.52666 rel diff:", (-1.52666 - coef[0]) / coef[0])
