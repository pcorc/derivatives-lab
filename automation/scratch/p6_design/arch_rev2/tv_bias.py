"""Architect rev 2: exact Gaussian ratio for the RFSV total over (t, t+D] (same construction as the RV-01 point ratios)."""
import sys, numpy as np
sys.path.insert(0, ".")
from rvlib import kernel_left, cH
import importlib.util
spec = importlib.util.spec_from_file_location("g7", "g7_correction_se_fixtures.py")
src = open("g7_correction_se_fixtures.py").read()
start = src.index("def mse_unit"); end = src.index("\n\n", start)
from scipy import linalg; ns = {"np": np, "linalg": linalg}; exec(src[start:end], ns); mse_unit = ns["mse_unit"]
H, nu, K = 0.14, 0.3, 1000
for D in (1, 5, 20):
    num = 0.0; den = 0.0; numd = 0.0
    for j in range(1, D + 1):
        w = kernel_left(H, j, K); mu = mse_unit(w, j, H)
        num += np.exp(2*nu**2*mu); den += np.exp(2*cH(H)*nu**2*j**(2*H))
    print(f"D={D}: paper total ratio {num/den:.6f}; discrete total ratio 1 by construction")
