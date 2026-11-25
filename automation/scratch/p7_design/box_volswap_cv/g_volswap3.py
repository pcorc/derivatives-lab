"""Exact-CIR simulation re-check of E sqrt X with the exact E X as control variate (fresh seeds)."""
import math
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_volswap2 import sim_cir_integral, e_sqrt_X_cf  # noqa: E402
from g_volswap import int_var_mean  # noqa: E402

k, th, v0, T = 2.0, 0.04, 0.04, 1.0
EX = int_var_mean(T, k, th, v0) / T
for xi in (0.4, 0.8, 1.2):
    for seed in (2001, 2002):
        X = sim_cir_integral(T, k, th, xi, v0, 40_000, 200, seed) / T
        y = np.sqrt(X)
        xc = X - EX
        beta = np.cov(y, X)[0, 1] / X.var(ddof=1)
        ycv = y - beta * xc
        se = ycv.std(ddof=1) / math.sqrt(len(y))
        ex = e_sqrt_X_cf(T, k, th, xi, v0)
        print(f"xi {xi} seed {seed}: CV K_vol {100*ycv.mean():.5f} +/- {100*se:.5f}  exact {100*ex:.5f}"
              f"  z {(ycv.mean()-ex)/se:+.2f}  (VRF vs plain {y.var()/ycv.var():.1f})")
