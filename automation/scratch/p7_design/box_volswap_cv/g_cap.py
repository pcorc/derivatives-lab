"""Bromwich cap value stability across the contour abscissa a (deterministic second check)."""
import os, sys, warnings
warnings.simplefilter("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_volswap2 import capped_mean
k, th, v0, T = 2.0, 0.04, 0.04, 1.0
for xi in (0.4, 0.8, 1.2):
    for c in (0.25, 0.04):
        vals = [capped_mean(T, k, th, xi, v0, c, a=m / c) for m in (1.0, 2.0, 5.0)]
        print(f"xi {xi} c {c}: E min(X,c) = " + ", ".join(f"{v:.12f}" for v in vals)
              + f"  spread {max(vals)-min(vals):.1e};  cap value E(X-c)+ = {0.04-vals[1]:.10e}")
