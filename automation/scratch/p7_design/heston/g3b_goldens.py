"""G3b: 12-digit goldens for the recalibration decomposition example and the G2(c) four-way vega point."""
import math
import numpy as np
from hlib import heston_call_gl, heston_call_quad
np.set_printoptions(precision=12, floatmode="fixed", linewidth=200)
K = np.array([90.0, 100.0, 110.0]); r, q = 0.03, 0.01
p0 = (2.0, 0.04, 0.5, -0.7, 0.04); p1 = (2.3, 0.04, 0.5, -0.65, 0.045)
S0, S1, T0, T1 = 100.0, 102.0, 0.5, 0.5 - 1 / 365
V = lambda S, T, p: heston_call_gl(S, K, T, r, q, *p)
a, b, c, d = V(S0, T0, p0), V(S1, T1, p0), V(S0, T0, p1), V(S1, T1, p1)
print("V(m0,p0)", a); print("V(m1,p0)", b); print("V(m0,p1)", c); print("V(m1,p1)", d)
print("market-first: market", b - a, " calib", d - b)
print("calib-first : calib ", c - a, " market", d - c)
print("2-player Shapley: market", 0.5 * ((b - a) + (d - c)), " calib", 0.5 * ((d - b) + (c - a)))
print("order gap", (b - a) - (d - c))
# quad cross-check of one corner
print("quad check V(m1,p1) K=100:", heston_call_quad(S1, 100.0, T1, r, q, *p1))
