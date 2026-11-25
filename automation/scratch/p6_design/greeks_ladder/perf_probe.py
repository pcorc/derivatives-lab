import time, numpy as np
from dlab.greeks import bsm
S = np.linspace(600, 900, 241); tau = np.geomspace(1, 60, 120)/252
K = np.array([7.4538, 745.38, 670.842, 862.2231]); right = np.array(["call", "put", "put", "call"])
SS = S[:, None, None]; TT = tau[None, :, None]
for order in (1, 2, 3):
    t0 = time.perf_counter()
    for _ in range(5):
        g = bsm.greeks(SS, K, TT, 0.042, np.array([0.5679, 0.1627, 0.1719, 0.1498]), 0.0118, right, order=order)
    print("order", order, "cells", SS.size*K.size*tau.size, "time per call %.3f s" % ((time.perf_counter()-t0)/5))
