"""GV-04 flip heuristic goldens (P8 per plan mapping). numpy/scipy only."""
import numpy as np
from scipy.optimize import brentq
import bsm_oracle as O
sig, A = 0.18, 252.0
dt = 1 / A
for d in (2.25, 3.0, 1.0):
    ss = 0.01 * d / np.sqrt(dt)                      # annualized s.d. of IV changes
    tau_star = sig * np.sqrt(dt) / (2 * ss)
    # direct ratio from Greeks at several strikes, sessions axis tau = n/A
    def R(n, K):
        g = O.greeks(7500.0, K, n / A, 0.0, sig, 0.0, 1)
        return float(0.5 * abs(g["gamma"]) * 7500.0 ** 2 * sig ** 2 * dt / (abs(g["vega"]) * ss * np.sqrt(dt)))
    roots = [brentq(lambda n: R(n, K) - 1.0, 0.05, 500) for K in (7300.0, 7500.0, 7700.0)]
    print(f"d={d}: tau*_sessions formula {tau_star * A:.6f} (=9/d {9 / d:.6f}); roots at K 7300/7500/7700: {roots}; "
          f"sd-vs-sd variant sqrt(2)*9/d = {np.sqrt(2) * 9 / d:.4f}")
print("d for 4 sessions: mean-vs-sd", 9 / 4, " sd-vs-sd", np.sqrt(2) * 9 / 4)
