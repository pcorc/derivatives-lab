import numpy as np, importlib.util, sys
sys.path.insert(0, "p6_design/arch_rev2")
from ladder_precedence import check, bs, skew, S0, T, r, q, L
for lo, step in ((0.5, 0.05), (0.7, 0.05), (0.7, 0.1), (0.5, 0.1), (0.6, 0.1), (0.4, 0.2), (0.2, 0.05), (0.3, 0.05)):
    K = np.round(np.arange(lo, 1.5 + 1e-9, step), 10)*L; C = bs(S0, K, T, r, skew(K), q)
    sb, cb, ex, f2h2, m = check(K, C, S0)
    print(lo, step, "slope", np.flatnonzero(sb), f"{ex.min():+.6e}", "conv", np.flatnonzero(cb), f"{f2h2.min():+.6e}")
