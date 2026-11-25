"""How often does the spec's R^2 < 0.95 warning fire on exact fBM? Is zeta_q non-decreasing in q?"""
import sys
import numpy as np
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fgn_dh, m_offset, ols  # noqa: E402

q_grid = [0.5, 1, 1.5, 2, 3]
ld = np.log(np.arange(1, 31))
for H in (0.06, 0.10, 0.14, 0.30):
    low = np.zeros(len(q_grid)); r2min = np.ones(len(q_grid)); nondec_fail = 0
    for s in range(200):
        x = np.concatenate([[0.0], np.cumsum(0.3 * fgn_dh(3499, H, np.random.default_rng(99000 + s))[0])])
        m = m_offset(x, q_grid, list(range(1, 31)))
        z = []
        for i in range(len(q_grid)):
            b, se, r2 = ols(ld, np.log(m[i]))
            low[i] += r2 < 0.95; r2min[i] = min(r2min[i], r2); z.append(b[1])
        nondec_fail += np.any(np.diff(z) < 0)
    print(f"H={H}: share R2<0.95 by q {np.round(low/200,3)}; min R2 by q {np.round(r2min,4)}; zeta_q decreasing somewhere: {nondec_fail}/200")
