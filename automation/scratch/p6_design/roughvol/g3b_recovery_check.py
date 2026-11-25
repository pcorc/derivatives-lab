"""Pin the closed-loop H-recovery spread with 400 seeds; offset vs overlap end-effects per (q, Delta)."""
import sys
import numpy as np
sys.path.insert(0, r"<scratch>\p6_design\roughvol")
from rvlib import fgn_dh, m_offset, m_overlap, ols  # noqa: E402

q_grid = [0.5, 1, 1.5, 2, 3]
d_grid = list(range(1, 31))
ld = np.log(d_grid)
for H in (0.10, 0.14, 0.30):
    for base in (0, 50000):
        errs, errs_ov = [], []
        rel = np.zeros((len(q_grid), len(d_grid)))
        for s in range(400):
            rng = np.random.default_rng(base + s)
            x = np.concatenate([[0.0], np.cumsum(0.3 * fgn_dh(3499, H, rng)[0])])
            mo = m_offset(x, q_grid, d_grid)
            mv = m_overlap(x, q_grid, d_grid)
            rel = np.maximum(rel, np.abs(mv / mo - 1))
            errs.append(ols(ld, np.log(mo[3]))[0][1] / 2 - H)
            errs_ov.append(ols(ld, np.log(mv[3]))[0][1] / 2 - H)
        e = np.array(errs); eo = np.array(errs_ov)
        print(f"H={H} base={base}: offset mean={e.mean():+.5f} sd={e.std(ddof=1):.5f} max|e|={np.abs(e).max():.4f} "
              f"P(|e|<=.02)={np.mean(np.abs(e)<=.02):.3f} q99|e|={np.quantile(np.abs(e),.99):.4f} | overlap sd={eo.std(ddof=1):.5f} "
              f"| max rel offset/overlap by q at D=30: {rel[:, -1]}; at D=5: {rel[:, 4]}; scaled max rel/(D/T): {np.max(rel/(np.array(d_grid)/3500)):.3f}")
