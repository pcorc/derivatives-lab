"""Critic probe: RC-G1 decomposition goldens at rtol 1e-9 vs the committed adaptive pricer
(price_grid is specified to reuse its kernels at quad_tol 1e-12). Reports the relative error of
the 12 V's and of the derived differences (market / calibration / order gap)."""
import numpy as np
from dlab.models import heston as dh
K = np.array([90., 100., 110.]); r, q = 0.03, 0.01
p0 = (2.0, 0.04, 0.5, -0.7, 0.04); p1 = (2.3, 0.04, 0.5, -0.65, 0.045)
m0 = (100.0, 0.5); m1 = (102.0, 0.5 - 1/365)
gold = {("m0","p0"): [12.775487646912, 5.729386845231, 1.484657728583],
        ("m1","p0"): [14.482343114541, 7.053964903916, 2.139687819788],
        ("m0","p1"): [12.873836186350, 5.963684263932, 1.769210147368],
        ("m1","p1"): [14.564503276482, 7.263231630173, 2.442105450343]}
V = {}
for mn, m in (("m0", m0), ("m1", m1)):
    for pn, p in (("p0", p0), ("p1", p1)):
        V[(mn, pn)] = np.asarray(dh.price(m[0], K, m[1], r, q, "call", *p).price)
        print(mn, pn, "max rel err vs golden %.1e" % np.max(np.abs(V[(mn, pn)]/gold[(mn, pn)] - 1)))
G = {k: np.array(v) for k, v in gold.items()}
def comps(D):
    mf_c = D[("m1","p1")] - D[("m1","p0")]; cf_c = D[("m0","p1")] - D[("m0","p0")]
    gap = (D[("m1","p0")] - D[("m0","p0")]) - (D[("m1","p1")] - D[("m0","p1")])
    return mf_c, cf_c, gap
for name, a, b in zip(("mf.calibration", "cf.calibration", "order_gap"), comps(V), comps(G)):
    print("%-15s rel err %s" % (name, np.abs(a/b - 1)))
