import sys, numpy as np, warnings
sys.path.insert(0, r"<scratch>\p7_inventory\tree\src")
from dlab.models import heston
from dlab.vol.implied import implied_vol
sets = {"A": (dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04), [0.1861284491, 0.1888156323, 0.1906522268, 0.1922799793, 0.1927467973, 0.1929899720]),
        "B": (dict(kappa=1.5, theta=0.06, xi=0.8, rho=-0.5, v0=0.03), [0.1754592070, 0.2056827844, 0.2150792993, 0.2235628166, 0.2261194894, 0.2274849637]),
        "C": (dict(kappa=2.0, theta=0.04, xi=0.1, rho=0.0, v0=0.04), [None]*5+[0.1999715452])}
for name, (p, gold) in sets.items():
    for T, g in zip((1, 5, 10, 30, 60, 120), gold):
        r = heston.price(100.0, 100.0, T, 0.0, 0.0, "call", **p)
        iv, info = implied_vol(r.price, 100.0, 100.0, T, 0.0, 0.0, "call", return_info=True)
        d = r.diagnostics
        s = f"{name} T={T}: price {r.price:.12f} iv {iv:.10f} code {info['code']} conv {d.get('quad_converged')} err {np.ravel(d.get('quad_error_estimate_by_strike'))}"
        if g is not None: s += f" rel {abs(iv/g-1):.2e}"
        print(s)
