import sys, numpy as np
sys.path.insert(0, r"<scratch>\p7_inventory\tree\src")
from dlab.models import heston
K = np.array([90.0, 100.0, 110.0]); r, q = 0.03, 0.01
S1, T1 = 102.0, 0.5 - 1/365
p0 = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
p1 = dict(kappa=2.3, theta=0.04, xi=0.5, rho=-0.65, v0=0.045)
g = heston.price(S1, K, T1, r, q, "call", greeks=True, **p0)
V10 = g.price; V11 = heston.price(S1, K, T1, r, q, "call", **p1).price
ex = g.greeks.extras
gold = dict(dkappa=[-0.041571532, 0.0640950759, 0.1756439403], dtheta=[13.8955961219, 25.7185687936, 28.1785817961],
            dxi=[0.4091263456, -0.9906060129, -2.1460191256], drho=[-0.5659905419, -0.1126412087, 1.2994710083],
            dv0=[26.1837161737, 42.4594108473, 41.3899129498])
for k, v in gold.items():
    print(k, np.asarray(ex[k]), "relerr", np.abs(np.asarray(ex[k])/np.array(v)-1))
res = (V11 - V10) - (ex["dkappa"]*0.3 + ex["drho"]*0.05 + ex["dv0"]*0.005)
gr = np.array([-0.0079874322, -0.0166267903, -0.0221986667])
print("resid", res, "rel vs golden", np.abs(res/gr-1))
# with golden derivatives
res_g = (V11 - V10) - (np.array(gold["dkappa"])*0.3 + np.array(gold["drho"])*0.05 + np.array(gold["dv0"])*0.005)
print("resid with golden derivs", res_g, np.abs(res_g/gr-1))
