import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings, numpy as np
from math import exp, sqrt
from scipy import optimize
warnings.simplefilter("ignore")
from c_heston import call, iv
r, q = 0.03, 0.01
Ks = [90.0, 100.0, 110.0]
m0 = (100.0, 0.5); m1 = (102.0, 0.5 - 1/365)
p0 = (2.0, .04, .5, -.7, .04); p1 = (2.3, .04, .5, -.65, .045)
V = {}
for mn, m in (("m0", m0), ("m1", m1)):
    for pn, p in (("p0", p0), ("p1", p1)):
        V[(mn, pn)] = np.array([call(m[0], K, m[1], r, q, *p) for K in Ks])
        print(mn, pn, [f"{x:.12f}" for x in V[(mn, pn)]])
mf_m = V[("m1","p0")] - V[("m0","p0")]; mf_c = V[("m1","p1")] - V[("m1","p0")]
cf_c = V[("m0","p1")] - V[("m0","p0")]; cf_m = V[("m1","p1")] - V[("m0","p1")]
print("market-first market", mf_m, "calib", mf_c)
print("calib-first calib", cf_c, "market", cf_m)
print("shapley market", 0.5*(mf_m+cf_m), "calib", 0.5*(mf_c+cf_c))
print("order gap", mf_m - cf_m)
# Forde-Jacquier
def sig_inf(ka, th, xi, rho):
    a = 2*ka - rho*xi
    return sqrt(4*ka*th/(a + sqrt(a*a + xi*xi*(1-rho*rho))))
def Lam(p, ka, th, xi, rho):
    return ka*th/xi**2 * (ka - rho*xi*p - np.sqrt((ka - rho*xi*p)**2 - xi**2*(p*p - p)))
for (ka, th, xi, rho) in ((2,.04,.4,-.7), (1.5,.06,.8,-.5), (2,.04,.1,0.0)):
    res = optimize.minimize_scalar(lambda p: Lam(p, ka, th, xi, rho), bounds=(0.0, 1.0), method="bounded",
                                   options=dict(xatol=1e-14))
    # sigma_inf^2 = 8 Lambda*(0)?? Legendre: Lambda*(0) = sup_p (0*p - Lambda(p)) = -min Lambda
    print("FJ", (ka,th,xi,rho), "closed", repr(sig_inf(ka,th,xi,rho)), "via -8 min Lam", sqrt(-8*res.fun), "p*", res.x)
# long-T ATM IVs for the first set
for T in (1, 5, 10, 30):
    c = call(100.0, 100.0, T, 0.0, 0.0, 2.0, .04, .4, -.7, .04)
    print("T", T, "ATM IV", repr(iv(c, 100.0, 100.0, T, 0.0, 0.0)))
