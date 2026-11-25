import numpy as np
from math import sqrt, pi
from scipy import integrate
def logL_cf(s, ka, th, xi, v0, T):
    g_ = np.sqrt(ka*ka + 2*xi*xi*s); e = np.exp(-g_*T); gp = g_ + ka
    g = 2*xi*xi*s/gp**2
    B = 2*s*(1 - e)/(gp*(1 + g*e))
    def l1p_over(x):  # log1p(x)/x, x -> 0 safe
        return np.where(np.abs(x) < 1e-12, 1 - x/2, np.log1p(x)/np.where(x == 0, 1, x))
    t1 = l1p_over(g)*2*s/gp**2
    t2 = l1p_over(g*e)*2*s*e/gp**2
    lnA = 2*ka*th*(t1 - t2 - s*T/gp)
    return lnA - B*v0
def k_vol(ka, th, xi, v0, T):
    f = lambda u: -np.expm1(logL_cf(u*u/T, ka, th, xi, v0, T))/(u*u)
    I = integrate.quad(f, 0, 1, epsabs=0, epsrel=1e-13, limit=1000)[0] + integrate.quad(f, 1, np.inf, epsabs=0, epsrel=1e-13, limit=1000)[0]
    return 100*I/sqrt(pi)
for xi in (.025, .05, .1, .2, .4):
    kv = k_vol(2., .04, xi, .04, 1.)
    print(f"xi {xi}: K_vol {kv:.10f} gap/xi^2 {(20 - kv)/xi**2:.5f}")
