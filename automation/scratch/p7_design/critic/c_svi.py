import sys, os, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")
import numpy as np
from math import exp, sqrt, pi
from scipy import optimize
a, b, rho, m, sig = -0.0410, 0.1331, 0.3060, 0.3586, 0.4153
w = lambda k: a + b*(rho*(k - m) + np.sqrt((k - m)**2 + sig**2))
w1 = lambda k: b*(rho + (k - m)/np.sqrt((k - m)**2 + sig**2))
w2 = lambda k: b*sig**2/((k - m)**2 + sig**2)**1.5
g = lambda k: (1 - k*w1(k)/(2*w(k)))**2 - w1(k)**2/4*(1/w(k) + .25) + w2(k)/2
res = optimize.minimize_scalar(g, bounds=(0.5, 1.2), method="bounded", options=dict(xatol=1e-12))
print("min g", res.fun, "at", res.x)
k = np.arange(-1.0, 2.0, 1e-4); gg = g(k); neg = k[gg < 0]
print("negative interval", neg.min(), neg.max())
print("min w on grid", w(k).min())
dm = lambda kk: -kk/np.sqrt(w(kk)) - np.sqrt(w(kk))/2
ks = res.x
print("Durrleman density at k*", g(ks)/np.sqrt(2*pi*w(ks))*np.exp(-dm(ks)**2/2))
print("Lee slopes b(1±rho)", b*(1 + rho), b*(1 - rho))
# SF-G8 rho = 0 symmetry: kappa 2, theta = v0 .01, xi .4, rho 0, T .5, r = q = 0
from c_heston import call, iv
for kk in (.05, .1, .2):
    for sgn in (1, -1):
        K = 100*exp(sgn*kk)
        c = call(100., K, .5, 0., 0., 2., .01, .4, 0., .01)
        print("k", sgn*kk, repr(iv(c, 100., K, .5, 0., 0.)))
