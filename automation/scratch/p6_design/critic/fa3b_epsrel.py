"""Same E10 split, epsabs = 1e-12 Var but scipy's DEFAULT epsrel (1.49e-8) on the finite pieces."""
import warnings, numpy as np
from scipy import special as sp, integrate
NU = 0.3
def run(D, H, a, epsrel):
    K = NU**2*sp.gamma(2*H+1)*np.sin(np.pi*H)/(2*np.pi); V = 0.5*NU**2*sp.gamma(2*H+1)*a**(-2*H)
    ea = 1e-12*V
    f = lambda x: x**(1-2*H)/(a*a+x*x); eps = min(1.0, 1.0/D)
    kw = {} if epsrel is None else {"epsrel": epsrel}
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        try:
            v0 = integrate.quad(lambda x: np.cos(D*x)/(a*a+x*x), 0, eps, weight="alg", wvar=(1-2*H, 0.0), epsabs=ea, limit=200, **kw)
            v1 = integrate.quad(f, eps, 1.0, weight="cos", wvar=D, epsabs=ea, limit=200, **kw)
            v2 = integrate.quad(f, 1.0, np.inf, weight="cos", wvar=D, epsabs=ea, limlst=400)
        except integrate.IntegrationWarning as e:
            return f"NaN ({str(e)[:40]})"
    c = 2*K*(v0[0]+v1[0]+v2[0])
    t1 = NU**2*a**-2*H*(2*H-1)*D**(2*H-2); t2 = 0.5*NU**2*a**-4*(2*H)*(2*H-1)*(2*H-2)*(2*H-3)*D**(2*H-4)
    return f"cov {c:.6e} ratio-1 {c/(t1+t2)-1:+.2e}  pieces {v0[0]:.3e} {v1[0]:.3e} {v2[0]:.3e}"
for H, a, D in ((0.02, .5, 5000.), (0.14, .5, 5000.), (0.14, .5, 2000.), (0.30, .5, 5000.)):
    print(H, a, D, "default epsrel:", run(D, H, a, None))
    print(H, a, D, "epsrel 1e-13  :", run(D, H, a, 1e-13))
