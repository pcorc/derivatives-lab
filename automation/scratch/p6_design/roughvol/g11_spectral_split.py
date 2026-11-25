"""Robust spectral fOU covariance for large lags: split [0,eps] alg-weight, [eps,1] QAWO cos, [1,inf) QAWF."""
import warnings
import numpy as np
from scipy import special as sp, integrate
warnings.simplefilter("error", integrate.IntegrationWarning)
def cov_split(D, H, nu, a):
    K = nu**2 * sp.gamma(2*H+1) * np.sin(np.pi*H) / (2*np.pi)
    f = lambda x: x**(1-2*H) / (a*a + x*x)
    if D == 0:
        return 0.5*nu**2*sp.gamma(2*H+1)*a**(-2*H)
    eps = min(1.0, 1.0/D)
    v0 = integrate.quad(lambda x: np.cos(D*x)/(a*a+x*x), 0, eps, weight="alg", wvar=(1-2*H, 0.0), limit=200)[0]
    v1 = integrate.quad(f, eps, 1.0, weight="cos", wvar=D, limit=400)[0] if eps < 1 else 0.0
    v2 = integrate.quad(f, 1.0, np.inf, weight="cos", wvar=D, limlst=400)[0]
    return 2*K*(v0+v1+v2)
for (H, a) in ((0.14, 0.5), (0.30, 0.2), (0.14, 0.05), (0.53, 0.5), (0.02, 0.5), (0.95, 0.5)):
    for D in (0.0, 1.0, 5.0, 20.0, 100.0, 200.0, 1000.0, 5000.0, 50000.0):
        try:
            c = cov_split(D, H, 0.3, a)
        except integrate.IntegrationWarning as e:
            print(f"H={H} a={a} D={D}: IntegrationWarning {str(e)[:60]}"); continue
        t1 = 0.09 * a**-2 * H*(2*H-1) * D**(2*H-2) if D > 0 else np.nan
        t2 = 0.5*0.09 * a**-4 * (2*H)*(2*H-1)*(2*H-2)*(2*H-3) * D**(2*H-4) if D > 0 else np.nan
        print(f"H={H} a={a} D={D:.0f}: cov={c:.10e}  ratio to 2-term asymptote={c/(t1+t2) if a*D>=20 else float('nan'):.8f}")
