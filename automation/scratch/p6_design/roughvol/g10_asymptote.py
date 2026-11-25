"""ERRATA RV-13 large-lag asymptote: which prefactor? spectral fOU cov vs nu^2 a^-2 H(2H-1) D^(2H-2) (CKM Thm 2.3, N=1)
and vs RV-13's 1/2 nu^2 a^-2 H(2H-1) D^(2H-2); also the 2-term CKM expansion."""
import numpy as np
from scipy import special as sp, integrate
def cov_spec(D, H, nu, a):
    K = nu**2 * sp.gamma(2*H+1) * np.sin(np.pi*H) / (2*np.pi)
    g0 = lambda x: np.cos(D*x) / (a*a + x*x)
    v0 = integrate.quad(g0, 0, 1, weight="alg", wvar=(1-2*H, 0.0), limit=400)[0]
    f = lambda x: x**(1-2*H) / (a*a + x*x)
    v1 = integrate.quad(f, 1, np.inf, weight="cos", wvar=D, limlst=400, epsabs=1e-17)[0]
    return 2*K*(v0+v1)
for (H, a) in ((0.14, 0.5), (0.30, 0.2), (0.14, 0.05)):
    for D in (200.0, 1000.0, 5000.0):
        if a*D < 20: continue
        c = cov_spec(D, H, 0.3, a)
        t1 = 0.09 * a**-2 * H*(2*H-1) * D**(2*H-2)               # = 1/2 nu^2 a^-2 * 2H(2H-1) D^(2H-2)
        t2 = 0.5*0.09 * a**-4 * (2*H)*(2*H-1)*(2*H-2)*(2*H-3) * D**(2*H-4)
        rv13 = 0.5 * t1
        print(f"H={H} a={a} D={D:.0f}: spectral={c:.6e} | nu^2 a^-2 H(2H-1)D^(2H-2)={t1:.6e} ratio={c/t1:.5f} | 2-term ratio={c/(t1+t2):.6f} | RV-13 form={rv13:.6e} ratio={c/rv13:.4f}")
