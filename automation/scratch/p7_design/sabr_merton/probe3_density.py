"""Probe 3: Breeden-Litzenberger density check on Hagan vols (undiscounted Black on forward)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.special import ndtr
from sabr_ref import hagan, hagan_atm

def C(f, K, T, sig):
    s = sig * np.sqrt(T); d1 = np.log(f / K) / s + 0.5 * s
    return f * ndtr(d1) - K * ndtr(d1 - s)

def dens(Kgrid, f, T, a, b, rho, nu, rel=1e-4):
    h = rel * Kgrid
    c = lambda K: C(f, K, T, hagan(K, f, T, a, b, rho, nu))
    return (c(Kgrid + h) - 2 * c(Kgrid) + c(Kgrid - h)) / h**2

cases = {
    "HKLW2014 arb-free SABR example (f=.0325,T=10,a=.0873,b=.7,rho=-.48,nu=.47)": (0.0325, 10.0, 0.0873, 0.7, -0.48, 0.47),
    "MS-09 params (f=.05,T=2,a=.03,b=.5,rho=-.3,nu=.4)": (0.05, 2.0, 0.03, 0.5, -0.3, 0.4),
    "equity beta=1 (f=100,T=1,a=.2,rho=-.5,nu=.5)": (100.0, 1.0, 0.2, 1.0, -0.5, 0.5),
    "equity beta=1 long (f=100,T=5,a=.2,rho=-.5,nu=.5)": (100.0, 5.0, 0.2, 1.0, -0.5, 0.5),
    "equity beta=1 high nu (f=100,T=2,a=.2,rho=-.7,nu=1.0)": (100.0, 2.0, 0.2, 1.0, -0.7, 1.0),
}
for name, (f, T, a, b, rho, nu) in cases.items():
    satm = hagan_atm(f, T, a, b, rho, nu); s = satm * np.sqrt(T)
    for span in (4.0, 6.0):
        K = f * np.exp(np.linspace(-span * s, span * s, 2001))
        p1 = dens(K, f, T, a, b, rho, nu, 1e-4); p2 = dens(K, f, T, a, b, rho, nu, 1e-3)
        i = np.argmin(p1)
        neg = K[p1 < 0]
        print(f"{name} span ±{span}s: sigATM={satm:.6f} min dens={p1[i]:.6g} (h=1e-3: {p2[i]:.6g}) at K={K[i]:.6g} "
              f"K/f={K[i]/f:.4f}; negative on K in [{neg.min() if neg.size else np.nan:.4g}, {neg.max() if neg.size else np.nan:.4g}] "
              f"n_neg={neg.size}")
    # mass over a wide grid (should be ~1) and first-derivative check C'(K->0) -> -1
    K = np.linspace(1e-6 * f, 20 * f, 400001)
