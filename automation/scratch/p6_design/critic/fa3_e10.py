"""Contract RF4 / G17-G18: E10 split quadrature with epsabs <= 1e-12 Var, IntegrationWarning -> NaN.
Is 'two-term asymptote ratio within 1e-4 for alpha*Delta in [50, 2500] at H in {.02,.14,.30,.53,.95}'
reachable? Also: QAWO on a zero-width interval at Delta = 1 (eps = 1)."""
import warnings
import numpy as np
import scipy
from scipy import special as sp, integrate

print("numpy", np.__version__, "scipy", scipy.__version__)
NU = 0.3


def var(H, a):
    return 0.5 * NU**2 * sp.gamma(2 * H + 1) * a ** (-2 * H)


def cov(D, H, a, epsabs_rel=1e-12, limit=200, limlst=400):
    K = NU**2 * sp.gamma(2 * H + 1) * np.sin(np.pi * H) / (2 * np.pi)
    V = var(H, a)
    ea = epsabs_rel * V / (2 * K)
    f = lambda x: x ** (1 - 2 * H) / (a * a + x * x)
    eps = min(1.0, 1.0 / D)
    with warnings.catch_warnings():
        warnings.simplefilter("error", integrate.IntegrationWarning)
        try:
            v0 = integrate.quad(lambda x: np.cos(D * x) / (a * a + x * x), 0, eps, weight="alg",
                                wvar=(1 - 2 * H, 0.0), epsabs=ea, epsrel=1e-13, limit=limit)[0]
            v1 = integrate.quad(f, eps, 1.0, weight="cos", wvar=D, epsabs=ea, epsrel=1e-13,
                                limit=limit)[0]
            v2 = integrate.quad(f, 1.0, np.inf, weight="cos", wvar=D, epsabs=ea, limlst=limlst)[0]
        except integrate.IntegrationWarning as e:
            return np.nan, str(e)[:50]
    return 2 * K * (v0 + v1 + v2), ""


def asym(D, H, a):
    t1 = NU**2 * a**-2 * H * (2 * H - 1) * D ** (2 * H - 2)
    t2 = 0.5 * NU**2 * a**-4 * (2 * H) * (2 * H - 1) * (2 * H - 2) * (2 * H - 3) * D ** (2 * H - 4)
    return t1 + t2


# zero-width QAWO
with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    out = integrate.quad(lambda x: x, 1.0, 1.0, weight="cos", wvar=1.0)
print("QAWO on [1, 1]:", out, [str(x.message)[:60] for x in w])

a = 0.5
for H in (0.02, 0.14, 0.30, 0.53, 0.95):
    rows = []
    for aD in (50, 200, 1000, 2500):
        D = aD / a
        c, msg = cov(D, H, a)
        rows.append(f"aD {aD}: {'NaN ' + msg if not np.isfinite(c) else f'{c / asym(D, H, a) - 1:+.2e}'}")
    print(f"H {H}: ratio-1 with epsabs 1e-12 Var ->", "; ".join(rows))
# default epsabs (reader's probe) for comparison at the worst cell
for epsrel in (1e-12, 1e-10, 1e-8):
    c, msg = cov(5000.0, 0.02, 0.5, epsabs_rel=epsrel)
    print(f"H .02 a .5 D 5000 epsabs {epsrel:g}*Var: {c!r} {msg} ratio {c / asym(5000.0, 0.02, 0.5) if np.isfinite(c) else np.nan}")
