"""Round-3 critic: HE-G7 long-maturity ATM IVs (own Gatheral-CF Lewis pricer) and the extrapolation rule."""
import numpy as np
from scipy.integrate import quad
from scipy.optimize import brentq, minimize_scalar
from scipy.stats import norm


def cf(u, T, k, th, xi, rho, v0):
    a = -0.5 * u * u - 0.5j * u
    be = k - rho * xi * 1j * u
    ga = 0.5 * xi * xi
    d = np.sqrt(be * be - 4 * a * ga)
    rm = (be - d) / (xi * xi); rp = (be + d) / (xi * xi)
    g = rm / rp
    e = np.exp(-d * T)
    D = rm * (1 - e) / (1 - g * e)
    C = k * (rm * T - 2 / (xi * xi) * np.log((1 - g * e) / (1 - g)))
    return np.exp(C * th + D * v0)


def atm_call(T, p):
    f = lambda u: (cf(u - 0.5j, T, *p)).real / (u * u + 0.25)
    I = quad(f, 0, np.inf, limit=500, epsabs=1e-15, epsrel=1e-13)[0]
    return 100.0 * (1 - I / np.pi)


def iv(C, T):
    return brentq(lambda s: 100 * (2 * norm.cdf(0.5 * s * np.sqrt(T)) - 1) - C, 1e-4, 3, xtol=1e-15)


def sig_inf(k, th, xi, rho):
    a = 2 * k - rho * xi
    return np.sqrt(4 * k * th / (a + np.sqrt(a * a + xi * xi * (1 - rho * rho))))


def Lam(pp, k, th, xi, rho):
    return k * th / xi**2 * (k - rho * xi * pp - np.sqrt((k - rho * xi * pp) ** 2 - xi**2 * (pp * pp - pp)))


Ts = np.array([1, 5, 10, 30, 60, 120.0])
for name, p in (("MS-02", (2.0, 0.04, 0.4, -0.7, 0.04)), ("Feller-violating", (1.5, 0.06, 0.8, -0.5, 0.03)),
                ("xi .1 rho 0", (2.0, 0.04, 0.1, 0.0, 0.04))):
    k, th, xi, rho, v0 = p
    s_inf = sig_inf(k, th, xi, rho)
    m = minimize_scalar(lambda x: Lam(x, k, th, xi, rho), bounds=(0, 1), method="bounded", options={"xatol": 1e-12})
    ivs = np.array([iv(atm_call(T, p), T) for T in Ts])
    print(f"{name}: sigma_inf {s_inf:.10f} (-8 min Lambda -> {np.sqrt(-8*m.fun):.10f})")
    print("   IVs", " / ".join(f"{x:.10f}" for x in ivs))
    sel = Ts >= 10
    x, y = 1 / Ts[sel], ivs[sel] ** 2
    c_ls = np.polyfit(x, y, 2)                    # least squares over T 10, 30, 60, 120
    c_3 = np.polyfit(x[1:], y[1:], 2)             # exact through T 30, 60, 120
    print(f"   quad-in-1/T IV^2 extrap: LS(10..120) {np.sqrt(c_ls[-1]) - s_inf:+.3e}; exact(30,60,120) "
          f"{np.sqrt(c_3[-1]) - s_inf:+.3e}")
    sl = np.polyfit(np.log(Ts[3:]), np.log(np.abs(ivs[3:] - s_inf)), 1)[0]
    print(f"   loglog slope |IV - sigma_inf| T 30..120: {sl:.3f}")
