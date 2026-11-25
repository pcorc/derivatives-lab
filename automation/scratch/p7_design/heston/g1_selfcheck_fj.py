"""G1: self-check of the independent pricer, then Forde-Jacquier long-T goldens (MS-02)."""
import math
import numpy as np
from scipy.optimize import minimize_scalar
from hlib import cf_closed, cf_ode, heston_call_gl, heston_call_quad, iv_call, bs_call

np.set_printoptions(precision=12)
P = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)

# --- algebra-free check of the closed-form CF against the Riccati ODE
for tau in (0.5, 10.0, 30.0):
    for z in (0.3 - 0.5j, 3.0 - 0.5j, 17.0 - 0.5j, 1.0, 5.0 - 1j):
        a = complex(cf_closed(z, tau, **P)); b = complex(cf_ode(z, tau, **P))
        assert abs(a - b) < 1e-9 * max(1, abs(b)), (tau, z, a, b)
print("closed CF == Riccati ODE (tau .5/10/30, 5 z points): ok")

# --- GL vs quad on a small lattice
for T in (0.25, 1.0, 10.0, 30.0, 60.0):
    K = np.array([80.0, 100.0, 125.0])
    g = heston_call_gl(100.0, K, T, 0.0, 0.0, **P)
    qd = np.array([heston_call_quad(100.0, k, T, 0.0, 0.0, **P) for k in K])
    print(f"T={T:5}: GL {g}  quad-GL max diff {np.max(np.abs(g - qd)):.2e}")

# --- Forde-Jacquier: Lambda(p) = (kappa theta/xi^2)(kappa - rho xi p - sqrt((kappa - rho xi p)^2 - xi^2 (p^2 - p)))
def sig_inf(kappa, theta, xi, rho):
    lam = lambda p: (kappa * theta / xi**2) * (kappa - rho * xi * p
                                               - math.sqrt((kappa - rho * xi * p) ** 2 - xi**2 * (p * p - p)))
    res = minimize_scalar(lam, bounds=(0.0, 1.0), method="bounded", options=dict(xatol=1e-13))
    return math.sqrt(-8.0 * res.fun), res.x

def atm_iv(T, p):
    c = heston_call_quad(100.0, 100.0, T, 0.0, 0.0, **p)
    return iv_call(c, 100.0, 100.0, T, 0.0, 0.0)

sets = {
    "MS-02 (k2 th.04 xi.4 rho-.7 v0.04)": P,
    "Feller-violating (k1.5 th.06 xi.8 rho-.5 v0.03)": dict(kappa=1.5, theta=0.06, xi=0.8, rho=-0.5, v0=0.03),
    "small xi rho0 (k2 th.04 xi.1 rho0 v0.04)": dict(kappa=2.0, theta=0.04, xi=0.1, rho=0.0, v0=0.04),
}
for name, p in sets.items():
    s, pstar = sig_inf(p["kappa"], p["theta"], p["xi"], p["rho"])
    print(f"\n{name}: sigma_inf = {s:.10f}  p* = {pstar:.10f}  sqrt(theta) = {math.sqrt(p['theta']):.6f}")
    Ts = [1.0, 5.0, 10.0, 30.0, 60.0, 120.0]
    ivs = [atm_iv(T, p) for T in Ts]
    for T, v in zip(Ts, ivs):
        print(f"   T={T:6}: ATM IV {v:.10f}  IV - sig_inf {v - s:+.3e}  T*(IV^2 - sig_inf^2) {T * (v * v - s * s):+.6f}")
    # 1/T extrapolation using the last three T
    x = np.array([1 / t for t in Ts[2:]]); y = np.array([v * v for v in ivs[2:]])
    A = np.vstack([np.ones_like(x), x, x * x]).T
    c0 = np.linalg.lstsq(A, y, rcond=None)[0]
    print(f"   quadratic-in-1/T extrapolation of IV^2 (T=10..120): sqrt(c0) = {math.sqrt(c0[0]):.8f} "
          f"(diff vs sig_inf {math.sqrt(c0[0]) - s:+.2e}); slope c1 = {c0[1]:+.6f}")
    # loglog slope of |IV - sig_inf| between T=30 and 120
    d = [abs(v - s) for v in ivs]
    print(f"   loglog slope |IV-sig_inf| T 30->120: {math.log(d[5]/d[3])/math.log(120/30):+.4f}")
