"""Probe 9: alpha-from-ATM root selection edge cases; backbone regression bias; gamma/theta goldens."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from sabr_ref import hagan, hagan_atm, atm_cubic, alpha_from_atm, black76_c

# (a) three-real-root regime: f=.05, T=10, beta=.5, rho=-.9, nu=1
f, T, b, rho, nu = 0.05, 10.0, 0.5, -0.9, 1.0
c = atm_cubic(1.0, f, T, b, rho, nu)  # c0 irrelevant here
c3, c2, c1 = c[:3]
crit = np.roots([3 * c3, 2 * c2, c1]).real
crit.sort()
smax = hagan_atm(f, T, crit[0], b, rho, nu)
print("critical alphas", crit, "first local max of sigma_ATM(alpha) =", smax, "local min =", hagan_atm(f, T, crit[1], b, rho, nu))
for s in (0.10, 0.15, 0.155, 0.16, 0.30):
    a, roots = alpha_from_atm(s, f, T, b, rho, nu)
    rr = np.sort(roots[np.abs(roots.imag) < 1e-12].real)
    slope = (hagan_atm(f, T, a * (1 + 1e-7), b, rho, nu) - hagan_atm(f, T, a * (1 - 1e-7), b, rho, nu)) / (2e-7 * a)
    print(f" sigma_ATM={s}: real roots {rr} -> smallest positive {a:.6g}; dsigATM/dalpha there {slope:+.4g}; "
          f"physical-branch? {a < crit[0]}; sigma_B(0.5f)={float(hagan(0.5*f, f, T, a, b, rho, nu)):.4g}")

# (b) beta=1, rho<0: quadratic with no real root above sigma_max = c1^2/(-4 c2)
f, T, b, rho, nu = 100.0, 10.0, 1.0, -0.9, 1.5
c = atm_cubic(1.0, f, T, b, rho, nu)
c2, c1 = c[1], c[2]
print("\nbeta=1 rho=-.9 nu=1.5 T=10: c2", c2, "c1", c1, "max reachable sigma_ATM = c1^2/(-4c2) =", c1**2 / (-4 * c2),
      "at alpha", -c1 / (2 * c2))
for s in (0.02, 0.0263, 0.2):
    a, roots = alpha_from_atm(s, f, T, b, rho, nu)
    print(f" sigma_ATM={s}: roots {roots} -> {a}")

# (c) backbone regression bias (S5): sigma_ATM(f) with T-correction vs pure backbone
alpha, rho, nu, T = 0.03, -0.3, 0.4, 2.0
for b in (0.0, 0.5):
    fs = np.linspace(0.03, 0.07, 41)
    s_corr = np.array([hagan_atm(x, T, alpha, b, rho, nu) for x in fs])
    s_back = alpha * fs ** (b - 1)
    for name, s in (("T=0 backbone", s_back), ("T=2 Hagan ATM", s_corr)):
        slope = np.polyfit(np.log(fs), np.log(s), 1)[0]
        print(f" beta={b} {name}: OLS slope {slope:.6f} -> beta_hat = {1 + slope:.6f}")

# (d) alpha-fixed gamma, theta, rho goldens (S1 equity set) via complex-step delta + central FD
H = 1e-30
def cs(fun, x): return float(np.imag(fun(x + 1j * H)) / H)
F, K, T, r, a, b, rho, nu = 100.0, 100.0, 1.0, 0.03, 0.2, 1.0, -0.5, 0.5
def V(F_, T_=T, r_=r):  # price with params fixed, alpha-fixed
    return black76_c(F_, K, T_, r_, hagan(K, F_, T_, a, b, rho, nu), "call")
delta = lambda F_: cs(lambda x: V(x), F_)
for h in (1e-2, 1e-3, 1e-4):
    g = (delta(F * (1 + h)) - delta(F * (1 - h))) / (2 * h * F)
    print(f"gamma_alpha (h={h}F) {g:.12g}")
theta = -cs(lambda t: V(F, t), T)        # dV/dt = -dV/dT, F and params fixed
rho_ = cs(lambda rr: V(F, T, rr), r)     # F fixed
Vv = float(np.real(V(F)))
print("theta(F fixed) =", theta, " rho(F fixed) =", rho_, " -T*V =", -T * Vv, " price", Vv)
