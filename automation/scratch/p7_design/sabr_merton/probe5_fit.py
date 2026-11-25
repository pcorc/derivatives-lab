"""Probe 5: SABR fit_smile round trips and the beta/rho non-identifiability demo."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import least_squares
from sabr_ref import hagan, hagan_atm, alpha_from_atm

def fit_rho_nu(K, vols, f, T, beta, satm, x0=(0.0, 0.5), w=None):
    w = np.ones_like(K) if w is None else w
    def res(p):
        rho, nu = p
        a, _ = alpha_from_atm(satm, f, T, beta, rho, nu)
        if not np.isfinite(a):
            return np.full(K.shape, 1.0)
        return np.sqrt(w) * (hagan(K, f, T, a, beta, rho, nu) - vols)
    sol = least_squares(res, x0, bounds=([-0.999, 1e-6], [0.999, 5.0]), xtol=1e-15, ftol=1e-15, gtol=1e-15,
                        method="trf", x_scale="jac")
    a, _ = alpha_from_atm(satm, f, T, beta, *sol.x)
    return a, sol

def fit_3(K, vols, f, T, beta, x0):
    def res(p):
        a, rho, nu = p
        return hagan(K, f, T, a, beta, rho, nu) - vols
    sol = least_squares(res, x0, bounds=([1e-8, -0.999, 1e-6], [np.inf, 0.999, 5.0]), xtol=1e-15,
                        ftol=1e-15, gtol=1e-15, x_scale="jac")
    return sol

# --- round trip, rates set (MS-09 params) -------------------------------------------------------
f, T, a, b, rho, nu = 0.05, 2.0, 0.03, 0.5, -0.3, 0.4
K = f * np.array([0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6, 2.0])
vols = hagan(K, f, T, a, b, rho, nu)
satm = hagan_atm(f, T, a, b, rho, nu)
for x0 in [(0.0, 0.5), (0.5, 1.5), (-0.9, 0.05)]:
    ah, sol = fit_rho_nu(K, vols, f, T, b, satm, x0)
    print(f"2-param fit from {x0}: alpha {ah:.15f} rho {sol.x[0]:.15f} nu {sol.x[1]:.15f} "
          f"errs {ah-a:+.1e} {sol.x[0]-rho:+.1e} {sol.x[1]-nu:+.1e} max|res| {np.abs(sol.fun).max():.1e} nfev {sol.nfev}")
for x0 in [(0.02, 0.0, 0.5), (0.05, 0.5, 1.5)]:
    sol = fit_3(K, vols, f, T, b, x0)
    print(f"3-param fit from {x0}: {sol.x} errs {sol.x - np.array([a, rho, nu])} max|res| {np.abs(sol.fun).max():.1e}")

# --- noisy smile: Jacobian SEs at 1bp vol noise ----------------------------------------------------
rng = np.random.default_rng(0)
noisy = vols + 1e-4 * rng.standard_normal(K.size)
sol = fit_3(K, noisy, f, T, b, (a, rho, nu))
J = sol.jac; s2 = (sol.fun @ sol.fun) / (K.size - 3)
cov = s2 * np.linalg.inv(J.T @ J); se = np.sqrt(np.diag(cov))
print("noisy 1bp: est", sol.x, "SE", se, "corr(a,rho,nu)\n", cov / np.outer(se, se))

# --- beta/rho non-identifiability: fit beta in {0, 1} to the beta=0.5 smile ------------------------
for bfit in (0.0, 0.25, 0.75, 1.0):
    ah, sol = fit_rho_nu(K, vols, f, T, bfit, satm, (0.0, 0.5))
    print(f"fit beta={bfit} to beta=0.5 smile: alpha {ah:.6g} rho {sol.x[0]:+.4f} nu {sol.x[1]:.4f} "
          f"max|dIV| {np.abs(sol.fun).max()*1e4:.2f} bp  rms {np.sqrt(np.mean(sol.fun**2))*1e4:.2f} bp")
# narrower strikes (typical liquid 0.8-1.25)
Kn = f * np.array([0.8, 0.9, 1.0, 1.1, 1.25]); vn = hagan(Kn, f, T, a, b, rho, nu)
for bfit in (0.0, 1.0):
    ah, sol = fit_rho_nu(Kn, vn, f, T, bfit, satm, (0.0, 0.5))
    print(f"[0.8-1.25] fit beta={bfit}: alpha {ah:.6g} rho {sol.x[0]:+.4f} nu {sol.x[1]:.4f} max|dIV| {np.abs(sol.fun).max()*1e4:.3f} bp")

# --- equity beta=1 round trip ---------------------------------------------------------------------
f, T, a, b, rho, nu = 100.0, 0.5, 0.2, 1.0, -0.6, 0.8
K = f * np.array([0.7, 0.8, 0.9, 0.95, 1.0, 1.05, 1.1, 1.2, 1.3])
vols = hagan(K, f, T, a, b, rho, nu); satm = hagan_atm(f, T, a, b, rho, nu)
ah, sol = fit_rho_nu(K, vols, f, T, b, satm, (0.0, 0.3))
print(f"equity beta=1 2-param: errs {ah-a:+.1e} {sol.x[0]-rho:+.1e} {sol.x[1]-nu:+.1e}")
