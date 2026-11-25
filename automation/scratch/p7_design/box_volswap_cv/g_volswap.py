"""Independent golden values for the vol-swap convexity adjustment (VS.C11, VS-08, VS-19, VS F5).

numpy/scipy only; no dlab import.
X = (1/T) int_0^T v_t dt (continuous QV, annualized decimal variance) under Heston/CIR (Q params).
K_var = 100 sqrt(E X) (vol pts);  K_vol = 100 E[sqrt X] (exact, CIR Laplace transform);
Brockhaus-Long: K_vol ~ K_var - Var(X_pts) / (8 K_var^3), X_pts = 1e4 X.
"""
import math
import sys
import numpy as np
from scipy import integrate, optimize
from scipy.special import gammaln
from scipy.stats import norm


def cir_laplace(lam, T, kappa, theta, xi, v0):
    """E[exp(-lam * int_0^T v dt)], lam >= 0 real or complex with Re >= 0 (stable e^{-gamma T} form)."""
    lam = np.asarray(lam, dtype=complex)
    g = np.sqrt(kappa * kappa + 2.0 * xi * xi * lam)
    e = np.exp(-g * T)
    den = (g + kappa) * (1.0 - e) + 2.0 * g * e
    B = 2.0 * lam * (1.0 - e) / den
    logA = (2.0 * kappa * theta / (xi * xi)) * (np.log(2.0 * g) + 0.5 * (kappa - g) * T - np.log(den))
    return np.exp(logA - B * v0)


def int_var_mean(T, kappa, theta, v0):
    return theta * T + (v0 - theta) * (1.0 - math.exp(-kappa * T)) / kappa


def int_var_var(T, kappa, theta, xi, v0):
    """Var(int_0^T v dt) for CIR, closed form: 2 int_0^T Var(v_s)(1 - e^{-k(T-s)})/k ds, done analytically
    via quad of the exact Var(v_s) (independent of the Laplace transform)."""
    def var_v(s):
        return (v0 * xi**2 / kappa * (math.exp(-kappa * s) - math.exp(-2 * kappa * s))
                + theta * xi**2 / (2 * kappa) * (1 - math.exp(-kappa * s)) ** 2)
    f = lambda s: 2.0 * var_v(s) * (1.0 - math.exp(-kappa * (T - s))) / kappa
    val, _ = integrate.quad(f, 0.0, T, epsabs=0, epsrel=1e-13, limit=200)
    return val


def int_var_var_closed(T, k, th, xi, v0):
    """Fully closed form: Var(v_s) = c0 + c1 e^{-ks} + c2 e^{-2ks}, integrated against (1 - e^{-k(T-s)})."""
    e = math.exp(-k * T)
    c0 = th * xi**2 / (2 * k)
    c1 = xi**2 * (v0 - th) / k
    c2 = xi**2 * (th / 2 - v0) / k
    return (2 / k) * (c0 * (T - (1 - e) / k) + c1 * ((1 - e) / k - T * e) + c2 * (1 - e) ** 2 / (2 * k))


def e_sqrt_X(T, kappa, theta, xi, v0):
    """E sqrt(X), X = I/T: (1/(2 sqrt(pi))) int_0^inf (1 - L(s/T)) s^{-3/2} ds; s = u^2."""
    def f(u):
        s = u * u
        return 2.0 * (1.0 - cir_laplace(s / T, T, kappa, theta, xi, v0).real) / (u * u)
    # integrand ~ 2 E[X] near 0 (finite), ~ 2/u^2 at infinity
    m = int_var_mean(T, kappa, theta, v0) / T
    c = 1.0 / math.sqrt(m)       # natural scale of u
    pts = [0.0, 0.1 * c, c, 10 * c, 100 * c]
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        v, _ = integrate.quad(f, a, b, epsabs=0, epsrel=1e-13, limit=400)
        tot += v
    v, _ = integrate.quad(f, pts[-1], np.inf, epsabs=0, epsrel=1e-12, limit=400)
    tot += v
    return tot / (2.0 * math.sqrt(math.pi))


def table(kappa, theta, v0, T, xis, label):
    print(f"--- {label}: kappa {kappa} theta {theta} v0 {v0} T {T} ---")
    print("  xi    K_var     K_vol_exact  K_vol_BL     gap_exact  gap_BL    BL_err   sd/mean  Feller")
    rows = []
    for xi in xis:
        EX = int_var_mean(T, kappa, theta, v0) / T
        VX = int_var_var(T, kappa, theta, xi, v0) / T**2
        Kvar = 100 * math.sqrt(EX)
        Kvol = 100 * e_sqrt_X(T, kappa, theta, xi, v0)
        BL = Kvar - (1e8 * VX) / (8 * Kvar**3)
        fel = 2 * kappa * theta >= xi * xi
        print(f"  {xi:4.2f}  {Kvar:.6f}  {Kvol:.6f}   {BL:.6f}   {Kvar-Kvol:.6f}  {Kvar-BL:.6f}  {BL-Kvol:+.5f}"
              f"  {math.sqrt(VX)/EX:.4f}   {fel}")
        rows.append((xi, Kvar, Kvol, BL))
    return rows


if __name__ == "__main__":
    k, th, v0, T = 2.0, 0.04, 0.04, 1.0
    # --- self-checks of the transform ---
    xi = 0.4
    h = 1e-4
    L = lambda s: cir_laplace(s, T, k, th, xi, v0).real
    m_fd = -(L(h) - L(-h)) / (2 * h) if False else None
    # mean/var from log-transform derivatives at 0 (complex step on cumulant generating fn)
    lg = lambda s: np.log(cir_laplace(s, T, k, th, xi, v0))
    eps = 1e-20
    mean_cs = -np.imag(lg(1j * eps)) / eps * (-1) if False else None
    # finite differences of log L (real s >= 0 only; one-sided 4-point)
    hs = 1e-3
    c1 = (-25 * lg(0).real + 48 * lg(hs).real - 36 * lg(2 * hs).real + 16 * lg(3 * hs).real - 3 * lg(4 * hs).real) / (12 * hs)
    print("transform checks (xi .4): L(0) =", cir_laplace(0.0, T, k, th, xi, v0))
    print("  E[I] closed", int_var_mean(T, k, th, v0), " -dlogL/ds(0) FD", -c1)
    print("  Var[I] quad", int_var_var(T, k, th, xi, v0), " closed", int_var_var_closed(T, k, th, xi, v0))
    print("  v0 != theta: Var quad", int_var_var(T, k, th, xi, 0.09), " closed", int_var_var_closed(T, k, th, xi, 0.09))
    # second derivative check of log L via central differences around s = 5h (smooth)
    s0, hh = 0.5, 1e-3
    d2 = (lg(s0 + hh).real - 2 * lg(s0).real + lg(s0 - hh).real) / hh**2
    print("  d2 logL/ds2 at s=.5 (positive = conditional variance under tilt):", d2)

    xis = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2]
    rows = table(k, th, v0, T, xis, "VS-08 base")
    table(k, th, 0.09, T, [0.1, 0.4, 0.8, 1.2], "v0 != theta")
    table(k, th, v0, 0.25, [0.1, 0.4, 0.8, 1.2], "T = 0.25")
    table(1.0, 0.04, 0.04, 1.0, [0.4, 0.8], "kappa 1")

    # --- xi -> 0: gap vs xi^2 (continuous monitoring adjustment -> 0 like xi^2) ---
    print("--- xi -> 0 limit: gap / xi^2 ---")
    for xi in (0.2, 0.1, 0.05, 0.025):
        EX = int_var_mean(T, k, th, v0) / T
        g = 100 * math.sqrt(EX) - 100 * e_sqrt_X(T, k, th, xi, v0)
        print(f"  xi {xi}: gap {g:.10f}  gap/xi^2 {g/xi**2:.8f}")

    # --- discrete monitoring floor under BS (xi = 0): exact chi-square ---
    print("--- discrete daily monitoring at xi = 0 (BS sigma .2, T 1, N obs, zero drift) ---")
    for N in (21, 63, 252):
        ratio = math.exp(0.5 * math.log(2.0 / N) + gammaln((N + 1) / 2) - gammaln(N / 2))
        print(f"  N {N}: E sqrt(sum r^2 / T) / sigma = {ratio:.10f} -> K_vol {20*ratio:.6f}, gap {20*(1-ratio):.6f} vol pts"
              f"  (BL with Var=2 sigma^4/N: {20 - (1e8*2*0.04**2/N)/(8*20**3):.6f})")
