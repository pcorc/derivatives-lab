"""Round-3 critic: independent CIR integrated-variance law for VC-G2 / VC-G3 / VC-G4 / VC-G6 (numpy/scipy)."""
import numpy as np
from scipy.integrate import quad, dblquad
from scipy.special import gammaln


def lnL(s, k, th, xi, v0, T):
    """ln E[exp(-s int_0^T v dt)], textbook form with e^{-gT} (independent of the contract's g-form)."""
    g = np.sqrt(k * k + 2 * xi * xi * s)
    e = np.exp(-g * T)
    den = (g + k) + (g - k) * e
    B = 2 * s * (1 - e) / den
    lnA = (2 * k * th / xi**2) * (np.log(2 * g) - np.log(den) + (k - g) * T / 2)
    return lnA - B * v0


def e_sqrt_x(k, th, xi, v0, T):
    # E sqrt(Y) = 1/(2 sqrt(pi)) int_0^inf (1 - E e^{-sY}) s^{-3/2} ds, Y = X = int v / T
    f = lambda s: -np.expm1(lnL(s / T, k, th, xi, v0, T)) * s ** -1.5
    a = quad(f, 0, 1, limit=400, epsabs=0, epsrel=1e-13)[0]
    b = quad(f, 1, np.inf, limit=400, epsabs=0, epsrel=1e-13)[0]
    return (a + b) / (2 * np.sqrt(np.pi))


def moments(k, th, xi, v0, T):
    e = np.exp(-k * T)
    m = th * T + (v0 - th) * (1 - e) / k
    # Var int v via double integral of Cov(v_s, v_t) = xi^2/k [ ... ]: Cov(v_s,v_t)=e^{-k(t-s)} Var(v_s)
    def var_v(s):
        es = np.exp(-k * s)
        return v0 * xi**2 / k * (es - es * es) + th * xi**2 / (2 * k) * (1 - es) ** 2
    vint = 2 * dblquad(lambda t, s: np.exp(-k * (t - s)) * var_v(s), 0, T, lambda s: s, lambda s: T,
                       epsabs=0, epsrel=1e-13)[0]
    return m, vint


def bl(kvar_pts, var_pts2):
    return kvar_pts - var_pts2 / (8 * kvar_pts**3)


def cell(k, th, v0, T, xi):
    m, vint = moments(k, th, xi, v0, T)
    ex, vx = m / T, vint / T**2
    kvol = 100 * e_sqrt_x(k, th, xi, v0, T)
    kvar = 100 * np.sqrt(ex)
    return kvol, kvar, bl(kvar, 1e8 * vx), np.sqrt(vx) / ex, vint


print("VC-G3 Var int v (xi .4, v0=theta)", repr(moments(2, .04, .4, .04, 1)[1]), " v0 .09:", repr(moments(2, .04, .4, .09, 1)[1]))
for xi in (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2):
    kv, kva, b, sm, _ = cell(2, .04, .04, 1, xi)
    print(f"VC-G1/G2 xi {xi}: K_vol {kv:.9f} K_var {kva:.6f} BL {b:.6f} sd/mean {sm:.4f}")
print("VC-G4 v0 .09:", [f"{cell(2, .04, .09, 1, xi)[0]:.6f}" for xi in (0.1, 0.4, 0.8, 1.2)], " K_var",
      f"{cell(2, .04, .09, 1, .4)[1]:.6f}")
print("VC-G4 T .25:", [f"{cell(2, .04, .04, .25, xi)[0]:.6f}" for xi in (0.1, 0.4, 0.8, 1.2)])
print("VC-G4 kappa 1:", [f"{cell(1, .04, .04, 1, xi)[0]:.6f}" for xi in (0.4, 0.8)])
for N in (21, 63, 252):
    rat = np.sqrt(2 / N) * np.exp(gammaln((N + 1) / 2) - gammaln(N / 2))
    print(f"VC-G6 N {N}: ratio {rat:.10f}  BL {bl(20.0, 2 * 400.0**2 / N):.6f}")
# BL <= exact check on the stated grid
viol = []
for k in (1, 2):
    for v0 in (.04, .09):
        for T in (.25, 1):
            for xi in np.linspace(.05, 1.2, 12):
                kv, kva, b, sm, _ = cell(k, .04, v0, T, xi)
                if b > kv + 1e-12:
                    viol.append((k, v0, T, xi, b - kv))
print("BL > exact violations:", viol)
