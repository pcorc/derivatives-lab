"""Second-method checks for the vol-swap convexity goldens.

(a) cancellation-free CIR transform: 1 - L(s) = -expm1(log L), log L = (2 k th / xi^2)[log1p(g) - log1p(g e) -
    (gam - k) T / 2] - B v0, g = (gam - k)/(gam + k) = 2 xi^2 s/(gam + k)^2, gam - k = 2 xi^2 s/(gam + k).
(b) exact CIR simulation (noncentral chi-square transitions), Simpson on a fine grid, E sqrt(X), E X, Var X.
(c) Carr-Lee: ATM implied vol under Heston rho = 0 vs K_vol (own Lewis pricer).
(d) capped variance swap E[min(X, c)] by Bromwich inversion of the transform + the simulation.
"""
import math
import sys
import os
import numpy as np
from scipy import integrate, optimize
from scipy.stats import norm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from g_volswap import cir_laplace, int_var_mean, int_var_var, e_sqrt_X  # noqa: E402


def log_laplace_cf(s, T, k, th, xi, v0):
    s = np.asarray(s, dtype=complex)
    gam = np.sqrt(k * k + 2 * xi * xi * s)
    gpk = gam + k
    gmk = 2 * xi * xi * s / gpk
    g = gmk / gpk
    e = np.exp(-gam * T)
    B = 2 * s * (1 - e) / (gpk * (1 + g * e))
    # (2 k th / xi^2) * [log1p(g) - log1p(g e) - gmk T/2], with g/xi^2 and gmk/xi^2 formed without dividing
    g_x = 2 * s / gpk**2                  # g / xi^2
    gmk_x = 2 * s / gpk                   # (gam - k) / xi^2
    def l1p_over(x, x_over):              # log1p(x) / xi^2 = log1p(x)/x * x_over
        x = np.asarray(x, dtype=complex)
        small = np.abs(x) < 1e-8
        r = np.where(small, 1 - x / 2 + x * x / 3, np.log1p(np.where(small, 1.0, x)) / np.where(small, 1.0, x))
        return r * x_over
    logA = 2 * k * th * (l1p_over(g, g_x) - l1p_over(g * e, g_x * e) - gmk_x * T / 2)
    return logA - B * v0


def e_sqrt_X_cf(T, k, th, xi, v0):
    def f(u):
        s = u * u / T
        return 2.0 * (-np.expm1(log_laplace_cf(s, T, k, th, xi, v0))).real / (u * u)
    m = int_var_mean(T, k, th, v0) / T
    c = 1 / math.sqrt(m)
    pts = [1e-300, 0.1 * c, c, 10 * c, 100 * c]
    tot = 0.0
    for a, b in zip(pts[:-1], pts[1:]):
        tot += integrate.quad(f, a, b, epsabs=0, epsrel=1e-13, limit=400)[0]
    tot += integrate.quad(f, pts[-1], np.inf, epsabs=0, epsrel=1e-13, limit=400)[0]
    return tot / (2 * math.sqrt(math.pi))


def sim_cir_integral(T, k, th, xi, v0, n_paths, n_steps, seed):
    """Exact CIR transitions; Simpson's rule for int v (n_steps even). Returns I per path."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    c = xi * xi * (1 - math.exp(-k * dt)) / (4 * k)
    df = 4 * k * th / (xi * xi)
    v = np.full(n_paths, v0)
    w = np.ones(n_steps + 1)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    I = w[0] * v
    for j in range(1, n_steps + 1):
        nc = v * math.exp(-k * dt) / c
        v = c * rng.noncentral_chisquare(df, nc)
        I = I + w[j] * v
    return I * dt / 3


def lewis_call(S, K, T, r, q, k, th, xi, rho, v0):
    """Lewis (2001) single integral with Gatheral's CF of x = ln(S_T/F); contour u - i/2."""
    F = S * math.exp((r - q) * T)
    kk = math.log(F / K)

    def cf(z):
        beta = k - rho * xi * 1j * z
        d = np.sqrt(beta * beta + xi * xi * (z * z + 1j * z))
        g = (beta - d) / (beta + d)
        e = np.exp(-d * T)
        D = (beta - d) / xi**2 * (1 - e) / (1 - g * e)
        C = k * th / xi**2 * ((beta - d) * T - 2 * np.log((1 - g * e) / (1 - g)))
        return np.exp(C + D * v0)

    f = lambda u: (np.exp(1j * u * kk) * cf(u - 0.5j)).real / (u * u + 0.25)
    val = integrate.quad(f, 0, np.inf, epsabs=1e-14, epsrel=1e-12, limit=500)[0]
    return math.exp(-r * T) * (F - math.sqrt(F * K) / math.pi * val)


def bs_call(S, K, T, r, q, s):
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * math.sqrt(T))
    return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d1 - s * math.sqrt(T))


def capped_mean(T, k, th, xi, v0, c, a=None):
    """E[min(X, c)] = c - E[(c - X)^+],  E[(c - X)^+] = (1/pi) int_0^inf Re[L(a+iu) e^{(a+iu)c}/(a+iu)^2] du
    for the Laplace transform of X = I/T (Bromwich, a > 0)."""
    if a is None:
        a = 2.0 / c
    def f(u):
        z = a + 1j * u
        return (np.exp(log_laplace_cf(z / T, T, k, th, xi, v0) + z * c) / (z * z)).real
    val = 0.0
    edges = [0, 1 / c, 10 / c, 100 / c, 1000 / c]
    for lo, hi in zip(edges[:-1], edges[1:]):
        val += integrate.quad(f, lo, hi, epsabs=1e-15, epsrel=1e-12, limit=800)[0]
    val += integrate.quad(f, edges[-1], np.inf, epsabs=1e-15, epsrel=1e-12, limit=800)[0]
    put = val / math.pi
    return c - put


if __name__ == "__main__":
    k, th, v0, T = 2.0, 0.04, 0.04, 1.0
    print("=== (a) two evaluations of E sqrt X (vol pts) ===")
    for xi in (0.05, 0.1, 0.4, 0.8, 1.2):
        a = 100 * e_sqrt_X(T, k, th, xi, v0)
        b = 100 * e_sqrt_X_cf(T, k, th, xi, v0)
        print(f"  xi {xi}: naive {a:.12f}  cancellation-free {b:.12f}  diff {a-b:+.2e}")
    print("  cf log L at tiny s vs mean:", -log_laplace_cf(1e-12, T, k, th, 0.4, v0).real / 1e-12)

    print("=== (b) exact CIR simulation, Simpson, 40k paths x 200 steps, independent seeds ===")
    for xi, seed in ((0.4, 101), (0.8, 102), (1.2, 103)):
        I = sim_cir_integral(T, k, th, xi, v0, 40_000, 200, seed)
        X = I / T
        sq = np.sqrt(X)
        ex = 100 * e_sqrt_X_cf(T, k, th, xi, v0)
        z = (100 * sq.mean() - ex) / (100 * sq.std(ddof=1) / math.sqrt(len(sq)))
        print(f"  xi {xi}: MC K_vol {100*sq.mean():.5f} +/- {100*sq.std(ddof=1)/math.sqrt(len(sq)):.5f}"
              f"  exact {ex:.5f} z {z:+.2f};  E X {X.mean():.6f} (0.04), Var X {X.var(ddof=1):.6e}"
              f" (exact {int_var_var(T,k,th,xi,v0)/T**2:.6e})")
        if xi == 1.2:
            c = 0.25
            mc_cap = np.minimum(X, c)
            cm = capped_mean(T, k, th, xi, v0, c)
            print(f"  capped (c = 0.25 = (2.5 x 20 vol pts)^2): Bromwich E min(X,c) {cm:.8f}, MC {mc_cap.mean():.8f}"
                  f" +/- {mc_cap.std(ddof=1)/math.sqrt(len(X)):.8f}; cap value E[(X-c)^+] = {0.04-cm:.8f}"
                  f" ({1e4*(0.04-cm):.4f} var pts); P(X > c) MC {np.mean(X > c):.5f}")
    for xi in (0.4, 0.8):
        c = 0.25
        cm = capped_mean(T, k, th, xi, v0, c)
        print(f"  Bromwich xi {xi}: E[(X - .25)^+] = {0.04-cm:.3e}  ({1e4*(0.04-cm):.6f} var pts)")
    # a check of the Bromwich routine on a cap at the mean (no tail): c = 0.04, xi .8, MC
    I = sim_cir_integral(T, k, th, 0.8, v0, 40_000, 200, 104)
    cm = capped_mean(T, k, th, 0.8, v0, 0.04)
    print(f"  cap at the mean, xi .8: Bromwich E min(X,.04) {cm:.7f}  MC {np.minimum(I,0.04).mean():.7f}"
          f" +/- {np.minimum(I,0.04).std(ddof=1)/200:.7f}")

    print("=== (c) Carr-Lee: ATM (K = F) implied vol under Heston rho = 0, r = q = 0 ===")
    for xi in (0.4, 0.8, 1.2):
        C = lewis_call(100, 100, T, 0, 0, k, th, xi, 0.0, v0)
        iv = optimize.brentq(lambda s: bs_call(100, 100, T, 0, 0, s) - C, 1e-4, 3, xtol=1e-14)
        print(f"  xi {xi}: ATM call {C:.10f}  ATM IV {100*iv:.6f} vol pts  K_vol {100*e_sqrt_X_cf(T,k,th,xi,v0):.6f}"
              f"  K_var 20  (IV - K_vol {100*iv-100*e_sqrt_X_cf(T,k,th,xi,v0):+.4f})")
