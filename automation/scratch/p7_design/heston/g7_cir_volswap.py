"""G7: exact CIR Laplace transform of integrated variance -> E[sqrt(V/T)] (vol-swap strike) and Var(V).
L(s) = E[exp(-s V)], V = Int_0^T v dt, CIR dv = kappa(theta - v)dt + xi sqrt(v) dW:
  gamma = sqrt(kappa^2 + 2 xi^2 s); den = (gamma + kappa)(e^{gamma T} - 1) + 2 gamma
  b = 2 s (e^{gamma T} - 1)/den;  a = (2 kappa theta/xi^2) ln(2 gamma e^{(kappa+gamma)T/2}/den)
  L = exp(a - b v0)
E[sqrt X] = (1/(2 sqrt(pi))) Int_0^inf (1 - E e^{-sX}) s^{-3/2} ds.
Cross-check of L against the Heston CF: E[exp(i z x)] at rho = 0 is not needed; instead MC (fine Euler) below.
"""
import math
import numpy as np
from scipy.integrate import quad, dblquad


def logL(s, T, kappa, theta, xi, v0):
    g = math.sqrt(kappa * kappa + 2 * xi * xi * s)
    em = math.exp(-g * T)
    om = -math.expm1(-g * T)
    denp = (g + kappa) * om + 2 * g * em
    b = 2 * s * om / denp
    a = (2 * kappa * theta / xi**2) * (math.log(2 * g / denp) + (kappa - g) * T / 2)
    return a - b * v0


def L(s, T, kappa, theta, xi, v0):
    return math.exp(logL(s, T, kappa, theta, xi, v0))


def e_sqrt(T, p):
    f = lambda s: -math.expm1(logL(s, T, **p)) * s ** -1.5
    tot = 0.0; a = 0.0
    for b in (1e-3, 1, 10, 100, 1e3, 1e4, 1e5, 1e6, 1e8, np.inf):
        tot += quad(f, a, b, limit=500, epsabs=1e-14, epsrel=1e-12)[0]; a = b
    return tot / (2 * math.sqrt(math.pi))


def var_V(T, kappa, theta, xi, v0):
    var_v = lambda s: v0 * xi**2 / kappa * (math.exp(-kappa * s) - math.exp(-2 * kappa * s)) \
        + theta * xi**2 / (2 * kappa) * (1 - math.exp(-kappa * s)) ** 2
    return 2 * dblquad(lambda t, s: math.exp(-kappa * (t - s)) * var_v(s), 0, T, lambda s: s, lambda s: T,
                       epsabs=1e-16, epsrel=1e-12)[0]


for p, T in ((dict(kappa=2.0, theta=0.04, xi=0.4, v0=0.04), 1.0),
             (dict(kappa=1.0, theta=0.04, xi=0.8, v0=0.04), 1.0),
             (dict(kappa=2.0, theta=0.01, xi=0.1, v0=0.01), 0.5)):
    EV = p["theta"] * T + (p["v0"] - p["theta"]) * (-math.expm1(-p["kappa"] * T)) / p["kappa"]
    # mean from L'(0) as a self-check
    h = 1e-7
    mean_from_L = (1 - L(h, T, **p)) / h
    Kvar = EV / T
    Kvol = e_sqrt(T, p) / math.sqrt(T)
    vV = var_V(T, **p)
    # Var check from L: second derivative of log L at 0
    hh = 1e-5
    lv = (math.log(L(2 * hh, T, **p)) - 2 * math.log(L(hh, T, **p)) + 0.0) / hh**2
    bl = math.sqrt(Kvar) - (vV / T**2) / (8 * Kvar**1.5)
    print(f"{p} T={T}: K_var {Kvar:.10f} (L'(0) check {mean_from_L/T:.8f}); K_vol exact {Kvol:.10f}; "
          f"sqrt(K_var)-K_vol {math.sqrt(Kvar)-Kvol:.4e}; Var(V) {vV:.6e} (log-L curvature {lv:.6e}); "
          f"Brockhaus-Long 2nd-order {bl:.10f} (err {bl-Kvol:+.2e})")

# MC cross-check for the first set (fine full-truncation Euler, exact-ish)
rng = np.random.default_rng(5)
p = dict(kappa=2.0, theta=0.04, xi=0.4, v0=0.04); T = 1.0; n = 200_000; ns = 400
dt = T / ns; v = np.full(n, p["v0"]); V = np.zeros(n)
for _ in range(ns):
    vp = np.maximum(v, 0)
    V += vp * dt
    v += p["kappa"] * (p["theta"] - vp) * dt + p["xi"] * np.sqrt(vp * dt) * rng.standard_normal(n)
x = np.sqrt(V / T)
print(f"MC (FT-Euler 400 steps, 200k): E sqrt(V/T) = {x.mean():.6f} +- {x.std(ddof=1)/math.sqrt(n):.6f}; "
      f"Var(V) = {V.var(ddof=1):.6e}")
