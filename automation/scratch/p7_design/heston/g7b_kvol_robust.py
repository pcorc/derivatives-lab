"""G7b: robust exact vol-swap strike E[sqrt(V/T)] from the CIR Laplace transform (supersedes g7's first quad route,
which raised IntegrationWarnings). E sqrt X = (1/sqrt(pi)) Int_0^inf (1 - L(u^2)) / u^2 du; 8-pt Gauss head on (0, u0],
panelled quad to U, analytic tail 1/U (L(U^2) ~ 0)."""
import math, warnings
import numpy as np
from scipy.integrate import quad
src = open("g7_cir_volswap.py").read().split("for p, T in")[0]
ns = {}; exec(src, ns)
logL, var_V = ns["logL"], ns["var_V"]

def e_sqrt_u(T, p, U=1e4, u0=1e-2):
    f = lambda u: -math.expm1(logL(u * u, T, **p)) / (u * u)
    xg, wg = np.polynomial.legendre.leggauss(8)
    tot = sum(w * f(u0 / 2 * (x + 1)) for x, w in zip(xg, wg)) * u0 / 2
    a = u0
    for b in np.geomspace(2 * u0, U, 60):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            tot += quad(f, a, b, limit=200, epsabs=1e-13, epsrel=1e-11)[0]
        a = b
    return (tot + 1.0 / U) / math.sqrt(math.pi)

for p, T in ((dict(kappa=2.0, theta=0.04, xi=0.4, v0=0.04), 1.0),
             (dict(kappa=1.0, theta=0.04, xi=0.8, v0=0.04), 1.0),
             (dict(kappa=2.0, theta=0.01, xi=0.1, v0=0.01), 0.5)):
    EV = p["theta"] * T + (p["v0"] - p["theta"]) * (-math.expm1(-p["kappa"] * T)) / p["kappa"]
    Kvar = EV / T
    kv = e_sqrt_u(T, p) / math.sqrt(T); kv2 = e_sqrt_u(T, p, U=3e4, u0=5e-3) / math.sqrt(T)
    vV = var_V(T, **p)
    bl = math.sqrt(Kvar) - (vV / T**2) / (8 * Kvar**1.5)
    print(f"{p} T={T}: K_var {Kvar:.10f} K_vol {kv:.12f} (alt {kv2:.12f}) Jensen gap {math.sqrt(Kvar)-kv:.6e} "
          f"Var(V) {vV:.8e} Brockhaus-Long {bl:.10f} (err {bl-kv:+.3e})")
