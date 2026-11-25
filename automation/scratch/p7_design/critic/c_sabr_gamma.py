import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decimal import Decimal as D, getcontext
getcontext().prec = 60
import math
# 60-digit Hagan (beta = 1 so (fK)^((1-b)/2) = 1), Black-76, and high-precision FD for the alpha-fixed gamma
def ln(x): return x.ln()
def sqrt(x): return x.sqrt()
def ncdf(x):
    # erf via series (x moderate)
    x = x / sqrt(D(2))
    s = D(0); term = x; n = 0
    while True:
        t = term / (2*n + 1)
        s += t
        n += 1
        term = -term * x * x / n
        if abs(t) < D(10) ** -55: break
    erf = 2 / sqrt(D(math.pi) if False else PI) * s
    return (1 + erf) / 2
def pi_dec():
    getcontext().prec += 5
    # Chudnovsky-free: use Machin
    def arctan_inv(x):
        x = D(x); s = D(0); t = 1 / x; n = 0; x2 = x * x
        while True:
            term = t / (2*n + 1)
            if term == 0 or abs(term) < D(10) ** -70: break
            s += term if n % 2 == 0 else -term
            t /= x2; n += 1
        return s
    p = 4 * (4 * arctan_inv(5) - arctan_inv(239))
    getcontext().prec -= 5
    return +p
PI = pi_dec()
F0, T, r, a, rho, nu, K = D(100), D(1), D("0.03"), D("0.2"), D("-0.5"), D("0.5"), D(100)
def sigB(F):
    L = ln(F / K)
    z = nu / a * L
    if z == 0:
        zx = D(1)
    else:
        s = sqrt(1 - 2*rho*z + z*z)
        zx = z / ln((s + z - rho) / (1 - rho))
    corr = 1 + (rho*nu*a/4 + (2 - 3*rho*rho)*nu*nu/24) * T
    return a * zx * corr
def V(F):
    s = sigB(F)
    d1 = (ln(F/K) + s*s*T/2) / (s*sqrt(T)); d2 = d1 - s*sqrt(T)
    return (-r*T).exp() * (F*ncdf(d1) - K*ncdf(d2))
# alpha-fixed delta = dV/dF (total, sigma_B moves with F) ; gamma = d2V/dF2
for h in (D("1e-3"), D("1e-5"), D("1e-7")):
    g = (V(F0 + h) - 2*V(F0) + V(F0 - h)) / (h*h)
    d = (V(F0 + h) - V(F0 - h)) / (2*h)
    print("h", h, "delta", +d, "gamma", +g)
