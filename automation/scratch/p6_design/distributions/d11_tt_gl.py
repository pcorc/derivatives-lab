"""Second independent evaluation of truncated-t goldens (composite GL in z, payoff form) + reading A vs B."""
import math
import numpy as np
from scipy import stats, special, optimize, integrate

xg, wg = np.polynomial.legendre.leggauss(40)

def tt_setup(nu, c, reading="B"):
    sc = math.sqrt((nu - 2) / nu)
    def v(a):
        A = a / sc
        mass = 1 - 2 * stats.t.cdf(-A, nu)
        # E[W^2 1(|W|<a)] = sc^2 * E[T^2 1(|T|<A)], GL on [0, A] in 400 panels
        e = np.linspace(0, A, 401)
        z = (e[:-1, None] + 0.5 * np.diff(e)[:, None] * (xg + 1))
        w = 0.5 * np.diff(e)[:, None] * wg
        m2 = 2 * sc * sc * np.sum(z * z * stats.t.pdf(z, nu) * w)
        return m2 / mass, mass
    if reading == "B":
        a = optimize.brentq(lambda a: a / math.sqrt(v(a)[0]) - c, 0.5, c, xtol=1e-15, rtol=1e-15)
    else:
        a = c
    var, mass = v(a)
    k = 1 / math.sqrt(var)
    return dict(nu=nu, sc=sc, a=a, k=k, mass=mass, zmax=a * k)

def logf(z, P):
    w = z / P["k"]
    return stats.t.logpdf(w / P["sc"], P["nu"]) - math.log(P["sc"]) - math.log(P["mass"]) - math.log(P["k"])

def gl(f, a, b, n=400):
    e = np.linspace(a, b, n + 1)
    z = (e[:-1, None] + 0.5 * np.diff(e)[:, None] * (xg + 1))
    w = 0.5 * np.diff(e)[:, None] * wg
    return np.sum(f(z) * w)

def price(P, S, K, T, r, sig, q, right):
    F = S * math.exp((r - q) * T); DF = math.exp(-r * T); s = sig * math.sqrt(T)
    zm = P["zmax"]
    M = gl(lambda z: np.exp(s * z + logf(z, P)), -zm, zm)
    mu = -math.log(M)
    k = math.log(K / F); zk = (k - mu) / s
    if right == "call":
        if zk >= zm: return 0.0
        return DF * K * gl(lambda z: np.expm1(mu + s * z - k) * np.exp(logf(z, P)), zk, zm)
    if zk <= -zm: return 0.0
    return DF * K * gl(lambda z: -np.expm1(mu + s * z - k) * np.exp(logf(z, P)), -zm, zk)

S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
for nu in (3.0, 4.0, 5.0):
    P = tt_setup(nu, 10.0, "B")
    vals = [price(P, S, K, T, r, sig, q, "call") for K in (80.0, 100.0, 120.0)]
    print(f"B nu={nu}: zmax={P['zmax']:.12f} calls K=80,100,120 = {[f'{x:.13f}' for x in vals]}")
for nu in (3.0, 4.0):
    P = tt_setup(nu, 10.0, "A")
    vals = [price(P, S, K, T, r, sig, q, "call") for K in (80.0, 100.0, 120.0)]
    print(f"A nu={nu}: zmax={P['zmax']:.12f} calls K=80,100,120 = {[f'{x:.13f}' for x in vals]}")
    P = tt_setup(nu, 10.0, "A")
    vals = [price(P, 100, K, 2.0, 0.0, 0.4, 0.0, "call") for K in (100.0, 200.0, 400.0)]
    print(f"A nu={nu} (T=2,sig=.4,r=q=0): calls K=100,200,400 = {[f'{x:.10f}' for x in vals]}")
P = tt_setup(4.0, 10.0, "B")
print("B nu=4 K=110 call:", price(P, S, 110.0, T, r, sig, q, "call"))
