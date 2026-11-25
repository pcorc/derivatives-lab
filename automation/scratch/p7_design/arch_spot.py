"""Phase 7 architect cross-section: independent re-run (numpy/scipy only, no dlab) of reader goldens."""
import math
import numpy as np
from scipy import integrate, optimize, special, stats

N = special.ndtr

def bs(S, K, T, r, q, sig, right="call"):
    F = S * math.exp((r - q) * T); DF = math.exp(-r * T)
    s = sig * math.sqrt(T); d1 = (math.log(F / K) + 0.5 * s * s) / s; d2 = d1 - s
    c = DF * (F * N(d1) - K * N(d2))
    return c if right == "call" else c - DF * (F - K)

def bs_vega(S, K, T, r, q, sig):
    F = S * math.exp((r - q) * T); s = sig * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * s * s) / s
    return S * math.exp(-q * T) * stats.norm.pdf(d1) * math.sqrt(T)

out = {}
# 1. Forde-Jacquier sigma_inf (kappa 2, theta .04, xi .4, rho -.7)
k, th, xi, rho = 2.0, 0.04, 0.4, -0.7
lam = lambda p: (k * th / xi**2) * (k - rho * xi * p - math.sqrt((k - rho * xi * p) ** 2 - xi**2 * (p * p - p)))
res = optimize.minimize_scalar(lam, bounds=(0, 1), method="bounded", options={"xatol": 1e-14})
out["FJ sigma_inf"] = math.sqrt(-8 * res.fun)
a = 2 * k - rho * xi
out["FJ closed form"] = math.sqrt(4 * k * th / (xi**2 * (1 - rho**2)) * (math.sqrt(a * a + xi**2 * (1 - rho**2)) - a))

# 2. CIR integrated-variance Laplace and K_vol (kappa 2, theta=v0 .04, T 1)
def lap(s, kap, th, xi, v0, T):
    g = math.sqrt(kap * kap + 2 * xi * xi * s); e = math.exp(-g * T)
    den = (g + kap) * (1 - e) + 2 * g * e
    B = 2 * s * (1 - e) / den
    lnA = (2 * kap * th / xi**2) * (math.log(2 * g / den) + (kap - g) * T / 2)
    return math.exp(lnA - B * v0)

def kvol(kap, th, xi, v0, T):
    f = lambda u: (1 - lap(u * u / T, kap, th, xi, v0, T)) / (u * u)
    v1, _ = integrate.quad(f, 0, 1, epsabs=1e-15, epsrel=1e-13, limit=400)
    v2, _ = integrate.quad(f, 1, np.inf, epsabs=1e-15, epsrel=1e-13, limit=400)
    return 100 * (v1 + v2) / math.sqrt(math.pi)
for x in (0.1, 0.4, 0.8, 1.2):
    out[f"K_vol xi={x}"] = kvol(2.0, 0.04, x, 0.04, 1.0)
kap, th, v0, T, x = 2.0, 0.04, 0.04, 1.0, 0.4
e = math.exp(-kap * T)
var_int = x * x * th / kap**2 * (T - 2 * (1 - e) / kap + (1 - math.exp(-2 * kap * T)) / (2 * kap))
out["Var int v xi=.4"] = var_int

# 3. HP-10 box
out["box borrow"] = -math.log(19.50 / 20) / 0.5
out["box lend"] = -math.log(19.52 / 20) / 0.5
# synthetic box (S 100, K 90/110, tau .5, r 4.5%, q 1.5%, sigma .2)
C1 = bs(100, 90, .5, .045, .015, .2); C2 = bs(100, 110, .5, .045, .015, .2)
P1 = bs(100, 90, .5, .045, .015, .2, "put"); P2 = bs(100, 110, .5, .045, .015, .2, "put")
out["box mid"] = C1 - C2 - P1 + P2
out["box r"] = -math.log((C1 - C2 - P1 + P2) / 20) / 0.5
# theo deviation 4.30% ACT/360 simple 91d -> continuous ACT/365F
tau = 91 / 365
out["4.30 simple360 -> cont"] = math.log(1 + 0.043 * 91 / 360) / tau

# 4. SABR MS-09 ATM and nu=0 identity
def hagan(F, K, T, al, b, rho, nu):
    fk = F * K; L = math.log(F / K); omb = 1 - b
    pre = al / (fk ** (omb / 2) * (1 + omb**2 * L * L / 24 + omb**4 * L**4 / 1920))
    z = (nu / al) * fk ** (omb / 2) * L
    if abs(z) < 1e-12:
        zx = 1.0
    else:
        x = math.log((math.sqrt(1 - 2 * rho * z + z * z) + z - rho) / (1 - rho)); zx = z / x
    corr = 1 + (omb**2 * al * al / (24 * fk**omb) + rho * b * nu * al / (4 * fk ** (omb / 2)) + (2 - 3 * rho * rho) * nu * nu / 24) * T
    return pre * zx * corr
out["SABR ATM MS-09"] = hagan(0.05, 0.05, 2.0, 0.03, 0.5, -0.3, 0.4)
out["SABR nu0 K=80"] = hagan(100, 80, 1.0, 0.25, 1.0, -0.4, 0.0)
out["SABR rho0 K80"] = hagan(100, 80, 1, .2, 1, 0, .3)
out["SABR rho0 K125"] = hagan(100, 125, 1, .2, 1, 0, .3)
c = [ (1 - .5) ** 2 * 2 / (24 * .05 ** (2 - 2 * .5)), -.3 * .5 * .4 * 2 / (4 * .05 ** .5), 1 + (2 - 3 * .09) * .16 * 2 / 24, -0.13676910826034086 * .05 ** .5]
out["SABR cubic roots"] = np.roots(c)

# 5. total-variance time interpolation
w1 = .25**2 * .25; w2 = .2**2 * 1.0
w = w1 + (w2 - w1) * (.5 - .25) / (1 - .25)
out["w(0.5)"] = w; out["sigma(0.5)"] = math.sqrt(w / .5)

# 6. Merton MS-04
def merton(S, K, T, r, sig, lam_, muj, dl, q=0.0):
    m = math.exp(muj + .5 * dl * dl); lp = lam_ * m * T; tot = 0.0
    for n in range(0, 200):
        w_ = stats.poisson.pmf(n, lp)
        sn = math.sqrt(sig * sig + n * dl * dl / T)
        rn = r - lam_ * (m - 1) + n * (muj + .5 * dl * dl) / T
        tot += w_ * bs(S, K, T, rn, q, sn)
    return tot
out["Merton MS-04"] = merton(100, 100, 1, .02, .2, 1, 0, .3)

# 7. Durrleman g for raw SVI (Gatheral-Jacquier example)
aa, bb, rr, mm, ss = -0.0410, 0.1331, 0.3060, 0.3586, 0.4153
kk = np.arange(-1.5, 2.5, 1e-4)
wv = aa + bb * (rr * (kk - mm) + np.sqrt((kk - mm) ** 2 + ss * ss))
w1v = bb * (rr + (kk - mm) / np.sqrt((kk - mm) ** 2 + ss * ss))
w2v = bb * ss * ss / ((kk - mm) ** 2 + ss * ss) ** 1.5
g = (1 - kk * w1v / (2 * wv)) ** 2 - w1v**2 / 4 * (1 / wv + .25) + w2v / 2
i = int(np.argmin(g)); neg = kk[g < 0]
out["Durrleman min g"] = (g[i], kk[i]); out["g<0 interval"] = (neg.min(), neg.max())

# 8. Heston xi=0 four-way vega closed forms (S 100, K 110, T 1, r .03, q 0, kappa 1.5, theta .05, v0 .03)
kap, th, v0, T = 1.5, 0.05, 0.03, 1.0
w0 = (1 - math.exp(-kap * T)) / (kap * T); vbar = th + (v0 - th) * w0; sb = math.sqrt(vbar)
vega = bs_vega(100, 110, T, .03, 0, sb)
out["xi0 price"] = bs(100, 110, T, .03, 0, sb)
out["xi0 dv0"] = vega / (2 * sb) * w0; out["xi0 dtheta"] = vega / (2 * sb) * (1 - w0)
out["xi0 parallel_var"] = vega / (2 * sb)

# 9. Lee bound / SVI wing slopes
out["SVI wing slopes"] = (bb * (1 + rr), bb * (1 - rr))
# 10. variance-matched Merton start
out["sigma0 var-matched"] = math.sqrt(0.1827890743290332**2 - 0.5 * (0.05**2 + 0.15**2))
# 11. discrete chi floor N=252
Nn = 252
out["chi floor ratio N252"] = math.sqrt(2 / Nn) * math.exp(special.gammaln((Nn + 1) / 2) - special.gammaln(Nn / 2))
# 12. Eq.27 parametric VRP
kP, thP, lmb, v0, tau = 3.0, 0.03, -1.0, 0.04, 1.0
kQ = kP + lmb; thQ = kP * thP / kQ
EQ = thQ * tau + (v0 - thQ) * (1 - math.exp(-kQ * tau)) / kQ
EP = thP * tau + (v0 - thP) * (1 - math.exp(-kP * tau)) / kP
out["VRP Eq27"] = (kQ, thQ, EQ, EP, EQ - EP)
for kk_, vv in out.items():
    print(f"{kk_:28s} {vv!r}")
