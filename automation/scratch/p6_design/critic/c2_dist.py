# Critic: independent distributions goldens (numpy/scipy only, no dlab).
import numpy as np
from scipy import integrate, special, stats, optimize

S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
F = S * np.exp((r - q) * T); DF = np.exp(-r * T)
print("F", repr(F))

def bs(S, K, T, r, q, s, right="call"):
    d1 = (np.log(S / K) + (r - q + .5 * s * s) * T) / (s * np.sqrt(T)); d2 = d1 - s * np.sqrt(T)
    c = S * np.exp(-q * T) * special.ndtr(d1) - K * np.exp(-r * T) * special.ndtr(d2)
    return c if right == "call" else c - S * np.exp(-q * T) + K * np.exp(-r * T)

print("BS K110", repr(bs(S, 110, T, r, q, sig)), repr(bs(S, 110, T, r, q, sig, "put")))

# --- truncated t, reading B
def tt_consts(nu, c):
    sc = np.sqrt((nu - 2) / nu)  # unit-variance t: W = sc * T_nu
    def v(a):  # Var(W | |W|<=a)
        A = a / sc
        num = integrate.quad(lambda t: t * t * stats.t.pdf(t, nu), -A, A, epsabs=1e-15, epsrel=1e-14, limit=200)[0]
        den = stats.t.cdf(A, nu) - stats.t.cdf(-A, nu)
        return sc * sc * num / den, den
    a = optimize.brentq(lambda a: a / np.sqrt(v(a)[0]) - c, 1e-6, c, xtol=1e-15, rtol=1e-15)
    va, kept = v(a)
    resc = 1 / np.sqrt(va)
    # moments of final law Z = W*resc on |W|<=a
    A = a / sc
    def mom(k):
        return integrate.quad(lambda t: (sc * t * resc) ** k * stats.t.pdf(t, nu), -A, A, epsabs=1e-15, epsrel=1e-13, limit=400)[0] / kept
    m2 = mom(2); m4 = mom(4)
    eabs = integrate.quad(lambda t: abs(sc * t * resc) * stats.t.pdf(t, nu), -A, A, points=[0], epsabs=1e-15, epsrel=1e-13, limit=400)[0] / kept
    return a, va, resc, kept, m4 / m2 ** 2 - 3, eabs, 1 - kept

for nu in (4, 3, 2.05, 5):
    a, va, resc, kept, ek, eabs, cut = tt_consts(nu, 10.0)
    print(f"TT nu {nu}: a {a!r} var {va!r} resc {resc!r} kept {kept!r} exkurt {ek!r} E|z| {eabs!r} cut {cut!r}")
print("sqrt97", repr(np.sqrt(97)))

# law pricer by quad on X = mu + s Z (payoff form), generic pdf
def price_law(pdf_z, mgf_s, s, K, lo, hi, points=None):
    mu = -np.log(mgf_s)
    k = np.log(K / F); zk = (k - mu) / s
    if K >= F:
        f = lambda z: np.expm1(mu + s * z - k) * pdf_z(z)
        val = integrate.quad(f, zk, hi, epsabs=1e-16, epsrel=1e-13, limit=500, points=None)[0]
        c = DF * K * val; p = c - DF * (F - K)
    else:
        f = lambda z: -np.expm1(mu + s * z - k) * pdf_z(z)
        val = integrate.quad(f, lo, zk, epsabs=1e-16, epsrel=1e-13, limit=500)[0]
        p = DF * K * val; c = p + DF * (F - K)
    return c, p

s = sig * np.sqrt(T)
# Normal
c, p = price_law(stats.norm.pdf, np.exp(s * s / 2), s, 110, -40, 40)
print("Normal law K110", repr(c), repr(p))
# Laplace b = 1/sqrt2
b = 1 / np.sqrt(2)
lap_pdf = lambda z: np.exp(-abs(z) / b) / (2 * b)
for K in (60, 100, 140):
    zk = (np.log(K / F) + np.log(1 - s * s / 2)) / s
    cc, pp = price_law(lap_pdf, 1 / (1 - s * s / 2), s, K, -60, 60)
    print("Laplace M0 K", K, repr(cc))
# Laplace closed form
def lap_cf(S, K, T, r, q, sig, right="call"):
    F = S * np.exp((r - q) * T); DF = np.exp(-r * T)
    s = sig * np.sqrt(T); beta = s / np.sqrt(2); mu = np.log(1 - beta ** 2); k = np.log(K / F)
    if k >= mu:
        c = DF * K * beta * np.exp(-(k - mu) / beta) / (2 * (1 - beta))
        p = c - DF * (F - K)
    else:
        p = DF * K * beta * np.exp((k - mu) / beta) / (2 * (1 + beta))
        c = p + DF * (F - K)
    return c if right == "call" else p
print("Laplace CF M0", [repr(lap_cf(S, K, T, r, q, sig)) for K in (60, 100, 140)])
print("Laplace CF s1.4", [repr(lap_cf(S, K, 1.0, r, q, 1.4)) for K in (60, 100, 140)])
# compact OTM forms at s .1414 (beta .1)
s2 = 0.1 * np.sqrt(2)  # sigma*sqrt(T) with T=1 -> sigma = .1414
print("Laplace s=.1414: K40 put", repr(lap_cf(S, 40, 1.0, r, q, s2, "put")), "K110 call", repr(lap_cf(S, 110, 1.0, r, q, s2)), "K300 call", repr(lap_cf(S, 300, 1.0, r, q, s2)))
# which market for the compact forms? try T=.5 sigma=.2 -> s=.1414 (M0)
print("Laplace M0 (s=.1414): K40 put", repr(lap_cf(S, 40, T, r, q, sig, "put")), "K110 call", repr(lap_cf(S, 110, T, r, q, sig)), "K300 call", repr(lap_cf(S, 300, T, r, q, sig)))
# GV-22 regression: Laplace s 1.4 r=q=0 K=F
print("GV22 K=F s1.4 r=q=0 /F", repr(lap_cf(100, 100, 1.0, 0, 0, 1.4) / 100))

# Laplace Greeks at M0 K 110
def lap_price_S(Sx):
    return lap_cf(Sx, 110, T, r, q, sig)
h = 1e-3
print("Lap Delta FD", (lap_price_S(S + h) - lap_price_S(S - h)) / (2 * h), "Gamma FD", (lap_price_S(S + h) - 2 * lap_price_S(S) + lap_price_S(S - h)) / h ** 2)
hv = 1e-5
print("Lap vega FD", (lap_cf(S, 110, T, r, q, sig + hv) - lap_cf(S, 110, T, r, q, sig - hv)) / (2 * hv))

# Mixture
def mixture(lam, muj, dl, sd, tau):
    Lam = lam * tau; s2 = sd * sd * tau + Lam * (muj ** 2 + dl ** 2); sm = np.sqrt(s2)
    n = np.arange(0, 200)
    pn = np.exp(-Lam + n * np.log(Lam) - special.gammaln(n + 1))
    mn = (n - Lam) * muj / sm; vn = (sd * sd * tau + n * dl * dl) / s2
    sk = Lam * (muj ** 3 + 3 * muj * dl ** 2) / sm ** 3
    ek = Lam * (muj ** 4 + 6 * muj ** 2 * dl ** 2 + 3 * dl ** 4) / sm ** 4
    pneg = np.sum(pn * special.ndtr(-mn / np.sqrt(vn)))
    km = np.sum(pn * ((mn ** 2 + vn) * special.ndtr(-mn / np.sqrt(vn)) - mn * np.sqrt(vn) * stats.norm.pdf(mn / np.sqrt(vn))))
    eabs = np.sum(pn * (np.sqrt(vn) * np.sqrt(2 / np.pi) * np.exp(-mn ** 2 / (2 * vn)) + mn * (1 - 2 * special.ndtr(-mn / np.sqrt(vn)))))
    return sm, sk, ek, pneg, km, eabs, pn, mn, vn
for args in ((1, -.05, .1, .2, .5), (.5, -.2, .1, .15, .25)):
    sm, sk, ek, pneg, km, eabs, *_ = mixture(*args)
    print("mixture", args, "s", repr(sm), "skew", repr(sk), "exk", repr(ek), "P<0", repr(pneg), "kappa-", repr(km), "E|z|", repr(eabs))
# mixture price at M0 vs Merton
sm, sk, ek, pneg, km, eabs, pn, mn, vn = mixture(1, -.05, .1, .2, .5)
sig_tot = sm / np.sqrt(T)
print("sigma_total", repr(sig_tot))
def mixpdf(z):
    return np.sum(pn[:, None] * stats.norm.pdf((np.atleast_1d(z)[None, :] - mn[:, None]) / np.sqrt(vn[:, None])) / np.sqrt(vn[:, None]), axis=0)
Mz = np.sum(pn * np.exp(sm * mn + sm * sm * vn / 2))
c, p = price_law(lambda z: mixpdf(z)[0], Mz, sm, 110, -40, 40)
print("mixture K110", repr(c), repr(p), "mu", repr(-np.log(Mz)))
# Merton series independent
lam, muj, dl, sd = 1, -.05, .1, .2
mJ = np.exp(muj + dl * dl / 2)
tot = 0.0; totp = 0.0
for k in range(0, 100):
    lp = lam * mJ * T
    w = np.exp(-lp + k * np.log(lp) - special.gammaln(k + 1))
    sk_ = np.sqrt(sd * sd + k * dl * dl / T); rk = r - lam * (mJ - 1) + k * np.log(mJ) / T
    # Merton: price with r_k for drift, discount at r: C = sum w * BS(S, K, T, r_k, sk) * exp(-(r - r_k)T)? use standard form
    d1 = (np.log(S / 110) + (rk - q + .5 * sk_ ** 2) * T) / (sk_ * np.sqrt(T)); d2 = d1 - sk_ * np.sqrt(T)
    ck = S * np.exp(-q * T) * np.exp((rk - r) * T) * special.ndtr(d1) - 110 * np.exp(-r * T) * special.ndtr(d2)
    tot += w * ck
print("Merton series K110", repr(tot))

# Normal GV-28 deep OTM check not needed.
# std-t E|z|
for nu in (2.05, 3, 4, 5, 8, 30):
    print("std-t E|z|", nu, repr(2 * np.sqrt(nu - 2) * np.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)) / ((nu - 1) * np.sqrt(np.pi))))

# truncated-t prices at M0 nu 3/4/5 c10 by quad over final-law pdf
def tt_pdf_factory(nu, c=10.0):
    a, va, resc, kept, *_ = tt_consts(nu, c)
    sc = np.sqrt((nu - 2) / nu)
    def pdf(z):
        w = z / resc; t = w / sc
        return np.where(np.abs(z) <= c, stats.t.pdf(t, nu) / sc / resc / kept, 0.0)
    return pdf
for nu in (3, 4, 5):
    pdf = tt_pdf_factory(nu)
    Mz = integrate.quad(lambda z: np.exp(s * z) * pdf(z), -10, 10, points=[0], epsabs=1e-15, epsrel=1e-13, limit=500)[0]
    mu = -np.log(Mz)
    out = []
    for K in (80, 100, 120):
        k = np.log(K / F); zk = (k - mu) / s
        if K >= F:
            val = integrate.quad(lambda z: np.expm1(mu + s * z - k) * pdf(z), zk, 10, epsabs=1e-16, epsrel=1e-13, limit=500)[0]
            cc = DF * K * val
        else:
            val = integrate.quad(lambda z: -np.expm1(mu + s * z - k) * pdf(z), -10, zk, epsabs=1e-16, epsrel=1e-13, limit=500)[0]
            cc = DF * K * val + DF * (F - K)
        out.append(repr(cc))
    print("TT price nu", nu, out)
