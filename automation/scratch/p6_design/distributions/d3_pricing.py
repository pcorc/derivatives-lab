"""P6 law pricer goldens (numpy/scipy only; never imports dlab).

X = ln(S_T/F) = mu + s Z, s = sigma sqrt(T), mu = -ln M_Z(s);
C = DF [F int_k^inf e^x f_X dx - K P(X > k)], k = ln(K/F).
Independent oracles: BS closed form, Laplace closed-form call (derived below), own Merton series.
"""
import math
import numpy as np
from scipy import integrate, optimize, special, stats

SQ2 = math.sqrt(2.0)
N = special.ndtr


def quad(f, a, b, points=None):
    return integrate.quad(f, a, b, limit=1000, epsabs=1e-300, epsrel=1e-13, points=points)[0]


def bs(S, K, T, r, sig, q=0.0, right="call"):
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sig * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * s * s) / s
    d2 = d1 - s
    if right == "call":
        return DF * (F * N(d1) - K * N(d2))
    return DF * (K * N(-d2) - F * N(-d1))


# ---------------------------------------------------------------- laws (pdf of Z, log M_Z)
class Normal:
    name = "normal"
    def logpdf(self, z): return -0.5 * z * z - 0.5 * math.log(2 * math.pi)
    def logmgf(self, u): return 0.5 * u * u
    def zrange(self): return (-np.inf, np.inf)
    kinks = ()


class Laplace:
    name = "laplace"
    b = 1 / SQ2
    def logpdf(self, z): return -abs(z) / self.b - math.log(2 * self.b)
    def logmgf(self, u):
        if abs(u) >= SQ2: return math.inf
        return -math.log1p(-u * u / 2)
    def zrange(self): return (-np.inf, np.inf)
    kinks = (0.0,)


class TruncT:
    """Reading B: final unit-variance law supported on [-c, c]."""
    def __init__(self, nu, c=10.0):
        self.nu, self.c = nu, c
        self.sc = math.sqrt((nu - 2) / nu)
        pdfw = lambda w: stats.t.pdf(w / self.sc, nu) / self.sc
        def v(a):
            m = 1 - 2 * stats.t.cdf(-a / self.sc, nu)
            return 2 * integrate.quad(lambda w: w * w * pdfw(w), 0, a, epsabs=1e-16, epsrel=1e-14, limit=500)[0] / m, m
        a = optimize.brentq(lambda a: a / math.sqrt(v(a)[0]) - c, 0.5, c, xtol=1e-15, rtol=1e-15)
        self.a = a
        vv, self.mass = v(a)
        self.k = 1 / math.sqrt(vv)   # Z = k W
        self.name = f"t_trunc(nu={nu},c={c})"
        self._lognorm = -math.log(self.mass) - math.log(self.k)
    def logpdf(self, z):
        if abs(z) > self.c: return -math.inf
        w = z / self.k
        return stats.t.logpdf(w / self.sc, self.nu) - math.log(self.sc) + self._lognorm
    def logmgf(self, u):
        val = quad(lambda z: math.exp(u * z + self.logpdf(z)), -self.c, self.c, points=[0.0])
        return math.log(val)
    def zrange(self): return (-self.c, self.c)
    kinks = (0.0,)


class Mixture:
    """Standardized Poisson-normal (Merton) mixture; shape depends on lam*tau."""
    def __init__(self, lam, mu_j, delta, sig_d, tau, nmax=None):
        L = lam * tau
        self.s_nat = math.sqrt(sig_d**2 * tau + L * (mu_j**2 + delta**2))
        s = self.s_nat
        nmax = nmax or int(L + 12 * math.sqrt(L) + 40)
        n = np.arange(nmax)
        self.p = np.exp(-L + n * math.log(L) - special.gammaln(n + 1))
        self.m = (n - L) * mu_j / s
        self.v = (sig_d**2 * tau + n * delta**2) / s**2
        self.sd = np.sqrt(self.v)
        self.L, self.mu_j, self.delta, self.sig_d, self.tau = L, mu_j, delta, sig_d, tau
        self.name = "poisson_normal_mixture"
    def logpdf(self, z):
        return float(special.logsumexp(np.log(self.p) - 0.5 * ((z - self.m) / self.sd) ** 2 - np.log(self.sd) - 0.5 * math.log(2 * math.pi)))
    def logmgf(self, u):
        return math.log(float(np.sum(self.p * np.exp(u * self.m + 0.5 * u * u * self.v))))
    def zrange(self): return (-np.inf, np.inf)
    kinks = ()


# ---------------------------------------------------------------- generic quadrature pricer
def xmax_search(law, s, mu, tol=1e-16):
    """Smallest z_hi (doubling) with e^x-weighted tail and plain tail both below tol."""
    lo, hi = law.zrange()
    if math.isfinite(hi):
        return hi
    z = 8.0
    while True:
        # bound tails by integrals over [z, 2z]+[2z, 4z] decays; use direct quad on [z, z+50/s]
        t1 = quad(lambda y: math.exp(law.logpdf(y)), z, z + 60.0)
        t2 = quad(lambda y: math.exp(mu + s * y + law.logpdf(y)), z, z + 60.0 / max(s, 1e-3))
        if t1 < tol and t2 < tol:
            return z
        z *= 1.25
        if z > 1e5:
            raise RuntimeError("no x_max")


def xmin_search(law, s, mu, tol=1e-16):
    lo, hi = law.zrange()
    if math.isfinite(lo):
        return lo
    z = -8.0
    while True:
        t1 = quad(lambda y: math.exp(law.logpdf(y)), z - 60.0, z)
        if t1 < tol:
            return z
        z *= 1.25


def law_price(law, S, K, T, r, sig, q=0.0, right="call", xmax_rule="share"):
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sig * math.sqrt(T)
    lm = law.logmgf(s)
    if not math.isfinite(lm):
        raise ValueError("inadmissible: M_Z(s) infinite")
    mu = -lm
    k = math.log(K / F)
    zk = (k - mu) / s
    zhi = xmax_search(law, s, mu)
    zlo = xmin_search(law, s, mu)
    pts = [p for p in law.kinks if zlo < p < zhi]
    if right == "call" and k >= mu * 0 + -1e300:  # direct integral of the call
        a = max(zk, zlo)
        if a >= zhi:
            return 0.0
        p_in = [p for p in pts if a < p < zhi] or None
        I1 = quad(lambda z: math.exp(mu + s * z + law.logpdf(z)), a, zhi, points=p_in)
        P = quad(lambda z: math.exp(law.logpdf(z)), a, zhi, points=p_in)
        return DF * (F * I1 - K * P)
    b = min(zk, zhi)
    if b <= zlo:
        return 0.0
    p_in = [p for p in pts if zlo < p < b] or None
    I1 = quad(lambda z: math.exp(mu + s * z + law.logpdf(z)), zlo, b, points=p_in)
    P = quad(lambda z: math.exp(law.logpdf(z)), zlo, b, points=p_in)
    return DF * (K * P - F * I1)


# ---------------------------------------------------------------- Laplace closed form
def laplace_price(S, K, T, r, sig, q=0.0, right="call"):
    F = S * math.exp((r - q) * T)
    DF = math.exp(-r * T)
    s = sig * math.sqrt(T)
    beta = s / SQ2  # scale of X
    if beta >= 1:
        raise ValueError("s >= sqrt2")
    mu = math.log1p(-beta * beta)
    k = math.log(K / F)
    if k >= mu:
        I1 = math.exp(k - (k - mu) / beta) / (2 * (1 - beta))
        Pk = 0.5 * math.exp(-(k - mu) / beta)
    else:
        I1 = 1.0 - math.exp(k + (k - mu) / beta) / (2 * (1 + beta))
        Pk = 1.0 - 0.5 * math.exp((k - mu) / beta)
    C = DF * (F * I1 - K * Pk)
    if right == "call":
        return C
    return C - DF * (F - K)


# ---------------------------------------------------------------- own Merton series
def merton(S, K, T, r, sig, q, lam, mu_j, delta, right="call"):
    m = math.exp(mu_j + 0.5 * delta**2)
    lp = lam * m
    tot = 0.0
    for n in range(0, 200):
        w = math.exp(-lp * T + n * math.log(lp * T) - math.lgamma(n + 1))
        sn = math.sqrt(sig**2 + n * delta**2 / T)
        rn = r - lam * (m - 1) + n * math.log(m) / T
        tot += w * bs(S, K, T, rn, sn, q, right)
    return tot


if __name__ == "__main__":
    print("=== Normal law vs BS (S=100,T=.5,r=.03,q=.01,sigma=.2) ===")
    worst = 0.0
    for K in (50, 70, 90, 100, 110, 130, 160, 200):
        for right in ("call", "put"):
            a = law_price(Normal(), 100, K, .5, .03, .2, .01, right)
            b_ = bs(100, K, .5, .03, .2, .01, right)
            worst = max(worst, abs(a - b_))
            if K in (110,):
                print(f"  K={K} {right}: law={a:.15f} bs={b_:.15f} diff={a-b_:.2e}")
    print("  max |law - BS| over K grid, both rights:", worst)

    print("=== Laplace closed form vs quadrature ===")
    for (T, sig) in ((0.5, 0.2), (1.0, 1.0), (1.0, 1.3), (1.0, 1.4)):
        for K in (60, 100, 140):
            cf = laplace_price(100, K, T, 0.03, sig, 0.01)
            qd = law_price(Laplace(), 100, K, T, 0.03, sig, 0.01)
            print(f"  T={T} sig={sig} s={sig*math.sqrt(T):.3f} K={K}: closed={cf:.15f} quad={qd:.15f} diff={qd-cf:.2e}")
    # f_X-only x_max (wrong rule, GV-22): truncate share integral where f tail < 1e-16
    s = 1.4
    lap = Laplace()
    mu = -lap.logmgf(s)
    z_f = -math.log(2 * lap.b * 1e-16) * lap.b  # f(z) < 1e-16 beyond this
    I1_trunc = quad(lambda z: math.exp(mu + s * z + lap.logpdf(z)), (math.log(1.0) - mu) / s, z_f, points=[0.0] if z_f > 0 else None)
    I1_full = laplace_price(100, 100, 1.0, 0.0, 1.4, 0.0) / 100 + 0.5 * math.exp(-(0 - mu) / lap.b / s * s) * 0
    print(f"  GV-22 demo s=1.4 K=F r=q=0: f_X-tail x_max z={z_f:.3f}: share integral truncated={I1_trunc:.6f};"
          f" exact closed call/F={laplace_price(100, 100, 1.0, 0.0, 1.4, 0.0)/100:.6f}")

    print("=== Mixture vs own Merton series (S=100,K=110,T=.5,r=.03,q=.01; lam=1,mu_j=-.05,delta=.1,sig_d=.2) ===")
    mix = Mixture(1.0, -0.05, 0.1, 0.2, 0.5)
    sig_tot = mix.s_nat / math.sqrt(0.5)
    print("  sigma_total =", sig_tot)
    for K in (70, 90, 100, 110, 130):
        for right in ("call", "put"):
            a = law_price(mix, 100, K, .5, .03, sig_tot, .01, right)
            b_ = merton(100, K, .5, .03, .2, .01, 1.0, -0.05, 0.1, right)
            if K == 110 or abs(a - b_) > 1e-12:
                print(f"  K={K} {right}: law={a:.15f} merton={b_:.15f} diff={a-b_:.2e}")
    print("  BS at sigma_d=.2, K=110 call:", bs(100, 110, .5, .03, .2, .01), " BS at sigma_total:", bs(100, 110, .5, .03, sig_tot, .01))
    print("  E X = mu =", -mix.logmgf(mix.s_nat), " -s^2/2 =", -0.5 * mix.s_nat**2)

    print("=== Truncated t (reading B, c=10): prices S=100,T=.5,r=.03,q=.01,sig=.2 ===")
    for nu in (3.0, 4.0, 5.0):
        law = TruncT(nu, 10.0)
        out = []
        for K in (80, 100, 120):
            out.append(law_price(law, 100, K, .5, .03, .2, .01, "call"))
        print(f"  nu={nu}: calls K=80,100,120 = {out}; BS = {[bs(100, K, .5, .03, .2, .01) for K in (80,100,120)]}")
