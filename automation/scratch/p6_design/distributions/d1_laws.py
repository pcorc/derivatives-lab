"""P6 distributions design: independent law moments (numpy/scipy only; never imports dlab).

Computes, per standardized law: mean, variance, skewness, excess kurtosis, E|z|, P(z<0),
kappa_minus = E[z^2 1(z<0)], MGF at a few u, by closed form and by quadrature.
"""
import math
import numpy as np
from scipy import integrate, special, stats

np.set_printoptions(precision=16)
SQ2 = math.sqrt(2.0)


def quad(f, a, b, **kw):
    v, e = integrate.quad(f, a, b, limit=500, epsabs=1e-15, epsrel=1e-13, **kw)
    return v


def moments_by_quad(pdf, lo, hi, points=None):
    m0 = quad(pdf, lo, hi, points=points)
    m1 = quad(lambda z: z * pdf(z), lo, hi, points=points)
    m2 = quad(lambda z: z * z * pdf(z), lo, hi, points=points)
    m3 = quad(lambda z: (z - m1) ** 3 * pdf(z), lo, hi, points=points)
    m4 = quad(lambda z: (z - m1) ** 4 * pdf(z), lo, hi, points=points)
    v = m2 - m1 * m1
    eabs = quad(lambda z: abs(z) * pdf(z), lo, 0.0) + quad(lambda z: abs(z) * pdf(z), 0.0, hi)
    pneg = quad(pdf, lo, 0.0)
    kneg = quad(lambda z: z * z * pdf(z), lo, 0.0)
    return dict(mass=m0, mean=m1, var=v, skew=m3 / v**1.5, exkurt=m4 / v**2 - 3, eabs=eabs,
                pneg=pneg, kneg=kneg)


print("=" * 80)
print("NORMAL")
print("E|z| closed sqrt(2/pi) =", math.sqrt(2 / math.pi))
print(moments_by_quad(stats.norm.pdf, -40, 40))

print("=" * 80)
print("LAPLACE standardized, b = 1/sqrt2")
b = 1 / SQ2
lap = lambda z: math.exp(-abs(z) / b) / (2 * b)
print("closed: E|z| = b =", b, " exkurt = 3, kappa- = 0.5")
print(moments_by_quad(lap, -80, 80, points=[0.0]))
for u in (0.2, 0.5, 1.0, 1.4):
    closed = 1 / (1 - u * u / 2)
    q60 = quad(lambda z: math.exp(u * z) * lap(z), -60, 60, points=[0.0])
    g = lambda z: math.exp(u * z - abs(z) / b) / (2 * b)  # log-space: no overflow
    try:
        qinf = quad(g, -np.inf, 0) + quad(g, 0, np.inf)
    except Exception as exc:  # noqa
        qinf = float("nan")
    # naive e^x * f(x) overflow demonstration (the reason x_max must be finite, GV-11)
    try:
        quad(lambda z: math.exp(u * z) * lap(z), 0, np.inf)
        naive = "ok"
    except OverflowError:
        naive = "OverflowError"
    print(f"  M({u}) closed={closed:.15g} quad[-60,60]={q60:.15g} quad(-inf,inf) log-space={qinf:.15g}"
          f" naive e^x*f to +inf: {naive}")

print("=" * 80)
print("STANDARDIZED STUDENT-t(nu): scale sqrt((nu-2)/nu)")


def std_t_pdf(nu):
    sc = math.sqrt((nu - 2) / nu)
    return lambda z: stats.t.pdf(z / sc, nu) / sc, sc


def eabs_t(nu):
    return 2 * math.sqrt(nu - 2) * math.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)) / ((nu - 1) * math.sqrt(math.pi))


for nu in (2.05, 3.0, 4.0, 5.0, 8.0, 30.0):
    pdf, sc = std_t_pdf(nu)
    # quadrature on (-inf, inf)
    eabs_q = 2 * quad(lambda z: z * pdf(z), 0, np.inf)
    var_q = 2 * quad(lambda z: z * z * pdf(z), 0, np.inf)
    ek = 6 / (nu - 4) if nu > 4 else float("inf")
    print(f" nu={nu}: E|z| closed={eabs_t(nu):.15f} quad={eabs_q:.15f}  var quad={var_q:.12f}  exkurt={ek}")
    # loglik formula M9 vs scipy
    z = np.array([-3.1, -0.4, 0.0, 0.7, 2.5])
    s2 = 0.013
    eps = z * math.sqrt(s2)
    lt = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * math.log(math.pi * (nu - 2))
          - 0.5 * math.log(s2) - (nu + 1) / 2 * np.log1p(z * z / (nu - 2)))
    ls = stats.t.logpdf(eps / (math.sqrt(s2) * sc), nu) - math.log(math.sqrt(s2) * sc)
    print("    loglik M9 - scipy max abs:", np.max(np.abs(lt - ls)))

print("=" * 80)
print("TRUNCATED STANDARDIZED t: truncate the unit-variance t at +-c, then rescale to unit variance")


def trunc_t(nu, c):
    pdf, sc = std_t_pdf(nu)
    a = c / sc  # in raw-t units
    Fm = stats.t.cdf(-a, nu)
    mass = 1 - 2 * Fm  # P(|Z|<=c)
    # truncated variance (pre-rescale), by raw-t: E[T^2 1(|T|<a)] * sc^2 / mass
    m2 = 2 * quad(lambda z: z * z * pdf(z), 0, c) / mass
    k = 1 / math.sqrt(m2)  # rescale factor
    m4 = 2 * quad(lambda z: z**4 * pdf(z), 0, c) / mass
    exk = m4 * k**4 - 3
    eabs = 2 * quad(lambda z: z * pdf(z), 0, c) / mass * k
    return dict(mass_kept=mass, tail_mass=1 - mass, var_trunc=m2, rescale=k, final_support=c * k,
                exkurt=exk, eabs=eabs)


for nu in (2.05, 3.0, 4.0, 5.0, 8.0):
    for c in (5.0, 10.0, 20.0):
        d = trunc_t(nu, c)
        print(f" nu={nu} c={c}: " + ", ".join(f"{kk}={vv:.12g}" for kk, vv in d.items()))

print("=" * 80)
print("POISSON-NORMAL MIXTURE standardized (Merton): lam, mu_j, delta, sigma_d, tau")


def mixture(lam, mu_j, delta, sig_d, tau, nmax=200):
    L = lam * tau
    s2 = sig_d**2 * tau + L * (mu_j**2 + delta**2)
    s = math.sqrt(s2)
    n = np.arange(nmax)
    logp = -L + n * math.log(L) - special.gammaln(n + 1)
    p = np.exp(logp)
    m = (n - L) * mu_j / s
    v = (sig_d**2 * tau + n * delta**2) / s2
    sd = np.sqrt(v)
    pneg = float(np.sum(p * special.ndtr(-m / sd)))
    kneg = float(np.sum(p * ((m * m + v) * special.ndtr(-m / sd) - m * sd * stats.norm.pdf(m / sd))))
    k3 = L * (mu_j**3 + 3 * mu_j * delta**2)
    k4 = L * (mu_j**4 + 6 * mu_j**2 * delta**2 + 3 * delta**4)
    mean = float(np.sum(p * m))
    var = float(np.sum(p * (v + m * m)))
    return dict(s=s, sigma_total=s / math.sqrt(tau), mean=mean, var=var, skew=k3 / s**3, exkurt=k4 / s**4,
                pneg=pneg, kneg=kneg), (p, m, sd)


for pars in [(1.0, -0.05, 0.1, 0.2, 0.5), (1.0, -0.10, 0.15, 0.15, 1.0), (0.5, -0.20, 0.10, 0.15, 0.25),
             (0.5, -0.05, 0.15, 0.20, 1.0)]:
    d, (p, m, sd) = mixture(*pars)
    pdf = lambda z: float(np.sum(p * stats.norm.pdf(z, m, sd)))
    q = moments_by_quad(pdf, -60, 60)
    print(f" pars(lam,mu_j,delta,sig_d,tau)={pars}")
    print("   closed:", {k: round(v, 15) for k, v in d.items()})
    print("   quad  :", {k: round(v, 15) for k, v in q.items()})

print("=" * 80)
print("SKEW-NORMAL a=-4 standardized (GV-07 evidence)")
a = -4.0
dl = a / math.sqrt(1 + a * a)
mu = dl * math.sqrt(2 / math.pi)
sdv = math.sqrt(1 - mu * mu)
pdf = lambda z: stats.skewnorm.pdf(z * sdv + mu, a) * sdv
print(moments_by_quad(pdf, -40, 40))
