# Critic: roughvol goldens (numpy/scipy only).
import numpy as np
from scipy import special, integrate
import warnings

def W(x, H):  # cumulative normalized mass
    return special.betainc(0.5 - H, 0.5 + H, x / (1 + x))
def Wc(x, H):
    return special.betainc(0.5 + H, 0.5 - H, 1 / (1 + x))

for H in (.10, .14, .30, .45):
    v = integrate.quad(lambda u: 1 / ((u + 1) * u ** (H + .5)), 0, 1, limit=200)[0] + integrate.quad(lambda u: 1 / ((u + 1) * u ** (H + .5)), 1, np.inf, limit=200)[0]
    print("identity", H, repr(v), repr(np.pi / np.cos(H * np.pi)))
H = .14
for d in (1, 5, 20):
    k = np.arange(6)
    wk = Wc(k / d, H) - Wc((k + 1) / d, H)
    print("weights H.14 D", d, wk)
for H in (.14, .10):
    print("retained K1000", H, [repr(W(1000 / d, H)) for d in (1, 5, 20)])
print("retained K500 .14", [repr(W(500 / d, .14)) for d in (1, 5, 20)])
print("tail beyond r1", 1 - W(1, .14), 1 - W(1, .10))
from scipy.optimize import brentq
print("r for .95", brentq(lambda x: W(x, .14) - .95, 1, 1e4), brentq(lambda x: W(x, .10) - .95, 1, 1e4))
print("tails R", [1 - W(R, .14) for R in (1e2, 1e4, 1e6)])
c = lambda H: np.exp(special.gammaln(1.5 - H) - special.gammaln(H + .5) - special.gammaln(2 - 2 * H))
print("c(H)", [repr(c(h)) for h in (.05, .10, .14, .30, .4999)])
nu = .3
for H in (.14, .10):
    s0 = np.log(1e-4)
    pts = [np.exp(s0 + 2 * c(H) * nu ** 2 * j ** (2 * H)) for j in range(1, 21)]
    print("E12", H, repr(pts[0]), repr(pts[4]), repr(pts[19]), "totals", repr(sum(pts[:1])), repr(sum(pts[:5])), repr(sum(pts[:20])))
# f(theta)
def f(th, H):
    a = 2 * H + 2
    return ((1 + th) ** a - 2 - 2 * th ** a + abs(1 - th) ** a) / ((2 * H + 1) * (2 * H + 2) * th ** 2)
def f_series(th, H, nterm=30):
    a = 2 * H + 2
    s = 0.0
    for kk in range(1, nterm):
        s += 2 * special.binom(a, 2 * kk) * th ** (2 * kk)
    return (s - 2 * th ** a) / ((2 * H + 1) * (2 * H + 2) * th ** 2)
for th in (1e-6, 1e-4, 1e-2, 1 / 24, .1, 1 / 3, .5, 1, 2):
    print("f", th, repr(f(th, .14)), repr(f_series(th, .14)) if th < .5 else "")
# Table C.1
def tc1(delta, deltas, H=.14, al=.3):
    D = np.asarray(deltas, float)
    m = al ** 2 * D ** (2 * H) * (np.array([f(delta / x, H) for x in D]) if delta > 0 else 1.0)
    A = np.column_stack([np.ones(D.size), np.log(D)])
    b, *_ = np.linalg.lstsq(A, np.log(m), rcond=None)
    return np.exp(b[0] / 2), b[1] / 2
for dl in (0, 1 / 24, 1 / 3, 1):
    print("C1", dl, tc1(dl, range(1, 101)), tc1(dl, range(1, 31)))

# E10 spectral split
def fou_cov(D, H, al, nu):
    K = nu ** 2 * special.gamma(2 * H + 1) * np.sin(np.pi * H) / (2 * np.pi)
    if D == 0:
        return .5 * nu ** 2 * special.gamma(2 * H + 1) * al ** (-2 * H)
    eps = min(1.0, 1.0 / D)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a = integrate.quad(lambda x: np.cos(D * x) / (al ** 2 + x ** 2), 0, eps, weight="alg", wvar=(1 - 2 * H, 0), limit=200)[0]
        b = integrate.quad(lambda x: x ** (1 - 2 * H) / (al ** 2 + x ** 2), eps, 1, weight="cos", wvar=D, limit=200)[0] if eps < 1 else 0.0
        cc = integrate.quad(lambda x: x ** (1 - 2 * H) / (al ** 2 + x ** 2), 1, np.inf, weight="cos", wvar=D, limit=200)[0]
    return 2 * K * (a + b + cc)
for D in (0, 1, 5, 20, 100):
    print("E10 H.53 a.5", D, repr(fou_cov(D, .53, .5, .3)))
for D in (0, 1, 5, 20, 100):
    print("E10 H.7 a.3", D, repr(fou_cov(D, .7, .3, .3)))
print("neg", fou_cov(5, .14, .5, .3), fou_cov(100, .14, .05, .3), fou_cov(20, .30, .2, .3))
print("Var CF", [.5 * .09 * special.gamma(2 * h + 1) * a ** (-2 * h) for h, a in ((.14, .5), (.53, .5), (.30, .2))])
for D in (1, 2, 5, 10, 30, 100):
    print("m2 FSV", D, 2 * (fou_cov(0, .53, .5, .3) - fou_cov(D, .53, .5, .3)))
try:
    print("H.14 a.5 D5000", fou_cov(5000, .14, .5, .3))
except Exception as e:
    print("warn", e)
# E8 limit
for al in (1e-3, 1e-4):
    print("E8", al, [(fou_cov(0, .14, al, .3) - fou_cov(D, .14, al, .3)) / (.5 * .09 * D ** .28) for D in (1, 5, 20)])
# K_q
for qq in (.5, 1, 1.5, 2, 3):
    print("Kq", qq, repr(2 ** (qq / 2) * special.gamma((qq + 1) / 2) / np.sqrt(np.pi)))
# fGn
g = lambda k, H: .5 * (abs(k + 1) ** (2 * H) - 2 * abs(k) ** (2 * H) + abs(k - 1) ** (2 * H))
print("fgn .14", [g(k, .14) for k in range(6)])
print("rho1", [repr(g(1, h)) for h in (.10, .14, .30, .53)])
# exact MSE of left kernel K1000 renormalized, H .14, nu 1, point-sampled
H = .14
for d in (1, 5, 20):
    K = 1000
    kk = np.arange(K)
    wk = Wc(kk / d, H) - Wc((kk + 1) / d, H); wk /= wk.sum()
    a = (d + kk).astype(float) ** (2 * H)
    # MSE = sum_j w_j a_j - 0.5 sum_jk w_j w_k |j-k|^{2H}
    J = np.abs(kk[:, None] - kk[None, :]).astype(float) ** (2 * H)
    mse = wk @ a - .5 * wk @ J @ wk
    print("MSE/D^2H left K1000", d, mse / d ** (2 * H))
# Bartlett SE
rho = np.array([.5, .25, .125]); N = 100
print("BartlettSE", [np.sqrt((1 + 2 * np.sum(rho[:k - 1] ** 2)) / N) for k in (1, 2, 3)])
# fracdiff
dd = .4; pi = [1.0]
for j in range(1, 101):
    pi.append(pi[-1] * (j - 1 - dd) / j)
print("fracdiff", pi[:7], repr(sum(pi)), repr(np.exp(special.gammaln(100.6) - special.gammaln(.6) - special.gammaln(101))))
# RV noise
for M in (78, 288, 13):
    print("psi", M, special.polygamma(1, M / 2), special.digamma(M / 2) - np.log(M / 2))
