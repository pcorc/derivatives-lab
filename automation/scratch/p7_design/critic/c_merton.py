import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from math import exp, log, sqrt
from scipy.special import ndtr, gammaln
from scipy import optimize
def bs(S, K, T, r, s, q, right="call"):
    d1 = (np.log(S/K) + (r - q + .5*s*s)*T)/(s*sqrt(T)); d2 = d1 - s*sqrt(T)
    c = S*exp(-q*T)*ndtr(d1) - K*np.exp(-r*T)*ndtr(d2)
    return c if right == "call" else c - S*exp(-q*T) + K*exp(-r*T)
def merton(S, K, T, r, sig, q, lam, mu, de, right="call"):
    m = exp(mu + .5*de*de); lp = lam*m*T
    kmax = int(lp + 12*sqrt(lp+1) + 60)
    k = np.arange(kmax+1)
    lw = -lp + k*log(lp) - gammaln(k+1) if lp > 0 else np.where(k == 0, 0.0, -np.inf)
    out = 0.0
    for kk in k:
        sk = sqrt(sig*sig + kk*de*de/T); rk = r - lam*(m-1) + kk*log(m)/T
        out = out + exp(lw[kk])*bs(S, K, T, rk, sk, q, right)
    return out
def iv(p, S, K, T, r, q, right="call"):
    return optimize.brentq(lambda s: bs(S, K, T, r, s, q, right) - p, 1e-6, 5, xtol=1e-15, rtol=1e-15)
S, r, q = 100., .03, .01
A = dict(sig=.15, lam=.5, mu=-.10, de=.15)
for T in (.25, .5, 1.):
    F = S*exp((r-q)*T)
    p = merton(S, F, T, r, A["sig"], q, A["lam"], A["mu"], A["de"])
    print("Set A ATM IV T", T, repr(iv(p, S, F, T, r, q)))
s_atm = iv(merton(S, S*exp((r-q)*.5), .5, r, A["sig"], q, A["lam"], A["mu"], A["de"]), S, S*exp((r-q)*.5), .5, r, q)
lam0, mu0, de0 = .5, -.05, .15
print("sigma0", repr(sqrt(s_atm**2 - lam0*(mu0**2 + de0**2))))
# MS-37 table: sigma .2, lam 1, mu 0, delta .3, T .1
T = .1; F = S*exp((r-q)*T)
for x in (.20, .25, .30, -.30, -.25, -.20, -.05, 0.0, .05):
    K = F*exp(x); right = "call" if x >= 0 else "put"
    p = merton(S, K, T, r, .2, q, 1., 0., .3, right)
    print("MS-37 x", x, repr(iv(p, S, K, T, r, q, right)))
# FT-G7 identifiability: unit weights, IV Jacobian, noise 1e-4
def ivs(theta, T, Ks):
    sig, lam, mu, de = theta
    F = S*exp((r-q)*T); out = []
    for K in Ks:
        right = "put" if K < F else "call"
        out.append(iv(merton(S, K, T, r, sig, q, lam, mu, de, right), S, K, T, r, q, right))
    return np.array(out)
th0 = np.array([.15, .5, -.10, .15])
mk = np.arange(.80, 1.2001, .05)
J = {}
for T in (.25, .5, 1.):
    F = S*exp((r-q)*T); Ks = F*mk
    cols = []
    for j in range(4):
        h = 1e-5*max(abs(th0[j]), 1e-3)
        tp = th0.copy(); tm = th0.copy(); tp[j] += h; tm[j] -= h
        cols.append((ivs(tp, T, Ks) - ivs(tm, T, Ks))/(2*h))
    J[T] = np.array(cols).T
def report(Jm, name):
    se = 1e-4*np.sqrt(np.diag(np.linalg.inv(Jm.T@Jm)))
    D = np.linalg.norm(Jm, axis=0); sv = np.linalg.svd(Jm/D, compute_uv=False)
    print(name, "SE", se, "cond_n", sv[0]/sv[-1])
for T in J: report(J[T], f"tau {T}")
report(np.vstack([J[t] for t in J]), "joint")
