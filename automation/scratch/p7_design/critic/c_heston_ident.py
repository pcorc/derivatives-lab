import sys, os, warnings; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.simplefilter("ignore")
import numpy as np
from math import exp, sqrt
from c_heston import call, iv
S, r, q = 100., .03, .01
names = ("kappa", "theta", "xi", "rho", "v0")
th0 = np.array([1.5, .04, .6, -.7, .03])
def ivs(th, T):
    F = S*exp((r-q)*T); out = []
    for k in np.linspace(-2.5, 1.5, 11)*0.2*sqrt(T):
        K = F*exp(k); c = call(S, K, T, r, q, *th)
        if K < F:
            p = c - S*exp(-q*T) + K*exp(-r*T); out.append(iv(p, S, K, T, r, q, "put"))
        else:
            out.append(iv(c, S, K, T, r, q, "call"))
    return np.array(out)
def jac(T):
    cols = []
    for j in range(5):
        h = 1e-5*abs(th0[j]); tp = th0.copy(); tm = th0.copy(); tp[j] += h; tm[j] -= h
        cols.append((ivs(tp, T) - ivs(tm, T))/(2*h))
    return np.array(cols).T
def cond_n(J):
    D = np.linalg.norm(J, axis=0); sv = np.linalg.svd(J/D, compute_uv=False); return sv[0]/sv[-1]
J = {T: jac(T) for T in (.1, .25, .5, 1., 2.)}
for T in (.1, .5, 2.):
    A = J[T]; cov = np.linalg.inv(A.T@A); se = 0.002*np.sqrt(np.diag(cov)); C = cov/np.outer(np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov)))
    print(f"tau {T}: cond_n {cond_n(A):.3g}  corr(theta,v0) {C[1,4]:.4f}  relSE {np.round(100*se/np.abs(th0),1)}%  3-param cond_n {cond_n(A[:, 2:]):.3g}")
Jj = np.vstack([J[t] for t in J]); cov = np.linalg.inv(Jj.T@Jj); se = 0.002*np.sqrt(np.diag(cov))
print("joint 5 slices cond_n", round(cond_n(Jj), 3), "relSE %", np.round(100*se/np.abs(th0), 2))
print("joint (.25, 1) cond_n", round(cond_n(np.vstack([J[.25], J[1.]])), 3))
