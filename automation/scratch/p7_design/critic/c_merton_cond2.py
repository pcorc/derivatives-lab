import sys, os, io, contextlib; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from math import exp, sqrt
with contextlib.redirect_stdout(io.StringIO()):
    from c_merton import merton, iv, S, r, q
def model(theta, T, Ks):
    sig, lam, mu, de = theta; F = S*exp((r-q)*T); out = []
    for K in Ks:
        right = "put" if K < F else "call"
        out.append(iv(merton(S, K, T, r, sig, q, lam, mu, de, right), S, K, T, r, q, right))
    return np.array(out)
def jac(th0, T, Ks):
    cols = []
    for j in range(4):
        h = 1e-5*max(abs(th0[j]), 1e-3); tp = th0.copy(); tm = th0.copy(); tp[j] += h; tm[j] -= h
        cols.append((model(tp, T, Ks) - model(tm, T, Ks))/(2*h))
    return np.array(cols).T
def cond_n(J):
    D = np.linalg.norm(J, axis=0); sv = np.linalg.svd(J/D, compute_uv=False); return sv[0]/sv[-1]
sets = {"SetA": np.array([.15, .5, -.10, .15]), "CHG1": np.array([.15, .6, -.12, .10])}
designs = {"KF.80-1.20": lambda F, T: F*np.arange(.80, 1.2001, .05),
           "k13[-.3,.2]": lambda F, T: F*np.exp(np.linspace(-.3, .2, 13))}
for sn, th in sets.items():
    for dn, dz in designs.items():
        Js = [jac(th, T, dz(S*exp((r-q)*T), T)) for T in (.25, .5, 1.)]
        print(sn, dn, "slices", [round(cond_n(J), 1) for J in Js], "joint", round(cond_n(np.vstack(Js)), 1))
print("---- scalings (Set A, K/F .80-1.20)")
th = sets["SetA"]; rng = np.array([1.99, 5.0, 2.0, 0.99])
Js = [jac(th, T, designs["KF.80-1.20"](S*exp((r-q)*T), T)) for T in (.25, .5, 1.)]
Jj = np.vstack(Js)
def cond(J): sv = np.linalg.svd(J, compute_uv=False); return sv[0]/sv[-1]
for name, f in (("raw", lambda J: J), ("x theta", lambda J: J*np.abs(th)), ("x range", lambda J: J*rng),
                ("colnorm", lambda J: J/np.linalg.norm(J, axis=0)),
                ("corr-matrix cond (not sqrt)", None)):
    if f is None:
        vals = []
        for J in Js + [Jj]:
            A = J.T@J; d = np.sqrt(np.diag(A)); C = A/np.outer(d, d); e = np.linalg.eigvalsh(C); vals.append(e[-1]/e[0])
        print(f"{name:28s}", np.round(vals, 1))
    else:
        print(f"{name:28s}", np.round([cond(f(J)) for J in Js + [Jj]], 1))
