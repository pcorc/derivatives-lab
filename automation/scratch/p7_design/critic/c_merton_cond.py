import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from math import exp, sqrt
from c_merton import merton, iv, bs, S, r, q
from scipy.special import ndtr
th0 = np.array([.15, .5, -.10, .15])
mk = np.arange(.80, 1.2001, .05)
def vega(K, T, s):
    d1 = (np.log(S/K) + (r - q + .5*s*s)*T)/(s*sqrt(T))
    return S*exp(-q*T)*np.exp(-.5*d1*d1)/np.sqrt(2*np.pi)*sqrt(T)
def model(theta, T, Ks, space):
    sig, lam, mu, de = theta; F = S*exp((r-q)*T); out = []
    for K in Ks:
        right = "put" if K < F else "call"
        p = merton(S, K, T, r, sig, q, lam, mu, de, right)
        out.append(iv(p, S, K, T, r, q, right) if space == "iv" else p)
    return np.array(out)
def jac(T, Ks, space, logp=False):
    cols = []
    for j in range(4):
        h = 1e-5*max(abs(th0[j]), 1e-3)
        tp = th0.copy(); tm = th0.copy(); tp[j] += h; tm[j] -= h
        c = (model(tp, T, Ks, space) - model(tm, T, Ks, space))/(2*h)
        if logp: c = c*th0[j]
        cols.append(c)
    return np.array(cols).T
def cond_n(J):
    D = np.linalg.norm(J, axis=0); sv = np.linalg.svd(J/D, compute_uv=False); return sv[0]/sv[-1]
def cond(J):
    sv = np.linalg.svd(J, compute_uv=False); return sv[0]/sv[-1]
res = {}
for T in (.25, .5, 1.):
    F = S*exp((r-q)*T); Ks = F*mk
    ivm = model(th0, T, Ks, "iv"); vg = vega(Ks, T, ivm)
    res[T] = dict(Jiv=jac(T, Ks, "iv"), Jp=jac(T, Ks, "price"), vg=vg)
variants = {}
for T, d in res.items():
    wv = d["vg"]/d["vg"].sum()
    variants.setdefault("iv unit colnorm", []).append(cond_n(d["Jiv"]))
    variants.setdefault("iv vega(slice-norm) colnorm", []).append(cond_n(d["Jiv"]*np.sqrt(wv)[:, None]))
    variants.setdefault("iv raw cond", []).append(cond(d["Jiv"]))
    variants.setdefault("price unit colnorm", []).append(cond_n(d["Jp"]))
    variants.setdefault("iv unit colnorm logparams", []).append(cond_n(d["Jiv"]*th0))
    variants.setdefault("price/vega colnorm", []).append(cond_n(d["Jp"]/d["vg"][:, None]))
for k, v in variants.items(): print(f"{k:32s}", np.round(v, 2))
Jall = np.vstack([res[t]["Jiv"] for t in res]); vall = np.concatenate([res[t]["vg"] for t in res])
print("joint iv unit colnorm", cond_n(Jall), " joint vega(set-norm)", cond_n(Jall*np.sqrt(vall/vall.sum())[:, None]),
      " joint vega(slice-norm)", cond_n(np.vstack([res[t]["Jiv"]*np.sqrt(res[t]["vg"]/res[t]["vg"].sum())[:, None] for t in res])))
