"""Probe 8: bug-#15 pathology. Single expiry, ITM-heavy call quotes rounded to a 0.05 tick (deterministic),
unweighted price-space LS vs vega-weighted IV-space LS (same quotes), and multi-expiry IV-space."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from scipy.optimize import least_squares
from merton_ref import merton, iv, bs_vega

S, r, q = 100.0, 0.03, 0.01
true = np.array([0.15, 0.5, -0.10, 0.15])
LB = np.array([0.01, 0.0, -1.0, 0.01]); UB = np.array([2.0, 5.0, 1.0, 1.0])
x0 = np.array([0.1446, 0.5, -0.05, 0.15])
tick = 0.05

def quotes_for(T, Ks, right):
    return [(T, k, right, np.round(merton(S, k, T, r, q, *true, right)[0] / tick) * tick) for k in Ks]

def price_fit(qs):
    p = np.array([x[3] for x in qs])
    def res(th):
        return np.array([merton(S, k, T, r, q, *th, rt)[0] for (T, k, rt, _) in qs]) - p
    return least_squares(res, x0, bounds=(LB, UB), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, diff_step=1e-7)

def iv_fit(qs):
    m = np.array([iv(x[3], S, x[1], x[0], r, q, x[2]) for x in qs]); ok = np.isfinite(m)
    w = np.array([bs_vega(S, x[1], x[0], r, q, s) if np.isfinite(s) else 0 for x, s in zip(qs, m)]); w /= w.max()
    qs2 = [x for x, o in zip(qs, ok) if o]
    def res(th):
        return np.sqrt(w[ok]) * (np.array([iv(merton(S, k, T, r, q, *th, rt)[0], S, k, T, r, q, rt) for (T, k, rt, _) in qs2]) - m[ok])
    return least_squares(res, x0, bounds=(LB, UB), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12, diff_step=1e-7), int((~ok).sum())

T = 0.25
K_itm = np.array([60, 65, 70, 75, 80, 85, 90, 95, 100, 105], float)
qs = quotes_for(T, K_itm, "call")
pf = price_fit(qs)
vf, ndrop = iv_fit(qs)
print("single expiry ITM-heavy calls, 0.05 tick:")
print(" price-space unweighted:", np.round(pf.x, 4), "err", np.round(pf.x - true, 4))
print(" IV-space vega-weighted:", np.round(vf.x, 4), "err", np.round(vf.x - true, 4), "dropped (IV undefined)", ndrop)
# OTM-only multi-expiry IV-space (same tick)
qm = []
for T_ in (0.25, 0.5, 1.0):
    F = S * np.exp((r - q) * T_)
    Ks = F * np.array([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2])
    qm += [x for k in Ks for x in quotes_for(T_, [k], "put" if k < F else "call")]
mf, nd2 = iv_fit(qm)
print(" multi-expiry OTM IV-space vega-weighted:", np.round(mf.x, 4), "err", np.round(mf.x - true, 4), "dropped", nd2)
