"""Probe 8b: deterministic sandwich SEs of Merton estimators under declared quote-noise models.
dIV/dtheta = (dP/dtheta)/vega_BS(IV) (implicit function theorem)."""
import warnings; warnings.filterwarnings("ignore")
import numpy as np
from merton_ref import merton, iv, bs_vega

S, r, q = 100.0, 0.03, 0.01
th = np.array([0.15, 0.5, -0.10, 0.15])

def design(spec):
    rows = []
    for T, Ks, rt in spec:
        for k in Ks:
            rows.append((T, k, rt if rt != "otm" else ("put" if k < S*np.exp((r-q)*T) else "call")))
    return rows

def jac(rows):
    P = np.array([merton(S, k, T, r, q, *th, rt)[0] for T, k, rt in rows])
    J = np.empty((len(rows), 4))
    for j in range(4):
        h = 1e-6 * max(1, abs(th[j])); e = np.zeros(4); e[j] = h
        J[:, j] = [(merton(S, k, T, r, q, *(th+e), rt)[0] - merton(S, k, T, r, q, *(th-e), rt)[0]) / (2*h) for T, k, rt in rows]
    IV = np.array([iv(p, S, k, T, r, q, rt) for p, (T, k, rt) in zip(P, rows)])
    V = np.array([bs_vega(S, k, T, r, q, s) for (T, k, rt), s in zip(rows, IV)])
    return P, J, IV, V

def sandwich(A, W, Sig):
    # estimator min (y - A th)' W (y - A th); noise cov Sig
    B = np.linalg.inv(A.T @ W @ A)
    return np.sqrt(np.diag(B @ A.T @ W @ Sig @ W @ A @ B))

single_itm = design([(0.25, np.arange(60, 106, 5.0), "call")])
multi_otm = design([(T, S*np.exp((r-q)*T)*np.array([.8,.85,.9,.95,1,1.05,1.1,1.15,1.2]), "otm") for T in (0.25, 0.5, 1.0)])
for name, rows in (("single-expiry ITM-heavy calls", single_itm), ("multi-expiry OTM", multi_otm)):
    P, J, IV, V = jac(rows)
    Jiv = J / V[:, None]
    for noise in ("price_iid_tick", "iv_iid_1volpt"):
        if noise == "price_iid_tick":
            sdP = np.full(len(rows), 0.05 / np.sqrt(12)); sdIV = sdP / V
        else:
            sdIV = np.full(len(rows), 0.01); sdP = sdIV * V
        out = {}
        out["price_unweighted"] = sandwich(J, np.eye(len(rows)), np.diag(sdP**2))
        out["iv_vega_weighted"] = sandwich(Jiv, np.diag(V / V.max()), np.diag(sdIV**2))
        out["iv_unweighted"] = sandwich(Jiv, np.eye(len(rows)), np.diag(sdIV**2))
        print(f"{name:32s} noise={noise:15s} " + " | ".join(f"{k}: SE(sig)={v[0]:.4f} SE(lam)={v[1]:.3f}" for k, v in out.items()))
