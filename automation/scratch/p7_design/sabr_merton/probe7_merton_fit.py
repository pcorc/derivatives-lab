"""Probe 7: Merton IV-space vega-weighted fit: round trip, LHS multistart, Jacobian SEs,
single- vs multi-expiry identification, variance-matched sigma start."""
import warnings; warnings.filterwarnings("ignore")
import time
import numpy as np
from scipy.optimize import least_squares
from scipy.stats import qmc
from merton_ref import merton, iv, bs_vega

S, r, q = 100.0, 0.03, 0.01
Ts = np.array([0.25, 0.5, 1.0])
mny = np.array([0.8, 0.85, 0.9, 0.95, 1.0, 1.05, 1.1, 1.15, 1.2])
LB = np.array([0.01, 0.0, -1.0, 0.01]); UB = np.array([2.0, 5.0, 1.0, 1.0])

def chain(theta, Ts):
    out = []
    for T in Ts:
        F = S * np.exp((r - q) * T); K = F * mny
        for k in K:
            right = "put" if k < F else "call"
            p = merton(S, k, T, r, q, *theta, right)[0]
            out.append((T, k, right, p))
    return out

def ivs(theta, quotes):
    return np.array([iv(merton(S, k, T, r, q, *theta, rt)[0], S, k, T, r, q, rt) for (T, k, rt, _) in quotes])

def fit(quotes, x0, weights="vega"):
    mkt = np.array([iv(p, S, k, T, r, q, rt) for (T, k, rt, p) in quotes])
    ok = np.isfinite(mkt)
    w = np.array([bs_vega(S, k, T, r, q, s) for (T, k, rt, _), s in zip(quotes, mkt)]) if weights == "vega" else np.ones(len(quotes))
    w = w / np.nanmax(w[ok])
    qs = [qq for qq, o in zip(quotes, ok) if o]
    def res(th):
        return np.sqrt(w[ok]) * (ivs(th, qs) - mkt[ok])
    sol = least_squares(res, x0, bounds=(LB, UB), x_scale="jac", xtol=1e-14, ftol=1e-14, gtol=1e-14,
                        diff_step=1e-7)
    return sol, mkt, ok

true = np.array([0.15, 0.5, -0.10, 0.15])       # sigma, lam, mu_j, delta
quotes = chain(true, Ts)
mkt = np.array([p[3] for p in quotes])
atm_iv = [iv(merton(S, S*np.exp((r-q)*T), T, r, q, *true, "call")[0], S, S*np.exp((r-q)*T), T, r, q) for T in Ts]
print("ATM IVs", atm_iv, " total vol sqrt(s^2+lam(mu^2+d^2)) =", np.sqrt(true[0]**2 + true[1]*(true[2]**2+true[3]**2)))

# variance-matched sigma start from default jump guesses lam0=.5, mu0=-.05, d0=.15 and ATM IV of the middle slice
lam0, mu0, d0 = 0.5, -0.05, 0.15
satm = atm_iv[1]
sig0 = np.sqrt(max(satm**2 - lam0 * (mu0**2 + d0**2), (0.5 * satm)**2))
print("variance-matched start sigma0 =", sig0, "(satm", satm, ")")

t0 = time.time()
sol, mk, ok = fit(quotes, np.array([sig0, lam0, mu0, d0]))
print("fit from var-matched start:", sol.x, "err", sol.x - true, "cost", sol.cost, "nfev", sol.nfev, f"{time.time()-t0:.1f}s")

# LHS multistart (5 starts, seed 0) in the bounded box (lam in [0.05,3], mu in [-.5,.5], d in [.02,.6])
lhs = qmc.LatinHypercube(d=3, seed=0).random(5)
lo3, hi3 = np.array([0.05, -0.5, 0.02]), np.array([3.0, 0.5, 0.6])
for u in lhs:
    l, m_, d_ = lo3 + u * (hi3 - lo3)
    s_ = np.sqrt(max(satm**2 - l * (m_**2 + d_**2), (0.5 * satm)**2))
    s2, _, _ = fit(quotes, np.array([s_, l, m_, d_]))
    print(f" start ({s_:.3f},{l:.3f},{m_:+.3f},{d_:.3f}) -> {np.round(s2.x, 8)} maxerr {np.abs(s2.x-true).max():.1e} cost {s2.cost:.1e}")

# Jacobian SEs at the truth under 1bp IV noise: multi-expiry vs single slices
def jac_se(th, quotes, sd=1e-4):
    base = ivs(th, quotes); J = np.empty((len(quotes), 4))
    for j in range(4):
        h = 1e-6 * max(1.0, abs(th[j])); e = np.zeros(4); e[j] = h
        J[:, j] = (ivs(th + e, quotes) - ivs(th - e, quotes)) / (2 * h)
    sv = np.linalg.svd(J, compute_uv=False)
    cov = sd**2 * np.linalg.inv(J.T @ J); se = np.sqrt(np.diag(cov))
    return se, sv[0] / sv[-1], cov / np.outer(se, se)
se, cn, corr = jac_se(true, quotes)
print("multi-expiry (27 quotes): SE@1bp", se, "cond(J)", f"{cn:.3g}")
print(" corr\n", np.round(corr, 3))
for T in Ts:
    qs = [qq for qq in quotes if qq[0] == T]
    se1, cn1, corr1 = jac_se(true, qs)
    print(f"single slice T={T}: SE@1bp {se1} cond(J) {cn1:.3g}  corr(lam,delta)={corr1[1,3]:+.3f} corr(sig,lam)={corr1[0,1]:+.3f}")

# CodeArmo parameter set round trip (MS-04 params; mu_j = 0)
true2 = np.array([0.2, 1.0, 0.0, 0.3]); q2 = chain(true2, Ts)
sol2, _, _ = fit(q2, np.array([sig0, lam0, mu0, d0]))
print("CodeArmo set fit:", sol2.x, "err", sol2.x - true2)
