"""P7 calibration probe 4 (Heston): per-slice vs joint identifiability (Jacobian SVD, SEs), joint round trip
with LHS starts, noisy recovery vs the HP A4 / §8 tolerance (rho +-0.05, v0 / theta +-10% rel)."""
import math, sys, time
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import heston_call_lewis, black, black_vega
from dlab.vol.implied import implied_vol   # tool only

S, r, q = 100.0, 0.03, 0.01
NAMES = ["kappa", "theta", "xi", "rho", "v0"]
TRUE = np.array([1.5, 0.04, 0.6, -0.7, 0.03])
LB = np.array([0.01, 1e-4, 0.01, -0.999, 1e-4]); UB = np.array([20.0, 1.0, 3.0, 0.999, 1.0])   # HP A4 bounds
ALL_TAUS = np.array([0.1, 0.25, 0.5, 1.0, 2.0])

def grid(taus, n=11):
    T, K = [], []
    for t in taus:
        sd = 0.2 * math.sqrt(t)
        k = np.linspace(-2.5 * sd, 1.5 * sd, n)
        F = S * math.exp((r - q) * t)
        T.append(np.full(n, t)); K.append(F * np.exp(k))
    T = np.concatenate(T); K = np.concatenate(K)
    F = S * np.exp((r - q) * T); DF = np.exp(-r * T)
    return T, K, F, DF, K >= F

def model_iv(x, T, K, F, DF, call):
    px = np.empty(K.size)
    for t in np.unique(T):
        sel = T == t
        c = heston_call_lewis(S, K[sel], t, r, q, *x)
        p = c - DF[sel] * (F[sel] - K[sel])          # put by parity (independent of dlab)
        px[sel] = np.where(call[sel], c, p)
    return implied_vol(px, F * DF, K, T, -np.log(DF) / T, 0.0, np.where(call, "call", "put"))

def jac_fd(x, args, rel=1e-5):
    f0 = model_iv(x, *args)
    J = np.empty((f0.size, x.size))
    for j in range(x.size):
        h = rel * max(abs(x[j]), 1e-2)
        xp, xm = x.copy(), x.copy(); xp[j] += h; xm[j] -= h
        J[:, j] = (model_iv(xp, *args) - model_iv(xm, *args)) / (2 * h)
    return f0, J

def report(label, taus, noise=0.002):
    args = grid(taus)
    f0, J = jac_fd(TRUE, args)
    Js = J * np.abs(TRUE)                        # sensitivity to RELATIVE parameter moves (rho: per unit |rho|)
    U, sv, Vt = np.linalg.svd(Js, full_matrices=False)
    cov = noise**2 * np.linalg.inv(J.T @ J)
    se = np.sqrt(np.diag(cov))
    corr = cov / np.outer(se, se)
    print("%s: n=%d  scaled singular values %s  cond %.2e" % (label, f0.size, np.array2string(sv, precision=3), sv[0] / sv[-1]))
    print("    weakest direction (relative moves) %s" % dict(zip(NAMES, np.round(Vt[-1], 3))))
    print("    SE @ IV noise %.3f: %s ; rel SE %s" % (noise, dict(zip(NAMES, np.round(se, 4))),
                                                    dict(zip(NAMES, np.round(se / np.abs(TRUE), 3)))))
    print("    corr(kappa,theta) %.3f corr(kappa,v0) %.3f corr(theta,v0) %.3f corr(xi,rho) %.3f" % (
        corr[0, 1], corr[0, 4], corr[1, 4], corr[2, 3]))
    return args

t0 = time.perf_counter()
for t in (0.1, 0.5, 2.0):
    report("slice tau=%.2f" % t, [t])
argsJ = report("joint 5 slices", ALL_TAUS)
print("(jacobians %.1f s)" % (time.perf_counter() - t0))

# ---- joint round trip, noise-free, 5 LHS starts
iv_true = model_iv(TRUE, *argsJ)
def fit(iv_mkt, x0, args=argsJ):
    def resid(x):
        res = model_iv(x, *args) - iv_mkt
        return np.where(np.isfinite(res), res, 1.0)
    return least_squares(resid, x0, bounds=(LB, UB), x_scale="jac", method="trf", xtol=1e-12,
                         ftol=1e-12, gtol=1e-12, max_nfev=300)
rng = np.random.default_rng(0)
n, d = 5, 5
U = (rng.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + rng.random((n, d))) / n
t0 = time.perf_counter()
for i, u in enumerate(U):
    x0 = LB + u * (UB - LB)
    sol = fit(iv_true, x0)
    rel = np.abs(sol.x - TRUE) / np.abs(TRUE)
    print("start %d x0 %s -> x %s rmse_iv %.1e maxrel %.1e nfev %d" % (
        i, np.round(x0, 3), np.round(sol.x, 5), math.sqrt(2 * sol.cost / iv_true.size), rel.max(), sol.nfev))
print("(5 starts %.1f s)" % (time.perf_counter() - t0))

# ---- noisy joint recovery, IV noise sd 0.002 and 0.005, 12 seeds each, start = truth perturbed
for noise in (0.002, 0.005):
    est = []
    for s in range(12):
        g = np.random.default_rng(30_000 + s)
        sol = fit(iv_true + noise * g.standard_normal(iv_true.size), TRUE * np.array([1.3, 1.2, 0.8, 0.9, 1.2]))
        est.append(sol.x)
    est = np.array(est)
    drho = np.abs(est[:, 3] - TRUE[3]); rv0 = np.abs(est[:, 4] / TRUE[4] - 1); rth = np.abs(est[:, 1] / TRUE[1] - 1)
    print("noise %.3f: max|drho| %.3f  max rel v0 %.3f  max rel theta %.3f  max rel kappa %.3f  max rel xi %.3f" % (
        noise, drho.max(), rv0.max(), rth.max(), np.abs(est[:, 0] / TRUE[0] - 1).max(), np.abs(est[:, 2] / TRUE[2] - 1).max()))
    print("    sd of estimates %s" % dict(zip(NAMES, np.round(est.std(0, ddof=1), 4))))
