"""P7 calibration probe 3 (Merton): round trip, LHS multistart, SE coverage (classical vs sandwich),
bug-#15 price-space pathology, vega-scaled price residual vs exact IV residual."""
import math, sys, time
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import merton_price, black, black_vega
from dlab.vol.implied import implied_vol   # tool only (agrees with independent bisection to 2e-14, probe1)

S, r, q = 100.0, 0.03, 0.01
TRUE = np.array([0.15, 0.6, -0.12, 0.10])          # sigma, lambda, mu_J, delta
LB = np.array([0.01, 0.0, -1.0, 0.01]); UB = np.array([2.0, 5.0, 1.0, 1.0])   # MS spec 3.7 bounds
taus = np.array([0.25, 0.5, 1.0])
kgrid = np.linspace(-0.30, 0.20, 13)

def quotes(taus, kgrid):
    T = np.repeat(taus, kgrid.size); k = np.tile(kgrid, taus.size)
    F = S * np.exp((r - q) * T); DF = np.exp(-r * T); K = F * np.exp(k)
    return T, K, F, DF, K >= F

def model_prices(x, T, K, call):
    out = np.empty(K.size)
    for t in np.unique(T):
        sel = T == t
        out[sel] = merton_price(S, K[sel], t, r, q, *x, call=call[sel])
    return out

def to_iv(px, T, K, F, DF, call):
    return implied_vol(px, F * DF, K, T, -np.log(DF) / T, 0.0, np.where(call, "call", "put"))

T, K, F, DF, call = quotes(taus, kgrid)
iv_true = to_iv(model_prices(TRUE, T, K, call), T, K, F, DF, call)
vega = black_vega(F, K, T, iv_true, DF)
print("true IV range %.4f..%.4f, n=%d" % (iv_true.min(), iv_true.max(), iv_true.size))

def lhs(n, d, rng):
    u = (rng.permuted(np.tile(np.arange(n), (d, 1)), axis=1).T + rng.random((n, d))) / n
    return u

def fit(iv_mkt, w, x0, space="iv", px_mkt=None, Tq=T, Kq=K, Fq=F, DFq=DF, cq=call):
    sw = np.sqrt(w)
    def resid(x):
        px = model_prices(x, Tq, Kq, cq)
        if space == "iv":
            ivm = to_iv(px, Tq, Kq, Fq, DFq, cq)
            res = sw * (ivm - iv_mkt)
            return np.where(np.isfinite(res), res, 1.0)       # finite penalty (counted in a real impl)
        if space == "vega_scaled":
            return sw * (px - px_mkt) / black_vega(Fq, Kq, Tq, iv_mkt, DFq)
        return sw * (px - px_mkt)
    return least_squares(resid, x0, bounds=(LB, UB), x_scale="jac", method="trf",
                         xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)

def ses(sol, w, n, p):
    J = sol.jac
    s2 = 2 * sol.cost / (n - p)
    U, sv, Vt = np.linalg.svd(J, full_matrices=False)
    JtJinv = (Vt.T / sv**2) @ Vt
    classical = np.sqrt(np.diag(s2 * JtJinv))
    # sandwich (HC0) in the weighted residual space: residual e_i = sqrt(w_i) * eps_i
    e = sol.fun
    meat = J.T @ (e[:, None] ** 2 * J)
    sand = np.sqrt(np.diag(JtJinv @ meat @ JtJinv))
    return classical, sand, sv.max() / sv.min()

import os
RUN_C_ONLY = os.environ.get('RUN_C_ONLY') == '1'
# ---- (a) noise-free round trip with 5 LHS starts
if not RUN_C_ONLY:
  pass
w_v = vega / vega.sum()
rng = np.random.default_rng(0)
U = lhs(5, 4, rng)
t0 = time.perf_counter()
best = None
for i, u in enumerate(U):
    x0 = LB + u * (UB - LB)
    x0[1] = max(x0[1], 1e-3)
    sol = fit(iv_true, w_v, x0)
    relerr = np.abs(sol.x - TRUE) / np.abs(TRUE)
    print("(a) start %d x0=%s -> x=%s cost=%.2e maxrel=%.1e nfev=%d status=%d" % (
        i, np.round(x0, 3), np.round(sol.x, 6), sol.cost, relerr.max(), sol.nfev, sol.status))
    if best is None or sol.cost < best.cost:
        best = sol
print("    best maxrel err %.2e ; %.1f s for 5 starts" % ((np.abs(best.x - TRUE) / np.abs(TRUE)).max(), time.perf_counter() - t0))
_, _, cond = ses(best, w_v, iv_true.size, 4)
print("    cond(J) at truth (weighted, unscaled params) %.3e" % cond)

# ---- (b) SE coverage: iid IV noise sd 0.002, 40 seeds, start at truth*1.1 (local behaviour)
for wname, w in [("unit", np.full(iv_true.size, 1.0 / iv_true.size)), ("vega", w_v)]:
    est, cl, sa = [], [], []
    for s in range(40):
        g = np.random.default_rng(10_000 + s)
        ivm = iv_true + 0.002 * g.standard_normal(iv_true.size)
        sol = fit(ivm, w, TRUE * np.array([1.1, 1.1, 0.9, 1.1]))
        c, sd, _ = ses(sol, w, ivm.size, 4)
        est.append(sol.x); cl.append(c); sa.append(sd)
    est, cl, sa = map(np.array, (est, cl, sa))
    mc = est.std(axis=0, ddof=1)
    print("(b) weights=%s: MC sd %s | mean classical SE %s | mean sandwich SE %s | bias %s" % (
        wname, np.round(mc, 5), np.round(cl.mean(0), 5), np.round(sa.mean(0), 5), np.round(est.mean(0) - TRUE, 5)))
    print("    ratio classical/MC %s  sandwich/MC %s" % (np.round(cl.mean(0) / mc, 2), np.round(sa.mean(0) / mc, 2)))

# ---- (c) bug #15: one expiry, ITM-heavy calls, price space vs multi-expiry OTM IV space, quote noise
T1 = np.full(12, 0.25); K1 = np.arange(50.0, 106.0, 5.0); F1 = S * np.exp((r - q) * T1); DF1 = np.exp(-r * T1)
c1 = np.ones(12, bool)
px1 = model_prices(TRUE, T1, K1, c1)
pxs = model_prices(TRUE, T, K, call)
errs = {"price_1exp_itm": [], "iv_vega_3exp_otm": [], "vega_scaled_3exp": []}
for s in range(25):
    g = np.random.default_rng(20_000 + s)
    half1 = 0.5 * np.maximum(0.05, 0.02 * px1)
    pm1 = px1 + g.uniform(-1, 1, 12) * half1
    sol = fit(None, np.ones(12), np.array([0.3, 1.0, 0.0, 0.2]), space="price", px_mkt=pm1,
              Tq=T1, Kq=K1, Fq=F1, DFq=DF1, cq=c1)
    errs["price_1exp_itm"].append(sol.x - TRUE)
    half = 0.5 * np.maximum(0.05, 0.02 * pxs)
    pm = pxs + g.uniform(-1, 1, pxs.size) * half
    ivm = to_iv(pm, T, K, F, DF, call)
    sol = fit(ivm, w_v, np.array([0.3, 1.0, 0.0, 0.2]))
    errs["iv_vega_3exp_otm"].append(sol.x - TRUE)
    sol2 = fit(ivm, w_v, np.array([0.3, 1.0, 0.0, 0.2]), space="vega_scaled", px_mkt=pm)
    errs["vega_scaled_3exp"].append(sol2.x - TRUE)
for kname, v in errs.items():
    v = np.array(v)
    print("(c) %-18s rms err [sig, lam, muJ, delta] %s ; frac |dsig|>0.05: %.2f ; max|dsig| %.3f" % (
        kname, np.round(np.sqrt((v**2).mean(0)), 4), np.mean(np.abs(v[:, 0]) > 0.05), np.abs(v[:, 0]).max()))
