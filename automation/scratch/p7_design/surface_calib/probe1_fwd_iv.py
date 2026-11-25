"""P7 surface probe 1: forward-space IV mapping, implied_vol quirks, parity forward precision."""
import math, sys, warnings
import numpy as np
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import black, iv_bisect, black_vega

# ---- (a) forward-space mapping: S' = F*DF, r' = -ln DF / T, q' = 0  (as measures._edge_iv does)
from dlab.vol.implied import implied_vol
rng = np.random.default_rng(7)
n = 4000
F = 100 * np.exp(rng.uniform(-0.1, 0.1, n))
T = rng.choice([1 / 365, 7 / 365, 0.1, 0.5, 1.0, 3.0], n)
DF = np.exp(-rng.uniform(-0.02, 0.08, n) * T)
sig = rng.uniform(0.05, 1.2, n)
k = rng.uniform(-3, 3, n) * sig * np.sqrt(T)          # up to 3 total-sd from the forward
K = F * np.exp(k)
call = K >= F                                        # OTM selection: calls at/above F, puts below
px = black(F, K, T, sig, DF, call)
right = np.where(call, "call", "put")
iv, info = implied_vol(px, F * DF, K, T, -np.log(DF) / T, 0.0, right, return_info=True)
ok = info["code"] == "ok"
err = np.abs(iv[ok] - sig[ok])
print("(a) forward-space mapping: n=%d ok=%d max|dsigma|=%.3e  codes=%s" % (
    n, ok.sum(), err.max(), dict(zip(*np.unique(info['code'], return_counts=True)))))
# independent bisection IV agrees
ivb = iv_bisect(px, F, K, T, DF, call)
print("    independent bisection vs truth max|dsigma| (ok rows) = %.3e" % np.nanmax(np.abs(ivb[ok] - sig[ok])))
# put/call at same strike with exact parity -> same IV
pc = black(F, K, T, sig, DF, ~call)
iv2 = implied_vol(pc, F * DF, K, T, -np.log(DF) / T, 0.0, np.where(~call, "call", "put"))
fin = np.isfinite(iv2) & ok
print("    ITM leg IV vs OTM leg IV max|diff| = %.3e (ITM loses accuracy: eps*intrinsic/vega)" %
      np.max(np.abs(iv2[fin] - iv[fin])))

# ---- (b) implied_vol return-shape / inf quirks (R1, D-inf)
p1 = float(black(100.0, 100.0, 0.5, 0.2, 1.0, True))
out = implied_vol(np.array([p1]), 100.0, 100.0, 0.5, 0.0)
print("(b) implied_vol(shape (1,)) ->", type(out).__name__, "(R1 wants ndarray shape (1,))")
try:
    o = implied_vol(p1, math.inf, 100.0, 0.5, 0.0, return_info=True)
    print("    implied_vol(S=inf) ->", o, "(D-inf wants ValueError)")
except ValueError as e:
    print("    implied_vol(S=inf) raised", e)

# ---- (c) parity forward precision: OLS all pairs vs ATM window vs inverse-spread WLS
S, r, q, T1, s0 = 100.0, 0.04, 0.015, 0.5, 0.2
DF1 = math.exp(-r * T1); F1 = S * math.exp((r - q) * T1)
Ks = np.arange(60.0, 140.01, 2.5)
def smile(K):  # equity-like skew
    return s0 - 0.25 * np.log(K / F1) * s0 / 0.2 * 0.2 + 0.4 * np.log(K / F1) ** 2
vol = smile(Ks)
C = black(F1, Ks, T1, vol, DF1, True); P = black(F1, Ks, T1, vol, DF1, False)
# spreads: max(0.05, 4% of price) full spread per leg, uniform quote noise within half spread
spC = np.maximum(0.05, 0.04 * C); spP = np.maximum(0.05, 0.04 * P)
res = {"ols_all": [], "ols_atm10": [], "wls_spread": []}
for s in range(400):
    g = np.random.default_rng(1000 + s)
    Cm = C + g.uniform(-0.5, 0.5, Ks.size) * spC
    Pm = P + g.uniform(-0.5, 0.5, Ks.size) * spP
    y = Cm - Pm
    for name in res:
        if name == "ols_all":
            w = np.ones_like(Ks); sel = np.ones_like(Ks, bool)
        elif name == "ols_atm10":
            sel = np.abs(np.log(Ks / F1)) <= 0.10; w = np.ones_like(Ks)
        else:
            sel = np.ones_like(Ks, bool); w = 1.0 / (spC**2 + spP**2)
        X = np.column_stack([np.ones(sel.sum()), Ks[sel]])
        W = w[sel]
        beta = np.linalg.solve(X.T @ (W[:, None] * X), X.T @ (W * y[sel]))
        DFh = -beta[1]; Fh = beta[0] / DFh
        res[name].append((Fh - F1, DFh - DF1))
for name, v in res.items():
    v = np.array(v)
    print("(c) %-10s  rmse F %.4f  bias F %+.4f   rmse DF %.2e  (true F %.4f, DF %.6f)" % (
        name, np.sqrt((v[:, 0] ** 2).mean()), v[:, 0].mean(), np.sqrt((v[:, 1] ** 2).mean()), F1, DF1))
# what an F error does to the ATM IV: dIV ~ (dPrice)/vega, price moves by DF*dF*N(d) for an OTM call
vega_atm = float(black_vega(F1, F1, T1, s0, DF1))
print("    ATM vega %.3f; dF=0.05 shifts k by %.1e and the OTM call price by ~%.4f -> dIV ~ %.2e" % (
    vega_atm, 0.05 / F1, DF1 * 0.05 * 0.5, DF1 * 0.05 * 0.5 / vega_atm))
