"""P7 calibration probe 3c (Merton): bug-#15 price-space pathology and vega-scaled residual proxy."""
import math, sys
import numpy as np
from scipy.optimize import least_squares
sys.path.insert(0, r"<scratch>\p7_design\surface_calib")
from common import merton_price, black_vega
from dlab.vol.implied import implied_vol   # tool only

S, r, q = 100.0, 0.03, 0.01
TRUE = np.array([0.15, 0.6, -0.12, 0.10])
LB = np.array([0.01, 0.0, -1.0, 0.01]); UB = np.array([2.0, 5.0, 1.0, 1.0])
taus = np.array([0.25, 0.5, 1.0]); kgrid = np.linspace(-0.30, 0.20, 13)
T = np.repeat(taus, kgrid.size); k = np.tile(kgrid, taus.size)
F = S * np.exp((r - q) * T); DF = np.exp(-r * T); K = F * np.exp(k); call = K >= F

def model_prices(x, Tq, Kq, cq):
    out = np.empty(Kq.size)
    for t in np.unique(Tq):
        sel = Tq == t
        out[sel] = merton_price(S, Kq[sel], t, r, q, *x, call=cq[sel])
    return out

def to_iv(px, Tq, Kq, Fq, DFq, cq):
    return implied_vol(px, Fq * DFq, Kq, Tq, -np.log(DFq) / Tq, 0.0, np.where(cq, "call", "put"))

def fit(x0, space, w, Tq, Kq, Fq, DFq, cq, iv_mkt=None, px_mkt=None):
    sw = np.sqrt(w)
    def resid(x):
        px = model_prices(x, Tq, Kq, cq)
        if space == "iv":
            res = sw * (to_iv(px, Tq, Kq, Fq, DFq, cq) - iv_mkt)
            return np.where(np.isfinite(res), res, 1.0)
        if space == "vega_scaled":
            return sw * (px - px_mkt) / black_vega(Fq, Kq, Tq, iv_mkt, DFq)
        return sw * (px - px_mkt)
    return least_squares(resid, x0, bounds=(LB, UB), x_scale="jac", method="trf",
                         xtol=1e-12, ftol=1e-12, gtol=1e-12, max_nfev=400)

T1 = np.full(12, 0.25); K1 = np.arange(50.0, 106.0, 5.0)
F1 = S * np.exp((r - q) * T1); DF1 = np.exp(-r * T1); c1 = np.ones(12, bool)
px1 = model_prices(TRUE, T1, K1, c1)
pxs = model_prices(TRUE, T, K, call)
x0 = np.array([0.3, 1.0, 0.0, 0.2])
errs = {"price_1exp_itm": [], "iv_vega_3exp_otm": [], "vega_scaled_3exp": [], "iv_vega_1exp_itm": []}
ndrop = []
for s in range(25):
    g = np.random.default_rng(20_000 + s)
    pm1 = px1 + g.uniform(-1, 1, 12) * 0.5 * np.maximum(0.05, 0.02 * px1)
    errs["price_1exp_itm"].append(fit(x0, "price", np.ones(12), T1, K1, F1, DF1, c1, px_mkt=pm1).x - TRUE)
    iv1 = to_iv(pm1, T1, K1, F1, DF1, c1); ok1 = np.isfinite(iv1)
    v1 = black_vega(F1, K1, T1, np.where(ok1, iv1, 0.2), DF1)
    errs["iv_vega_1exp_itm"].append(fit(x0, "iv", v1[ok1] / v1[ok1].sum(), T1[ok1], K1[ok1], F1[ok1], DF1[ok1], c1[ok1], iv_mkt=iv1[ok1]).x - TRUE)
    pm = pxs + g.uniform(-1, 1, pxs.size) * 0.5 * np.maximum(0.05, 0.02 * pxs)
    ivm = to_iv(pm, T, K, F, DF, call)
    ok = np.isfinite(ivm); ndrop.append((~ok).sum())
    v = black_vega(F[ok], K[ok], T[ok], ivm[ok], DF[ok]); w = v / v.sum()
    args = (T[ok], K[ok], F[ok], DF[ok], call[ok])
    errs["iv_vega_3exp_otm"].append(fit(x0, "iv", w, *args, iv_mkt=ivm[ok]).x - TRUE)
    errs["vega_scaled_3exp"].append(fit(x0, "vega_scaled", w, *args, iv_mkt=ivm[ok], px_mkt=pm[ok]).x - TRUE)
print("dropped (NaN market IV) per seed:", ndrop)
for kname, v in errs.items():
    v = np.array(v)
    print("%-18s rms err [sig, lam, muJ, delta] %s ; frac |dsig|>0.05: %.2f ; max|dsig| %.3f ; median|dsig| %.4f" % (
        kname, np.round(np.sqrt((v**2).mean(0)), 4), np.mean(np.abs(v[:, 0]) > 0.05), np.abs(v[:, 0]).max(),
        np.median(np.abs(v[:, 0]))))
