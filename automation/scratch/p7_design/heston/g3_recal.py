"""G3: recalibration decomposition (HP-14) - quantities a non-tautological test can check.
Order gap  = market_first.market - calib_first.market
           = -[G(m1,p1) - G(m0,p1) - G(m1,p0) + G(m0,p0)]  ~  -sum_ij d2G/dm_i dp_j dm_i dp_j  (second order).
Also the xi->0 one-sided dxi (Richardson) for the G2 table.
"""
import math
import numpy as np
from hlib import heston_call_gl, bs_call, int_var

base = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
K = np.array([90.0, 100.0, 110.0])
T, r, q = 0.5, 0.03, 0.01

def V(S, p, T_=T):
    return heston_call_gl(S, K, T_, r, q, p["kappa"], p["theta"], p["xi"], p["rho"], p["v0"])

def delta(S, p, T_=T, h=1e-3):
    return (V(S + h, p, T_) - V(S - h, p, T_)) / (2 * h)

for G, name in ((V, "price"), (delta, "delta")):
    for dS, dv in ((0.5, 1e-3), (0.25, 5e-4), (0.125, 2.5e-4)):
        p0 = dict(base); p1 = dict(base, v0=base["v0"] + dv)
        S0, S1 = 100.0, 100.0 + dS
        mkt_first_market = G(S1, p0) - G(S0, p0)
        mkt_first_calib = G(S1, p1) - G(S1, p0)
        cal_first_calib = G(S0, p1) - G(S0, p0)
        cal_first_market = G(S1, p1) - G(S0, p1)
        gap = mkt_first_market - cal_first_market
        # mixed partial d2G/dS dv0 by central FD
        h, k = 1e-2, 1e-4
        mix = (G(100 + h, dict(base, v0=base["v0"] + k)) - G(100 - h, dict(base, v0=base["v0"] + k))
               - G(100 + h, dict(base, v0=base["v0"] - k)) + G(100 - h, dict(base, v0=base["v0"] - k))) / (4 * h * k)
        pred = -mix * dS * dv
        print(f"{name:5s} dS={dS:6} dv0={dv:7}: gap {gap}  -G_Sv*dS*dv {pred}  rel err {np.max(np.abs(gap/pred - 1)):.3e}")
    print()

# telescoping is exact by construction (shown only for completeness)
p0 = dict(base); p1 = dict(base, v0=0.045, rho=-0.65, kappa=2.3)
S0, S1, T0, T1 = 100.0, 102.0, 0.5, 0.5 - 1 / 365
tot = V(S1, p1, T1) - V(S0, p0, T0)
m = V(S1, p0, T1) - V(S0, p0, T0)
c = V(S1, p1, T1) - V(S1, p0, T1)
mr = V(S1, p1, T1) - V(S0, p1, T0)
cr = V(S0, p1, T0) - V(S0, p0, T0)
print("day-over-day (S 100->102, 1 day, v0 .04->.045, rho -.7->-.65, kappa 2->2.3), K=90/100/110:")
print("  total        ", tot)
print("  market-first : market", m, " calib", c)
print("  calib-first  : market", mr, " calib", cr)
print("  order gap (market_first.market - calib_first.market)", m - mr)

# ---------- one-sided dxi at xi = 0 (Richardson) for G2 (a) parameters
S, KK, TT, rr, qq = 100.0, np.array([110.0]), 1.0, 0.03, 0.0
kap, th, v0, rho = 1.5, 0.05, 0.03, -0.6
vbar = int_var(kap, th, v0, TT) / TT
V0 = float(bs_call(S, 110.0, TT, rr, qq, math.sqrt(vbar)))
def Vx(x):
    return float(heston_call_gl(S, KK, TT, rr, qq, kap, th, x, rho, v0)[0])
for h in (4e-3, 2e-3, 1e-3):
    d1 = (Vx(h) - V0) / h; d2 = (Vx(2 * h) - V0) / (2 * h)
    print(f"xi->0 one-sided dV/dxi: h={h}: fwd {d1:.10f}  Richardson {(4*d1 - d2)/3:.10f}  [V(h)-V0={Vx(h)-V0:.3e}]")
# closed-form first-order small-vol-of-vol term (Lewis 2000 / Alos): dV/dxi|0 = rho * J1 * d2BS/(dx dw) style check
# J1 = int_0^T int_s^T e^{-kappa(u-s)} v_s ... computed numerically below:
#   d/dxi price at xi=0 = rho * R(T) * dC/dx_dw, with R = int_0^T e^{kappa s} v(s) int_s^T e^{-kappa u} du ds ... (sanity only)
from scipy.integrate import dblquad
vs = lambda s: th + (v0 - th) * math.exp(-kap * s)
R = dblquad(lambda u, s: vs(s) * math.exp(-kap * (u - s)), 0, TT, lambda s: s, lambda s: TT, epsabs=1e-13)[0]
# BS in total variance w and log-forward x: C(x, w); d2C/dx dw computed by FD on bs_call with w = vbar*T
F = S * math.exp((rr - qq) * TT)
def Cxw(x, w):
    sig = math.sqrt(w / TT)
    return float(bs_call(math.exp(x) * math.exp(-(rr - qq) * TT), 110.0, TT, rr, qq, sig))
x0, w0_ = math.log(F), vbar * TT
hx, hw = 1e-4, 1e-6
Cxw_mixed = (Cxw(x0 + hx, w0_ + hw) - Cxw(x0 - hx, w0_ + hw) - Cxw(x0 + hx, w0_ - hw) + Cxw(x0 - hx, w0_ - hw)) / (4 * hx * hw)
Cw = (Cxw(x0, w0_ + hw) - Cxw(x0, w0_ - hw)) / (2 * hw)
# first-order expansion: C ~ BS + rho*xi*R*(d2C/dxdw - dC/dw)   (Benhamou-Gobet-Miri 2010, x = ln F at u-level)
print(f"small-vol-of-vol first-order: rho*R*(C_xw - C_w) = {rho * R * (Cxw_mixed - Cw):.10f}  (R={R:.10f})")
