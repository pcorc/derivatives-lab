"""Independent golden values for rates.box_spreads (numpy/scipy only; no dlab import).

Re-computes ERRATA HP-10 / HP-29 numbers, the leg-assembly rule of catalog HP.C14, a synthetic
round trip, curve building, convention conversion, and the American-box bias (own CRR).
"""
import math
import numpy as np
from scipy.stats import norm

np.set_printoptions(precision=12)


def bs(S, K, T, r, q, sig, right):
    d1 = (math.log(S / K) + (r - q + 0.5 * sig * sig) * T) / (sig * math.sqrt(T))
    d2 = d1 - sig * math.sqrt(T)
    if right == "call":
        return S * math.exp(-q * T) * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d2)
    return K * math.exp(-r * T) * norm.cdf(-d2) - S * math.exp(-q * T) * norm.cdf(-d1)


def r_cont(B, D, tau):
    return -math.log(B / D) / tau


print("=== 1. payoff identity (grid) ===")
K1, K2 = 90.0, 110.0
ST = np.linspace(0.0, 400.0, 400001)
pay = np.maximum(ST - K1, 0) - np.maximum(ST - K2, 0) - np.maximum(K1 - ST, 0) + np.maximum(K2 - ST, 0)
print("max |payoff - D| =", np.max(np.abs(pay - (K2 - K1))))

print("=== 2. HP-10 two-sided example: D 20, tau 0.5, bid 19.50 ask 19.52 ===")
rb = r_cont(19.50, 20.0, 0.5)
rl = r_cont(19.52, 20.0, 0.5)
print(f"borrow (from bid) = {rb:.10f}   lend (from ask) = {rl:.10f}   spread bp = {(rb-rl)*1e4:.4f}")
print(f"simple ACT/360 days=182.5: borrow {(20/19.50-1)*360/182.5:.10f} lend {(20/19.52-1)*360/182.5:.10f}")

print("=== 3. HP-10 convention gaps at 5% continuous ===")
r = 0.05
for days in (30, 91, 182, 365, 730):
    tau = days / 365.0
    DF = math.exp(-r * tau)
    a360 = (1 / DF - 1) * 360.0 / days
    a365 = (1 / DF - 1) / tau
    bey = 2 * (DF ** (-1 / (2 * tau)) - 1)
    print(f"{days:4d}d  ACT/360 simple {a360:.8f} ({(a360-r)*1e4:+.3f}bp)  ACT/365 simple {(a365-r)*1e4:+.3f}bp"
          f"  BEY {bey:.8f} ({(bey-r)*1e4:+.3f}bp)  ACT360-BEY {(a360-bey)*1e4:+.3f}bp")
# one-day tau error on 30d
tau_true, tau_used = 30 / 365, 29 / 365
B = 20 * math.exp(-0.05 * tau_true)
print(f"one-day tau error (true 30d, used 29d): {(r_cont(B,20,tau_used)-0.05)*1e4:+.4f}bp;"
      f" (used 31d): {(r_cont(B,20,31/365)-0.05)*1e4:+.4f}bp")

print("=== 4. synthetic European BS chain round trip, leg assembly (HP.C14) ===")
S, r, q, sig, tau = 100.0, 0.045, 0.015, 0.20, 0.5
hs = 0.05  # half-spread per leg
C1, C2 = bs(S, K1, tau, r, q, sig, "call"), bs(S, K2, tau, r, q, sig, "call")
P1, P2 = bs(S, K1, tau, r, q, sig, "put"), bs(S, K2, tau, r, q, sig, "put")
D = K2 - K1
mid = C1 - C2 - P1 + P2
print(f"legs C1 {C1:.12f} C2 {C2:.12f} P1 {P1:.12f} P2 {P2:.12f}")
print(f"box mid {mid:.15f}  D e^-r tau {D*math.exp(-r*tau):.15f}  rel diff {(mid/(D*math.exp(-r*tau))-1):.3e}")
print(f"r_box(mid) {r_cont(mid,D,tau):.15f}  err {r_cont(mid,D,tau)-r:.3e}")
ask = (C1 + hs) - (C2 - hs) - (P1 - hs) + (P2 + hs)
bid = (C1 - hs) - (C2 + hs) - (P1 + hs) + (P2 - hs)
print(f"package ask {ask:.12f} bid {bid:.12f} (mid +/- {4*hs})")
print(f"lend (ask) {r_cont(ask,D,tau):.12f}  borrow (bid) {r_cont(bid,D,tau):.12f}  mid {r_cont(mid,D,tau):.12f}")
print(f"  lend-borrow width bp {(r_cont(bid,D,tau)-r_cont(ask,D,tau))*1e4:.6f}")
# q independence: same box with q = 0.05
mid_q = (bs(S, K1, tau, r, 0.05, sig, "call") - bs(S, K2, tau, r, 0.05, sig, "call")
         - bs(S, K1, tau, r, 0.05, sig, "put") + bs(S, K2, tau, r, 0.05, sig, "put"))
print(f"q=5% box mid {mid_q:.15f} (q-independent: diff {mid_q-mid:.2e})")

print("=== 5. HP-29 negative / zero rates: B >= D is a flag, not a rejection ===")
for Bx in (20.05, 20.0, 19.999):
    print(f"B {Bx}: r = {r_cont(Bx,20.0,0.5):+.10f}")
r_neg = -0.005
Bn = 20 * math.exp(-r_neg * 0.5)
print(f"r = -0.5% at tau .5 -> B = {Bn:.12f} > D; recovered {r_cont(Bn,20,0.5):+.15f}")

print("=== 6. multi-tenor curve building (log-linear DF pillars) ===")
taus = np.array([30, 91, 182, 365, 730]) / 365.0
z = np.array([0.0430, 0.0440, 0.0445, 0.0435, 0.0410])
Dbox = 25.0
B = Dbox * np.exp(-z * taus)
rb = -np.log(B / Dbox) / taus
print("box mids", B)
print("round-trip max |r_box - z|", np.max(np.abs(rb - z)))
# log-linear interpolation at 120d (between 91 and 182)
t = 120 / 365
x = np.r_[0.0, taus]
y = np.r_[0.0, np.log(B / Dbox)]
lp = np.interp(t, x, y)
print(f"interp zero at 120d = {-lp/t:.12f}; forward 91-182d = {-(y[3]-y[2])/(x[3]-x[2]):.12f}")
# theo deviation vs an ACT/360 simple SOFR-style curve point at 91d: 4.30% simple
s = 0.0430
zc = math.log1p(s * 91 / 360) * 365 / 91
print(f"ACT/360 simple 4.30% @91d -> continuous ACT/365F {zc:.12f}; Delta(box 4.40% - curve) = {(0.0440-zc)*1e4:+.4f}bp"
      f" (naive mixed-basis {(0.0440-s)*1e4:+.4f}bp)")

print("=== 7. QC sanity bound B <= D exp(-r_min tau) <=> r_box >= r_min ===")
for rmin in (-0.02, 0.0):
    print(f"r_min {rmin}: bound at D 20 tau .5 = {20*math.exp(-rmin*0.5):.12f}")

print("=== 8. American legs: early-exercise bias of a box (own CRR, 4000 steps) ===")


def crr(S, K, T, r, q, sig, right, n, american):
    dt = T / n
    u = math.exp(sig * math.sqrt(dt))
    d = 1 / u
    p = (math.exp((r - q) * dt) - d) / (u - d)
    disc = math.exp(-r * dt)
    j = np.arange(n + 1)
    s = S * u ** (n - 2 * j)
    w = 1.0 if right == "call" else -1.0
    v = np.maximum(w * (s - K), 0.0)
    for i in range(n - 1, -1, -1):
        v = disc * (p * v[:-1] + (1 - p) * v[1:])
        if american:
            s = S * u ** (i - 2 * np.arange(i + 1))
            v = np.maximum(v, w * (s - K))
    return v[0]


n = 4000
for (S, K1, K2, T, r, q, sig) in [(100, 90, 110, 1.0, 0.05, 0.02, 0.2),
                                 (100, 80, 120, 1.0, 0.05, 0.0, 0.2),
                                 (100, 50, 150, 2.0, 0.05, 0.0, 0.25)]:
    D = K2 - K1
    eu = (crr(S, K1, T, r, q, sig, "call", n, False) - crr(S, K2, T, r, q, sig, "call", n, False)
          - crr(S, K1, T, r, q, sig, "put", n, False) + crr(S, K2, T, r, q, sig, "put", n, False))
    am = (crr(S, K1, T, r, q, sig, "call", n, True) - crr(S, K2, T, r, q, sig, "call", n, True)
          - crr(S, K1, T, r, q, sig, "put", n, True) + crr(S, K2, T, r, q, sig, "put", n, True))
    print(f"S{S} K{K1}/{K2} T{T} r{r} q{q} s{sig}: Eu box {eu:.8f} (D e^-rT {D*math.exp(-r*T):.8f})"
          f" -> r {r_cont(eu,D,T):.8f};  Am-leg box {am:.8f} -> r {r_cont(am,D,T):.8f}"
          f"  bias {(r_cont(am,D,T)-r)*1e4:+.2f}bp")
