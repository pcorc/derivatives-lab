"""G07: forecast -> total variance -> BSM bridge and VRP on matched total variance (ERRATA GV-15, HP-21).
numpy/scipy only: own BSM, own session count (numpy busday_count), own CBOE strip for a flat-BS MFIV."""
import numpy as np
from scipy.stats import norm


def bsm_call(S, K, T, r, q, sig):
    d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    return S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def sessions(start, end, holidays=()):
    one = np.timedelta64(1, "D")
    s, e = np.datetime64(start, "D"), np.datetime64(end, "D")
    return int(np.busday_count(s + one, e + one, holidays=list(holidays)))   # (start, end]


A = 252.0
print("=== GV-15: spec bridge sigma^2 = (A/n) sum E sigma^2 priced with calendar tau ===")
print("total-variance ratio delivered/true = A * tau_cal / n")
cases = [
    ("30 cal days, 21 sessions", "2026-11-02", "2026-12-02", ()),
    ("Fri -> Mon (weekend)", "2026-11-20", "2026-11-23", ()),
    ("Wed -> Fri over Thanksgiving 2026-11-26", "2026-11-25", "2026-11-27", ("2026-11-26",)),
    ("Thu -> Fri (1 session, 1 day)", "2026-11-19", "2026-11-20", ()),
    ("2026-11-24 -> 2026-12-24 with Thanksgiving", "2026-11-24", "2026-12-24", ("2026-11-26",)),
    ("1 calendar year 2026-11-24 -> 2027-11-24 (US NYSE 2027 holidays: 9)", "2026-11-24", "2027-11-24",
     ("2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26", "2027-05-31",
      "2027-06-18", "2027-07-05", "2027-09-06")),
]
v_d = 0.18**2 / A            # constant per-session variance 1.2857e-4 (18% on the 252 basis)
for name, s, e, hol in cases:
    n = sessions(s, e, hol)
    tau = (np.datetime64(e) - np.datetime64(s)).astype(int) / 365.0
    TV = n * v_d
    sig_spec = np.sqrt(A / n * TV)                 # = 0.18
    sig_match = np.sqrt(TV / tau)
    print(f"{name}: n={n} tau={tau:.6f} ratio A*tau/n = {A*tau/n:.6f}; sigma spec {sig_spec:.6f} vs matched {sig_match:.6f}")
    if n > 0:
        c_spec = bsm_call(100, 100, tau, 0.04, 0.01, sig_spec)
        c_match = bsm_call(100, 100, tau, 0.04, 0.01, sig_match)
        print(f"   ATM call S=K=100 r=4% q=1%: spec {c_spec:.6f}  matched {c_match:.6f}  diff {c_spec - c_match:+.6f}")
print("GV-15 '365/252' factor (sessions passed as calendar days, tau = n/365):", 365 / 252, " inverse", 252 / 365)

print("\n=== VRP on matched total variance (HP-21) with MFIV = 0.04 (20% vol, ACT/365F) ===")
mfiv = 0.04
for name, s, e, hol in cases[:2] + cases[4:5]:
    n = sessions(s, e, hol)
    tau = (np.datetime64(e) - np.datetime64(s)).astype(int) / 365.0
    TV = n * v_d
    vrp_total = mfiv * tau - TV
    vrp_ann = mfiv - TV / tau
    vrp_spec = mfiv - A / n * TV
    print(f"{name}: n={n} tau={tau:.6f}: VRP_total {vrp_total:.8e}  VRP annualized (ACT/365F) {vrp_ann:.8f}"
          f"  spec mixed-basis {vrp_spec:.8f}  (spec/true - 1 = {vrp_spec/vrp_ann - 1:+.4%})")
    print(f"   vol points: 100(sqrt(Q) - sqrt(P/tau)) = {100*(np.sqrt(mfiv) - np.sqrt(TV/tau)):.6f}")

print("\n=== GARCH bridge numbers: (w,a,b) = (1e-6,.08,.90), sigma2_{t+1} = 2 sigma_bar^2 ===")
w, a, b = 1e-6, 0.08, 0.90
P = a + b
vbar = w / (1 - P)
s1 = 2 * vbar
for n, tau in ((21, 30 / 365), (63, 91 / 365), (252, 1.0)):
    TV = n * vbar + (s1 - vbar) * (1 - P**n) / (1 - P)
    print(f"n={n} tau={tau:.6f}: TV {TV:.10e}  sigma_match {np.sqrt(TV/tau):.10f}  spec sqrt(A/n TV) {np.sqrt(A/n*TV):.10f}"
          f"  long-run sqrt(A vbar) {np.sqrt(A*vbar):.10f}")
print("EWMA bridge: flat path => sigma_match = sqrt(n s_next / tau); with n/tau = A it equals sqrt(A s_next)")


# ---- own CBOE strip on a flat-BS chain (independent of dlab.measures) for an end-to-end VRP fixture
def cboe_strip(K, C, P, T, F, DF):
    K = np.asarray(K, float)
    k0i = np.searchsorted(K, F, side="right") - 1
    K0 = K[k0i]
    Q = np.where(K < K0, P, C)
    Q[k0i] = 0.5 * (C[k0i] + P[k0i])
    dK = np.empty_like(K)
    dK[1:-1] = (K[2:] - K[:-2]) / 2
    dK[0] = K[1] - K[0]
    dK[-1] = K[-1] - K[-2]
    return np.sum(2 / T * dK * Q / (K**2 * DF)) - (F / K0 - 1) ** 2 / T


S, r, q, sig, T = 100.0, 0.04, 0.01, 0.20, 30 / 365
F, DF = S * np.exp((r - q) * T), np.exp(-r * T)
for dk in (1.0, 0.5, 0.25):
    K = np.arange(50.0, 200.0 + 1e-9, dk)
    C = bsm_call(S, K, T, r, q, sig)
    Pp = C - DF * (F - K)
    print(f"flat BS 20%, T=30/365, K=[50,200] dK={dk}: MFIV strip {cboe_strip(K, C, Pp, T, F, DF):.10f}"
          f" (sigma^2 = {sig**2})")
