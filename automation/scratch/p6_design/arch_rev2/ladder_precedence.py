"""Architect rev 2: does every DO-28 mock ladder that breaches the PCHIP slope bound also breach convexity?
And a constructed convex ladder that breaches slope only. numpy/scipy only (no dlab)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.stats import norm
from scipy.special import ndtri
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
L = S0; F = S0*np.exp((r-q)*T); DF = np.exp(-r*T)
def bs(S, K, T, r, sig, q):
    d1 = (np.log(S/K) + (r-q+0.5*sig**2)*T)/(sig*np.sqrt(T)); d2 = d1 - sig*np.sqrt(T)
    return S*np.exp(-q*T)*norm.cdf(d1) - K*np.exp(-r*T)*norm.cdf(d2)
skew = lambda K: np.maximum(0.16 - 0.55*np.log(K/F)*0.16, 0.09)
def check(K, C, S):
    p = PchipInterpolator(K, C); m = p.derivative()(K); h = np.diff(K); d = np.diff(C)/h
    f2l = (6*d - 4*m[:-1] - 2*m[1:])/h; f2r = (-6*d + 2*m[:-1] + 4*m[1:])/h
    f2h2 = np.minimum(f2l, f2r)*h**2
    # f' quadratic on each interval: ends and vertex
    fpmin = []
    for i in range(len(h)):
        xs = np.linspace(K[i], K[i+1], 2001); fpmin.append(p.derivative()(xs).min())
    fpmin = np.array(fpmin)
    tol = 1e-6*S
    slope_bad = (fpmin + DF) < -tol/h
    conv_bad = f2h2 < -tol
    return slope_bad, conv_bad, fpmin + DF, f2h2, m
for lo, step in ((0.6, 0.1), (0.4, 0.2), (0.5, 0.1), (0.7, 0.1)):
    K = np.round(np.arange(lo, 1.5 + 1e-9, step), 10)*L; C = bs(S0, K, T, r, skew(K), q)
    sb, cb, ex, f2h2, m = check(K, C, S0)
    print(f"lo {lo} step {step}: slope breach intervals {np.flatnonzero(sb)} (min excess {ex.min():+.6e}); "
          f"convexity breach intervals {np.flatnonzero(cb)} (min f''h2 {f2h2.min():+.4f} at interval {f2h2.argmin()}, K {K[f2h2.argmin()]:.3f}); m0 {m[0]:.6f}")
only_slope = 0; total = 0
for lo in np.arange(0.3, 0.7001, 0.05):
    for step in (0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.2):
        K = np.round(np.arange(lo, 1.5 + 1e-9, step), 10)*L
        if K.size < 3: continue
        C = bs(S0, K, T, r, skew(K), q)
        sb, cb, *_ = check(K, C, S0)
        if sb.any():
            total += 1
            if not cb.any(): only_slope += 1
print("scan lo 0.3..0.7, step 0.025..0.2: slope-breaching ladders", total, "of which slope-only", only_slope)
# constructed convex ladder
K = np.array([100., 200., 300.]); C = np.array([300., 205., 175.]); S = 380.0; qq = 0.0
DFc = np.exp(-r*T)
p = PchipInterpolator(K, C); m = p.derivative()(K); h = np.diff(K); d = np.diff(C)/h
f2 = np.concatenate([(6*d - 4*m[:-1] - 2*m[1:])/h, (-6*d + 2*m[:-1] + 4*m[1:])/h])
print("constructed: m", m, "min f''", f2.min(), "secants", d, "-DF", -DFc)
print("node bounds: lower", S*np.exp(-qq*T) - K*DFc, "<= C", C, "<= upper", S*np.exp(-qq*T))
print("slope excess at m0", m[0] + DFc)
