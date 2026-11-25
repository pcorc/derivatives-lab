"""QuoteLadder goldens: PCHIP on call prices, exact convexity check, deep leg by parity,
plug solve off the ladder vs the exact BS-skew plug. numpy/scipy only (bsm_oracle)."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
import bsm_oracle as O

S0, r, q, T, m = 745.38, 0.042, 0.0118, 1.0, 0.9889
L = ref = S0
atm, slope, floor = 0.16, 0.55, 0.09
F = S0 * np.exp((r - q) * T)
DF, DQ = np.exp(-r * T), np.exp(-q * T)
print("F", repr(F))


def skew(K):
    return np.maximum(atm - slope * np.log(K / F) * atm, floor)


def C_bs(K):
    return O.bs(S0, K, T, r, skew(K), q, 1)


def P_bs(K):
    return O.bs(S0, K, T, r, skew(K), q, -1)


Kd, Ka, Kb = 0.01 * L, 1.00 * L, 0.90 * L
FI = S0 * DQ - Kd * DF
print("FI", repr(FI), "BS deep call", repr(float(C_bs(Kd))), "deep put", float(P_bs(Kd)))
fixed_bs = float(C_bs(Kd) + P_bs(Ka) - P_bs(Kb))
print("fixed (BS skew)", repr(fixed_bs))
budget = m * ref
g = lambda K: fixed_bs - float(C_bs(K)) - budget
plug_exact = brentq(g, 1.01 * L, 3 * L, xtol=1e-12)
print("exact skew plug", repr(plug_exact), "cap", repr(plug_exact / L - 1))


def exact_convexity(p):
    """min of the piecewise-linear second derivative over every interval endpoint (one-sided)."""
    c = p.c  # shape (4, n-1): c0 x^3 + c1 x^2 + c2 x + c3 on [x_i, x_{i+1}] local coords
    h = np.diff(p.x)
    left = 2 * c[1]
    right = 6 * c[0] * h + 2 * c[1]
    return np.minimum(left, right), left, right


def ladder(ratios):
    K = ratios * L
    C = C_bs(K)
    return K, C


def node_checks(K, C):
    s = np.diff(C) / np.diff(K)
    mono = s.max()  # must be <= 0
    slope_lo = (s + DF).min()  # must be >= 0
    conv = np.diff(s).min()  # must be >= 0 (divided-difference slopes increasing)
    lower = (C - np.maximum(S0 * DQ - K * DF, 0)).min()
    upper = (S0 * DQ - C).min()
    return dict(max_slope=mono, min_slope_plus_DF=slope_lo, min_slope_increment=conv,
                min_lower_gap=lower, min_upper_gap=upper)


for step in (0.10, 0.05, 0.025, 0.0125):
    ratios = np.round(np.arange(0.70, 1.50 + 1e-9, step), 10)
    K, C = ladder(ratios)
    p = PchipInterpolator(K, C, extrapolate=False)
    mn, lft, rgt = exact_convexity(p)
    # dense check too
    Kd_grid = np.linspace(K[0], K[-1], 20001)
    d2 = p.derivative(2)(Kd_grid)
    nc = node_checks(K, C)
    # plug off the ladder at the quote state (deep leg = FI; puts by parity from the ladder)
    Pl = lambda k: float(p(k)) - S0 * DQ + k * DF
    fixed_l = FI + Pl(Ka) - Pl(Kb)
    gl = lambda k: fixed_l - float(p(k)) - budget
    plug_l = brentq(gl, 1.01 * L, K[-1], xtol=1e-12)
    dcap_bp = (plug_l - plug_exact) / L * 1e4
    # max abs interpolation error on [1.01L, 1.4L]
    kk = np.linspace(1.01 * L, min(1.4 * L, K[-1]), 4001)
    err = np.max(np.abs(p(kk) - C_bs(kk)))
    print(f"step {step}: n={K.size} nodes_ok={nc['max_slope'] < 0 and nc['min_slope_increment'] > 0} "
          f"min f''(exact) {mn.min():+.4e} at interval {np.argmin(mn)} (K {K[np.argmin(mn)]:.4f}) "
          f"dense min {d2.min():+.4e}; fixed_l {fixed_l:.10f} (bs {fixed_bs:.10f}) plug {plug_l:.6f} "
          f"cap {plug_l / L - 1:.9f} dcap {dcap_bp:+.4f} bp; max|C_pchip-C_bs| on plug zone {err:.3e}")
    if step == 0.05:
        print("   node checks", {k: float(v) for k, v in nc.items()})
        print("   nodes K", K.tolist())
        print("   nodes C", C.tolist())
        neg = np.flatnonzero(mn < 0)
        print("   negative-curvature intervals:", [(float(K[i]), float(K[i + 1]), float(lft[i]), float(rgt[i])) for i in neg])
