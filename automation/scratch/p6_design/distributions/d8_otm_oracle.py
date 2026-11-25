"""Accurate deep-OTM BS oracle (log_ndtr + expm1) and relative accuracy of the GL law pricer (both forms)."""
import math
import numpy as np
from scipy import optimize, special
from d6_gl import normal_law_prices
from d7_payoff_form import normal_law_otm

def bs_otm(S, K, T, r, sig, q):
    F = S * math.exp((r - q) * T); DF = math.exp(-r * T); s = sig * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * s * s) / s; d2 = d1 - s
    if K >= F:   # call = DF K N(d2) expm1(ln F + lnN(d1) - ln K - lnN(d2))
        return DF * K * math.exp(special.log_ndtr(d2)) * math.expm1(math.log(F / K) + special.log_ndtr(d1) - special.log_ndtr(d2))
    # put = DF F N(-d1) expm1(ln K + lnN(-d2) - ln F - lnN(-d1))
    return DF * F * math.exp(special.log_ndtr(-d1)) * math.expm1(math.log(K / F) + special.log_ndtr(-d2) - special.log_ndtr(-d1))

if __name__ == '__main__':
    S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
    F = S * math.exp((r - q) * T)
    K = np.linspace(30, 300, 541)
    ref = np.array([bs_otm(S, k_, T, r, sig, q) for k_ in K])
    otm_pay, call, _ = normal_law_otm(S, K, T, r, sig, q)
    c, p = normal_law_prices(S, K, T, r, sig, q)
    otm_diff = np.where(call, c, p)
    for floor in (1e-300, 1e-16, 1e-14, 1e-12, 1e-10):
        sel = ref >= floor * F
        print(f"OTM >= {floor:g} F ({sel.sum()}): payoff-form max rel {np.max(np.abs(otm_pay[sel]-ref[sel])/ref[sel]):.2e};"
              f" two-term max rel {np.max(np.abs(otm_diff[sel]-ref[sel])/ref[sel]):.2e}; min price {ref[sel].min():.2e}")
    
    def bs_any(K_, v):
        return bs_otm(S, K_, T, r, v, q)
    dev = 0.0; n = 0
    for pp, k_ in zip(otm_pay, K):
        if pp >= 1e-12 * F:
            f = lambda v: math.log(bs_any(k_, v)) - math.log(pp)
            dev = max(dev, abs(optimize.brentq(f, 0.05, 1.0, xtol=1e-17, rtol=1e-15, maxiter=500) - sig)); n += 1
    print(f"Normal-law smile max |IV - sigma| (payoff form, OTM >= 1e-12 F, n={n}): {dev:.2e}")
