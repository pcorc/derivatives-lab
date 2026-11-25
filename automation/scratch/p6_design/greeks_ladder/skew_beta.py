"""Sign of the 'skew under sticky-delta' spot-vol beta vs the leverage s<0 of GV spec §3.6."""
import numpy as np
S0, r, q, T = 745.38, 0.042, 0.0118, 1.0
atm, slope, floor = 0.16, 0.55, 0.09
def sig_K(K, S, rule):
    if rule == "sticky_strike":      # F frozen at S0
        F = S0*np.exp((r-q)*T)
    elif rule == "sticky_delta":     # smile moves with the forward: sigma depends on K/F(S)
        F = S*np.exp((r-q)*T)
    return np.maximum(atm - slope*np.log(K/F)*atm, floor)
h = 1e-4
for K in (0.9*S0, S0, 862.2231188):
    for rule in ("sticky_strike", "sticky_delta"):
        s = (sig_K(K, S0*np.exp(h), rule) - sig_K(K, S0*np.exp(-h), rule))/(2*h)
        print(f"K={K:.3f} {rule}: s = d sigma_K / d ln S = {s:+.6f}")
# the 'sticky local vol' rule of thumb d sigma_K/d ln S ~ d sigma/d ln K
print("d sigma / d ln K on the mock skew =", -slope*atm)
