"""Package surface cells: Ticket-A mock structure (skew plug), sticky-strike leg IVs, aggregated
N x Greek and display values by hand (the formulas of greeks.units). numpy/scipy only."""
import numpy as np
import bsm_oracle as O

S0, r, q, T, m = 745.38, 0.042, 0.0118, 1.0, 0.9889
L = S0
atm, slope, floor = 0.16, 0.55, 0.09
F = S0 * np.exp((r - q) * T)
skew = lambda K: np.maximum(atm - slope * np.log(K / F) * atm, floor)
plug = 862.2231188134668
K = np.array([0.01 * L, L, 0.9 * L, plug])
cp = np.array([1, -1, -1, 1])
side = np.array([1, 1, -1, -1])
sig = skew(K)
print("leg sigmas", sig.tolist())
contracts, M = 15997, 100


def package(Sx, Tx):
    g = O.greeks(Sx, K, Tx, r, sig, q, cp)
    return {k: float(np.sum(side * g[k])) for k in ("price", "delta", "gamma", "vega", "theta", "vanna", "volga", "charm")}


p0 = package(S0, T)
print("inception per share", {k: round(v, 9) for k, v in p0.items()})
Nunits = contracts * M
print("dollar: delta_dollars", Nunits * p0["delta"] * S0, " gamma_pnl_1pct", Nunits * 0.5 * p0["gamma"] * (0.01 * S0) ** 2,
      " vega/vp", Nunits * p0["vega"] * 0.01, " theta/day", Nunits * p0["theta"] / 365)
# surface cells (sticky-strike: leg sigmas frozen)
for Sx, Tx in ((0.9 * S0, 0.5), (1.1 * S0, 0.5), (S0, 0.25), (S0, 1.0 / 365)):
    pk = package(Sx, Tx)
    print(f"cell S={Sx:.3f} T={Tx:.6f}: per share", {k: round(v, 9) for k, v in pk.items()})
    print("   display (N=contracts*M, default ConventionSet): delta_dollars", Nunits * pk["delta"] * Sx,
          " gamma_pnl_1pct", Nunits * 0.5 * pk["gamma"] * (0.01 * Sx) ** 2, " vega", Nunits * pk["vega"] * 0.01,
          " theta/day", Nunits * pk["theta"] / 365, " vanna/vp", Nunits * pk["vanna"] * 0.01,
          " volga", Nunits * pk["volga"] * 1e-4, " charm/day", Nunits * pk["charm"] / 365)
# GV-04 (c): for the package, vega != Gamma S^2 sigma tau, so R(tau) is not strike-independent
pk = package(S0, 0.5)
for s_atm in (0.16,):
    print("package vega", pk["vega"], " Gamma S^2 sigma_atm tau", pk["gamma"] * S0 ** 2 * 0.16 * 0.5)
