"""Critic probe: HE-G1 asks grid == loop of heston.price within 2e-12*(S e^-qT + K e^-rT). The grid
uses ONE node set per T group (u_max from min v0, panel width from max|k| over S x K). Proxy: the
same strike priced inside different strike vectors (different max|k| -> different node sets)."""
import numpy as np
from dlab.models import heston as dh
p = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
r, q = 0.03, 0.01
worst = 0.0
for T in (1/365, 7/365, 0.25, 1.0, 5.0):
    for S in (80.0, 100.0, 120.0):
        Kb = np.linspace(60, 140, 17)
        base = np.asarray(dh.price(S, Kb, T, r, q, "call", **p).price)
        wide = np.asarray(dh.price(S, np.r_[Kb, 0.2*S, 5*S], T, r, q, "call", **p).price)[:Kb.size]
        single = np.array([float(dh.price(S, k, T, r, q, "call", **p).price) for k in Kb])
        scale = S*np.exp(-q*T) + Kb*np.exp(-r*T)
        d1 = np.max(np.abs(base - single)/scale); d2 = np.max(np.abs(wide - single)/scale)
        worst = max(worst, d1, d2)
        if max(d1, d2) > 1e-13:
            print("T %.4g S %g: vec-vs-single %.1e  widened-vs-single %.1e (in units of scale)" % (T, S, d1, d2))
print("worst %.2e (contract tolerance 2e-12)" % worst)
