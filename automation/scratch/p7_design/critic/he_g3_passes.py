"""Critic probe: how many CF evaluations does ONE adaptive solve make? (HE-G3 asserts exactly 'one
pass per (T, parameter set)'.) Counts _log_cf_x and _integrals calls inside heston.price (read-only
monkeypatch in this process only)."""
import numpy as np
from dlab.models import heston as dh
cnt = {"_log_cf_x": 0, "_integrals": 0}
orig_cf, orig_int = dh._log_cf_x, dh._integrals
def cf(*a, **k):
    cnt["_log_cf_x"] += 1; return orig_cf(*a, **k)
def integ(*a, **k):
    cnt["_integrals"] += 1; return orig_int(*a, **k)
dh._log_cf_x, dh._integrals = cf, integ
p = dict(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
for T in (1/365, 0.25, 1.0, 5.0):
    for greeks in (False, True):
        for k in cnt: cnt[k] = 0
        res = dh.price(100.0, np.linspace(60, 140, 50), T, 0.03, 0.01, "call", **p, greeks=greeks)
        print("T %.4g greeks %-5s: _integrals calls %3d  _log_cf_x calls %3d  n_refinements %d" % (
            T, greeks, cnt["_integrals"], cnt["_log_cf_x"], res.diagnostics["n_refinements"]))
