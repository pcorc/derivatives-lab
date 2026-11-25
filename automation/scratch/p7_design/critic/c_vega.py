import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import warnings, numpy as np
from math import exp, sqrt
warnings.simplefilter("ignore")
from c_heston import call, iv, bs_vega
P = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
S, T, r, q = 100.0, 0.75, 0.04, 0.015
Ks = [80.0, 100.0, 120.0]
def V(K, **kw):
    a = dict(S=S, T=T, r=r, q=q, **P); a.update(kw)
    return call(a["S"], K, a["T"], a["r"], a["q"], a["kappa"], a["theta"], a["xi"], a["rho"], a["v0"])
def cd(K, name, x, h):
    return (V(K, **{name: x + h}) - V(K, **{name: x - h})) / (2 * h)
out = {}
for K in Ks:
    v = V(K)
    d = dict(price=v, dv0=cd(K, "v0", P["v0"], 1e-4), dtheta=cd(K, "theta", P["theta"], 1e-4),
             dxi=cd(K, "xi", P["xi"], 1e-4), drho=cd(K, "rho", P["rho"], 1e-4),
             dkappa=cd(K, "kappa", P["kappa"], 1e-4), rho_r=cd(K, "r", r, 1e-4),
             eps=cd(K, "q", q, 1e-4), theta_t=-cd(K, "T", T, 1e-4))
    d["vega"] = 2 * sqrt(P["v0"]) * d["dv0"]
    d["parallel_var"] = d["dv0"] + d["dtheta"]
    d["parallel_vol"] = 2 * sqrt(P["v0"]) * d["dv0"] + 2 * sqrt(P["theta"]) * d["dtheta"]
    d["euler_lhs"] = -T * d["theta_t"]
    d["euler_rhs"] = r*d["rho_r"] + q*d["eps"] + P["kappa"]*d["dkappa"] + P["theta"]*d["dtheta"] + P["xi"]*d["dxi"] + P["v0"]*d["dv0"]
    d["rho_r+eps+tauV"] = d["rho_r"] + d["eps"] + T * v
    s = iv(v, S, K, T, r, q)
    d["model_iv"] = s; d["bs_vega"] = bs_vega(S, K, T, r, s, q)
    out[K] = d
for key in out[80.0]:
    print(f"{key:16s}", [f"{out[K][key]:.10f}" for K in Ks])
# time scaling identity
for c in (0.25, 3.0, 4.0, 12.0):
    vals = [call(S, K, c*T, r/c, q/c, P["kappa"]/c, P["theta"]/c, P["xi"]/c, P["rho"], P["v0"]/c) for K in Ks]
    print("scale c", c, [f"{vv:.10f}" for vv in vals])
