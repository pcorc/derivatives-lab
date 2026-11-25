"""G2: four-way vega goldens.
(a) xi = 0 closed forms: V = BS(sigma_bar), vbar = E[Int v]/tau.
(b) exact time-scaling invariance V(tau, r, q; kappa, theta, xi, rho, v0) = V(c tau, r/c, q/c; kappa/c, theta/c, xi/c, rho, v0/c)
    => Euler identity  -tau * Theta = r*Rho + q*Eps + kappa*dkappa + theta*dtheta + xi*dxi + v0*dv0   (Theta = dV/dt).
(c) FD four-way vega at xi > 0 from the independent pricer; dlab extras compared (read-only).
"""
import math
import numpy as np
from hlib import heston_call_gl, bs_call, bs_vega, int_var

S, K, T, r, q = 100.0, 110.0, 1.0, 0.03, 0.0
kap, th, v0, rho = 1.5, 0.05, 0.03, -0.6

# ---------------- (a) xi = 0 closed forms
vbar = int_var(kap, th, v0, T) / T
sb = math.sqrt(vbar)
w0 = -math.expm1(-kap * T) / (kap * T)
vega_bs = bs_vega(S, K, T, r, q, sb)
dVdvbar = vega_bs / (2 * sb)
dw0dk = (kap * T * T * math.exp(-kap * T) - T * (1 - math.exp(-kap * T))) / (kap * T) ** 2
gold = dict(price=float(bs_call(S, K, T, r, q, sb)), vbar=vbar, sigma_bar=sb, w0=w0,
            dv0=dVdvbar * w0, dtheta=dVdvbar * (1 - w0), parallel_var=dVdvbar,
            vega_sqrt_v0=2 * math.sqrt(v0) * dVdvbar * w0, d_sqrt_theta=2 * math.sqrt(th) * dVdvbar * (1 - w0),
            parallel_vol=2 * math.sqrt(v0) * dVdvbar * w0 + 2 * math.sqrt(th) * dVdvbar * (1 - w0),
            dkappa=dVdvbar * (v0 - th) * dw0dk, drho=0.0)
print("(a) xi=0 closed forms, S=100 K=110 T=1 r=.03 q=0 kappa=1.5 theta=.05 v0=.03 (rho irrelevant):")
for k_, v in gold.items():
    print(f"    {k_:14s} {v:.12f}")

# dlab read-only comparison
try:
    from dlab.models import heston as H
    res = H.price(S, K, T, r, q, "call", kappa=kap, theta=th, xi=0.0, rho=rho, v0=v0, greeks=True)
    g = res.greeks
    print("    dlab xi=0: price %.12f vega %.12f dv0 %.12f dtheta %.12f dkappa %.12f drho %.3e dxi %.6e"
          % (res.price, g.vega, g.extras["dv0"], g.extras["dtheta"], g.extras["dkappa"], g.extras["drho"],
             g.extras["dxi"]))
    print("    rel err dv0 %.2e dtheta %.2e vega %.2e dkappa %.2e" % (
        g.extras["dv0"] / gold["dv0"] - 1, g.extras["dtheta"] / gold["dtheta"] - 1, g.vega / gold["vega_sqrt_v0"] - 1,
        g.extras["dkappa"] / gold["dkappa"] - 1))
except Exception as e:  # pragma: no cover
    print("dlab compare failed:", e)

# ---------------- (b) time-scaling invariance with the independent pricer
P = dict(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
S2, K2, T2, r2, q2 = 100.0, np.array([80.0, 100.0, 120.0]), 0.75, 0.04, 0.015
base = heston_call_gl(S2, K2, T2, r2, q2, **P)
for c in (0.25, 3.0, 12.0):
    Ps = dict(kappa=P["kappa"] / c, theta=P["theta"] / c, xi=P["xi"] / c, rho=P["rho"], v0=P["v0"] / c)
    sc = heston_call_gl(S2, K2, c * T2, r2 / c, q2 / c, **Ps, U=400.0 * math.sqrt(c), n_panels=1200)
    print(f"(b) scaling c={c:5}: max |V_scaled - V| = {np.max(np.abs(sc - base)):.2e}   (V = {base})")

# ---------------- (c) FD four-way vega at xi > 0 + Euler identity
def V(**kw):
    a = dict(S=S2, K=K2, T=T2, r=r2, q=q2, **P); a.update(kw)
    return heston_call_gl(a["S"], a["K"], a["T"], a["r"], a["q"], a["kappa"], a["theta"], a["xi"], a["rho"], a["v0"])

def cd(name, x, h):
    return (V(**{name: x + h}) - V(**{name: x - h})) / (2 * h)

d = dict(dv0=cd("v0", P["v0"], 1e-5), dtheta=cd("theta", P["theta"], 1e-5), dxi=cd("xi", P["xi"], 1e-5),
         drho=cd("rho", P["rho"], 1e-5), dkappa=cd("kappa", P["kappa"], 1e-5),
         rho_r=cd("r", r2, 1e-5), eps_q=cd("q", q2, 1e-5), Theta=-cd("T", T2, 1e-5))
print("(c) FD (h=1e-5) at S=100 K=[80,100,120] T=.75 r=.04 q=.015 kappa=2 theta=.04 xi=.5 rho=-.7 v0=.03:")
for k_, v in d.items():
    print(f"    {k_:8s} {v}")
d["vega_sqrt_v0"] = 2 * math.sqrt(P["v0"]) * d["dv0"]
d["parallel_var"] = d["dv0"] + d["dtheta"]
d["parallel_vol"] = 2 * math.sqrt(P["v0"]) * d["dv0"] + 2 * math.sqrt(P["theta"]) * d["dtheta"]
for k_ in ("vega_sqrt_v0", "parallel_var", "parallel_vol"):
    print(f"    {k_:12s} {d[k_]}")
lhs = -T2 * d["Theta"]
rhs = r2 * d["rho_r"] + q2 * d["eps_q"] + P["kappa"] * d["dkappa"] + P["theta"] * d["dtheta"] + P["xi"] * d["dxi"] \
    + P["v0"] * d["dv0"]
print("    Euler identity: -tau*Theta =", lhs, " rhs =", rhs, " max diff", np.max(np.abs(lhs - rhs)))

try:
    res = H.price(S2, K2, T2, r2, q2, "call", greeks=True, **P)
    g = res.greeks
    print("    dlab extras:", {k_: np.asarray(v) for k_, v in g.extras.items()})
    print("    dlab vega", np.asarray(g.vega), " theta", np.asarray(g.theta), " rho", np.asarray(g.rho))
    for k_ in ("dv0", "dtheta", "dxi", "drho", "dkappa"):
        print(f"    dlab-{k_} minus FD: {np.max(np.abs(np.asarray(g.extras[k_]) - d[k_])):.2e}")
    # Euler identity with dlab Greeks (epsilon via my FD since dlab has none)
    lhs_d = -T2 * np.asarray(g.theta)
    rhs_d = (r2 * np.asarray(g.rho) + q2 * d["eps_q"] + P["kappa"] * np.asarray(g.extras["dkappa"])
             + P["theta"] * np.asarray(g.extras["dtheta"]) + P["xi"] * np.asarray(g.extras["dxi"])
             + P["v0"] * np.asarray(g.extras["dv0"]))
    print("    dlab Euler identity residual:", lhs_d - rhs_d)
    print("    dlab vega - 2 sqrt(v0) dv0:", np.asarray(g.vega) - 2 * math.sqrt(P["v0"]) * np.asarray(g.extras["dv0"]))
except Exception as e:  # pragma: no cover
    print("dlab compare failed:", e)
