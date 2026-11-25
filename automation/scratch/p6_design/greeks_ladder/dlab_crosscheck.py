"""Read-only measurement: dlab.greeks.bsm + units on the Helvia grid vs the oracle (labelled dlab)."""
import numpy as np
import bsm_oracle as O
from dlab.greeks import bsm, units
S = np.linspace(7200, 7800, 241)
sess = np.geomspace(1, 60, 120)
SS, NS = np.meshgrid(S, sess, indexing="ij")
tau = NS / 252.0
g = bsm.greeks(SS, 7500.0, tau, 0.0, 0.18, 0.0, "call", order=2)
cs = units.ConventionSet(time_basis=252, futures_multiplier=50.0)
d = units.to_display(g, spot=SS, quantity=-1000.0, multiplier=100.0, conventions=cs)
print("dlab volga min $k", d["volga"].min() / 1000, " vanna_futures", d["vanna_futures"].min(), d["vanna_futures"].max(),
      " charm_futures@1", d["charm_futures"][:, 0].min(), d["charm_futures"][:, 0].max())
o = O.greeks(SS, 7500.0, tau, 0.0, 0.18, 0.0, 1)
for k in ("vanna", "volga", "charm", "gamma"):
    a = np.asarray(getattr(g, k)); b = o[k]
    print(k, "max rel diff dlab vs oracle", np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))
print("units:", d.unit("volga"), "|", d.unit("vanna_futures"), "|", d.unit("charm_futures"))
# tau_min cell and the R2 T = 0 cell
tmin = 1.0 / 525600.0
r1 = bsm.greeks(7500.0, 7500.0, tmin, 0.0, 0.18, 0.0, "call", order=3)
r0 = bsm.greeks(7500.0, 7500.0, 0.0, 0.0, 0.18, 0.0, "call", order=3)
print("dlab at tau_min: gamma", r1.gamma, "charm", r1.charm, "color", r1.color, "| at T=0: gamma", r0.gamma, "charm", r0.charm)
