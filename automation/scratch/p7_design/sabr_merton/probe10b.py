import warnings; warnings.filterwarnings("ignore")
import numpy as np
from merton_ref import merton, iv
S, r, q = 100.0, 0.03, 0.01
th = [0.2, 1.0, 0.0, 0.3]; T = 0.1
F = S * np.exp((r - q) * T)
for xs in ([0.20, 0.25, 0.30], [-0.30, -0.25, -0.20], [-0.05, 0.0, 0.05]):
    v = []
    for x in xs:
        k = F * np.exp(x); rt = "put" if k < F else "call"
        p = merton(S, k, T, r, q, *th, rt, kmax=120)[0]
        v.append(iv(p, S, k, T, r, q, rt))
    print("x", xs, "IV", [f"{a:.10f}" for a in v], "second diff", f"{v[0]-2*v[1]+v[2]:+.3e}")
