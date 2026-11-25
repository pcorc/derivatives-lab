"""Read-only probe: dlab.vol.implied_vol on independent law prices (measures existing behaviour only)."""
import math, sys
import numpy as np
sys.path.insert(0, r"<repo>\src")
from dlab.vol import implied_vol
from dlab.core.result import validate_measure
from d3_pricing import laplace_price, Mixture, law_price
S, T, r, q, sig = 100.0, 0.5, 0.03, 0.01, 0.2
F = S * math.exp((r - q) * T)
ks = np.array([-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
K = F * np.exp(ks)
right = np.where(ks >= 0, "call", "put")
p = np.array([laplace_price(S, k_, T, r, sig, q, rt) for k_, rt in zip(K, right)])
iv, info = implied_vol(p, S, K, T, r, q, right, return_info=True)
print("laplace IV via dlab:", np.round(iv, 12), info["code"])
one = implied_vol(p[:1], S, K[:1], T, r, q, right[:1])
print("one-element array input ->", type(one).__name__, "(R1 would be ndarray shape (1,))")
for lab in ("Q-model:law:laplace", "Q-model:law:t_trunc", "Q-model:laplace"):
    print(lab, "->", validate_measure(lab))
# deep OTM Laplace call: price tiny but exact closed form
for k in (1.5, 2.5, 4.0):
    Kd = F * math.exp(k)
    pd = laplace_price(S, Kd, T, r, sig, q)
    print(f"k={k}: laplace call={pd:.6e}, IV={implied_vol(pd, S, Kd, T, r, q, 'call', return_info=True)}")
