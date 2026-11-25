"""Cost of RF5 kernels 'cached per (H, Delta, K_used)' inside an expanding-window backtest (window 500,
horizons 1..20): K_used grows 500..1000 over the first 500 origins -> one betainc vector per (origin, j)."""
import time, numpy as np, scipy
from scipy.special import betainc
print("scipy", scipy.__version__)
H = 0.14
t0 = time.perf_counter()
n = 0
for K_used in range(500, 1001):
    for D in range(1, 21):
        k = np.arange(K_used + 1)
        Wc = betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + k / D))
        w = (Wc[:-1] - Wc[1:]); w /= w.sum(); n += 1
el = time.perf_counter() - t0
print(f"{n} kernel builds (K_used 500..1000 x 20 horizons): {el:.2f}s ({1e3*el/n:.3f} ms each)")
t0 = time.perf_counter()
full = {}
for D in range(1, 21):
    k = np.arange(1001); Wc = betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + k / D)); full[D] = Wc[:-1] - Wc[1:]
for K_used in range(500, 1001):
    for D in range(1, 21):
        w = full[D][:K_used]; w = w / w.sum()
print(f"prefix-renormalized alternative: {time.perf_counter()-t0:.3f}s")
