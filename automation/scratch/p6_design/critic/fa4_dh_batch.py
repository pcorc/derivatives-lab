"""RF3 / G04: is Davies-Harte with z = rng.standard_normal((n_paths, 2, m)) bit-identical in its first
rows when n_paths changes (FFT over a batch axis may vectorize differently)?"""
import numpy as np
print("numpy", np.__version__)
def fgn_acov(k, H):
    k = np.abs(k).astype(float)
    return 0.5*(np.abs(k+1)**(2*H) - 2*k**(2*H) + np.abs(k-1)**(2*H))
def dh(n, H, n_paths, seed):
    g = fgn_acov(np.arange(n+1), H)
    c = np.concatenate([g, g[-2:0:-1]]); m = c.size
    lam = np.fft.fft(c).real
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, 2, m))
    w = np.sqrt(np.maximum(lam, 0)/m) * (z[:, 0] + 1j*z[:, 1])
    return np.fft.fft(w, axis=-1).real[:, :n]
for n in (100, 1000, 2000, 3500, 4096, 84000):
    a = dh(n, 0.14, 4, 0); b = dh(n, 0.14, 2, 0); c = dh(n, 0.14, 1, 0); d = dh(n, 0.14, 7, 0)
    print(n, "rows 0-1 (4 vs 2) bit-identical:", np.array_equal(a[:2], b), " row0 (4 vs 1):", np.array_equal(a[:1], c),
          " row0 (7 vs 1):", np.array_equal(d[:1], c), " max|diff| 4v2:", float(np.max(np.abs(a[:2]-b))))
