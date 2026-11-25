"""G29: sup_t |X^alpha - X^0| at alpha 5e-4 / 5e-5 / 5e-6 (T 3500 daily steps, H .14, nu .3, X0 = m),
exact DH fGn shared by both schemes; ratio per decade across seeds (contract band [5, 12])."""
import numpy as np
from scipy import signal
def fgn(n, H, rng):
    k = np.arange(n + 1.0)
    g = 0.5 * (np.abs(k + 1) ** (2 * H) - 2 * k ** (2 * H) + np.abs(k - 1) ** (2 * H))
    c = np.concatenate([g, g[-2:0:-1]]); m = c.size
    lam = np.maximum(np.fft.fft(c).real, 0)
    z = rng.standard_normal((2, m))
    return np.fft.fft(np.sqrt(lam / m) * (z[0] + 1j * z[1])).real[:n]
H, nu, m0, T = 0.14, 0.3, -5.0, 3500
r1, r2 = [], []
ss = np.random.SeedSequence(20261122).spawn(40)
for child in ss:
    dW = fgn(T, H, np.random.default_rng(child))
    X0 = m0 + np.concatenate([[0.0], np.cumsum(nu * dW)])
    sups = []
    for a in (5e-4, 5e-5, 5e-6):
        x, _ = signal.lfilter([1.0], [1.0, -(1 - a)], nu * dW + a * m0, zi=[(1 - a) * m0])
        X = np.concatenate([[m0], x])
        sups.append(np.max(np.abs(X - X0)))
    r1.append(sups[0] / sups[1]); r2.append(sups[1] / sups[2])
r1, r2 = np.array(r1), np.array(r2)
print(f"decade 5e-4/5e-5: min {r1.min():.2f} median {np.median(r1):.2f} max {r1.max():.2f}; share outside [5,12]: {np.mean((r1 < 5) | (r1 > 12)):.2f}")
print(f"decade 5e-5/5e-6: min {r2.min():.2f} median {np.median(r2):.2f} max {r2.max():.2f}; share outside [5,12]: {np.mean((r2 < 5) | (r2 > 12)):.2f}")
