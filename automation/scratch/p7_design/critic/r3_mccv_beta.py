"""Round-3 critic: seed spread of the CV-G2 regression betas (independent per-path loop, numpy only)."""
import numpy as np
from scipy.special import ndtr

S0, K, T, r, q, s = 100.0, 100.0, 1.0, 0.08, 0.03, 0.25
b = r - q


def greeks(tau, S, right):
    d1 = (np.log(S / K) + (b + 0.5 * s * s) * tau) / (s * np.sqrt(tau))
    D = np.exp(-q * tau) * (ndtr(d1) if right == "c" else ndtr(d1) - 1)
    G = np.exp(-q * tau) * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S * s * np.sqrt(tau))
    return D, G


def run(N, M, seed):
    rng = np.random.default_rng(seed)
    dt = T / N
    Z = rng.standard_normal((M, N))
    S = np.empty((M, N + 1)); S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum((b - 0.5 * s * s) * dt + s * np.sqrt(dt) * Z, axis=1))
    out = {}
    for right in ("c", "p"):
        pay = np.maximum(S[:, -1] - K, 0) if right == "c" else np.maximum(K - S[:, -1], 0)
        cv1 = np.zeros(M); cv2 = np.zeros(M)
        for i in range(N):
            D, G = greeks(T - i * dt, S[:, i], right)
            f = np.exp(r * (T - (i + 1) * dt)); dS = S[:, i + 1] - S[:, i]
            cv1 += D * (S[:, i + 1] - S[:, i] * np.exp(b * dt)) * f
            cv2 += G * (dS * dS - S[:, i] ** 2 * (np.exp((2 * b + s * s) * dt) - 2 * np.exp(b * dt) + 1)) * f
        b1 = np.cov(pay, cv1)[0, 1] / cv1.var(ddof=1)
        X = np.column_stack([cv1 - cv1.mean(), cv2 - cv2.mean()])
        bb = np.linalg.lstsq(X, pay - pay.mean(), rcond=None)[0]
        out[right] = (b1, bb[0], bb[1])
    return out


for M in (50_000, 200_000):
    for N in (4, 12, 52):
        res = [run(N, M, seed) for seed in (101, 202, 303, 404)]
        for right in ("c", "p"):
            arr = np.array([x[right] for x in res])
            print(f"M {M} N {N} {right}: b1 {np.round(arr[:,0],5)} (sd {arr[:,0].std(ddof=1):.5f}); "
                  f"(b1,b2) {np.round(arr[:,1],4)} / {np.round(arr[:,2],4)} (sd {arr[:,1].std(ddof=1):.4f}, {arr[:,2].std(ddof=1):.4f})")
