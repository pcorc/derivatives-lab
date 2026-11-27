"""Round-3 critic: seed spread of VRF_combined / VRF_delta+gamma (CV-G3) at M = 20k and 100k, ATM call, N 52."""
import numpy as np
from scipy.special import ndtr
S0, K, T, r, q, s, N = 100.0, 100.0, 1.0, 0.08, 0.03, 0.25, 52
b = r - q; dt = T / N


def paths(Z):
    S = np.empty((Z.shape[0], N + 1)); S[:, 0] = S0
    S[:, 1:] = S0 * np.exp(np.cumsum((b - 0.5 * s * s) * dt + s * np.sqrt(dt) * Z, axis=1))
    return S


def y_dg(S):
    pay = np.maximum(S[:, -1] - K, 0)
    cv1 = np.zeros(len(S)); cv2 = np.zeros(len(S))
    for i in range(N):
        tau = T - i * dt
        d1 = (np.log(S[:, i] / K) + (b + 0.5 * s * s) * tau) / (s * np.sqrt(tau))
        D = np.exp(-q * tau) * ndtr(d1)
        G = np.exp(-q * tau) * np.exp(-0.5 * d1 * d1) / np.sqrt(2 * np.pi) / (S[:, i] * s * np.sqrt(tau))
        f = np.exp(r * (T - (i + 1) * dt)); dS = S[:, i + 1] - S[:, i]
        cv1 += D * (S[:, i + 1] - S[:, i] * np.exp(b * dt)) * f
        cv2 += G * (dS * dS - S[:, i] ** 2 * (np.exp((2 * b + s * s) * dt) - 2 * np.exp(b * dt) + 1)) * f
    return np.exp(-r * T) * pay, np.exp(-r * T) * (pay - cv1 - 0.5 * cv2)


for M in (20_000, 100_000):
    ratios = []
    for seed in range(12):
        rng = np.random.default_rng(1000 + seed)
        c0, c1, c2 = rng.spawn(3)
        plain, dg = y_dg(paths(c0.standard_normal((M, N))))                 # plain + delta-gamma on one stream
        Zh = c1.standard_normal((M // 2, N))
        _, dga = y_dg(paths(np.vstack([Zh, -Zh])))                          # antithetic + delta-gamma
        se_plain = plain.std(ddof=1) / np.sqrt(M)
        se_dg = dg.std(ddof=1) / np.sqrt(M)
        pair = 0.5 * (dga[: M // 2] + dga[M // 2:])
        se_comb = pair.std(ddof=1) / np.sqrt(M // 2)
        ratios.append((se_plain / se_comb) ** 2 / (se_plain / se_dg) ** 2)
    ratios = np.array(ratios)
    print(f"M {M}: VRF_comb/VRF_dg mean {ratios.mean():.3f} sd {ratios.std(ddof=1):.3f} min {ratios.min():.3f} max {ratios.max():.3f}")
