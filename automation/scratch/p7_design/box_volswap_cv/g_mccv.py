"""Independent re-measurement of ERRATA MS-05 and the SE ladder of catalog MS.C09 (numpy/scipy only).

GBM under Q, exact log steps, N equal rebalancing dates t_i = i T/N, b = r - q.
  cv1 = sum_i Delta_BS(t_i, S_i) [S_{i+1} - S_i e^{b dt}] e^{r(T - t_{i+1})}                  (E = 0)
  cv2 = sum_i Gamma_BS(t_i, S_i) [(S_{i+1} - S_i)^2 - S_i^2 (e^{(2b+s^2)dt} - 2 e^{b dt} + 1)] e^{r(T - t_{i+1})}  (E = 0)
Estimators (per path, time-0 dollars):
  plain      e^{-rT} payoff
  literal    e^{-rT} payoff - cv1                           (spec text, mixed units; MS-05)
  dcv        e^{-rT} (payoff - cv1)                         (beta 1)
  dcv_reg    e^{-rT} (payoff - b1 cv1), b1 in-sample
  dgcv       e^{-rT} (payoff - cv1 - cv2/2)                 (beta 1, 1/2)
  dgcv_reg   in-sample (b1, b2)
  antithetic variants: pair averages of the above (SE over M/2 pairs).
"""
import math
import sys
import numpy as np
from scipy.stats import norm
from scipy.special import ndtr


def bs(S, K, T, r, q, s, right):
    d1 = (math.log(S / K) + (r - q + 0.5 * s * s) * T) / (s * math.sqrt(T))
    d2 = d1 - s * math.sqrt(T)
    if right == "call":
        return S * math.exp(-q * T) * ndtr(d1) - K * math.exp(-r * T) * ndtr(d2)
    return K * math.exp(-r * T) * ndtr(-d2) - S * math.exp(-q * T) * ndtr(-d1)


def run(S0, K, T, r, q, sig, right, N, M, seed, antithetic=False):
    rng = np.random.default_rng(seed)
    dt = T / N
    b = r - q
    w = 1.0 if right == "call" else -1.0
    Mh = M // 2 if antithetic else M
    S = np.full(M, float(S0))
    cv1 = np.zeros(M)
    cv2 = np.zeros(M)
    m2 = math.exp((2 * b + sig * sig) * dt) - 2 * math.exp(b * dt) + 1.0
    for i in range(N):
        tau = T - i * dt
        Z = rng.standard_normal(Mh)
        if antithetic:
            Z = np.concatenate([Z, -Z])
        sq = sig * math.sqrt(tau)
        d1 = (np.log(S / K) + (b + 0.5 * sig * sig) * tau) / sq
        delta = math.exp(-q * tau) * (ndtr(d1) if w > 0 else ndtr(d1) - 1.0)
        gamma = math.exp(-q * tau) * norm.pdf(d1) / (S * sq)
        Sn = S * np.exp((b - 0.5 * sig * sig) * dt + sig * math.sqrt(dt) * Z)
        fv = math.exp(r * (T - (i + 1) * dt))
        cv1 += delta * (Sn - S * math.exp(b * dt)) * fv
        cv2 += gamma * ((Sn - S) ** 2 - S * S * m2) * fv
        S = Sn
    pay = np.maximum(w * (S - K), 0.0)
    D = math.exp(-r * T)
    est = {
        "plain": D * pay,
        "literal": D * pay - cv1,
        "dcv": D * (pay - cv1),
        "dgcv": D * (pay - cv1 - 0.5 * cv2),
    }
    # in-sample regressions
    X1 = np.column_stack([cv1])
    b1 = np.linalg.lstsq(np.column_stack([np.ones(M), cv1]), pay, rcond=None)[0][1]
    bb = np.linalg.lstsq(np.column_stack([np.ones(M), cv1, cv2]), pay, rcond=None)[0][1:]
    est["dcv_reg"] = D * (pay - b1 * cv1)
    est["dgcv_reg"] = D * (pay - bb[0] * cv1 - bb[1] * cv2)
    out = {}
    for kname, y in est.items():
        if antithetic:
            y = 0.5 * (y[:Mh] + y[Mh:])
        out[kname] = (y.mean(), y.std(ddof=1), y.std(ddof=1) / math.sqrt(len(y)))
    return out, b1, bb, (cv1.mean(), cv1.std(ddof=1) / math.sqrt(M)), (cv2.mean(), cv2.std(ddof=1) / math.sqrt(M))


if __name__ == "__main__":
    S0, K, T, r, q, sig = 100.0, 100.0, 1.0, 0.08, 0.03, 0.25
    M = 200_000
    print("=== MS-05 re-measurement: S=K=100, T 1, r .08, q .03, sigma .25, M 200k (per-path sd) ===")
    for right in ("call", "put"):
        ref = bs(S0, K, T, r, q, sig, right)
        print(f"--- {right}: BS {ref:.8f}")
        for N, seed in ((4, 11), (12, 12), (52, 13)):
            o, b1, bb, c1, c2 = run(S0, K, T, r, q, sig, right, N, M, seed)
            line = "  ".join(f"{k}: sd {v[1]:.4f} z {(v[0]-ref)/v[2]:+.2f}" for k, v in o.items())
            print(f" N {N:2d}: {line}")
            print(f"        beta1(reg dcv) {b1:.5f}; (b1, b2)(reg dgcv) ({bb[0]:.5f}, {bb[1]:.5f});"
                  f" mean cv1 z {c1[0]/c1[1]:+.2f}, mean cv2 z {c2[0]/c2[1]:+.2f}")
    print("=== SE ladder at fixed M = 100k paths (antithetic uses M/2 pairs), N 52 ===")
    for (Kx, right) in ((100, "call"), (100, "put"), (80, "call"), (120, "call"), (80, "put")):
        ref = bs(S0, Kx, T, r, q, sig, right)
        o, *_ = run(S0, Kx, T, r, q, sig, right, 52, 100_000, 21)
        oa, *_ = run(S0, Kx, T, r, q, sig, right, 52, 100_000, 22, antithetic=True)
        se = {"plain": o["plain"][2], "antithetic": oa["plain"][2], "delta_cv": o["dcv"][2],
              "delta_gamma_cv": o["dgcv"][2], "combined": oa["dgcv"][2],
              "delta_cv+anti": oa["dcv"][2]}
        z = {"plain": (o["plain"][0]-ref)/o["plain"][2], "antithetic": (oa["plain"][0]-ref)/oa["plain"][2],
             "delta_cv": (o["dcv"][0]-ref)/o["dcv"][2], "delta_gamma_cv": (o["dgcv"][0]-ref)/o["dgcv"][2],
             "combined": (oa["dgcv"][0]-ref)/oa["dgcv"][2]}
        vrf = {k: (se["plain"] / v) ** 2 for k, v in se.items()}
        print(f" K {Kx} {right} (BS {ref:.6f}): " + "  ".join(f"{k} {v:.5f} (VRF {vrf[k]:.1f})" for k, v in se.items()))
        print("     z: " + "  ".join(f"{k} {v:+.2f}" for k, v in z.items()))
