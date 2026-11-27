"""Round-3 critic: FT-G5 (bug #15 deterministic sandwich SEs) with an independent Merton series."""
import numpy as np
from scipy.stats import norm, poisson
from scipy.optimize import brentq

S, r, q = 100.0, 0.03, 0.01
TRUTH = np.array([0.15, 0.5, -0.10, 0.15])      # sigma, lam, mu_j, delta (Set A)


def bs(S, K, T, r, q, sig, right):
    d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    d2 = d1 - sig * np.sqrt(T)
    c = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    p = K * np.exp(-r * T) * norm.cdf(-d2) - S * np.exp(-q * T) * norm.cdf(-d1)
    return np.where(right == "call", c, p)


def bs_vega(S, K, T, r, q, sig):
    d1 = (np.log(S / K) + (r - q + 0.5 * sig**2) * T) / (sig * np.sqrt(T))
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)


def merton(K, T, right, th, kmax=200):
    sig, lam, mu, de = th
    m = np.exp(mu + 0.5 * de**2)
    lp = lam * m * T
    out = np.zeros_like(K, dtype=float)
    for k in range(kmax):
        w = poisson.pmf(k, lp)
        sk = np.sqrt(sig**2 + k * de**2 / T)
        rk = r - lam * (m - 1) + k * np.log(m) / T
        # Poisson(lam m T) weights with BS at r_k (drift and discount): the standard series
        out += w * bs(S, K, T, rk, q, sk, right)
    return out


def iv(price, K, T, right):
    return np.array([brentq(lambda s: bs(S, k, T, r, q, s, rt) - p, 1e-4, 5.0, xtol=1e-15)
                     for p, k, rt in zip(price, K, right)])


def jac_price(K, T, right, th, h=1e-6):
    J = np.empty((K.size, 4))
    for j in range(4):
        tp, tm = th.copy(), th.copy(); tp[j] += h; tm[j] -= h
        J[:, j] = (merton(K, T, right, tp) - merton(K, T, right, tm)) / (2 * h)
    return J


def design_single():
    T = 0.25
    K = np.arange(60.0, 105.0 + 1e-9, 5.0)
    return K, np.full(K.size, T), np.array(["call"] * K.size)


def design_multi():
    Ks, Ts, Rs = [], [], []
    for T in (0.25, 0.5, 1.0):
        F = S * np.exp((r - q) * T)
        for x in np.arange(0.80, 1.2001, 0.05):
            K = F * x
            Ks.append(K); Ts.append(T); Rs.append("put" if K < F else "call")
    return np.array(Ks), np.array(Ts), np.array(Rs)


def blocks(K, Tv, R, th):
    P = np.empty(K.size); Jp = np.empty((K.size, 4))
    for T in np.unique(Tv):
        m = Tv == T
        P[m] = merton(K[m], T, R[m], th)
        Jp[m] = jac_price(K[m], T, R[m], th)
    IV = np.empty(K.size)
    for T in np.unique(Tv):
        m = Tv == T
        IV[m] = iv(P[m], K[m], T, R[m])
    vega = bs_vega(S, K, Tv, r, q, IV)
    Jiv = Jp / vega[:, None]
    return P, IV, vega, Jp, Jiv


def sandwich(A, w, sig2):
    W = np.diag(w)
    B = np.linalg.inv(A.T @ W @ A)
    return B @ A.T @ W @ np.diag(sig2) @ W @ A @ B


price_noise = 0.05 / np.sqrt(12.0)
iv_noise = 0.01
Ks, Ts, Rs = design_single()
Km, Tm, Rm = design_multi()
P1, IV1, v1, Jp1, Jiv1 = blocks(Ks, Ts, Rs, TRUTH)
P2, IV2, v2, Jp2, Jiv2 = blocks(Km, Tm, Rm, TRUTH)
print("multi ATM IVs at K=F:", [IV2[(Tm == T)][4] for T in (0.25, 0.5, 1.0)])
print("single-expiry calls IV:", np.round(IV1, 5), "vega", np.round(v1, 4))

for label, sig_p in (("price noise 0.05/sqrt12", True), ("1 vol pt IV noise", False)):
    # single expiry, price space, unit weights
    s2 = (price_noise**2 * np.ones(Ks.size)) if sig_p else (iv_noise * v1) ** 2
    se_price_single = np.sqrt(np.diag(sandwich(Jp1, np.ones(Ks.size) / Ks.size, s2)))
    # single expiry, IV space, vega weights
    s2iv = (price_noise / v1) ** 2 if sig_p else iv_noise**2 * np.ones(Ks.size)
    se_iv_single = np.sqrt(np.diag(sandwich(Jiv1, v1 / v1.sum(), s2iv)))
    # multi, IV space, vega weights
    s2m = (price_noise / v2) ** 2 if sig_p else iv_noise**2 * np.ones(Km.size)
    se_iv_multi = np.sqrt(np.diag(sandwich(Jiv2, v2 / v2.sum(), s2m)))
    print(f"{label}: SE(sigma) price-unit single {se_price_single[0]:.5f} | IV-vega single {se_iv_single[0]:.5f} "
          f"| IV-vega multi {se_iv_multi[0]:.5f}  ratio price-single/multi {se_price_single[0]/se_iv_multi[0]:.2f}")
