"""Independent Merton (1976) series + BS IV (numpy/scipy only; no dlab)."""
import numpy as np
from scipy.stats import poisson, norm
from scipy.optimize import brentq

def merton(S, K, T, r, q, sig, lam, mu, dl, right="call", kmax=None):
    K = np.atleast_1d(np.asarray(K, float))
    m = np.exp(mu + 0.5 * dl**2)
    lt, lpt = lam * T, lam * m * T
    hi = int(max(lt, lpt) + 12 * np.sqrt(max(lt, lpt)) + 40) if kmax is None else kmax
    k = np.arange(hi + 1)
    ws, wk = poisson.pmf(k, lpt), poisson.pmf(k, lt)
    v = np.sqrt(sig**2 * T + k * dl**2)[:, None]
    x = np.log(S / K)[None, :] + ((r - q - lam * (m - 1)) * T + k * (mu + 0.5 * dl**2))[:, None]
    d1 = (x + 0.5 * v * v) / v; d2 = d1 - v
    w = 1.0 if right == "call" else -1.0
    return w * (S * np.exp(-q * T) * (ws @ norm.cdf(w * d1)) - K * np.exp(-r * T) * (wk @ norm.cdf(w * d2)))

def bs(S, K, T, r, q, sig, right="call"):
    w = 1.0 if right == "call" else -1.0
    s = sig * np.sqrt(T); d1 = (np.log(S / K) + (r - q) * T) / s + 0.5 * s
    return w * (S * np.exp(-q * T) * norm.cdf(w * d1) - K * np.exp(-r * T) * norm.cdf(w * (d1 - s)))

def bs_vega(S, K, T, r, q, sig):
    s = sig * np.sqrt(T); d1 = (np.log(S / K) + (r - q) * T) / s + 0.5 * s
    return S * np.exp(-q * T) * norm.pdf(d1) * np.sqrt(T)

def iv(p, S, K, T, r, q, right="call"):
    w = 1.0 if right == "call" else -1.0
    lo = max(0.0, w * (S * np.exp(-q * T) - K * np.exp(-r * T)))
    hi = S * np.exp(-q * T) if w > 0 else K * np.exp(-r * T)
    if not (lo < p < hi):
        return np.nan
    return brentq(lambda s: bs(S, K, T, r, q, s, right) - p, 1e-6, 6.0, xtol=1e-15, rtol=1e-15, maxiter=500)
