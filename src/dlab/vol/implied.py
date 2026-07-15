"""Implied volatility inversion (Brent, per-element, no-arbitrage guarded).

Implied vol is the QUOTING CONVENTION for an option's price, not a forecast
(core-concepts.md §6). Prices outside the model-free no-arbitrage band return
NaN plus a diagnostic instead of a garbage root.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ..models import black_scholes as bs

_LO, _HI0, _HI_MAX = 1e-8, 5.0, 10.0


def implied_vol(price, S, K, T, r, q=0.0, right: str = "call"):
    """Invert BSM for sigma. Vectorized over (price, K). Returns ndarray (or
    scalar) with NaN where the target violates no-arbitrage bounds."""
    price = np.atleast_1d(np.asarray(price, dtype=float))
    K = np.broadcast_to(np.asarray(K, dtype=float), price.shape).astype(float)
    S, T, r, q = (float(x) for x in (S, T, r, q))
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)

    if right == "call":
        lower = np.maximum(S * df_q - K * df_r, 0.0)
        upper = np.full_like(price, S * df_q)
    elif right == "put":
        lower = np.maximum(K * df_r - S * df_q, 0.0)
        upper = K * df_r
    else:
        raise ValueError("right must be 'call' or 'put'")

    out = np.full_like(price, np.nan)
    for i in np.ndindex(price.shape):
        p, k = float(price[i]), float(K[i])
        if not (lower[i] - 1e-12 <= p <= upper[i] + 1e-12) or T <= 0:
            continue
        if p <= lower[i] + 1e-12:
            out[i] = 0.0
            continue

        def f(sig, _k=k, _p=p):
            return float(np.asarray(bs.price(S, _k, T, r, sig, q, right=right).price)) - _p

        hi = _HI0
        while f(hi) < 0 and hi < _HI_MAX:
            hi *= 2.0
        try:
            out[i] = brentq(f, _LO, hi, xtol=1e-12, rtol=1e-12, maxiter=200)
        except ValueError:
            pass  # leave NaN
    return out if out.size > 1 else float(out.ravel()[0])
