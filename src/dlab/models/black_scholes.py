"""Generalized Black-Scholes(-Merton) — Model 1.

Fully vectorized (numpy broadcasting over S, K, T, sigma, r, q). Continuous
carry via dividend yield q (b = r - q): stocks (q=0), indices (q=div yield),
futures/Black-76 (q=r), FX/Garman-Kohlhagen (q=r_foreign).

Edge handling (bug-catalog carry-forward, master doc §2.6):
- T <= 0 or sigma <= 0  -> price = (discounted-forward) intrinsic,
  delta -> Heaviside, gamma/vega -> 0. No silent NaNs, no bare excepts.
Greeks are raw calculus (theta = dV/dt, calendar decay). Opt-in via flag.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..core.result import GreekVector, PricingResult

_TINY = 1e-12


def _prep(S, K, T, r, sigma, q):
    S, K, T, r, sigma, q = np.broadcast_arrays(
        *(np.asarray(x, dtype=float) for x in (S, K, T, r, sigma, q))
    )
    return S, K, T, r, sigma, q


def _d1d2(S, K, T, r, sigma, q):
    sqT = np.sqrt(np.maximum(T, _TINY))
    vsq = np.maximum(sigma, _TINY) * sqT
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vsq
    d2 = d1 - vsq
    return d1, d2, sqT


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    greeks: bool = False,
) -> PricingResult:
    """European option price under generalized BSM. Returns PricingResult;
    greeks (analytic) attached only when ``greeks=True``."""
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    S, K, T, r, sigma, q = _prep(S, K, T, r, sigma, q)
    if np.any(S <= 0):
        raise ValueError("spot must be positive")

    degenerate = (T <= _TINY) | (sigma <= _TINY)
    d1, d2, sqT = _d1d2(S, K, T, r, sigma, q)
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)

    if right == "call":
        live = S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
        dead = np.maximum(S * df_q - K * df_r, 0.0)  # sigma->0 limit
    else:
        live = K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)
        dead = np.maximum(K * df_r - S * df_q, 0.0)
    # T -> 0: forward collapses to spot; use plain intrinsic there.
    intrinsic = np.maximum(S - K, 0.0) if right == "call" else np.maximum(K - S, 0.0)
    dead = np.where(T <= _TINY, intrinsic, dead)
    px = np.where(degenerate, dead, live)

    gv = None
    if greeks:
        phi = norm.pdf(d1)
        if right == "call":
            delta = df_q * norm.cdf(d1)
            theta = (
                -S * df_q * phi * sigma / (2.0 * sqT)
                - r * K * df_r * norm.cdf(d2)
                + q * S * df_q * norm.cdf(d1)
            )
            rho_ = K * T * df_r * norm.cdf(d2)
            delta_dead = np.where(S > K, 1.0, np.where(S < K, 0.0, 0.5)) * df_q
        else:
            delta = -df_q * norm.cdf(-d1)
            theta = (
                -S * df_q * phi * sigma / (2.0 * sqT)
                + r * K * df_r * norm.cdf(-d2)
                - q * S * df_q * norm.cdf(-d1)
            )
            rho_ = -K * T * df_r * norm.cdf(-d2)
            delta_dead = -np.where(S < K, 1.0, np.where(S > K, 0.0, 0.5)) * df_q
        gamma = df_q * phi / (S * np.maximum(sigma, _TINY) * sqT)
        vega = S * df_q * phi * sqT
        zero = np.zeros_like(px)
        gv = GreekVector(
            delta=np.where(degenerate, delta_dead, delta),
            gamma=np.where(degenerate, zero, gamma),
            vega=np.where(degenerate, zero, vega),
            theta=np.where(degenerate, zero, theta),
            rho=np.where(degenerate, zero, rho_),
        )
    return PricingResult(price=px, greeks=gv, diagnostics={"model": "black_scholes"})


def d1(S, K, T, r, sigma, q=0.0):
    a, _, _ = _d1d2(*_prep(S, K, T, r, sigma, q))
    return a


def d2(S, K, T, r, sigma, q=0.0):
    _, b, _ = _d1d2(*_prep(S, K, T, r, sigma, q))
    return b
