"""Independent generalized-BSM oracle (numpy/scipy only; never imports dlab)."""
import numpy as np
from scipy.special import ndtr
from scipy.stats import norm

phi = norm.pdf


def bs(S, K, T, r, sig, q=0.0, cp=1):
    S, K, T, r, sig, q, cp = np.broadcast_arrays(*[np.asarray(x, float) for x in (S, K, T, r, sig, q, cp)])
    v = sig * np.sqrt(T)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(S / K) + (r - q) * T) / v + 0.5 * v
    d2 = d1 - v
    out = cp * (S * np.exp(-q * T) * ndtr(cp * d1) - K * np.exp(-r * T) * ndtr(cp * d2))
    # sigma == 0: discounted forward intrinsic
    flat = v <= 0
    if np.any(flat):
        g = S * np.exp(-q * T) - K * np.exp(-r * T)
        out = np.where(flat, np.maximum(cp * g, 0.0), out)
    return out


def greeks(S, K, T, r, sig, q=0.0, cp=1):
    """Raw-calculus Greeks; time Greeks are d/dt = -d/dtau per year."""
    S, K, T, r, sig, q, cp = np.broadcast_arrays(*[np.asarray(x, float) for x in (S, K, T, r, sig, q, cp)])
    b = r - q
    st = np.sqrt(T)
    v = sig * st
    d1 = (np.log(S / K) + (b + 0.5 * sig ** 2) * T) / v
    d2 = d1 - v
    eq = np.exp(-q * T)
    er = np.exp(-r * T)
    p = phi(d1)
    delta = cp * eq * ndtr(cp * d1)
    gamma = eq * p / (S * v)
    vega = S * eq * p * st
    theta = -S * eq * p * sig / (2 * st) + cp * (q * S * eq * ndtr(cp * d1) - r * K * er * ndtr(cp * d2))
    vanna = -eq * p * d2 / sig
    volga = vega * d1 * d2 / sig
    charm = cp * q * eq * ndtr(cp * d1) - eq * p * (2 * b * T - d2 * v) / (2 * T * v)
    veta = vega * (q + b * d1 / v - (1 + d1 * d2) / (2 * T))
    speed = -(gamma / S) * (1 + d1 / v)
    zomma = gamma * (d1 * d2 - 1) / sig
    color = gamma * (q + b * d1 / v + (1 - d1 * d2) / (2 * T))
    return dict(price=bs(S, K, T, r, sig, q, cp), delta=delta, gamma=gamma, vega=vega, theta=theta,
                vanna=vanna, volga=volga, charm=charm, veta=veta, speed=speed, zomma=zomma,
                color=color, d1=d1, d2=d2)


def iv(price, S, K, T, r, q=0.0, cp=1, lo=1e-9, hi=5.0):
    from scipy.optimize import brentq
    f = lambda s: bs(S, K, T, r, s, q, cp) - price
    flo, fhi = f(lo), f(hi)
    if flo > 0:
        return 0.0
    return brentq(f, lo, hi, xtol=1e-15, rtol=1e-15, maxiter=500)
