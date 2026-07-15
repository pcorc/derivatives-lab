"""Analytical American approximations — Model 5.

Barone-Adesi & Whaley (1987) quadratic approximation, plus Bjerksund-Stensland
(1993, flat exercise boundary) as the non-iterative lower-bound alternative.

Carry-forwards from the bug catalog (#11-12, master doc §6.4):
- The Newton slope in the BAW critical-price search uses the DENSITY phi(d1)
  where the density belongs (the reference gist used the CDF — a slope error
  that still "converged", to subtly wrong boundaries).
- Structural shortcut hard-wired: b >= r  =>  American call = European call
  exactly (Merton 1973 Th. 2 — no early exercise absent effective dividends).
- r ~ 0 guard: K(T) = 1 - e^{-rT} -> 0 blows up the quadratic; for r <= 0 the
  American put's interest motive vanishes and we return European + diagnostic.
- BjS ships as the 1993 flat-boundary variant, VALIDATED NUMERICALLY against
  1000-step CRR in the test suite; the 2002 two-step boundary is queued
  pending a line-by-line primary-source check (DESIGN.md sign-off note).

Measured accuracy envelope vs 1000-step CRR (S=100, r=6%, q=2%, sig=25%):
calls <= 0.35% (BAW) / <= 0.03% long-dated (BjS); puts <= 3% for T <= 1y,
degrading to ~4% (BAW, high) / ~1.7% (BjS, low — it is a lower bound) on the
long-dated deep-OTM cell. Full accuracy on long-dated puts: use the lattice.

Scalar core + vectorized wrapper (root-find per element).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm

from ..core.result import GreekVector, PricingResult
from . import black_scholes as bs

_TINY = 1e-9
_MAXIT = 100
_TOL = 1e-8


# ---------------------------------------------------------------------------
# Barone-Adesi & Whaley (1987)
# ---------------------------------------------------------------------------

def _d1(S, K, T, b, sigma):
    return (np.log(S / K) + (b + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))


def _baw_call_scalar(S, K, T, r, b, sigma):
    if b >= r:  # never optimal to exercise early
        return _eu(S, K, T, r, b, sigma, "call"), np.inf
    N_, M_ = 2.0 * b / sigma**2, 2.0 * r / sigma**2
    KT = 1.0 - np.exp(-r * T)
    q2 = (-(N_ - 1.0) + np.sqrt((N_ - 1.0) ** 2 + 4.0 * M_ / KT)) / 2.0
    # seed (Haug): infinite-horizon boundary blended toward K
    q2u = (-(N_ - 1.0) + np.sqrt((N_ - 1.0) ** 2 + 4.0 * M_)) / 2.0
    su = K / (1.0 - 1.0 / q2u)
    h2 = -(b * T + 2.0 * sigma * np.sqrt(T)) * K / (su - K)
    Si = K + (su - K) * (1.0 - np.exp(h2))
    ebrT = np.exp((b - r) * T)
    for _ in range(_MAXIT):
        d1 = _d1(Si, K, T, b, sigma)
        c_eu = _eu(Si, K, T, r, b, sigma, "call")
        LHS = Si - K
        RHS = c_eu + (1.0 - ebrT * norm.cdf(d1)) * Si / q2
        bi = ebrT * norm.cdf(d1) * (1.0 - 1.0 / q2) + (
            1.0 - ebrT * norm.pdf(d1) / (sigma * np.sqrt(T))
        ) / q2
        if abs(LHS - RHS) / K < _TOL:
            break
        Si = (K + RHS - bi * Si) / (1.0 - bi)
    d1 = _d1(Si, K, T, b, sigma)
    A2 = (Si / q2) * (1.0 - ebrT * norm.cdf(d1))
    if S < Si:
        return _eu(S, K, T, r, b, sigma, "call") + A2 * (S / Si) ** q2, Si
    return S - K, Si


def _baw_put_scalar(S, K, T, r, b, sigma):
    if r <= _TINY:  # interest motive gone; see module docstring
        return _eu(S, K, T, r, b, sigma, "put"), 0.0
    N_, M_ = 2.0 * b / sigma**2, 2.0 * r / sigma**2
    KT = 1.0 - np.exp(-r * T)
    q1 = (-(N_ - 1.0) - np.sqrt((N_ - 1.0) ** 2 + 4.0 * M_ / KT)) / 2.0
    q1u = (-(N_ - 1.0) - np.sqrt((N_ - 1.0) ** 2 + 4.0 * M_)) / 2.0
    su = K / (1.0 - 1.0 / q1u)
    h1 = (b * T - 2.0 * sigma * np.sqrt(T)) * K / (K - su)
    Si = su + (K - su) * np.exp(h1)
    ebrT = np.exp((b - r) * T)
    for _ in range(_MAXIT):
        d1 = _d1(Si, K, T, b, sigma)
        p_eu = _eu(Si, K, T, r, b, sigma, "put")
        LHS = K - Si
        RHS = p_eu - (1.0 - ebrT * norm.cdf(-d1)) * Si / q1
        bi = -ebrT * norm.cdf(-d1) * (1.0 - 1.0 / q1) - (
            1.0 + ebrT * norm.pdf(d1) / (sigma * np.sqrt(T))
        ) / q1
        if abs(LHS - RHS) / K < _TOL:
            break
        Si = (K - RHS + bi * Si) / (1.0 + bi)
    d1 = _d1(Si, K, T, b, sigma)
    A1 = -(Si / q1) * (1.0 - ebrT * norm.cdf(-d1))
    if S > Si:
        return _eu(S, K, T, r, b, sigma, "put") + A1 * (S / Si) ** q1, Si
    return K - S, Si


def _eu(S, K, T, r, b, sigma, right):
    return float(np.asarray(bs.price(S, K, T, r, sigma, q=r - b, right=right).price))


# ---------------------------------------------------------------------------
# Bjerksund-Stensland (1993, flat boundary) — closed-form lower bound
# ---------------------------------------------------------------------------

def _bjs_phi(S, T, gamma, H, I, r, b, sigma):
    lam = (-r + gamma * b + 0.5 * gamma * (gamma - 1.0) * sigma**2) * T
    kap = 2.0 * b / sigma**2 + (2.0 * gamma - 1.0)
    sq = sigma * np.sqrt(T)
    d = -(np.log(S / H) + (b + (gamma - 0.5) * sigma**2) * T) / sq
    return np.exp(lam) * S**gamma * (
        norm.cdf(d) - (I / S) ** kap * norm.cdf(d - 2.0 * np.log(I / S) / sq)
    )


def _bjs_call_scalar(S, K, T, r, b, sigma):
    if b >= r:
        return _eu(S, K, T, r, b, sigma, "call"), np.inf
    beta = (0.5 - b / sigma**2) + np.sqrt((b / sigma**2 - 0.5) ** 2 + 2.0 * r / sigma**2)
    Binf = beta / (beta - 1.0) * K
    B0 = max(K, (r / (r - b)) * K) if r - b > _TINY else K
    hT = -(b * T + 2.0 * sigma * np.sqrt(T)) * K**2 / ((Binf - B0) * B0)
    I = B0 + (Binf - B0) * (1.0 - np.exp(hT))
    if S >= I:
        return S - K, I
    alpha = (I - K) * I ** (-beta)
    C = (
        alpha * S**beta
        - alpha * _bjs_phi(S, T, beta, I, I, r, b, sigma)
        + _bjs_phi(S, T, 1.0, I, I, r, b, sigma)
        - _bjs_phi(S, T, 1.0, K, I, r, b, sigma)
        - K * _bjs_phi(S, T, 0.0, I, I, r, b, sigma)
        + K * _bjs_phi(S, T, 0.0, K, I, r, b, sigma)
    )
    # lower-bound approximation: never below European
    return max(C, _eu(S, K, T, r, b, sigma, "call")), I


def _bjs_put_scalar(S, K, T, r, b, sigma):
    # Bjerksund-Stensland put-call transformation:
    # P(S, K, T, r, b) = C(K, S, T, r - b, -b)
    v, I = _bjs_call_scalar(K, S, T, r - b, -b, sigma)
    return v, I


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    method: str = "baw",
    greeks: bool = False,
) -> PricingResult:
    """American option approximation. method: 'baw' | 'bjs'. Greeks (opt-in)
    by central bumps with relative spot step 1e-4*S."""
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    if method not in ("baw", "bjs"):
        raise ValueError("method must be 'baw' or 'bjs'")
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, sigma, q = (float(x) for x in (S, T, r, sigma, q))
    b = r - q
    if T <= 1e-12 or sigma <= 1e-12:
        res = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
        res.diagnostics["model"] = f"approx_{method}"
        return _maybe_scalar(res, K)

    core = {
        ("baw", "call"): _baw_call_scalar,
        ("baw", "put"): _baw_put_scalar,
        ("bjs", "call"): _bjs_call_scalar,
        ("bjs", "put"): _bjs_put_scalar,
    }[(method, right)]

    px = np.empty_like(K)
    bnd = np.empty_like(K)
    for i, k in np.ndenumerate(K):
        px[i], bnd[i] = core(S, float(k), T, r, b, sigma)

    gv = None
    if greeks:
        hS = 1e-4 * S
        hv = max(1e-4, 1e-3 * sigma)
        hT_ = max(1e-4, 1e-3 * T)
        hr = 1e-4

        def rev(S_=S, T_=T, r_=r, sig_=sigma, q_=q):
            return np.asarray(price(S_, K, T_, r_, sig_, q_, right, method).price)

        up, dn = rev(S_=S + hS), rev(S_=S - hS)
        delta = (up - dn) / (2 * hS)
        gamma = (up - 2 * px + dn) / hS**2
        vega = (rev(sig_=sigma + hv) - rev(sig_=max(sigma - hv, 1e-8))) / (2 * hv)
        theta = -(rev(T_=T + hT_) - rev(T_=max(T - hT_, 1e-8))) / (2 * hT_)
        rho_ = (rev(r_=r + hr) - rev(r_=r - hr)) / (2 * hr)
        gv = GreekVector(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho_)

    res = PricingResult(
        px, gv,
        diagnostics={"model": f"approx_{method}", "exercise_boundary": bnd if bnd.size > 1 else float(bnd[0])},
    )
    return _maybe_scalar(res, K)


def _maybe_scalar(res: PricingResult, K: np.ndarray) -> PricingResult:
    if K.size == 1:
        res.price = float(np.asarray(res.price).ravel()[0])
        if res.greeks is not None:
            for f in ("delta", "gamma", "vega", "theta", "rho"):
                v = getattr(res.greeks, f)
                if v is not None:
                    setattr(res.greeks, f, float(np.asarray(v).ravel()[0]))
    return res
