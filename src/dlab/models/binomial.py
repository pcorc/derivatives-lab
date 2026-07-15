"""Binomial lattice pricers — Model 2. CRR and Leisen-Reimer.

- European AND American (backward induction with exercise check — the model's
  raison d'etre the reference notebook omitted; bug catalog #3).
- Chain-vectorized: scalar (S, T, sigma, r, q) with an ARRAY of strikes prices
  the whole chain in one rollback (values held as a (nodes, n_strikes) array).
  Heterogeneous inputs fall back to an element loop.
- Tree-read Greeks (delta/gamma from steps 1-2, theta from the recombining
  center node at step 2) — cheaper and smoother than re-pricing with bumps;
  vega/rho by central re-tree bumps, only when greeks=True.
- No-arbitrage band d < e^{(r-q)dt} < u asserted (ivganev carry-forward).
"""
from __future__ import annotations

import numpy as np

from ..core.result import GreekVector, PricingResult

_TINY = 1e-12


def _peizer_pratt_2(z: float, n: int) -> float:
    """Peizer-Pratt method-2 inversion used by Leisen-Reimer."""
    a = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(max(0.0, 1.0 - np.exp(-a * a * (n + 1.0 / 6.0))))


def _params(S, T, r, q, sigma, steps, method):
    dt = T / steps
    growth = np.exp((r - q) * dt)
    if method == "crr":
        u = np.exp(sigma * np.sqrt(dt))
        d = 1.0 / u
        p = (growth - d) / (u - d)
    elif method == "lr":
        # Leisen-Reimer needs the option's d1/d2 -> parameterized per strike
        # outside; here we only handle CRR-style shared params. LR handled in
        # _price_single because u,d depend on K.
        raise RuntimeError("internal: LR params are strike-dependent")
    else:
        raise ValueError("method must be 'crr' or 'lr'")
    if not (d < growth < u):
        raise ValueError("no-arbitrage violated: need d < e^{(r-q)dt} < u")
    return dt, u, d, p


def _rollback(S, K_col, T, r, q, sigma, steps, right, american, u, d, p, dt):
    """K_col: shape (1, m). Returns price row (m,), plus tree-read greek slices."""
    disc = np.exp(-r * dt)
    j = np.arange(steps + 1)
    ST = S * u**j * d ** (steps - j)  # (steps+1,)
    sign = 1.0 if right == "call" else -1.0
    V = np.maximum(sign * (ST[:, None] - K_col), 0.0)  # (steps+1, m)

    keep1 = keep2 = None
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])  # (i+1, m)
        if american:
            Si = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            V = np.maximum(V, np.maximum(sign * (Si[:, None] - K_col), 0.0))
        if i == 2:
            keep2 = V.copy()
        elif i == 1:
            keep1 = V.copy()
    return V[0], keep1, keep2  # V0 (m,)


def _price_single_lr(S, K, T, r, q, sigma, steps, right, american):
    """Leisen-Reimer: strike-dependent u, d, p; steps forced odd."""
    n = steps if steps % 2 == 1 else steps + 1
    dt = T / n
    sqT = np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    p = _peizer_pratt_2(d2, n)
    pst = _peizer_pratt_2(d1, n)
    growth = np.exp((r - q) * dt)
    u = growth * pst / p
    d = (growth - p * u) / (1.0 - p)
    if not (d < growth < u):
        raise ValueError("no-arbitrage violated in LR parameterization")
    V0, k1, k2 = _rollback(S, np.array([[K]]), T, r, q, sigma, n, right, american, u, d, p, dt)
    return float(V0[0]), (S, u, d, dt, k1, k2, float(V0[0]))


def _tree_greeks(S, u, d, dt, keep1, keep2, V0):
    """Delta/gamma from steps 1-2 node values; theta from the recombining
    center node two steps in (same spot when u*d=1; LR uses FD fallback)."""
    Su, Sd = S * u, S * d
    delta = (keep1[1] - keep1[0]) / (Su - Sd)
    Suu, Smid, Sdd = S * u * u, S * u * d, S * d * d
    d_up = (keep2[2] - keep2[1]) / (Suu - Smid)
    d_dn = (keep2[1] - keep2[0]) / (Smid - Sdd)
    gamma = (d_up - d_dn) / (0.5 * (Suu - Sdd))
    if abs(Smid - S) / S < 1e-9:  # CRR recombines to spot
        theta = (keep2[1] - V0) / (2.0 * dt)
    else:
        theta = None
    return delta, gamma, theta


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    style: str = "european",
    steps: int = 501,
    method: str = "crr",
    greeks: bool = False,
) -> PricingResult:
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    american = style == "american"
    K = np.atleast_1d(np.asarray(K, dtype=float))
    scalar_env = all(np.isscalar(x) or np.asarray(x).ndim == 0 for x in (S, T, r, sigma, q))
    S, T, r, sigma, q = (float(np.asarray(x)) for x in (S, T, r, sigma, q))
    if T <= _TINY or sigma <= _TINY:
        from . import black_scholes as bs

        res = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
        res.diagnostics["model"] = f"binomial_{method}"
        res.diagnostics["note"] = "degenerate T/sigma -> BSM edge handling"
        return _maybe_scalar(res, K)

    if method == "crr" and scalar_env:
        dt, u, d, p = _params(S, T, r, q, sigma, steps, "crr")
        V0, k1, k2 = _rollback(S, K[None, :], T, r, q, sigma, steps, right, american, u, d, p, dt)
        px = V0
        gv = None
        if greeks:
            delta, gamma, theta = _tree_greeks(S, u, d, dt, k1, k2, V0)
            vega, rho_ = _bump_vega_rho(S, K, T, r, sigma, q, right, style, steps, method, px)
            gv = GreekVector(delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho_)
        res = PricingResult(px, gv, diagnostics={"model": "binomial_crr", "steps": steps})
        return _maybe_scalar(res, K)

    # LR, or heterogeneous inputs: element loop (still numpy inside).
    Kb = np.broadcast_to(K, K.shape)
    px = np.empty_like(Kb, dtype=float)
    deltas = np.empty_like(px)
    gammas = np.empty_like(px)
    thetas = np.empty_like(px)
    for i, k in np.ndenumerate(Kb):
        if method == "lr":
            v, pack = _price_single_lr(S, float(k), T, r, q, sigma, steps, right, american)
        else:
            dt, u, d, p = _params(S, T, r, q, sigma, steps, "crr")
            V0, k1, k2 = _rollback(
                S, np.array([[float(k)]]), T, r, q, sigma, steps, right, american, u, d, p, dt
            )
            v, pack = float(V0[0]), (S, u, d, dt, k1, k2, float(V0[0]))
        px[i] = v
        if greeks:
            dl, gm, th = _tree_greeks(*pack)
            deltas[i], gammas[i] = dl, gm
            thetas[i] = th if th is not None else np.nan
    gv = None
    if greeks:
        vega, rho_ = _bump_vega_rho(S, Kb, T, r, sigma, q, right, style, steps, method, px)
        if np.any(np.isnan(thetas)):  # LR: theta by re-tree bump
            hT = max(1e-4, 1e-3 * T)
            up = price(S, Kb, T + hT, r, sigma, q, right, style, steps, method).price
            thetas = -(np.asarray(up) - px) / hT  # dV/dt = -dV/dT
        gv = GreekVector(delta=deltas, gamma=gammas, vega=vega, theta=thetas, rho=rho_)
    res = PricingResult(px, gv, diagnostics={"model": f"binomial_{method}", "steps": steps})
    return _maybe_scalar(res, K)


def _bump_vega_rho(S, K, T, r, sigma, q, right, style, steps, method, base):
    hv, hr = max(1e-4, 1e-3 * sigma), 1e-4
    up_v = price(S, K, T, r, sigma + hv, q, right, style, steps, method).price
    dn_v = price(S, K, T, r, max(sigma - hv, 1e-8), q, right, style, steps, method).price
    up_r = price(S, K, T, r + hr, sigma, q, right, style, steps, method).price
    dn_r = price(S, K, T, r - hr, sigma, q, right, style, steps, method).price
    vega = (np.asarray(up_v) - np.asarray(dn_v)) / (2 * hv)
    rho_ = (np.asarray(up_r) - np.asarray(dn_r)) / (2 * hr)
    return vega, rho_


def _maybe_scalar(res: PricingResult, K: np.ndarray) -> PricingResult:
    if K.size == 1:
        res.price = float(np.asarray(res.price).ravel()[0])
        if res.greeks is not None:
            for f in ("delta", "gamma", "vega", "theta", "rho"):
                v = getattr(res.greeks, f)
                if v is not None:
                    setattr(res.greeks, f, float(np.asarray(v).ravel()[0]))
    return res
