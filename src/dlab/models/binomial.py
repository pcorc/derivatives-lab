"""Binomial lattice pricers — Model 2: Cox-Ross-Rubinstein (CRR) and Leisen-Reimer (LR).

Purpose: European and American vanilla options on a recombining lattice (backward induction
with an exercise check at every node — bug catalog #3), plus tree-read Greeks.

Equations (n steps, dt = T/n, carry b = r - q):
- CRR: u = e^{sigma sqrt(dt)}, d = 1/u, p = (e^{b dt} - d)/(u - d). No-arbitrage needs
  d < e^{b dt} < u, i.e. n > T b^2 / sigma^2. A violation raises ValueError at once (no
  unbounded search): naming the analytic minimum n = floor(T b^2/sigma^2) + 1 (re-checked in
  floating point over at most 64 step counts, as the bound may sit on an integer), or, when
  u and e^{b dt} agree to rounding there (sigma below the lattice resolution, e.g.
  sigma <~ 1e-6 at r - q = 5%), saying that the band cannot be met in floating point.
- LR: n forced odd; p = h(d2), p* = h(d1) with the Peizer-Pratt method-2 inversion h;
  u = e^{b dt} p*/p, d = (e^{b dt} - p u)/(1 - p). p, p* must lie in (0, 1) (checked before
  dividing) and d < e^{b dt} < u, else ValueError; this fails for tiny sigma sqrt(T) away from
  the money (|d1|, |d2| so large that h rounds to 0 or 1).
- Rollback V_i = e^{-r dt}[p V_{i+1}^up + (1-p) V_{i+1}^dn]; American: V_i = max(V_i, intrinsic).
Greeks (raw calculus, opt-in, docs/conventions.md §2):
- delta / gamma from the node values at steps 1 and 2;
- theta = dV/dt per calendar year (= -dV/dT). CRR: (V(2dt, S) - V(0, S))/(2dt) at the
  recombined centre node (u d = 1); its step is the lattice's own 2T/n, so its error is the
  O(1/n) lattice error and falls with n (ATM call, sigma = 20%: +3.0e-3 relative at n = 51,
  +3.1e-4 at n = 501, the same at T = 1 and T = 1e-4). LR (u d != 1): central re-tree bump in
  T, -(V(T+h) - V(T-h))/w with h = min(max(1e-4, 1e-3 T), 0.01 T): the stencil never crosses
  expiry and h <= 0.01 T keeps the bump bias ~h^2/(8T^2) <= 1.25e-5 (ERRATA MS-23, MS-27; the
  former cap T/2 left +3.5% at T <= 2e-4), w the step actually taken;
- vega (per 1.00 sigma) and rho (per 1.00 r, q fixed): central re-tree bumps, divided by the
  width actually taken (``central_bump``; the sigma leg is clipped at 0).
- A bump leg outside the lattice's no-arbitrage band (e.g. LR at sigma = 1e-4, rho leg
  r + 1e-4) falls back to a one-sided difference against the base price on the valid side
  (O(h) instead of O(h^2)), recorded in ``diagnostics["warnings"]``; NaN if both legs fail. So
  greeks=True never raises where the price itself succeeds.
Units: T in years (ACT/365F), r, q, sigma annualized decimals; prices in the currency of S, K.

Inputs: S, K, T, r, sigma, q broadcast against each other (numpy rules); the result has the
broadcast shape, and a result with ONE element (all-scalar inputs, a one-element strike, any
all-size-1 broadcast) is a Python float, price and Greeks, exactly as before Phase 1 (a unified
return-shape rule across pricers is a Phase-2 owner decision). A scalar market with an array of
strikes prices the whole chain in one rollback; heterogeneous markets fall back to an element
loop. Input policy (conventions §5): ValueError for S < 0, K <= 0, T < 0, sigma < 0, unknown
right/style/method, and steps < 1 (steps < 3 with greeks=True: the tree Greeks read steps 1
and 2). NaN inputs give NaN outputs (price and Greeks), without warnings.
Limits: S = 0 -> call 0, European put K e^{-rT}, American put K (r > 0); T = 0 -> payoff;
American T = 0 -> the expiry limits of the American value: price max(European limit,
intrinsic); in the money delta = +-1, gamma = vega = rho = 0 and theta = 0 in the exercise
region (g'(0) <= 0 for g(t) = phi (S e^{-qt} - K e^{-rt})), theta = -g'(0) where holding to
expiry is optimal; sigma = 0 -> European: the BSM forward-moneyness limit (``black_scholes``);
American: deterministic optimal exercise, value max_{t in [0,T]} e^{-rt} payoff(S e^{bt}),
Greeks by the envelope theorem at the optimal exercise time t* (gamma = phi q e^{-q t*} /
((r - q) S) when t* = ln(rK/(qS))/(r - q) is interior, e.g. q < r < 0 puts, r < q < 0 calls).

Sources: Cox, Ross & Rubinstein (1979); Leisen & Reimer (1996); SPEC_DERIVATIVES_LAB §3.2;
IMPLEMENTATION_PLAN §1.2 (array inputs, steps < 3, clipped bumps divided by 2h); ERRATA MS-23,
MS-27 (theta step h_T <= 0.01 T).

Limitations:
- CRR converges at O(1/n) with an odd/even and strike-position oscillation; re-tree vega
  inherits it because the node positions move with sigma (S=100, T=1, r=5%, q=2%, sigma=25%,
  steps=1001: vega error +0.14 at K=80, -0.74 = 2.1% at K=120). LR is smooth (vega/rho within
  1e-4 at steps=201); prefer method="lr" for Greeks.
- Tree delta and gamma are read at t = dt and t = 2dt, not t = 0 (an O(dt) offset).
- The element loop is a Python loop: heterogeneous arrays cost one tree (five with greeks)
  per element.
- Tiny sigma (1e-12 < sigma, below the lattice resolution): CRR and LR raise ValueError rather
  than return the sigma -> 0 limit (sigma <= 1e-12 does return it).
- sigma = 0 American Greeks: vega is the one-sided sigma -> 0+ limit 0 (V(sigma) - V(0) is
  O(sigma^2) in the interior-exercise case: 0.0144 / 0.0635 / 0.2556 at sigma = 1% / 2% / 4%);
  at exact ties between exercise times (and at the zero-value kink) the Greeks are one-sided.
- S = 0 American put with r <= 0 is priced as the European limit (holding is never worse when
  q >= 0).
- Infinite inputs (S, T, r = +-inf) are outside the input policy and not specially handled
  (S = inf prices inf; T or r = inf raise the no-arbitrage ValueError); the policy item is open
  for Phase 2 (dlab._util.validate).
- Private helpers here (limits, broadcasting, result shape, bump fallback) are also imported by
  ``dlab.models.finite_difference``; they move to ``dlab._util`` in Phase 2.
"""
from __future__ import annotations

import math
import operator

import numpy as np

from .._util.validate import central_bump, check_lognormal_inputs, check_right, check_style
from ..core.result import GreekVector, PricingResult

_TINY = 1e-12
_METHODS = ("crr", "lr")
_GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho")


# ---------------------------------------------------------------------------
# shared helpers (also used by dlab.models.finite_difference)
# ---------------------------------------------------------------------------


def _check_count(name: str, n, minimum: int, reason: str = "") -> int:
    """Validate an integer resolution argument (steps, n_space, n_time)."""
    if isinstance(n, bool):
        raise ValueError(f"{name} must be an integer, got {n!r}")
    try:
        k = operator.index(n)
    except TypeError:
        raise ValueError(f"{name} must be an integer, got {n!r}") from None
    if k < minimum:
        raise ValueError(f"{name} must be >= {minimum}{reason}, got {k}")
    return k


def _spot_zero_limit(K, T, r, q, right, american):
    """S = 0 (the stock stays at 0): prices and raw Greeks as arrays shaped like K."""
    K = np.asarray(K, dtype=float)
    z = np.zeros_like(K)
    if right == "call":
        return z.copy(), dict(delta=z.copy(), gamma=z.copy(), vega=z.copy(), theta=z.copy(),
                              rho=z.copy())
    if american and r > 0.0:  # immediate exercise: V = K - S
        return K.copy(), dict(delta=np.full_like(K, -1.0), gamma=z.copy(), vega=z.copy(),
                              theta=z.copy(), rho=z.copy())
    dfr = math.exp(-r * T)  # European put limit K e^{-rT} - S e^{-qT}
    return K * dfr, dict(delta=np.full_like(K, -math.exp(-q * T)), gamma=z.copy(), vega=z.copy(),
                         theta=r * K * dfr, rho=-T * K * dfr)


def _zero_vol_american(S, K, T, r, q, right):
    """sigma = 0, T > 0 American: deterministic path S_t = S e^{(r-q)t}.

    V = max(0, max_{t in [0,T]} g(t)), g(t) = phi (S e^{-qt} - K e^{-rt}). g'(t) = 0 at
    e^{(r-q)t} = rK/(qS), so the candidates are t = 0, t = T and that stationary point t_c.
    Greeks by the envelope theorem at the optimal t*: delta = phi e^{-q t*},
    rho = phi t* K e^{-r t*}, theta = -g'(T) when t* = T (else 0), vega = 0 (the one-sided
    sigma -> 0+ limit). gamma = d(delta)/dS is 0 when t* is 0 or T; when t* = t_c is interior
    (e.g. q < r < 0 puts, r < q < 0 calls) it moves with S, dt_c/dS = -1/((r-q) S), so
    gamma = phi q e^{-q t*} / ((r-q) S).
    """
    K = np.asarray(K, dtype=float)
    sign = 1.0 if right == "call" else -1.0
    cands = [np.zeros_like(K), np.full_like(K, T)]
    if q != 0.0 and r != q:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            tc = np.log(r * K / (q * S)) / (r - q)
        cands.append(np.where(np.isfinite(tc) & (tc > 0.0) & (tc < T), tc, 0.0))
    tt = np.stack(cands)
    g = sign * (S * np.exp(-q * tt) - K * np.exp(-r * tt))
    j = np.argmax(g, axis=0)  # ties resolve to the earliest candidate (t = 0 first)
    cols = np.arange(K.size)
    t_opt, g_opt = tt[j, cols], g[j, cols]
    alive = g_opt > 0.0
    px = np.where(alive, g_opt, 0.0)
    dgdT = sign * (-q * S * math.exp(-q * T) + r * K * math.exp(-r * T))
    z = np.zeros_like(K)
    gamma = z.copy()
    interior = alive & (j == 2) & (t_opt > 0.0)  # j == 2 exists only when q != 0 and r != q
    if interior.any():
        gamma[interior] = sign * q * np.exp(-q * t_opt[interior]) / ((r - q) * S)
    out = dict(
        delta=np.where(alive, sign * np.exp(-q * t_opt), 0.0),
        gamma=gamma,
        vega=z.copy(),
        theta=np.where(alive & (j == 1), -dgdT, 0.0),
        rho=np.where(alive, sign * t_opt * K * np.exp(-r * t_opt), 0.0),
    )
    return px, out


def _zero_vol_american_value(S, K, T, r, q, right):
    """Value part of ``_zero_vol_american`` with K and T broadcasting against each other (S a
    scalar): max(0, g(0), g(T), g(t_c) when 0 < t_c < T). Used for the FDM American walls, where
    T is the vector of remaining times of the time slices."""
    K, T = np.broadcast_arrays(np.asarray(K, dtype=float), np.asarray(T, dtype=float))
    sign = 1.0 if right == "call" else -1.0

    def g(t):
        return sign * (S * np.exp(-q * t) - K * np.exp(-r * t))

    best = np.maximum(sign * (S - K), g(T))
    if q != 0.0 and r != q:
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            tc = np.log(r * K / (q * S)) / (r - q)
        inner = np.isfinite(tc) & (tc > 0.0) & (tc < T)
        best = np.where(inner, np.maximum(best, g(np.where(inner, tc, 0.0))), best)
    return np.maximum(best, 0.0)


def _degenerate(S, K, T, r, sigma, q, right, american, greeks):
    """T = 0 or sigma = 0 (S > 0): BSM limits for European, deterministic exercise for American
    with T > 0, and the American expiry limits for T = 0. Returns (price, greeks | None, note).

    American at T <= 1e-12 (the T -> 0+ limit of the American value): price max(European limit,
    intrinsic). In the money the option is exercised at once when g'(0) <= 0, with
    g(t) = phi (S e^{-qt} - K e^{-rt}) and g'(0) = phi (rK - qS); theta is then 0. Otherwise
    holding to expiry is optimal and theta = -g'(0), the European limit. delta = phi and
    gamma = vega = rho = 0 in the money; at or out of the money the European limits are kept.
    """
    if american and T > _TINY:
        px, g = _zero_vol_american(S, K, T, r, q, right)
        return px, (g if greeks else None), "sigma = 0 American: deterministic optimal exercise"
    from . import black_scholes as bs

    res = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
    px = np.broadcast_to(np.asarray(res.price, dtype=float), K.shape).astype(float)
    g = None
    if greeks:
        g = {}
        for f in _GREEK_FIELDS:
            v = getattr(res.greeks, f)
            v = np.nan if v is None else v
            g[f] = np.broadcast_to(np.asarray(v, dtype=float), K.shape).astype(float)
    if not american:
        return px, g, "degenerate T/sigma -> BSM limit (black_scholes)"
    sign = 1.0 if right == "call" else -1.0
    intrinsic = sign * (S - K)
    px = np.maximum(px, np.maximum(intrinsic, 0.0))
    if greeks:
        itm = intrinsic > 0.0
        gp0 = sign * (r * K - q * S)
        g["delta"] = np.where(itm, sign, g["delta"])
        g["theta"] = np.where(itm, np.where(gp0 > 0.0, -gp0, 0.0), g["theta"])
        for f in ("gamma", "vega", "rho"):
            g[f] = np.where(itm, 0.0, g[f])
    return px, g, "T = 0 American: expiry limits (theta 0 in the exercise region)"


def _merge_diagnostics(diags: list[dict]) -> dict:
    """Combine per-element diagnostics: a key keeps one value when every element agrees, else
    the list of per-element values (C order over the broadcast shape, NaN elements skipped)."""
    merged: dict = {}
    keys: list = []
    for d in diags:
        for k in d:
            if k not in keys:
                keys.append(k)
    for k in keys:
        vals = [d.get(k) for d in diags]
        try:
            same = all(v == vals[0] for v in vals)
        except (ValueError, TypeError):
            same = False
        merged[k] = vals[0] if same else vals
    return merged


def _broadcast_price(chain, S, K, T, r, sigma, q, greeks: bool):
    """Evaluate ``chain(S, K_vec, T, r, sigma, q) -> (price (m,), greeks dict | None, diag)``
    over the broadcast shape of (S, K, T, r, sigma, q). A scalar market prices all strikes in
    one call; otherwise one call per element. Elements with any NaN input are NaN and are not
    evaluated."""
    Ka = np.asarray(K, dtype=float)
    env = [np.asarray(x, dtype=float) for x in (S, T, r, sigma, q)]
    shape = np.broadcast_shapes(Ka.shape, *(e.shape for e in env))
    px = np.full(shape, np.nan)
    gk = {f: np.full(shape, np.nan) for f in _GREEK_FIELDS} if greeks else None
    diags: list[dict] = []
    if all(e.ndim == 0 for e in env):
        s, t, rr, sg, qq = (float(e) for e in env)
        kf = np.broadcast_to(Ka, shape).reshape(-1)
        ok = ~np.isnan(kf)
        if any(math.isnan(v) for v in (s, t, rr, sg, qq)):
            ok[:] = False
        if ok.any():
            p, g, d = chain(s, kf[ok].copy(), t, rr, sg, qq)
            px.reshape(-1)[ok] = p
            if greeks:
                for f in _GREEK_FIELDS:
                    gk[f].reshape(-1)[ok] = g[f]
            diags.append(d)
        diag = diags[0] if diags else {}
    else:
        b = np.broadcast_arrays(Ka, *env)
        for idx in np.ndindex(shape):
            k, s, t, rr, sg, qq = (float(a[idx]) for a in b)
            if any(math.isnan(v) for v in (k, s, t, rr, sg, qq)):
                continue
            p, g, d = chain(s, np.array([k]), t, rr, sg, qq)
            px[idx] = p[0]
            if greeks:
                for f in _GREEK_FIELDS:
                    gk[f][idx] = g[f][0]
            diags.append(d)
        diag = _merge_diagnostics(diags)
        diag["elementwise"] = True
    if not diags:
        diag["note"] = "every element has a NaN input; outputs are NaN"
    return px, gk, diag


def _result(px: np.ndarray, gk: dict | None, diag: dict) -> PricingResult:
    """PricingResult with the broadcast shape. A result with ONE element (all-scalar inputs, a
    one-element strike, any all-size-1 broadcast) is a Python float, exactly as before Phase 1;
    a unified return-shape rule across pricers is a Phase-2 owner decision."""
    if px.size == 1:
        price = float(px.reshape(-1)[0])
        gk = None if gk is None else {f: float(np.asarray(v).reshape(-1)[0])
                                      for f, v in gk.items()}
    else:
        price = px
    gv = None if gk is None else GreekVector(**gk)
    return PricingResult(price, gv, diagnostics=diag)


# ---------------------------------------------------------------------------
# lattice
# ---------------------------------------------------------------------------


def _peizer_pratt_2(z: float, n: int) -> float:
    """Peizer-Pratt method-2 inversion used by Leisen-Reimer."""
    a = z / (n + 1.0 / 3.0 + 0.1 / (n + 1.0))
    return 0.5 + np.sign(z) * 0.5 * np.sqrt(max(0.0, 1.0 - np.exp(-a * a * (n + 1.0 / 6.0))))


class _LatticeError(ValueError):
    """The no-arbitrage band d < e^{(r-q)dt} < u cannot be met for these inputs and steps."""


_FLOAT_CHECKS = 64  # bounded floating-point re-check above the analytic CRR minimum


def _crr_ud(T, r, q, sigma, steps):
    dt = T / steps
    u = math.exp(sigma * math.sqrt(dt))
    return dt, u, 1.0 / u, math.exp((r - q) * dt)


def _crr_params(T, r, q, sigma, steps):
    """CRR u, d, p. Raises ``_LatticeError`` (a ValueError) at once when the band fails: with
    the analytic minimum n_min = floor(T (r-q)^2 / sigma^2) + 1 when a step count within
    ``_FLOAT_CHECKS`` of it passes the floating-point check (the bound may sit on an integer),
    otherwise saying that sigma is below the lattice resolution (u and e^{(r-q)dt} agree to
    rounding, so the band cannot be met reliably in floating point). Never searches
    unboundedly."""
    dt, u, d, growth = _crr_ud(T, r, q, sigma, steps)
    if d < growth < u:
        return dt, u, d, (growth - d) / (u - d)
    bound = T * (r - q) ** 2 / sigma**2
    n_ok = None
    if math.isfinite(bound) and steps <= bound:  # more steps can help
        n_min = math.floor(bound) + 1
        for n in range(n_min, n_min + _FLOAT_CHECKS):
            _, uu, dd, gg = _crr_ud(T, r, q, sigma, n)
            if dd < gg < uu:
                n_ok = n
                break
    if n_ok is not None:
        raise _LatticeError(
            "CRR no-arbitrage violated: need d < e^{(r-q)dt} < u, i.e. steps > T(r-q)^2/sigma^2 = "
            f"{bound:.6g}; use steps >= {n_ok} (got steps={steps})"
        )
    if math.isfinite(bound) and steps <= bound:
        where = (f"analytically it needs steps >= {math.floor(bound) + 1}, but there (and for "
                 f"{_FLOAT_CHECKS} step counts above)")
    else:
        where = f"it holds analytically at steps={steps}, but there"
    raise _LatticeError(
        "CRR no-arbitrage violated: need d < e^{(r-q)dt} < u, i.e. steps > T(r-q)^2/sigma^2 = "
        f"{bound:.6g}; {where} u = e^{{sigma sqrt(dt)}} and e^{{(r-q)dt}} agree to "
        f"floating-point rounding: sigma = {sigma:.3g} is below the lattice resolution and the "
        "band cannot be met reliably in floating point. Use a larger sigma, or the sigma -> 0 "
        "limit (sigma <= 1e-12, or black_scholes for European)"
    )


def _rollback(S, K_row, r, steps, right, american, u, d, p, dt):
    """K_row: shape (1, m). Returns V0 (m,) and the node values at steps 1 and 2 (or None)."""
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    ST = S * u**j * d ** (steps - j)
    sign = 1.0 if right == "call" else -1.0
    V = np.maximum(sign * (ST[:, None] - K_row), 0.0)  # (steps+1, m)
    keep1 = keep2 = None
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])  # (i+1, m)
        if american:
            Si = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            V = np.maximum(V, np.maximum(sign * (Si[:, None] - K_row), 0.0))
        if i == 2:
            keep2 = V.copy()
        elif i == 1:
            keep1 = V.copy()
    return V[0], keep1, keep2


def _price_single_lr(S, K, T, r, q, sigma, steps, right, american):
    """Leisen-Reimer: strike-dependent u, d, p; steps forced odd."""
    n = steps if steps % 2 == 1 else steps + 1
    dt = T / n
    sqT = math.sqrt(T)
    d1 = (math.log(S / K) + (r - q + 0.5 * sigma**2) * T) / (sigma * sqT)
    d2 = d1 - sigma * sqT
    p = float(_peizer_pratt_2(d2, n))
    pst = float(_peizer_pratt_2(d1, n))
    growth = math.exp((r - q) * dt)
    # check before dividing: p (or p*) rounds to 0 or 1 when |d1|, |d2| are huge (tiny sigma)
    if not (0.0 < p < 1.0 and 0.0 < pst < 1.0):
        raise _LatticeError(
            "no-arbitrage violated in the Leisen-Reimer parameterization: the inverted "
            f"probabilities p = {p:.3g}, p* = {pst:.3g} are not inside (0, 1) (sigma sqrt(T) = "
            f"{sigma * sqT:.3g} is below the lattice resolution for this moneyness)")
    u = growth * pst / p
    d = (growth - p * u) / (1.0 - p)
    if not (d < growth < u):
        raise _LatticeError("no-arbitrage violated in the Leisen-Reimer parameterization: "
                            "need d < e^{(r-q)dt} < u")
    V0, k1, k2 = _rollback(S, np.array([[K]]), r, n, right, american, u, d, p, dt)
    return float(V0[0]), (S, u, d, dt, k1, k2, V0), n


def _tree_greeks(S, u, d, dt, keep1, keep2, V0):
    """Delta/gamma from steps 1-2 node values; theta from the recombining centre node two steps
    in (same spot when u*d = 1, i.e. CRR; returns theta None otherwise)."""
    Su, Sd = S * u, S * d
    delta = (keep1[1] - keep1[0]) / (Su - Sd)
    Suu, Smid, Sdd = S * u * u, S * u * d, S * d * d
    d_up = (keep2[2] - keep2[1]) / (Suu - Smid)
    d_dn = (keep2[1] - keep2[0]) / (Smid - Sdd)
    gamma = (d_up - d_dn) / (0.5 * (Suu - Sdd))
    if abs(Smid - S) / S < 1e-9:  # CRR recombines to spot
        theta = (keep2[1] - V0) / (2.0 * dt)  # (V(t=2dt) - V(t=0))/(2dt) = dV/dt
    else:
        theta = None
    return delta, gamma, theta


def _theta_step(T: float) -> float:
    """Re-pricing theta step h_T = min(max(1e-4, 1e-3 T), 0.01 T): a central stencil
    [T - h_T, T + h_T] never crosses expiry and its bias stays ~h_T^2/(8 T^2) <= 1.25e-5
    relative near expiry (ERRATA MS-27; h_T = T/2 left ~3.5%)."""
    return min(max(1e-4, 1e-3 * T), 0.01 * T)


def _fd1(name, base, up, dn, x, x_up, x_dn, warns):
    """First derivative from bump legs, elementwise: central (up - dn)/(x_up - x_dn) where both
    legs exist; one-sided against ``base`` where one leg is NaN because the model cannot be
    evaluated there (lattice no-arbitrage band / unresolvable FDM grid); NaN where both are.
    Every fallback is recorded in ``warns``. Arithmetic on NaN raises no RuntimeWarning."""
    base, up, dn = (np.asarray(v, dtype=float) for v in (base, up, dn))
    ok_u, ok_d = np.isfinite(up), np.isfinite(dn)
    out = (up - dn) / (x_up - x_dn)
    fwd = (up - base) / (x_up - x)
    bwd = (base - dn) / (x - x_dn)
    out = np.where(ok_u & ok_d, out, np.where(ok_u, fwd, np.where(ok_d, bwd, np.nan)))
    live = np.isfinite(base)
    one = int(np.count_nonzero((ok_u ^ ok_d) & live))
    none = int(np.count_nonzero(~ok_u & ~ok_d & live))
    if one:
        warns.append(f"{name}: one-sided difference at {one} element(s) (a bump leg is outside "
                     "the model's valid region: lattice no-arbitrage band or FDM resolution)")
    if none:
        warns.append(f"{name}: NaN at {none} element(s) (both bump legs invalid)")
    return out


def _chain(S, K, T, r, sigma, q, right, american, steps, method, greeks, nan_on_fail=False):
    """Scalar market, 1-D vector of non-NaN strikes -> (price (m,), greeks dict | None, diag).
    ``nan_on_fail`` (bump legs only): strikes whose lattice violates the no-arbitrage band are
    NaN instead of raising, so the caller can fall back to a one-sided difference."""
    diag = {"model": f"binomial_{method}", "steps": steps}
    if S == 0.0:
        px, g = _spot_zero_limit(K, T, r, q, right, american)
        diag["note"] = "S = 0 limit"
        return px, (g if greeks else None), diag
    if T <= _TINY or sigma <= _TINY:
        px, g, note = _degenerate(S, K, T, r, sigma, q, right, american, greeks)
        diag["note"] = note
        return px, g, diag

    g = None
    if method == "crr":
        try:
            dt, u, d, p = _crr_params(T, r, q, sigma, steps)
        except _LatticeError as exc:
            if not nan_on_fail:
                raise ValueError(str(exc)) from None
            return np.full(K.size, np.nan), None, diag
        px, k1, k2 = _rollback(S, K[None, :], r, steps, right, american, u, d, p, dt)
        if greeks:
            delta, gamma, theta = _tree_greeks(S, u, d, dt, k1, k2, px)
            g = dict(delta=delta, gamma=gamma, theta=theta)
    else:
        px = np.full(K.size, np.nan)
        dl, gm = np.empty(K.size), np.empty(K.size)
        n_eff = steps if steps % 2 == 1 else steps + 1
        for i, k in enumerate(K):
            try:
                px[i], pack, n_eff = _price_single_lr(S, float(k), T, r, q, sigma, steps, right,
                                                      american)
            except _LatticeError as exc:
                if not nan_on_fail:
                    raise ValueError(str(exc)) from None
                continue
            if greeks:
                dl[i], gm[i], _ = (float(np.asarray(v).ravel()[0]) if v is not None else None
                                   for v in _tree_greeks(*pack))
        diag["steps_effective"] = n_eff
        if greeks:
            # LR does not recombine to spot: central T bump that stays before expiry, with
            # h_T <= 0.01 T (ERRATA MS-23, MS-27)
            T_up, T_dn, _ = central_bump(T, _theta_step(T), lower=0.0)
            g = dict(delta=dl, gamma=gm)

    if greeks:
        warns: list = []
        s_up, s_dn, _ = central_bump(sigma, max(1e-4, 1e-3 * sigma), lower=0.0)
        r_up, r_dn, _ = central_bump(r, 1e-4)

        def leg(**kw):
            a = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q, right=right, american=american,
                     steps=steps, method=method, greeks=False, nan_on_fail=True)
            a.update(kw)
            return _chain(**a)[0]

        if method == "lr":  # theta = dV/dt = -dV/dT
            g["theta"] = -_fd1("theta", px, leg(T=T_up), leg(T=T_dn), T, T_up, T_dn, warns)
        g["vega"] = _fd1("vega", px, leg(sigma=s_up), leg(sigma=s_dn), sigma, s_up, s_dn, warns)
        g["rho"] = _fd1("rho", px, leg(r=r_up), leg(r=r_dn), r, r_up, r_dn, warns)
        if warns:
            diag["warnings"] = warns
    return px, g, diag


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
    """Binomial (CRR or Leisen-Reimer) price of a European or American vanilla option.

    Inputs broadcast; the result has the broadcast shape (a float for all-scalar inputs). Greeks are
    raw calculus (theta = dV/dt per calendar year, vega per 1.00 sigma) and attached only when
    ``greeks=True``. See the module docstring for equations, limits and limitations.
    """
    check_right(right)
    check_style(style)
    if method not in _METHODS:
        raise ValueError(f"method must be 'crr' or 'lr', got {method!r}")
    if greeks:
        steps = _check_count("steps", steps, 3,
                             " when greeks=True (tree Greeks read the nodes at steps 1 and 2)")
    else:
        steps = _check_count("steps", steps, 1)
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    american = style == "american"

    def chain(s, k, t, rr, sg, qq):
        return _chain(s, k, t, rr, sg, qq, right, american, steps, method, greeks)

    px, gk, diag = _broadcast_price(chain, S, K, T, r, sigma, q, greeks)
    return _result(px, gk, diag)
