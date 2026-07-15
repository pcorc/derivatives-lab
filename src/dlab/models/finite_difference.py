"""Finite-difference theta-scheme solver — Model 4.

Log-space x = ln S (constant coefficients), theta-family time stepping:
theta=0 explicit, 1 implicit, 0.5 Crank-Nicolson (default), with Rannacher
start-up (first two steps implicit) to kill payoff-kink oscillation.

Bug-catalog carry-forwards (#7-8, master doc §5.4):
- VOL-AWARE domain: half-width = max(5*sigma*sqrt(T), |ln(K/S)| + 3*sigma*sqrt(T))
  so the boundaries never sit inside the region where the option has value —
  never a hard-coded dx that ignores sigma and T.
- Theta returned in TRADING convention dV/dt (calendar decay), documented at
  the API boundary.
- Banded solver (scipy.linalg.solve_banded), multiple strikes as multiple RHS
  columns on one shared grid (chain-vectorized).
- Greeks read OFF THE GRID (delta/gamma central differences at t=0, theta from
  the first two time slices) — smoother and cheaper than re-solve bumps;
  vega/rho re-solve only when greeks=True.
- American exercise: projection V = max(V, intrinsic) after each step (PSOR is
  the Phase-4 upgrade).
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded

from ..core.result import GreekVector, PricingResult

_TINY = 1e-12


def price(
    S,
    K,
    T,
    r,
    sigma,
    q=0.0,
    right: str = "call",
    style: str = "european",
    n_space: int = 401,
    n_time: int = 200,
    scheme: str = "crank_nicolson",
    rannacher: bool = True,
    greeks: bool = False,
) -> PricingResult:
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    theta_s = {"explicit": 0.0, "implicit": 1.0, "crank_nicolson": 0.5}[scheme]
    american = style == "american"
    K = np.atleast_1d(np.asarray(K, dtype=float))
    S, T, r, sigma, q = (float(x) for x in (S, T, r, sigma, q))
    if T <= _TINY or sigma <= _TINY:
        from . import black_scholes as bs

        res = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
        res.diagnostics["model"] = "finite_difference"
        return _maybe_scalar(res, K)

    # ---- grid (x centered on ln S, S on-grid via odd n_space) ----
    if n_space % 2 == 0:
        n_space += 1
    x0 = np.log(S)
    half = max(5.0 * sigma * np.sqrt(T), np.max(np.abs(np.log(K / S))) + 3.0 * sigma * np.sqrt(T))
    x = np.linspace(x0 - half, x0 + half, n_space)
    dx = x[1] - x[0]
    Sx = np.exp(x)
    dt = T / n_time
    nu = r - q - 0.5 * sigma**2

    diag = {"model": "finite_difference", "scheme": scheme, "n_space": n_space,
            "n_time": n_time, "domain_halfwidth": half}
    if scheme == "explicit":
        lim = dx * dx / (sigma * sigma + _TINY)
        if dt > lim:
            diag["stability_warning"] = (
                f"explicit scheme unstable: dt={dt:.3g} > dx^2/sigma^2={lim:.3g}"
            )

    sign = 1.0 if right == "call" else -1.0
    payoff = np.maximum(sign * (Sx[:, None] - K[None, :]), 0.0)  # (n_space, nK)
    V = payoff.copy()

    # spatial operator L on interior nodes: L V = .5 s^2 Vxx + nu Vx - r V
    a = 0.5 * sigma**2 / dx**2 - nu / (2 * dx)  # sub
    b = -(sigma**2) / dx**2 - r                 # diag
    c = 0.5 * sigma**2 / dx**2 + nu / (2 * dx)  # super
    n_int = n_space - 2

    def bc(tau):  # Dirichlet asymptotics at remaining time tau; (2, nK)
        if right == "call":
            lo = np.zeros_like(K)
            hi = Sx[-1] * np.exp(-q * tau) - K * np.exp(-r * tau)
        else:
            lo = K * np.exp(-r * tau) - Sx[0] * np.exp(-q * tau)
            hi = np.zeros_like(K)
        if american:  # exercise floor at the walls too
            lo = np.maximum(lo, np.maximum(sign * (Sx[0] - K), 0.0))
            hi = np.maximum(hi, np.maximum(sign * (Sx[-1] - K), 0.0))
        return lo, hi

    def banded_lhs(th):
        ab = np.zeros((3, n_int))
        ab[0, 1:] = -th * dt * c
        ab[1, :] = 1.0 - th * dt * b
        ab[2, :-1] = -th * dt * a
        return ab

    ab_theta = banded_lhs(theta_s)
    ab_impl = banded_lhs(1.0)

    slices = []  # keep last two time slices at S-column for theta
    n_rann = 2 if (rannacher and scheme == "crank_nicolson") else 0
    for m in range(n_time):
        th = 1.0 if m < n_rann else theta_s
        ab = ab_impl if th == 1.0 else (banded_lhs(0.0) if th == 0.0 else ab_theta)
        tau_next = T - (m + 1) * dt  # remaining time at the slice being computed
        lo, hi = bc(tau_next)
        Vi = V[1:-1]
        rhs = Vi + (1.0 - th) * dt * (
            a * V[:-2] + b * Vi + c * V[2:]
        )
        # boundary contributions: the (1-th) explicit part is already in the
        # rhs via V[:-2]/V[2:]; only the implicit side's known boundary values
        # move across (LHS row for node 1 references V_0^{new} = lo, etc.)
        rhs[0] += th * dt * a * lo
        rhs[-1] += th * dt * c * hi
        if th == 0.0:
            Vn = rhs
        else:
            Vn = solve_banded((1, 1), ab, rhs)
        V = np.vstack([lo[None, :], Vn, hi[None, :]])
        if american:
            V = np.maximum(V, payoff)
        if m >= n_time - 2:
            slices.append(V.copy())

    i0 = n_space // 2  # ln S sits exactly here
    px = V[i0]

    gv = None
    if greeks:
        # grid-read delta/gamma (central, in S via chain rule from x-grid)
        dVdx = (V[i0 + 1] - V[i0 - 1]) / (2 * dx)
        d2Vdx2 = (V[i0 + 1] - 2 * V[i0] + V[i0 - 1]) / dx**2
        delta = dVdx / S
        gamma = (d2Vdx2 - dVdx) / S**2
        # theta = dV/dt: slices[-2] is one time-step EARLIER in calendar time
        # ... marching backward: last computed slice is t=0; previous is t=dt.
        V_t_dt = slices[0][i0] if len(slices) == 2 else px
        theta_g = (V_t_dt - px) / dt  # (V(t=dt) - V(t=0))/dt = dV/dt
        hv, hr = max(1e-4, 1e-3 * sigma), 1e-4
        up_v = price(S, K, T, r, sigma + hv, q, right, style, n_space, n_time, scheme, rannacher).price
        dn_v = price(S, K, T, r, max(sigma - hv, 1e-8), q, right, style, n_space, n_time, scheme, rannacher).price
        up_r = price(S, K, T, r + hr, sigma, q, right, style, n_space, n_time, scheme, rannacher).price
        dn_r = price(S, K, T, r - hr, sigma, q, right, style, n_space, n_time, scheme, rannacher).price
        vega = (np.atleast_1d(up_v) - np.atleast_1d(dn_v)) / (2 * hv)
        rho_ = (np.atleast_1d(up_r) - np.atleast_1d(dn_r)) / (2 * hr)
        gv = GreekVector(delta=delta, gamma=gamma, vega=vega, theta=theta_g, rho=rho_)

    res = PricingResult(px, gv, diagnostics=diag)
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
