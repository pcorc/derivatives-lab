"""Finite-difference theta-scheme solver — Model 4.

Purpose: European and American vanillas from the Black-Scholes PDE on a uniform log-spot grid, one
shared grid for a whole strike chain, with grid-read Greeks.

Equations: in x = ln S and remaining time tau = T - t the PDE has constant coefficients,
  dV/dtau = 1/2 sigma^2 V_xx + nu V_x - r V,   nu = r - q - sigma^2/2.
Central differences on n_space nodes (odd, so ln S sits on the centre node) give the tridiagonal
weights a = sigma^2/(2dx^2) - nu/(2dx), b = -sigma^2/dx^2 - r, c = sigma^2/(2dx^2) + nu/(2dx).
theta-family stepping in tau: 0 explicit, 1 fully implicit, 0.5 Crank-Nicolson (default) with
Rannacher start-up (first two steps implicit) to damp the payoff-kink oscillation. American exercise
by projection V = max(V, intrinsic) after each step.
- Cell Peclet number Pe = |nu| dx / sigma^2. a, c >= 0 (no negative off-diagonal weight) iff
  Pe <= 1 (the classical "cell Reynolds number <= 2" for D = sigma^2/2).
- Domain: half-width L = max(5 sigma sqrt(T), max_K |ln(K/S)| + 3 sigma sqrt(T)) around ln S
  (vol-aware; dx = 2L/(n_space - 1)). American: when the perpetual early-exercise boundary
  S_inf = K g/(g - 1) (g the root of 1/2 sigma^2 g^2 + nu g - r = 0 that is < 0 for puts, r > 0,
  and > 1 for calls, q > 0; S_inf bounds the finite-maturity boundary from the far side) lies
  within the drift footprint |nu| T + 5 sigma sqrt(T), L is widened to |ln(S/S_inf)| +
  sigma sqrt(T) so the exercise region (where V = intrinsic exactly) reaches the wall.
- Dirichlet walls at the slice's remaining time tau (ERRATA MS-22), equal to the sigma -> 0
  value at the wall node: European max(phi (S_w e^{-q tau} - K e^{-r tau}), 0) (the deep in/out
  of the money asymptote, never negative, exact as sigma -> 0); American the deterministic
  optimal-exercise value max_{t <= tau} e^{-rt} payoff(S_w e^{(r-q)t}) (>= intrinsic and >= the
  European wall).
- Explicit stability (ERRATA MS-06, MS-30): all three explicit weights must be >= 0:
  p_d = dt a, p_u = dt c (i.e. Pe <= 1, dx <= sigma^2/|nu|) and p_m = 1 + dt b
  (dt (sigma^2/dx^2 + r) <= 1). With nonnegative weights summing to 1 - r dt the scheme is
  monotone and max-norm stable; this implies the von Neumann conditions
  dt (sigma^2/dx^2 + r/2) <= 1 and dt nu^2 <= sigma^2, so no further condition is needed.
  A violation on the price or on any Greek bump leg raises ValueError naming the minimum
  n_space (ceil(2 L |nu| / sigma^2) + 1, odd) and/or n_time.
- Implicit / CN: 1 < Pe <= 3 runs and sets ``diagnostics["monotonicity_warning"]`` (naming the
  negative weight: p_d when nu > 0, p_u when nu < 0). Pe > 3 cannot be resolved on this grid
  (measured on 360 chain cells: errors grow ~linearly with Pe and reach the time value
  0.4 S sigma sqrt(T) beyond Pe ~ 5): price and Greeks are NaN with ``diagnostics["error"]``
  naming the n_space that gives Pe <= 1. The cut at 3 (not 1) keeps the coarse grids of the
  bug-catalog domain test (Pe 2.5 at n_space = 101) usable.
- Accuracy gate, per strike, after the solve (NaN + ``diagnostics["error"]``): (i) when
  dx > sigma sqrt(T) (a chain whose far strikes set the domain) strikes within 3 dx of the
  forward, |ln(S/K) + nu T| < 3 dx, have an unresolved kink (measured: up to 7% of
  S sigma sqrt(T) at dx = sigma sqrt(T), 40%, i.e. the whole time value, at dx >> sigma sqrt(T);
  strikes farther out stay within 0.4%); (ii) when Pe > 1, prices outside the static no-arbitrage
  bounds (European: forward intrinsic and S e^{-qT} / K e^{-rT}; American: the deterministic
  exercise value and S max(1, e^{-qT}) / K max(1, e^{-rT}), ERRATA MS-28) by more than
  1e-3 S e^{-qT} sigma sqrt(T) + 1e-6 max(S, K), e.g. a put of 0.085 returned as -0.090.
- sigma sqrt(T) <= 1e-6 (and sigma <= 1e-12, T <= 1e-12) returns the sigma -> 0 / T -> 0 limits
  shared with ``dlab.models.binomial``: European via the closed form (``black_scholes``, exact),
  American by deterministic optimal exercise (the time value dropped is of order
  S sigma sqrt(T) <= 1e-6 S). Below this threshold the drift footprint |nu| T is far wider than
  any affordable grid resolves.
Greeks (raw calculus, opt-in, docs/conventions.md §2): delta and gamma by central differences on the
final slice (chain rule from x to S); theta = dV/dt per calendar year = -dV/dtau, read from the last
three time slices with the second-order one-sided formula -(3V_T - 4V_{T-dt} + V_{T-2dt})/(2dt)
(needs n_time >= 3; its step is the grid's own dt = T/n_time, so the stencil spans 2T/n_time and its
error falls with the grid, unlike a fixed re-pricing bump); vega (per 1.00 sigma) and rho (per 1.00
r, q fixed) by central re-solves on the SAME grid, divided by the width actually taken
(``central_bump``; the sigma leg is clipped at 0). A bump leg that the grid cannot resolve (NaN by
the Pe > 3 rule or the accuracy gate) falls back to a one-sided difference, recorded in
``diagnostics["warnings"]``; Greeks of a NaN price are NaN.
Units: T in years (ACT/365F), r, q, sigma annualized decimals.

Inputs: S, K, T, r, sigma, q broadcast; a scalar market with an array of strikes is solved on one
grid (multiple right-hand sides), heterogeneous markets by an element loop. The result has the
broadcast shape; a one-element result is a Python float (the pre-Phase-1 rule, see
``binomial._result``). ValueError for S < 0, K <= 0, T < 0, sigma < 0, unknown right/style/scheme,
n_space < 3, n_time < 1 (< 3 with greeks). NaN inputs give NaN outputs (price and Greeks). Limits:
S = 0, T = 0 and sigma = 0 use the same closed limits as ``dlab.models.binomial`` (European
sigma = 0 / T = 0 via ``black_scholes``; American sigma = 0 by deterministic optimal exercise,
American T = 0 by the expiry limits with theta 0 in the exercise region).

Sources: SPEC_DERIVATIVES_LAB §3.4 (log-space theta-scheme, Rannacher, American projection);
ERRATA MS-06 and MS-30 (explicit: all weights p_u, p_m, p_d >= 0), MS-22 (boundary at tau),
MS-28 (American upper bounds, used by the accuracy gate); IMPLEMENTATION_PLAN §1.2 (BC at calendar
time, explicit garbage, clipped bumps divided by 2h).

Limitations:
- Central differencing in x is not monotone for 1 < Pe <= 3 (flagged; measured errors up to ~8%
  of S sigma sqrt(T) on coarse grids, and small negative values within the gate tolerance); no
  upwinding is offered: monotone upwind or exponentially fitted schemes add numerical variance
  ~|nu| dx (sigma_eff^2 = Pe coth(Pe) sigma^2), which misprices options near the forward by more
  than the central scheme does and, for the fitted scheme, breaks the exact drift of S (in-the-
  money error S (sigma_eff^2 - sigma^2) T / 2). Pe > 3 returns NaN; refine n_space.
- The European domain is not widened for drift: the walls carry the sigma -> 0 value, which is
  exact on the inflow side (the drift carries the wall's forward away from the strikes) and only
  felt through a boundary layer of width ~sigma^2/|nu| on the outflow side. Widening by |nu| T
  was less accurate at fixed n_space because dx grows.
- American: the domain is widened to reach the perpetual boundary only when that boundary lies
  within the drift footprint; otherwise the wall value is the deterministic (sigma = 0) American
  value, which omits the wall's own sigma-premium. Band exercise regions (r < 0 puts with q < r,
  q < 0 calls with r < q) are not specially handled. American exercise by projection is first
  order in dt near the free boundary (PSOR is Phase 4).
- One grid per strike chain: L covers the farthest strike, so each strike's price (and error)
  depends on the other strikes in the call (ATM S = K = 100, T = 1, r = 5%, sigma = 20%:
  10.44997 alone, 10.44579 in a chain with K = 1000; BSM 10.45058); with tiny sigma sqrt(T) the
  near-forward strikes of a wide chain can be NaN (accuracy gate (i)) although each alone is fine.
- CN accuracy is O(dx^2 + dt^2) only when the strike sits on (or the error is averaged over) grid
  nodes; off-node strikes see an O(dx^2) kink error that oscillates with the strike position.
- The element loop solves one grid per element: heterogeneous arrays cost one solve (five with
  greeks) per element.
- Infinite inputs (S, K, T, sigma or r = +-inf) are outside the input policy and not specially
  handled (they reach scipy or numpy errors); the policy item is open for Phase 2 (validate.py).
- Shares private helpers with ``dlab.models.binomial`` (limits, broadcasting, result shape, bump
  fallback); they move to ``dlab._util`` in Phase 2.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.linalg import solve_banded

from .._util.validate import central_bump, check_lognormal_inputs, check_right, check_style
from ..core.result import PricingResult
from .binomial import (
    _GREEK_FIELDS,
    _broadcast_price,
    _check_count,
    _degenerate,
    _fd1,
    _result,
    _spot_zero_limit,
    _zero_vol_american_value,
)

_TINY = 1e-12
_VOL_FLOOR = 1e-6   # sigma sqrt(T) at or below which the sigma -> 0 limit is returned
_PE_MAX = 3.0       # cell Peclet number above which implicit / CN return NaN
_SCHEMES = {"explicit": 0.0, "implicit": 1.0, "crank_nicolson": 0.5}


def _is_limit(T, sigma) -> bool:
    """T -> 0 or sigma -> 0 regime handled by the closed limits (no grid)."""
    return T <= _TINY or sigma <= _TINY or sigma * math.sqrt(T) <= _VOL_FLOOR


def _perpetual_boundary(K, r, q, sigma, right):
    """Perpetual American exercise boundary S_inf = K g/(g - 1), or None when there is none.

    g solves 1/2 sigma^2 g^2 + (r - q - sigma^2/2) g - r = 0: the negative root for a put
    (needs r > 0), the root > 1 for a call (needs q > 0). Roots by the cancellation-free form.
    """
    if (right == "put" and not r > 0.0) or (right == "call" and not q > 0.0):
        return None
    a, b, c = 0.5 * sigma**2, r - q - 0.5 * sigma**2, -r
    disc = b * b - 4.0 * a * c
    if not disc >= 0.0:
        return None
    qq = -0.5 * (b + math.copysign(math.sqrt(disc), b if b != 0.0 else 1.0))
    roots = [qq / a, c / qq] if qq != 0.0 else []
    if right == "put":
        g = [x for x in roots if x < 0.0]
    else:
        g = [x for x in roots if x > 1.0]
    if not g:
        return None
    return K * g[0] / (g[0] - 1.0)


def _halfwidth(S, K, T, sigma, r, q, right, american):
    w = sigma * math.sqrt(T)
    half = max(5.0 * w, float(np.max(np.abs(np.log(K / S)))) + 3.0 * w)
    if american:
        kref = float(np.min(K)) if right == "put" else float(np.max(K))
        sb = _perpetual_boundary(kref, r, q, sigma, right)
        if sb is not None:
            need = (math.log(S / sb) if right == "put" else math.log(sb / S)) + w
            reach = abs(r - q - 0.5 * sigma**2) * T + 5.0 * w
            if need <= reach:  # the boundary can matter: put the wall inside the exercise region
                half = max(half, need)
    return half


def _n_space_monotone(half, nu, sigma) -> int:
    """Smallest odd n_space with dx = 2 half/(n_space - 1) <= sigma^2/|nu| (cell Peclet <= 1)."""
    n = math.ceil(2.0 * half * abs(nu) / sigma**2) + 1
    return n + 1 - n % 2


def _negative_weight(nu) -> str:
    return "p_d" if nu > 0.0 else "p_u"


def _explicit_guard(T, sigma, r, q, half, n_time, n_space, leg="price"):
    """Raise unless all explicit weights are >= 0 (ERRATA MS-06, MS-30)."""
    dx = 2.0 * half / (n_space - 1)
    nu = r - q - 0.5 * sigma**2
    k = sigma**2 / dx**2 + r
    c = (T / n_time) * k
    pe = abs(nu) * dx / sigma**2
    tag = "" if leg == "price" else f" on the {leg} (sigma={sigma:.6g}, r={r:.6g})"
    if pe > 1.0 + 1e-12:
        ns = _n_space_monotone(half, nu, sigma)
        dxm = 2.0 * half / (ns - 1)
        nt = max(1, math.ceil(T * (sigma**2 / dxm**2 + r) / (1.0 + 1e-12)))
        raise ValueError(
            f"explicit scheme not monotone{tag}: cell Peclet |nu| dx/sigma^2 = {pe:.4g} > 1 makes "
            f"the weight {_negative_weight(nu)} negative (ERRATA MS-06, MS-30: explicit needs "
            f"p_u, p_m, p_d >= 0); use n_space >= {ns} and n_time >= {nt} (at that n_space), "
            "or scheme='crank_nicolson'"
        )
    if c > 1.0 + 1e-12:
        n_min = max(1, math.ceil(T * k / (1.0 + 1e-12)))
        raise ValueError(
            f"explicit scheme unstable{tag}: dt*(sigma^2/dx^2 + r) = {c:.4g} > 1 (centre weight "
            f"p_m < 0; positivity / von Neumann bound, ERRATA MS-06); use n_time >= {n_min} for "
            f"n_space={n_space}, or scheme='crank_nicolson'"
        )


def _solve(S, K, T, r, sigma, q, right, american, n_space, n_time, theta_s, rannacher, half):
    """March the theta-scheme from tau = 0 to tau = T. Returns the final grid (n_space, m), the
    centre-node values at tau = T - 2dt, T - dt, T (as far as they exist) and dx."""
    x0 = math.log(S)
    x = np.linspace(x0 - half, x0 + half, n_space)
    dx = x[1] - x[0]
    Sx = np.exp(x)
    dt = T / n_time
    nu = r - q - 0.5 * sigma**2
    i0 = n_space // 2  # ln S sits exactly here

    sign = 1.0 if right == "call" else -1.0
    payoff = np.maximum(sign * (Sx[:, None] - K[None, :]), 0.0)  # (n_space, m)
    V = payoff.copy()

    a = 0.5 * sigma**2 / dx**2 - nu / (2 * dx)  # sub-diagonal
    b = -(sigma**2) / dx**2 - r                 # diagonal
    c = 0.5 * sigma**2 / dx**2 + nu / (2 * dx)  # super-diagonal
    n_int = n_space - 2

    # walls: sigma -> 0 value at the wall nodes at each slice's REMAINING time tau (MS-22),
    # rows m = 0..n_time-1 hold tau = (m + 1) dt; each (n_time, n_strikes)
    taus = (np.arange(n_time) + 1.0)[:, None] * dt
    if american:
        wall_lo = _zero_vol_american_value(Sx[0], K[None, :], taus, r, q, right)
        wall_hi = _zero_vol_american_value(Sx[-1], K[None, :], taus, r, q, right)
    else:
        dq, dr = np.exp(-q * taus), np.exp(-r * taus)
        wall_lo = np.maximum(sign * (Sx[0] * dq - K[None, :] * dr), 0.0)
        wall_hi = np.maximum(sign * (Sx[-1] * dq - K[None, :] * dr), 0.0)

    def banded_lhs(th):
        ab = np.zeros((3, n_int))
        ab[0, 1:] = -th * dt * c
        ab[1, :] = 1.0 - th * dt * b
        ab[2, :-1] = -th * dt * a
        return ab

    lhs = {theta_s: banded_lhs(theta_s), 1.0: banded_lhs(1.0)}
    n_rann = 2 if (rannacher and theta_s == 0.5) else 0
    centre = []
    for m in range(n_time):
        th = 1.0 if m < n_rann else theta_s
        lo, hi = wall_lo[m], wall_hi[m]  # remaining time (m + 1) dt of the new slice
        Vi = V[1:-1]
        rhs = Vi + (1.0 - th) * dt * (a * V[:-2] + b * Vi + c * V[2:])
        if th > 0.0:
            # implicit side: the new wall values are known; move them to the right-hand side
            rhs[0] += th * dt * a * lo
            rhs[-1] += th * dt * c * hi
            Vn = solve_banded((1, 1), lhs[th], rhs)
        else:
            Vn = rhs
        V = np.vstack([lo[None, :], Vn, hi[None, :]])
        if american:
            V = np.maximum(V, payoff)
        if m >= n_time - 3:
            centre.append(V[i0].copy())
    return V, centre, dx


def _chain(S, K, T, r, sigma, q, right, american, n_space, n_time, scheme, rannacher, greeks,
           half=None):
    """Scalar market, 1-D vector of non-NaN strikes -> (price (m,), greeks dict | None, diag).
    ``half`` freezes the grid (used by the vega/rho re-solves)."""
    diag = {"model": "finite_difference", "scheme": scheme, "n_space": n_space, "n_time": n_time}
    if S == 0.0:
        px, g = _spot_zero_limit(K, T, r, q, right, american)
        diag["note"] = "S = 0 limit"
        return px, (g if greeks else None), diag
    if _is_limit(T, sigma):
        px, g, note = _degenerate(S, K, T, r, sigma, q, right, american, greeks)
        if T > _TINY and sigma > _TINY:
            note += (f" (sigma sqrt(T) = {sigma * math.sqrt(T):.3g} <= {_VOL_FLOOR:g}: "
                     "sigma -> 0 threshold of the FDM)")
        diag["note"] = note
        return px, g, diag

    if half is None:
        half = _halfwidth(S, K, T, sigma, r, q, right, american)
    dx = 2.0 * half / (n_space - 1)
    dt = T / n_time
    nu = r - q - 0.5 * sigma**2
    pe = abs(nu) * dx / sigma**2
    diag.update(domain_halfwidth=float(half), dx=float(dx), dt=dt, peclet=float(pe))
    if greeks:
        s_up, s_dn, _ = central_bump(sigma, max(1e-4, 1e-3 * sigma), lower=0.0)
        r_up, r_dn, _ = central_bump(r, 1e-4)
    if scheme == "explicit":  # every leg that will be solved on this grid must be monotone
        legs = [("price", sigma, r)]
        if greeks:
            legs += [("sigma-up vega leg", s_up, r), ("sigma-down vega leg", s_dn, r),
                     ("r-up rho leg", sigma, r_up), ("r-down rho leg", sigma, r_dn)]
        for leg_name, sg, rr in legs:
            if not _is_limit(T, sg):
                _explicit_guard(T, sg, rr, q, half, n_time, n_space, leg_name)
    elif pe > _PE_MAX:
        diag["error"] = (
            f"cell Peclet |nu| dx/sigma^2 = {pe:.4g} > {_PE_MAX:g}: the drift is too strong for "
            f"the central scheme on this grid (dx = {dx:.3g} vs sigma^2/|nu| = "
            f"{sigma**2 / abs(nu):.3g}); returning NaN. Use n_space >= "
            f"{_n_space_monotone(half, nu, sigma)} (cell Peclet <= 1)"
            + (", or black_scholes" if not american else "")
        )
        nan = np.full(K.size, np.nan)
        return nan, ({f: nan.copy() for f in _GREEK_FIELDS} if greeks else None), diag
    if pe > 1.0:
        diag["monotonicity_warning"] = (
            f"cell Peclet |nu| dx/sigma^2 = {pe:.4g} > 1 (dx={dx:.4g} > sigma^2/|nu|="
            f"{sigma**2 / abs(nu):.4g}): the central-difference weight {_negative_weight(nu)} is "
            "negative, the scheme is not monotone and may oscillate (ERRATA MS-06, MS-30); "
            f"n_space >= {_n_space_monotone(half, nu, sigma)} makes it monotone"
        )

    theta_s = _SCHEMES[scheme]
    V, centre, dx = _solve(S, K, T, r, sigma, q, right, american, n_space, n_time, theta_s,
                           rannacher, half)
    i0 = n_space // 2
    px = V[i0].copy()
    bad, errors = _accuracy_gate(S, K, T, r, q, sigma, right, american, px, half, dx, nu, pe)
    if bad.any():
        px[bad] = np.nan
        diag["error"] = "; ".join(errors)
    if not greeks:
        return px, None, diag

    dVdx = (V[i0 + 1] - V[i0 - 1]) / (2 * dx)
    d2Vdx2 = (V[i0 + 1] - 2 * V[i0] + V[i0 - 1]) / dx**2
    v2, v1, v0 = centre  # tau = T - 2dt, T - dt, T
    theta = -(3.0 * v0 - 4.0 * v1 + v2) / (2.0 * dt)  # dV/dt = -dV/dtau, second order

    def leg(**kw):
        a = dict(S=S, K=K, T=T, r=r, sigma=sigma, q=q, right=right, american=american,
                 n_space=n_space, n_time=n_time, scheme=scheme, rannacher=rannacher, greeks=False,
                 half=half)
        a.update(kw)
        return _chain(**a)[0]

    warns: list = []
    g = dict(
        delta=dVdx / S,
        gamma=(d2Vdx2 - dVdx) / S**2,
        theta=theta,
        vega=_fd1("vega", px, leg(sigma=s_up), leg(sigma=s_dn), sigma, s_up, s_dn, warns),
        rho=_fd1("rho", px, leg(r=r_up), leg(r=r_dn), r, r_up, r_dn, warns),
    )
    if bad.any():
        g = {f: np.where(bad, np.nan, v) for f, v in g.items()}
    if warns:
        diag["warnings"] = warns
    return px, g, diag


def _accuracy_gate(S, K, T, r, q, sigma, right, american, px, half, dx, nu, pe):
    """Strikes whose grid price cannot be trusted -> (mask, messages). Two checks:

    - resolution: when dx > sigma sqrt(T) the payoff kink is not resolved; strikes within 3 dx of
      the forward, |ln(S/K) + nu T| < 3 dx, lose up to their whole time value (measured: 7% of
      S sigma sqrt(T) at dx = sigma sqrt(T), 40% at dx >> sigma sqrt(T)); farther strikes stay
      within ~0.4% of S sigma sqrt(T). Happens only in chains whose far strikes set the domain.
    - static no-arbitrage bounds (cell Peclet > 1 only, where the central scheme is not
      monotone): a price outside them by more than 0.1% of S e^{-qT} sigma sqrt(T) (plus a 1e-6
      max(S, K) rounding floor; resolved coarse grids miss the bounds by less).
    """
    w = sigma * math.sqrt(T)
    bad = np.zeros(K.size, dtype=bool)
    msgs = []
    if dx > w:
        near = np.abs(np.log(S / K) + nu * T) < 3.0 * dx
        if near.any():
            n_res = math.ceil(2.0 * half / w) + 1
            msgs.append(
                f"{int(near.sum())} strike(s) within 3 dx of the forward with dx = {dx:.3g} > "
                f"sigma sqrt(T) = {w:.3g}: the payoff kink is not resolved (time value up to "
                f"~0.4 S sigma sqrt(T) lost): NaN. Use n_space >= {n_res + 1 - n_res % 2}, or "
                "price these strikes without the far strikes that widen the shared grid")
            bad |= near
    if pe > 1.0:
        lo_b, hi_b = _static_bounds(S, K, T, r, q, right, american)
        tol = 1e-3 * S * math.exp(-q * T) * w + 1e-6 * np.maximum(S, K)
        out = ~bad & ((px < lo_b - tol) | (px > hi_b + tol))
        if out.any():
            worst = float(np.max(np.maximum(lo_b - px, px - hi_b)[out]))
            msgs.append(
                f"{int(out.sum())} strike(s) outside the static no-arbitrage bounds by up to "
                f"{worst:.3g} (non-monotone central scheme, cell Peclet {pe:.3g} > 1): NaN. Use "
                f"n_space >= {_n_space_monotone(half, nu, sigma)} (cell Peclet <= 1)")
            bad |= out
    return bad, msgs


def _static_bounds(S, K, T, r, q, right, american):
    """Model-free bounds (lower, upper) per strike. European: forward intrinsic
    max(phi (S e^{-qT} - K e^{-rT}), 0) <= V <= S e^{-qT} (call) / K e^{-rT} (put). American:
    lower = the deterministic-exercise value (>= intrinsic and >= the European lower bound),
    upper = S max(1, e^{-qT}) (call) / K max(1, e^{-rT}) (put) (ERRATA MS-28)."""
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    sign = 1.0 if right == "call" else -1.0
    if american:
        lo = _zero_vol_american_value(S, K, T, r, q, right)
        hi = (np.full(K.shape, S * max(1.0, dq)) if right == "call" else K * max(1.0, dr))
    else:
        lo = np.maximum(sign * (S * dq - K * dr), 0.0)
        hi = np.full(K.shape, S * dq) if right == "call" else K * dr
    return lo, hi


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
    """Finite-difference price of a European or American vanilla option.

    Inputs broadcast; the result has the broadcast shape (a Python float when it has one
    element). Greeks are raw calculus (theta = dV/dt per calendar year, vega per 1.00 sigma) and
    attached only when ``greeks=True``. ``n_space`` is rounded up to an odd number so S sits on a
    node. Cells the grid cannot resolve (cell Peclet > 3, implicit / CN) are NaN with
    ``diagnostics["error"]``; the explicit scheme raises unless every weight is >= 0. See the
    module docstring for equations, stability conditions and limitations.
    """
    check_right(right)
    check_style(style)
    if scheme not in _SCHEMES:
        raise ValueError(f"scheme must be one of {sorted(_SCHEMES)}, got {scheme!r}")
    n_space = _check_count("n_space", n_space, 3)
    if greeks:
        n_time = _check_count("n_time", n_time, 3,
                              " when greeks=True (grid-read theta uses the last three time slices)")
    else:
        n_time = _check_count("n_time", n_time, 1)
    if n_space % 2 == 0:
        n_space += 1
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma)
    american = style == "american"

    def chain(s, k, t, rr, sg, qq):
        return _chain(s, k, t, rr, sg, qq, right, american, n_space, n_time, scheme, rannacher,
                      greeks)

    px, gk, diag = _broadcast_price(chain, S, K, T, r, sigma, q, greeks)
    return _result(px, gk, diag)
