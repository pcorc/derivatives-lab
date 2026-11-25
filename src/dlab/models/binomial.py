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

Inputs: S, K, T, r, sigma, q broadcast against each other (numpy rules). Return shapes (owner
decision R1, ``dlab._util.arrays.finalize``): price and every Greek are Python floats when all six
numeric inputs are 0-d, else float64 arrays of the broadcast shape -- a one-element input stays
shape (1,) (Phase 1 collapsed any one-element result to a float). A scalar market with an array
of strikes prices the whole chain in one rollback; heterogeneous markets fall back to an element
loop. Input policy (conventions §5): ValueError for S < 0, K <= 0, T < 0, sigma < 0, unknown
right/style/method; for None or non-numeric input naming the argument; for +/-inf in any of S, K,
T, r, sigma, q naming the argument (D-inf, Phase 2); and for ``steps`` that is not an integer
(bool, float, inf, NaN, str rejected; numpy integers accepted) or is < 1 (< 3 with greeks=True:
the tree Greeks read steps 1 and 2). NaN inputs give NaN outputs (price and Greeks), without
warnings. Result labels (D-measure): ``measure = "Q"``, ``model_id = "binomial:crr"`` /
``"binomial:lr"`` (``diagnostics["model"]`` keeps "binomial_<method>").
Limits: S = 0 -> call 0, European put K e^{-rT}, American put K (r > 0); T = 0 -> payoff;
American T = 0 -> the expiry limits of the American value: price max(European limit,
intrinsic); in the money delta = +-1, gamma = vega = rho = 0 and theta = 0 in the exercise
region (g'(0) <= 0 for g(t) = phi (S e^{-qt} - K e^{-rt})), theta = -g'(0) where holding to
expiry is optimal; at S = K the European-limit Greeks unless the strike is an exercise kink (see
R2 below); sigma = 0 -> European: the BSM forward-moneyness limit (``black_scholes``);
American: deterministic optimal exercise, value max_{t in [0,T]} e^{-rt} payoff(S e^{bt}),
Greeks by the envelope theorem at the optimal exercise time t* (gamma = phi q e^{-q t*} /
((r - q) S) when t* = ln(rK/(qS))/(r - q) is interior, e.g. q < r < 0 puts, r < q < 0 calls).
Dirac gamma (owner decision R2, Phase 2; was 0): gamma is NaN with a ``diagnostics["warnings"]``
entry (greeks=True) where it is a Dirac mass:
- European T = 0 at S = K (sigma > 0) and the sigma = 0 forward kink: delegated to
  ``black_scholes``, whose warnings are passed through (prefixed "black_scholes limit:");
- American T = 0 at S = K unless sigma = 0 and phi (r - q) > 0 (waiting strictly better, smooth
  limit, gamma 0): the exercise kink of max(European limit, intrinsic); delta takes the half
  convention phi/2 there (Phase 1: the European one-sided value, 0 at sigma = 0), matching
  ``dlab.models.approximations``;
- American sigma = 0 (T > 0) where the optimum is a tie, to 8 ulp of the problem scale, between
  exercise dates whose deltas phi e^{-qt} differ by more than 1e-12, or with the zero value
  (V = 0 = g(t*)): delta, theta and rho stay the one-sided values of the earliest optimal date,
  except at the zero-value kink with the optimum at expiry (American = European to first order
  in sigma: the BSM sigma -> 0+ half-convention limits and vega S e^{-qT} sqrt(T) phi(0)) and
  with r = q > 0 at S = K (vega and rho NaN, no closed-form limit) -- fix round E3, see
  ``_zero_vol_american`` and Limitations.
The lattice itself (T > 0, sigma > 0) never produces a Dirac cell.

Exercise-boundary diagnostics [X] (Phase 5, decision M8; Merton 1973 Eqs. 44a/44b/45): an American
run whose six numeric inputs are all 0-d (a single-option call) adds, from the base solve only
(Greek bump legs never record; the price arithmetic is unchanged, bit for bit):
- ``diagnostics["exercise_boundary_curve"] = {"t", "tau", "S_star", "node_spacing"}``, read-only
  arrays over the steps i = 0 .. n-1 (t_i = i dt, tau_i = T - t_i; n = steps, or the odd
  ``steps_effective`` of LR). Exercised set at step i: E_i = {nodes with intrinsic > 0 and
  intrinsic > continuation + 64 eps max(K, S_node)} (a tie between continuation and intrinsic is
  indifference, not exercise); S*_i = max S over E_i for a put, min S for a call, NaN when E_i is
  empty. node_spacing_i = S*_i ln(u/d) (= 2 S*_i sigma sqrt(dt) for CRR).
- Censored steps (review R3-F1): S*_i is recorded only when E_i is bracketed within the step, i.e.
  the step's top node (put) / bottom node (call) is NOT exercised. A step whose top (put) / bottom
  (call) node is exercised lies wholly inside the exercise region: its extreme node only bounds
  S* (from below for a put, from above for a call), so S*_i is NaN there too. This happens when
  the spot is already inside the exercise region (put S < S*, call S > S*): step 0 is the spot
  itself, exercised, and so are the first steps (26 of them for the put at S = 50, K 100, r 5%,
  sigma 30%, T 1 on 501 steps, whose raw top-node readings 50 u^i used to be reported as the
  boundary, 50.0 at step 0 with distance 0). ``diagnostics["boundary_note"]`` then starts with
  "spot inside the exercise region" and counts the censored steps.
- ``diagnostics["boundary_at_valuation"] = {"S_star", "tau", "distance" = ln(S/S*), "step",
  "tau_gap" = T - tau}`` from the EARLIEST step with a finite S* (the nearest resolvable step), or
  None with ``diagnostics["boundary_note"]`` ("no exercise region", or the censoring note when no
  step brackets the boundary). A tree has one node at step 0, so S*(tau = T) cannot be read from
  it: the earliest finite step is where the tree's bottom (put) / top (call) node first crosses
  the boundary, e.g. step 87, tau 0.9826, S* 69.13495 at steps 5000 for the S = K = 100, r 5%,
  sigma 30%, T 1 put (about step 57, tau 0.89 at the default 501 for S = 150), or, with the spot
  inside the region, where the top (put) / bottom (call) node first leaves it (step 26, tau
  0.948, S* 68.97, distance -0.32 for the S = 50 put above; Kim's integral equation gives 69.51
  at that tau). ``distance`` therefore refers to ``tau``, not to T, and ``tau_gap`` says by how
  much.
- Gate first: inside the ME-26 no-early-exercise gate (put r <= min(q, 0), call q <= min(r, 0);
  ``approximations._call_gate``, put by symmetry) nothing is scanned: curve and
  boundary_at_valuation None, boundary_note "no early exercise (ME-26 gate)". (At r = 0 a raw
  ">=" scan marks 360 / 1695 / 4513 of 501 / 2000 / 5000 CRR steps "exercised" by ties and
  rounding; the 64 eps margin alone marks none.) S = 0, T = 0, sigma = 0 limits and NaN inputs:
  no lattice, curve None, boundary_note "no lattice solve (...)" / "no boundary (NaN input)".
- Lattice parity: even and odd steps sit on interleaved node sets, so the raw S*_i is not
  monotone in tau on adjacent steps; it is monotone within each step parity (measured: 0
  reversals per parity, 2413 adjacent reversals of 4912 at n 5000). The curve is reported raw.
- Array calls (any input ndim >= 1) omit both keys and set
  ``diagnostics["exercise_boundary_note"] = "single-option calls only"``. European runs carry no
  boundary key. The BAW / BjS scalar key ``exercise_boundary`` is not used here.

Sources: Cox, Ross & Rubinstein (1979); Leisen & Reimer (1996); SPEC_DERIVATIVES_LAB §3.2;
specs/COMPONENT_CATALOG MS.C06, MS.C07; IMPLEMENTATION_PLAN §1.2 (array inputs, steps < 3,
clipped bumps divided by 2h), §4 Phase 2 (R1, R2, D-inf, D-measure; Phase 2 interface contract
§0, §1, §9); ERRATA MS-23, MS-27 (theta step h_T <= 0.01 T). Boundary diagnostics: Phase 5
interface contract §7.4 (decision M8), SPEC_MERTON_1973 §3.6 (Eqs. 44a/44b/45), §4 Fig. 3;
catalog ME.C11; ERRATA ME-26 (gate), ME-02 (long-maturity CRR).

Limitations:
- CRR converges at O(1/n) with an odd/even and strike-position oscillation; re-tree vega
  inherits it because the node positions move with sigma (S=100, T=1, r=5%, q=2%, sigma=25%,
  steps=1001: vega error +0.14 at K=80, -0.74 = 2.1% at K=120). LR is smooth (vega/rho within
  1e-4 at steps=201); prefer method="lr" for Greeks.
- No n/(n+1) averaging smoother and no log-space terminal-sum European path (catalog MS.C06).
- Tree delta and gamma are read at t = dt and t = 2dt, not t = 0 (an O(dt) offset).
- The element loop is a Python loop: heterogeneous arrays cost one tree (five with greeks)
  per element.
- Tiny sigma (1e-12 < sigma, below the lattice resolution): CRR and LR raise ValueError rather
  than return the sigma -> 0 limit (sigma <= 1e-12 does return it).
- sigma = 0 American Greeks: vega is the one-sided sigma -> 0+ limit. It is 0 wherever
  V(sigma) - V(0) is O(sigma^2): the option alive with a unique optimal date (interior-exercise
  case: 0.0144 / 0.0635 / 0.2556 at sigma = 1% / 2% / 4%), ties between exercise dates, and the
  zero-value kink with the optimum at t = 0 (g'(0) < 0). At the zero-value kink with the optimum
  at expiry (the forward at T on the strike), or g = 0 for all t with q <= 0, American =
  European to first order and every Greek is the BSM sigma -> 0+ forward-kink limit (vega
  S e^{-qT} sqrt(T) phi(0) = 28.209 at S = K = 100, T = 0.5, r = q = 0; half-convention delta,
  theta, rho; Phase 2 draft: vega 0, rho 0). With r = q > 0 at S = K the limit has no closed
  form (early-exercise premium: LR slope 27.864 vs European 27.789 at r = q = 3%, T = 0.5):
  vega and rho are NaN with a warning (fix round E3). At exact ties between exercise times
  (and at the dead-side zero-value kink) delta, theta and rho are one-sided (BAW/BjS average
  them: e.g. put S = K = 100, T = 0.5, r = 3%, q = 1%: delta 0 here, -0.5 there) and gamma is
  NaN.
- S = 0 American put with r <= 0 is priced as the European limit (holding is never worse when
  q >= 0).
- Private helpers here (limits, broadcasting, result labels, input validation, bump fallback,
  exercise-boundary keys) are also imported by ``dlab.models.finite_difference``.
- Exercise-boundary curve: single-option calls only (an array call has one tree per strike or
  element, and a per-element curve list would not merge); S*(tau = T) is not resolvable on a
  tree (``tau_gap`` > 0); the raw curve oscillates between step parities; with the spot deep
  inside the exercise region a coarse tree may bracket the boundary at no step (curve all NaN,
  boundary_at_valuation None, censoring note). The capture compares, once per step of the base
  American rollback, only the in-the-money nodes from a 3-node window next to the previous
  step's S* onward (exact: it falls back to the rest of the range when the window holds no
  exercised node); no new engine keyword (an internal argument of ``_rollback`` / ``_chain``).
  Overhead (shared box, S = K = 100 put, min over interleaved runs, review R3-F3; capture on vs
  off, and vs the Phase 4 engine): +20% to +24% at 501 steps (CRR and LR), +10% to +14% at 2000,
  +2% to +7% at 5000; contract target <= 25% (at 501 steps the cost is per-step call overhead,
  about 4 microseconds, not the vector length).
"""
from __future__ import annotations

import math
import operator

import numpy as np

from .._util.arrays import all_scalar, as_float_array, finalize
from .._util.validate import central_bump, check_lognormal_inputs, check_right, check_style
from ..core.result import GreekVector, PricingResult
from .approximations import _call_gate

_TINY = 1e-12
_TIE_REL = 8.0 * float(np.finfo(float).eps)  # relative tie tolerance between exercise dates
_KINK_SLOPE = 1e-12  # delta jump below which a sigma = 0 tie is not reported as a kink
_PHI0 = 1.0 / math.sqrt(2.0 * math.pi)   # standard normal density at 0
_METHODS = ("crr", "lr")
_GREEK_FIELDS = ("delta", "gamma", "vega", "theta", "rho")
# exercise-boundary diagnostics (Phase 5 contract §7.4, decision M8)
_TIE_MARGIN = 64.0 * float(np.finfo(float).eps)  # exercised iff intrinsic > cont + this max(K, S)
_GATE_NOTE = "no early exercise (ME-26 gate)"
_NO_REGION_NOTE = "no exercise region"
_ARRAY_NOTE = "single-option calls only"
_INSIDE_NOTE = "spot inside the exercise region"
_SCAN_WINDOW = 3   # nodes kept below (put) / above (call) the previous step's S* before the scan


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
    sigma -> 0+ limit off the zero-value kink). gamma = d(delta)/dS is 0 when t* is 0 or T; when
    t* = t_c is interior
    (e.g. q < r < 0 puts, r < q < 0 calls) it moves with S, dt_c/dS = -1/((r-q) S), so
    gamma = phi q e^{-q t*} / ((r-q) S).

    Kinks (owner decision R2): where the value is a tie (to 8 ulp of the problem scale) between
    exercise dates whose deltas phi e^{-qt} differ, or between exercising and the zero value
    (V = 0 = g(t*)), V has a kink in S and gamma is a Dirac mass: NaN in ``gamma`` and True in
    the returned kink mask. delta, theta and rho stay the one-sided values of the earliest
    optimal date (ties resolve to t = 0 first; at the zero-value kink, the dead side), except at
    the zero-value kinks below (fix round E3).

    Zero-value kink (max_t g(t) = 0 to the tie tolerance), sigma -> 0+ (small-noise expansion
    V(sigma) = sigma c1 + O(sigma^2); c1 > 0 only where the forward sits on the strike at an
    optimal date):
    - optimum only at t* = T (the forward at expiry on the strike, g < 0 before), or g = 0 for
      every t (r = q, S = K) with q <= 0: early exercise adds nothing at first order, so
      American = European to O(sigma^2) and the Greeks are the BSM sigma -> 0+ forward-kink
      limits (as ``black_scholes``): vega S e^{-qT} sqrt(T) phi(0), delta phi e^{-qT}/2,
      rho phi T K e^{-rT}/2, theta -g'(T)/2 (half conventions), gamma NaN;
    - g = 0 for every t with q > 0 (r = q > 0, S = K): c1 is an optimal-stopping constant with
      an early-exercise premium and no closed form (r = q = 3%, T = 0.5: LR lattice slope 27.864
      vs the European 27.789): vega and rho are NaN (returned ``unknown`` mask, warned);
    - optimum only at t* = 0 (S = K with g'(0) < 0): V(sigma) = O(sigma^2), so vega -> 0 and
      rho -> 0 (kept); delta / theta stay one-sided (documented).
    Returns (price, greeks dict, kink mask, euro mask, unknown mask), arrays shaped like K.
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
    # R2: kinks in S (ties between dates with different deltas, or with the zero value)
    tol = _TIE_REL * (S * max(1.0, math.exp(-q * T)) + K * max(1.0, math.exp(-r * T)))
    near = g >= g_opt - tol
    slope = np.exp(-q * tt)
    spread = (np.max(np.where(near, slope, -np.inf), axis=0)
              - np.min(np.where(near, slope, np.inf), axis=0))
    zero = np.abs(g_opt) <= tol
    kink = zero | ((g_opt > tol) & (spread > _KINK_SLOPE))
    gamma = np.where(kink, np.nan, gamma)
    out = dict(
        delta=np.where(alive, sign * np.exp(-q * t_opt), 0.0),
        gamma=gamma,
        vega=z.copy(),
        theta=np.where(alive & (j == 1), -dgdT, 0.0),
        rho=np.where(alive, sign * t_opt * K * np.exp(-r * t_opt), 0.0),
    )
    # zero-value kink: sigma -> 0+ limits (fix round E3; see the docstring)
    near_0, near_T = near[0], near[1]
    near_c = near[2] & (tt[2] > 0.0) if tt.shape[0] > 2 else np.zeros_like(near_0)
    both = near_0 & near_T
    euro = zero & near_T & ~near_c & (~near_0 | (q <= 0.0))
    unknown = zero & ((both & (q > 0.0)) | near_c)
    if euro.any():
        dqT, drT = math.exp(-q * T), math.exp(-r * T)
        out["delta"] = np.where(euro, 0.5 * sign * dqT, out["delta"])
        out["theta"] = np.where(euro, -0.5 * dgdT, out["theta"])
        out["rho"] = np.where(euro, 0.5 * sign * T * K * drT, out["rho"])
        out["vega"] = np.where(euro, S * dqT * math.sqrt(T) * _PHI0, out["vega"])
    if unknown.any():
        out["vega"] = np.where(unknown, np.nan, out["vega"])
        out["rho"] = np.where(unknown, np.nan, out["rho"])
    return px, out, kink, euro, unknown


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

    Returns (price, greeks | None, note, warnings). R2: Dirac gamma cells are NaN with a
    warning -- the sigma = 0 American exercise kinks here, and the black_scholes Dirac cells
    (T = 0 at S = K, the sigma = 0 forward kink), whose warnings are passed through.
    """
    if american and T > _TINY:
        px, g, kink, euro, unknown = _zero_vol_american(S, K, T, r, q, right)
        warns = []
        other = kink & ~euro & ~unknown
        if greeks and other.any():
            warns.append(
                f"sigma = 0 American at an exercise kink ({int(other.sum())} strike(s); a tie "
                "between exercise dates with different deltas, or with the zero value): gamma (a "
                "Dirac mass) is NaN; delta, theta and rho are the one-sided values of the "
                "earliest optimal date")
        if greeks and euro.any():
            warns.append(
                f"sigma = 0 American at the zero-value forward kink ({int(euro.sum())} "
                "strike(s); the forward at expiry on the strike, early exercise worthless to "
                "first order in sigma): gamma (a Dirac mass) is NaN; delta, theta and rho use "
                "the half convention and vega is S e^{-qT} sqrt(T) phi(0) (the European "
                "sigma -> 0+ limits, as black_scholes)")
        if greeks and unknown.any():
            warns.append(
                f"sigma = 0 American with r = q > 0 at S = K ({int(unknown.sum())} strike(s)): "
                "the value is 0 for every exercise date, the sigma -> 0+ vega and rho are "
                "those of a first-order optimal-stopping problem with an early-exercise "
                "premium and no closed form, so vega and rho are NaN (gamma, a Dirac mass, "
                "NaN; delta and theta the one-sided values); price at a small sigma > 0 "
                "instead")
        return (px, (g if greeks else None), "sigma = 0 American: deterministic optimal exercise",
                warns)
    from . import black_scholes as bs

    res = bs.price(S, K, T, r, sigma, q, right=right, greeks=greeks)
    px = np.broadcast_to(np.asarray(res.price, dtype=float), K.shape).astype(float)
    g = None
    warns = []
    if greeks:
        g = {}
        for f in _GREEK_FIELDS:
            v = getattr(res.greeks, f)
            v = np.nan if v is None else v
            g[f] = np.broadcast_to(np.asarray(v, dtype=float), K.shape).astype(float)
        warns = [f"black_scholes limit: {w}" for w in res.diagnostics.get("warnings", [])]
    if not american:
        return px, g, "degenerate T/sigma -> BSM limit (black_scholes)", warns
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
        # At S = K the American value max(European limit, intrinsic) has slope phi on the
        # in-the-money side; unless the European limit already has it (sigma = 0 with
        # phi (r - q) > 0, where waiting is strictly better) the strike is an exercise kink:
        # Dirac gamma (R2: NaN) and the half-convention delta, as in dlab.models.approximations.
        kink = (K == S) & (g["delta"] != sign)
        if kink.any():
            g["delta"] = np.where(kink, 0.5 * sign, g["delta"])
            g["gamma"] = np.where(kink, np.nan, g["gamma"])
            warns.append("T = 0 American at S = K: exercise kink, gamma (a Dirac mass) is NaN and "
                         "delta uses the half convention")
    return px, g, "T = 0 American: expiry limits (theta 0 in the exercise region)", warns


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


def _result(px: np.ndarray, gk: dict | None, diag: dict, scalar: bool,
            model_id: str) -> PricingResult:
    """PricingResult under owner decision R1 (``dlab._util.arrays.finalize``): Python floats when
    every numeric input was 0-d (``scalar``), else arrays of the broadcast shape (a one-element
    input keeps its shape). Measure "Q" (lognormal risk-neutral model, D-measure)."""
    gv = None if gk is None else GreekVector(**gk)
    res = PricingResult(px, gv, diagnostics=diag, measure="Q", model_id=model_id)
    return finalize(res, scalar, shape=px.shape)


def _validated_inputs(S, K, T, r, sigma, q):
    """Input policy shared with finite_difference: None / non-numeric -> ValueError naming the
    argument; then the lognormal domain and D-inf (+/-inf in any of the six raises, NaN passes).
    Returns the six inputs as float arrays."""
    arrs = tuple(as_float_array(x, n) for x, n in
                 ((S, "S"), (K, "K"), (T, "T"), (r, "r"), (sigma, "sigma"), (q, "q")))
    S, K, T, r, sigma, q = arrs
    check_lognormal_inputs(S=S, K=K, T=T, sigma=sigma, r=r, q=q)
    return arrs


# ---------------------------------------------------------------------------
# exercise-boundary diagnostics (also used by dlab.models.finite_difference; contract §7.4, M8)
# ---------------------------------------------------------------------------


def _no_early_exercise(right: str, r: float, q: float) -> bool:
    """ME-26 flat gate: the American price equals the European one exactly (call q <= min(r, 0),
    put r <= min(q, 0)). One source of truth: ``approximations._call_gate`` (put by symmetry)."""
    return _call_gate(r, q) if right == "call" else _call_gate(q, r)


def _boundary_keys(diag: dict, S: float, T: float, t: np.ndarray, s_star: np.ndarray,
                   spacing: np.ndarray, censored: np.ndarray | None = None) -> None:
    """Attach ``exercise_boundary_curve`` (read-only arrays over steps 0 .. n-1) and
    ``boundary_at_valuation`` (the earliest step with a finite S*: the nearest resolvable step),
    or ``boundary_at_valuation = None`` with a note. ``censored`` (lattice engines): steps whose
    every node is exercised (S* NaN there); when any exists, ``boundary_note`` says so and, if
    step 0 (the spot) is one of them, that the spot is inside the exercise region."""
    tau = T - t
    curve = {"t": t, "tau": tau, "S_star": s_star, "node_spacing": spacing}
    for a in curve.values():
        a.setflags(write=False)
    diag["exercise_boundary_curve"] = curve
    fin = np.flatnonzero(np.isfinite(s_star))
    n_cens = 0 if censored is None else int(np.count_nonzero(censored))
    if n_cens:
        last = int(np.flatnonzero(censored)[-1])
        head = (f"{_INSIDE_NOTE}: the step-0 node (the spot) is exercised, so the price is the "
                "intrinsic value; " if censored[0] else "")
        diag["boundary_note"] = (
            f"{head}{n_cens} step(s) (the last at step {last}) have every node exercised: their "
            "extreme node only bounds S* (from below for a put, from above for a call), so S* is "
            "NaN there and boundary_at_valuation is the earliest step whose exercised set is "
            "bracketed within the step"
            + ("" if fin.size else "; no step brackets the boundary (more steps resolve it)"))
    if fin.size == 0:
        diag["boundary_at_valuation"] = None
        if not n_cens:
            diag["boundary_note"] = _NO_REGION_NOTE
        return
    i = int(fin[0])
    s_i = float(s_star[i])
    diag["boundary_at_valuation"] = {"S_star": s_i, "tau": float(tau[i]),
                                     "distance": math.log(S / s_i), "step": i,
                                     "tau_gap": float(t[i])}


def _no_boundary(diag: dict, note: str) -> None:
    """No curve for this single-option American call (gate, closed limit, NaN): say why."""
    diag["exercise_boundary_curve"] = None
    diag["boundary_at_valuation"] = None
    diag["boundary_note"] = note


def _boundary_scope(diag: dict, american: bool, scalar: bool) -> None:
    """``price``-level part of the boundary keys: an American array call gets the scope note; a
    single-option call that was not evaluated (a NaN input) gets None keys and a note."""
    if not american:
        return
    if not scalar:
        diag["exercise_boundary_note"] = _ARRAY_NOTE
    elif "exercise_boundary_curve" not in diag:
        _no_boundary(diag, "no boundary (NaN input: nothing was solved)")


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


def _rollback(S, K_row, r, steps, right, american, u, d, p, dt, boundary_out=None,
              censored_out=None):
    """K_row: shape (1, m). Returns V0 (m,) and the node values at steps 1 and 2 (or None).

    ``boundary_out`` / ``censored_out`` (internal, American single strike only; never a public
    argument): an array of ``steps`` NaNs and an array of ``steps`` False. Exercised set of step
    i: nodes with intrinsic > 0 and intrinsic > continuation + 64 eps max(K, S_node) (a tie is
    indifference, not exercise). A put's S*_i is the largest exercised S, a call's the smallest,
    recorded in ``boundary_out[i]`` only when the exercised set is bracketed within the step:
    for a put the step's top node is not exercised, for a call its bottom node is not (review
    R3-F1). A step whose top (put) / bottom (call) node is exercised lies wholly inside the
    exercise region; its extreme node only bounds S* from one side, so the step is marked in
    ``censored_out[i]`` and S*_i stays NaN (with the spot inside the exercise region the first
    steps are all censored: step 0 is the spot itself).

    Scan cost (contract §7.4 overhead target): only nodes that can be exercised are compared.
    Intrinsic > 0 is S < K for a put (a prefix of the ascending nodes, where max(K, S) = K) and
    S > K for a call (a suffix, where max(K, S) = S); the prefix / suffix limit is taken one or
    two nodes wide of S_j = K analytically (j* = (ln(K/S) - i ln d) / ln(u/d)), and the extra
    nodes have intrinsic 0, so they can never count as exercised. Inside that range the scan
    starts in a window next to the previous step's S* (put: from k_prev - 3 up to the prefix
    end, call: from the suffix start up to k_prev + 3) and falls back to the rest of the range
    only when the window holds no exercised node, so the result is the exact max (put) / min
    (call) over the whole exercised set. The rule is evaluated as written on every compared
    node; the scan only reads the continuation and intrinsic arrays, so the price is
    bit-identical with or without it."""
    disc = math.exp(-r * dt)
    j = np.arange(steps + 1)
    ST = S * u**j * d ** (steps - j)
    sign = 1.0 if right == "call" else -1.0
    V = np.maximum(sign * (ST[:, None] - K_row), 0.0)  # (steps+1, m)
    keep1 = keep2 = None
    scan = american and boundary_out is not None
    if scan:
        K0 = float(K_row[0, 0])
        put = right == "put"
        m_put = _TIE_MARGIN * K0
        ln_ks, ln_d, ln_ud = math.log(K0 / S), math.log(d), math.log(u / d)
        kp = -1                                     # S* node index of the previous step (or -1)
    for i in range(steps - 1, -1, -1):
        V = disc * (p * V[1:] + (1.0 - p) * V[:-1])  # (i+1, m)
        if american:
            Si = S * u ** np.arange(i + 1) * d ** (i - np.arange(i + 1))
            ex = np.maximum(sign * (Si[:, None] - K_row), 0.0)
            if scan:  # V is the continuation value here, before the exercise check
                js = (ln_ks - i * ln_d) / ln_ud         # S_j = K at j = js
                k = -1
                if put:   # largest exercised index; nodes j >= ceil(js) + 2 are out of the money
                    hi = min(i + 1, max(0, math.ceil(js) + 2))
                    lo = min(hi, max(0, kp - _SCAN_WINDOW)) if kp >= 0 else 0
                    if lo < hi:
                        hit = ex[lo:hi, 0] > V[lo:hi, 0] + m_put
                        jj = hit.size - 1 - int(hit[::-1].argmax())
                        if hit[jj]:
                            k = lo + jj
                    if k < 0 and lo > 0:              # nothing in the window: the rest below it
                        hit = ex[:lo, 0] > V[:lo, 0] + m_put
                        jj = lo - 1 - int(hit[::-1].argmax())
                        if hit[jj]:
                            k = jj
                    if k >= 0:
                        if k < i:
                            boundary_out[i] = Si[k]
                        else:                          # top node exercised: whole step inside
                            censored_out[i] = True
                else:     # smallest exercised index; nodes j <= floor(js) - 1 are out of the money
                    lo = min(i + 1, max(0, math.floor(js) - 1))
                    hi = max(lo, min(i + 1, kp + _SCAN_WINDOW + 1)) if kp >= 0 else i + 1
                    if lo < hi:
                        hit = ex[lo:hi, 0] > V[lo:hi, 0] + _TIE_MARGIN * Si[lo:hi]
                        jj = int(hit.argmax())
                        if hit[jj]:
                            k = lo + jj
                    if k < 0 and hi <= i:             # nothing in the window: the rest above it
                        hit = ex[hi:, 0] > V[hi:, 0] + _TIE_MARGIN * Si[hi:]
                        jj = int(hit.argmax())
                        if hit[jj]:
                            k = hi + jj
                    if k >= 0:
                        if k > 0:
                            boundary_out[i] = Si[k]
                        else:                          # bottom node exercised: whole step inside
                            censored_out[i] = True
                kp = k
            V = np.maximum(V, ex)
        if i == 2:
            keep2 = V.copy()
        elif i == 1:
            keep1 = V.copy()
    return V[0], keep1, keep2


def _price_single_lr(S, K, T, r, q, sigma, steps, right, american, boundary_out=None,
                     censored_out=None):
    """Leisen-Reimer: strike-dependent u, d, p; steps forced odd. ``boundary_out`` /
    ``censored_out``: see ``_rollback`` (length = the odd step count actually used)."""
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
    V0, k1, k2 = _rollback(S, np.array([[K]]), r, n, right, american, u, d, p, dt,
                           boundary_out=boundary_out, censored_out=censored_out)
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


def _chain(S, K, T, r, sigma, q, right, american, steps, method, greeks, nan_on_fail=False,
           boundary=False):
    """Scalar market, 1-D vector of non-NaN strikes -> (price (m,), greeks dict | None, diag).
    ``nan_on_fail`` (bump legs only): strikes whose lattice violates the no-arbitrage band are
    NaN instead of raising, so the caller can fall back to a one-sided difference.
    ``boundary`` (internal; ``price`` sets it for single-option American calls, the bump legs
    never do): record the exercise-boundary diagnostics of the base rollback (contract §7.4)."""
    diag = {"model": f"binomial_{method}", "steps": steps}
    boundary = boundary and american and K.size == 1
    if boundary and _no_early_exercise(right, r, q):  # ME-26 gate first: no scan
        _no_boundary(diag, _GATE_NOTE)
        boundary = False
    if S == 0.0:
        px, g = _spot_zero_limit(K, T, r, q, right, american)
        diag["note"] = "S = 0 limit"
        if boundary:
            _no_boundary(diag, "no lattice solve (S = 0 limit)")
        return px, (g if greeks else None), diag
    if T <= _TINY or sigma <= _TINY:
        px, g, note, dwarns = _degenerate(S, K, T, r, sigma, q, right, american, greeks)
        diag["note"] = note
        if dwarns:
            diag["warnings"] = dwarns
        if boundary:
            _no_boundary(diag, "no lattice solve (T = 0 / sigma = 0 limit)")
        return px, g, diag

    g = None
    if method == "crr":
        try:
            dt, u, d, p = _crr_params(T, r, q, sigma, steps)
        except _LatticeError as exc:
            if not nan_on_fail:
                raise ValueError(str(exc)) from None
            return np.full(K.size, np.nan), None, diag
        s_star = np.full(steps, np.nan) if boundary else None
        cens = np.zeros(steps, dtype=bool) if boundary else None
        px, k1, k2 = _rollback(S, K[None, :], r, steps, right, american, u, d, p, dt,
                               boundary_out=s_star, censored_out=cens)
        if boundary:
            _boundary_keys(diag, S, T, np.arange(steps) * dt, s_star,
                           s_star * (2.0 * sigma * math.sqrt(dt)), cens)
        if greeks:
            delta, gamma, theta = _tree_greeks(S, u, d, dt, k1, k2, px)
            g = dict(delta=delta, gamma=gamma, theta=theta)
    else:
        px = np.full(K.size, np.nan)
        dl, gm = np.empty(K.size), np.empty(K.size)
        n_eff = steps if steps % 2 == 1 else steps + 1
        for i, k in enumerate(K):
            s_star = np.full(n_eff, np.nan) if boundary else None
            cens = np.zeros(n_eff, dtype=bool) if boundary else None
            try:
                px[i], pack, n_eff = _price_single_lr(S, float(k), T, r, q, sigma, steps, right,
                                                      american, boundary_out=s_star,
                                                      censored_out=cens)
            except _LatticeError as exc:
                if not nan_on_fail:
                    raise ValueError(str(exc)) from None
                continue
            if boundary:  # node spacing on the LR tree: S* ln(u/d)
                _, u_lr, d_lr, dt_lr = pack[:4]
                _boundary_keys(diag, S, T, np.arange(n_eff) * dt_lr, s_star,
                               s_star * math.log(u_lr / d_lr), cens)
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

    Inputs broadcast. Return shapes follow owner decision R1: Python floats when every numeric
    input is 0-d, else arrays of the broadcast shape (a one-element input stays shape (1,)).
    Greeks are raw calculus (theta = dV/dt per calendar year, vega per 1.00 sigma) and attached
    only when ``greeks=True``. ``measure = "Q"``, ``model_id = "binomial:<method>"``. American
    single-option calls (all six numeric inputs 0-d) add ``diagnostics["exercise_boundary_curve"]``
    and ``diagnostics["boundary_at_valuation"]`` (or ``boundary_note``); American array calls add
    ``diagnostics["exercise_boundary_note"]``; prices are unaffected. See the module docstring
    for equations, limits, the boundary rules and limitations.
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
    scalar = all_scalar(S, K, T, r, sigma, q)
    S, K, T, r, sigma, q = _validated_inputs(S, K, T, r, sigma, q)
    american = style == "american"
    record = american and scalar  # exercise-boundary diagnostics: single-option calls only (M8)

    def chain(s, k, t, rr, sg, qq):
        return _chain(s, k, t, rr, sg, qq, right, american, steps, method, greeks,
                      boundary=record)

    px, gk, diag = _broadcast_price(chain, S, K, T, r, sigma, q, greeks)
    _boundary_scope(diag, american, scalar)
    return _result(px, gk, diag, scalar, f"binomial:{method}")
