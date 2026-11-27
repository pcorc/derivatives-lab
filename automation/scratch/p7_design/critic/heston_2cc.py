"""Heston (1993) stochastic volatility — Model 6.

Purpose: European calls and puts under Heston by characteristic-function integration
(Gil-Pelaez P1/P2 form, as built; DESIGN.md), with an adaptive, self-checking quadrature, an
exact xi = 0 branch, opt-in Greeks, and a full-truncation Euler Monte Carlo cross-check.
Vectorized over K only: S, T, r, q and the model parameters must be scalars (ValueError).

Model (risk-neutral, parameters already starred; the vol risk premium is absorbed, Heston
Eq. 27):  dS/S = (r - q) dt + sqrt(v) dW1,  dv = kappa (theta - v) dt + xi sqrt(v) dW2,
d<W1, W2> = rho dt.  Units: T in years (ACT/365F), r, q continuous annual decimals, v0 and theta
annualised VARIANCES, xi in variance-of-variance units (per sqrt(year)), kappa per year.
Measure label: ``Q-model:heston``.

Characteristic function of x = ln(S_T / F), F = S e^{(r-q) tau} (trap-free / Albrecher form):

    beta = kappa - rho xi i z,   q(z) = z^2 + i z = z (z + i),   d = sqrt(beta^2 + xi^2 q(z))
    A    = (beta - d) / xi^2  = -q(z) / (beta + d)              (cancellation-free form)
    g    = (beta - d) / (beta + d)
    D    = A (1 - e^{-d tau}) / (1 - g e^{-d tau})
    C    = kappa theta [ A tau - (2 / xi^2) ln((1 - g e^{-d tau}) / (1 - g)) ]
    phi(z) = exp(C + D v0)

q(z) is formed as z (z + i), exact near z = -i. Two algebraically equal branches are chosen per
node so that neither beta + d nor beta - d is formed by cancellation:
- |beta + d| >= |beta - d| (the usual case): A = -q/(beta + d), and the log term is evaluated as
  log1p(w)/xi^2 with w = -g expm1(-d tau)/(1 - g) and w/xi^2 formed without dividing by xi^2
  (all O(xi^2) factors cancel analytically), using a complex log1p and expm1 accurate for tiny
  arguments. This removes the (beta - d)/xi^2 and kappa theta/xi^2 cancellations (ERRATA HP-02,
  HP-24): the CF is accurate for any xi > 0 and reduces exactly to the lognormal CF
  exp(-vbar tau q(z)/2) at xi = 0.
- |beta + d| < |beta - d| (the direct form): this happens for z = u - i near u = 0 when
  kappa - rho xi < 0, and for large u in either integrand when rho xi > 2 kappa. There A =
  (beta - d)/xi^2, beta + d is formed as -xi^2 q(z)/(beta - d) and e^{-d tau} is evaluated
  directly. (Forming beta + d by subtraction and e^{-d tau} as 1 + expm1(-d tau) lost ~1e-7 of
  the share-measure moment E^S[x] and gave |phi(u - i)| > 1 near u = 0: a strike-independent
  price error up to 5.7e-7 at S = 100 that panel bisection could not see; Phase 1 review r8[1].)
Checked against the closed-form share-measure mean E^S[x] = (1/2)[theta_S T + (v0 - theta_S)
(1 - e^{-kappa_S T})/kappa_S], kappa_S = kappa - rho xi, theta_S = kappa theta / kappa_S, to
~1e-16 relative even where kappa_S T = -54.

Pricing (Gil-Pelaez), with k = ln(F / K):

    P2 = 1/2 + (1/pi) Int_0^inf Im[e^{iuk} phi(u)] / u du          (= Q(S_T > K))
    P1 = 1/2 + (1/pi) Int_0^inf Im[e^{iuk} phi(u - i)] / u du      (share measure)
    Call = S e^{-q tau} P1 - K e^{-r tau} P2,   Put = K e^{-r tau} (1 - P2) - S e^{-q tau} (1 - P1).

Quadrature ("adaptive_composite_gauss_legendre", default):
1. Truncation u_max: starting guess max(sqrt(2L / Vbar), L / a), Vbar = E^Q[Int v dt] (short-tau
   Gaussian decay e^{-Vbar u^2/2}) and a = sqrt(1-rho^2)(v0 + kappa theta tau)/xi (large-u
   exponential decay, ERRATA HP-11/HP-17), L = -ln(0.1 quad_tol); then a numerical check on a
   geometric ladder: the smallest u_max at and beyond which max(|phi(u)|, |phi(u-i)|)/u and the
   tail estimate |integrand(u_max)| / (pi * local decay rate) are both <= 0.1 quad_tol.
2. Panels of 16-point Gauss-Legendre: geometrically graded head panels (ratio 1/4) on (0, h],
   then uniform panels of width h <= 16 / (max|k| + max|d log phi / du|), so the e^{iuk}
   oscillation of the most extreme strike in the vector is resolved (ERRATA DO-01). The head has
   15 levels plus ceil(max(0, rho xi - kappa) tau / ln 4): when kappa - rho xi < 0 the P1
   integrand rises to ~E^S[x] ~ e^{|kappa - rho xi| tau} and turns over at u ~ e^{-|kappa - rho xi|
   tau} (ERRATA HP-18), so the grading reaches about 1e-9 h below that scale. Resolved up to
   |kappa - rho xi| tau = 300; beyond that every strike is NaN with a diagnostic.
3. Convergence check: every panel is split in two and the integrals recomputed. The per-strike
   price error estimate is S e^{-q tau}(|dP1| + b1) + K e^{-r tau}(|dP2| + b2) + truncation tail,
   where b_j = max(0, max_nodes |phi_j| - 1) (1/pi) sum(w/u) is a CF sanity bound: |phi(u)| <= 1
   and |phi(u - i)| <= E[e^x] = 1 for any CF, and bisection alone cannot see a CF evaluation error
   (``diagnostics["cf_modulus_excess"]``; a warning when it exceeds 1e-12). Refinement repeats (up
   to 4 times, within ``max_nodes``) until the estimate is <= quad_tol * (S e^{-q tau} +
   K e^{-r tau}); the finer result is returned. Strikes whose estimate still exceeds
   max(1e-7, quad_tol) * (S e^{-q tau} + K e^{-r tau}) (``diagnostics["quad_nan_threshold"]``)
   are returned as NaN; ``quad_converged`` is False whenever any finite-K strike is NaN or above
   quad_tol, and a warning is added. A strike that met quad_tol is never NaN'd.
The CF is evaluated once per node set and CACHED across the whole strike vector (the integrand
factorises as e^{iuk} * phi(u)), so a 50-strike chain costs one CF pass per node set.

Legacy path ("legacy_fixed_gauss_legendre"): passing ``u_max=`` and/or ``n_nodes=`` reproduces
the old fixed n-node Gauss-Legendre rule on (0, u_max] (defaults 200 / 160), with no convergence
check. Kept as a labelled negative control; it still has the short-maturity, deep-strike and
kappa - rho xi < 0 errors.

xi = 0 branch: the variance path is deterministic, so the price is exactly Black-Scholes with
variance vbar = theta + (v0 - theta)(1 - e^{-kappa tau}) / (kappa tau) (ERRATA HP-24). Because
the CF above is cancellation-free, no positive xi threshold is needed: prices are continuous
into xi = 0 (tested down to xi = 1e-12; the gap is O(rho xi), O(xi^2) at rho = 0).

Greeks (opt-in, raw calculus; docs/conventions.md §2): delta = e^{-q tau} P1 (call),
-e^{-q tau}(1 - P1) (put), analytic (ERRATA HP-13). Everything else is a central difference
whose bumped revaluations reuse the SAME quadrature nodes as the base price (an adaptive grid
per revaluation would add grid noise; a leg at xi = 0 is integrated on those nodes too), with
steps h = min(h_abs, 1% of the parameter) and the step actually taken as the denominator
(``central_bump``). The theta step is 1e-3 T (<= 0.01 T, ERRATA MS-27). The xi step has an
absolute floor of 1e-6 and its lower leg is clipped at xi = 0 (a 1%-of-xi step was rounding
noise for tiny xi). Greeks are computed only for strikes whose price is finite; a NaN-priced
strike gets NaN for every Greek and extra and is not revalued. Units (ERRATA HP-28):
vega = dV/d(sqrt v0) per 1.00 of spot vol (``diagnostics["vega_kind"] = "sqrt_v0"``, not a
BS-implied-vol vega); extras dv0, dtheta per 1.00 of variance, dxi per 1.00 of vol-of-vol,
drho per 1.00 of correlation, dkappa per 1.00 per year; theta = dV/dt per calendar year;
rho = dV/dr per 1.00 with q fixed. ``diagnostics["sensitivity_units"]`` states each.

Phase 2 contract (owner decisions R1-R3, lead defaults D-inf / D-measure):
- R1 return shapes (``dlab._util.arrays.finalize``): a 0-d strike gives Python floats for price,
  stderr, every Greek, every ``extras`` entry and ``quad_error_estimate_by_strike``; an array
  strike of any shape (including (1,) and 2-D) gives float64 arrays of the strike's shape (Phase
  1 collapsed a one-element strike to floats and could not take a 2-D strike).
- ``GreekVector.vega_kind = "sqrt_v0"`` on every branch (``diagnostics["vega_kind"]`` kept).
- D-measure: ``measure = "Q-model:heston"`` (equal to the kept ``diagnostics["measure"]``);
  ``model_id = "heston"`` (``price``) or ``"heston_mc"`` (``price_mc``).
- R2: at T <= 1e-12 gamma at S = K is a Dirac mass (the payoff kink): NaN plus a
  ``diagnostics["warnings"]`` entry (Phase 1: 0, no warning). Off the strike gamma, vega, rho and
  the extras are 0 and theta is NaN (undefined at expiry, unchanged).
- R3: ``price_mc`` seeds via ``dlab._util.rng.make_rng`` with default ``DEFAULT_SEED`` (= 0);
  ``seed=None`` draws entropy recorded in ``diagnostics["seed"]``.
- D-inf: +/-inf in S, K, T, r, q, kappa, theta, xi, rho or v0 raises ValueError naming the
  argument (Phase 1: e.g. r = inf gave NaN, kappa = inf passed validation); ``n_paths`` (>= 2),
  ``n_steps`` (>= 1), ``max_nodes`` and ``n_nodes`` must be integers and ``u_max`` finite
  (Phase 1: ``price_mc`` did not validate n_paths / n_steps; n_steps = 0 divided by zero). NaN
  inputs still propagate (``price_mc`` now short-circuits them with ``diagnostics["error"]``;
  a NaN rho raised there before).

Feller condition: ``feller_satisfied`` is 2 kappa theta - xi^2 >= -1e-12 max(2 kappa theta,
xi^2), i.e. the boundary is inclusive up to rounding (2*2*0.04 - 0.4**2 = -2.8e-17 in float64).

Monte Carlo (``price_mc``): full-truncation Euler; the asset leg uses the SIMULATED v_t (bug
catalog #9) and positivity is handled by scheme, not np.abs (bug #10). When 2 kappa theta < xi^2
(beyond rounding) the diagnostics carry an explicit warning that the scheme is biased there.

Sources: Heston (1993) eqs. 10-18, 27; Albrecher, Mayer, Schoutens, Tistaert (2007) "The little
Heston trap"; Gatheral (2006) ch. 2; Lord and Kahl (2010); Gil-Pelaez (1951); spec
SPEC_heston_pq_box_rates §3.3-3.8; ERRATA HP-01, HP-02, HP-11, HP-13, HP-16, HP-17, HP-18,
HP-24, HP-28, MS-08, MS-19, MS-27, DO-01; Phase 2 interface contract §0 (R1, R2, R3), §1 (D-inf,
D-measure), §9.

Limitations:
- European only. Puts and calls share one integral pair; parity holds to rounding, so a parity
  test is not an independent check of the integral (ERRATA HP-23).
- The adaptive rule needs about 16 nodes per 16 radians of e^{iuk} over (0, u_max]: very short
  maturities combined with very deep strikes (|ln(F/K)| * u_max large; e.g. tau of seconds with
  K = 0.01 S) can exceed ``max_nodes`` (default 2^18); those strikes come back NaN with a
  diagnostic rather than a wrong number.
- Error estimates come from panel bisection, a tail bound and the CF modulus check, not a proof.
  They are conservative in every tested regime but can be fooled by features narrower than the
  head panels' smallest scale, or by a CF evaluation error that keeps |phi| <= 1.
- Greeks are finite differences on the base nodes: they inherit the price's quadrature accuracy
  (the error estimate covers prices, not their differences). With a loose ``quad_tol`` (up to
  1e-4) prices, and so Greeks, are correspondingly loose.
- Worthless options can come back O(1e-14 * S) negative from rounding; prices are not clipped.
- T <= 1e-12 returns the payoff (``price_mc`` too, exactly, SE 0); at expiry theta is undefined and
  reported as NaN.
- kappa - rho xi < 0 (share-measure variance explosive in mean) is flagged in diagnostics and
  priced to quad_tol up to |kappa - rho xi| tau = 300 (head grading, step 2); beyond that every
  strike is NaN with a diagnostic. The suite verifies the regime against the shifted-contour
  Lewis oracle (Im z = -alpha, kappa - rho xi alpha > 0) up to |kappa - rho xi| tau = 54 at
  1e-11 * S; development checks agreed to 1e-13 * S up to |kappa - rho xi| tau = 280 and over a
  200-set random grid (tau to 30y, xi to 2, |rho| to 0.95). Cost grows with the head depth
  (~0.4 s with Greeks at |kappa - rho xi| tau ~ 250). The Monte Carlo cross-check is not
  adapted to that regime.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.special import ndtr

from .._util.arrays import as_float_array
from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import (
    central_bump,
    check_finite_or_nan,
    check_lognormal_inputs,
    check_right,
)
from ..core.result import GreekVector, PricingResult
from .monte_carlo import _check_count, _r1, _strikes

_MEASURE = "Q-model:heston"
_VEGA_KIND = "sqrt_v0"
_LEGACY_U_MAX = 200.0
_LEGACY_N_NODES = 160
_N_GL = 16
_GL_X, _GL_W = np.polynomial.legendre.leggauss(_N_GL)
_PANEL_PHASE = 16.0        # max (complex rate x panel width) per 16-node panel, radians
_HEAD_RATIO = 0.25         # geometric grading of the head panels on (0, h]
_HEAD_LEVELS = 15          # base head depth: 0.25**15 ~ 9e-10 of h (+ HP-18 extra levels)
_MIN_UNIFORM = 4           # minimum number of panels across (0, u_max]
_QUAD_TOL = 1e-12          # target error relative to S e^{-qT} + K e^{-rT}
_HARD_TOL = 1e-7           # estimate above this after the budget -> NaN
_MAX_NODES = 2**18
_MAX_REFINE = 4
_MAX_HEAD_DEFICIT = 300.0    # largest |kappa - rho xi| T resolved by head grading (HP-18)
_MAX_HEAD_LEVELS = _HEAD_LEVELS + int(math.ceil(_MAX_HEAD_DEFICIT / math.log(4.0)))
_CHUNK = 2_000_000         # max strike x node elements per kernel block
_T_EXPIRY = 1e-12
_XI_STEP_FLOOR = 1e-6      # absolute floor of the dxi bump (review r8[5])
_FELLER_RTOL = 1e-12       # Feller boundary inclusive up to this relative rounding (r7[8])
_CF_EXCESS_WARN = 1e-12    # warn when max |phi| - 1 on the nodes exceeds this

_UNITS = {
    "delta": "dV/dS per 1.00 of spot",
    "gamma": "d2V/dS2 per (1.00 of spot)^2",
    "vega": "dV/d(sqrt v0): per 1.00 of spot vol sqrt(v0) (vega_kind 'sqrt_v0'; "
            "not a Black-Scholes implied-vol vega)",
    "theta": "dV/dt per calendar year (= -dV/dT)",
    "rho": "dV/dr per 1.00 of rate (q held fixed)",
    "dv0": "dV/dv0 per 1.00 of variance",
    "dtheta": "dV/dtheta per 1.00 of variance",
    "dxi": "dV/dxi per 1.00 of vol-of-vol",
    "drho": "dV/drho per 1.00 of correlation",
    "dkappa": "dV/dkappa per 1.00 of mean-reversion speed (1/year)",
}


# ---------------------------------------------------------------------------
# characteristic function
# ---------------------------------------------------------------------------

def _clog1p(w: np.ndarray) -> np.ndarray:
    """Principal log(1 + w) for complex w, accurate for tiny |w| (numpy's complex log1p is not)."""
    a, b = w.real, w.imag
    return 0.5 * np.log1p(a * (2.0 + a) + b * b) + 1j * np.arctan2(b, 1.0 + a)


def _cexpm1(z: np.ndarray) -> np.ndarray:
    """exp(z) - 1 for complex z, accurate for tiny |z| (version-independent)."""
    a, b = z.real, z.imag
    s = np.sin(0.5 * b)
    return (np.expm1(a) * np.cos(b) - 2.0 * s * s) + 1j * (np.exp(a) * np.sin(b))


def _log_cf_x(z, tau, kappa, theta, xi, rho, v0) -> np.ndarray:
    """log E[exp(i z x)], x = ln(S_T/F); trap-free, cancellation-free in xi. z complex array.

    Two algebraically equal branches, chosen per node so that neither beta + d nor beta - d is
    formed by cancellation (``st``: |beta + d| >= |beta - d|; ``dr``: the other case)."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    iz = 1j * z
    qz = z * (z + 1j)                         # z^2 + i z, exact near z = -i (the P1 peak)
    xi2 = xi * xi
    beta = kappa - rho * xi * iz
    d = np.sqrt(beta * beta + xi2 * qz)
    s = beta + d
    m_dir = beta - d
    st = np.abs(s) >= np.abs(m_dir)          # stable branch: no cancellation in beta - d
    dr = ~st
    A = np.empty_like(z)
    D = np.empty_like(z)
    Lx = np.empty_like(z)                     # log((1 - g e^{-d tau}) / (1 - g)) / xi^2
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        ss = s[st]
        As = -qz[st] / ss                     # (beta - d)/xi^2 without cancellation
        gs = xi2 * As / ss
        E = _cexpm1(-d[st] * tau)             # e^{-d tau} - 1
        W = qz[st] * E / (ss * ss * (1.0 - gs))    # w / xi^2
        w = xi2 * W
        ratio = np.ones_like(w)
        nz = w != 0
        ratio[nz] = _clog1p(w[nz]) / w[nz]
        A[st] = As
        Lx[st] = W * ratio
        D[st] = As * (-E) / (1.0 - gs * (1.0 + E))
        if np.any(dr):
            # Here |beta + d| < |beta - d|: beta + d is the cancelling sum (z = u - i near u = 0
            # when kappa - rho xi < 0). Form it as (beta^2 - d^2)/(beta - d) = -xi^2 q / (beta - d)
            # and e^{-d tau} directly (1 + expm1 cancels when Re(d) tau is large). ERRATA HP-18.
            m = m_dir[dr]
            sd = -xi2 * qz[dr] / m
            Ad = m / xi2
            gd = m / sd
            e = np.exp(-d[dr] * tau)
            A[dr] = Ad
            Lx[dr] = np.log((1.0 - gd * e) / (1.0 - gd)) / xi2
            D[dr] = Ad * (1.0 - e) / (1.0 - gd * e)
        C = kappa * theta * (A * tau - 2.0 * Lx)
    return C + D * v0


def _int_var(kappa, theta, v0, tau) -> float:
    """E^Q[Int_0^tau v dt] = theta tau + (v0 - theta)(1 - e^{-kappa tau}) / kappa."""
    kt = kappa * tau
    frac = -math.expm1(-kt) / kt if kt > 1e-10 else 1.0 - 0.5 * kt
    return theta * tau + (v0 - theta) * tau * frac


# ---------------------------------------------------------------------------
# quadrature
# ---------------------------------------------------------------------------

def _nodes(edges: np.ndarray):
    mid = 0.5 * (edges[1:] + edges[:-1])
    half = 0.5 * (edges[1:] - edges[:-1])
    u = (mid[:, None] + half[:, None] * _GL_X[None, :]).ravel()
    w = (half[:, None] * _GL_W[None, :]).ravel()
    return u, w


def _split(edges: np.ndarray) -> np.ndarray:
    out = np.empty(2 * edges.size - 1)
    out[0::2] = edges
    out[1::2] = 0.5 * (edges[1:] + edges[:-1])
    return out


def _legacy_nodes(u_max: float, n_nodes: int):
    x, w = np.polynomial.legendre.leggauss(n_nodes)
    return 0.5 * u_max * (x + 1.0), 0.5 * u_max * w


def _integrals(k: np.ndarray, u: np.ndarray, wu: np.ndarray, T, p, cf_check: bool = False):
    """(1/pi) Int Im[e^{iuk} phi(u - i)]/u and (1/pi) Int Im[e^{iuk} phi(u)]/u per strike.

    One CF pass per node set, cached across the strike vector. NaN k stays NaN.

    With ``cf_check`` also returns (bound, excess): |phi(u - i)| <= E[e^x] = 1 and |phi(u)| <= 1
    for any CF, so excess_j = max(0, max over nodes |phi_j| - 1) is a lower bound on the CF
    evaluation error, and bound_j = excess_j (1/pi) sum(w/u) bounds the integral error it implies
    if every node carried it. Panel bisection cannot see CF errors (both rules share the CF)."""
    phi1 = np.exp(_log_cf_x(u - 1j, T, *p))
    phi2 = np.exp(_log_cf_x(u, T, *p))
    wr = wu / u
    a = np.stack([wr * phi1.real, wr * phi2.real], axis=1)
    b = np.stack([wr * phi1.imag, wr * phi2.imag], axis=1)
    out = np.full((k.size, 2), np.nan)
    fin = np.flatnonzero(np.isfinite(k))
    step = max(1, _CHUNK // max(u.size, 1))
    for i0 in range(0, fin.size, step):
        idx = fin[i0:i0 + step]
        arg = np.outer(k[idx], u)
        out[idx] = np.sin(arg) @ a + np.cos(arg) @ b
    out /= np.pi
    if not cf_check:
        return out
    excess = np.maximum(np.array([np.max(np.abs(phi1)), np.max(np.abs(phi2))]) - 1.0, 0.0)
    return out, excess * (np.sum(wr) / np.pi), float(np.max(excess))


def _choose_umax(T, p, tol):
    """Smallest u_max on a geometric ladder beyond which the integrands are negligible.

    Returns (u_max, tail_estimate_in_probability_units) or (None, nan)."""
    kappa, theta, xi, rho, v0 = p
    log_tol = math.log(0.1 * tol)
    L = -log_tol
    u_g = math.sqrt(2.0 * L / _int_var(kappa, theta, v0, T))
    a_exp = math.sqrt(1.0 - rho * rho) * (v0 + kappa * theta * T) / xi
    u0 = max(u_g, L / a_exp)
    grid = u0 * 1.25 ** np.arange(-24, 48)
    lg = np.maximum(_log_cf_x(grid, T, *p).real, _log_cf_x(grid - 1j, T, *p).real) - np.log(grid)
    rate = -np.diff(lg) / np.diff(grid)                       # local decay rate of log|f|
    with np.errstate(divide="ignore", invalid="ignore"):
        log_tail = np.where(rate > 0, lg[:-1] - np.log(np.pi * np.where(rate > 0, rate, 1.0)),
                            np.inf)
    ok = (lg[:-1] <= log_tol) & (log_tail <= log_tol)
    if not ok[-1]:
        return None, math.nan
    bad = np.flatnonzero(~ok)
    j = 0 if bad.size == 0 else int(bad[-1]) + 1
    return float(grid[j]), float(math.exp(log_tail[j]))


def _cf_rate(T, p, u_max) -> float:
    """max |d log phi / du| over (0, u_max] for both integrands (probe grid of 256 points)."""
    up = np.linspace(0.0, u_max, 257)[1:]
    du = up[1] - up[0]
    r1 = np.abs(np.diff(_log_cf_x(up - 1j, T, *p))) / du
    r2 = np.abs(np.diff(_log_cf_x(up, T, *p))) / du
    return float(max(np.max(r1), np.max(r2)))


def _head_levels(T, p) -> int:
    """Head-panel depth: when kappa - rho xi < 0 the P1 integrand peaks at
    u ~ e^{-|kappa - rho xi| T} (ERRATA HP-18), so grade that many more factors of 4 below h."""
    kappa, _, xi, rho, _ = p
    deficit = max(0.0, -(kappa - rho * xi)) * T
    return _HEAD_LEVELS + int(math.ceil(deficit / math.log(1.0 / _HEAD_RATIO)))


def _initial_edges(u_max, h_target, max_nodes, levels=_HEAD_LEVELS):
    n_unif = max(_MIN_UNIFORM, int(math.ceil(u_max / h_target)))
    cap = max_nodes // (2 * _N_GL)                            # panels allowed in the base set
    if levels + n_unif > cap:
        n_unif = max(1, cap - levels)
        if levels + n_unif > cap:
            levels = max(0, cap - n_unif)
    h = u_max / n_unif
    head = h * _HEAD_RATIO ** np.arange(levels, 0, -1)
    return np.concatenate(([0.0], head, h * np.arange(1, n_unif + 1)))


def _adaptive(S, K, T, r, q, p, quad_tol, max_nodes):
    """Adaptive composite GL. Returns (I (nK,2), u, w, info)."""
    k = np.log(S / K) + (r - q) * T
    info = {"quadrature": "adaptive_composite_gauss_legendre", "cf_modulus_excess": math.nan}
    nan_out = np.full((K.size, 2), np.nan)
    levels = _head_levels(T, p)
    if levels > _MAX_HEAD_LEVELS:
        kmrx = p[0] - p[3] * p[2]
        info.update(u_max=math.nan, n_nodes=0, n_refinements=0,
                    error_by_strike=np.full(K.size, np.inf),
                    failure=f"|kappa - rho*xi| * T = {-kmrx * T:.4g} is beyond the resolvable "
                            f"HP-18 range ({_MAX_HEAD_DEFICIT:g}; the P1 integrand peaks at "
                            "u ~ e^{-|kappa - rho xi| T})")
        return nan_out, None, None, info
    u_max, tail = _choose_umax(T, p, quad_tol)
    if u_max is None:
        info.update(u_max=math.nan, n_nodes=0, n_refinements=0,
                    error_by_strike=np.full(K.size, np.inf),
                    failure="characteristic function does not decay below tolerance on the "
                            "u_max search ladder")
        return nan_out, None, None, info
    fin = np.isfinite(k)
    kmax = float(np.max(np.abs(k[fin]))) if np.any(fin) else 0.0
    h_target = _PANEL_PHASE / max(kmax + _cf_rate(T, p, u_max), 1e-300)
    edges = _initial_edges(u_max, h_target, max_nodes, levels)
    u, w = _nodes(edges)
    I, cfb, cfx = _integrals(k, u, w, T, p, cf_check=True)
    scale_q, scale_r = S * math.exp(-q * T), K * math.exp(-r * T)
    est = np.full(K.size, np.inf)
    n_ref = 0
    while n_ref < _MAX_REFINE:
        fine = _split(edges)
        if _N_GL * (fine.size - 1) > max_nodes:
            break
        uf, wf = _nodes(fine)
        If, cfb_f, cfx_f = _integrals(k, uf, wf, T, p, cf_check=True)
        n_ref += 1
        dI = np.abs(If - I)
        cfb, cfx = np.maximum(cfb, cfb_f), max(cfx, cfx_f)
        est = (scale_q * (dI[:, 0] + cfb[0]) + scale_r * (dI[:, 1] + cfb[1])
               + tail * (scale_q + scale_r))
        edges, u, w, I = fine, uf, wf, If
        if np.all(est[fin] <= quad_tol * (scale_q + scale_r[fin])):
            break
    info.update(u_max=u_max, n_nodes=int(u.size), n_refinements=n_ref, error_by_strike=est,
                tail_estimate=tail * (scale_q + scale_r), cf_modulus_excess=cfx,
                head_levels=levels)
    return I, u, w, info


def _hard_tol(quad_tol: float) -> float:
    """NaN threshold, relative to S e^{-qT} + K e^{-rT}: never tighter than the target, so a
    strike that met quad_tol is never NaN'd (review r8[2])."""
    return max(_HARD_TOL, quad_tol)


def _screen(I, est, S, K, T, r, q, quad_tol):
    """NaN the strikes whose error estimate exceeds _hard_tol(quad_tol) * scale."""
    scale = S * math.exp(-q * T) + K * math.exp(-r * T)
    bad = np.isfinite(K) & ~(est <= _hard_tol(quad_tol) * scale)
    I = I.copy()
    I[bad] = np.nan
    return I, bad, scale


# ---------------------------------------------------------------------------
# pricing kernels
# ---------------------------------------------------------------------------

def _bs_probs(S, K, T, r, q, p):
    """xi = 0: (P1, P2, 1-P1, 1-P2) from Black-Scholes with the deterministic average variance."""
    kappa, theta, _, _, v0 = p
    sd = math.sqrt(max(_int_var(kappa, theta, v0, T), 0.0))
    k = np.log(S / K) + (r - q) * T
    if sd == 0.0:
        P1 = P2 = np.where(k > 0, 1.0, np.where(k < 0, 0.0, 0.5))
        return P1, P2, 1.0 - P1, 1.0 - P2
    d1 = k / sd + 0.5 * sd
    d2 = d1 - sd
    return ndtr(d1), ndtr(d2), ndtr(-d1), ndtr(-d2)


def _assemble(S, K, T, r, q, right, I=None, probs=None):
    if probs is None:
        P1, P2 = 0.5 + I[:, 0], 0.5 + I[:, 1]
        Q1, Q2 = 0.5 - I[:, 0], 0.5 - I[:, 1]
    else:
        P1, P2, Q1, Q2 = probs
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    if right == "call":
        return S * dq * P1 - K * dr * P2, P1, Q1
    return K * dr * Q2 - S * dq * Q1, P1, Q1


def _value(S, K, T, r, q, p, right, nodes):
    """Price on a FIXED node set; used by the Greek bumps.

    With base nodes the CF is integrated on them for every leg, including a leg at xi = 0 (the
    CF is exact there), so quadrature errors cancel in the differences. Without nodes (the base
    was the xi = 0 closed form) xi = 0 legs use the closed form and xi > 0 legs an adaptive solve
    screened like the base price."""
    if nodes is not None:
        k = np.log(S / K) + (r - q) * T
        I = _integrals(k, nodes[0], nodes[1], T, p)
    elif p[2] == 0.0:
        return _assemble(S, K, T, r, q, right, probs=_bs_probs(S, K, T, r, q, p))[0]
    else:
        I, _, _, info = _adaptive(S, K, T, r, q, p, _QUAD_TOL, _MAX_NODES)
        I = _screen(I, info["error_by_strike"], S, K, T, r, q, _QUAD_TOL)[0]
    return _assemble(S, K, T, r, q, right, I=I)[0]


def _greeks(S, K, T, r, q, p, right, nodes, px, P1, Q1):
    dq = math.exp(-q * T)
    delta = dq * P1 if right == "call" else -dq * Q1
    kappa, theta, xi, rho, v0 = p

    def rev(S_=S, T_=T, r_=r, **kw):
        pp = dict(kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0)
        pp.update(kw)
        return _value(S_, K, T_, r_, q, tuple(pp[n] for n in ("kappa", "theta", "xi", "rho", "v0")),
                      right, nodes)

    hS = S * min(1e-4, 1e-2 * math.sqrt(_int_var(kappa, theta, v0, T)))
    s_up, s_dn, _ = central_bump(S, hS, lower=0.5 * S)
    hu, hd = s_up - S, S - s_dn
    gamma = 2.0 * ((rev(S_=s_up) - px) / hu - (px - rev(S_=s_dn)) / hd) / (hu + hd)

    sv = math.sqrt(v0)
    a, b, wdt = central_bump(sv, 1e-3 * sv, lower=0.5 * sv)
    vega = (rev(v0=a * a) - rev(v0=b * b)) / wdt

    a, b, wdt = central_bump(T, 1e-3 * T, lower=0.5 * T)   # h_T = 1e-3 T <= 0.01 T (MS-27)
    theta_g = -(rev(T_=a) - rev(T_=b)) / wdt

    a, b, wdt = central_bump(r, 1e-4)
    rho_g = (rev(r_=a) - rev(r_=b)) / wdt

    def d_param(name, x, h, lower, upper=None):
        up, dn, width = central_bump(x, h, lower=lower, upper=upper)
        return (rev(**{name: up}) - rev(**{name: dn})) / width

    extras = {
        "dv0": d_param("v0", v0, min(1e-4, 1e-2 * v0), 0.5 * v0),
        "dtheta": d_param("theta", theta, min(1e-4, 1e-2 * theta), 0.5 * theta),
        # absolute floor 1e-6 (a 1%-of-xi step is rounding noise for tiny xi, review r8[5]);
        # below xi = 1e-6 the lower leg sits at xi = 0 and the step taken is the denominator
        "dxi": d_param("xi", xi, max(min(1e-4, 1e-2 * xi), _XI_STEP_FLOOR), 0.0),
        "drho": d_param("rho", rho, min(1e-4, 0.25 * (1.0 - abs(rho))),
                        -1.0 + 0.5 * (1.0 + rho), 1.0 - 0.5 * (1.0 - rho)),
        "dkappa": d_param("kappa", kappa, min(1e-4, 1e-2 * kappa), 0.5 * kappa),
    }
    return GreekVector(delta=delta, gamma=gamma, vega=vega, theta=theta_g, rho=rho_g,
                       extras=extras, vega_kind=_VEGA_KIND)


_EXTRAS = ("dv0", "dtheta", "dxi", "drho", "dkappa")


def _const_greeks(n, delta, theta, rho, fill=0.0):
    z = np.full(n, fill)
    return GreekVector(delta=delta, gamma=z.copy(), vega=z.copy(), theta=theta, rho=rho,
                       extras={k: z.copy() for k in _EXTRAS}, vega_kind=_VEGA_KIND)


def _nan_greeks(n):
    return _const_greeks(n, np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan),
                         fill=np.nan)


def _greeks_where_priced(S, K, T, r, q, p, right, nodes, px, P1, Q1):
    """Greeks only for strikes whose price is finite; NaN elsewhere (review r8[0]).

    A NaN-priced strike failed its quadrature check, so revaluing it on the same nodes would
    give finite but meaningless sensitivities; it is not revalued at all."""
    n = K.size
    gv = _nan_greeks(n)
    ok = np.flatnonzero(np.isfinite(px))
    if ok.size == 0:
        return gv
    sub = _greeks(S, K[ok], T, r, q, p, right, nodes, px[ok], P1[ok], Q1[ok])
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        getattr(gv, f)[ok] = getattr(sub, f)
    for name in _EXTRAS:
        gv.extras[name][ok] = sub.extras[name]
    return gv


def _mask_greeks(gv, nan_mask):
    """Force NaN Greeks wherever the price is NaN (all branches)."""
    if gv is None or not np.any(nan_mask):
        return gv
    for f in ("delta", "gamma", "vega", "theta", "rho"):
        v = np.array(getattr(gv, f), dtype=float, copy=True)
        v[nan_mask] = np.nan
        setattr(gv, f, v)
    for name in list(gv.extras):
        v = np.array(gv.extras[name], dtype=float, copy=True)
        v[nan_mask] = np.nan
        gv.extras[name] = v
    return gv


def _require_scalars(fn: str, **named) -> tuple[float, ...]:
    """Only K is vectorized (review r7[9]): reject array S, T, r, q and model parameters with a
    clean ValueError instead of numpy's 'only 0-dimensional arrays' TypeError, then D-inf: the
    model parameters must be finite or NaN ("kappa must be finite or NaN ..."). Returns the
    values as floats (non-numeric input raises ValueError naming the argument)."""
    for name, v in named.items():
        if np.ndim(v) != 0:
            raise ValueError(f"heston.{fn} is vectorized over K only: {name} must be a scalar "
                             f"(got shape {np.shape(v)})")
    vals = {k: float(as_float_array(v, k)) for k, v in named.items()}   # None -> ValueError
    check_lognormal_inputs(S=vals["S"], T=vals["T"], r=vals["r"], q=vals["q"])
    check_finite_or_nan(**{k: v for k, v in vals.items() if k not in ("S", "T", "r", "q")})
    return tuple(vals.values())


def _feller(kappa, theta, xi):
    """(2 kappa theta - xi^2, satisfied). The boundary is inclusive up to rounding: the textbook
    kappa=2, theta=0.04, xi=0.4 gives -2.8e-17 in float64 (review r7[8])."""
    lhs, rhs = 2.0 * kappa * theta, xi * xi
    margin = lhs - rhs
    return margin, bool(margin >= -_FELLER_RTOL * max(lhs, rhs))


# ---------------------------------------------------------------------------
# public API
# ---------------------------------------------------------------------------

def price(
    S,
    K,
    T,
    r,
    q=0.0,
    right: str = "call",
    kappa: float = 2.0,
    theta: float = 0.04,
    xi: float = 0.4,
    rho: float = -0.7,
    v0: float = 0.04,
    greeks: bool = False,
    u_max: float | None = None,
    n_nodes: int | None = None,
    *,
    quad_tol: float = _QUAD_TOL,
    max_nodes: int = _MAX_NODES,
) -> PricingResult:
    """European option under Heston via CF integration. Vectorized over K only.

    ``u_max`` / ``n_nodes`` (either given) select the LEGACY fixed Gauss-Legendre rule; leave both
    None for the adaptive, convergence-checked quadrature. ``quad_tol`` is the target price error
    relative to S e^{-qT} + K e^{-rT}; strikes whose estimate stays above
    max(1e-7, quad_tol) of that scale are NaN. ``max_nodes`` caps the node count. Raises
    ValueError for invalid inputs and for array S, T, r, q or model parameters; NaN inputs
    propagate to NaN prices and Greeks. See the module docstring.
    """
    check_right(right)
    S, T, r, q, kappa, theta, xi, rho, v0 = _require_scalars(
        "price", S=S, T=T, r=r, q=q, kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0)
    K, K_shape = _strikes(K)
    check_lognormal_inputs(K=K)
    if kappa <= 0 or theta <= 0 or v0 <= 0 or xi < 0 or rho <= -1.0 or rho >= 1.0:
        raise ValueError("require kappa, theta, v0 > 0, xi >= 0 and -1 < rho < 1")
    if not 0.0 < quad_tol <= 1e-4:
        raise ValueError("quad_tol must be in (0, 1e-4]")
    max_nodes = _check_count("max_nodes", max_nodes, 8 * _N_GL)
    legacy = u_max is not None or n_nodes is not None
    if legacy:
        u_max = _LEGACY_U_MAX if u_max is None else float(u_max)
        n_nodes = _LEGACY_N_NODES if n_nodes is None else _check_count("n_nodes", n_nodes, 2)
        if not (math.isfinite(u_max) and u_max > 0):
            raise ValueError(f"legacy quadrature needs a finite u_max > 0 and n_nodes >= 2, "
                             f"got u_max={u_max!r}")
    p = (kappa, theta, xi, rho, v0)
    feller, feller_ok = _feller(kappa, theta, xi)
    kmrx = kappa - rho * xi
    diag = {
        "model": "heston_cf", "measure": "Q-model:heston", "method": "gil_pelaez_p1p2",
        "feller_2kt_minus_xi2": feller, "feller_satisfied": feller_ok,
        "kappa_minus_rho_xi": kmrx, "kappa_minus_rho_xi_negative": bool(kmrx < 0.0),
        "vega_kind": "sqrt_v0", "sensitivity_units": dict(_UNITS), "warnings": [],
        "quad_tol": quad_tol, "quad_nan_threshold": _hard_tol(quad_tol),
        "quad_converged": None, "quad_error_estimate": math.nan,
        "u_max": math.nan, "n_nodes": 0, "n_refinements": 0, "nan_strikes": 0,
        "cf_modulus_excess": math.nan,
    }
    if kmrx < 0.0:
        diag["warnings"].append(
            f"kappa - rho*xi = {kmrx:.6g} < 0: share-measure variance has negative mean "
            "reversion and the P1 integrand peaks sharply near u ~ exp(-|kappa - rho*xi| T) "
            "(ERRATA HP-18); resolved by deeper graded head panels, check quad_error_estimate")
    n = K.size
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    gv = None

    if any(math.isnan(x) for x in (S, T, r, q, *p)):
        px = np.full(n, np.nan)
        diag["quadrature"] = "nan_input"
        if greeks:
            gv = _nan_greeks(n)
    elif T <= _T_EXPIRY:
        sign = 1.0 if right == "call" else -1.0
        px = np.maximum(sign * (S - K), 0.0)
        diag["quadrature"] = "payoff_T0"
        diag["note"] = "T->0 intrinsic"
        if greeks:
            itm = np.where(sign * (S - K) > 0, 1.0, np.where(S == K, 0.5, 0.0))
            gv = _const_greeks(n, sign * itm, np.full(n, np.nan), np.zeros(n))
            diag["warnings"].append("theta is undefined at expiry: reported as NaN")
            at_k = S == K
            if np.any(at_k):   # R2: the payoff kink is a Dirac mass in gamma (was 0)
                gv.gamma = np.where(at_k, np.nan, gv.gamma)
                diag["warnings"].append(
                    f"T = 0 at S = K ({int(np.count_nonzero(at_k))} strike(s)): gamma is a Dirac "
                    "mass at the payoff kink and is reported as NaN (R2); delta uses the half "
                    "convention")
    elif S == 0.0:
        px = np.zeros(n) if right == "call" else K * dr
        px = np.where(np.isnan(K), np.nan, px)
        diag["quadrature"] = "limit_S0"
        if greeks:
            if right == "call":
                gv = _const_greeks(n, np.zeros(n), np.zeros(n), np.zeros(n))
            else:
                gv = _const_greeks(n, np.full(n, -dq), r * K * dr, -T * K * dr)
    else:
        nodes = None
        if xi == 0.0:
            px, P1, Q1 = _assemble(S, K, T, r, q, right, probs=_bs_probs(S, K, T, r, q, p))
            diag.update(quadrature="closed_form_bs_xi0", quad_converged=True,
                        quad_error_estimate=0.0, vbar=_int_var(kappa, theta, v0, T) / T)
        elif legacy:
            u, w = _legacy_nodes(u_max, n_nodes)
            k = np.log(S / K) + (r - q) * T
            I = _integrals(k, u, w, T, p)
            nodes = (u, w)
            px, P1, Q1 = _assemble(S, K, T, r, q, right, I=I)
            diag.update(quadrature="legacy_fixed_gauss_legendre", u_max=u_max, n_nodes=n_nodes)
            diag["warnings"].append(
                "legacy fixed Gauss-Legendre nodes: no convergence check; known errors at short "
                "maturities, deep strikes and kappa - rho*xi < 0 (ERRATA MS-08, DO-01, HP-18)")
        else:
            I, u, w, info = _adaptive(S, K, T, r, q, p, quad_tol, int(max_nodes))
            est = info["error_by_strike"]
            I, bad, scale = _screen(I, est, S, K, T, r, q, quad_tol)
            finite_k = np.isfinite(K)
            nodes = None if u is None else (u, w)
            px, P1, Q1 = _assemble(S, K, T, r, q, right, I=I)
            nan_strikes = int(np.count_nonzero(bad))
            conv = bool("failure" not in info and nan_strikes == 0
                        and np.all(est[finite_k] <= quad_tol * scale[finite_k]))
            est_f = est[finite_k]
            cfx = info["cf_modulus_excess"]
            diag.update(quadrature=info["quadrature"], u_max=info["u_max"],
                        n_nodes=info["n_nodes"], n_refinements=info["n_refinements"],
                        quad_converged=conv, nan_strikes=nan_strikes,
                        quad_error_estimate=float(np.max(est_f)) if est_f.size else 0.0,
                        quad_error_estimate_by_strike=est, cf_modulus_excess=cfx)
            if "head_levels" in info:
                diag["head_levels"] = info["head_levels"]
            if "failure" in info:
                diag["warnings"].append(f"{info['failure']}: all prices NaN")
            elif not conv:
                diag["warnings"].append(
                    f"quadrature did not reach quad_tol={quad_tol:g} within max_nodes="
                    f"{int(max_nodes)}: max error estimate {diag['quad_error_estimate']:.3g}; "
                    f"{nan_strikes} strike(s) above the NaN threshold "
                    f"{_hard_tol(quad_tol):g}*(S e^-qT + K e^-rT) returned as NaN")
            if cfx > _CF_EXCESS_WARN:
                diag["warnings"].append(
                    f"characteristic function evaluation error detected: max |phi| - 1 = "
                    f"{cfx:.3g} > 0 on the quadrature nodes; its bound is included in "
                    "quad_error_estimate")
        if greeks:
            gv = _greeks_where_priced(S, K, T, r, q, p, right, nodes, px, P1, Q1)
            diag["greeks_nodes"] = "same quadrature nodes as the base price"

    if greeks:
        gv = _mask_greeks(gv, np.isnan(px))
    res = PricingResult(px, gv, diagnostics=diag, measure=_MEASURE, model_id="heston")
    return _r1(res, K_shape, ("quad_error_estimate_by_strike",))


def price_mc(
    S,
    K,
    T,
    r,
    q=0.0,
    right: str = "call",
    kappa: float = 2.0,
    theta: float = 0.04,
    xi: float = 0.4,
    rho: float = -0.7,
    v0: float = 0.04,
    n_paths: int = 40_000,
    n_steps: int = 64,
    seed=DEFAULT_SEED,
) -> PricingResult:
    """Full-truncation Euler Monte Carlo (independent cross-check for the CF). Vectorized over K
    only.

    v_{t+dt} = v_t + kappa (theta - v_t^+) dt + xi sqrt(v_t^+ dt) Z_v
    x_{t+dt} = x_t + (r - q - v_t^+/2) dt + sqrt(v_t^+ dt) Z_s
    with corr(Z_s, Z_v) = rho. The asset leg uses the SIMULATED v_t^+. When the Feller condition
    2 kappa theta >= xi^2 fails (beyond rounding) the scheme is biased (variance mass near 0 is
    mis-represented); the diagnostics then carry a warning.

    ``n_paths`` must be an integer >= 2 and ``n_steps`` an integer >= 1. ``seed`` defaults to
    ``DEFAULT_SEED`` (= 0, reproducible); ``None`` draws fresh entropy recorded in
    ``diagnostics["seed"]``; a Generator is used in place (recorded as "generator"). A NaN in
    S, T, r, q or a model parameter returns NaN price and stderr plus
    ``diagnostics["error"] = "NaN input"`` without simulating. T <= 1e-12 returns the payoff
    max(w (S - K), 0) exactly with SE 0 and simulates nothing (``diagnostics["sampling"] =
    "deterministic_limit"``; fix round E8: exp(log S) gave 4.3e-14 at S = K). Returns measure
    ``"Q-model:heston"``, model_id ``"heston_mc"``, R1 shapes.
    """
    check_right(right)
    S, T, r, q, kappa, theta, xi, rho, v0 = _require_scalars(
        "price_mc", S=S, T=T, r=r, q=q, kappa=kappa, theta=theta, xi=xi, rho=rho, v0=v0)
    K, K_shape = _strikes(K)
    check_lognormal_inputs(K=K)
    if kappa <= 0 or theta <= 0 or v0 <= 0 or xi < 0 or rho <= -1.0 or rho >= 1.0:
        raise ValueError("require kappa, theta, v0 > 0, xi >= 0 and -1 < rho < 1")
    n_paths = _check_count("n_paths", n_paths, 2)
    n_steps = _check_count("n_steps", n_steps, 1)
    rng, seed_info = make_rng(seed)
    diag = {"model": "heston_mc", "measure": _MEASURE, "scheme": "full_truncation_euler",
            "n_paths": n_paths, "n_steps": n_steps, **seed_info}
    label = dict(measure=_MEASURE, model_id="heston_mc")
    if any(math.isnan(x) for x in (S, T, r, q, kappa, theta, xi, rho, v0)):
        nan = np.full(K.shape, np.nan)
        diag.update(error="NaN input", warnings=[])
        return _r1(PricingResult(nan, stderr=nan.copy(), diagnostics=diag, **label), K_shape)
    feller, feller_ok = _feller(kappa, theta, xi)
    if T <= _T_EXPIRY:
        # S_T = S: the payoff exactly, SE 0, nothing simulated (exp(log S) != S in floating
        # point gave 4.3e-14 at S = K before; fix round E8)
        sign = 1.0 if right == "call" else -1.0
        px = np.maximum(sign * (S - K), 0.0)
        diag.update({"sampling": "deterministic_limit", "note": "T->0 payoff (no simulation)",
                     "mean_negative_variance_fraction": 0.0, "feller_2kt_minus_xi2": feller,
                     "feller_satisfied": feller_ok, "warnings": []})
        se = np.where(np.isnan(px), np.nan, 0.0)
        return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
    dt = T / n_steps
    sqdt = np.sqrt(dt)
    x = np.full(n_paths, np.log(S))
    v = np.full(n_paths, v0)
    neg_frac = 0.0
    for _ in range(n_steps):
        vp = np.maximum(v, 0.0)
        neg_frac += float(np.mean(v < 0.0))
        Zs = rng.standard_normal(n_paths)
        Zp = rng.standard_normal(n_paths)
        Zv = rho * Zs + np.sqrt(1.0 - rho**2) * Zp
        x = x + (r - q - 0.5 * vp) * dt + np.sqrt(vp) * sqdt * Zs
        v = v + kappa * (theta - vp) * dt + xi * np.sqrt(vp) * sqdt * Zv
    ST = np.exp(x)
    sign = 1.0 if right == "call" else -1.0
    pay = np.exp(-r * T) * np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)
    px = pay.mean(axis=0)
    se = pay.std(axis=0, ddof=1) / np.sqrt(n_paths)
    warnings = []
    if not feller_ok:
        warnings.append(
            f"Feller condition violated (2 kappa theta = {2.0 * kappa * theta:.6g} < xi^2 = "
            f"{xi**2:.6g}): full-truncation Euler is biased here; use more steps or the CF "
            "price as the reference")
    diag.update({"mean_negative_variance_fraction": neg_frac / n_steps,
                 "feller_2kt_minus_xi2": feller, "feller_satisfied": feller_ok,
                 "warnings": warnings})
    return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
