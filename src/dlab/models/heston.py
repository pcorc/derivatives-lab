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
M04 (catalog MS.C20): ``price_mc(..., scheme="qe")`` selects Andersen's (2008) Quadratic-Exponential
scheme (psi_c = 1.5, central log-spot step K0..K4 with gamma1 = gamma2 = 1/2, martingale
correction applied by default); equations, diagnostics and limitations are in the M04 section at
the end of this module. The default ``scheme="full_truncation"`` is unchanged.

Sources: Heston (1993) eqs. 10-18, 27; Albrecher, Mayer, Schoutens, Tistaert (2007) "The little
Heston trap"; Gatheral (2006) ch. 2; Lord and Kahl (2010); Gil-Pelaez (1951); spec
SPEC_heston_pq_box_rates §3.3-3.8; ERRATA HP-01, HP-02, HP-11, HP-13, HP-16, HP-17, HP-18,
HP-24, HP-28, MS-08, MS-19, MS-27, DO-01; Phase 2 interface contract §0 (R1, R2, R3), §1 (D-inf,
D-measure), §9; Andersen (2008) J. Comput. Finance 11(3) eqs. 17-18, 23-28, 33 and §4.3.1 (QE,
catalog MS.C20).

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

Phase 8 appends (Heston 1993 replication; contract §5.1, rules H93-1 ... H93-5): the Table 1 constant
``HESTON93_TABLE1`` with its market ``HESTON93_MARKET`` (S = 100 assumed, not printed), the log-return
cumulants ``log_return_cumulants`` (Cauchy contour FFT) and density ``log_return_density`` (Fourier
inversion), both built on ``_log_cf_x``; see their docstrings. No public CF or COS pricer (Deferred).
"""
from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np
from scipy.special import ndtr, ndtri

from .._util.arrays import all_scalar, as_float_array, as_real_array, finalize
from .._util.rng import DEFAULT_SEED, make_rng
from .._util.validate import (
    central_bump,
    check_finite_or_nan,
    check_lognormal_inputs,
    check_right,
)
from ..core.result import GreekVector, PricingResult, validate_measure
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
    *,
    scheme: str = "full_truncation",
    martingale_correction: bool = True,
) -> PricingResult:
    """Full-truncation Euler Monte Carlo (independent cross-check for the CF). Vectorized over K
    only. ``scheme="qe"`` (M04, catalog MS.C20) switches to Andersen's (2008) Quadratic-Exponential
    scheme instead; see ``_price_mc_qe`` and the M04 section at the end of this module.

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

    ``scheme`` (keyword-only, appended in M04): ``"full_truncation"`` (default; output unchanged,
    bit for bit) or ``"qe"`` (Andersen 2008 QE, psi_c = 1.5, central log-spot step with
    gamma1 = gamma2 = 1/2). ``martingale_correction`` (keyword-only, default True) applies
    Andersen's martingale-corrected K0* in the QE log-spot step; it only exists for ``"qe"`` and
    passing False with ``"full_truncation"`` raises ValueError. ``diagnostics["scheme"]`` is
    ``"full_truncation_euler"`` or ``"andersen_qe"``.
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
    use_qe = _check_mc_scheme(scheme, martingale_correction)
    rng, seed_info = make_rng(seed)
    if use_qe:
        return _price_mc_qe(S, K, K_shape, T, r, q, right, kappa, theta, xi, rho, v0, n_paths,
                            n_steps, rng, seed_info, bool(martingale_correction))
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


# ===========================================================================
# Phase 7 additions (contract §4): parameter object, Feller warning, grid engine with CF caching and
# Greeks (HE4, HE5), four-way vega report (HE6), Forde-Jacquier limit (HE7), paths with Int v (HE8) and
# variance-reduced Monte Carlo (HE9). Appended only: price, price_mc and every kernel above are
# unchanged (HE1). Sources: SPEC_heston_pq_box_rates §3.1, §3.4, §3.8, §5, §6 A1, A5, §9 Groups 1-2;
# SPEC_DERIVATIVES_LAB §6.7, §9; catalog HP.C02, HP.C04, HP.C05, HP.C08, HP.C12, HP.C16; ERRATA HP-03,
# HP-11, HP-13, HP-17, HP-18, HP-28, HP-32, HP-33, MS-02, MS-27, GV-02, DO-01. Each public name below
# carries its equations, units, tag and limitations.
# ===========================================================================

class FellerWarning(UserWarning):
    """A calibrated Heston parameter set violates the Feller condition 2 kappa theta >= xi^2.

    Emitted once per calibration result (``dlab.calibration.heston``; contract HE3 / FT6), never at
    ``HestonParams`` construction and never by a pricer (pricing reports the flags in its diagnostics;
    deviation (19), owner question 16). Sources: catalog HP.C04, MS.C19; Phase 7 contract HE3."""


HESTON_PARAM_NAMES = ("kappa", "theta", "xi", "rho", "v0")
_P_LABEL = "P"
_PARAM_LABELS = (_MEASURE, _P_LABEL)


def _param_scalar(name: str, x) -> float:
    """One finite real Heston contract term (HE2: NaN, +/-inf, bools, arrays and non-numbers raise
    ValueError naming ``name``; kappa, theta, xi, rho, v0 are scalars that change the CF tables)."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a bool, got {x!r}")
    if isinstance(x, np.ndarray):
        if x.ndim != 0:
            raise ValueError(f"{name} must be a scalar (Heston parameters are not vectorized; "
                             f"only S, K, T, r, q, right and v0 broadcast), got shape {x.shape}")
        if x.dtype.kind not in "fiu":
            raise ValueError(f"{name} must be a real number, got {x!r}")
        x = x.item()
    if not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are refused in Heston parameters), "
                         f"got {v!r}")
    return v


def _check_param_domain(kappa: float, theta: float, xi: float, rho: float, v0: float) -> None:
    if not kappa > 0.0:
        raise ValueError(f"kappa must be > 0, got {kappa!r}")
    if not theta > 0.0:
        raise ValueError(f"theta must be > 0, got {theta!r}")
    if not xi >= 0.0:
        raise ValueError(f"xi must be >= 0, got {xi!r}")
    if not -1.0 < rho < 1.0:
        raise ValueError(f"rho must lie in (-1, 1), got {rho!r}")
    if not v0 > 0.0:
        raise ValueError(f"v0 must be > 0, got {v0!r}")


@dataclass(frozen=True, kw_only=True)
class HestonParams:
    """Heston parameter set: a frozen, hashable value type (contract HE2; catalog HP.C12).

    Fields (repo names; ERRATA HP reader flags: ``xi`` is the vol-of-vol, never ``sigma``):
    kappa (mean-reversion speed, per year, > 0), theta (long-run variance, annualized decimal^2, > 0),
    xi (vol-of-vol, variance-of-variance per sqrt(year), >= 0), rho (spot / variance correlation, in
    (-1, 1)), v0 (spot variance, annualized, > 0); ``measure`` "Q-model:heston" (risk-neutral, starred
    kappa*, theta*: the calibrated set; default) or "P" (after ``to_p``); ``lam`` the vol risk premium
    lambda of Heston (1993) Eq. 27, required (finite) iff the measure is "P" (lambda is never a fitted or
    Q-side field: HP §3.1, §7 C2); ``provenance`` free text or None. Every numeric field is stored as a
    Python float; NaN, +/-inf, bools, arrays and non-numbers raise ValueError naming the field. No
    warning at construction (calibration builds thousands of candidates; Feller is reported by the
    ``feller_*`` properties and warned once per fitted result, HE3).

    Eq. 27 (through ``dlab.measures``): kappa* = kappa_P + lambda, theta* = kappa_P theta_P /
    (kappa_P + lambda); xi, rho, v0 unchanged; kappa theta and so the Feller margin are invariant.

    Tag [R-exact] (Eq. 27 wrappers). Sources: SPEC_heston_pq_box_rates §5 (HestonParams), §3.1, §7 C2;
    catalog HP.C12; Phase 7 contract HE2.
    """

    kappa: float
    theta: float
    xi: float
    rho: float
    v0: float
    measure: str = _MEASURE
    lam: float | None = None
    provenance: str | None = None

    def __post_init__(self) -> None:
        vals = [_param_scalar(n, getattr(self, n)) for n in HESTON_PARAM_NAMES]
        _check_param_domain(*vals)
        for n, v in zip(HESTON_PARAM_NAMES, vals):
            object.__setattr__(self, n, v)
        if not isinstance(self.measure, str) or self.measure not in _PARAM_LABELS:
            raise ValueError(f"measure must be one of {_PARAM_LABELS}, got {self.measure!r}")
        if self.measure == _P_LABEL:
            if self.lam is None:
                raise ValueError("lam (the Eq. 27 vol risk premium) is required when measure is 'P'")
            object.__setattr__(self, "lam", _param_scalar("lam", self.lam))
        elif self.lam is not None:
            raise ValueError("lam must be None for a Q-labelled HestonParams (lambda is never a Q-side "
                             "or fitted field; use to_p(lam, provenance=...))")
        if self.provenance is not None and not isinstance(self.provenance, str):
            raise ValueError(f"provenance must be a str or None, got {self.provenance!r}")

    @property
    def feller_margin(self) -> float:
        """2 kappa theta - xi^2 (the same under P and Q: kappa theta and xi are invariant)."""
        return float(_feller(self.kappa, self.theta, self.xi)[0])

    @property
    def feller_ok(self) -> bool:
        """The inclusive rule of ``heston._feller``: margin >= -1e-12 max(2 kappa theta, xi^2)."""
        return bool(_feller(self.kappa, self.theta, self.xi)[1])

    @property
    def kappa_minus_rho_xi(self) -> float:
        """kappa - rho xi: the share-measure mean-reversion speed (< 0: ERRATA HP-18 regime)."""
        return float(self.kappa - self.rho * self.xi)

    def as_kwargs(self) -> dict[str, float]:
        """The five model keywords, for ``heston.price``, ``PricerSpec("heston", params=...)`` and
        ``HestonPricer`` (always all five: the scalar engines' defaults would apply silently)."""
        return {n: getattr(self, n) for n in HESTON_PARAM_NAMES}

    def replace(self, **changes) -> HestonParams:
        """A validated copy with ``changes`` applied (unknown names raise TypeError).

        ``measure`` and ``lam`` are refused (ValueError): a P/Q change must go through ``to_p`` /
        ``from_p`` (Eq. 27), since relabelling alone would leave Q values under a P label (R3-HMC-02)."""
        locked = [n for n in ("measure", "lam") if n in changes]
        if locked:
            raise ValueError(f"replace cannot change {' / '.join(locked)}: the measure label and lam move "
                             "only through the Eq. 27 conversion; use to_p(lam, provenance=...) for Q -> P "
                             "and HestonParams.from_p(...) for P -> Q")
        return dataclasses.replace(self, **changes)

    def to_p(self, lam, *, provenance) -> HestonParams:
        """P-measure parameters given lambda (Eq. 27 through ``measures.heston_q_to_p``):
        kappa_P = kappa* - lambda, theta_P = kappa* theta* / (kappa* - lambda); xi, rho, v0 unchanged.
        Needs a Q-labelled instance (ValueError naming measure) and kappa* - lambda > 0 (ValueError
        naming lam)."""
        if self.measure != _MEASURE:
            raise ValueError(f"to_p needs a Q-labelled HestonParams (measure {_MEASURE!r}), "
                             f"got measure {self.measure!r}")
        lam = _param_scalar("lam", lam)
        from .. import measures

        try:
            out = measures.heston_q_to_p(self.kappa, self.theta, lam)
        except ValueError as exc:
            raise ValueError(f"lam = {lam!r} is outside the Eq. 27 domain: {exc}") from None
        return HestonParams(kappa=out["kappa"], theta=out["theta"], xi=self.xi, rho=self.rho,
                            v0=self.v0, measure=_P_LABEL, lam=lam, provenance=provenance)

    @classmethod
    def from_p(cls, *, kappa, theta, lam, xi, rho, v0, provenance) -> HestonParams:
        """Risk-neutral parameters from P-measure (kappa, theta) and lambda (Eq. 27 through
        ``measures.heston_p_to_q``): kappa* = kappa + lambda, theta* = kappa theta / (kappa + lambda).
        The result is Q-labelled with ``lam`` None; kappa + lambda <= 0 raises naming lam."""
        kappa_p = _param_scalar("kappa", kappa)
        theta_p = _param_scalar("theta", theta)
        lam = _param_scalar("lam", lam)
        _check_param_domain(kappa_p, theta_p, _param_scalar("xi", xi), _param_scalar("rho", rho),
                            _param_scalar("v0", v0))
        from .. import measures

        try:
            out = measures.heston_p_to_q(kappa_p, theta_p, lam)
        except ValueError as exc:
            raise ValueError(f"lam = {lam!r} is outside the Eq. 27 domain: {exc}") from None
        return cls(kappa=out["kappa_star"], theta=out["theta_star"], xi=xi, rho=rho, v0=v0,
                   provenance=provenance)


def _grid_params(params) -> HestonParams:
    """A Q-labelled HestonParams from ``params`` (a HestonParams, or a duck-typed object exposing
    kappa, theta, xi, rho, v0; one without ``measure`` counts as Q). "P" raises naming params."""
    if params is None:
        raise ValueError("params is required: a Q-labelled HestonParams (kappa, theta, xi, rho, v0)")
    if isinstance(params, HestonParams):
        if params.measure != _MEASURE:
            raise ValueError(f"params is labelled {params.measure!r}: Heston prices need risk-neutral "
                             f"parameters (measure {_MEASURE!r}); convert with HestonParams.from_p")
        return params
    missing = [n for n in HESTON_PARAM_NAMES if not hasattr(params, n)]
    if missing:
        raise ValueError(f"params must be a HestonParams or expose {HESTON_PARAM_NAMES}; "
                         f"{type(params).__name__} lacks {missing}")
    label = getattr(params, "measure", None)
    if label is not None and not (isinstance(label, str) and label.startswith("Q")):
        raise ValueError(f"params is labelled {label!r}: Heston prices need risk-neutral parameters")
    return HestonParams(**{n: getattr(params, n) for n in HESTON_PARAM_NAMES})


def _log_cf_CD(z, tau, kappa, theta, xi, rho):
    """(C(z), D(z)) with log phi(z) = C + D v0: the algebra of ``_log_cf_x`` (same branches, same
    operations), split so one table serves every v0 of a T group (HE4). C and D do not depend on v0,
    S, K, r or q."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    iz = 1j * z
    qz = z * (z + 1j)
    xi2 = xi * xi
    beta = kappa - rho * xi * iz
    d = np.sqrt(beta * beta + xi2 * qz)
    s = beta + d
    m_dir = beta - d
    st = np.abs(s) >= np.abs(m_dir)
    dr = ~st
    A = np.empty_like(z)
    D = np.empty_like(z)
    Lx = np.empty_like(z)
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        ss = s[st]
        As = -qz[st] / ss
        gs = xi2 * As / ss
        E = _cexpm1(-d[st] * tau)
        W = qz[st] * E / (ss * ss * (1.0 - gs))
        w = xi2 * W
        ratio = np.ones_like(w)
        nz = w != 0
        ratio[nz] = _clog1p(w[nz]) / w[nz]
        A[st] = As
        Lx[st] = W * ratio
        D[st] = As * (-E) / (1.0 - gs * (1.0 + E))
        if np.any(dr):
            m = m_dir[dr]
            sd = -xi2 * qz[dr] / m
            Ad = m / xi2
            gd = m / sd
            e = np.exp(-d[dr] * tau)
            A[dr] = Ad
            Lx[dr] = np.log((1.0 - gd * e) / (1.0 - gd)) / xi2
            D[dr] = Ad * (1.0 - e) / (1.0 - gd * e)
        C = kappa * theta * (A * tau - 2.0 * Lx)
    return C, D


def _cf_tables(u, T, p4):
    """One CF-table pass (HE4 / HE-G3): C(u), D(u) of both Gil-Pelaez integrands (z = u - i and z = u)
    on one node set for one (T, kappa, theta, xi, rho)."""
    C1, D1 = _log_cf_CD(u - 1j, T, *p4)
    C2, D2 = _log_cf_CD(u, T, *p4)
    return C1, D1, C2, D2


_V_GROUP_MAX = 16          # unique v0 values of a group up to which phi is formed once per v0 (matmul path)


def _integrate_tables(k, v, u, wu, tables, cf_check=False, weights=None):
    """(1/pi) Int Im[e^{iuk} phi_j(u) W_j(u)] / u du per element (j = 1: z = u - i, j = 2: z = u) from
    cached CF tables (C1, D1, C2, D2), phi_j = exp(C_j + D_j v0). ``weights`` (W1, W2) defaults to 1
    (prices); (D1, D2) gives d/dv0 and (C1/theta, C2/theta) d/dtheta (HE6). Elements are grouped by
    exact v0: up to _V_GROUP_MAX unique values phi is formed once per v0 and the strikes go through one
    sin/cos matrix product; beyond that (bumped v0 per element) the integrand is formed per element.
    With ``cf_check`` also returns (bound (2,), excess) as ``_integrals``."""
    C1, D1, C2, D2 = tables
    W1, W2 = (None, None) if weights is None else weights
    wr = wu / u
    n = k.size
    out = np.full((n, 2), np.nan)
    excess = np.zeros(2)
    step = max(1, _CHUNK // max(u.size, 1))
    vu, inv = np.unique(v, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    if vu.size <= _V_GROUP_MAX:
        for m, vm in enumerate(vu):
            phi1 = np.exp(C1 + D1 * vm)
            phi2 = np.exp(C2 + D2 * vm)
            if cf_check:
                excess = np.maximum(excess, [np.max(np.abs(phi1)) - 1.0, np.max(np.abs(phi2)) - 1.0])
            if W1 is not None:
                phi1, phi2 = phi1 * W1, phi2 * W2
            a = np.stack([wr * phi1.real, wr * phi2.real], axis=1)
            b = np.stack([wr * phi1.imag, wr * phi2.imag], axis=1)
            sel = np.flatnonzero(inv == m)
            for i0 in range(0, sel.size, step):
                idx = sel[i0:i0 + step]
                arg = np.outer(k[idx], u)
                out[idx] = np.sin(arg) @ a + np.cos(arg) @ b
    else:
        for i0 in range(0, n, step):
            sl = slice(i0, i0 + step)
            vv = v[sl, None]
            ph = 1j * (k[sl, None] * u[None, :])
            for j, (C, D, W) in enumerate(((C1, D1, W1), (C2, D2, W2))):
                L = C[None, :] + D[None, :] * vv
                if cf_check:
                    excess[j] = max(excess[j], math.exp(float(np.max(L.real))) - 1.0)
                f = np.exp(L + ph)
                if W is not None:
                    f = f * W[None, :]
                out[sl, j] = f.imag @ wr
    out /= np.pi
    if not cf_check:
        return out
    excess = np.maximum(excess, 0.0)
    return out, excess * (np.sum(wr) / np.pi), float(np.max(excess))


def _grid_integrals(k, v, u, wu, T, p4):
    """``_integrals`` for a T group: one CF-table pass (``_cf_tables``), then the per-element integrals.

    Returns ((n, 2) integrals, CF bound (2,), CF modulus excess, tables)."""
    tables = _cf_tables(u, T, p4)
    I, cfb, cfx = _integrate_tables(k, v, u, wu, tables, cf_check=True)
    return I, cfb, cfx, tables


def _grid_adaptive(S, K, T, r, q, v, p4, quad_tol, max_nodes):
    """``_adaptive`` for one T group (HE4): one node set covers every element.

    u_max is the larger of the ladder choices at the smallest and largest v0 of the group (log |phi| is
    linear in v0, so the extremes bound the decay; the smallest v0 is the demanding one, ERRATA HP-11,
    HP-17), the panel width follows max |k| over the group and max |d log phi / du| at both v0
    extremes (DO-01), the head depth HP-18 (independent of v0). Each refinement is a new node set and
    so one more CF-table pass for the whole group. Returns (I (n, 2), est (n,), info); info carries the
    final ``nodes`` (u, w) and their ``tables`` (C1, D1, C2, D2) for the Greek bumps."""
    k = np.log(S / K) + (r - q) * T
    n = K.size
    info = {"n_cf_table_passes": 0, "n_refinements": 0, "cf_modulus_excess": math.nan,
            "u_max": math.nan, "n_nodes": 0, "nodes": None, "tables": None}
    nan_out, inf_est = np.full((n, 2), np.nan), np.full(n, np.inf)
    vmin, vmax = float(np.min(v)), float(np.max(v))
    pmin, pmax = (*p4, vmin), (*p4, vmax)
    levels = _head_levels(T, pmin)
    if levels > _MAX_HEAD_LEVELS:
        kmrx = p4[0] - p4[3] * p4[2]
        info["failure"] = (f"|kappa - rho*xi| * T = {-kmrx * T:.4g} is beyond the resolvable HP-18 "
                           f"range ({_MAX_HEAD_DEFICIT:g})")
        return nan_out, inf_est, info
    um_a, tail_a = _choose_umax(T, pmin, quad_tol)
    um_b, tail_b = (um_a, tail_a) if vmax == vmin else _choose_umax(T, pmax, quad_tol)
    if um_a is None or um_b is None:
        info["failure"] = "characteristic function does not decay below tolerance on the u_max ladder"
        return nan_out, inf_est, info
    u_max, tail = max(um_a, um_b), max(tail_a, tail_b)
    rate = _cf_rate(T, pmin, u_max)
    if vmax != vmin:
        rate = max(rate, _cf_rate(T, pmax, u_max))
    kmax = float(np.max(np.abs(k))) if n else 0.0
    h_target = _PANEL_PHASE / max(kmax + rate, 1e-300)
    edges = _initial_edges(u_max, h_target, max_nodes, levels)
    u, w = _nodes(edges)
    I, cfb, cfx, tables = _grid_integrals(k, v, u, w, T, p4)
    passes = 1
    scale_q, scale_r = S * np.exp(-q * T), K * np.exp(-r * T)
    est = inf_est
    n_ref = 0
    while n_ref < _MAX_REFINE:
        fine = _split(edges)
        if _N_GL * (fine.size - 1) > max_nodes:
            break
        uf, wf = _nodes(fine)
        If, cfb_f, cfx_f, tables_f = _grid_integrals(k, v, uf, wf, T, p4)
        passes += 1
        n_ref += 1
        dI = np.abs(If - I)
        cfb, cfx = np.maximum(cfb, cfb_f), max(cfx, cfx_f)
        est = (scale_q * (dI[:, 0] + cfb[0]) + scale_r * (dI[:, 1] + cfb[1])
               + tail * (scale_q + scale_r))
        edges, u, w, I, tables = fine, uf, wf, If, tables_f
        if np.all(est <= quad_tol * (scale_q + scale_r)):
            break
    info.update(n_cf_table_passes=passes, n_refinements=n_ref, cf_modulus_excess=cfx,
                u_max=float(u_max), n_nodes=int(u.size), head_levels=levels, nodes=(u, w), tables=tables)
    return I, est, info


#: v0 clustering of a T group whose shared node set misses quad_tol (review finding R3-HMC-01): a
#: cluster is bisected (at the geometric mean of its v0 range) only while max v0 > ratio * min v0, and
#: one T group makes at most ``_MAX_V0_RESOLVES`` extra solves, so the CF-table pass count stays bounded
#: independently of the number of elements.
_V0_SPLIT_RATIO = 2.0
_MAX_V0_RESOLVES = 16


def _grid_solve_group(S, K, T, r, q, v, p4, quad_tol, max_nodes):
    """``_grid_adaptive`` for one T group, re-solving the cells that miss quad_tol on v0-clustered node
    sets (R3-HMC-01).

    The shared node set takes u_max from the smallest v0 and the panel width from the largest v0, so a
    wide v0 spread at short tau with a deep strike can exhaust ``max_nodes`` for cells that a node set
    of their own resolves. Cells that miss quad_tol are re-solved as a sub-group: first all of them
    together when their v0 range is narrower than the group's, otherwise the two halves of a geometric
    v0 bisection. A cell takes the re-solved value only when its error estimate is smaller. Returns a
    list of (local indices, I, est, info) parts covering every cell once (each part with its own nodes
    and tables for the Greek bumps), the info of the first (shared) solve, and the CF-table pass count.
    """
    budget = [_MAX_V0_RESOLVES]
    passes = [0]

    def solve(idx, depth):
        I, e, info = _grid_adaptive(S[idx], K[idx], T, r[idx], q[idx], v[idx], p4, quad_tol, max_nodes)
        passes[0] += info["n_cf_table_passes"]
        parts = [(idx, I, e, info)]
        scale = S[idx] * np.exp(-q[idx] * T) + K[idx] * np.exp(-r[idx] * T)
        bad = ~(e <= quad_tol * scale)
        if not np.any(bad) or budget[0] <= 0:
            return parts, info
        vv = v[idx]
        vmin, vmax = float(np.min(vv)), float(np.max(vv))
        vb = vv[bad]
        if float(np.min(vb)) > vmin or float(np.max(vb)) < vmax:
            subsets = [bad]                                  # narrower v0 range: one sub-group
        elif vmax > _V0_SPLIT_RATIO * vmin:
            cut = math.sqrt(vmin * vmax)
            subsets = [bad & (vv <= cut), bad & (vv > cut)]
        else:
            return parts, info
        keep = np.ones(idx.size, dtype=bool)
        new_parts = []
        for sub in subsets:
            if not np.any(sub) or budget[0] <= 0:
                continue
            budget[0] -= 1
            pos = np.flatnonzero(sub)
            sub_parts, _ = solve(idx[pos], depth + 1)
            for s_idx, s_I, s_e, s_info in sub_parts:
                old = e[np.searchsorted(idx, s_idx)]
                better = (s_e < old) | (np.isnan(old) & ~np.isnan(s_e))
                if np.any(better):
                    new_parts.append((s_idx[better], s_I[better], s_e[better], s_info))
                    keep[np.searchsorted(idx, s_idx[better])] = False
        out = [(idx[keep], I[keep], e[keep], info)] if np.any(keep) else []
        return out + new_parts, info

    parts, info0 = solve(np.arange(K.size), 0)
    return parts, info0, passes[0]


def _int_var_cells(kappa, theta, v0, T):
    """``_int_var`` per cell (arrays v0, T > 0)."""
    kt = kappa * T
    small = kt <= 1e-10
    frac = np.where(small, 1.0 - 0.5 * kt, -np.expm1(-kt) / np.where(small, 1.0, kt))
    return theta * T + (v0 - theta) * T * frac


def _grid_right(right):
    """(is_call bool array, input ndim) from a string or an array of strings."""
    if isinstance(right, str):
        check_right(right)
        return np.asarray(right == "call"), 0
    try:
        ra = np.asarray(right)
    except (TypeError, ValueError):
        raise ValueError(f"right must be 'call' or 'put' (or an array of them), got {right!r}") from None
    if ra.dtype.kind not in "UO":
        raise ValueError(f"right must be 'call' or 'put' (or an array of them), got {right!r}")
    for val in set(ra.ravel().tolist()):
        if not isinstance(val, str):
            raise ValueError(f"right must be 'call' or 'put', got {val!r}")
        check_right(val)
    return ra == "call", ra.ndim


#: sensitivity units of the grid engine: ``_UNITS`` plus the Phase 7 extras (HE5; ERRATA HP-28, GV-02)
_GRID_UNITS = {
    **_UNITS,
    "epsilon": "dV/dq per 1.00 of dividend yield (r held fixed); analytic -tau S delta",
    "rho_b": "dV/dr with the carry b = r - q held fixed (r and q shifted together): -tau V, per 1.00 of "
             "rate (ERRATA GV-02)",
    "d_sqrt_theta": "dV/d(sqrt theta) per 1.00 of long-run vol sqrt(theta) (= 2 sqrt(theta) dtheta)",
    "parallel_var": "dV per 1.00 of variance added to both v0 and theta (= dv0 + dtheta; raises "
                    "E^Q[Int v dt] by exactly dv tau)",
    "parallel_vol": "dV per 1.00 of vol added to both sqrt(v0) and sqrt(theta) (= 2 sqrt(v0) dv0 + "
                    "2 sqrt(theta) dtheta)",
}
_GRID_EXTRAS = ("dv0", "dtheta", "dxi", "drho", "dkappa", "rho_b", "d_sqrt_theta", "parallel_var",
                "parallel_vol")
_GREEK_KEYS = ("delta", "gamma", "vega", "theta", "rho", "epsilon", "dv0", "dtheta", "dxi", "drho", "dkappa")


def _bump_cells(x, h, lower=None, upper=None):
    """Vectorized ``central_bump``: (up, dn, width) with legs clipped to [lower, upper]."""
    up, dn = x + h, x - h
    if upper is not None:
        up = np.minimum(up, upper)
    if lower is not None:
        dn = np.maximum(dn, lower)
    return up, dn, up - dn


def _assemble_cells(S, K, T, r, q, is_call, I):
    """Gil-Pelaez assembly per element (T scalar or array)."""
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    call = S * dq * (0.5 + I[:, 0]) - K * dr * (0.5 + I[:, 1])
    put = K * dr * (0.5 - I[:, 1]) - S * dq * (0.5 - I[:, 0])
    return np.where(is_call, call, put)


def _xi0_cells(S, K, T, r, q, v, kappa, theta, is_call):
    """xi = 0: Black-Scholes at the deterministic average variance per element. Returns (price, d1)."""
    sd = np.sqrt(np.maximum(_int_var_cells(kappa, theta, v, T), 0.0))
    lk = np.log(S / K) + (r - q) * T
    d1 = lk / sd + 0.5 * sd
    d2 = d1 - sd
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    call = S * dq * ndtr(d1) - K * dr * ndtr(d2)
    put = K * dr * ndtr(-d2) - S * dq * ndtr(-d1)
    return np.where(is_call, call, put), d1


def _bump_schedule(S, T, v, p4):
    """The bump steps of ``heston._greeks`` (HE5): per element for S, v0, r; shared for T and the
    scalar parameters. Returns a dict of (up, dn, width)."""
    kappa, theta, xi, rho = p4
    hS = S * np.minimum(1e-4, 1e-2 * np.sqrt(_int_var_cells(kappa, theta, v, T)))
    sv = np.sqrt(v)
    return {
        "S": _bump_cells(S, hS, lower=0.5 * S),
        "sqrt_v0": _bump_cells(sv, 1e-3 * sv, lower=0.5 * sv),
        "T": central_bump(T, 1e-3 * T, lower=0.5 * T),          # h_T = 1e-3 T <= 0.01 T (MS-27)
        "r": None,                                               # filled per call (needs r)
        "v0": _bump_cells(v, np.minimum(1e-4, 1e-2 * v), lower=0.5 * v),
        "theta": central_bump(theta, min(1e-4, 1e-2 * theta), lower=0.5 * theta),
        # absolute floor 1e-6 (review r8[5]); below it the lower leg sits at xi = 0
        "xi": central_bump(xi, max(min(1e-4, 1e-2 * xi), _XI_STEP_FLOOR), lower=0.0),
        "rho": central_bump(rho, min(1e-4, 0.25 * (1.0 - abs(rho))), lower=-1.0 + 0.5 * (1.0 + rho),
                            upper=1.0 - 0.5 * (1.0 - rho)),
        "kappa": central_bump(kappa, min(1e-4, 1e-2 * kappa), lower=0.5 * kappa),
    }


def _bumped_greeks(V, S, T, r, q, v, p4, px, delta):
    """Central differences of the value function ``V(S=, T=, r=, v=, p4=)`` (HE5); delta analytic."""
    kappa, theta, xi, rho = p4
    b = _bump_schedule(S, T, v, p4)
    s_up, s_dn, _ = b["S"]
    hu, hd = s_up - S, S - s_dn
    gamma = 2.0 * ((V(S=s_up) - px) / hu - (px - V(S=s_dn)) / hd) / (hu + hd)
    a_, b_, w_ = b["sqrt_v0"]
    vega = (V(v=a_ * a_) - V(v=b_ * b_)) / w_
    a_, b_, w_ = b["T"]
    theta_g = -(V(T=a_) - V(T=b_)) / w_
    a_, b_, w_ = _bump_cells(r, 1e-4)
    rho_g = (V(r=a_) - V(r=b_)) / w_
    a_, b_, w_ = b["v0"]
    dv0 = (V(v=a_) - V(v=b_)) / w_
    out = {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta_g, "rho": rho_g,
           "epsilon": -T * S * delta, "dv0": dv0}
    for name, i in (("dtheta", 1), ("dxi", 2), ("drho", 3), ("dkappa", 0)):
        a_, b_, w_ = b[{1: "theta", 2: "xi", 3: "rho", 0: "kappa"}[i]]
        up, dn = list(p4), list(p4)
        up[i], dn[i] = a_, b_
        out[name] = (V(p4=tuple(up)) - V(p4=tuple(dn))) / w_
    return out


def _group_greeks_cf(S, K, T, r, q, v, is_call, p4, nodes, tables, I, px, ctr):
    """HE5 Greeks of one T group on its base nodes. The CF tables are reused for the S, r, q and v0
    bumps (log phi = C + D v0 does not depend on S, K, r, q); T and each of kappa, theta, xi, rho cost two
    table passes (up and down legs): 10 per group, counted in ``ctr``."""
    u, w = nodes

    def V(S=S, T=T, r=r, v=v, p4=p4):
        if T == T0 and p4 is P0:
            tabs = tables
        else:
            tabs = _cf_tables(u, T, p4)
            ctr[0] += 1
        k = np.log(S / K) + (r - q) * T
        return _assemble_cells(S, K, T, r, q, is_call, _integrate_tables(k, v, u, w, tabs))

    T0, P0 = T, p4
    dq = np.exp(-q * T)
    delta = np.where(is_call, dq * (0.5 + I[:, 0]), -dq * (0.5 - I[:, 0]))
    return _bumped_greeks(V, S, T, r, q, v, p4, px, delta)


def _group_greeks_xi0(S, K, T, r, q, v, is_call, p4, px, quad_tol, max_nodes, ctr):
    """HE5 Greeks of one T group at xi = 0: the Black-Scholes closed form for every leg except the upper
    xi leg (xi = 1e-6), which is solved adaptively; its lower leg (xi = 0) is integrated on the SAME
    nodes (the CF is exact and cancellation-free at xi = 0), so quadrature errors cancel in dxi."""
    kappa, theta, xi, rho = p4

    def V(S=S, T=T, r=r, v=v, p4=p4):
        return _xi0_cells(S, K, T, r, q, v, p4[0], p4[1], is_call)[0]

    _, d1 = _xi0_cells(S, K, T, r, q, v, kappa, theta, is_call)
    dq = np.exp(-q * T)
    delta = np.where(is_call, dq * ndtr(d1), -dq * ndtr(-d1))
    out = _bumped_greeks(V, S, T, r, q, v, p4, px, delta)
    # dxi: one-sided at xi = 0+ (upper leg adaptive, lower leg on its nodes)
    up, _, width = central_bump(0.0, _XI_STEP_FLOOR, lower=0.0)
    pu = (kappa, theta, up, rho)
    I_u, est, info = _grid_adaptive(S, K, T, r, q, v, pu, quad_tol, max_nodes)
    ctr[0] += info["n_cf_table_passes"]
    if info["nodes"] is None:
        out["dxi"] = np.full(S.size, np.nan)
        return out
    u, w = info["nodes"]
    tabs0 = _cf_tables(u, T, (kappa, theta, 0.0, rho))
    ctr[0] += 1
    k = np.log(S / K) + (r - q) * T
    I_0 = _integrate_tables(k, v, u, w, tabs0)
    scale = S * np.exp(-q * T) + K * np.exp(-r * T)
    d = (_assemble_cells(S, K, T, r, q, is_call, I_u) - _assemble_cells(S, K, T, r, q, is_call, I_0)) / width
    out["dxi"] = np.where(est <= _hard_tol(quad_tol) * scale, d, np.nan)
    return out


def _analytic_cf_derivs(S, K, T, r, q, v, nodes, tables, theta):
    """dV/dv0 and dV/dtheta from d log phi / dv0 = D and d log phi / dtheta = C / theta on the base nodes
    (HE6; the same for calls and puts)."""
    u, w = nodes
    C1, D1, C2, D2 = tables
    k = np.log(S / K) + (r - q) * T
    dq, dr = np.exp(-q * T), np.exp(-r * T)
    Iv = _integrate_tables(k, v, u, w, tables, weights=(D1, D2))
    It = _integrate_tables(k, v, u, w, tables, weights=(C1 / theta, C2 / theta))
    return S * dq * Iv[:, 0] - K * dr * Iv[:, 1], S * dq * It[:, 0] - K * dr * It[:, 1]


def _grid_core(S, K, T, r, q, right, params, v0, greeks, quad_tol, max_nodes, *, analytic=False):
    """The engine behind ``price_grid`` and ``vega_report``: validation, broadcasting and the per-T-group
    solves. Returns a dict with flat arrays (``px``, ``est``, ``conv``, ``greeks`` dict or None,
    ``dv0_analytic`` / ``dtheta_analytic`` when asked), ``diag``, ``shape``, ``scalar`` and inputs."""
    p = _grid_params(params)
    if not isinstance(greeks, (bool, np.bool_)):
        raise ValueError(f"greeks must be a bool, got {greeks!r}")
    greeks = bool(greeks)
    if (isinstance(quad_tol, (bool, np.bool_)) or not isinstance(quad_tol, (int, float, np.floating))
            or not 0.0 < quad_tol <= 1e-4):
        raise ValueError(f"quad_tol must be in (0, 1e-4], got {quad_tol!r}")
    quad_tol = float(quad_tol)
    max_nodes = _check_count("max_nodes", max_nodes, 8 * _N_GL)

    arrs = {n: as_real_array(x, n) for n, x in (("S", S), ("K", K), ("T", T), ("r", r), ("q", q))}
    check_lognormal_inputs(S=arrs["S"], K=arrs["K"], T=arrs["T"], r=arrs["r"], q=arrs["q"])
    is_call, right_ndim = _grid_right(right)
    if v0 is None:
        v_arr = np.asarray(p.v0, dtype=float)
        scalar = all_scalar(*arrs.values()) and right_ndim == 0
    else:
        v_arr = as_real_array(v0, "v0")
        check_finite_or_nan(v0=v_arr)
        with np.errstate(invalid="ignore"):
            if np.any(v_arr <= 0.0):
                raise ValueError("v0 must be > 0 (NaN marks a missing cell)")
        scalar = all_scalar(*arrs.values(), v_arr) and right_ndim == 0
    shape = np.broadcast_shapes(*(np.shape(a) for a in (*arrs.values(), is_call, v_arr)))
    Sb, Kb, Tb, rb, qb = (np.broadcast_to(a, shape).astype(float).ravel() for a in arrs.values())
    cb = np.broadcast_to(is_call, shape).ravel()
    vb = np.broadcast_to(v_arr, shape).astype(float).ravel()
    n = Sb.size

    kappa, theta, xi, rho = p.kappa, p.theta, p.xi, p.rho
    p4 = (kappa, theta, xi, rho)
    feller, feller_ok = _feller(kappa, theta, xi)
    kmrx = kappa - rho * xi
    diag = {
        "engine": "grid", "model": "heston_cf", "measure": _MEASURE, "method": "gil_pelaez_p1p2",
        "quadrature": "closed_form_bs_xi0" if xi == 0.0 else "adaptive_composite_gauss_legendre",
        "feller_2kt_minus_xi2": feller, "feller_satisfied": feller_ok,
        "kappa_minus_rho_xi": kmrx, "kappa_minus_rho_xi_negative": bool(kmrx < 0.0),
        "vega_kind": _VEGA_KIND, "sensitivity_units": dict(_GRID_UNITS), "warnings": [],
        "quad_tol": quad_tol, "quad_nan_threshold": _hard_tol(quad_tol),
        "n_cf_table_passes": 0, "n_refinements": {}, "u_max": {}, "n_nodes": {},
        "cf_modulus_excess": math.nan,
    }
    if kmrx < 0.0:
        diag["warnings"].append(
            f"kappa - rho*xi = {kmrx:.6g} < 0: share-measure variance has negative mean reversion and "
            "the P1 integrand peaks sharply near u ~ exp(-|kappa - rho*xi| T) (ERRATA HP-18); resolved "
            "by deeper graded head panels, check quad_error_estimate")

    px = np.full(n, np.nan)
    est = np.full(n, np.nan)
    conv = np.zeros(n, dtype=bool)
    G = {key: np.full(n, np.nan) for key in _GREEK_KEYS} if greeks else None
    an_v = np.full(n, np.nan) if analytic else None
    an_t = np.full(n, np.nan) if analytic else None
    ctr = [0]
    live = ~(np.isnan(Sb) | np.isnan(Kb) | np.isnan(Tb) | np.isnan(rb) | np.isnan(qb) | np.isnan(vb))
    sign = np.where(cb, 1.0, -1.0)

    expiry = live & (Tb <= _T_EXPIRY)
    if np.any(expiry):
        px[expiry] = np.maximum(sign[expiry] * (Sb[expiry] - Kb[expiry]), 0.0)
        est[expiry], conv[expiry] = 0.0, True
        if greeks:
            e = np.flatnonzero(expiry)
            diff = sign[e] * (Sb[e] - Kb[e])
            at_k = Sb[e] == Kb[e]
            itm = np.where(diff > 0, 1.0, np.where(at_k, 0.5, 0.0))
            G["delta"][e] = sign[e] * itm
            G["gamma"][e] = np.where(at_k, np.nan, 0.0)
            for key in ("vega", "rho", "epsilon", "dv0", "dtheta", "dxi", "drho", "dkappa"):
                G[key][e] = 0.0
            diag["warnings"].append("theta is undefined at expiry: reported as NaN")
            if np.any(at_k):
                diag["warnings"].append(
                    f"T = 0 at S = K ({int(np.count_nonzero(at_k))} cell(s)): gamma is a Dirac mass at the "
                    "payoff kink and is reported as NaN (R2); delta uses the half convention")
        if analytic:
            an_v[expiry], an_t[expiry] = 0.0, 0.0
    zero_s = live & ~expiry & (Sb == 0.0)
    if np.any(zero_s):
        z = np.flatnonzero(zero_s)
        dr0 = np.exp(-rb[z] * Tb[z])
        px[z] = np.where(cb[z], 0.0, Kb[z] * dr0)
        est[z], conv[z] = 0.0, True
        if greeks:
            G["delta"][z] = np.where(cb[z], 0.0, -np.exp(-qb[z] * Tb[z]))
            G["theta"][z] = np.where(cb[z], 0.0, rb[z] * Kb[z] * dr0)
            G["rho"][z] = np.where(cb[z], 0.0, -Tb[z] * Kb[z] * dr0)
            for key in ("gamma", "vega", "epsilon", "dv0", "dtheta", "dxi", "drho", "dkappa"):
                G[key][z] = 0.0
        if analytic:
            an_v[z], an_t[z] = 0.0, 0.0
    rest = np.flatnonzero(live & ~expiry & ~zero_s)

    if rest.size and xi == 0.0:
        T_rest = Tb[rest]
        for t in np.unique(T_rest):
            g = rest[T_rest == t]
            t = float(t)
            s_, k_, r_, q_, v_, c_ = Sb[g], Kb[g], rb[g], qb[g], vb[g], cb[g]
            val, d1 = _xi0_cells(s_, k_, t, r_, q_, v_, kappa, theta, c_)
            px[g] = val
            est[g], conv[g] = 0.0, True
            if greeks:
                gg = _group_greeks_xi0(s_, k_, t, r_, q_, v_, c_, p4, val, quad_tol, max_nodes, ctr)
                for key in _GREEK_KEYS:
                    G[key][g] = gg[key]
            if analytic:
                sd = np.sqrt(_int_var_cells(kappa, theta, v_, t))
                vega_bs = s_ * np.exp(-q_ * t) * np.exp(-0.5 * d1 * d1) / math.sqrt(2.0 * math.pi)
                dvbar = vega_bs * math.sqrt(t) / (2.0 * sd / math.sqrt(t))     # dV/d(vbar)
                w0 = -math.expm1(-kappa * t) / (kappa * t) if kappa * t > 1e-10 else 1.0 - 0.5 * kappa * t
                an_v[g], an_t[g] = dvbar * w0, dvbar * (1.0 - w0)
    elif rest.size:
        failures, unconverged, cf_max = [], 0, 0.0
        T_rest = Tb[rest]
        for t in np.unique(T_rest):
            g = rest[T_rest == t]
            t = float(t)
            s_, k_, r_, q_, v_, c_ = Sb[g], Kb[g], rb[g], qb[g], vb[g], cb[g]
            parts, info0, n_pass = _grid_solve_group(s_, k_, t, r_, q_, v_, p4, quad_tol, max_nodes)
            ctr[0] += n_pass
            diag["n_refinements"][t] = int(info0["n_refinements"])
            diag["u_max"][t] = info0["u_max"]
            diag["n_nodes"][t] = info0["n_nodes"]
            if len(parts) > 1 or (parts and parts[0][3] is not info0):
                diag.setdefault("v0_clusters", {})[t] = len(parts)
            group_failures = {}
            for loc, I, e, info in parts:
                if math.isfinite(info["cf_modulus_excess"]):
                    cf_max = max(cf_max, info["cf_modulus_excess"])
                gl = g[loc]
                sl_, kl_, rl_, ql_, vl_, cl_ = s_[loc], k_[loc], r_[loc], q_[loc], v_[loc], c_[loc]
                scale = sl_ * np.exp(-ql_ * t) + kl_ * np.exp(-rl_ * t)
                bad = ~(e <= _hard_tol(quad_tol) * scale)
                val = _assemble_cells(sl_, kl_, t, rl_, ql_, cl_, I)
                val[bad] = np.nan
                px[gl] = val
                est[gl] = e
                ok = ~bad & (e <= quad_tol * scale)
                conv[gl] = ok
                if "failure" in info:
                    group_failures[info["failure"]] = group_failures.get(info["failure"], 0) + loc.size
                unconverged += int(np.count_nonzero(~ok))
                fin = np.flatnonzero(~bad)
                if fin.size and info["nodes"] is not None and (greeks or analytic):
                    gi = gl[fin]
                    args = (sl_[fin], kl_[fin], t, rl_[fin], ql_[fin], vl_[fin])
                    if greeks:
                        gg = _group_greeks_cf(*args, cl_[fin], p4, info["nodes"], info["tables"], I[fin],
                                              val[fin], ctr)
                        for key in _GREEK_KEYS:
                            G[key][gi] = gg[key]
                    if analytic:
                        an_v[gi], an_t[gi] = _analytic_cf_derivs(*args, info["nodes"], info["tables"],
                                                                 theta)
            for msg, cnt in sorted(group_failures.items()):
                where = ("every cell of that T group is NaN" if cnt == g.size
                         else f"{cnt} cell(s) of that T group are NaN")
                failures.append(f"T = {t:.6g}: {msg}: {where}")
        diag["cf_modulus_excess"] = cf_max
        for f in failures:
            diag["warnings"].append(f)
        if unconverged:
            diag["warnings"].append(
                f"quadrature did not reach quad_tol={quad_tol:g} within max_nodes={max_nodes} on "
                f"{unconverged} cell(s); cells above the NaN threshold {_hard_tol(quad_tol):g}*(S e^-qT "
                "+ K e^-rT) are NaN (see quad_error_estimate)")
        if cf_max > _CF_EXCESS_WARN:
            diag["warnings"].append(
                f"characteristic function evaluation error detected: max |phi| - 1 = {cf_max:.3g} > 0 "
                "on the quadrature nodes; its bound is included in quad_error_estimate")

    diag["n_cf_table_passes"] = int(ctr[0])
    nan_px = np.isnan(px)
    diag["nan_cells"] = int(np.count_nonzero(nan_px))
    if greeks:
        for key in _GREEK_KEYS:
            G[key][nan_px] = np.nan
        diag["greeks_nodes"] = "same quadrature nodes as the base price"
    return {"px": px, "est": est, "conv": conv, "G": G, "an_v": an_v, "an_t": an_t, "diag": diag,
            "shape": shape, "scalar": bool(scalar), "S": Sb, "K": Kb, "T": Tb, "r": rb, "q": qb, "v": vb,
            "is_call": cb, "params": p}


def _grid_extras(G, px, T, v, theta):
    """The HE5 extras dict from the raw Greek arrays (flat)."""
    st = math.sqrt(theta)
    return {"dv0": G["dv0"], "dtheta": G["dtheta"], "dxi": G["dxi"], "drho": G["drho"],
            "dkappa": G["dkappa"], "rho_b": -T * px, "d_sqrt_theta": 2.0 * st * G["dtheta"],
            "parallel_var": G["dv0"] + G["dtheta"],
            "parallel_vol": 2.0 * np.sqrt(v) * G["dv0"] + 2.0 * st * G["dtheta"]}


def price_grid(S, K, T, r, q=0.0, right="call", *, params, v0=None, greeks=False, quad_tol=_QUAD_TOL,
               max_nodes=_MAX_NODES) -> PricingResult:
    """Heston European prices (and opt-in Greeks) on a broadcast grid, with characteristic-function caching.

    Broadcasts S, K, T, r, q, ``right`` (a string or an array of strings) and an optional ``v0``
    override (array OK; default ``params.v0``) to one shape (R1: all-0-d input gives Python floats,
    any ndim >= 1 input arrays of the broadcast shape). kappa, theta, xi, rho come from ``params`` (a
    Q-labelled ``HestonParams``, or a duck-typed object with those attributes and no "P" label; a "P"
    HestonParams raises ValueError naming params) and stay scalar: they change the CF tables.

    Engine (HE4; the quadrature of ``heston.price``, module docstring, run once per T group): log phi =
    C(u) + D(u) v0 with C, D independent of v0, S, K, r, q. Per unique T one node set covers every
    element of the group (u_max from the v0 extremes, panel width from max |k| and max |d log phi/du|
    over the group, head depth by HP-18); the tables C, D of both integrands are computed once per
    (T, node set) and reused by every S, K, r, q, v0 of the group. Each adaptive doubling is a new node
    set and one more table pass for the whole group: ``diagnostics["n_refinements"][T]``; the pass count
    never scales with the element count. Cells that miss quad_tol on the shared set (a wide v0 spread at
    short tau with a deep strike can exhaust ``max_nodes``: u_max follows the smallest v0, the panel width
    the largest) are re-solved on v0-clustered node sets of their own (at most 16 extra solves per T
    group; a cell keeps the smaller error estimate; ``diagnostics["v0_clusters"][T]`` counts the final
    node sets of such a group), so a cell is NaN only where its own node set also fails. Per-element error estimate, NaN screening at max(1e-7,
    quad_tol)(S e^{-qT} + K e^{-rT}), the xi = 0 Black-Scholes branch (average variance per v0), the
    T <= 1e-12 payoff and the S = 0 limits are those of ``heston.price``. No cross-call cache.

    Greeks (``greeks=True``; HE5, raw calculus as ``heston.price``): delta analytic (e^{-qT} P1; put
    -e^{-qT}(1 - P1)); gamma, theta (dV/dt per calendar year), rho (dV/dr, q fixed), vega = dV/d sqrt(v0)
    (``vega_kind = "sqrt_v0"``) and the extras dv0, dtheta, dxi, drho, dkappa by central bumps on the
    base nodes (h = min(h_abs, 1% of the parameter), the actual step as denominator, xi floor 1e-6,
    theta step 1e-3 T; ERRATA MS-27). The S, r, q and v0 bumps reuse the group's CF tables; T and each of
    kappa, theta, xi, rho cost two table passes (10 per T group). New in Phase 7: ``GreekVector.epsilon``
    = dV/dq = -tau S delta (analytic; the identity rho_r + epsilon = -tau V holds up to the rho bump's
    error) and the extras ``rho_b`` = -tau V (GV-02), ``d_sqrt_theta`` = 2 sqrt(theta) dtheta,
    ``parallel_var`` = dv0 + dtheta, ``parallel_vol`` = 2 sqrt(v0) dv0 + 2 sqrt(theta) dtheta; units in
    ``diagnostics["sensitivity_units"]`` (HP-28). At xi = 0 every leg is the closed form except the
    upper xi leg (xi = 1e-6, adaptive; its xi = 0 partner is integrated on the same nodes): dxi is the
    one-sided derivative at xi = 0+. At T <= 1e-12 gamma at S = K is NaN with a warning (R2) and theta
    is NaN; a NaN-priced cell has NaN Greeks.

    Diagnostics: engine "grid", quad_converged (per cell: estimate <= quad_tol x scale; False on NaN
    cells), quad_error_estimate (per cell, currency per share; NaN on NaN-input cells, 0 on closed-form
    cells), n_cf_table_passes (every ``_cf_tables`` evaluation of the call, Greek legs included),
    n_refinements, u_max and n_nodes (mappings T -> value, of the shared node set), v0_clusters (only
    for T groups that were re-solved), nan_cells, feller_2kt_minus_xi2,
    feller_satisfied, kappa_minus_rho_xi (+ _negative), vega_kind, sensitivity_units, warnings. Pricing
    never emits ``FellerWarning`` (HE3). Measure "Q-model:heston", model_id "heston".

    Input policy: +/-inf raises ValueError naming the argument, bools and non-numbers too; S >= 0,
    K > 0, T >= 0, v0 > 0; NaN propagates cell by cell.

    Tag [M]. Sources: SPEC_heston_pq_box_rates §3.8, §9 Group 1; IMPLEMENTATION_PLAN §4 Phase 7 bullet 2;
    catalog HP.C01, HP.C02 (gaps c, d), HP.C08; Phase 7 contract HE4, HE5; ERRATA HP-11, HP-13, HP-17,
    HP-18, HP-28, HP-33, DO-01, GV-02, MS-27.
    Limitations: the elements of a T group share one node set, so a group mixing very deep and near
    strikes pays the deepest strike's panel width for all, and v0-cluster re-solves add CF-table passes
    (each with its own Greek legs) to groups that do not converge on the shared set; v0 values are grouped exactly (one phi
    evaluation per unique v0 per pass, per element beyond 16 unique values); Greeks are finite
    differences on the base nodes and inherit the price accuracy; worthless options can come back
    O(1e-14 S) negative (HP-33).
    """
    out = _grid_core(S, K, T, r, q, right, params, v0, greeks, quad_tol, max_nodes)
    shape, scalar, diag = out["shape"], out["scalar"], out["diag"]
    diag["quad_converged"] = out["conv"].reshape(shape)
    diag["quad_error_estimate"] = out["est"].reshape(shape)
    gv = None
    if out["G"] is not None:
        G = {k_: v_.reshape(shape) for k_, v_ in out["G"].items()}
        extras = _grid_extras(out["G"], out["px"], out["T"], out["v"], out["params"].theta)
        gv = GreekVector(delta=G["delta"], gamma=G["gamma"], vega=G["vega"], theta=G["theta"],
                         rho=G["rho"], extras=extras, epsilon=G["epsilon"], vega_kind=_VEGA_KIND)
        if not scalar:
            gv.extras = {k_: v_.reshape(shape) for k_, v_ in extras.items()}
    res = PricingResult(out["px"].reshape(shape), gv, diagnostics=diag, measure=_MEASURE, model_id="heston")
    return finalize(res, scalar, shape=None if scalar else shape,
                    diagnostics_keys=("quad_converged", "quad_error_estimate"))


# ---------------------------------------------------------------------------
# HE6 four-way vega report, HE7 Forde-Jacquier limit
# ---------------------------------------------------------------------------

_REPORT_FIELDS = ("price", "dv0", "dtheta", "drho", "dxi", "dkappa", "vega_sqrt_v0", "d_sqrt_theta",
                  "parallel_var", "parallel_vol", "epsilon", "rho_r", "rho_b", "model_iv",
                  "bs_vega_at_model_iv")
_REPORT_UNITS = {
    "price": "currency per share",
    "dv0": _UNITS["dv0"],
    "dtheta": _UNITS["dtheta"],
    "drho": _UNITS["drho"],
    "dxi": _UNITS["dxi"],
    "dkappa": _UNITS["dkappa"],
    "vega_sqrt_v0": _UNITS["vega"],
    "d_sqrt_theta": _GRID_UNITS["d_sqrt_theta"],
    "parallel_var": _GRID_UNITS["parallel_var"],
    "parallel_vol": _GRID_UNITS["parallel_vol"],
    "epsilon": _GRID_UNITS["epsilon"],
    "rho_r": _UNITS["rho"],
    "rho_b": _GRID_UNITS["rho_b"],
    "model_iv": "Black-Scholes implied vol of the Heston price, decimal per year (label Q-model:heston, "
                "GP-27)",
    "bs_vega_at_model_iv": "dBS/dsigma per 1.00 of implied vol at the Heston-implied vol (vega_kind "
                           "'sigma'; a separate field, never GreekVector.vega)",
}
_REPORT_VEGA_KINDS = {f: None for f in _REPORT_FIELDS}
_REPORT_VEGA_KINDS.update(vega_sqrt_v0=_VEGA_KIND, bs_vega_at_model_iv="sigma")


def _ro_array(x):
    a = np.array(x, dtype=float, copy=True)
    a.setflags(write=False)
    return a


@dataclass(frozen=True, kw_only=True, eq=False)
class HestonVegaReport:
    """The four-way Heston vega {dV/dv0, dV/dtheta*, dV/drho, dV/dxi} plus dV/dkappa*, vega_sqrt_v0,
    d_sqrt_theta, parallel_var, parallel_vol, epsilon, rho_r, rho_b, and (opt-in) the Heston-implied vol
    and the Black-Scholes vega at it (contract HE6). Fields follow R1 over the broadcast inputs (Python
    floats for all-scalar input, read-only arrays otherwise); ``units`` (text per field, HP-28) and
    ``vega_kinds`` (``"sqrt_v0"`` for vega_sqrt_v0, ``"sigma"`` for bs_vega_at_model_iv, None for the
    others: they are not ``GreekVector.vega`` kinds) are read-only mappings. Measure "Q-model:heston".
    ``diagnostics`` carries the grid diagnostics plus ``dv0_analytic`` / ``dtheta_analytic`` (the CF
    derivatives on the same nodes) and their maximum gaps to the bumped values."""

    price: Any
    dv0: Any
    dtheta: Any
    drho: Any
    dxi: Any
    dkappa: Any
    vega_sqrt_v0: Any
    d_sqrt_theta: Any
    parallel_var: Any
    parallel_vol: Any
    epsilon: Any
    rho_r: Any
    rho_b: Any
    model_iv: Any
    bs_vega_at_model_iv: Any
    units: Mapping[str, str]
    vega_kinds: Mapping[str, str | None]
    measure: str = _MEASURE
    diagnostics: Mapping[str, Any] = dataclasses.field(default_factory=dict)


def _out(x, scalar, shape):
    return float(np.asarray(x).reshape(-1)[0]) if scalar else _ro_array(np.asarray(x).reshape(shape))


def vega_report(S, K, T, r, q=0.0, right="call", *, params, include_bs_vega=False,
                quad_tol=_QUAD_TOL) -> HestonVegaReport:
    """Four-way Heston vega report (contract HE6; SPEC_heston_pq_box_rates §3.8 "four-way vega").

    One ``price_grid(..., greeks=True)`` solve (same broadcasting, R1, input policy and node sets): dv0 =
    dV/dv0, dtheta = dV/dtheta*, drho = dV/drho, dxi = dV/dxi (the spec's four-way vega), dkappa =
    dV/dkappa*, vega_sqrt_v0 = dV/d sqrt(v0) (the ``GreekVector.vega`` of the grid, kind "sqrt_v0"),
    d_sqrt_theta = 2 sqrt(theta) dtheta, parallel_var = dv0 + dtheta, parallel_vol = 2 sqrt(v0) dv0 +
    2 sqrt(theta) dtheta, epsilon = dV/dq (analytic -tau S delta), rho_r = dV/dr (q fixed), rho_b = -tau V
    (GV-02). dv0 and dtheta are cross-checked against the analytic CF derivatives on the same nodes
    (d log phi/dv0 = D, d log phi/dtheta = C/theta): ``diagnostics["dv0_analytic"]``,
    ``["dtheta_analytic"]`` (closed form at xi = 0). ``include_bs_vega=True`` [X] adds ``model_iv`` (the
    Black-Scholes implied vol of the Heston price, by ``dlab.vol.implied_vol``; NaN where not invertible,
    code in ``diagnostics["model_iv_code"]``) and ``bs_vega_at_model_iv`` (BS vega per 1.00 sigma at that
    vol, kind "sigma"), separately labelled fields that never replace ``GreekVector.vega``; without it
    both are NaN. No new ``VEGA_KINDS`` entry; display units only through ``dlab.greeks.units``.

    A "P"-labelled ``params`` raises ValueError naming params. Units in ``units`` (carried in the result,
    HP-28). Tag [M] ([X] for bs_vega_at_model_iv). Sources: SPEC_heston_pq_box_rates §3.8, §6 A5; catalog
    HP.C08; Phase 7 contract HE5, HE6; P3 / P6 deferrals (four-way vega); ERRATA HP-28, GV-02, GP-27,
    MS-27.
    """
    if not isinstance(include_bs_vega, (bool, np.bool_)):
        raise ValueError(f"include_bs_vega must be a bool, got {include_bs_vega!r}")
    out = _grid_core(S, K, T, r, q, right, params, None, True, quad_tol, _MAX_NODES, analytic=True)
    shape, scalar, diag, G, px = out["shape"], out["scalar"], out["diag"], out["G"], out["px"]
    ex = _grid_extras(G, px, out["T"], out["v"], out["params"].theta)
    vals = {"price": px, "dv0": G["dv0"], "dtheta": G["dtheta"], "drho": G["drho"], "dxi": G["dxi"],
            "dkappa": G["dkappa"], "vega_sqrt_v0": G["vega"], "d_sqrt_theta": ex["d_sqrt_theta"],
            "parallel_var": ex["parallel_var"], "parallel_vol": ex["parallel_vol"],
            "epsilon": G["epsilon"], "rho_r": G["rho"], "rho_b": ex["rho_b"]}
    n = px.size
    iv = np.full(n, np.nan)
    bsv = np.full(n, np.nan)
    if include_bs_vega:
        from ..vol.implied import implied_vol

        Sb, Kb, Tb, rb, qb = out["S"], out["K"], out["T"], out["r"], out["q"]
        rights = np.where(out["is_call"], "call", "put")
        codes = np.full(n, "nan_input", dtype=object)
        for rt in ("call", "put"):
            sel = np.flatnonzero(rights == rt)
            if sel.size == 0:
                continue
            ivs, info = implied_vol(px[sel], Sb[sel], Kb[sel], Tb[sel], rb[sel], qb[sel], rt,
                                    return_info=True)
            iv[sel] = np.asarray(ivs, dtype=float).reshape(sel.size)
            bsv[sel] = np.asarray(info["vega"], dtype=float).reshape(sel.size)
            codes[sel] = np.asarray(info["code"], dtype=object).reshape(sel.size)
        bsv[np.isnan(iv)] = np.nan
        diag["model_iv_code"] = codes.reshape(shape) if not scalar else str(codes[0])
    vals["model_iv"], vals["bs_vega_at_model_iv"] = iv, bsv
    an_v, an_t = out["an_v"], out["an_t"]
    with np.errstate(invalid="ignore"):
        gap_v = np.abs(an_v - G["dv0"])
        gap_t = np.abs(an_t - G["dtheta"])
    diag["dv0_analytic"] = _out(an_v, scalar, shape)
    diag["dtheta_analytic"] = _out(an_t, scalar, shape)
    diag["dv0_analytic_max_abs_gap"] = float(np.max(gap_v)) if np.any(np.isfinite(gap_v)) else math.nan
    diag["dtheta_analytic_max_abs_gap"] = float(np.max(gap_t)) if np.any(np.isfinite(gap_t)) else math.nan
    diag["quad_converged"] = _out(out["conv"].astype(float), scalar, shape) if scalar else \
        out["conv"].reshape(shape).copy()
    if scalar:
        diag["quad_converged"] = bool(out["conv"][0])
    diag["quad_error_estimate"] = _out(out["est"], scalar, shape)
    diag["include_bs_vega"] = bool(include_bs_vega)
    fields = {f: _out(vals[f], scalar, shape) for f in _REPORT_FIELDS}
    return HestonVegaReport(**fields, units=MappingProxyType(dict(_REPORT_UNITS)),
                            vega_kinds=MappingProxyType(dict(_REPORT_VEGA_KINDS)), measure=_MEASURE,
                            diagnostics=MappingProxyType(diag))


FJ_CODES = ("ok", "kappa_minus_rho_xi_nonpositive")


def long_maturity_atm_vol(params, *, return_info=False):
    """Forde-Jacquier long-maturity limit of the Heston implied vol (contract HE7; ERRATA MS-02).

    sigma_inf^2 = 8 Lambda*(0) = 4 kappa theta / (a + sqrt(a^2 + xi^2 (1 - rho^2))), a = 2 kappa - rho xi:
    the cancellation-free form of 4 kappa theta / (xi^2 (1 - rho^2)) [sqrt(a^2 + xi^2 (1 - rho^2)) - a]
    (Forde and Jacquier 2011; Lambda(p) the limit cumulant function, Lambda* its Legendre transform). The
    limit is the implied vol of every fixed log-moneyness as T -> infinity; it equals sqrt(theta) only as
    xi -> 0 and does not depend on v0. It requires kappa - rho xi > 0 (the share-measure variance mean
    reverts); otherwise NaN with code "kappa_minus_rho_xi_nonpositive". This replaces the spec's "long-T
    price -> BS(theta*)" (SPEC_DERIVATIVES_LAB §6.7). Never sqrt(theta) for xi > 0.

    ``params``: a Q-labelled ``HestonParams`` or a duck-typed object (no "P" label); a "P" label raises
    ValueError naming params (the limit is a Q implied vol). Returns a Python float (decimal vol per
    year), or ``(sigma_inf, info)`` with ``return_info=True``: info has code, sigma_inf_sq,
    kappa_minus_rho_xi, a, measure "Q-model:heston". Tag [R-exact]. Sources: SPEC_DERIVATIVES_LAB §6.7;
    SPEC_heston_pq_box_rates §6 A1; catalog HP.C05; ERRATA MS-02.
    """
    if not isinstance(return_info, (bool, np.bool_)):
        raise ValueError(f"return_info must be a bool, got {return_info!r}")
    p = _grid_params(params)
    kappa, theta, xi, rho = p.kappa, p.theta, p.xi, p.rho
    kmrx = kappa - rho * xi
    a = 2.0 * kappa - rho * xi
    if kmrx > 0.0:
        s2 = 4.0 * kappa * theta / (a + math.sqrt(a * a + xi * xi * (1.0 - rho * rho)))
        sig, code = math.sqrt(s2), "ok"
    else:
        s2, sig, code = math.nan, math.nan, "kappa_minus_rho_xi_nonpositive"
    if not return_info:
        return sig
    return sig, {"code": code, "sigma_inf_sq": s2, "kappa_minus_rho_xi": kmrx, "a": a,
                 "measure": _MEASURE, "formula": "4 kappa theta / (a + sqrt(a^2 + xi^2 (1 - rho^2)))"}


# ---------------------------------------------------------------------------
# HE8 paths with Int v, HE9 variance-reduced Monte Carlo estimators
# ---------------------------------------------------------------------------

MC_ESTIMATORS = ("plain", "cv_terminal", "conditional", "conditional_cv")
PATH_STORE = ("terminal", "full")
_PATH_UNITS = {
    "times": "years (ACT/365F) from the start of the paths",
    "S_T": "currency per share",
    "v_T": "annualized variance (decimal^2), the Euler state (may be negative under full truncation)",
    "int_v": "Int_0^T v_t^+ dt: annualized variance x years (left point, the scheme's own variance)",
    "int_sqrt_v_dWv": "Int_0^T sqrt(v_t^+) dW_v: sqrt(variance x years) (sum of sqrt(v_k^+ dt) Z_v,k)",
    "S": "currency per share",
    "v": "annualized variance (decimal^2)",
    "mu": "decimal per year (continuous drift of S)", "r": "decimal per year (continuous)",
    "q": "decimal per year (continuous)",
}
_Q_PATH_LABELS = ("Q", _MEASURE)
_BATCH_CELLS = 2**22       # default normals per child per batch (the paths.DEFAULT_BATCH_CELLS size)


def _real_scalar(x, name):
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a real number, not a bool, got {x!r}")
    if np.ndim(x) != 0:
        raise ValueError(f"{name} must be a scalar, got shape {np.shape(x)}")
    v = float(as_float_array(x, name))
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _path_params(params, label, lam):
    """The parameters to simulate under ``label`` (HE8): Q-labelled params under a P label need an
    explicit lam (Eq. 27, kappa_P = kappa* - lam, theta_P = kappa* theta* / (kappa* - lam)); P-labelled
    params under a Q label are converted with their own lam; lam is refused where it does not apply."""
    if isinstance(params, HestonParams):
        p = params
    else:
        missing = [nm for nm in HESTON_PARAM_NAMES if not hasattr(params, nm)]
        if params is None or missing:
            raise ValueError(f"params must be a HestonParams or expose {HESTON_PARAM_NAMES}")
        pl = getattr(params, "measure", None)
        if pl is not None and not (isinstance(pl, str) and pl.startswith("Q")):
            raise ValueError(f"params: a duck-typed parameter object labelled {pl!r} is not supported; "
                             "pass a HestonParams")
        p = HestonParams(**{nm: getattr(params, nm) for nm in HESTON_PARAM_NAMES})
    q_target = label.startswith("Q")
    if p.measure == _MEASURE:
        if q_target:
            if lam is not None:
                raise ValueError("lam applies only to Q parameters simulated under a P label; got lam with "
                                 f"measure {label!r}")
            return p
        if lam is None:
            raise ValueError(f"lam is required to simulate Q-labelled params under measure {label!r} "
                             "(Eq. 27: kappa_P = kappa* - lam, theta_P = kappa* theta* / (kappa* - lam); "
                             "lam = 0 is allowed but must be explicit)")
        return p.to_p(lam, provenance=p.provenance)
    # P-labelled parameters
    if lam is not None:
        raise ValueError("lam must be None for P-labelled params (their own lam is used)")
    if not q_target:
        return p
    return HestonParams.from_p(kappa=p.kappa, theta=p.theta, lam=p.lam, xi=p.xi, rho=p.rho, v0=p.v0,
                               provenance=p.provenance)


def _euler_batch(kappa, theta, xi, rho, v0, S0, T, mu, zv, zp, store_full=False):
    """Full-truncation Euler on given normals (b, n_steps) (HE8; the ``price_mc`` scheme): v+ = max(v, 0),
    a = sqrt(v+ dt), Z_s = rho Z_v + sqrt(1 - rho^2) Z_perp; ln S += (mu - v+/2) dt + a Z_s; Int v += v+ dt;
    Int sqrt(v+) dW_v += a Z_v; v += kappa (theta - v+) dt + xi a Z_v."""
    M, N = zv.shape
    dt = T / N
    x = np.full(M, math.log(S0))
    v = np.full(M, float(v0))
    iv = np.zeros(M)
    iw = np.zeros(M)
    c = math.sqrt(1.0 - rho * rho)
    neg = 0.0
    if store_full:
        Sp, vp_ = np.empty((M, N + 1)), np.empty((M, N + 1))
        Sp[:, 0], vp_[:, 0] = S0, v0
    for k in range(N):
        vp = np.maximum(v, 0.0)
        neg += float(np.count_nonzero(v < 0.0))
        a = np.sqrt(vp * dt)
        zs = rho * zv[:, k] + c * zp[:, k]
        x = x + (mu - 0.5 * vp) * dt + a * zs
        iv = iv + vp * dt
        iw = iw + a * zv[:, k]
        v = v + kappa * (theta - vp) * dt + xi * a * zv[:, k]
        if store_full:
            Sp[:, k + 1], vp_[:, k + 1] = np.exp(x), v
    out = {"S_T": np.exp(x), "v_T": v, "int_v": iv, "int_sqrt_v_dWv": iw, "neg_count": neg}
    if store_full:
        out["S"], out["v"] = Sp, vp_
    return out


def _batch_rows(n_paths, n_steps, batch_size):
    if batch_size is None:
        return max(1, min(n_paths, _BATCH_CELLS // max(n_steps, 1)))
    return min(n_paths, _check_count("batch_size", batch_size, 1))


def _run_euler(p, S0, T, mu, n_steps, n_paths, children, rows, store_full=False):
    """Run the Euler scheme over batches; each batch draws (b, n_steps) row-major from each child
    (child 0: Z_v, child 1: Z_perp), so results do not depend on the batch size (V3)."""
    keys = ("S_T", "v_T", "int_v", "int_sqrt_v_dWv") + (("S", "v") if store_full else ())
    parts = {k_: [] for k_ in keys}
    neg, done, n_batches = 0.0, 0, 0
    while done < n_paths:
        m = min(rows, n_paths - done)
        zv = children[0].standard_normal((m, n_steps))
        zp = children[1].standard_normal((m, n_steps))
        res = _euler_batch(p.kappa, p.theta, p.xi, p.rho, p.v0, S0, T, mu, zv, zp, store_full)
        for k_ in keys:
            parts[k_].append(res[k_])
        neg += res["neg_count"]
        done += m
        n_batches += 1
    out = {k_: np.concatenate(v_, axis=0) for k_, v_ in parts.items()}
    out["mean_negative_variance_fraction"] = neg / (n_paths * n_steps)
    out["n_batches"] = n_batches
    return out


def _run_coupled(p, S0, T, mu, n_steps, n_paths, children, rows):
    """HE9 Brownian-coupled pair on children (2, 3): a fine run at 2 n_steps and an n_steps run on the
    summed fine normals Z_c,k = (Z_2k + Z_2k+1)/sqrt(2) per stream, batch by batch."""
    fine_parts, coarse_parts = [], []
    done = 0
    r2 = math.sqrt(2.0)
    while done < n_paths:
        m = min(rows, n_paths - done)
        zv = children[0].standard_normal((m, 2 * n_steps))
        zp = children[1].standard_normal((m, 2 * n_steps))
        fine_parts.append(_euler_batch(p.kappa, p.theta, p.xi, p.rho, p.v0, S0, T, mu, zv, zp))
        cv_ = (zv[:, 0::2] + zv[:, 1::2]) / r2
        cp_ = (zp[:, 0::2] + zp[:, 1::2]) / r2
        coarse_parts.append(_euler_batch(p.kappa, p.theta, p.xi, p.rho, p.v0, S0, T, mu, cv_, cp_))
        done += m
    keys = ("S_T", "int_v", "int_sqrt_v_dWv")
    fine = {k_: np.concatenate([d[k_] for d in fine_parts]) for k_ in keys}
    coarse = {k_: np.concatenate([d[k_] for d in coarse_parts]) for k_ in keys}
    return coarse, fine


@dataclass(frozen=True, kw_only=True, eq=False)
class HestonPaths:
    """Full-truncation Euler Heston paths with the integrated variance (contract HE8; plan §2.2 "paths with
    Int v"). Arrays are read-only: ``times`` (n_steps + 1,), ``S_T``, ``v_T``, ``int_v`` (= sum v_k^+ dt),
    ``int_sqrt_v_dWv`` (= sum sqrt(v_k^+ dt) Z_v,k) of shape (n_paths,), and ``S``, ``v`` of shape
    (n_paths, n_steps + 1) when ``store="full"`` (else None). ``params`` are the parameters actually
    simulated (P-labelled under a P label), ``measure`` the caller's label, ``units`` per field and
    ``diagnostics`` (seed per R3, streams, batch, Feller flags, warnings, lam)."""

    times: np.ndarray
    S_T: np.ndarray
    v_T: np.ndarray
    int_v: np.ndarray
    int_sqrt_v_dWv: np.ndarray
    S: np.ndarray | None
    v: np.ndarray | None
    params: HestonParams
    mu: float
    r: float | None
    q: float | None
    measure: str
    scheme: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]


def _feller_warning_text(p):
    return (f"Feller condition violated (2 kappa theta = {2.0 * p.kappa * p.theta:.6g} < xi^2 = "
            f"{p.xi ** 2:.6g}): full-truncation Euler is biased here; use more steps or the CF price as "
            "the reference (ERRATA HP-32)")


def simulate_paths(params, S0, T, n_steps, n_paths, *, mu, measure="P", r=None, q=None, lam=None,
                   store="terminal", seed=DEFAULT_SEED, batch_size=None) -> HestonPaths:
    """Heston paths by full-truncation Euler with Int v dt and Int sqrt(v+) dW_v (contract HE8).

    Scheme (the ``price_mc`` scheme; bug catalog #9 / #10 stay fixed: the asset leg uses the simulated
    v+, positivity by truncation, never abs): dt = T / n_steps, v+ = max(v, 0), a = sqrt(v+ dt),
    Z_s = rho Z_v + sqrt(1 - rho^2) Z_perp,
        ln S_{k+1} = ln S_k + (mu - v+/2) dt + a Z_s,   v_{k+1} = v_k + kappa (theta - v+) dt + xi a Z_v,
        Int v += v+ dt (left point, the scheme's own variance),   Int sqrt(v+) dW_v += a Z_v.
    V2: ``mu`` (the expected return of S, per year) is required. ``measure`` defaults to "P"; a Q label
    ("Q" or "Q-model:heston") needs r and q and |mu - (r - q)| <= 1e-15 max(1, |r - q|) (ValueError
    naming mu). Parameters: Q-labelled ``params`` under a P label need an explicit ``lam`` (Eq. 27:
    kappa_P = kappa* - lam, theta_P = kappa* theta* / (kappa* - lam); lam = 0 allowed but explicit;
    ValueError naming lam otherwise); P-labelled params under a Q label use their own lam. Streams (V3):
    ``make_rng(seed)`` then ``spawn(2)``: child 0 draws Z_v, child 1 draws Z_perp, each batch (b, n_steps)
    row-major, so results do not depend on ``batch_size`` (default: about 2^22 normals per child per
    batch). ``seed`` per R3 (``seed=None`` draws and records entropy; ``diagnostics["seed"]`` replays).

    Feller violation runs (finite) with the flags and a "biased" warning in ``diagnostics["warnings"]``
    (HP-32; never a ``FellerWarning``). Returns ``HestonPaths`` (outside R1). Tag [M]. Sources:
    SPEC_heston_pq_box_rates §3.4, §5 (paths with Int v), §9 Group 2; catalog HP.C16; IMPLEMENTATION_PLAN
    §2.2; Phase 7 contract HE8, V2, V3; ERRATA HP-03, HP-32.
    Limitations: Euler bias O(dt) (larger under Feller violation, HP-32); QE is deferred; ``store="full"``
    holds two (n_paths, n_steps + 1) arrays.
    """
    if store not in PATH_STORE:
        raise ValueError(f"store must be one of {PATH_STORE}, got {store!r}")
    label = validate_measure(measure)
    if not (label in _Q_PATH_LABELS or label == "P" or label.startswith("P-forecast:")):
        raise ValueError(f"measure {label!r} is not a label of simulated Heston paths: use 'P', "
                         "'P-forecast:<model>', 'Q' or 'Q-model:heston'")
    if mu is None:
        raise ValueError("mu is required (contract V2: an explicit drift on every path model)")
    mu = _real_scalar(mu, "mu")
    S0 = _real_scalar(S0, "S0")
    if not S0 > 0.0:
        raise ValueError(f"S0 must be > 0, got {S0!r}")
    T = _real_scalar(T, "T")
    if not T > 0.0:
        raise ValueError(f"T must be > 0, got {T!r}")
    n_steps = _check_count("n_steps", n_steps, 1)
    n_paths = _check_count("n_paths", n_paths, 1)
    r = None if r is None else _real_scalar(r, "r")
    q = None if q is None else _real_scalar(q, "q")
    lam = None if lam is None else _real_scalar(lam, "lam")
    if label.startswith("Q"):
        if r is None:
            raise ValueError(f"r is required with measure {label!r} (risk-neutral paths need mu = r - q)")
        if q is None:
            raise ValueError(f"q is required with measure {label!r} (risk-neutral paths need mu = r - q)")
        b = r - q
        if abs(mu - b) > 1e-15 * max(1.0, abs(b)):
            raise ValueError(f"mu = {mu!r} must equal r - q = {b!r} under measure {label!r} "
                             "(|mu - (r - q)| <= 1e-15 max(1, |r - q|))")
    p = _path_params(params, label, lam)
    rows = _batch_rows(n_paths, n_steps, batch_size)
    rng, seed_info = make_rng(seed)
    children = rng.spawn(2)
    full = store == "full"
    res = _run_euler(p, S0, T, mu, n_steps, n_paths, children, rows, store_full=full)
    feller, feller_ok = _feller(p.kappa, p.theta, p.xi)
    warnings_ = [] if feller_ok else [_feller_warning_text(p)]
    diag = {**seed_info, "streams": {"Z_v": "make_rng(seed).spawn(2)[0]", "Z_perp": "make_rng(seed).spawn(2)[1]",
                                     "layout": "(batch, n_steps) row-major per child"},
            "batch_size": rows, "n_batches": res["n_batches"], "n_paths": n_paths, "n_steps": n_steps,
            "feller_2kt_minus_xi2": feller, "feller_satisfied": feller_ok,
            "kappa_minus_rho_xi": p.kappa - p.rho * p.xi, "lam": lam,
            "mean_negative_variance_fraction": res["mean_negative_variance_fraction"],
            "warnings": tuple(warnings_)}
    times = _ro_array(np.linspace(0.0, T, n_steps + 1))
    return HestonPaths(times=times, S_T=_ro_array(res["S_T"]), v_T=_ro_array(res["v_T"]),
                       int_v=_ro_array(res["int_v"]), int_sqrt_v_dWv=_ro_array(res["int_sqrt_v_dWv"]),
                       S=_ro_array(res["S"]) if full else None, v=_ro_array(res["v"]) if full else None,
                       params=p, mu=mu, r=r, q=q, measure=label, scheme="full_truncation_euler",
                       units=MappingProxyType(dict(_PATH_UNITS)), diagnostics=MappingProxyType(diag))


def _bs_cells(Seff, K, T, r, q, sig, is_call):
    """Black-Scholes call or put (of the requested right, never parity on the call) per path x strike."""
    sig = np.maximum(sig, 1e-300)
    sd = sig * math.sqrt(T)
    with np.errstate(divide="ignore"):
        d1 = (np.log(Seff / K) + (r - q) * T) / sd + 0.5 * sd
    d2 = d1 - sd
    dq, dr = math.exp(-q * T), math.exp(-r * T)
    if is_call:
        return Seff * dq * ndtr(d1) - K * dr * ndtr(d2)
    return K * dr * ndtr(-d2) - Seff * dq * ndtr(-d1)


def _cv_samples(Y, X, mean_x):
    """In-sample control variate: beta = cov(Y, X)/var(X) per strike column; Y - beta (X - mean_x)."""
    Xc = X - X.mean()
    var = float(Xc @ Xc)
    if not var > 0.0:
        return Y.copy(), np.zeros(Y.shape[1])
    beta = (Xc @ (Y - Y.mean(axis=0))) / var
    return Y - beta[None, :] * (X - mean_x)[:, None], beta


def _estimator_samples(paths, S, K, T, r, q, rho, is_call, estimator):
    """Per-path samples (M, nK) of one HE9 estimator and its beta (None for plain / conditional)."""
    disc = math.exp(-r * T)
    ST = paths["S_T"]
    if estimator in ("plain", "cv_terminal"):
        pay = disc * (np.maximum(ST[:, None] - K[None, :], 0.0) if is_call
                      else np.maximum(K[None, :] - ST[:, None], 0.0))
        if estimator == "plain":
            return pay, None
        return _cv_samples(pay, disc * ST, S * math.exp(-q * T))
    Iv, Iw = paths["int_v"], paths["int_sqrt_v_dWv"]
    Seff = S * np.exp(rho * Iw - 0.5 * rho * rho * Iv)
    sig = np.sqrt((1.0 - rho * rho) * Iv / T)
    cond = _bs_cells(Seff[:, None], K[None, :], T, r, q, sig[:, None], is_call)
    if estimator == "conditional":
        return cond, None
    return _cv_samples(cond, Seff, S)


def _mean_se(Y):
    M = Y.shape[0]
    return Y.mean(axis=0), Y.std(axis=0, ddof=1) / math.sqrt(M)


def price_mc_vr(S, K, T, r, q=0.0, right="call", *, params, estimator="conditional_cv", n_paths=40_000,
                n_steps=64, step_bias=False, seed=DEFAULT_SEED, batch_size=None) -> PricingResult:
    """Variance-reduced Heston Monte Carlo on full-truncation Euler paths (contract HE9 [X]; catalog HP.C16;
    ERRATA HP-32). Vectorized over K only (S, T, r, q scalars, as ``price_mc``); ``right`` one string.

    Paths: ``simulate_paths`` under Q (mu = r - q; streams children 0, 1 of ``make_rng(seed).spawn``).
    Estimators (``MC_ESTIMATORS``; per path, time-0 currency):
    - "plain": e^{-rT} payoff(S_T);
    - "cv_terminal": control variate e^{-rT} S_T with known mean S e^{-qT}; in-sample beta (O(1/M) bias);
    - "conditional" (Willard / Romano-Touzi mixing): ln S_T | v-path ~ N(ln S + (r - q)T - I_v/2 + rho I_W,
      (1 - rho^2) I_v) with I_v = Int v, I_W = Int sqrt(v+) dW_v, so E[payoff | v] = BS(S_eff, K, T, r,
      sigma_eff, q) with S_eff = S exp(rho I_W - rho^2 I_v / 2), sigma_eff^2 T = (1 - rho^2) I_v: the BS
      call or put of the requested right (never a put by parity on the conditional call);
    - "conditional_cv" (default): the conditional estimator with the control S_eff - S (an exact discrete
      martingale of the scheme: E[exp(rho sum a_k Z_k - rho^2 sum a_k^2 / 2)] = 1 for predictable a_k);
      in-sample beta (O(1/M) bias).
    price = sample mean, ``stderr`` = sample sd / sqrt(n_paths) per strike. ``step_bias=True`` leaves the
    price unchanged and adds a Brownian-coupled pair on children 2, 3: a fine run at 2 n_steps and an
    n_steps run on the summed fine normals Z_c,k = (Z_2k + Z_2k+1)/sqrt(2); it reports d = P_n - P_2n with
    its paired SE (``diagnostics["step_bias"]``; ``diagnostics["step_bias_coupling"] = "coupled"``), plus
    the SE an independent-run difference would have (documentation).

    Diagnostics: estimator, beta (per strike) and beta_source ("in_sample", O(1/M) bias), cv_mean (the
    control's known mean), seed per R3, n_paths, n_steps, batch, Feller flags and the ``price_mc``
    "biased" warning when Feller fails (HP-32: test CF = MC only where the bias is far below the SE).
    T <= 1e-12 returns the payoff with SE 0, S = 0 the limits; NaN inputs give NaN. Measure
    "Q-model:heston", model_id "heston_mc:<estimator>"; R1 over K. A "P"-labelled ``params`` raises
    ValueError naming params. Tag [X]. Sources: SPEC_heston_pq_box_rates §9 Group 2; SPEC_DERIVATIVES_LAB
    §6.7, §9; catalog HP.C16; Phase 7 contract HE9; ERRATA HP-32, MS-10 (MC Greeks via numerical_greeks
    with a fixed seed).
    Limitations: in-sample betas carry an O(1/M) bias; the Euler bias is not removed (see step_bias).
    """
    p = _grid_params(params)
    if estimator not in MC_ESTIMATORS:
        raise ValueError(f"estimator must be one of {MC_ESTIMATORS}, got {estimator!r}")
    if not isinstance(step_bias, (bool, np.bool_)):
        raise ValueError(f"step_bias must be a bool, got {step_bias!r}")
    check_right(right)
    named = {"S": S, "T": T, "r": r, "q": q}
    vals = {}
    for name, x in named.items():
        if isinstance(x, (bool, np.bool_)):
            raise ValueError(f"{name} must be a real number, not a bool, got {x!r}")
        if np.ndim(x) != 0:
            raise ValueError(f"heston.price_mc_vr is vectorized over K only: {name} must be a scalar "
                             f"(got shape {np.shape(x)})")
        vals[name] = float(as_float_array(x, name))
    S, T, r, q = vals["S"], vals["T"], vals["r"], vals["q"]
    check_lognormal_inputs(S=S, T=T, r=r, q=q)
    if isinstance(K, (bool, np.bool_)):
        raise ValueError("strike K must be a real number, not a bool")
    K, K_shape = _strikes(K)
    check_lognormal_inputs(K=K)
    n_paths = _check_count("n_paths", n_paths, 2)
    n_steps = _check_count("n_steps", n_steps, 1)
    rows = _batch_rows(n_paths, n_steps, batch_size)
    rng, seed_info = make_rng(seed)
    is_call = right == "call"
    feller, feller_ok = _feller(p.kappa, p.theta, p.xi)
    model_id = f"heston_mc:{estimator}"
    diag = {"model": "heston_mc_vr", "measure": _MEASURE, "scheme": "full_truncation_euler",
            "estimator": estimator, "n_paths": n_paths, "n_steps": n_steps, "batch_size": rows, **seed_info,
            "feller_2kt_minus_xi2": feller, "feller_satisfied": feller_ok,
            "kappa_minus_rho_xi": p.kappa - p.rho * p.xi, "warnings": []}
    label = dict(measure=_MEASURE, model_id=model_id)
    nK = K.size
    if any(math.isnan(x) for x in (S, T, r, q)):
        nan = np.full(nK, np.nan)
        diag["error"] = "NaN input"
        return _r1(PricingResult(nan, stderr=nan.copy(), diagnostics=diag, **label), K_shape)
    if T <= _T_EXPIRY or S == 0.0:
        sign = 1.0 if is_call else -1.0
        if T <= _T_EXPIRY:
            px = np.maximum(sign * (S - K), 0.0)
            diag.update(sampling="deterministic_limit", note="T->0 payoff (no simulation)")
        else:
            px = np.zeros(nK) if is_call else K * math.exp(-r * T)
            diag.update(sampling="deterministic_limit", note="S = 0 limit (no simulation)")
        se = np.where(np.isnan(px), np.nan, 0.0)
        return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
    children = rng.spawn(4 if step_bias else 2)
    paths = _run_euler(p, S, T, r - q, n_steps, n_paths, children[:2], rows)
    Kf = np.where(np.isnan(K), 1.0, K)
    Y, beta = _estimator_samples(paths, S, Kf, T, r, q, p.rho, is_call, estimator)
    px, se = _mean_se(Y)
    px = np.where(np.isnan(K), np.nan, px)
    se = np.where(np.isnan(K), np.nan, se)
    if beta is not None:
        diag["beta"] = beta.reshape(K_shape) if K_shape else float(beta[0])
        diag["beta_source"] = "in_sample (O(1/M) bias)"
        diag["cv_mean"] = S * math.exp(-q * T) if estimator == "cv_terminal" else S
        diag["control"] = "exp(-rT) S_T" if estimator == "cv_terminal" else "S_eff - S"
    diag["mean_negative_variance_fraction"] = paths["mean_negative_variance_fraction"]
    if not feller_ok:
        diag["warnings"].append(_feller_warning_text(p))
    if step_bias:
        coarse, fine = _run_coupled(p, S, T, r - q, n_steps, n_paths, children[2:4], rows)
        yc, _ = _estimator_samples(coarse, S, Kf, T, r, q, p.rho, is_call, estimator)
        yf, _ = _estimator_samples(fine, S, Kf, T, r, q, p.rho, is_call, estimator)
        pn, se_n = _mean_se(yc)
        p2n, se_2n = _mean_se(yf)
        d, se_d = _mean_se(yc - yf)

        def _shape(a):
            a = np.where(np.isnan(K), np.nan, a)
            return a.reshape(K_shape).copy() if K_shape else float(a[0])

        diag["step_bias"] = {"n_steps": n_steps, "fine_n_steps": 2 * n_steps, "P_n": _shape(pn),
                             "se_n": _shape(se_n), "P_2n": _shape(p2n), "se_2n": _shape(se_2n),
                             "d": _shape(d), "se_d": _shape(se_d),
                             "se_independent": _shape(np.sqrt(se_n ** 2 + se_2n ** 2)),
                             "streams": "make_rng(seed).spawn(4)[2:4]"}
        diag["step_bias_coupling"] = "coupled"
    return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)



# ---------------------------------------------------------------------------
# Heston (1993) replication: Table 1, log-return cumulants and density (Phase 8, contract §5.1)
# ---------------------------------------------------------------------------

#: Heston (1993) Table 1 (kappa 2, theta 0.01, xi 0.1, rho 0, v0 0.01), Q-labelled (contract H93-2). Figure cases
#: override it through ``HESTON93_TABLE1.replace(rho=..., xi=...)``.
HESTON93_TABLE1 = HestonParams(kappa=2.0, theta=0.01, xi=0.1, rho=0.0, v0=0.01)
#: Table 1 market: tau 0.5, r = q = 0, K 100 and S = 100 assumed (not printed in the paper; implied by the ATM
#: anchors and the Fig 2 / Fig 4 spot axis).
HESTON93_MARKET = MappingProxyType({"S": 100.0, "K": 100.0, "T": 0.5, "r": 0.0, "q": 0.0})

_H93_TAIL_REL = 1e-8        # FFT coefficients k >= n_fft/4 above this x max|c_1..c_m| -> not analytic
_H93_PANEL_PHASE = 8.0      # initial max (phase rate x panel width) per 16-node panel, radians
_H93_MIN_PANELS = 4
_H93_CUM_UNITS = MappingProxyType({
    "kappa": "kappa_n in units of x^n, x = ln(S_T/S_0) (dimensionless log return over the life)",
    "mean": "decimal log return over the life (kappa_1)",
    "variance": "squared decimal log return over the life (kappa_2; not annualized)",
    "skewness": "dimensionless (kappa_3 / kappa_2^1.5)",
    "excess_kurtosis": "dimensionless (kappa_4 / kappa_2^2)",
    "T": "years (ACT/365F)",
})
_H93_PDF_UNITS = MappingProxyType({
    "x": "decimal log return ln(S_T/S_0) over the life",
    "pdf": "probability density per unit of x",
    "T": "years (ACT/365F)",
    "error_estimate": "absolute, probability density per unit of x",
})


def _h93_scalar(name: str, x, *, positive: bool = False) -> float:
    """A finite real scalar contract term (bools, strings, arrays, NaN and +/-inf raise naming ``name``)."""
    a = as_real_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +/-inf are refused), got {v!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


def _h93_count(name: str, x, minimum: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {x!r}")
    if int(x) < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {int(x)}")
    return int(x)


def _log_cf_return(z, T, p: HestonParams, r: float, q: float) -> np.ndarray:
    """log E[exp(i z x)] for x = ln(S_T/S_0) = (r - q)T + ln(S_T/F) (complex z array)."""
    z = np.atleast_1d(np.asarray(z, dtype=complex))
    return 1j * z * ((r - q) * T) + _log_cf_x(z, T, p.kappa, p.theta, p.xi, p.rho, p.v0)


def _contour_cumulants(T, p, r, q, m, radius, n_fft):
    """kappa_1 .. kappa_m from the Cauchy FFT of K(s) = log phi(-i s) on |s| = radius, or None when K is not
    analytic (and free of log branch jumps) on the circle: non-finite values, a non-real value on the real axis,
    or FFT coefficients that do not decay (a jump or a nearby singularity)."""
    s = radius * np.exp(2j * np.pi * np.arange(n_fft) / n_fft)
    with np.errstate(all="ignore"):
        Ks = _log_cf_return(-1j * s, T, p, r, q)
    if not np.all(np.isfinite(Ks)):
        return None
    c = np.fft.fft(Ks) / n_fft                       # c_k = a_k radius^k, K(s) = sum a_k s^k
    head = float(np.max(np.abs(c[1:m + 1])))
    tail = float(np.max(np.abs(c[n_fft // 4:])))
    big = float(np.max(np.abs(Ks)))
    floor = 64.0 * np.finfo(float).eps * big
    real_axis = max(abs(Ks[0].imag), abs(Ks[n_fft // 2].imag))
    if tail > _H93_TAIL_REL * head + floor or real_axis > 1e-12 * (1.0 + big):
        return None
    out = np.empty(m)
    fact = 1.0
    for k in range(1, m + 1):
        fact *= k
        out[k - 1] = c[k].real / radius**k * fact
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class LogReturnCumulants:
    """Cumulants of the Heston log return x = ln(S_T/S_0) (contract §5.1; ``log_return_cumulants``).

    ``kappa`` read-only (n,) array kappa_1 .. kappa_n; ``mean`` = kappa_1, ``variance`` = kappa_2, ``skewness`` =
    kappa_3 / kappa_2^1.5, ``excess_kurtosis`` = kappa_4 / kappa_2^2 (Python floats, always from kappa_1 .. kappa_4
    whatever n); ``T``; ``params`` (the Q-labelled HestonParams used); ``centered_on`` "log_spot_return";
    ``measure`` "Q-model:heston"; ``units``; ``diagnostics`` (radius, n_fft, radius_doubling_error, code, r, q,
    n). Outside R1 (T and the parameters are scalars)."""

    kappa: np.ndarray
    mean: float
    variance: float
    skewness: float
    excess_kurtosis: float
    T: float
    params: HestonParams
    centered_on: str = "log_spot_return"
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _H93_CUM_UNITS)
    diagnostics: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "kappa", _ro_array(self.kappa))
        for name in ("mean", "variance", "skewness", "excess_kurtosis", "T"):
            put(self, name, float(getattr(self, name)))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


def log_return_cumulants(T, *, params, r=0.0, q=0.0, n=4, radius=0.5, n_fft=256) -> LogReturnCumulants:
    """Cumulants kappa_1 .. kappa_n of the Heston log return x = ln(S_T/S_0) over a life T (contract §5.1).

    Equations: K(s) = ln M(s) = ln phi_x(-i s), phi_x(z) = e^{i z (r - q) T} phi(z) with phi the CF of ln(S_T/F)
    (``_log_cf_x``, trap-free and cancellation-free); K(s) = sum_n kappa_n s^n / n!, so by Cauchy's formula on
    |s| = radius, kappa_n = n! (1/(2 pi i)) closed-integral K(s) / s^{n+1} ds = n! FFT_M[K(radius e^{2 pi i j/M})]_n
    / radius^n (trapezoid rule on the circle, spectrally accurate for analytic K; M = ``n_fft``). Moments: mean
    kappa_1, variance kappa_2 (= E int v + Var(int v)/4 - rho Cov(int v, int sqrt(v) dW_v), ERRATA HP-05), skewness
    kappa_3 / kappa_2^1.5, excess kurtosis kappa_4 / kappa_2^2 (to leading order 3 Var(int v)/(E int v)^2, i.e. ~
    xi^2 at rho = 0, HP-12). xi == 0 is the exact Gaussian branch (HP-24): kappa_1 = (r - q)T - vbar T/2, kappa_2 =
    vbar T = E int_0^T v dt, higher cumulants 0 (code "exact_gaussian").

    Accuracy check: the cumulants are recomputed at radius/2 and ``diagnostics["radius_doubling_error"]`` =
    max_k |kappa_k(radius) - kappa_k(radius/2)| / kappa_2^{k/2} (k = 1 .. max(n, 4); standardized units). When
    K is not analytic on the circle (moment explosion or a zero of M inside it: non-finite K, a non-real K on the
    real axis, or FFT coefficients of order >= n_fft/4 above 1e-8 of the leading ones) every cumulant and moment
    is NaN with code "mgf_not_analytic" (never a plausible wrong number).

    Units: kappa_n in units of x^n (x a decimal log return over the life, not annualized; the matched annual BS vol
    of the caption anchors is sqrt(kappa_2 / T), HP-05); T in years. Inputs: T > 0, r, q finite scalars; params a
    Q-labelled HestonParams (a "P" label raises naming params; duck-typed objects as ``price_grid``); n >= 1,
    n_fft >= 8 integers with max(n, 4) < n_fft / 2; radius > 0. Outside R1 (scalar result object). Table 1 of
    Heston (1993) is ``HESTON93_TABLE1`` with ``HESTON93_MARKET`` (T 0.5, r = q = 0, K 100, S = 100 assumed).

    Tag [M] (contour FFT) / [R-exact] (Table 1 values). Sources: Phase 8 contract §0.3 H93-1, H93-2, §5.1, §5.2
    H93-G2, H93-G3; SPEC_heston_pq_box_rates §4.0-§4.2; catalog HP.C03; Heston (1993) Eq. 17, Table 1; ERRATA
    HP-05, HP-11, HP-12, HP-24.
    Limitations: needs M(s) analytic and zero-free on |s| <= radius (true for Table 1 up to radius ~ 1; moment
    explosion bounds the usable radius for large xi or T); the n-th cumulant loses about log10(n! / radius^n)
    digits to rounding, so orders above ~8 need a larger radius; contour radii below ~0.25 lose digits on kappa_2
    (about 1e-13 relative at 0.25).
    """
    p = _grid_params(params)
    T = _h93_scalar("T", T, positive=True)
    r = _h93_scalar("r", r)
    q = _h93_scalar("q", q)
    n = _h93_count("n", n, 1)
    n_fft = _h93_count("n_fft", n_fft, 8)
    m = max(n, 4)
    if not m < n_fft // 2:
        raise ValueError(f"n = {n} needs n_fft > 2 max(n, 4) = {2 * m}, got n_fft = {n_fft}; pass a larger "
                         f"n_fft or a smaller n")
    radius = _h93_scalar("radius", radius, positive=True)
    diag: dict[str, Any] = {"radius": radius, "n_fft": n_fft, "n": n, "r": r, "q": q}
    if p.xi == 0.0:
        w = _int_var(p.kappa, p.theta, p.v0, T)
        kap = np.zeros(m)
        kap[0] = (r - q) * T - 0.5 * w
        kap[1] = w
        diag.update(code="exact_gaussian", radius_doubling_error=0.0)
    else:
        kap = _contour_cumulants(T, p, r, q, m, radius, n_fft)
        half = None if kap is None else _contour_cumulants(T, p, r, q, m, 0.5 * radius, n_fft)
        if kap is None or half is None:
            kap = np.full(m, np.nan)
            diag.update(code="mgf_not_analytic", radius_doubling_error=math.nan)
        else:
            scale = kap[1] ** (0.5 * np.arange(1, m + 1))
            diag.update(code="ok", radius_doubling_error=float(np.max(np.abs(kap - half) / scale)))
    k2 = kap[1]
    with np.errstate(all="ignore"):
        skew = kap[2] / k2**1.5
        exk = kap[3] / k2**2
    return LogReturnCumulants(kappa=kap[:n], mean=kap[0], variance=k2, skewness=skew, excess_kurtosis=exk,
                              T=T, params=p, diagnostics=diag)


@dataclass(frozen=True, kw_only=True, eq=False)
class LogReturnDensity:
    """Density of the Heston log return x = ln(S_T/S_0) (contract §5.1; ``log_return_density``).

    ``x`` and ``pdf`` follow R1 over the input x (Python floats for a 0-d x, read-only arrays of its shape
    otherwise); ``T``; ``params``; ``measure`` "Q-model:heston"; ``units``; ``diagnostics``: U (upper Fourier
    limit), n_nodes (largest node set used), n_refinements, tail_estimate, error_estimate (per x, R1),
    code (per x, R1: "ok", "exact_gaussian", "nan_input", "max_nodes", "cf_tail_unresolved"), min_pdf,
    n_negative, quad_tol, max_nodes, r, q."""

    x: Any
    pdf: Any
    T: float
    params: HestonParams
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _H93_PDF_UNITS)
    diagnostics: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "T", float(self.T))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", MappingProxyType(dict(self.diagnostics)))


def _h93_upper_limit(T, p, r, q, tol):
    """(U, tail) with |phi(u)| <= 0.1 tol and the tail bound (1/pi)|phi(U)|/rate <= 0.1 tol at U and at every
    ladder point beyond it (geometric ladder from the Gaussian / exponential decay guesses, HP-11 / HP-17), or
    (None, nan) when the ladder ends unresolved."""
    log_tol = math.log(0.1 * tol)
    L = -log_tol
    u_g = math.sqrt(2.0 * L / _int_var(p.kappa, p.theta, p.v0, T))
    a_exp = math.sqrt(1.0 - p.rho * p.rho) * (p.v0 + p.kappa * p.theta * T) / p.xi
    grid = max(u_g, L / a_exp) * 1.25 ** np.arange(-24, 48)
    with np.errstate(all="ignore"):
        lg = _log_cf_return(grid, T, p, r, q).real
        rate = -np.diff(lg) / np.diff(grid)
        log_tail = np.where(rate > 0, lg[:-1] - np.log(np.pi * np.where(rate > 0, rate, 1.0)), np.inf)
    ok = (lg[:-1] <= log_tol) & (log_tail <= log_tol)
    if not ok[-1]:
        return None, math.nan
    bad = np.flatnonzero(~ok)
    j = 0 if bad.size == 0 else int(bad[-1]) + 1
    return float(grid[j]), float(math.exp(log_tail[j]))


def _h93_phase_rate(T, p, r, q, U) -> float:
    """max |d log phi_x / du| over (0, U] on a 256-point probe grid."""
    up = np.linspace(0.0, U, 257)
    with np.errstate(all="ignore"):
        lc = _log_cf_return(up, T, p, r, q)
    return float(np.max(np.abs(np.diff(lc)))) / (up[1] - up[0])


def _h93_fourier(xs, edges, T, p, r, q) -> np.ndarray:
    """(1/pi) int Re[e^{-iux} phi_x(u)] du over the composite 16-point Gauss-Legendre panels ``edges``."""
    u, w = _nodes(edges)
    with np.errstate(all="ignore"):
        ph = np.exp(_log_cf_return(u, T, p, r, q))
    a, b = ph.real * w, ph.imag * w
    out = np.empty(xs.size)
    step = max(1, _CHUNK // max(1, u.size))
    for i in range(0, xs.size, step):
        ux = np.outer(xs[i:i + step], u)
        out[i:i + step] = (np.cos(ux) @ a + np.sin(ux) @ b) / math.pi
    return out


def log_return_density(x, T, *, params, r=0.0, q=0.0, quad_tol=1e-12, max_nodes=4096) -> LogReturnDensity:
    """Density p(x) of the Heston log return x = ln(S_T/S_0) by Fourier inversion (contract §5.1; HP.C17).

    Equation: p(x) = (1/pi) int_0^inf Re[e^{-iux} phi_x(u)] du, phi_x(u) = e^{iu(r - q)T} phi(u) (``_log_cf_x``),
    truncated at U. U: the first point of a geometric ladder (from the Gaussian decay e^{-vbar T u^2/2} and the
    large-u exponential decay e^{-a u}, a = sqrt(1 - rho^2)(v0 + kappa theta T)/xi; ERRATA HP-11, HP-17) at and
    beyond which |phi_x(U)| <= 0.1 quad_tol and the tail bound (1/pi)|phi_x(U)|/rate <= 0.1 quad_tol, checked
    numerically. Quadrature: composite 16-point Gauss-Legendre panels of equal width on (0, U], the initial width
    from the phase rate |x| + max|d log phi_x/du| (per group of cells, Limitations); per x the error
    estimate is |I_{h/2} - I_h| + tail (panel halving), and the panels are doubled for the x not yet within ``quad_tol`` while the halved set fits in
    ``max_nodes``; the finer value is returned. x still above ``quad_tol`` when the budget is spent are NaN with
    code "max_nodes" (never a plausible wrong number). xi == 0: the exact Gaussian N((r - q)T - vbar T/2, vbar T)
    (HP-24; code "exact_gaussian"). Tiny negative pdf values from rounding in the far tails (|p| ~ 1e-16) are
    reported (``min_pdf``, ``n_negative``), never clipped.

    Mass and moment checks belong on a wide grid or by quadrature, never on the plotting grid: at xi 0.4 the
    density on [-0.6, 0.6] misses about 2e-5 of mass and 0.17% of variance (ERRATA HP-34). Density symmetry at
    rho = 0 is not asserted (HP-03, HP-25): the log return has kappa_1 < 0 and a small negative skew.

    Units: x a decimal log return over the life; pdf per unit of x; ``quad_tol`` absolute in pdf units. Input
    policy: x any real array (R1: 0-d gives Python floats; NaN cells propagate with code "nan_input"; +/-inf and
    bools raise naming x); T > 0, r, q finite scalars; params Q-labelled (a "P" label raises naming params);
    quad_tol > 0 finite; max_nodes integer >= 1. Measure "Q-model:heston".

    Tag [M]. Sources: Phase 8 contract §0.3 H93-1, H93-4, §5.1, §5.2 H93-G4 ... H93-G6, H93-G13;
    SPEC_heston_pq_box_rates §4.1, §4.3; catalog HP.C17; Heston (1993) Eq. 17, Fig 1, Fig 3; ERRATA HP-03,
    HP-11, HP-17, HP-24, HP-25, HP-34.
    Limitations: the error estimate is a panel-halving estimate plus a tail bound, not a proof. The cells are
    grouped by their own starting panel count (about 2 nodes per radian of U (|x| + max|d log phi_x/du|),
    groups a factor 2 apart), and each group refines on its own node set, so a far-tail x never turns the
    other cells of the call NaN; ``diagnostics["n_nodes"]`` is the largest node count used by any group. A
    slowly decaying CF needs a large U: Table 1 with xi 0.4 has U ~ 750, so the default ``max_nodes`` covers
    |x| <= 1.3 there (every figure grid) and wider x come back NaN with code "max_nodes" (only those cells)
    unless a larger budget is passed (|x| = 2.5 needs about 7.7k nodes).
    """
    p = _grid_params(params)
    xa = as_real_array(x, "x")
    if np.any(np.isinf(xa)):
        raise ValueError("x must not hold +/-inf (NaN marks a missing cell)")
    T = _h93_scalar("T", T, positive=True)
    r = _h93_scalar("r", r)
    q = _h93_scalar("q", q)
    quad_tol = _h93_scalar("quad_tol", quad_tol, positive=True)
    max_nodes = _h93_count("max_nodes", max_nodes, 1)
    scalar, shape = xa.ndim == 0, xa.shape
    flat = np.array(xa, dtype=float).ravel()
    pdf = np.full(flat.size, np.nan)
    est = np.full(flat.size, np.nan)
    code = np.full(flat.size, "nan_input", dtype=object)
    good = ~np.isnan(flat)
    diag: dict[str, Any] = {"quad_tol": quad_tol, "max_nodes": max_nodes, "r": r, "q": q}
    if p.xi == 0.0:
        w = _int_var(p.kappa, p.theta, p.v0, T)
        m1 = (r - q) * T - 0.5 * w
        pdf[good] = np.exp(-0.5 * (flat[good] - m1) ** 2 / w) / math.sqrt(2.0 * math.pi * w)
        est[good] = 0.0
        code[good] = "exact_gaussian"
        diag.update(U=math.nan, n_nodes=0, n_refinements=0, tail_estimate=0.0)
    else:
        U, tail = _h93_upper_limit(T, p, r, q, quad_tol)
        diag.update(U=math.nan if U is None else U, tail_estimate=tail, n_nodes=0, n_refinements=0)
        if U is None:
            code[good] = "cf_tail_unresolved"
        elif np.any(good):
            # Cells are grouped by their own starting panel count (R3-HV-02): a far-tail x never pushes a
            # resolvable cell past the budget. Group g holds the cells whose count lies in (base 2^(g-1),
            # base 2^g] and starts at the largest count of its cells, so every cell starts at or above its
            # own phase-rate count, and the widest group sees exactly the single-set computation.
            phase = _h93_phase_rate(T, p, r, q, U)
            idx = np.flatnonzero(good)
            n_cell = np.maximum(_H93_MIN_PANELS,
                                np.ceil(U * (phase + np.abs(flat[idx])) / _H93_PANEL_PHASE)).astype(np.int64)
            base = int(np.min(n_cell))
            level = np.ceil(np.log2(n_cell / base) - 1e-12).astype(np.int64)
            n_nodes_used = 0
            refinements = 0
            for g in np.unique(level):
                pending = idx[level == g]
                n_pan = int(np.max(n_cell[level == g]))
                coarse = None
                ref_g = 0
                while pending.size and 2 * n_pan * _N_GL <= max_nodes:
                    edges = np.linspace(0.0, U, n_pan + 1)
                    xs = flat[pending]
                    if coarse is None:
                        coarse = _h93_fourier(xs, edges, T, p, r, q)
                    fine = _h93_fourier(xs, _split(edges), T, p, r, q)
                    e = np.abs(fine - coarse) + tail
                    n_nodes_used = max(n_nodes_used, 2 * n_pan * _N_GL)
                    ok = e <= quad_tol
                    done = pending[ok]
                    pdf[done], est[done], code[done] = fine[ok], e[ok], "ok"
                    pending, coarse = pending[~ok], fine[~ok]
                    if pending.size:
                        n_pan *= 2
                        ref_g += 1
                refinements = max(refinements, ref_g)
                code[pending] = "max_nodes"
            diag["n_nodes"] = n_nodes_used
            diag["n_refinements"] = refinements
            diag["n_node_groups"] = int(np.unique(level).size)
    finite = pdf[np.isfinite(pdf)]
    diag["min_pdf"] = float(np.min(finite)) if finite.size else math.nan
    diag["n_negative"] = int(np.sum(finite < 0.0))
    if scalar:
        diag.update(error_estimate=float(est[0]), code=str(code[0]))
        return LogReturnDensity(x=float(flat[0]), pdf=float(pdf[0]), T=T, params=p, diagnostics=diag)
    codes = np.array([str(c) for c in code], dtype=str).reshape(shape)
    codes.setflags(write=False)
    diag.update(error_estimate=_ro_array(est.reshape(shape)), code=codes)
    return LogReturnDensity(x=_ro_array(flat.reshape(shape)), pdf=_ro_array(pdf.reshape(shape)), T=T, params=p,
                            diagnostics=diag)


# ===========================================================================
# M04 addition: Andersen (2008) Quadratic-Exponential (QE) scheme for ``price_mc(scheme="qe")``
# (catalog MS.C20). Appended only: the full-truncation Euler default of ``price_mc`` is unchanged.
#
# Purpose: low-bias simulation of the CIR variance when 2 kappa theta < xi^2 (mass near v = 0),
# where full-truncation Euler needs very fine steps.
#
# Variance step (Andersen 2008, section 3.2.4, eqs. 17-18, 23-28), h = dt, E = e^{-kappa h}:
#     m   = theta + (v - theta) E                                  (exact CIR conditional mean)
#     s^2 = v xi^2 E (1 - E) / kappa + theta xi^2 (1 - E)^2 / (2 kappa)   (exact conditional var)
#     psi = s^2 / m^2,  psi_c = 1.5,  U_v ~ Uniform(0, 1)
#   psi <= psi_c (quadratic):  b^2 = 2/psi - 1 + sqrt(2/psi) sqrt(2/psi - 1),  a = m / (1 + b^2),
#                              v' = a (b + Z_v)^2,  Z_v = Phi^{-1}(U_v)
#   psi >  psi_c (exponential): p = (psi - 1)/(psi + 1),  beta = (1 - p)/m,
#                              v' = 0 if U_v <= p else ln((1 - p)/(1 - U_v)) / beta
# Both branches reproduce m and s^2 exactly (moment matching); v' >= 0 always.
#
# Log-spot step (central discretisation, eq. 33, gamma1 = gamma2 = 1/2), x = ln S, Z ~ N(0, 1)
# independent of U_v:
#     x' = x + (r - q) h + K0 + K1 v + K2 v' + sqrt(K3 v + K4 v') Z
#     K0 = -rho kappa theta h / xi,  K1 = g1 h (kappa rho / xi - 1/2) - rho / xi,
#     K2 = g2 h (kappa rho / xi - 1/2) + rho / xi,  K3 = g1 h (1 - rho^2),  K4 = g2 h (1 - rho^2).
# Martingale correction (section 4.3.1, "QE-M"; APPLIED BY DEFAULT, keyword
# ``martingale_correction``): K0 is replaced per path by K0* so that E[e^{x'} | x, v] =
# e^{x + (r - q) h} exactly, with A = K2 + K4/2:
#     quadratic:   K0* = -A b^2 a / (1 - 2 A a) + ln(1 - 2 A a)/2 - (K1 + K3/2) v   (needs A < 1/(2a))
#     exponential: K0* = -ln(p + beta (1 - p) / (beta - A)) - (K1 + K3/2) v       (needs A < beta)
# Where the condition fails (possible only for rho > 0 with a large step or large variance) that
# path-step keeps the uncorrected K0; the share is ``diagnostics["qe_martingale_fallback_fraction"]``
# and a warning is added (no silent switch).
# xi < 1e-8 (``_QE_XI_DETERMINISTIC``, including xi = 0; project extension, eq. 33 divides by xi): the
# variance is treated as deterministic, v' = m, and the log step is the exact Gaussian
# x' = x + (r - q) h - w/2 + sqrt(w) Z with w = theta h + (v - theta)(1 - e^{-kappa h}) / kappa (the exact
# integral of the deterministic variance, so xi = 0 has no time-step bias). For 0 < xi < 1e-8 a warning
# says so; the omitted vol-of-vol effect on prices is O(xi) (far below any MC standard error).
#
# Units as ``price_mc``: T in years, r, q continuous annual decimals, v0, theta annualised variances,
# xi per sqrt(year), kappa per year. Measure ``Q-model:heston``, model_id ``heston_mc``.
# Draw order per step: U_v = rng.random(n_paths), then Z = rng.standard_normal(n_paths).
#
# Diagnostics (shares over all n_paths x n_steps path-steps): ``qe_quadratic_fraction``,
# ``qe_exponential_fraction`` (they sum to 1 when xi > 0), ``qe_deterministic_fraction`` (1 at
# xi = 0), ``qe_zero_variance_fraction`` (exponential branch with U_v <= p, v' = 0),
# ``qe_martingale_fallback_fraction``, ``qe_mean_log_drift_leak`` (mean over paths of the accumulated
# sum(K0_used - K0*), i.e. the log error of the scheme's one-step conditional forward; 0 for QE-M except on
# fallback path-steps, which are excluded; a warning is added above 1e-4); also ``qe_psi_c``,
# ``qe_gamma1``, ``qe_gamma2``, ``qe_martingale_correction``. A non-finite simulated S_T (overflow, seen
# only for plain QE at tiny xi) returns NaN price and stderr with ``diagnostics["error"]``. ``mean_negative_variance_fraction`` is 0 (QE never goes negative).
#
# Limitations:
# - QE is a moment-matching scheme, not an exact one: its bias at h = 1/8 .. 1 year on Andersen's
#   hard cases is small but not zero (measured in the tests against the CF, not asserted to a rate).
# - The log-spot step divides by xi (rho / xi terms): for 0 < xi << 1 the K-coefficients become
#   large and partially cancel, losing about log10(1/xi) digits of the per-step drift; below xi = 1e-8
#   the deterministic branch is used instead (warning in the diagnostics).
# - No antithetic or control variates and no Brownian coupling across step sizes; the variance path
#   is not returned (European payoffs only, as ``price_mc``).
# - With martingale_correction=False the scheme is the plain central QE of eq. 33, which leaks
#   drift at coarse steps (E[S_T] is biased). Its deterministic drift error per step is
#   -rho/xi (theta - v)[kappa h - (1 + kappa h/2)(1 - e^{-kappa h})] ~ -rho (theta - v) kappa^3 h^3/(12 xi),
#   so it explodes for small xi (xi = 1e-3, h = 1/4: prices 145 SE off). It is reported in
#   ``qe_mean_log_drift_leak`` with a warning; the corrected QE-M is the default.
# - Measured bias of QE-M vs the CF with 2M paths at h = 1/4: Cases I and II within about 2 SE (|bias|
#   <= 0.03); Case III about -0.04 to -0.06 (K = 70 / 100 / 140), about 0.5 SE of a 400k-path run.
#
# Sources: Andersen (2008) "Simple and efficient simulation of the Heston stochastic volatility
# model", J. Comput. Finance 11(3): eqs. 17-18 (CIR moments), 23-28 (QE branches, psi_c = 1.5),
# eq. 33 (K0..K4, gamma1 = gamma2 = 0.5), section 4.3.1 (martingale correction), section 6 (test
# cases I-III); catalog MS.C20; ERRATA: none (the catalog card states no equations).
# ===========================================================================

_QE_PSI_C = 1.5
_QE_GAMMA1 = 0.5
_QE_GAMMA2 = 0.5
_QE_U_MIN = 2.0**-60       # U_v = 0 (probability 2^-53) would give Phi^{-1}(0) = -inf
_QE_XI_DETERMINISTIC = 1e-8  # below: eq. 33's rho/xi coefficients lose ~log10(1/xi) digits (xi^2 can
                             # underflow); the variance is treated as deterministic (omitted effect O(xi))
_QE_LEAK_WARN = 1e-4         # |mean accumulated log-forward leak| above which a warning is added
_MC_SCHEMES = ("full_truncation", "qe")


def _check_mc_scheme(scheme, martingale_correction) -> bool:
    """Validate the M04 ``price_mc`` keywords; True for the QE scheme."""
    if not isinstance(scheme, str) or scheme not in _MC_SCHEMES:
        raise ValueError(f"scheme must be one of {_MC_SCHEMES}, got {scheme!r}")
    if not isinstance(martingale_correction, (bool, np.bool_)):
        raise ValueError(f"martingale_correction must be a bool, got {martingale_correction!r}")
    if scheme == "full_truncation" and not martingale_correction:
        raise ValueError("martingale_correction applies only to scheme='qe' (full-truncation Euler "
                         "has no K0 correction)")
    return scheme == "qe"


def _qe_moments(v, kappa, theta, xi, dt):
    """Exact CIR conditional mean m and variance s^2 of v_{t+dt} given v_t = v (Andersen eqs.
    17-18)."""
    e = math.exp(-kappa * dt)
    one_e = -math.expm1(-kappa * dt)
    m = theta + (v - theta) * e
    s2 = v * (xi * xi * e * one_e / kappa) + theta * xi * xi * one_e * one_e / (2.0 * kappa)
    return m, s2


def _qe_variance_step(v, u, kappa, theta, xi, dt, psi_c=_QE_PSI_C):
    """One QE variance step (Andersen 2008, section 3.2.4) for xi > 0.

    ``v`` (>= 0) and ``u`` (uniforms in [0, 1)) are arrays of one shape. Returns ``(v_next, quad,
    a, b2, p, beta)``: ``quad`` marks the quadratic branch; a, b2 are set on it and p, beta on the
    exponential branch (NaN elsewhere).
    """
    v = np.asarray(v, dtype=float)
    u = np.asarray(u, dtype=float)
    m, s2 = _qe_moments(v, kappa, theta, xi, dt)
    m = np.broadcast_to(m, u.shape).astype(float)
    psi = np.broadcast_to(s2, u.shape) / (m * m)
    quad = psi <= psi_c
    v_next = np.empty_like(m)
    a = np.full_like(m, np.nan)
    b2 = np.full_like(m, np.nan)
    p = np.full_like(m, np.nan)
    beta = np.full_like(m, np.nan)
    if np.any(quad):
        inv = 2.0 / psi[quad]
        bq2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
        aq = m[quad] / (1.0 + bq2)
        zv = ndtri(np.maximum(u[quad], _QE_U_MIN))
        v_next[quad] = aq * (np.sqrt(bq2) + zv) ** 2
        a[quad], b2[quad] = aq, bq2
    ex = ~quad
    if np.any(ex):
        pe = (psi[ex] - 1.0) / (psi[ex] + 1.0)
        be = (1.0 - pe) / m[ex]
        ue = u[ex]
        safe = np.where(ue > pe, ue, 0.5 * (1.0 + pe))   # log argument stays > 0 on U <= p
        v_next[ex] = np.where(ue <= pe, 0.0, np.log((1.0 - pe) / (1.0 - safe)) / be)
        p[ex], beta[ex] = pe, be
    return v_next, quad, a, b2, p, beta


def _qe_k0_star(v, quad, a, b2, p, beta, A, k1, k3, k0):
    """Martingale-corrected K0* per path (Andersen 2008, section 4.3.1); path-steps where the
    correction does not exist keep ``k0``. Returns (K0 array, fallback mask)."""
    out = np.full(v.shape, k0, dtype=float)
    bad = np.zeros(v.shape, dtype=bool)
    base = (k1 + 0.5 * k3) * v
    if np.any(quad):
        aq, bq2 = a[quad], b2[quad]
        den = 1.0 - 2.0 * A * aq
        ok = den > 0.0
        dsafe = np.where(ok, den, 1.0)
        kq = -A * bq2 * aq / dsafe + 0.5 * np.log(dsafe) - base[quad]
        out[quad] = np.where(ok, kq, k0)
        bad[quad] = ~ok
    ex = ~quad
    if np.any(ex):
        pe, be = p[ex], beta[ex]
        ok = A < be
        gap = np.where(ok, be - A, 1.0)
        ke = -np.log(pe + be * (1.0 - pe) / gap) - base[ex]
        out[ex] = np.where(ok, ke, k0)
        bad[ex] = ~ok
    return out, bad


def _price_mc_qe(S, K, K_shape, T, r, q, right, kappa, theta, xi, rho, v0, n_paths, n_steps,
                 rng, seed_info, martingale_correction):
    """``price_mc(scheme="qe")``: Andersen (2008) QE / QE-M. Inputs already validated."""
    diag = {"model": "heston_mc", "measure": _MEASURE, "scheme": "andersen_qe",
            "n_paths": n_paths, "n_steps": n_steps, **seed_info,
            "qe_psi_c": _QE_PSI_C, "qe_gamma1": _QE_GAMMA1, "qe_gamma2": _QE_GAMMA2,
            "qe_martingale_correction": martingale_correction}
    label = dict(measure=_MEASURE, model_id="heston_mc")
    if any(math.isnan(x) for x in (S, T, r, q, kappa, theta, xi, rho, v0)):
        nan = np.full(K.shape, np.nan)
        diag.update(error="NaN input", warnings=[])
        return _r1(PricingResult(nan, stderr=nan.copy(), diagnostics=diag, **label), K_shape)
    feller, feller_ok = _feller(kappa, theta, xi)
    shares = {"qe_quadratic_fraction": 0.0, "qe_exponential_fraction": 0.0,
              "qe_deterministic_fraction": 0.0, "qe_zero_variance_fraction": 0.0,
              "qe_martingale_fallback_fraction": 0.0, "qe_mean_log_drift_leak": 0.0}
    if T <= _T_EXPIRY:
        sign = 1.0 if right == "call" else -1.0
        px = np.maximum(sign * (S - K), 0.0)
        diag.update({"sampling": "deterministic_limit", "note": "T->0 payoff (no simulation)",
                     "mean_negative_variance_fraction": 0.0, "feller_2kt_minus_xi2": feller,
                     "feller_satisfied": feller_ok, "warnings": [], **shares})
        se = np.where(np.isnan(px), np.nan, 0.0)
        return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
    dt = T / n_steps
    mu_dt = (r - q) * dt
    g1, g2 = _QE_GAMMA1, _QE_GAMMA2
    x = np.full(n_paths, math.log(S))
    v = np.full(n_paths, v0)
    n_quad = n_exp = n_zero = n_fb = 0
    warnings = []
    if xi < _QE_XI_DETERMINISTIC:
        # deterministic variance: v' = m and the EXACT integrated variance (review fix: the trapezoid
        # (g1 v + g2 v') h was biased by ~40 SE at one 2-year step)
        if xi > 0.0:
            warnings.append(
                f"xi = {xi:.3g} < {_QE_XI_DETERMINISTIC:g}: the variance is treated as deterministic "
                "(Andersen's rho/xi coefficients lose about log10(1/xi) digits there); the omitted "
                "vol-of-vol effect is O(xi)")
        e_h = math.exp(-kappa * dt)
        one_e = -math.expm1(-kappa * dt)
        for _ in range(n_steps):
            rng.random(n_paths)                 # same per-step draw layout as the xi > 0 branch
            z = rng.standard_normal(n_paths)
            m = theta + (v - theta) * e_h
            w = theta * dt + (v - theta) * (one_e / kappa)
            x = x + mu_dt - 0.5 * w + np.sqrt(w) * z
            v = m
        shares["qe_deterministic_fraction"] = 1.0
    else:
        c = kappa * rho / xi - 0.5
        k0 = -rho * kappa * theta * dt / xi
        k1 = g1 * dt * c - rho / xi
        k2 = g2 * dt * c + rho / xi
        k3 = g1 * dt * (1.0 - rho * rho)
        k4 = g2 * dt * (1.0 - rho * rho)
        A = k2 + 0.5 * k4
        leak = np.zeros(n_paths)
        for _ in range(n_steps):
            u = rng.random(n_paths)
            z = rng.standard_normal(n_paths)
            v_next, quad, a, b2, p, beta = _qe_variance_step(v, u, kappa, theta, xi, dt)
            k0s, fb = _qe_k0_star(v, quad, a, b2, p, beta, A, k1, k3, k0)
            n_fb += int(np.count_nonzero(fb))
            K0 = k0s if martingale_correction else k0
            leak += np.where(fb, 0.0, K0 - k0s)    # log E[S'|x, v] - (x + (r - q) h); fb: undefined
            x = x + mu_dt + K0 + k1 * v + k2 * v_next + np.sqrt(k3 * v + k4 * v_next) * z
            nq = int(np.count_nonzero(quad))
            n_quad += nq
            n_exp += n_paths - nq
            n_zero += int(np.count_nonzero(v_next == 0.0))
            v = v_next
        tot = float(n_paths * n_steps)
        shares.update(qe_quadratic_fraction=n_quad / tot, qe_exponential_fraction=n_exp / tot,
                      qe_zero_variance_fraction=n_zero / tot,
                      qe_martingale_fallback_fraction=n_fb / tot,
                      qe_mean_log_drift_leak=float(np.mean(leak)))
    with np.errstate(over="ignore"):
        ST = np.exp(x)
    overflow = not bool(np.all(np.isfinite(ST)))
    if overflow:
        # unreachable numerics (e.g. plain QE drift leak at tiny xi): NaN plus a diagnostic
        px = np.full(K.shape, np.nan)
        se = px.copy()
        diag["error"] = ("non-finite simulated S_T (overflow of exp(log S_T)); see "
                         "qe_mean_log_drift_leak and the warnings")
    else:
        sign = 1.0 if right == "call" else -1.0
        pay = np.exp(-r * T) * np.maximum(sign * (ST[:, None] - K[None, :]), 0.0)
        px = pay.mean(axis=0)
        se = pay.std(axis=0, ddof=1) / np.sqrt(n_paths)
    if n_fb:
        warnings.append(
            f"QE martingale correction does not exist on {n_fb} of {n_paths * n_steps} path-steps "
            "(A = K2 + K4/2 >= 1/(2a) or >= beta; rho > 0 with a large step or variance): there the "
            "scheme's conditional forward E[S_{t+h} | x, v] is infinite"
            + ("; those keep the uncorrected K0, " if martingale_correction else ", ")
            + "so E[S_T] may leak drift; use smaller steps")
    if abs(shares["qe_mean_log_drift_leak"]) > _QE_LEAK_WARN:
        warnings.append(
            "plain central QE (martingale_correction=False) leaks drift: its conditional forward "
            "E[S_{t+h} | x, v] misses e^{(r-q)h} S_t at every step; mean over paths of the accumulated "
            f"log error sum(K0 - K0*) = {shares['qe_mean_log_drift_leak']:.3g} (it varies by path, so "
            "E[S_T] can be off in either direction; the per-step error grows like rho kappa^3 h^3 / xi); "
            "use martingale_correction=True or smaller steps")
    diag.update({"mean_negative_variance_fraction": 0.0, "feller_2kt_minus_xi2": feller,
                 "feller_satisfied": feller_ok, "warnings": warnings, **shares})
    return _r1(PricingResult(px, stderr=se, diagnostics=diag, **label), K_shape)
