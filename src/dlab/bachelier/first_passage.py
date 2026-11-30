"""First-passage (touch) machinery of the driftless arithmetic Brownian motion (Bachelier 1900) [R-exact].

Purpose
    Bachelier's "probability that a price is reached" layer (spec §3.8; catalog BA.C09, BA.C10): the touch
    probability of a level at distance c, the first-passage-time law (Levy density, cdf, mode, median, infinite
    mean, the finite-horizon truncated mean and the paper's "relative median") and the absorbed (no-touch)
    density of X_T by the method of images (Fig 11, curve DKM).

Equations (X_t = sigma_n W_t from 0; barrier at distance c in price units; sigma_T = sigma_n sqrt(T);
u = |c| / sigma_T; phi, Phi the standard normal pdf / cdf; z_.75 = Phi^-1(3/4))
    touch_prob       P(max_{s<=T} X_s >= c) = 2 (1 - Phi(u)) = 2 Phi(-u)            (reflection; spec §3.8)
                     c < 0 by reflection (|c|); c = 0 touches with probability 1.
    fp_density       f(tau) = |c| / (sigma_n sqrt(2 pi) tau^{3/2}) exp(-c^2 / (2 sigma_n^2 tau))
                            = z phi(z) / tau,  z = |c| / (sigma_n sqrt(tau))  (overflow-free form); 0 at tau <= 0
    fp_cdf           F(tau) = touch_prob(c, sigma_n, tau) for tau > 0, 0 for tau < 0 (and at tau = 0 unless c = 0)
    fp_mode          c^2 / (3 sigma_n^2)       (T/(6 pi) at c = a, 2T/(3 pi) at c = 2a; BA-25)
    fp_median        c^2 / (z_.75^2 sigma_n^2) = 2.1981 c^2/sigma_n^2 (median / mode = 6.5943)
    fp_mean          +inf for c != 0 (Levy law: no finite mean), 0 at c = 0
    truncated_mean   E[tau 1{tau <= T}] = (|c|/sigma_n) 2 sqrt(T) phi(u) - (c/sigma_n)^2 2 (1 - Phi(u))
                                        = 2 T u phi(u) h_M(u),  h_M(u) = 1 - u R(u) (R the Mills ratio)
                     (the second form has no cancellation for large u; h_M from ``dlab.models.bachelier``).
                     It increases monotonically in T toward 2 |c| sqrt(T) / (sigma_n sqrt(2 pi)) (BA-22: the
                     "grows like sqrt(T)" claim holds only for T >> c^2/sigma_n^2).
    relative_median  T_rel with F(T_rel) = touch_prob(c, sigma_n, T) / 2 (BA-04): 2 Phi(-v) = Phi(-u) with
                     v = |c|/(sigma_n sqrt(T_rel)), so v = -Phi^-1(Phi(-u)/2) and T_rel = T (u/v)^2, evaluated in
                     log space (scipy ``ndtri_exp(log_ndtr(-u) - ln 2)``) so the deep tail never underflows. This
                     is the exact inverse of the monotone equation BA-04 solves by Brent (c = a: 0.1784485 T;
                     c = 2a: 0.4095270 T). c = 0 gives 0.0 (the first-passage law is a point mass at 0).
    absorbed_density p_abs(x) = (1/sigma_T) [phi(x/sigma_T) - phi((2c - x)/sigma_T)] on the start side of the
                     barrier (x < c for c > 0, x > c for c < 0), 0 beyond it and 0 for c = 0 (spec §3.8), computed
                     as (1/sigma_T) phi(x/sigma_T) (-expm1(-2 c (c - x)/sigma_T^2)) (phi((2c - x)/s) =
                     phi(x/s) e^{-2c(c - x)/s^2}: no cancellation near the barrier); mass 1 - touch_prob.
    no_touch_mass    1 - touch_prob = 2 Phi(u) - 1 = erf(u / sqrt 2) (no cancellation for small u).

Units
    c, x: price units (the paper: centimes); sigma_n: price units per sqrt(year); T, tau, mode, median, means and
    relative medians: years (the time unit of sigma_n); densities: per year (fp_density) or per price unit
    (absorbed_density); probabilities dimensionless.

Measure
    "Q-model:bachelier" (driftless ABM, the paper's fair-game measure; contract BA3). ``FirstPassageResult`` carries
    it; the R1 kernels return plain floats / arrays.

Input policy and shapes
    The kernels follow owner decision R1 over all their numeric inputs (all-0-d: Python float; any ndim >= 1: an
    array of the broadcast shape, (1,) stays (1,)); NaN propagates per cell; +/-inf, bools, None and strings raise
    ValueError naming the argument; sigma_n < 0 or T < 0 raise. Degenerate cells sigma_n sqrt(T) = 0 take their
    limits (no motion: touch 1{c = 0}; density 0; mode / median +inf for c != 0). ``absorbed_density`` and
    ``relative_median`` need sigma_n > 0 and T > 0 (a density / a median of a non-degenerate law; raise naming
    them). ``first_passage`` takes scalars and needs sigma_n sqrt(T) > 0.

Sources: SPEC_bachelier_1900 §3.8, §6.4, §9.3; catalog BA.C09, BA.C10; Phase 8 interface contract §0.5, §3.1,
    §3.2 BL-G6 ... BL-G8, BL-G10; ERRATA BA-04, BA-13 (bridge crossing rule, used by the MC tests), BA-22, BA-25.
    Tag [R-exact].

Limitations
    * One-sided barriers only (no double barrier, no drift: ``dlab.models.paths`` documents the drifted touch law).
    * ``fp_mean`` is +inf by design (Levy law); use ``truncated_mean`` for finite-horizon questions.
    * Barrier-option pricing beyond these probabilities is Deferred (contract §14).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Mapping

import numpy as np
from scipy.special import erf, log_ndtr, ndtr, ndtri, ndtri_exp

from .._util.arrays import all_scalar, to_output
from ..models import bachelier as _kernel
from .primes import MEASURE, _arr, _nonneg, _num, _positive_cells, _seal, _sigma_T

__all__ = [
    "touch_prob", "fp_density", "fp_cdf", "fp_mode", "fp_median", "fp_mean", "truncated_mean", "relative_median",
    "absorbed_density", "no_touch_mass", "FirstPassageResult", "first_passage",
]

_SQ2PI = math.sqrt(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_LN2 = math.log(2.0)
_Z75 = float(ndtri(0.75))


def _inputs(c, sigma_n, T, c_name="c", T_name="T"):
    ca, sa, ta = _arr(c, c_name), _arr(sigma_n, "sigma_n"), _arr(T, T_name)
    _nonneg(sa, "sigma_n", "normal volatility in price units per sqrt(year)")
    return ca, sa, ta


def _nan_mask(*arrs: np.ndarray) -> np.ndarray:
    out = np.zeros(np.broadcast_shapes(*(a.shape for a in arrs)), dtype=bool)
    for a in arrs:
        out = out | np.isnan(a)
    return out


def touch_prob(c, sigma_n, T):
    """P(the path reaches the level at distance c by T) = 2 (1 - Phi(|c|/sigma_T)) (reflection principle; spec
    §3.8). c any finite real (c < 0 by reflection; c = 0 gives 1); sigma_n >= 0; T >= 0 (years). R1."""
    scalar = all_scalar(c, sigma_n, T)
    ca, sa, ta = _inputs(c, sigma_n, T)
    _nonneg(ta, "T", "years")
    nan = _nan_mask(ca, sa, ta)
    with np.errstate(all="ignore"):
        sT = sa * np.sqrt(ta)
        u = np.abs(ca) / sT
        out = 2.0 * ndtr(-u)
    out = np.where(ca == 0.0, 1.0, out)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def no_touch_mass(c, sigma_n, T):
    """1 - touch_prob = 2 Phi(|c|/sigma_T) - 1 = erf(|c|/(sigma_T sqrt 2)) (mass of the absorbed density). R1."""
    scalar = all_scalar(c, sigma_n, T)
    ca, sa, ta = _inputs(c, sigma_n, T)
    _nonneg(ta, "T", "years")
    nan = _nan_mask(ca, sa, ta)
    with np.errstate(all="ignore"):
        sT = sa * np.sqrt(ta)
        u = np.abs(ca) / sT
        out = erf(u / _SQRT2)
    out = np.where(ca == 0.0, 0.0, out)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def fp_density(tau, c, sigma_n):
    """First-passage-time density f(tau) = |c|/(sigma_n sqrt(2 pi) tau^{3/2}) exp(-c^2/(2 sigma_n^2 tau)) (per
    year); 0 at tau <= 0, for c = 0 (a point mass at tau = 0) and for sigma_n = 0 (never reached). R1."""
    scalar = all_scalar(tau, c, sigma_n)
    ca, sa, ta = _inputs(c, sigma_n, tau, T_name="tau")
    nan = _nan_mask(ca, sa, ta)
    with np.errstate(all="ignore"):
        live = (ta > 0.0) & (ca != 0.0) & (sa > 0.0)
        tt = np.where(live, ta, 1.0)
        z = np.abs(ca) / (sa * np.sqrt(tt))
        val = z * np.exp(-0.5 * z * z) / (_SQ2PI * tt)
    out = np.where(live & np.isfinite(val), val, 0.0)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def fp_cdf(tau, c, sigma_n):
    """First-passage-time cdf P(tau_c <= tau) = touch_prob(c, sigma_n, tau) for tau > 0; 0 for tau < 0; at tau = 0
    it is 1 for c = 0 and 0 otherwise. R1."""
    scalar = all_scalar(tau, c, sigma_n)
    ca, sa, ta = _inputs(c, sigma_n, tau, T_name="tau")
    nan = _nan_mask(ca, sa, ta)
    with np.errstate(all="ignore"):
        u = np.abs(ca) / (sa * np.sqrt(np.where(ta > 0.0, ta, 1.0)))
        val = 2.0 * ndtr(-u)
    out = np.where(ta > 0.0, val, 0.0)
    out = np.where((ca == 0.0) & (ta >= 0.0), 1.0, out)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def _scaled_square(c, sigma_n, factor: float, scalar_flag: bool):
    ca, sa, _ = _inputs(c, sigma_n, 0.0)
    nan = _nan_mask(ca, sa)
    with np.errstate(all="ignore"):
        val = ca * ca / (factor * sa * sa)
    out = np.where(ca == 0.0, 0.0, np.where(sa > 0.0, val, np.inf))
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar_flag, shape=nan.shape)


def fp_mode(c, sigma_n):
    """Mode of the first-passage-time law c^2/(3 sigma_n^2) (years); 0 at c = 0, +inf for sigma_n = 0, c != 0.
    R1."""
    return _scaled_square(c, sigma_n, 3.0, all_scalar(c, sigma_n))


def fp_median(c, sigma_n):
    """Median of the first-passage-time law c^2/(z_.75^2 sigma_n^2) = 2.1981 c^2/sigma_n^2 (years); 0 at c = 0,
    +inf for sigma_n = 0, c != 0. R1."""
    return _scaled_square(c, sigma_n, _Z75 * _Z75, all_scalar(c, sigma_n))


def fp_mean(c, sigma_n):
    """Mean of the first-passage time: +inf for every c != 0 (the Levy law has no finite mean; use
    ``truncated_mean``), 0 at c = 0. R1 over (c, sigma_n); NaN propagates."""
    scalar = all_scalar(c, sigma_n)
    ca, sa, _ = _inputs(c, sigma_n, 0.0)
    nan = _nan_mask(ca, sa)
    out = np.where(ca == 0.0, 0.0, np.inf) + np.zeros(nan.shape)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def truncated_mean(c, sigma_n, T):
    """E[tau 1{tau <= T}] = 2 T u phi(u) h_M(u), u = |c|/sigma_T (= (|c|/sigma_n) 2 sqrt(T) phi(u) - (c/sigma_n)^2
    2 (1 - Phi(u)) without the cancellation; years); increases toward 2|c| sqrt(T)/(sigma_n sqrt(2 pi)) (BA-22).
    0 for c = 0, T = 0 or sigma_n = 0. R1."""
    scalar = all_scalar(c, sigma_n, T)
    ca, sa, ta = _inputs(c, sigma_n, T)
    _nonneg(ta, "T", "years")
    nan = _nan_mask(ca, sa, ta)
    with np.errstate(all="ignore"):
        live = (ca != 0.0) & (sa > 0.0) & (ta > 0.0)
        u = np.where(live, np.abs(ca) / (sa * np.sqrt(np.where(live, ta, 1.0))), 0.0)
        val = 2.0 * ta * u * np.exp(-0.5 * u * u) / _SQ2PI * _kernel._h(u)
    out = np.where(live & np.isfinite(val), val, 0.0)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def relative_median(c, sigma_n, T):
    """Relative median within the horizon T: T_rel with fp_cdf(T_rel) = touch_prob(c, sigma_n, T)/2 (BA-04;
    years). Exact inversion in log space (module docstring); c = 0 gives 0.0. sigma_n > 0 and T > 0 required
    (raise naming them). R1."""
    scalar = all_scalar(c, sigma_n, T)
    ca, sa, ta = _inputs(c, sigma_n, T)
    _positive_cells(sa, "sigma_n", "a median of a non-degenerate first-passage law")
    _positive_cells(ta, "T", "years; the horizon of the relative median")
    nan = _nan_mask(ca, sa, ta)
    with np.errstate(all="ignore"):
        u = np.abs(ca) / (sa * np.sqrt(ta))
        v = -ndtri_exp(log_ndtr(-u) - _LN2)
        val = ta * (u / v) ** 2
    out = np.where(ca == 0.0, 0.0, val)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


def absorbed_density(x, c, sigma_n, T):
    """Density of X_T on the no-touch event (barrier at c, start 0; method of images, spec §3.8, Fig 11):
    (1/sigma_T)[phi(x/sigma_T) - phi((2c - x)/sigma_T)] on the start side of the barrier, 0 beyond it and 0 for
    c = 0; per price unit, >= 0, mass 1 - touch_prob. sigma_n > 0 and T > 0 required (raise naming them). R1
    over (x, c, sigma_n, T)."""
    scalar = all_scalar(x, c, sigma_n, T)
    xa = _arr(x, "x")
    ca, sa, ta = _inputs(c, sigma_n, T)
    _positive_cells(sa, "sigma_n", "the absorbed density of a non-degenerate law")
    _positive_cells(ta, "T", "years")
    nan = _nan_mask(xa, ca, sa, ta)
    with np.errstate(all="ignore"):
        sT = sa * np.sqrt(ta)
        side = np.where(ca > 0.0, xa < ca, np.where(ca < 0.0, xa > ca, False))
        free = np.exp(-0.5 * (xa / sT) ** 2) / (_SQ2PI * sT)
        val = free * -np.expm1(-2.0 * ca * (ca - xa) / (sT * sT))
    out = np.where(side, val, 0.0)
    out = np.where(nan, np.nan, out)
    return to_output(out, scalar, shape=nan.shape)


_FP_UNITS = {
    "c": "price units: barrier distance from the start (c < 0 by reflection)",
    "sigma_n": "price units per sqrt(year)", "T": "years (horizon)", "sigma_T": "price units: sigma_n sqrt(T)",
    "u": "|c| / sigma_T (dimensionless)", "touch_prob": "probability of touching by T",
    "no_touch_mass": "probability of no touch by T (absorbed mass)", "mode": "years (first-passage-time mode)",
    "median": "years (first-passage-time median)", "mean": "years (+inf for c != 0: Levy law)",
    "truncated_mean": "years: E[tau 1{tau <= T}]", "relative_median": "years: T_rel (BA-04)",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class FirstPassageResult:
    """First-passage summary at one (c, sigma_n, T) (spec §3.8): ``touch_prob``, ``no_touch_mass``, ``mode``,
    ``median``, ``mean`` (+inf for c != 0), ``truncated_mean``, ``relative_median`` plus the inputs, ``sigma_T``
    and ``u``. measure "Q-model:bachelier"; Python floats; read-only."""

    c: float
    sigma_n: float
    T: float
    sigma_T: float
    u: float
    touch_prob: float
    no_touch_mass: float
    mode: float
    median: float
    mean: float
    truncated_mean: float
    relative_median: float
    measure: str = MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType(_FP_UNITS))

    def __post_init__(self) -> None:
        _seal(self, ("c", "sigma_n", "T", "sigma_T", "u", "touch_prob", "no_touch_mass", "mode", "median", "mean",
                     "truncated_mean", "relative_median"))


def first_passage(c, sigma_n, T) -> FirstPassageResult:
    """All first-passage quantities at one (c, sigma_n, T) (scalars; c any finite real, sigma_n sqrt(T) > 0).
    Deterministic; result object (outside R1)."""
    cv = _num(c, "c")
    sT = _sigma_T(sigma_n, T)
    s, t = float(sigma_n), float(T)
    return FirstPassageResult(c=cv, sigma_n=s, T=t, sigma_T=sT, u=abs(cv) / sT, touch_prob=touch_prob(cv, s, t),
                              no_touch_mass=no_touch_mass(cv, s, t), mode=fp_mode(cv, s), median=fp_median(cv, s),
                              mean=fp_mean(cv, s), truncated_mean=truncated_mean(cv, s, t),
                              relative_median=relative_median(cv, s, t))
