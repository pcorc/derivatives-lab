"""Volatility-swap convexity under the Heston (CIR) variance law [R-exact / M / X / H].

Purpose
    The exact volatility-swap strike K_vol = E^Q[sqrt(X)] for X = (1/T) int_0^T v_t dt under the Heston
    variance process dv = kappa (theta - v) dt + xi sqrt(v) dW (Q parameters), its comparison with the
    variance-swap strike K_var = sqrt(E^Q X) (the Jensen / convexity gap, ERRATA VS-19), the Brockhaus-Long
    Taylor approximation [H] (SPEC_variance_swaps §3.7; ERRATA VS-08), the discrete-monitoring chi floor [X]
    (ERRATA VS-24) and the capped-variance expectation E min(X, c) [X]. This module is the one home of the CIR
    integrated-variance law in dlab (contract VC1; owner question 18): Laplace transform, moments, E sqrt(X)
    and the capped expectation.

API
    BASIS = "continuous_qv_act365f";  TAYLOR_UNRELIABLE_SD_OVER_MEAN = 0.5
    cir_laplace(s, *, kappa, theta, xi, v0, T)                       R1 over s >= 0
    integrated_variance_moments(*, kappa, theta, xi, v0, T) -> IVMoments
    vol_swap_strike(T, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None) -> VolSwapStrike
    brockhaus_long(k_var, var_sigma2, *, k_var_measure="Q-model:heston", var_measure="Q-model:heston")
        -> BrockhausLong
    discrete_monitoring_ratio(n_obs)                                 R1
    capped_variance_expectation(T, cap, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None,
                                contour=None) -> CappedVariance
    Result objects are outside R1 (contract R1): their scalars are Python floats.

Equations (contract VC2, §10.1)
    Laplace transform, cancellation-free form (VC2; no e^{+gamma T}, no division by xi^2):
        gamma = sqrt(kappa^2 + 2 xi^2 s),  e = exp(-gamma T),  g = 2 xi^2 s / (gamma + kappa)^2
        B     = 2 s (1 - e) / ((gamma + kappa)(1 + g e))
        ln A  = 2 kappa theta [ (log1p(g)/g) 2s/(gamma+kappa)^2 - (log1p(g e)/(g e)) 2s e/(gamma+kappa)^2
                                - s T/(gamma + kappa) ]
        L(s)  = E exp(-s int_0^T v dt) = exp(ln A - B v0),   log1p(x)/x := 1 - x/2 + x^2/3 for |x| < 1e-8
        (so L(0) = 1.0 exactly and s = 0 never evaluates 0/0).
    Moments (x = kappa T, e = exp(-x)):
        E int v   = theta T + (v0 - theta)(1 - e)/kappa
        Var int v = (2/kappa){c0[T - (1-e)/kappa] + c1[(1-e)/kappa - T e] + c2 (1-e)^2/(2 kappa)},
                    c0 = theta xi^2/(2 kappa), c1 = xi^2 (v0 - theta)/kappa, c2 = xi^2 (theta/2 - v0)/kappa
                  = (2 xi^2/kappa^3) [v0 G_v(x) + theta G_theta(x)],
                    G_v = 1 - e(1 + x) - (1 - e)^2/2,  G_theta = (x - 1 + e)/2 - 1 + e(1 + x) + (1 - e)^2/4;
        G_v and G_theta are evaluated by their Taylor series sum_m (-1)^m (m - 2^{m-1}) x^m/m! and
        sum_m (-1)^m (2^{m-2} - m + 1) x^m/m! for x <= 0.5 (both start at x^3 and x^4: the direct form cancels).
        At v0 = theta it is ERRATA HP-03's xi^2 theta/kappa^2 [T - 2(1-e)/kappa + (1 - e^2)/(2 kappa)].
        E X = E int v / T, Var X = Var int v / T^2.
    Exact strike (VC2): E sqrt(X) = (1/sqrt(pi)) int_0^inf -expm1(ln L(u^2/T)) / u^2 du, split at u = 1, scipy
        quad on [0, 1] and [1, inf) with epsabs 1e-14, epsrel 1e-12, limit 200; real arithmetic throughout.
        K_vol = 100 E sqrt(X), K_var = 100 sqrt(E X) vol pts (through ``varswaps.conventions``);
        convexity = K_var - K_vol >= 0 (Jensen). xi = 0 returns K_vol = K_var exactly (no quadrature).
    Brockhaus-Long [H] (VC4): K_vol ~ K_var - Var(sigma_R^2)/(8 K_var^3) (vol pts, var pts^2);
        sd/mean = sqrt(Var)/K_var^2; ``taylor_unreliable`` when sd/mean >= 0.5 (VS-08). Not a one-sided bound
        on the exact strike (VS-08 clarification: the leading term of exact - BL has either sign).
    Chi floor [X] (VS-24): E sqrt(sum r_i^2 / T)/sigma = sqrt(2/N) Gamma((N+1)/2)/Gamma(N/2) for N iid
        N(0, sigma^2 T/N) returns, evaluated through gammaln for N < 64 and for N >= 64 as exp(S(N/2)),
        S(z) = -1/(8z) + 1/(192 z^3) - 1/(640 z^5) + 17/(14336 z^7) (about 1 - 1/(4N): the floor ~ sigma/(4N)).
    Capped variance [X] (VC6): E[(c - X)+] = (1/pi) int_0^inf Re[L(z/T) e^{z c}/z^2] du, z = a + i u,
        a = contour (default 2/c); panels [0, 1/c, 10/c, 100/c] by quad (epsabs 1e-15, epsrel 1e-12,
        limit 800) and the oscillatory tail [100/c, inf) by QAWF (weight cos / sin); E min(X, c) =
        c - E[(c - X)+]; cap value E[(X - c)+] = E X - E min(X, c).

Units
    T: ACT/365F years. kappa per year; theta, v0 decimal annualized variance; xi per sqrt(year).
    X: decimal annualized variance (continuous calendar quadratic variation per ACT/365F year; basis
    ``"continuous_qv_act365f"``, VC3); the contract (session) basis follows by the VS-12 conversion (stated,
    not applied). Strikes in vol pts, variances of sigma_R^2 in var pts^2, caps in decimal variance; every
    unit factor comes from ``varswaps.conventions`` (P5 hygiene).

Measures
    ``IVMoments``, ``VolSwapStrike``, ``CappedVariance``: "Q-model:heston" (model-dependent). ``BrockhausLong``:
    ``measures`` maps its fields to the (deduplicated) labels of its two inputs. A params object whose
    ``measure`` attribute does not start with "Q" (e.g. a "P" ``HestonParams`` from ``to_p``) raises
    ValueError naming ``params``; an object without ``measure`` and the scalar form are read as Q (VC1).

Input policy
    Parameters are real scalars: kappa > 0, theta > 0, xi >= 0, v0 >= 0, T > 0, finite (NaN, +-inf, None,
    bools, strings and arrays raise ValueError naming the argument). ``rho`` is accepted and ignored (the law
    of int v does not involve rho, VC1) but must be finite in [-1, 1] when given. ``params`` (duck-typed:
    kappa, theta, xi, v0 attributes) excludes every scalar keyword. Feller violation is allowed (reported in
    diagnostics). ``cir_laplace``: s real >= 0 (NaN propagates per cell, +-inf and negatives raise).
    ``discrete_monitoring_ratio``: integers >= 1 (integer-valued floats accepted; NaN propagates).
    Every quadrature runs under ``np.errstate(all="ignore")`` and ``warnings.catch_warnings(record=True)``;
    an ``IntegrationWarning`` makes the affected outputs NaN with ``diagnostics["status"] =
    "integration_warning"`` and the messages (never a silent number; the RV-24 precedent).

Sources: SPEC_variance_swaps §1.1 item 6, §3.7, §6.6; specs/COMPONENT_CATALOG.md VS.C11, VS.C13 (pricing
    function only); Phase 7 interface contract §0.3 VC1-VC7, §0.5, §10.1, §10.2; IMPLEMENTATION_PLAN §4 Phase 5
    deviation 9, §4 Phase 7; ERRATA VS-08 (and its Phase 7 clarification), VS-10, VS-12, VS-14, VS-19,
    VS-20, VS-24, HP-03. Tags: [R-exact] transform and moments; [M] exact K_vol; [H] Brockhaus-Long;
    [X] chi floor and capped variance.

Limitations
    * Continuous monitoring only: ``vol_swap_strike`` does not include the discrete-sampling term of
      Var(sigma_R^2) (VS-08 / VS-24); ``brockhaus_long`` accepts any variance (e.g. 2 sigma^4/N) and
      ``discrete_monitoring_ratio`` gives the xi = 0 chi floor (about sigma/(4N)), which is as large as the
      continuous Heston gap at xi ~ 0.2 for N = 21.
    * K_vol is model-dependent (Heston Q law); it is never compared with a model-free strip K_var (jumps and
      discrete monitoring break strip = E^Q sigma_R^2; VS-09, VS-19).
    * The u-split at 1 and the quad tolerances are tuned to annualized variances of order 1e-3 to 1; far
      outside that range quad may warn and the strike is NaN with a diagnostic.
    * The Bromwich integral is validated for caps up to 25 E X (contract VC-G9; Appendix C F12): beyond about
      50-100 E X the QAWF tail reports bad integrand behaviour and the result is NaN with a diagnostic. Small
      cap values carry the absolute error of an O(E X) difference (about 5e-15).
    * ``discrete_monitoring_ratio`` uses the gammaln difference for N < 64 (relative accuracy about
      2e-16 x gammaln(N/2), below 2e-14) and, for N >= 64, the Stirling series of ln[Gamma(z + 1/2)/
      (Gamma(z) sqrt z)], z = N/2, to z^-7 (truncation below 1e-16): the gammaln difference alone would lose
      about 1e-11 relative at N = 1e4.
    * The capped swap's mid-life mark-to-market is not wired (``mark_variance_swap`` unchanged, CAP_REASON).
"""
from __future__ import annotations

import cmath
import math
import numbers
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate
from scipy.integrate import IntegrationWarning
from scipy.special import gammaln

from .._util.arrays import _short, all_scalar, as_real_array, to_output
from ..core.result import validate_measure
from .conventions import VAR_POINTS_PER_UNIT, VOL_POINTS_PER_UNIT, _freeze

__all__ = [
    "BASIS", "TAYLOR_UNRELIABLE_SD_OVER_MEAN",
    "cir_laplace", "integrated_variance_moments", "IVMoments",
    "vol_swap_strike", "VolSwapStrike", "brockhaus_long", "BrockhausLong",
    "discrete_monitoring_ratio", "capped_variance_expectation", "CappedVariance",
]

#: the strike basis: continuous calendar quadratic variation per ACT/365F year (VC3)
BASIS = "continuous_qv_act365f"
#: sd(X)/E(X) at or above which the Brockhaus-Long Taylor strike is flagged unreliable (VS-08)
TAYLOR_UNRELIABLE_SD_OVER_MEAN = 0.5

_MEASURE = "Q-model:heston"
_SERIES_CUTOFF = 1e-8               # |x| below which log1p(x)/x uses 1 - x/2 + x^2/3
_MOMENT_SERIES_X = 0.5              # kappa T at or below which G_v, G_theta use their Taylor series
_MOMENT_SERIES_TERMS = 40
#: VC2 quad settings on both pieces of the u-form split at u = 1
_VC2_QUAD: Mapping[str, float] = MappingProxyType({"epsabs": 1e-14, "epsrel": 1e-12, "limit": 200})
_U_SPLIT = 1.0
#: Bromwich panels (multiples of 1/cap) and quad settings (contract VC6; oracle-validated)
_CAP_PANELS = (0.0, 1.0, 10.0, 10.0 ** 2)   # panel edges 0, 1/c, 10/c, 100/c
_CAP_QUAD: Mapping[str, float] = MappingProxyType({"epsabs": 1e-15, "epsrel": 1e-12, "limit": 800})
_CAP_TAIL: Mapping[str, float] = MappingProxyType({"epsabs": 1e-15, "limlst": 200, "limit": 800})
_DEFAULT_CONTOUR_TIMES_CAP = 2.0
_CAP_VALIDATED_MULTIPLE = 25.0
#: ln[Gamma(z + 1/2)/(Gamma(z) sqrt(z))] = -1/(8z) + 1/(192z^3) - 1/(640z^5) + 17/(14336z^7) - ...
#: (Stirling with Bernoulli polynomials: coefficient (2^-n - 2) B_{n+1} / (n(n+1)), n odd)
_CHI_SERIES = (1.0 / 8.0, 1.0 / 192.0, 1.0 / 640.0, 17.0 / 14336.0)
_CHI_SERIES_FROM = 64.0             # N at or above which the series replaces the gammaln difference

_VOL = "vol pts (100 x decimal annualized volatility)"
_VAR_DEC = "decimal annualized variance (X = (1/T) int v dt, continuous QV per ACT/365F year)"
_VAR_DEC2 = "decimal annualized variance squared"
_UNITS_MOMENTS = MappingProxyType({
    "mean_int_v": "decimal variance x years (E int_0^T v dt)",
    "var_int_v": "(decimal variance x years)^2 (Var int_0^T v dt)",
    "e_x": _VAR_DEC,
    "var_x": _VAR_DEC2,
})
_UNITS_STRIKE = MappingProxyType({
    "k_vol": _VOL + "; exact 100 E sqrt(X)",
    "k_var": _VOL + "; 100 sqrt(E X)",
    "convexity": _VOL + "; k_var - k_vol",
    "e_sqrt_x": "decimal annualized volatility (E sqrt(X))",
    "e_x": _VAR_DEC,
    "var_x": _VAR_DEC2,
    "sd_over_mean": "dimensionless sd(X)/E(X)",
    "brockhaus_long": _VOL + "; Brockhaus-Long [H] comparison, never the reported strike",
})
_UNITS_BL = MappingProxyType({
    "k_vol": _VOL,
    "adjustment": _VOL + "; Var(sigma_R^2)/(8 K_var^3)",
    "sd_over_mean": "dimensionless sd(sigma_R^2)/E(sigma_R^2) = sqrt(Var)/K_var^2",
})
_UNITS_CAP = MappingProxyType({
    "cap": "decimal annualized variance (cap level c on X)",
    "e_min": "decimal annualized variance (E min(X, c))",
    "cap_value": "decimal annualized variance (E[(X - c)+] = E X - E min(X, c))",
    "cap_value_var_pts": "var pts (1e4 x cap_value)",
    "e_x": _VAR_DEC,
    "contour": "per unit of decimal variance (Bromwich abscissa a of z = a + iu)",
})


# --------------------------------------------------------------------------------------------- #
# result types
# --------------------------------------------------------------------------------------------- #
def _floats(obj: Any, names: tuple[str, ...]) -> None:
    for n in names:
        object.__setattr__(obj, n, float(getattr(obj, n)))


@dataclass(frozen=True, kw_only=True, eq=False)
class IVMoments:
    """Mean and variance of int_0^T v dt and of X = int v / T under the Heston Q law (see module docstring)."""

    mean_int_v: float
    var_int_v: float
    e_x: float
    var_x: float
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS_MOMENTS)

    def __post_init__(self) -> None:
        validate_measure(self.measure)
        _floats(self, ("mean_int_v", "var_int_v", "e_x", "var_x"))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))


@dataclass(frozen=True, kw_only=True, eq=False)
class VolSwapStrike:
    """Exact vol-swap strike (vol pts) with K_var, the convexity gap, X moments and the [H] comparison."""

    k_vol: float
    k_var: float
    convexity: float
    e_sqrt_x: float
    e_x: float
    var_x: float
    sd_over_mean: float
    brockhaus_long: float
    taylor_unreliable: bool
    basis: str = BASIS
    model_dependent: bool = True
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS_STRIKE)
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        validate_measure(self.measure)
        _floats(self, ("k_vol", "k_var", "convexity", "e_sqrt_x", "e_x", "var_x", "sd_over_mean",
                       "brockhaus_long"))
        object.__setattr__(self, "taylor_unreliable", bool(self.taylor_unreliable))
        object.__setattr__(self, "model_dependent", bool(self.model_dependent))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


@dataclass(frozen=True, kw_only=True, eq=False)
class BrockhausLong:
    """Brockhaus-Long Taylor strike [H] (vol pts); ``measures`` maps fields to their input labels."""

    k_vol: float
    adjustment: float
    sd_over_mean: float
    taylor_unreliable: bool
    model_dependent: bool = True
    tag: str = "[H]"
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS_BL)

    def __post_init__(self) -> None:
        _floats(self, ("k_vol", "adjustment", "sd_over_mean"))
        object.__setattr__(self, "taylor_unreliable", bool(self.taylor_unreliable))
        object.__setattr__(self, "model_dependent", bool(self.model_dependent))
        meas = {}
        for k, labels in dict(self.measures).items():
            meas[k] = tuple(validate_measure(x) for x in labels)
        object.__setattr__(self, "measures", MappingProxyType(meas))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))


@dataclass(frozen=True, kw_only=True, eq=False)
class CappedVariance:
    """E min(X, c) and the cap value E[(X - c)+] under the Heston Q law (decimal variance; see module)."""

    cap: float
    e_min: float
    cap_value: float
    cap_value_var_pts: float
    e_x: float
    contour: float
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS_CAP)
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        validate_measure(self.measure)
        _floats(self, ("cap", "e_min", "cap_value", "cap_value_var_pts", "e_x", "contour"))
        object.__setattr__(self, "units", MappingProxyType(dict(self.units)))
        object.__setattr__(self, "diagnostics", _freeze(dict(self.diagnostics)))


# --------------------------------------------------------------------------------------------- #
# validation
# --------------------------------------------------------------------------------------------- #
def _scalar(x: Any, name: str) -> float:
    """A finite real scalar (bool, None, strings, arrays, NaN and +-inf raise naming ``name``)."""
    if x is None:
        raise ValueError(f"{name} is required (a finite real number), got None")
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, numbers.Real):
        raise ValueError(f"{name} must be a real scalar, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (NaN and +-inf are refused), got {v!r}")
    return v


def _law(kappa: Any, theta: Any, xi: Any, v0: Any, T: Any) -> tuple[float, float, float, float, float]:
    k = _scalar(kappa, "kappa")
    th = _scalar(theta, "theta")
    x = _scalar(xi, "xi")
    v = _scalar(v0, "v0")
    t = _scalar(T, "T")
    if k <= 0.0:
        raise ValueError(f"kappa must be > 0, got {k!r}")
    if th <= 0.0:
        raise ValueError(f"theta must be > 0, got {th!r}")
    if x < 0.0:
        raise ValueError(f"xi must be >= 0, got {x!r}")
    if v < 0.0:
        raise ValueError(f"v0 must be >= 0, got {v!r}")
    if t <= 0.0:
        raise ValueError(f"T must be > 0, got {t!r}")
    return k, th, x, v, t


def _resolve(params: Any, kappa: Any, theta: Any, xi: Any, v0: Any, rho: Any) -> tuple[dict, str, Any]:
    """Exactly one of ``params`` or the scalar keywords (VC1); returns (law kwargs, source, rho)."""
    if params is not None:
        given = [n for n, v in (("kappa", kappa), ("theta", theta), ("xi", xi), ("v0", v0), ("rho", rho))
                 if v is not None]
        if given:
            raise ValueError(f"params excludes the scalar keywords; got params together with {given}")
        measure = getattr(params, "measure", None)
        if measure is not None and not (isinstance(measure, str) and measure.startswith("Q")):
            raise ValueError(f"params must carry Q parameters (outputs are labelled {_MEASURE!r}); got a "
                             f"params object with measure {measure!r}")
        missing = [n for n in ("kappa", "theta", "xi", "v0") if not hasattr(params, n)]
        if missing:
            raise ValueError(f"params must have the attributes kappa, theta, xi, v0; missing {missing}")
        law = {n: getattr(params, n) for n in ("kappa", "theta", "xi", "v0")}
        return law, "params", _rho(getattr(params, "rho", None), "params.rho")
    law = {"kappa": kappa, "theta": theta, "xi": xi, "v0": v0}
    return law, "scalars", _rho(rho, "rho")


def _rho(rho: Any, name: str) -> float | None:
    """The ignored correlation (VC1): None, or a finite real in [-1, 1] on both routes (ValueError naming
    ``name``)."""
    if rho is None:
        return None
    rho_v = _scalar(rho, name)
    if not -1.0 <= rho_v <= 1.0:
        raise ValueError(f"{name} must be in [-1, 1], got {rho_v!r}")
    return rho_v


# --------------------------------------------------------------------------------------------- #
# the transform
# --------------------------------------------------------------------------------------------- #
def _l1p_over(x: float) -> float:
    return 1.0 - x / 2.0 + x * x / 3.0 if abs(x) < _SERIES_CUTOFF else math.log1p(x) / x


def _l1p_over_c(z: complex) -> complex:
    """log1p(z)/z for complex z, with an accurate real part of log(1 + z)."""
    if abs(z) < _SERIES_CUTOFF:
        return 1.0 - z / 2.0 + z * z / 3.0
    x, y = z.real, z.imag
    re = 0.5 * math.log1p(2.0 * x + x * x + y * y)
    im = math.atan2(y, 1.0 + x)
    return complex(re, im) / z


def _ln_l_real(s: float, k: float, th: float, xi: float, v0: float, T: float) -> float:
    """ln L(s) for one real s >= 0 (scalar math; the quadrature kernel)."""
    if s == 0.0:
        return 0.0
    gam = math.sqrt(k * k + 2.0 * xi * xi * s)
    gp = gam + k
    e = math.exp(-gam * T)
    one_e = -math.expm1(-gam * T)
    g = 2.0 * xi * xi * s / (gp * gp)
    ge = g * e
    B = 2.0 * s * one_e / (gp * (1.0 + ge))
    t1 = _l1p_over(g) * 2.0 * s / (gp * gp)
    t2 = _l1p_over(ge) * 2.0 * s * e / (gp * gp)
    return 2.0 * k * th * (t1 - t2 - s * T / gp) - B * v0


def _ln_l_complex(s: complex, k: float, th: float, xi: float, v0: float, T: float) -> complex:
    """ln L(s) for one complex s with Re s > 0 (the Bromwich kernel)."""
    gam = cmath.sqrt(k * k + 2.0 * xi * xi * s)
    gp = gam + k
    e = cmath.exp(-gam * T)
    g = 2.0 * xi * xi * s / (gp * gp)
    ge = g * e
    B = 2.0 * s * (1.0 - e) / (gp * (1.0 + ge))
    t1 = _l1p_over_c(g) * 2.0 * s / (gp * gp)
    t2 = _l1p_over_c(ge) * 2.0 * s * e / (gp * gp)
    return 2.0 * k * th * (t1 - t2 - s * T / gp) - B * v0


def _ln_l_array(s: np.ndarray, k: float, th: float, xi: float, v0: float, T: float) -> np.ndarray:
    """Vectorized ln L(s) for real s >= 0 (NaN propagates; s = 0 gives 0 exactly)."""
    with np.errstate(all="ignore"):
        zero = s == 0.0
        ss = np.where(zero, 1.0, s)
        gam = np.sqrt(k * k + 2.0 * xi * xi * ss)
        gp = gam + k
        e = np.exp(-gam * T)
        one_e = -np.expm1(-gam * T)
        g = 2.0 * xi * xi * ss / (gp * gp)
        ge = g * e

        def l1p(x):
            small = np.abs(x) < _SERIES_CUTOFF
            safe = np.where(small, 1.0, x)
            return np.where(small, 1.0 - x / 2.0 + x * x / 3.0, np.log1p(safe) / safe)

        B = 2.0 * ss * one_e / (gp * (1.0 + ge))
        t1 = l1p(g) * 2.0 * ss / (gp * gp)
        t2 = l1p(ge) * 2.0 * ss * e / (gp * gp)
        out = 2.0 * k * th * (t1 - t2 - ss * T / gp) - B * v0
        # a huge s makes B * v0 or the bracket -inf: L underflows to 0, never NaN
        out = np.where(np.isnan(out) & ~np.isnan(s), -np.inf, out)
    return np.where(zero, 0.0, out)


def cir_laplace(s, *, kappa, theta, xi, v0, T):
    """L(s) = E^Q[exp(-s int_0^T v_t dt)] for the CIR variance (VC2, cancellation-free); R1 over s.

    ``s`` real >= 0 (any shape; NaN propagates per cell; +-inf and negative values raise naming s);
    parameters are finite scalars (kappa, theta, T > 0; xi, v0 >= 0). ``cir_laplace(0.0, ...) == 1.0``
    exactly. See the module docstring for the equations.
    """
    k, th, x, v, t = _law(kappa, theta, xi, v0, T)
    if s is None:
        raise ValueError("s must be real-numeric, got None")
    a = as_real_array(s, "s")
    if np.isinf(a).any():
        raise ValueError(f"s must not contain +-inf, got {_short(s)}")
    if (a < 0.0).any():
        raise ValueError(f"s must be >= 0 (the transform is evaluated on the real half-line), got {_short(s)}")
    with np.errstate(all="ignore"):
        out = np.exp(_ln_l_array(a, k, th, x, v, t))
    return to_output(out, all_scalar(s), shape=a.shape)


# --------------------------------------------------------------------------------------------- #
# moments
# --------------------------------------------------------------------------------------------- #
def _g_series(x: float) -> tuple[float, float]:
    """(G_v(x), G_theta(x)) by their Taylor series (x small)."""
    gv = gth = 0.0
    term = 1.0                                   # x^m / m!
    for m in range(1, _MOMENT_SERIES_TERMS + 1):
        term *= x / m
        sign = -1.0 if m % 2 else 1.0
        gv += sign * (m - 2.0 ** (m - 1)) * term
        if m >= 2:                               # the G_theta coefficient formula holds from m = 2
            gth += sign * (2.0 ** (m - 2) - m + 1.0) * term
    return gv, gth


def _moments(k: float, th: float, xi: float, v0: float, T: float) -> tuple[float, float]:
    x = k * T
    one_e = -math.expm1(-x)
    mean = th * T + (v0 - th) * one_e / k
    if xi == 0.0:
        return mean, 0.0
    if x <= _MOMENT_SERIES_X:
        gv, gth = _g_series(x)
    else:
        e = math.exp(-x)
        gv = one_e - x * e - 0.5 * one_e * one_e
        gth = 0.5 * (x - one_e) - one_e + x * e + 0.25 * one_e * one_e
    var = 2.0 * xi * xi / (k * k * k) * (v0 * gv + th * gth)
    return mean, max(var, 0.0)


def integrated_variance_moments(*, kappa, theta, xi, v0, T) -> IVMoments:
    """E and Var of int_0^T v dt and of X = int v / T (closed forms; see module docstring). [R-exact]"""
    k, th, x, v, t = _law(kappa, theta, xi, v0, T)
    m, var = _moments(k, th, x, v, t)
    return IVMoments(mean_int_v=m, var_int_v=var, e_x=m / t, var_x=var / (t * t))


# --------------------------------------------------------------------------------------------- #
# quadrature helper
# --------------------------------------------------------------------------------------------- #
def _quad(f, a, b, messages: list, errors: list, **kw) -> float:
    with np.errstate(all="ignore"), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        val, err = integrate.quad(f, a, b, **kw)[:2]
    for w in caught:
        if issubclass(w.category, IntegrationWarning):
            messages.append(str(w.message))
        else:
            messages.append(f"{w.category.__name__}: {w.message}")
    errors.append(float(err))
    return float(val)


def _feller(k: float, th: float, xi: float) -> dict:
    margin = 2.0 * k * th - xi * xi
    return {"feller_margin": margin, "feller_satisfied": bool(margin >= 0.0)}


# --------------------------------------------------------------------------------------------- #
# exact vol-swap strike
# --------------------------------------------------------------------------------------------- #
def vol_swap_strike(T, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None) -> VolSwapStrike:
    """Exact volatility-swap strike K_vol = 100 E^Q sqrt(X) under the Heston variance law [M].

    Exactly one of ``params`` (duck-typed: kappa, theta, xi, v0[, rho]; a non-Q ``measure`` raises naming
    params) or the scalar keywords; ``rho`` is ignored (VC1). Returns K_vol, K_var = 100 sqrt(E X), the
    convexity gap, the X moments and the Brockhaus-Long [H] comparison; continuous QV per ACT/365F year
    (``basis``). xi = 0 gives K_vol = K_var exactly; an IntegrationWarning gives NaN plus a diagnostic.
    """
    law, source, rho_v = _resolve(params, kappa, theta, xi, v0, rho)
    k, th, x, v, t = _law(law["kappa"], law["theta"], law["xi"], law["v0"], T)
    m, var = _moments(k, th, x, v, t)
    e_x, var_x = m / t, var / (t * t)
    k_var = math.sqrt(e_x) * VOL_POINTS_PER_UNIT
    bl = brockhaus_long(k_var, var_x * VAR_POINTS_PER_UNIT ** 2)
    diag: dict[str, Any] = {
        "tag": "[M]", "brockhaus_long_tag": "[H]", "method": "cir_laplace_u_form",
        "params_source": source, "rho_ignored": rho_v,
        "parameters": {"kappa": k, "theta": th, "xi": x, "v0": v, "T": t},
        **_feller(k, th, x),
    }
    if x == 0.0:
        e_sqrt_x = math.sqrt(e_x)
        k_vol = k_var
        diag.update(quadrature=False, status="ok", integration_warnings=[], quad_error_estimates=[])
    else:
        def f(u: float) -> float:
            if u == 0.0:
                return e_x
            return -math.expm1(_ln_l_real(u * u / t, k, th, x, v, t)) / (u * u)

        messages: list = []
        errors: list = []
        total = (_quad(f, 0.0, _U_SPLIT, messages, errors, **_VC2_QUAD)
                 + _quad(f, _U_SPLIT, np.inf, messages, errors, **_VC2_QUAD))
        diag.update(quadrature=True, quad_settings=dict(_VC2_QUAD), u_split=_U_SPLIT,
                    quad_error_estimates=errors, integration_warnings=messages)
        if messages or not math.isfinite(total):
            e_sqrt_x = math.nan
            diag.update(status="integration_warning",
                        reason="quad reported an IntegrationWarning (or a non-finite value) on the E sqrt(X) "
                               "integral; the strike is NaN rather than an unverified number")
        else:
            e_sqrt_x = total / math.sqrt(math.pi)
            diag.update(status="ok")
        k_vol = e_sqrt_x * VOL_POINTS_PER_UNIT
    sd_over_mean = math.sqrt(var_x) / e_x
    return VolSwapStrike(
        k_vol=k_vol, k_var=k_var, convexity=(0.0 if x == 0.0 else k_var - k_vol), e_sqrt_x=e_sqrt_x,
        e_x=e_x, var_x=var_x, sd_over_mean=sd_over_mean, brockhaus_long=bl.k_vol,
        taylor_unreliable=bl.taylor_unreliable, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Brockhaus-Long
# --------------------------------------------------------------------------------------------- #
def brockhaus_long(k_var, var_sigma2, *, k_var_measure=_MEASURE, var_measure=_MEASURE) -> BrockhausLong:
    """Brockhaus-Long Taylor strike [H]: K_vol ~ K_var - Var(sigma_R^2)/(8 K_var^3).

    ``k_var`` in vol pts (finite > 0), ``var_sigma2`` = Var(sigma_R^2) in var pts^2 (finite >= 0; any
    variance, e.g. the exact CIR one or 2 sigma^4/N for discrete sampling). ``taylor_unreliable`` when
    sd/mean = sqrt(Var)/K_var^2 >= 0.5 (VS-08). Model-dependent; never the default strike route (VC4).
    """
    kv = _scalar(k_var, "k_var")
    if kv <= 0.0:
        raise ValueError(f"k_var must be > 0 (vol pts), got {kv!r}")
    var = _scalar(var_sigma2, "var_sigma2")
    if var < 0.0:
        raise ValueError(f"var_sigma2 must be >= 0 (var pts^2), got {var!r}")
    labels = []
    for lab, name in ((k_var_measure, "k_var_measure"), (var_measure, "var_measure")):
        try:
            validate_measure(lab)
        except ValueError as exc:
            raise ValueError(f"{name}: {exc}") from None
        if lab not in labels:
            labels.append(lab)
    lab_t = tuple(labels)
    adj = var / (8.0 * kv ** 3)
    sd = math.sqrt(var) / (kv * kv)
    return BrockhausLong(k_vol=kv - adj, adjustment=adj, sd_over_mean=sd,
                         taylor_unreliable=sd >= TAYLOR_UNRELIABLE_SD_OVER_MEAN,
                         measures={"k_vol": lab_t, "adjustment": lab_t, "sd_over_mean": lab_t})


# --------------------------------------------------------------------------------------------- #
# discrete-monitoring chi floor
# --------------------------------------------------------------------------------------------- #
def discrete_monitoring_ratio(n_obs):
    """sqrt(2/N) Gamma((N+1)/2)/Gamma(N/2) = E sqrt(sum r^2/T)/sigma for N iid returns (VS-24) [X]; R1.

    ``n_obs``: integers >= 1 (integer-valued floats accepted; NaN propagates per cell; +-inf, bools,
    non-integers and values < 1 raise naming n_obs).
    """
    if n_obs is None:
        raise ValueError("n_obs must be a positive integer, got None")
    a = as_real_array(n_obs, "n_obs")
    if np.isinf(a).any():
        raise ValueError(f"n_obs must not contain +-inf, got {_short(n_obs)}")
    fin = a[~np.isnan(a)]
    if (fin < 1.0).any() or (fin != np.floor(fin)).any():
        raise ValueError(f"n_obs must hold integers >= 1, got {_short(n_obs)}")
    with np.errstate(all="ignore"):
        direct = np.exp(0.5 * np.log(2.0 / a) + gammaln((a + 1.0) / 2.0) - gammaln(a / 2.0))
        z = a / 2.0
        w = 1.0 / (z * z)
        series = np.exp((-_CHI_SERIES[0] + w * (_CHI_SERIES[1] + w * (-_CHI_SERIES[2] + w * _CHI_SERIES[3])))
                        / z)
        out = np.where(a >= _CHI_SERIES_FROM, series, direct)
    return to_output(out, all_scalar(n_obs), shape=a.shape)


# --------------------------------------------------------------------------------------------- #
# capped variance (Bromwich)
# --------------------------------------------------------------------------------------------- #
def capped_variance_expectation(T, cap, *, params=None, kappa=None, theta=None, xi=None, v0=None, rho=None,
                                contour=None) -> CappedVariance:
    """E min(X, c) and the cap value E[(X - c)+] under the Heston variance law by Bromwich inversion [X].

    ``cap`` c: decimal annualized variance (finite > 0); ``contour`` a > 0 (default 2/c). Parameter routing
    and the Q-measure rule as ``vol_swap_strike``. An IntegrationWarning gives NaN plus a diagnostic.
    Validated for c <= 25 E X (diagnostics["cap_over_e_x"] records the ratio).
    """
    law, source, rho_v = _resolve(params, kappa, theta, xi, v0, rho)
    k, th, x, v, t = _law(law["kappa"], law["theta"], law["xi"], law["v0"], T)
    c = _scalar(cap, "cap")
    if c <= 0.0:
        raise ValueError(f"cap must be > 0 (decimal variance), got {c!r}")
    if contour is None:
        a = _DEFAULT_CONTOUR_TIMES_CAP / c
    else:
        a = _scalar(contour, "contour")
        if a <= 0.0:
            raise ValueError(f"contour must be > 0, got {a!r}")
    m, _ = _moments(k, th, x, v, t)
    e_x = m / t
    diag: dict[str, Any] = {
        "tag": "[X]", "method": "bromwich", "params_source": source, "rho_ignored": rho_v,
        "parameters": {"kappa": k, "theta": th, "xi": x, "v0": v, "T": t},
        "cap_over_e_x": c / e_x, "within_validated_range": bool(c <= _CAP_VALIDATED_MULTIPLE * e_x),
        **_feller(k, th, x),
    }
    if x == 0.0:
        e_min = min(e_x, c)
        diag.update(quadrature=False, status="ok", integration_warnings=[], quad_error_estimates=[])
    else:
        def h(u: float) -> complex:
            z = complex(a, u)
            return cmath.exp(_ln_l_complex(z / t, k, th, x, v, t) + a * c) / (z * z)

        def f(u: float) -> float:
            return (h(u) * complex(math.cos(u * c), math.sin(u * c))).real

        messages: list = []
        errors: list = []
        edges = [p / c for p in _CAP_PANELS]
        val = 0.0
        for lo, hi in zip(edges[:-1], edges[1:]):
            val += _quad(f, lo, hi, messages, errors, **_CAP_QUAD)
        val += _quad(lambda u: h(u).real, edges[-1], np.inf, messages, errors, weight="cos", wvar=c,
                     **_CAP_TAIL)
        val -= _quad(lambda u: h(u).imag, edges[-1], np.inf, messages, errors, weight="sin", wvar=c,
                     **_CAP_TAIL)
        put = val / math.pi
        diag.update(quadrature=True, quad_error_estimates=errors, integration_warnings=messages)
        if messages or not math.isfinite(put):
            e_min = math.nan
            diag.update(status="integration_warning",
                        reason="quad reported an IntegrationWarning (or a non-finite value) on the Bromwich "
                               "integral; the capped expectation is NaN rather than an unverified number")
        else:
            e_min = c - put
            diag.update(status="ok")
    cap_value = e_x - e_min
    return CappedVariance(cap=c, e_min=e_min, cap_value=cap_value,
                          cap_value_var_pts=cap_value * VAR_POINTS_PER_UNIT, e_x=e_x, contour=a,
                          diagnostics=diag)
