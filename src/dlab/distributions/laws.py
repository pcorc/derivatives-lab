"""Standardized laws Z (E Z = 0, Var Z = 1) shared by the law pricer (Track D) and the GARCH innovations
(Track V), and the log-density kernels of the QMLE.

Purpose
    One source of truth for the shape laws (spec §7 P7): densities, distribution functions, quantiles,
    seeded samplers, moment generating functions and the moments the volatility models need, E|Z| (EGARCH)
    and κ⁻ = E[Z²·1(Z < 0)] (the GJR persistence moment, ERRATA GV-07). A law is a *specification*: it
    carries no measure label and no horizon of its own (contract §0.5 label table: laws are "none, units
    only"); the pricer that uses it labels its prices "Q-model:law:<name>".

    Gate G3a content (contract §4, wave 1a; consumed by ``volforecast.innovations``):

    * ``StandardizedLaw``: the protocol (contract §4.1), ``runtime_checkable``;
    * ``Normal``: the standard normal shape, M_Z(u) = e^{u²/2};
    * ``StudentT(nu=ν)``: the unit-variance Student t, ν > 2. **Innovation-only**: M_Z(u) = +∞ for every
      u ≠ 0, so the law pricer refuses it (contract DL1, DL5; spec §3.8 admissibility table);
    * ``std_normal_logpdf(z)``, ``std_t_logpdf(z, nu)``: R1 kernels for the QMLE (spec claim M9);
    * ``InadmissibleLawError(ValueError)``: the typed refusal the law pricer raises (contract DL5).

    The truncated t, Laplace, the Poisson-normal mixture and the Cauchy demo arrive at gate G3.

Equations
    Normal:  ln φ(z) = −½z² − ½ln(2π);  Φ, Φ⁻¹ = ``scipy.special.ndtr`` / ``ndtri``;  M(u) = e^{u²/2};
        E|Z| = √(2/π);  P(Z<0) = κ⁻ = ½;  skewness 0, excess kurtosis 0.
    Standardized t (Z = T_ν·√((ν−2)/ν), T_ν the raw t; spec §3.9 M9, verified in ERRATA "claims verified
    correct"):
        ln f(z) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − (ν+1)/2·ln(1 + z²/(ν−2))
                = −ln B(ν/2, ½) − ½ln(ν−2) − (ν+1)/2·ln(1 + z²/(ν−2)),
        using lnΓ((ν+1)/2) − lnΓ(ν/2) = ½ln π − ln B(ν/2, ½). The B form (``scipy.special.betaln``) is the
        same number without the catastrophic cancellation of the Γ difference at large ν (spec form error
        1.0e-8 at ν 1e8, 1.9e-4 at ν 1e12; B form exact to rounding). ln(1 + r²) with r = |z|/√(ν−2) is
        evaluated as 2 ln r + log1p(r⁻²) for r > 1, so ln f stays finite (≈ −(ν+1)·ln|z|) beyond the
        overflow of z².
        E|Z| = 2√(ν−2)·Γ((ν+1)/2)/((ν−1)Γ(ν/2)√π) = 2√(ν−2)/((ν−1)·B(ν/2, ½))  (M9);
        P(Z<0) = κ⁻ = ½ (symmetric, unit variance);  skewness 0 (ν > 3; undefined, NaN, for ν ≤ 3);
        excess kurtosis 6/(ν − 4) (ν > 4; +∞ for ν ≤ 4);  M(0) = 1, M(u ≠ 0) = +∞.
        cdf: P(T_ν ≤ −|t|) = ½·I_x(ν/2, ½), x = ν/(ν + t²) (``scipy.special.betainc``; accurate to ≈ 1e-13
        relative down to 1e-300 on scipy 1.11 and 1.18), the upper half by symmetry; sf(z) = cdf(−z).
        ppf: solved for |t| in ln|t| by a safeguarded Newton iteration on ln P(T ≤ −|t|) = ln p (p < ¼) or
        on ln P(0 < T < |t|) = ln(½ − p) (p ≥ ¼, where ½ − p is exact), bracketed by |z_p| ≤ |t_p| (Jensen:
        Φ(−c√V) is convex in V, the t being a normal scale mixture with E V = 1), by P(0 < T < t) ≤ f(0)·t,
        and by the Pareto bound P(T ≤ −t) ≤ c₀ν^{(ν−1)/2} t^{−ν}; bisection replaces any step that leaves the
        bracket, and the last Newton steps are taken on |t| itself (relative precision of the root ≈ 1e-16).
        ``scipy.special.stdtrit`` / ``scipy.stats.t.ppf`` are not used: they fail in the far tail on scipy
        1.18 (+inf at u = 0) and are inaccurate nearly everywhere on scipy 1.11; ``betaincinv`` fails for
        ν ≥ 100 on scipy 1.11 (B3 probes, scratchpad/b3/probe_g3a*.py).
    Samplers (contract §4.1, normative): Normal ``Generator.standard_normal``; StudentT
        ``Generator.standard_t(ν)·√((ν−2)/ν)``. Seeds per owner decision R3 (``dlab._util.rng.make_rng``).

Units
    Z is dimensionless (a standardized shock); every moment is a pure number. The kernels return natural
    logarithms of densities per unit of z.

Input policy
    Law parameters: a finite real scalar (bools, None, text, arrays, NaN and ±inf raise ValueError naming the
    argument); ν > 2. Law methods follow R1 (scalars give Python floats; any ndim ≥ 1 gives arrays of that
    shape; (1,) stays (1,)); NaN propagates cell by cell. Named D-inf exemptions (contract §0.2): pdf /
    logpdf / cdf / sf accept x = ±inf and return the exact limits; ppf accepts u ∈ {0, 1} (the support ends)
    and raises for u outside [0, 1]. mgf / log_mgf and the two kernels raise for ±inf (D-inf); the kernels
    raise for ν ≤ 2 naming ``nu``.

Tags
    [M] laws (Normal, StudentT and their methods); [R-exact] std-t log density / log-likelihood (M9).

Sources: Phase 6 interface contract §0.1 (R1, R3), §0.2 (D-inf exemptions), §0.3 DL1, DL2, DL5, §0.5, §4.1,
§4.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8 (admissibility table), §3.9 (std-t loglik, E|z|), §5.2,
§5.3, §7 P7; specs/COMPONENT_CATALOG.md GV.C13; ERRATA GV-07 (κ⁻ = E[z²·1(z<0)], not P(z<0)), M9 (claim
verified correct).

Limitations
    ``StudentT`` is innovation-only (no finite MGF); its skewness is NaN for ν ≤ 3 and its excess kurtosis
    +∞ for ν ≤ 4 (the moments do not exist). Far-tail probabilities below the normal range (≈ 2.2e-308) are
    denormal and carry fewer significant digits. ppf(cdf(x)) for x ≫ 0 is limited by the rounding of cdf(x)
    near 1 (any implementation; use sf for the upper tail: ppf(sf(x)) = −x). Laws are frozen value types
    (eq / hash on their parameters); ``params`` is a read-only mapping. The samplers use numpy's
    ``default_rng`` streams, reproducible across platforms but tied to numpy's bit generator.
"""
from __future__ import annotations

import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, ClassVar, Protocol, runtime_checkable

import numpy as np
from scipy import special

from .._util.arrays import all_scalar, as_float_array, to_output
from .._util.rng import DEFAULT_SEED, make_rng

__all__ = [
    "StandardizedLaw",
    "Normal",
    "StudentT",
    "std_normal_logpdf",
    "std_t_logpdf",
    "InadmissibleLawError",
]

_LN_2PI = math.log(2.0 * math.pi)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_EMPTY: Mapping[str, float] = MappingProxyType({})
#: largest number of safeguarded Newton / bisection iterations of the t quantile (never reached in tests)
_PPF_MAX_ITER = 200
#: convergence tolerance of the t quantile: a Newton step |Δ ln|t|| or a bracket width relative to |t| (ulps)
_PPF_TOL = 8.0 * np.finfo(float).eps
#: widening of the analytic quantile bracket in ln|t| (the bracket is never evaluated at its ends)
_PPF_BRACKET_PAD = 1e-6
#: relative probability residual accepted for a t quantile that exhausted the iteration cap (else NaN)
_PPF_ACCEPT = 1e-12


# --------------------------------------------------------------------------------------------------- #
# protocol and typed error
# --------------------------------------------------------------------------------------------------- #
@runtime_checkable
class StandardizedLaw(Protocol):
    """The shape Z only: E Z = 0, Var Z = 1 (Cauchy excepted, ``standardized=False``); no measure, no τ.

    ``name`` is a token without whitespace (normal, laplace, student_t, t_trunc, poisson_normal_mixture,
    cauchy). Methods follow R1; pdf / logpdf / cdf / sf accept x = ±inf (exact limits); ppf raises for u
    outside [0, 1] and returns the support ends at 0 and 1; mgf is +inf where M_Z(u) does not exist.
    """

    name: str
    params: Mapping[str, float]
    support: tuple[float, float]
    standardized: bool
    horizon: float | None

    def pdf(self, x): ...

    def logpdf(self, x): ...

    def cdf(self, x): ...

    def sf(self, x): ...

    def ppf(self, u): ...

    def rvs(self, size, *, seed=DEFAULT_SEED, return_info=False): ...

    def mgf(self, u): ...

    def log_mgf(self, u): ...

    def mean_abs(self) -> float: ...

    def prob_negative(self) -> float: ...

    def second_moment_negative(self) -> float: ...

    def skewness(self) -> float: ...

    def excess_kurtosis(self) -> float: ...


class InadmissibleLawError(ValueError):
    """A law cannot price: M_Z(s) is not finite in some cell (raw ``StudentT``; ``Laplace`` with s ≥ √2) or
    the law is not standardizable (``Cauchy``). Raised by the law pricer before any integration (DL5).

    Attributes: ``law`` (the law name), ``s_max`` (float: the largest s = σ√T among the offending cells, NaN
    when s plays no role), ``n_cells`` (int: the number of offending cells). A ``ValueError``.
    """

    def __init__(self, message: str | None = None, *, law: str, s_max: float, n_cells: int) -> None:
        if not isinstance(law, str) or not law or law.split() != [law]:
            raise ValueError(f"law must be a law name (a non-empty token), got {law!r}")
        if isinstance(n_cells, (bool, np.bool_)) or not isinstance(n_cells, (int, np.integer)) \
                or int(n_cells) < 0:
            raise ValueError(f"n_cells must be a non-negative int, got {n_cells!r}")
        if isinstance(s_max, (bool, np.bool_)) or not isinstance(s_max, numbers.Real):
            raise ValueError(f"s_max must be a real number (NaN allowed), got {s_max!r}")
        self.law = law
        self.s_max = float(s_max)
        self.n_cells = int(n_cells)
        if message is None:
            message = (f"law {law!r} is inadmissible for pricing: M_Z(s) is not finite (or the law is not "
                       f"standardizable) in {self.n_cells} cell(s); largest s = sigma*sqrt(T) = "
                       f"{self.s_max:.6g}")
        super().__init__(message)

    def __reduce__(self):
        return (_rebuild_inadmissible, (str(self), self.law, self.s_max, self.n_cells))


def _rebuild_inadmissible(message: str, law: str, s_max: float, n_cells: int) -> InadmissibleLawError:
    return InadmissibleLawError(message, law=law, s_max=s_max, n_cells=n_cells)


# --------------------------------------------------------------------------------------------------- #
# input helpers
# --------------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _real_array(x: Any, name: str) -> np.ndarray:
    """float64 array of a real-numeric input; bools, None, text and complex raise ValueError naming it."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be real-numeric, not a bool, got {x!r}")
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be real-numeric (a float or a rectangular array of floats), "
                         f"got {_short(x)}") from None
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must be real-numeric, not a bool array, got {_short(x)}")
    return as_float_array(raw, name)


def _finite_or_nan(a: np.ndarray, name: str) -> np.ndarray:
    """D-inf: ±inf raises naming the argument; NaN passes (it marks a missing value and propagates)."""
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite or NaN (+/-inf is not a valid input; NaN marks a missing "
                         f"value and propagates), got {_short(a if a.ndim else float(a))}")
    return a


def _probability(u: Any) -> np.ndarray:
    """ppf argument: within [0, 1] or NaN (0 and 1 give the support ends); anything else raises."""
    a = _real_array(u, "u")
    with np.errstate(invalid="ignore"):
        bad = (a < 0.0) | (a > 1.0)
    if bad.any():
        raise ValueError(f"u must be a probability in [0, 1] (NaN propagates), got "
                         f"{_short(a if a.ndim else float(a))}")
    return a


def _param(x: Any, name: str, *, gt: float, why: str) -> float:
    """A law parameter: one finite real number > ``gt`` (bool, None, text, arrays, NaN, ±inf refused)."""
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite real number > {gt:g}, not a bool, got {x!r}")
    if isinstance(x, np.ndarray):
        if x.ndim != 0 or x.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be one finite real number > {gt:g}, got {_short(x)}")
        x = x[()]
    if not isinstance(x, numbers.Real):
        raise ValueError(f"{name} must be a finite real number > {gt:g}, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v) or not v > gt:
        raise ValueError(f"{name} must be a finite real number > {gt:g} ({why}), got {v!r}")
    return v


def _size(size: Any) -> tuple[int, ...]:
    """``rvs`` size: a non-negative int or a tuple of them (bool, float, None, lists, arrays refused)."""
    def one(n: Any) -> int:
        if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)) or int(n) < 0:
            raise ValueError(f"size must be a non-negative int or a tuple of non-negative ints, got "
                             f"{_short(size)}")
        return int(n)

    if isinstance(size, tuple):
        return tuple(one(n) for n in size)
    return (one(size),)


def _bool(x: Any, name: str) -> bool:
    if not isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _draws(law: Any, size: Any, seed: Any, return_info: Any, sampler: str, draw) -> Any:
    shape = _size(size)
    want_info = _bool(return_info, "return_info")
    rng, info = make_rng(seed)
    x = np.asarray(draw(rng, shape), dtype=np.float64)
    if not want_info:
        return x
    return x, MappingProxyType({"seed": info["seed"], "seed_drawn": info["seed_drawn"],
                                "law": law.name, "sampler": sampler})


# --------------------------------------------------------------------------------------------------- #
# kernels (shared by the laws and the public R1 functions)
# --------------------------------------------------------------------------------------------------- #
def _normal_logpdf(z: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        return -0.5 * z * z - 0.5 * _LN_2PI


def _t_log_const(nu: Any) -> Any:
    """ln of the unit-variance t density at 0: −ln B(ν/2, ½) − ½ln(ν − 2) (= the M9 constant)."""
    with np.errstate(invalid="ignore"):
        return -special.betaln(0.5 * nu, 0.5) - 0.5 * np.log(nu - 2.0)


def _t_logpdf(z: np.ndarray, nu: Any) -> np.ndarray:
    """M9 log density of the unit-variance t (z, ν broadcast; ν > 2 or NaN)."""
    with np.errstate(all="ignore"):
        r = np.abs(z) / np.sqrt(nu - 2.0)
        log1p_r2 = np.where(r > 1.0, 2.0 * np.log(r) + np.log1p(1.0 / (r * r)), np.log1p(r * r))
        return _t_log_const(nu) - 0.5 * (nu + 1.0) * log1p_r2


def _t_x(t: np.ndarray, nu: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """x = ν/(ν + t²), y = t²/(ν + t²) and ln x, accurate for every |t| (no overflow of t², no 1 − x)."""
    snu = math.sqrt(nu)
    with np.errstate(all="ignore"):
        at = np.abs(t)
        big = at >= snu
        r = snu / at                         # <= 1 where big
        s = at / snu                         # < 1 where not big
        r2, s2 = r * r, s * s
        x = np.where(big, r2 / (1.0 + r2), 1.0 / (1.0 + s2))
        y = np.where(big, 1.0 / (1.0 + r2), s2 / (1.0 + s2))
        ln_x = np.where(big, 2.0 * np.log(r) - np.log1p(r2), -np.log1p(s2))
    return x, y, ln_x


def _t_cdf(z: np.ndarray, nu: float) -> np.ndarray:
    """cdf of the unit-variance t. Tail form P(T ≤ −|t|) = ½ I_x(ν/2, ½) where that mass is below ¼;
    otherwise the centre form ½ − ½ I_y(½, ν/2), y = t²/(ν + t²) (I_x near x = 1 amplifies the rounding of
    x by (1 − x)^{−½}: 3e-12 relative at ν 1000, t 0.016); the upper half by symmetry."""
    t = z / math.sqrt((nu - 2.0) / nu)
    x, y, _ = _t_x(t, nu)
    with np.errstate(invalid="ignore"):
        lower = 0.5 * special.betainc(0.5 * nu, 0.5, x)                    # P(T <= -|t|)
        centre = 0.5 * special.betainc(0.5, 0.5 * nu, y)                   # P(0 < T < |t|)
        lower = np.where(lower < 0.25, lower, 0.5 - centre)
        return np.where(t < 0.0, lower, 1.0 - lower)


def _t_abs_quantile(p: np.ndarray, nu: float, *, tail: bool) -> np.ndarray:
    """|t| of the raw t with P(T ≤ −|t|) = p, for 0 < p < ¼ (``tail``) or ¼ ≤ p < ½ (centre); 1-D ``p``.

    Safeguarded Newton in w = ln|t| on h(w) = ln P(T ≤ −e^w) − ln p (tail) or ln(½ − p) − ln P(0 < T < e^w)
    (centre); both are decreasing in w. Bracket (module docstring): Jensen / f(0)·t below, Pareto above.
    The bracket and the accepted iterate are kept in |t| itself, never re-exponentiated from w, so the
    root is resolved to a few ulps of |t| even where ln|t| is large (|t| up to ~1e160)."""
    a = 0.5 * nu
    ln_nu = math.log(nu)
    log_c_raw = -float(special.betaln(a, 0.5)) - 0.5 * ln_nu          # ln f_T(0) of the raw t
    with np.errstate(divide="ignore", invalid="ignore"):
        ln_p = np.log(p)
        q = 0.5 - p                                                        # exact for p >= 1/4
        target = ln_p if tail else np.log(q)
        lo = np.log(-special.ndtri(p))                                     # |z_p| <= |t_p|
        if not tail:
            lo = np.maximum(lo, np.log(q) - log_c_raw)                     # P(0 < T < t) <= f(0) t
        hi = (log_c_raw + 0.5 * (nu - 1.0) * ln_nu - ln_p) / nu            # Pareto tail bound
    t = np.exp(lo)                                                         # start on the lower bound
    t_lo = np.exp(lo - _PPF_BRACKET_PAD)
    t_hi = np.exp(hi + _PPF_BRACKET_PAD)

    level = p if tail else q                                               # the probability solved for

    def h_and_slope(t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Residual and d(residual)/d ln t. Far from the root the log residual (global Newton steps); within
        1e-2 of it the relative residual (P − level)/level, whose resolution is that of ``betainc`` (the log
        residual is quantized at ulp(|ln level|), 1.1e-13 at level 1e-255)."""
        x, y, ln_x = _t_x(t, nu)
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            if tail:
                prob = 0.5 * special.betainc(a, 0.5, x)                    # P(T <= -t)
                sign = 1.0
            else:
                prob = 0.5 * special.betainc(0.5, a, y)                    # P(0 < T < t)
                sign = -1.0
            ln_prob = np.log(prob)
            h_log = sign * (ln_prob - target)
            ln_ft = log_c_raw + 0.5 * (nu + 1.0) * ln_x + np.log(t)        # ln(f(t)·t)
            near = np.abs(h_log) < 1e-2
            h = np.where(near, sign * (prob - level) / level, h_log)
            slope = np.where(near, -np.exp(ln_ft - target), -np.exp(ln_ft - ln_prob))
        return h, slope

    # Bracket and accept in |t| itself (relative precision ~ eps); a step is in ln|t|. A bisection is forced
    # whenever the bracket has not halved (in ln|t|) over the last three iterations, so the iteration ends on
    # a bracket of a few ulps even where the residual is noisy at the rounding level (scipy 1.11 far tail).
    done = np.zeros(p.shape, dtype=bool)
    ref_width = np.log(t_hi) - np.log(t_lo)
    for k in range(_PPF_MAX_ITER):
        h, slope = h_and_slope(t)
        t_lo = np.where(h > 0.0, t, t_lo)
        t_hi = np.where(h < 0.0, t, t_hi)
        width = np.log(t_hi) - np.log(t_lo)
        check = k % 3 == 2
        force = check & (width > 0.5 * ref_width)
        if check:
            ref_width = width
        with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
            step = -h / slope
            t_newton = t * np.exp(step)
            small = np.isfinite(step) & (np.abs(step) <= _PPF_TOL)
            inside = np.isfinite(step) & (t_newton > t_lo) & (t_newton < t_hi)
            newton = small | (inside & ~force)
            t_new = np.where(newton, t_newton, np.exp(0.5 * (np.log(t_lo) + np.log(t_hi))))
        conv = small | (h == 0.0) | (t_hi - t_lo <= 2.0 * _PPF_TOL * t)
        t = np.where(done, t, t_new)
        done |= conv
        if done.all():
            break
    if not done.all():
        # safety net (never reached in the tests): accept only a verified root, NaN otherwise
        h, _ = h_and_slope(t)
        done |= np.abs(h) <= _PPF_ACCEPT
    return np.where(done, t, np.nan)


def _t_ppf(u: np.ndarray, nu: float) -> np.ndarray:
    """Quantile of the unit-variance t (u in [0, 1] or NaN)."""
    flat = u.ravel()
    with np.errstate(invalid="ignore"):
        p = np.minimum(flat, 1.0 - flat)                                   # 1 - u exact for u >= 1/2
        t_abs = np.full(flat.shape, np.nan)
        t_abs[p == 0.0] = np.inf
        t_abs[p == 0.5] = 0.0
        inner = (p > 0.0) & (p < 0.5)
        for tail in (True, False):
            m = inner & ((p < 0.25) if tail else (p >= 0.25))
            if m.any():
                t_abs[m] = _t_abs_quantile(p[m], nu, tail=tail)
        t = np.where(flat < 0.5, -t_abs, t_abs)
    return (math.sqrt((nu - 2.0) / nu) * t).reshape(u.shape)


# --------------------------------------------------------------------------------------------------- #
# public kernels
# --------------------------------------------------------------------------------------------------- #
def std_normal_logpdf(z: Any) -> Any:
    """ln φ(z) = −½z² − ½ln(2π) (R1; vectorized kernel for the Gaussian QMLE).

    z: standardized shocks (dimensionless); ±inf raises ValueError naming ``z`` (D-inf; the law method
    ``Normal().logpdf`` accepts ±inf); NaN propagates.
    """
    scalar = all_scalar(z)
    a = _finite_or_nan(_real_array(z, "z"), "z")
    return to_output(_normal_logpdf(a), scalar)


def std_t_logpdf(z: Any, nu: Any) -> Any:
    """Log density of the unit-variance Student t (spec M9 form), R1 over (z, ν) broadcast:

        ln f(z; ν) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − (ν+1)/2·ln(1 + z²/(ν−2)),

    evaluated as −ln B(ν/2, ½) − ½ln(ν−2) − (ν+1)/2·ln(1 + z²/(ν−2)) (no cancellation at large ν). The
    per-observation GARCH term is ``std_t_logpdf(eps / sigma, nu) − ½ ln sigma²``.

    ν > 2 (ValueError naming ``nu`` otherwise); ±inf in z or ν raises naming the argument (D-inf); NaN
    propagates cell by cell.
    """
    scalar = all_scalar(z, nu)
    za = _finite_or_nan(_real_array(z, "z"), "z")
    na = _finite_or_nan(_real_array(nu, "nu"), "nu")
    with np.errstate(invalid="ignore"):
        if (na <= 2.0).any():
            raise ValueError(f"nu must be > 2 (the unit-variance t needs a finite variance), got "
                             f"{_short(na if na.ndim else float(na))}")
    try:
        np.broadcast_shapes(za.shape, na.shape)
    except ValueError:
        raise ValueError(f"z of shape {za.shape} and nu of shape {na.shape} do not broadcast") from None
    return to_output(_t_logpdf(za, na), scalar)


# --------------------------------------------------------------------------------------------------- #
# laws
# --------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class Normal:
    """Standard normal shape Z ~ N(0, 1): M_Z(u) = e^{u²/2}; E|Z| = √(2/π); κ⁻ = P(Z<0) = ½.

    A frozen value type without parameters (``Normal() == Normal()``). Methods follow R1 (module docstring).
    """

    name: ClassVar[str] = "normal"
    support: ClassVar[tuple[float, float]] = (-math.inf, math.inf)
    standardized: ClassVar[bool] = True
    horizon: ClassVar[float | None] = None

    @property
    def params(self) -> Mapping[str, float]:
        """Read-only parameter mapping (empty)."""
        return _EMPTY

    def logpdf(self, x: Any) -> Any:
        """ln φ(x); x = ±inf gives −inf."""
        scalar = all_scalar(x)
        return to_output(_normal_logpdf(_real_array(x, "x")), scalar)

    def pdf(self, x: Any) -> Any:
        """φ(x); x = ±inf gives 0."""
        scalar = all_scalar(x)
        with np.errstate(under="ignore"):
            return to_output(np.exp(_normal_logpdf(_real_array(x, "x"))), scalar)

    def cdf(self, x: Any) -> Any:
        """Φ(x) (``scipy.special.ndtr``)."""
        scalar = all_scalar(x)
        return to_output(special.ndtr(_real_array(x, "x")), scalar)

    def sf(self, x: Any) -> Any:
        """1 − Φ(x) = Φ(−x) (accurate in the upper tail)."""
        scalar = all_scalar(x)
        return to_output(special.ndtr(-_real_array(x, "x")), scalar)

    def ppf(self, u: Any) -> Any:
        """Φ⁻¹(u) (``scipy.special.ndtri``); u ∈ {0, 1} gives ∓inf; u outside [0, 1] raises naming ``u``."""
        scalar = all_scalar(u)
        return to_output(special.ndtri(_probability(u)), scalar)

    def rvs(self, size: Any, *, seed: Any = DEFAULT_SEED, return_info: bool = False) -> Any:
        """``size`` draws by ``Generator.standard_normal`` (R3 seed; ``(samples, info)`` with
        ``return_info``; info: seed, seed_drawn, law, sampler)."""
        return _draws(self, size, seed, return_info, "standard_normal",
                      lambda rng, shape: rng.standard_normal(shape))

    def mgf(self, u: Any) -> Any:
        """M_Z(u) = e^{u²/2} (+inf beyond the float range); u = ±inf raises naming ``u``."""
        scalar = all_scalar(u)
        a = _finite_or_nan(_real_array(u, "u"), "u")
        with np.errstate(over="ignore"):
            return to_output(np.exp(0.5 * a * a), scalar)

    def log_mgf(self, u: Any) -> Any:
        """ln M_Z(u) = u²/2; u = ±inf raises naming ``u``."""
        scalar = all_scalar(u)
        a = _finite_or_nan(_real_array(u, "u"), "u")
        with np.errstate(over="ignore"):
            return to_output(0.5 * a * a, scalar)

    def mean_abs(self) -> float:
        """E|Z| = √(2/π)."""
        return _SQRT_2_OVER_PI

    def prob_negative(self) -> float:
        """P(Z < 0) = ½ (a diagnostic; GJR uses ``second_moment_negative``, ERRATA GV-07)."""
        return 0.5

    def second_moment_negative(self) -> float:
        """κ⁻ = E[Z²·1(Z < 0)] = ½ (the GJR persistence moment, ERRATA GV-07)."""
        return 0.5

    def skewness(self) -> float:
        return 0.0

    def excess_kurtosis(self) -> float:
        return 0.0


@dataclass(frozen=True, kw_only=True)
class StudentT:
    """Unit-variance Student t, Z = T_ν·√((ν−2)/ν), ν > 2 finite (keyword-only: ``StudentT(nu=5)``).

    **Innovation-only** (contract DL1): M_Z(u) = +∞ for every u ≠ 0, so ``law_price`` raises
    ``InadmissibleLawError`` for it; the truncated t is the pricing law. E|Z| (M9), κ⁻ = P(Z<0) = ½, skewness
    0 (NaN for ν ≤ 3), excess kurtosis 6/(ν − 4) (+∞ for ν ≤ 4). Methods follow R1 (module docstring).
    """

    nu: float
    name: ClassVar[str] = "student_t"
    support: ClassVar[tuple[float, float]] = (-math.inf, math.inf)
    standardized: ClassVar[bool] = True
    horizon: ClassVar[float | None] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nu", _param(self.nu, "nu", gt=2.0,
                                              why="the unit-variance t needs a finite variance"))

    @property
    def params(self) -> Mapping[str, float]:
        """Read-only parameter mapping {"nu": ν}."""
        return MappingProxyType({"nu": self.nu})

    @property
    def scale(self) -> float:
        """√((ν − 2)/ν): Z = scale·T_ν."""
        return math.sqrt((self.nu - 2.0) / self.nu)

    def logpdf(self, x: Any) -> Any:
        """M9 log density (``std_t_logpdf``); x = ±inf gives −inf."""
        scalar = all_scalar(x)
        return to_output(_t_logpdf(_real_array(x, "x"), self.nu), scalar)

    def pdf(self, x: Any) -> Any:
        scalar = all_scalar(x)
        with np.errstate(under="ignore"):
            return to_output(np.exp(_t_logpdf(_real_array(x, "x"), self.nu)), scalar)

    def cdf(self, x: Any) -> Any:
        """½·I_{ν/(ν+t²)}(ν/2, ½) below 0 (t = x/scale), the upper half by symmetry."""
        scalar = all_scalar(x)
        return to_output(_t_cdf(_real_array(x, "x"), self.nu), scalar)

    def sf(self, x: Any) -> Any:
        """P(Z > x) = cdf(−x) (symmetric; accurate in the upper tail)."""
        scalar = all_scalar(x)
        return to_output(_t_cdf(-_real_array(x, "x"), self.nu), scalar)

    def ppf(self, u: Any) -> Any:
        """Quantile by the safeguarded Newton solve of the module docstring (relative accuracy ≈ 1e-13 in
        probability down to 1e-300); u ∈ {0, 1} gives ∓inf; u outside [0, 1] raises naming ``u``."""
        scalar = all_scalar(u)
        return to_output(_t_ppf(_probability(u), self.nu), scalar)

    def rvs(self, size: Any, *, seed: Any = DEFAULT_SEED, return_info: bool = False) -> Any:
        """``size`` draws by ``Generator.standard_t(ν)·√((ν−2)/ν)`` (R3 seed; ``(samples, info)`` with
        ``return_info``)."""
        nu, sc = self.nu, self.scale
        return _draws(self, size, seed, return_info, "standard_t(nu) * sqrt((nu - 2) / nu)",
                      lambda rng, shape: rng.standard_t(nu, shape) * sc)

    def mgf(self, u: Any) -> Any:
        """M_Z(0) = 1 and M_Z(u) = +∞ for u ≠ 0 (the t has no MGF); u = ±inf raises naming ``u``."""
        scalar = all_scalar(u)
        a = _finite_or_nan(_real_array(u, "u"), "u")
        out = np.where(a == 0.0, 1.0, np.inf)
        return to_output(np.where(np.isnan(a), np.nan, out), scalar)

    def log_mgf(self, u: Any) -> Any:
        """ln M_Z(0) = 0 and +∞ for u ≠ 0; u = ±inf raises naming ``u``."""
        scalar = all_scalar(u)
        a = _finite_or_nan(_real_array(u, "u"), "u")
        out = np.where(a == 0.0, 0.0, np.inf)
        return to_output(np.where(np.isnan(a), np.nan, out), scalar)

    def mean_abs(self) -> float:
        """E|Z| = 2√(ν−2)·Γ((ν+1)/2)/((ν−1)Γ(ν/2)√π) = 2√(ν−2)/((ν−1)·B(ν/2, ½)) (spec M9)."""
        nu = self.nu
        return float(2.0 * math.sqrt(nu - 2.0) * math.exp(-float(special.betaln(0.5 * nu, 0.5))) / (nu - 1.0))

    def prob_negative(self) -> float:
        """P(Z < 0) = ½ (diagnostic)."""
        return 0.5

    def second_moment_negative(self) -> float:
        """κ⁻ = E[Z²·1(Z < 0)] = ½ (symmetric, unit variance; ERRATA GV-07)."""
        return 0.5

    def skewness(self) -> float:
        """0 for ν > 3; NaN for ν ≤ 3 (E|Z|³ = +∞: the skewness does not exist)."""
        return 0.0 if self.nu > 3.0 else math.nan

    def excess_kurtosis(self) -> float:
        """6/(ν − 4) for ν > 4; +∞ for ν ≤ 4."""
        return 6.0 / (self.nu - 4.0) if self.nu > 4.0 else math.inf
