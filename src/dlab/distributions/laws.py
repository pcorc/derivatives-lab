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

    Gate G3 content (contract §4.1, DL1, DL3, DL7):

    * ``Laplace()``: scale b = 1/√2 (unit variance), M_Z(u) = 1/(1 − u²/2) for |u| < √2 (ERRATA GV-06);
    * ``TruncatedStudentT(nu=ν, truncation_sd=c)``: the pricing t, reading B of contract DL3 (final
      support exactly ±c, default c = 10 [H]);
    * ``PoissonNormalMixture(lam, mu_j, delta, sigma_d, horizon)`` / ``.from_merton(...)``: the
      standardized Merton terminal law at its horizon (ERRATA GV-11), ``sigma_total``;
    * ``Cauchy(scale=1)``: the inadmissible demo (``standardized=False``: no mean, no variance).

Equations
    Normal:  ln φ(z) = −½z² − ½ln(2π);  Φ, Φ⁻¹ = ``scipy.special.ndtr`` / ``ndtri``;  M(u) = e^{u²/2};
        E|Z| = √(2/π);  P(Z<0) = κ⁻ = ½;  skewness 0, excess kurtosis 0.
    Standardized t (Z = T_ν·√((ν−2)/ν), T_ν the raw t; spec §3.9 M9, verified in ERRATA "claims verified
    correct"):
        ln f(z) = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ln(π(ν−2)) − (ν+1)/2·ln(1 + z²/(ν−2))
                = −ln B(ν/2, ½) − ½ln(ν−2) − (ν+1)/2·ln(1 + z²/(ν−2)),
        using lnΓ((ν+1)/2) − lnΓ(ν/2) = ½ln π − ln B(ν/2, ½). The B form (``scipy.special.betaln``) is the
        same number without the catastrophic cancellation of the Γ difference at large ν (spec form error
        1.0e-8 at ν 1e8, 1.9e-4 at ν 1e12). ``betaln`` itself is not exact to rounding for large arguments
        (absolute error up to ≈ 1e-9 for ν/2 in [1e4, 1e6] on scipy 1.11 and 1.18; R2-DIST-3), so for
        ν/2 ≥ 50 the constant uses the asymptotic series lnΓ(x + ½) − lnΓ(x) = ½ln x − 1/(8x) + 1/(192x³)
        − 1/(640x⁵) + 17/(14336x⁷), x = ν/2 (truncation ≤ 1e-18; ``_neg_log_beta_half``). ln(1 + r²) with r = |z|/√(ν−2) is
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
        and by the Pareto bound P(T ≤ −t) ≤ c₀ν^{(ν−1)/2} t^{−ν}; bisection (at the geometric mean √t_lo·√t_hi,
        formed in |t| so it resolves a bracket of a few ulps) replaces any step that leaves the bracket, the
        bracket and the iterates are kept in |t| itself (relative precision of the root ≈ 1e-16), and the
        answer is the better of the last iterate and the best evaluated point. Where ``betainc`` is quantized
        (scipy 1.11 far tail: plateaus of ≈ 8e-14 relative) this returns the double whose cdf is closest to u.
        ``scipy.special.stdtrit`` / ``scipy.stats.t.ppf`` are not used: they fail in the far tail on scipy
        1.18 (+inf at u = 0) and are inaccurate nearly everywhere on scipy 1.11; ``betaincinv`` fails for
        ν ≥ 100 on scipy 1.11 (B3 probes, scratchpad/b3/probe_g3a*.py).
    Laplace (b = 1/√2): ln f(z) = −√2|z| − ½ln 2; cdf(z) = ½e^{√2 z} (z < 0), 1 − ½e^{−√2 z} (z ≥ 0);
        ppf(u) = ln(2u)/√2 (u < ½), −ln(2(1 − u))/√2 (u ≥ ½, 1 − u exact); ln M(u) = −log1p(−β) −
        log1p(β), β = u/√2 (+∞ for |β| ≥ 1); E|Z| = b = 1/√2; excess kurtosis 3; κ⁻ = P(Z<0) = ½.
    Truncated t, reading B (contract DL3; [H] c = 10): W the unit-variance t, a the pre-truncation
        point with a/√v(a) = c, v(a) = Var(W | |W| ≤ a), Z = W/√v(a) given |W| ≤ a, support exactly ±c.
        With A = a/sc (raw-t units), x = A²/(ν + A²): kept mass P(|T| < A) = I_x(½, ν/2), cut tail mass
        P(|T| ≥ A) = I_{ν/(ν+A²)}(ν/2, ½) (no 1 − x), E[W²·1(|W| < a)] = I_x(3/2, ν/2 − 1) (sc²ν/(ν−2) =
        1), so v(a) = I_x(3/2, ν/2 − 1)/I_x(½, ν/2); a by ``scipy.optimize.brentq`` on (0, c] (ν = 4:
        the closed form a = √(c² − 3), kept mass A(A² + 6)/(A² + 4)^{3/2} with A = a√2, tail
        e²(3 − e)/2 with e = 4/(R(R + A)), R = √(4 + A²)). rescale = 1/√v(a);
        f_Z(z) = f_W(z/rescale)/(rescale·kept) on |z| ≤ c, 0 outside. E|Z| = rescale·sc·E[|T|·1(|T| < A)]
        /kept with E[|T|·1] = 2√ν(1 − (ν/(ν + A²))^{(ν−1)/2})/((ν − 1)B(½, ν/2)) (closed form);
        E Z⁴ and the MGF by composite 32-node Gauss-Legendre on fixed panels (≤ 0.5 wide; the MGF in log
        space, panels ≤ 2/|u| wide for large |u|); κ⁻ = P(Z<0) = ½. cdf = (F_W(w) − F_W(−a))/kept below 0,
        by symmetry above; ppf through the library t quantile at F_W(−a) + u·kept.
    Poisson-normal mixture (ERRATA GV-11; the Merton (1976) terminal log return over the horizon T,
        standardized): Λ = λT, s² = σ_d²T + Λ(μ_J² + δ²), p_n = Poisson(n; Λ) in log space,
        m_n = (n − Λ)μ_J/s, v_n = (σ_d²T + nδ²)/s²; f(z) = Σ p_n φ((z − m_n)/√v_n)/√v_n (log-sum-exp);
        M_Z(u) = Σ p_n e^{u m_n + u² v_n/2} over the window (log-sum-exp; the MGF of the implemented law,
        so the pricer's martingale correction is exact for it); it equals the untruncated closed form
        u²σ_d²T/(2s²) − uΛμ_J/s + Λ·expm1(uμ_J/s + u²δ²/(2s²)) while the tilted Poisson mean Λe^{a(u)},
        a(u) = uμ_J/s + u²δ²/(2s²), stays inside the window; P(Z<0) = Σ p_n Φ(−m_n/√v_n);
        κ⁻ = Σ p_n[(m_n² + v_n)Φ(−m_n/√v_n) − m_n√v_n φ(m_n/√v_n)];
        E|Z| = Σ p_n[√v_n√(2/π) e^{−m_n²/(2v_n)} + m_n(1 − 2Φ(−m_n/√v_n))];
        skewness Λ(μ_J³ + 3μ_Jδ²)/s³; excess kurtosis Λ(μ_J⁴ + 6μ_J²δ² + 3δ⁴)/s⁴; σ_total = s/√T =
        √(σ_d² + λ(μ_J² + δ²)). Poisson window as ``dlab.models.merton`` (ERRATA MS-03, MS-26): the union
        of n ∈ [max(0, ⌊L − 10√L⌋ − 20), ⌈L + 10√L⌉ + 20] for its two legs L = Λ (Q) and L = Λm,
        m = e^{μ_J + δ²/2} (the share measure at the law's own scale; excluded mass < 2e-23 under both), the
        weights renormalized to sum to 1. ppf by a safeguarded
        Newton / bisection on ln cdf (u ≤ ½) or ln sf (u > ½), bracketed by the component quantiles
        min_n / max_n (m_n + √v_n Φ⁻¹(u)).
    Cauchy(scale γ): ln f = −ln(πγ) − ln(1 + (x/γ)²); cdf = arctan(γ/|x|)/π below 0 (accurate tail);
        ppf = −γ/tan(πu) (u < ½); M(u ≠ 0) = +∞, E|Z| = κ⁻ = +∞, skewness and kurtosis NaN.
    Samplers (contract §4.1, normative): Normal ``Generator.standard_normal``; StudentT
        ``Generator.standard_t(ν)·√((ν−2)/ν)``; Laplace and the truncated t by inverse transform of
        U = (2j + 1)/2^53, j = ``Generator.integers(0, 2^52)`` (symmetric, never 0 or 1; the truncated t at
        F_W(−a) + U·kept through the library t quantile rather than ``scipy.stats.t.ppf``, which is
        inaccurate on scipy 1.11); mixture ``Generator.poisson(Λ)`` counts, then one
        ``standard_normal`` per draw; Cauchy ``Generator.standard_cauchy·γ``. Seeds per owner decision R3
        (``dlab._util.rng.make_rng``).

Units
    Z is dimensionless (a standardized shock); every moment is a pure number. The kernels return natural
    logarithms of densities per unit of z.

Input policy
    Law parameters: a finite real scalar (bools, None, text, arrays, NaN and ±inf raise ValueError naming the
    argument); ν > 2; truncation_sd > √3; λ ≥ 0, δ ≥ 0, σ_d > 0 (see Limitations), horizon > 0, μ_J any
    finite real; Cauchy scale > 0. Law methods follow R1 (scalars give Python floats; any ndim ≥ 1 gives arrays of that
    shape; (1,) stays (1,)); NaN propagates cell by cell. Named D-inf exemptions (contract §0.2): pdf /
    logpdf / cdf / sf accept x = ±inf and return the exact limits; ppf accepts u ∈ {0, 1} (the support ends)
    and raises for u outside [0, 1]. mgf / log_mgf and the two kernels raise for ±inf (D-inf); the kernels
    raise for ν ≤ 2 naming ``nu``.

Tags
    [M] laws (every law and its methods); [R-exact] std-t log density / log-likelihood (M9), the ν = 4
    truncated-t closed forms; [H] truncation c = 10.

Sources: Phase 6 interface contract §0.1 (R1, R3), §0.2 (D-inf exemptions), §0.3 DL1, DL2, DL3, DL5, DL7,
§0.5, §4.1, §4.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8 (admissibility table), §3.9 (std-t loglik,
E|z|, GJR κ), §5.2, §5.3, §7 P7, §7.3 U9; specs/COMPONENT_CATALOG.md GV.C13; ERRATA GV-06 (Laplace scale and
MGF), GV-07 (κ⁻ = E[z²·1(z<0)], not P(z<0)), GV-11 (the Merton terminal law is a Poisson-normal mixture,
not a normal with σ_d), MS-03 and MS-26 (Poisson window), M9 (claim verified correct).

Limitations
    ``StudentT`` is innovation-only (no finite MGF); its skewness is NaN for ν ≤ 3 and its excess kurtosis
    +∞ for ν ≤ 4 (the moments do not exist). Far-tail probabilities below the normal range (≈ 2.2e-308) are
    denormal and carry fewer significant digits. ppf(cdf(x)) for x ≫ 0 is limited by the rounding of cdf(x)
    near 1 (any implementation; use sf for the upper tail: ppf(sf(x)) = −x). Laws are frozen value types
    (eq / hash on their parameters); ``params`` is a read-only mapping. The samplers use numpy's
    ``default_rng`` streams, reproducible across platforms but tied to numpy's bit generator.
    ``PoissonNormalMixture`` requires σ_d > 0 (the contract bound reads σ_d ≥ 0): with σ_d = 0 the n = 0
    component is a point mass e^{−Λ}, so the law has no density for the quadrature pricer to integrate
    (deviation reported). Its sampler draws one standard normal per draw even where δ = 0 and N = 0, and
    samples the untruncated Poisson count. The Poisson window makes the implemented law differ from the
    untruncated one by < 2e-23 in probability; relative density accuracy holds where the window's jump
    counts dominate (measured: f ≥ ~1e-38, |z| ≲ 30 on the §4.4 parameter sets), and M_Z(u) is the windowed
    sum, equal to the closed form while Λe^{a(u)} stays inside the window (|u| ≲ 1 on those sets).
    The truncated-t MGF for |u| ≫ 1 uses proportionally more nodes (2/|u|-wide panels: ≈ 10⁴ nodes at
    |u| = 1000). ``Cauchy`` is a demonstration law: ``law_price`` refuses it (not standardizable).
"""
from __future__ import annotations

import functools
import math
import numbers
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, ClassVar, NamedTuple, Protocol, runtime_checkable

import numpy as np
from scipy import optimize, special

from .._util.arrays import all_scalar, as_float_array, to_output
from .._util.rng import DEFAULT_SEED, make_rng

__all__ = [
    "StandardizedLaw",
    "Normal",
    "Laplace",
    "StudentT",
    "TruncatedStudentT",
    "PoissonNormalMixture",
    "Cauchy",
    "std_normal_logpdf",
    "std_t_logpdf",
    "InadmissibleLawError",
]

_LN_2PI = math.log(2.0 * math.pi)
_SQRT2 = math.sqrt(2.0)
_SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)
_EPS = float(np.finfo(float).eps)
_EMPTY: Mapping[str, float] = MappingProxyType({})
#: Gauss-Legendre nodes per panel and the largest panel width (in z) of every fixed-node law quadrature
_GL_NODES = 32
_GL_PANEL = 0.5
#: open-uniform sampler grid: U = (2j + 1)/2^53, j uniform on [0, 2^52) (never 0 or 1, symmetric)
_U_BITS = 2 ** 52
_U_SCALE = 2.0 ** -53
#: largest |u| batch per vectorized truncated-t MGF block (memory bound: block x nodes doubles)
_MGF_BLOCK = 256
#: safeguarded Newton iterations of the mixture quantile (never reached in tests)
_Q_MAX_ITER = 200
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


def _real_param(x: Any, name: str, *, ge: float | None = None, why: str = "") -> float:
    """A law parameter: one finite real number (≥ ``ge`` when given); bool, None, text, arrays, NaN and
    ±inf raise ValueError naming it."""
    want = "a finite real number" + (f" >= {ge:g}" if ge is not None else "")
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be {want}, not a bool, got {x!r}")
    if isinstance(x, np.ndarray):
        if x.ndim != 0 or x.dtype.kind not in "iuf":
            raise ValueError(f"{name} must be one {want}, got {_short(x)}")
        x = x[()]
    if not isinstance(x, numbers.Real):
        raise ValueError(f"{name} must be {want}, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v) or (ge is not None and not v >= ge):
        raise ValueError(f"{name} must be {want}{f' ({why})' if why else ''}, got {v!r}")
    return v


@functools.lru_cache(maxsize=8)
def _gl(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on [−1, 1] (read-only, cached)."""
    x, w = np.polynomial.legendre.leggauss(n)
    x.setflags(write=False)
    w.setflags(write=False)
    return x, w


def _composite_gl(a: float, b: float, width: float = _GL_PANEL, n: int = _GL_NODES
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and weights of the composite n-point Gauss-Legendre rule on ⌈(b − a)/width⌉ equal panels of
    [a, b] (1-D arrays; a < b finite)."""
    m = max(1, int(math.ceil((b - a) / width)))
    edges = np.linspace(a, b, m + 1)
    h = np.diff(edges)[:, None]
    x, w = _gl(n)
    z = edges[:-1, None] + 0.5 * h * (x + 1.0)
    return z.ravel(), (0.5 * h * w).ravel()


def _open_uniform(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """U = (2j + 1)/2^53 with j uniform on [0, 2^52): symmetric about ½, never 0 or 1 (exact doubles)."""
    j = rng.integers(0, _U_BITS, size=shape, dtype=np.int64)
    return (2.0 * j.astype(np.float64) + 1.0) * _U_SCALE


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


_LN_PI = math.log(math.pi)
_BETA_SERIES_X = 50.0          # x = ν/2 from which −ln B(x, ½) uses the asymptotic series


def _neg_log_beta_half(x: Any) -> Any:
    """−ln B(x, ½) = lnΓ(x + ½) − lnΓ(x) − ½ln π (x > 0; scalar or array).

    ``scipy.special.betaln`` loses accuracy for large x (absolute error up to ≈ 1e-9 near x = 5e5 on scipy
    1.11 and 1.18; 3e-13 at x = 250), so for x ≥ 50 the asymptotic series
    lnΓ(x + ½) − lnΓ(x) = ½ln x − 1/(8x) + 1/(192x³) − 1/(640x⁵) + 17/(14336x⁷) + O(1.7e-3/x⁹)
    (from B_{2j}(½) − B_{2j}) is used: truncation ≤ 1e-18 at x = 50, rounding ≈ 1e-16 (R2-DIST-3)."""
    xa = np.asarray(x, dtype=np.float64)
    big = xa >= _BETA_SERIES_X
    with np.errstate(invalid="ignore", divide="ignore"):
        xs = np.where(big, xa, _BETA_SERIES_X)
        i = 1.0 / xs
        i2 = i * i
        ser = (0.5 * np.log(xs) - 0.5 * _LN_PI
               - i * (0.125 - i2 * (1.0 / 192.0 - i2 * (1.0 / 640.0 - i2 * (17.0 / 14336.0)))))
        out = np.where(big, ser, -special.betaln(np.where(big, 1.0, xa), 0.5))
    return float(out) if out.ndim == 0 else out


def _t_log_const(nu: Any) -> Any:
    """ln of the unit-variance t density at 0: −ln B(ν/2, ½) − ½ln(ν − 2) (= the M9 constant)."""
    with np.errstate(invalid="ignore"):
        return _neg_log_beta_half(0.5 * np.asarray(nu, dtype=np.float64)) - 0.5 * np.log(nu - 2.0)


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
    log_c_raw = float(_neg_log_beta_half(a)) - 0.5 * ln_nu          # ln f_T(0) of the raw t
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

    # Bracket and accept in |t| itself (relative precision ~ eps); a Newton step is in ln|t|. The bisection
    # point is the geometric mean √t_lo·√t_hi formed in |t| (relative precision ~ eps at every width); a
    # midpoint formed in ln|t| cannot split a bracket narrower than ulp(ln|t|) (5.7e-14 relative to |t| at
    # ln|t| ≈ 265) and stalled there (B3 regression, scipy 1.11 far tail). A bisection is forced whenever the
    # bracket has not halved over the last three iterations, so the iteration ends on a bracket of a few ulps
    # even where the residual is quantized (scipy 1.11 ``betainc`` far tail: plateaus of ~8e-14 relative).
    # The answer is the better of the final iterate and the best evaluated point (smallest |residual|).
    done = np.zeros(p.shape, dtype=bool)
    t_best = t.copy()
    h_best = np.full(p.shape, np.inf)
    ref_width = np.log(t_hi / t_lo)
    for k in range(_PPF_MAX_ITER):
        h, slope = h_and_slope(t)
        better = ~done & (np.abs(h) < h_best)
        t_best = np.where(better, t, t_best)
        h_best = np.where(better, np.abs(h), h_best)
        t_lo = np.where(h > 0.0, t, t_lo)
        t_hi = np.where(h < 0.0, t, t_hi)
        width = np.log(t_hi / t_lo)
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
            t_new = np.where(newton, t_newton, np.sqrt(t_lo) * np.sqrt(t_hi))
        conv = small | (h == 0.0) | (t_hi - t_lo <= 2.0 * _PPF_TOL * t)
        t = np.where(done, t, t_new)
        done |= conv
        if done.all():
            break
    h_last, _ = h_and_slope(t)
    h_last = np.abs(h_last)
    use_best = ~(h_last <= h_best)                                         # NaN residual -> best point
    t = np.where(use_best, t_best, t)
    # safety net (never reached in the tests): a cell that exhausted the iteration cap is accepted only
    # as a verified root, NaN otherwise
    done |= np.where(use_best, h_best, h_last) <= _PPF_ACCEPT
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

    def _dlog_mgf(self, u: Any) -> np.ndarray:
        """d ln M_Z/du = u (the pricer's μ'(s) = −s)."""
        return np.asarray(u, dtype=np.float64) * 1.0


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
        return float(2.0 * math.sqrt(nu - 2.0) * math.exp(float(_neg_log_beta_half(0.5 * nu))) / (nu - 1.0))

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

    def _dlog_mgf(self, u: Any) -> np.ndarray:
        """d ln M_Z/du: 0 at u = 0, NaN elsewhere (no MGF; never used by the pricer, which refuses t)."""
        a = np.asarray(u, dtype=np.float64)
        return np.where(a == 0.0, 0.0, np.nan)


# --------------------------------------------------------------------------------------------------- #
# shared R1 wrappers for the G3 laws
# --------------------------------------------------------------------------------------------------- #
def _eval_x(x: Any, fn) -> Any:
    """R1 evaluation of a density / distribution function at x (±inf allowed: the D-inf exemption)."""
    scalar = all_scalar(x)
    return to_output(fn(_real_array(x, "x")), scalar)


def _eval_u_mgf(u: Any, fn) -> Any:
    """R1 evaluation of mgf / log_mgf at u (±inf raises naming ``u``; NaN propagates)."""
    scalar = all_scalar(u)
    return to_output(fn(_finite_or_nan(_real_array(u, "u"), "u")), scalar)


def _eval_ppf(u: Any, fn) -> Any:
    scalar = all_scalar(u)
    return to_output(fn(_probability(u)), scalar)


def _exact_ends(x: np.ndarray, out: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Pin a distribution function to its exact limits at x = ∓inf (``lo`` at −inf, ``hi`` at +inf)."""
    return np.where(np.isneginf(x), lo, np.where(np.isposinf(x), hi, out))


def _logsumexp(a: np.ndarray) -> np.ndarray:
    """ln Σ e^a over the last axis; −inf when every term is −inf; NaN propagates (no warnings)."""
    mx = np.max(a, axis=-1, keepdims=True)
    safe = np.where(np.isfinite(mx), mx, 0.0)
    with np.errstate(divide="ignore", invalid="ignore", under="ignore"):
        out = np.log(np.sum(np.exp(a - safe), axis=-1)) + safe[..., 0]
    return np.where(np.isneginf(mx[..., 0]), -np.inf, out)


# --------------------------------------------------------------------------------------------------- #
# Laplace
# --------------------------------------------------------------------------------------------------- #
_LAPLACE_B = 1.0 / _SQRT2
_HALF_LN2 = 0.5 * math.log(2.0)


def _laplace_logpdf(z: np.ndarray) -> np.ndarray:
    return -_SQRT2 * np.abs(z) - _HALF_LN2


def _laplace_lower(z: np.ndarray) -> np.ndarray:
    """P(Z ≤ z) for the unit-variance Laplace: ½e^{√2 z} (z < 0), ½ − ½expm1(−√2 z) (z ≥ 0)."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        neg = 0.5 * np.exp(-_SQRT2 * np.abs(z))
        pos = 0.5 - 0.5 * np.expm1(-_SQRT2 * np.abs(z))
    return _exact_ends(z, np.where(z < 0.0, neg, pos), 0.0, 1.0)


def _laplace_ppf(u: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.minimum(u, 1.0 - u)                                         # 1 - u exact for u >= 1/2
        ln2p = np.where(p >= 0.25, np.log1p(2.0 * p - 1.0), np.log(2.0 * p))   # 2p - 1 exact there
        t = ln2p / _SQRT2                                                  # <= 0
    return np.where(u < 0.5, t, -t)


def _laplace_log_mgf(u: np.ndarray) -> np.ndarray:
    b = u / _SQRT2
    ok = np.abs(b) < 1.0
    bs = np.where(ok, b, 0.0)
    out = -np.log1p(-bs) - np.log1p(bs)
    return np.where(np.isnan(u), np.nan, np.where(ok, out, np.inf))


@dataclass(frozen=True, kw_only=True)
class Laplace:
    """Unit-variance Laplace shape, scale b = 1/√2 (Var = 2b² = 1; ERRATA GV-06): f(z) = e^{−√2|z|}/√2,
    M_Z(u) = 1/(1 − u²/2) for |u| < √2 (+∞ otherwise); E|Z| = 1/√2, excess kurtosis 3, κ⁻ = P(Z<0) = ½.

    Admissible for pricing only while s = σ√T < √2 (contract DL5). A frozen value type without parameters.
    Methods follow R1 (module docstring); the sampler is the inverse transform of the open uniform grid.
    """

    name: ClassVar[str] = "laplace"
    support: ClassVar[tuple[float, float]] = (-math.inf, math.inf)
    standardized: ClassVar[bool] = True
    horizon: ClassVar[float | None] = None

    @property
    def params(self) -> Mapping[str, float]:
        """Read-only parameter mapping (empty)."""
        return _EMPTY

    @property
    def scale(self) -> float:
        """b = 1/√2."""
        return _LAPLACE_B

    def logpdf(self, x: Any) -> Any:
        """−√2|x| − ½ ln 2; x = ±inf gives −inf."""
        return _eval_x(x, _laplace_logpdf)

    def pdf(self, x: Any) -> Any:
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(under="ignore"):
                return np.exp(_laplace_logpdf(a))
        return _eval_x(x, f)

    def cdf(self, x: Any) -> Any:
        """½e^{√2x} (x < 0), 1 − ½e^{−√2x} (x ≥ 0)."""
        return _eval_x(x, _laplace_lower)

    def sf(self, x: Any) -> Any:
        """P(Z > x) = cdf(−x) (accurate in the upper tail)."""
        return _eval_x(x, lambda a: _laplace_lower(-a))

    def ppf(self, u: Any) -> Any:
        """ln(2u)/√2 (u < ½), −ln(2(1 − u))/√2 (u ≥ ½); u ∈ {0, 1} gives ∓inf."""
        return _eval_ppf(u, _laplace_ppf)

    def rvs(self, size: Any, *, seed: Any = DEFAULT_SEED, return_info: bool = False) -> Any:
        """Inverse transform of U = (2j + 1)/2^53, j = ``Generator.integers(0, 2^52)`` (R3 seed)."""
        return _draws(self, size, seed, return_info, "inverse transform of the open uniform grid",
                      lambda rng, shape: _laplace_ppf(_open_uniform(rng, shape)))

    def mgf(self, u: Any) -> Any:
        """1/(1 − u²/2) for |u| < √2, +inf otherwise; u = ±inf raises naming ``u``."""
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return np.exp(_laplace_log_mgf(a))
        return _eval_u_mgf(u, f)

    def log_mgf(self, u: Any) -> Any:
        """−log1p(−u/√2) − log1p(u/√2) for |u| < √2, +inf otherwise."""
        return _eval_u_mgf(u, _laplace_log_mgf)

    def mean_abs(self) -> float:
        """E|Z| = b = 1/√2."""
        return _LAPLACE_B

    def prob_negative(self) -> float:
        return 0.5

    def second_moment_negative(self) -> float:
        """κ⁻ = ½ (symmetric, unit variance; ERRATA GV-07)."""
        return 0.5

    def skewness(self) -> float:
        return 0.0

    def excess_kurtosis(self) -> float:
        return 3.0

    def _dlog_mgf(self, u: Any) -> np.ndarray:
        """d ln M_Z/du = u/(1 − u²/2) (|u| < √2; NaN beyond)."""
        a = np.asarray(u, dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(np.abs(a) < _SQRT2, a / (1.0 - 0.5 * a * a), np.nan)


# --------------------------------------------------------------------------------------------------- #
# truncated Student t (reading B)
# --------------------------------------------------------------------------------------------------- #
class _TTConst(NamedTuple):
    a_pre: float            # pre-truncation point in unit-variance-W units
    raw_a: float            # A = a / sc in raw-t units
    var_pre: float          # v(a) = Var(W | |W| <= a)
    rescale: float          # 1 / sqrt(v(a))
    kept_mass: float        # P(|W| < a)
    tail_mass_cut: float    # P(|W| >= a)
    log_c: float            # ln f_Z(0) = ln f_W(0) - ln rescale - ln kept
    eabs: float             # E|Z| (closed form)
    nodes: np.ndarray       # composite GL nodes on [-c, c] (read-only)
    log_w_f: np.ndarray     # ln(weight) + ln f_Z(node) (read-only)


def _tt_partial(nu: float, a: float) -> tuple[float, float, float]:
    """(kept P(|W| < a), cut P(|W| ≥ a), E[W²·1(|W| < a)]) of the unit-variance t, by betainc."""
    sc = math.sqrt((nu - 2.0) / nu)
    x, y, _ = _t_x(np.asarray(a / sc), nu)
    kept = float(special.betainc(0.5, 0.5 * nu, y))
    cut = float(special.betainc(0.5 * nu, 0.5, x))
    m2 = float(special.betainc(1.5, 0.5 * nu - 1.0, y))
    return kept, cut, m2


def _tt_constants(nu: float, c: float) -> _TTConst:
    sc = math.sqrt((nu - 2.0) / nu)
    if nu == 4.0:                                   # closed form (contract DL3)
        a = math.sqrt(c * c - 3.0)
        big_a = a * _SQRT2
        r = math.sqrt(4.0 + big_a * big_a)
        kept = big_a * (big_a * big_a + 6.0) / r ** 3
        e = 4.0 / (r * (r + big_a))
        cut = 0.5 * e * e * (3.0 - e)
        var = a * a / (a * a + 3.0)
        rescale = c / a
    else:
        def g(a: float) -> float:
            k, _, m2 = _tt_partial(nu, a)
            return a / math.sqrt(m2 / k) - c

        lo = 1e-3 * c
        for _ in range(20):                         # g -> sqrt(3) - c < 0 as a -> 0
            if g(lo) < 0.0:
                break
            lo *= 1e-3
        else:                                       # pragma: no cover - c > sqrt(3) guarantees a root
            raise ValueError(f"truncation_sd {c!r}: no pre-truncation point found")
        a = optimize.brentq(g, lo, c, xtol=1e-300, rtol=4.0 * _EPS, maxiter=500)
        kept, cut, m2 = _tt_partial(nu, a)
        var = m2 / kept
        rescale = 1.0 / math.sqrt(var)
    big_a = a / sc
    ln_x = math.log(nu) - math.log(nu + big_a * big_a)
    m1_raw = (2.0 * math.sqrt(nu) * -math.expm1(0.5 * (nu - 1.0) * ln_x)
              / ((nu - 1.0) * math.exp(-float(_neg_log_beta_half(0.5 * nu)))))
    eabs = rescale * sc * m1_raw / kept
    log_c = float(_t_log_const(nu)) - math.log(rescale) - math.log(kept)
    z, w = _composite_gl(-c, c)
    lf = log_c + _t_logpdf(z / rescale, nu) - float(_t_log_const(nu))
    lwf = np.log(w) + lf
    z = z.copy()
    z.setflags(write=False)
    lwf.setflags(write=False)
    return _TTConst(a, big_a, var, rescale, kept, cut, log_c, eabs, z, lwf)


@dataclass(frozen=True, kw_only=True)
class TruncatedStudentT:
    """Truncated unit-variance Student t, reading B of contract DL3 (the pricing t; ``name`` "t_trunc").

    W the unit-variance t (ν > 2), a the pre-truncation point with a/√v(a) = c (c = ``truncation_sd`` > √3,
    default 10 [H]), Z = W/√v(a) given |W| ≤ a: unit variance, support exactly [−c, c]. Properties
    ``a_pre``, ``rescale`` (= 1/√v(a)), ``kept_mass``, ``tail_mass_cut``, ``var_pre``. M_Z is finite for every
    u (bounded support), so the law pricer admits it at every s; prices beyond the support are exactly 0.
    """

    nu: float
    truncation_sd: float = 10.0
    name: ClassVar[str] = "t_trunc"
    standardized: ClassVar[bool] = True
    horizon: ClassVar[float | None] = None
    _c: _TTConst = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        nu = _param(self.nu, "nu", gt=2.0, why="the unit-variance t needs a finite variance")
        c = _param(self.truncation_sd, "truncation_sd", gt=math.sqrt(3.0),
                   why="a truncated unit-variance law has support wider than sqrt(3)")
        object.__setattr__(self, "nu", nu)
        object.__setattr__(self, "truncation_sd", c)
        object.__setattr__(self, "_c", _tt_constants(nu, c))

    # ---------------------------------------------------------------------------------------------- #
    @property
    def params(self) -> Mapping[str, float]:
        """Read-only parameter mapping {"nu": ν, "truncation_sd": c}."""
        return MappingProxyType({"nu": self.nu, "truncation_sd": self.truncation_sd})

    @property
    def support(self) -> tuple[float, float]:
        """(−c, c) exactly."""
        return (-self.truncation_sd, self.truncation_sd)

    @property
    def a_pre(self) -> float:
        """Pre-truncation point a (unit-variance-W units): a/√v(a) = c."""
        return self._c.a_pre

    @property
    def var_pre(self) -> float:
        """v(a) = Var(W | |W| ≤ a)."""
        return self._c.var_pre

    @property
    def rescale(self) -> float:
        """1/√v(a): Z = rescale·W."""
        return self._c.rescale

    @property
    def kept_mass(self) -> float:
        """P(|W| < a)."""
        return self._c.kept_mass

    @property
    def tail_mass_cut(self) -> float:
        """P(|W| ≥ a) (the mass removed by the truncation; computed without 1 − kept)."""
        return self._c.tail_mass_cut

    # ---------------------------------------------------------------------------------------------- #
    def _logpdf(self, z: np.ndarray) -> np.ndarray:
        c = self.truncation_sd
        with np.errstate(invalid="ignore"):
            inside = np.abs(z) <= c
        lf = self._c.log_c + _t_logpdf(np.where(inside, z, 0.0) / self._c.rescale, self.nu) \
            - float(_t_log_const(self.nu))
        return np.where(np.isnan(z), np.nan, np.where(inside, lf, -np.inf))

    def _lower(self, z: np.ndarray) -> np.ndarray:
        """P(Z ≤ z) for z ≤ 0 (clipped below −c): (F_W(z/rescale) − F_W(−a))/kept."""
        c = self.truncation_sd
        zz = np.clip(z, -c, 0.0)
        with np.errstate(invalid="ignore"):
            out = (_t_cdf(zz / self._c.rescale, self.nu) - 0.5 * self._c.tail_mass_cut) / self._c.kept_mass
            out = np.maximum(out, 0.0)
        return np.where(z <= -c, 0.0, out)

    def _cdf(self, z: np.ndarray) -> np.ndarray:
        with np.errstate(invalid="ignore"):
            neg = z <= 0.0
        out = np.where(neg, self._lower(np.where(neg, z, 0.0)), 1.0 - self._lower(np.where(neg, 0.0, -z)))
        return np.where(np.isnan(z), np.nan, out)

    def _ppf(self, u: np.ndarray) -> np.ndarray:
        c = self.truncation_sd
        with np.errstate(invalid="ignore"):
            p = np.minimum(u, 1.0 - u)
            # F_W(−a) + p·kept, in the centre as ½ − (½ − p)·kept (½ − p exact for p ≥ ¼; exactly ½ at p = ½)
            pw = np.where(p >= 0.25, 0.5 - (0.5 - p) * self._c.kept_mass,
                          0.5 * self._c.tail_mass_cut + p * self._c.kept_mass)
            w = _t_ppf(np.where(p > 0.0, pw, 0.25), self.nu)
            z = np.clip(self._c.rescale * w, -c, 0.0)
            z = np.where(p == 0.0, -c, z)
        return np.where(np.isnan(u), np.nan, np.where(u < 0.5, z, -z))

    def _log_mgf(self, u: np.ndarray) -> np.ndarray:
        """ln ∫ e^{uz} f_Z by composite GL in log space; |u| > 4 uses panels ≤ 2/|u| wide."""
        flat = u.ravel()
        out = np.full(flat.shape, np.nan)
        base = np.isfinite(flat) & (np.abs(flat) <= 4.0)
        z, lwf = self._c.nodes, self._c.log_w_f
        idx = np.flatnonzero(base)
        for start in range(0, idx.size, _MGF_BLOCK):
            sel = idx[start:start + _MGF_BLOCK]
            out[sel] = _logsumexp(flat[sel, None] * z[None, :] + lwf[None, :])
        c = self.truncation_sd
        for i in np.flatnonzero(np.isfinite(flat) & ~base):
            ui = float(flat[i])
            zz, ww = _composite_gl(-c, c, width=min(_GL_PANEL, 2.0 / abs(ui)))
            out[i] = float(_logsumexp(ui * zz + np.log(ww) + self._logpdf(zz)))
        return out.reshape(u.shape)

    # ---------------------------------------------------------------------------------------------- #
    def logpdf(self, x: Any) -> Any:
        """ln f_Z(x) = ln f_W(x/rescale) − ln rescale − ln kept on |x| ≤ c; −inf outside."""
        return _eval_x(x, self._logpdf)

    def pdf(self, x: Any) -> Any:
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(under="ignore"):
                return np.exp(self._logpdf(a))
        return _eval_x(x, f)

    def cdf(self, x: Any) -> Any:
        """(F_W(x/rescale) − F_W(−a))/kept below 0, by symmetry above; 0 below −c, 1 above c."""
        return _eval_x(x, self._cdf)

    def sf(self, x: Any) -> Any:
        """P(Z > x) = cdf(−x)."""
        return _eval_x(x, lambda a: self._cdf(-a))

    def ppf(self, u: Any) -> Any:
        """rescale·F_W⁻¹(F_W(−a) + u·kept) (library t quantile), by symmetry above ½; ppf(0) = −c, ppf(1) = c."""
        return _eval_ppf(u, self._ppf)

    def rvs(self, size: Any, *, seed: Any = DEFAULT_SEED, return_info: bool = False) -> Any:
        """Inverse transform of the open uniform grid through the library t quantile (R3 seed)."""
        return _draws(self, size, seed, return_info,
                      "inverse transform of the open uniform grid (library t quantile)",
                      lambda rng, shape: self._ppf(_open_uniform(rng, shape)))

    def mgf(self, u: Any) -> Any:
        """M_Z(u) = ∫_{−c}^{c} e^{uz} f_Z dz (finite for every u; +inf only beyond the float range)."""
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return np.exp(self._log_mgf(a))
        return _eval_u_mgf(u, f)

    def log_mgf(self, u: Any) -> Any:
        """ln M_Z(u) by composite 32-node Gauss-Legendre on the support (log space)."""
        return _eval_u_mgf(u, self._log_mgf)

    def mean_abs(self) -> float:
        """E|Z| = rescale·sc·E[|T|·1(|T| < A)]/kept (closed form)."""
        return self._c.eabs

    def prob_negative(self) -> float:
        return 0.5

    def second_moment_negative(self) -> float:
        """κ⁻ = ½ (symmetric, unit variance; ERRATA GV-07)."""
        return 0.5

    def skewness(self) -> float:
        return 0.0

    def excess_kurtosis(self) -> float:
        """E Z⁴ − 3 by composite Gauss-Legendre on the support."""
        z, lwf = self._c.nodes, self._c.log_w_f
        return float(math.fsum(z ** 4 * np.exp(lwf))) - 3.0

    def _dlog_mgf(self, u: Any) -> np.ndarray:
        """d ln M_Z/du = ∫ z e^{uz} f_Z / ∫ e^{uz} f_Z (composite GL, |u| ≤ 4 on the base nodes)."""
        a = np.atleast_1d(np.asarray(u, dtype=np.float64))
        z, lwf = self._c.nodes, self._c.log_w_f
        out = np.full(a.shape, np.nan)
        for i, ui in enumerate(a.ravel()):
            if not math.isfinite(ui):
                continue
            if abs(ui) <= 4.0:
                zz, lw = z, lwf
            else:
                zz, ww = _composite_gl(-self.truncation_sd, self.truncation_sd,
                                       width=min(_GL_PANEL, 2.0 / abs(ui)))
                lw = np.log(ww) + self._logpdf(zz)
            e = ui * zz + lw
            e = np.exp(e - e.max())
            out.flat[i] = float(np.sum(zz * e) / np.sum(e))
        return out.reshape(np.shape(u))


# --------------------------------------------------------------------------------------------------- #
# Poisson-normal mixture (the standardized Merton terminal law)
# --------------------------------------------------------------------------------------------------- #
class _MixComp(NamedTuple):
    lam_t: float            # Λ = λT
    s: float                # sd of the raw terminal log return
    logp: np.ndarray        # normalized log Poisson weights over the window
    n: np.ndarray           # jump counts of the window
    m: np.ndarray           # component means (n − Λ)μ_J/s
    v: np.ndarray           # component variances (σ_d²T + nδ²)/s²
    sd: np.ndarray          # √v


def _mix_components(lam: float, mu_j: float, delta: float, sigma_d: float, horizon: float) -> _MixComp:
    lam_t = lam * horizon
    diff_var = sigma_d * sigma_d * horizon
    s2 = diff_var + lam_t * (mu_j * mu_j + delta * delta)
    s = math.sqrt(s2)
    if lam_t == 0.0:
        n = np.zeros(1)
        logp = np.zeros(1)
    else:
        # the two legs of dlab.models.merton: Poisson(Λ) (Q) and Poisson(Λm), m = e^{μ_J + δ²/2} (the
        # share measure at the law's own scale); each window [⌊L − 10√L⌋ − 20, ⌈L + 10√L⌉ + 20] (MS-26)
        lo, hi = 1 << 62, 0
        for leg in (lam_t, lam_t * math.exp(mu_j + 0.5 * delta * delta)):
            sd = math.sqrt(leg)
            lo = min(lo, max(0, int(math.floor(leg - 10.0 * sd)) - 20))
            hi = max(hi, int(math.ceil(leg + 10.0 * sd)) + 20)
        n = np.arange(lo, hi + 1, dtype=np.float64)
        logp = -lam_t + n * math.log(lam_t) - special.gammaln(n + 1.0)
        logp = logp - float(_logsumexp(logp))                          # excluded mass < 2e-23
    m = (n - lam_t) * mu_j / s
    v = (diff_var + n * delta * delta) / s2
    sd_n = np.sqrt(v)
    for arr in (logp, n, m, v, sd_n):
        arr.setflags(write=False)
    return _MixComp(lam_t, s, logp, n, m, v, sd_n)


_Q_TOL = 4.0 * _EPS


@dataclass(frozen=True, kw_only=True)
class PoissonNormalMixture:
    """Standardized Poisson-normal mixture: the Merton (1976) terminal log return over ``horizon`` T,
    divided by its sd s (ERRATA GV-11; ``name`` "poisson_normal_mixture").

    Λ = λT, s² = σ_d²T + Λ(μ_J² + δ²), component n ~ N((n − Λ)μ_J/s, (σ_d²T + nδ²)/s²) with Poisson(Λ)
    weights. ``sigma_total`` = s/√T = √(σ_d² + λ(μ_J² + δ²)) is the σ at which the law pricer reproduces the
    Merton price (contract DL7); priced at another T the pricer flags ``law_horizon_mismatch``. Parameters
    are keyword-only: λ ≥ 0, μ_J finite, δ ≥ 0, σ_d > 0, horizon > 0.
    """

    lam: float
    mu_j: float
    delta: float
    sigma_d: float
    horizon: float
    name: ClassVar[str] = "poisson_normal_mixture"
    support: ClassVar[tuple[float, float]] = (-math.inf, math.inf)
    standardized: ClassVar[bool] = True
    _k: _MixComp = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        lam = _real_param(self.lam, "lam", ge=0.0, why="a jump intensity per year")
        mu_j = _real_param(self.mu_j, "mu_j")
        delta = _real_param(self.delta, "delta", ge=0.0, why="the sd of the log jump size")
        sigma_d = _param(self.sigma_d, "sigma_d", gt=0.0,
                         why="the diffusion vol; sigma_d = 0 leaves a point mass without a density")
        horizon = _param(self.horizon, "horizon", gt=0.0, why="the horizon T in years")
        for name, v in (("lam", lam), ("mu_j", mu_j), ("delta", delta), ("sigma_d", sigma_d),
                        ("horizon", horizon)):
            object.__setattr__(self, name, v)
        object.__setattr__(self, "_k", _mix_components(lam, mu_j, delta, sigma_d, horizon))

    @classmethod
    def from_merton(cls, lam: Any, mu_j: Any, delta: Any, sigma_d: Any, T: Any) -> "PoissonNormalMixture":
        """The Merton terminal law at horizon T (= the constructor with ``horizon=T``); price it at
        ``sigma_total``."""
        return cls(lam=lam, mu_j=mu_j, delta=delta, sigma_d=sigma_d, horizon=T)

    @property
    def params(self) -> Mapping[str, float]:
        """Read-only {"lam", "mu_j", "delta", "sigma_d", "horizon"}."""
        return MappingProxyType({"lam": self.lam, "mu_j": self.mu_j, "delta": self.delta,
                                 "sigma_d": self.sigma_d, "horizon": self.horizon})

    @property
    def s(self) -> float:
        """sd of the raw terminal log return over the horizon: √(σ_d²T + λT(μ_J² + δ²))."""
        return self._k.s

    @property
    def sigma_total(self) -> float:
        """√(σ_d² + λ(μ_J² + δ²)) = s/√T (annualized)."""
        return self._k.s / math.sqrt(self.horizon)

    @property
    def n_components(self) -> int:
        """Number of Poisson terms in the window (as ``dlab.models.merton``; ERRATA MS-03, MS-26)."""
        return int(self._k.n.size)

    # ---------------------------------------------------------------------------------------------- #
    def _comp_logpdf(self, z: np.ndarray) -> np.ndarray:
        k = self._k
        with np.errstate(over="ignore", invalid="ignore"):
            d = (z[..., None] - k.m) / k.sd
            return k.logp - 0.5 * d * d - np.log(k.sd) - 0.5 * _LN_2PI

    def _logpdf(self, z: np.ndarray) -> np.ndarray:
        return _logsumexp(self._comp_logpdf(z))

    def _log_lower(self, z: np.ndarray) -> np.ndarray:
        k = self._k
        with np.errstate(invalid="ignore"):
            return _logsumexp(k.logp + special.log_ndtr((z[..., None] - k.m) / k.sd))

    def _log_upper(self, z: np.ndarray) -> np.ndarray:
        k = self._k
        with np.errstate(invalid="ignore"):
            return _logsumexp(k.logp + special.log_ndtr((k.m - z[..., None]) / k.sd))

    def _cdf(self, z: np.ndarray) -> np.ndarray:
        with np.errstate(under="ignore"):
            return _exact_ends(z, np.exp(self._log_lower(z)), 0.0, 1.0)

    def _sf(self, z: np.ndarray) -> np.ndarray:
        with np.errstate(under="ignore"):
            return _exact_ends(z, np.exp(self._log_upper(z)), 1.0, 0.0)

    def _ppf(self, u: np.ndarray) -> np.ndarray:
        """Safeguarded Newton / bisection on ln cdf (u ≤ ½) or ln sf (u > ½), bracketed by the component
        quantiles min_n / max_n (m_n + sd_n Φ⁻¹(u))."""
        k = self._k
        flat = u.ravel()
        out = np.full(flat.shape, np.nan)
        out[flat == 0.0] = -np.inf
        out[flat == 1.0] = np.inf
        live = np.flatnonzero((flat > 0.0) & (flat < 1.0))
        if live.size == 0:
            return out.reshape(u.shape)
        uu = flat[live]
        lower = uu <= 0.5
        with np.errstate(divide="ignore", invalid="ignore"):
            target = np.where(lower, np.log(uu), np.log(1.0 - uu))       # 1 - u exact for u > 1/2
            zq = special.ndtri(uu)
            cq = k.m[None, :] + k.sd[None, :] * zq[:, None]
        lo = cq.min(axis=1)
        hi = cq.max(axis=1)
        x = np.clip(zq, lo, hi)
        done = np.zeros(uu.shape, dtype=bool)
        for _ in range(_Q_MAX_ITER):
            lcdf = np.where(lower, self._log_lower(x), self._log_upper(x))
            with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
                h = np.where(lower, lcdf - target, target - lcdf)        # increasing in x
                slope = np.exp(self._logpdf(x) - lcdf)                     # |d ln F / dx|
                lo = np.where(h < 0.0, x, lo)
                hi = np.where(h > 0.0, x, hi)
                step = -h / slope
                xn = x + step
                tol = _Q_TOL * np.maximum(1.0, np.abs(x))
                small = np.isfinite(step) & (np.abs(step) <= tol)
                inside = np.isfinite(xn) & (xn > lo) & (xn < hi)
                xn = np.where(inside | small, xn, 0.5 * (lo + hi))
            conv = small | (h == 0.0) | (hi - lo <= tol)
            x = np.where(done, x, xn)
            done |= conv
            if done.all():
                break
        out[live] = np.where(done, x, np.nan)
        return out.reshape(u.shape)

    def _log_mgf(self, u: np.ndarray) -> np.ndarray:
        """ln Σ p_n e^{u m_n + u² v_n/2} over the window (the MGF of the implemented law; log-sum-exp)."""
        k = self._k
        with np.errstate(over="ignore", invalid="ignore"):
            return _logsumexp(k.logp + u[..., None] * k.m + 0.5 * (u * u)[..., None] * k.v)

    def _log_mgf_closed(self, u: Any) -> np.ndarray:
        """ln M of the untruncated Poisson sum: u²σ_d²T/(2s²) − uΛμ_J/s + Λ·expm1(uμ_J/s + u²δ²/(2s²))
        (cross-check; equals ``log_mgf`` while the tilted Poisson mean Λe^{a(u)} stays inside the window)."""
        u = np.asarray(u, dtype=np.float64)
        k = self._k
        s = k.s
        with np.errstate(over="ignore", invalid="ignore"):
            a = u * self.mu_j / s + 0.5 * u * u * self.delta * self.delta / (s * s)
            return (0.5 * u * u * self.sigma_d ** 2 * self.horizon / (s * s) - u * k.lam_t * self.mu_j / s
                    + k.lam_t * np.expm1(a))

    def _dlog_mgf(self, u: Any) -> np.ndarray:
        """d ln M_Z/du = Σ w_n (m_n + u v_n), w_n ∝ p_n e^{u m_n + u² v_n/2} (the tilted weights)."""
        u = np.asarray(u, dtype=np.float64)
        k = self._k
        with np.errstate(over="ignore", invalid="ignore", under="ignore"):
            e = k.logp + u[..., None] * k.m + 0.5 * (u * u)[..., None] * k.v
            w = np.exp(e - _logsumexp(e)[..., None])
            return np.sum(w * (k.m + u[..., None] * k.v), axis=-1)

    # ---------------------------------------------------------------------------------------------- #
    def logpdf(self, x: Any) -> Any:
        """ln Σ p_n φ((x − m_n)/sd_n)/sd_n (log-sum-exp)."""
        return _eval_x(x, self._logpdf)

    def pdf(self, x: Any) -> Any:
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(under="ignore"):
                return np.exp(self._logpdf(a))
        return _eval_x(x, f)

    def cdf(self, x: Any) -> Any:
        """Σ p_n Φ((x − m_n)/sd_n), summed in log space (accurate in the lower tail)."""
        return _eval_x(x, self._cdf)

    def sf(self, x: Any) -> Any:
        """Σ p_n Φ((m_n − x)/sd_n) (accurate in the upper tail)."""
        return _eval_x(x, self._sf)

    def ppf(self, u: Any) -> Any:
        """Quantile by a safeguarded Newton solve (module docstring); u ∈ {0, 1} gives ∓inf."""
        return _eval_ppf(u, self._ppf)

    def rvs(self, size: Any, *, seed: Any = DEFAULT_SEED, return_info: bool = False) -> Any:
        """N = ``Generator.poisson(Λ)``, then Z = (N − Λ)μ_J/s + √((σ_d²T + Nδ²)/s²)·``standard_normal``."""
        k = self._k

        def draw(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
            n = rng.poisson(k.lam_t, shape).astype(np.float64)
            e = rng.standard_normal(shape)
            return (n - k.lam_t) * self.mu_j / k.s + np.sqrt(
                (self.sigma_d ** 2 * self.horizon + n * self.delta ** 2) / (k.s * k.s)) * e
        return _draws(self, size, seed, return_info, "poisson(lam*T) counts, then standard_normal", draw)

    def mgf(self, u: Any) -> Any:
        """M_Z(u) = Σ p_n e^{u m_n + u² v_n/2} (+inf only beyond the float range)."""
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(over="ignore"):
                return np.exp(self._log_mgf(a))
        return _eval_u_mgf(u, f)

    def log_mgf(self, u: Any) -> Any:
        """ln Σ p_n e^{u m_n + u² v_n/2} over the Poisson window (log-sum-exp; consistent with the density, so
        the law pricer's martingale correction is exact for the implemented law)."""
        return _eval_u_mgf(u, self._log_mgf)

    def mean_abs(self) -> float:
        """E|Z| = Σ p_n[sd_n√(2/π)e^{−m_n²/(2v_n)} + m_n(1 − 2Φ(−m_n/sd_n))]."""
        k = self._k
        p = np.exp(k.logp)
        terms = p * (k.sd * _SQRT_2_OVER_PI * np.exp(-0.5 * k.m * k.m / k.v)
                     + k.m * (1.0 - 2.0 * special.ndtr(-k.m / k.sd)))
        return float(math.fsum(terms))

    def prob_negative(self) -> float:
        """P(Z < 0) = Σ p_n Φ(−m_n/sd_n) (a diagnostic; GJR uses ``second_moment_negative``)."""
        k = self._k
        return float(math.fsum(np.exp(k.logp) * special.ndtr(-k.m / k.sd)))

    def second_moment_negative(self) -> float:
        """κ⁻ = Σ p_n[(m_n² + v_n)Φ(−m_n/sd_n) − m_n sd_n φ(m_n/sd_n)] (ERRATA GV-07)."""
        k = self._k
        phi = np.exp(-0.5 * k.m * k.m / k.v) / math.sqrt(2.0 * math.pi)
        terms = np.exp(k.logp) * ((k.m * k.m + k.v) * special.ndtr(-k.m / k.sd) - k.m * k.sd * phi)
        return float(math.fsum(terms))

    def skewness(self) -> float:
        """Λ(μ_J³ + 3μ_Jδ²)/s³."""
        k = self._k
        return float(k.lam_t * (self.mu_j ** 3 + 3.0 * self.mu_j * self.delta ** 2) / k.s ** 3)

    def excess_kurtosis(self) -> float:
        """Λ(μ_J⁴ + 6μ_J²δ² + 3δ⁴)/s⁴."""
        k = self._k
        mj, d = self.mu_j, self.delta
        return float(k.lam_t * (mj ** 4 + 6.0 * mj * mj * d * d + 3.0 * d ** 4) / k.s ** 4)


# --------------------------------------------------------------------------------------------------- #
# Cauchy (inadmissible demonstration law)
# --------------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class Cauchy:
    """Cauchy(0, γ) with γ = ``scale`` > 0 (default 1): the inadmissible demonstration law. No mean, no
    variance (``standardized=False``), M(u ≠ 0) = +∞, E|Z| = κ⁻ = +∞, skewness and kurtosis NaN; the law
    pricer refuses it (contract DL5)."""

    scale: float = 1.0
    name: ClassVar[str] = "cauchy"
    support: ClassVar[tuple[float, float]] = (-math.inf, math.inf)
    standardized: ClassVar[bool] = False
    horizon: ClassVar[float | None] = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "scale", _param(self.scale, "scale", gt=0.0, why="a Cauchy scale"))

    @property
    def params(self) -> Mapping[str, float]:
        """Read-only {"scale": γ}."""
        return MappingProxyType({"scale": self.scale})

    def _logpdf(self, x: np.ndarray) -> np.ndarray:
        g = self.scale
        with np.errstate(all="ignore"):
            r = np.abs(x) / g
            l1p = np.where(r > 1.0, 2.0 * np.log(r) + np.log1p(1.0 / (r * r)), np.log1p(r * r))
        return -math.log(math.pi * g) - l1p

    def _tail(self, x: np.ndarray) -> np.ndarray:
        """P(Z ≤ −|x|) = arctan(γ/|x|)/π (accurate in the tail)."""
        return np.arctan2(self.scale, np.abs(x)) / math.pi

    def _cdf(self, x: np.ndarray) -> np.ndarray:
        t = self._tail(x)
        return _exact_ends(x, np.where(x < 0.0, t, 1.0 - t), 0.0, 1.0)

    def _ppf(self, u: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore", invalid="ignore"):
            p = np.minimum(u, 1.0 - u)
            t = np.where(p < 0.25, 1.0 / np.tan(math.pi * p), np.tan(math.pi * (0.5 - p)))
        return self.scale * np.where(u < 0.5, -t, t)

    def logpdf(self, x: Any) -> Any:
        """−ln(πγ) − ln(1 + (x/γ)²); −inf at ±inf."""
        return _eval_x(x, self._logpdf)

    def pdf(self, x: Any) -> Any:
        def f(a: np.ndarray) -> np.ndarray:
            with np.errstate(under="ignore"):
                return np.exp(self._logpdf(a))
        return _eval_x(x, f)

    def cdf(self, x: Any) -> Any:
        """arctan(γ/|x|)/π below 0, 1 − that above."""
        return _eval_x(x, self._cdf)

    def sf(self, x: Any) -> Any:
        return _eval_x(x, lambda a: self._cdf(-a))

    def ppf(self, u: Any) -> Any:
        """−γ/tan(πu) (u < ¼), γ·tan(π(u − ½)) near the centre, by symmetry above ½; ∓inf at 0, 1."""
        return _eval_ppf(u, self._ppf)

    def rvs(self, size: Any, *, seed: Any = DEFAULT_SEED, return_info: bool = False) -> Any:
        """``Generator.standard_cauchy``·γ (R3 seed)."""
        g = self.scale
        return _draws(self, size, seed, return_info, "standard_cauchy * scale",
                      lambda rng, shape: rng.standard_cauchy(shape) * g)

    def mgf(self, u: Any) -> Any:
        """1 at u = 0, +inf elsewhere."""
        return _eval_u_mgf(u, lambda a: np.where(np.isnan(a), np.nan, np.where(a == 0.0, 1.0, np.inf)))

    def log_mgf(self, u: Any) -> Any:
        return _eval_u_mgf(u, lambda a: np.where(np.isnan(a), np.nan, np.where(a == 0.0, 0.0, np.inf)))

    def mean_abs(self) -> float:
        """E|Z| = +∞."""
        return math.inf

    def prob_negative(self) -> float:
        return 0.5

    def second_moment_negative(self) -> float:
        """κ⁻ = E[Z²·1(Z<0)] = +∞."""
        return math.inf

    def skewness(self) -> float:
        return math.nan

    def excess_kurtosis(self) -> float:
        return math.nan

    def _dlog_mgf(self, u: Any) -> np.ndarray:
        """Undefined (no mean): NaN everywhere."""
        return np.full(np.shape(u), np.nan)
