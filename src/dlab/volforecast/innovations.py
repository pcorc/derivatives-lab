"""Innovation laws of the GARCH family: per-observation log-likelihood terms, κ⁻ and seeded draws [M].

Purpose
    The innovation side of the QMLE and of the simulators (Phase 6 contract VF1, §5.2), built on the shared
    standardized laws of ``dlab.distributions.laws`` (spec §7 P7: one source of truth for the laws of Track D
    and Track V). ε_t = σ_t z_t with z_t iid, E z = 0, Var z = 1, from one of ``DISTS``:

    * ``"normal"``: z ~ N(0, 1) (``laws.Normal``);
    * ``"t"``: the unit-variance Student t with ν > 2 degrees of freedom (``laws.StudentT``; innovation-only).

Equations
    z_t = ε_t / σ_t
    normal  ℓ_t = ln φ(z_t) − ½ ln σ²_t = −½ [ln 2π + ln σ²_t + ε²_t/σ²_t]
    std-t   ℓ_t = ln f_ν(z_t) − ½ ln σ²_t
                = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ ln(π(ν−2)) − ½ ln σ²_t − (ν+1)/2 · ln(1 + ε²_t/(σ²_t(ν−2)))
            (spec §3.9, claim M9, verified correct in ERRATA; ``laws.std_t_logpdf`` evaluates the B-function
            form without the Γ-difference cancellation)
    κ⁻ = E[z²·1(z < 0)] (``law.second_moment_negative()``; ERRATA GV-07, contract DL2) = ½ for both laws here.
    Draws (normative, contract §4.1): normal ``Generator.standard_normal``; t ``Generator.standard_t(ν)``
    times √((ν−2)/ν) (the laws' ``rvs`` with the caller's Generator).

Units
    ε in decimal (returns or residuals per session), σ² in decimal² per session; ℓ_t in nats per observation.
    z, κ⁻ and ν are dimensionless (ν in degrees of freedom).

Input policy (contract §0.2)
    ``loglik_terms`` is a kernel: R1 over (eps, sigma2) broadcast (all-scalar input gives a Python float);
    NaN propagates cell by cell; ±inf raises ValueError naming the argument; σ² ≤ 0 raises naming ``sigma2``;
    bools and text are refused. ``dist`` must be one of ``DISTS``; ``nu`` is required for ``"t"`` (finite,
    > 2) and refused for ``"normal"``. A shock so large that ε/σ overflows gives the exact limit ℓ_t = −inf
    (no warning). ``standardized_draws`` needs a ``numpy.random.Generator`` (R3 seeding is the caller's:
    ``dlab._util.rng.make_rng``).

Sources: Phase 6 interface contract §0.2, §0.3 DL1, DL2, VF1, VF4, §4.1, §5.2, §5.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
    §3.9 (std-t log-likelihood, claim M9), §5.3, §7 P7; specs/COMPONENT_CATALOG.md GV.C17; ERRATA GV-07 (κ⁻, not
    P(z<0)), M9 (claim verified correct). Tag [M] (the std-t log-likelihood itself is [R-exact], M9).

Limitations
    Symmetric laws only in P6 (κ⁻ = ½); a skewed law (skew-t) would change the GJR pre-sample term to κ⁻·bc and
    is deferred (contract §14). The terms are not vectorized over ν (one ν per call).
"""
from __future__ import annotations

from typing import Any

import numpy as np

from .._util.arrays import all_scalar, to_output
from ..distributions.laws import Normal, StudentT, std_normal_logpdf, std_t_logpdf

__all__ = ["DISTS", "law", "loglik_terms", "kappa_minus", "standardized_draws"]

#: innovation laws of the GARCH family in P6 (contract §5.2)
DISTS: tuple[str, ...] = ("normal", "t")
#: below this z²/(ν−2) the std-t hot path uses log1p directly (no overflow anywhere near it)
_R2_SAFE = 1e300


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _dist(dist: Any) -> str:
    if not isinstance(dist, str) or dist not in DISTS:
        raise ValueError(f"dist must be one of {DISTS}, got {_short(dist)}")
    return dist


def law(dist: str = "normal", nu: Any = None) -> Normal | StudentT:
    """The ``distributions.laws`` object of an innovation law: ``Normal()`` or ``StudentT(nu=nu)``.

    ``nu`` is required for ``"t"`` (a finite real > 2; ``StudentT`` validates it, naming ``nu``) and refused for
    ``"normal"``."""
    d = _dist(dist)
    if d == "normal":
        if nu is not None:
            raise ValueError(f"nu is only used with dist='t', got nu={_short(nu)} with dist='normal'")
        return Normal()
    if nu is None:
        raise ValueError("nu (degrees of freedom > 2) is required with dist='t'")
    return StudentT(nu=nu)


def _real_array(x: Any, name: str) -> np.ndarray:
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be real-numeric, got {_short(x)}") from None
    if raw.dtype.kind == "b" or raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers (not bools or text), got {_short(x)}")
    a = raw.astype(np.float64)
    if np.isinf(a).any():
        raise ValueError(f"{name} must not contain +/-inf (contract §0.2 D-inf)")
    return a


def _terms_unchecked(eps: np.ndarray, sigma2: np.ndarray, dist: str, nu: float | None) -> np.ndarray:
    """ℓ_t for finite eps and finite σ² > 0 (no validation; the estimation hot path). A z that overflows gives
    ℓ_t = −inf (the exact limit)."""
    with np.errstate(over="ignore", under="ignore"):
        z = eps / np.sqrt(sigma2)
        half_log_s2 = 0.5 * np.log(sigma2)
    big = np.isinf(z)
    if big.any():
        z = np.where(big, 0.0, z)
    if dist == "normal":
        core = std_normal_logpdf(z)
    else:
        # M9 with the law's own normalizing constant ln f(0; ν) (``laws.std_t_logpdf``); the single-branch
        # log1p(z²/(ν−2)) is exact while z²/(ν−2) is finite, otherwise the law's overflow-safe kernel is used.
        # (3× faster than the law kernel on the QMLE hot path; equal to it within a few ulps, tested.)
        with np.errstate(over="ignore", invalid="ignore"):
            r2 = z * z / (nu - 2.0)
        if np.all(r2 < _R2_SAFE):
            core = std_t_logpdf(0.0, nu) - 0.5 * (nu + 1.0) * np.log1p(r2)
        else:
            core = std_t_logpdf(z, nu)
    out = np.asarray(core, dtype=np.float64) - half_log_s2
    if big.any():
        out = np.where(big, -np.inf, out)
    return out


def loglik_terms(eps: Any, sigma2: Any, *, dist: str = "normal", nu: Any = None) -> Any:
    """Per-observation log-likelihood terms ℓ_t = ln f(ε_t/σ_t) − ½ ln σ²_t of the innovation law (module
    docstring; claim M9 for ``"t"``). R1 over (eps, sigma2) broadcast; NaN propagates; ±inf raises naming the
    argument; σ² ≤ 0 raises naming ``sigma2``."""
    lw = law(dist, nu)
    nu_f = None if dist == "normal" else lw.nu
    scalar = all_scalar(eps, sigma2)
    e = _real_array(eps, "eps")
    s2 = _real_array(sigma2, "sigma2")
    with np.errstate(invalid="ignore"):
        bad = s2 <= 0.0
    if bad.any():
        raise ValueError(f"sigma2 must be > 0 (a conditional variance), got {float(s2[bad].ravel()[0])!r}")
    try:
        e, s2 = np.broadcast_arrays(e, s2)
    except ValueError:
        raise ValueError(f"eps of shape {e.shape} and sigma2 of shape {s2.shape} do not broadcast") from None
    return to_output(_terms_unchecked(e, s2, dist, nu_f), scalar)


def kappa_minus(dist: str = "normal", nu: Any = None) -> float:
    """κ⁻ = E[z²·1(z < 0)] of the standardized innovation law (= ½ for ``"normal"`` and ``"t"``; ERRATA GV-07),
    read from the law's ``second_moment_negative()``."""
    return float(law(dist, nu).second_moment_negative())


def standardized_draws(rng: np.random.Generator, size: Any, *, dist: str = "normal", nu: Any = None) -> np.ndarray:
    """``size`` standardized innovations (E z = 0, Var z = 1) drawn from ``rng`` with the law's normative sampler
    (module docstring). ``rng`` must be a ``numpy.random.Generator`` (advanced in place)."""
    if not isinstance(rng, np.random.Generator):
        raise ValueError(f"rng must be a numpy.random.Generator (dlab._util.rng.make_rng), got {_short(rng)}")
    lw = law(dist, nu)
    return np.asarray(lw.rvs(size, seed=rng), dtype=np.float64)

