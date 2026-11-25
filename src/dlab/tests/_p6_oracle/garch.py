"""GARCH-family reference implementations for the Phase 6 tests (sub-gate G0-garch; contract §1.4).

Purpose
    The independent golden source for B4 (``dlab.volforecast`` core: recursions, GARCH family, EWMA, QMLE)
    and for B1's G-BIC row. Ported from the contract readers' scripts
    ``p6_design/econ_volforecast/vf_oracle.py``, ``g04_garch.py``, ``g05_recovery.py`` and
    ``g09_pq_lfilter.py`` (contract Appendix B), with the VF4 warning-safety rules of the critic probe
    ``critic/fa1_qmle.py`` (the Revision 2 addition ``garch.qmle``). Contents:

    * the ``arch``-style backcast (weights 0.94^i / Σ, τ = min(75, n));
    * **Python-loop** variance recursions for ARCH(p), GARCH(p, q), GJR(p, o, q) and EWMA (the reference
      every fast path is judged against), and a separate ``scipy.signal.lfilter`` / ``lfiltic``
      transcription (reader ``g09``) that the self-test pins to the loop;
    * Gaussian and standardized-t log-likelihood terms (spec §3.9 claim M9);
    * persistence with κ⁻ = E[z²·1(z<0)] (ERRATA GV-07), σ̄², half-life, the closed-form h-step forecast and
      total variance, the general GARCH(p, o, q) forecast recursion, the news-impact curve;
    * EWMA weights and window statistics;
    * a warning-safe SLSQP QMLE in natural parameters on RMS-scaled data (contract VF4: ``np.errstate``,
      the finite penalty, ``LinearConstraint``, recorded optimizer warnings) with non-robust and
      Bollerslev-Wooldridge standard errors (VF5; finite-difference Hessian with Richardson
      extrapolation by default), information criteria and ``bic_pct`` (GV-10);
    * seeded loop simulation (the readers' recipe, reproduced draw for draw) and a vectorized Monte Carlo
      forecast;
    * the GV-07 standardized skew-normal: P(z<0) and κ⁻ by quadrature and in closed form (Owen's T);
    * the G-RECOV Bonferroni / binomial band constants (GV-27).

Conventions (the ``arch`` package's; contract VF3 / VF14, ERRATA MS-32)
    * Orders: ``p`` = number of ARCH ε² lags (p ≥ 1), ``o`` = number of asymmetric (GJR) lags (o ≤ p),
      ``q`` = number of GARCH σ² lags (q = 0 is ARCH(p)).
    * Parameter names ``mu``, ``omega``, ``alpha[i]``, ``gamma[i]``, ``beta[j]``, ``nu`` (in that order).
    * Backcast bc = Σ_{i<τ} w_i ε²_{i+1}, w_i = 0.94^i / Σ_{j<τ} 0.94^j, τ = min(75, n), from the series'
      own first τ observations. Pre-sample ε² = σ² = bc; pre-sample ε²·1(ε<0) = bc/2 (``neg_bc``).
      With ``mean="constant"`` the backcast is taken once from r − r̄ (the sample mean, i.e. the starting
      μ) and held fixed while μ varies (VF3).
    * Variance paths are indexed σ²_1 … σ²_n (array index t holds σ²_{t+1}); ``include_next=True``
      appends σ²_{n+1}, the one-step forecast at origin n (data up to and including r_n).

Equations
    σ²_t = ω + Σ_{i=1}^{p} α_i ε²_{t−i} + Σ_{i=1}^{o} γ_i ε²_{t−i}·1(ε_{t−i}<0) + Σ_{j=1}^{q} β_j σ²_{t−j}
    EWMA: σ²_1 = bc, σ²_t = λ σ²_{t−1} + (1 − λ) ε²_{t−1}
    ℓ_t (normal) = −½ [ln 2π + ln σ²_t + ε²_t/σ²_t]
    ℓ_t (std-t)  = lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ ln(π(ν−2)) − ½ ln σ²_t − (ν+1)/2 · ln(1 + ε²_t/(σ²_t(ν−2)))
    P = Σα + κ⁻Σγ + Σβ;  σ̄² = ω/(1 − P);  half-life = ln ½ / ln P
    E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²);  TV(H) = H σ̄² + (σ²_{t+1} − σ̄²)(1 − P^H)/(1 − P)
    general recursion: E_t ε²_{t+k} = E_t σ²_{t+k}, E_t ε²_{t+k}·1(ε_{t+k}<0) = κ⁻ E_t σ²_{t+k} for k ≥ 1
    NIC(e) = ω + (α + γ·1(e<0)) e² + β σ²_prev (σ²_prev = σ̄² by default)
    EWMA weights w_k = (1 − λ) λ^{k−1}, Σ_{k≤n} w_k = 1 − λⁿ
    scale identity (GV-10): ℓ(c·r; c²ω) = ℓ(r; ω) − n ln c;  bic_pct = bic_dec + 2n ln 100
    skew-normal X (pdf 2φ(x)Φ(ax)), z = (X − m)/sd: P(z<0) = Φ(m) − 2T(m, a);
    E[X·1(X<c)] = −2φ(c)Φ(ac) + √(2/π)·δ·Φ(c√(1+a²));
    E[X²·1(X<c)] = −2cφ(c)Φ(ac) + P(X<c) − a/(π(1+a²))·exp(−(1+a²)c²/2);  κ⁻ = E[(X − m)²·1(X<m)]/sd²

Units
    Returns decimal log returns; variances decimal² per session (unannualized); ω decimal² per session;
    α, γ, β dimensionless; μ decimal per session; ν degrees of freedom; log-likelihoods on the returns as
    given. ``SESSIONS_PER_YEAR`` (A = 252) is display annualization only.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (G-REC, G-UNC, G-FC, G-NIC, G-EWMA,
    G-SCALE, G-RECOV, G-GV07, G-BIC) plus the §5.4 backcast look-ahead row (VF3-LOOKAHEAD) to its setup,
    its values **stored by recomputation** (generated with this module's functions on numpy 2.5.5 /
    scipy 1.18.1 and pasted at full precision, never typed from the contract's printed digits), the
    contract's printed digits (``printed``: documentation, compared only at their printed precision),
    the provenance label and the ERRATA ids. ``tests/infra/test_p6_oracle_garch.py`` recomputes every
    deterministic value inside the test. MC and Measured entries are documentation and are asserted
    only within Monte Carlo bands.

Limitations
    Slow by design: the loop recursions are O(n·(p + o + q)) Python loops (≈ 10 ms per lag at n 5000);
    ``qmle`` optimizes on the ``lfilter`` path (≈ 0.03–0.35 s per fit at n 5000). Only symmetric innovation
    laws (normal, standardized t) are fitted; κ⁻ is an explicit argument wherever persistence enters, so a
    skewed law (the GV-07 skew-normal) can be used in forecasts and Monte Carlo but not in ``qmle``. The
    standard errors are finite-difference values: ≤ 2.3e-6 relative from complex-step derivatives with
    the default Richardson Hessian, ≈ 2e-5 to 5e-5 with the reader's plain four-point recipe at rel_h 1e-4
    (measured, n 1000–5000). ``qmle`` returns the optimizer's best point: agreement with another optimizer
    (or with scipy 1.11 vs 1.18 SLSQP) is a log-likelihood / SE-band statement, never a parameter identity
    at 1e-10 (contract §13.4).

Sources: Phase 6 interface contract §0.3 VF3–VF6, VF14, §1.4, §2.4 (G-BIC), §5.2–§5.4, Appendix A,
    Appendix B; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9, §6 A11, §9.1, §9.4, §9.5 (claim M9);
    SPEC_DERIVATIVES_LAB §3.10; ERRATA GV-07, GV-10, GV-15, GV-27, MS-32.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, optimize, signal, stats
from scipy.special import gammaln, ndtr, owens_t

__all__ = [
    # constants
    "SESSIONS_PER_YEAR", "BACKCAST_TAU", "BACKCAST_LAMBDA", "PENALTY", "PERSISTENCE_MARGIN", "LN2PI",
    "KAPPA_MINUS_SYMMETRIC", "PCT_SCALE",
    # parameters
    "param_names", "unpack", "unpack_vector", "model_id",
    # backcast and recursions
    "backcast_weights", "backcast", "garch_loop", "ewma_loop", "garch_lfilter",
    # likelihoods
    "normal_loglik_terms", "std_t_loglik_terms", "loglik_terms", "filter_variance", "loglik",
    "information_criteria", "bic_pct", "std_t_abs_moment",
    # moments, forecasts, NIC, EWMA
    "kappa_minus", "persistence", "unconditional_variance", "half_life", "annualized_vol", "moments",
    "forecast_closed", "total_variance_closed", "forecast_recursion", "history_from_filter",
    "forecast_from_returns", "news_impact", "nic_slope_ratio", "ewma_weights", "ewma_window_stats",
    # skew-normal (GV-07)
    "skewnorm_standardized", "skewnorm_standardized_closed", "skewnorm_standardized_shift",
    "skewnorm_standardized_draws",
    # estimation
    "start_grid", "ScaledProblem", "qmle", "standard_errors",
    # simulation and Monte Carlo
    "normal_draws", "std_t_draws", "simulate", "mc_forecast",
    # recovery bands (GV-27)
    "recovery_bands",
    # goldens
    "Golden", "GOLDENS",
]

#: display annualization A (sessions per year; contract VF2) — display only, never in a variance unit
SESSIONS_PER_YEAR = 252
#: backcast window and decay (``arch`` convention; contract VF3)
BACKCAST_TAU = 75
BACKCAST_LAMBDA = 0.94
#: finite objective penalty in scaled units (contract VF4; never +inf / NaN, which SLSQP cannot use)
PENALTY = 1e12
#: persistence constraint α + κ⁻γ + β ≤ 1 − PERSISTENCE_MARGIN (contract VF4)
PERSISTENCE_MARGIN = 1e-6
#: ×100 percent-return scale (bic_pct and ℓ_pct only; GV-10)
PCT_SCALE = 100.0
LN2PI = math.log(2.0 * math.pi)
#: κ⁻ = E[z²·1(z<0)] of any symmetric unit-variance law (normal, standardized t)
KAPPA_MINUS_SYMMETRIC = 0.5

_DISTS = ("normal", "t")
_MEANS = ("zero", "constant")


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


def _as_1d(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


# ============================================================================================= #
# parameters
# ============================================================================================= #
def _check_spec(p: int, o: int, q: int, dist: str, mean: str) -> None:
    for nm, v in (("p", p), ("o", o), ("q", q)):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 0:
            raise ValueError(f"{nm} must be a non-negative int")
    if p < 1:
        raise ValueError("p must be >= 1 (arch convention: at least one ARCH lag; ERRATA MS-32)")
    if o > p:
        raise ValueError("o must be <= p")
    if dist not in _DISTS:
        raise ValueError(f"dist must be one of {_DISTS}")
    if mean not in _MEANS:
        raise ValueError(f"mean must be one of {_MEANS}")


def param_names(p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
                mean: str = "zero") -> tuple[str, ...]:
    """Parameter names in ``arch`` order: [mu], omega, alpha[1..p], gamma[1..o], beta[1..q], [nu]."""
    _check_spec(p, o, q, dist, mean)
    names = ["mu"] if mean == "constant" else []
    names.append("omega")
    names += [f"alpha[{i}]" for i in range(1, p + 1)]
    names += [f"gamma[{i}]" for i in range(1, o + 1)]
    names += [f"beta[{j}]" for j in range(1, q + 1)]
    if dist == "t":
        names.append("nu")
    return tuple(names)


def model_id(p: int = 1, o: int = 0, q: int = 1, dist: str = "normal") -> str:
    """Contract VF14 id: ``arch{p}-{dist}`` (o = q = 0), ``garch{p}{q}-{dist}`` (o = 0),
    ``gjr{p}{q}-{dist}`` (o ≥ 1)."""
    _check_spec(p, o, q, dist, "zero")
    if o == 0 and q == 0:
        return f"arch{p}-{dist}"
    if o == 0:
        return f"garch{p}{q}-{dist}"
    return f"gjr{p}{q}-{dist}"


def unpack_vector(params, names: Sequence[str]) -> list[float]:
    """Parameter values in ``names`` order from a mapping (``arch`` names) or a sequence."""
    if isinstance(params, Mapping):
        miss = [nm for nm in names if nm not in params]
        if miss:
            raise ValueError(f"params is missing {miss}")
        return [float(params[nm]) for nm in names]
    v = [float(x) for x in np.asarray(params, dtype=float).ravel()]
    if len(v) != len(names):
        raise ValueError(f"params needs {len(names)} values {tuple(names)}, got {len(v)}")
    return v


def unpack(params, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
           mean: str = "zero") -> dict[str, Any]:
    """Split a parameter mapping (``arch`` names) or a sequence (``param_names`` order) into
    ``{"mu", "omega", "alpha", "gamma", "beta", "nu"}`` (tuples for the lag coefficients; mu 0.0 for a
    zero mean, nu None for the normal law)."""
    names = param_names(p, o, q, dist, mean)
    d = dict(zip(names, unpack_vector(params, names)))
    return {"mu": d.get("mu", 0.0), "omega": d["omega"],
            "alpha": tuple(d[f"alpha[{i}]"] for i in range(1, p + 1)),
            "gamma": tuple(d[f"gamma[{i}]"] for i in range(1, o + 1)),
            "beta": tuple(d[f"beta[{j}]"] for j in range(1, q + 1)),
            "nu": d.get("nu")}


# ============================================================================================= #
# backcast and recursions
# ============================================================================================= #
def backcast_weights(n: int, *, tau: int = BACKCAST_TAU, lam: float = BACKCAST_LAMBDA) -> np.ndarray:
    """w_i = λ^i / Σ_{j<m} λ^j, i = 0..m−1, m = min(τ, n) (contract VF3; ``arch`` default τ 75, λ .94)."""
    m = min(int(tau), int(n))
    if m < 1:
        raise ValueError("n and tau must be >= 1")
    w = lam ** np.arange(m)
    return w / w.sum()


def backcast(eps, *, tau: int = BACKCAST_TAU, lam: float = BACKCAST_LAMBDA) -> float:
    """bc = Σ_{i<m} w_i ε²_{i+1} over the series' own first m = min(τ, n) observations (VF3)."""
    e = _as_1d(eps, "eps")
    w = backcast_weights(e.size, tau=tau, lam=lam)
    return float(np.sum(e[:w.size] ** 2 * w))


def garch_loop(eps, omega: float, alpha: Sequence[float] = (), gamma: Sequence[float] = (),
               beta: Sequence[float] = (), *, bc: float | None = None, neg_bc: float | None = None,
               include_next: bool = False) -> np.ndarray:
    """Python-loop GARCH(p, o, q) variance recursion (the oracle's reference form).

    σ²_t = ω + Σ_i α_i ε²_{t−i} + Σ_i γ_i ε²_{t−i}·1(ε_{t−i}<0) + Σ_j β_j σ²_{t−j}, t = 1..n
    (t = n + 1 appended when ``include_next``). Pre-sample ε² = σ² = ``bc`` (default: ``backcast(eps)``),
    pre-sample ε²·1(ε<0) = ``neg_bc`` (default bc/2, ``arch``). Terms are added in the order ω, α, γ, β.
    ARCH(p): ``beta=()``; EWMA: use ``ewma_loop`` (σ²_1 = bc exactly)."""
    e = _as_1d(eps, "eps").tolist()
    b = backcast(eps) if bc is None else float(bc)
    nb = 0.5 * b if neg_bc is None else float(neg_bc)
    al = [float(a) for a in alpha]
    ga = [float(g) for g in gamma]
    be = [float(x) for x in beta]
    w = float(omega)
    n = len(e)
    m = n + 1 if include_next else n
    s2: list[float] = [0.0] * m
    for t in range(m):          # s2[t] holds sigma^2_{t+1}; eps_{t+1-i} is e[t - i]
        v = w
        for i, a in enumerate(al, start=1):
            k = t - i
            v += a * (b if k < 0 else e[k] * e[k])
        for i, g in enumerate(ga, start=1):
            k = t - i
            v += g * (nb if k < 0 else (e[k] * e[k] if e[k] < 0.0 else 0.0))
        for j, bj in enumerate(be, start=1):
            k = t - j
            v += bj * (b if k < 0 else s2[k])
        s2[t] = v
    return np.array(s2)


def ewma_loop(eps, lam: float = BACKCAST_LAMBDA, *, bc: float | None = None,
              include_next: bool = False) -> np.ndarray:
    """EWMA loop: σ²_1 = bc (default ``backcast(eps)``), σ²_t = λ σ²_{t−1} + (1 − λ) ε²_{t−1} (VF3)."""
    e = _as_1d(eps, "eps").tolist()
    b = backcast(eps) if bc is None else float(bc)
    lam = float(lam)
    m = len(e) + 1 if include_next else len(e)
    s2 = [0.0] * m
    s2[0] = b
    for t in range(1, m):
        s2[t] = lam * s2[t - 1] + (1.0 - lam) * (e[t - 1] * e[t - 1])
    return np.array(s2)


def garch_lfilter(eps, omega: float, alpha: Sequence[float] = (), gamma: Sequence[float] = (),
                  beta: Sequence[float] = (), *, bc: float | None = None, neg_bc: float | None = None,
                  include_next: bool = False) -> np.ndarray:
    """The same recursion through ``scipy.signal.lfilter`` with ``lfiltic`` pre-sample state (reader
    ``g09_pq_lfilter.py``, extended to γ terms). The oracle's fast path (``qmle``); the self-test pins it
    to ``garch_loop`` at rtol 1e-13."""
    e = _as_1d(eps, "eps")
    b = backcast(e) if bc is None else float(bc)
    nb = 0.5 * b if neg_bc is None else float(neg_bc)
    n = e.size
    m = n + 1 if include_next else n
    e2 = e * e
    neg = np.where(e < 0.0, e2, 0.0)
    x = np.full(m, float(omega))
    for i, a in enumerate(alpha, start=1):
        x += float(a) * np.concatenate([np.full(i, b), e2])[:m]
    for i, g in enumerate(gamma, start=1):
        x += float(g) * np.concatenate([np.full(i, nb), neg])[:m]
    if len(beta) == 0:
        return x
    a_coef = np.concatenate([[1.0], -np.asarray(beta, dtype=float)])
    zi = signal.lfiltic([1.0], a_coef, y=[b] * len(beta))
    y, _ = signal.lfilter([1.0], a_coef, x, zi=zi)
    return y


# ============================================================================================= #
# likelihoods
# ============================================================================================= #
def normal_loglik_terms(eps, sigma2) -> np.ndarray:
    """ℓ_t = −½ [ln 2π + ln σ²_t + ε²_t/σ²_t]."""
    e = np.asarray(eps, dtype=float)
    s2 = np.asarray(sigma2, dtype=float)
    return -0.5 * (LN2PI + np.log(s2) + e * e / s2)


def std_t_loglik_terms(eps, sigma2, nu: float) -> np.ndarray:
    """Standardized-t (unit variance, ν > 2) terms, spec §3.9 claim M9:
    lnΓ((ν+1)/2) − lnΓ(ν/2) − ½ ln(π(ν−2)) − ½ ln σ²_t − (ν+1)/2 · ln(1 + ε²_t/(σ²_t(ν−2)))."""
    e = np.asarray(eps, dtype=float)
    s2 = np.asarray(sigma2, dtype=float)
    nu = float(nu)
    c = gammaln((nu + 1.0) / 2.0) - gammaln(nu / 2.0) - 0.5 * np.log(np.pi * (nu - 2.0))
    return c - 0.5 * np.log(s2) - (nu + 1.0) / 2.0 * np.log1p(e * e / (s2 * (nu - 2.0)))


def loglik_terms(eps, sigma2, *, dist: str = "normal", nu: float | None = None) -> np.ndarray:
    """Per-observation ℓ_t for ``dist`` "normal" or "t" (``nu`` required)."""
    if dist == "normal":
        return normal_loglik_terms(eps, sigma2)
    if dist == "t":
        if nu is None:
            raise ValueError("nu is required for dist='t'")
        return std_t_loglik_terms(eps, sigma2, nu)
    raise ValueError(f"dist must be one of {_DISTS}")


def filter_variance(returns, params, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
                    mean: str = "zero", bc: float | None = None,
                    method: str = "loop") -> dict[str, Any]:
    """Filter a return series at fixed parameters.

    ε = r − μ (constant mean) or r. bc default: ``backcast(r − r̄)`` for a constant mean (VF3: the
    sample-mean residuals, fixed in μ), ``backcast(r)`` otherwise. ``method`` "loop" (reference) or
    "lfilter". Returns ``eps``, ``sigma2`` (σ²_1..σ²_n), ``sigma2_next`` (σ²_{n+1}), ``backcast``,
    ``terms`` (per-observation ℓ_t), ``loglik`` (Σ ℓ_t), ``std_resid``."""
    r = _as_1d(returns, "returns")
    d = unpack(params, p=p, o=o, q=q, dist=dist, mean=mean)
    eps = r - d["mu"] if mean == "constant" else r.copy()
    if bc is None:
        bc = backcast(r - r.mean()) if mean == "constant" else backcast(r)
    if method == "loop":
        s2_all = garch_loop(eps, d["omega"], d["alpha"], d["gamma"], d["beta"], bc=bc,
                            include_next=True)
    elif method == "lfilter":
        s2_all = garch_lfilter(eps, d["omega"], d["alpha"], d["gamma"], d["beta"], bc=bc,
                               include_next=True)
    else:
        raise ValueError("method must be 'loop' or 'lfilter'")
    s2 = s2_all[:-1]
    terms = loglik_terms(eps, s2, dist=dist, nu=d["nu"])
    return {"eps": eps, "sigma2": s2, "sigma2_next": float(s2_all[-1]), "backcast": float(bc),
            "terms": terms, "loglik": float(np.sum(terms)), "std_resid": eps / np.sqrt(s2)}


def loglik(returns, params, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
           mean: str = "zero", bc: float | None = None, method: str = "loop") -> float:
    """Σ ℓ_t at fixed parameters (``filter_variance``)."""
    return filter_variance(returns, params, p=p, o=o, q=q, dist=dist, mean=mean, bc=bc,
                           method=method)["loglik"]


def bic_pct(bic_dec: float, n: int) -> float:
    """BIC on ×100 returns: bic_dec + 2n ln 100 (ERRATA GV-10)."""
    return bic_dec + 2.0 * n * math.log(PCT_SCALE)


def information_criteria(loglik_value: float, k: int, n: int) -> dict[str, float]:
    """AIC = −2ℓ + 2k; BIC = −2ℓ + k ln n; bic_pct = BIC + 2n ln 100 (GV-10: ℓ_pct = ℓ_dec − n ln 100)."""
    aic = -2.0 * loglik_value + 2.0 * k
    bic = -2.0 * loglik_value + k * math.log(n)
    return {"aic": aic, "bic": bic, "bic_pct": bic_pct(bic, n)}


def std_t_abs_moment(nu: float) -> float:
    """E|z| of the standardized t (spec §3.9 claim M9): 2√(ν−2) Γ((ν+1)/2) / ((ν−1) Γ(ν/2) √π)."""
    nu = float(nu)
    return 2.0 * math.sqrt(nu - 2.0) * math.exp(math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2)) \
        / ((nu - 1.0) * math.sqrt(math.pi))


# ============================================================================================= #
# moments, forecasts, news impact, EWMA
# ============================================================================================= #
def kappa_minus(dist: str = "normal", nu: float | None = None) -> float:
    """κ⁻ = E[z²·1(z<0)] = ½ for the symmetric laws fitted here (normal, standardized t; GV-07)."""
    if dist not in _DISTS:
        raise ValueError(f"dist must be one of {_DISTS}")
    return KAPPA_MINUS_SYMMETRIC


def persistence(alpha: Sequence[float] = (), gamma: Sequence[float] = (), beta: Sequence[float] = (),
                *, kappa_minus: float = KAPPA_MINUS_SYMMETRIC) -> float:
    """P = Σα + κ⁻Σγ + Σβ (ERRATA GV-07: κ⁻, not P(z<0))."""
    return float(sum(alpha) + kappa_minus * sum(gamma) + sum(beta))


def unconditional_variance(omega: float, P: float) -> float:
    """σ̄² = ω/(1 − P); NaN for P ≥ 1 (integrated)."""
    return float(omega / (1.0 - P)) if P < 1.0 else float("nan")


def half_life(P: float) -> float:
    """ln ½ / ln P for 0 < P < 1; NaN otherwise."""
    return float(math.log(0.5) / math.log(P)) if 0.0 < P < 1.0 else float("nan")


def annualized_vol(variance_per_session: float, A: float = SESSIONS_PER_YEAR) -> float:
    """√(A·σ²) (display only; A names its sessions per year)."""
    return float(math.sqrt(A * variance_per_session))


def moments(params, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
            mean: str = "zero", kappa: float | None = None) -> dict[str, float]:
    """``persistence``, ``unconditional_variance``, ``half_life`` and ``kappa_minus`` of a parameter set
    (the oracle for ``volforecast.garch.garch_moments``); κ⁻ defaults to the law's (½)."""
    d = unpack(params, p=p, o=o, q=q, dist=dist, mean=mean)
    k = kappa_minus(dist) if kappa is None else float(kappa)
    P = persistence(d["alpha"], d["gamma"], d["beta"], kappa_minus=k)
    return {"persistence": P, "unconditional_variance": unconditional_variance(d["omega"], P),
            "half_life": half_life(P), "kappa_minus": k}


def forecast_closed(sigma2_next: float, omega: float, P: float, horizon: int) -> np.ndarray:
    """E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²), h = 1..H (ARCH(1), GARCH(1,1), GJR(1,1); P < 1)."""
    if not P < 1.0:
        raise ValueError("forecast_closed needs P < 1 (use forecast_recursion)")
    vbar = omega / (1.0 - P)
    h = np.arange(1, int(horizon) + 1)
    return vbar + P ** (h - 1) * (sigma2_next - vbar)


def total_variance_closed(sigma2_next: float, omega: float, P: float, horizon: int) -> np.ndarray:
    """TV(H) = H σ̄² + (σ²_{t+1} − σ̄²)(1 − P^H)/(1 − P), H = 1..horizon (P < 1)."""
    if not P < 1.0:
        raise ValueError("total_variance_closed needs P < 1")
    vbar = omega / (1.0 - P)
    H = np.arange(1, int(horizon) + 1)
    return H * vbar + (sigma2_next - vbar) * (1.0 - P ** H) / (1.0 - P)


def forecast_recursion(omega: float, alpha: Sequence[float] = (), gamma: Sequence[float] = (),
                       beta: Sequence[float] = (), *, e2_hist: Sequence[float],
                       sigma2_hist: Sequence[float] = (), neg_hist: Sequence[float] | None = None,
                       horizon: int, kappa_minus: float = KAPPA_MINUS_SYMMETRIC) -> np.ndarray:
    """General GARCH(p, o, q) h-step forecast E_t σ²_{t+h}, h = 1..H (contract VF6).

    ``e2_hist`` (ε²), ``neg_hist`` (ε²·1(ε<0); needed when γ is non-empty) and ``sigma2_hist`` (σ²) are
    chronological, the last element at the origin t (lengths ≥ p, o, q). E_t σ²_{t+1} is the data
    recursion; for k ≥ 1, E_t ε²_{t+k} = E_t σ²_{t+k} and E_t ε²_{t+k}·1(·) = κ⁻ E_t σ²_{t+k}."""
    e2 = [float(v) for v in e2_hist]
    s2 = [float(v) for v in sigma2_hist]
    ng = [float(v) for v in neg_hist] if neg_hist is not None else []
    if len(e2) < len(alpha) or len(s2) < len(beta) or len(ng) < len(gamma):
        raise ValueError("history shorter than the model's lags")
    out = []
    for _ in range(int(horizon)):
        v = float(omega)
        for i, a in enumerate(alpha, start=1):
            v += float(a) * e2[-i]
        for i, g in enumerate(gamma, start=1):
            v += float(g) * ng[-i]
        for j, b in enumerate(beta, start=1):
            v += float(b) * s2[-j]
        out.append(v)
        e2.append(v)
        ng.append(kappa_minus * v)
        s2.append(v)
    return np.array(out)


def history_from_filter(eps, sigma2, *, bc: float, neg_bc: float | None = None,
                        lags: int) -> dict[str, list[float]]:
    """The last ``lags`` values of ε², ε²·1(ε<0) and σ² (chronological, ending at the origin), padded on
    the left with the pre-sample values (bc, bc/2, bc) when the sample is shorter than ``lags``."""
    e = np.asarray(eps, dtype=float)
    s = np.asarray(sigma2, dtype=float)
    nb = 0.5 * bc if neg_bc is None else neg_bc
    pad = max(0, lags - e.size)
    e2 = [bc] * pad + (e * e).tolist()
    ng = [nb] * pad + np.where(e < 0.0, e * e, 0.0).tolist()
    s2 = [bc] * pad + s.tolist()
    return {"e2_hist": e2[-lags:], "neg_hist": ng[-lags:], "sigma2_hist": s2[-lags:]}


def forecast_from_returns(returns, params, horizon: int, *, p: int = 1, o: int = 0, q: int = 1,
                          dist: str = "normal", mean: str = "zero", bc: float | None = None,
                          kappa_minus: float = KAPPA_MINUS_SYMMETRIC) -> dict[str, Any]:
    """Filter (loop) at fixed parameters, then forecast from the origin n: ``variance`` (E σ²_{n+h}),
    ``total_variance`` (cumsum), ``sigma2_next`` (σ²_{n+1} of the filter; equals variance[0]),
    ``backcast``. The oracle for ``volforecast.garch.forecast_with_params`` (method "analytic")."""
    f = filter_variance(returns, params, p=p, o=o, q=q, dist=dist, mean=mean, bc=bc)
    d = unpack(params, p=p, o=o, q=q, dist=dist, mean=mean)
    hist = history_from_filter(f["eps"], f["sigma2"], bc=f["backcast"], lags=max(p, o, q, 1))
    path = forecast_recursion(d["omega"], d["alpha"], d["gamma"], d["beta"], horizon=horizon,
                              kappa_minus=kappa_minus, **hist)
    return {"variance": path, "total_variance": np.cumsum(path), "sigma2_next": f["sigma2_next"],
            "backcast": f["backcast"], "filter": f}


def news_impact(eps, omega: float, alpha: float, gamma: float = 0.0, beta: float = 0.0, *,
                sigma2_prev: float | None = None,
                kappa_minus: float = KAPPA_MINUS_SYMMETRIC) -> np.ndarray:
    """NIC(e) = ω + (α + γ·1(e<0)) e² + β σ²_prev, σ²_prev default σ̄² (contract §5.3)."""
    e = np.asarray(eps, dtype=float)
    if sigma2_prev is None:
        sigma2_prev = unconditional_variance(omega, persistence((alpha,), (gamma,), (beta,),
                                                                kappa_minus=kappa_minus))
    return omega + (alpha + gamma * (e < 0.0)) * e * e + beta * sigma2_prev


def nic_slope_ratio(e: float, omega: float, alpha: float, gamma: float, beta: float, *,
                    h: float = 1e-4) -> float:
    """|dNIC/de at −e| / |dNIC/de at +e| by central differences (exact for the quadratic arms up to
    rounding; = (α + γ)/α). Reader ``g04_garch.py`` §5."""
    def nic(x):
        return float(news_impact(x, omega, alpha, gamma, beta))
    sl = (nic(-e + h) - nic(-e - h)) / (2.0 * h)
    sr = (nic(e + h) - nic(e - h)) / (2.0 * h)
    return abs(sl) / abs(sr)


def ewma_weights(lam: float, n: int) -> np.ndarray:
    """w_k = (1 − λ) λ^{k−1}, k = 1..n."""
    k = np.arange(1, int(n) + 1)
    return (1.0 - lam) * lam ** (k - 1)


def ewma_window_stats(lam: float) -> dict[str, float]:
    """effective_window 1/(1 − λ), centre_of_mass λ/(1 − λ), weight_half_life ln ½ / ln λ."""
    return {"effective_window": 1.0 / (1.0 - lam), "centre_of_mass": lam / (1.0 - lam),
            "weight_half_life": math.log(0.5) / math.log(lam)}


# ============================================================================================= #
# standardized skew-normal (test-only law of ERRATA GV-07)
# ============================================================================================= #
def skewnorm_standardized_shift(a: float) -> tuple[float, float]:
    """(m, sd) of skew-normal(a): m = δ√(2/π), sd = √(1 − m²), δ = a/√(1 + a²)."""
    a = float(a)
    dlt = a / math.sqrt(1.0 + a * a)
    m = dlt * math.sqrt(2.0 / math.pi)
    return m, math.sqrt(1.0 - m * m)


def skewnorm_standardized(a: float) -> dict[str, float]:
    """Moments of z = (X − m)/sd, X ~ skew-normal(a), by quadrature on the standardized density (reader
    ``g04_garch.py`` §7): ``P_neg`` = P(z<0), ``kappa_minus`` = E[z²·1(z<0)], ``mean`` and ``var``
    (0 and 1 up to quadrature error), plus ``P_neg_owens`` = Φ(m) − 2T(m, a) (Owen's T)."""
    a = float(a)
    m, sd = skewnorm_standardized_shift(a)

    def f(x):
        return stats.skewnorm.pdf(x * sd + m, a) * sd

    kw = {"epsabs": 0.0, "epsrel": 1e-13, "limit": 200}
    p_neg = integrate.quad(f, -np.inf, 0.0, **kw)[0]
    k_neg = integrate.quad(lambda x: x * x * f(x), -np.inf, 0.0, **kw)[0]
    mean_z = (integrate.quad(lambda x: x * f(x), -np.inf, 0.0, **kw)[0]
              + integrate.quad(lambda x: x * f(x), 0.0, np.inf, **kw)[0])
    var_z = k_neg + integrate.quad(lambda x: x * x * f(x), 0.0, np.inf, **kw)[0]
    p_owens = float(ndtr(m) - 2.0 * owens_t(m, a))
    return {"delta": a / math.sqrt(1.0 + a * a), "mean_shift": m, "sd": sd, "P_neg": p_neg,
            "kappa_minus": k_neg, "mean": mean_z, "var": var_z, "P_neg_owens": p_owens}


def skewnorm_standardized_closed(a: float) -> dict[str, float]:
    """P(z<0) and κ⁻ = E[z²·1(z<0)] of the standardized skew-normal in closed form (no quadrature):
    with X ~ 2φ(x)Φ(ax), c = m, s = √(1 + a²), δ = a/s:
    P0 = Φ(c) − 2T(c, a); P1 = E[X·1(X<c)] = −2φ(c)Φ(ac) + √(2/π)δΦ(cs);
    P2 = E[X²·1(X<c)] = −2cφ(c)Φ(ac) + P0 − a/(π s²)·exp(−s²c²/2); κ⁻ = (P2 − 2cP1 + c²P0)/sd²."""
    a = float(a)
    m, sd = skewnorm_standardized_shift(a)
    s = math.sqrt(1.0 + a * a)
    c = m
    phi_c = math.exp(-0.5 * c * c) / math.sqrt(2.0 * math.pi)
    P0 = float(ndtr(c) - 2.0 * owens_t(c, a))
    P1 = float(-2.0 * phi_c * ndtr(a * c) + math.sqrt(2.0 / math.pi) * (a / s) * ndtr(c * s))
    P2 = float(-2.0 * c * phi_c * ndtr(a * c) + P0 - a / (math.pi * s * s) * math.exp(-0.5 * s * s * c * c))
    return {"P_neg": P0, "kappa_minus": (P2 - 2.0 * c * P1 + c * c * P0) / (sd * sd)}


def skewnorm_standardized_draws(rng: np.random.Generator, a: float, size) -> np.ndarray:
    """Standardized skew-normal draws (reader recipe: ``skewnorm.rvs(..., random_state=rng)``)."""
    m, sd = skewnorm_standardized_shift(a)
    return (stats.skewnorm.rvs(a, size=size, random_state=rng) - m) / sd


# ============================================================================================= #
# estimation (contract VF4 / VF5)
# ============================================================================================= #
def start_grid(*, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal", mean: str = "zero",
               x_mean: float = 0.0, kappa: float = KAPPA_MINUS_SYMMETRIC) -> list[np.ndarray]:
    """Deterministic start grid on RMS-scaled data (unit variance; ω₀ by variance targeting ω₀ = 1 − P₀).

    GARCH / GJR: persistence P₀ ∈ {0.90, 0.97, 0.995} × α-share α/(α+β) ∈ {0.05, 0.10, 0.20}
    (× γ₀ ∈ {0, α₀} for GJR, β₀ = P₀ − α₀ − κ⁻γ₀) × ν₀ ∈ {5, 10} for t (contract §5.3 grid);
    ARCH(p) (q = 0): Σα₀ ∈ {0.1, 0.3, 0.5, 0.7, 0.9}. Lag coefficients are split evenly over the lags."""
    names = param_names(p, o, q, dist, mean)
    combos = []
    if q == 0:
        for at in (0.1, 0.3, 0.5, 0.7, 0.9):
            for g in ((0.0, at) if o else (0.0,)):
                combos.append((at, g, 0.0))
    else:
        for P0 in (0.90, 0.97, 0.995):
            for share in (0.05, 0.10, 0.20):
                a0 = share * P0
                for g in ((0.0, a0) if o else (0.0,)):
                    combos.append((a0, g, P0 - a0 - kappa * g))
    out = []
    for at, gt, bt in combos:
        pers = at + kappa * gt + bt
        for nu0 in ((5.0, 10.0) if dist == "t" else (None,)):
            th = []
            for nm in names:
                if nm == "mu":
                    th.append(x_mean)
                elif nm == "omega":
                    th.append(max(1e-4, 1.0 - pers))
                elif nm.startswith("alpha"):
                    th.append(at / p)
                elif nm.startswith("gamma"):
                    th.append(gt / max(o, 1))
                elif nm.startswith("beta"):
                    th.append(bt / q)
                elif nm == "nu":
                    th.append(nu0)
            out.append(np.array(th, dtype=float))
    return out


class ScaledProblem:
    """The scaled QMLE problem of contract VF4: x = r/s (s = RMS of r, of r − r̄ for a constant mean),
    the scaled backcast fixed once (``backcast(x)`` or ``backcast(x − x̄)``, VF3), natural parameters
    θ_x (ω_x = ω/s², μ_x = μ/s; α, γ, β, ν unchanged; ``D`` maps θ_x → θ by elementwise product).

    ``objective(θ_x)`` is the **mean** negative log-likelihood, evaluated inside
    ``np.errstate(all="ignore")``; it returns ``PENALTY`` (finite) when any σ² ≤ 0 or any term is
    non-finite, so it never warns and never returns ±inf / NaN."""

    def __init__(self, returns, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
                 mean: str = "zero", kappa: float = KAPPA_MINUS_SYMMETRIC):
        r = _as_1d(returns, "returns")
        self.p, self.o, self.q, self.dist, self.mean, self.kappa = p, o, q, dist, mean, kappa
        self.names = param_names(p, o, q, dist, mean)
        self.n = r.size
        if mean == "constant":
            self.mu0 = float(r.mean())
            self.s = float(np.sqrt(np.mean((r - self.mu0) ** 2)))
        else:
            self.mu0 = 0.0
            self.s = float(np.sqrt(np.mean(r * r)))
        if not self.s > 0.0:
            raise ValueError("returns is a constant series (RMS 0)")
        self.r = r
        self.x = r / self.s
        self.bc_x = backcast(self.x - self.x.mean()) if mean == "constant" else backcast(self.x)
        self.D = np.ones(len(self.names))
        self.D[self.names.index("omega")] = self.s * self.s
        if mean == "constant":
            self.D[self.names.index("mu")] = self.s

    def terms(self, th) -> tuple[np.ndarray, np.ndarray]:
        """(ℓ_t on the scaled data, σ²_x path) at scaled parameters ``th`` (no errstate: callers wrap)."""
        d = unpack(th, p=self.p, o=self.o, q=self.q, dist=self.dist, mean=self.mean)
        eps = self.x - d["mu"] if self.mean == "constant" else self.x
        s2 = garch_lfilter(eps, d["omega"], d["alpha"], d["gamma"], d["beta"], bc=self.bc_x)
        return loglik_terms(eps, s2, dist=self.dist, nu=d["nu"]), s2

    def objective(self, th) -> float:
        with np.errstate(all="ignore"):
            v, s2 = self.terms(th)
            if not (np.all(s2 > 0.0) and np.all(np.isfinite(v))):
                return PENALTY
            return float(-np.mean(v))

    def loglik_scaled(self, th) -> float:
        with np.errstate(all="ignore"):
            return float(np.sum(self.terms(th)[0]))

    def bounds(self) -> list[tuple[float | None, float | None]]:
        b: list[tuple[float | None, float | None]] = []
        for nm in self.names:
            if nm == "mu":
                b.append((None, None))
            elif nm == "omega":
                b.append((1e-12, None))
            elif nm == "nu":
                b.append((2.05, 500.0))
            elif nm.startswith("gamma"):
                b.append((-1.0, 2.0))
            else:
                b.append((0.0, 1.0))
        return b

    def constraints(self) -> list[optimize.LinearConstraint]:
        """α + κ⁻γ + β ≤ 1 − PERSISTENCE_MARGIN and α_i + γ_i ≥ 0, as ``LinearConstraint`` (analytic
        Jacobian; VF4)."""
        k = len(self.names)
        row = np.zeros(k)
        for i, nm in enumerate(self.names):
            if nm.startswith(("alpha", "beta")):
                row[i] = 1.0
            elif nm.startswith("gamma"):
                row[i] = self.kappa
        cons = [optimize.LinearConstraint(row[None, :], -np.inf, 1.0 - PERSISTENCE_MARGIN)]
        for i in range(1, self.o + 1):
            r2 = np.zeros(k)
            r2[self.names.index(f"alpha[{i}]")] = 1.0
            r2[self.names.index(f"gamma[{i}]")] = 1.0
            cons.append(optimize.LinearConstraint(r2[None, :], 0.0, np.inf))
        return cons


def qmle(returns, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal", mean: str = "zero",
         starts: Sequence[Sequence[float]] | None = None, n_best: int = 3, ftol: float = 1e-12,
         maxiter: int = 1000, with_se: bool = False) -> dict[str, Any]:
    """Warning-safe SLSQP QMLE in natural parameters on RMS-scaled data (contract VF4; reader
    ``vf_oracle.fit`` with the critic's ``fa1_qmle`` safety rules).

    Problem: ``ScaledProblem`` (mean negative log-likelihood, finite ``PENALTY``, errstate). Bounds ω > 0,
    α, β ∈ [0, 1], γ ∈ [−1, 2], ν ∈ [2.05, 500]; linear constraints α + κ⁻γ + β ≤ 1 − 1e-6 and
    α_i + γ_i ≥ 0. The ``n_best`` lowest-objective starts of ``start_grid`` (or ``starts``, scaled units)
    are optimized; the best converged one wins (else the best, flagged ``converged=False``). Every
    ``minimize`` call runs under ``warnings.catch_warnings(record=True)`` with ``simplefilter("always")``;
    messages are counted in ``optimizer_warnings`` (message → count), none re-raised. Mapped back: ω·s²,
    μ·s; ℓ_dec = ℓ_x − n ln s (ℓ_x summed over the terms at the optimum).

    Returns ``params`` (arch names), ``names``, ``theta``, ``theta_scaled``, ``scale``, ``backcast``
    (decimal), ``backcast_scaled``, ``loglik``, ``loglik_scaled``, ``aic``, ``bic``, ``bic_pct``, ``k``,
    ``n``, ``converged``, ``message``, ``nit``, ``start``, ``n_starts``, ``optimizer_warnings``,
    ``persistence`` and, with ``with_se``, the ``standard_errors`` output under ``se``."""
    r = _as_1d(returns, "returns")
    prob = ScaledProblem(r, p=p, o=o, q=q, dist=dist, mean=mean)
    if starts is None:
        starts = start_grid(p=p, o=o, q=q, dist=dist, mean=mean, x_mean=prob.mu0 / prob.s)
    starts = [np.asarray(s0, dtype=float) for s0 in starts]
    vals = [prob.objective(s0) for s0 in starts]
    order = np.argsort(vals, kind="stable")[: max(1, int(n_best))]
    bounds, cons = prob.bounds(), prob.constraints()
    caught: dict[str, int] = {}
    best = None
    best_start = None
    for i in order:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            res = optimize.minimize(prob.objective, starts[i], method="SLSQP", bounds=bounds,
                                    constraints=cons, options={"ftol": ftol, "maxiter": maxiter})
        for w in rec:
            key = f"{w.category.__name__}: {w.message}"
            caught[key] = caught.get(key, 0) + 1
        ok = bool(res.success) and math.isfinite(res.fun) and res.fun < PENALTY
        better = (best is None
                  or (ok and not best[1])
                  or (ok == best[1] and res.fun < best[0].fun))
        if better:
            best, best_start = (res, ok), starts[i]
    res, ok = best
    th_s = np.asarray(res.x, dtype=float)
    th = th_s * prob.D
    ll_x = prob.loglik_scaled(th_s)
    ll = float(ll_x - prob.n * math.log(prob.s))
    k = len(prob.names)
    ic = information_criteria(ll, k, prob.n)
    d = unpack(th, p=p, o=o, q=q, dist=dist, mean=mean)
    out = {"params": _ro(dict(zip(prob.names, th.tolist()))), "names": prob.names, "theta": th,
           "theta_scaled": th_s, "scale": prob.s, "backcast": prob.bc_x * prob.s * prob.s,
           "backcast_scaled": prob.bc_x, "loglik": ll, "loglik_scaled": ll_x, "k": k,
           "n": prob.n, "converged": ok, "message": str(res.message), "nit": int(res.nit),
           "start": best_start, "n_starts": len(starts), "optimizer_warnings": _ro(caught),
           "persistence": persistence(d["alpha"], d["gamma"], d["beta"]), **ic}
    if with_se:
        out["se"] = standard_errors(r, th, p=p, o=o, q=q, dist=dist, mean=mean)
    return out


def standard_errors(returns, params, *, p: int = 1, o: int = 0, q: int = 1, dist: str = "normal",
                    mean: str = "zero", rel_h: float = 1e-4, rel_s: float = 1e-5,
                    richardson: bool = True) -> dict[str, Any]:
    """Non-robust (inverse observed information, (−H)⁻¹) and Bollerslev-Wooldridge (H⁻¹ J H⁻¹,
    J = Σ score outer products) standard errors at ``params`` (natural units), computed on the scaled
    problem (``ScaledProblem``: x = r/s, scaled backcast fixed, as in ``qmle``) and mapped back (ω by s²,
    μ by s).

    Hessian: four-point central differences of Σℓ_t, step h_i = rel_h·max(|θ_i|, 1e-3) on the scaled
    parameters (the reader's ``vf_oracle.standard_errors`` recipe, also contract §5.3's library recipe).
    Its O(h²) truncation error, amplified by the Hessian's conditioning, reaches ≈ 2e-5 relative on the
    SEs at rel_h 1e-4 (measured against complex-step derivatives in the self-test). With ``richardson``
    (default) the oracle returns (4H(h) − H(2h))/3, which removes the h² term (measured ≤ 1e-5 relative
    error); ``richardson=False`` is the reader's plain recipe. Scores: central differences with rel_s.
    All evaluations inside ``np.errstate(all="ignore")``. Returns ``se_nonrobust`` / ``se_robust``
    (mappings), ``cov_nonrobust`` / ``cov_robust`` (natural units), ``hessian`` and ``scores`` (scaled),
    ``scale``."""
    r = _as_1d(returns, "returns")
    prob = ScaledProblem(r, p=p, o=o, q=q, dist=dist, mean=mean)
    th = np.array(unpack_vector(params, prob.names), dtype=float) / prob.D
    k = th.size

    def f(t):
        return float(np.sum(prob.terms(t)[0]))

    def hessian(h):
        H = np.empty((k, k))
        for i in range(k):
            for j in range(i, k):
                ei = np.zeros(k)
                ei[i] = h[i]
                ej = np.zeros(k)
                ej[j] = h[j]
                H[i, j] = H[j, i] = (f(th + ei + ej) - f(th + ei - ej) - f(th - ei + ej)
                                     + f(th - ei - ej)) / (4.0 * h[i] * h[j])
        return H

    with np.errstate(all="ignore"):
        h = rel_h * np.maximum(np.abs(th), 1e-3)
        H = hessian(h)
        if richardson:
            H = (4.0 * H - hessian(2.0 * h)) / 3.0
        hs = rel_s * np.maximum(np.abs(th), 1e-3)
        cols = []
        for i in range(k):
            e = np.zeros(k)
            e[i] = hs[i]
            cols.append((prob.terms(th + e)[0] - prob.terms(th - e)[0]) / (2.0 * hs[i]))
        G = np.column_stack(cols)
    Hi = np.linalg.inv(-H)
    Vr = Hi @ (G.T @ G) @ Hi
    Dm = np.outer(prob.D, prob.D)
    cov_nr = Hi * Dm
    cov_r = Vr * Dm
    return {"se_nonrobust": _ro(dict(zip(prob.names, np.sqrt(np.diag(cov_nr)).tolist()))),
            "se_robust": _ro(dict(zip(prob.names, np.sqrt(np.diag(cov_r)).tolist()))),
            "cov_nonrobust": cov_nr, "cov_robust": cov_r, "hessian": H, "scores": G,
            "scale": prob.s}


# ============================================================================================= #
# simulation and Monte Carlo
# ============================================================================================= #
def normal_draws(rng: np.random.Generator, size) -> np.ndarray:
    """Standard normal draws (``rng.standard_normal``)."""
    return rng.standard_normal(size)


def std_t_draws(rng: np.random.Generator, nu: float, size) -> np.ndarray:
    """Unit-variance t draws: ``rng.standard_t(ν)·√((ν − 2)/ν)`` (reader ``vf_oracle.std_t``)."""
    return rng.standard_t(nu, size) * np.sqrt((nu - 2.0) / nu)


def simulate(omega: float, alpha: Sequence[float], gamma: Sequence[float] = (),
             beta: Sequence[float] = (), n: int = 1000, *, rng: np.random.Generator | None = None,
             z: np.ndarray | None = None, burn: int = 500, dist: str = "normal",
             nu: float | None = None, sigma2_0: float | None = None,
             kappa_minus: float = KAPPA_MINUS_SYMMETRIC) -> tuple[np.ndarray, np.ndarray]:
    """Seeded loop simulation (reader ``vf_oracle.simulate_garch11`` generalized to (p, o, q)).

    z: ``n + burn`` standardized innovations (default ``rng.standard_normal`` or ``std_t_draws``).
    σ²[0] = ``sigma2_0`` (default σ̄² = ω/(1 − P)); pre-sample ε² = σ² = σ²[0], ε²·1(ε<0) = κ⁻σ²[0];
    ε[t] = √σ²[t]·z[t]; σ²[t] = ω + Σα_i ε²[t−i] + Σγ_i ε²[t−i]1(ε[t−i]<0) + Σβ_j σ²[t−j] for t ≥ 1.
    Returns (ε, σ²) after the burn-in (σ²[t] is the variance of ε[t]). For GARCH(1,1) with the reader's
    generator this reproduces the reader's draws and arithmetic exactly (self-tested)."""
    tot = int(n) + int(burn)
    if z is None:
        if rng is None:
            raise ValueError("rng or z is required")
        z = rng.standard_normal(tot) if dist == "normal" else std_t_draws(rng, float(nu), tot)
    z = np.asarray(z, dtype=float)
    if z.size != tot:
        raise ValueError(f"z needs n + burn = {tot} draws")
    al = [float(a) for a in alpha]
    ga = [float(g) for g in gamma]
    be = [float(b) for b in beta]
    if sigma2_0 is None:
        P = persistence(al, ga, be, kappa_minus=kappa_minus)
        if not P < 1.0:
            raise ValueError("sigma2_0 is required when the persistence is >= 1")
        sigma2_0 = omega / (1.0 - P)
    pre = float(sigma2_0)
    s2 = np.empty(tot)
    eps = np.empty(tot)
    s2[0] = pre
    eps[0] = np.sqrt(s2[0]) * z[0]
    for t in range(1, tot):
        v = omega
        for i, a in enumerate(al, start=1):
            v += a * (pre if t - i < 0 else eps[t - i] ** 2)
        for i, g in enumerate(ga, start=1):
            v += g * (kappa_minus * pre if t - i < 0 else (eps[t - i] ** 2) * (eps[t - i] < 0))
        for j, b in enumerate(be, start=1):
            v += b * (pre if t - j < 0 else s2[t - j])
        s2[t] = v
        eps[t] = np.sqrt(s2[t]) * z[t]
    return eps[burn:], s2[burn:]


def mc_forecast(omega: float, alpha: Sequence[float] = (), gamma: Sequence[float] = (),
                beta: Sequence[float] = (), *, e2_hist: Sequence[float],
                sigma2_hist: Sequence[float] = (), neg_hist: Sequence[float] | None = None,
                horizon: int, n_paths: int, rng: np.random.Generator,
                draw: Callable[[np.random.Generator, int], np.ndarray] = normal_draws
                ) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo E_t σ²_{t+h}, h = 1..H, vectorized over paths (readers ``g04_garch.py`` §6–§7,
    ``g09_pq_lfilter.py``): returns (mean, standard error) per horizon. Histories are chronological (last
    = origin), as in ``forecast_recursion``. ``draw(rng, n_paths)`` gives standardized innovations
    (default normal). h = 1 is deterministic (standard error 0 up to rounding)."""
    M = int(n_paths)
    e2 = [np.full(M, float(v)) for v in e2_hist]
    ng = [np.full(M, float(v)) for v in (neg_hist if neg_hist is not None else [])]
    s2 = [np.full(M, float(v)) for v in sigma2_hist]
    acc = np.empty((int(horizon), M))
    for h in range(int(horizon)):
        v = np.full(M, float(omega))
        for i, a in enumerate(alpha, start=1):
            v = v + float(a) * e2[-i]
        for i, g in enumerate(gamma, start=1):
            v = v + float(g) * ng[-i]
        for j, b in enumerate(beta, start=1):
            v = v + float(b) * s2[-j]
        acc[h] = v
        zz = draw(rng, M)
        ee = v * zz * zz
        e2.append(ee)
        ng.append(ee * (zz < 0.0))
        s2.append(v)
    return acc.mean(axis=1), acc.std(axis=1, ddof=1) / math.sqrt(M)


# ============================================================================================= #
# recovery bands (ERRATA GV-27; contract §5.4 G-RECOV)
# ============================================================================================= #
def recovery_bands(*, n_cells: int = 33, alpha: float = 0.01, n_seeds: int = 60,
                   joint_min: int = 57, per_fit_k: int = 3, coverage_m: int = 11) -> dict[str, float]:
    """The G-RECOV band constants, recomputed: z_B(n_cells, α) (non-slow, all cells), z_B(k, α) (per fit),
    the family-wise error of a per-fit z_B(3) band over 33 cells, P(Binomial(60, 1 − α) ≥ joint_min),
    0.99^60, p = 2Φ(2) − 1 and the per-parameter 2-SE coverage floor: the binomial lower quantile at level
    α/m for p, n 60, as a fraction."""
    zb_cells = float(stats.norm.ppf(1.0 - alpha / (2.0 * n_cells)))
    zb_fit = float(stats.norm.ppf(1.0 - alpha / (2.0 * per_fit_k)))
    p_out_fit = 2.0 * float(stats.norm.sf(zb_fit))
    fwer = 1.0 - (1.0 - p_out_fit) ** n_cells
    p2 = float(2.0 * stats.norm.cdf(2.0) - 1.0)
    return {"z_B_cells": zb_cells, "z_B_fit": zb_fit, "fwer_per_fit_band_over_cells": fwer,
            "p_joint_at_least": float(stats.binom.sf(joint_min - 1, n_seeds, 1.0 - alpha)),
            "all_pass_prob": (1.0 - alpha) ** n_seeds,
            "two_se_coverage": p2,
            "coverage_floor": float(stats.binom.ppf(alpha / coverage_m, n_seeds, p2)) / n_seeds}


# ============================================================================================= #
# goldens (contract Appendix A; values stored by recomputation with this module)
# ============================================================================================= #
class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed with this module's functions and pasted; MC and Measured entries are documentation),
    ``printed`` (the contract's printed digits: documentation, compared only at their printed precision),
    provenance ``label``, ``errata`` ids, contract section ``where`` and ``note``."""

    __slots__ = ("id", "setup", "values", "printed", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = "",
                 printed: Mapping[str, Any] | None = None):
        self.id = id
        self.setup = _ro(setup)
        self.values = _ro(values)
        self.printed = _ro(printed or {})
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


#: G-REC 5-step input (spec §9.1 hand recursion)
_REC_EPS = (0.01, -0.02, 0.015, -0.005, 0.03)
_GARCH = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
_GJR_REC = {"omega": 1e-6, "alpha[1]": 0.04, "gamma[1]": 0.10, "beta[1]": 0.88}
_GJR = {"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}

# BEGIN generated values (scratchpad p6_g0garch/gen_goldens.py; numpy 2.5.5, scipy 1.18.1)
_VALUES: dict[str, dict[str, Any]] = {
    'G-REC': {
        'backcast': 0.0003152806765313539,
        'garch_sigma2': (0.00030997506300072685,
                         0.0002879775567006542,
                         0.00029217980103058875,
                         0.0002819618209275299,
                         0.00025676563883477696),
        'garch_sigma2_next': 0.00030408907495129924,
        'gjr_sigma2': (0.0003068222562354133,
                       0.00027500358548716375,
                       0.0002990031552287041,
                       0.00027312277660125964,
                       0.0002448480434091085),
        'ewma_sigma2': (0.0003152806765313539,
                        0.00030236383593947264,
                        0.0003082220057831043,
                        0.000303228685436118,
                        0.0002865349643099509),
        'arch1_sigma2': (0.00017764033826567696,
                         7.000000000000001e-05,
                         0.00022,
                         0.0001325,
                         3.2500000000000004e-05),
        'garch_loglik_normal': 12.773002185258282,
        'garch_loglik_std_t': 12.406807088184387,
    },
    'G-UNC': {
        'persistence': 0.98,
        'sigma2_bar': 4.9999999999999955e-05,
        'daily_vol': 0.007071067811865472,
        'annualized_vol': 0.1122497216032182,
        'half_life': 34.309618491520645,
        'gjr_persistence': 0.975,
        'gjr_sigma2_bar': 3.999999999999996e-05,
        'gjr_half_life': 27.377851233805632,
    },
    'G-FC': {
        'sigma2_next': 9.999999999999991e-05,
        'path': (9.999999999999991e-05,
                 9.899999999999991e-05,
                 9.16873881065074e-05,
                 8.338039858775463e-05,
                 6.428850191207556e-05,
                 5.0313844847550904e-05),
        'TV21': 0.0019143604692000167,
        'TV252': 0.015084621602469987,
        'garch22_path': (5.4900000000000006e-05,
                         5.6095000000000004e-05,
                         5.545925e-05,
                         5.5102389324128724e-05,
                         5.3349687210556615e-05),
        'garch22_sigma2_bar': 4.9999999999999955e-05,
    },
    'G-NIC': {
        'slope_ratio': (4.0, 3.9999999999999436),
        'exact_ratio': 4.0,
    },
    'G-EWMA': {
        'weight_sums': (0.4613848859051006, 0.9903486287845121, 0.9999998085905389),
        'effective_window': 16.666666666666654,
        'centre_of_mass': 15.666666666666652,
        'weight_half_life': 11.202305583621158,
    },
    'G-SCALE': {
        'delta_loglik_garch': -9210.340371976183,
        'delta_loglik_gjr': -9210.340371976183,
        'delta_loglik_std_t': -9210.340371976183,
        'minus_n_ln_c': -9210.340371976183,
    },
    'G-RECOV': {
        'z_B_cells': 3.6126956508842616,
        'z_B_fit': 2.935199468866699,
        'fwer_per_fit_band_over_cells': 0.10433045172472011,
        'p_joint_at_least': 0.9968766708284453,
        'all_pass_prob': 0.5471566423907612,
        'two_se_coverage': 0.9544997361036416,
        'coverage_floor': 0.85,
        'seed0_omega_hat': 8.294009701052796e-07,
        'seed0_omega_se_nonrobust': 1.936235305477586e-07,
    },
    'G-GV07': {
        'P_neg': 0.43885630955923155,
        'kappa_minus': 0.609086701720381,
        'persistence_kappa': 0.9848178031548342,
        'persistence_P_neg': 0.9694970678603309,
        'sigma2_bar_kappa': 6.586662063457671e-05,
        'sigma2_bar_P_neg': 3.278373355784696e-05,
        'sigma2_next': 9.879993095186508e-05,
        'forecast60_kappa': 7.922128431777139e-05,
        'forecast60_P_neg': 4.339809815519651e-05,
    },
    'G-BIC': {
        'bic_dec': {(1, 0): -35724.230565658996,
                    (1, 1): -36151.890964514205,
                    (1, 2): -36143.37377132279,
                    (2, 0): -35813.8230344256,
                    (2, 1): -36148.16628006529,
                    (2, 2): -36139.649086874386},
        'loglik': {(1, 0): 17870.632476020914,
                   (1, 1): 18088.721272044226,
                   (1, 2): 18088.721272044226,
                   (2, 0): 17919.687306999924,
                   (2, 1): 18091.117526415477,
                   (2, 2): 18091.117526415732},
        'k': {(1, 0): 2, (1, 1): 3, (1, 2): 4, (2, 0): 3, (2, 1): 4, (2, 2): 5},
        'argmin': (1, 1),
        'bic_pct_11': 9899.81089536671,
    },
    'VF3-LOOKAHEAD': {
        'rel_change_sigma2_0': 0.011368809409169671,
        'rel_change_sigma2_10': 0.004246647206792545,
        'rel_change_sigma2_40': 0.00010705598021878799,
        'rel_change_sigma2_60': 4.7258626587308274e-06,
    },
}
# END generated values

_RECOV_MEASURED = {
    "measured_coverage_2se": (0.967, 0.950, 0.950), "measured_joint_2se": 0.933,
    "measured_joint_zB3": 1.0,
}
_GV07_MEASURED = {"mc60": 7.935779e-5, "mc60_se": 4.2e-7, "z_kappa": 0.32, "z_P_neg": 84.8}

_G = [
    Golden("G-REC", {
        "eps": _REC_EPS, "tau": 5, "lam": BACKCAST_LAMBDA, "garch": _GARCH, "gjr": _GJR_REC,
        "ewma_lam": 0.94, "arch1": {"omega": 2e-5, "alpha[1]": 0.5}, "nu": 6.0,
    }, _VALUES["G-REC"], "R-exact (spec §9.1; arch-checked)", (), "§5.4",
        "tau = min(75, 5) = 5; GARCH sigma2_1 = omega + (alpha + beta) bc; GJR adds gamma bc/2; EWMA "
        "sigma2_1 = bc; the std-t loglik is spec claim M9 (ERRATA GV 'claims verified correct')",
        printed={
            "backcast": "3.152806765313539e-4",
            "garch_sigma2": ("3.09975063001e-4", "2.87977556701e-4", "2.92179801031e-4",
                             "2.81961820928e-4", "2.56765638835e-4"),
            "gjr_sigma2": ("3.06822256235e-4", "2.75003585487e-4", "2.99003155229e-4",
                           "2.73122776601e-4", "2.44848043409e-4"),
            "ewma_sigma2": ("3.15280676531e-4", "3.02363835939e-4", "3.08222005783e-4",
                            "3.03228685436e-4", "2.86534964310e-4"),
            "arch1_sigma2": ("1.77640338266e-4", "7.0e-5", "2.2e-4", "1.325e-4", "3.25e-5"),
            "garch_loglik_normal": "12.773002185258", "garch_loglik_std_t": "12.406807088184",
        }),
    Golden("G-UNC", {"garch": _GARCH, "gjr": _GJR, "A": SESSIONS_PER_YEAR},
           _VALUES["G-UNC"], "R-exact (arch-checked sigma_bar^2, half-life)", ("GV-07",), "§5.4",
           "GJR persistence uses kappa- = 1/2 (normal law)",
           printed={"sigma2_bar": "5.0e-5", "daily_vol": "0.007071067812",
                    "annualized_vol": "0.112249721603", "half_life": "34.309618491521",
                    "gjr_persistence": "0.975", "gjr_sigma2_bar": "4.0e-5"}),
    Golden("G-FC", {
        "garch": _GARCH, "sigma2_next_over_bar": 2.0, "horizons": (1, 2, 10, 21, 63, 252),
        "mc_horizons": (2, 5, 10, 20, 60), "mc_std_t_nu": 5.0,
        "garch22": {"omega": 1e-6, "alpha": (0.05, 0.03), "beta": (0.5, 0.4)},
        "garch22_e2_hist": (8e-5, 3e-5), "garch22_sigma2_hist": (5e-5, 6e-5),
        "garch22_horizons": (1, 2, 3, 10, 40), "garch22_H": 40,
    }, {**_VALUES["G-FC"], "mc_max_abs_z_measured": 1.62, "garch22_mc_max_abs_z_measured": 2.46},
        "R-exact (closed forms) / MC (simulation cross-checks)", (), "§5.4",
        "sigma2_{t+1} = 2 sigma_bar^2; GARCH(2,2) histories chronological (last = origin t: "
        "eps_t^2 = 3e-5, sigma_t^2 = 6e-5); MC |z| values are measured documentation (reader g04 §6: "
        "1e5 paths; g09: 2e5 paths)",
        printed={"path": ("1.0e-4", "9.9e-5", "9.16873881065e-5", "8.33803985878e-5",
                          "6.42885019121e-5", "5.03138448476e-5"),
                 "TV21": "1.9143604692e-3", "TV252": "1.5084621602e-2"}),
    Golden("G-NIC", {"gjr": _GJR, "e": (0.01, 0.02), "h": 1e-4}, _VALUES["G-NIC"], "R-exact", (),
           "§5.4", "|slope(-e)| / |slope(+e)| = (alpha + gamma) / alpha",
           printed={"slope_ratio": "4.000000000000"}),
    Golden("G-EWMA", {"lam": 0.94, "n": (10, 75, 250)}, _VALUES["G-EWMA"], "R-exact", (), "§5.4",
           "sum of the first n weights = 1 - lam^n",
           printed={"weight_sums": ("0.461384885905101", "0.990348628784512", "0.999999808590539"),
                    "effective_window": "16.666667", "centre_of_mass": "15.666667",
                    "weight_half_life": "11.202306"}),
    Golden("G-SCALE", {
        "data": "simulate(1e-6, (0.08,), (), (0.90,), 2000, rng=default_rng(11))", "c": 100.0,
        "n": 2000, "garch": _GARCH, "gjr": _GJR, "std_t": {**_GARCH, "nu": 7.0},
    }, _VALUES["G-SCALE"], "R-exact (GV-10)", ("GV-10",), "§5.4",
        "l(c r; c^2 omega) - l(r; omega) = -n ln c at fixed parameters (GARCH, GJR, std-t)",
        printed={"minus_n_ln_c": "-9210.3403719762"}),
    Golden("G-RECOV", {
        "garch_normal": _GARCH, "garch_t": {**_GARCH, "nu": 6.0}, "gjr_normal": _GJR,
        "n": 5000, "burn": 500, "n_seeds_nonslow": 3, "n_seeds_slow": 60, "n_cells": 33,
        "alpha": 0.01, "joint_min": 57, "coverage_m": 11, "se": "se_nonrobust",
        "seed0_data": "simulate(1e-6, (0.08,), (), (0.90,), 5000, rng=default_rng(0))",
    }, {**_VALUES["G-RECOV"], **_RECOV_MEASURED},
        "MC (GV-27; Rev 2 Bonferroni over all cells)", ("GV-27",), "§5.4",
        "band constants recomputed by recovery_bands(); seed-0 omega-hat / SE are this module's qmle "
        "(an optimizer statement: the reader's 8.29402e-7 agrees within 0.01 SE); measured coverage: "
        "reader g05_recovery.py, default_rng(seed), seeds 0..59 (documentation)",
        printed={"z_B_cells": "3.6127", "z_B_fit": "2.9352", "fwer_per_fit_band_over_cells": "0.1043",
                 "p_joint_at_least": "0.9969", "all_pass_prob": "0.5472", "coverage_floor": "0.85",
                 "seed0_omega_hat": "8.29402e-7", "seed0_omega_se_nonrobust": "1.936e-7"}),
    Golden("G-GV07", {
        "skewnorm_a": -4.0, "gjr": _GJR, "sigma2_next_over_bar_kappa": 1.5, "H": 60,
        "mc_paths": 100_000,
    }, {**_VALUES["G-GV07"], **{f"{k}_measured": v for k, v in _GV07_MEASURED.items()}},
        "Corrected (GV-07 clarification)", ("GV-07",), "§0.4",
        "standardized skew-normal(a = -4); sigma2_{t+1} = 1.5 sigma_bar^2 under the kappa- persistence; "
        "MC values: reader g04 §7, default_rng([2026, 7]), 1e5 paths (documentation)",
        printed={"P_neg": "0.4388563096", "kappa_minus": "0.6090867017",
                 "persistence_kappa": "0.984818", "persistence_P_neg": "0.969497",
                 "sigma2_bar_kappa": "6.586662e-5", "sigma2_bar_P_neg": "3.278373e-5",
                 "forecast60_kappa": "7.922128e-5", "forecast60_P_neg": "4.339810e-5"}),
    Golden("G-BIC", {
        "data": "simulate(1e-6, (0.08,), (), (0.90,), 5000, rng=default_rng(0))",
        "p_grid": (1, 2), "q_grid": (0, 1, 2), "o": 0, "dist": "normal", "mean": "zero",
    }, _VALUES["G-BIC"], "Derived / MS-32", ("MS-32", "GV-10"), "§2.4, §0.4",
        "arch convention p = ARCH lags, q = GARCH lags; BIC on decimal returns; values are this "
        "module's qmle (optimizer statements: compare BIC at absolute 1e-3, never at 1e-10)",
        printed={"bic_dec": {(1, 0): "-35724.231", (1, 1): "-36151.891", (1, 2): "-36143.374",
                             (2, 0): "-35813.823", (2, 1): "-36148.166", (2, 2): "-36139.649"},
                 "bic_pct_11": "9899.811"}),
    Golden("VF3-LOOKAHEAD", {
        "data": "simulate(1e-6, (0.08,), (), (0.90,), 500, rng=default_rng(12))", "params": _GARCH,
        "perturb_index": 60, "factor": 3.0, "beyond_index": 100,
    }, _VALUES["VF3-LOOKAHEAD"],
        "Derived (contract §5.4 backcast look-ahead row; not an Appendix A id)", (), "§0.3 VF3, §5.4",
        "sigma2 index 0 is sigma^2_1; perturbing index 100 (beyond the 75-point backcast window) "
        "moves nothing at indices <= 100",
        printed={"rel_change_sigma2_0": "0.0114", "rel_change_sigma2_10": "0.0042"}),
]

#: contract Appendix A golden index for this domain
GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
del _G
