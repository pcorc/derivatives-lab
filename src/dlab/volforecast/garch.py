"""The GARCH family: specification, QMLE fit, filter, forecasts, simulation, news impact, forecasters [M].

Purpose
    ARCH(p), GARCH(p, q) and GJR-GARCH(p, 1, q) conditional-variance models of decimal log returns with a zero or
    constant mean and Gaussian or standardized-t innovations (Phase 6 contract VF1, VF3–VF6, VF14, §5.3):

    * ``GarchSpec``             the model (``arch`` index convention, ERRATA MS-32) and its ``model_id``;
    * ``fit``                   own QMLE (``estimation``; SLSQP in natural parameters on RMS-scaled data, VF4) with
                                non-robust and Bollerslev-Wooldridge standard errors (VF5) -> ``FitResult``;
    * ``filter_variance``       the in-sample variance path at given parameters -> ``FilterResult``;
    * ``forecast`` / ``forecast_with_params``  E_t σ²_{t+h}, h = 1..H, and the total variance over (t, t+H]
                                (VF6) -> ``ForecastResult`` (analytic, or a seeded Monte Carlo cross-check);
    * ``simulate``              seeded paths (R3) -> ``SimulatedGarch`` (P only in P6);
    * ``news_impact``, ``garch_moments``;
    * ``GarchModel``            the ``VolModel`` binding (thin delegation; contract C-M6);
    * ``GarchForecaster``       the evaluator's forecaster: QMLE refits on the window it receives, parameters
                                stale between refits, failure policy VF7 (a);
    * ``ParamForecaster``       a forecaster with FIXED parameters (the "true-parameter" model; no fitting).

Equations (arch convention, MS-32: p ARCH ε² lags ≥ 1, o ∈ {0, 1} asymmetric lags ≤ p, q GARCH σ² lags)
    r_t = μ + ε_t (μ = 0 for ``mean="zero"``),  ε_t = σ_t z_t,  z_t iid, E z = 0, Var z = 1 (``innovations``)
    σ²_t = ω + Σ_{i≤p} α_i ε²_{t−i} + Σ_{i≤o} γ_i ε²_{t−i}·1(ε_{t−i} < 0) + Σ_{j≤q} β_j σ²_{t−j}
    pre-sample (VF3, the ``arch`` rule): ε² = σ² = bc and ε²·1(ε<0) = bc/2, bc = ``recursions.backcast`` of the
        sample's own first min(75, n) residuals; with ``mean="constant"`` the residuals r − r̄ at the starting
        μ (the sample mean), held fixed while μ is optimized; ``init="sample_var"``: bc = mean of their squares
    persistence P = Σα + κ⁻Σγ + Σβ, κ⁻ = E[z²·1(z<0)] (ERRATA GV-07; ½ for both P6 laws)
    σ̄² = ω/(1 − P) (P < 1; NaN otherwise);  half-life = ln ½ / ln P (0 < P < 1; NaN otherwise)
    E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²) for ARCH(1), GARCH(1,1), GJR(1,1) with P < 1 (closed form);
        otherwise the recursion with E_t ε²_{t+k} = E_t σ²_{t+k}, E_t ε²_{t+k}·1(ε_{t+k}<0) = κ⁻ E_t σ²_{t+k}, k ≥ 1
    TV(H) = Σ_{h≤H} E_t σ²_{t+h} = H σ̄² + (σ²_{t+1} − σ̄²)(1 − P^H)/(1 − P) (closed-form case)
    NIC(e) = ω + (α_1 + γ_1·1(e<0)) e² + [Σ_{i≥2}(α_i + κ⁻γ_i) + Σβ_j] σ̄²  (other lags at their unconditional
        values; GJR(1,1): ω + (α + γ·1(e<0)) e² + β σ̄²)
    σ²_{t+1} uses data up to and including r_t (the origin t).

Units
    Returns decimal log returns; ω, σ², σ̄², bc, total variance decimal² per session (unannualized; the total is
    summed over sessions); μ decimal per session; α, γ, β, P dimensionless; ν degrees of freedom; half-life in
    sessions; log-likelihoods on decimal returns (nats). ``bic_pct`` (diagnostics) = BIC + 2n ln 100 for
    comparison with studies on ×100 returns (ERRATA GV-10, through ``base.PCT_SCALE``). Display annualization only
    through ``ForecastResult.annualized_vol``.

Labels and point in time
    Fits and filters refuse non-P input (a ``ReturnSeries`` labelled other than ``"P"`` raises naming
    ``returns``; arrays are taken as P; VF14). Results: ``FitResult`` / ``FilterResult`` / ``SimulatedGarch``
    ``"P"``; forecasts ``"P-forecast:<model_id>"`` (e.g. ``P-forecast:garch11-normal``). The in-sample filtered
    path uses the backcast's in-sample look-ahead (its first min(75, n) values depend on later in-window data,
    ``diagnostics["n_backcast_lookahead"]``): it is never a signal. The point-in-time σ path is the sequence of
    rolling one-step forecasts on windows that end at their origins (``GarchForecaster``, the evaluator).
    ``forecast_with_params`` / ``ParamForecaster`` take a keyword-only ``lookahead`` (default None) so that
    parameters estimated on the evaluated sample can be labelled (``point_in_time=False``).

Input policy (contract §0.2)
    returns: a ``ReturnSeries`` (label "P", dates mapped to sessions by ``base.session_dates``) or a 1-D array of
    finite decimal log returns; NaN, ±inf, bools, text raise naming ``returns``. ``fit`` needs n ≥ 100 (stated
    floor) and a non-constant series. params: a mapping with exactly ``spec.param_names`` (``arch`` names), finite
    reals, ω > 0, α_i ≥ 0, β_j ≥ 0, α_i + γ_i ≥ 0, ν > 2 (t), else ValueError naming ``params``. horizon, n,
    n_paths, n_sims: ints (bools refused). ``news_impact`` is an R1 kernel over ``eps`` (NaN propagates, ±inf
    raises); the rest return result objects (outside R1) with read-only arrays and Python-float scalars.

Sources: Phase 6 interface contract §0.3 VF1, VF3–VF7, VF14, §0.5, §5.3, §5.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
    §3.9 (model table, persistence, forecasts, NIC), §5.3 (VolModel, FitResult, ForecastResult), §6 A11, §9.1,
    §9.5; SPEC_DERIVATIVES_LAB §3.10; specs/COMPONENT_CATALOG.md GV.C17, GV.C18; IMPLEMENTATION_PLAN.md §7 (own
    QMLE, ``arch`` as oracle only); ERRATA MS-32 (index convention), GV-07 (κ⁻ in the persistence), GV-10 (scale
    map, bic_pct), GV-27 (recovery and optimizer agreement are band statements). Tags: [M]; GARCH / GJR closed-form
    forecasts and NIC [R-exact]; the simulation forecast [X].

Limitations
    Symmetric innovation laws only (κ⁻ = ½; skewed laws deferred, contract §14). o ≤ 1 and p, q ≤ 9 (so that
    ``model_id`` is unambiguous). Estimated models are strictly stationary (P ≤ 1 − 1e-6; IGARCH is EWMA's job).
    QMLE outputs are optimizer statements (SLSQP stopping differs between scipy versions at ≈ 1e-5 relative in ω):
    compare fits through log-likelihoods and SE bands. ``filter_variance`` and ``forecast_with_params`` accept any
    P (an explosive P > 1 can overflow: non-finite cells become NaN with a code). The simulation forecast is a
    Monte Carlo cross-check, not the default. Mean equations beyond zero / constant (ARMA) are deferred (EC10).
"""
from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, to_output
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.snapshot import EMPTY
from . import estimation as _est
from .base import (
    PCT_SCALE, FilterResult, FitResult, ForecastInput, ForecastResult, _freeze, _int, _lookahead, _real,
    _return_values, _short,
)
from .innovations import DISTS, _terms_unchecked, kappa_minus, standardized_draws
from .recursions import BACKCAST_TAU, _backcast, _garch_path

__all__ = [
    "MEANS", "INITS", "MIN_OBS", "NEAR_INTEGRATED_TOL", "GarchSpec", "SimulatedGarch",
    "fit", "filter_variance", "forecast", "forecast_with_params", "simulate", "news_impact", "garch_moments",
    "GarchModel", "GarchForecaster", "ParamForecaster",
]

#: mean equations of P6 (contract EC10)
MEANS: tuple[str, ...] = ("zero", "constant")
#: backcast rules (VF3)
INITS: tuple[str, ...] = _est.INITS
#: stated sample-size floor of a QMLE fit (VF4)
MIN_OBS = _est.MIN_OBS
#: ``FitResult.near_integrated`` when the persistence exceeds 1 − this (contract §5.1)
NEAR_INTEGRATED_TOL = 1e-4
#: largest p or q (keeps ``model_id`` unambiguous: ``garch{p}{q}``)
_MAX_LAG = 9
_COV_TYPES_FIT = ("robust", "nonrobust")
_FORECAST_METHODS = ("analytic", "simulation")
_PENALTY_CODE = "no_converged_fit"

_SIM_UNITS: Mapping[str, str] = MappingProxyType({
    "returns": "decimal log returns per session (mu + eps_t)",
    "sigma2": "decimal^2 per session (sigma2[:, t] is the conditional variance of returns[:, t])",
    "params": "natural decimal units (mu decimal per session; omega decimal^2 per session; alpha, gamma, beta "
              "dimensionless; nu degrees of freedom)",
})


# --------------------------------------------------------------------------------------------- #
# specification
# --------------------------------------------------------------------------------------------- #
def _order(x: Any, name: str, lower: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an int, got {_short(x)}")
    v = int(x)
    if not lower <= v <= _MAX_LAG:
        raise ValueError(f"{name} must be an int in [{lower}, {_MAX_LAG}], got {v}")
    return v


@dataclass(frozen=True, kw_only=True)
class GarchSpec:
    """A GARCH-family model in the ``arch`` index convention (ERRATA MS-32): ``p`` ARCH ε² lags (1..9), ``o``
    asymmetric (GJR) lags (0 or 1, o ≤ p), ``q`` GARCH σ² lags (0..9; q = 0 is ARCH(p)); ``dist`` ∈ ``DISTS``
    ("normal", "t"); ``mean`` ∈ ``MEANS`` ("zero", "constant"). A value type (equality by value).

    ``model_id`` (VF14): ``arch{p}-{dist}`` (o = q = 0), ``garch{p}{q}-{dist}`` (o = 0), ``gjr{p}{q}-{dist}``
    (o = 1); the mean equation is not part of the id (it is in ``params``). ``param_names``: the ``arch`` names
    in order [mu], omega, alpha[1..p], gamma[1..o], beta[1..q], [nu]."""

    p: int = 1
    o: int = 0
    q: int = 1
    dist: str = "normal"
    mean: str = "zero"

    def __post_init__(self) -> None:
        p = _order(self.p, "p", 1)
        o = _order(self.o, "o", 0)
        q = _order(self.q, "q", 0)
        if o > 1:
            raise ValueError(f"o must be 0 or 1 in Phase 6 (GJR with one asymmetric lag), got {o}")
        if o > p:
            raise ValueError(f"o must be <= p (an asymmetric lag needs its ARCH lag), got o={o}, p={p}")
        if not isinstance(self.dist, str) or self.dist not in DISTS:
            raise ValueError(f"dist must be one of {DISTS}, got {_short(self.dist)}")
        if not isinstance(self.mean, str) or self.mean not in MEANS:
            raise ValueError(f"mean must be one of {MEANS} (contract EC10), got {_short(self.mean)}")
        object.__setattr__(self, "p", p)
        object.__setattr__(self, "o", o)
        object.__setattr__(self, "q", q)

    @property
    def model_id(self) -> str:
        if self.o == 0 and self.q == 0:
            return f"arch{self.p}-{self.dist}"
        if self.o == 0:
            return f"garch{self.p}{self.q}-{self.dist}"
        return f"gjr{self.p}{self.q}-{self.dist}"

    @property
    def param_names(self) -> tuple[str, ...]:
        names = ["mu"] if self.mean == "constant" else []
        names.append("omega")
        names += [f"alpha[{i}]" for i in range(1, self.p + 1)]
        names += [f"gamma[{i}]" for i in range(1, self.o + 1)]
        names += [f"beta[{j}]" for j in range(1, self.q + 1)]
        if self.dist == "t":
            names.append("nu")
        return tuple(names)

    @property
    def k(self) -> int:
        """Number of parameters (estimated by ``fit``)."""
        return len(self.param_names)

    @property
    def max_lag(self) -> int:
        """max(p, o, q): the history a forecast needs at its origin."""
        return max(self.p, self.o, self.q)


def _spec(spec: Any) -> GarchSpec:
    if not isinstance(spec, GarchSpec):
        raise ValueError(f"spec must be a GarchSpec, got {_short(spec)}")
    return spec


class _Params:
    """Validated parameters of one spec (natural decimal units)."""

    __slots__ = ("spec", "values", "mu", "omega", "alpha", "gamma", "beta", "nu", "kappa", "persistence")

    def __init__(self, spec: GarchSpec, params: Any, name: str = "params"):
        if not isinstance(params, Mapping):
            raise ValueError(f"{name} must be a mapping of the arch parameter names {spec.param_names}, got "
                             f"{_short(params)}")
        names = spec.param_names
        missing = [nm for nm in names if nm not in params]
        extra = [k for k in params if k not in names]
        if missing or extra:
            raise ValueError(f"{name} must hold exactly {names} for {spec.model_id} (mean {spec.mean!r}); "
                             f"missing {missing}, unexpected {extra}")
        vals = {nm: _real(params[nm], f"{name}[{nm!r}]", allow_nan=False) for nm in names}
        self.spec = spec
        self.values: Mapping[str, float] = MappingProxyType(vals)
        self.mu = vals.get("mu", 0.0)
        self.omega = vals["omega"]
        if not self.omega > 0.0:
            raise ValueError(f"{name}['omega'] must be > 0 (decimal^2 per session), got {self.omega!r}")
        self.alpha = np.array([vals[f"alpha[{i}]"] for i in range(1, spec.p + 1)])
        self.gamma = np.array([vals[f"gamma[{i}]"] for i in range(1, spec.o + 1)])
        self.beta = np.array([vals[f"beta[{j}]"] for j in range(1, spec.q + 1)])
        for i, a in enumerate(self.alpha, start=1):
            if a < 0.0:
                raise ValueError(f"{name}['alpha[{i}]'] must be >= 0, got {a!r}")
        for j, b in enumerate(self.beta, start=1):
            if b < 0.0:
                raise ValueError(f"{name}['beta[{j}]'] must be >= 0, got {b!r}")
        for i, g in enumerate(self.gamma, start=1):
            if self.alpha[i - 1] + g < 0.0:
                raise ValueError(f"{name}['gamma[{i}]'] must satisfy alpha[{i}] + gamma[{i}] >= 0 (non-negative "
                                 f"variance response to a negative shock), got gamma {g!r}")
        self.nu = None
        if spec.dist == "t":
            self.nu = vals["nu"]
            if not self.nu > 2.0:
                raise ValueError(f"{name}['nu'] must be > 2 (unit-variance t), got {self.nu!r}")
        self.kappa = kappa_minus(spec.dist, self.nu)
        self.persistence = float(np.sum(self.alpha) + self.kappa * np.sum(self.gamma) + np.sum(self.beta))


def _moments(pr: _Params) -> dict[str, float]:
    P = pr.persistence
    vbar = pr.omega / (1.0 - P) if P < 1.0 else math.nan
    hl = math.log(0.5) / math.log(P) if 0.0 < P < 1.0 else math.nan
    return {"persistence": P, "unconditional_variance": float(vbar), "half_life": float(hl),
            "kappa_minus": float(pr.kappa)}


def garch_moments(spec: GarchSpec, params: Mapping[str, float]) -> Mapping[str, float]:
    """``persistence`` P = Σα + κ⁻Σγ + Σβ (GV-07), ``unconditional_variance`` σ̄² = ω/(1 − P) (NaN for P ≥ 1,
    integrated), ``half_life`` ln ½ / ln P in sessions (NaN unless 0 < P < 1) and ``kappa_minus`` κ⁻, as a
    read-only mapping of Python floats."""
    return MappingProxyType(_moments(_Params(_spec(spec), params)))


def _init(init: Any) -> str:
    if not isinstance(init, str) or init not in INITS:
        raise ValueError(f"init must be one of {INITS} (VF3), got {_short(init)}")
    return init


def _horizon(h: Any, name: str = "horizon") -> int:
    return _int(h, name, lower=1)


# --------------------------------------------------------------------------------------------- #
# filtering
# --------------------------------------------------------------------------------------------- #
class _Filtered:
    """One filtered sample: residuals, the σ² path (n + 1,), the backcast, log-likelihood terms."""

    __slots__ = ("eps", "path", "bc", "terms", "loglik", "code", "n")

    def __init__(self, r: np.ndarray, pr: _Params, init: str):
        spec = pr.spec
        constant = spec.mean == "constant"
        eps = r - pr.mu if constant else np.array(r, dtype=np.float64)
        resid0 = r - np.mean(r) if constant else r
        bc = _backcast(resid0) if init == "backcast" else float(np.mean(resid0 * resid0))
        code = None
        with np.errstate(all="ignore"):
            path = _garch_path(eps, pr.omega, pr.alpha, pr.gamma, pr.beta, bc)
            bad = ~np.isfinite(path)
            if bad.any():
                path = np.where(bad, np.nan, path)
                code = "nonfinite_variance"
            s2 = path[:-1]
            if code is None:
                terms = _terms_unchecked(eps, s2, spec.dist, pr.nu)
                ll = float(np.sum(terms))
                if not math.isfinite(ll):
                    ll, code = math.nan, "nonfinite_loglik"
            else:
                terms = np.full(eps.size, np.nan)
                ll = math.nan
        self.eps, self.path, self.bc, self.terms, self.loglik, self.code = eps, path, float(bc), terms, ll, code
        self.n = int(r.size)

    @property
    def sigma2(self) -> np.ndarray:
        return self.path[:-1]

    @property
    def sigma2_next(self) -> float:
        return float(self.path[-1])

    def std_resid(self) -> np.ndarray:
        with np.errstate(all="ignore"):
            return self.eps / np.sqrt(self.sigma2)

    def history(self, lags: int) -> dict[str, list[float]]:
        """The last ``lags`` values of ε², ε²·1(ε<0), σ² (chronological, ending at the origin), padded on the
        left with the pre-sample values (bc, bc/2, bc) when the sample is shorter (VF3)."""
        return _history(self.eps, self.sigma2, self.bc, lags)


def _history(eps: np.ndarray, sigma2: np.ndarray, bc: float, lags: int) -> dict[str, list[float]]:
    tail_e = eps[-lags:] if lags else eps[:0]
    tail_s = sigma2[-lags:] if lags else sigma2[:0]
    pad = lags - tail_e.size
    e2 = tail_e * tail_e
    neg = np.where(tail_e < 0.0, e2, 0.0)
    return {"e2": [bc] * pad + e2.tolist(), "neg": [0.5 * bc] * pad + neg.tolist(),
            "s2": [bc] * pad + tail_s.tolist()}


def _origin_of(dates: np.ndarray | None, n: int) -> Any:
    return dates[-1] if dates is not None else n - 1


def filter_variance(returns: Any, spec: GarchSpec, params: Mapping[str, float], *,
                    init: str = "backcast") -> FilterResult:
    """The in-sample conditional-variance path of ``spec`` at fixed ``params`` (module docstring): ``sigma2``
    σ²_1..σ²_n, ``sigma2_next`` σ²_{n+1} (the one-step forecast at the origin), ``std_resid`` ε_t/σ_t,
    ``loglik`` Σℓ_t on decimal returns (``innovations``), ``backcast`` (VF3). Label ``"P"``; ``origin`` the last
    session date (``ReturnSeries``) or the last index (array). Non-finite cells (an explosive P) give NaN with
    ``diagnostics["code"]``."""
    spec = _spec(spec)
    r, dates = _return_values(returns, "returns")
    pr = _Params(spec, params)
    init = _init(init)
    f = _Filtered(r, pr, init)
    diag: dict[str, Any] = {"init": init, "n_backcast_lookahead": _lookahead_count(init, f.n),
                            "mean": spec.mean, "dist": spec.dist, **_moments(pr)}
    if f.code:
        diag["code"] = f.code
    return FilterResult(sigma2=f.sigma2, sigma2_next=f.sigma2_next, std_resid=f.std_resid(), loglik=f.loglik,
                        backcast=f.bc, model_id=spec.model_id, params=pr.values,
                        origin=_origin_of(dates, f.n), measure="P", diagnostics=diag)


def _lookahead_count(init: str, n: int) -> int:
    """In-sample observations the pre-sample value depends on (VF3): min(75, n) for the backcast, n for the
    sample variance."""
    return min(BACKCAST_TAU, n) if init == "backcast" else n


# --------------------------------------------------------------------------------------------- #
# estimation
# --------------------------------------------------------------------------------------------- #
def _fit_kappa(spec: GarchSpec) -> float:
    """κ⁻ for the persistence constraint before ν is known: the symmetric laws of P6 have κ⁻ = ½ for every ν
    (``innovations.kappa_minus``; GV-07), so it is read from the law at a representative ν."""
    return kappa_minus(spec.dist, 5.0 if spec.dist == "t" else None)


def fit(returns: Any, spec: GarchSpec = GarchSpec(), *, init: str = "backcast", cov_type: str = "robust",
        lookahead: str | None = None) -> FitResult:
    """QMLE of ``spec`` on ``returns`` (VF4; module docstring) with standard errors (VF5; ``cov_type`` "robust",
    the Bollerslev-Wooldridge sandwich, default as in ``arch``, or "nonrobust"). ``lookahead`` labels a fit made
    on data the evaluation later uses as out-of-sample (``point_in_time`` is True only with None).

    The returned ``FitResult`` carries the natural-unit parameters, SEs, the in-sample path re-filtered at the
    estimate on the decimal data (so ``fit.sigma2`` and ``fit.loglik`` equal ``filter_variance`` at
    ``fit.params``), information criteria, moments, flags (``converged``, ``boundary``, ``near_integrated``)
    and diagnostics (``n_backcast_lookahead`` = min(75, n), optimizer message / nit / start / grid size,
    ``optimizer_warnings``, ``se_status``, covariance matrices, ``bic_pct``). A non-converged optimization
    returns ``converged=False`` with the optimizer message (never silently)."""
    spec = _spec(spec)
    r, dates = _return_values(returns, "returns")
    init = _init(init)
    if not isinstance(cov_type, str) or cov_type not in _COV_TYPES_FIT:
        raise ValueError(f"cov_type must be one of {_COV_TYPES_FIT} (VF5), got {_short(cov_type)}")
    la = _lookahead(lookahead)
    n = r.size
    if n < MIN_OBS:
        raise ValueError(f"returns must have at least {MIN_OBS} observations for a QMLE fit (stated floor, "
                         f"contract VF4), got {n}")
    res = _est.qmle(r, spec, init=init, kappa=_fit_kappa(spec))      # a constant series raises naming returns
    return _fit_result(r, dates, spec, res, init=init, cov_type=cov_type, lookahead=la)


def _nan_fit(r: np.ndarray, dates: np.ndarray | None, spec: GarchSpec, res: Mapping[str, Any], *, init: str,
             cov_type: str, lookahead: str | None) -> FitResult:
    """A non-converged FitResult with NaN parameters, path and statistics (the optimizer returned a non-finite
    point): never a plausible-looking number."""
    n = int(r.size)
    nan_map = {k: math.nan for k in spec.param_names}
    diag = {"code": "optimizer_nonfinite", "message": res["message"], "nit": res["nit"],
            "optimizer_warnings": dict(res["optimizer_warnings"]), "n_backcast_lookahead": _lookahead_count(init, n)}
    nan_vec = np.full(n, np.nan)
    return FitResult(model_id=spec.model_id, spec=spec, params=nan_map, se=dict(nan_map), se_nonrobust=dict(nan_map),
                     se_robust=dict(nan_map), cov_type=cov_type, loglik=math.nan, aic=math.nan, bic=math.nan, nobs=n,
                     k=spec.k, sigma2=nan_vec, std_resid=nan_vec, sigma2_next=math.nan, converged=False,
                     boundary={}, near_integrated=False, persistence=math.nan, unconditional_variance=math.nan,
                     half_life=math.nan, kappa_minus=_fit_kappa(spec), scale=float(res["scale"]),
                     backcast=float(res["backcast"]), origin=_origin_of(dates, n), point_in_time=lookahead is None,
                     lookahead=lookahead, measure="P", diagnostics=diag)


def _fit_result(r: np.ndarray, dates: np.ndarray | None, spec: GarchSpec, res: Mapping[str, Any], *, init: str,
                cov_type: str, lookahead: str | None) -> FitResult:
    if not all(math.isfinite(v) for v in res["params"].values()):
        return _nan_fit(r, dates, spec, res, init=init, cov_type=cov_type, lookahead=lookahead)
    pr = _Params(spec, res["params"], "params (estimate)")
    f = _Filtered(r, pr, init)
    mom = _moments(pr)
    n, k = f.n, spec.k
    ll = f.loglik
    aic = -2.0 * ll + 2.0 * k
    bic = -2.0 * ll + k * math.log(n)
    converged = bool(res["converged"]) and f.code is None
    se_nr = res.get("se_nonrobust", {})
    se_r = res.get("se_robust", {})
    diag: dict[str, Any] = {
        "n_backcast_lookahead": _lookahead_count(init, n), "init": init, "mean": spec.mean, "dist": spec.dist,
        "message": res["message"], "nit": res["nit"], "start": res["start"], "n_starts": res["n_starts"],
        "n_optimized_starts": _est._N_BEST, "optimizer_warnings": dict(res["optimizer_warnings"]),
        "se_status": res["se_status"], "hessian_min_eig": res.get("hessian_min_eig", math.nan),
        "cov_robust": res.get("cov_robust"), "cov_nonrobust": res.get("cov_nonrobust"),
        "param_names": spec.param_names, "loglik_scaled": res["loglik_scaled"],
        "loglik_optimizer": res["loglik"], "bic_pct": bic + 2.0 * n * math.log(PCT_SCALE),
        "persistence_bound": 1.0 - _est._PERSISTENCE_MARGIN,
        "persistence_at_bound": bool(mom["persistence"] >= 1.0 - _est._PERSISTENCE_MARGIN - _est._BOUNDARY_TOL),
        "scale_map": "omega = omega_x s^2, mu = mu_x s, loglik = loglik_x - n ln s (GV-10)",
    }
    if not converged:
        diag["code"] = "not_converged" if f.code is None else f.code
    return FitResult(
        model_id=spec.model_id, spec=spec, params=pr.values,
        se=se_r if cov_type == "robust" else se_nr, se_nonrobust=se_nr, se_robust=se_r, cov_type=cov_type,
        loglik=ll, aic=aic, bic=bic, nobs=n, k=k, sigma2=f.sigma2, std_resid=f.std_resid(),
        sigma2_next=f.sigma2_next, converged=converged, boundary=res["boundary"],
        near_integrated=bool(mom["persistence"] > 1.0 - NEAR_INTEGRATED_TOL), persistence=mom["persistence"],
        unconditional_variance=mom["unconditional_variance"], half_life=mom["half_life"],
        kappa_minus=mom["kappa_minus"], scale=float(res["scale"]), backcast=f.bc, origin=_origin_of(dates, n),
        point_in_time=lookahead is None, lookahead=lookahead, measure="P", diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# forecasting
# --------------------------------------------------------------------------------------------- #
def _closed_form_ok(spec: GarchSpec, P: float) -> bool:
    return spec.p == 1 and spec.q <= 1 and P < 1.0


def _analytic_path(pr: _Params, v1: float, hist: Mapping[str, list[float]], H: int) -> tuple[np.ndarray, str]:
    spec, P = pr.spec, pr.persistence
    if _closed_form_ok(spec, P):
        vbar = pr.omega / (1.0 - P)
        h = np.arange(H, dtype=np.float64)
        return vbar + P ** h * (v1 - vbar), "closed_form"
    L = spec.max_lag
    e2, ng, s2 = deque(hist["e2"], maxlen=L), deque(hist["neg"], maxlen=L), deque(hist["s2"], maxlen=L)
    al, ga, be, kap, w = pr.alpha.tolist(), pr.gamma.tolist(), pr.beta.tolist(), pr.kappa, pr.omega
    out = [v1]
    v = v1
    for _ in range(1, H):
        e2.append(v)
        ng.append(kap * v)
        s2.append(v)
        v = w
        for i, a in enumerate(al, start=1):
            v += a * e2[-i]
        for i, g in enumerate(ga, start=1):
            v += g * ng[-i]
        for j, b in enumerate(be, start=1):
            v += b * s2[-j]
        out.append(v)
    return np.array(out), "recursion"


def _simulated_path(pr: _Params, v1: float, hist: Mapping[str, list[float]], H: int, n_sims: int,
                    rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Monte Carlo E_t σ²_{t+h}: ``n_sims`` paths from the origin state; one batch of standardized draws per step
    (``innovations.standardized_draws``); returns (mean, standard error) per horizon (h = 1 is deterministic)."""
    spec = pr.spec
    L = spec.max_lag
    M = n_sims
    e2 = deque((np.full(M, x) for x in hist["e2"]), maxlen=L)
    ng = deque((np.full(M, x) for x in hist["neg"]), maxlen=L)
    s2 = deque((np.full(M, x) for x in hist["s2"]), maxlen=L)
    mean = np.empty(H)
    se = np.empty(H)
    root = math.sqrt(M)
    for h in range(H):
        if h == 0:
            v = np.full(M, v1)
        else:
            v = np.full(M, pr.omega)
            for i, a in enumerate(pr.alpha.tolist(), start=1):
                v = v + a * e2[-i]
            for i, g in enumerate(pr.gamma.tolist(), start=1):
                v = v + g * ng[-i]
            for j, b in enumerate(pr.beta.tolist(), start=1):
                v = v + b * s2[-j]
        mean[h] = float(np.mean(v))
        se[h] = float(np.std(v, ddof=1)) / root
        z = standardized_draws(rng, M, dist=spec.dist, nu=pr.nu)
        ee = v * z * z
        e2.append(ee)
        ng.append(ee * (z < 0.0))
        s2.append(v)
    return mean, se


def _method(method: Any) -> str:
    if not isinstance(method, str) or method not in _FORECAST_METHODS:
        raise ValueError(f"method must be one of {_FORECAST_METHODS}, got {_short(method)}")
    return method


def _forecast_core(pr: _Params, v1: float, hist: Mapping[str, list[float]], H: int, *, method: str,
                   n_sims: Any, seed: Any) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    mom = _moments(pr)
    diag: dict[str, Any] = {"sigma2_next": v1, **mom, "integrated": bool(pr.persistence >= 1.0)}
    if method == "analytic":
        path, rule = _analytic_path(pr, v1, hist, H)
        diag["forecast_rule"] = rule
        return path, None, diag
    m = _int(n_sims, "n_sims", lower=2)
    rng, info = make_rng(seed)
    mean, se = _simulated_path(pr, v1, hist, H, m, rng)
    diag.update(forecast_rule="monte_carlo", n_sims=m, seed=info["seed"], seed_drawn=info["seed_drawn"])
    return mean, se, diag


def _build_forecast(*, spec: GarchSpec, origin: Any, variance: np.ndarray, stderr: np.ndarray | None,
                    method: str, n_obs: int, point_in_time: bool, lookahead: str | None,
                    params: Mapping[str, float], diagnostics: Mapping[str, Any]) -> ForecastResult:
    diag = dict(diagnostics)
    if np.isnan(variance).any() and "code" not in diag:
        diag["code"] = "nonfinite_forecast"
    if stderr is not None and np.isnan(stderr).any() and "code" not in diag:
        diag["code"] = "nonfinite_forecast"
    return ForecastResult(origin=origin, horizons=np.arange(1, variance.size + 1), variance=variance,
                          method=method, model_id=spec.model_id, measure="P-forecast:" + spec.model_id,
                          n_obs=n_obs, point_in_time=point_in_time, lookahead=lookahead, params=params,
                          stderr=stderr, diagnostics=diag)


def _nan_forecast(*, spec: GarchSpec, origin: Any, H: int, method: str, n_obs: int, params: Mapping[str, float],
                  code: str, seed: Any, point_in_time: bool, lookahead: str | None,
                  extra: Mapping[str, Any] | None = None) -> ForecastResult:
    """An all-NaN forecast with ``diagnostics["code"]`` (VF7 (a)). It used no data after its origin, so it keeps
    the caller's point-in-time label (a NaN at an early origin must not mark a whole evaluation non-PIT)."""
    diag: dict[str, Any] = {"code": code, **(extra or {})}
    stderr = None
    if method == "simulation":
        _, info = make_rng(seed)
        diag.update(seed=info["seed"], seed_drawn=info["seed_drawn"])
        stderr = np.full(H, np.nan)
    p = {k: (v if math.isfinite(v) else math.nan) for k, v in params.items()} if params else {}
    return ForecastResult(origin=origin, horizons=np.arange(1, H + 1), variance=np.full(H, np.nan), method=method,
                          model_id=spec.model_id, measure="P-forecast:" + spec.model_id, n_obs=n_obs,
                          point_in_time=point_in_time, lookahead=lookahead, params=p, stderr=stderr,
                          diagnostics=diag)


def forecast(fit: FitResult, horizon: int, *, method: str = "analytic", n_sims: int = 100_000,
             seed: Any = DEFAULT_SEED) -> ForecastResult:
    """E_t σ²_{t+h}, h = 1..``horizon``, from a GARCH-family ``FitResult`` at its origin (VF6; module
    docstring): the closed form for ARCH(1) / GARCH(1,1) / GJR(1,1), the recursion otherwise
    (``method="analytic"``, the default), or the mean of ``n_sims`` seeded simulated paths with its standard
    error (``method="simulation"``, R3: ``seed`` recorded in ``diagnostics["seed"]``). The history at the origin
    is read from ``fit.sigma2`` / ``fit.std_resid`` (ε_t = z_t σ_t) and h = 1 is ``fit.sigma2_next``. A fit with
    ``converged=False`` gives NaN with code ``no_converged_fit`` (forecast its parameters explicitly with
    ``forecast_with_params`` if wanted). Label ``"P-forecast:<model_id>"``; ``point_in_time`` / ``lookahead``
    from the fit."""
    if not isinstance(fit, FitResult) or not isinstance(fit.spec, GarchSpec):
        raise ValueError(f"fit must be a GARCH-family FitResult (spec a GarchSpec), got {_short(fit)}")
    spec = fit.spec
    H = _horizon(horizon)
    method = _method(method)
    if not fit.converged:
        return _nan_forecast(spec=spec, origin=fit.origin, H=H, method=method, n_obs=fit.nobs, params=fit.params,
                             code=_PENALTY_CODE, seed=seed, point_in_time=fit.point_in_time,
                             lookahead=fit.lookahead)
    pr = _Params(spec, fit.params, "fit.params")
    with np.errstate(all="ignore"):
        eps = fit.std_resid * np.sqrt(fit.sigma2)
    hist = _history(eps, fit.sigma2, fit.backcast, spec.max_lag)
    path, se, diag = _forecast_core(pr, fit.sigma2_next, hist, H, method=method, n_sims=n_sims, seed=seed)
    return _build_forecast(spec=spec, origin=fit.origin, variance=path, stderr=se, method=method, n_obs=fit.nobs,
                           point_in_time=fit.point_in_time, lookahead=fit.lookahead, params=fit.params,
                           diagnostics={**diag, "source": "fit"})


def forecast_with_params(returns: Any, spec: GarchSpec, params: Mapping[str, float], horizon: int, *,
                         init: str = "backcast", method: str = "analytic", n_sims: int = 100_000,
                         seed: Any = DEFAULT_SEED, lookahead: str | None = None) -> ForecastResult:
    """Filter ``returns`` at the given (e.g. stale, between refits) ``params`` and forecast from the last
    observation (VF6, VF7): the origin is the last session date (``ReturnSeries``) or index (array), the backcast
    comes from this sample's own first min(75, n) residuals (VF3). ``lookahead`` (keyword-only addition, default
    None) labels parameters estimated on the evaluated sample (``point_in_time=False``)."""
    spec = _spec(spec)
    r, dates = _return_values(returns, "returns")
    pr = _Params(spec, params)
    H = _horizon(horizon)
    init = _init(init)
    method = _method(method)
    la = _lookahead(lookahead)
    f = _Filtered(r, pr, init)
    origin = _origin_of(dates, f.n)
    return _forecast_from_filtered(spec, pr, f, H, origin=origin, n_obs=f.n, method=method, n_sims=n_sims,
                                   seed=seed, lookahead=la, extra={"init": init, "source": "params"})


def _forecast_from_filtered(spec: GarchSpec, pr: _Params, f: _Filtered, H: int, *, origin: Any, n_obs: int,
                            method: str, n_sims: Any, seed: Any, lookahead: str | None,
                            extra: Mapping[str, Any]) -> ForecastResult:
    if f.code is not None or not math.isfinite(f.sigma2_next):
        return _nan_forecast(spec=spec, origin=origin, H=H, method=method, n_obs=n_obs, params=pr.values,
                             code=f.code or "nonfinite_variance", seed=seed, point_in_time=lookahead is None,
                             lookahead=lookahead, extra=extra)
    hist = f.history(spec.max_lag)
    path, se, diag = _forecast_core(pr, f.sigma2_next, hist, H, method=method, n_sims=n_sims, seed=seed)
    diag.update(backcast=f.bc, n_backcast_lookahead=_lookahead_count(extra.get("init", "backcast"), f.n), **extra)
    return _build_forecast(spec=spec, origin=origin, variance=path, stderr=se, method=method, n_obs=n_obs,
                           point_in_time=lookahead is None, lookahead=lookahead, params=pr.values,
                           diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# simulation
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class SimulatedGarch:
    """Seeded GARCH-family paths (``simulate``): ``returns`` and ``sigma2`` of shape (n_paths, n), read-only;
    ``sigma2[:, t]`` is the conditional variance of ``returns[:, t]``. ``spec``, ``params`` (read-only),
    ``measure`` ``"P"`` (P only in P6), ``units``, ``diagnostics`` (seed, seed_drawn, burn, sigma2_0, n_paths,
    persistence, kappa_minus, model_id)."""

    returns: np.ndarray
    sigma2: np.ndarray
    spec: GarchSpec
    params: Mapping[str, float]
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        if self.measure != "P":
            raise ValueError(f"measure must be 'P' in Phase 6 (a Q label needs a risk-neutral mean / Duan-type "
                             f"change of measure, deferred), got {_short(self.measure)}")
        if not isinstance(self.spec, GarchSpec):
            raise ValueError(f"spec must be a GarchSpec, got {_short(self.spec)}")
        arrs = {}
        for name in ("returns", "sigma2"):
            a = np.array(getattr(self, name), dtype=np.float64, copy=True)
            if a.ndim != 2:
                raise ValueError(f"{name} must be 2-D (n_paths, n), got shape {a.shape}")
            a.setflags(write=False)
            arrs[name] = a
        if arrs["returns"].shape != arrs["sigma2"].shape:
            raise ValueError("returns and sigma2 must have the same shape")
        put(self, "returns", arrs["returns"])
        put(self, "sigma2", arrs["sigma2"])
        put(self, "params", MappingProxyType({str(k): float(v) for k, v in self.params.items()}))
        put(self, "units", MappingProxyType({**_SIM_UNITS, **dict(self.units)}))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))

    @property
    def n_paths(self) -> int:
        return int(self.returns.shape[0])

    @property
    def n(self) -> int:
        return int(self.returns.shape[1])


def _simulate_core(omega: float, alpha: np.ndarray, gamma: np.ndarray, beta: np.ndarray, *, mu: float,
                   z: np.ndarray, burn: int, sigma2_0: float, kappa: float) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized over paths: z (n_paths, n + burn) standardized draws; σ²[:, 0] = σ²_0, pre-sample ε² = σ² = σ²_0
    and ε²·1(ε<0) = κ⁻σ²_0; ε[:, t] = √σ²[:, t]·z[:, t]; returns (μ + ε, σ²) after the burn-in."""
    zt = np.ascontiguousarray(z.T)                         # (tot, n_paths): contiguous rows per time step
    tot, m = zt.shape
    eps = np.empty((tot, m))
    s2 = np.empty((tot, m))
    pre = float(sigma2_0)
    pre_neg = kappa * pre
    al, ga, be = alpha.tolist(), gamma.tolist(), beta.tolist()
    s2[0] = pre
    eps[0] = np.sqrt(s2[0]) * zt[0]
    for t in range(1, tot):
        v = np.full(m, omega)
        for i, a in enumerate(al, start=1):
            k = t - i
            v += a * (pre if k < 0 else eps[k] ** 2)
        for i, g in enumerate(ga, start=1):
            k = t - i
            v += g * (pre_neg if k < 0 else (eps[k] ** 2) * (eps[k] < 0.0))
        for j, b in enumerate(be, start=1):
            k = t - j
            v += b * (pre if k < 0 else s2[k])
        s2[t] = v
        eps[t] = np.sqrt(v) * zt[t]
    ret = eps[burn:] + mu if mu != 0.0 else eps[burn:]
    return np.ascontiguousarray(ret.T), np.ascontiguousarray(s2[burn:].T)


def _sim_measure(measure: Any) -> str:
    if measure != "P":
        raise ValueError(f"measure must be 'P' in Phase 6 (a Q simulation needs a risk-neutral mean / Duan-type "
                         f"change of measure, deferred to Phase 7+), got {_short(measure)}")
    return "P"


def simulate(spec: GarchSpec, params: Mapping[str, float], n: int, *, n_paths: int = 1, burn: int = 500,
             sigma2_0: float | None = None, seed: Any = DEFAULT_SEED, measure: str = "P") -> SimulatedGarch:
    """``n_paths`` seeded paths of length ``n`` after ``burn`` discarded steps (R3: ``seed`` default
    ``DEFAULT_SEED``; None draws and records entropy; a Generator is used in place and recorded as
    ``"generator"``). The recursion starts at σ²_0 = σ̄² (``sigma2_0`` is required when the persistence is ≥ 1)
    with pre-sample ε² = σ² = σ²_0 and ε²·1(ε<0) = κ⁻σ²_0; draws z of shape (n_paths, n + burn) come from the
    law's normative sampler (``innovations.standardized_draws``), so path 0 does not depend on ``n_paths``.
    ``measure`` accepts ``"P"`` only (any other label raises naming ``measure``)."""
    measure = _sim_measure(measure)
    spec = _spec(spec)
    pr = _Params(spec, params)
    n = _int(n, "n", lower=1)
    n_paths = _int(n_paths, "n_paths", lower=1)
    burn = _int(burn, "burn", lower=0)
    if sigma2_0 is None:
        if not pr.persistence < 1.0:
            raise ValueError(f"sigma2_0 is required when the persistence is >= 1 (P = {pr.persistence!r}: no "
                             "unconditional variance to start from)")
        s0, start = pr.omega / (1.0 - pr.persistence), "unconditional_variance"
    else:
        s0, start = _real(sigma2_0, "sigma2_0", allow_nan=False, lower=0.0, strict=True), "given"
    rng, info = make_rng(seed)
    z = standardized_draws(rng, (n_paths, n + burn), dist=spec.dist, nu=pr.nu)
    with np.errstate(over="ignore", invalid="ignore"):
        ret, s2 = _simulate_core(pr.omega, pr.alpha, pr.gamma, pr.beta, mu=pr.mu, z=z, burn=burn, sigma2_0=s0,
                                 kappa=pr.kappa)
    diag: dict[str, Any] = {"seed": info["seed"], "seed_drawn": info["seed_drawn"], "burn": burn,
                            "sigma2_0": s0, "start": start, "n_paths": n_paths, "model_id": spec.model_id,
                            "persistence": pr.persistence, "kappa_minus": pr.kappa}
    if not (np.isfinite(ret).all() and np.isfinite(s2).all()):
        diag["code"] = "nonfinite_path"
    return SimulatedGarch(returns=ret, sigma2=s2, spec=spec, params=pr.values, measure=measure, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# news impact
# --------------------------------------------------------------------------------------------- #
def _kernel_array(x: Any, name: str) -> np.ndarray:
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


def news_impact(spec: GarchSpec, params: Mapping[str, float], eps: Any) -> Any:
    """News-impact curve σ²_t as a function of the shock e = ε_{t−1} with every other lag at its unconditional
    value σ̄² (module docstring; Engle-Ng): GJR(1,1) ω + (α + γ·1(e<0)) e² + β σ̄². R1 over ``eps`` (decimal
    shocks; NaN propagates); output decimal² per session. Needs persistence < 1 (σ̄² exists), else ValueError
    naming ``params``."""
    spec = _spec(spec)
    pr = _Params(spec, params)
    if not pr.persistence < 1.0:
        raise ValueError(f"params: the news-impact curve needs persistence < 1 (sigma_bar^2 = omega / (1 - P)), "
                         f"got P = {pr.persistence!r}")
    scalar = all_scalar(eps)
    e = _kernel_array(eps, "eps")
    vbar = pr.omega / (1.0 - pr.persistence)
    rest = float(np.sum(pr.alpha[1:]) + pr.kappa * np.sum(pr.gamma[1:]) + np.sum(pr.beta)) * vbar
    g1 = float(pr.gamma[0]) if pr.gamma.size else 0.0
    out = pr.omega + (pr.alpha[0] + g1 * (e < 0.0)) * e * e + rest
    return to_output(out, scalar)


# --------------------------------------------------------------------------------------------- #
# VolModel binding and forecasters
# --------------------------------------------------------------------------------------------- #
class GarchModel:
    """The ``VolModel`` binding of a ``GarchSpec`` (contract C-M6): ``fit`` -> ``garch.fit``, ``filter`` ->
    ``filter_variance``, ``forecast`` -> ``forecast``, ``simulate`` -> ``simulate``, ``news_impact`` ->
    ``news_impact`` (thin delegation; the spec is fixed at construction). ``model_id`` is ``spec.model_id``."""

    def __init__(self, spec: GarchSpec = GarchSpec()):
        self.spec = _spec(spec)
        self.model_id = self.spec.model_id

    def __repr__(self) -> str:
        return f"GarchModel({self.spec!r})"

    def fit(self, returns: Any, **kw: Any) -> FitResult:
        return fit(returns, self.spec, **kw)

    def filter(self, returns: Any, params: Mapping[str, float]) -> FilterResult:
        return filter_variance(returns, self.spec, params)

    def forecast(self, fit: FitResult, horizon: int, **kw: Any) -> ForecastResult:
        if isinstance(fit, FitResult) and fit.spec != self.spec:
            raise ValueError(f"fit was made with {fit.spec!r}, not this model's {self.spec!r}")
        return forecast(fit, horizon, **kw)

    def simulate(self, params: Mapping[str, float], n: int, *, seed: Any = DEFAULT_SEED, **kw: Any) -> SimulatedGarch:
        return simulate(self.spec, params, n, seed=seed, **kw)

    def news_impact(self, params: Mapping[str, float], eps: Any) -> Any:
        return news_impact(self.spec, params, eps)


def _forecaster_id(x: Any, default: str) -> str:
    if x is None:
        return default
    if not isinstance(x, str) or not x or any(c.isspace() for c in x):
        raise ValueError(f"forecaster_id must be a non-empty str without whitespace, got {_short(x)}")
    return x


def _window(window: Any) -> ForecastInput:
    if not isinstance(window, ForecastInput):
        raise ValueError(f"window must be a volforecast.base.ForecastInput, got {_short(window)}")
    return window


class GarchForecaster:
    """The evaluator's GARCH-family forecaster (``base.Forecaster``; VF7).

    ``forecast(window, horizon, *, refit)``: with ``refit=True`` the QMLE is re-run on the window's returns (the
    whole window the evaluator passes, which ends at the origin; SEs are not computed, forecasts never use
    them); otherwise the parameters of the last converged refit are kept (stale between refits). The forecast is
    ``forecast_with_params`` on the window at those parameters (backcast from the window's own first 75
    observations, VF3). Failure policy VF7 (a): a non-converged refit keeps the last converged parameters,
    appends its origin to ``refit_failures`` (and ``refit_log``) and is reported in the forecast's
    ``diagnostics["refit_failures"]``; while no converged fit exists the forecast is NaN with code
    ``no_converged_fit``. A window labelled other than "P" raises naming ``returns``. ``model_id`` is
    ``spec.model_id``; ``forecaster_id`` defaults to it. The forecaster is stateful (the evaluator calls it in
    origin order)."""

    def __init__(self, spec: GarchSpec = GarchSpec(), *, init: str = "backcast", forecaster_id: str | None = None):
        self.spec = _spec(spec)
        self.init = _init(init)
        self.model_id = self.spec.model_id
        self.forecaster_id = _forecaster_id(forecaster_id, self.model_id)
        self.params: Mapping[str, float] | None = None
        self.params_origin: Any = None
        self.refit_log: list[Mapping[str, Any]] = []
        self.refit_failures: list[Any] = []

    def __repr__(self) -> str:
        return f"GarchForecaster({self.spec!r}, forecaster_id={self.forecaster_id!r})"

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        w = _window(window)
        H = _horizon(horizon)
        r = w.require_returns(who=self.forecaster_id)
        origin = w.origin_date if w.origin_date is not None else w.origin_index
        if refit:
            if r.size < MIN_OBS:
                raise ValueError(f"returns: the refit window has {r.size} observations, below the QMLE floor "
                                 f"{MIN_OBS} (forecaster {self.forecaster_id!r})")
            try:
                res = _est.qmle(r, self.spec, init=self.init, kappa=_fit_kappa(self.spec), with_se=False)
            except ValueError as exc:
                raise ValueError(f"returns: {exc} (forecaster {self.forecaster_id!r}, origin {origin})") from None
            ok = bool(res["converged"])
            self.refit_log.append(MappingProxyType({"origin": origin, "origin_index": w.origin_index,
                                                    "converged": ok, "message": res["message"],
                                                    "n_obs": int(r.size)}))
            if ok:
                self.params = MappingProxyType(dict(res["params"]))
                self.params_origin = origin
            else:
                self.refit_failures.append(origin)
        extra = {"refit": bool(refit), "refit_failures": tuple(self.refit_failures),
                 "n_refits": len(self.refit_log), "params_origin": self.params_origin, "init": self.init}
        if self.params is None:
            nan_params = {nm: math.nan for nm in self.spec.param_names}
            return _nan_forecast(spec=self.spec, origin=origin, H=H, method="analytic", n_obs=w.n,
                                 params=nan_params, code=_PENALTY_CODE, seed=DEFAULT_SEED, point_in_time=True,
                                 lookahead=None, extra=extra)
        pr = _Params(self.spec, self.params)
        f = _Filtered(r, pr, self.init)
        return _forecast_from_filtered(self.spec, pr, f, H, origin=origin, n_obs=w.n, method="analytic",
                                       n_sims=None, seed=None, lookahead=None, extra={**extra, "source": "refit"})


class ParamForecaster:
    """A forecaster with FIXED parameters (no fitting; ``refit`` ignored): the "true-parameter" model of the
    evaluation tests. Each call is ``forecast_with_params`` on the window (backcast from the window's own first
    75 observations). ``lookahead`` (keyword-only addition, default None): label parameters that were estimated
    on the evaluated sample (every forecast then has ``point_in_time=False``)."""

    def __init__(self, spec: GarchSpec, params: Mapping[str, float], *, init: str = "backcast",
                 forecaster_id: str | None = None, lookahead: str | None = None):
        self.spec = _spec(spec)
        self._pr = _Params(self.spec, params)
        self.params = self._pr.values
        self.init = _init(init)
        self.lookahead = _lookahead(lookahead)
        self.model_id = self.spec.model_id
        self.forecaster_id = _forecaster_id(forecaster_id, self.model_id)

    def __repr__(self) -> str:
        return f"ParamForecaster({self.spec!r}, forecaster_id={self.forecaster_id!r})"

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        w = _window(window)
        H = _horizon(horizon)
        r = w.require_returns(who=self.forecaster_id)
        origin = w.origin_date if w.origin_date is not None else w.origin_index
        f = _Filtered(r, self._pr, self.init)
        return _forecast_from_filtered(self.spec, self._pr, f, H, origin=origin, n_obs=w.n, method="analytic",
                                       n_sims=None, seed=None, lookahead=self.lookahead,
                                       extra={"refit": bool(refit), "init": self.init, "source": "fixed_params"})
