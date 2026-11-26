"""RiskMetrics EWMA variance: filter, weights, window statistics, the ``VolModel`` binding and the forecaster [M].

Purpose
    The exponentially weighted moving-average variance of decimal log returns with a FIXED decay λ (default 0.94,
    RiskMetrics daily; no estimation and no look-ahead, contract VF15), on the same schema as the GARCH family
    (VF1, §5.2):

    * ``ewma_variance``     the filtered path -> ``FilterResult`` (model_id ``"ewma"``, params {"lam": λ});
    * ``ewma_weights``      the weight of lag n (R1 over n), ``ewma_window_stats`` (effective window, centre of mass,
                            weight half-life);
    * ``EWMAModel``         the ``VolModel`` binding (fit with fixed λ, filter, flat forecast, seeded IGARCH-type
                            simulation, news impact);
    * ``EWMAForecaster``    the evaluator's forecaster (flat forecast from the window's own filter).

Equations (zero mean: the returns are used as given)
    σ²_1 = bc (``recursions.backcast`` of the sample's own first min(75, n) returns, VF3; ``init="sample_var"``:
        mean of r²);  σ²_t = λ σ²_{t−1} + (1 − λ) r²_{t−1},  t = 2..n+1
    w_n = (1 − λ) λ^{n−1} (weight of r²_{t−n} in σ²_{t+1}, n ≥ 1);  Σ_{n≤N} w_n = 1 − λ^N
    effective window 1/(1 − λ);  centre of mass λ/(1 − λ);  weight half-life ln ½ / ln λ (sessions)
    forecast: E_t σ²_{t+h} = σ²_{t+1} for every h (flat; the integrated limit of GARCH with ω = 0, α = 1 − λ,
        β = λ: persistence 1, no unconditional variance)
    news impact: σ²_t = λ s² + (1 − λ) e², s² = σ²_{t−1} given (``params["sigma2_prev"]``)

Units
    Returns decimal log returns; σ², bc, s² decimal² per session (unannualized); λ dimensionless; window statistics
    in sessions; log-likelihoods (Gaussian quasi-likelihood, informative only) in nats.

Labels and point in time
    Inputs must be P (a ``ReturnSeries`` labelled otherwise raises naming ``returns``; arrays are taken as P).
    Results: ``FilterResult`` / ``FitResult`` ``"P"``; forecasts ``"P-forecast:ewma"``. The first min(75, n)
    in-sample values use the backcast's in-sample look-ahead (``diagnostics["n_backcast_lookahead"]``); the
    point-in-time path is the sequence of rolling one-step forecasts (``EWMAForecaster`` in the evaluator).

Input policy (contract §0.2)
    returns as in ``garch``; 0 < λ < 1 (bools refused); ``init`` ∈ ("backcast", "sample_var"); ``ewma_weights``
    is an R1 kernel over ``n`` (ints ≥ 1; a scalar gives a Python float, an array the same shape);
    ``news_impact`` is R1 over ``eps`` (NaN propagates, ±inf raises). A zero variance cell (all-zero returns
    before it and a zero backcast) gives NaN standardized residuals and a NaN log-likelihood with
    ``diagnostics["code"] = "zero_variance"``.

Sources: Phase 6 interface contract §0.3 VF1, VF3, VF6, VF7, VF14, VF15, §5.2, §5.4; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
    §3.9 (EWMA), §5.3, §9.4 (weights, long-run limit); specs/COMPONENT_CATALOG.md GV.C18; RiskMetrics Technical
    Document (1996) λ = 0.94. Tag [M].

Limitations
    λ is fixed (QMLE of λ, ``fit_ewma_lambda``, is optional [X] and not in P6, contract §14). Zero mean only. The
    flat forecast ignores mean reversion by construction (EWMA is integrated).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import all_scalar, to_output
from .._util.rng import DEFAULT_SEED, make_rng
from . import garch as _g
from .base import (
    FilterResult, FitResult, ForecastInput, ForecastResult, _lookahead, _real, _return_values, _short,
)
from .innovations import _terms_unchecked, kappa_minus, standardized_draws
from .recursions import RISKMETRICS_LAMBDA, _backcast, _ewma_path

__all__ = ["MODEL_ID", "RISKMETRICS_LAMBDA", "ewma_variance", "ewma_weights", "ewma_window_stats", "EWMAModel",
           "EWMAForecaster"]

#: model id / forecast label suffix of the EWMA (contract VF14)
MODEL_ID = "ewma"


def _lam(x: Any, name: str = "lam") -> float:
    v = _real(x, name, allow_nan=False)
    if not 0.0 < v < 1.0:
        raise ValueError(f"{name} must be in (0, 1) (EWMA decay), got {v!r}")
    return v


def _init(init: Any) -> str:
    if not isinstance(init, str) or init not in _g.INITS:
        raise ValueError(f"init must be one of {_g.INITS} (VF3), got {_short(init)}")
    return init


class _Path:
    """One EWMA-filtered sample (n + 1 variances, backcast, Gaussian quasi-likelihood)."""

    __slots__ = ("r", "path", "bc", "loglik", "code", "n")

    def __init__(self, r: np.ndarray, lam: float, init: str):
        bc = _backcast(r) if init == "backcast" else float(np.mean(r * r))
        path = _ewma_path(r, lam, bc)
        s2 = path[:-1]
        code = None
        if np.all(s2 > 0.0):
            ll = float(np.sum(_terms_unchecked(r, s2, "normal", None)))
        else:
            ll, code = math.nan, "zero_variance"
        self.r, self.path, self.bc, self.loglik, self.code, self.n = r, path, float(bc), ll, code, int(r.size)

    @property
    def sigma2(self) -> np.ndarray:
        return self.path[:-1]

    @property
    def sigma2_next(self) -> float:
        return float(self.path[-1])

    def std_resid(self) -> np.ndarray:
        s = np.sqrt(self.sigma2)
        out = np.full(self.n, np.nan)
        ok = s > 0.0
        out[ok] = self.r[ok] / s[ok]
        return out


def _stats(lam: float) -> dict[str, float]:
    return {"effective_window": 1.0 / (1.0 - lam), "centre_of_mass": lam / (1.0 - lam),
            "weight_half_life": math.log(0.5) / math.log(lam)}


def ewma_window_stats(lam: float) -> Mapping[str, float]:
    """``effective_window`` 1/(1 − λ), ``centre_of_mass`` λ/(1 − λ) and ``weight_half_life`` ln ½ / ln λ, in
    sessions (read-only mapping of Python floats)."""
    return MappingProxyType(_stats(_lam(lam)))


def ewma_weights(lam: float, n: Any) -> Any:
    """Weight w_n = (1 − λ) λ^{n−1} of the squared return n sessions before the forecast (n = 1 is the latest),
    R1 over ``n`` (integers ≥ 1: a scalar gives a Python float, an array the same shape). The vector of the first N
    weights is ``ewma_weights(lam, np.arange(1, N + 1))``; its sum is 1 − λ^N."""
    lm = _lam(lam)
    scalar = all_scalar(n)
    try:
        raw = np.asarray(n)
    except (TypeError, ValueError):
        raise ValueError(f"n must be integer lags >= 1, got {_short(n)}") from None
    if raw.dtype.kind == "b" or raw.dtype.kind not in "iu":
        raise ValueError(f"n must be integer lags >= 1 (not bools, floats or text), got {_short(n)}")
    k = raw.astype(np.int64)
    if (k < 1).any():
        raise ValueError(f"n must be integer lags >= 1, got {_short(n)}")
    return to_output((1.0 - lm) * lm ** (k - 1).astype(np.float64), scalar)


def ewma_variance(returns: Any, *, lam: float = RISKMETRICS_LAMBDA, init: str = "backcast") -> FilterResult:
    """EWMA variance path σ²_1..σ²_n, ``sigma2_next`` σ²_{n+1} (the flat forecast at the origin), standardized
    residuals, the Gaussian quasi-log-likelihood and the backcast (module docstring). ``model_id`` ``"ewma"``,
    ``params`` {"lam": λ}, label ``"P"``; ``origin`` the last session date (``ReturnSeries``) or index (array)."""
    r, dates = _return_values(returns, "returns")
    lm = _lam(lam)
    init = _init(init)
    p = _Path(r, lm, init)
    diag: dict[str, Any] = {"init": init, "n_backcast_lookahead": _g._lookahead_count(init, p.n), "lam": lm,
                            **_stats(lm)}
    if p.code:
        diag["code"] = p.code
    return FilterResult(sigma2=p.sigma2, sigma2_next=p.sigma2_next, std_resid=p.std_resid(), loglik=p.loglik,
                        backcast=p.bc, model_id=MODEL_ID, params={"lam": lm},
                        origin=_g._origin_of(dates, p.n), measure="P", diagnostics=diag)


def _flat_forecast(v1: float, H: int, *, origin: Any, n_obs: int, lam: float, point_in_time: bool,
                   lookahead: str | None, diagnostics: Mapping[str, Any]) -> ForecastResult:
    return ForecastResult(origin=origin, horizons=np.arange(1, H + 1), variance=np.full(H, v1), method="analytic",
                          model_id=MODEL_ID, measure="P-forecast:" + MODEL_ID, n_obs=n_obs,
                          point_in_time=point_in_time, lookahead=lookahead, params={"lam": lam},
                          diagnostics={"sigma2_next": v1, "forecast_rule": "flat", "integrated": True,
                                       **diagnostics})


class EWMAModel:
    """The ``VolModel`` binding of the fixed-λ EWMA (model_id ``"ewma"``; contract §5.2, C-M6):

    * ``fit(returns, *, lookahead=None)`` -> ``FitResult`` with the fixed λ (no estimation: ``converged`` True,
      ``cov_type`` "none" and empty SE maps, k = 0, persistence 1, ``near_integrated`` True, σ̄² and half-life
      NaN, ``scale`` NaN: no QMLE), the in-sample path of ``ewma_variance``;
    * ``filter(returns, params)`` -> ``ewma_variance(returns, lam=params["lam"], init=self.init)``;
    * ``forecast(fit, horizon)`` -> flat ``fit.sigma2_next``;
    * ``simulate(params, n, *, seed, sigma2_0, n_paths=1, burn=0)`` -> a seeded IGARCH-type recursion
      σ²_{t+1} = λσ²_t + (1 − λ)ε²_t (``SimulatedGarch`` with the equivalent GARCH(1,1) spec, ω = 0,
      α = 1 − λ, β = λ); ``sigma2_0`` is required (no unconditional variance);
    * ``news_impact(params, eps)`` -> λ s² + (1 − λ) e² with s² = ``params["sigma2_prev"]`` (required) and λ =
      ``params["lam"]`` (default this model's λ)."""

    def __init__(self, *, lam: float = RISKMETRICS_LAMBDA, init: str = "backcast"):
        self.lam = _lam(lam)
        self.init = _init(init)
        self.model_id = MODEL_ID

    def __repr__(self) -> str:
        return f"EWMAModel(lam={self.lam!r}, init={self.init!r})"

    def fit(self, returns: Any, *, lookahead: str | None = None) -> FitResult:
        r, dates = _return_values(returns, "returns")
        la = _lookahead(lookahead)
        p = _Path(r, self.lam, self.init)
        diag: dict[str, Any] = {"estimation": "none (lam fixed, contract VF15)", "integrated": True,
                                "init": self.init, "n_backcast_lookahead": _g._lookahead_count(self.init, p.n),
                                **_stats(self.lam)}
        if p.code:
            diag["code"] = p.code
        ll = p.loglik
        return FitResult(model_id=MODEL_ID, spec=None, params={"lam": self.lam}, se={}, se_nonrobust={},
                         se_robust={}, cov_type="none", loglik=ll, aic=-2.0 * ll, bic=-2.0 * ll, nobs=p.n, k=0,
                         sigma2=p.sigma2, std_resid=p.std_resid(), sigma2_next=p.sigma2_next, converged=True,
                         boundary={"lam": False}, near_integrated=True, persistence=1.0,
                         unconditional_variance=math.nan, half_life=math.nan,
                         kappa_minus=kappa_minus("normal"), scale=math.nan, backcast=p.bc,
                         origin=_g._origin_of(dates, p.n), point_in_time=la is None, lookahead=la, measure="P",
                         diagnostics=diag)

    def filter(self, returns: Any, params: Mapping[str, float]) -> FilterResult:
        return ewma_variance(returns, lam=_param_lam(params, self.lam, require=True), init=self.init)

    def forecast(self, fit: FitResult, horizon: int, **kw: Any) -> ForecastResult:
        if not isinstance(fit, FitResult) or fit.model_id != MODEL_ID:
            raise ValueError(f"fit must be an EWMA FitResult (model_id 'ewma'), got {_short(fit)}")
        if kw:
            raise ValueError(f"EWMAModel.forecast takes no options (the forecast is flat), got {sorted(kw)}")
        H = _g._horizon(horizon)
        lam = _lam(fit.params["lam"], "fit.params['lam']")
        return _flat_forecast(fit.sigma2_next, H, origin=fit.origin, n_obs=fit.nobs, lam=lam,
                              point_in_time=fit.point_in_time, lookahead=fit.lookahead,
                              diagnostics={"source": "fit"})

    def simulate(self, params: Mapping[str, float], n: int, *, seed: Any = DEFAULT_SEED, sigma2_0: Any = None,
                 n_paths: int = 1, burn: int = 0, measure: str = "P") -> _g.SimulatedGarch:
        measure = _g._sim_measure(measure)
        lam = _param_lam(params, self.lam, require=False)
        n = _g._int(n, "n", lower=1)
        n_paths = _g._int(n_paths, "n_paths", lower=1)
        burn = _g._int(burn, "burn", lower=0)
        if sigma2_0 is None:
            raise ValueError("sigma2_0 is required to simulate the EWMA (integrated: no unconditional variance)")
        s0 = _real(sigma2_0, "sigma2_0", allow_nan=False, lower=0.0, strict=True)
        rng, info = make_rng(seed)
        z = standardized_draws(rng, (n_paths, n + burn))
        with np.errstate(over="ignore", invalid="ignore"):
            ret, s2 = _g._simulate_core(0.0, np.array([1.0 - lam]), np.array([]), np.array([lam]), mu=0.0, z=z,
                                        burn=burn, sigma2_0=s0, kappa=kappa_minus("normal"))
        diag = {"seed": info["seed"], "seed_drawn": info["seed_drawn"], "burn": burn, "sigma2_0": s0,
                "start": "given", "n_paths": n_paths, "model_id": MODEL_ID, "lam": lam, "persistence": 1.0,
                "representation": "GARCH(1,1) with omega 0, alpha 1 - lam, beta lam (IGARCH)"}
        return _g.SimulatedGarch(returns=ret, sigma2=s2, spec=_g.GarchSpec(),
                                 params={"omega": 0.0, "alpha[1]": 1.0 - lam, "beta[1]": lam}, measure=measure,
                                 diagnostics=diag)

    def news_impact(self, params: Mapping[str, float], eps: Any) -> Any:
        if not isinstance(params, Mapping) or "sigma2_prev" not in params:
            raise ValueError("params must carry 'sigma2_prev' (the previous variance s^2, decimal^2 per session) "
                             "for the EWMA news-impact curve")
        s2 = _real(params["sigma2_prev"], "params['sigma2_prev']", allow_nan=False, lower=0.0)
        lam = _param_lam(params, self.lam, require=False)
        scalar = all_scalar(eps)
        e = _g._kernel_array(eps, "eps")
        return to_output(lam * s2 + (1.0 - lam) * e * e, scalar)


def _param_lam(params: Any, default: float, *, require: bool) -> float:
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping (e.g. {{'lam': 0.94}}), got {_short(params)}")
    if "lam" not in params:
        if require:
            raise ValueError("params must carry 'lam' (the EWMA decay)")
        return default
    return _lam(params["lam"], "params['lam']")


class EWMAForecaster:
    """The evaluator's EWMA forecaster (``base.Forecaster``; forecaster_id ``"ewma"``): at every origin the window's
    own filter (backcast from its first 75 returns, or the window's sample variance with ``init="sample_var"``;
    VF3, ``n_backcast_lookahead`` 75 or n) gives σ²_{t+1}, forecast flat for every horizon. No
    parameters are estimated, so ``refit`` is ignored. A window labelled other than "P" raises naming
    ``returns``."""

    def __init__(self, *, lam: float = RISKMETRICS_LAMBDA, init: str = "backcast"):
        self.lam = _lam(lam)
        self.init = _init(init)
        self.forecaster_id = MODEL_ID
        self.model_id = MODEL_ID

    def __repr__(self) -> str:
        return f"EWMAForecaster(lam={self.lam!r})"

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        w = _g._window(window)
        H = _g._horizon(horizon)
        r = w.require_returns(who=self.forecaster_id)
        origin = w.origin_date if w.origin_date is not None else w.origin_index
        p = _Path(r, self.lam, self.init)
        return _flat_forecast(p.sigma2_next, H, origin=origin, n_obs=w.n, lam=self.lam, point_in_time=True,
                              lookahead=None,
                              diagnostics={"refit": bool(refit), "init": self.init, "backcast": p.bc,
                                           "n_backcast_lookahead": _g._lookahead_count(self.init, p.n),
                                           "source": "window"})
