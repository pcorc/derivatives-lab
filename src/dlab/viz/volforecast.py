"""Track V figures V1-V4 and the Track V cause → effect dashboard.

Purpose
    The GREEKS §4.5 Track V figures over ``dlab.volforecast`` (contract DG4; EGARCH / APARCH / DCC are Deferred):

    * V1 ``vf_paths_data``: one return series (by default simulated from a GJR(1,1) with a recorded seed) and the
      conditional σ path of every model filtered on it at its parameters (``garch.filter_variance``,
      ``ewma.ewma_variance``), annualized for display (√(A σ²_t));
    * V2 ``vf_term_structure_data``: E_t σ²_{t+h}, h = 1..H, per model: mean reversion of ARCH / GARCH / GJR
      to σ̄² against the flat EWMA (integrated) and constant forecasts; from a given σ²_{t+1} (the closed forms
      of ``garch`` on ``garch.garch_moments``) or from a return series (``garch.forecast_with_params``,
      ``EWMAModel.forecast``: the library forecasts);
    * V3 ``vf_nic_data``: news-impact curves σ²_t(ε_{t−1}) at the long-run variance (``garch.news_impact``;
      EWMA at a stated previous variance), the GJR asymmetry (κ⁻ = ½ for normal innovations, ERRATA GV-07);
    * V4 ``vf_forecast_value_data``: forecast → total variance → σ_BS = √(TV/T_cal) → Black-Scholes value and
      Greeks per model through ``volforecast.bridge.forecast_value`` (ERRATA GV-15 / GV-23), next to the wrong
      A-annualized route √(TV·A/n) (documented contrast, never the bridge);
    * ``vf_dashboard_data``: model → paths → term structure → news impact → forecast value, composed from the
      four builders (no new computation; each panel keeps its builder's labels and units).

API (Phase 8 interface contract §9.1; prefix ``vf_`` / ``Vf``)
    VF_MODELS (default models), VF_VALUE_MODELS (V4 default: VF_MODELS + a constant 18% vol), VF_MODEL_IDS
    vf_paths_data(models=None, *, returns=None, n=1000, seed=DEFAULT_SEED, generator="gjr11-normal",
                  annualization=None) -> VfPathsData                                                     (V1)
    vf_term_structure_data(models=None, *, sigma2_next=2e-4, returns=None, horizon=252, annualization=None)
        -> VfTermStructureData                                                                           (V2)
    vf_nic_data(models=None, *, eps=None, sigma2_prev=None, annualization=None) -> VfNICData              (V3)
    vf_forecast_value_data(models=None, *, sigma2_next=2e-4, returns=None, S=100.0, K=100.0, r=0.04, q=0.01,
                           sessions=22, T_cal=None, right="call", annualization=None) -> VfForecastValueData (V4)
    vf_dashboard_data(models=None, *, paths=None, term=None, nic=None, value=None, n=1000,
                      seed=DEFAULT_SEED, horizon=252, chain=True) -> VfDashboardData
    plot_vf_paths, plot_vf_term_structure, plot_vf_nic, plot_vf_forecast_value, plot_vf_dashboard -> Figure

Models (a mapping model_id -> parameters; contract DG4)
    "arch1-normal" {omega, alpha[1]}, "garch11-normal" {omega, alpha[1], beta[1]}, "gjr11-normal" {omega,
    alpha[1], gamma[1], beta[1]} (``garch.GarchSpec`` ids, zero mean, normal innovations), "ewma" {lam},
    "constant" {var_per_session}. Defaults: GARCH(1,1) (1e-6, .08, .90), GJR(1,1,1) (1e-6, .03, .09, .90),
    EWMA λ .94 (contract DG-G9 / DG-G10).

Equations (garch / ewma / bridge module docstrings)
    P = α + κ⁻γ + β (κ⁻ = ½), σ̄² = ω/(1 − P), E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²) (ARCH(1) / GARCH(1,1) /
    GJR(1,1)); EWMA and constant flat; half-life ln ½ / ln P. NIC(ε) = ω + (α + γ1(ε<0))ε² + βσ̄²; EWMA
    λ s² + (1 − λ)ε². Bridge: TV(n) = Σ_{h≤n} E_t σ²_{t+h}; σ_BS = √(TV/T_cal) (σ_BS² T_cal = TV exactly);
    wrong route σ_A = √(TV·A/n). Display vol √(A·σ²) with A = ``annualization`` (default
    ``core.daycount.SESSIONS_PER_YEAR``).

Units
    Returns decimal log returns per session; σ², E σ², NIC decimal² per session; TV decimal²; annualized vols
    and σ_BS decimal per √year (A sessions, ACT/365F for σ_BS); h, n, half-life in sessions; T_cal ACT/365F
    years; prices currency per unit of underlying; Greeks raw calculus (``core.result.GREEK_UNITS``).

Labels (contract §0.5)
    V1-V3 model rows ``"P-forecast:<model_id>"`` (the filtered σ²_t is each model's one-step forecast); the
    simulated returns and the generator's true σ² are ``"P"``. V4: total variance and σ_BS ``"P-forecast:<id>"``;
    prices and Greeks are Black-Scholes at the forecast vol: mixed ("P-forecast:<id>", …, "Q") per contract.

Point in time
    V1's filtered paths are in-sample (the backcast uses the first min(75, n) returns: look-ahead, recorded
    ``point_in_time=False``); V2 / V4 forecasts from a series are made at its last observation with fixed
    (assumed) parameters, not estimated ones (no fit; recorded).

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9 (models, forecasts, NIC, bridge), §4.3 (Image 3 panels 01-03,
    06), §4.5 (V1-V4), §6 A11, A13, §8 Phase 4 (dashboards); specs/COMPONENT_CATALOG.md GV.C18, GV.C23; Phase 8
    interface contract §0.3 DG4, FG1, §9.1, §9.2 (DG-G9 … DG-G12); ERRATA GV-07 (κ⁻), GV-15 (total-variance
    matching), GV-23 (σ_BS not flat in n), GV-24 … GV-26 (evaluation, not used here). Tags: [M] (library
    forecasts), [R-exact] (closed forms).

Limitations
    * Lag-1 normal-innovation models only (ARCH(1), GARCH(1,1), GJR(1,1,1)), EWMA and constant; EGARCH /
      APARCH / DCC (V6) and V5 (VRP by maturity, needs market IV) are Deferred.
    * Parameters are given, not fitted (the figures illustrate model mechanics; a fitted variant is a caller
      choice: pass the fitted params).
    * V4 Greeks are sticky-σ at σ_BS (the bridge's caveat); one option per figure.
    * Settings are figure settings: NaN / inf / bools raise ValueError naming the argument.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..core.daycount import DAYS_PER_YEAR, SESSIONS_PER_YEAR
from ..core.result import GREEK_UNITS, validate_measure
from .bs1973 import EMPTY, _count, _freeze, _plot_kit, _require_data, _scalar, _seal, _vector

__all__ = [
    "VF_MODEL_IDS", "VF_MODELS", "VF_VALUE_MODELS", "VfPathsData", "vf_paths_data", "VfTermStructureData",
    "vf_term_structure_data", "VfNICData", "vf_nic_data", "VfForecastValueData", "vf_forecast_value_data",
    "VfDashboardData", "vf_dashboard_data", "plot_vf_paths", "plot_vf_term_structure", "plot_vf_nic",
    "plot_vf_forecast_value", "plot_vf_dashboard",
]

#: supported model ids (contract DG4: no EGARCH / APARCH / DCC)
VF_MODEL_IDS: tuple[str, ...] = ("arch1-normal", "garch11-normal", "gjr11-normal", "ewma", "constant")
_PARAM_NAMES: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "arch1-normal": ("omega", "alpha[1]"), "garch11-normal": ("omega", "alpha[1]", "beta[1]"),
    "gjr11-normal": ("omega", "alpha[1]", "gamma[1]", "beta[1]"), "ewma": ("lam",),
    "constant": ("var_per_session",)})
#: default models (DG-G9 GARCH, DG-G10 GJR, RiskMetrics EWMA)
VF_MODELS: Mapping[str, Mapping[str, float]] = MappingProxyType({
    "garch11-normal": MappingProxyType({"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}),
    "gjr11-normal": MappingProxyType({"omega": 1e-6, "alpha[1]": 0.03, "gamma[1]": 0.09, "beta[1]": 0.90}),
    "ewma": MappingProxyType({"lam": 0.94}),
})
#: V4 default: VF_MODELS plus a constant 18% vol per session (DG-G11)
VF_VALUE_MODELS: Mapping[str, Mapping[str, float]] = MappingProxyType({
    **VF_MODELS, "constant": MappingProxyType({"var_per_session": 0.18 ** 2 / SESSIONS_PER_YEAR})})
_GARCH_FAMILY = ("arch1-normal", "garch11-normal", "gjr11-normal")
_VAR = "decimal² per session"
_VOL = "decimal per √year (√(A·σ²), A = annualization sessions per year; display only)"


# --------------------------------------------------------------------------------------------- #
# model handling
# --------------------------------------------------------------------------------------------- #
def _spec(model_id: str) -> Any:
    from ..volforecast.garch import GarchSpec

    return {"arch1-normal": GarchSpec(p=1, o=0, q=0), "garch11-normal": GarchSpec(),
            "gjr11-normal": GarchSpec(p=1, o=1, q=1)}[model_id]


def _models(models: Any, default: Mapping[str, Mapping[str, float]]) -> tuple[tuple[str, dict[str, float]], ...]:
    """Validated (model_id, params) pairs (ValueError naming ``models``)."""
    if models is None:
        models = default
    if not isinstance(models, Mapping) or len(models) == 0:
        raise ValueError(f"models must be None or a non-empty mapping model_id -> params, got {models!r}")
    if len(models) > 7:
        raise ValueError(f"models: at most 7 models can be coloured (hues are never cycled), got {len(models)}")
    out = []
    for mid, params in models.items():
        if mid not in VF_MODEL_IDS:
            raise ValueError(f"models: unknown model id {mid!r}; supported {VF_MODEL_IDS} (EGARCH / APARCH / DCC "
                             "are Deferred)")
        if not isinstance(params, Mapping) or set(params) != set(_PARAM_NAMES[mid]):
            raise ValueError(f"models[{mid!r}] must map exactly {_PARAM_NAMES[mid]}, got {params!r}")
        p = {k: _scalar(params[k], f"models[{mid!r}][{k!r}]") for k in _PARAM_NAMES[mid]}
        if mid in _GARCH_FAMILY:
            from ..volforecast.garch import garch_moments

            mom = garch_moments(_spec(mid), p)          # validates the parameters (ValueError naming params)
            if not mom["persistence"] < 1.0:
                raise ValueError(f"models[{mid!r}]: persistence {mom['persistence']!r} >= 1 (no long-run "
                                 "variance; use 'ewma' for the integrated case)")
        elif mid == "ewma":
            if not 0.0 < p["lam"] < 1.0:
                raise ValueError(f"models['ewma']['lam'] must be in (0, 1), got {p['lam']!r}")
        elif not p["var_per_session"] >= 0.0:
            raise ValueError(f"models['constant']['var_per_session'] must be >= 0, got {p['var_per_session']!r}")
        out.append((str(mid), p))
    return tuple(out)


def _label(mid: str) -> str:
    return validate_measure(f"P-forecast:{mid}")


def _moments(mid: str, p: Mapping[str, float]) -> dict[str, float]:
    """persistence, unconditional variance, half-life (sessions): garch_moments for the GARCH family; EWMA
    integrated (P 1, σ̄² and half-life NaN); constant (P 0 by convention: the forecast is flat at v)."""
    if mid in _GARCH_FAMILY:
        from ..volforecast.garch import garch_moments

        m = garch_moments(_spec(mid), p)
        return {"persistence": m["persistence"], "unconditional_variance": m["unconditional_variance"],
                "half_life": m["half_life"]}
    if mid == "ewma":
        return {"persistence": 1.0, "unconditional_variance": math.nan, "half_life": math.nan}
    return {"persistence": math.nan, "unconditional_variance": p["var_per_session"], "half_life": math.nan}


def _annual(annualization: Any) -> float:
    return float(SESSIONS_PER_YEAR) if annualization is None else _scalar(annualization, "annualization",
                                                                          positive=True)


def _display_vol(v: np.ndarray, A: float) -> np.ndarray:
    out = np.full(np.shape(v), np.nan)
    ok = np.isfinite(v) & (v >= 0.0)
    out[ok] = np.sqrt(A * np.asarray(v)[ok])
    return out


def _returns(returns: Any) -> np.ndarray:
    r = _vector(returns, "returns")
    if r.size < 2:
        raise ValueError(f"returns must hold at least 2 observations, got {r.size}")
    return r


def _v1_map(sigma2_next: Any, mids: Sequence[str]) -> dict[str, float]:
    """σ²_{t+1} per model: one float for all, or a mapping model_id -> float (constant models need none)."""
    if isinstance(sigma2_next, Mapping):
        out = {}
        for mid in mids:
            if mid == "constant":
                continue
            if mid not in sigma2_next:
                raise ValueError(f"sigma2_next has no value for model {mid!r}")
            out[mid] = _scalar(sigma2_next[mid], f"sigma2_next[{mid!r}]", positive=True)
        return out
    v = _scalar(sigma2_next, "sigma2_next", positive=True)
    return {mid: v for mid in mids if mid != "constant"}


def _forecast(mid: str, p: Mapping[str, float], H: int, *, v1: float | None, returns: np.ndarray | None,
              A: float) -> Any:
    """A ``volforecast.base.ForecastResult`` of model ``mid``: from ``returns`` (the library forecasts at the
    series' last observation) or from the given σ²_{t+1} ``v1`` (closed form on ``garch_moments``; flat EWMA)."""
    from ..volforecast.base import ForecastResult

    h = np.arange(1, H + 1)
    if mid == "constant":
        var = np.full(H, p["var_per_session"])
        return ForecastResult(origin=0, horizons=h, variance=var, method="provider", model_id=mid,
                              measure=_label(mid), n_obs=0, point_in_time=True, lookahead=None, params=p,
                              annualization=A, diagnostics={"route": "constant (flat var_per_session)"})
    if returns is not None:
        if mid == "ewma":
            from ..volforecast.ewma import EWMAModel

            model = EWMAModel(lam=p["lam"])
            return model.forecast(model.fit(returns), H)
        from ..volforecast.garch import forecast_with_params

        return forecast_with_params(returns, _spec(mid), p, H)
    if mid == "ewma":
        var = np.full(H, v1)
    else:
        m = _moments(mid, p)
        P, vbar = m["persistence"], m["unconditional_variance"]
        var = vbar + P ** (h - 1.0) * (v1 - vbar)
    return ForecastResult(origin=0, horizons=h, variance=var, method="analytic", model_id=mid, measure=_label(mid),
                          n_obs=0, point_in_time=True, lookahead=None, params=p, annualization=A,
                          diagnostics={"route": "closed form from the given sigma2_next (garch_moments)",
                                       "sigma2_next": v1})


def _rows_seal(obj: Any, arrays: Sequence[str], floats: Sequence[str], int_arrays: Sequence[str] = ()) -> None:
    object.__setattr__(obj, "model_ids", tuple(str(m) for m in obj.model_ids))
    object.__setattr__(obj, "legend_labels", tuple(str(m) for m in obj.legend_labels))
    _seal(obj, arrays, floats, int_arrays=int_arrays)
    if len(obj.legend_labels) != len(obj.model_ids):
        raise ValueError(f"{type(obj).__name__}: one legend label per model needed")


def _legend(mid: str, p: Mapping[str, float]) -> str:
    text = ", ".join(f"{k} {v:.4g}" for k, v in p.items())
    return f"{mid} ({text}): {_label(mid)}"


# --------------------------------------------------------------------------------------------- #
# V1: conditional σ paths
# --------------------------------------------------------------------------------------------- #
_V1_UNITS: Mapping[str, str] = MappingProxyType({
    "t": "session index 1..n",
    "returns": "decimal log returns per session",
    "true_sigma2": f"{_VAR}: the generator's conditional variance (empty when returns were supplied)",
    "sigma2": f"{_VAR}: filtered conditional variance σ²_t per model (row j = model j)",
    "sigma": f"{_VOL}: √(A σ²_t) per model",
    "sigma2_next": f"{_VAR}: σ²_(n+1), each model's one-step forecast at the last observation",
    "annualization": "sessions per year A (display)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VfPathsData:
    """V1: one return series and each model's filtered σ path. Arrays ``t``, ``returns`` (n,); ``sigma2``,
    ``sigma`` (M, n); ``sigma2_next`` (M,); ``true_sigma2`` (n,) or (0,). Mixed ``measures``. Read-only."""

    t: np.ndarray
    returns: np.ndarray
    true_sigma2: np.ndarray
    sigma2: np.ndarray
    sigma: np.ndarray
    sigma2_next: np.ndarray
    model_ids: tuple[str, ...]
    legend_labels: tuple[str, ...]
    annualization: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _V1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _rows_seal(self, ("returns", "true_sigma2", "sigma2", "sigma", "sigma2_next"), ("annualization",),
                   int_arrays=("t",))
        M, n = len(self.model_ids), self.returns.size
        if self.t.shape != (n,) or self.sigma2.shape != (M, n) or self.sigma.shape != (M, n) or \
                self.sigma2_next.shape != (M,) or self.true_sigma2.size not in (0, n):
            raise ValueError(f"VfPathsData: inconsistent shapes for M = {M} models, n = {n}")


def vf_paths_data(models=None, *, returns=None, n=1000, seed=DEFAULT_SEED, generator="gjr11-normal",
                  annualization=None) -> VfPathsData:
    """V1 plot data. ``returns=None`` simulates ``n`` sessions from the ``generator`` model of ``VF_MODELS``
    (``garch.simulate``, burn 500, ``seed`` per R3, recorded); otherwise ``returns`` is a 1-D array of finite
    decimal log returns (n ignored). Each model is filtered on the series at its parameters
    (``garch.filter_variance`` / ``ewma.ewma_variance``; constant: flat). Raises ValueError naming the argument."""
    from ..volforecast import garch
    from ..volforecast.ewma import ewma_variance

    ms = _models(models, VF_MODELS)
    A = _annual(annualization)
    diag: dict[str, Any] = {}
    if returns is None:
        n = _count(n, "n", minimum=2)
        if generator not in _GARCH_FAMILY:
            raise ValueError(f"generator must be one of {_GARCH_FAMILY}, got {generator!r}")
        if generator not in VF_MODELS:
            raise ValueError(f"generator {generator!r} has no default parameters in VF_MODELS")
        gp = dict(VF_MODELS[generator])
        sim = garch.simulate(_spec(generator), gp, n, seed=seed)
        r = np.asarray(sim.returns[0], dtype=np.float64)
        true = np.asarray(sim.sigma2[0], dtype=np.float64)
        diag.update(source="simulated", generator=generator, generator_params=gp, seed=sim.diagnostics["seed"],
                    seed_drawn=sim.diagnostics["seed_drawn"], burn=sim.diagnostics["burn"],
                    start=sim.diagnostics["start"])
    else:
        r = _returns(returns)
        true = np.empty(0)
        diag.update(source="caller")
    rows, nxt, n_look = [], [], {}
    for mid, p in ms:
        if mid in _GARCH_FAMILY:
            f = garch.filter_variance(r, _spec(mid), p)
        elif mid == "ewma":
            f = ewma_variance(r, lam=p["lam"])
        else:
            rows.append(np.full(r.size, p["var_per_session"]))
            nxt.append(p["var_per_session"])
            continue
        rows.append(np.asarray(f.sigma2, dtype=np.float64))
        nxt.append(float(f.sigma2_next))
        n_look[mid] = f.diagnostics.get("n_backcast_lookahead")
    s2 = np.vstack(rows)
    labels = tuple(_label(mid) for mid, _ in ms)
    sig = _display_vol(s2, A)
    mean_vol = [float(np.sqrt(A * np.mean(row))) for row in s2]
    caption = (
        f"V1 (Track V, model → paths): {r.size} sessions of decimal log returns "
        + (f"simulated from {generator} {gp} (seed {diag['seed']}, burn {diag['burn']})" if returns is None
           else "supplied by the caller")
        + f"; conditional σ filtered at fixed parameters per model, shown annualized √(Aσ²_t), A {A:g}: "
        + "; ".join(f"{mid} mean σ {v:.4f}, σ_(n+1) {math.sqrt(A * x):.4f}" for (mid, _), v, x in
                    zip(ms, mean_vol, nxt))
        + ". In-sample filter (backcast look-ahead on the first min(75, n) sessions; not point-in-time). "
        "Labels: returns P; model rows P-forecast:<model_id>. Source: SPEC_GREEKS §3.9, §4.5 V1.")
    diag.update(point_in_time=False, n_backcast_lookahead=n_look, models={mid: p for mid, p in ms},
                filters={"garch family": "dlab.volforecast.garch.filter_variance",
                         "ewma": "dlab.volforecast.ewma.ewma_variance"}, tag="M (library filters)")
    measures = {"returns": ("P",), "sigma2": labels, "sigma": labels, "sigma2_next": labels}
    if true.size:
        measures["true_sigma2"] = ("P",)
    return VfPathsData(
        t=np.arange(1, r.size + 1), returns=r, true_sigma2=true, sigma2=s2, sigma=sig, sigma2_next=np.array(nxt),
        model_ids=tuple(mid for mid, _ in ms), legend_labels=tuple(_legend(mid, p) for mid, p in ms),
        annualization=A, caption=caption, measures=measures, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# V2: forecast term structures
# --------------------------------------------------------------------------------------------- #
_V2_UNITS: Mapping[str, str] = MappingProxyType({
    "horizons": "sessions h = 1..H after the origin",
    "variance": f"{_VAR}: E_t σ²_(t+h) per model (row j = model j)",
    "annualized_vol": f"{_VOL}: √(A E_t σ²_(t+h))",
    "total_variance": "decimal²: TV(h) = Σ_(k≤h) E_t σ²_(t+k)",
    "sigma2_next": f"{_VAR}: the h = 1 value σ²_(t+1) per model",
    "long_run_variance": f"{_VAR}: σ̄² = ω/(1 − P) (NaN for the integrated EWMA; v for constant)",
    "persistence": "dimensionless P = α + κ⁻γ + β (1 for EWMA; NaN for constant)",
    "half_life": "sessions: ln ½ / ln P (NaN unless 0 < P < 1)",
    "annualization": "sessions per year A (display)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VfTermStructureData:
    """V2: per-model variance forecast paths. ``horizons`` (H,); ``variance``, ``annualized_vol``,
    ``total_variance`` (M, H); per model (M,): ``sigma2_next``, ``long_run_variance``, ``persistence``,
    ``half_life``. Mixed ``measures``. Read-only."""

    horizons: np.ndarray
    variance: np.ndarray
    annualized_vol: np.ndarray
    total_variance: np.ndarray
    sigma2_next: np.ndarray
    long_run_variance: np.ndarray
    persistence: np.ndarray
    half_life: np.ndarray
    model_ids: tuple[str, ...]
    legend_labels: tuple[str, ...]
    annualization: float
    route: str
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _V2_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _rows_seal(self, ("variance", "annualized_vol", "total_variance", "sigma2_next", "long_run_variance",
                          "persistence", "half_life"), ("annualization",), int_arrays=("horizons",))
        M, H = len(self.model_ids), self.horizons.size
        if any(getattr(self, f).shape != (M, H) for f in ("variance", "annualized_vol", "total_variance")) or any(
                getattr(self, f).shape != (M,) for f in ("sigma2_next", "long_run_variance", "persistence",
                                                         "half_life")):
            raise ValueError(f"VfTermStructureData: inconsistent shapes for M = {M}, H = {H}")


def vf_term_structure_data(models=None, *, sigma2_next=2e-4, returns=None, horizon=252,
                           annualization=None) -> VfTermStructureData:
    """V2 plot data: E_t σ²_{t+h}, h = 1..``horizon``, per model. With ``returns=None`` every model starts from
    ``sigma2_next`` (one float, or a mapping model_id -> float) through the closed forms; with ``returns`` (a
    1-D decimal log-return array) the library forecasts at its last observation (``sigma2_next`` ignored).
    Raises ValueError naming the argument."""
    ms = _models(models, VF_MODELS)
    A = _annual(annualization)
    H = _count(horizon, "horizon", minimum=1)
    r = None if returns is None else _returns(returns)
    v1 = {} if r is not None else _v1_map(sigma2_next, [m for m, _ in ms])
    fcs = [_forecast(mid, p, H, v1=v1.get(mid), returns=r, A=A) for mid, p in ms]
    for (mid, _), fc in zip(ms, fcs):
        if fc.measure != _label(mid):
            raise ValueError(f"model {mid}: forecast label {fc.measure!r} != {_label(mid)!r}")
    var = np.vstack([np.asarray(fc.variance, dtype=np.float64) for fc in fcs])
    mom = [_moments(mid, p) for mid, p in ms]
    labels = tuple(_label(mid) for mid, _ in ms)
    route = "library forecasts from returns" if r is not None else "closed form from sigma2_next"
    caption = (
        f"V2 (Track V, term structure): E_t σ²_(t+h), h = 1..{H} sessions, shown annualized √(A·Eσ²), A {A:g}; "
        f"route: {route}; "
        + "; ".join(f"{mid}: σ_(t+1) {math.sqrt(A * row[0]):.4f} → σ_(t+{H}) {math.sqrt(A * row[-1]):.4f}"
                    + (f", long-run {math.sqrt(A * m['unconditional_variance']):.4f}, half-life "
                       f"{m['half_life']:.2f} sessions" if math.isfinite(m["half_life"]) else ", flat")
                    for (mid, _), row, m in zip(ms, var, mom))
        + ". Mean-reverting models decay to σ̄² at rate P^(h−1); EWMA (integrated) and constant stay flat. "
        "Labels P-forecast:<model_id>. Source: SPEC_GREEKS §3.9 table, §4.5 V2.")
    diag = {"route": route, "forecast_diagnostics": {mid: dict(fc.diagnostics) for (mid, _), fc in zip(ms, fcs)},
            "point_in_time": {mid: bool(fc.point_in_time) for (mid, _), fc in zip(ms, fcs)},
            "parameters": "given (not fitted)", "tag": "R-exact (closed forms) / M (library forecasts)"}
    return VfTermStructureData(
        horizons=np.arange(1, H + 1), variance=var, annualized_vol=_display_vol(var, A),
        total_variance=np.cumsum(var, axis=1), sigma2_next=var[:, 0],
        long_run_variance=np.array([m["unconditional_variance"] for m in mom]),
        persistence=np.array([m["persistence"] for m in mom]), half_life=np.array([m["half_life"] for m in mom]),
        model_ids=tuple(mid for mid, _ in ms), legend_labels=tuple(_legend(mid, p) for mid, p in ms),
        annualization=A, route=route, caption=caption,
        measures={f: labels for f in ("variance", "annualized_vol", "total_variance", "sigma2_next",
                                      "long_run_variance", "persistence", "half_life")},
        diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# V3: news-impact curves
# --------------------------------------------------------------------------------------------- #
_V3_UNITS: Mapping[str, str] = MappingProxyType({
    "eps": "decimal shock ε_(t−1) (a log return)",
    "nic": f"{_VAR}: σ²_t as a function of ε_(t−1), other lags at σ̄² (row j = model j)",
    "nic_vol": f"{_VOL}: √(A·NIC)",
    "baseline_variance": f"{_VAR}: σ̄² (GARCH family), the stated previous variance (EWMA) or v (constant)",
    "asymmetry": "dimensionless: (NIC(−a) − NIC(0)) / (NIC(a) − NIC(0)) at the largest a with ±a, 0 on the grid "
                 "(= (α + γ)/α for GJR; NaN when not on the grid)",
    "annualization": "sessions per year A (display)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VfNICData:
    """V3: news-impact curves. ``eps`` (m,); ``nic``, ``nic_vol`` (M, m); ``baseline_variance``,
    ``asymmetry`` (M,). Mixed ``measures``. Read-only."""

    eps: np.ndarray
    nic: np.ndarray
    nic_vol: np.ndarray
    baseline_variance: np.ndarray
    asymmetry: np.ndarray
    model_ids: tuple[str, ...]
    legend_labels: tuple[str, ...]
    annualization: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _V3_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _rows_seal(self, ("eps", "nic", "nic_vol", "baseline_variance", "asymmetry"), ("annualization",))
        M, m = len(self.model_ids), self.eps.size
        if self.nic.shape != (M, m) or self.nic_vol.shape != (M, m) or self.baseline_variance.shape != (M,) \
                or self.asymmetry.shape != (M,):
            raise ValueError(f"VfNICData: inconsistent shapes for M = {M}, m = {m}")


def _asymmetry(eps: np.ndarray, row: np.ndarray) -> float:
    zero = np.flatnonzero(np.abs(eps) <= 1e-15)
    if zero.size == 0:
        return math.nan
    best = math.nan
    for a in sorted({abs(float(x)) for x in eps if x > 0.0}, reverse=True):
        neg = np.flatnonzero(np.isclose(eps, -a, rtol=0.0, atol=1e-15 * max(1.0, a)))
        pos = np.flatnonzero(np.isclose(eps, a, rtol=0.0, atol=1e-15 * max(1.0, a)))
        if neg.size and pos.size:
            up = row[pos[0]] - row[zero[0]]
            best = (row[neg[0]] - row[zero[0]]) / up if up > 0.0 else math.nan
            break
    return float(best)


def vf_nic_data(models=None, *, eps=None, sigma2_prev=None, annualization=None) -> VfNICData:
    """V3 plot data: NIC(ε) per model on ``eps`` (default 201 shocks j/2000, j = −100..100, i.e. ±5%).
    GARCH family: ``garch.news_impact`` (other lags at σ̄²); EWMA: ``EWMAModel.news_impact`` at the previous
    variance ``sigma2_prev`` (default: σ̄² of the first GARCH-family model; required otherwise); constant: flat.
    Raises ValueError naming the argument."""
    from ..volforecast import garch
    from ..volforecast.ewma import EWMAModel

    ms = _models(models, VF_MODELS)
    A = _annual(annualization)
    e = np.arange(-100, 101) / 2000.0 if eps is None else _vector(eps, "eps")
    if sigma2_prev is None:
        first = next((mid for mid, _ in ms if mid in _GARCH_FAMILY), None)
        s_prev = None if first is None else _moments(first, dict(ms)[first])["unconditional_variance"]
        prev_note = f"σ̄² of {first}" if first else None
    else:
        s_prev, prev_note = _scalar(sigma2_prev, "sigma2_prev", positive=True), "caller"
    rows, base = [], []
    for mid, p in ms:
        if mid in _GARCH_FAMILY:
            rows.append(np.asarray(garch.news_impact(_spec(mid), p, e), dtype=np.float64).reshape(e.shape))
            base.append(_moments(mid, p)["unconditional_variance"])
        elif mid == "ewma":
            if s_prev is None:
                raise ValueError("sigma2_prev is required for the EWMA news-impact curve when no GARCH-family "
                                 "model gives a long-run variance")
            rows.append(np.asarray(EWMAModel(lam=p["lam"]).news_impact({"lam": p["lam"], "sigma2_prev": s_prev}, e),
                                   dtype=np.float64).reshape(e.shape))
            base.append(s_prev)
        else:
            rows.append(np.full(e.shape, p["var_per_session"]))
            base.append(p["var_per_session"])
    nic = np.vstack(rows)
    asym = np.array([_asymmetry(e, row) for row in nic])
    labels = tuple(_label(mid) for mid, _ in ms)
    caption = (
        f"V3 (Track V, news impact): σ²_t vs the shock ε_(t−1) ∈ [{e[0]:g}, {e[-1]:g}] ({e.size} points) with every "
        f"other lag at its baseline variance; asymmetry NIC(−a)/NIC(a) increments: "
        + "; ".join(f"{mid} {a:.4g}" for (mid, _), a in zip(ms, asym))
        + " (GJR: (α + γ)/α; κ⁻ = ½ in σ̄² for normal innovations, ERRATA GV-07); EWMA at the previous variance "
        f"{'' if s_prev is None else f'{s_prev:.4g}'} ({prev_note}). Labels P-forecast:<model_id>. Source: "
        "SPEC_GREEKS §3.9 (NIC), §4.3 panel 03, §4.5 V3.")
    return VfNICData(
        eps=e, nic=nic, nic_vol=_display_vol(nic, A), baseline_variance=np.array(base), asymmetry=asym,
        model_ids=tuple(mid for mid, _ in ms), legend_labels=tuple(_legend(mid, p) for mid, p in ms),
        annualization=A, caption=caption,
        measures={f: labels for f in ("nic", "nic_vol", "baseline_variance", "asymmetry")},
        diagnostics={"sigma2_prev": s_prev, "sigma2_prev_source": prev_note,
                     "kernels": {"garch family": "dlab.volforecast.garch.news_impact",
                                 "ewma": "dlab.volforecast.ewma.EWMAModel.news_impact"},
                     "tag": "R-exact (closed-form NIC)"})


# --------------------------------------------------------------------------------------------- #
# V4: forecast → value
# --------------------------------------------------------------------------------------------- #
_GREEKS = ("delta", "gamma", "vega", "theta")
_PRICE = "currency per unit of underlying"
_V4_UNITS: Mapping[str, str] = MappingProxyType({
    "total_variance": "decimal²: TV(n) = Σ_(h≤n) E_t σ²_(t+h) per model",
    "sigma_bs": "decimal per √year (ACT/365F): σ_BS = √(TV/T_cal) (ERRATA GV-15 / GV-23)",
    "price": f"{_PRICE}: Black-Scholes value at σ_BS (volforecast.bridge.forecast_value)",
    "sigma_a_annualized": "decimal per √year (A sessions): √(TV·A/n), the wrong route (contrast only)",
    "price_a_annualized": f"{_PRICE}: Black-Scholes value at the wrong-route σ (contrast only)",
    **{g: f"{GREEK_UNITS[g]} (sticky-σ at σ_BS)" for g in _GREEKS},
    "S": "currency (spot)", "K": "currency (strike)", "r": "continuous rate, decimal per year",
    "q": "continuous dividend yield, decimal per year", "T_cal": "years to expiry (ACT/365F)",
    "sessions": "sessions to expiry n", "annualization": "sessions per year A (wrong route and display)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class VfForecastValueData:
    """V4: per model (M,) ``total_variance``, ``sigma_bs``, ``price``, Greeks (delta, gamma, vega, theta),
    and the wrong A-annualized route (``sigma_a_annualized``, ``price_a_annualized``); the option (S, K, r, q,
    T_cal, sessions, right). Mixed ``measures``. Read-only."""

    total_variance: np.ndarray
    sigma_bs: np.ndarray
    price: np.ndarray
    delta: np.ndarray
    gamma: np.ndarray
    vega: np.ndarray
    theta: np.ndarray
    sigma_a_annualized: np.ndarray
    price_a_annualized: np.ndarray
    model_ids: tuple[str, ...]
    legend_labels: tuple[str, ...]
    S: float
    K: float
    r: float
    q: float
    T_cal: float
    sessions: int
    right: str
    annualization: float
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _V4_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        arrays = ("total_variance", "sigma_bs", "price", *_GREEKS, "sigma_a_annualized", "price_a_annualized")
        object.__setattr__(self, "sessions", int(self.sessions))
        _rows_seal(self, arrays, ("S", "K", "r", "q", "T_cal", "annualization"))
        M = len(self.model_ids)
        if any(getattr(self, f).shape != (M,) for f in arrays):
            raise ValueError(f"VfForecastValueData: per-model arrays (M,) needed for M = {M}")


def vf_forecast_value_data(models=None, *, sigma2_next=2e-4, returns=None, S=100.0, K=100.0, r=0.04, q=0.01,
                           sessions=22, T_cal=None, right="call", annualization=None) -> VfForecastValueData:
    """V4 plot data: each model's forecast (as in V2, horizon ``sessions``) priced by
    ``volforecast.bridge.forecast_value(S, K, T_cal, r, forecast, q, right, sessions=n, greeks=True)``;
    ``T_cal=None`` is 30 calendar days (30/DAYS_PER_YEAR). Default models ``VF_VALUE_MODELS``. Also the wrong
    route σ_A = √(TV·A/n) priced by ``greeks.bsm.price`` for contrast. Raises ValueError naming the argument."""
    from ..greeks import bsm
    from ..volforecast.bridge import forecast_value

    ms = _models(models, VF_VALUE_MODELS)
    A = _annual(annualization)
    S, K = _scalar(S, "S", positive=True), _scalar(K, "K", positive=True)
    r, q = _scalar(r, "r"), _scalar(q, "q")
    T = 30.0 / DAYS_PER_YEAR if T_cal is None else _scalar(T_cal, "T_cal", positive=True)
    n = _count(sessions, "sessions", minimum=1)
    if not (isinstance(right, str) and right in ("call", "put")):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    rr = None if returns is None else _returns(returns)
    v1 = {} if rr is not None else _v1_map(sigma2_next, [m for m, _ in ms])
    out: dict[str, list[float]] = {k: [] for k in ("total_variance", "sigma_bs", "price", *_GREEKS,
                                                   "sigma_a_annualized", "price_a_annualized")}
    res_diag = {}
    for mid, p in ms:
        fc = _forecast(mid, p, n, v1=v1.get(mid), returns=rr, A=A)
        res = forecast_value(S, K, T, r, fc, q, right, sessions=n, greeks=True)
        if res.measure != _label(mid):
            raise ValueError(f"model {mid}: bridge label {res.measure!r} != {_label(mid)!r}")
        tv = float(res.diagnostics["total_variance"])
        out["total_variance"].append(tv)
        out["sigma_bs"].append(float(res.diagnostics["sigma_bs"]))
        out["price"].append(float(res.price))
        for g in _GREEKS:
            out[g].append(float(getattr(res.greeks, g)))
        sa = math.sqrt(tv * A / n)
        out["sigma_a_annualized"].append(sa)
        out["price_a_annualized"].append(float(bsm.price(S, K, T, r, sa, q, right).price))
        res_diag[mid] = {"model_id": res.model_id, "n_sessions": res.diagnostics["n_sessions"],
                         "greeks_note": res.diagnostics["greeks_note"],
                         "forecast_route": dict(fc.diagnostics).get("route", "library forecast from returns")}
    labels = tuple(_label(mid) for mid, _ in ms)
    mixed = (*labels, "Q")
    caption = (
        f"V4 (Track V, forecast → value): a European {right} S {S:g}, K {K:g}, r {r:g}, q {q:g}, {n} sessions in "
        f"T_cal {T:.6g} y (ACT/365F); σ_BS = √(TV/T_cal) matches each model's total forecast variance (ERRATA "
        f"GV-15 / GV-23): "
        + "; ".join(f"{mid} TV {tv:.6g} → σ_BS {s:.6f}, value {v:.6f} (A-annualized σ {sa:.6f} → {va:.6f}, the "
                    f"wrong route)" for (mid, _), tv, s, v, sa, va in
                    zip(ms, out["total_variance"], out["sigma_bs"], out["price"], out["sigma_a_annualized"],
                        out["price_a_annualized"]))
        + ". Labels: TV and σ_BS P-forecast:<model_id>; value and Greeks are Black-Scholes at the forecast vol "
        "(mixed P-forecast / Q). Greeks sticky-σ at σ_BS. Source: SPEC_GREEKS §3.9 bridge, §6 A13, §4.5 V4.")
    return VfForecastValueData(
        **{k: np.array(v) for k, v in out.items()}, model_ids=tuple(mid for mid, _ in ms),
        legend_labels=tuple(_legend(mid, p) for mid, p in ms), S=S, K=K, r=r, q=q, T_cal=T, sessions=n, right=right,
        annualization=A, caption=caption,
        measures={"total_variance": labels, "sigma_bs": labels, "sigma_a_annualized": labels, "price": mixed,
                  "price_a_annualized": mixed, **{g: mixed for g in _GREEKS}},
        diagnostics={"bridge": "dlab.volforecast.bridge.forecast_value(sessions=n, greeks=True)", "per_model": res_diag,
                     "route": "library forecasts from returns" if rr is not None else "closed form from sigma2_next",
                     "wrong_route": "sqrt(TV * A / n) priced by dlab.greeks.bsm.price (GV-15 contrast only)",
                     "tag": "M (bridge)"})


# --------------------------------------------------------------------------------------------- #
# the Track V dashboard (composition only)
# --------------------------------------------------------------------------------------------- #
_VF_PANELS: tuple[tuple[str, str, str], ...] = (
    ("paths", "vf_paths_data", "model → paths: conditional σ on one series (V1)"),
    ("term", "vf_term_structure_data", "paths → term structure: E σ²_(t+h) from the last observation (V2)"),
    ("nic", "vf_nic_data", "model → news impact: asymmetry of the variance response (V3)"),
    ("value", "vf_forecast_value_data", "term structure → value: total variance → σ_BS → BS value (V4)"),
)


@dataclass(frozen=True, kw_only=True, eq=False)
class VfDashboardData:
    """The Track V cause → effect dashboard: the component objects unchanged (``paths`` VfPathsData, ``term``
    VfTermStructureData, ``nic`` VfNICData, ``value`` VfForecastValueData), ``panels``, ``cause_effect``,
    ``measures`` (panel -> union of its component's labels), ``units`` (panel -> where its units live),
    ``footer`` and ``caption``. Read-only."""

    paths: Any
    term: Any
    nic: Any
    value: Any
    panels: tuple[str, ...]
    cause_effect: Mapping[str, str]
    chained: bool
    footer: str
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "panels", tuple(self.panels))
        put(self, "chained", bool(self.chained))
        put(self, "cause_effect", MappingProxyType(dict(self.cause_effect)))
        names = {f.name for f in fields(self)}
        ms: dict[str, tuple[str, ...]] = {}
        for k, labs in dict(self.measures).items():
            if k not in names:
                raise ValueError(f"VfDashboardData.measures key {k!r} names no field")
            ms[k] = tuple(validate_measure(x) for x in labs)
        put(self, "measures", MappingProxyType(ms))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _union(obj: Any) -> tuple[str, ...]:
    return tuple(dict.fromkeys(lab for labs in obj.measures.values() for lab in labs))


def vf_dashboard_data(models=None, *, paths=None, term=None, nic=None, value=None, n=1000, seed=DEFAULT_SEED,
                      horizon=252, chain=True) -> VfDashboardData:
    """Compose the Track V dashboard (module docstring). Missing components are built by their builders:
    ``paths = vf_paths_data(models, n=n, seed=seed)``; with ``chain=True`` the term structure and the value are
    forecast from ``paths.returns`` (the same series: model → paths → term → value), else from the default
    σ²_{t+1}; ``nic = vf_nic_data(models)``; V4 uses ``models`` or ``VF_VALUE_MODELS``. Supplied components
    must be the right type (ValueError naming it). No computation beyond the builders."""
    if not isinstance(chain, (bool, np.bool_)):
        raise ValueError(f"chain must be True or False, got {chain!r}")
    built = []
    if paths is None:
        paths = vf_paths_data(models, n=n, seed=seed)
        built.append("paths")
    else:
        _require_data(paths, VfPathsData, "vf_paths_data", "paths")
    src = {"returns": paths.returns} if chain else {}
    if term is None:
        term = vf_term_structure_data(models, horizon=horizon, **src)
        built.append("term")
    else:
        _require_data(term, VfTermStructureData, "vf_term_structure_data", "term")
    if nic is None:
        nic = vf_nic_data(models)
        built.append("nic")
    else:
        _require_data(nic, VfNICData, "vf_nic_data", "nic")
    if value is None:
        value = vf_forecast_value_data(models, **src)
        built.append("value")
    else:
        _require_data(value, VfForecastValueData, "vf_forecast_value_data", "value")
    panels = tuple(p for p, _, _ in _VF_PANELS)
    objs = {"paths": paths, "term": term, "nic": nic, "value": value}
    measures = {p: _union(objs[p]) for p in panels}
    units = {p: f"{type(objs[p]).__name__}.units (unchanged)" for p in panels}
    footer = (
        "Sources: SPEC_GREEKS §3.9 (model table, NIC, bridge), §4.3 (Image 3 panels 01-03, 06), §4.5 V1-V4, §8 "
        "Phase 4; builders dlab.viz.volforecast (vf_paths_data, vf_term_structure_data, vf_nic_data, "
        "vf_forecast_value_data) over dlab.volforecast (garch, ewma, bridge). Assumptions: given (not fitted) "
        "parameters, zero mean, normal innovations; display annualization A sessions; σ_BS on total variance "
        "over T_cal (ERRATA GV-15 / GV-23); P-forecast labels, Black-Scholes value at the forecast vol (mixed "
        "with Q). EGARCH / APARCH / DCC, V5 (VRP by maturity) and V6 are Deferred.")
    caption = (
        "Track V cause → effect dashboard: model (parameters) → conditional σ paths (V1) → forecast term "
        "structure from the last observation (V2) and news impact (V3) → total variance → σ_BS → Black-Scholes "
        f"value (V4){'; V2 and V4 forecast from the V1 series' if chain else ''}. Panel labels: "
        + "; ".join(f"{p} {', '.join(v)}" for p, v in measures.items()) + ". " + footer)
    return VfDashboardData(
        paths=paths, term=term, nic=nic, value=value, panels=panels,
        cause_effect={p: t for p, _, t in _VF_PANELS}, chained=bool(chain), footer=footer, caption=caption,
        measures=measures, units=units,
        diagnostics={"built": tuple(built), "builders": {p: b for p, b, _ in _VF_PANELS},
                     "composition": "no new computation (contract §9.1)"})


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
#: fixed colour slot per model id (a model keeps its hue across V1-V4); constant in secondary ink
_SLOT = MappingProxyType({"garch11-normal": 0, "gjr11-normal": 1, "ewma": 2, "arch1-normal": 3})


def _colors(model_ids: Sequence[str], PALETTE: Sequence[str], INK: Mapping[str, str]) -> list[str]:
    return [INK["secondary"] if m == "constant" else PALETTE[_SLOT[m]] for m in model_ids]


def _draw_paths(ax: Any, d: VfPathsData, colors: Sequence[str], INK: Mapping[str, str]) -> None:
    if d.true_sigma2.size:
        ax.plot(d.t, np.sqrt(d.annualization * d.true_sigma2), color=INK["muted"], lw=1.0,
                label="generator σ_t (true): P", gid="line:true")
    for j, row in enumerate(d.sigma):
        ax.plot(d.t, row, color=colors[j], lw=1.2, label=d.legend_labels[j], gid=f"line:sigma:{j}")
    ax.set_xlabel("session")
    ax.set_ylabel(f"conditional σ (decimal per √year, A = {d.annualization:g})")


def _draw_term(ax: Any, d: VfTermStructureData, colors: Sequence[str]) -> None:
    for j, row in enumerate(d.annualized_vol):
        ax.plot(d.horizons, row, color=colors[j], lw=1.6, label=d.legend_labels[j], gid=f"line:term:{j}")
        if math.isfinite(d.long_run_variance[j]) and d.model_ids[j] != "constant":
            ax.axhline(math.sqrt(d.annualization * d.long_run_variance[j]), color=colors[j], lw=0.8,
                       ls=(0, (4, 3)), gid=f"line:longrun:{j}")
    ax.set_xlabel("horizon h (sessions)")
    ax.set_ylabel(f"√(A · E_t σ²_(t+h)) (decimal per √year, A = {d.annualization:g})")


def _draw_nic(ax: Any, d: VfNICData, colors: Sequence[str]) -> None:
    for j, row in enumerate(d.nic):
        ax.plot(d.eps, row, color=colors[j], lw=1.6, label=d.legend_labels[j], gid=f"line:nic:{j}")
    ax.set_xlabel("shock ε_(t−1) (decimal return)")
    ax.set_ylabel("σ²_t (decimal² per session)")


def _draw_value(ax: Any, d: VfForecastValueData, colors: Sequence[str], INK: Mapping[str, str]) -> None:
    x = np.arange(len(d.model_ids))
    ax.bar(x - 0.18, d.sigma_bs, width=0.36, color=colors, label="σ_BS = √(TV/T_cal) (bridge)", gid="bar:sigma_bs")
    ax.bar(x + 0.18, d.sigma_a_annualized, width=0.36, color=INK["neutral"], edgecolor=colors, lw=1.2,
           hatch="//", label="√(TV·A/n) (wrong route)", gid="bar:sigma_a")
    for i, (s, v) in enumerate(zip(d.sigma_bs, d.price)):
        ax.annotate(f"σ {s:.4f}\nV {v:.4f}", (x[i] - 0.18, s), xytext=(0, 3), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=INK["primary"])
    ax.set_xticks(x)
    ax.set_xticklabels(list(d.model_ids), fontsize=7.5)
    ax.set_ylabel("volatility (decimal per √year)")


def plot_vf_paths(d):
    """Draw V1: the returns (top) and each model's annualized conditional σ (bottom; the generator's true σ in
    muted ink when known). Returns the captioned Figure."""
    _require_data(d, VfPathsData, "vf_paths_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _colors(d.model_ids, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 9.0, 6.0, d.caption)
        top, bottom = main.subplots(2, 1, sharex=True, height_ratios=[1.0, 1.6])
        top.plot(d.t, d.returns, color=INK["secondary"], lw=0.7, gid="line:returns")
        top.set_ylabel("log return (decimal per session)")
        top.set_title("V1 · returns and conditional σ per model", loc="left")
        _draw_paths(bottom, d, colors, INK)
        bottom.legend(loc="upper right", fontsize=7.0)
    return fig


def plot_vf_term_structure(d):
    """Draw V2: annualized √(A·E σ²_{t+h}) vs h per model, each mean-reverting model's long-run level dashed.
    Returns the captioned Figure."""
    _require_data(d, VfTermStructureData, "vf_term_structure_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _colors(d.model_ids, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 8.0, 4.6, d.caption)
        ax = main.add_subplot()
        _draw_term(ax, d, colors)
        ax.set_title("V2 · forecast term structure (mean reversion vs flat)", loc="left")
        ax.legend(loc="best", fontsize=7.0)
    return fig


def plot_vf_nic(d):
    """Draw V3: news-impact curves σ²_t(ε_{t−1}) per model. Returns the captioned Figure."""
    _require_data(d, VfNICData, "vf_nic_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _colors(d.model_ids, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 8.0, 4.6, d.caption)
        ax = main.add_subplot()
        ax.axvline(0.0, color=INK["grid"], lw=1.0, zorder=0)
        _draw_nic(ax, d, colors)
        ax.set_title("V3 · news-impact curves", loc="left")
        ax.legend(loc="upper center", fontsize=7.0)
    return fig


def plot_vf_forecast_value(d):
    """Draw V4: per model σ_BS (bridge, labelled with σ and the value) next to the wrong A-annualized route
    (hatched). Returns the captioned Figure."""
    _require_data(d, VfForecastValueData, "vf_forecast_value_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    colors = _colors(d.model_ids, PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 8.0, 4.6, d.caption)
        ax = main.add_subplot()
        _draw_value(ax, d, colors, INK)
        ax.set_title(f"V4 · forecast → σ_BS → value ({d.right} K {d.K:g}, {d.sessions} sessions)", loc="left")
        ax.legend(loc="lower right", fontsize=7.0)
    return fig


def plot_vf_dashboard(d):
    """Draw the Track V dashboard: V1 σ paths, V2 term structures, V3 news impact and V4 values in one figure,
    each from its component object unchanged. Returns the captioned Figure."""
    _require_data(d, VfDashboardData, "vf_dashboard_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 13.0, 8.4, d.caption)
        axes = main.subplots(2, 2)
        _draw_paths(axes[0, 0], d.paths, _colors(d.paths.model_ids, PALETTE, INK), INK)
        axes[0, 0].set_title("V1 · model → σ paths", loc="left", fontsize=9.5)
        axes[0, 0].legend(fontsize=6.0, loc="upper right")
        _draw_term(axes[0, 1], d.term, _colors(d.term.model_ids, PALETTE, INK))
        axes[0, 1].set_title("V2 · paths → term structure", loc="left", fontsize=9.5)
        _draw_nic(axes[1, 0], d.nic, _colors(d.nic.model_ids, PALETTE, INK))
        axes[1, 0].set_title("V3 · news impact", loc="left", fontsize=9.5)
        _draw_value(axes[1, 1], d.value, _colors(d.value.model_ids, PALETTE, INK), INK)
        axes[1, 1].set_title("V4 · total variance → σ_BS → value", loc="left", fontsize=9.5)
        axes[1, 1].legend(fontsize=6.0, loc="lower right")
        main.suptitle("Track V · cause → effect", x=0.01, ha="left", fontsize=12.0, color=INK["primary"])
    return fig
