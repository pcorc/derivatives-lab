"""VaR and ES (historical, parametric normal, Cornish-Fisher) with confidence bands, and stress summaries.

Conventions (docs/conventions.md sections 13 VR6 and 14): ``alpha`` is the tail probability, each in (0, 0.5);
losses are positive; P&L in currency (or returns as decimals: the units follow the input).

* Historical: delegated to ``dlab.exposure.p_scenarios.var_es`` (VaR_α = −X_(⌈nα⌉), ES Acerbi-Tasche,
  distribution-free VaR band from binomial order statistics). The ES band is ES ± z·SE with the library's
  asymptotic ES standard error.
* Normal: VaR_α = −(μ̂ + σ̂ z_α), ES_α = −μ̂ + σ̂ φ(z_α)/α, z_α = Φ⁻¹(α), μ̂ the sample mean, σ̂ the sample
  standard deviation (n − 1). Bands by the delta method with Var(μ̂) = σ̂²/n and Var(σ̂) ≈ σ̂²/(2(n − 1)):
  SE(VaR) = σ̂√(1/n + z_α²/(2(n − 1))), SE(ES) = σ̂√(1/n + c²/(2(n − 1))), c = φ(z_α)/α.
* Cornish-Fisher: z_cf = z + (z² − 1)S/6 + (z³ − 3z)K/24 − (2z³ − 5z)S²/36 with S = g1, K = g2 (biased sample
  skewness and excess kurtosis); VaR_α = −(μ̂ + σ̂ z_cf). ES_α is the tail average of the Cornish-Fisher quantile,
  −(1/α)∫₀^α (μ̂ + σ̂ z_cf(Φ⁻¹(u))) du, evaluated in closed form with ∫_{−∞}^{a} zᵏ φ(z) dz for k = 0..3.
  Bands by a nonparametric bootstrap (``n_boot`` resamples, reproducible through ``seed``; percentile interval).
  The expansion is not monotone for large |S| or K; the result is then still the formula's value, flagged with
  code ``cf_not_monotone``.
* Stress summary: worst and best cell of a ``ScenarioResult`` / ``GridResult`` (duck-typed: ``pnl``,
  ``spot_shocks``, ``vol_shocks``, ``base_value``, ``measures``) with the shocks that produce them; the labels are
  the result's own (distribution and pricing measures are never re-labelled).

Greek exposures need no wrapper here: ``dlab.exposure.exposure`` already returns labelled group tables.

Measure label ``P`` by default for a P&L sample (the distribution is P; conventions section 13); pass another valid
label for other samples.

Sources: docs/conventions.md sections 13 and 14; project summary Part D.3.2; docs/milestones/M02_visualization/PLAN.md
WP3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np
from scipy import stats

from dlab._util.rng import DEFAULT_SEED, make_rng
from dlab.analytics._result import EMPTY, AnalyticsResult, check_on_nan, seal, series
from dlab.exposure.p_scenarios import var_es

__all__ = ["VaREstimate", "StressSummary", "historical_var_es", "parametric_var_es", "stress_summary"]

DEFAULT_ALPHA = (0.01, 0.025)
METHODS = ("normal", "cornish-fisher")

_VAR_UNITS: Mapping[str, str] = {
    "alpha": "tail probability (0.01 = 99% VaR)",
    "var": "units of the input, losses positive", "es": "units of the input, losses positive",
    "var_ci": "units of the input: (lo, hi) per alpha at ci_level", "es_ci": "units of the input: (lo, hi) per alpha",
    "ci_level": "probability", "mean": "units of the input", "sd": "units of the input (n − 1)",
    "skewness_g1": "dimensionless", "excess_kurtosis_g2": "dimensionless",
    "n": "count of finite observations", "n_nan": "count of NaN observations",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class VaREstimate(AnalyticsResult):
    """VaR and ES per tail probability with confidence bands (arrays aligned with ``alpha``)."""

    method: str
    alpha: np.ndarray
    var: np.ndarray
    es: np.ndarray
    var_ci: np.ndarray
    es_ci: np.ndarray
    ci_level: float
    n: int
    n_nan: int
    mean: float
    sd: float
    skewness_g1: float
    excess_kurtosis_g2: float
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _VAR_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("alpha", "var", "es", "var_ci", "es_ci"),
             floats=("ci_level", "mean", "sd", "skewness_g1", "excess_kurtosis_g2"), ints=("n", "n_nan"))


def _alphas(alpha: Any) -> tuple[float, ...]:
    vals = (alpha,) if isinstance(alpha, (int, float, np.floating)) and not isinstance(alpha, bool) else tuple(alpha)
    out = []
    for a in vals:
        if isinstance(a, (bool, np.bool_)) or not isinstance(a, (int, float, np.integer, np.floating)):
            raise ValueError(f"alpha must be tail probabilities in (0, 0.5), got {a!r}")
        a = float(a)
        if not 0.0 < a < 0.5:
            raise ValueError(f"alpha must be tail probabilities in (0, 0.5) (losses positive), got {a!r}")
        out.append(a)
    if not out:
        raise ValueError("alpha must name at least one tail probability")
    return tuple(out)


def _ci_level(ci_level: Any) -> float:
    if isinstance(ci_level, (bool, np.bool_)) or not isinstance(ci_level, (int, float, np.floating)) \
            or not 0.0 < float(ci_level) < 1.0:
        raise ValueError(f"ci_level must be a probability in (0, 1), got {ci_level!r}")
    return float(ci_level)


def historical_var_es(pnl: Any, *, alpha: Any = DEFAULT_ALPHA, on_nan: str = "exclude",
                      measure: str = "P") -> VaREstimate:
    """Historical VaR / ES of a P&L sample through ``exposure.p_scenarios.var_es`` (bands at its 0.95 level)."""
    alphas = _alphas(alpha)
    check_on_nan(on_nan)
    x, n_nan, _ = series(pnl, "pnl", minimum=1, on_nan=on_nan)
    raw = np.asarray(pnl, dtype=float)
    ref = var_es(raw, alpha=alphas, on_nan=on_nan)
    level = float(ref["ci_level"])
    z = stats.norm.ppf(0.5 + level / 2)
    var = np.array([ref["var"][a] for a in alphas])
    es = np.array([ref["es"][a] for a in alphas])
    se = np.array([ref["es_se"][a] for a in alphas])
    return VaREstimate(method="historical", alpha=np.array(alphas), var=var, es=es,
                       var_ci=np.array([ref["var_ci"][a] for a in alphas]),
                       es_ci=np.column_stack([es - z * se, es + z * se]), ci_level=level, n=int(ref["n_used"]),
                       n_nan=n_nan, mean=float(x.mean()), sd=float(x.std(ddof=1)) if x.size > 1 else math.nan,
                       skewness_g1=math.nan, excess_kurtosis_g2=math.nan, measure=measure,
                       diagnostics={"code": ref["code"], "es_se": tuple(se), "source": "exposure.p_scenarios.var_es",
                                    "var_ci_coverage": tuple(ref["ci_coverage"][a] for a in alphas)})


def _cf_z(z, s, k):
    return z + (z * z - 1) * s / 6 + (z ** 3 - 3 * z) * k / 24 - (2 * z ** 3 - 5 * z) * s * s / 36


def _cf_tail_mean(a: float, s, k):
    """(1/α) ∫_{−∞}^{z_α} z_cf(z) φ(z) dz in closed form (α = Φ(z_α))."""
    z = stats.norm.ppf(a)
    phi = stats.norm.pdf(z)
    i0, i1, i2, i3 = a, -phi, a - z * phi, -(z * z + 2) * phi
    return (i1 + s / 6 * (i2 - i0) + k / 24 * (i3 - 3 * i1) - s * s / 36 * (2 * i3 - 5 * i1)) / a


def _moments(x: np.ndarray) -> tuple[float, float, float, float]:
    d = x - x.mean()
    m2 = float(np.mean(d ** 2))
    g1 = float(np.mean(d ** 3)) / m2 ** 1.5 if m2 > 0 else math.nan
    g2 = float(np.mean(d ** 4)) / m2 ** 2 - 3.0 if m2 > 0 else math.nan
    return float(x.mean()), float(x.std(ddof=1)), g1, g2


def parametric_var_es(pnl: Any, *, alpha: Any = DEFAULT_ALPHA, method: str = "normal", ci_level: Any = 0.95,
                      n_boot: int = 1000, seed: Any = DEFAULT_SEED, on_nan: str = "exclude",
                      measure: str = "P") -> VaREstimate:
    """Normal or Cornish-Fisher VaR / ES from the sample moments of ``pnl`` (definitions: module docstring)."""
    alphas = _alphas(alpha)
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    level = _ci_level(ci_level)
    x, n_nan, propagated = series(pnl, "pnl", minimum=4, on_nan=on_nan)
    n = x.size
    mu, sd, g1, g2 = _moments(x)
    a = np.array(alphas)
    z = stats.norm.ppf(a)
    q = stats.norm.ppf(0.5 + level / 2)
    diag: dict[str, Any] = {"code": "ok"}
    if propagated:
        nan = np.full(a.size, math.nan)
        return VaREstimate(method=method, alpha=a, var=nan, es=nan, var_ci=np.full((a.size, 2), math.nan),
                           es_ci=np.full((a.size, 2), math.nan), ci_level=level, n=n, n_nan=n_nan, mean=math.nan,
                           sd=math.nan, skewness_g1=math.nan, excess_kurtosis_g2=math.nan, measure=measure,
                           diagnostics={"code": "nan_propagated"})
    if method == "normal":
        c = stats.norm.pdf(z) / a
        var, es = -(mu + sd * z), -mu + sd * c
        se_v = sd * np.sqrt(1 / n + z * z / (2 * (n - 1)))
        se_e = sd * np.sqrt(1 / n + c * c / (2 * (n - 1)))
        var_ci = np.column_stack([var - q * se_v, var + q * se_v])
        es_ci = np.column_stack([es - q * se_e, es + q * se_e])
        diag["ci_method"] = "delta"
    else:
        if isinstance(n_boot, bool) or not isinstance(n_boot, (int, np.integer)) or n_boot < 20:
            raise ValueError(f"n_boot must be an integer >= 20, got {n_boot!r}")
        zc = _cf_z(z, g1, g2)
        var = -(mu + sd * zc)
        es = -(mu + sd * np.array([_cf_tail_mean(ai, g1, g2) for ai in alphas]))
        rng, rng_diag = make_rng(seed)
        idx = rng.integers(0, n, size=(int(n_boot), n))
        xs = x[idx]
        bm = xs.mean(axis=1)
        d = xs - bm[:, None]
        m2 = np.mean(d ** 2, axis=1)
        bs = np.sqrt(m2 * n / (n - 1))
        bg1 = np.mean(d ** 3, axis=1) / m2 ** 1.5
        bg2 = np.mean(d ** 4, axis=1) / m2 ** 2 - 3.0
        bvar = -(bm[:, None] + bs[:, None] * _cf_z(z[None, :], bg1[:, None], bg2[:, None]))
        tail = np.column_stack([_cf_tail_mean(ai, bg1, bg2) for ai in alphas])
        bes = -(bm[:, None] + bs[:, None] * tail)
        lo, hi = 50 * (1 - level), 50 * (1 + level)
        var_ci = np.column_stack([np.percentile(bvar, lo, axis=0), np.percentile(bvar, hi, axis=0)])
        es_ci = np.column_stack([np.percentile(bes, lo, axis=0), np.percentile(bes, hi, axis=0)])
        grid = np.linspace(-4.0, 4.0, 161)
        if np.any(np.diff(_cf_z(grid, g1, g2)) <= 0):
            diag["code"] = "cf_not_monotone"
        diag.update(ci_method="bootstrap", n_boot=int(n_boot), seed=rng_diag.get("seed"))
    return VaREstimate(method=method, alpha=a, var=var, es=es, var_ci=var_ci, es_ci=es_ci, ci_level=level, n=n,
                       n_nan=n_nan, mean=mu, sd=sd, skewness_g1=g1, excess_kurtosis_g2=g2, measure=measure,
                       diagnostics=diag)


_STRESS_UNITS: Mapping[str, str] = {
    "worst_pnl": "currency", "best_pnl": "currency", "base_value": "currency",
    "worst_spot_shock": "relative spot shock (0.1 = +10%)", "best_spot_shock": "relative spot shock",
    "worst_vol_shock": "absolute vol shock (decimal per sqrt(year))", "best_vol_shock": "absolute vol shock",
    "n_cells": "count of scenario cells", "n_invalid": "count of NaN cells",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class StressSummary(AnalyticsResult):
    """Worst and best P&L of a scenario or grid revaluation, with the shocks that produce them."""

    worst_pnl: float
    worst_spot_shock: float
    worst_vol_shock: float
    best_pnl: float
    best_spot_shock: float
    best_vol_shock: float
    base_value: float
    n_cells: int
    n_invalid: int
    measures: tuple[str, ...]
    units: Mapping[str, str] = field(default_factory=lambda: _STRESS_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, floats=("worst_pnl", "worst_spot_shock", "worst_vol_shock", "best_pnl", "best_spot_shock",
                           "best_vol_shock", "base_value"), ints=("n_cells", "n_invalid"))


def stress_summary(result: Any) -> StressSummary:
    """Extremes of ``result.pnl`` for a ``GridResult`` (2-D, spot × vol) or ``ScenarioResult`` (1-D, paired shocks)."""
    pnl = np.asarray(result.pnl, dtype=float)
    spot, vol = np.asarray(result.spot_shocks, dtype=float), np.asarray(result.vol_shocks, dtype=float)
    if pnl.ndim not in (1, 2) or not np.isfinite(pnl).any():
        raise ValueError("result.pnl must be a 1-D or 2-D array with at least one finite cell")

    def shocks(flat_index: int) -> tuple[float, float]:
        if pnl.ndim == 2:
            i, j = np.unravel_index(flat_index, pnl.shape)
            return float(spot[i]), float(vol[j])
        return float(spot[flat_index]), float(vol[flat_index] if vol.size == pnl.size else vol.ravel()[0])

    filled = np.where(np.isnan(pnl), np.inf, pnl)
    worst = int(np.argmin(filled))
    best = int(np.argmax(np.where(np.isnan(pnl), -np.inf, pnl)))
    ws, wv = shocks(worst)
    bs, bv = shocks(best)
    return StressSummary(worst_pnl=float(pnl.ravel()[worst]), worst_spot_shock=ws, worst_vol_shock=wv,
                         best_pnl=float(pnl.ravel()[best]), best_spot_shock=bs, best_vol_shock=bv,
                         base_value=float(result.base_value), n_cells=int(pnl.size),
                         n_invalid=int(np.isnan(pnl).sum()), measures=tuple(result.measures))
