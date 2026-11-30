"""Return and P&L statistics: mean, volatility, Sharpe, Sortino, drawdown, Calmar, moments, hit rate, turnover.

Definitions are fixed in docs/conventions.md section 14 and repeated here. Input: per-period simple returns
r_1..r_n (decimal), or per-period P&L x_1..x_n in currency.

* Annualisation is always explicit: ``periods_per_year`` A has no default (ERRATA GV-15, MK-10). Annualised mean
  A·r̄, annualised volatility √A·s, with s the sample standard deviation (n − 1).
* Sharpe √A·(r̄ − r_f)/s with the per-period risk-free return r_f required; Sortino √A·(r̄ − τ)/DD_τ with
  DD_τ = √((1/n) Σ min(r_i − τ, 0)²) over all n periods and the target τ required.
* Wealth W_0 = 1, W_t = Π(1 + r_i); drawdown D_t = 1 − W_t / max_{s≤t} W_s; duration is the longest run of
  periods with D_t > 0. CAGR = W_n^{A/n} − 1; Calmar = CAGR / max drawdown (NaN, code ``no_drawdown``, when the
  maximum drawdown is 0).
* P&L drawdown (currency): cumulative C_t with C_0 = 0, drawdown max_{s≤t} C_s − C_t; no Calmar.
* Moments: g1 = m3/m2^{3/2}, G1 = g1·√(n(n−1))/(n−2); excess kurtosis g2 = m4/m2² − 3,
  G2 = ((n+1)g2 + 6)(n−1)/((n−2)(n−3)). Both estimators are reported and named.
* Hit rate: positive periods / non-zero periods; zero periods are counted separately.
* Turnover: two-way Σ_i |w_{t,i} − w_{t−1,i}| per rebalancing, mean over rebalancings; one-way is half; annualised
  by A.

Units: returns and statistics of returns are decimals (0.01 = 1%) per period unless the field says annualised;
ratios are dimensionless; durations are counts of periods. Measure label ``P`` by default (realised series);
any valid label may be passed (for example ``Q`` for simulated risk-neutral returns).

Limitations: returns below −1 are refused (wealth would turn negative); the statistics assume equally spaced
periods; no autocorrelation adjustment of the Sharpe ratio is made.

Sources: docs/conventions.md section 14; project summary Part D.3.2; ERRATA GV-15, MK-10;
docs/milestones/M02_visualization/PLAN.md WP3.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping

import numpy as np

from dlab._util.arrays import as_real_array
from dlab.analytics._result import EMPTY, AnalyticsResult, finite_number, positive_number, seal, series

__all__ = ["ReturnStats", "DrawdownPath", "PnLDrawdown", "TurnoverStats",
           "return_stats", "drawdown_path", "pnl_drawdown", "turnover"]

_DEC = "decimal per period"
_RETURN_UNITS: Mapping[str, str] = {
    "mean": _DEC, "vol": _DEC + " (sample standard deviation, n − 1)",
    "ann_mean": "decimal per year (A × mean)", "ann_vol": "decimal per sqrt(year) (√A × vol)",
    "sharpe": "dimensionless, annualised", "sortino": "dimensionless, annualised",
    "downside_dev": _DEC + " (root mean square of min(r − target, 0) over all periods)",
    "max_drawdown": "decimal of peak wealth (0.1 = 10% below the running peak)",
    "max_drawdown_duration": "count of periods (longest underwater run)",
    "cagr": "decimal per year (compound)", "calmar": "dimensionless (CAGR / max drawdown)",
    "skewness_g1": "dimensionless (biased m3/m2^1.5)", "skewness_G1": "dimensionless (adjusted)",
    "excess_kurtosis_g2": "dimensionless (biased m4/m2^2 − 3)", "excess_kurtosis_G2": "dimensionless (adjusted)",
    "hit_rate": "probability (positive / non-zero periods)",
    "n_positive": "count of periods", "n_negative": "count of periods", "n_zero": "count of periods",
    "periods_per_year": "periods per year (explicit annualisation)",
    "risk_free": _DEC, "target": _DEC, "n": "count of finite periods", "n_nan": "count of NaN periods",
}


def _moments(x: np.ndarray) -> tuple[float, float, float, float]:
    n = x.size
    d = x - x.mean()
    m2, m3, m4 = float(np.mean(d ** 2)), float(np.mean(d ** 3)), float(np.mean(d ** 4))
    if m2 == 0.0:
        return (math.nan,) * 4
    g1, g2 = m3 / m2 ** 1.5, m4 / m2 ** 2 - 3.0
    G1 = g1 * math.sqrt(n * (n - 1)) / (n - 2) if n > 2 else math.nan
    G2 = ((n + 1) * g2 + 6.0) * (n - 1) / ((n - 2) * (n - 3)) if n > 3 else math.nan
    return g1, G1, g2, G2


def _underwater(dd: np.ndarray) -> int:
    best = run = 0
    for flag in dd > 0:
        run = run + 1 if flag else 0
        best = max(best, run)
    return best


def _check_returns(x: np.ndarray) -> None:
    if (x < -1.0).any():
        raise ValueError("returns contain a value below -1 (a simple return cannot lose more than everything)")


@dataclass(frozen=True, kw_only=True, eq=False)
class ReturnStats(AnalyticsResult):
    """Summary statistics of a per-period simple-return series (definitions: module docstring)."""

    n: int
    n_nan: int
    mean: float
    vol: float
    ann_mean: float
    ann_vol: float
    sharpe: float
    sortino: float
    downside_dev: float
    max_drawdown: float
    max_drawdown_duration: int
    cagr: float
    calmar: float
    skewness_g1: float
    skewness_G1: float
    excess_kurtosis_g2: float
    excess_kurtosis_G2: float
    hit_rate: float
    n_positive: int
    n_negative: int
    n_zero: int
    periods_per_year: float
    risk_free: float
    target: float
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _RETURN_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, floats=("mean", "vol", "ann_mean", "ann_vol", "sharpe", "sortino", "downside_dev",
                           "max_drawdown", "cagr", "calmar", "skewness_g1", "skewness_G1", "excess_kurtosis_g2",
                           "excess_kurtosis_G2", "hit_rate", "periods_per_year", "risk_free", "target"),
             ints=("n", "n_nan", "max_drawdown_duration", "n_positive", "n_negative", "n_zero"))


def return_stats(returns: Any, *, periods_per_year: Any, risk_free: Any, target: Any, measure: str = "P",
                 on_nan: str = "exclude") -> ReturnStats:
    """Mean, volatility, Sharpe, Sortino, drawdown, CAGR, Calmar, moments and hit rate of ``returns``.

    ``periods_per_year``, ``risk_free`` (per period) and ``target`` (per period, for Sortino) are required: no
    silent annualisation or benchmark. NaN periods are dropped and counted (``on_nan="exclude"``) or make every
    statistic NaN (``"propagate"``, code ``nan_propagated``).
    """
    x, n_nan, propagated = series(returns, "returns", minimum=2, on_nan=on_nan)
    _check_returns(x)
    A = positive_number(periods_per_year, "periods_per_year")
    rf = finite_number(risk_free, "risk_free")
    tau = finite_number(target, "target")
    nan = math.nan
    n_pos, n_neg = int((x > 0).sum()), int((x < 0).sum())
    n_zero = int(x.size - n_pos - n_neg)
    if propagated:
        return ReturnStats(n=x.size, n_nan=n_nan, mean=nan, vol=nan, ann_mean=nan, ann_vol=nan, sharpe=nan,
                           sortino=nan, downside_dev=nan, max_drawdown=nan, max_drawdown_duration=0, cagr=nan,
                           calmar=nan, skewness_g1=nan, skewness_G1=nan, excess_kurtosis_g2=nan,
                           excess_kurtosis_G2=nan, hit_rate=nan, n_positive=n_pos, n_negative=n_neg, n_zero=n_zero,
                           periods_per_year=A, risk_free=rf, target=tau, measure=measure,
                           diagnostics={"code": "nan_propagated"})
    mean = float(x.mean())
    vol = float(x.std(ddof=1))
    down = float(math.sqrt(np.mean(np.minimum(x - tau, 0.0) ** 2)))
    path = drawdown_path(x, measure=measure)
    g1, G1, g2, G2 = _moments(x)
    cagr = float(path.wealth[-1] ** (A / x.size) - 1.0)
    diag: dict[str, Any] = {"code": "ok"}
    if path.max_drawdown == 0.0:
        calmar = nan
        diag["calmar_code"] = "no_drawdown"
    else:
        calmar = cagr / path.max_drawdown
    sharpe = math.sqrt(A) * (mean - rf) / vol if vol > 0 else nan
    sortino = math.sqrt(A) * (mean - tau) / down if down > 0 else nan
    if vol == 0:
        diag["sharpe_code"] = "zero_volatility"
    if down == 0:
        diag["sortino_code"] = "no_downside"
    hit = n_pos / (n_pos + n_neg) if n_pos + n_neg else nan
    return ReturnStats(n=x.size, n_nan=n_nan, mean=mean, vol=vol, ann_mean=A * mean, ann_vol=math.sqrt(A) * vol,
                       sharpe=sharpe, sortino=sortino, downside_dev=down, max_drawdown=path.max_drawdown,
                       max_drawdown_duration=path.max_drawdown_duration, cagr=cagr, calmar=calmar,
                       skewness_g1=g1, skewness_G1=G1, excess_kurtosis_g2=g2, excess_kurtosis_G2=G2, hit_rate=hit,
                       n_positive=n_pos, n_negative=n_neg, n_zero=n_zero, periods_per_year=A, risk_free=rf,
                       target=tau, measure=measure, diagnostics=diag)


_DD_UNITS: Mapping[str, str] = {
    "wealth": "multiple of initial wealth (W_0 = 1)", "peak": "multiple of initial wealth (running maximum)",
    "drawdown": "decimal of peak wealth", "max_drawdown": "decimal of peak wealth",
    "max_drawdown_duration": "count of periods", "peak_index": "period index (0-based; -1 = initial wealth)",
    "trough_index": "period index (0-based)", "recovery_index": "period index (0-based) or null",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class DrawdownPath(AnalyticsResult):
    """Wealth, running peak and drawdown per period of a simple-return series, for drawdown charts.

    ``peak_index`` (−1 = the initial wealth) / ``trough_index`` bound the maximum drawdown; ``recovery_index`` is the first period at or
    above the old peak after the trough, or None if wealth has not recovered.
    """

    wealth: np.ndarray
    peak: np.ndarray
    drawdown: np.ndarray
    max_drawdown: float
    max_drawdown_duration: int
    peak_index: int
    trough_index: int
    recovery_index: int | None
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _DD_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("wealth", "peak", "drawdown"), floats=("max_drawdown",),
             ints=("max_drawdown_duration", "peak_index", "trough_index"))


def drawdown_path(returns: Any, *, measure: str = "P") -> DrawdownPath:
    """Wealth path W_t = Π(1 + r_i), its running peak and the drawdown 1 − W_t/peak_t (NaN periods dropped)."""
    x, _, _ = series(returns, "returns", minimum=1)
    _check_returns(x)
    wealth = np.cumprod(1.0 + x)
    peak = np.maximum.accumulate(np.maximum(wealth, 1.0))
    dd = 1.0 - wealth / peak
    trough = int(np.argmax(dd))
    mdd = float(dd[trough])
    if mdd == 0.0:
        peak_i, rec = trough, None
    else:
        before = np.concatenate(([1.0], wealth[:trough + 1]))
        peak_i = int(np.argmax(before)) - 1
        after = np.nonzero(wealth[trough:] >= peak[trough])[0]
        rec = int(trough + after[0]) if after.size else None
    return DrawdownPath(wealth=wealth, peak=peak, drawdown=dd, max_drawdown=mdd,
                        max_drawdown_duration=_underwater(dd), peak_index=peak_i, trough_index=trough,
                        recovery_index=rec, measure=measure)


_PNL_UNITS: Mapping[str, str] = {
    "cumulative": "currency (cumulative P&L, C_0 = 0)", "drawdown": "currency below the running peak of C",
    "max_drawdown": "currency below the running peak of C", "max_drawdown_duration": "count of periods",
    "total": "currency",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class PnLDrawdown(AnalyticsResult):
    """Drawdown of additive P&L in currency (no capital base, so no percentage drawdown or Calmar)."""

    cumulative: np.ndarray
    drawdown: np.ndarray
    max_drawdown: float
    max_drawdown_duration: int
    total: float
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _PNL_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("cumulative", "drawdown"), floats=("max_drawdown", "total"), ints=("max_drawdown_duration",))


def pnl_drawdown(pnl: Any, *, measure: str = "P") -> PnLDrawdown:
    """Cumulative P&L and its drawdown in currency (NaN periods dropped)."""
    x, n_nan, _ = series(pnl, "pnl", minimum=1)
    c = np.cumsum(x)
    peak = np.maximum.accumulate(np.maximum(c, 0.0))
    dd = peak - c
    return PnLDrawdown(cumulative=c, drawdown=dd, max_drawdown=float(dd.max()),
                       max_drawdown_duration=_underwater(dd), total=float(c[-1]), measure=measure,
                       diagnostics={"n_nan": n_nan})


_TO_UNITS: Mapping[str, str] = {
    "per_rebalance": "decimal of portfolio value traded, two-way, per rebalancing",
    "two_way_mean": "decimal of portfolio value per rebalancing (two-way)",
    "one_way_mean": "decimal of portfolio value per rebalancing (one-way = two-way / 2)",
    "annualized_two_way": "decimal of portfolio value per year (two-way)",
    "periods_per_year": "rebalancings per year (explicit annualisation)", "n_rebalances": "count",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class TurnoverStats(AnalyticsResult):
    """Turnover of a weight path (rows: rebalancing dates, columns: assets)."""

    per_rebalance: np.ndarray
    two_way_mean: float
    one_way_mean: float
    annualized_two_way: float
    periods_per_year: float
    n_rebalances: int
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _TO_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        seal(self, arrays=("per_rebalance",),
             floats=("two_way_mean", "one_way_mean", "annualized_two_way", "periods_per_year"), ints=("n_rebalances",))


def turnover(weights: Any, *, periods_per_year: Any, measure: str = "P") -> TurnoverStats:
    """Two-way and one-way turnover of a (T, n) weight path, T >= 2; annualised by ``periods_per_year``."""
    w = as_real_array(weights, "weights")
    if w.ndim != 2 or w.shape[0] < 2:
        raise ValueError(f"weights must be a (T, n) array with T >= 2 rebalancings, got shape {w.shape}")
    if not np.isfinite(w).all():
        raise ValueError("weights must be finite")
    A = positive_number(periods_per_year, "periods_per_year")
    per = np.abs(np.diff(w, axis=0)).sum(axis=1)
    two = float(per.mean())
    return TurnoverStats(per_rebalance=per, two_way_mean=two, one_way_mean=two / 2, annualized_two_way=A * two,
                         periods_per_year=A, n_rebalances=int(per.size), measure=measure)
