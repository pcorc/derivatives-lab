"""The RFSV horse race: the P ratio and ``backtest`` on the volforecast rolling-origin engine [M] (spec §3.7, §6.7;
catalog RV.C06, RV.C10).

Purpose
    Gatheral, Jaisson and Rosenbaum (2014, §5, Tables 5.1 / 5.2) rank forecasters by the ratio P of their squared
    forecast error to that of the sample mean. ``p_ratio`` computes P; ``backtest`` runs the RFSV kernel and the AR /
    HAR benchmarks over every origin of an RV series through ``volforecast.evaluation.rolling_origin`` (the one
    rolling loop of dlab, contract RF1) and returns a ``BacktestTable`` (one P per horizon × model).

Equations (spec §3.7)
    P = Σ_k (y_{k+Δ} − ŷ_k)² / Σ_k (y_{k+Δ} − ȳ_k)² over the origins k (each model's finite forecasts),
        ȳ "whole_sample" (paper): the mean of the whole target series, an evaluation normalizer that embeds
        look-ahead (spec §6.7: kept for comparability and flagged in ``diagnostics["ybar_lookahead"]``);
        ȳ "expanding": the mean of the target series observed by origin k.
    targets (``target``):
        "log_var"   y_{k+Δ} = log RV_{k+Δ}, ŷ_k = ``ForecastResult.log_variance[Δ−1]`` (Table 5.1);
        "var"       y_{k+Δ} = RV_{k+Δ},     ŷ_k = ``variance[Δ−1]`` (Table 5.2);
        "total_var" Y_k = Σ_{s=k+1}^{k+Δ} RV_s, ŷ_k = ``total_at(Δ)`` (the integrated-variance target of
                    IMPLEMENTATION_PLAN §4 Phase 6). Its target series for ȳ is Y_j, j = 0..N − 1 − Δ (whole
                    sample) or j ≤ k − Δ (expanding: only sums complete by the origin).

Protocol (contract RF7, RF8, VF7)
    ``rolling_origin`` is called once with ``horizon = max(horizons)`` (origins shared across horizons: t + max Δ ≤
    N − 1, from ``first_origin``, default window − 1), ``window`` (AR / HAR estimation window, 500 sessions),
    ``refit_every`` (default 1: AR / HAR coefficients re-fitted at every origin, spec §3.7 / §6.7) and
    ``lookahead=None``. The default models are ``{"rfsv": RFSVForecaster(), "ar5", "ar10", "har"}`` (trailing H on
    absolute anchors, RF7: the look-ahead-free rolling-H variant of RV.C10), the benchmarks regressing log RV;
    with ``target="var"`` (Table 5.2) they are the σ²-level regressions ``"ar5-var"``, ``"ar10-var"``,
    ``"har-var"`` (spec §3.7: "the same regressions run on σ² rather than log σ²"); ``"total_var"`` (not a paper
    table) keeps the log-space benchmarks with their lognormal variance exp(m + v/2). ``lookahead="paper"`` runs the
    scaling fit on the whole RV series and replaces the ``"rfsv"`` model by ``RFSVForecaster(H=Ĥ, nu=ν̂,
    params_provenance="full_sample")`` (spec footnote 14) with the replaced model's K, correction, bias_correction,
    scaling_deltas and guardrail override; AR / HAR stay rolling. ``point_in_time`` = (lookahead is None) and every
    forecast used is point in time (VF7); ``H_source`` is "trailing", "given_ex_ante" or "full_sample".

Units
    P dimensionless; horizons, windows and origins in sessions; targets in log of decimal² per session, decimal² per
    session, or decimal² (totals). Nothing is annualized.

Labels (contract §0.5)
    ``BacktestTable`` is mixed: every P row compares a model's forecast with P-measure data, so its labels are
    ("P-forecast:<model>", "P"): ``measures["p"]`` holds every model label in row order plus "P", and
    ``diagnostics["measure_by_row"]`` the pair of each row.

Validation
    ``rv`` is an ``RVSeries`` labelled "P" or a 1-D finite array ≥ 0; a log target or the paper look-ahead needs
    rv > 0 (zero RV raises naming ``rv``: drop zero days with ``roughvol.adapters.prepare_rv``, RF11). Horizons are
    distinct ints ≥ 1; ``target``, ``ybar``, ``lookahead`` are checked against their vocabularies; ``asset`` and
    ``data`` are non-empty strings. A ``"log_var"`` model whose forecasts carry no ``log_variance`` raises naming
    the model. A forecaster that raises stops the run (the evaluator adds the origin to the exception note, VF7 (c));
    NaN forecasts (codes in ``diagnostics["nan_codes_by_model"]``) are left out of that model's P and counted.

Sources: Phase 6 interface contract §0.3 RF1, RF7–RF9, RF11, VF7, §0.5, §8.1, §8.2; SPEC_ROUGH_VOLATILITY §3.7
    (Rolling protocol, evaluation ratio, footnote 14), §6.7, §7.3; specs/COMPONENT_CATALOG.md RV.C06, RV.C10;
    IMPLEMENTATION_PLAN.md §4 Phase 6; ERRATA RV-07, RV-11, RV-16.

Limitations
    * The paper's published P values (Table 5.1 / 5.2) are approximate targets on real data (ERRATA RV-07) and are
      data-gated; P6 evaluates on synthetic series only.
    * On point-sampled simulated data the left-bucket kernel can lose to AR / HAR at Δ = 1 (ERRATA RV-11, RV-16); the
      acceptance runs on daily-averaged proxies (contract RF9).
    * Each model's P uses its own finite rows; when a model has NaN origins (e.g. a trailing Ĥ outside the
      guardrail) its P is over fewer origins than the others' (``n_origins`` per row).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..data.schemas import RVSeries
from ..volforecast.base import ForecastInput, ForecastResult, session_dates
from .benchmarks import ARForecaster, HARForecaster
from .forecast import RFSVForecaster, _freeze, _full_sample_forecaster, _int, _ro, _short

__all__ = ["TARGETS", "YBARS", "LOOKAHEADS", "p_ratio", "backtest", "BacktestTable"]

#: backtest targets (contract §8.1)
TARGETS: tuple[str, ...] = ("log_var", "var", "total_var")
#: P-ratio denominators (spec §3.7: whole-sample, the paper's; expanding, look-ahead free)
YBARS: tuple[str, ...] = ("whole_sample", "expanding")
#: backtest look-ahead modes (contract RF7)
LOOKAHEADS: tuple[str | None, ...] = (None, "paper")

_TABLE_UNITS: Mapping[str, str] = MappingProxyType({
    "p": "dimensionless (forecast SSE / SSE of ybar; 0 perfect, 1 = no better than the mean)",
    "horizon": "sessions (forecast horizon Delta)",
    "n_origins": "count (origins with a finite forecast)",
    "window": "sessions (AR / HAR rolling estimation window)",
    "refit_every": "origins between AR / HAR refits",
    "K": "sessions (RFSV kernel truncation)",
})
_TARGET_UNITS = {"log_var": "log of decimal^2 per session", "var": "decimal^2 per session",
                 "total_var": "decimal^2 (sum over the sessions (t, t + Delta])"}


# --------------------------------------------------------------------------------------------- #
# p_ratio
# --------------------------------------------------------------------------------------------- #
def _vec(x: Any, name: str) -> np.ndarray:
    if x is None or isinstance(x, (bool, np.bool_, str)):
        raise ValueError(f"{name} must be a 1-D array of real numbers, got {_short(x)}")
    try:
        a = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D array of real numbers, got {_short(x)}") from None
    if a.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers, got dtype {a.dtype}")
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array, got shape {a.shape}")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must be finite (NaN / +/-inf at index {int(np.flatnonzero(~np.isfinite(a))[0])})")
    return a


def p_ratio(y_target: Any, y_forecast: Any, *, ybar: str = "whole_sample", y_all: Any = None,
            origins: Any = None) -> float:
    """P = Σ (y_target − y_forecast)² / Σ (y_target − ȳ)² (spec §3.7) [M].

    ``y_target`` (m,) the realized y_{k+Δ}; ``y_forecast`` (m,) the forecasts made at origins k. ``ybar``:
    ``"whole_sample"`` (paper): ȳ = mean(``y_all``), the whole target series (mean(y_target) when ``y_all`` is
    None); ``"expanding"``: ȳ_i = mean(y_all[0..origins[i]]), the target series observed by each origin
    (``y_all`` and ``origins``, an int array of indices into ``y_all``, are then required; ``origins`` is an
    additive keyword). Perfect foresight gives 0, the forecast ȳ gives 1. Inputs must be finite (ValueError naming
    the argument); a zero denominator (targets equal ȳ) raises naming ``y_target``. Returns a Python float.
    """
    tgt = _vec(y_target, "y_target")
    fc = _vec(y_forecast, "y_forecast")
    if fc.size != tgt.size:
        raise ValueError(f"y_forecast must have the length of y_target ({tgt.size}), got {fc.size}")
    if not isinstance(ybar, str) or ybar not in YBARS:
        raise ValueError(f"ybar must be one of {YBARS}, got {_short(ybar)}")
    allv = None if y_all is None else _vec(y_all, "y_all")
    if ybar == "whole_sample":                              # origins, if given, are not needed
        yb: Any = float(np.mean(allv if allv is not None else tgt))
    else:
        if allv is None or origins is None:
            raise ValueError("origins and y_all are required with ybar='expanding' (the mean of y_all up to each "
                             "origin)")
        o = np.asarray(origins)
        if o.dtype.kind not in "iu" or o.shape != tgt.shape:
            raise ValueError(f"origins must be an int array of the length of y_target ({tgt.size}), got "
                             f"{_short(origins)}")
        if o.size and (o.min() < 0 or o.max() >= allv.size):
            raise ValueError(f"origins must index y_all (0..{allv.size - 1})")
        csum = np.cumsum(allv)
        yb = csum[o] / (o + 1.0)
    num = float(np.sum((tgt - fc) ** 2))
    den = float(np.sum((tgt - yb) ** 2))
    if not den > 0.0:
        raise ValueError("y_target equals ybar at every origin: the P ratio is undefined (zero denominator)")
    return num / den


# --------------------------------------------------------------------------------------------- #
# BacktestTable
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class BacktestTable:
    """P ratios of a backtest, one row per (horizon, model) (contract §8.1). Mixed labels (module docstring).

    ``asset``, ``model_id``, ``target`` tuples and ``horizon`` (int), ``p`` (float), ``n_origins`` (int) arrays, one
    entry per row (rows ordered by horizon, then model); ``ybar``; ``window``; ``refit_every``; ``K`` (the RFSV
    kernel truncation, None without an RFSV model); ``H_source`` ("trailing", "given_ex_ante", "full_sample" or
    "none"); ``lookahead``; ``point_in_time``; ``data`` ("synthetic" in P6). ``diagnostics``: origins,
    origin_dates, forecasts {model: {Δ: (m,)}}, targets {Δ: (m,)}, ybar_value {Δ: float or (m,)},
    ybar_lookahead, n_nan_by_row, nan_codes_by_model, point_in_time_by_model, refit_log, refit_every_by_model,
    window_by_model, measure_by_row, h_refresh_log (trailing RFSV: anchor → (H, ν)), paper_fit (lookahead
    "paper"), target_units. Arrays read-only. ``table()`` prints the Table 5.1 / 5.2 layout; ``p_for(model,
    horizon)`` reads one P.
    """

    asset: tuple[str, ...]
    horizon: np.ndarray
    model_id: tuple[str, ...]
    target: tuple[str, ...]
    p: np.ndarray
    n_origins: np.ndarray
    ybar: str
    window: int
    refit_every: int
    K: int | None
    H_source: str
    lookahead: str | None
    point_in_time: bool
    data: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _TABLE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        for labels in self.measures.values():
            for lab in labels:
                validate_measure(lab)

    def p_for(self, model_id: str, horizon: int) -> float:
        """The P of one (model, horizon) row (ValueError naming model_id when absent)."""
        for i, (m, h) in enumerate(zip(self.model_id, self.horizon.tolist())):
            if m == model_id and h == int(horizon):
                return float(self.p[i])
        raise ValueError(f"model_id {model_id!r} at horizon {horizon} is not a row of this table")

    def table(self) -> str:
        """The P table in the paper's layout: one line per horizon, one column per model (Table 5.1 / 5.2)."""
        models = list(dict.fromkeys(self.model_id))
        hs = list(dict.fromkeys(self.horizon.tolist()))
        layout = {"log_var": "Table 5.1 layout", "var": "Table 5.2 layout",
                  "total_var": "integrated-variance target"}
        tgts = tuple(dict.fromkeys(self.target))
        tag = layout.get(tgts[0], "") if len(tgts) == 1 else ""
        head = (f"P ratio{' - ' + tag if tag else ''} ({self.data}; asset "
                f"{', '.join(dict.fromkeys(self.asset))}; target {', '.join(tgts)}; ybar {self.ybar}; "
                f"lookahead {self.lookahead}; "
                f"point_in_time {self.point_in_time}; window {self.window}; refit_every {self.refit_every}; "
                f"H {self.H_source}" + (f"; K {self.K}" if self.K is not None else "") + ")")
        width = max(9, *(len(m) + 2 for m in models))
        lines = [head, "Delta".ljust(7) + "".join(m.rjust(width) for m in models) + "   n"]
        for h in hs:
            cells, ns = [], []
            for m in models:
                try:
                    i = next(i for i, (mm, hh) in enumerate(zip(self.model_id, self.horizon.tolist()))
                             if mm == m and hh == h)
                except StopIteration:
                    cells.append("".rjust(width))
                    continue
                cells.append((f"{self.p[i]:.3f}" if math.isfinite(self.p[i]) else "nan").rjust(width))
                ns.append(int(self.n_origins[i]))
            lines.append(str(h).ljust(7) + "".join(cells) + f"   {min(ns) if ns else 0}")
        return "\n".join(lines)


# --------------------------------------------------------------------------------------------- #
# backtest
# --------------------------------------------------------------------------------------------- #
class _Recorder:
    """Wraps an ``RFSVForecaster`` to record its trailing-H refresh log (anchor → (H, ν)); otherwise transparent
    (same id, window and refit cadence attributes, same results)."""

    def __init__(self, inner: RFSVForecaster) -> None:
        self._inner = inner
        self.forecaster_id = inner.forecaster_id
        self.window = inner.window
        self.log: dict[int, tuple[float, float]] = {}

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        fr = self._inner.forecast(window, horizon, refit=refit)
        a = fr.diagnostics.get("h_anchor")
        if a is not None:
            self.log[int(a)] = (float(fr.diagnostics.get("H", math.nan)), float(fr.diagnostics.get("nu", math.nan)))
        return fr


def _rv_values(rv: Any) -> tuple[np.ndarray, np.ndarray | None, str | None, Any]:
    if isinstance(rv, RVSeries):
        if rv.measure != "P":
            raise ValueError(f"rv must be P-labelled for a P-measure backtest (contract VF7), got {rv.measure!r}")
        return np.asarray(rv.values, dtype=np.float64), session_dates(rv.dates, "rv"), rv.name, rv
    a = _vec(rv, "rv")
    if (a < 0.0).any():
        raise ValueError(f"rv must be >= 0 (daily realized variance), got {float(a[a < 0.0][0])!r}")
    return a, None, None, a


def _horizons(x: Any) -> tuple[int, ...]:
    if isinstance(x, (str, bytes)) or x is None:
        raise ValueError(f"horizons must be a non-empty sequence of distinct ints >= 1, got {_short(x)}")
    try:
        items = list(x)
    except TypeError:
        raise ValueError(f"horizons must be a non-empty sequence of distinct ints >= 1, got {_short(x)}") from None
    if not items:
        raise ValueError("horizons must not be empty")
    out = []
    for h in items:
        try:
            out.append(_int(h, "horizons"))
        except ValueError:
            raise ValueError(f"horizons must hold ints >= 1, got {_short(h)}") from None
    if len(set(out)) != len(out):
        raise ValueError(f"horizons must be distinct, got {tuple(out)}")
    return tuple(out)


def _label_str(x: Any, name: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"{name} must be a non-empty str, got {_short(x)}")
    return x


def backtest(rv: Any, *, horizons: Any = (1, 5, 20), window: Any = 500, models: Any = None,
             target: str = "log_var", lookahead: Any = None, refit_every: Any = 1, first_origin: Any = None,
             ybar: str = "whole_sample", asset: Any = None, data: str = "synthetic") -> BacktestTable:
    """The RFSV / AR / HAR horse race on an RV series (module docstring) [M]. Returns a ``BacktestTable``.

    ``models``: a mapping forecaster_id → Forecaster (default ``{"rfsv": RFSVForecaster(), "ar5":
    ARForecaster(5, window=window), "ar10": ARForecaster(10, window=window), "har": HARForecaster(window=window)}``
    for ``target`` "log_var" and "total_var"; for ``target="var"`` (Table 5.2) the benchmarks are the σ²-level
    regressions ``"ar5-var"``, ``"ar10-var"``, ``"har-var"`` (``space="var"``; spec §3.7)).
    ``refit_every`` (default 1) is passed to the evaluator and recorded; a forecaster's own ``refit_every``
    attribute overrides it (VF7); the RFSV trailing H keeps its own absolute anchors (RF7). ``first_origin``
    (default window − 1) is passed to the evaluator. ``asset`` defaults to the series name (or "unnamed"); ``data``
    labels the source ("synthetic" in P6).
    """
    from ..volforecast.evaluation import rolling_origin

    values, dates, name, rv_in = _rv_values(rv)
    hs = _horizons(horizons)
    W = _int(window, "window")
    k = _int(refit_every, "refit_every")
    if not isinstance(target, str) or target not in TARGETS:
        raise ValueError(f"target must be one of {TARGETS}, got {_short(target)}")
    if not isinstance(ybar, str) or ybar not in YBARS:
        raise ValueError(f"ybar must be one of {YBARS}, got {_short(ybar)}")
    if lookahead is not None and (not isinstance(lookahead, str) or lookahead != "paper"):
        raise ValueError(f"lookahead must be None or 'paper' (contract RF7), got {_short(lookahead)}")
    asset = _label_str(name if asset is None and name else ("unnamed" if asset is None else asset), "asset")
    data = _label_str(data, "data")
    needs_log = target == "log_var" or lookahead == "paper"
    if needs_log and (values <= 0.0).any():
        i = int(np.flatnonzero(values <= 0.0)[0])
        raise ValueError(f"rv must be > 0 for the log-RV target / the paper look-ahead (zero RV at index {i}); drop "
                         "zero days with roughvol.adapters.prepare_rv (contract RF11)")

    if models is None:
        # Table 5.1 (log targets) runs the benchmarks on log RV; Table 5.2 (target "var") runs "the same regressions
        # on σ² rather than log σ²" (spec §3.7; review R4-02). The integrated target keeps the log-space models.
        space = "var" if target == "var" else "log"
        bench = [ARForecaster(5, window=W, space=space), ARForecaster(10, window=W, space=space),
                 HARForecaster(window=W, space=space)]
        models = {"rfsv": RFSVForecaster(), **{b.forecaster_id: b for b in bench}}
    if not isinstance(models, Mapping) or not models:
        raise ValueError(f"models must be a non-empty mapping forecaster_id -> Forecaster, got {_short(models)}")
    models = dict(models)
    paper_fit: Mapping[str, Any] | None = None
    if lookahead == "paper":
        old = models.get("rfsv")
        if old is None:
            raise ValueError("lookahead='paper' replaces the 'rfsv' model by the whole-sample RFSVForecaster; models "
                             "has no 'rfsv' entry")
        kw: dict[str, Any] = {}
        if isinstance(old, RFSVForecaster):
            kw = {"K": old.K, "correction": old.correction, "bias_correction": old.bias_correction,
                  "scaling_deltas": old.scaling_deltas, "allow_h_outside_guardrail": old.allow_h_outside_guardrail}
        new, info = _full_sample_forecaster(np.log(values), kw)
        models["rfsv"] = new
        paper_fit = _freeze(info)

    wrapped: dict[str, Any] = {}
    recorders: dict[str, _Recorder] = {}
    for fid, f in models.items():
        if isinstance(f, RFSVForecaster) and f.H is None:
            recorders[fid] = _Recorder(f)
            wrapped[fid] = recorders[fid]
        else:
            wrapped[fid] = f
    roll = rolling_origin(wrapped, rv=rv_in, horizon=max(hs), window=W, refit_every=k, first_origin=first_origin,
                          lookahead=None)
    origins = np.asarray(roll.origins, dtype=np.int64)
    ids = list(models)

    if target == "log_var":
        missing = [fid for fid in ids if roll.log_variance[fid] is None]
        if missing:
            raise ValueError(f"models: {missing} return no log_variance (ForecastResult.log_variance is None), so "
                             "they cannot be scored on the log-RV target; use target='var' or 'total_var'")
        y_series = np.log(values)

    rows_model, rows_h, rows_p, rows_n, by_row, n_nan = [], [], [], [], [], []
    forecasts: dict[str, dict[int, np.ndarray]] = {fid: {} for fid in ids}
    targets: dict[int, np.ndarray] = {}
    ybar_value: dict[int, Any] = {}
    for h in hs:
        if target == "log_var":
            tgt, y_all, ix = y_series[origins + h], y_series, origins
        elif target == "var":
            tgt, y_all, ix = values[origins + h], values, origins
        else:
            # Y_j = sum of RV over (j, j + h], j = 0..N - 1 - h (windowed sums, no cumulative differencing)
            y_all = np.lib.stride_tricks.sliding_window_view(values[1:], h).sum(axis=1)
            tgt = y_all[origins]
            ix = origins - h
            if ybar == "expanding" and (ix < 0).any():
                raise ValueError(f"ybar='expanding' with target 'total_var' needs origins >= the horizon {h}")
        targets[h] = tgt
        ybar_value[h] = (float(np.mean(y_all)) if ybar == "whole_sample"
                         else np.cumsum(y_all)[ix] / (ix + 1.0))
        for fid in ids:
            if target == "log_var":
                fc = roll.log_variance[fid][:, h - 1]
            elif target == "var":
                fc = roll.variance[fid][:, h - 1]
            else:
                fc = roll.total[fid][:, h - 1]
            forecasts[fid][h] = fc
            ok = np.isfinite(fc)
            if ok.any():
                try:
                    p = p_ratio(tgt[ok], fc[ok], ybar=ybar, y_all=y_all,
                                origins=None if ybar == "whole_sample" else ix[ok])
                except ValueError:
                    p = math.nan
            else:
                p = math.nan
            rows_model.append(fid)
            rows_h.append(h)
            rows_p.append(p)
            rows_n.append(int(ok.sum()))
            n_nan.append(int((~ok).sum()))
            by_row.append((roll.diagnostics["measure_by_model"][fid], "P"))

    labels = tuple(dict.fromkeys(lab for lab, _ in by_row)) + ("P",)
    rfsv = [m for m in models.values() if isinstance(m, RFSVForecaster)]
    if lookahead == "paper":
        h_source = "full_sample"
    elif rfsv:
        h_source = rfsv[0].params_provenance or "trailing"
    else:
        h_source = "none"
    diag: dict[str, Any] = {
        "origins": origins, "origin_dates": roll.origin_dates, "forecasts": forecasts, "targets": targets,
        "ybar_value": ybar_value, "ybar_lookahead": ybar == "whole_sample",
        "ybar_note": ("whole-sample mean of the target series: an evaluation normalizer that embeds look-ahead "
                      "(spec §6.7; kept for comparability with the paper)" if ybar == "whole_sample"
                      else "expanding mean of the target series observed by each origin"),
        "n_nan_by_row": tuple(n_nan), "nan_codes_by_model": roll.diagnostics["nan_codes_by_model"],
        "point_in_time_by_model": roll.diagnostics["point_in_time_by_model"], "refit_log": roll.refit_log,
        "refit_every_by_model": roll.diagnostics["refit_every_by_model"],
        "window_by_model": roll.diagnostics["window_by_model"], "measure_by_row": tuple(by_row),
        "target_units": _TARGET_UNITS[target], "rv_estimator": roll.diagnostics["rv_estimator"],
        "h_refresh_log": {fid: dict(sorted(r.log.items())) for fid, r in recorders.items()},
    }
    if paper_fit is not None:
        diag["paper_fit"] = paper_fit
    n_rows = len(rows_model)
    return BacktestTable(asset=(asset,) * n_rows, horizon=_ro(np.array(rows_h, dtype=np.int64)),
                         model_id=tuple(rows_model), target=(target,) * n_rows,
                         p=_ro(np.array(rows_p, dtype=np.float64)), n_origins=_ro(np.array(rows_n, dtype=np.int64)),
                         ybar=ybar, window=W, refit_every=k, K=rfsv[0].K if rfsv else None, H_source=h_source,
                         lookahead=lookahead, point_in_time=bool(roll.point_in_time and lookahead is None),
                         data=data, measures=MappingProxyType({"p": labels}), diagnostics=_freeze(diag))
