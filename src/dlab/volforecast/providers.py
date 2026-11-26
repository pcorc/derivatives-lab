"""Date-keyed P-forecast providers (the ``PForecastProvider`` protocol of VF12) [M].

Purpose
    A provider answers ``forecast(asof, horizon_sessions) -> ForecastResult``: the per-session variance path over
    the sessions after the last data session <= ``asof`` (``ForecastResult.origin``). Providers feed the VRP
    (``vrp``) and any caller of ``base.expected_total_variance`` (the TOTAL variance over (asof, expiry], HP-21).

    ``ConstantVarianceProvider``  a flat per-session variance v (a stub; origin = asof).
    ``ArrayProvider``             stored forecasts keyed by session date: per-session paths or cumulative totals
                                  (the CSV / SQL loaders are data-gated / application layer).
    ``ModelProvider``             point-in-time forecasts of a ``Forecaster`` on a dated series, with refits on
                                  absolute anchors (call-order invariant).

Equations
    ArrayProvider kind "per_session": row = (v_1 .. v_H); kind "total": row = (TV(1) .. TV(H)) non-decreasing,
        v_h = TV(h) - TV(h - 1), TV(0) = 0.
    ModelProvider (series index t of the last session <= asof; window W; refit cadence k):
        anchor a = W - 1 + floor((t - W + 1) / k) k            (the evaluator's first eligible origin, VF7)
        parameters at a = the forecaster's refit on [a - W + 1, a] (cached per anchor); the forecast at t uses
        them (``refit=False``) on the window [t - W + 1, t]. A refit at a that does not converge (the fresh
        forecaster returns code ``no_converged_fit``) falls back to the previous anchor a - k, recursively; NaN with
        ``no_converged_fit`` when no anchor <= a converged.

Point in time (contract §0.5 PIT rules, VF12)
    ModelProvider slices the series by construction (data <= t only, both for the anchor fit and the forecast
    window), maps stamps to sessions by ``base.session_dates`` (the UTC date), and is a pure function of
    (data <= t, t): each anchor is fitted on a fresh deep copy of the forecaster given at construction (the
    caller's object is never fitted or mutated), so the order of calls never changes a result.
    ``lookahead="full_sample"`` / ``"paper"`` refits once on the whole series at construction and labels every
    forecast ``point_in_time=False`` with that ``lookahead``. ArrayProvider's rows are external: the caller
    certifies them with ``point_in_time`` (default True).

Units
    Variances decimal^2 per session; totals decimal^2 (unannualized); asof / origins session dates
    (``numpy.datetime64[D]``).

Labels
    Every forecast is labelled ``"P-forecast:<model_id>"``: ``ConstantVarianceProvider`` and ``ArrayProvider`` use
    ``provider_id`` as the model_id; ``ModelProvider`` passes the forecaster's own label through.

Input policy
    ``asof`` is a session date (an intraday instant raises ValueError naming ``asof``); ``horizon_sessions`` an int
    >= 1 (and <= H for ArrayProvider), else ValueError naming it. No row / not enough data at or before asof raises
    naming ``asof``. Values, series and options are validated at construction (ValueError naming the argument).

Sources: Phase 6 interface contract §0.3 VF7, VF12, §0.5, §6.2, §6.3; SPEC_heston_pq_box_rates §5, §6 A7
    (PForecastProvider; superseded signature, VF12); specs/COMPONENT_CATALOG.md HP.C11 (protocol); ERRATA HP-21
    (TOTAL variance over the horizon). Tag [M].

Limitations
    * ModelProvider keeps one fitted forecaster copy per anchor used (memory grows with the anchors queried) and
      assumes the protocol semantics: a ``refit=False`` call does not change the fitted parameters. A forecaster
      passed in an already-fitted state carries that state into every anchor copy (pass an unfitted one).
    * ModelProvider windows are integers (no expanding window); the stale-origin bridge (VF12) is done by
      ``expected_total_variance``, not here.
    * ArrayProvider refuses NaN values (clean or drop rows before loading).
"""
from __future__ import annotations

import copy
import dataclasses
import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from .base import LOOKAHEAD_MODES, ForecastInput, ForecastResult, session_date, session_dates

__all__ = ["ARRAY_KINDS", "ConstantVarianceProvider", "ArrayProvider", "ModelProvider"]

#: ArrayProvider value kinds
ARRAY_KINDS: tuple[str, ...] = ("per_session", "total")
_PREFIX = "P-forecast:"


def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _id(x: Any, name: str) -> str:
    if not isinstance(x, str) or not x or any(c.isspace() for c in x):
        raise ValueError(f"{name} must be a non-empty str without whitespace (it is the model_id of the label "
                         f"'P-forecast:<id>'), got {_short(x)}")
    return x


def _code_of(diag: Any) -> str | None:
    """The reason code of a forecast's diagnostics: a non-empty str, or the first one of a tuple of codes."""
    c = diag.get("code") if hasattr(diag, "get") else None
    if isinstance(c, tuple):
        c = next((e for e in c if isinstance(e, str) and e), None)
    return c if isinstance(c, str) and c else None


def _horizon(n: Any) -> int:
    if _is_bool(n) or not isinstance(n, (int, np.integer)) or int(n) < 1:
        raise ValueError(f"horizon_sessions must be an int >= 1, got {_short(n)}")
    return int(n)


def _int_arg(x: Any, name: str, *, lower: int) -> int:
    if _is_bool(x) or not isinstance(x, (int, np.integer)) or int(x) < lower:
        raise ValueError(f"{name} must be an int >= {lower}, got {_short(x)}")
    return int(x)


# --------------------------------------------------------------------------------------------- #
# ConstantVarianceProvider
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class ConstantVarianceProvider:
    """A flat per-session variance ``var_per_session`` (decimal^2 per session) at every horizon; the origin is
    the asof session itself (no data, so never stale). A frozen value type (eq by value). Label
    ``"P-forecast:<provider_id>"`` (default ``"P-forecast:constant"``)."""

    var_per_session: float
    provider_id: str = "constant"

    def __post_init__(self) -> None:
        v = self.var_per_session
        if _is_bool(v) or not isinstance(v, (int, float, np.integer, np.floating)) or not math.isfinite(float(v)) \
                or float(v) < 0.0:
            raise ValueError(f"var_per_session must be a finite real >= 0 (decimal^2 per session), got {_short(v)}")
        object.__setattr__(self, "var_per_session", float(v))
        _id(self.provider_id, "provider_id")

    def forecast(self, asof: Any, horizon_sessions: Any) -> ForecastResult:
        """Flat path v_h = ``var_per_session``, h = 1..``horizon_sessions``, from the asof session."""
        a = session_date(asof, "asof")
        H = _horizon(horizon_sessions)
        return ForecastResult(origin=a, horizons=np.arange(1, H + 1), variance=np.full(H, self.var_per_session),
                              method="provider", model_id=self.provider_id, measure=_PREFIX + self.provider_id,
                              n_obs=0, point_in_time=True, lookahead=None,
                              params={"var_per_session": self.var_per_session},
                              diagnostics={"provider_id": self.provider_id})


# --------------------------------------------------------------------------------------------- #
# ArrayProvider
# --------------------------------------------------------------------------------------------- #
class ArrayProvider:
    """Stored forecasts keyed by session date (one row per data session; the row date is the forecast origin).

    ``asof_dates`` (n_rows,) dates or instants (mapped to session dates, strictly increasing; ValueError naming
    ``asof_dates``); ``values`` (n_rows, H) finite and >= 0: per-session paths v_1..v_H (``kind="per_session"``)
    or cumulative totals TV(1)..TV(H), non-decreasing (``kind="total"``). ``provider_id`` (required) is the
    model_id of the label. ``point_in_time``: the caller certifies that each row used data <= its date.

    ``forecast(asof, n)``: the latest row with row date <= asof is the origin (VF12; it may lie before asof, the
    gap is bridged by ``expected_total_variance``); no such row raises naming ``asof``; n > H raises naming
    ``horizon_sessions``.
    """

    def __init__(self, asof_dates: Any, values: Any, *, kind: str = "per_session", provider_id: str,
                 point_in_time: bool = True):
        if not isinstance(kind, str) or kind not in ARRAY_KINDS:
            raise ValueError(f"kind must be one of {ARRAY_KINDS}, got {_short(kind)}")
        self.provider_id = _id(provider_id, "provider_id")
        if not _is_bool(point_in_time):
            raise ValueError(f"point_in_time must be a bool, got {_short(point_in_time)}")
        dates = session_dates(asof_dates, "asof_dates")
        if values is None or _is_bool(values):
            raise ValueError(f"values must be a 2-D array (rows x horizons), got {_short(values)}")
        raw = np.asarray(values)
        if raw.dtype.kind not in "iuf":
            raise ValueError(f"values must hold real numbers, got dtype {raw.dtype}")
        vals = np.array(raw, dtype=np.float64, copy=True)
        if vals.ndim != 2 or vals.shape[1] == 0:
            raise ValueError(f"values must be 2-D (rows x horizons), got shape {vals.shape}")
        if vals.shape[0] != dates.size:
            raise ValueError(f"values must hold one row per asof date ({dates.size}), got {vals.shape[0]}")
        if not np.isfinite(vals).all():
            raise ValueError("values must be finite (NaN and +/-inf refused; clean or drop rows before loading)")
        if (vals < 0.0).any():
            raise ValueError("values must be >= 0 (variances / total variances)")
        if kind == "total":
            path = np.diff(vals, axis=1, prepend=0.0)
            if (path < 0.0).any():
                i = int(np.flatnonzero((path < 0.0).any(axis=1))[0])
                raise ValueError(f"values of kind 'total' must be cumulative totals TV(1)..TV(H), non-decreasing; "
                                 f"row {i} decreases")
        else:
            path = vals
        for a in (dates, vals, path):
            a.setflags(write=False)
        self.asof_dates = dates
        self.values = vals
        self.kind = kind
        self.point_in_time = bool(point_in_time)
        self._path = path

    @property
    def horizon(self) -> int:
        """H, the number of sessions stored per row."""
        return int(self.values.shape[1])

    def forecast(self, asof: Any, horizon_sessions: Any) -> ForecastResult:
        a = session_date(asof, "asof")
        n = _horizon(horizon_sessions)
        i = int(np.searchsorted(self.asof_dates, a, side="right")) - 1
        if i < 0:
            raise ValueError(f"asof {a}: no row of provider {self.provider_id!r} on or before it (first row "
                             f"{self.asof_dates[0]})")
        if n > self.horizon:
            raise ValueError(f"horizon_sessions {n} exceeds the H = {self.horizon} sessions stored by provider "
                             f"{self.provider_id!r}")
        total = self.values[i, :n] if self.kind == "total" else None
        return ForecastResult(origin=self.asof_dates[i], horizons=np.arange(1, n + 1), variance=self._path[i, :n],
                              total_variance=total, method="provider", model_id=self.provider_id,
                              measure=_PREFIX + self.provider_id, n_obs=0, point_in_time=self.point_in_time,
                              lookahead=None, params={},
                              diagnostics={"provider_id": self.provider_id, "row": i, "kind": self.kind})


# --------------------------------------------------------------------------------------------- #
# ModelProvider
# --------------------------------------------------------------------------------------------- #
def _series(x: Any, name: str, rv: bool) -> tuple[np.ndarray, np.ndarray, str, str | None]:
    from ..data.schemas import PriceSeries, ReturnSeries, RVSeries
    want = RVSeries if rv else ReturnSeries
    if not isinstance(x, want):
        if isinstance(x, (PriceSeries, ReturnSeries, RVSeries)):
            raise ValueError(f"{name} must be a{'n RVSeries' if rv else ' ReturnSeries'}, got a {type(x).__name__}")
        raise ValueError(f"{name} must be a dated {want.__name__} (ModelProvider maps asof to the last data session "
                         f"<= asof, so the series needs dates), got {_short(x)}")
    vals = np.array(x.values, dtype=np.float64, copy=True)
    vals.setflags(write=False)
    return vals, session_dates(x.dates, name), x.measure, getattr(x, "estimator", None)


class ModelProvider:
    """Point-in-time forecasts of a ``Forecaster`` on a dated series (module docstring for the anchor rule).

    ``forecaster``: a ``Forecaster`` (``forecaster_id``, ``forecast(window, horizon, *, refit)``), deep-copied at
    construction (the caller's object is never fitted). ``returns`` (``ReturnSeries``) and / or ``rv``
    (``RVSeries``), dated (identical session dates when both are given); their labels travel in the window (a
    forecaster refuses non-P data itself, VF7). ``window`` W (int >= 1), ``refit_every`` k (int >= 1),
    ``provider_id`` (default the forecaster's id), ``lookahead`` None | ``"full_sample"`` | ``"paper"``.

    ``forecast(asof, n)``: t = index of the last session <= asof (t < W - 1 or no session raises naming
    ``asof``; an intraday asof raises); returns the forecaster's ``ForecastResult`` at t (origin = that session)
    with ``diagnostics["provider"]`` = {provider_id, origin_index, anchor, window_start, anchor_fallback}.
    """

    def __init__(self, forecaster: Any, *, returns: Any = None, rv: Any = None, window: Any = 1000,
                 refit_every: Any = 20, provider_id: Any = None, lookahead: Any = None):
        fid = getattr(forecaster, "forecaster_id", None)
        if not isinstance(fid, str) or not fid or not callable(getattr(forecaster, "forecast", None)):
            raise ValueError(f"forecaster must implement Forecaster (a non-empty str forecaster_id and "
                             f"forecast(window, horizon, *, refit)), got {_short(forecaster)}")
        if isinstance(window, str) or _is_bool(window) or not isinstance(window, (int, np.integer)) or window < 1:
            raise ValueError(f"window must be an int >= 1 (ModelProvider anchors are defined on a rolling window), "
                             f"got {_short(window)}")
        self.window = int(window)
        self.refit_every = _int_arg(refit_every, "refit_every", lower=1)
        if lookahead is not None and (not isinstance(lookahead, str) or lookahead not in LOOKAHEAD_MODES):
            raise ValueError(f"lookahead must be one of {LOOKAHEAD_MODES}, got {_short(lookahead)}")
        self.lookahead = lookahead
        self.provider_id = _id(fid if provider_id is None else provider_id, "provider_id")
        if returns is None and rv is None:
            raise ValueError("returns: ModelProvider needs a dated returns series (ReturnSeries) and / or rv "
                             "(RVSeries)")
        r = rd = rlab = v = vd = vlab = est = None
        if returns is not None:
            r, rd, rlab, _ = _series(returns, "returns", rv=False)
        if rv is not None:
            v, vd, vlab, est = _series(rv, "rv", rv=True)
        if r is not None and v is not None and not np.array_equal(rd, vd):
            raise ValueError("rv must have the session dates of returns (identical dates when both are given)")
        self.dates = rd if rd is not None else vd
        self._returns, self._rv = r, v
        self._labels = (rlab, vlab, est)
        self.forecaster_id = fid
        self._proto = copy.deepcopy(forecaster)
        self._models: dict[int, Any] = {}
        self._fallback: dict[int, int | None] = {}
        self._full: Any = None
        if lookahead is not None:
            n = int(self.dates.size)
            model = copy.deepcopy(self._proto)
            self._run(model, self._input(0, n - 1), 1, True, n - 1, "full-sample refit")
            self._full = model

    def _input(self, start: int, t: int) -> ForecastInput:
        rlab, vlab, est = self._labels
        sl = slice(start, t + 1)
        return ForecastInput(origin_index=t, dates=self.dates[sl],
                             returns=None if self._returns is None else self._returns[sl],
                             rv=None if self._rv is None else self._rv[sl], rv_estimator=est,
                             returns_measure=rlab, rv_measure=vlab)

    def _run(self, model: Any, win: ForecastInput, H: int, refit: bool, t: int, what: str) -> ForecastResult:
        try:
            fr = model.forecast(win, H, refit=refit)
        except Exception as exc:
            exc.add_note(f"volforecast.providers.ModelProvider {self.provider_id!r}: forecaster "
                         f"{self.forecaster_id!r} raised in the {what} at origin index {t} ({self.dates[t]})")
            raise
        if not isinstance(fr, ForecastResult):
            raise ValueError(f"forecaster {self.forecaster_id!r} must return a ForecastResult, got "
                             f"{type(fr).__name__}")
        return fr

    def _fit(self, a: int) -> tuple[Any, bool]:
        model = copy.deepcopy(self._proto)
        fr = self._run(model, self._input(a - self.window + 1, a), 1, True, a, f"anchor refit at {a}")
        return model, _code_of(fr.diagnostics) != "no_converged_fit"

    def _model(self, a: int) -> Any:
        if a in self._models:
            return self._models[a]
        first = self.window - 1
        pending: list[int] = []
        b = a
        while True:
            if b in self._models:
                model, used = self._models[b], self._fallback[b]
                break
            m, ok = self._fit(b)
            if ok:
                model, used = m, b
                self._models[b], self._fallback[b] = m, b
                break
            if b - self.refit_every < first:
                model, used = m, None                   # no converged anchor <= a: the unfitted copy (NaN)
                self._models[b], self._fallback[b] = m, None
                break
            pending.append(b)
            b -= self.refit_every
        for c in pending:
            self._models[c], self._fallback[c] = model, used
        return self._models[a]

    def forecast(self, asof: Any, horizon_sessions: Any) -> ForecastResult:
        a_date = session_date(asof, "asof")
        n = _horizon(horizon_sessions)
        t = int(np.searchsorted(self.dates, a_date, side="right")) - 1
        W, k = self.window, self.refit_every
        if t < 0:
            raise ValueError(f"asof {a_date} is before the first data session {self.dates[0]} of provider "
                             f"{self.provider_id!r}")
        if t < W - 1:
            raise ValueError(f"asof {a_date}: provider {self.provider_id!r} needs window = {W} sessions of data on or "
                             f"before asof, has {t + 1}")
        if self.lookahead is not None:
            model, anchor, used = self._full, None, None
        else:
            anchor = W - 1 + ((t - W + 1) // k) * k
            model = self._model(anchor)
            used = self._fallback[anchor]
        fr = self._run(model, self._input(t - W + 1, t), n, False, t, "forecast")
        if fr.horizon < n:
            raise ValueError(f"forecaster {self.forecaster_id!r} returned {fr.horizon} horizons, {n} requested")
        if fr.origin != self.dates[t]:
            raise ValueError(f"forecaster {self.forecaster_id!r}: forecast origin {fr.origin} differs from the window "
                             f"origin {self.dates[t]}")
        diag = dict(fr.diagnostics) if isinstance(fr.diagnostics, Mapping) else {}
        diag["provider"] = {"provider_id": self.provider_id, "origin_index": t, "anchor": anchor,
                            "anchor_used": used, "anchor_fallback": anchor is not None and used != anchor,
                            "window_start": t - W + 1}
        change: dict[str, Any] = {"diagnostics": diag}
        if self.lookahead is not None:
            change.update(point_in_time=False, lookahead=self.lookahead)
        return dataclasses.replace(fr, **change)
