"""The forecast schema of ``dlab.volforecast``: result types, protocols, session helpers, unit constants [M].

Purpose
    One schema for every P-measure variance forecaster in dlab (Phase 6 contract VF1): the GARCH family and EWMA
    (``garch``, ``ewma``), the evaluator (``evaluation``), the bridge and VRP (``bridge``, ``vrp``), the
    providers (``providers``) and the roughvol forecasters, which plug in through the same types (RF1).

    ``ForecastResult``     a forecast of the per-session variance path E_t sigma^2_{t+h}, h = 1..H, from origin t,
                           with its cumulative total variance and the label ``"P-forecast:<model_id>"``.
    ``FitResult``          a fitted volatility model (QMLE or fixed-parameter), label ``"P"``.
    ``FilterResult``       a filtered in-sample variance path at given parameters, label ``"P"``.
    ``ForecastInput``      what a ``Forecaster`` may see at one origin: read-only slices that END at the origin.
    ``VolModel``           protocol of the model objects (``garch.GarchModel``, ``ewma.EWMAModel``; spec §5.3).
    ``Forecaster``         protocol of the evaluator's forecasters (``forecast(window, horizon, *, refit)``).
    ``PForecastProvider``  protocol of the date-keyed providers (``forecast(asof, horizon_sessions)``; VF12).
    ``session_date`` / ``session_dates``             the single instant -> session rule (VF12).
    ``expected_total_variance`` / ``provider_total_variance``
                           the TOTAL forecast variance over the sessions in (asof, expiry] (ERRATA HP-21),
                           with the stale-origin bridge (VF12).

Equations
    total_variance[h-1] = TV(h) = sum_{j=1}^{h} variance[j-1]               (cumulative, decimal^2)
    total_at(n)         = TV(n), total_at(0) = 0
    annualized_vol      = sqrt(A * variance)                                (display only; NaN where variance < 0)
    n                   = busdays_between(asof, expiry, holidays, weekmask, inclusive="end")
    g                   = busdays_between(origin, asof, holidays, weekmask, inclusive="end")  (0 for an int origin)
    TV(asof, expiry)    = total_at(g + n) - total_at(g)                     (one provider forecast of horizon g + n)

Units
    Returns are decimal log returns. Variances are decimal^2 PER SESSION, unannualized; a total variance is the
    sum over sessions (decimal^2). ``annualization`` A (default ``ANNUALIZATION_DEFAULT`` =
    ``dlab.core.daycount.SESSIONS_PER_YEAR``) is used for display only (``annualized_vol``). ``PCT_SCALE``
    converts decimal returns to the x100 scale of the [stats] oracle tests and of ``bic_pct``; ``VOL_POINTS``
    converts a decimal vol to vol points (VRP display). These three are the only unit constants of the package
    (VF2; the hygiene scan bans the literals elsewhere).

Session rule (VF12)
    ``asof`` / ``expiry`` are session dates (EOD close). ``session_date`` accepts a date, or an instant at
    00:00 UTC, and raises ValueError naming the argument for an instant with a non-zero UTC time of day (partial
    sessions are not modelled); ``allow_instant=True`` maps an instant to its UTC calendar date instead (e.g. a
    chain snapshot's as-of instant). ``session_dates`` maps every stamp of a series to its UTC calendar date
    (``dates.astype("datetime64[D]")``) and refuses a result that is not strictly increasing (two stamps on one
    UTC date). Selection is always ``session <= asof``, so a return stamped 2026-11-24T21:00Z belongs to the
    2026-11-24 session.

    A provider's ``ForecastResult.origin`` is the last data session <= asof it actually used, and its horizons
    count sessions after that origin; it may lie before asof (a holiday missing from the list, a missing row, the
    asof close not yet loaded). ``expected_total_variance`` measures the gap g; g = 0 is the fresh case;
    0 < g <= ``max_stale_sessions`` (default 3) asks for horizon g + n and returns
    total_at(g + n) - total_at(g) flagged ``stale_origin``; a larger gap raises ValueError naming ``asof``.
    Friday data with a Monday asof gives g = 1: Monday's own session is forecast, then the n sessions after it.

Validation (contract §0.2 D-inf, §0.5)
    Every constructor validates its fields and raises ValueError naming the field: +/-inf anywhere raises; bools
    are refused where a number is required; arrays are 1-D read-only copies; mappings are read-only
    ``MappingProxyType`` copies (nested too); scalars are Python floats / ints / bools. ``ForecastResult`` cells
    may be NaN only when ``diagnostics["code"]`` names the reason (VF7 (a), (b)); a negative variance cell is
    kept (the evaluator turns f <= 0 into NaN with code ``nonpositive_forecast``, VF7 (d)) and displays as NaN.
    ``measure`` must equal ``"P-forecast:" + model_id`` (VF14); ``point_in_time`` is True only with
    ``lookahead=None`` (PIT rule 4). Result types use identity equality (``eq=False``).

    Result types and the helpers are outside R1 (they return result objects and Python scalars); the optional
    ``provider_total_variance`` follows R1 over ``sessions`` (an int gives a float, a 1-D sequence an array).

Sources: Phase 6 interface contract §0.2, §0.3 VF1, VF2, VF6, VF7, VF12, VF14, §0.5, §5.1, §5.4;
    SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST Track V §3.9, §5.3 (VolModel, FitResult, ForecastResult);
    SPEC_heston_pq_box_rates §5, §6 A7 (PForecastProvider, superseded by VF12); IMPLEMENTATION_PLAN.md §1.5,
    §2.4 (ForecastResult), §4 Phase 6 (forecast target = total variance over (t, t + H]); specs/COMPONENT_CATALOG.md
    GV.C17, HP.C11 (protocol); docs/conventions.md §1 (total variance), §4 (measure labels), §7 (point in time);
    ERRATA HP-21 (the provider returns the TOTAL variance over the horizon), GV-15 (sessions vs calendar time).

Limitations
    * The session rule maps a stamp to its UTC calendar date. A close reported on the next UTC date (e.g. an
      Asia-Pacific close stamped late) must be passed date-only by the caller.
    * The stale-origin bridge assumes the provider's horizons count sessions under the same holiday list and
      weekmask as the caller's; ``expected_total_variance`` cannot detect a provider on another calendar.
    * Validation runs at construction. ``dataclasses.replace`` re-validates; the frozen dataclasses refuse
      attribute assignment, but the objects are not picklable (``MappingProxyType`` fields).
    * ``VolModel``, ``Forecaster`` and ``PForecastProvider`` are ``runtime_checkable``: ``isinstance`` checks that
      the members exist, not their signatures.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, runtime_checkable

import numpy as np

from .._util.rng import DEFAULT_SEED
from ..core.daycount import SESSIONS_PER_YEAR, busdays_between, to_datetime64
from ..core.result import validate_measure
from ..core.snapshot import EMPTY
from ..data.schemas import PriceSeries, ReturnSeries, RVSeries

__all__ = [
    "ANNUALIZATION_DEFAULT", "PCT_SCALE", "VOL_POINTS", "FORECAST_METHODS", "LOOKAHEAD_MODES", "COV_TYPES",
    "ForecastResult", "FitResult", "FilterResult", "ForecastInput",
    "VolModel", "Forecaster", "PForecastProvider",
    "session_date", "session_dates", "expected_total_variance", "provider_total_variance",
]

#: sessions per year A for DISPLAY annualization only (``dlab.core.daycount.SESSIONS_PER_YEAR``; VF2)
ANNUALIZATION_DEFAULT = SESSIONS_PER_YEAR
#: x100 return scale of the [stats] oracle tests and of ``bic_pct`` only (VF2, ERRATA GV-10)
PCT_SCALE = 100.0
#: vol points per unit of decimal vol (VRP display; VF13)
VOL_POINTS = 100.0
#: ``ForecastResult.method`` vocabulary (contract §5.1)
FORECAST_METHODS: tuple[str, ...] = ("analytic", "simulation", "kernel", "provider", "regression")
#: ``lookahead`` vocabulary (VF7; None = point in time)
LOOKAHEAD_MODES: tuple[str | None, ...] = (None, "paper", "full_sample")
#: ``FitResult.cov_type`` vocabulary: robust (Bollerslev-Wooldridge, the default), nonrobust, none (fixed params)
COV_TYPES: tuple[str, ...] = ("robust", "nonrobust", "none")

_FORECAST_LABEL = "P-forecast:"
#: relative tolerance of a given ``total_variance`` against cumsum(variance) (contract §5.1)
_TOTAL_RTOL = 1e-12

_FORECAST_UNITS: Mapping[str, str] = MappingProxyType({
    "origin": "session date (numpy datetime64[D], the UTC date of the last observation used; VF12) or an int "
              "series index; horizons count sessions after it",
    "horizons": "sessions after the origin (1..H)",
    "variance": "decimal^2 per session (E_t sigma^2_{t+h}, unannualized)",
    "total_variance": "decimal^2 (cumulative sum of variance over the sessions (t, t + h], unannualized)",
    "log_variance": "log of decimal^2 per session (E_t log sigma^2_{t+h}; log-space forecasters)",
    "annualization": "sessions per year A (display only)",
    "annualized_vol": "decimal per sqrt(year of A sessions): sqrt(A * variance) (display only)",
    "n_obs": "observations used by the forecaster (count)",
    "params": "natural decimal units per parameter (omega decimal^2 per session; mu decimal per session; "
              "alpha, gamma, beta, lam dimensionless; nu degrees of freedom; see the model's docstring)",
    "stderr": "decimal^2 per session (Monte Carlo standard error of variance)",
})

_PARAM_UNITS = ("natural decimal units (mu decimal per session; omega decimal^2 per session; alpha[i], gamma[i], "
                "beta[j], lam dimensionless; nu degrees of freedom)")

_FIT_UNITS: Mapping[str, str] = MappingProxyType({
    "params": _PARAM_UNITS,
    "se": "standard errors in the units of params (cov_type)",
    "se_nonrobust": "standard errors in the units of params (inverse observed information)",
    "se_robust": "standard errors in the units of params (Bollerslev-Wooldridge sandwich)",
    "loglik": "log-likelihood on decimal returns (nats)",
    "aic": "Akaike information criterion on decimal returns (-2 loglik + 2k)",
    "bic": "Bayesian information criterion on decimal returns (-2 loglik + k ln nobs)",
    "nobs": "observations in the fit (count)",
    "k": "estimated parameters (count)",
    "sigma2": "decimal^2 per session (in-sample filtered conditional variance sigma^2_t, t = 1..nobs)",
    "std_resid": "dimensionless (eps_t / sigma_t)",
    "sigma2_next": "decimal^2 per session (one-step forecast sigma^2_{t+1} at the origin)",
    "persistence": "dimensionless (alpha + kappa_minus gamma + beta; ERRATA GV-07)",
    "unconditional_variance": "decimal^2 per session (omega / (1 - persistence); NaN if persistence >= 1)",
    "half_life": "sessions (ln 0.5 / ln persistence)",
    "kappa_minus": "dimensionless (E[z^2 1(z < 0)] of the standardized innovation; ERRATA GV-07)",
    "scale": "decimal per session (RMS of the training sample used to scale the QMLE)",
    "backcast": "decimal^2 per session (pre-sample variance; VF3)",
    "origin": "session date (numpy datetime64[D]) or an int series index of the last observation",
})

_FILTER_UNITS: Mapping[str, str] = MappingProxyType({
    "sigma2": "decimal^2 per session (filtered conditional variance sigma^2_t, t = 1..n)",
    "sigma2_next": "decimal^2 per session (one-step variance sigma^2_{n+1} after the last observation)",
    "std_resid": "dimensionless (eps_t / sigma_t)",
    "loglik": "log-likelihood on decimal returns (nats)",
    "backcast": "decimal^2 per session (pre-sample variance; VF3)",
    "params": _PARAM_UNITS,
    "origin": "session date (numpy datetime64[D]) or an int series index of the last observation",
})


# --------------------------------------------------------------------------------------------- #
# validation helpers (private)
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _real(x: Any, name: str, *, allow_nan: bool = True, lower: float | None = None,
          strict: bool = False) -> float:
    """A real scalar as a Python float: bools, None, strings and arrays refused; +/-inf raises (D-inf)."""
    if isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype.kind in "iuf":
        x = x[()]
    if x is None or _is_bool(x) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if math.isinf(v):
        raise ValueError(f"{name} must not be +/-inf (contract §0.2 D-inf), got {v!r}")
    if math.isnan(v):
        if not allow_nan:
            raise ValueError(f"{name} must not be NaN")
        return v
    if lower is not None and (v < lower or (strict and v == lower)):
        raise ValueError(f"{name} must be {'>' if strict else '>='} {lower}, got {v!r}")
    return v


def _int(x: Any, name: str, *, lower: int = 0) -> int:
    """A Python int >= lower (numpy integers accepted; bools and floats refused)."""
    if _is_bool(x) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an int >= {lower}, got {_short(x)}")
    v = int(x)
    if v < lower:
        raise ValueError(f"{name} must be an int >= {lower}, got {v}")
    return v


def _flag(x: Any, name: str) -> bool:
    if not _is_bool(x):
        raise ValueError(f"{name} must be a bool, got {_short(x)}")
    return bool(x)


def _model_id(x: Any, name: str = "model_id") -> str:
    if not isinstance(x, str) or not x or any(c.isspace() for c in x):
        raise ValueError(f"{name} must be a non-empty str without whitespace (it is the suffix of the label "
                         f"'P-forecast:<model_id>', contract VF14), got {_short(x)}")
    return x


def _lookahead(x: Any) -> str | None:
    if x is None:
        return None
    if isinstance(x, str) and x in LOOKAHEAD_MODES:
        return x
    raise ValueError(f"lookahead must be one of {LOOKAHEAD_MODES} (contract VF7), got {_short(x)}")


def _point_in_time(x: Any, lookahead: str | None) -> bool:
    pit = _flag(x, "point_in_time")
    if pit and lookahead is not None:
        raise ValueError(f"point_in_time must be False when lookahead is {lookahead!r} (PIT rule 4: point in "
                         "time only with lookahead=None, contract §0.5, VF7)")
    return pit


def _p_label(x: Any, name: str) -> str:
    if x != "P":
        raise ValueError(f"{name} must be 'P' (fits and filters are P-measure results; contract §0.5, VF14), "
                         f"got {_short(x)}")
    return "P"


def _vector(x: Any, name: str, *, size: int | None = None, size_name: str | None = None,
            allow_nan: bool = False, nonneg: bool = False, allow_empty: bool = False) -> np.ndarray:
    """A 1-D float64 read-only copy; bools, strings, objects, +/-inf (always) and NaN (unless allowed) refused."""
    if x is None:
        raise ValueError(f"{name} must be a 1-D array of real numbers, got None")
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D array of real numbers, got {_short(x)}") from None
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must hold real numbers, not bools")
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must hold real numbers, got dtype {raw.dtype}: {_short(x)}")
    a = np.array(raw, dtype=np.float64, copy=True)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if size is not None and a.size != size:
        what = f"{size_name} = {size}" if size_name else str(size)
        raise ValueError(f"{name} must have length {what}, got {a.size}")
    if a.size == 0 and not allow_empty:
        raise ValueError(f"{name} must not be empty")
    inf = np.isinf(a)
    if inf.any():
        raise ValueError(f"{name} must not contain +/-inf (contract §0.2 D-inf); first at index "
                         f"{int(np.flatnonzero(inf)[0])}")
    nan = np.isnan(a)
    if nan.any() and not allow_nan:
        raise ValueError(f"{name} must not contain NaN; first at index {int(np.flatnonzero(nan)[0])}")
    if nonneg:
        neg = ~nan & (a < 0.0)
        if neg.any():
            i = int(np.flatnonzero(neg)[0])
            raise ValueError(f"{name} must be >= 0; index {i} is {a[i]!r}")
    a.setflags(write=False)
    return a


def _float_map(m: Any, name: str, *, allow_nan: bool, nonneg: bool = False,
               keys: Mapping[str, Any] | None = None) -> Mapping[str, float]:
    """A read-only str -> float copy; keys must be non-empty str (and name entries of ``keys`` if given)."""
    if not isinstance(m, Mapping):
        raise ValueError(f"{name} must be a mapping str -> float, got {_short(m)}")
    out: dict[str, float] = {}
    for k, v in m.items():
        if not isinstance(k, str) or not k:
            raise ValueError(f"{name} keys must be non-empty str, got {k!r}")
        if keys is not None and k not in keys:
            raise ValueError(f"{name}[{k!r}] names no parameter of params {tuple(keys)}")
        out[k] = _real(v, f"{name}[{k!r}]", allow_nan=allow_nan, lower=0.0 if nonneg else None)
    return MappingProxyType(out)


def _freeze(x: Any) -> Any:
    """Read-only deep copy of a diagnostics tree: mappings -> MappingProxyType, lists / tuples -> tuples,
    sets -> frozensets, ndarrays -> read-only copies; everything else as is."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, (set, frozenset)):
        return frozenset(x)
    if isinstance(x, np.ndarray):
        a = x.copy()
        a.setflags(write=False)
        return a
    return x


def _diagnostics(d: Any, name: str = "diagnostics") -> Mapping[str, Any]:
    if not isinstance(d, Mapping):
        raise ValueError(f"{name} must be a mapping with str keys, got {_short(d)}")
    for k in d:
        if not isinstance(k, str):
            raise ValueError(f"{name} keys must be str, got {k!r}")
    return _freeze(d)


def _units(given: Any, defaults: Mapping[str, str]) -> Mapping[str, str]:
    """The default unit texts updated by ``given`` (a mapping str -> non-empty str)."""
    if not isinstance(given, Mapping):
        raise ValueError(f"units must be a mapping str -> str, got {_short(given)}")
    out = dict(defaults)
    for k, v in given.items():
        if not isinstance(k, str) or not isinstance(v, str) or not v:
            raise ValueError(f"units[{k!r}] must be a non-empty str, got {_short(v)}")
        out[k] = v
    return MappingProxyType(out)


def _code_of(diag: Mapping[str, Any]) -> str | None:
    """The reason code of a diagnostics mapping: a non-empty str, or the first one of a tuple of codes."""
    c = diag.get("code")
    if isinstance(c, str):
        return c or None
    if isinstance(c, tuple):
        for e in c:
            if isinstance(e, str) and e:
                return e
    return None


def _single_datetime(x: Any, name: str) -> np.datetime64:
    """One date / instant as a non-NaT ``datetime64[us]`` (lists and arrays of size != 1 refused)."""
    if isinstance(x, (list, tuple)) or (isinstance(x, np.ndarray) and x.ndim != 0):
        raise ValueError(f"{name} must be a single date, got {_short(x)}")
    v = to_datetime64(x, name)
    if isinstance(v, np.ndarray):
        raise ValueError(f"{name} must be a single date, got {_short(x)}")
    if np.isnat(v):
        raise ValueError(f"{name} must not be NaT")
    return v


def _origin(x: Any, name: str = "origin") -> Any:
    """A session date (any date / instant -> its UTC date, VF12) or a non-negative int series index."""
    if _is_bool(x):
        raise ValueError(f"{name} must be a session date or an int index >= 0, got {x!r}")
    if isinstance(x, (int, np.integer)):
        if x < 0:
            raise ValueError(f"{name} must be a session date or an int index >= 0, got {int(x)}")
        return int(x)
    if x is None:
        raise ValueError(f"{name} must be a session date or an int index >= 0, got None")
    return _single_datetime(x, name).astype("datetime64[D]")


def _horizons(x: Any, H: int) -> np.ndarray:
    """``horizons`` must be exactly the integers 1..H (H = len(variance)); integral floats accepted."""
    def err() -> ValueError:                            # built on failure only (an array repr is costly)
        return ValueError(f"horizons must be exactly the integers 1..{H} (H = len(variance)), got {_short(x)}")

    if x is None:
        raise err()
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise err() from None
    if raw.dtype.kind not in "iuf" or raw.ndim != 1 or raw.size != H:
        raise err()
    if raw.dtype.kind == "f" and not (np.isfinite(raw).all() and (raw == np.round(raw)).all()):
        raise err()
    h = raw.astype(np.int64)
    if not np.array_equal(h, np.arange(1, H + 1, dtype=np.int64)):
        raise err()
    h = h.copy()
    h.setflags(write=False)
    return h


# --------------------------------------------------------------------------------------------- #
# result types
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class ForecastResult:
    """Forecast of the per-session variance path E_t sigma^2_{t+h}, h = 1..H, made at ``origin`` (contract §5.1).

    Fields
        origin          session date (``datetime64[D]``; any date or instant maps to its UTC date, VF12) of the
                        last observation used, or an int series index; horizons count sessions after it.
        horizons        int (H,), exactly 1..H.
        variance        (H,) E_t sigma^2_{t+h}, decimal^2 per session. NaN cells only with
                        ``diagnostics["code"]``; negative cells are kept (the evaluator flags them, VF7 (d)).
        total_variance  (H,) cumulative sum of ``variance`` (decimal^2). None -> computed; a given array must
                        equal cumsum(variance) within rtol 1e-12 (of the cumulative absolute variance) and have
                        NaN exactly where the cumsum has.
        log_variance    (H,) E_t log sigma^2_{t+h} for log-space forecasters (VF6), else None.
        annualization   A, sessions per year for display (default ``ANNUALIZATION_DEFAULT``); float > 0.
        method          one of ``FORECAST_METHODS``.
        model_id        non-empty, whitespace-free id; ``measure`` must equal ``"P-forecast:" + model_id``.
        n_obs           observations used (int >= 0).
        point_in_time   True only if ``lookahead`` is None and the forecast used data <= origin only.
        lookahead       one of ``LOOKAHEAD_MODES``.
        params          parameter snapshot, str -> float (NaN values only with a code).
        stderr          (H,) Monte Carlo standard errors, ``method="simulation"`` only (which also requires
                        ``diagnostics["seed"]``, R3).
        units, diagnostics   read-only mappings; ``units`` is merged over the default unit texts.

    ``annualized_vol`` = sqrt(A * variance) (display; NaN where variance < 0 or NaN, without a warning);
    ``total_at(n)`` = TV(n) for n in 0..H (TV(0) = 0.0); ``horizon`` = H.
    """

    origin: Any
    horizons: np.ndarray
    variance: np.ndarray
    total_variance: np.ndarray | None = None
    log_variance: np.ndarray | None = None
    annualization: float = ANNUALIZATION_DEFAULT
    method: str
    model_id: str
    measure: str
    n_obs: int
    point_in_time: bool
    lookahead: str | None
    params: Mapping[str, float]
    stderr: np.ndarray | None = None
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        diag = _diagnostics(self.diagnostics)
        code = _code_of(diag)
        model_id = _model_id(self.model_id)
        expected = _FORECAST_LABEL + model_id
        if not isinstance(self.measure, str) or self.measure != expected:
            raise ValueError(f"measure must equal 'P-forecast:' + model_id = {expected!r} (contract §0.5, VF14), "
                             f"got {_short(self.measure)}")
        validate_measure(self.measure)
        if not isinstance(self.method, str) or self.method not in FORECAST_METHODS:
            raise ValueError(f"method must be one of {FORECAST_METHODS}, got {_short(self.method)}")
        lookahead = _lookahead(self.lookahead)
        pit = _point_in_time(self.point_in_time, lookahead)
        n_obs = _int(self.n_obs, "n_obs", lower=0)
        annualization = _real(self.annualization, "annualization", allow_nan=False, lower=0.0, strict=True)
        origin = _origin(self.origin, "origin")

        variance = _vector(self.variance, "variance", allow_nan=True)
        H = variance.size
        if code is None and np.isnan(variance).any():
            raise ValueError("variance has NaN cells but diagnostics carries no 'code' naming the reason "
                             "(NaN cells only with a diagnostic, contract §5.1, VF7)")
        horizons = _horizons(self.horizons, H)

        cum = np.cumsum(variance)
        if self.total_variance is None:
            total = cum
        else:
            total = _vector(self.total_variance, "total_variance", size=H, size_name="len(variance)",
                            allow_nan=True)
            fin_c, fin_t = np.isfinite(cum), np.isfinite(total)
            if not np.array_equal(fin_c, fin_t):
                raise ValueError("total_variance must be NaN exactly where cumsum(variance) is NaN")
            scale = np.cumsum(np.abs(np.where(fin_c, variance, 0.0)))
            diff = np.abs(np.where(fin_c, total - np.where(fin_c, cum, 0.0), 0.0))
            bad = diff > _TOTAL_RTOL * scale
            if bad.any():
                i = int(np.flatnonzero(bad)[0])
                raise ValueError(f"total_variance must equal cumsum(variance) (rtol {_TOTAL_RTOL}); at h = {i + 1} "
                                 f"got {total[i]!r} vs {cum[i]!r}")
        total.setflags(write=False)

        log_variance = None
        if self.log_variance is not None:
            log_variance = _vector(self.log_variance, "log_variance", size=H, size_name="len(variance)",
                                   allow_nan=True)
            if code is None and np.isnan(log_variance).any():
                raise ValueError("log_variance has NaN cells but diagnostics carries no 'code' naming the reason")

        stderr = None
        if self.stderr is not None:
            if self.method != "simulation":
                raise ValueError(f"stderr is reported by method='simulation' only, got method={self.method!r}")
            stderr = _vector(self.stderr, "stderr", size=H, size_name="len(variance)", allow_nan=True,
                             nonneg=True)
            if code is None and np.isnan(stderr).any():
                raise ValueError("stderr has NaN cells but diagnostics carries no 'code' naming the reason")
        if self.method == "simulation" and "seed" not in diag:
            raise ValueError("diagnostics must record the 'seed' of a simulation forecast (owner decision R3)")

        params = _float_map(self.params, "params", allow_nan=code is not None)
        units = _units(self.units, _FORECAST_UNITS)

        put(self, "origin", origin)
        put(self, "horizons", horizons)
        put(self, "variance", variance)
        put(self, "total_variance", total)
        put(self, "log_variance", log_variance)
        put(self, "annualization", annualization)
        put(self, "model_id", model_id)
        put(self, "n_obs", n_obs)
        put(self, "point_in_time", pit)
        put(self, "lookahead", lookahead)
        put(self, "params", params)
        put(self, "stderr", stderr)
        put(self, "units", units)
        put(self, "diagnostics", diag)

    @property
    def horizon(self) -> int:
        """H, the number of sessions forecast."""
        return int(self.horizons.size)

    @property
    def annualized_vol(self) -> np.ndarray:
        """sqrt(A * variance), decimal per sqrt(year of A sessions); display only (VF2). NaN where the variance
        is negative or NaN (no RuntimeWarning)."""
        v = self.variance
        out = np.full(v.shape, np.nan)
        with np.errstate(invalid="ignore"):
            ok = v >= 0.0
        out[ok] = np.sqrt(self.annualization * v[ok])
        out.setflags(write=False)
        return out

    def total_at(self, n: int) -> float:
        """TV(n) = sum of the first n per-session variances (decimal^2), n in 0..H; TV(0) = 0.0."""
        H = self.horizon
        if _is_bool(n) or not isinstance(n, (int, np.integer)) or not 0 <= n <= H:
            raise ValueError(f"n must be an int in 0..{H} (sessions after the origin), got {_short(n)}")
        return 0.0 if n == 0 else float(self.total_variance[int(n) - 1])


@dataclass(frozen=True, kw_only=True, eq=False)
class FitResult:
    """A fitted P-measure volatility model (contract §5.1; spec §5.3; catalog GV.C17).

    Parameters are in natural decimal units with the `arch` package's names (``"mu"``, ``"omega"``,
    ``"alpha[1]"``, ``"gamma[1]"``, ``"beta[1]"``, ``"nu"``; EWMA ``"lam"``). ``cov_type`` is ``"robust"``
    (``se`` = ``se_robust``, the default), ``"nonrobust"`` (``se`` = ``se_nonrobust``) or ``"none"`` (fixed
    parameters: every SE mapping empty). SE keys must name parameters; SEs are >= 0 or NaN (singular
    information). ``spec`` is None or an object whose ``model_id`` equals ``model_id`` (a ``garch.GarchSpec``).
    ``sigma2`` / ``std_resid`` are the in-sample filtered path (length ``nobs``; the first min(75, nobs) values
    use the backcast's in-sample look-ahead, VF3, so the path is never a signal) and ``sigma2_next`` the one-step
    forecast at ``origin``. ``persistence``, ``unconditional_variance``, ``half_life`` may be NaN (e.g.
    persistence >= 1, with a diagnostic). Parameters may be NaN only on a non-converged fit. ``measure`` is
    ``"P"``; ``point_in_time`` is True only with ``lookahead=None``.
    """

    model_id: str
    spec: Any = None
    params: Mapping[str, float]
    se: Mapping[str, float]
    se_nonrobust: Mapping[str, float]
    se_robust: Mapping[str, float]
    cov_type: str = "robust"
    loglik: float
    aic: float
    bic: float
    nobs: int
    k: int
    sigma2: np.ndarray
    std_resid: np.ndarray
    sigma2_next: float
    converged: bool
    boundary: Mapping[str, bool]
    near_integrated: bool
    persistence: float
    unconditional_variance: float
    half_life: float
    kappa_minus: float
    scale: float
    backcast: float
    origin: Any
    point_in_time: bool
    lookahead: str | None
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        diag = _diagnostics(self.diagnostics)
        measure = _p_label(self.measure, "measure")
        model_id = _model_id(self.model_id)
        spec_id = getattr(self.spec, "model_id", None) if self.spec is not None else model_id
        if spec_id != model_id:
            raise ValueError(f"spec must be None or describe model_id {model_id!r}, got a spec with model_id "
                             f"{_short(spec_id)}")
        converged = _flag(self.converged, "converged")
        params = _float_map(self.params, "params", allow_nan=not converged)
        se_nonrobust = _float_map(self.se_nonrobust, "se_nonrobust", allow_nan=True, nonneg=True, keys=params)
        se_robust = _float_map(self.se_robust, "se_robust", allow_nan=True, nonneg=True, keys=params)
        se = _float_map(self.se, "se", allow_nan=True, nonneg=True, keys=params)
        if not isinstance(self.cov_type, str) or self.cov_type not in COV_TYPES:
            raise ValueError(f"cov_type must be one of {COV_TYPES}, got {_short(self.cov_type)}")
        if self.cov_type == "none":
            if se or se_nonrobust or se_robust:
                raise ValueError("cov_type='none' (fixed parameters, no estimation) requires empty se, "
                                 "se_nonrobust and se_robust")
        else:
            chosen = se_robust if self.cov_type == "robust" else se_nonrobust
            if not _same_map(se, chosen):
                raise ValueError(f"se must equal se_{self.cov_type} when cov_type={self.cov_type!r}")
        loglik = _real(self.loglik, "loglik")
        aic = _real(self.aic, "aic")
        bic = _real(self.bic, "bic")
        nobs = _int(self.nobs, "nobs", lower=1)
        k = _int(self.k, "k", lower=0)
        sigma2 = _vector(self.sigma2, "sigma2", size=nobs, size_name="nobs", allow_nan=True)
        std_resid = _vector(self.std_resid, "std_resid", size=nobs, size_name="nobs", allow_nan=True)
        sigma2_next = _real(self.sigma2_next, "sigma2_next")
        if not isinstance(self.boundary, Mapping):
            raise ValueError(f"boundary must be a mapping str -> bool, got {_short(self.boundary)}")
        boundary: dict[str, bool] = {}
        for key, flag in self.boundary.items():
            if not isinstance(key, str) or key not in params:
                raise ValueError(f"boundary keys must name parameters of params {tuple(params)}, got {key!r}")
            boundary[key] = _flag(flag, f"boundary[{key!r}]")
        near_integrated = _flag(self.near_integrated, "near_integrated")
        scalars = {name: _real(getattr(self, name), name)
                   for name in ("persistence", "unconditional_variance", "half_life", "kappa_minus", "scale",
                                "backcast")}
        origin = _origin(self.origin, "origin")
        lookahead = _lookahead(self.lookahead)
        pit = _point_in_time(self.point_in_time, lookahead)

        put(self, "model_id", model_id)
        put(self, "params", params)
        put(self, "se", se)
        put(self, "se_nonrobust", se_nonrobust)
        put(self, "se_robust", se_robust)
        put(self, "loglik", loglik)
        put(self, "aic", aic)
        put(self, "bic", bic)
        put(self, "nobs", nobs)
        put(self, "k", k)
        put(self, "sigma2", sigma2)
        put(self, "std_resid", std_resid)
        put(self, "sigma2_next", sigma2_next)
        put(self, "converged", converged)
        put(self, "boundary", MappingProxyType(boundary))
        put(self, "near_integrated", near_integrated)
        for name, value in scalars.items():
            put(self, name, value)
        put(self, "origin", origin)
        put(self, "point_in_time", pit)
        put(self, "lookahead", lookahead)
        put(self, "measure", measure)
        put(self, "units", _units(self.units, _FIT_UNITS))
        put(self, "diagnostics", diag)


def _same_map(a: Mapping[str, float], b: Mapping[str, float]) -> bool:
    """Equal key sets and equal values (NaN equals NaN)."""
    if set(a) != set(b):
        return False
    return all(a[k] == b[k] or (math.isnan(a[k]) and math.isnan(b[k])) for k in a)


@dataclass(frozen=True, kw_only=True, eq=False)
class FilterResult:
    """A filtered in-sample variance path at given parameters (contract §5.1); ``measure`` is ``"P"``.

    ``sigma2`` (n,) is sigma^2_1..sigma^2_n, ``sigma2_next`` the one-step variance sigma^2_{n+1} after the last
    observation (the forecast at ``origin``), ``std_resid`` (n,) eps_t / sigma_t, ``loglik`` the log-likelihood on
    decimal returns, ``backcast`` the pre-sample variance (VF3).
    """

    sigma2: np.ndarray
    sigma2_next: float
    std_resid: np.ndarray
    loglik: float
    backcast: float
    model_id: str
    params: Mapping[str, float]
    origin: Any
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        diag = _diagnostics(self.diagnostics)
        measure = _p_label(self.measure, "measure")
        sigma2 = _vector(self.sigma2, "sigma2", allow_nan=True)
        std_resid = _vector(self.std_resid, "std_resid", size=sigma2.size, size_name="len(sigma2)",
                            allow_nan=True)
        put(self, "sigma2", sigma2)
        put(self, "std_resid", std_resid)
        put(self, "sigma2_next", _real(self.sigma2_next, "sigma2_next"))
        put(self, "loglik", _real(self.loglik, "loglik"))
        put(self, "backcast", _real(self.backcast, "backcast"))
        put(self, "model_id", _model_id(self.model_id))
        put(self, "params", _float_map(self.params, "params", allow_nan=False))
        put(self, "origin", _origin(self.origin, "origin"))
        put(self, "measure", measure)
        put(self, "units", _units(self.units, _FILTER_UNITS))
        put(self, "diagnostics", diag)


@dataclass(frozen=True, kw_only=True, eq=False)
class ForecastInput:
    """What a ``Forecaster`` may see at one origin: read-only slices that END at the origin (VF7).

    ``origin_index`` is the series index of the origin (the last element of the window); the window covers
    indices ``start_index .. origin_index`` (``n`` observations). ``returns`` (decimal log returns) and / or
    ``rv`` (daily unannualized variance, >= 0) are finite 1-D windows of equal length. ``dates`` are mapped to
    session dates by ``session_dates`` (VF12); ``origin_date`` is ``dates[-1]`` (a given one must equal it, and
    needs ``dates``). The labels default to ``"P"`` for the data given; a forecaster that needs P data reads the
    window through ``require_returns()`` / ``require_rv()``, which raise ValueError naming ``returns`` / ``rv``
    for any other label (VF7, VF14).
    """

    origin_index: int
    origin_date: Any | None = None
    dates: np.ndarray | None = None
    returns: np.ndarray | None = None
    rv: np.ndarray | None = None
    rv_estimator: str | None = None
    returns_measure: str | None = None
    rv_measure: str | None = None

    def __post_init__(self) -> None:
        put = object.__setattr__
        idx = _int(self.origin_index, "origin_index", lower=0)
        if self.returns is None and self.rv is None:
            raise ValueError("returns: a ForecastInput needs returns and / or rv (contract VF7)")
        returns = None if self.returns is None else _vector(self.returns, "returns")
        rv = None if self.rv is None else _vector(self.rv, "rv", nonneg=True)
        if returns is not None and rv is not None and rv.size != returns.size:
            raise ValueError(f"rv must have the length of returns ({returns.size}), got {rv.size}")
        n = (returns if returns is not None else rv).size
        if idx < n - 1:
            raise ValueError(f"origin_index must be >= len(window) - 1 = {n - 1} (the window ends at the "
                             f"origin), got {idx}")
        if self.returns_measure is not None and returns is None:
            raise ValueError("returns_measure is given without returns")
        if self.rv_measure is not None and rv is None:
            raise ValueError("rv_measure is given without rv")
        if self.rv_estimator is not None:
            if rv is None:
                raise ValueError("rv_estimator is given without rv")
            if not isinstance(self.rv_estimator, str) or not self.rv_estimator:
                raise ValueError(f"rv_estimator must be a non-empty str, got {_short(self.rv_estimator)}")
        r_measure = None if returns is None else _label(self.returns_measure, "returns_measure")
        v_measure = None if rv is None else _label(self.rv_measure, "rv_measure")
        dates = origin_date = None
        if self.dates is not None:
            dates = session_dates(self.dates, "dates")
            if dates.size != n:
                raise ValueError(f"dates must have the window length {n}, got {dates.size}")
            origin_date = dates[-1]
            if self.origin_date is not None:
                given = session_date(self.origin_date, "origin_date", allow_instant=True)
                if given != origin_date:
                    raise ValueError(f"origin_date must equal the last session date of the window "
                                     f"{origin_date}, got {given}")
        elif self.origin_date is not None:
            raise ValueError("origin_date needs dates (the origin is the last session date of the window)")
        put(self, "origin_index", idx)
        put(self, "origin_date", origin_date)
        put(self, "dates", dates)
        put(self, "returns", returns)
        put(self, "rv", rv)
        put(self, "returns_measure", r_measure)
        put(self, "rv_measure", v_measure)

    @property
    def n(self) -> int:
        """Window length (observations up to and including the origin)."""
        data = self.returns if self.returns is not None else self.rv
        return int(data.size)

    @property
    def start_index(self) -> int:
        """Series index of the first observation of the window."""
        return self.origin_index - self.n + 1

    def require_returns(self, *, who: str | None = None) -> np.ndarray:
        """The returns window; ValueError naming ``returns`` if absent or not labelled ``"P"`` (VF7, VF14)."""
        by = f" (forecaster {who!r})" if who else ""
        if self.returns is None:
            raise ValueError(f"returns: the window carries no returns{by}")
        if self.returns_measure != "P":
            raise ValueError(f"returns must be P-labelled for a P-measure forecast{by} (contract VF7, VF14), got "
                             f"{self.returns_measure!r}")
        return self.returns

    def require_rv(self, *, who: str | None = None) -> np.ndarray:
        """The RV window; ValueError naming ``rv`` if absent or not labelled ``"P"`` (VF7)."""
        by = f" (forecaster {who!r})" if who else ""
        if self.rv is None:
            raise ValueError(f"rv: the window carries no realized variance{by}")
        if self.rv_measure != "P":
            raise ValueError(f"rv must be P-labelled for a P-measure forecast{by} (contract VF7), got "
                             f"{self.rv_measure!r}")
        return self.rv


def _return_values(returns: Any, name: str = "returns") -> tuple[np.ndarray, np.ndarray | None]:
    """(values, session dates or None) of a model input: a ``ReturnSeries`` labelled ``"P"`` (its dates mapped to
    sessions by ``session_dates``, VF12) or a 1-D array of finite decimal log returns (taken as P). Any other label
    raises ValueError naming ``name`` (fits and filters are P-measure, VF14); a ``PriceSeries`` / ``RVSeries`` is
    refused (pass ``PriceSeries.log_returns()``)."""
    if isinstance(returns, ReturnSeries):
        if returns.measure != "P":
            raise ValueError(f"{name} must be a P-labelled series for a P-measure fit / filter (contract VF14), got "
                             f"measure {returns.measure!r}")
        return _vector(returns.values, name), session_dates(returns.dates, name)
    if isinstance(returns, (PriceSeries, RVSeries)):
        raise ValueError(f"{name} must be a ReturnSeries or a 1-D array of decimal log returns, got a "
                         f"{type(returns).__name__} (use PriceSeries.log_returns())")
    return _vector(returns, name), None


def _label(x: Any, name: str) -> str:
    """A measure label (default ``"P"``), validated by ``dlab.core.result.validate_measure``."""
    if x is None:
        return "P"
    try:
        return validate_measure(x)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from None


# --------------------------------------------------------------------------------------------- #
# protocols
# --------------------------------------------------------------------------------------------- #
@runtime_checkable
class VolModel(Protocol):
    """A volatility model object (spec §5.3; catalog GV.C17); bound by ``garch.GarchModel`` and
    ``ewma.EWMAModel`` (contract C-M6)."""

    model_id: str

    def fit(self, returns: Any, **kw: Any) -> FitResult: ...

    def filter(self, returns: Any, params: Any) -> FilterResult: ...

    def forecast(self, fit: FitResult, horizon: int, **kw: Any) -> ForecastResult: ...

    def simulate(self, params: Any, n: int, *, seed: Any = DEFAULT_SEED, **kw: Any) -> Any: ...

    def news_impact(self, params: Any, eps: Any) -> Any: ...


@runtime_checkable
class Forecaster(Protocol):
    """The evaluator's forecaster: ``forecast(window, horizon, *, refit) -> ForecastResult`` on a ``ForecastInput``
    that ends at the origin (VF7). Optional attributes read with ``getattr``: ``window`` (int or
    ``"expanding"``) and ``refit_every`` (int; overrides the evaluator's)."""

    forecaster_id: str

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult: ...


@runtime_checkable
class PForecastProvider(Protocol):
    """A date-keyed P-forecast source (D-P6-8, VF12): ``forecast(asof, horizon_sessions)`` returns the forecast
    from the last data session <= ``asof`` (``ForecastResult.origin``), horizons counted from that origin."""

    provider_id: str

    def forecast(self, asof: Any, horizon_sessions: int) -> ForecastResult: ...


# --------------------------------------------------------------------------------------------- #
# sessions (VF12)
# --------------------------------------------------------------------------------------------- #
def session_date(asof: Any, name: str = "asof", *, allow_instant: bool = False) -> np.datetime64:
    """The session date (``datetime64[D]``) of ``asof`` (VF12).

    A date, or an instant at exactly 00:00 UTC, is a session date. An instant with a non-zero UTC time of day
    raises ValueError naming ``name`` (an EOD close is a date; partial sessions are not modelled) unless
    ``allow_instant=True``, which maps it to its UTC calendar date (the ``session_dates`` rule; e.g. the as-of
    instant of a chain snapshot). ISO strings with ``Z`` / offsets are converted to UTC first. None, numbers,
    bools, NaT, dates coarser than a day and sequences raise ValueError naming ``name``.
    """
    if not _is_bool(allow_instant):
        raise ValueError(f"allow_instant must be a bool, got {_short(allow_instant)}")
    v = _single_datetime(asof, name)
    d = v.astype("datetime64[D]")
    if not allow_instant and v != d.astype(v.dtype):
        raise ValueError(f"{name} must be a session date (an EOD close date; contract VF12), got the intraday "
                         f"instant {v} UTC: partial sessions are not modelled. Pass the date, or map a stamp to "
                         "its UTC date with session_dates / session_date(..., allow_instant=True)")
    return d


def session_dates(dates: Any, name: str) -> np.ndarray:
    """Session dates of a dated series by the single VF12 rule: each stamp -> its UTC calendar date.

    Returns a read-only ``datetime64[D]`` array (``dates.astype("datetime64[D]")`` after the shared UTC parser
    ``dlab.core.daycount.to_datetime64``). The result must be strictly increasing, else ValueError naming
    ``name`` (two stamps on one UTC date, or unordered dates). None, scalars, 2-D input, NaT, numbers and dates
    coarser than a day raise ValueError naming ``name``.
    """
    if not isinstance(name, str) or not name:
        raise ValueError(f"name must be a non-empty str naming the series, got {_short(name)}")
    if dates is None:
        raise ValueError(f"{name} must be a 1-D sequence of dates, got None")
    if isinstance(dates, np.ndarray) and dates.dtype.kind == "M" and dates.ndim == 1 \
            and np.datetime_data(dates.dtype)[0] not in ("Y", "M", "W", "generic"):
        v = dates                                       # fast path: a datetime64 array of day or finer unit
    else:
        v = to_datetime64(dates, name)
    if not isinstance(v, np.ndarray) or v.ndim != 1:
        raise ValueError(f"{name} must be a 1-D sequence of dates, got {_short(dates)}")
    nat = np.isnat(v)
    if nat.any():
        raise ValueError(f"{name} must not contain NaT; first at index {int(np.flatnonzero(nat)[0])}")
    d = v.astype("datetime64[D]")
    if d.size > 1:
        step = np.diff(d.astype(np.int64))
        bad = np.flatnonzero(step <= 0)
        if bad.size:
            i = int(bad[0])
            raise ValueError(f"{name}: session dates must be strictly increasing (contract VF12: one stamp per UTC "
                             f"date); positions {i} and {i + 1} map to {d[i]} and {d[i + 1]}")
    d.setflags(write=False)                             # astype returned a fresh array: the caller's is untouched
    return d


def _check_provider(provider: Any) -> str:
    pid = getattr(provider, "provider_id", None)
    if not isinstance(pid, str) or not pid or not callable(getattr(provider, "forecast", None)):
        raise ValueError("provider must implement PForecastProvider (a non-empty str provider_id and "
                         f"forecast(asof, horizon_sessions) -> ForecastResult), got {_short(provider)}")
    return pid


def _check_weekmask(weekmask: Any) -> None:
    try:
        np.busdaycalendar(weekmask=weekmask)
    except (TypeError, ValueError):
        raise ValueError(f"weekmask must be a numpy weekmask such as '1111100' (Mon-Fri), got "
                         f"{_short(weekmask)}") from None


def _sessions(x: Any) -> tuple[np.ndarray, bool]:
    """Session counts: an int >= 0 (scalar) or a 1-D sequence of them -> (int64 array, scalar flag)."""
    err = f"sessions must be an int >= 0 or a 1-D sequence of ints >= 0, got {_short(x)}"
    if _is_bool(x) or x is None:
        raise ValueError(err)
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(err) from None
    if raw.dtype.kind not in "iuf" or raw.ndim > 1 or (raw.ndim == 1 and raw.size == 0):
        raise ValueError(err)
    if raw.dtype.kind == "f":
        if not (np.isfinite(raw).all() and (raw == np.round(raw)).all()):
            raise ValueError(err)
    out = np.atleast_1d(raw.astype(np.int64))
    if (out < 0).any():
        raise ValueError(err)
    return out, raw.ndim == 0


def _forecast_call(provider: Any, pid: str, asof: np.datetime64, h: int) -> ForecastResult:
    fr = provider.forecast(asof, h)
    if not isinstance(fr, ForecastResult):
        raise ValueError(f"provider {pid!r}: forecast(asof, {h}) must return a ForecastResult, got "
                         f"{type(fr).__name__}")
    if fr.horizon < h:
        raise ValueError(f"provider {pid!r}: forecast(asof, {h}) returned only {fr.horizon} horizons")
    return fr


def _same_origin(a: Any, b: Any) -> bool:
    if isinstance(a, int) or isinstance(b, int):
        return isinstance(a, int) and isinstance(b, int) and a == b
    return bool(a == b)


def provider_total_variance(provider: Any, asof: Any, sessions: Any, *, holidays: Any = (),
                            weekmask: str = "1111100", max_stale_sessions: int = 3) -> tuple[Any, dict]:
    """TOTAL forecast variance over the next ``sessions`` sessions after ``asof``, from ONE provider forecast.

    The engine of ``expected_total_variance`` for one or several session counts n_e (e.g. one per expiry of a VRP
    term structure, so every total comes from the same forecast; contract §6.2). The provider is called once with
    horizon max(n_e); if its origin lies g sessions before ``asof`` (0 < g <= ``max_stale_sessions``) it is called
    again with horizon g + max(n_e) and TV_e = total_at(g + n_e) - total_at(g) (VF12). A gap above the maximum
    raises ValueError naming ``asof``; an origin after ``asof``, a non-``ForecastResult``, a short horizon or an
    origin that moves between the two calls raise ValueError naming ``provider``. n_e = 0 gives 0.0 (status
    ``"no_sessions"``). A NaN total gives NaN with the forecast's ``diagnostics["code"]`` (or
    ``"nan_total_variance"``); a negative cell or total gives NaN with ``"negative_total_variance"``.

    Returns ``(tv, info)``: ``tv`` a float for an int ``sessions`` and a float64 array of its shape for a 1-D
    sequence (R1); ``info`` a dict with asof, sessions, horizon_requested, origin, gap_sessions, stale_origin,
    provider_id, forecast_model_id, measure, point_in_time, lookahead and status (a str, or a tuple per element).
    """
    pid = _check_provider(provider)
    a = session_date(asof, "asof")
    n_arr, scalar = _sessions(sessions)
    m = _int(max_stale_sessions, "max_stale_sessions", lower=0)
    _check_weekmask(weekmask)
    n_max = int(n_arr.max())
    info: dict[str, Any] = {"asof": a, "sessions": int(n_arr[0]) if scalar else tuple(int(k) for k in n_arr),
                            "horizon_requested": 0, "origin": None, "gap_sessions": 0, "stale_origin": False,
                            "provider_id": pid, "forecast_model_id": None, "measure": None, "point_in_time": None,
                            "lookahead": None}
    tv = np.zeros(n_arr.shape)
    status = ["no_sessions"] * n_arr.size
    if n_max > 0:
        fr = _forecast_call(provider, pid, a, n_max)
        origin = fr.origin
        g = 0
        if not isinstance(origin, int):
            if origin > a:
                raise ValueError(f"provider {pid!r}: forecast origin {origin} is after asof {a} (a provider "
                                 "forecasts from the last data session <= asof, contract VF12)")
            g = int(busdays_between(origin, a, holidays, weekmask=weekmask, inclusive="end"))
        if g > m:
            raise ValueError(f"asof {a}: the forecast origin {origin} of provider {pid!r} is {g} sessions before "
                             f"asof, more than max_stale_sessions={m} (contract VF12); load the missing data or "
                             "raise max_stale_sessions")
        if g > 0:
            fr2 = _forecast_call(provider, pid, a, g + n_max)
            if not _same_origin(fr2.origin, origin):
                raise ValueError(f"provider {pid!r}: the forecast origin moved between calls at one asof "
                                 f"({origin}, then {fr2.origin})")
            fr = fr2
        code = _code_of(fr.diagnostics) or "nan_total_variance"
        base = fr.total_at(g)
        with np.errstate(invalid="ignore"):
            for i, k in enumerate(n_arr):
                k = int(k)
                if k == 0:
                    continue
                cells = fr.variance[g:g + k]
                value = fr.total_at(g + k) - base
                if not math.isfinite(value):
                    tv[i], status[i] = math.nan, code
                elif value < 0.0 or bool((cells < 0.0).any()):
                    tv[i], status[i] = math.nan, "negative_total_variance"
                else:
                    tv[i], status[i] = value, "ok"
        info.update(horizon_requested=g + n_max, origin=origin, gap_sessions=g, stale_origin=g > 0,
                    forecast_model_id=fr.model_id, measure=fr.measure, point_in_time=fr.point_in_time,
                    lookahead=fr.lookahead)
    if scalar:
        info["status"] = status[0]
        if math.isnan(tv[0]):
            info["code"] = status[0]
        return float(tv[0]), info
    info["status"] = tuple(status)
    return tv, info


def expected_total_variance(provider: Any, asof: Any, expiry: Any, *, holidays: Any = (),
                            weekmask: str = "1111100", max_stale_sessions: int = 3,
                            return_info: bool = False) -> tuple:
    """TOTAL expected variance over the sessions in (asof, expiry] from a ``PForecastProvider`` (VF12, HP-21).

    n = ``busdays_between(asof, expiry, holidays, weekmask=weekmask, inclusive="end")``; n = 0 returns
    ``(0.0, 0)`` without calling the provider. Otherwise ``fr = provider.forecast(asof, n)`` and the gap
    g = ``busdays_between(fr.origin, asof, ...)`` (an int origin gives g = 0); g > ``max_stale_sessions`` raises
    ValueError naming ``asof``; 0 < g gives ``provider.forecast(asof, g + n)`` and
    TV = total_at(g + n) - total_at(g) with ``info["stale_origin"] = True`` (``provider_total_variance``).

    ``asof`` and ``expiry`` are session dates (``session_date``: an intraday instant raises naming the argument);
    expiry before asof raises naming ``expiry``. TV is decimal^2 (the SUM of per-session variances, not
    annualized). A NaN or negative total comes back NaN with ``info["code"]``.

    Returns ``(TV, n)`` (float, int), or ``(TV, n, info)`` with ``return_info=True``: info holds asof, expiry,
    n_sessions, origin, gap_sessions, stale_origin, provider_id, forecast_model_id, measure, point_in_time,
    lookahead, horizon_requested, status (and code when TV is NaN).
    """
    want_info = _flag(return_info, "return_info")
    _check_provider(provider)
    _int(max_stale_sessions, "max_stale_sessions", lower=0)
    a = session_date(asof, "asof")
    e = session_date(expiry, "expiry")
    if e < a:
        raise ValueError(f"expiry {e} is before asof {a}")
    _check_weekmask(weekmask)
    n = int(busdays_between(a, e, holidays, weekmask=weekmask, inclusive="end"))
    tv, info = provider_total_variance(provider, a, n, holidays=holidays, weekmask=weekmask,
                                       max_stale_sessions=max_stale_sessions)
    info = {"asof": a, "expiry": e, "n_sessions": n, **info}
    if want_info:
        return tv, n, info
    return tv, n
