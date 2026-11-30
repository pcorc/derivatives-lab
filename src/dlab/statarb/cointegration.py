"""Mean reversion of residual spreads: AR(1) → OU fit, the Avellaneda-Lee rolling s-score, band signals and the
Engle-Granger tradeability gate (statarb Phase 8; contract §6.1).

Purpose
    The second half of the SPEC_DERIVATIVES_LAB §3.11 statistical-arbitrage pipeline: after ``statarb.factors``
    has produced factor returns, each name's idiosyncratic residual is cumulated into an auxiliary process X,
    fitted by an AR(1) mapped to an Ornstein-Uhlenbeck process (MC15), and standardized into an s-score that
    drives open / close bands (Avellaneda & Lee 2010, AL; their specifics are UNVERIFIED presets, SA3). A static
    Engle-Granger screen (``cointegration_gate``) says whether a pair is worth trading at all. Signals are data:
    positions only, no P&L, costs or borrow (the backtest harness is Deferred).

API
    ou_from_ar1(X, *, dt=None, ddof=2) -> OUFit                     [M] AR(1) fit + OU map (MC15) of one series
    kendall_adjust(fit) -> OUFit                                     [H] opt-in first-order bias correction (MS-39)
    rolling_s_score(R, F, *, window=60, dt=None, ddof=2) -> RollingSScore            [M] AL s-score per name
    rolling_eigenportfolio_returns(R, *, window, k, weights="al2010_unverified") -> (F, alignments)     [M]
    band_signals(s, *, preset="al2010_unverified", s_open_long=None, s_open_short=None, s_close_long=None,
                 s_close_short=None, kappa=None, kappa_min=None) -> BandSignals    [X] AL state machine
    cointegration_gate(y, x, *, level=0.05, trend="c", autolag="AIC") -> GateResult [M] Engle-Granger screen
    AL_BANDS, AL_KAPPA_MIN                                           the UNVERIFIED AL presets (SA3)

Equations (X_t, t = 0 … n, one series; dt years per bar)
    AR(1)    X_{t+1} = a + b X_t + ζ_{t+1}, least squares on the n pairs (centred slope b = Σ(x − x̄)(y − ȳ)/
             Σ(x − x̄)², a = ȳ − b x̄); Var ζ = Σζ²/(n − ddof) (ddof 2: unbiased for two fitted coefficients;
             ddof 0: the MLE).
    OU map   (MC15, valid for 0 < b < 1) κ_bar = −ln b per bar, κ = κ_bar/dt per year, m = a/(1 − b),
             σ_eq = √(Var ζ/(1 − b²)), σ = √(Var ζ · 2κ/(1 − b²)) per √year (= σ_eq √(2κ)), half-life
             ln 2/κ_bar bars = (ln 2/κ_bar)·dt years; s = (X_n − m)/σ_eq. For b ∉ (0, 1) the OU fields are NaN
             with code "b_not_in_unit_interval" (no raise, no RuntimeWarning); a, b, Var ζ are kept.
    Kendall  E[b̂] − b ≈ −(1 + 3b)/n (Kendall 1954), so the opt-in ``kendall_adjust`` uses b̃ = (n b̂ + 1)/(n − 3)
             and ã = m̂(1 − b̃) (the fitted mean kept) [H].
    s-score  (AL construction) at every t ≥ window − 1 the window is the rows (t − window, t] (window rows,
             t − window + 1 … t, the ``rolling_ols`` convention): regress each column of R on F with an intercept
             (``econometrics.ols_multi`` through ``factors.factor_residuals``), X = cumsum(residual) over the
             window, AR(1) / OU fit of X, s_t = (X_last − m)/σ_eq. Because the OLS residuals with an intercept
             sum to zero, X_last = 0 up to rounding and s_t = −m/σ_eq (AL's identity; ``diagnostics
             ["max_abs_X_last"]`` reports the rounding). NaN before the first full window.
    bands    per column, starting flat: flat → long (+1) when s < s_open_long, flat → short (−1) when
             s > s_open_short, long → flat when s > s_close_long, short → flat when s < s_close_short (strict
             inequalities: a boundary value never triggers). A NaN s gives a NaN position and keeps the state.
             With ``kappa`` and ``kappa_min`` a position opens only where κ > κ_min (closing is never blocked).
    gate     Engle-Granger (``econometrics.engle_granger``, MacKinnon 1994 p-value, N = 2): tradeable ⇔
             p-value < level. A static in-sample screen: ``point_in_time`` is always False.

Units
    R, F: decimal returns per bar; X: cumulated residual return (decimal); κ per bar and per year (``dt``
    explicit, default 1/``SESSIONS_PER_YEAR`` years per bar: no implicit annualization); m, σ_eq in units of X;
    σ in units of X per √year; half-lives in bars and years; s dimensionless; positions in {−1, 0, +1} units of
    the residual portfolio (no sizing); thresholds in s units; gate statistics dimensionless.

Point-in-time (SA6; conventions §7)
    Every rolling output at t is computed from rows (t − window, t] only, on a fixed-shape slice with the same
    code path (a per-t loop), so a future perturbation or appended bars leave earlier outputs bit-identical.
    Signals formed at t act at t + 1 (``signal_note``): the s-score and the position at t use bar t's return.
    ``rolling_eigenportfolio_returns`` forms weights from (t − window, t] and applies them to bar t's return
    (same-bar; the factor return at t is in-sample for the weights, act at t + 1). The Engle-Granger gate is a
    full-sample screen (``point_in_time=False``).

Measures
    ``OUFit``, ``RollingSScore``, ``BandSignals``, ``GateResult``: "P" (estimates from realized returns).

Sources: SPEC_DERIVATIVES_LAB §3.11, §6.11, §7 #5; docs/statistical-arbitrage.md §2; catalog MS.C32 (and MS.C31
    for the factor inputs); Phase 8 interface contract §0.3 SA3, SA5, SA6, SA7, §0.5, §6.1, §6.2 (SA-G7 … SA-G9,
    SA-G13 … SA-G16, SA-G18); ERRATA MC15 (OU map verified), MS-39 (short-window κ bias). Avellaneda & Lee (2010)
    "Statistical arbitrage in the US equities market" (PDF not in the repository: every AL specific is an
    UNVERIFIED preset, SA3); Kendall (1954) for the AR(1) bias; Engle & Granger (1987); MacKinnon (1994).

Limitations
    * AL specifics (60-bar window, bands 1.25 / 1.25 / 0.75 / 0.50, κ > 252/30 per year, weights v/σ) are
      labelled presets ("al2010_unverified"), never golden replications (SA3).
    * Short windows bias b̂ down and κ̂ up (MS-39: at 60 bars mean b̂ − b ≈ −0.076 / −0.070 / −0.059 at κ 8.4 /
      25.2 / 63 per year), so a κ or half-life filter admits slow names; validate filters by simulation;
      ``kendall_adjust`` is a first-order, opt-in correction only.
    * NaN inside R, F or X raises (drop or fill missing bars first); no missing-data handling inside windows.
    * Positions only: no P&L, costs, borrow, sizing or capacity (backtest harness Deferred). The gate is a
      two-variable Engle-Granger test (no Johansen) and is not point-in-time.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.daycount import SESSIONS_PER_YEAR
from ..core.result import validate_measure
from ..econometrics import timeseries_tests as _ts
from . import factors as _factors

__all__ = [
    "AL_BANDS", "AL_KAPPA_MIN", "OU_CODES",
    "OUFit", "ou_from_ar1", "kendall_adjust",
    "RollingSScore", "rolling_s_score", "rolling_eigenportfolio_returns",
    "BandSignals", "band_signals",
    "GateResult", "cointegration_gate",
]

#: the AL (2010) band preset as commonly quoted (UNVERIFIED, SA3)
AL_BANDS: Mapping[str, float] = MappingProxyType({"s_open_long": -1.25, "s_open_short": 1.25,
                                                  "s_close_long": -0.50, "s_close_short": 0.75})
#: the AL κ filter, κ > 252/30 per year (UNVERIFIED, SA3; MS-39 caveat): a preset value, off by default
AL_KAPPA_MIN: float = SESSIONS_PER_YEAR / 30.0
#: per-fit reason codes of the OU map
OU_CODES: tuple[str, ...] = ("ok", "b_not_in_unit_interval")
_PRESETS = ("al2010_unverified",)
_DT_DEFAULT = 1.0 / SESSIONS_PER_YEAR
_SIGNAL_NOTE = ("s[t] and position[t] use bar t's residual return (window (t - window, t]); a position formed "
                "at close t acts from bar t + 1. No P&L, costs or borrow are computed.")
_OU_FIELDS = ("kappa_per_bar", "kappa", "m", "sigma_eq", "sigma", "half_life_bars", "half_life_years")
_SURVIVORSHIP = "universe as supplied; survivorship not checked"

_OU_UNITS: Mapping[str, str] = MappingProxyType({
    "a": "units of X (AR(1) intercept per bar)",
    "b": "dimensionless (AR(1) slope per bar)",
    "var_zeta": "units of X squared (AR(1) innovation variance per bar)",
    "ddof": "count (degrees of freedom removed from the innovation variance)",
    "kappa_per_bar": "per bar (mean-reversion speed)",
    "kappa": "per year (kappa_per_bar / dt)",
    "m": "units of X (OU long-run mean)",
    "sigma_eq": "units of X (equilibrium standard deviation)",
    "sigma": "units of X per sqrt(year) (OU diffusion)",
    "half_life_bars": "bars",
    "half_life_years": "years (half_life_bars * dt)",
    "dt": "years per bar",
    "n": "AR(1) pairs (len(X) - 1)",
    "s_last": "dimensionless s-score of the last point, (X[-1] - m) / sigma_eq",
    "x_last": "units of X (last point)",
})


def _short(x: Any) -> str:
    t = repr(x)
    return t if len(t) <= 80 else t[:77] + "..."


def _freeze(v: Any) -> Any:
    if isinstance(v, Mapping):
        return MappingProxyType({k: _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, np.ndarray):
        out = v.copy()
        out.setflags(write=False)
        return out
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v


def _ro(x: Any, dtype: Any = np.float64) -> np.ndarray:
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _int(x: Any, name: str, lo: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {lo}, got {_short(x)}")
    v = int(x)
    if v < lo:
        raise ValueError(f"{name} must be an integer >= {lo}, got {v}")
    return v


def _pos_float(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a finite positive number, got {_short(x)}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite positive number, got {_short(x)}") from None
    if not (math.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a finite positive number, got {_short(x)}")
    return v


def _real_float(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or x is None or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}") from None
    if not math.isfinite(v):
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    return v


def _dt(dt: Any) -> float:
    return _DT_DEFAULT if dt is None else _pos_float(dt, "dt")


def _array(x: Any, name: str, *, allow_nan: bool = False) -> np.ndarray:
    """float64 copy; bools, None, strings refused; ±inf raises; NaN raises unless ``allow_nan``."""
    if x is None:
        raise ValueError(f"{name} must not be None")
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be real-numeric, got {_short(x)}") from None
    if raw.dtype.kind == "b" or (raw.dtype == object and any(isinstance(v, (bool, np.bool_))
                                                             for v in raw.ravel())):
        raise ValueError(f"{name} must be numeric: bool input is refused")
    if raw.dtype.kind not in "iuf" and raw.dtype != object:
        raise ValueError(f"{name} must be real-numeric, got dtype {raw.dtype}")
    try:
        a = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be real-numeric, got {_short(x)}") from None
    if np.isinf(a).any():
        raise ValueError(f"{name} must be finite (+/-inf is not a valid input)")
    if not allow_nan and np.isnan(a).any():
        i = int(np.flatnonzero(np.isnan(a).ravel())[0])
        raise ValueError(f"{name} holds NaN (first at flat index {i}); drop or fill missing bars first")
    return a


# --------------------------------------------------------------------------------------------- #
# AR(1) / OU
# --------------------------------------------------------------------------------------------- #
def _ar1_fit(X: np.ndarray, ddof: int) -> dict[str, Any]:
    """Least-squares AR(1) of every column of X ((n + 1,) or (n + 1, N)): a, b, var_zeta as (N,) arrays and n.

    The one AR(1) fit of statarb (``ou_from_ar1``, ``rolling_s_score`` and ``hedge_ratios.half_life`` call it):
    centred slope, a = ȳ − b x̄, Var ζ = Σζ²/(n − ddof); b NaN where the lagged column is constant (no
    warning)."""
    X2 = X[:, None] if X.ndim == 1 else X
    x = X2[:-1]
    y = X2[1:]
    n = x.shape[0]
    xm = x.mean(axis=0)
    ym = y.mean(axis=0)
    dx = x - xm
    dy = y - ym
    sxx = np.einsum("ij,ij->j", dx, dx)
    sxy = np.einsum("ij,ij->j", dx, dy)
    ok = sxx > 0.0
    b = np.full(sxx.shape, np.nan)
    b[ok] = sxy[ok] / sxx[ok]
    a = ym - b * xm
    z = y - (a + b * x)
    with np.errstate(invalid="ignore"):
        vz = np.einsum("ij,ij->j", z, z) / (n - ddof)
    return {"a": a, "b": b, "var_zeta": vz, "n": n}


def _ou_map(a: np.ndarray, b: np.ndarray, vz: np.ndarray, dt: float) -> dict[str, np.ndarray]:
    """The MC15 map where 0 < b < 1; NaN elsewhere (no warning)."""
    ok = (b > 0.0) & (b < 1.0)
    out = {f: np.full(b.shape, np.nan) for f in _OU_FIELDS}
    if ok.any():
        bo, ao, vo = b[ok], a[ok], vz[ok]
        k_bar = -np.log(bo)
        one_m_b2 = 1.0 - bo * bo
        out["kappa_per_bar"][ok] = k_bar
        out["kappa"][ok] = k_bar / dt
        out["m"][ok] = ao / (1.0 - bo)
        out["sigma_eq"][ok] = np.sqrt(vo / one_m_b2)
        out["sigma"][ok] = np.sqrt(vo * 2.0 * (k_bar / dt) / one_m_b2)
        out["half_life_bars"][ok] = math.log(2.0) / k_bar
        out["half_life_years"][ok] = math.log(2.0) / k_bar * dt
    out["ok"] = ok
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class OUFit:
    """AR(1) fit of one series and its OU map (module docstring). Python-float scalars; ``code`` "ok" or
    "b_not_in_unit_interval" (then every OU field and ``s_last`` is NaN while a, b, var_zeta are kept);
    ``adjusted`` names an opt-in correction ("kendall" or None). measure "P"; outside R1."""

    a: float
    b: float
    var_zeta: float
    ddof: int
    kappa_per_bar: float
    kappa: float
    m: float
    sigma_eq: float
    sigma: float
    half_life_bars: float
    half_life_years: float
    dt: float
    n: int
    code: str
    s_last: float
    x_last: float
    adjusted: str | None = None
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _OU_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("a", "b", "var_zeta", "dt", "s_last", "x_last") + _OU_FIELDS:
            put(self, f, float(getattr(self, f)))
        for f in ("ddof", "n"):
            put(self, f, int(getattr(self, f)))
        if self.code not in OU_CODES:
            raise ValueError(f"OUFit.code must be one of {OU_CODES}, got {_short(self.code)}")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _ou_fit_from(fit: dict[str, Any], X_last: float, dt: float, ddof: int, *, adjusted: str | None = None,
                 extra: Mapping[str, Any] | None = None) -> OUFit:
    ou = _ou_map(fit["a"], fit["b"], fit["var_zeta"], dt)
    ok = bool(ou["ok"][0])
    s_last = (X_last - ou["m"][0]) / ou["sigma_eq"][0] if ok else math.nan
    diag = {"equation": "X[t+1] = a + b X[t] + zeta; kappa = -ln b / dt; m = a/(1 - b); "
                        "sigma_eq = sqrt(Var zeta/(1 - b^2))",
            "bias_note": "short windows bias b down and kappa up (ERRATA MS-39); validate filters by simulation"}
    if extra:
        diag.update(extra)
    return OUFit(a=fit["a"][0], b=fit["b"][0], var_zeta=fit["var_zeta"][0], ddof=ddof,
                 **{f: ou[f][0] for f in _OU_FIELDS}, dt=dt, n=fit["n"],
                 code="ok" if ok else "b_not_in_unit_interval", s_last=s_last, x_last=X_last, adjusted=adjusted,
                 diagnostics=diag)


def ou_from_ar1(X: Any, *, dt: Any = None, ddof: int = 2) -> OUFit:
    """AR(1) least-squares fit of the series ``X`` (1-D, finite, length >= max(3, ddof + 2)) mapped to an OU
    process (module docstring, MC15). ``dt``: years per bar (default 1/SESSIONS_PER_YEAR); ``ddof``: degrees of
    freedom removed from Var ζ (2 default, 0 = MLE). b ∉ (0, 1) gives NaN OU fields with code
    "b_not_in_unit_interval" (no raise, no RuntimeWarning). Returns an ``OUFit`` (outside R1)."""
    dd = _int(ddof, "ddof", 0)
    dtv = _dt(dt)
    Xv = _array(X, "X")
    if Xv.ndim != 1:
        raise ValueError(f"X must be 1-D (one series), got shape {Xv.shape}")
    if Xv.size < max(3, dd + 2):
        raise ValueError(f"X must hold at least max(3, ddof + 2) = {max(3, dd + 2)} points, got {Xv.size}")
    return _ou_fit_from(_ar1_fit(Xv, dd), float(Xv[-1]), dtv, dd)


def kendall_adjust(fit: OUFit) -> OUFit:
    """Opt-in first-order bias correction of an ``OUFit`` [H] (ERRATA MS-39): b̃ = (n b̂ + 1)/(n − 3) from
    Kendall's E[b̂] − b ≈ −(1 + 3b)/n, ã = m̂(1 − b̃) with the fitted mean m̂ = a/(1 − b̂) kept (when b̂ ∉ (0, 1)
    the mean is the sample mean of nothing: a is kept), Var ζ kept; the OU fields are recomputed and
    ``adjusted="kendall"``. Not a replication of any paper; validate by simulation."""
    if not isinstance(fit, OUFit):
        raise ValueError(f"fit must be an OUFit (from ou_from_ar1), got {type(fit).__name__}")
    if fit.adjusted is not None:
        raise ValueError(f"fit is already adjusted ({fit.adjusted!r})")
    n = fit.n
    if n <= 3:
        raise ValueError(f"fit.n must be > 3 for the Kendall adjustment, got {n}")
    b_new = (n * fit.b + 1.0) / (n - 3.0)
    a_new = fit.m * (1.0 - b_new) if fit.code == "ok" else fit.a
    fd = {"a": np.array([a_new]), "b": np.array([b_new]), "var_zeta": np.array([fit.var_zeta]), "n": n}
    return _ou_fit_from(fd, fit.x_last, fit.dt, fit.ddof, adjusted="kendall",
                        extra={"b_unadjusted": fit.b, "a_unadjusted": fit.a,
                               "adjustment": "b = (n b_hat + 1)/(n - 3) (Kendall 1954, first order)"})


# --------------------------------------------------------------------------------------------- #
# rolling s-score (AL construction)
# --------------------------------------------------------------------------------------------- #
_ROLL_UNITS: Mapping[str, str] = MappingProxyType({
    "s": "dimensionless s-score (X_last - m)/sigma_eq per (t, name); NaN before the first window / b not in (0, 1)",
    "kappa": "per year (mean-reversion speed of the window's X)",
    "m": "decimal cumulated residual return (OU mean of X)",
    "sigma_eq": "decimal cumulated residual return (equilibrium sd of X)",
    "b": "dimensionless AR(1) slope per bar (kept where not in (0, 1))",
    "window": "bars",
    "dt": "years per bar",
    "ddof": "count",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class RollingSScore:
    """Rolling AL s-score (module docstring). s, kappa, m, sigma_eq, b: (T, N) read-only float arrays, NaN before
    the first full window (row window − 1 is the first valid row); codes (T, N) str array ("" before the first
    window, else an ``OU_CODES`` entry); window, dt, ddof; signal_note; measure "P"; diagnostics. Outside R1."""

    s: np.ndarray
    kappa: np.ndarray
    m: np.ndarray
    sigma_eq: np.ndarray
    b: np.ndarray
    codes: np.ndarray
    window: int
    dt: float
    ddof: int
    signal_note: str = _SIGNAL_NOTE
    point_in_time: bool = True
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _ROLL_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("s", "kappa", "m", "sigma_eq", "b"):
            put(self, f, _ro(getattr(self, f)))
        put(self, "codes", _ro(self.codes, dtype=str))
        put(self, "window", int(self.window))
        put(self, "ddof", int(self.ddof))
        put(self, "dt", float(self.dt))
        put(self, "point_in_time", bool(self.point_in_time))
        shape = self.s.shape
        if any(getattr(self, f).shape != shape for f in ("kappa", "m", "sigma_eq", "b", "codes")):
            raise ValueError("RollingSScore: s, kappa, m, sigma_eq, b and codes must share one (T, N) shape")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def _panel(R: Any, name: str) -> np.ndarray:
    a = _array(R, name)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] == 0:
        raise ValueError(f"{name} must be (T,) or (T, N) with T, N >= 1, got shape {np.shape(R)}")
    return a


def rolling_s_score(R: Any, F: Any, *, window: int = 60, dt: Any = None, ddof: int = 2) -> RollingSScore:
    """AL s-score of every column of the returns ``R`` (T,) or (T, N) against the factor returns ``F`` (T,) or
    (T, k) on trailing windows (module docstring). ``window``: bars per window (integer >= 2, > k + 2 and
    > ddof + 1, <= T); ``dt`` years per bar (default 1/SESSIONS_PER_YEAR); ``ddof`` of Var ζ. Point-in-time:
    each window is a fixed-shape slice computed by the same code. Returns a ``RollingSScore``."""
    dd = _int(ddof, "ddof", 0)
    dtv = _dt(dt)
    Rv = _panel(R, "R")
    Fv = _panel(F, "F")
    T, N = Rv.shape
    if Fv.shape[0] != T:
        raise ValueError(f"F must have one row per row of R ({T}), got {Fv.shape[0]}")
    k = Fv.shape[1]
    w = _int(window, "window", 2)
    lo = max(k + 3, dd + 2, 3)
    if w < lo:
        raise ValueError(f"window must be >= {lo} (k + 3 for the intercept and {k} factor(s) plus the AR(1) "
                         f"fit, and ddof + 2), got {w}")
    if w > T:
        raise ValueError(f"window must be <= T = {T}, got {w}")
    out = {f: np.full((T, N), np.nan) for f in ("s", "kappa", "m", "sigma_eq", "b")}
    codes = np.full((T, N), "", dtype="<U22")
    max_xl = 0.0
    for t in range(w - 1, T):
        sl = slice(t - w + 1, t + 1)
        res = _factors._residuals_ols_multi(Rv[sl], Fv[sl])
        X = np.cumsum(res, axis=0)
        fit = _ar1_fit(X, dd)
        ou = _ou_map(fit["a"], fit["b"], fit["var_zeta"], dtv)
        ok = ou["ok"]
        xl = X[-1]
        s = np.full(N, np.nan)
        s[ok] = (xl[ok] - ou["m"][ok]) / ou["sigma_eq"][ok]
        out["s"][t] = s
        out["kappa"][t] = ou["kappa"]
        out["m"][t] = ou["m"]
        out["sigma_eq"][t] = ou["sigma_eq"]
        out["b"][t] = fit["b"]
        codes[t] = np.where(ok, "ok", "b_not_in_unit_interval")
        max_xl = max(max_xl, float(np.max(np.abs(xl))))
    valid = codes[w - 1:] == "ok"
    diagnostics = {
        "window_rule": "(t - window, t]: rows t - window + 1 ... t",
        "first_valid_index": w - 1,
        "n_factors": k,
        "n_not_in_unit_interval": int(np.count_nonzero(~valid)),
        "max_abs_X_last": max_xl,
        "identity": "OLS residuals with an intercept sum to 0, so X_last = 0 and s = -m/sigma_eq (AL)",
        "regression": "econometrics.ols_multi with an intercept, per window (factors.factor_residuals)",
        "presets": "AL (2010) window / construction UNVERIFIED (SA3)",
        "bias_note": "short windows bias kappa up (ERRATA MS-39)",
        "survivorship": _SURVIVORSHIP,
    }
    return RollingSScore(s=out["s"], kappa=out["kappa"], m=out["m"], sigma_eq=out["sigma_eq"], b=out["b"],
                         codes=codes, window=w, dt=dtv, ddof=dd, diagnostics=diagnostics)


def rolling_eigenportfolio_returns(R: Any, *, window: int, k: int,
                                   weights: str = "al2010_unverified") -> tuple[np.ndarray, tuple]:
    """Factor returns from eigenportfolios re-estimated on trailing windows (module docstring).

    For every t >= window − 1: ``factors.corr_pca`` of R over (t − window, t], ``factors.eigenportfolios`` with
    ``k`` factors and the ``weights`` preset, eigenvectors aligned to the previous window's
    (``factors.align_eigenvectors``: permutation and signs, so factor j keeps its identity), and
    F[t, j] = R[t] · Q_t[:, j] (raw returns, not demeaned). Same-bar: the weights at t use bar t (act at t + 1).
    Returns (F (T, k) read-only, NaN before row window − 1; alignments: a length-T tuple with None before row
    window and the ``Alignment`` of window t against window t − 1 from row window on)."""
    Rv = _array(R, "R")
    if Rv.ndim != 2:
        raise ValueError(f"R must be (T, N), got shape {Rv.shape}")
    T, N = Rv.shape
    w = _int(window, "window", 2)
    if w > T:
        raise ValueError(f"window must be <= T = {T}, got {w}")
    kk = _int(k, "k", 1)
    if kk > min(N, w - 1):
        raise ValueError(f"k must be <= min(N, window - 1) = {min(N, w - 1)}, got {kk}")
    F = np.full((T, kk), np.nan)
    aligns: list[Any] = [None] * T
    V_prev = None
    for t in range(w - 1, T):
        pca = _factors.corr_pca(Rv[t - w + 1:t + 1])
        ep = _factors.eigenportfolios(pca, kk, weights=weights)
        V, Q = np.asarray(ep.vectors), np.asarray(ep.weights)
        if V_prev is not None:
            al = _factors.align_eigenvectors(V_prev, V)
            order, signs = np.asarray(al.order), np.asarray(al.signs)
            V = V[:, order] * signs
            Q = Q[:, order] * signs
            aligns[t] = al
        F[t] = Rv[t] @ Q
        V_prev = V
    return _ro(F), tuple(aligns)


# --------------------------------------------------------------------------------------------- #
# band signals
# --------------------------------------------------------------------------------------------- #
_BAND_UNITS: Mapping[str, str] = MappingProxyType({
    "position": "position in the residual portfolio: +1 long, -1 short, 0 flat (NaN where s is NaN); no sizing",
    "thresholds": "s-score units",
    "kappa_min": "per year",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class BandSignals:
    """Band positions (module docstring): position (T,) or (T, N) read-only in {−1, 0, 1} with NaN where s is
    NaN; preset; thresholds (s_open_long, s_open_short, s_close_long, s_close_short); kappa_filter (bool) and
    kappa_min; signal_note; measure "P"; diagnostics (opens / closes counts, blocked opens). Outside R1."""

    position: np.ndarray
    preset: str | None
    thresholds: Mapping[str, float]
    kappa_filter: bool
    kappa_min: float | None
    signal_note: str = _SIGNAL_NOTE
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _BAND_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "position", _ro(self.position))
        put(self, "thresholds", MappingProxyType({k: float(v) for k, v in self.thresholds.items()}))
        put(self, "kappa_filter", bool(self.kappa_filter))
        if self.kappa_min is not None:
            put(self, "kappa_min", float(self.kappa_min))
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def band_signals(s: Any, *, preset: str | None = "al2010_unverified", s_open_long: Any = None,
                 s_open_short: Any = None, s_close_long: Any = None, s_close_short: Any = None,
                 kappa: Any = None, kappa_min: Any = None) -> BandSignals:
    """Band state machine on s-scores ``s`` (T,) or (T, N) (module docstring; strict inequalities; no P&L).

    ``preset`` "al2010_unverified" (``AL_BANDS``, UNVERIFIED) supplies the four thresholds; any explicit
    threshold overrides it; ``preset=None`` requires all four. Requires s_open_long < s_close_long and
    s_close_short < s_open_short. The κ filter is off unless both ``kappa`` (same shape as s, per year) and
    ``kappa_min`` (per year; e.g. ``AL_KAPPA_MIN``) are given; then positions open only where κ > κ_min.
    NaN s → NaN position, state kept; ±inf in s raises."""
    if preset is not None and preset not in _PRESETS:
        raise ValueError(f"preset must be one of {_PRESETS} or None, got {_short(preset)}")
    given = {"s_open_long": s_open_long, "s_open_short": s_open_short, "s_close_long": s_close_long,
             "s_close_short": s_close_short}
    th: dict[str, float] = {}
    for key, v in given.items():
        if v is None:
            if preset is None:
                raise ValueError(f"{key} is required with preset=None")
            th[key] = float(AL_BANDS[key])
        else:
            th[key] = _real_float(v, key)
    if not th["s_open_long"] < th["s_close_long"]:
        raise ValueError(f"s_open_long ({th['s_open_long']}) must be < s_close_long ({th['s_close_long']})")
    if not th["s_close_short"] < th["s_open_short"]:
        raise ValueError(f"s_close_short ({th['s_close_short']}) must be < s_open_short ({th['s_open_short']})")
    S = _array(s, "s", allow_nan=True)
    one_d = S.ndim == 1
    if one_d:
        S = S[:, None]
    if S.ndim != 2 or S.shape[0] == 0:
        raise ValueError(f"s must be (T,) or (T, N) with T >= 1, got shape {np.shape(s)}")
    if (kappa is None) != (kappa_min is None):
        raise ValueError("kappa and kappa_min go together: pass both to filter openings by kappa > kappa_min, "
                         f"or neither (got kappa {'None' if kappa is None else 'given'}, kappa_min "
                         f"{_short(kappa_min)})")
    K = None
    kmin = None
    if kappa is not None:
        kmin = _real_float(kappa_min, "kappa_min")
        K = _array(kappa, "kappa", allow_nan=True)
        if K.ndim == 1 and not one_d:
            raise ValueError(f"kappa must have the shape of s {np.shape(s)}, got {K.shape}")
        K = K[:, None] if K.ndim == 1 else K
        if K.shape != S.shape:
            raise ValueError(f"kappa must have the shape of s {np.shape(s)}, got {np.shape(kappa)}")
    T, N = S.shape
    pos = np.zeros(N)
    out = np.full((T, N), np.nan)
    opens = closes = blocked = 0
    with np.errstate(invalid="ignore"):
        for t in range(T):
            v = S[t]
            live = ~np.isnan(v)
            can_open = np.ones(N, dtype=bool) if K is None else (K[t] > kmin)
            flat = live & (pos == 0.0)
            go_long = flat & (v < th["s_open_long"])
            go_short = flat & (v > th["s_open_short"])
            blocked += int(np.count_nonzero((go_long | go_short) & ~can_open))
            go_long &= can_open
            go_short &= can_open
            exit_long = live & (pos == 1.0) & (v > th["s_close_long"])
            exit_short = live & (pos == -1.0) & (v < th["s_close_short"])
            opens += int(np.count_nonzero(go_long | go_short))
            closes += int(np.count_nonzero(exit_long | exit_short))
            pos = np.where(go_long, 1.0, np.where(go_short, -1.0, pos))
            pos = np.where(exit_long | exit_short, 0.0, pos)
            out[t] = np.where(live, pos, np.nan)
    diagnostics = {"n_opens": opens, "n_closes": closes, "n_blocked_by_kappa": blocked,
                   "rule": "strict inequalities; NaN s keeps the state; the kappa filter blocks openings only",
                   "presets": "AL (2010) bands UNVERIFIED (SA3)" if preset else "caller thresholds"}
    return BandSignals(position=out[:, 0] if one_d else out, preset=preset, thresholds=th,
                       kappa_filter=K is not None, kappa_min=kmin, diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# Engle-Granger gate
# --------------------------------------------------------------------------------------------- #
_GATE_UNITS: Mapping[str, str] = MappingProxyType({
    "level": "probability (test size)",
    "stat": "dimensionless ADF t-statistic of the levels residual",
    "pvalue": "probability (MacKinnon 1994, N = 2)",
    "crit": "dimensionless ADF critical values (MacKinnon 2010, N = 2)",
    "usedlag": "lags of the residual ADF",
    "alpha": "units of y",
    "beta": "units of y per unit of x",
    "nobs": "observations",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GateResult:
    """Engle-Granger tradeability screen (module docstring): tradeable (p-value < level), level, stat, pvalue,
    crit (read-only mapping "1%" / "5%" / "10%"), usedlag, alpha, beta (levels regression), trend, nobs,
    point_in_time False (a full-sample screen), measure "P", diagnostics (the code of a NaN statistic)."""

    tradeable: bool
    level: float
    stat: float
    pvalue: float
    crit: Mapping[str, float]
    usedlag: int | None
    alpha: float
    beta: float
    trend: str
    nobs: int
    point_in_time: bool = False
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _GATE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "tradeable", bool(self.tradeable))
        for f in ("level", "stat", "pvalue", "alpha", "beta"):
            put(self, f, float(getattr(self, f)))
        put(self, "nobs", int(self.nobs))
        if self.usedlag is not None:
            put(self, "usedlag", int(self.usedlag))
        put(self, "crit", MappingProxyType({str(k): float(v) for k, v in dict(self.crit).items()}))
        if self.point_in_time:
            raise ValueError("GateResult.point_in_time must be False (a static in-sample screen)")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType(dict(self.units)))
        put(self, "diagnostics", _freeze(dict(self.diagnostics)))


def cointegration_gate(y: Any, x: Any, *, level: float = 0.05, trend: str = "c",
                       autolag: str | None = "AIC") -> GateResult:
    """Engle-Granger screen of the pair (y, x) (module docstring): ``econometrics.engle_granger(y, x,
    trend=trend, autolag=autolag)``; tradeable ⇔ p-value < ``level`` (in (0, 1)). A NaN statistic (perfect fit)
    is never tradeable (its code is recorded). Static in-sample screen: ``point_in_time=False``."""
    lv = _real_float(level, "level")
    if not 0.0 < lv < 1.0:
        raise ValueError(f"level must be in (0, 1), got {lv}")
    eg = _ts.engle_granger(y, x, trend=trend, autolag=autolag)
    p = float(eg.pvalue)
    diag = {"test": "Engle-Granger (1987): levels OLS, ADF('n') on the residual",
            "pvalue_source": eg.diagnostics.get("pvalue_source"),
            "note": "a static full-sample screen, not point-in-time; re-test on a trailing window before trading"}
    if "code" in eg.diagnostics:
        diag["code"] = eg.diagnostics["code"]
    return GateResult(tradeable=bool(math.isfinite(p) and p < lv), level=lv, stat=float(eg.statistic), pvalue=p,
                      crit=dict(eg.critical_values), usedlag=eg.lags, alpha=eg.diagnostics["alpha"],
                      beta=eg.diagnostics["beta"], trend=trend, nobs=eg.nobs, diagnostics=diag)
