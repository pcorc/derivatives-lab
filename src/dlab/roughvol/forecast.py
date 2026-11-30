"""The RFSV forecaster: kernel weights (E11), c(H), log-variance and variance forecasts (E12), and the forecaster /
provider objects that plug into ``dlab.volforecast`` [R-exact] (E11 kernel, E12 ``"paper"``, c(H)) / [X] (E12
``"discrete"``) / [M] (``RFSVForecaster``, ``RFSVProvider``).

Purpose
    Gatheral, Jaisson and Rosenbaum (2014) forecast log variance with a power-law weighted average of past log
    variance whose only parameter is the Hurst exponent H (paper §5.1, E11), and the variance itself with a
    lognormal convexity correction that adds the vol-of-vol ν (paper §5.2, E12). This module discretizes E11 on
    daily data with exact bucket masses, forecasts at every origin of a series (``predict_log_var``,
    ``predict_variance``) or over the sessions (t, t + Δ] at the last origin (``predict_total_variance``, the
    integrated-variance target of IMPLEMENTATION_PLAN §4 Phase 6), and wraps the last one as a
    ``volforecast.base.Forecaster`` (``RFSVForecaster``) and a ``PForecastProvider`` (``RFSVProvider``).

    ``c_H``                  E12 constant c(H) (R1)                                                      [R-exact]
    ``kernel_weights``       renormalized bucket weights of E11 for one horizon Δ (``KernelWeights``)     [R-exact]
    ``predict_log_var``      ŝ_{t+Δ} = E_t log σ²_{t+Δ} at every origin t (``KernelPrediction``)         [R-exact]
    ``predict_variance``     E_t σ²_{t+Δ} at every origin, ``"paper"`` [R-exact] or ``"discrete"`` [X]
    ``predict_total_variance`` the path E_t σ²_{t+j}, j = 1..horizon, at the last origin, and its cumulative sum
    ``RFSVForecaster``       the evaluator's forecaster (fixed H, ν or a trailing Ĥ on absolute anchors) [M]
    ``RFSVProvider``         a date-keyed provider over an ``RVSeries`` (VF12)                             [M]

Equations (spec §3.5–§3.6, §6.5; contract RF5, RF6, VF6)
    s_t = log RV_t = log σ²_t (the E11 / E12 scale; log σ = s/2, spec §3.0)
    E11   E[s_{t+Δ} | F_t] = (cos Hπ/π) ∫_0^∞ s_{t−Δu} / ((u+1) u^{H+½}) du,   ∫_0^∞ du/((u+1)u^{H+½}) = π/cos(Hπ)  (MC1)
          normalized cumulative mass W(x) = I_{x/(1+x)}(½−H, ½+H), complement Wc(x) = I_{1/(1+x)}(½+H, ½−H)
          bucket k (observation s_{t−k}) covers u ∈ [k/Δ, (k+1)/Δ) (left alignment, the paper's):
          w_k = Wc(k/Δ) − Wc((k+1)/Δ), k = 0..K−1 (``scipy.special.betainc``; no cancellation, ERRATA RV-15)
          with L = min(K, available lags): ŝ_{t+Δ} = Σ_{k<L} w_k s_{t−k} / Σ_{k<L} w_k   (RF5 prefix rule; the
          telescoping sum Σ_{k<L} w_k = W(L/Δ) is the retained mass ``raw_mass``)
    E12   E_t σ²_{t+Δ} = exp(ŝ_{t+Δ} + v/2) with
          "paper"     v/2 = 2 c(H) ν² Δ^{2H},  c(H) = Γ(3/2 − H) / (Γ(H + ½) Γ(2 − 2H))  (gammaln; ERRATA RV-01)
          "discrete"  v/2 = 2 ν² MSE_unit(w, Δ, H),
                      MSE_unit(w, Δ, H) = Σ_j w_j G(Δ+j) − ½ Σ_jk w_j w_k G(|j−k|),  G(n) = n^{2H}
                      (the exact prediction-error variance of the actual weights for point-sampled fBM, unit ν)
    total over (t, t + h]:  TV(h) = Σ_{j≤h} exp(ŝ_{t+j} + v_j/2), one kernel per j (``predict_total_variance``)
    RFSVForecaster (VF6):   variance_h = exp(m_h + v_h/2), m_h = ŝ_{t+h}; ``bias_correction=False`` gives exp(m_h)

    The MSE of every renormalized prefix L = 1..K is computed at once: with raw masses v, S_L = Σ_{k<L} v_k,
    A_L = Σ_{j<L} v_j G(Δ+j) and Q_L = Σ_{j<L} 2 v_j Σ_{k<j} v_k G(j−k) (one ``np.convolve``),
    MSE(L) = A_L / S_L − ½ Q_L / S_L².

Units
    s and ŝ: log of decimal² per session; variances: decimal² per session (unannualized); totals: decimal², the sum
    over sessions. H dimensionless; ν per session^H on the **log σ** scale (spec §3.0: on log RV it would be 2ν);
    Δ, K, lags, anchors and windows in sessions. Nothing here annualizes.

Labels (contract §0.5)
    ``KernelWeights``: none (a closed-form specification; units only). ``KernelPrediction`` and every
    ``ForecastResult``: ``"P-forecast:rfsv"`` (model_id ``"rfsv"``).

Forecaster and provider (contract RF7, VF7, VF12)
    ``RFSVForecaster(H=..., nu=..., params_provenance=...)`` uses fixed parameters. ``params_provenance`` is required
    with them: ``"given_ex_ante"`` (fixed before the sample; ``point_in_time`` follows the data) or ``"full_sample"``
    (estimated on the evaluated sample: every result has ``point_in_time=False`` and ``lookahead="full_sample"``).
    ``RFSVForecaster()`` estimates H and ν on trailing data: at the absolute anchors a_j = min_hurst_obs − 1 +
    j·refresh_every (series indices) the scaling fit (``roughvol.scaling.fit_scaling`` on log RV, imported when first
    needed) runs on [max(0, a − hurst_window + 1), a]; origin t uses the largest anchor a ≤ t. Results are a pure
    function of (data ≤ origin, origin index); fits are cached per (anchor, window bytes). Before index
    min_hurst_obs − 1 the result is NaN with code ``"insufficient_history"``; a trailing Ĥ outside
    ``HURST_GUARDRAIL`` (Ĥ ≤ 0 and Ĥ ≥ ½ included) gives NaN with code ``"h_outside_guardrail"``; with
    ``allow_h_outside_guardrail=True`` only an Ĥ outside (0, ½) is refused, with code ``"h_outside_domain"``; a
    non-finite or negative trailing ν̂ gives NaN with code ``"nu_outside_domain"``; a trailing window on which the
    scaling fit is undefined (e.g. a constant log RV stretch, m(q, Δ) = 0) gives NaN with code
    ``"scaling_fit_failed"`` and the fit's message in ``diagnostics["fit_error"]`` (VF7 (b)). Only a user-supplied
    H outside (0, ½), or outside the guardrail without ``allow_h_outside_guardrail=True``, raises. The forecaster
    ignores the evaluator's ``refit`` flag and has no ``lookahead`` argument: the paper's whole-sample Ĥ lives in
    ``roughvol.evaluate.backtest(lookahead="paper")`` and ``RFSVProvider(lookahead="paper")``; there a
    whole-sample Ĥ outside the guardrail (or (0, ½)), or a whole-sample fit that is undefined, raises ValueError
    naming ``rv`` (one estimate serves every
    origin, so no per-origin NaN can stand in for it).
    ``RFSVProvider(rv)`` maps the series dates to sessions (``volforecast.base.session_dates``), and at ``asof`` hands
    the forecaster the data up to the last session ≤ asof (that session is ``ForecastResult.origin``; VF12).

Validation
    Kernels refuse NaN / ±inf histories (ValueError naming ``log_rv``), bools, non-integer horizons and H outside
    (0, ½) (RF2, ERRATA RV-19: only this module restricts H). ``c_H`` follows R1 and propagates NaN cells. An E12
    exponent beyond the float range gives NaN with ``diagnostics["code"] = "overflow"`` (RF10), never a clipped
    value or a RuntimeWarning. A zero RV in a forecaster window or provider series raises naming ``rv`` (log RV is
    undefined; drop zero days with ``roughvol.adapters.prepare_rv`` first, RF11).

Sources: Phase 6 interface contract §0.3 RF1, RF2, RF5–RF7, RF10, RF11, VF6, VF7, VF12, VF14, §0.5, §8.1, §8.2
    (G08–G14b, RFSV forecaster / provider); SPEC_ROUGH_VOLATILITY §3.0, §3.5, §3.6, §5.3, §6.5, §6.7, §9.1;
    specs/COMPONENT_CATALOG.md RV.C04; IMPLEMENTATION_PLAN.md §4 Phase 6 (betainc buckets, K = 1000 renormalized,
    target = integrated variance over (t, t + Δ]), §7; docs/papers/2014-gjr-volatility-is-rough.md §5;
    ERRATA RV-01, RV-05, RV-11, RV-15, RV-16, RV-19, RV-27.

Limitations
    * ``"paper"`` assumes the infinite past is observed continuously: on daily data the exact conditional variance
      of the left-bucket kernel is larger, so the point forecast is low by 1.75% / 0.91% / 0.51% at Δ 1 / 5 / 20
      and the integrated total by 1.75% / 1.23% / 0.76% (H .14, ν .3, K 1000; ERRATA RV-01 clarification, contract
      G14b). ``"discrete"`` removes this for point-sampled fBM log variance; neither corrects the downward bias of
      ν̂ from proxy smoothing.
    * Left buckets are not the discrete optimum on point-sampled data (MSE/Δ^{2H} 0.7911 vs BLUP 0.749 at Δ 1,
      H .14), so the kernel can lose to AR / HAR at Δ 1 there (ERRATA RV-16, RV-11). Exact discrete-BLUP and
      centred-bucket weights are deferred (contract §14).
    * K = 1000 retains 0.9946 / 0.9849 / 0.9635 of the mass at Δ 1 / 5 / 20 (H .14); weights are renormalized, and
      shorter histories use the renormalized prefix (``short_history``). 0.95 retained mass at Δ 20 needs
      K ≥ 608 (H .14) / 930 (H .10) sessions, so early backtest origins always run on renormalized short kernels
      (ERRATA RV-05).
    * The trailing-H path depends on ``roughvol.scaling.fit_scaling`` (contract §7, gate G6); its user warnings
      (e.g. R² < 0.95, ERRATA RV-27) are recorded in the result's diagnostics, not re-emitted.
    * Kernel tables are cached per (H, Δ, K) (256 entries), the stacked path kernels of ``predict_total_variance``
      per (H, horizon, K) (32 entries) and discrete MSE prefixes per (H, Δ, K) (64 entries);
      the forecaster caches one fit per (anchor, window bytes) for its lifetime. The ``"discrete"`` prefixes cost
      one direct O(K²) convolution per (H, Δ, K) (≈ 0.3 ms at K 1000; meant for K up to a few thousand).
"""
from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import special

from .._util.arrays import as_float_array, to_output
from ..core.result import validate_measure
from ..core.snapshot import EMPTY
from ..data.schemas import RVSeries
from ..volforecast.base import ForecastInput, ForecastResult, session_date, session_dates

__all__ = [
    "DEFAULT_K", "HURST_GUARDRAIL", "CORRECTIONS", "PARAMS_PROVENANCES",
    "c_H", "kernel_weights", "KernelWeights", "predict_log_var", "predict_variance", "predict_total_variance",
    "KernelPrediction", "RFSVForecaster", "RFSVProvider",
]

#: kernel truncation in sessions (IMPLEMENTATION_PLAN §7; contract RF5)
DEFAULT_K = 1000
#: open interval a trailing Ĥ (and, without the override, a user-supplied H) must lie in (spec §6.3; contract RF7)
HURST_GUARDRAIL = (0.02, 0.45)
#: E12 convexity corrections (contract RF6)
CORRECTIONS: tuple[str, ...] = ("paper", "discrete")
#: provenance of given (H, ν) (contract RF7)
PARAMS_PROVENANCES: tuple[str, ...] = ("given_ex_ante", "full_sample")

#: the Δ grid of the trailing scaling fit; equals ``roughvol.scaling.DEFAULT_DELTAS`` (contract §7.1), kept here so
#: that this module does not import ``scaling`` at module level
_DEFAULT_SCALING_DELTAS: tuple[int, ...] = tuple(range(1, 31))
#: RF14: the scaling fit needs at least this many observations per largest Δ
_MIN_OBS_PER_DELTA = 10

_MODEL_ID = "rfsv"
_MEASURE = "P-forecast:" + _MODEL_ID
_LOGNORMAL_RULE = "lognormal: exp(m + v/2)"
_BIASED_RULE = "exp(m), biased low"

_KW_UNITS: Mapping[str, str] = MappingProxyType({
    "weights": "dimensionless (renormalized weight of s_{t-k}, k = 0..K_used-1; sums to 1)",
    "raw_mass": "dimensionless (normalized E11 kernel mass of lags 0..K_used-1 before renormalization, "
                "W(K_used/delta))",
    "K": "sessions (truncation: number of lags)",
    "K_used": "sessions (lags used = min(K, n_hist))",
    "H": "dimensionless (Hurst exponent)",
    "delta": "sessions (forecast horizon)",
    "renormalized": "flag (weights divided by raw_mass)",
    "short_history": "flag (K_used < K)",
})

_KP_UNITS_COMMON: Mapping[str, str] = MappingProxyType({
    "short_history": "flag per origin (lags available < K)",
    "raw_mass": "dimensionless per origin (kernel mass of the lags used, W(K_used/delta), before renormalization)",
    "delta": "sessions (forecast horizon)",
    "H": "dimensionless (Hurst exponent)",
})
_KP_VALUE_UNITS = {
    "log_var": "log of decimal^2 per session (E_t log sigma^2_{t+delta} = E_t log RV_{t+delta}, origin t)",
    "variance": "decimal^2 per session (E_t sigma^2_{t+delta}, origin t; unannualized)",
}
_FR_UNITS: Mapping[str, str] = MappingProxyType({
    "params": "H dimensionless (Hurst exponent); nu per session^H on the log sigma scale (contract §0.5)",
})


# --------------------------------------------------------------------------------------------- #
# validation helpers (private)
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_))


def _real(x: Any, name: str, *, lower: float | None = None) -> float:
    """A finite real scalar as a Python float (bools, None, strings, NaN and ±inf refused; D-inf)."""
    if isinstance(x, np.ndarray) and x.ndim == 0 and x.dtype.kind in "iuf":
        x = x[()]
    if x is None or _is_bool(x) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {_short(x)}")
    v = float(x)
    if math.isinf(v):
        raise ValueError(f"{name} must not be +/-inf (contract §0.2 D-inf), got {v!r}")
    if math.isnan(v):
        raise ValueError(f"{name} must not be NaN")
    if lower is not None and v < lower:
        raise ValueError(f"{name} must be >= {lower}, got {v!r}")
    return v


def _int(x: Any, name: str, *, lower: int = 1) -> int:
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


def _hurst(H: Any, name: str = "H") -> float:
    """H in (0, ½) strictly: the forecast kernel's domain (contract RF2; ERRATA RV-19)."""
    try:
        v = _real(H, name)
    except ValueError as exc:
        raise ValueError(f"{exc} (H must lie in (0, 1/2) for the forecast kernel)") from None
    if not 0.0 < v < 0.5:
        raise ValueError(f"{name} must lie in (0, 1/2) for the forecast kernel (contract RF2; ERRATA RV-19: the "
                         f"betainc / cos(H pi) normalization is singular at 1/2), got {v!r}")
    return v


def _correction(x: Any) -> str:
    if not isinstance(x, str) or x not in CORRECTIONS:
        raise ValueError(f"correction must be one of {CORRECTIONS} (contract RF6), got {_short(x)}")
    return x


def _asarray(x: Any, name: str) -> np.ndarray:
    """``np.asarray`` whose failures (ragged nesting, unconvertible objects) raise ValueError naming ``name``."""
    if isinstance(x, np.ndarray):
        return x
    try:
        return np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be real-numeric (a float or a rectangular array of floats), got "
                         f"{_short(x)}") from None


def _history(x: Any, name: str = "log_rv") -> np.ndarray:
    """A non-empty 1-D finite float64 history (NaN raises, ±inf raises, bools refused)."""
    if x is None:
        raise ValueError(f"{name} must be a 1-D array of log realized variances, got None")
    raw = _asarray(x, name)
    if raw.dtype.kind == "b":
        raise ValueError(f"{name} must hold real numbers, not bools")
    try:
        a = as_float_array(raw, name)
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D (one history, most recent last), got shape {a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    bad = ~np.isfinite(a)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        kind = "NaN" if np.isnan(a[i]) else "+/-inf (contract §0.2 D-inf; a zero RV gives log RV = -inf)"
        raise ValueError(f"{name} must be finite: {kind} at index {i} (drop missing days explicitly, e.g. "
                         "roughvol.adapters.prepare_rv; contract RF11)")
    return a


def _freeze(x: Any) -> Any:
    """Read-only deep copy of a diagnostics tree (mappings, sequences, ndarrays)."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        a = x.copy()
        a.setflags(write=False)
        return a
    return x


def _ro(a: np.ndarray) -> np.ndarray:
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


# --------------------------------------------------------------------------------------------- #
# c(H) and the kernel tables
# --------------------------------------------------------------------------------------------- #
def c_H(H: Any) -> Any:
    """E12 constant c(H) = Γ(3/2 − H) / (Γ(H + ½) Γ(2 − 2H)), H ∈ (0, ½) [R-exact].

    Evaluated in log space (``scipy.special.gammaln``). R1: 0-d input gives a Python float, any ndim ≥ 1 input an
    array of its shape. NaN cells propagate; ±inf, bools, None and non-numeric input raise ValueError naming ``H``;
    any cell outside (0, ½) raises (contract RF2; c(H) → 1 as H → ½, spec §3.6). c(.14) = 0.6947076307.
    Sources: spec §3.6 E12; catalog RV.C04; ERRATA RV-01 (c assumes continuous observation of the whole past).
    """
    if H is None:
        raise ValueError("H must be real-numeric, got None")
    raw = _asarray(H, "H")
    if raw.dtype.kind == "b":
        raise ValueError("H must be real-numeric, not bool")
    scalar = raw.ndim == 0
    h = as_float_array(raw, "H")
    if np.isinf(h).any():
        raise ValueError("H must not be +/-inf (contract §0.2 D-inf)")
    with np.errstate(invalid="ignore"):
        bad = ~np.isnan(h) & ~((h > 0.0) & (h < 0.5))
    if bad.any():
        v = float(h[bad].ravel()[0])
        raise ValueError(f"H must lie in (0, 1/2) for the forecast kernel (contract RF2; ERRATA RV-19), got {v!r}")
    out = np.exp(special.gammaln(1.5 - h) - special.gammaln(h + 0.5) - special.gammaln(2.0 - 2.0 * h))
    return to_output(out, scalar)


@functools.lru_cache(maxsize=256)
def _kernel_table(H: float, delta: int, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(raw masses w_k, k < K; their cumulative sums; Wc(k/Δ), k ≤ K), read-only, cached per (H, Δ, K) (RF5)."""
    x = np.arange(K + 1, dtype=np.float64) / float(delta)
    wc = special.betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + x))
    raw = wc[:-1] - wc[1:]
    cum = np.cumsum(raw)
    for a in (raw, cum, wc):
        a.setflags(write=False)
    return raw, cum, wc


@functools.lru_cache(maxsize=32)
def _kernel_stack(H: float, horizon: int, K: int) -> tuple[np.ndarray, np.ndarray]:
    """(raw masses, cumulative masses), each (horizon, K) with row j − 1 the kernel of horizon j (read-only; the rows
    are ``_kernel_table``'s), cached per (H, horizon, K) so a path forecast is one matrix-vector product."""
    raw = np.empty((horizon, K))
    cum = np.empty((horizon, K))
    for j in range(1, horizon + 1):
        r, c, _ = _kernel_table(H, j, K)
        raw[j - 1], cum[j - 1] = r, c
    raw.setflags(write=False)
    cum.setflags(write=False)
    return raw, cum


@functools.lru_cache(maxsize=64)
def _mse_prefix(H: float, delta: int, K: int) -> np.ndarray:
    """MSE_unit of the renormalized prefix of length L, L = 1..K (index L − 1), point-sampled variogram G(n) = n^{2H}."""
    raw, cum, _ = _kernel_table(H, delta, K)
    j = np.arange(K, dtype=np.float64)
    a = np.cumsum(raw * (delta + j) ** (2.0 * H))
    g = j ** (2.0 * H)                                          # g[0] = 0: the diagonal does not contribute
    c = np.convolve(raw, g)[:K]                                 # c[m] = sum_{k < m} raw_k g(m - k)
    q = np.cumsum(2.0 * raw * c)
    out = a / cum - 0.5 * q / (cum * cum)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, kw_only=True, eq=False)
class KernelWeights:
    """Renormalized E11 bucket weights for one horizon (contract §8.1). Label: none (a specification; units only).

    ``weights`` (K_used,) read-only, Σ = 1; ``raw_mass`` W(K_used/Δ) retained before renormalization; ``K`` the
    truncation, ``K_used`` = min(K, n_hist); ``renormalized`` (always True in P6); ``short_history`` = K_used < K;
    ``diagnostics``: ``alignment`` ("left"), ``tail_mass`` Wc(K_used/Δ) by ``betainc`` (no cancellation).
    """

    weights: np.ndarray
    raw_mass: float
    K: int
    K_used: int
    renormalized: bool
    short_history: bool
    H: float
    delta: int
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)


def kernel_weights(H: Any, delta: Any, *, K: Any = DEFAULT_K, n_hist: Any = None,
                   alignment: str = "left") -> KernelWeights:
    """E11 bucket weights w_k = Wc(k/Δ) − Wc((k+1)/Δ), k < K_used = min(K, n_hist), renormalized to sum 1 [R-exact].

    Wc(x) = I_{1/(1+x)}(½ + H, ½ − H) (``betainc``; the complement form keeps far buckets accurate, ERRATA RV-15).
    The raw masses are cached per (H, Δ, K); a short history uses the prefix w[:K_used] divided by its cumulative
    sum W(K_used/Δ), which is ``raw_mass`` (RF5). H must lie in (0, ½) (RF2), ``delta`` and ``K`` are ints ≥ 1,
    ``n_hist`` None or an int ≥ 1; only ``alignment="left"`` (bucket k covers u ∈ [k/Δ, (k+1)/Δ), the paper's) is
    implemented in P6. Sources: spec §3.5, §6.5; catalog RV.C04; ERRATA RV-05, RV-15, RV-16.
    """
    H = _hurst(H)
    delta = _int(delta, "delta")
    K = _int(K, "K")
    if n_hist is not None:
        n_hist = _int(n_hist, "n_hist")
    if alignment != "left":
        raise ValueError(f"alignment must be 'left' (centred buckets are deferred, contract §14), got "
                         f"{_short(alignment)}")
    raw, cum, wc = _kernel_table(H, delta, K)
    used = K if n_hist is None else min(K, n_hist)
    mass = float(cum[used - 1])
    return KernelWeights(weights=_ro(raw[:used] / mass), raw_mass=mass, K=K, K_used=used, renormalized=True,
                         short_history=used < K, H=H, delta=delta, units=_KW_UNITS,
                         diagnostics=MappingProxyType({"alignment": "left", "tail_mass": float(wc[used])}))


# --------------------------------------------------------------------------------------------- #
# E11 / E12 forecasts
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class KernelPrediction:
    """Kernel forecasts at every origin t of a history (contract §8.1). Label ``"P-forecast:rfsv"``.

    ``values`` (n,): ŝ_{t+Δ} (``kind="log_var"``) or E_t σ²_{t+Δ} (``kind="variance"``), aligned to the origin index
    t; ``short_history`` (n,) bool; ``raw_mass`` (n,) the kernel mass of the lags used at each origin. Arrays are
    read-only. ``diagnostics``: K, alignment, n_short_history and, for variances, correction, nu_log_sigma,
    half_variance (v/2, per origin), mse_unit (``"discrete"``), variance_rule, and on overflow code / n_overflow /
    first_overflow_index.
    """

    values: np.ndarray
    short_history: np.ndarray
    raw_mass: np.ndarray
    delta: int
    H: float
    kind: str
    measure: str = _MEASURE
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        validate_measure(self.measure)


def _shat_all(s: np.ndarray, H: float, delta: int, K: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """ŝ at every origin by one ``np.convolve`` with per-origin renormalization; (shat, lags used, raw mass)."""
    raw, cum, _ = _kernel_table(H, delta, K)
    n = s.size
    used = np.minimum(np.arange(1, n + 1), K)
    num = np.convolve(s, raw[:min(K, n)])[:n]
    mass = cum[used - 1]
    return num / mass, used, mass


def _exp_checked(expo: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """exp with overflow → NaN (RF10): (values, overflow mask), never a warning or an inf."""
    with np.errstate(over="ignore", under="ignore", invalid="ignore"):
        out = np.exp(expo)
    bad = ~np.isfinite(out)
    out[bad] = np.nan
    return out, bad


def _overflow_diag(bad: np.ndarray) -> dict[str, Any]:
    if not bad.any():
        return {"n_overflow": 0}
    return {"code": "overflow", "n_overflow": int(bad.sum()), "first_overflow_index": int(np.flatnonzero(bad)[0])}


def _half_variance_paper(H: float, nu: float, horizons: np.ndarray) -> np.ndarray:
    """v/2 = 2 c(H) ν² Δ^{2H} (overflow of ν² gives inf, reported downstream as an E12 overflow)."""
    with np.errstate(over="ignore"):
        return 2.0 * c_H(H) * np.square(np.float64(nu)) * horizons.astype(np.float64) ** (2.0 * H)


def predict_log_var(log_rv: Any, *, H: Any, delta: Any, K: Any = DEFAULT_K) -> KernelPrediction:
    """E11 log-variance forecast ŝ_{t+Δ} = Σ_{k<L_t} w_k s_{t−k} / W(L_t/Δ), L_t = min(K, t + 1), at every origin t.

    ``log_rv`` is the history s = log RV (most recent last; NaN or ±inf raise naming ``log_rv``). Computed with one
    ``np.convolve`` and the per-origin cumulative mass (the RF5 prefix rule), never a per-origin Python loop.
    Returns a ``KernelPrediction`` (``kind="log_var"``) labelled ``"P-forecast:rfsv"`` [R-exact]. A constant history
    is a fixed point. Sources: spec §3.5, §6.5; catalog RV.C04; ERRATA RV-15.
    """
    s = _history(log_rv)
    H = _hurst(H)
    delta = _int(delta, "delta")
    K = _int(K, "K")
    shat, used, mass = _shat_all(s, H, delta, K)
    short = used < K
    return KernelPrediction(values=_ro(shat), short_history=_ro(short), raw_mass=_ro(mass), delta=delta, H=H,
                            kind="log_var", units=MappingProxyType({"values": _KP_VALUE_UNITS["log_var"],
                                                                    **_KP_UNITS_COMMON}),
                            diagnostics=_freeze({"K": K, "alignment": "left", "n_short_history": int(short.sum())}))


def predict_variance(log_rv: Any, *, H: Any, nu_log_sigma: Any, delta: Any, K: Any = DEFAULT_K,
                     correction: str = "paper") -> KernelPrediction:
    """E12 variance forecast E_t σ²_{t+Δ} = exp(ŝ_{t+Δ} + v/2) at every origin t.

    ``"paper"`` (default, [R-exact]): v/2 = 2c(H)ν²Δ^{2H}. ``"discrete"`` ([X]): v/2 = 2ν²MSE_unit(w_t, Δ, H), the exact
    prediction-error variance of the weights actually used at origin t (short-history prefixes included; recorded
    in ``diagnostics["mse_unit"]``). ``nu_log_sigma`` ≥ 0 is ν on the log σ scale (spec §3.0). An exponent beyond the
    float range gives NaN with ``diagnostics["code"] = "overflow"`` (RF10). Returns a ``KernelPrediction``
    (``kind="variance"``). Sources: spec §3.6, §6.5; ERRATA RV-01 (the paper constant assumes continuous
    observation; on daily data it is low by 1.75% / 0.91% / 0.51% at Δ 1 / 5 / 20, H .14, ν .3).
    """
    s = _history(log_rv)
    H = _hurst(H)
    nu = _real(nu_log_sigma, "nu_log_sigma", lower=0.0)
    delta = _int(delta, "delta")
    K = _int(K, "K")
    correction = _correction(correction)
    shat, used, mass = _shat_all(s, H, delta, K)
    diag: dict[str, Any] = {"K": K, "alignment": "left", "n_short_history": int((used < K).sum()),
                            "correction": correction, "nu_log_sigma": nu, "variance_rule": _LOGNORMAL_RULE}
    if correction == "paper":
        half = float(_half_variance_paper(H, nu, np.array([delta]))[0])
        diag["half_variance"] = half
        expo = shat + half
    else:
        mse = _mse_prefix(H, delta, K)[used - 1]
        with np.errstate(over="ignore"):
            half_arr = 2.0 * np.square(np.float64(nu)) * mse
        diag["mse_unit"] = mse
        diag["half_variance"] = half_arr
        expo = shat + half_arr
    values, bad = _exp_checked(expo)
    diag.update(_overflow_diag(bad))
    return KernelPrediction(values=_ro(values), short_history=_ro(used < K), raw_mass=_ro(mass), delta=delta, H=H,
                            kind="variance", units=MappingProxyType({"values": _KP_VALUE_UNITS["variance"],
                                                                     **_KP_UNITS_COMMON}),
                            diagnostics=_freeze(diag))


def predict_total_variance(log_rv: Any, *, H: Any, nu_log_sigma: Any, horizon: Any, K: Any = DEFAULT_K,
                           correction: str = "paper", return_info: bool = False) -> tuple:
    """Forecast of the integrated variance over the sessions (t, t + horizon] at the LAST origin t of ``log_rv``.

    path_j = E_t σ²_{t+j} = exp(ŝ_{t+j} + v_j/2), j = 1..horizon, with one kernel per j (``"paper"``:
    v_j/2 = 2c(H)ν²j^{2H}; ``"discrete"`` [X]: 2ν²MSE_unit(w_j, j, H)), and total = cumsum(path), the forecast of
    Σ_{s=t+1}^{t+h} σ²_s (IMPLEMENTATION_PLAN §4 Phase 6 target). Returns ``(path, total)`` float64 arrays of shape
    (horizon,), or ``(path, total, info)`` with ``return_info=True`` (keyword-only addition): ``info`` holds
    log_variance (ŝ_{t+j}), half_variance (v_j/2), raw_mass (per j), K, K_used, short_history, correction,
    variance_rule, mse_unit (``"discrete"``), n_overflow and, on overflow, code ``"overflow"`` (the overflowing
    cells and every later total are NaN; RF10). Sources: spec §3.5–§3.6; contract §8.1, G14b; ERRATA RV-01.
    """
    s = _history(log_rv)
    H = _hurst(H)
    nu = _real(nu_log_sigma, "nu_log_sigma", lower=0.0)
    horizon = _int(horizon, "horizon")
    K = _int(K, "K")
    correction = _correction(correction)
    want_info = _flag(return_info, "return_info")
    used = min(K, s.size)
    s_rev = s[::-1][:used]                                      # s_{t-k}, k = 0..used-1
    js = np.arange(1, horizon + 1)
    raw_stack, cum_stack = _kernel_stack(H, horizon, K)         # one kernel per j, cached per (H, horizon, K)
    raw_mass = cum_stack[:, used - 1].copy()
    m = (raw_stack[:, :used] @ s_rev) / raw_mass
    mse = None
    if correction == "discrete":
        mse = np.array([_mse_prefix(H, int(j), K)[used - 1] for j in js])
    if mse is None:
        half = _half_variance_paper(H, nu, js)
    else:
        with np.errstate(over="ignore"):
            half = 2.0 * np.square(np.float64(nu)) * mse
    path, bad = _exp_checked(m + half)
    total = np.cumsum(path)
    if not want_info:
        return path, total
    info: dict[str, Any] = {"log_variance": m, "half_variance": half, "raw_mass": raw_mass, "K": K, "K_used": used,
                            "short_history": used < K, "correction": correction, "variance_rule": _LOGNORMAL_RULE,
                            **_overflow_diag(bad)}
    if mse is not None:
        info["mse_unit"] = mse
    return path, total, info


# --------------------------------------------------------------------------------------------- #
# the trailing scaling fit (gate G6 dependency, imported lazily)
# --------------------------------------------------------------------------------------------- #
def _scaling_fit(log_rv: np.ndarray, *, deltas: tuple[int, ...]) -> tuple[float, float, dict[str, Any]]:
    """(Ĥ, ν̂ on the log σ scale, info) from ``roughvol.scaling.fit_scaling`` on a log RV window (RF7).

    The scaling module is imported here, not at module level, so that the kernel and the fixed-H forecaster do not
    depend on it. User warnings of the fit (e.g. R² < 0.95, ERRATA RV-27) are recorded in ``info["fit_warnings"]``
    instead of being re-emitted at every anchor; RuntimeWarnings are not captured.
    """
    from .scaling import fit_scaling

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", UserWarning)
        fit = fit_scaling(log_rv, input_scale="log_rv", deltas=deltas)
    msgs = tuple(str(w.message) for w in caught if issubclass(w.category, UserWarning))
    for w in caught:                                            # anything else goes back to the caller's filters
        if not issubclass(w.category, UserWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    info = {"fit_warnings": msgs, "forecast_ok": bool(getattr(fit, "forecast_ok", True)), "n": int(log_rv.size)}
    return float(fit.H), float(fit.nu), info


# --------------------------------------------------------------------------------------------- #
# RFSVForecaster
# --------------------------------------------------------------------------------------------- #
class RFSVForecaster:
    """The RFSV kernel forecaster on realized-variance windows (``volforecast.base.Forecaster``; contract §8.1, RF7).

    ``forecast(window, horizon, *, refit)`` reads ``window.require_rv()`` (P-labelled RV; zero RV raises naming
    ``rv``), takes s = log RV and returns a ``ForecastResult`` (method ``"kernel"``, label ``"P-forecast:rfsv"``)
    with the per-session path exp(m_h + v_h/2) (VF6; exp(m_h) with ``bias_correction=False``), ``log_variance`` m_h
    and the cumulative total over (t, t + h]. The origin is ``window.origin_date`` when the window carries dates,
    else ``window.origin_index``. ``refit`` is ignored (RF7). See the module docstring for the parameter
    provenance, the trailing-H anchors and the NaN codes.

    Attributes (read-only): ``forecaster_id`` ("rfsv"), ``window`` ("expanding": the evaluator should pass every
    observation up to the origin), H, nu, params_provenance (``"given_ex_ante"``, ``"full_sample"`` or None for the
    trailing fit), K, correction, hurst_window, min_hurst_obs, refresh_every, scaling_deltas,
    allow_h_outside_guardrail, bias_correction.
    """

    forecaster_id = _MODEL_ID
    window = "expanding"

    def __init__(self, *, H: Any = None, nu: Any = None, params_provenance: Any = None, K: Any = DEFAULT_K,
                 correction: str = "paper", hurst_window: Any = 1000, min_hurst_obs: Any = 300,
                 refresh_every: Any = 20, scaling_deltas: Any = _DEFAULT_SCALING_DELTAS,
                 allow_h_outside_guardrail: Any = False, bias_correction: Any = True) -> None:
        allow = _flag(allow_h_outside_guardrail, "allow_h_outside_guardrail")
        self._bias_correction = _flag(bias_correction, "bias_correction")
        self._K = _int(K, "K")
        self._correction = _correction(correction)
        if (H is None) != (nu is None):
            missing = "nu" if nu is None else "H"
            raise ValueError(f"{missing} must be given with {'H' if missing == 'nu' else 'nu'}: H and nu are given "
                             "together (fixed parameters) or not at all (trailing fit) (contract RF7)")
        if H is not None:
            self._H = _hurst(H)
            lo, hi = HURST_GUARDRAIL
            if not allow and not lo < self._H < hi:
                raise ValueError(f"H = {self._H!r} lies outside the guardrail {HURST_GUARDRAIL} (spec §6.3; contract "
                                 "RF7); pass allow_h_outside_guardrail=True to forecast with it")
            self._nu = _real(nu, "nu", lower=0.0)
            if not isinstance(params_provenance, str) or params_provenance not in PARAMS_PROVENANCES:
                raise ValueError(f"params_provenance must be one of {PARAMS_PROVENANCES} when H and nu are given "
                                 "(contract RF7: 'given_ex_ante' certifies values fixed before the sample, "
                                 f"'full_sample' marks in-sample estimates), got {_short(params_provenance)}")
            self._provenance: str | None = params_provenance
        else:
            if params_provenance is not None:
                raise ValueError(f"params_provenance applies to given H and nu only (the trailing fit is point in "
                                 f"time), got {_short(params_provenance)}")
            self._H = self._nu = None
            self._provenance = None
        self._allow = allow
        self._deltas = self._check_deltas(scaling_deltas)
        self._min_obs = _int(min_hurst_obs, "min_hurst_obs")
        need = _MIN_OBS_PER_DELTA * self._deltas[-1]
        if self._min_obs < need:
            raise ValueError(f"min_hurst_obs must be >= {_MIN_OBS_PER_DELTA} * max(scaling_deltas) = {need} (contract "
                             f"RF14), got {self._min_obs}")
        self._hurst_window = _int(hurst_window, "hurst_window")
        if self._hurst_window < self._min_obs:
            raise ValueError(f"hurst_window must be >= min_hurst_obs = {self._min_obs}, got {self._hurst_window}")
        self._refresh = _int(refresh_every, "refresh_every")
        self._fits: dict[tuple[int, int, bytes], tuple[float, float, Mapping[str, Any]]] = {}

    @staticmethod
    def _check_deltas(x: Any) -> tuple[int, ...]:
        err = ("scaling_deltas must be a strictly increasing sequence of at least three ints >= 1 (the scaling fit "
               f"needs three lags, roughvol.scaling.fit_scaling), got {_short(x)}")
        if isinstance(x, (str, bytes)) or x is None:
            raise ValueError(err)
        try:
            items = list(x)
        except TypeError:
            raise ValueError(err) from None
        if len(items) < 3 or any(_is_bool(d) or not isinstance(d, (int, np.integer)) or d < 1 for d in items):
            raise ValueError(err)
        out = tuple(int(d) for d in items)
        if any(b <= a for a, b in zip(out, out[1:])):
            raise ValueError(err)
        return out

    # read-only configuration
    H = property(lambda self: self._H, doc="given H (None for the trailing fit)")
    nu = property(lambda self: self._nu, doc="given nu on the log sigma scale (None for the trailing fit)")
    params_provenance = property(lambda self: self._provenance, doc="'given_ex_ante', 'full_sample' or None")
    K = property(lambda self: self._K, doc="kernel truncation (sessions)")
    correction = property(lambda self: self._correction, doc="E12 correction ('paper' or 'discrete')")
    hurst_window = property(lambda self: self._hurst_window, doc="trailing fit window L_H (sessions)")
    min_hurst_obs = property(lambda self: self._min_obs, doc="first anchor + 1 (sessions)")
    refresh_every = property(lambda self: self._refresh, doc="anchor spacing (sessions)")
    scaling_deltas = property(lambda self: self._deltas, doc="Δ grid of the trailing scaling fit")
    allow_h_outside_guardrail = property(lambda self: self._allow, doc="guardrail override")
    bias_correction = property(lambda self: self._bias_correction, doc="exp(m + v/2) (True) or exp(m) (False)")

    def _labels(self) -> tuple[bool, str | None]:
        if self._provenance == "full_sample":
            return False, "full_sample"
        return True, None

    def _result(self, *, origin: Any, horizon: int, n_obs: int, variance: np.ndarray, log_variance: np.ndarray,
                H: float, nu: float, diagnostics: dict[str, Any]) -> ForecastResult:
        pit, lookahead = self._labels()
        return ForecastResult(origin=origin, horizons=np.arange(1, horizon + 1), variance=variance,
                              log_variance=log_variance, method="kernel", model_id=_MODEL_ID, measure=_MEASURE,
                              n_obs=n_obs, point_in_time=pit, lookahead=lookahead, params={"H": H, "nu": nu},
                              units=_FR_UNITS, diagnostics=diagnostics)

    def _base_diag(self) -> dict[str, Any]:
        return {"nu_scale": "log_sigma", "params_provenance": self._provenance or "trailing", "K": self._K,
                "correction": self._correction, "bias_correction": self._bias_correction,
                "variance_rule": _LOGNORMAL_RULE if self._bias_correction else _BIASED_RULE,
                "jensen_uncorrected": not self._bias_correction, "refit_ignored": True, "h_anchor": None,
                "h_window": None}

    def _nan(self, *, origin: Any, horizon: int, n_obs: int, code: str, H: float, nu: float,
             extra: dict[str, Any]) -> ForecastResult:
        """An all-NaN forecast with ``diagnostics["code"]`` (VF7 (b)); non-finite estimates appear as NaN in
        ``params`` and as given in ``diagnostics``."""
        nan = np.full(horizon, np.nan)
        diag = {**self._base_diag(), "H": H, "nu": nu, **extra, "code": code}
        return self._result(origin=origin, horizon=horizon, n_obs=n_obs, variance=nan, log_variance=nan,
                            H=H if math.isfinite(H) else math.nan, nu=nu if math.isfinite(nu) else math.nan,
                            diagnostics=diag)

    def _fit_at(self, a: int, lo: int, s_fit: np.ndarray) -> tuple[float, float, Mapping[str, Any]]:
        """The trailing scaling fit at anchor ``a``, cached. A window on which the fit is undefined (e.g. a
        constant log RV stretch: m(q, Δ) = 0) is recorded as (NaN, NaN, info with ``fit_error``) and cached too, so
        that origin gives NaN with code ``scaling_fit_failed`` and the run continues (RF7 / VF7 (b))."""
        key = (a, lo, s_fit.tobytes())
        hit = self._fits.get(key)
        if hit is None:
            try:
                H, nu, info = _scaling_fit(s_fit, deltas=self._deltas)
            except ValueError as exc:
                H, nu, info = math.nan, math.nan, {"fit_error": str(exc), "n": int(s_fit.size)}
            hit = (float(H), float(nu), _freeze(info))
            self._fits[key] = hit
        return hit

    def forecast(self, window: ForecastInput, horizon: int, *, refit: bool) -> ForecastResult:
        """The RFSV forecast over (t, t + horizon] at the window's origin t (see the class docstring)."""
        if not isinstance(window, ForecastInput):
            raise ValueError(f"window must be a volforecast.base.ForecastInput, got {type(window).__name__}")
        horizon = _int(horizon, "horizon")
        _flag(refit, "refit")
        rv = window.require_rv(who=self.forecaster_id)
        if (rv <= 0.0).any():
            i = int(np.flatnonzero(rv <= 0.0)[0])
            raise ValueError(f"rv must be > 0 for a log-space forecast (log RV undefined at window position {i}); "
                             "drop zero days first (roughvol.adapters.prepare_rv zero_policy, contract RF11)")
        t = window.origin_index
        start = window.start_index
        origin = window.origin_date if window.dates is not None else t
        used = min(self._K, rv.size)
        first_obs = t - used + 1
        extra: dict[str, Any] = {}

        if self._H is not None:
            H, nu = self._H, self._nu
        else:
            first = self._min_obs - 1
            if t < first:
                return self._nan(origin=origin, horizon=horizon, n_obs=0, code="insufficient_history", H=math.nan,
                                 nu=math.nan, extra={"first_anchor": first})
            a = first + ((t - first) // self._refresh) * self._refresh
            lo = max(max(0, a - self._hurst_window + 1), start)
            extra.update(h_anchor=a, h_window=(lo, a), h_window_truncated=lo > max(0, a - self._hurst_window + 1))
            if a - lo + 1 < self._min_obs:
                return self._nan(origin=origin, horizon=horizon, n_obs=0, code="insufficient_history", H=math.nan,
                                 nu=math.nan, extra=extra)
            s_fit = np.log(rv[lo - start:a - start + 1])
            H, nu, fit_info = self._fit_at(a, lo, s_fit)
            extra["fit"] = fit_info
            first_obs = min(first_obs, lo)
            if "fit_error" in fit_info:
                extra["fit_error"] = fit_info["fit_error"]
                return self._nan(origin=origin, horizon=horizon, n_obs=t - first_obs + 1,
                                 code="scaling_fit_failed", H=H, nu=nu, extra=extra)
            gl, gh = HURST_GUARDRAIL
            # the guardrail contains (0, ½)'s complement, so without the override every out-of-range Ĥ (NaN
            # included) carries the guardrail's code; "h_outside_domain" only arises with the override (RF7)
            if not self._allow and not gl < H < gh:
                return self._nan(origin=origin, horizon=horizon, n_obs=t - first_obs + 1,
                                 code="h_outside_guardrail", H=H, nu=nu, extra=extra)
            if not 0.0 < H < 0.5:
                return self._nan(origin=origin, horizon=horizon, n_obs=t - first_obs + 1, code="h_outside_domain",
                                 H=H, nu=nu, extra=extra)
            if not (math.isfinite(nu) and nu >= 0.0):
                return self._nan(origin=origin, horizon=horizon, n_obs=t - first_obs + 1, code="nu_outside_domain",
                                 H=H, nu=nu, extra=extra)

        s = np.log(rv[rv.size - used:])
        path, _, info = predict_total_variance(s, H=H, nu_log_sigma=nu, horizon=horizon, K=self._K,
                                               correction=self._correction, return_info=True)
        m = info["log_variance"]
        if self._bias_correction:
            variance, bad = path, np.isnan(path)
        else:
            variance, bad = _exp_checked(m)
        diag = {**self._base_diag(), "H": H, "nu": nu, **extra, "K_used": used, "short_history": used < self._K,
                "raw_mass": info["raw_mass"], "half_variance": info["half_variance"], "n_overflow": int(bad.sum())}
        if "mse_unit" in info:
            diag["mse_unit"] = info["mse_unit"]
        if bad.any():
            diag["code"] = "overflow"
        return self._result(origin=origin, horizon=horizon, n_obs=t - first_obs + 1, variance=variance,
                            log_variance=m, H=H, nu=nu, diagnostics=diag)


def _full_sample_forecaster(log_rv: np.ndarray, forecaster_kwargs: Mapping[str, Any],
                            name: str = "rv") -> tuple[RFSVForecaster, dict[str, Any]]:
    """The paper look-ahead (spec §3.7 footnote 14; RF7): the scaling fit on the WHOLE log RV series, then
    ``RFSVForecaster(H=Ĥ, nu=ν̂, params_provenance="full_sample", **forecaster_kwargs)``.

    Shared by ``RFSVProvider(lookahead="paper")`` and ``roughvol.evaluate.backtest(lookahead="paper")``. H, nu and
    params_provenance may not be in ``forecaster_kwargs``. A whole-sample Ĥ outside ``HURST_GUARDRAIL`` (without
    ``allow_h_outside_guardrail=True``) or outside (0, ½), or a non-finite / negative ν̂, raises ValueError naming
    ``name``: the series itself does not support a kernel forecast (there is no per-origin NaN to fall back on,
    because the estimate is used at every origin). Returns (forecaster, fit info with H_hat, nu_hat added).
    """
    given = sorted(k for k in ("H", "nu", "params_provenance") if k in forecaster_kwargs)
    if given:
        raise ValueError(f"lookahead='paper' estimates H and nu on the whole series; do not pass {given}")
    deltas = RFSVForecaster._check_deltas(forecaster_kwargs.get("scaling_deltas", _DEFAULT_SCALING_DELTAS))
    if log_rv.size < _MIN_OBS_PER_DELTA * deltas[-1]:
        raise ValueError(f"{name} has {log_rv.size} observations; the whole-sample scaling fit needs at least "
                         f"{_MIN_OBS_PER_DELTA} * max(scaling_deltas) = {_MIN_OBS_PER_DELTA * deltas[-1]} (contract "
                         "RF14)")
    try:
        H_hat, nu_hat, info = _scaling_fit(log_rv, deltas=deltas)
    except ValueError as exc:                                   # e.g. a constant series: m(q, Δ) = 0
        raise ValueError(f"{name}: the whole-sample scaling fit failed: {exc}") from None
    info = {**info, "H_hat": H_hat, "nu_hat": nu_hat}
    allow = forecaster_kwargs.get("allow_h_outside_guardrail", False)
    lo, hi = HURST_GUARDRAIL
    if not 0.0 < H_hat < 0.5 or (allow is not True and not lo < H_hat < hi):
        raise ValueError(f"{name}: the whole-sample Hurst estimate {H_hat!r} lies outside "
                         f"{'(0, 1/2)' if allow is True else f'the guardrail {HURST_GUARDRAIL}'} (contract RF2, "
                         "RF7); the series does not support the RFSV kernel forecast"
                         + ("" if allow is True else " (allow_h_outside_guardrail=True overrides the guardrail "
                                                     "inside (0, 1/2))"))
    if not (math.isfinite(nu_hat) and nu_hat >= 0.0):
        raise ValueError(f"{name}: the whole-sample vol-of-vol estimate {nu_hat!r} is not a finite value >= 0")
    return RFSVForecaster(H=H_hat, nu=nu_hat, params_provenance="full_sample", **forecaster_kwargs), info


# --------------------------------------------------------------------------------------------- #
# RFSVProvider
# --------------------------------------------------------------------------------------------- #
class RFSVProvider:
    """The RFSV forecast as a ``volforecast.base.PForecastProvider`` over an ``RVSeries`` (contract §8.1, VF12, RF7).

    ``rv`` must be an ``RVSeries`` labelled ``"P"`` with positive values (zero days raise naming ``rv``: drop them
    with ``roughvol.adapters.prepare_rv``). Its dates map to sessions by ``session_dates`` (the UTC date of each
    stamp, VF12). ``forecast(asof, horizon_sessions)`` takes the last session ≤ asof as the origin t (an asof
    before the first session, or an intraday instant, raises naming ``asof``) and returns the forecaster's
    ``ForecastResult`` on the data up to t only, with ``diagnostics`` provider_id, asof and provider_lookahead
    added. Statelessness (call-order invariance) is inherited from ``RFSVForecaster``.

    ``lookahead=None`` builds ``RFSVForecaster(**forecaster_kwargs)`` (trailing H by default). ``lookahead="paper"``
    runs the scaling fit once on the whole series at construction (spec §3.7 footnote 14) and builds
    ``RFSVForecaster(H=Ĥ, nu=ν̂, params_provenance="full_sample", **forecaster_kwargs)`` (``point_in_time=False``);
    H, nu and params_provenance may not be passed then.
    """

    def __init__(self, rv: Any, *, provider_id: str = "rfsv", lookahead: Any = None,
                 **forecaster_kwargs: Any) -> None:
        if not isinstance(rv, RVSeries):
            raise ValueError(f"rv must be a dlab.data.RVSeries (daily unannualized realized variance), got "
                             f"{type(rv).__name__}")
        if rv.measure != "P":
            raise ValueError(f"rv must be P-labelled for a P-measure forecast (contract VF7), got {rv.measure!r}")
        values = np.asarray(rv.values, dtype=np.float64)
        if values.size == 0:
            raise ValueError("rv must not be empty")
        if (values <= 0.0).any():
            i = int(np.flatnonzero(values <= 0.0)[0])
            raise ValueError(f"rv must be > 0 for a log-space forecast (zero RV at index {i}); drop zero days with "
                             "roughvol.adapters.prepare_rv (contract RF11)")
        if not isinstance(provider_id, str) or not provider_id or any(c.isspace() for c in provider_id):
            raise ValueError(f"provider_id must be a non-empty str without whitespace, got {_short(provider_id)}")
        if lookahead is not None and (not isinstance(lookahead, str) or lookahead != "paper"):
            raise ValueError(f"lookahead must be None or 'paper' (contract RF7), got {_short(lookahead)}")
        self._dates = session_dates(rv.dates, "rv")
        self._values = _ro(values)
        self._estimator = rv.estimator
        self._lookahead = lookahead
        self._fit_info: Mapping[str, Any] | None = None
        if lookahead == "paper":
            self._forecaster, info = _full_sample_forecaster(np.log(values), forecaster_kwargs)
            self._fit_info = _freeze(info)
        else:
            self._forecaster = RFSVForecaster(**forecaster_kwargs)
        self.provider_id = provider_id
        f = self._forecaster
        #: observations the forecaster can use at one origin (kernel lags; the trailing fit window plus one period)
        self._keep = max(f.K, f.hurst_window + f.refresh_every)

    lookahead = property(lambda self: self._lookahead, doc="None or 'paper'")
    forecaster = property(lambda self: self._forecaster, doc="the RFSVForecaster used")
    dates = property(lambda self: self._dates, doc="session dates of the series (read-only datetime64[D])")

    def forecast(self, asof: Any, horizon_sessions: int) -> ForecastResult:
        """The forecast from the last session ≤ ``asof`` over the next ``horizon_sessions`` sessions (VF12)."""
        a = session_date(asof, "asof")
        h = _int(horizon_sessions, "horizon_sessions")
        t = int(np.searchsorted(self._dates, a, side="right")) - 1
        if t < 0:
            raise ValueError(f"asof {a} is before the first RV session {self._dates[0]} of the provider series")
        lo = max(0, t + 1 - self._keep)                         # only data <= t; results do not depend on lo
        window = ForecastInput(origin_index=t, dates=self._dates[lo:t + 1], rv=self._values[lo:t + 1],
                               rv_estimator=self._estimator, rv_measure="P")
        fr = self._forecaster.forecast(window, h, refit=False)
        extra: dict[str, Any] = {"provider_id": self.provider_id, "asof": a, "provider_lookahead": self._lookahead}
        if self._fit_info is not None:
            extra["provider_fit"] = self._fit_info
        return replace(fr, diagnostics={**fr.diagnostics, **extra})
