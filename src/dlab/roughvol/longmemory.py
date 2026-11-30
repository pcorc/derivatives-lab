"""Spurious-long-memory diagnostics (paper §4; spec §3.9) and the E8 / E9 covariance structure [M] (catalog RV.C07;
renamed from the spec's ``diagnostics.py`` because ``dlab.diagnostics`` is a package, contract RF1).

Purpose
    Gatheral, Jaisson and Rosenbaum (2014, §4) show that two classical long-memory diagnostics cannot tell rough,
    short-memory volatility from long memory: the variance-of-sums scaling of Andersen et al. (procedure 1, Fig 4.1)
    and fractional differencing followed by an ACF with Bartlett bands (procedure 2, Fig 4.2). This module computes
    both on an RV / log σ series, plus the paper's covariance structure of log σ on Δ^{2H} (E8) and of
    log E[σ_{t+Δ}σ_t] (E9).

    ``vt_scan``              V(t), t = 1..t_max, and the slope of log V on log t (``VTScan``)
    ``fracdiff_weights``     π_0 = 1, π_j = π_{j−1}(j − 1 − d)/j (R1 over d)
    ``fracdiff``             (1 − L)^d x truncated at the available history (O(n log n))
    ``bartlett_se``          Bartlett standard errors of sample autocorrelations (additive helper)
    ``acf_bartlett``         ACF with Bartlett bands (``ACFBands``)
    ``covariance_structure`` E8 / E9 regressions on Δ^{2H} (``CovStructure``)

Equations (spec §3.9; paper §2.3, §4)
    V(t) = sample variance (ddof 1) of the overlapping sums S_j(t) = Σ_{i=j}^{j+t−1} RV_i, j = 0..N − t; OLS of
        log V(t) on log t (``econometrics.regression.ols``): slope, γ = 2 − slope (a long-memory reading of
        ρ(k) ~ k^{−γ}; iid gives slope ≈ 1, the paper's data and RFSV give ≈ 1.86, ERRATA RV-08).
    fracdiff: ε_t = Σ_{j=0}^{t} π_j z_{t−j}, z = x − x̄ by default (ERRATA RV-25: without demeaning the truncation
        transient −x̄·Σ_{j≤t}π_j dominates the ACF), by ``scipy.signal.fftconvolve``.
    Bartlett: SE_k = √((1 + 2Σ_{j=1}^{k−1} ρ̂_j²)/N), k ≥ 1 (ERRATA RV-20: ρ̂_0 is not in the sum); bands ±z·SE_k with
        z = Φ⁻¹(0.975); ρ̂ from ``econometrics.timeseries_tests.acf`` (the one ACF of dlab, EC1).
    E8: Cov(log σ_{t+Δ}, log σ_t) ≈ a − ½ν²Δ^{2H} (small α): the biased sample autocovariance (``acovf``) regressed
        on Δ^{2H} (never on log Δ); E9: log E[σ_{t+Δ}σ_t] = 2E log σ + Var + Cov(Δ), so log of the sample mean of
        σ_{t+Δ}σ_t on Δ^{2H} has the same slope. Both by ``econometrics.regression.ols`` with a constant.

Units
    RV: decimal² per session; V(t): decimal⁴ (variance of t-session sums); slopes of V dimensionless; log σ: log of
    decimal per session^½; autocovariances: squared log units; E9 products: decimal² per session; Δ, t, lags in
    sessions. The OLS standard errors are descriptive (overlapping sums and lags are dependent).

Labels (contract §0.5)
    ``VTScan``, ``ACFBands``, ``CovStructure``: ``"P"`` (statistics of observed or P-simulated data).

Validation
    Series must be 1-D and finite (NaN / ±inf raise naming the argument; contract RF11); RV ≥ 0; an ``RVSeries``
    must be labelled "P". A constant series raises (V(t) = 0, zero variance). ``t_max`` / ``nlags`` are ints in
    their stated ranges; H ∈ (0, 1); Δ grids are ≥ 3 distinct increasing ints in [1, n − 2].

Sources: Phase 6 interface contract §0.3 EC1, RF1, RF11, §0.5, §8.1, §8.2 (G25–G27, E8 structure);
    SPEC_ROUGH_VOLATILITY §3.9, §6.8, §9.1; specs/COMPONENT_CATALOG.md RV.C07; docs/papers/2014-gjr-volatility-is-rough.md
    §2.3, §4; ERRATA RV-08, RV-20, RV-25, RV-26.

Limitations
    * V(t) uses overlapping windows: the slope on iid input is slightly below 1 (0.9918 expected at N 3500, t ≤ 100)
      and one N = 3500 path has sd ≈ 0.06 (ERRATA RV-26); the RFSV slope is path dependent (1.68–1.86, RV-08).
    * Fig 4.2's whiteness is qualitative: on RFSV simulations the demeaned fractional difference still has 16–54%
      of lags 1..50 outside the Bartlett bands (max |ACF| 0.08–0.12, ERRATA RV-25).
    * E8 / E9 rest on the small-α limit of the fOU (αΔ ≪ 1); for αΔ not small the relation bends (ERRATA RV-17).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import signal, special

from .._util.arrays import as_float_array, to_output
from ..core.result import validate_measure
from ..core.snapshot import EMPTY
from ..data.schemas import RVSeries
from .forecast import _asarray, _freeze, _history, _int, _real, _ro, _short

__all__ = ["vt_scan", "VTScan", "fracdiff_weights", "fracdiff", "bartlett_se", "acf_bartlett", "ACFBands",
           "covariance_structure", "CovStructure"]

_Z975 = float(special.ndtri(0.975))

_VT_UNITS: Mapping[str, str] = MappingProxyType({
    "t": "sessions (window length of the overlapping sums)",
    "V": "squared units of rv per window (variance of the t-session sums; decimal^4 for RV in decimal^2)",
    "slope": "dimensionless (d log V / d log t)", "intercept": "log of the units of V",
    "slope_se": "dimensionless (descriptive OLS SE; overlapping sums are dependent)",
    "gamma": "dimensionless (2 - slope; the long-memory reading rho(k) ~ k^-gamma)", "r2": "dimensionless",
    "intercept_se": "log units (descriptive OLS SE of the intercept)", "n": "observations (sessions)",
    "t_max": "sessions (largest window length scanned)",
})
_ACF_UNITS: Mapping[str, str] = MappingProxyType({
    "lags": "sessions", "rho": "dimensionless (sample autocorrelation, lags 1..nlags)",
    "se": "dimensionless (Bartlett SE, sum over j = 1..k-1; ERRATA RV-20)", "upper": "dimensionless (z * se)",
    "lower": "dimensionless (-z * se)", "iid_band": "dimensionless (z / sqrt(N))",
    "z": "dimensionless (normal quantile of the band)",
    "share_outside": "dimensionless (fraction of lags outside the Bartlett band)",
    "max_abs_rho": "dimensionless", "n": "observations (sessions)",
})
_CS_UNITS: Mapping[str, str] = MappingProxyType({
    "deltas": "sessions (lag Delta)", "x": "sessions^(2H) (regressor Delta^(2H))",
    "autocov": "squared units of log sigma (biased sample autocovariance)",
    "mean_product": "decimal^2 per session (sample mean of sigma_{t+Delta} sigma_t)",
    "e8_slope": "squared log units per session^(2H) (approx. -nu^2 / 2)", "e8_intercept": "squared log units",
    "e9_slope": "log units per session^(2H)", "e9_intercept": "log of decimal^2 per session",
    "H": "dimensionless (Hurst exponent of the regressor Delta^(2H))", "e8_r2": "dimensionless",
    "e9_r2": "dimensionless", "n": "observations (sessions)",
})


def _rv_input(rv: Any) -> np.ndarray:
    if isinstance(rv, RVSeries):
        if rv.measure != "P":
            raise ValueError(f"rv must be a P-labelled series (statistics of observed data), got {rv.measure!r}")
        a = np.asarray(rv.values, dtype=np.float64)
    else:
        try:
            a = _history(rv, "rv")
        except ValueError as exc:
            raise ValueError(str(exc)) from None
    if (a < 0.0).any():
        raise ValueError(f"rv must be >= 0 (daily realized variance), got {float(a[a < 0.0][0])!r}")
    return a


def _ols_line(x: np.ndarray, y: np.ndarray, names: list[str]) -> tuple[float, float, float, float, float]:
    """(slope, intercept, slope SE, intercept SE, R²) by ``econometrics.regression.ols`` with a constant."""
    from ..econometrics.regression import ols

    res = ols(y, x[:, None], add_constant=True, names=names)
    return (float(res.params[1]), float(res.params[0]), float(res.bse[1]), float(res.bse[0]), float(res.r2))


# --------------------------------------------------------------------------------------------- #
# V(t)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class VTScan:
    """Variance-of-sums scan (spec §3.9 procedure 1). Label ``"P"``.

    ``t`` (t_max,) window lengths 1..t_max; ``V`` (t_max,); ``slope``, ``intercept`` (and their descriptive OLS SEs
    ``slope_se``, ``intercept_se``), ``r2``; ``gamma`` = 2 − slope; ``n``; ``t_max``; ``diagnostics``: regression,
    se_kind, iid_reference (slope ≈ 1), windows (n − t + 1 per t). Arrays read-only.
    """

    t: np.ndarray
    V: np.ndarray
    slope: float
    intercept: float
    slope_se: float
    intercept_se: float
    r2: float
    gamma: float
    n: int
    t_max: int
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _VT_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        validate_measure(self.measure)


def vt_scan(rv: Any, *, t_max: Any = 100) -> VTScan:
    """V(t) = sample variance (ddof 1) of the overlapping t-sums of ``rv``, t = 1..t_max, and the OLS slope of log V
    on log t (γ = 2 − slope) [M] (spec §3.9 procedure 1; ERRATA RV-08, RV-26).

    ``rv``: an ``RVSeries`` labelled "P" or a 1-D finite array ≥ 0 (N observations); ``t_max`` an int in [2, N − 2]
    (at least 3 sums per window length). A V(t) of 0 (constant input) raises naming rv. Returns a ``VTScan``.
    """
    a = _rv_input(rv)
    n = a.size
    if isinstance(t_max, (bool, np.bool_)) or not isinstance(t_max, (int, np.integer)):
        raise ValueError(f"t_max must be an int, got {_short(t_max)}")
    tm = int(t_max)
    if not 2 <= tm <= n - 2:
        raise ValueError(f"t_max must lie in [2, n - 2] = [2, {n - 2}] (at least 3 sums per window), got {tm}")
    if float(np.ptp(a)) == 0.0:                          # exact check: cumulative-sum rounding would hide it
        raise ValueError("rv is constant: V(t) = 0 and log V(t) is undefined")
    c = np.concatenate([[0.0], np.cumsum(a)])
    V = np.empty(tm)
    for t in range(1, tm + 1):
        V[t - 1] = np.var(c[t:] - c[:-t], ddof=1)
    if not (V > 0.0).all():
        raise ValueError("rv has a zero variance of sums (a constant series): log V(t) is undefined")
    t = np.arange(1, tm + 1)
    slope, icpt, sse, ise, r2 = _ols_line(np.log(t.astype(np.float64)), np.log(V), ["log_t"])
    return VTScan(t=_ro(t), V=_ro(V), slope=slope, intercept=icpt, slope_se=sse, intercept_se=ise, r2=r2,
                  gamma=2.0 - slope, n=n, t_max=tm,
                  diagnostics=_freeze({"regression": "OLS of log V(t) on log t (econometrics.regression.ols)",
                                       "se_kind": "ols_descriptive", "iid_reference": "slope ~ 1 (ERRATA RV-26: "
                                       "0.9918 expected at N 3500, t <= 100)", "windows": n - t + 1}))


# --------------------------------------------------------------------------------------------- #
# fractional differencing
# --------------------------------------------------------------------------------------------- #
def fracdiff_weights(d: Any, n: Any) -> np.ndarray:
    """Weights of (1 − L)^d: π_0 = 1, π_j = π_{j−1}(j − 1 − d)/j, j = 0..n − 1 [M].

    R1 over ``d`` with a trailing weight axis: a scalar d gives an (n,) array, an array d of shape S an array of
    shape S + (n,) (the weights are inherently a vector, so the output is always an array). NaN cells of d give
    NaN weights; ±inf, bools and None raise naming d; ``n`` is an int ≥ 1. π_j = Γ(j − d)/(Γ(−d)Γ(j + 1)) and
    Σ_{j=0}^{m} π_j = Γ(m + 1 − d)/(Γ(1 − d)Γ(m + 1)) (0.106298773939 at d 0.4, m 100).
    """
    if d is None or isinstance(d, (bool, np.bool_)):
        raise ValueError(f"d must be real-numeric, got {_short(d)}")
    raw = _asarray(d, "d")
    if raw.dtype.kind == "b":
        raise ValueError("d must be real-numeric, not bool")
    dv = as_float_array(raw, "d")
    if np.isinf(dv).any():
        raise ValueError("d must not be +/-inf (contract §0.2 D-inf)")
    m = _int(n, "n")
    j = np.arange(1, m, dtype=np.float64)
    steps = (j - 1.0 - dv[..., None]) / j
    first = np.where(np.isnan(dv), np.nan, 1.0)[..., None]          # a NaN cell of d is NaN throughout
    return np.concatenate([first, np.cumprod(steps, axis=-1)], axis=-1)


def fracdiff(x: Any, d: Any = 0.4, *, demean: bool = True) -> np.ndarray:
    """(1 − L)^d x truncated at the available history: ε_t = Σ_{j=0}^{t} π_j z_{t−j}, z = x − x̄ (``demean=True``,
    the default: ERRATA RV-25) or z = x [M]. O(n log n) by ``scipy.signal.fftconvolve``. ``x`` 1-D finite (NaN /
    ±inf raise naming x), ``d`` a finite real. Returns a new (n,) array (spec §3.9 procedure 2 uses d = 0.4 on
    log σ)."""
    try:
        xv = _history(x, "x")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    dv = _real(d, "d")
    if not isinstance(demean, (bool, np.bool_)):
        raise ValueError(f"demean must be a bool, got {_short(demean)}")
    z = xv - xv.mean() if demean else xv
    w = fracdiff_weights(dv, z.size)
    return np.asarray(signal.fftconvolve(z, w)[:z.size], dtype=np.float64)


# --------------------------------------------------------------------------------------------- #
# ACF with Bartlett bands
# --------------------------------------------------------------------------------------------- #
def bartlett_se(rho: Any, n: Any) -> np.ndarray:
    """Bartlett standard errors SE_k = √((1 + 2Σ_{j=1}^{k−1} ρ_j²)/N), k = 1..len(rho), for ``rho`` = (ρ_1, ρ_2, …)
    (ρ_0 excluded; ERRATA RV-20) [M] (additive helper). ρ̂ = (0.5, 0.25, 0.125), N 100 → 0.1 / 0.12247 / 0.12748.
    ``rho`` 1-D finite; ``n`` an int ≥ 1. Returns a new array."""
    try:
        r = _history(rho, "rho")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    N = _int(n, "n")
    cum = np.concatenate([[0.0], np.cumsum(r[:-1] ** 2)])
    return np.sqrt((1.0 + 2.0 * cum) / float(N))


@dataclass(frozen=True, kw_only=True, eq=False)
class ACFBands:
    """Sample ACF with Bartlett bands (spec §3.9 procedure 2). Label ``"P"``.

    ``lags`` (nlags,) 1..nlags; ``rho`` (nlags,) ρ̂_1..ρ̂_nlags; ``se`` Bartlett SEs; ``z`` = Φ⁻¹(0.975); ``upper`` /
    ``lower`` = ±z·se; ``iid_band`` = z/√N; ``outside`` (nlags,) |ρ̂_k| > z·se_k; ``share_outside``;
    ``max_abs_rho``; ``n``; ``diagnostics``: acf_source. Arrays read-only.
    """

    lags: np.ndarray
    rho: np.ndarray
    se: np.ndarray
    z: float
    upper: np.ndarray
    lower: np.ndarray
    iid_band: float
    outside: np.ndarray
    share_outside: float
    max_abs_rho: float
    n: int
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _ACF_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        validate_measure(self.measure)


def acf_bartlett(x: Any, nlags: Any) -> ACFBands:
    """ACF ρ̂_1..ρ̂_nlags of ``x`` (``econometrics.timeseries_tests.acf``) with Bartlett bands ±1.96·SE_k [M].

    ``x`` 1-D finite and not constant (raise naming x); ``nlags`` an int in [1, n − 1]. Returns ``ACFBands``.
    Sources: spec §3.9 procedure 2; ERRATA RV-20, RV-25."""
    from ..econometrics.timeseries_tests import acf

    try:
        xv = _history(x, "x")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    L = _int(nlags, "nlags")
    if L > xv.size - 1:
        raise ValueError(f"nlags must be <= n - 1 = {xv.size - 1}, got {L}")
    if float(np.ptp(xv)) == 0.0:
        raise ValueError("x is constant: its autocorrelations are undefined")
    try:
        rho = np.asarray(acf(xv, L), dtype=np.float64)[1:]
    except ValueError as exc:
        raise ValueError(f"x: {exc}") from None
    se = bartlett_se(rho, xv.size)
    up = _Z975 * se
    out = np.abs(rho) > up
    return ACFBands(lags=_ro(np.arange(1, L + 1)), rho=_ro(rho), se=_ro(se), z=_Z975, upper=_ro(up), lower=_ro(-up),
                    iid_band=_Z975 / math.sqrt(xv.size), outside=_ro(out), share_outside=float(out.mean()),
                    max_abs_rho=float(np.max(np.abs(rho))), n=int(xv.size),
                    diagnostics=_freeze({"acf_source": "econometrics.timeseries_tests.acf (biased, demeaned)",
                                         "se_rule": "sqrt((1 + 2 sum_{j=1}^{k-1} rho_j^2) / N) (ERRATA RV-20)"}))


# --------------------------------------------------------------------------------------------- #
# E8 / E9
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class CovStructure:
    """E8 / E9 regressions on Δ^{2H} (paper §2.3; contract §8.1). Label ``"P"``.

    ``deltas`` (D,); ``H``; ``x`` = Δ^{2H}; ``autocov`` (D,) biased sample autocovariances of log σ; ``e8_slope``,
    ``e8_intercept``, ``e8_r2``; ``mean_product`` (D,) the sample means of σ_{t+Δ}σ_t; ``e9_slope``,
    ``e9_intercept``, ``e9_r2``; ``n``; ``diagnostics``: e8_se, e9_se (descriptive), nu_implied (√(−2·e8_slope)
    when the slope is negative, else NaN), regression. Arrays read-only.
    """

    deltas: np.ndarray
    H: float
    x: np.ndarray
    autocov: np.ndarray
    e8_slope: float
    e8_intercept: float
    e8_r2: float
    mean_product: np.ndarray
    e9_slope: float
    e9_intercept: float
    e9_r2: float
    n: int
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _CS_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        validate_measure(self.measure)


def _deltas(x: Any, n: int) -> np.ndarray:
    err = f"deltas must be at least 3 distinct increasing ints in [1, n - 2] = [1, {n - 2}], got {_short(x)}"
    if isinstance(x, (str, bytes)) or x is None:
        raise ValueError(err)
    try:
        items = list(x)
    except TypeError:
        raise ValueError(err) from None
    if len(items) < 3 or any(isinstance(d, (bool, np.bool_)) or not isinstance(d, (int, np.integer))
                             for d in items):
        raise ValueError(err)
    a = np.asarray([int(d) for d in items], dtype=np.int64)
    if (np.diff(a) <= 0).any() or a[0] < 1 or a[-1] > n - 2:
        raise ValueError(err)
    return a


def covariance_structure(log_sigma: Any, *, H: Any, deltas: Any = tuple(range(1, 101))) -> CovStructure:
    """E8 and E9 on Δ^{2H} [M]: the biased sample autocovariance of log σ (``econometrics.timeseries_tests.acovf``)
    and log of the sample mean of σ_{t+Δ}σ_t, each regressed by OLS on Δ^{2H} (never on log Δ).

    ``log_sigma``: 1-D finite (an ``RVSeries`` labelled "P" is accepted and taken as log σ = ½ log RV, RV > 0);
    ``H`` ∈ (0, 1) the exponent of the regressor; ``deltas`` ≥ 3 distinct increasing ints in [1, n − 2]. Returns
    ``CovStructure``. Sources: paper §2.3 (E8, E9); spec §3.9; contract §8.2 "E8 structure".
    """
    from ..econometrics.timeseries_tests import acovf

    if isinstance(log_sigma, RVSeries):
        a = _rv_input(log_sigma)
        if (a <= 0.0).any():
            raise ValueError("log_sigma: the RVSeries has zero RV days (log sigma undefined; drop them first)")
        xs = 0.5 * np.log(a)
    else:
        try:
            xs = _history(log_sigma, "log_sigma")
        except ValueError as exc:
            raise ValueError(str(exc)) from None
    try:
        Hv = _real(H, "H")
    except ValueError as exc:
        raise ValueError(str(exc)) from None
    if not 0.0 < Hv < 1.0:
        raise ValueError(f"H must lie in (0, 1), got {Hv!r}")
    n = xs.size
    d = _deltas(deltas, n)
    xreg = d.astype(np.float64) ** (2.0 * Hv)
    if float(np.ptp(xs)) == 0.0:
        raise ValueError("log_sigma is constant: its autocovariances are all zero")
    ac = np.asarray(acovf(xs, int(d[-1])), dtype=np.float64)[d]
    sig = np.exp(xs)
    mp = np.array([float(np.mean(sig[k:] * sig[:-k])) for k in d.tolist()])
    s8, i8, se8, _, r8 = _ols_line(xreg, ac, ["delta_2H"])
    s9, i9, se9, _, r9 = _ols_line(xreg, np.log(mp), ["delta_2H"])
    diag = {"e8_se": se8, "e9_se": se9, "nu_implied": math.sqrt(-2.0 * s8) if s8 < 0.0 else math.nan,
            "regression": "OLS with a constant on Delta^(2H) (econometrics.regression.ols); SEs descriptive"}
    return CovStructure(deltas=_ro(d), H=Hv, x=_ro(xreg), autocov=_ro(ac), e8_slope=s8, e8_intercept=i8, e8_r2=r8,
                        mean_product=_ro(mp), e9_slope=s9, e9_intercept=i9, e9_r2=r9, n=n, diagnostics=_freeze(diag))
