"""Time-series tests of the P-measure side: ADF, MacKinnon tables, Engle-Granger, KPSS, Ljung-Box, ARCH-LM,
ACF / Yule-Walker and the pre-fit ladder.

Purpose
    The house time-series test battery (SPEC_DERIVATIVES_LAB §3.10: "ADF and KPSS -> ARIMA mean + Ljung-Box ->
    ARCH-LM" before any GARCH fit; §3.11 rung 1: residual-based Engle-Granger with MacKinnon critical values;
    §6.10: tidy results with a conclusion string). Every test returns the frozen
    ``econometrics._result.StatTestResult``. The ACF and the Yule-Walker / Levinson-Durbin solve live here once
    (contract EC1): ``dlab.roughvol`` consumes them. ``statarb.hedge_ratios._engle_granger`` delegates its
    residual ADF regression to ``_adf_regression`` (contract EC7; statarb -> econometrics, never the reverse).

Tags (contract §0.5): MacKinnon p-values / critical values and the KPSS table [R-exact]; ADF, Engle-Granger,
KPSS, Ljung-Box, ARCH-LM, ACF / Yule-Walker [M]; ``prefit_ladder`` [X] (a project composition).

Equations
    ADF          Δx_t = ρ x_{t−1} + Σ_{i=1}^{p} g_i Δx_{t−i} [+ c] [+ d·t] + e_t,  t = 1..nobs for the trend
                 column (``regression`` "n" / "c" / "ct"); nobs = n − 1 − p; statistic = classical OLS t-ratio
                 of ρ (β by ``numpy.linalg.lstsq``, covariance s²(Z'Z)⁻¹ with s² = e'e/(nobs − k)).
                 Lag choice (EC6, statsmodels ``adfuller``-compatible): fixed ``lags``; or every lag 0..maxlag
                 fitted on the COMMON sample of n − 1 − maxlag rows (information criteria are comparable only on
                 one sample) and the chosen lag refitted on its own sample n − 1 − p. "AIC" = −2ℓ + 2k, "BIC" =
                 −2ℓ + k ln nobs, ℓ = −nobs/2 (ln 2π + ln(e'e/nobs) + 1) (the smaller lag wins ties); "t-stat"
                 goes general-to-specific and keeps the last lag whose |t| ≥ Φ⁻¹(0.95) = 1.6448536 (0 if none);
                 ``autolag=None`` fits maxlag itself. Default maxlag ⌈12(n/100)^{1/4}⌉ capped at
                 n//2 − n_trend − 1 (n_trend 0 / 1 / 2), and at (n − 3 − n_trend)//2 so the common-sample
                 regression keeps ≥ 1 residual degree of freedom (binding only for "n" at even n; see
                 Limitations). The ceiling is exact integer arithmetic (the smallest m with 25 m⁴ ≥ 5184 n).
    MacKinnon    p = Φ(Σ_j c_j τ^j) with the (1994) small-p polynomial (degree 2) for τ ≤ τ*, the large-p
                 polynomial (degree 3) above, 0 below τ_min and 1 above τ_max (MacKinnon 1994, Tables 3–4);
                 crit(T) = β∞ + β1/T + β2/T² + β3/T³ (MacKinnon 2010, Table 2). Embedded (regression, N):
                 ("n", 1), ("c", 1), ("ct", 1), ("c", 2), ("ct", 2) (EC5; N ≤ 6 is optional and absent).
    ADF p / crit p from MacKinnon (1994) N = 1; critical values from MacKinnon (2010) N = 1 at the final
                 regression's nobs.
    Engle-Granger  u = y − a [− d·t] − b x by ``regression.ols`` (one regressor x in Phase 6); ADF("n") on u
                 (same lag options); p = MacKinnon (1994) N = 2 with regression = ``trend``; critical values
                 MacKinnon (2010) N = 2 at T = len(y) − 1 for every lag (the statsmodels ``coint``
                 convention, contract §1.1), not at the ADF nobs.
    KPSS         η = Σ_t S_t² / (n² σ̂²_LR), S_t = Σ_{s≤t} e_s, e the residual of x on the deterministic terms
                 (demeaned for "c"; OLS on [1, t], t = 1..n for "ct"); σ̂²_LR =
                 ``covariance.long_run_cov(e, L, kernel="bartlett", demean=False).value`` (EC4, Γ_l divided
                 by n). Lags: "auto" = Hobijn-Franses-Ooms (1998) by the statsmodels recipe on e: covlags =
                 ⌊n^{2/9}⌋ (exact integer: the largest m with m⁹ ≤ n²), s0 = Σe²/n + Σ_{i≤covlags} 2Σ_t
                 e_t e_{t−i}/n, s1 = Σ_{i≤covlags} i·2Σ_t e_t e_{t−i}/n, γ = 1.1447((s1/s0)²)^{1/3},
                 L = ⌊γ n^{1/3}⌋; "legacy" = ⌈12(n/100)^{1/4}⌉; both capped at n − 1; an int is used as given
                 (≥ n raises). p = linear interpolation of the tail probability in the KPSS (1992) Table 1,
                 clamped to [0.01, 0.10] with ``diagnostics["p_value_beyond_table"]``.
    Ljung-Box    Q = n(n + 2) Σ_{k=1}^{h} ρ_k²/(n − k); Box-Pierce BP = n Σ ρ_k²; ρ_k = ``acf`` (demeaned,
                 denominator Σ(x − x̄)²); p = χ²_{h − model_df} upper tail; h default min(10, n // 5).
    ARCH-LM      e²_t on [1, e²_{t−1} … e²_{t−q}] over the n − q rows t = q + 1..n (``regression.ols``; the
                 residuals are used as given, never demeaned); LM = (n − q) R² ~ χ²_q (the statistic);
                 F = (R²/q)/((1 − R²)/(n − 2q − 1)) ~ F(q, n − 2q − 1) in the diagnostics; q default
                 min(10, n // 5) (Engle 1982).
    ACF          γ_k = (1/n) Σ_{t>k} z_t z_{t−k} (biased, z = x − x̄ unless ``demean=False``); ρ_k = γ_k/γ_0.
    Levinson-Durbin  κ_m = (γ_m − Σ_{j<m} φ_{m−1,j} γ_{m−1−j}) / σ²_{m−1}; φ_{m,j} = φ_{m−1,j} − κ_m φ_{m−1,m−1−j};
                 φ_{m,m} = κ_m; σ²_m = σ²_{m−1}(1 − κ_m²), σ²_0 = γ_0 (the pacf is κ_1..κ_p).
    Yule-Walker  AR(p) φ from Levinson-Durbin on the biased autocovariances of the (demeaned) series; σ² the
                 order-p prediction-error variance (= γ_0 − φ'γ_{1:p}).
    prefit_ladder  ADF and KPSS on the returns; Ljung-Box and ARCH-LM on the mean residuals (r for
                 ``mean="zero"``, r − r̄ for ``mean="constant"``; EC10: no ARMA mean in Phase 6).

Conclusions
    ``StatTestResult.conclusion_5pct`` is "reject H0 at 5%" iff p < 0.05 (EC8). The ADF / Engle-Granger p-value
    (1994 surface) and critical values (2010 surface) agree at the tabulated levels only to about 2e-4 in p
    (G-MACK self-consistency), so within that band ``statistic < critical_values["5%"]`` and the conclusion can
    disagree; the p-value is authoritative.

Units
    Test statistics, p-values and critical values are dimensionless (contract §0.5); lags and nobs count
    observations of the input series. ``acovf`` returns the squared units of x; ``acf`` and the AR coefficients
    are dimensionless; the Yule-Walker σ² is in the squared units of x (per observation).

Measure (contract EC8, §0.5)
    Every result inherits the label of a ``ReturnSeries`` / ``PriceSeries`` / ``RVSeries`` input; raw arrays give
    "P" (``measure=None``) or the explicit ``measure=``. A ``"traded"`` series (a ``PriceSeries`` tested as levels,
    e.g. ADF or Engle-Granger on prices) gives "P": statistical inference on observed data is P. An explicit
    ``measure`` must agree with the series label; two series with different labels raise.

Input policy (contract §0.2 D-inf, AGENTS "no silent failure")
    Series must be 1-D, real-numeric and finite: NaN (no missing-value mode; drop missing observations first),
    ±inf, bools, None, strings, complex input and 2-D arrays raise ValueError naming the argument. Integer
    options refuse bools and floats. A constant series (ADF, KPSS, Ljung-Box, ACF, Engle-Granger's x or y) or a
    constant e² (ARCH-LM) raises. A rank-deficient ADF design raises (``_adf_regression``). Unreachable numerics
    return NaN plus ``diagnostics["code"]``: an ADF regression that fits exactly ("perfect_fit": Δx explained
    exactly by the deterministic terms, or a residual RMS below 1e-12 of Δx's) and an Engle-Granger levels
    regression whose residual is rounding noise ("perfect_fit_levels"). ``mackinnon_pvalue`` is R1 (scalars ->
    float; any ndim ≥ 1 -> array of that shape; NaN propagates cell by cell; ±inf raises). Every other function
    returns a result object or arrays and is outside R1.

Sources: Phase 6 interface contract §0.1 R1, §0.2 D-inf, §0.3 EC1, EC4–EC8, EC10, §0.5, §1.1 (statsmodels
    conventions), §3, §3.1, §3.2, §12 deviations (2), (21); SPEC_DERIVATIVES_LAB §3.10, §3.11, §6.10, §9;
    specs/COMPONENT_CATALOG.md MS.C29, GV.C22 (moved here, plan §1.5); IMPLEMENTATION_PLAN.md §1.5, §2.2;
    MacKinnon (1994) Tables 3–4, MacKinnon (2010) Table 2, MacKinnon (1991) Table 1 (statarb ``_EG_CRIT``);
    Dickey and Fuller (1979); Said and Dickey (1984); Engle and Granger (1987); Kwiatkowski, Phillips, Schmidt and
    Shin (1992) Table 1; Hobijn, Franses and Ooms (1998); Ljung and Box (1978); Box and Pierce (1970); Engle
    (1982); Li and Mak (1994); ERRATA RV-06, RV-20 (ACF / Yule-Walker consumers) and the MS stale-claims
    clarification (MacKinnon 1991 for statarb's critical values; Phase 6 additions).

Limitations
    * MacKinnon tables for N ≤ 2 only (one Engle-Granger regressor); Engle-Granger takes a 1-D x (2-D raises).
    * The ADF lag search ranks on the common sample (statsmodels-compatible) and keeps statsmodels' maxlag cap,
      plus a residual-degree-of-freedom cap (n − 3 − n_trend)//2: for regression "n" at even n the default and
      the largest admissible maxlag are one lower than statsmodels', which would fit an exactly determined
      common-sample regression there (recorded deviation).
    * The 1994 (n, 1) p-value surface is itself off by 0.003–0.006 in p for τ ∈ [−1, −0.5] (G0-econ Monte Carlo);
      the response surfaces are approximations (MacKinnon), not exact finite-sample distributions.
    * KPSS p-values are clamped to the table range [0.01, 0.10] (flagged). The HFO covlags use exact integer
      arithmetic; statsmodels' floating ``int(n ** (2/9))`` is one lower at n = j⁹ (512, 19683, …; recorded
      deviation).
    * Ljung-Box on squared standardized GARCH residuals: the χ² reference is only approximate (Li-Mak); pass
      ``squared_std_resid=True`` to flag it (``diagnostics["chi2_approximate"]``); no Li-Mak correction is applied.
    * Engle-Granger's ``near_collinear`` flag uses statsmodels' ``coint`` rule (1 − R² < 100·√eps); where
      statsmodels returns −inf with a warning, dlab computes the statistic and returns NaN plus
      "perfect_fit_levels" only when the levels residual is rounding noise (recorded deviation).
    * No missing-data mode: NaN raises everywhere (callers drop missing observations and record the gaps).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import linalg, special

from ..core.result import validate_measure
from ._result import StatTestResult
from .covariance import _bool_arg, _int_arg, _numeric, _short, _unwrap_series, long_run_cov
from .regression import ols

__all__ = [
    "MACKINNON_1994", "MACKINNON_2010", "KPSS_CRIT", "TSTAT_STOP", "AUTOLAG_METHODS",
    "adf", "mackinnon_pvalue", "mackinnon_crit", "engle_granger", "kpss", "ljung_box", "arch_lm",
    "acovf", "acf", "levinson_durbin", "YuleWalker", "yule_walker", "prefit_ladder",
]

# --------------------------------------------------------------------------------------------- #
# constants
# --------------------------------------------------------------------------------------------- #
#: critical-value levels of the MacKinnon tables, in table order
_LEVELS: tuple[str, ...] = ("1%", "5%", "10%")
#: ADF deterministic terms and their column counts
_NTREND: Mapping[str, int] = MappingProxyType({"n": 0, "c": 1, "ct": 2})
#: ADF lag-selection methods (EC6)
AUTOLAG_METHODS: tuple[str, ...] = ("AIC", "BIC", "t-stat")
#: Φ⁻¹(0.95): the general-to-specific stop of the "t-stat" lag search
TSTAT_STOP: float = float(special.ndtri(0.95))

#: MacKinnon (1994) p-value response surfaces (Tables 3–4), keyed (regression, N): τ*, τ_min, τ_max and the
#: small-p (degree 2) / large-p (degree 3) polynomial coefficients in ascending powers of τ, with the paper's
#: column scalings (small 1, 1, 1e-2; large 1, 1e-1, 1e-1, 1e-2) applied. [R-exact]
MACKINNON_1994: Mapping[tuple[str, int], Mapping[str, Any]] = MappingProxyType({
    ("n", 1): MappingProxyType({"star": -1.04, "min": -19.04, "max": math.inf,
                                "small": (0.6344, 1.2378, 0.032496),
                                "large": (0.4797, 0.93557, -0.06999, 0.033066)}),
    ("c", 1): MappingProxyType({"star": -1.61, "min": -18.83, "max": 2.74,
                                "small": (2.1659, 1.4412, 0.038269),
                                "large": (1.7339, 0.93202, -0.12745, -0.010368)}),
    ("ct", 1): MappingProxyType({"star": -2.89, "min": -16.18, "max": 0.70,
                                 "small": (3.2512, 1.6047, 0.049588),
                                 "large": (2.5261, 0.61654, -0.37956, -0.060285)}),
    ("c", 2): MappingProxyType({"star": -2.62, "min": -18.86, "max": 0.92,
                                "small": (2.92, 1.5012, 0.039796),
                                "large": (2.1945, 0.64695, -0.29198, -0.042377)}),
    ("ct", 2): MappingProxyType({"star": -3.19, "min": -21.15, "max": 0.63,
                                 "small": (3.6646, 1.5419, 0.036448),
                                 "large": (2.85, 0.5272, -0.36622, -0.051695)}),
})

#: MacKinnon (2010) critical-value response surfaces (Table 2): crit(T) = β∞ + β1/T + β2/T² + β3/T³, keyed
#: (regression, N) -> level -> (β∞, β1, β2, β3). [R-exact]
MACKINNON_2010: Mapping[tuple[str, int], Mapping[str, tuple[float, float, float, float]]] = MappingProxyType({
    ("n", 1): MappingProxyType({"1%": (-2.56574, -2.2358, -3.627, 0.0),
                                "5%": (-1.94100, -0.2686, -3.365, 31.223),
                                "10%": (-1.61682, 0.2656, -2.714, 25.364)}),
    ("c", 1): MappingProxyType({"1%": (-3.43035, -6.5393, -16.786, -79.433),
                                "5%": (-2.86154, -2.8903, -4.234, -40.040),
                                "10%": (-2.56677, -1.5384, -2.809, 0.0)}),
    ("ct", 1): MappingProxyType({"1%": (-3.95877, -9.0531, -28.428, -134.155),
                                 "5%": (-3.41049, -4.3904, -9.036, -45.374),
                                 "10%": (-3.12705, -2.5856, -3.925, -22.380)}),
    ("c", 2): MappingProxyType({"1%": (-3.89644, -10.9519, -33.527, 0.0),
                                "5%": (-3.33613, -6.1101, -6.823, 0.0),
                                "10%": (-3.04445, -4.2412, -2.720, 0.0)}),
    ("ct", 2): MappingProxyType({"1%": (-4.32762, -15.4387, -35.679, 0.0),
                                 "5%": (-3.78057, -9.5106, -12.074, 0.0),
                                 "10%": (-3.49631, -7.0815, -7.538, 21.892)}),
})

#: KPSS (1992) Table 1 upper-tail critical values: regression -> tail probability -> critical value. [R-exact]
KPSS_CRIT: Mapping[str, Mapping[float, float]] = MappingProxyType({
    "c": MappingProxyType({0.10: 0.347, 0.05: 0.463, 0.025: 0.574, 0.01: 0.739}),
    "ct": MappingProxyType({0.10: 0.119, 0.05: 0.146, 0.025: 0.176, 0.01: 0.216}),
})
_KPSS_LEVEL_KEYS: Mapping[float, str] = MappingProxyType({0.10: "10%", 0.05: "5%", 0.025: "2.5%", 0.01: "1%"})
#: the HFO (1998) bandwidth constant of the statsmodels recipe
_HFO_CONST = 1.1447
_KPSS_LAG_RULES: tuple[str, ...] = ("auto", "legacy")

#: relative residual RMS below which a regression is an exact fit (rounding noise, not a statistic)
_PERFECT_FIT_RTOL = 1e-12
#: statsmodels ``coint``'s collinearity rule: 1 − R² < 100·√eps (= √(1e4·eps), exact in binary)
_NEAR_COLLINEAR = math.sqrt(1e4 * float(np.finfo(np.float64).eps))
#: Ljung-Box / ARCH-LM minimum length (their default lag rule min(10, n // 5) needs n ≥ 5)
_MIN_N_WHITENESS = 5
_DEFAULT_LAGS_RULE = "min(10, n // 5)"
_LADDER_MEANS: tuple[str, ...] = ("zero", "constant")

_ADF_UNITS: Mapping[str, str] = MappingProxyType({
    "diagnostics.params": "ADF regression coefficients: rho (per unit of x), g_i (dimensionless), const (units "
                          "of x per observation), trend (units of x per observation squared)",
    "diagnostics.icbest": "the information criterion (dimensionless) or |t| of the selected lag",
})
_YW_UNITS: Mapping[str, str] = MappingProxyType({
    "phi": "dimensionless AR coefficients (lags 1..p)",
    "pacf": "dimensionless partial autocorrelations (reflection coefficients) at lags 1..p",
    "sigma2": "squared units of x per observation (order-p prediction-error variance)",
    "acov": "squared units of x (biased autocovariances, lags 0..p)",
    "mean": "units of x",
    "p": "lags",
    "nobs": "observations",
})


# --------------------------------------------------------------------------------------------- #
# input helpers
# --------------------------------------------------------------------------------------------- #
def _series(x: Any, name: str, *, min_n: int = 1) -> tuple[np.ndarray, str | None]:
    """(1-D finite float64 values, series label or None). The values are not copied when already float64:
    callers never mutate them."""
    raw, lab = _unwrap_series(x)
    v = _numeric(raw, name)
    if v.ndim != 1:
        raise ValueError(f"{name} must be a 1-D series (n,), got shape {v.shape}")
    bad = ~np.isfinite(v)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        kind = "NaN" if math.isnan(float(v[i])) else "+/-inf"
        raise ValueError(f"{name} holds {kind} at index {i}: the series must be finite (no missing-value mode; "
                         "drop missing observations first and record the gaps)")
    if v.size < min_n:
        raise ValueError(f"{name} needs at least {min_n} observations, got {v.size}")
    return v, lab


def _label(measure: Any, inherited: list[tuple[str, str | None]]) -> str:
    """The result label (EC8): the series label (all series must agree; "traded" is already "P"), else
    ``measure`` (None -> "P"); an explicit ``measure`` must agree with a series label."""
    seen = [(n, s) for n, s in inherited if s is not None]
    for n, s in seen[1:]:
        if s != seen[0][1]:
            raise ValueError(f"{n} carries the measure label {s!r} but {seen[0][0]} carries {seen[0][1]!r}: one "
                             "test mixes series of different measures")
    if measure is None:
        return seen[0][1] if seen else "P"
    lab = validate_measure(measure)
    if lab == "traded":
        lab = "P"           # inference on observed data is P (EC8)
    if seen and lab != seen[0][1]:
        raise ValueError(f"measure={measure!r} contradicts the label {seen[0][1]!r} of the series "
                         f"{seen[0][0]} (the result inherits the series label)")
    return lab


def _choice(value: Any, allowed: tuple[Any, ...], name: str) -> Any:
    if not (value is None or isinstance(value, str)) or value not in allowed:
        raise ValueError(f"{name} must be one of {allowed}, got {_short(value)}")
    return value


def _ceil12(n: int) -> int:
    """⌈12 (n/100)^{1/4}⌉ exactly: the smallest m ≥ 0 with 25 m⁴ ≥ 5184 n."""
    m = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
    while m > 0 and 25 * (m - 1) ** 4 >= 5184 * n:
        m -= 1
    while 25 * m ** 4 < 5184 * n:
        m += 1
    return m


def _iroot_floor(a: int, k: int) -> int:
    """⌊a^{1/k}⌋ exactly for integers a ≥ 0, k ≥ 1."""
    m = int(a ** (1.0 / k))
    while m > 0 and m ** k > a:
        m -= 1
    while (m + 1) ** k <= a:
        m += 1
    return m


# --------------------------------------------------------------------------------------------- #
# MacKinnon tables
# --------------------------------------------------------------------------------------------- #
def _mackinnon_key(regression: Any, n_vars: Any) -> tuple[str, int]:
    reg = _choice(regression, tuple(_NTREND), "regression")
    N = _int_arg(n_vars, "n_vars", lo=1)
    key = (reg, N)
    if key not in MACKINNON_1994:
        avail = sorted(k[1] for k in MACKINNON_1994 if k[0] == reg)
        raise ValueError(f"n_vars={N} is not tabulated for regression {reg!r} (embedded: n_vars in {avail}; "
                         "Engle-Granger needs a constant or a trend, and N <= 2 in Phase 6)")
    return key


def mackinnon_pvalue(stat: Any, *, regression: str = "c", n_vars: int = 1) -> Any:
    """MacKinnon (1994) p-value of a Dickey-Fuller / Engle-Granger t statistic [R-exact].

    p = Φ(Σ_j c_j τ^j): the small-p polynomial for τ ≤ τ*, the large-p polynomial above, 0 below τ_min and 1
    above τ_max (``MACKINNON_1994[(regression, n_vars)]``). ``regression`` ∈ {"n", "c", "ct"}; ``n_vars`` = 1
    (ADF) or 2 (Engle-Granger, "c" / "ct"). R1: scalars give a Python float, any ndim ≥ 1 an array of that shape
    ((1,) stays (1,)); NaN propagates cell by cell; ±inf, bools and non-numeric input raise ValueError naming
    ``stat``.
    """
    key = _mackinnon_key(regression, n_vars)
    scalar = np.ndim(stat) == 0
    s = _numeric(stat, "stat")
    if np.isinf(s).any():
        raise ValueError("stat must be finite or NaN (+/-inf is not a test statistic; contract §0.2 D-inf)")
    d = MACKINNON_1994[key]
    with np.errstate(over="ignore", invalid="ignore"):
        small = sum(c * s ** i for i, c in enumerate(d["small"]))
        large = sum(c * s ** i for i, c in enumerate(d["large"]))
        p = np.where(s <= d["star"], special.ndtr(small), special.ndtr(large))
        p = np.where(s > d["max"], 1.0, p)
        p = np.where(s < d["min"], 0.0, p)
    if scalar:
        return float(p)
    return np.asarray(p, dtype=np.float64).reshape(s.shape)


def mackinnon_crit(*, regression: str = "c", n_vars: int = 1, nobs: Any = np.inf) -> Mapping[str, float]:
    """MacKinnon (2010) critical values {"1%", "5%", "10%"} at sample size T = ``nobs`` [R-exact].

    crit(T) = β∞ + β1/T + β2/T² + β3/T³ (``MACKINNON_2010[(regression, n_vars)]``); ``nobs=inf`` (default)
    gives β∞. ``nobs`` must be a real number ≥ 1 or +inf (bools, strings, NaN raise naming ``nobs``). Returns a
    read-only mapping of Python floats.
    """
    key = _mackinnon_key(regression, n_vars)
    if isinstance(nobs, (bool, np.bool_)) or not isinstance(nobs, (int, float, np.integer, np.floating)):
        raise ValueError(f"nobs must be a real number >= 1 or inf (the regression sample size), got "
                         f"{_short(nobs)}")
    T = float(nobs)
    if math.isnan(T) or T < 1.0:
        raise ValueError(f"nobs must be a real number >= 1 or inf (the regression sample size), got {T!r}")
    tab = MACKINNON_2010[key]
    out: dict[str, float] = {}
    for lev in _LEVELS:
        b0, b1, b2, b3 = tab[lev]
        out[lev] = float(b0) if math.isinf(T) else float(b0 + b1 / T + b2 / T ** 2 + b3 / T ** 3)
    return MappingProxyType(out)


# --------------------------------------------------------------------------------------------- #
# the shared ADF kernel (also statarb._engle_granger's regression, EC7)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, eq=False)
class _ADFFit:
    """One classical OLS fit of the ADF design (private; ``adf`` and ``statarb._engle_granger`` read it)."""

    stat: float
    nobs: int
    k: int
    lags: int
    regression: str
    params: np.ndarray
    bse: np.ndarray
    tvalues: np.ndarray
    ssr: float
    tss: float
    llf: float
    aic: float
    bic: float
    param_names: tuple[str, ...]


def _adf_design(x: Any, regression: str, lags: int, nobs: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(Z, Δx) of the ADF regression on the last ``nobs`` rows (default n − 1 − lags): columns
    [x_{t−1}, Δx_{t−1} … Δx_{t−lags}, 1 ("c", "ct"), t = 1..nobs ("ct")] (the statarb design order, EC7)."""
    xv = x if isinstance(x, np.ndarray) and x.dtype == np.float64 and x.ndim == 1 else _series(x, "x")[0]
    dx = np.diff(xv)
    p = int(lags)
    m = dx.size - p if nobs is None else int(nobs)
    end = dx.size
    start = end - m
    cols = [xv[start:end]]
    for i in range(1, p + 1):
        cols.append(dx[start - i:end - i])
    if regression in ("c", "ct"):
        cols.append(np.ones(m))
    if regression == "ct":
        cols.append(np.arange(1, m + 1, dtype=np.float64))
    return np.column_stack(cols), dx[start:end]


def _adf_regression(x: Any, *, regression: str, lags: Any, nobs: Any = None) -> _ADFFit:
    """Classical OLS of the ADF design: β by ``numpy.linalg.lstsq`` (rcond None), covariance s²(Z'Z)⁻¹ with
    s² = e'e/(nobs − k), statistic = β_ρ / √cov_ρρ (bit-identical to the Phase 5 statarb arithmetic, EC7).

    ``x``: 1-D finite series; ``regression`` ∈ {"n", "c", "ct"}; ``lags`` ≥ 0; ``nobs``: rows used (the last
    ones; default n − 1 − lags; the autolag common sample passes n − 1 − maxlag). Raises ValueError naming the
    argument for bad options, too few residual degrees of freedom and a rank-deficient design (numerical rank
    of ``lstsq`` < k). A zero residual gives an infinite / NaN statistic without a warning (callers decide).
    """
    xv, _ = _series(x, "x")
    reg = _choice(regression, tuple(_NTREND), "regression")
    p = _int_arg(lags, "lags", lo=0)
    m_max = xv.size - 1 - p
    if m_max < 1:
        raise ValueError(f"lags={p} leaves no observations for the ADF regression (n = {xv.size})")
    m = m_max if nobs is None else _int_arg(nobs, "nobs", lo=1)
    if m > m_max:
        raise ValueError(f"nobs={m} exceeds the n - 1 - lags = {m_max} rows available")
    k = 1 + p + _NTREND[reg]
    if m - k < 1:
        raise ValueError(f"too few observations: nobs {m} with k = {k} regressors leaves {m - k} residual "
                         "degrees of freedom (need >= 1)")
    Z, dy = _adf_design(xv, reg, p, m)
    coef, _, rank, _ = np.linalg.lstsq(Z, dy, rcond=None)
    if rank < k:
        raise ValueError(f"the ADF design is rank-deficient (numerical rank {rank} of {k} columns): x is "
                         "degenerate for this regression (constant, or exactly linearly recurrent)")
    e = dy - Z @ coef
    ssr = float(e @ e)
    s2 = ssr / (dy.size - Z.shape[1])
    cov = s2 * np.linalg.inv(Z.T @ Z)
    with np.errstate(divide="ignore", invalid="ignore"):
        stat = float(coef[0] / np.sqrt(cov[0, 0]))
        bse = np.sqrt(np.diag(cov))
        tvalues = coef / bse
        llf = float(-0.5 * m * (math.log(2.0 * math.pi) + np.log(ssr / m) + 1.0))
    names = ("x_lag1",) + tuple(f"dx_lag{i}" for i in range(1, p + 1))
    names += (("const",) if reg in ("c", "ct") else ()) + (("trend",) if reg == "ct" else ())
    for a in (coef, bse, tvalues):
        a.setflags(write=False)
    return _ADFFit(stat=stat, nobs=m, k=k, lags=p, regression=reg, params=coef, bse=bse, tvalues=tvalues,
                   ssr=ssr, tss=float(dy @ dy), llf=llf, aic=-2.0 * llf + 2.0 * k,
                   bic=-2.0 * llf + k * math.log(m), param_names=names)


def _adf_maxlag_cap(n: int, regression: str) -> int:
    """The largest admissible lag: statsmodels' n//2 − n_trend − 1, and (n − 3 − n_trend)//2 so the
    common-sample regression keeps ≥ 1 residual degree of freedom."""
    nt = _NTREND[regression]
    return min(n // 2 - nt - 1, (n - 3 - nt) // 2)


def _perfect_fit(fit: _ADFFit) -> bool:
    return fit.ssr <= (_PERFECT_FIT_RTOL ** 2) * fit.tss


def _deterministic_dx(xv: np.ndarray, regression: str) -> bool:
    """True when Δx is (to rounding) explained by the deterministic terms alone ("c": constant; "ct":
    linear in t): every ADF regression with those terms is then an exact fit."""
    if regression == "n":
        return False
    dx = np.diff(xv)
    if regression == "c":
        r = dx - dx.mean()
    else:
        t = np.arange(1, dx.size + 1, dtype=np.float64)
        W = np.column_stack([np.ones(dx.size), t])
        r = dx - W @ np.linalg.lstsq(W, dx, rcond=None)[0]
    return float(r @ r) <= (_PERFECT_FIT_RTOL ** 2) * float(dx @ dx)


def _autolag(xv: np.ndarray, regression: str, maxlag: int, method: str) -> tuple[int, float, dict[int, float]]:
    """(lag, icbest, table) on the common sample of n − 1 − maxlag rows (EC6)."""
    common = xv.size - 1 - maxlag
    fits = [_adf_regression(xv, regression=regression, lags=p, nobs=common) for p in range(maxlag + 1)]
    if method in ("AIC", "BIC"):
        vals = {p: (f.aic if method == "AIC" else f.bic) for p, f in enumerate(fits)}
        best = 0
        for p in range(1, maxlag + 1):
            if vals[p] < vals[best]:
                best = p
        return best, float(vals[best]), vals
    table = {p: abs(float(fits[p].tvalues[p])) for p in range(1, maxlag + 1)}
    for p in range(maxlag, 0, -1):
        if table[p] >= TSTAT_STOP:
            return p, table[p], table
    return 0, abs(float(fits[0].tvalues[0])), table


def _adf_core(xv: np.ndarray, regression: str, lags: int | None, autolag: str | None, maxlag: int | None,
              name: str) -> dict[str, Any]:
    """The ADF computation on a validated series (options validated by the caller)."""
    n = xv.size
    nt = _NTREND[regression]
    cap = _adf_maxlag_cap(n, regression)
    if cap < 0:
        raise ValueError(f"{name} is too short for an ADF regression {regression!r}: n = {n} (need n >= "
                         f"{max(2 * nt + 2, nt + 3)})")
    if float(np.ptp(xv)) == 0.0:
        raise ValueError(f"{name} is constant: the ADF regression is not identified")
    rule = "min(n//2 - n_trend - 1, (n - 3 - n_trend)//2)"
    if lags is not None:
        if lags > cap:
            raise ValueError(f"lags={lags} exceeds the largest admissible lag {cap} at n = {n} for regression "
                             f"{regression!r} ({rule})")
        ml, lag_rule = None, "given"
    elif maxlag is None:
        ml, lag_rule = min(_ceil12(n), cap), f"ceil(12 (n/100)^(1/4)) capped at {rule}"
    else:
        if maxlag > cap:
            raise ValueError(f"maxlag={maxlag} exceeds the largest admissible lag {cap} at n = {n} for regression "
                             f"{regression!r} ({rule})")
        ml, lag_rule = maxlag, "given maxlag"
    out: dict[str, Any] = {"perfect": False, "used": lags, "ml": ml, "ic": None, "table": None, "common": None,
                           "fit": None, "lag_rule": lag_rule}
    if _deterministic_dx(xv, regression):
        # every regression with these deterministic terms is an exact fit: no lag search, NaN statistic
        out["perfect"] = True
        if lags is None and autolag is None:
            out["used"] = ml
        return out
    if lags is None:
        if autolag is None:
            out["used"] = ml
        else:
            out["common"] = n - 1 - ml
            out["used"], out["ic"], out["table"] = _autolag(xv, regression, ml, autolag)
    fit = _adf_regression(xv, regression=regression, lags=out["used"])
    out["fit"] = fit
    out["perfect"] = _perfect_fit(fit) or not math.isfinite(fit.stat)
    return out


def _lag_options(lags: Any, autolag: Any, maxlag: Any) -> tuple[int | None, str | None, int | None]:
    al = _choice(autolag, AUTOLAG_METHODS + (None,), "autolag")
    p = None if lags is None else _int_arg(lags, "lags", lo=0)
    ml = None if maxlag is None else _int_arg(maxlag, "maxlag", lo=0)
    if p is not None and ml is not None:
        raise ValueError("maxlag applies to the lag search only: pass either lags (a fixed lag; autolag is then "
                         "ignored) or maxlag (with autolag, or autolag=None to fit maxlag itself), not both")
    return p, al, ml


# --------------------------------------------------------------------------------------------- #
# ADF
# --------------------------------------------------------------------------------------------- #
def adf(x: Any, *, regression: str = "c", lags: Any = None, autolag: str | None = "AIC", maxlag: Any = None,
        measure: Any = None) -> StatTestResult:
    """Augmented Dickey-Fuller unit-root test [M] (module docstring for the equations and policies).

    ``regression`` ∈ {"n", "c", "ct"}; ``lags`` given -> fixed lag (``autolag`` ignored, recorded in
    ``diagnostics["autolag_ignored"]``); else ``autolag`` ∈ {"AIC", "BIC", "t-stat"} searches 0..maxlag on the
    common sample and refits the chosen lag, or ``autolag=None`` fits maxlag itself. ``maxlag`` None -> the
    default rule; above the admissible cap it raises. p from MacKinnon (1994) N = 1, critical values MacKinnon
    (2010) N = 1 at the final regression nobs. ``measure``: None inherits the series label ("traded" -> "P")
    or gives "P" for arrays; an explicit label must agree with a series label. Returns a ``StatTestResult``
    (name "adf"); H0: unit root.

    diagnostics: n, maxlag, autolag, autolag_ignored, lag_rule, icbest, ic_table (lag -> criterion, or |t| for
    "t-stat"), common_nobs, params, bse, param_names, ssr, pvalue_source, critical_values_source, and ``code``
    ("perfect_fit") when the statistic is NaN.
    """
    reg = _choice(regression, tuple(_NTREND), "regression")
    p_fixed, al, ml_given = _lag_options(lags, autolag, maxlag)
    xv, lab = _series(x, "x", min_n=3)
    label = _label(measure, [("x", lab)])
    core = _adf_core(xv, reg, p_fixed, al, ml_given, "x")
    return _adf_result(core, xv.size, reg, al, p_fixed is not None and al is not None, label)


def _adf_result(core: dict[str, Any], n: int, reg: str, al: str | None, ignored: bool,
                label: str) -> StatTestResult:
    fit: _ADFFit | None = core["fit"]
    used = core["used"]
    diag: dict[str, Any] = {
        "n": n, "maxlag": core["ml"], "autolag": None if used is not None and core["ml"] is None else al,
        "autolag_ignored": bool(ignored), "lag_rule": core["lag_rule"], "icbest": core["ic"],
        "ic_table": core["table"], "common_nobs": core["common"],
        "params": None if fit is None else fit.params, "bse": None if fit is None else fit.bse,
        "param_names": None if fit is None else fit.param_names, "ssr": None if fit is None else fit.ssr,
        "pvalue_source": f"MacKinnon (1994) response surface, N = 1, regression {reg!r}",
    }
    nobs = fit.nobs if fit is not None else n - 1 - (used if used is not None else 0)
    crit = mackinnon_crit(regression=reg, n_vars=1, nobs=nobs)
    diag["critical_values_source"] = f"MacKinnon (2010) response surface, N = 1, at T = nobs = {nobs}"
    if core["perfect"]:
        diag["code"] = "perfect_fit"
        diag["reason"] = ("the ADF regression fits exactly (residual RMS below 1e-12 of the differences): the "
                          "t-ratio of rho would be rounding noise")
        stat = pval = float("nan")
    else:
        stat = fit.stat
        pval = mackinnon_pvalue(stat, regression=reg, n_vars=1)
    return StatTestResult(name="adf", statistic=stat, pvalue=pval, critical_values=crit, lags=used, nobs=nobs,
                          regression=reg, measure=label, units=_ADF_UNITS, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Engle-Granger
# --------------------------------------------------------------------------------------------- #
def engle_granger(y: Any, x: Any, *, trend: str = "c", lags: Any = None, autolag: str | None = "AIC",
                  maxlag: Any = None, measure: Any = None) -> StatTestResult:
    """Engle-Granger (1987) two-step cointegration test [M] (module docstring).

    Levels regression u = y − a [− d t] − b x by ``regression.ols`` (``trend`` "c" or "ct"; x 1-D: one
    regressor in Phase 6, a 2-D x raises); ADF("n") on u with the ``adf`` lag options; p = MacKinnon (1994)
    N = 2 with regression = ``trend``; critical values MacKinnon (2010) N = 2 at T = len(y) − 1 (statsmodels
    ``coint``). ``measure``: None inherits the series labels (they must agree; "traded" -> "P"). Returns a
    ``StatTestResult`` (name "engle_granger", regression = trend); H0: no cointegration.

    diagnostics: alpha, beta, delta (trend coefficient or None), n_vars (2), crit_nobs (len(y) − 1), resid (u),
    levels_r2, near_collinear (statsmodels' 1 − R² < 100·√eps rule), the ADF lag diagnostics (maxlag, autolag,
    icbest, ic_table, common_nobs), and ``code`` "perfect_fit_levels" / "perfect_fit" for a NaN statistic.
    """
    tr = _choice(trend, ("c", "ct"), "trend")
    p_fixed, al, ml_given = _lag_options(lags, autolag, maxlag)
    yv, ylab = _series(y, "y", min_n=3)
    x_raw, xlab = _unwrap_series(x)
    xa = _numeric(x_raw, "x")
    if xa.ndim != 1:
        raise ValueError(f"x must be 1-D (one regressor in Phase 6; a multivariate Engle-Granger needs the N > 2 "
                         f"MacKinnon tables), got shape {xa.shape}")
    xv, _ = _series(xa, "x")
    if xv.size != yv.size:
        raise ValueError(f"x must have one observation per observation of y ({yv.size}), got {xv.size}")
    label = _label(measure, [("y", ylab), ("x", xlab)])
    if float(np.ptp(yv)) == 0.0:
        raise ValueError("y is constant: there is nothing to cointegrate")
    if float(np.ptp(xv)) == 0.0:
        raise ValueError("x is constant: the cointegrating regression is not identified")
    n = yv.size
    X = xv if tr == "c" else np.column_stack([np.arange(1, n + 1, dtype=np.float64), xv])
    fit = ols(yv, X, add_constant=True)
    u = np.array(fit.resid, dtype=np.float64)
    tss = float(np.sum((yv - yv.mean()) ** 2))
    near = bool((1.0 - fit.r2) < _NEAR_COLLINEAR)
    crit = mackinnon_crit(regression=tr, n_vars=2, nobs=n - 1)
    diag: dict[str, Any] = {
        "alpha": float(fit.params[0]), "beta": float(fit.params[-1]),
        "delta": float(fit.params[1]) if tr == "ct" else None, "n_vars": 2, "crit_nobs": n - 1, "resid": u,
        "levels_r2": float(fit.r2), "near_collinear": near,
        "pvalue_source": f"MacKinnon (1994) response surface, N = 2, regression {tr!r}",
        "critical_values_source": f"MacKinnon (2010) response surface, N = 2, at T = len(y) - 1 = {n - 1} "
                                  "(statsmodels coint convention)",
    }
    if fit.ssr <= (_PERFECT_FIT_RTOL ** 2) * tss:
        used = p_fixed
        diag.update(code="perfect_fit_levels", maxlag=ml_given, autolag=al if p_fixed is None else None,
                    reason="y is an exact affine function of x (and t): the levels residual is rounding noise, "
                           "so its ADF statistic would be meaningless (statsmodels returns -inf)")
        return StatTestResult(name="engle_granger", statistic=float("nan"), pvalue=float("nan"),
                              critical_values=crit, lags=used, nobs=n - 1 - (used or 0), regression=tr,
                              measure=label, diagnostics=diag)
    core = _adf_core(u, "n", p_fixed, al, ml_given, "the levels residual u")
    a = _adf_result(core, n, "n", al, p_fixed is not None and al is not None, label)
    for key in ("maxlag", "autolag", "autolag_ignored", "lag_rule", "icbest", "ic_table", "common_nobs"):
        diag[key] = a.diagnostics[key]
    diag["adf_params"] = a.diagnostics["params"]
    if core["perfect"]:
        diag["code"] = "perfect_fit"
        stat = pval = float("nan")
    else:
        stat = a.statistic
        pval = mackinnon_pvalue(stat, regression=tr, n_vars=2)
    return StatTestResult(name="engle_granger", statistic=stat, pvalue=pval, critical_values=crit, lags=a.lags,
                          nobs=a.nobs, regression=tr, measure=label, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# KPSS
# --------------------------------------------------------------------------------------------- #
def _kpss_resid(xv: np.ndarray, regression: str) -> np.ndarray:
    if regression == "c":
        return xv - xv.mean()
    W = np.column_stack([np.ones(xv.size), np.arange(1, xv.size + 1, dtype=np.float64)])
    return xv - W @ np.linalg.lstsq(W, xv, rcond=None)[0]


def _hfo_lags(e: np.ndarray) -> tuple[int, int]:
    """(L, covlags) of the Hobijn-Franses-Ooms (1998) bandwidth (statsmodels recipe; covlags exact)."""
    n = e.size
    covlags = _iroot_floor(n * n, 9)
    s0 = float(e @ e) / n
    s1 = 0.0
    for i in range(1, covlags + 1):
        rp = 2.0 * float(e[i:] @ e[:n - i]) / n
        s0 += rp
        s1 += i * rp
    if s0 == 0.0:
        raise ValueError("lags='auto': the HFO bandwidth is undefined (s0 = 0 on these residuals); pass an "
                         "integer lags")
    gamma = _HFO_CONST * ((s1 / s0) ** 2) ** (1.0 / 3.0)
    return int(math.floor(gamma * n ** (1.0 / 3.0))), covlags


def kpss(x: Any, *, regression: str = "c", lags: Any = "auto", measure: Any = None) -> StatTestResult:
    """KPSS (1992) stationarity test [M]; KPSS table [R-exact] (module docstring).

    ``regression`` "c" (H0 level stationary) or "ct" (H0 trend stationary); ``lags`` "auto" (HFO 1998,
    statsmodels recipe), "legacy" (⌈12(n/100)^{1/4}⌉), both capped at n − 1, or an integer in [0, n − 1];
    σ̂²_LR from ``covariance.long_run_cov`` (Bartlett, not demeaned again). p by linear interpolation in
    ``KPSS_CRIT``, clamped to [0.01, 0.10] (``diagnostics["p_value_beyond_table"]``). Returns a
    ``StatTestResult`` (name "kpss"; critical values "10%", "5%", "2.5%", "1%").

    diagnostics: n, lag_rule ("auto" | "legacy" | "given"), hfo_covlags (auto only), long_run_variance,
    p_value_beyond_table, pvalue_method, table_source.
    """
    reg = _choice(regression, ("c", "ct"), "regression")
    if isinstance(lags, str):
        rule = _choice(lags, _KPSS_LAG_RULES, "lags")
        L_given = None
    else:
        if lags is None:
            raise ValueError("lags must be 'auto', 'legacy' or an integer >= 0, got None")
        L_given = _int_arg(lags, "lags", lo=0)
        rule = "given"
    xv, lab = _series(x, "x", min_n=3)
    label = _label(measure, [("x", lab)])
    n = xv.size
    if float(np.ptp(xv)) == 0.0:
        raise ValueError("x is constant: the KPSS residuals vanish and the statistic is undefined")
    e = _kpss_resid(xv, reg)
    ee = float(e @ e)
    if ee <= (_PERFECT_FIT_RTOL ** 2) * float(xv @ xv):
        what = "numerically constant" if reg == "c" else "an exact linear trend"
        raise ValueError(f"x is {what}: the KPSS residuals are rounding noise and the statistic is undefined")
    covlags = None
    if rule == "auto":
        L, covlags = _hfo_lags(e)
        L = min(L, n - 1)
    elif rule == "legacy":
        L = min(_ceil12(n), n - 1)
    else:
        L = L_given
        if L > n - 1:
            raise ValueError(f"lags={L} must be < n = {n} (the long-run variance uses lags 0..n-1)")
    lrv = long_run_cov(e, L, kernel="bartlett", demean=False).value
    if not lrv > 0.0:
        raise ValueError(f"x gives a non-positive long-run variance ({lrv!r}) at lags {L}: the KPSS statistic is "
                         "undefined")
    S = np.cumsum(e)
    eta = float(S @ S) / float(n) ** 2 / lrv
    tab = KPSS_CRIT[reg]
    cv = sorted(tab.values())
    pv = [q for q, _ in sorted(tab.items(), key=lambda kv: kv[1])]
    pval = float(np.interp(eta, cv, pv))
    beyond = bool(eta < cv[0] or eta > cv[-1])
    crit = {_KPSS_LEVEL_KEYS[q]: c for q, c in tab.items()}
    diag = {
        "n": n, "lag_rule": rule, "hfo_covlags": covlags, "long_run_variance": float(lrv),
        "p_value_beyond_table": beyond,
        "pvalue_method": "linear interpolation of the tail probability in the KPSS (1992) table, clamped to "
                         "[0.01, 0.10]",
        "table_source": "Kwiatkowski, Phillips, Schmidt and Shin (1992) Table 1",
    }
    return StatTestResult(name="kpss", statistic=eta, pvalue=pval, critical_values=crit, lags=L, nobs=n,
                          regression=reg, measure=label, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# Ljung-Box / Box-Pierce
# --------------------------------------------------------------------------------------------- #
def ljung_box(x: Any, *, lags: Any = None, model_df: Any = 0, boxpierce: Any = False, measure: Any = None,
              squared_std_resid: Any = False) -> StatTestResult:
    """Ljung-Box (1978) portmanteau test, or Box-Pierce (1970) with ``boxpierce=True`` [M].

    Q = n(n + 2) Σ_{k≤h} ρ_k²/(n − k), BP = n Σ ρ_k² with ρ_k = ``acf(x, h)`` (demeaned); p from χ²(h −
    ``model_df``). ``lags`` h: None -> min(10, n // 5); 1 ≤ h < n and h − model_df ≥ 1. ``squared_std_resid``
    (keyword-only, additive): True flags the input as squared standardized GARCH residuals, whose χ² reference
    is only approximate (Li-Mak 1994): ``diagnostics["chi2_approximate"]``. Returns a ``StatTestResult``
    (name "ljung_box" or "box_pierce"; no critical values); H0: no autocorrelation at lags 1..h.

    diagnostics: lb_stat, lb_pvalue, bp_stat, bp_pvalue (both forms always), acf (ρ_1..ρ_h), df, model_df,
    lags_rule, chi2_approximate.
    """
    bp_flag = _bool_arg(boxpierce, "boxpierce")
    approx = _bool_arg(squared_std_resid, "squared_std_resid")
    md = _int_arg(model_df, "model_df", lo=0)
    h_given = None if lags is None else _int_arg(lags, "lags", lo=1)
    xv, lab = _series(x, "x", min_n=_MIN_N_WHITENESS)
    label = _label(measure, [("x", lab)])
    n = xv.size
    if float(np.ptp(xv)) == 0.0:
        raise ValueError("x is constant: its autocorrelations are undefined")
    h = min(10, n // 5) if h_given is None else h_given
    if h >= n:
        raise ValueError(f"lags={h} must be < n = {n}")
    df = h - md
    if df < 1:
        raise ValueError(f"model_df={md} leaves h - model_df = {df} chi-square degrees of freedom (need >= 1)")
    rho = acf(xv, h)[1:]
    k = np.arange(1, h + 1, dtype=np.float64)
    q_lb = float(n * (n + 2.0) * np.sum(rho ** 2 / (n - k)))
    q_bp = float(n * np.sum(rho ** 2))
    p_lb = float(special.chdtrc(df, q_lb))
    p_bp = float(special.chdtrc(df, q_bp))
    diag = {
        "lb_stat": q_lb, "lb_pvalue": p_lb, "bp_stat": q_bp, "bp_pvalue": p_bp, "acf": rho, "df": df,
        "model_df": md, "lags_rule": _DEFAULT_LAGS_RULE if h_given is None else "given",
        "chi2_approximate": approx,
    }
    if approx:
        diag["chi2_note"] = ("input flagged as squared standardized GARCH residuals: the chi-square reference is "
                             "approximate (Li and Mak 1994); no correction applied")
    name = "box_pierce" if bp_flag else "ljung_box"
    return StatTestResult(name=name, statistic=q_bp if bp_flag else q_lb, pvalue=p_bp if bp_flag else p_lb,
                          lags=h, nobs=n, regression=None, measure=label, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# ARCH-LM
# --------------------------------------------------------------------------------------------- #
def arch_lm(resid: Any, *, nlags: Any = None, measure: Any = None) -> StatTestResult:
    """Engle (1982) ARCH-LM test [M] (module docstring).

    Auxiliary regression of e²_t on [1, e²_{t−1} … e²_{t−q}] over the n − q rows t = q + 1..n with
    ``regression.ols``; the residuals are used as given (never demeaned, EC10). LM = (n − q) R² ~ χ²_q is the
    statistic; the F form F = (R²/q)/((1 − R²)/(n − 2q − 1)) ~ F(q, n − 2q − 1) is in the diagnostics.
    ``nlags`` q: None -> min(10, n // 5) (stated); n − 2q − 1 ≥ 1 required. Returns a ``StatTestResult`` (name
    "arch_lm", nobs n − q); H0: no ARCH effects.

    diagnostics: r2, f_stat, f_pvalue, f_df, nlags_rule, demeaned (False).
    """
    q_given = None if nlags is None else _int_arg(nlags, "nlags", lo=1)
    ev, lab = _series(resid, "resid", min_n=_MIN_N_WHITENESS)
    label = _label(measure, [("resid", lab)])
    n = ev.size
    q = min(10, n // 5) if q_given is None else q_given
    if n - 2 * q - 1 < 1:
        raise ValueError(f"nlags={q} is too large for n = {n}: the auxiliary regression needs n - 2 nlags - 1 >= 1 "
                         f"(got {n - 2 * q - 1})")
    e2 = ev ** 2
    if float(np.ptp(e2)) == 0.0:
        raise ValueError("resid has a constant square (|e_t| constant): the ARCH-LM auxiliary regression is not "
                         "identified")
    lagged = np.column_stack([e2[q - i:n - i] for i in range(1, q + 1)])
    try:
        fit = ols(e2[q:], lagged, add_constant=True)
    except ValueError as exc:
        raise ValueError(f"resid gives a degenerate ARCH-LM auxiliary regression: {exc}") from exc
    r2 = float(fit.r2)
    if not math.isfinite(r2):
        raise ValueError("resid gives a constant e_t^2 over the auxiliary sample: R^2 is undefined")
    nobs = n - q
    lm = nobs * r2
    df2 = nobs - q - 1
    with np.errstate(divide="ignore", invalid="ignore"):
        f = float((r2 / q) / ((1.0 - r2) / df2))
    f_p = float(special.fdtrc(q, df2, f)) if math.isfinite(f) else 0.0
    diag = {"r2": r2, "f_stat": f, "f_pvalue": f_p, "f_df": (q, df2),
            "nlags_rule": _DEFAULT_LAGS_RULE if q_given is None else "given", "demeaned": False}
    return StatTestResult(name="arch_lm", statistic=lm, pvalue=float(special.chdtrc(q, lm)), lags=q, nobs=nobs,
                          regression=None, measure=label, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# autocovariance, ACF, Levinson-Durbin, Yule-Walker
# --------------------------------------------------------------------------------------------- #
def acovf(x: Any, nlags: Any, *, demean: Any = True) -> np.ndarray:
    """Biased autocovariances γ_0 … γ_nlags, γ_k = (1/n) Σ_{t>k} z_t z_{t−k} (z = x − x̄ unless
    ``demean=False``) [M]. ``nlags`` in [0, n − 1]. Returns a new (nlags + 1,) float array (squared units of x).
    Outside R1 (always an array)."""
    dm = _bool_arg(demean, "demean")
    xv, _ = _series(x, "x", min_n=1)
    n = xv.size
    L = _int_arg(nlags, "nlags", lo=0)
    if L > n - 1:
        raise ValueError(f"nlags={L} must be <= n - 1 = {n - 1}")
    z = xv - xv.mean() if dm else xv
    out = np.empty(L + 1)
    out[0] = float(z @ z) / n
    for k in range(1, L + 1):
        out[k] = float(z[k:] @ z[:n - k]) / n
    return out


def acf(x: Any, nlags: Any, *, demean: Any = True) -> np.ndarray:
    """Autocorrelations ρ_0 = 1, ρ_1 … ρ_nlags = γ_k / γ_0 of ``acovf`` (denominator Σ(x − x̄)²) [M]. A constant
    series (γ_0 = 0) raises naming x. Returns a new (nlags + 1,) array; outside R1. The one ACF of dlab (EC1)."""
    dm = _bool_arg(demean, "demean")
    xv, _ = _series(x, "x", min_n=1)
    if dm and float(np.ptp(xv)) == 0.0:
        raise ValueError("x is constant (zero variance): its autocorrelations are undefined")
    g = acovf(xv, nlags, demean=dm)
    if not g[0] > 0.0:
        raise ValueError("x has zero variance about its mean: its autocorrelations are undefined")
    return g / g[0]


def levinson_durbin(acov: Any, p: Any) -> tuple[np.ndarray, float, np.ndarray]:
    """Levinson-Durbin recursion on γ_0 … γ_p [M]: returns (φ (p,), σ²_p, pacf (p,)), the AR(p) Yule-Walker
    coefficients, the order-p prediction-error variance and the reflection coefficients κ_1..κ_p (module
    docstring). ``acov``: 1-D finite, γ_0 > 0, at least p + 1 entries (extra entries ignored); ``p`` ≥ 1. A
    Toeplitz matrix that is not positive definite (some σ²_m ≤ 0) raises ValueError naming ``acov``."""
    g = _numeric(acov, "acov")
    if g.ndim != 1:
        raise ValueError(f"acov must be 1-D (gamma_0 .. gamma_p), got shape {g.shape}")
    if not np.all(np.isfinite(g)):
        raise ValueError("acov must be finite")
    order = _int_arg(p, "p", lo=1)
    if g.size < order + 1:
        raise ValueError(f"acov needs at least p + 1 = {order + 1} entries, got {g.size}")
    if not g[0] > 0.0:
        raise ValueError(f"acov[0] (the variance) must be > 0, got {float(g[0])!r}")
    phi = np.zeros(0)
    sig = float(g[0])
    pacf = np.empty(order)
    for m in range(1, order + 1):
        kappa = (float(g[m]) - float(phi @ g[m - 1:0:-1])) / sig
        phi = np.append(phi - kappa * phi[::-1], kappa)
        sig *= 1.0 - kappa * kappa
        pacf[m - 1] = kappa
        if not sig > 0.0:
            raise ValueError(f"acov is not positive definite: the order-{m} prediction-error variance is {sig!r} "
                             f"(reflection coefficient {kappa!r})")
    return phi, float(sig), pacf


@dataclass(frozen=True, kw_only=True, eq=False)
class YuleWalker:
    """Yule-Walker AR(p) fit [M] (``yule_walker``).

    phi (p,) AR coefficients at lags 1..p; sigma2 the order-p prediction-error variance; acov (p + 1,) the biased
    autocovariances γ_0..γ_p; mean (x̄, or 0.0 with ``demean=False``); pacf (p,) the reflection coefficients;
    p, nobs, demean; measure (the series label, default "P"); units; diagnostics (toeplitz_min_eig,
    toeplitz_max_eig, toeplitz_cond, max_abs_pacf, near_unit_root, method, and ``code`` when phi is NaN).
    Arrays are read-only; eq=False; outside R1.
    """

    phi: np.ndarray
    sigma2: float
    acov: np.ndarray
    mean: float
    pacf: np.ndarray
    p: int
    nobs: int
    demean: bool
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _YW_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        put = object.__setattr__
        for f in ("phi", "acov", "pacf"):
            a = np.array(getattr(self, f), dtype=np.float64, copy=True)
            a.setflags(write=False)
            put(self, f, a)
        put(self, "sigma2", float(self.sigma2))
        put(self, "mean", float(self.mean))
        put(self, "p", _int_arg(self.p, "YuleWalker.p", lo=1))
        put(self, "nobs", _int_arg(self.nobs, "YuleWalker.nobs", lo=2))
        put(self, "demean", bool(self.demean))
        if self.phi.shape != (self.p,) or self.pacf.shape != (self.p,) or self.acov.shape != (self.p + 1,):
            raise ValueError("YuleWalker: phi and pacf must have p entries and acov p + 1")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(a): str(b) for a, b in self.units.items()}))
        put(self, "diagnostics", _freeze_tree(self.diagnostics))


def _freeze_tree(d: Mapping[str, Any]) -> Mapping[str, Any]:
    def fr(v: Any) -> Any:
        if isinstance(v, np.ndarray):
            a = v.copy()
            a.setflags(write=False)
            return a
        if isinstance(v, Mapping):
            return MappingProxyType({str(k): fr(w) for k, w in v.items()})
        if isinstance(v, (list, tuple)):
            return tuple(fr(w) for w in v)
        if isinstance(v, np.generic):
            return v.item()
        return v
    return fr(d)


def yule_walker(x: Any, p: Any, *, demean: Any = True, measure: Any = None) -> YuleWalker:
    """Yule-Walker AR(p) fit by Levinson-Durbin on the biased autocovariances of the (demeaned) series [M]
    (contract RF8: the AR benchmark's estimator; ERRATA RV-06: p lags).

    ``p`` in [1, n − 1]; ``demean`` (default True); ``measure`` (keyword-only, additive): None inherits the
    series label, else "P". The Toeplitz conditioning is recorded (contract RF8 / spec §6.6): ``toeplitz_cond``
    (λmax/λmin of the p × p autocovariance matrix, inf when λmin ≤ 0), ``max_abs_pacf`` and
    ``near_unit_root`` (λmin < 1e-8 λmax or a reflection coefficient with |κ| ≥ 1 − 1e-6). A recursion that
    breaks down in rounding (σ² ≤ 0) gives NaN phi / pacf / sigma2 with ``diagnostics["code"] =
    "acov_not_positive_definite"`` (never a raise on data). A constant series raises naming x.
    """
    dm = _bool_arg(demean, "demean")
    xv, lab = _series(x, "x", min_n=2)
    label = _label(measure, [("x", lab)])
    n = xv.size
    order = _int_arg(p, "p", lo=1)
    if order > n - 1:
        raise ValueError(f"p={order} must be <= n - 1 = {n - 1}")
    if float(np.ptp(xv)) == 0.0 and dm:
        raise ValueError("x is constant (zero variance): the Yule-Walker system is singular")
    g = acovf(xv, order, demean=dm)
    if not g[0] > 0.0:
        raise ValueError("x has zero second moment: the Yule-Walker system is singular")
    ev = linalg.eigvalsh(linalg.toeplitz(g[:order]))
    lo, hi = float(ev[0]), float(ev[-1])
    diag: dict[str, Any] = {"method": "Levinson-Durbin on the biased autocovariances",
                            "toeplitz_min_eig": lo, "toeplitz_max_eig": hi,
                            "toeplitz_cond": hi / lo if lo > 0.0 else float("inf")}
    try:
        phi, s2, pacf = levinson_durbin(g, order)
    except ValueError as exc:
        phi = np.full(order, np.nan)
        pacf = np.full(order, np.nan)
        s2 = float("nan")
        diag["code"] = "acov_not_positive_definite"
        diag["reason"] = str(exc)
    finite = np.isfinite(pacf)
    max_k = float(np.max(np.abs(pacf[finite]))) if finite.any() else float("nan")
    diag["max_abs_pacf"] = max_k
    diag["near_unit_root"] = bool(not lo > 1e-8 * hi or (math.isfinite(max_k) and max_k >= 1.0 - 1e-6)
                                  or "code" in diag)
    return YuleWalker(phi=phi, sigma2=s2, acov=g, mean=float(xv.mean()) if dm else 0.0, pacf=pacf, p=order,
                      nobs=n, demean=dm, measure=label, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# the pre-fit ladder
# --------------------------------------------------------------------------------------------- #
def prefit_ladder(returns: Any, *, mean: str = "constant", adf_regression: str = "c", kpss_regression: str = "c",
                  lb_lags: Any = None, arch_lags: Any = None) -> Mapping[str, StatTestResult]:
    """The house pre-fit ladder before a GARCH fit [X] (SPEC_DERIVATIVES_LAB §3.10; contract EC10).

    "adf" (``adf_regression``, default autolag AIC) and "kpss" (``kpss_regression``, HFO lags) on the returns;
    "ljung_box" (``lb_lags``, default min(10, n // 5), model_df 0) and "arch_lm" (``arch_lags``, default
    min(10, n // 5)) on the mean residuals: r for ``mean="zero"``, r − r̄ for ``mean="constant"`` (no ARMA mean
    in Phase 6). ``returns``: a ``ReturnSeries`` (its label is inherited by every result) or a 1-D array
    ("P"); a ``PriceSeries`` or ``RVSeries`` raises (the ladder runs on returns: use
    ``PriceSeries.log_returns()``). Returns a read-only mapping {"adf", "kpss", "ljung_box", "arch_lm"} of
    ``StatTestResult``; each result's diagnostics add ``ladder_step``, ``ladder_input`` and ``mean_equation``.
    """
    from ..data.schemas import PriceSeries, RVSeries   # lazy: arrays do not need dlab.data

    me = _choice(mean, _LADDER_MEANS, "mean")
    a_reg = _choice(adf_regression, tuple(_NTREND), "adf_regression")
    k_reg = _choice(kpss_regression, ("c", "ct"), "kpss_regression")
    lb = None if lb_lags is None else _int_arg(lb_lags, "lb_lags", lo=1)
    al = None if arch_lags is None else _int_arg(arch_lags, "arch_lags", lo=1)
    if isinstance(returns, (PriceSeries, RVSeries)):
        raise ValueError(f"returns must be a ReturnSeries or a 1-D array of returns, got a "
                         f"{type(returns).__name__} (the ladder runs on returns: use PriceSeries.log_returns())")
    rv, lab = _series(returns, "returns", min_n=_MIN_N_WHITENESS)
    if float(np.ptp(rv)) == 0.0:
        raise ValueError("returns is constant: the ladder's tests are undefined")
    label = lab if lab is not None else "P"
    resid = rv if me == "zero" else rv - rv.mean()
    steps = (
        ("adf", "returns", lambda: adf(rv, regression=a_reg, measure=label)),
        ("kpss", "returns", lambda: kpss(rv, regression=k_reg, measure=label)),
        ("ljung_box", "mean residuals", lambda: ljung_box(resid, lags=lb, measure=label)),
        ("arch_lm", "mean residuals", lambda: arch_lm(resid, nlags=al, measure=label)),
    )
    out: dict[str, StatTestResult] = {}
    for i, (key, inp, run) in enumerate(steps, start=1):
        try:
            res = run()
        except ValueError as exc:
            raise ValueError(f"prefit_ladder step {key!r} on the {inp}: {exc}") from exc
        state = res.as_dict()
        state["diagnostics"] = {**state["diagnostics"], "ladder_step": i, "ladder_input": inp,
                                "mean_equation": me}
        out[key] = StatTestResult(**state)
    return MappingProxyType(out)
