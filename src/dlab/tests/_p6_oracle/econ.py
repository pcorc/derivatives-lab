"""Econometrics reference implementations for the Phase 6 tests (sub-gate G0-econ; contract §1.4).

Purpose
    The independent golden source for B1 (``dlab.econometrics.regression`` / ``covariance``) and B2
    (``dlab.econometrics.timeseries_tests`` and the statarb Engle-Granger delegation), and for B5's HAC
    helpers. Ported from the contract readers' scripts ``p6_design/econ_volforecast/g01_ols_hac.py``,
    ``g02_tables.py``, ``g02_adf_mackinnon.py``, ``g03_kpss_lb_archlm.py``, ``g08_cov.py`` and
    ``g10_adf_det.py`` (contract Appendix B), plus the Revision 2 additions ``kpss_hfo_lags`` and
    ``node_violation``. Every quantity has a second, separately written route that the self-test
    (``tests/infra/test_p6_oracle_econ.py``) checks it against:

    * OLS in two forms: explicit Python loops over observations (``ols_loop``; the golden form, with an
      O(n²) double loop for the HAC and cluster meats) and matrix algebra (``ols_matrix``), for the
      classical, HC0, HC1, HAC (Bartlett or uniform kernel) and cluster (CR0 / CR1) covariances; VIF
      (auxiliary regressions and the inverse-correlation identity), condition numbers, partial R²
      (restricted-SSR route and the t²/(t² + df) identity), the Wald test;
    * the long-run covariance (matrix and double-loop forms), the NW / SW / Schwert lag rules (exact
      integer form and the literal floating formula), the ``arch``-rule backcast weights, sample
      covariance and its diagnostics, EWMA covariance (and the univariate EWMA variance its diagonal must
      equal), the eigenvalue-clip PSD repair;
    * ADF (fixed lag; autolag AIC / BIC / t-stat on the common sample, then a refit of the chosen lag),
      the oracle's own transcription of the MacKinnon (1994) p-value and MacKinnon (2010)
      critical-value response surfaces (kept separate from the library's), Engle-Granger;
    * KPSS (vector and loop forms; Hobijn-Franses-Ooms automatic lags; table interpolation with a clamp
      flag), Ljung-Box / Box-Pierce (two forms), ARCH-LM (LM and F; lstsq and normal-equation forms);
    * the biased autocovariance, ACF, Levinson-Durbin and Yule-Walker (Toeplitz solve), the AR(2)
      closed-form ACF (contract EC1: the ACF and Yule-Walker live in econometrics once);
    * seeded Monte Carlo generators of the Dickey-Fuller, Engle-Granger and KPSS null distributions;
    * ``node_violation``: the ERRATA ME-11 λ-form strike-ladder excesses behind the Phase 5 B6 / B10 /
      B11 magnitudes (contract §10.4 G15);
    * ``fixture_*``: the deterministic golden inputs of contract §2.4 / §3.2 (G-OLS, G-COV, PSD,
      G-ADF-DET, G-EG-DET, G-KPSS, G-LB, G-ARCHLM, G-YW, the statarb pin series, the ME-11 chain), so a
      test rebuilds exactly the input the golden was computed on.

Conventions (statsmodels-compatible, contract §0.3 EC3 / EC6, §1.1, §3.1)
    * OLS: ``small_sample=None`` means True for ``"cluster"`` (CR1 = G/(G − 1)·(n − 1)/(n − k)) and False
      otherwise; an explicit True multiplies HAC by n/(n − k); it is ignored by classical / HC0 / HC1 (their
      own definitions). HAC lag ``None`` → ``nw_lags(n, "nw1994")``; ``overlap=h`` → L = max(L, h − 1).
      R² is centred when X holds a constant column, uncentred otherwise; adjusted R² uses
      (n − k_const)/(n − k). p-values: t(df_resid) for classical, N(0, 1) otherwise (``use_t`` overrides).
    * ADF: Δx_t = ρ x_{t−1} + Σ_{i=1}^{p} g_i Δx_{t−i} [+ c] [+ d·t] + e_t, t = 1..nobs for the trend
      column; statistic = classical t of ρ; nobs = n − 1 − p. Autolag fits every lag 0..maxlag on the
      common sample of n − 1 − maxlag rows (AIC = −2ℓ + 2k, BIC = −2ℓ + k ln nobs, ℓ the Gaussian OLS
      log-likelihood; ties go to the smaller lag); ``"t-stat"`` goes general-to-specific and keeps the
      last lag whose |t| ≥ Φ⁻¹(0.95) (0 if none); the chosen lag is refitted on its own full sample.
      Default maxlag ⌈12(n/100)^{1/4}⌉ capped at n//2 − n_trend − 1 (n_trend 0 / 1 / 2 for n / c / ct).
    * MacKinnon: p = Φ(Σ_j c_j τ^j) with the small-p polynomial for τ ≤ τ*, the large-p one above,
      0 below τ_min and 1 above τ_max; crit(T) = β∞ + β1/T + β2/T² + β3/T³. Embedded (regression, N):
      (n, 1), (c, 1), (ct, 1), (c, 2), (ct, 2). Engle-Granger: u = y − a − b x [− d t] by OLS; ADF("n")
      on u; p from N = 2 with regression = trend; critical values at T = len(y) − 1 (statsmodels coint).
    * KPSS: η = Σ S_t² / (n² σ̂²_LR), S_t partial sums of the residuals (demeaned for "c"; OLS on [1, t],
      t = 1..n, for "ct"); σ̂²_LR the Bartlett long-run variance of the residuals (not demeaned again,
      divided by n). HFO lags: covlags = ⌊n^{2/9}⌋, s0 = Σe²/n + Σ_{i≤covlags} 2Σ e_t e_{t−i}/n,
      s1 = Σ_{i≤covlags} i·2Σ e_t e_{t−i}/n, L = ⌊1.1447 ((s1/s0)²)^{1/3} n^{1/3}⌋; "legacy"
      ⌈12(n/100)^{1/4}⌉; every rule capped at n − 1. p by linear interpolation in the KPSS (1992) table,
      clamped to [0.01, 0.10] with a ``beyond_table`` flag.
    * Ljung-Box Q = n(n + 2) Σ_{k≤h} ρ_k²/(n − k), Box-Pierce n Σ ρ_k², ρ_k on the demeaned series with
      denominator Σ(x − x̄)²; p from χ²(h − model_df); default h = min(10, n // 5).
    * ARCH-LM: e²_t on [1, e²_{t−1} … e²_{t−q}] over the n − q rows t = q + 1..n (residuals as given, not
      demeaned); LM = (n − q) R² ~ χ²_q; F = (R²/q)/((1 − R²)/(n − 2q − 1)) ~ F(q, n − 2q − 1); default
      q = min(10, n // 5).
    * Long-run covariance Ω = Γ0 + Σ_{l=1}^{L} w_l (Γ_l + Γ_l'), Γ_l = (1/n) Σ_{t>l} z_t z_{t−l}',
      Bartlett w_l = 1 − l/(L + 1), uniform w_l = 1. HAC uses the scores x_t e_t, not demeaned, times n.
    * ME-11 λ-form (Phase 5 ``check_chain`` units): divided-difference slopes s_i = ΔV_i/ΔK_i; calls:
      B6.call_monotone excess s_i, B11.call_slope −DF − s_i, B10.call_convex −(s_{i+1} − s_i) (slope-change
      units); puts: −s_i, s_i − DF, −(s_{i+1} − s_i). Positive excess = violation. The price-unit λ gap
      V_j − λV_{j−1} − (1 − λ)V_{j+1}, λ = (K_{j+1} − K_j)/(K_{j+1} − K_{j−1}), equals the slope-change
      excess times h_{j−1}h_j/(h_{j−1} + h_j).

Units
    Regression outputs carry the units of y and X; test statistics, p-values, R², VIF and condition
    numbers are dimensionless; covariances are in the squared units of the input columns (decimal² for
    returns); lags are in observations. ``node_violation`` excesses are slopes (currency per unit of
    strike) or slope changes (per unit of strike); the λ gap is in currency.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (G-OLS, G-NWLAGS, G-COV, G-PSD, G-ADF-DET,
    G-EG-DET, G-MACK, STATARB-PIN, G-KPSS, G-LB, G-ARCHLM, G-SIZES, G-YW) plus the G15 node-violation
    setup (G15-NODE) to its setup, its values (computed once with this module at full precision; MC and
    Measured values are documentation, never asserted as exact), provenance label and ERRATA ids.
    ``tests/infra/test_p6_oracle_econ.py`` recomputes every deterministic value; tests compare against
    values these functions compute inside the test, never against the contract's printed digits.

Limitations
    Slow by design: ``ols_loop`` and ``long_run_cov_loop`` are O(n²) Python loops (meant for n ≲ 500).
    Both OLS forms invert X'X explicitly for the covariance (fine for the small well-conditioned
    goldens; no rank-deficiency handling: a singular X raises from numpy). A negative variance on the
    covariance diagonal (possible with the uniform HAC kernel, e.g. G-OLS at L 2) gives NaN SE, t and p
    for that coefficient (EC4: reported, never floored). The MacKinnon tables are N ≤ 2 only.
    ``adf`` / ``engle_granger`` take no missing values. The HAC / KPSS long-run variances are not
    floored (a uniform-kernel value can be non-PSD; ``long_run_cov`` reports the matrix as computed).
    MC generators simulate the lag-0 statistic under iid N(0, 1) increments only.

Sources: Phase 6 interface contract §0.3 EC1–EC10, §1.1, §1.4, §2.1–§2.4, §3.1–§3.2, §10.4 (G15),
    Appendix A, Appendix B; SPEC_DERIVATIVES_LAB §3.10, §3.11, §6.10; SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST
    §3.7; catalog GV.C09, GV.C22, MS.C29, MK.C02, MK.C03; MacKinnon (1994) Tables 3–4, MacKinnon (2010)
    Table 2, MacKinnon (1991) Table 1 (N = 1, 2 constant, as transcribed by Estima RATS ``MacKinnonCV``);
    Kwiatkowski et al. (1992) Table 1; Hobijn, Franses and Ooms (1998); Newey and West (1994); ERRATA GV-12,
    ME-11, RV-06, RV-20, the MS stale-claims clarification (MacKinnon 1991).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import linalg, stats

__all__ = [
    # constants
    "LEVELS", "MACKINNON_1994", "MACKINNON_2010", "MACKINNON_1991_TAU_INF", "KPSS_CRIT",
    "TSTAT_STOP", "BACKCAST_TAU", "BACKCAST_LAMBDA", "COV_TYPES", "KERNELS",
    # regression
    "has_constant", "ols_loop", "ols_matrix", "hac_meat_loop", "kernel_weight", "vif", "vif_corr",
    "condition_number", "partial_r2", "partial_r2_t", "wald",
    # covariance
    "nw_lags", "nw_lags_float", "long_run_cov", "long_run_cov_loop", "backcast_weights", "sample_cov",
    "sample_cov_info", "cov_to_corr", "ewma_cov", "ewma_variance", "psd_clip", "psd_needs_repair",
    # unit-root / stationarity / whiteness tests
    "adf_design", "adf_regression", "adf_maxlag", "adf_autolag", "adf", "mackinnon_pvalue",
    "mackinnon_crit", "engle_granger", "kpss_residuals", "kpss_hfo_lags", "kpss_lags", "kpss_stat",
    "kpss_stat_loop", "kpss_pvalue", "kpss", "ljung_box", "ljung_box_loop", "arch_lm",
    "arch_lm_normal_eq",
    # ACF / Yule-Walker
    "acovf", "acf", "levinson_durbin", "yule_walker", "ar2_acf",
    # Monte Carlo generators
    "df_tstats", "eg_tstats", "kpss_null_stats",
    # strike-ladder λ-form (ME-11)
    "node_violation",
    # golden inputs
    "fixture_ols", "fixture_cov_panel", "fixture_psd", "fixture_adf", "fixture_eg", "fixture_kpss",
    "fixture_lb", "fixture_archlm", "fixture_yw", "fixture_statarb_ar1", "fixture_statarb_walks",
    "fixture_me11_chain",
    # goldens
    "Golden", "GOLDENS",
]

#: critical-value levels, in the order of the tables
LEVELS = ("1%", "5%", "10%")
#: Φ⁻¹(0.95), the general-to-specific stop of the ``"t-stat"`` autolag
TSTAT_STOP = float(stats.norm.ppf(0.95))
#: backcast window and decay (``arch`` rule; contract VF3, §2.2 ``backcast_weights``)
BACKCAST_TAU = 75
BACKCAST_LAMBDA = 0.94
COV_TYPES = ("classical", "HC0", "HC1", "HAC", "cluster")
KERNELS = ("bartlett", "uniform")

#: MacKinnon (1994) p-value response surfaces, keyed (regression, N): tau_star, tau_min, tau_max and the
#: small-p (degree 2) / large-p (degree 3) polynomial coefficients in ascending powers of tau, with the
#: paper's scalings applied (small: 1, 1, 1e-2; large: 1, 1e-1, 1e-1, 1e-2).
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

#: MacKinnon (2010) finite-sample critical values crit(T) = b0 + b1/T + b2/T^2 + b3/T^3, keyed
#: (regression, N) -> level -> (b0 = tau_inf, b1, b2, b3).
MACKINNON_2010: Mapping[tuple[str, int], Mapping[str, tuple[float, ...]]] = MappingProxyType({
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

#: MacKinnon (1991) Table 1 asymptotic critical values (constant; N = 1 and N = 2), as transcribed by
#: Estima RATS ``MacKinnonCV`` and checked at G0 (contract §0.6; ERRATA MS stale-claims clarification):
#: they round to statarb's ``_EG_CRIT`` (-3.90 / -3.34 / -3.05) at N = 2. Documentation; no library use.
MACKINNON_1991_TAU_INF: Mapping[tuple[str, int], Mapping[str, float]] = MappingProxyType({
    ("c", 1): MappingProxyType({"1%": -3.4335, "5%": -2.8621, "10%": -2.5671}),
    ("c", 2): MappingProxyType({"1%": -3.9001, "5%": -3.3377, "10%": -3.0462}),
})

#: KPSS (1992) Table 1 upper-tail critical values: regression -> ((critical value, tail probability), …)
#: in increasing critical value.
KPSS_CRIT: Mapping[str, tuple[tuple[float, float], ...]] = MappingProxyType({
    "c": ((0.347, 0.10), (0.463, 0.05), (0.574, 0.025), (0.739, 0.01)),
    "ct": ((0.119, 0.10), (0.146, 0.05), (0.176, 0.025), (0.216, 0.01)),
})


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


def _vec(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _mat(X, name: str) -> np.ndarray:
    a = np.asarray(X, dtype=float)
    if a.ndim == 1:
        a = a[:, None]
    if a.ndim != 2 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D or 2-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


def _yx(y, X) -> tuple[np.ndarray, np.ndarray]:
    yv, Xm = _vec(y, "y"), _mat(X, "X")
    if Xm.shape[0] != yv.size:
        raise ValueError("y and X must have the same number of rows")
    if Xm.shape[0] <= Xm.shape[1]:
        raise ValueError("need more observations than regressors")
    return yv, Xm


# ============================================================================================= #
# A. OLS: loop and matrix forms, covariance types, diagnostics
# ============================================================================================= #
def has_constant(X) -> bool:
    """True when some column of X is constant and non-zero (an intercept)."""
    Xm = _mat(X, "X")
    return bool(np.any(np.all(Xm == Xm[0], axis=0) & (Xm[0] != 0.0)))


def kernel_weight(lag: int, L: int, kernel: str = "bartlett") -> float:
    """HAC / long-run kernel weight w(lag) for |lag| ≤ L (0 beyond): Bartlett 1 − |lag|/(L + 1), uniform 1."""
    if kernel not in KERNELS:
        raise ValueError(f"kernel must be one of {KERNELS}")
    lag = abs(int(lag))
    if lag > L:
        return 0.0
    return 1.0 if kernel == "uniform" else 1.0 - lag / (L + 1.0)


def _resolve(cov: str, n: int, lags, overlap, small_sample, groups) -> tuple[int | None, bool, Any]:
    if cov not in COV_TYPES:
        raise ValueError(f"cov must be one of {COV_TYPES}")
    L = None
    if cov == "HAC":
        L = nw_lags(n, "nw1994") if lags is None else int(lags)
        if overlap is not None:
            L = max(L, int(overlap) - 1)
        if L < 0:
            raise ValueError("lags must be >= 0")
    ss = (cov == "cluster") if small_sample is None else bool(small_sample)
    g = None
    if cov == "cluster":
        if groups is None:
            raise ValueError("cluster covariance needs groups")
        g = np.asarray(groups)
        if g.shape != (n,):
            raise ValueError("groups must have one label per observation")
        if np.unique(g).size < 2:
            raise ValueError("cluster covariance needs at least 2 groups")
    return L, ss, g


def hac_meat_loop(X, u, L: int, kernel: str = "bartlett") -> np.ndarray:
    """S = Σ_t Σ_s w(|t − s|) (x_t u_t)(x_s u_s)' over |t − s| ≤ L by an explicit O(n²) double loop
    (not divided by n). L = 0 is the HC0 meat."""
    Xm = _mat(X, "X")
    uv = _vec(u, "u")
    n, k = Xm.shape
    S = np.zeros((k, k))
    for t in range(n):
        for s in range(n):
            w = kernel_weight(t - s, L, kernel)
            if w == 0.0:
                continue
            for i in range(k):
                for j in range(k):
                    S[i, j] += w * Xm[t, i] * uv[t] * Xm[s, j] * uv[s]
    return S


def _cluster_meat_loop(X: np.ndarray, u: np.ndarray, g: np.ndarray) -> np.ndarray:
    n, k = X.shape
    S = np.zeros((k, k))
    for t in range(n):
        for s in range(n):
            if g[t] != g[s]:
                continue
            for i in range(k):
                for j in range(k):
                    S[i, j] += u[t] * u[s] * X[t, i] * X[s, j]
    return S


def _finish(y: np.ndarray, X: np.ndarray, beta: np.ndarray, u: np.ndarray, XtXi: np.ndarray,
            meat: np.ndarray | None, cov: str, L, ss: bool, g, use_t, kernel: str) -> dict[str, Any]:
    n, k = X.shape
    df = n - k
    ssr = float(u @ u)
    s2 = ssr / df
    if cov == "classical":
        V = s2 * XtXi
    else:
        V = XtXi @ meat @ XtXi
        if cov == "HC1":
            V = V * (n / df)
        elif cov == "HAC" and ss:
            V = V * (n / df)
        elif cov == "cluster" and ss:
            G = int(np.unique(g).size)
            V = V * (G / (G - 1.0) * (n - 1.0) / df)
    var = np.diag(V)
    ok = var >= 0.0
    # a uniform-kernel HAC can be non-PSD (EC4: reported, never floored): NaN SEs there, no warning
    bse = np.full(k, np.nan)
    bse[ok] = np.sqrt(var[ok])
    tv = np.full(k, np.nan)
    tv[ok] = beta[ok] / bse[ok]
    t_dist = (cov == "classical") if use_t is None else bool(use_t)
    pv = np.full(k, np.nan)
    pv[ok] = 2.0 * (stats.t.sf(np.abs(tv[ok]), df) if t_dist else stats.norm.sf(np.abs(tv[ok])))
    const = has_constant(X)
    tss = float(np.sum((y - y.mean()) ** 2)) if const else float(y @ y)
    r2 = 1.0 - ssr / tss
    r2_adj = 1.0 - (n - (1 if const else 0)) / df * (1.0 - r2)
    return {"params": beta, "bse": bse, "cov": V, "tvalues": tv, "pvalues": pv,
            "pvalue_dist": "t" if t_dist else "normal", "resid": u, "fitted": y - u, "ssr": ssr,
            "s2": s2, "r2": float(r2), "r2_adj": float(r2_adj), "nobs": n, "k": k, "df_resid": df,
            "cov_type": cov, "lags": L, "kernel": kernel if cov == "HAC" else None,
            "small_sample": ss, "n_groups": int(np.unique(g).size) if g is not None else None,
            "XtXi": XtXi}


def ols_loop(y, X, *, cov: str = "classical", lags: int | None = None, kernel: str = "bartlett",
             overlap: int | None = None, groups=None, small_sample: bool | None = None,
             use_t: bool | None = None) -> dict[str, Any]:
    """OLS by explicit loops over observations (X'X, X'y, residuals, the HC meat Σ u_t² x_t x_t', the
    O(n²) HAC double loop, the within-cluster double loop). The golden form for contract §2.4 G-OLS.

    Returns a dict: params, bse, cov, tvalues, pvalues, pvalue_dist, resid, fitted, ssr, s2, r2,
    r2_adj, nobs, k, df_resid, cov_type, lags, kernel, small_sample, n_groups, XtXi."""
    yv, Xm = _yx(y, X)
    n, k = Xm.shape
    L, ss, g = _resolve(cov, n, lags, overlap, small_sample, groups)
    XtX = np.zeros((k, k))
    Xty = np.zeros(k)
    for t in range(n):
        for i in range(k):
            Xty[i] += Xm[t, i] * yv[t]
            for j in range(k):
                XtX[i, j] += Xm[t, i] * Xm[t, j]
    beta = np.linalg.solve(XtX, Xty)
    u = np.empty(n)
    for t in range(n):
        fit = 0.0
        for i in range(k):
            fit += Xm[t, i] * beta[i]
        u[t] = yv[t] - fit
    XtXi = np.linalg.inv(XtX)
    meat = None
    if cov in ("HC0", "HC1"):
        meat = np.zeros((k, k))
        for t in range(n):
            for i in range(k):
                for j in range(k):
                    meat[i, j] += u[t] * u[t] * Xm[t, i] * Xm[t, j]
    elif cov == "HAC":
        meat = hac_meat_loop(Xm, u, L, kernel)
    elif cov == "cluster":
        meat = _cluster_meat_loop(Xm, u, g)
    return _finish(yv, Xm, beta, u, XtXi, meat, cov, L, ss, g, use_t, kernel)


def ols_matrix(y, X, *, cov: str = "classical", lags: int | None = None, kernel: str = "bartlett",
               overlap: int | None = None, groups=None, small_sample: bool | None = None,
               use_t: bool | None = None) -> dict[str, Any]:
    """OLS by matrix algebra (``lstsq`` for β; HAC meat n·Ω̂ from ``long_run_cov`` of the scores, not
    demeaned; cluster meat from per-group score sums). Same outputs as ``ols_loop``."""
    yv, Xm = _yx(y, X)
    n, k = Xm.shape
    L, ss, g = _resolve(cov, n, lags, overlap, small_sample, groups)
    beta = np.linalg.lstsq(Xm, yv, rcond=None)[0]
    u = yv - Xm @ beta
    XtXi = np.linalg.inv(Xm.T @ Xm)
    Xu = Xm * u[:, None]
    meat = None
    if cov in ("HC0", "HC1"):
        meat = Xu.T @ Xu
    elif cov == "HAC":
        meat = n * long_run_cov(Xu, L, kernel=kernel, demean=False)
    elif cov == "cluster":
        meat = np.zeros((k, k))
        for lab in np.unique(g):
            sc = Xu[g == lab].sum(axis=0)
            meat += np.outer(sc, sc)
    return _finish(yv, Xm, beta, u, XtXi, meat, cov, L, ss, g, use_t, kernel)


def _nonconstant(Xm: np.ndarray) -> np.ndarray:
    return np.flatnonzero(~np.all(Xm == Xm[0], axis=0))


def vif(X) -> np.ndarray:
    """VIF_j = 1/(1 − R²_j) for each non-constant column j, R²_j from the auxiliary OLS of x_j on a
    constant and the other non-constant columns (contract §2.1: aux regressions add a constant)."""
    Xm = _mat(X, "X")
    cols = _nonconstant(Xm)
    n = Xm.shape[0]
    out = []
    for j in cols:
        others = [c for c in cols if c != j]
        Z = np.column_stack([np.ones(n)] + [Xm[:, c] for c in others])
        b = np.linalg.lstsq(Z, Xm[:, j], rcond=None)[0]
        r = Xm[:, j] - Z @ b
        r2 = 1.0 - (r @ r) / np.sum((Xm[:, j] - Xm[:, j].mean()) ** 2)
        out.append(1.0 / (1.0 - r2))
    return np.array(out)


def vif_corr(X) -> np.ndarray:
    """VIF by the identity VIF = diag(R⁻¹), R the correlation matrix of the non-constant columns."""
    Xm = _mat(X, "X")
    Z = Xm[:, _nonconstant(Xm)]
    R = np.corrcoef(Z, rowvar=False)
    return np.diag(np.linalg.inv(np.atleast_2d(R))).copy()


def condition_number(X) -> dict[str, float]:
    """{"raw": √(λmax/λmin) of X'X (statsmodels' ``condition_number``), "belsley": s_max/s_min of X with
    unit-norm columns (Belsley-Kuh-Welsch scaling)}."""
    Xm = _mat(X, "X")
    ev = np.linalg.eigvalsh(Xm.T @ Xm)
    sv = np.linalg.svd(Xm / np.linalg.norm(Xm, axis=0), compute_uv=False)
    return {"raw": float(math.sqrt(ev.max() / ev.min())), "belsley": float(sv.max() / sv.min())}


def partial_r2(y, X) -> np.ndarray:
    """Partial R² of each column by the restricted regression: (SSR_r − SSR_f)/SSR_r, SSR_r without the
    column (contract §2.1 ``partial_r2``)."""
    yv, Xm = _yx(y, X)
    k = Xm.shape[1]
    ssr_f = float(np.sum((yv - Xm @ np.linalg.lstsq(Xm, yv, rcond=None)[0]) ** 2))
    out = []
    for j in range(k):
        Z = np.delete(Xm, j, axis=1)
        r = yv - Z @ np.linalg.lstsq(Z, yv, rcond=None)[0]
        ssr_r = float(r @ r)
        out.append((ssr_r - ssr_f) / ssr_r)
    return np.array(out)


def partial_r2_t(y, X) -> np.ndarray:
    """The identity route: partial R²_j = t_j² / (t_j² + df_resid), t_j the classical t-statistic."""
    res = ols_matrix(y, X)
    t2 = res["tvalues"] ** 2
    return t2 / (t2 + res["df_resid"])


def wald(params, cov, R, r=None) -> dict[str, Any]:
    """Wald test of Rβ = r: W = (Rβ − r)'(R V R')⁻¹(Rβ − r) ~ χ²_rank(R)."""
    b = _vec(params, "params")
    V = np.asarray(cov, dtype=float)
    Rm = np.atleast_2d(np.asarray(R, dtype=float))
    rv = np.zeros(Rm.shape[0]) if r is None else np.atleast_1d(np.asarray(r, dtype=float))
    d = Rm @ b - rv
    W = float(d @ np.linalg.solve(Rm @ V @ Rm.T, d))
    df = int(np.linalg.matrix_rank(Rm))
    return {"statistic": W, "df": df, "pvalue": float(stats.chi2.sf(W, df))}


# ============================================================================================= #
# B. lag rules, long-run covariance, covariance substrate
# ============================================================================================= #
_LAG_RULES = ("nw1994", "sw", "schwert")


def nw_lags(n: int, rule: str = "nw1994") -> int:
    """Lag rules in exact integer arithmetic (the golden form): "nw1994" ⌊4(n/100)^{2/9}⌋ = the largest m
    with 10⁴ m⁹ ≤ 4⁹ n²; "sw" ⌊0.75 n^{1/3}⌋ = the largest m with 64 m³ ≤ 27 n; "schwert" ⌊12(n/100)^{1/4}⌋
    = the largest m with 100 m⁴ ≤ 12⁴ n. ``nw_lags_float`` is the literal floating formula; the two agree
    for every n ≤ 20000 except "sw" at n = (4m)³ (64, 512, 1728, …), where n ** (1/3) rounds below 4m and
    the float formula returns 3m − 1 instead of 3m."""
    if rule not in _LAG_RULES:
        raise ValueError(f"rule must be one of {_LAG_RULES}")
    if int(n) != n or n < 1:
        raise ValueError("n must be an integer >= 1")
    n = int(n)
    ok = {"nw1994": lambda m: 10_000 * m ** 9 <= 4 ** 9 * n * n,
          "sw": lambda m: 64 * m ** 3 <= 27 * n,
          "schwert": lambda m: 100 * m ** 4 <= 12 ** 4 * n}[rule]
    m = 0
    while ok(m + 1):
        m += 1
    return m


def nw_lags_float(n: int, rule: str = "nw1994") -> int:
    """The literal floating formulas as written in the contract (and in statsmodels for "nw1994"):
    ⌊4(n/100)^{2/9}⌋, ⌊0.75 n^{1/3}⌋, ⌊12(n/100)^{1/4}⌋ (see ``nw_lags`` for the "sw" rounding caveat)."""
    if rule not in _LAG_RULES:
        raise ValueError(f"rule must be one of {_LAG_RULES}")
    if n < 1:
        raise ValueError("n must be >= 1")
    if rule == "nw1994":
        return int(math.floor(4.0 * (n / 100.0) ** (2.0 / 9.0)))
    if rule == "sw":
        return int(math.floor(0.75 * n ** (1.0 / 3.0)))
    return int(math.floor(12.0 * (n / 100.0) ** 0.25))


def long_run_cov(Z, lags: int, *, kernel: str = "bartlett", demean: bool = True):
    """Ω = Γ0 + Σ_{l=1}^{L} w_l (Γ_l + Γ_l'), Γ_l = (1/n) Σ_{t>l} z_t z_{t−l}' (matrix form). 1-D Z
    gives a float; 2-D an (N, N) array. Not floored (a uniform-kernel value may be non-PSD)."""
    one_d = np.ndim(Z) == 1
    Zm = _mat(Z, "Z")
    n = Zm.shape[0]
    L = int(lags)
    if L < 0 or L >= n:
        raise ValueError("lags must be in [0, n - 1]")
    if demean:
        Zm = Zm - Zm.mean(axis=0)
    Om = Zm.T @ Zm / n
    for lag in range(1, L + 1):
        Gl = Zm[lag:].T @ Zm[:-lag] / n
        Om = Om + kernel_weight(lag, L, kernel) * (Gl + Gl.T)
    return float(Om[0, 0]) if one_d else Om


def long_run_cov_loop(Z, lags: int, *, kernel: str = "bartlett", demean: bool = True):
    """The same by the double loop Ω = (1/n) Σ_t Σ_s w(|t − s|) z_t z_s'."""
    one_d = np.ndim(Z) == 1
    Zm = _mat(Z, "Z")
    n, N = Zm.shape
    L = int(lags)
    if L < 0 or L >= n:
        raise ValueError("lags must be in [0, n - 1]")
    if demean:
        mu = [sum(Zm[t, i] for t in range(n)) / n for i in range(N)]
        Zm = np.array([[Zm[t, i] - mu[i] for i in range(N)] for t in range(n)])
    Om = np.zeros((N, N))
    for t in range(n):
        for s in range(max(0, t - L), min(n, t + L + 1)):
            w = kernel_weight(t - s, L, kernel)
            for i in range(N):
                for j in range(N):
                    Om[i, j] += w * Zm[t, i] * Zm[s, j]
    Om /= n
    return float(Om[0, 0]) if one_d else Om


def backcast_weights(n: int, *, tau: int = BACKCAST_TAU, lam: float = BACKCAST_LAMBDA) -> np.ndarray:
    """w_i = lam^i / Σ_{j<m} lam^j, i = 0..m − 1, m = min(tau, n) (the ``arch`` backcast rule)."""
    m = min(int(tau), int(n))
    if m < 1:
        raise ValueError("n and tau must be >= 1")
    w = np.array([lam ** i for i in range(m)])
    return w / w.sum()


def sample_cov(X, ddof: int = 1) -> np.ndarray:
    """Σ = (1/(T − ddof)) Σ_t (r_t − μ)(r_t − μ)' by an explicit loop over rows."""
    Xm = _mat(X, "X")
    T, N = Xm.shape
    if T - ddof <= 0:
        raise ValueError("need T > ddof")
    mu = Xm.mean(axis=0)
    S = np.zeros((N, N))
    for t in range(T):
        d = Xm[t] - mu
        S += np.outer(d, d)
    return S / (T - ddof)


def sample_cov_info(X, ddof: int = 1) -> dict[str, Any]:
    """Catalog MK.C02 diagnostics of the sample covariance, with the oracle's definitions: T, N, t_lt_n
    (T < N), rank (``numpy.linalg.matrix_rank`` of Σ, default tolerance), min_eig (smallest eigenvalue),
    cond (λmax/λmin; inf when λmin ≤ 0), constant_columns (indices of exactly constant columns),
    duplicate_columns (index pairs (i, j), i < j, of identical columns), n_dropped (0)."""
    Xm = _mat(X, "X")
    T, N = Xm.shape
    S = sample_cov(Xm, ddof)
    ev = np.linalg.eigvalsh(S)
    const = tuple(int(j) for j in range(N) if np.all(Xm[:, j] == Xm[0, j]))
    dup = tuple((i, j) for i in range(N) for j in range(i + 1, N) if np.array_equal(Xm[:, i], Xm[:, j]))
    return {"T": T, "N": N, "t_lt_n": T < N, "rank": int(np.linalg.matrix_rank(S)),
            "min_eig": float(ev[0]), "cond": float(ev[-1] / ev[0]) if ev[0] > 0 else math.inf,
            "constant_columns": const, "duplicate_columns": dup, "n_dropped": 0, "cov": S}


def cov_to_corr(S) -> tuple[np.ndarray, np.ndarray]:
    """(corr, sd): sd = √diag(S), corr_ij = S_ij/(sd_i sd_j)."""
    Sm = np.asarray(S, dtype=float)
    sd = np.sqrt(np.diag(Sm))
    return Sm / np.outer(sd, sd), sd


def ewma_cov(X, *, lam: float = BACKCAST_LAMBDA, init="backcast") -> np.ndarray:
    """(T + 1, N, N) EWMA covariance forecasts Σ_{1|0} … Σ_{T+1|T} (zero mean): Σ_{1|0} =
    Σ_{i<τ} w_i r_i r_i' (``backcast_weights``, τ = min(75, T)) or a given (N, N) matrix;
    Σ_{t+1|t} = λ Σ_{t|t−1} + (1 − λ) r_t r_t'. Explicit loop."""
    Xm = _mat(X, "X")
    T, N = Xm.shape
    if isinstance(init, str):
        if init != "backcast":
            raise ValueError("init must be 'backcast' or an (N, N) matrix")
        w = backcast_weights(T)
        S = np.zeros((N, N))
        for i in range(w.size):
            S += w[i] * np.outer(Xm[i], Xm[i])
    else:
        S = np.array(init, dtype=float).reshape(N, N)
    out = np.empty((T + 1, N, N))
    out[0] = S
    for t in range(T):
        S = lam * S + (1.0 - lam) * np.outer(Xm[t], Xm[t])
        out[t + 1] = S
    return out


def ewma_variance(x, *, lam: float = BACKCAST_LAMBDA) -> np.ndarray:
    """Univariate EWMA variance with the same convention: σ²_1 = Σ_{i<τ} w_i x_i², σ²_{t+1} = λσ²_t +
    (1 − λ)x_t²; returns the T + 1 values σ²_1 … σ²_{T+1} (scalar loop)."""
    xv = _vec(x, "x")
    w = backcast_weights(xv.size)
    s2 = 0.0
    for i in range(w.size):
        s2 += w[i] * xv[i] * xv[i]
    out = [s2]
    for t in range(xv.size):
        s2 = lam * s2 + (1.0 - lam) * xv[t] * xv[t]
        out.append(s2)
    return np.array(out)


def psd_needs_repair(S, *, floor: float = 0.0, tol: float | None = None) -> bool:
    """The ``policy="raise"`` trigger: min eigenvalue of (S + S')/2 < floor − tol, tol default
    1e-12·trace(S)/N (contract §2.2), so rounding negatives (≈ −4e-33) do not trigger."""
    Sm = np.asarray(S, dtype=float)
    Ss = 0.5 * (Sm + Sm.T)
    t = 1e-12 * float(np.trace(Ss)) / Ss.shape[0] if tol is None else float(tol)
    return bool(np.linalg.eigvalsh(Ss)[0] < floor - t)


def psd_clip(S, *, floor: float = 0.0, unit_diagonal: bool = False) -> dict[str, Any]:
    """Eigenvalue-clip PSD repair: S ← (S + S')/2; eigh; λ ← max(λ, floor); rebuild V diag(λ) V'; optional
    rescale to unit diagonal. Returns eigvals (before), min_eig (before), clipped (the rebuilt matrix),
    matrix (final; rescaled when ``unit_diagonal``), sum_clipped Σ(λ_new − λ), max_abs_change
    max|clipped − S_sym|, final_eigvals, rank (``matrix_rank`` of the final matrix), cond (λmax/λmin of
    the final matrix; inf when λmin ≤ 0)."""
    Sm = np.asarray(S, dtype=float)
    Ss = 0.5 * (Sm + Sm.T)
    ev, V = np.linalg.eigh(Ss)
    evc = np.maximum(ev, floor)
    C = (V * evc) @ V.T
    M = C
    if unit_diagonal:
        d = np.sqrt(np.diag(C))
        M = C / np.outer(d, d)
    fev = np.linalg.eigvalsh(M)
    return {"eigvals": ev, "min_eig": float(ev[0]), "clipped": C, "matrix": M,
            "sum_clipped": float(np.sum(evc - ev)), "max_abs_change": float(np.max(np.abs(C - Ss))),
            "final_eigvals": fev, "rank": int(np.linalg.matrix_rank(M)),
            "cond": float(fev[-1] / fev[0]) if fev[0] > 0 else math.inf}


# ============================================================================================= #
# C. ADF, MacKinnon, Engle-Granger
# ============================================================================================= #
_REGRESSIONS = ("n", "c", "ct")
_NTREND = {"n": 0, "c": 1, "ct": 2}


def adf_design(x, lags: int, regression: str = "c", nobs: int | None = None
               ) -> tuple[np.ndarray, np.ndarray]:
    """(Z, Δx) of the ADF regression on the last ``nobs`` rows (default n − 1 − lags): columns
    [x_{t−1}, Δx_{t−1} … Δx_{t−lags}, 1 (c, ct), t = 1..nobs (ct)]."""
    if regression not in _REGRESSIONS:
        raise ValueError(f"regression must be one of {_REGRESSIONS}")
    xv = _vec(x, "x")
    dx = np.diff(xv)
    p = int(lags)
    m = dx.size - p if nobs is None else int(nobs)
    if p < 0 or m < 1 or m > dx.size - p:
        raise ValueError("lags / nobs out of range")
    end = dx.size
    start = end - m
    cols = [xv[start:end]]
    for i in range(1, p + 1):
        cols.append(dx[start - i:end - i])
    if regression in ("c", "ct"):
        cols.append(np.ones(m))
    if regression == "ct":
        cols.append(np.arange(1, m + 1, dtype=float))
    return np.column_stack(cols), dx[start:end]


def adf_regression(x, lags: int, regression: str = "c", nobs: int | None = None) -> dict[str, Any]:
    """Classical OLS of the ADF design (``lstsq`` β, s²(Z'Z)⁻¹ covariance). Returns stat (t of ρ), nobs,
    k, params, bse, tvalues, ssr, llf (Gaussian OLS log-likelihood), aic, bic."""
    Z, dy = adf_design(x, lags, regression, nobs)
    m, k = Z.shape
    b = np.linalg.lstsq(Z, dy, rcond=None)[0]
    e = dy - Z @ b
    ssr = float(e @ e)
    se = np.sqrt(np.diag(ssr / (m - k) * np.linalg.inv(Z.T @ Z)))
    llf = -0.5 * m * (math.log(2.0 * math.pi) + math.log(ssr / m) + 1.0)
    return {"stat": float(b[0] / se[0]), "nobs": m, "k": k, "params": b, "bse": se, "tvalues": b / se,
            "ssr": ssr, "llf": llf, "aic": -2.0 * llf + 2.0 * k, "bic": -2.0 * llf + k * math.log(m)}


def adf_maxlag(n: int, regression: str = "c") -> int:
    """Default maxlag ⌈12(n/100)^{1/4}⌉ capped at n//2 − n_trend − 1 (statsmodels ``adfuller``; EC6)."""
    if regression not in _REGRESSIONS:
        raise ValueError(f"regression must be one of {_REGRESSIONS}")
    m = min(int(math.ceil(12.0 * (n / 100.0) ** 0.25)), n // 2 - _NTREND[regression] - 1)
    if m < 0:
        raise ValueError("series too short for the ADF maxlag rule")
    return m


def adf_autolag(x, maxlag: int, regression: str = "c", method: str = "AIC") -> dict[str, Any]:
    """Lag choice on the common sample of n − 1 − maxlag rows. "AIC" / "BIC": the smallest criterion
    (ties to the smaller lag); "t-stat": from maxlag down, the first lag whose last lagged difference has
    |t| ≥ ``TSTAT_STOP`` (0 if none). Returns usedlag, icbest, table (lag -> criterion or |t|)."""
    if method not in ("AIC", "BIC", "t-stat"):
        raise ValueError("method must be 'AIC', 'BIC' or 't-stat'")
    xv = _vec(x, "x")
    common = xv.size - 1 - int(maxlag)
    fits = {p: adf_regression(xv, p, regression, nobs=common) for p in range(int(maxlag) + 1)}
    if method in ("AIC", "BIC"):
        key = "aic" if method == "AIC" else "bic"
        table = {p: f[key] for p, f in fits.items()}
        best = 0
        for p in range(1, int(maxlag) + 1):
            if table[p] < table[best]:
                best = p
        return {"usedlag": best, "icbest": table[best], "table": table}
    table = {p: abs(float(f["tvalues"][p])) for p, f in fits.items() if p > 0}
    for p in range(int(maxlag), 0, -1):
        if table[p] >= TSTAT_STOP:
            return {"usedlag": p, "icbest": table[p], "table": table}
    return {"usedlag": 0, "icbest": abs(float(fits[0]["tvalues"][0])), "table": table}


def adf(x, *, regression: str = "c", lags: int | None = None, autolag: str | None = "AIC",
        maxlag: int | None = None) -> dict[str, Any]:
    """ADF test: fixed ``lags`` (autolag ignored), else autolag on the common sample then a refit of the
    chosen lag on its full sample (else maxlag itself when autolag is None). p from MacKinnon (1994) N = 1,
    critical values from MacKinnon (2010) at the final regression's nobs. Returns stat, pvalue, crit,
    usedlag, nobs, maxlag, icbest, autolag."""
    xv = _vec(x, "x")
    if lags is not None:
        used, ml, ic, al = int(lags), None, None, None
    else:
        ml = adf_maxlag(xv.size, regression) if maxlag is None else int(maxlag)
        if autolag is None:
            used, ic, al = ml, None, None
        else:
            sel = adf_autolag(xv, ml, regression, autolag)
            used, ic, al = sel["usedlag"], sel["icbest"], autolag
    fit = adf_regression(xv, used, regression)
    return {"stat": fit["stat"], "pvalue": mackinnon_pvalue(fit["stat"], regression=regression, n_vars=1),
            "crit": mackinnon_crit(regression=regression, n_vars=1, nobs=fit["nobs"]), "usedlag": used,
            "nobs": fit["nobs"], "maxlag": ml, "icbest": ic, "autolag": al}


def _table_key(regression: str, n_vars: int) -> tuple[str, int]:
    key = (regression, int(n_vars))
    if key not in MACKINNON_1994:
        raise ValueError(f"(regression, n_vars) must be one of {sorted(MACKINNON_1994)}")
    return key


def mackinnon_pvalue(stat, *, regression: str = "c", n_vars: int = 1):
    """MacKinnon (1994) p-value Φ(poly(τ)) (small-p polynomial for τ ≤ τ*, large-p above; 0 below τ_min,
    1 above τ_max). R1: scalar in, float out; array in, array of the same shape out."""
    d = MACKINNON_1994[_table_key(regression, n_vars)]
    s = np.asarray(stat, dtype=float)
    small = sum(c * s ** i for i, c in enumerate(d["small"]))
    large = sum(c * s ** i for i, c in enumerate(d["large"]))
    p = np.where(s <= d["star"], stats.norm.cdf(small), stats.norm.cdf(large))
    p = np.where(s > d["max"], 1.0, p)
    p = np.where(s < d["min"], 0.0, p)
    return float(p) if np.ndim(stat) == 0 else p


def mackinnon_crit(*, regression: str = "c", n_vars: int = 1, nobs: float = math.inf) -> dict[str, float]:
    """MacKinnon (2010) critical values {"1%", "5%", "10%"} at sample size T = nobs (β∞ at T = inf)."""
    tab = MACKINNON_2010[_table_key(regression, n_vars)]
    T = float(nobs)
    out = {}
    for lev in LEVELS:
        b0, b1, b2, b3 = tab[lev]
        out[lev] = b0 if math.isinf(T) else b0 + b1 / T + b2 / T ** 2 + b3 / T ** 3
    return out


def engle_granger(y, x, *, trend: str = "c", lags: int | None = None, autolag: str | None = "AIC",
                  maxlag: int | None = None) -> dict[str, Any]:
    """Engle-Granger: OLS of y on [1, (t = 1..n), x]; ADF("n") on the residual u (fixed ``lags`` or
    autolag); p = MacKinnon (1994) N = 2 with regression = trend; critical values MacKinnon (2010) N = 2
    at T = len(y) − 1 (statsmodels ``coint``). Returns alpha, beta, delta (trend coefficient or None),
    resid, stat, pvalue, crit, usedlag, nobs."""
    if trend not in ("c", "ct"):
        raise ValueError("trend must be 'c' or 'ct' (N = 2 tables)")
    yv, xv = _vec(y, "y"), _vec(x, "x")
    if yv.size != xv.size:
        raise ValueError("y and x must have the same length")
    n = yv.size
    cols = [np.ones(n)] + ([np.arange(1, n + 1, dtype=float)] if trend == "ct" else []) + [xv]
    W = np.column_stack(cols)
    b = np.linalg.lstsq(W, yv, rcond=None)[0]
    u = yv - W @ b
    res = adf(u, regression="n", lags=lags, autolag=autolag, maxlag=maxlag)
    return {"alpha": float(b[0]), "beta": float(b[-1]), "delta": float(b[1]) if trend == "ct" else None,
            "resid": u, "stat": res["stat"],
            "pvalue": mackinnon_pvalue(res["stat"], regression=trend, n_vars=2),
            "crit": mackinnon_crit(regression=trend, n_vars=2, nobs=n - 1), "usedlag": res["usedlag"],
            "nobs": res["nobs"]}


# ============================================================================================= #
# D. KPSS, Ljung-Box, ARCH-LM
# ============================================================================================= #
def kpss_residuals(x, regression: str = "c") -> np.ndarray:
    """Demeaned x ("c") or the residual of OLS on [1, t], t = 1..n ("ct")."""
    xv = _vec(x, "x")
    if regression == "c":
        return xv - xv.mean()
    if regression == "ct":
        W = np.column_stack([np.ones(xv.size), np.arange(1, xv.size + 1, dtype=float)])
        return xv - W @ np.linalg.lstsq(W, xv, rcond=None)[0]
    raise ValueError("regression must be 'c' or 'ct'")


def kpss_hfo_lags(resid) -> int:
    """Hobijn-Franses-Ooms (1998) automatic bandwidth (statsmodels ``nlags="auto"`` recipe, contract §3.1):
    covlags = ⌊n^{2/9}⌋, s0 = Σe²/n + Σ_{i=1}^{covlags} 2Σ_t e_t e_{t−i}/n, s1 = Σ_{i=1}^{covlags} i·2Σ_t
    e_t e_{t−i}/n, L = ⌊1.1447 ((s1/s0)²)^{1/3} n^{1/3}⌋ (not capped here; ``kpss_lags`` caps at n − 1)."""
    e = _vec(resid, "resid")
    n = e.size
    covlags = int(math.floor(n ** (2.0 / 9.0)))
    s0 = float(e @ e) / n
    s1 = 0.0
    for i in range(1, covlags + 1):
        rp = 2.0 * float(e[i:] @ e[:n - i]) / n
        s0 += rp
        s1 += i * rp
    gamma = 1.1447 * ((s1 / s0) ** 2) ** (1.0 / 3.0)
    return int(math.floor(gamma * n ** (1.0 / 3.0)))


def kpss_lags(x, regression: str = "c", lags="auto") -> int:
    """"auto" (HFO on the residuals), "legacy" (⌈12(n/100)^{1/4}⌉) or an int; capped at n − 1."""
    e = kpss_residuals(x, regression)
    n = e.size
    if isinstance(lags, str):
        if lags == "auto":
            L = kpss_hfo_lags(e)
        elif lags == "legacy":
            L = int(math.ceil(12.0 * (n / 100.0) ** 0.25))
        else:
            raise ValueError("lags must be 'auto', 'legacy' or an int")
    else:
        L = int(lags)
        if L < 0:
            raise ValueError("lags must be >= 0")
    return min(L, n - 1)


def kpss_stat(x, regression: str = "c", lags: int = 0) -> float:
    """η = Σ S_t² / (n² σ̂²_LR) (vector form; σ̂²_LR = Bartlett long-run variance of the residuals, /n)."""
    e = kpss_residuals(x, regression)
    n = e.size
    L = int(lags)
    s = float(e @ e)
    for i in range(1, L + 1):
        s += 2.0 * (1.0 - i / (L + 1.0)) * float(e[i:] @ e[:-i])
    s /= n
    S = np.cumsum(e)
    return float(S @ S) / n ** 2 / s


def kpss_stat_loop(x, regression: str = "c", lags: int = 0) -> float:
    """The same by scalar loops (closed-form detrending for "ct", explicit autocovariances and partial
    sums)."""
    xv = [float(v) for v in _vec(x, "x")]
    n = len(xv)
    if regression == "c":
        m = sum(xv) / n
        e = [v - m for v in xv]
    elif regression == "ct":
        tt = [float(i) for i in range(1, n + 1)]
        tb, xb = sum(tt) / n, sum(xv) / n
        b1 = sum((tt[i] - tb) * (xv[i] - xb) for i in range(n)) / sum((t - tb) ** 2 for t in tt)
        b0 = xb - b1 * tb
        e = [xv[i] - b0 - b1 * tt[i] for i in range(n)]
    else:
        raise ValueError("regression must be 'c' or 'ct'")
    L = int(lags)
    g = [sum(e[t] * e[t - j] for t in range(j, n)) / n for j in range(L + 1)]
    lrv = g[0] + 2.0 * sum((1.0 - j / (L + 1.0)) * g[j] for j in range(1, L + 1))
    acc = tot = 0.0
    for t in range(n):
        acc += e[t]
        tot += acc * acc
    return tot / n ** 2 / lrv


def kpss_pvalue(stat: float, regression: str = "c") -> tuple[float, bool]:
    """(p, beyond_table): linear interpolation of the tail probability in the KPSS (1992) table, clamped
    to [0.01, 0.10]; ``beyond_table`` is True when the statistic lies outside the tabulated range."""
    if regression not in KPSS_CRIT:
        raise ValueError("regression must be 'c' or 'ct'")
    cv = [c for c, _ in KPSS_CRIT[regression]]
    pv = [p for _, p in KPSS_CRIT[regression]]
    s = float(stat)
    return float(np.interp(s, cv, pv)), bool(s < cv[0] or s > cv[-1])


def kpss(x, *, regression: str = "c", lags="auto") -> dict[str, Any]:
    """KPSS test: stat, pvalue, beyond_table, lags, nobs, crit ({"10%", "5%", "2.5%", "1%"})."""
    L = kpss_lags(x, regression, lags)
    st = kpss_stat(x, regression, L)
    p, beyond = kpss_pvalue(st, regression)
    crit = {f"{100.0 * q:g}%": c for c, q in KPSS_CRIT[regression]}
    return {"stat": st, "pvalue": p, "beyond_table": beyond, "lags": L, "nobs": int(np.size(x)),
            "crit": crit}


def ljung_box(x, lags: int | None = None, *, model_df: int = 0) -> dict[str, Any]:
    """Ljung-Box Q and Box-Pierce BP at h = ``lags`` (default min(10, n // 5)); ρ_k on the demeaned series
    with denominator Σ(x − x̄)²; p from χ²(h − model_df). Returns Q, pvalue, BP, pvalue_bp, rho, lags, df."""
    xv = _vec(x, "x")
    n = xv.size
    h = min(10, n // 5) if lags is None else int(lags)
    df = h - int(model_df)
    if h < 1 or h >= n or df < 1:
        raise ValueError("need 1 <= lags < n and lags - model_df >= 1")
    d = xv - xv.mean()
    den = float(d @ d)
    rho = np.array([float(d[k:] @ d[:-k]) / den for k in range(1, h + 1)])
    Q = n * (n + 2.0) * float(np.sum(rho ** 2 / (n - np.arange(1, h + 1))))
    BP = n * float(np.sum(rho ** 2))
    return {"Q": Q, "pvalue": float(stats.chi2.sf(Q, df)), "BP": BP,
            "pvalue_bp": float(stats.chi2.sf(BP, df)), "rho": rho, "lags": h, "df": df}


def ljung_box_loop(x, lags: int) -> tuple[float, float]:
    """(Q, BP) from ``numpy.correlate`` autocorrelations and a scalar accumulation loop."""
    xv = _vec(x, "x")
    n = xv.size
    d = xv - xv.mean()
    full = np.correlate(d, d, mode="full")[n - 1:] / float(d @ d)
    q = bp = 0.0
    for k in range(1, int(lags) + 1):
        q += full[k] ** 2 / (n - k)
        bp += full[k] ** 2
    return n * (n + 2.0) * q, n * bp


def _arch_design(e, q: int) -> tuple[np.ndarray, np.ndarray]:
    e2 = _vec(e, "resid") ** 2
    n = e2.size
    if q < 1 or n - 2 * q - 1 < 1:
        raise ValueError("need 1 <= nlags and n > 2 nlags + 1")
    yy = e2[q:]
    X = np.column_stack([np.ones(n - q)] + [e2[q - i:n - i] for i in range(1, q + 1)])
    return X, yy


def arch_lm(e, nlags: int | None = None) -> dict[str, Any]:
    """Engle (1982) ARCH-LM: e²_t on [1, e²_{t−1} … e²_{t−q}] over n − q rows (q default min(10, n // 5);
    residuals as given). Returns LM, pvalue, F, pvalue_f, nobs, r2, nlags."""
    n = np.size(e)
    q = min(10, n // 5) if nlags is None else int(nlags)
    X, yy = _arch_design(e, q)
    b = np.linalg.lstsq(X, yy, rcond=None)[0]
    u = yy - X @ b
    r2 = 1.0 - float(u @ u) / float(np.sum((yy - yy.mean()) ** 2))
    nobs = yy.size
    LM = nobs * r2
    F = (r2 / q) / ((1.0 - r2) / (nobs - q - 1))
    return {"LM": LM, "pvalue": float(stats.chi2.sf(LM, q)), "F": F,
            "pvalue_f": float(stats.f.sf(F, q, nobs - q - 1)), "nobs": nobs, "r2": r2, "nlags": q}


def arch_lm_normal_eq(e, nlags: int) -> float:
    """LM by the normal equations and the explained-sum-of-squares R² (second route)."""
    X, yy = _arch_design(e, int(nlags))
    b = np.linalg.solve(X.T @ X, X.T @ yy)
    yhat = X @ b
    return yy.size * float(np.sum((yhat - yy.mean()) ** 2)) / float(np.sum((yy - yy.mean()) ** 2))


# ============================================================================================= #
# E. autocovariance, ACF, Levinson-Durbin, Yule-Walker
# ============================================================================================= #
def acovf(x, nlags: int, *, demean: bool = True) -> np.ndarray:
    """Biased autocovariances γ_0 … γ_nlags, γ_k = (1/n) Σ_{t≥k} z_t z_{t−k} (z demeaned unless told
    otherwise), by a scalar loop."""
    xv = _vec(x, "x")
    n = xv.size
    if not 0 <= int(nlags) < n:
        raise ValueError("nlags must be in [0, n - 1]")
    m = sum(xv) / n if demean else 0.0
    z = [float(v) - m for v in xv]
    return np.array([sum(z[t] * z[t - k] for t in range(k, n)) / n for k in range(int(nlags) + 1)])


def acf(x, nlags: int, *, demean: bool = True) -> np.ndarray:
    """ρ_k = γ_k/γ_0 (ρ_0 = 1)."""
    g = acovf(x, nlags, demean=demean)
    return g / g[0]


def levinson_durbin(acov, p: int) -> tuple[np.ndarray, float, np.ndarray]:
    """(φ (p,), σ² (innovation variance), pacf (p,)) by the Levinson-Durbin recursion on γ_0 … γ_p."""
    g = np.asarray(acov, dtype=float)
    p = int(p)
    if p < 1 or g.size < p + 1:
        raise ValueError("need 1 <= p and len(acov) >= p + 1")
    phi = np.zeros(0)
    sig = float(g[0])
    pacf = []
    for m in range(1, p + 1):
        kappa = (g[m] - sum(phi[j] * g[m - 1 - j] for j in range(m - 1))) / sig
        new = np.empty(m)
        for j in range(m - 1):
            new[j] = phi[j] - kappa * phi[m - 2 - j]
        new[m - 1] = kappa
        phi = new
        sig *= 1.0 - kappa * kappa
        pacf.append(kappa)
    return phi, float(sig), np.array(pacf)


def yule_walker(x, p: int, *, demean: bool = True) -> dict[str, Any]:
    """Yule-Walker AR(p) by the Toeplitz solve Γ_p φ = γ_{1:p} on the biased autocovariances; σ² = γ_0 −
    φ'γ_{1:p}. Returns phi, sigma2, acov (γ_0 … γ_p), mean."""
    xv = _vec(x, "x")
    g = acovf(xv, int(p), demean=demean)
    phi = np.linalg.solve(linalg.toeplitz(g[:p]), g[1:p + 1])
    return {"phi": phi, "sigma2": float(g[0] - phi @ g[1:p + 1]), "acov": g,
            "mean": float(xv.mean()) if demean else 0.0}


def ar2_acf(phi1: float, phi2: float, nlags: int) -> np.ndarray:
    """Closed-form AR(2) autocorrelations: ρ_0 = 1, ρ_1 = φ1/(1 − φ2), ρ_k = φ1 ρ_{k−1} + φ2 ρ_{k−2}."""
    r = [1.0, phi1 / (1.0 - phi2)]
    for _ in range(2, int(nlags) + 1):
        r.append(phi1 * r[-1] + phi2 * r[-2])
    return np.array(r[:int(nlags) + 1])


# ============================================================================================= #
# F. Monte Carlo generators of the null distributions (iid N(0, 1) increments; vectorized)
# ============================================================================================= #
def _project_out(A: np.ndarray, W: np.ndarray) -> np.ndarray:
    Q = np.linalg.qr(W)[0]
    return A - (A @ Q) @ Q.T


def df_tstats(regression: str, T: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """B Dickey-Fuller t statistics (lag 0) of a driftless random walk with T increments, y_0 = 0:
    Δy_t on y_{t−1} [+ 1 (c, ct)] [+ t (ct)], t = 1..T."""
    if regression not in _REGRESSIONS:
        raise ValueError(f"regression must be one of {_REGRESSIONS}")
    dy = rng.standard_normal((B, T))
    y = np.cumsum(dy, axis=1)
    ylag = np.concatenate([np.zeros((B, 1)), y[:, :-1]], axis=1)
    if regression == "n":
        Z, D, k = ylag, dy, 1
    else:
        cols = [np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if regression == "ct" else [])
        W = np.column_stack(cols)
        Z, D, k = _project_out(ylag, W), _project_out(dy, W), 1 + W.shape[1]
    szz = np.einsum("ij,ij->i", Z, Z)
    rho = np.einsum("ij,ij->i", Z, D) / szz
    e = D - rho[:, None] * Z
    s2 = np.einsum("ij,ij->i", e, e) / (T - k)
    return rho / np.sqrt(s2 / szz)


def eg_tstats(T: int, B: int, rng: np.random.Generator, *, trend: str = "c") -> np.ndarray:
    """B Engle-Granger t statistics (lag 0) for two independent random walks of length T: y on
    [1, (t), x] by OLS, then ADF("n") on the residual (T − 1 rows, df T − 2)."""
    if trend not in ("c", "ct"):
        raise ValueError("trend must be 'c' or 'ct'")
    y = np.cumsum(rng.standard_normal((B, T)), axis=1)
    x = np.cumsum(rng.standard_normal((B, T)), axis=1)
    W = np.column_stack([np.ones(T)] + ([np.arange(1, T + 1, dtype=float)] if trend == "ct" else []))
    yc, xc = _project_out(y, W), _project_out(x, W)
    beta = np.einsum("ij,ij->i", xc, yc) / np.einsum("ij,ij->i", xc, xc)
    u = yc - beta[:, None] * xc
    du = np.diff(u, axis=1)
    ul = u[:, :-1]
    szz = np.einsum("ij,ij->i", ul, ul)
    rho = np.einsum("ij,ij->i", ul, du) / szz
    e = du - rho[:, None] * ul
    s2 = np.einsum("ij,ij->i", e, e) / (T - 2)
    return rho / np.sqrt(s2 / szz)


def kpss_null_stats(regression: str, T: int, B: int, rng: np.random.Generator) -> np.ndarray:
    """B KPSS statistics at lag 0 on iid N(0, 1) series of length T (the table's null)."""
    X = rng.standard_normal((B, T))
    if regression == "c":
        E = X - X.mean(axis=1, keepdims=True)
    elif regression == "ct":
        E = _project_out(X, np.column_stack([np.ones(T), np.arange(1, T + 1, dtype=float)]))
    else:
        raise ValueError("regression must be 'c' or 'ct'")
    S = np.cumsum(E, axis=1)
    return np.einsum("ij,ij->i", S, S) / T ** 2 / (np.einsum("ij,ij->i", E, E) / T)


# ============================================================================================= #
# G. strike-ladder λ-form excesses (ERRATA ME-11; Phase 5 B6 / B10 / B11 magnitudes, contract G15)
# ============================================================================================= #
def node_violation(K, V, *, right: str = "call", discount: float | None = None) -> dict[str, Any]:
    """λ-form strike-ladder excesses on strictly increasing strikes K and option values V (ERRATA ME-11):
    divided-difference slopes s_i = (V_{i+1} − V_i)/(K_{i+1} − K_i);

    * ``monotone`` (B6): calls s_i, puts −s_i (slope units);
    * ``slope`` (B11; only with ``discount`` = DF = e^{−rT}): calls −DF − s_i, puts s_i − DF;
    * ``convex`` (B10): −(s_{i+1} − s_i) (slope-change units; the λ-form, not ``np.diff(V, 2)``);
    * ``lambda_gap`` (price units): V_j − λV_{j−1} − (1 − λ)V_{j+1}, λ = (K_{j+1} − K_j)/(K_{j+1} −
      K_{j−1}), j = 1..n − 2 (= ``convex``·h_{j−1}h_j/(h_{j−1} + h_j)).

    Positive = violation. Also ``magnitude`` (check → max excess, possibly ≤ 0 when clean) and ``at``
    (check → index: interval i for monotone / slope, middle node j = i + 1 for convex / lambda_gap)."""
    if right not in ("call", "put"):
        raise ValueError("right must be 'call' or 'put'")
    Kv, Vv = _vec(K, "K"), _vec(V, "V")
    if Kv.size != Vv.size or Kv.size < 2:
        raise ValueError("K and V must have the same length >= 2")
    h = np.diff(Kv)
    if np.any(h <= 0):
        raise ValueError("K must be strictly increasing")
    s = np.diff(Vv) / h
    exc: dict[str, np.ndarray] = {"monotone": s.copy() if right == "call" else -s}
    if discount is not None:
        exc["slope"] = (-float(discount) - s) if right == "call" else (s - float(discount))
    if Kv.size >= 3:
        exc["convex"] = -np.diff(s)
        lam = (Kv[2:] - Kv[1:-1]) / (Kv[2:] - Kv[:-2])
        exc["lambda_gap"] = Vv[1:-1] - lam * Vv[:-2] - (1.0 - lam) * Vv[2:]
    mag, at = {}, {}
    for cid, e in exc.items():
        i = int(np.argmax(e))
        mag[cid] = float(e[i])
        at[cid] = i + 1 if cid in ("convex", "lambda_gap") else i
    return {"slopes": s, "excess": exc, "magnitude": mag, "at": at}


# ============================================================================================= #
# H. golden inputs (deterministic fixtures of contract §2.4 / §3.2; RNG-free unless a seed is named)
# ============================================================================================= #
def fixture_ols() -> dict[str, np.ndarray]:
    """G-OLS: n 20, t = 1..20, x1 = t/10, x2 = cos t, y = 1 + 0.5x1 − 0.3x2 + 0.4 sin(2.3t) + 0.1(−1)^t,
    X = [1, x1, x2]; groups = 5 clusters of 4 consecutive observations."""
    t = np.arange(1, 21, dtype=float)
    x1, x2 = t / 10.0, np.cos(t)
    y = 1.0 + 0.5 * x1 - 0.3 * x2 + 0.4 * np.sin(2.3 * t) + 0.1 * (-1.0) ** t
    return {"y": y, "X": np.column_stack([np.ones(20), x1, x2]), "groups": np.repeat(np.arange(5), 4)}


def fixture_cov_panel() -> np.ndarray:
    """G-COV: the 30 × 3 deterministic return panel of reader script g08_cov.py (t = 1..30)."""
    t = np.arange(1, 31, dtype=float)
    return np.column_stack([0.01 * np.sin(0.7 * t), 0.008 * np.cos(1.3 * t) + 0.002 * np.sin(0.3 * t),
                            0.012 * np.sin(0.7 * t + 0.5) - 0.003 * np.cos(2.1 * t)])


def fixture_psd() -> np.ndarray:
    """PSD repair: the invalid 'correlation' matrix [[1, .9, −.9], [.9, 1, .9], [−.9, .9, 1]] (eigenvalues
    −0.8, 1.9, 1.9)."""
    return np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]])


def fixture_adf() -> np.ndarray:
    """G-ADF-DET: y = cumsum(sin 1.7t + 0.3 cos 0.4t + 0.05 sin 0.05t²), t = 1..200."""
    t = np.arange(1, 201, dtype=float)
    return np.cumsum(np.sin(1.7 * t) + 0.3 * np.cos(0.4 * t) + 0.05 * np.sin(0.05 * t * t))


def fixture_eg() -> tuple[np.ndarray, np.ndarray]:
    """G-EG-DET: (z, y) with y = ``fixture_adf()`` and z = 2 + 1.5y + 0.8 sin 0.9t + 0.4 cos 2.3t."""
    t = np.arange(1, 201, dtype=float)
    y = fixture_adf()
    return 2.0 + 1.5 * y + 0.8 * np.sin(0.9 * t) + 0.4 * np.cos(2.3 * t), y


def fixture_kpss() -> np.ndarray:
    """G-KPSS: x = sin 0.7t + 0.05t, t = 1..40."""
    t = np.arange(1, 41, dtype=float)
    return np.sin(0.7 * t) + 0.05 * t


def fixture_lb() -> np.ndarray:
    """G-LB: x = cos 1.3t + 0.3 sin 0.2t, t = 1..50."""
    t = np.arange(1, 51, dtype=float)
    return np.cos(1.3 * t) + 0.3 * np.sin(0.2 * t)


def fixture_archlm() -> np.ndarray:
    """G-ARCHLM: e = sin 0.9t · (1 + 0.5 cos 0.15t), t = 1..60."""
    t = np.arange(1, 61, dtype=float)
    return np.sin(0.9 * t) * (1.0 + 0.5 * np.cos(0.15 * t))


def fixture_yw() -> np.ndarray:
    """G-YW: y = [1, 2, 3, 4, 5, 4, 3, 2, 1, 2]."""
    return np.array([1.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 2.0, 1.0, 2.0])


def fixture_statarb_ar1() -> np.ndarray:
    """statarb pin: AR(1) φ 0.9, u_0 = 0, n 300, innovations ``default_rng(7).standard_normal(300)``
    (the first draw unused)."""
    eps = np.random.default_rng(7).standard_normal(300)
    u = np.zeros(300)
    for i in range(1, 300):
        u[i] = 0.9 * u[i - 1] + eps[i]
    return u


def fixture_statarb_walks() -> tuple[np.ndarray, np.ndarray]:
    """statarb pin: (y, x) two 1500-step random walks from one ``default_rng(2)`` (y drawn first)."""
    rng = np.random.default_rng(2)
    y = np.cumsum(rng.standard_normal(1500))
    x = np.cumsum(rng.standard_normal(1500))
    return y, x


def _bs_call(S: float, K, T: float, r: float, sigma: float, q: float = 0.0) -> np.ndarray:
    Kv = np.asarray(K, dtype=float)
    sd = sigma * math.sqrt(T)
    d1 = (np.log(S / Kv) + (r - q + 0.5 * sigma * sigma) * T) / sd
    return S * math.exp(-q * T) * stats.norm.cdf(d1) - Kv * math.exp(-r * T) * stats.norm.cdf(d1 - sd)


def fixture_me11_chain() -> dict[str, Any]:
    """ERRATA ME-11 evidence chain: BS calls S 100, r 5%, σ 20%, T 1, q 0 at K = [80, 81, 100, 101, 130]
    (arbitrage-free; ``np.diff(C, 2)`` has negative entries, the λ-form does not)."""
    K = np.array([80.0, 81.0, 100.0, 101.0, 130.0])
    return {"K": K, "C": _bs_call(100.0, K, 1.0, 0.05, 0.20), "S": 100.0, "r": 0.05, "T": 1.0,
            "sigma": 0.20, "discount": math.exp(-0.05)}


# ============================================================================================= #
# I. goldens (contract Appendix A; values computed once with this module at full precision)
# ============================================================================================= #
class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module; MC / Measured entries are documentation), provenance
    ``label``, ``errata`` ids, contract section ``where``, and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _ro(setup)
        self.values = _ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


_ADF = {
    "n_lags2": {"stat": -2.8904135251599987, "nobs": 197, "pvalue": 0.003771534311334082,
                "crit": {"1%": -2.5771826962817905, "5%": -1.9424460745603909, "10%": -1.6155383913198218}},
    "n_lags0": {"stat": -7.752273638546061, "nobs": 199, "pvalue": 1.2050534982753654e-12,
                "crit": {"1%": -2.5770667644756444, "5%": -1.942430759336949, "10%": -1.615550641718986}},
    "c_lags2": {"stat": -2.9874833730965564, "nobs": 197, "pvalue": 0.03607994462245205,
                "crit": {"1%": -3.4639873344636025, "5%": -2.8763259091636213, "10%": -2.5746515171738515}},
    "c_lags0": {"stat": -8.12480421152817, "nobs": 199, "pvalue": 1.1306785441619959e-12,
                "crit": {"1%": -3.4636447617687436, "5%": -2.876176117927076, "10%": -2.57457158581854}},
    "ct_lags2": {"stat": -3.0011706463986134, "nobs": 197, "pvalue": 0.13175399361427687,
                 "crit": {"1%": -4.005474880049672, "5%": -3.4330150618380553, "10%": -3.1402789366915127}},
    "ct_lags0": {"stat": -8.178285134794816, "nobs": 199, "pvalue": 2.766604096850203e-11,
                 "crit": {"1%": -4.004997848936356, "5%": -3.4327862452981046, "10%": -3.1401449183685153}},
    "c_autolag_AIC": {"usedlag": 15, "stat": -1.4368080077392555, "nobs": 184, "pvalue": 0.5645082991183362},
    "c_autolag_BIC": {"usedlag": 11, "stat": -0.8936494499114106, "nobs": 188, "pvalue": 0.7900565502445916},
    "c_autolag_t-stat": {"usedlag": 15, "stat": -1.4368080077392555, "nobs": 184,
                         "pvalue": 0.5645082991183362},
    "default_maxlag": 15,
}

_G = [
    Golden("G-OLS", {
        "data": "fixture_ols()", "X": "[1, x1, x2]", "nw_lags": (1, 2, 3), "kernel": "bartlett",
        "cluster": "5 groups of 4 consecutive observations", "wald": {"R": ((0, 1, 0), (0, 0, 1)),
                                                                     "r": (0.5, -0.3), "cov": "classical"},
        "overlap": 5,
    }, {
        "params": (0.9797468244135941, 0.5340024105295991, -0.3008181620521534),
        "r2": 0.5711326720855365, "r2_adj": 0.5206776923308938,
        "tvalues_classical": (6.540542305369172, 4.242347731507662, -2.8845654106871446),
        "bse_classical": (0.14979596166044423, 0.12587426687435244, 0.10428543618308667),
        "bse_HC0": (0.138065840908643, 0.11446540259283482, 0.0999033086509213),
        "bse_HC1": (0.14975343038714836, 0.12415516094430225, 0.10836035241621436),
        "bse_NW1": (0.0822494139825064, 0.07747773133346998, 0.0795559093859593),
        "bse_NW2": (0.05437859074475174, 0.05314101424997838, 0.07362371925139258),
        "bse_NW3": (0.07146285736189707, 0.06351789714264326, 0.04245955536734587),
        "bse_NW2_small_sample": (0.05898186292896167, 0.05763952275097771, 0.079856135617584),
        "bse_CR0": (0.06584643780838952, 0.060764139375248355, 0.04382448251548201),
        "bse_CR1": (0.0778286740544614, 0.07182153742922019, 0.05179933005986119),
        "vif": (1.0336503038321019, 1.0336503038321017),
        "cond_raw": 4.050519507616196, "cond_belsley": 3.9756944845921978,
        "partial_r2": (0.715617739992606, 0.514251216060506, 0.32861302500086875),
        "wald_statistic": 0.07469878944037794, "wald_pvalue": 0.9633394908097274,
        "overlap5_lags": 4,
    }, "Derived (arch-checked beta, classical, HC0, NW 2)", (), "§2.4",
        "ols_loop forms; HAC use_correction False unless small_sample (EC3); CR1 = G/(G-1)(n-1)/(n-k) is "
        "the cluster default, CR0 with small_sample=False; NW(L=0) = HC0; VIF over the non-constant "
        "columns; partial R2 via restricted SSR (= t^2/(t^2 + df)); overlap 5 at n 20 -> L = max(2, 4)"),
    Golden("G-NWLAGS", {"n": (20, 100, 252, 500, 1000, 2500, 5000)}, {
        "nw1994": (2, 4, 4, 5, 6, 8, 9), "sw": (2, 3, 4, 5, 7, 10, 12),
        "schwert": (8, 12, 15, 17, 21, 26, 31),
        "sw_float_mismatch_n_le_20000": (64, 512, 1728, 4096, 8000, 13824),
    }, "R-exact", (), "§2.4",
        "nw_lags is exact integer arithmetic; the literal floating 0.75 n ** (1/3) returns 3m - 1 instead "
        "of 3m at n = (4m)^3 (the listed n <= 20000); nw1994 and schwert agree with the float form there"),
    Golden("G-COV", {"data": "fixture_cov_panel()", "ddof": 1, "ewma": {"lam": 0.94, "init": "backcast"},
                     "lrv": {"lags": 3, "kernel": "bartlett", "demean": True}}, {
        "sample_cov": ((5.3128473385331555e-05, -5.40273603601403e-08, 5.6188719035579265e-05),
                       (-5.40273603601403e-08, 3.412916655640102e-05, -1.241692837357582e-06),
                       (5.6188719035579265e-05, -1.241692837357582e-06, 8.166787600019858e-05)),
        "T": 30, "N": 3, "rank": 3, "min_eig": 9.404841215312435e-06, "cond": 13.331623748824846,
        "ewma_cov_last": ((5.286565214441316e-05, 3.286768642129978e-06, 5.510417145057384e-05),
                          (3.286768642129978e-06, 3.349271631806836e-05, 2.335369009131124e-06),
                          (5.510417145057384e-05, 2.335369009131124e-06, 7.907201063489348e-05)),
        "long_run_cov_L3": ((0.00010886510228405901, 1.812363446505892e-07, 0.00011583578145164042),
                            (1.812363446505892e-07, 1.5670431332841546e-05, -1.7733989140076766e-06),
                            (0.00011583578145164042, -1.7733989140076766e-06, 0.00015634375667139544)),
        "lrv_x0_minus_x1_L3": 0.00012417306092759933,
    }, "Derived", (), "§2.4",
        "ewma_cov_last is Sigma_{31|30}; its diagonal equals the univariate ewma_variance (the B1 wiring "
        "row against volforecast.ewma after G4); lrv(x0 - x1) = Om00 + Om11 - 2 Om01"),
    Golden("G-PSD", {"A": "fixture_psd()", "floor": 0.0, "tol": "1e-12 trace(S) / N"}, {
        "eigvals": (-0.8, 1.9, 1.9), "max_abs_change": 0.8 / 3.0, "sum_clipped": 0.8,
        "unit_diagonal": ((1.0, 0.5, -0.5), (0.5, 1.0, 0.5), (-0.5, 0.5, 1.0)),
        "unit_diagonal_eigvals": (0.0, 1.5, 1.5),
    }, "Derived (exact: the clip adds 0.8 v v', v = (1, -1, 1)/sqrt 3)", (), "§2.4",
        "policy 'raise' triggers on A; re-checking the repaired unit-diagonal matrix (rounding negatives "
        "~ -4e-33) does not trigger with the default tol"),
    Golden("G-ADF-DET", {"data": "fixture_adf()", "maxlag": 15, "autolag_regression": "c"}, _ADF,
           "Derived (arch-checked ADF c, lags 2)", (), "§3.2",
           "p MacKinnon (1994) N = 1, crit MacKinnon (2010) at the final nobs; autolag on the common sample "
           "of n - 1 - maxlag = 184 rows then refit; t-stat stop = Phi^-1(0.95)"),
    Golden("G-EG-DET", {"data": "fixture_eg() -> (z, y)", "trend": "c", "lags": (0, 1)}, {
        "beta": 1.4982491246966174, "alpha": 2.0050801675910477,
        "stat_lags0": -9.594760971739857, "pvalue_lags0": 2.639954982705601e-15, "nobs_lags0": 199,
        "stat_lags1": -11.928539305224545, "pvalue_lags1": 5.572862122273467e-21, "nobs_lags1": 198,
        "crit_T199": {"1%": -3.952321293401682, "5%": -3.3670063137294513, "10%": -3.0658312479482843},
    }, "Derived", (), "§3.2",
        "ADF('n') on the levels residual; p MacKinnon (1994) N = 2 'c'; crit MacKinnon (2010) N = 2 at "
        "T = len(y) - 1 = 199 for every lag (statsmodels coint), not at the ADF nobs"),
    Golden("G-MACK", {
        "tables": "(n, 1), (c, 1), (ct, 1), (c, 2), (ct, 2)", "finite_T": 250,
        "mc": {"T": 500, "reps_slow": 200_000, "reps_nonslow": 20_000, "tau_grid": "-4.5 .. 1 step 0.25"},
    }, {
        "self_consistency": {
            ("n", 1): {"1%": 0.009967976370426984, "5%": 0.04990847103929472, "10%": 0.09992978143191367},
            ("c", 1): {"1%": 0.00996674121413302, "5%": 0.050006651165625596, "10%": 0.10006154517353133},
            ("ct", 1): {"1%": 0.0100546560582097, "5%": 0.05000209078363985, "10%": 0.09994171145808084},
            ("c", 2): {"1%": 0.01003215433380786, "5%": 0.04995621712548725, "10%": 0.10001394366284233},
            ("ct", 2): {"1%": 0.010021327873385173, "5%": 0.050117005079268424,
                        "10%": 0.10012961784355273},
        },
        "jump_phi_arg": {("n", 1): -0.011575589376000006, ("c", 1): -0.0014881575079998266,
                         ("ct", 1): -0.0015287363650001717, ("c", 2): 0.0026693559439998626,
                         ("ct", 2): -0.002813796705000149},
        "crit_c1_T250": {"1%": -3.4567808597119996, "5%": -2.8731715065600003, "10%": -2.572968544},
        "crit_c2_T250": {"1%": -3.9407840320000003, "5%": -3.3606795679999997, "10%": -3.06145832},
        "eg_crit_legacy": {"1%": -3.90, "5%": -3.34, "10%": -3.05},
        "mc_measured_reader": {"c_5pct_quantile": -2.8654, "c_5pct_crit_T500": -2.8673,
                               "max_abs_p_minus_mc": 0.0034},
        "mc_measured_g0econ": {
            ("n", 1): {"q": (-2.5815, -1.9502, -1.6199), "max_abs_p_minus_mc": 0.0060},
            ("c", 1): {"q": (-3.4461, -2.8666, -2.5691), "max_abs_p_minus_mc": 0.0041},
            ("ct", 1): {"q": (-3.9792, -3.4200, -3.1262), "max_abs_p_minus_mc": 0.0026},
            ("c", 2): {"q": (-3.9212, -3.3477, -3.0545), "max_abs_p_minus_mc": 0.0046},
            ("ct", 2): {"q": (-4.3602, -3.7968, -3.5088), "max_abs_p_minus_mc": 0.0038},
        },
        "n1_surface_error_near_tau_star": (0.003, 0.006),
    }, "R-exact (tables) / MC", (), "§3.2, §0.4",
        "self-consistency p(tau_inf(level)) = level within 2e-4; the Phi-argument jump at tau* is "
        "<= 0.0116 in magnitude; the tables equal statsmodels' adfvalues transcription to 9e-16 (G0-econ "
        "scratch check, statsmodels 0.15.0). MC values are measured documentation (200k reps, T 500, "
        "default_rng([20261125, k]) at G0-econ; the reader's seeds give 0.0034): the (n, 1) surface "
        "itself is off by 0.003-0.006 for tau in [-1, -0.5] (T 500 and 2000), so a 0.005 band there is "
        "seed-dependent. MacKinnon (1991) tau_inf (MACKINNON_1991_TAU_INF) rounds to eg_crit_legacy "
        "(statarb _EG_CRIT; ERRATA MS stale-claims clarification, no id)"),
    Golden("STATARB-PIN", {"ar1": "fixture_statarb_ar1()", "walks": "fixture_statarb_walks() -> (y, x)",
                           "regression": "n"}, {
        "ar1_adf_n": {0: -3.195140918945209, 1: -3.028303823805545, 2: -2.8728112248194493,
                      3: -2.9222227328410195},
        "walks_eg_lags1": 0.37052728581604655,
    }, "Measured (bit identity) / reproduced by this oracle", (), "§3.2, §0.6",
        "dlab statarb _engle_granger on 2cc035c gives the same values (lags 1 -3.028303823805545, lags 3 "
        "-2.9222227328410195, walks 0.37052728581604655 on numpy 2.5.5; 0.3705272858160451 on 1.26.4): "
        "this oracle's adf / engle_granger reproduce them to <= 4e-15 relative on both venvs"),
    Golden("G-KPSS", {"data": "fixture_kpss()", "lags": (0, 2, 4, "auto", "legacy")}, {
        "c_lags0": {"stat": 1.665651545060661, "pvalue": 0.01, "beyond_table": True},
        "c_lags2": {"stat": 0.6823667528064908, "pvalue": 0.015148477017591741, "beyond_table": False},
        "c_lags4": {"stat": 0.5774308528623171, "pvalue": 0.024688104285243897, "beyond_table": False},
        "c_auto": {"lags": 3, "stat": 0.6008709591393634, "pvalue": 0.022557185532785143,
                   "beyond_table": False},
        "c_legacy_lags": 10,
        "ct_lags0": {"stat": 0.08682824095134213, "pvalue": 0.1, "beyond_table": True},
        "ct_lags2": {"stat": 0.0402953200878562, "pvalue": 0.1, "beyond_table": True},
        "ct_lags4": {"stat": 0.04879563072703752, "pvalue": 0.1, "beyond_table": True},
        "ct_auto": {"lags": 3, "stat": 0.04077452405350681, "pvalue": 0.1, "beyond_table": True},
        "ct_legacy_lags": 10,
    }, "Derived", (), "§3.2",
        "HFO auto lags 3 at n 40 (contract §3.1 recipe); legacy ceil(12 (0.4)^(1/4)) = 10; p clamped to "
        "[0.01, 0.10] with beyond_table"),
    Golden("G-LB", {"data": "fixture_lb()", "lags": (1, 5, 10), "model_df": 0}, {
        "h1": {"Q": 4.703101816721, "pvalue": 0.030108232679733896, "BP": 4.4317690196024815,
               "pvalue_bp": 0.035275927986008246},
        "h5": {"Q": 102.2376890849048, "pvalue": 1.7835424158144163e-20, "BP": 91.28935175951096,
               "pvalue_bp": 3.6008944163060744e-18},
        "h10": {"Q": 188.79247318566513, "pvalue": 3.486898838951849e-35, "BP": 160.54235210621383,
                "pvalue_bp": 2.5038425235008282e-29},
        "rho_1_3": (0.2977169467666388, -0.7041840190824021, -0.5622191204792295),
        "default_lags": 10,
    }, "Derived", (), "§3.2", "default lags min(10, n // 5) = 10 at n 50"),
    Golden("G-ARCHLM", {"data": "fixture_archlm()", "nlags": (1, 4)}, {
        "q1": {"LM": 2.988406756470355, "nobs": 59, "pvalue": 0.08386264254044451, "F": 3.0411415789978,
               "pvalue_f": 0.08656993390332629},
        "q4": {"LM": 52.02082320223697, "nobs": 56, "pvalue": 1.3656926493443847e-10,
               "F": 166.68409812838385, "pvalue_f": 1.283570323761393e-28},
    }, "Derived", (), "§3.2", "LM = (n - q) R^2; residuals used as given (no demeaning)"),
    Golden("G-SIZES", {
        "lb_archlm": {"T": 1000, "reps": 4000, "seed": "default_rng([20261124, 32])", "LB_lags": 10,
                      "ARCH_LM_lags": 5, "nonslow_reps": 500, "nonslow_band_se": 4},
        "kpss_table": {"T": 1000, "reps": 100_000, "lags": 0},
        "eg_size": {"n": 500, "reps": 2000, "band_se": 3},
    }, {
        "LB10_size_measured": 0.0545, "ARCH_LM5_size_measured": 0.0467, "size_se": 0.0034,
        "kpss_tail_reader": {"c": (0.1005, 0.0494, 0.0260, 0.0102), "ct": (0.1017, 0.0522, 0.0260, 0.0101)},
        "kpss_tail_g0econ": {"c": (0.0998, 0.0496, 0.0261, 0.0106), "ct": (0.1013, 0.0524, 0.0255, 0.0100)},
    }, "MC", (), "§3.2",
        "measured documentation, never asserted as exact: sizes from the reader g03 seeds; KPSS tails at "
        "the table levels (0.10, 0.05, 0.025, 0.01) via kpss_null_stats (G0-econ re-run "
        "default_rng([20261125, 31 / 32]))"),
    Golden("G-YW", {"ar2": {"phi": (0.5, -0.3)}, "data": "fixture_yw()", "p": (1, 2, 3),
                    "acov": "biased (denominator n), demeaned"}, {
        "ar2_rho_1_2": (0.3846153846153846, -0.1076923076923077),
        "acov_0_3": (1.61, 0.991, 0.07199999999999988, -0.7070000000000001),
        "p1": {"phi": (0.615527950310559,), "sigma2": 1.0000118012422363},
        "p2": {"phi": (0.9466708156860261, -0.5379818499036346), "sigma2": 0.7105839148482099},
        "p3": {"phi": (0.7634376771737349, -0.21555189296881935, -0.34059353218907384),
               "sigma2": 0.6281533709569085},
        "pacf_1_3": (0.615527950310559, -0.5379818499036347, -0.34059353218907384),
    }, "Derived (Rev 2: G28 aligned with RF8)", ("RV-06", "RV-20"), "§3.2, §8.2",
        "the §3.2 (B2) part of G-YW; YW on the true AR(2) ACF recovers (0.5, -0.3); Levinson-Durbin = "
        "the Toeplitz solve. The HAR spec-literal regressor fixture (31.8 / 19.95) of §8.2 is roughvol's "
        "(_p6_oracle.roughvol). RV-06 (p lags) and RV-20 (Bartlett SE) are the roughvol consumers' ids"),
    Golden("G15-NODE", {
        "me11_chain": "fixture_me11_chain()",
        "g15": {"ladder": "5% ladder K = L x {0.70, ..., 1.50}, L = 745.38, BS at the mock skew",
                "butterfly": "+3.0 at 1.10 L (819.918)", "spread": "C(1.20 L) = C(1.15 L) + 0.5"},
    }, {
        "me11_second_differences": (-12.442261515416746, 12.767303154270834, -7.765083577982185),
        "me11_magnitude": {"monotone": -0.28579438335485574, "slope": -0.10323424633799472,
                           "convex": -0.14850798376380003, "lambda_gap": -0.14108258457560985},
        "g15_spread_monotone_exact": 0.5 / (0.05 * 745.38),
        "g15_measured_check_chain": {"butterfly_B10.call_convex": 0.054654429586332764,
                                     "spread_B6.call_monotone": 0.013415975743915813,
                                     "spread_B10.call_convex": 0.32594366874731356},
    }, "R-exact (ME-11 chain) / Measured (G15 check_chain magnitudes)", ("ME-11",), "§10.4",
        "ME-11: the arbitrage-free BS chain has negative np.diff(C, 2) but every lambda-form excess <= 0. "
        "G15: node_violation(K, C, discount=exp(-rT)) reproduced the Phase 5 check_chain magnitudes "
        "(mode 'market', measure 'traded') with relative difference 0.0 at G0-econ (scratch "
        "measurement); the spread's B6 excess is 0.5 / h exactly (h = 0.05 L). Measured values are "
        "documentation: G15 compares the library with node_violation computed in the test"),
]

#: contract Appendix A golden index for this domain
GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
del _G, _ADF
