"""Rough-volatility reference implementations for the Phase 6 tests (sub-gate G0-rough; contract §1.4).

Purpose
    The independent golden source for B6 (``dlab.roughvol`` fbm / rfsv / scaling / bias / adapters) and B7
    (forecast / benchmarks / evaluate / longmemory). Ported from the contract reader scripts
    ``p6_design/roughvol/rvlib.py``, ``g1_closed_forms.py``, ``g2_blup_vs_kernel.py`` and
    ``g7_correction_se_fixtures.py`` (contract Appendix B), with the E10 split quadrature of ``g11`` / the
    critic probe ``fa3_e10.py``, the discrete-scheme fOU variance of ``g6_fou_vt_e8.py`` and the architect's
    Revision 2 total-variance ratio ``arch_rev2/tv_bias.py``. numpy, scipy and the standard library only;
    nothing here imports ``dlab``. Contents:

    * moments and fBM / fGn: K_q (E1) with an independent quadrature, fBM covariance, fGn autocovariance
      (E15) and its double-difference form, the Davies-Harte circulant eigenvalues and sampler (the RF3
      normative draw ``z = fgn_rng.standard_normal((n_paths, 2, m))``), a Toeplitz-Cholesky sampler
      (n ≤ 2000);
    * scaling: the paper-literal offset-averaged m(q, Δ), the overlapping shortcut, a closed-form simple
      regression with classical SEs, the (H, ν) fit on log σ or log RV input (RV-12), the exact power-law
      m(q, Δ), ``split_sample_H`` (Revision 2, [X]);
    * the fOU autocovariance (E10): the spectral split quadrature of RF4 (NaN plus a diagnostic on any
      ``IntegrationWarning``), the corrected closed form for H > ½ (RV-02), an analytically continued
      closed form valid for every H ≠ ½ (an independent second method for H < ½), the printed (wrong)
      u^{2−2H} form, the catalog's unsplit recipe that fails at large lags (RV-24), the two-term
      Cheridito-Kawaguchi-Maejima asymptote (RV-13 clarification), m2 = 2(Var − Cov), the E8 limit ratio;
    * the Euler fOU scheme: a Python-loop path builder from given increments, the exact variance of the
      discrete scheme at step n and its stationary limit (RV-22), daily proxies (point / last-k / full day);
    * Appendix C: f(θ) closed (|1−θ|, RV-03), exact small-θ series (RV-18), quadrature definition,
      m^δ(Δ), Table C.1 (RV-04), the bias context, the RV-noise closed forms ([X] extension);
    * the forecast kernel (E11 / E12): W, its complement Wc by ``betainc`` (no cancellation), bucket
      masses, a per-bucket quadrature, the infinite identity ∫ du/((u+1)u^{H+½}) = π/cos(Hπ) (MC1), the
      renormalized short-history prefix weights of RF5, c(H) and an independent Mandelbrot-van Ness
      quadrature for it, a per-origin Python-loop predictor, E12 point and total forecasts, the exact
      Toeplitz MSE of a weight vector (point-sampled and daily-averaged variograms), the discrete BLUP
      MSE, the RV-01 point ratios and the Revision 2 ``total_variance_bias``;
    * long memory: fractional-differencing weights (recursion, Γ form, partial-sum closed form), a direct
      O(n²) fractional difference (RV-25), the biased ACF, Bartlett SEs (RV-20), V(t) and the exact
      expected V(t) slope on iid input (RV-26);
    * benchmarks: biased autocovariance, Yule-Walker by a direct Toeplitz solve, a separate
      Levinson-Durbin loop (reflection coefficients), the AR(p) theoretical ACF, iterated forecasts, the
      ψ-weight forecast-error variance, a direct-OLS AR forecast, HAR regressors (paper-literal divisors,
      the 6/21-term means, Corsi; RV-21) and a direct per-horizon HAR regression.

Conventions
    Time unit = trading sessions (spec §3.0). H dimensionless; ν per session^H on the **log σ** scale unless
    an argument says ``log_rv``; α per session; lags Δ in sessions; δ (``window``) the proxy averaging
    window in days. ``s`` = log σ² = log RV (the E11 / E12 scale: s = 2νW^H + C). Kernel bucket k covers
    u ∈ [k/Δ, (k+1)/Δ) (left alignment, the paper's). Daily proxies: a step path X of shape
    (n_paths, n_days·spd + 1) with X[:, 0] = X_0; day d covers the step values X[:, 1 + d·spd : 1 + (d+1)·spd]
    (the reader ``g4`` convention).

Equations (spec / paper numbering)
    E1   K_q = 2^{q/2} Γ((q+1)/2) / √π;  m(q, Δ) = K_q ν^q Δ^{qH} for log σ = ν W^H
    E15  γ(k) = h^{2H} ½(|k+1|^{2H} − 2|k|^{2H} + |k−1|^{2H}); ρ(1) = 2^{2H−1} − 1
    E10  Cov(Δ) = 2K ∫_0^∞ cos(Δx) x^{1−2H}/(α² + x²) dx, K = ν²Γ(2H+1) sin(πH)/(2π); Var = ½ν²Γ(2H+1)α^{−2H}
         corrected closed form (H > ½, RV-02): pre·{e^{−x}Γ(2H−1) + e^{−x}∫_0^x e^u u^{2H−2}du
         + e^{x}∫_x^∞ e^{−u}u^{2H−2}du}, pre = H(2H−1)ν²/(2α^{2H}), x = αΔ
    E8   (Var − Cov(Δ)) / (½ν²Δ^{2H}) → 1 as α → 0
    E11  w_k = Wc(k/Δ) − Wc((k+1)/Δ), Wc(x) = I_{1/(1+x)}(½+H, ½−H), W(x) = I_{x/(1+x)}(½−H, ½+H)
    E12  σ̂²_{t+Δ} = exp(ŝ + 2c(H)ν²Δ^{2H}), c(H) = Γ(3/2−H)/(Γ(H+½)Γ(2−2H))  ("paper")
         exp(ŝ + 2ν² MSE_unit(w, Δ, H))  ("discrete" [X]),
         MSE_unit(w, Δ, H) = Σ_j w_j G(Δ+j) − ½ Σ_jk w_j w_k G(|j−k|), G(n) = n^{2H}
    App. C  f(θ) = [(1+θ)^a − 2 − 2θ^a + |1−θ|^a] / ((2H+1)(2H+2)θ²), a = 2H+2;
            m^δ(Δ) = α²Δ^{2H} f(δ/Δ)
    Euler  X_{n+1} = X_n + ν dW_n + αδt(m − X_n); Var X_n = ν²δt^{2H} b'Γb, b_k = (1 − αδt)^k

Units
    Variances of log σ in (log units)²; RV, σ² decimal² per session (unannualized); totals summed over
    sessions; everything dimensionless otherwise. Nothing here annualizes.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (G01 … G29, G14b) plus ``RV-23-SIM`` and
    ``SCALING-EXACT`` to its setup, its values (computed once with this module at full precision, numpy
    2.5.5 / scipy 1.18.1; MC and Measured values are documentation, never asserted as exact), provenance
    label and ERRATA ids. ``tests/infra/test_p6_oracle_rough.py`` recomputes every deterministic value;
    tests compare against values these functions compute inside the test, never against the contract's
    printed digits. Stored ``betainc``-based constants compared on the other venv need rel ≥ 1e-11
    (scipy 1.11.4 vs 1.18.1 differ by up to 1.75e-12; contract §1.4).

Limitations
    Slow by design: the Euler path, the per-origin kernel predictor, the direct fractional difference and
    the offset estimator are Python loops; the spectral E10 costs about 1 ms per lag. ``fgn_cholesky``
    refuses n > 2000 (``CHOLESKY_ORACLE_MAX_N``). ``fou_autocov_continued`` cancels between x^s/s and
    e^{x}Γ(s, x) at small α·Δ for H near 0 and refuses 0 < |H − ½| < 1e-6; measured agreement with the
    split quadrature is ≤ 3.4e-14·Var over H ∈ [.02, .95], α ∈ [1e-3, .5], Δ ≤ 200 (both venvs, no
    IntegrationWarning). The split quadrature with epsabs = 1e-12·Var stays within 1e-7 of the two-term
    asymptote for α·Δ ∈ [50, 2500] at H ∈ {.02, .14, .30, .53, .95} (the readers' default-epsabs run ``g11``
    fell to 0.96 at H .02, αΔ 2500); beyond α·Δ ≈ 2500 it is untested, and any ``IntegrationWarning``
    returns NaN. The f(θ) series is used below θ = 1e-2 only. Scaling, Table C.1 and RV-noise fits are
    ordinary least squares on log m (no weighting), as in the paper. The daily-proxy step convention and
    the ``split_block_bounds`` sizes (``numpy.array_split``) are this oracle's; a library that differs is
    compared through ``split_sample_H(..., block_bounds=...)`` or by passing the same step arrays.

Sources: Phase 6 interface contract §0.3 RF1–RF14, §1.4, §7, §8, Appendix A, Appendix B;
    SPEC_ROUGH_VOLATILITY §3.0–§3.10, §5.1–§5.6, §6.1–§6.7, §7.2–§7.3, §9.1; catalog RV.C01–RV.C08;
    ERRATA RV-01 … RV-06, RV-08 … RV-27.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import integrate, linalg, optimize, special

__all__ = [
    # constants
    "DEFAULT_K", "DEFAULT_Q_GRID", "DEFAULT_DELTAS", "HURST_GUARDRAIL", "F_THETA_SERIES_BELOW",
    "CHOLESKY_ORACLE_MAX_N", "DH_NEG_TOL", "E10_EPSABS_REL",
    # streams
    "rf3_streams",
    # moments, fBM, fGn
    "K_q", "K_q_quad", "fbm_cov", "fgn_autocov", "fgn_autocov_via_fbm", "fgn_rho1", "fgn_toeplitz",
    "dh_eigenvalues", "fgn_davies_harte", "fgn_cholesky", "fbm_levels",
    # scaling
    "m_q_delta_offset", "m_q_delta_overlap", "ols_line", "scaling_fit", "scaling_exact_m",
    "split_block_bounds", "split_sample_H",
    # fOU (E10, E8) and the Euler scheme
    "fou_variance", "fou_autocov_spectral", "fou_autocov_closed_form", "fou_autocov_continued",
    "fou_autocov_printed_form", "fou_autocov_catalog_recipe", "fou_autocov_asymptote", "fou_m2",
    "e8_limit_ratio", "fou_euler_from_increments", "fou_euler_paths", "fou_euler_variance",
    "fou_euler_stationary_variance", "daily_proxy",
    # Appendix C and RV noise
    "f_theta", "f_theta_closed", "f_theta_series", "f_theta_quad", "m_delta", "table_c1",
    "bias_context", "rv_noise_moments", "rv_noise_bias",
    # kernel and forecasts
    "kernel_W", "kernel_Wc", "kernel_bucket_masses", "kernel_bucket_masses_naive",
    "kernel_bucket_masses_centered", "kernel_bucket_masses_quad", "kernel_identity_quad",
    "kernel_mass_quantile", "kernel_weights", "c_H", "c_H_mvn", "kernel_predict_last",
    "kernel_predict_path", "e12_point_constant", "e12_total_constant", "predict_variance_last",
    "predict_total_variance_last", "variogram_point", "variogram_daily_average", "mse_weights",
    "mse_weights_dense", "mse_unit", "mse_blup", "point_correction_ratio", "exact_total_variance_constant",
    "total_variance_bias",
    # long memory
    "fracdiff_weights", "fracdiff_weights_gamma", "fracdiff_partial_sum", "fracdiff_direct",
    "acf_biased", "bartlett_se", "vt_curve", "vt_slope", "vt_expected_iid", "vt_expected_iid_slope",
    # benchmarks
    "biased_autocov", "yule_walker_solve", "levinson_durbin", "ar_theoretical_acf",
    "ar_iterated_forecast", "ar_psi_weights", "ar_forecast_error_variance", "ar_direct_ols_forecast",
    "har_regressors", "har_direct",
    # goldens
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
]

#: kernel truncation in sessions (plan §7; contract RF5)
DEFAULT_K = 1000
#: paper q grid and Δ grid (spec §3.2; contract §7.1)
DEFAULT_Q_GRID = (0.5, 1.0, 1.5, 2.0, 3.0)
DEFAULT_DELTAS = tuple(range(1, 31))
#: forecaster guardrail on a trailing Ĥ (contract RF7; spec §6.3)
HURST_GUARDRAIL = (0.02, 0.45)
#: f(θ) uses the exact series below this θ (contract §7.1 f_theta; ERRATA RV-18)
F_THETA_SERIES_BELOW = 1e-2
#: the oracle's Toeplitz-Cholesky refuses larger n (contract §1.4: "n ≤ 2000")
CHOLESKY_ORACLE_MAX_N = 2000
#: Davies-Harte: λ_min < −DH_NEG_TOL·λ_max raises; smaller negatives are clipped (contract §7.1)
DH_NEG_TOL = 1e-10
#: E10 quadrature absolute tolerance, relative to Var, on the covariance value (contract RF4 / §7.1)
E10_EPSABS_REL = 1e-12

_SQRT_PI = math.sqrt(math.pi)


def _ro(obj: Any) -> Any:
    """Recursively read-only copy: dict → MappingProxyType, list → tuple, ndarray → read-only copy."""
    if isinstance(obj, Mapping):
        return MappingProxyType({k: _ro(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_ro(v) for v in obj)
    if isinstance(obj, np.ndarray):
        out = obj.copy()
        out.setflags(write=False)
        return out
    return obj


def _check_H(H: float, lo: float = 0.0, hi: float = 1.0, name: str = "H") -> float:
    H = float(H)
    if not (lo < H < hi):
        raise ValueError(f"{name} must lie in ({lo}, {hi}), got {H!r}")
    return H


# ============================================================================================== #
# streams (contract RF3)
# ============================================================================================== #
def rf3_streams(seed: int) -> tuple[np.random.Generator, np.random.Generator, np.random.Generator]:
    """The contract RF3 streams for an integer seed: ``np.random.default_rng(seed).spawn(3)`` =
    (fgn_rng, price_rng, noise_rng). ``dlab._util.rng.make_rng(int)`` returns ``default_rng(int)``, so a
    library simulation with ``seed=s`` draws its fGn from ``rf3_streams(s)[0]`` (spawning does not advance
    the parent). Requires numpy ≥ 1.25 (``Generator.spawn``; both venvs)."""
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be a non-negative int, got {seed!r}")
    fgn_rng, price_rng, noise_rng = np.random.default_rng(int(seed)).spawn(3)
    return fgn_rng, price_rng, noise_rng


# ============================================================================================== #
# moments, fBM, fGn (E1, E15, Davies-Harte, Cholesky)
# ============================================================================================== #
def K_q(q):
    """E1: K_q = E|Z|^q = 2^{q/2} Γ((q+1)/2)/√π (vectorized)."""
    q = np.asarray(q, dtype=float)
    out = np.exp(0.5 * q * math.log(2.0) + special.gammaln((q + 1.0) / 2.0)) / _SQRT_PI
    return float(out) if out.ndim == 0 else out


def K_q_quad(q: float) -> float:
    """E|Z|^q by quadrature of 2∫_0^∞ z^q φ(z) dz (an independent check of ``K_q``)."""
    q = float(q)
    v = integrate.quad(lambda z: z**q * math.exp(-0.5 * z * z), 0.0, np.inf, epsabs=0.0, epsrel=1e-13,
                       limit=200)[0]
    return 2.0 * v / math.sqrt(2.0 * math.pi)


def fbm_cov(t, s, H):
    """fBM covariance ½(t^{2H} + s^{2H} − |t − s|^{2H}) (t, s ≥ 0; vectorized)."""
    t = np.asarray(t, dtype=float)
    s = np.asarray(s, dtype=float)
    out = 0.5 * (t ** (2 * H) + s ** (2 * H) - np.abs(t - s) ** (2 * H))
    return float(out) if out.ndim == 0 else out


def fgn_autocov(k, H, h=1.0):
    """E15: γ(k) = h^{2H} ½(|k+1|^{2H} − 2|k|^{2H} + |k−1|^{2H}) (vectorized; γ(0) = h^{2H})."""
    k = np.abs(np.asarray(k, dtype=float))
    out = h ** (2 * H) * 0.5 * (np.abs(k + 1.0) ** (2 * H) - 2.0 * k ** (2 * H) + np.abs(k - 1.0) ** (2 * H))
    return float(out) if out.ndim == 0 else out


def fgn_autocov_via_fbm(k: int, H: float) -> float:
    """E15 as the double difference Cov(W_{k+1} − W_k, W_1 − W_0) of the fBM covariance (k ≥ 0)."""
    k = float(k)
    return (fbm_cov(k + 1.0, 1.0, H) - fbm_cov(k + 1.0, 0.0, H) - fbm_cov(k, 1.0, H)
            + fbm_cov(k, 0.0, H))


def fgn_rho1(H):
    """Lag-1 correlation of fGn: 2^{2H−1} − 1."""
    out = 2.0 ** (2 * np.asarray(H, dtype=float) - 1.0) - 1.0
    return float(out) if np.ndim(out) == 0 else out


def fgn_toeplitz(n: int, H: float, h: float = 1.0) -> np.ndarray:
    """The (n, n) fGn covariance matrix toeplitz(γ(0..n−1))."""
    return linalg.toeplitz(fgn_autocov(np.arange(n), H, h))


def dh_eigenvalues(n: int, H: float) -> np.ndarray:
    """Wood-Chan / Davies-Harte circulant eigenvalues for unit spacing: c = [γ0..γn, γ_{n−1}..γ1]
    (length m = 2n), λ = Re FFT(c)."""
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    g = fgn_autocov(np.arange(n + 1), H)
    c = np.concatenate([g, g[-2:0:-1]])
    return np.fft.fft(c).real


def fgn_davies_harte(n: int, H: float, *, n_paths: int = 1, h: float = 1.0,
                     rng: np.random.Generator) -> np.ndarray:
    """Exact fGn sample (n_paths, n) with spacing h (Var = h^{2H}) by circulant embedding (RF3 rule):
    z = rng.standard_normal((n_paths, 2, m)); x = Re FFT(√(λ/m)(z0 + i z1))[:, :n] · h^H.
    λ_min < −DH_NEG_TOL·λ_max raises; smaller negatives are clipped to 0."""
    lam = dh_eigenvalues(n, H)
    if lam.min() < -DH_NEG_TOL * lam.max():
        raise ValueError(f"Davies-Harte embedding not PSD at n {n}, H {H}: min eigenvalue {lam.min()!r}")
    m = lam.size
    z = rng.standard_normal((n_paths, 2, m))
    w = np.sqrt(np.maximum(lam, 0.0) / m) * (z[:, 0] + 1j * z[:, 1])
    return np.fft.fft(w, axis=-1).real[:, :n] * h**H


def fgn_cholesky(n: int, H: float, *, n_paths: int = 1, h: float = 1.0,
                 rng: np.random.Generator) -> np.ndarray:
    """Exact fGn sample (n_paths, n) by the Cholesky factor of the Toeplitz covariance (no jitter):
    z = rng.standard_normal((n_paths, n)); x = z Lᵀ. Refuses n > CHOLESKY_ORACLE_MAX_N."""
    if n > CHOLESKY_ORACLE_MAX_N:
        raise ValueError(f"fgn_cholesky is limited to n <= {CHOLESKY_ORACLE_MAX_N}, got {n}")
    L = np.linalg.cholesky(fgn_toeplitz(n, H, h))
    z = rng.standard_normal((n_paths, n))
    return z @ L.T


def fbm_levels(increments) -> np.ndarray:
    """Levels with a leading 0: (…, n) increments → (…, n + 1) cumulative sums."""
    inc = np.asarray(increments, dtype=float)
    zeros = np.zeros(inc.shape[:-1] + (1,))
    return np.concatenate([zeros, np.cumsum(inc, axis=-1)], axis=-1)


# ============================================================================================== #
# scaling (spec §3.2, §6.2, §6.3)
# ============================================================================================== #
def m_q_delta_offset(x, q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS) -> np.ndarray:
    """Paper-literal m(q, Δ): for each Δ and each offset j < Δ, the mean of |diff(x[j::Δ])|^q, then the
    average over the Δ offsets. Returns (Q, D)."""
    x = np.asarray(x, dtype=float)
    q_grid = [float(q) for q in q_grid]
    out = np.empty((len(q_grid), len(deltas)))
    for jd, D in enumerate(deltas):
        D = int(D)
        acc = np.zeros(len(q_grid))
        for j in range(D):
            inc = np.abs(np.diff(x[j::D]))
            if inc.size == 0:
                raise ValueError(f"series too short for Δ {D} (offset {j} has no increment)")
            acc += np.array([np.mean(inc**q) for q in q_grid])
        out[:, jd] = acc / D
    return out


def m_q_delta_overlap(x, q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS) -> np.ndarray:
    """Overlapping shortcut: m(q, Δ) = mean |x[t+Δ] − x[t]|^q. Returns (Q, D)."""
    x = np.asarray(x, dtype=float)
    out = np.empty((len(q_grid), len(deltas)))
    for jd, D in enumerate(deltas):
        inc = np.abs(x[int(D):] - x[:-int(D)])
        out[:, jd] = [np.mean(inc ** float(q)) for q in q_grid]
    return out


def ols_line(x, y) -> dict[str, Any]:
    """Simple regression y = a + b x by centred sums (independent of lstsq): intercept, slope, classical
    SEs (s² = SSR/(n − 2)), R², residuals, SSR."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    n = x.size
    if n < 3 or y.size != n:
        raise ValueError("ols_line needs n >= 3 matching points")
    xb, yb = x.mean(), y.mean()
    sxx = float(np.sum((x - xb) ** 2))
    sxy = float(np.sum((x - xb) * (y - yb)))
    syy = float(np.sum((y - yb) ** 2))
    b = sxy / sxx
    a = yb - b * xb
    resid = y - a - b * x
    ssr = float(resid @ resid)
    s2 = ssr / (n - 2)
    return {"intercept": float(a), "slope": float(b), "se_intercept": math.sqrt(s2 * (1.0 / n + xb * xb / sxx)),
            "se_slope": math.sqrt(s2 / sxx), "r2": 1.0 - ssr / syy if syy > 0 else float("nan"),
            "resid": resid, "ssr": ssr, "n": n}


def scaling_fit(x, *, input_scale: str = "log_sigma", q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS,
                method: str = "offset") -> dict[str, Any]:
    """(H, ν) from per-q OLS of log m(q, Δ) on log Δ (spec §3.2 / §6.3).

    ζ_q = slope, b_q = intercept (on the input scale), Ĥ = ζ_2/2. ν on log σ: exp(b_2/2) for
    ``input_scale="log_sigma"``; for ``"log_rv"`` (s = 2 log σ) ν = ½ exp(b_2/2) and the log σ intercepts are
    b_q − q log 2 (RV-12). T < 10·max(Δ) raises (RF14). Monofractality: slope of ζ_q on q through the origin
    and the spread max − min of ζ_q/q."""
    if input_scale not in ("log_sigma", "log_rv"):
        raise ValueError(f"input_scale must be 'log_sigma' or 'log_rv', got {input_scale!r}")
    if method not in ("offset", "overlap"):
        raise ValueError(f"method must be 'offset' or 'overlap', got {method!r}")
    x = np.asarray(x, dtype=float)
    q_arr = np.asarray(q_grid, dtype=float)
    d_arr = np.asarray(deltas, dtype=float)
    if 2.0 not in set(q_arr.tolist()):
        raise ValueError("q_grid must contain 2")
    if x.size < 10 * int(d_arr.max()):
        raise ValueError(f"series length {x.size} < 10·max(deltas) = {10 * int(d_arr.max())} (RF14)")
    m = (m_q_delta_offset if method == "offset" else m_q_delta_overlap)(x, q_arr, [int(d) for d in d_arr])
    ld = np.log(d_arr)
    fits = [ols_line(ld, np.log(m[i])) for i in range(q_arr.size)]
    zeta = np.array([f["slope"] for f in fits])
    icpt = np.array([f["intercept"] for f in fits])
    i2 = int(np.flatnonzero(q_arr == 2.0)[0])
    shift = q_arr * math.log(2.0) if input_scale == "log_rv" else np.zeros_like(q_arr)
    nu = math.exp(icpt[i2] / 2.0) * (0.5 if input_scale == "log_rv" else 1.0)
    return {
        "H": float(zeta[i2] / 2.0), "nu": float(nu), "zeta": zeta, "intercept": icpt,
        "intercept_log_sigma": icpt - shift,
        "zeta_se": np.array([f["se_slope"] for f in fits]), "intercept_se": np.array([f["se_intercept"] for f in fits]),
        "r2": np.array([f["r2"] for f in fits]), "H_se_ols": float(fits[i2]["se_slope"] / 2.0),
        "m": m, "q_grid": q_arr, "deltas": d_arr, "n": int(x.size), "input_scale": input_scale,
        "monofractal": {"slope_through_origin": float(q_arr @ zeta / (q_arr @ q_arr)),
                        "zeta_over_q_spread": float(np.ptp(zeta / q_arr))},
    }


def scaling_exact_m(H: float, nu: float, q_grid=DEFAULT_Q_GRID, deltas=DEFAULT_DELTAS) -> np.ndarray:
    """The exact power law m(q, Δ) = K_q ν^q Δ^{qH} (Q, D) of log σ = ν W^H."""
    q = np.asarray(q_grid, dtype=float)[:, None]
    d = np.asarray(deltas, dtype=float)[None, :]
    return np.asarray(K_q(q)) * nu**q * d ** (q * H)


def split_block_bounds(n: int, n_splits: int) -> tuple[tuple[int, int], ...]:
    """Contiguous half-open blocks [start, stop) with ``numpy.array_split`` sizes (the first n % k blocks
    get one extra observation)."""
    if n_splits < 1:
        raise ValueError(f"n_splits must be >= 1, got {n_splits}")
    base, extra = divmod(int(n), int(n_splits))
    bounds, start = [], 0
    for i in range(n_splits):
        stop = start + base + (1 if i < extra else 0)
        bounds.append((start, stop))
        start = stop
    return tuple(bounds)


def split_sample_H(x, *, n_splits: int = 2, input_scale: str = "log_sigma", block_bounds=None,
                   **fit_kwargs) -> dict[str, Any]:
    """[X] Table B.2 analogue (contract §7.1, Revision 2): ``scaling_fit`` on each contiguous block and on
    the whole series. ``block_bounds`` (half-open (start, stop) pairs) overrides the default
    ``split_block_bounds``; a block shorter than 10·max(Δ) raises naming ``n_splits``."""
    x = np.asarray(x, dtype=float)
    deltas = fit_kwargs.get("deltas", DEFAULT_DELTAS)
    bounds = tuple(tuple(map(int, b)) for b in (block_bounds or split_block_bounds(x.size, n_splits)))
    need = 10 * int(max(deltas))
    for a, b in bounds:
        if b - a < need:
            raise ValueError(f"n_splits {n_splits}: block [{a}, {b}) has {b - a} < 10·max(deltas) = {need}")
    fits = [scaling_fit(x[a:b], input_scale=input_scale, **fit_kwargs) for a, b in bounds]
    full = scaling_fit(x, input_scale=input_scale, **fit_kwargs)
    return {"H": np.array([f["H"] for f in fits]), "nu": np.array([f["nu"] for f in fits]),
            "H_full": full["H"], "nu_full": full["nu"], "block_bounds": bounds, "fits": tuple(fits)}


# ============================================================================================== #
# fOU autocovariance (E10), E8, the Euler scheme
# ============================================================================================== #
def fou_variance(H, nu, alpha):
    """Var = ½ν²Γ(2H+1)α^{−2H} (vectorized)."""
    H = np.asarray(H, dtype=float)
    out = 0.5 * np.asarray(nu, dtype=float) ** 2 * special.gamma(2 * H + 1) * np.asarray(alpha, dtype=float) ** (-2 * H)
    return float(out) if np.ndim(out) == 0 else out


def _spectral_K(H: float, nu: float) -> float:
    return nu**2 * special.gamma(2 * H + 1) * math.sin(math.pi * H) / (2.0 * math.pi)


def fou_autocov_spectral(lag: float, H: float, nu: float, alpha: float, *, epsabs_rel: float = E10_EPSABS_REL,
                         return_info: bool = False):
    """E10 by the RF4 split quadrature: ε = min(1, 1/Δ); ``quad(weight="alg", wvar=(1−2H, 0))`` of
    cos(Δx)/(α²+x²) on [0, ε], QAWO ``weight="cos"`` of x^{1−2H}/(α²+x²) on [ε, 1] and QAWF on [1, ∞);
    epsabs = epsabs_rel·Var/(2K) on the raw integral (i.e. epsabs_rel·Var on the covariance). Δ = 0 returns
    the closed-form Var. Any ``IntegrationWarning`` → NaN with ``info["integration_warning"]``."""
    H = _check_H(H)
    lag = float(abs(lag))
    V = fou_variance(H, nu, alpha)
    info: dict[str, Any] = {"var": V}
    if lag == 0.0:
        return (V, info) if return_info else V
    K = _spectral_K(H, nu)
    ea = epsabs_rel * V / (2.0 * K)
    a2 = alpha * alpha
    eps = min(1.0, 1.0 / lag)
    f = lambda x: x ** (1.0 - 2.0 * H) / (a2 + x * x)  # noqa: E731
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v0 = integrate.quad(lambda x: math.cos(lag * x) / (a2 + x * x), 0.0, eps, weight="alg",
                            wvar=(1.0 - 2.0 * H, 0.0), epsabs=ea, epsrel=1e-13, limit=200)[0]
        v1 = (integrate.quad(f, eps, 1.0, weight="cos", wvar=lag, epsabs=ea, epsrel=1e-13, limit=200)[0]
              if eps < 1.0 else 0.0)
        v2 = integrate.quad(f, 1.0, np.inf, weight="cos", wvar=lag, epsabs=ea, limlst=400)[0]
    msgs = [str(w.message) for w in caught if issubclass(w.category, integrate.IntegrationWarning)]
    if msgs:
        info["integration_warning"] = msgs
        val = float("nan")
    else:
        val = float(2.0 * K * (v0 + v1 + v2))
    info["pieces"] = (v0, v1, v2)
    return (val, info) if return_info else val


def _exp_upper_gamma(s: float, x: float) -> float:
    """e^{x} Γ(s, x) = ∫_0^∞ e^{−v} (x + v)^{s−1} dv (x > 0, any real s)."""
    return integrate.quad(lambda v: math.exp(-v) * (x + v) ** (s - 1.0), 0.0, np.inf, epsabs=0.0,
                          epsrel=1e-13, limit=400)[0]


def _exp_lower_part(s: float, x: float, continued: bool) -> float:
    """e^{−x}·∫_0^x e^u u^{s−1} du (s > 0), or for ``continued`` e^{−x}·∫_0^x (e^u − 1) u^{s−1} du
    (s > −1), as ∫ (e^{u−x} − c·e^{−x}) u^{s−1} du with the u^{s} / u^{s−1} endpoint carried by an
    algebraic weight. Split at x − 60 so the mass near u = x is integrated on its own."""
    def piece_alg(lo, hi):  # integrand · u^{s−1}; the weight carries u^{s} (continued) or u^{s−1}
        if continued:
            g = lambda u: (math.exp(-x) * math.expm1(u) if u <= 1.0 else math.exp(u - x) - math.exp(-x)) / u if u > 0 else math.exp(-x)  # noqa: E731,E501
            return integrate.quad(g, lo, hi, weight="alg", wvar=(s, 0.0), epsabs=0.0, epsrel=1e-13, limit=400)[0]
        return integrate.quad(lambda u: math.exp(u - x), lo, hi, weight="alg", wvar=(s - 1.0, 0.0),
                              epsabs=0.0, epsrel=1e-13, limit=400)[0]

    def piece_reg(lo, hi):
        c = 1.0 if continued else 0.0
        return integrate.quad(lambda u: (math.exp(u - x) - c * math.exp(-x)) * u ** (s - 1.0), lo, hi,
                              epsabs=0.0, epsrel=1e-13, limit=400)[0]

    if x <= 60.0:
        return piece_alg(0.0, x)
    return piece_alg(0.0, x - 60.0) + piece_reg(x - 60.0, x)


def fou_autocov_closed_form(lag: float, H: float, nu: float, alpha: float) -> float:
    """E10 corrected closed form (exponent u^{2H−2}; ERRATA RV-02), valid for H > ½ only:
    pre·{e^{−x}Γ(2H−1) + e^{−x}∫_0^x e^u u^{2H−2}du + e^{x}∫_x^∞ e^{−u}u^{2H−2}du}, x = αΔ."""
    H = float(H)
    if not (0.5 < H < 1.0):
        raise ValueError(f"the corrected closed form needs H in (1/2, 1), got {H!r} (RV-02)")
    x = alpha * abs(float(lag))
    if x == 0.0:
        return fou_variance(H, nu, alpha)
    s = 2.0 * H - 1.0
    pre = H * (2.0 * H - 1.0) * nu**2 / (2.0 * alpha ** (2.0 * H))
    return float(pre * (math.exp(-x) * special.gamma(s) + _exp_lower_part(s, x, False) + _exp_upper_gamma(s, x)))


def fou_autocov_continued(lag: float, H: float, nu: float, alpha: float) -> float:
    """E10 closed form by analytic continuation in s = 2H − 1, valid for every H ∈ (0, 1) (an independent
    second method for H < ½, where the RV-02 form diverges at u = 0):
    Cov = pre·{e^{−x}[Γ(s) + x^s/s + ∫_0^x (e^u − 1)u^{s−1}du] + e^{x}Γ(s, x)}, pre = H(2H−1)ν²/(2α^{2H}).
    For H > ½ it equals ``fou_autocov_closed_form``; H = ½ is the OU covariance ν²e^{−αΔ}/(2α). Δ = 0
    returns Var. Refuses 0 < |H − ½| < 1e-6 (cancellation)."""
    H = _check_H(H)
    x = alpha * abs(float(lag))
    if x == 0.0:
        return fou_variance(H, nu, alpha)
    s = 2.0 * H - 1.0
    if s == 0.0:
        return nu**2 * math.exp(-x) / (2.0 * alpha)
    if abs(s) < 2e-6:
        raise ValueError(f"H too close to 1/2 for the continued form: {H!r}")
    pre = H * s * nu**2 / (2.0 * alpha ** (2.0 * H))
    head = math.exp(-x) * (float(special.gamma(s)) + x**s / s) if x < 700.0 else 0.0
    return float(pre * (head + _exp_lower_part(s, x, True) + _exp_upper_gamma(s, x)))


def fou_autocov_printed_form(lag: float, H: float, nu: float, alpha: float) -> float:
    """The spec's printed E10 closed form with exponent u^{2−2H} (WRONG; ERRATA RV-02), H > ½ only:
    0.051084 at Δ 0 (H .53, α .5, ν .3) instead of Var 0.0963427510. For refusal / demonstration tests."""
    H = float(H)
    if not (0.5 < H < 1.0):
        raise ValueError(f"the printed form is reproduced for H in (1/2, 1) only, got {H!r}")
    x = alpha * abs(float(lag))
    e = 2.0 - 2.0 * H
    pre = H * (2.0 * H - 1.0) * nu**2 / (2.0 * alpha ** (2.0 * H))
    i1 = (integrate.quad(lambda u: math.exp(u - x) * u**e, 0.0, x, epsabs=0.0, epsrel=1e-13, limit=400)[0]
          if x > 0 else 0.0)
    i2 = integrate.quad(lambda v: math.exp(-v) * (x + v) ** e, 0.0, np.inf, epsabs=0.0, epsrel=1e-13, limit=400)[0]
    return float(pre * (math.exp(-x) * special.gamma(2.0 * H - 1.0) + i1 + i2))


def fou_autocov_catalog_recipe(lag: float, H: float, nu: float, alpha: float) -> tuple[float, tuple[str, ...]]:
    """The catalog RV.C03 recipe without the ε split (ERRATA RV-24; reader ``g10``): ``weight="alg"`` on
    [0, 1] plus QAWF on [1, ∞) (limit 400, limlst 400, epsabs 1e-17). Returns (value, warning messages).
    At H .14, α .5, Δ 5000 it returns about +5.79e-6 (true −1.5759e-8) with an IntegrationWarning.
    The wrong value depends on the QUADPACK build: documentation only (Measured)."""
    H = _check_H(H)
    lag = float(abs(lag))
    K = _spectral_K(H, nu)
    a2 = alpha * alpha
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        v0 = integrate.quad(lambda x: math.cos(lag * x) / (a2 + x * x), 0.0, 1.0, weight="alg",
                            wvar=(1.0 - 2.0 * H, 0.0), limit=400)[0]
        v1 = integrate.quad(lambda x: x ** (1.0 - 2.0 * H) / (a2 + x * x), 1.0, np.inf, weight="cos", wvar=lag,
                            limlst=400, epsabs=1e-17)[0]
    return float(2.0 * K * (v0 + v1)), tuple(str(w.message) for w in caught)


def fou_autocov_asymptote(lag, H, nu, alpha, *, terms: int = 2):
    """Large-lag Cheridito-Kawaguchi-Maejima expansion (ERRATA RV-13 clarification, the prefactor is
    twice RV-13's printed ½): ν²α^{−2}H(2H−1)Δ^{2H−2} + ½ν²α^{−4}(2H)(2H−1)(2H−2)(2H−3)Δ^{2H−4}."""
    D = np.asarray(lag, dtype=float)
    t1 = nu**2 * alpha**-2 * H * (2 * H - 1) * D ** (2 * H - 2)
    out = t1 if terms == 1 else t1 + 0.5 * nu**2 * alpha**-4 * (2 * H) * (2 * H - 1) * (2 * H - 2) * (2 * H - 3) * D ** (2 * H - 4)
    return float(out) if np.ndim(out) == 0 else out


def fou_m2(lag: float, H: float, nu: float, alpha: float) -> float:
    """Model m(2, Δ) of the fOU = 2(Var − Cov(Δ)) (spectral E10)."""
    return float(2.0 * (fou_variance(H, nu, alpha) - fou_autocov_spectral(lag, H, nu, alpha)))


def e8_limit_ratio(lag: float, H: float, nu: float, alpha: float) -> float:
    """(Var − Cov(Δ)) / (½ν²Δ^{2H}) → 1 as α → 0 (E8 / Prop 3.1; contract G16)."""
    return float((fou_variance(H, nu, alpha) - fou_autocov_spectral(lag, H, nu, alpha)) / (0.5 * nu**2 * float(lag) ** (2 * H)))


def fou_euler_from_increments(dW, *, nu: float, alpha: float, m: float, x0, dt: float) -> np.ndarray:
    """Python-loop Euler fOU on log σ from given fGn increments dW (n_paths, n) at spacing dt:
    X_0 = x0, X_{i+1} = X_i + ν dW_i + α dt (m − X_i). Returns (n_paths, n + 1)."""
    dW = np.atleast_2d(np.asarray(dW, dtype=float))
    n_paths, n = dW.shape
    X = np.empty((n_paths, n + 1))
    X[:, 0] = x0
    a = alpha * dt
    for i in range(n):
        X[:, i + 1] = X[:, i] + nu * dW[:, i] + a * (m - X[:, i])
    return X


def fou_euler_paths(n_days: int, *, H: float, nu: float, alpha: float, m: float, x0=None,
                    steps_per_day: int = 1, n_paths: int = 1, rng: np.random.Generator) -> np.ndarray:
    """Euler fOU paths (n_paths, n_days·spd + 1) with exact Davies-Harte fGn at spacing dt = 1/spd drawn
    from ``rng`` (pass ``rf3_streams(seed)[0]`` to reproduce a library run). x0 defaults to m."""
    n = int(n_days) * int(steps_per_day)
    dt = 1.0 / steps_per_day
    dW = fgn_davies_harte(n, H, n_paths=n_paths, h=dt, rng=rng)
    return fou_euler_from_increments(dW, nu=nu, alpha=alpha, m=m, x0=m if x0 is None else x0, dt=dt)


def fou_euler_variance(n_steps: int, *, H: float, nu: float, alpha: float, dt: float) -> float:
    """Exact variance of the Euler scheme at step n from a deterministic X_0 (ERRATA RV-22):
    ν² dt^{2H} b'Γb, b_k = (1 − α dt)^k, k = 0..n−1, Γ = toeplitz(γ(0..n−1))."""
    b = (1.0 - alpha * dt) ** np.arange(int(n_steps))
    col = fgn_autocov(np.arange(int(n_steps)), H)
    return float(nu**2 * dt ** (2 * H) * (b @ linalg.matmul_toeplitz((col, col), b)))


def fou_euler_stationary_variance(*, H: float, nu: float, alpha: float, dt: float, tol: float = 1e-17) -> float:
    """Stationary variance of the Euler scheme: ν²dt^{2H}[γ(0) + 2Σ_{k≥1} γ(k)ρ^k]/(1 − ρ²), ρ = 1 − αdt,
    truncated where ρ^k < tol."""
    rho = 1.0 - alpha * dt
    if not (0.0 <= rho < 1.0):
        raise ValueError(f"need 0 < alpha·dt <= 1, got {alpha * dt!r}")
    kmax = int(math.ceil(math.log(tol) / math.log(rho))) if rho > 0 else 1
    if kmax > 50_000_000:
        raise ValueError(f"alpha·dt {alpha * dt!r} too small for the truncated stationary sum")
    k = np.arange(1, kmax + 1)
    s = fgn_autocov(0, H) + 2.0 * float(np.sum(fgn_autocov(k, H) * rho**k))
    return float(nu**2 * dt ** (2 * H) * s / (1.0 - rho * rho))


def daily_proxy(X, steps_per_day: int, kind: str = "full", k: int | None = None) -> np.ndarray:
    """Daily RV proxies (n_paths, n_days) from step log σ paths X (n_paths, n_days·spd + 1), X[:, 0] = X_0:
    ``"point"`` σ² at the day's last step (δ 0); ``"last_k"`` mean σ² over the day's last k steps
    (δ = k/spd); ``"full"`` mean σ² over the day's spd steps (δ 1). σ² = exp(2X)."""
    X = np.atleast_2d(np.asarray(X, dtype=float))
    spd = int(steps_per_day)
    n_days = (X.shape[1] - 1) // spd
    if n_days * spd + 1 != X.shape[1]:
        raise ValueError("X must have n_days·steps_per_day + 1 columns")
    v = np.exp(2.0 * X[:, 1:]).reshape(X.shape[0], n_days, spd)
    if kind == "point":
        return v[:, :, -1]
    if kind == "full":
        return v.mean(axis=2)
    if kind == "last_k":
        if k is None or not (1 <= int(k) <= spd):
            raise ValueError(f"k must be in [1, {spd}] for kind 'last_k', got {k!r}")
        return v[:, :, -int(k):].mean(axis=2)
    raise ValueError(f"kind must be 'point', 'last_k' or 'full', got {kind!r}")


# ============================================================================================== #
# Appendix C: f(θ), m^δ, Table C.1, bias context; RV noise
# ============================================================================================== #
def f_theta_closed(theta, H):
    """Closed form f(θ) = [(1+θ)^a − 2 − 2θ^a + |1−θ|^a] / ((2H+1)(2H+2)θ²), a = 2H+2 (θ > 0; RV-03 |1−θ|).
    Loses digits to cancellation at small θ (≈ 4.8e-9 at θ 1e-4, H .14; RV-18)."""
    th = np.asarray(theta, dtype=float)
    a = 2 * H + 2
    out = ((1 + th) ** a - 2 - 2 * th**a + np.abs(1 - th) ** a) / ((2 * H + 1) * (2 * H + 2) * th**2)
    return float(out) if out.ndim == 0 else out


def f_theta_series(theta, H, n_terms: int = 12):
    """Exact small-θ series (θ < 1; ERRATA RV-18), written without cancellation:
    f = 1 − 2θ^{2H}/D + (2/D) Σ_{k≥2} C(a, 2k) θ^{2k−2}, D = (2H+1)(2H+2), a = 2H+2."""
    th = np.asarray(theta, dtype=float)
    if np.any(th >= 1.0):
        raise ValueError("the f(θ) series needs θ < 1")
    a = 2 * H + 2
    D = (2 * H + 1) * (2 * H + 2)
    tail = np.zeros_like(th)
    for kk in range(n_terms, 1, -1):  # smallest terms first
        tail = tail + special.binom(a, 2 * kk) * th ** (2 * kk - 2)
    out = 1.0 - 2.0 * th ** (2 * H) / D + 2.0 * tail / D
    return float(out) if out.ndim == 0 else out


def f_theta(theta, H):
    """f(θ) with the exact series below ``F_THETA_SERIES_BELOW`` and the closed form above; f(0) = 1."""
    th = np.asarray(theta, dtype=float)
    small = th < F_THETA_SERIES_BELOW
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(small, f_theta_series(np.where(small, th, 0.0), H),
                       f_theta_closed(np.where(small, 1.0, th), H))
    out = np.where(th == 0.0, 1.0, out)
    return float(out) if out.ndim == 0 else out


def f_theta_quad(theta: float, H: float) -> float:
    """Definition by quadrature (RV-03 evidence): f = ∫_{−θ}^{θ} (θ − |r|)/θ² · ½(|1+r|^{2H} + |1−r|^{2H}
    − 2|r|^{2H}) dr, split at 0 and at ±1 when θ > 1."""
    th = float(theta)
    g = lambda r: (th - abs(r)) / th**2 * 0.5 * (abs(1 + r) ** (2 * H) + abs(1 - r) ** (2 * H) - 2 * abs(r) ** (2 * H))  # noqa: E731
    cuts = sorted({-th, 0.0, th} | ({-1.0, 1.0} if th > 1.0 else set()))
    return float(sum(integrate.quad(g, lo, hi, epsabs=0.0, epsrel=1e-13, limit=200)[0]
                     for lo, hi in zip(cuts[:-1], cuts[1:])))


def m_delta(lag, *, window: float, H: float, alpha: float):
    """Appendix C: m^δ(Δ) = α²Δ^{2H} f(δ/Δ) (δ = window in days; δ 0 gives α²Δ^{2H})."""
    D = np.asarray(lag, dtype=float)
    out = alpha**2 * D ** (2 * H) * (f_theta(window / D, H) if window > 0 else 1.0)
    return float(out) if np.ndim(out) == 0 else np.asarray(out)


def table_c1(*, H: float = 0.14, alpha: float = 0.3, windows=(0.0, 1.0 / 24.0, 1.0 / 3.0),
             deltas=tuple(range(1, 101))) -> dict[float, dict[str, float]]:
    """Table C.1 (RV-04): OLS of log m^δ(Δ) on log Δ over ``deltas``; α̂ = exp(b/2), Ĥ = slope/2."""
    ld = np.log(np.asarray(deltas, dtype=float))
    out = {}
    for w in windows:
        fit = ols_line(ld, np.log(m_delta(np.asarray(deltas, dtype=float), window=float(w), H=H, alpha=alpha)))
        out[float(w)] = {"alpha_hat": math.exp(fit["intercept"] / 2.0), "H_hat": fit["slope"] / 2.0}
    return out


def bias_context(*, window: float, deltas=DEFAULT_DELTAS, H: float, alpha: float = 1.0) -> dict[str, float]:
    """Proxy-window bias implied on a Δ grid (Appendix C): Ĥ, Ĥ − H, α̂ and α̂/α."""
    r = table_c1(H=H, alpha=alpha, windows=(float(window),), deltas=deltas)[float(window)]
    return {"H_hat": float(r["H_hat"]), "H_bias": float(r["H_hat"] - H), "alpha_hat": float(r["alpha_hat"]),
            "alpha_ratio": float(r["alpha_hat"] / alpha)}


def rv_noise_moments(M) -> tuple[float, float]:
    """[X] log RV = log IV + ε, ε = log(χ²_M/M) (Gaussian returns, M intraday returns):
    (Var ε, E ε) = (ψ'(M/2), ψ(M/2) − log(M/2))."""
    M = float(M)
    return float(special.polygamma(1, M / 2.0)), float(special.digamma(M / 2.0) - math.log(M / 2.0))


def rv_noise_bias(M, *, H: float, nu: float, deltas=DEFAULT_DELTAS) -> dict[str, float]:
    """[X] RV-noise bias on log σ̂ = ½ log RV: m(2, Δ) = ν²Δ^{2H} + ψ'(M/2)/2; OLS on log Δ gives Ĥ, ν̂."""
    ve, me = rv_noise_moments(M)
    D = np.asarray(deltas, dtype=float)
    fit = ols_line(np.log(D), np.log(nu**2 * D ** (2 * H) + ve / 2.0))
    return {"var_eps": ve, "mean_eps": me, "H_hat": fit["slope"] / 2.0, "H_bias": fit["slope"] / 2.0 - H,
            "nu_hat": math.exp(fit["intercept"] / 2.0)}


# ============================================================================================== #
# forecast kernel (E11), c(H), E12, exact MSEs
# ============================================================================================== #
def kernel_W(x, H):
    """Retained normalized kernel mass on [0, x]: W(x) = I_{x/(1+x)}(½ − H, ½ + H)."""
    x = np.asarray(x, dtype=float)
    out = special.betainc(0.5 - H, 0.5 + H, x / (1.0 + x))
    return float(out) if out.ndim == 0 else out


def kernel_Wc(x, H):
    """Complement 1 − W(x) = I_{1/(1+x)}(½ + H, ½ − H) (no cancellation)."""
    x = np.asarray(x, dtype=float)
    out = special.betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + x))
    return float(out) if out.ndim == 0 else out


def kernel_bucket_masses(H: float, delta: int, K: int = DEFAULT_K) -> np.ndarray:
    """Raw (unnormalized) left-bucket masses w_k = Wc(k/Δ) − Wc((k+1)/Δ), k = 0..K−1 (complement form)."""
    Wc = kernel_Wc(np.arange(K + 1) / float(delta), H)
    return Wc[:-1] - Wc[1:]


def kernel_bucket_masses_naive(H: float, delta: int, K: int = DEFAULT_K) -> np.ndarray:
    """The cancelling difference form W((k+1)/Δ) − W(k/Δ) (RV-15 demonstration: 2.3e-10 relative error at
    k 5000 vs 1.3e-12 for the complement form)."""
    W = kernel_W(np.arange(K + 1) / float(delta), H)
    return W[1:] - W[:-1]


def kernel_bucket_masses_centered(H: float, delta: int, K: int = DEFAULT_K) -> np.ndarray:
    """Centred buckets (deferred in P6, §14): bucket k covers [(k−½)/Δ, (k+½)/Δ), bucket 0 = [0, 1/(2Δ));
    raw masses (for the RV.C02 / C04 clarification MSE 0.7639 at Δ 1)."""
    k = np.arange(K)
    lo = np.maximum((k - 0.5) / delta, 0.0)
    return kernel_Wc(lo, H) - kernel_Wc((k + 0.5) / delta, H)


def kernel_bucket_masses_quad(H: float, delta: int, ks) -> np.ndarray:
    """Per-bucket quadrature c0·∫_{k/Δ}^{(k+1)/Δ} du/((u+1)u^{H+½}), c0 = cos(Hπ)/π; bucket 0 carries the
    u^{−H−½} endpoint by an algebraic weight."""
    c0 = math.cos(H * math.pi) / math.pi
    out = []
    for k in ks:
        lo, hi = k / float(delta), (k + 1) / float(delta)
        if k == 0:
            v = integrate.quad(lambda u: 1.0 / (1.0 + u), 0.0, hi, weight="alg", wvar=(-H - 0.5, 0.0),
                               epsabs=0.0, epsrel=1e-13, limit=200)[0]
        else:
            v = integrate.quad(lambda u: 1.0 / ((1.0 + u) * u ** (H + 0.5)), lo, hi, epsabs=0.0, epsrel=1e-13,
                               limit=200)[0]
        out.append(c0 * v)
    return np.array(out)


def kernel_identity_quad(H: float) -> float:
    """MC1: ∫_0^∞ du/((u+1)u^{H+½}) by quadrature (= π/cos(Hπ)); [1, ∞) mapped to (0, 1] by u = 1/v:
    ∫_0^1 [v^{−H−½} + v^{H−½}]/(1+v) dv, both endpoints by algebraic weights."""
    a = integrate.quad(lambda v: 1.0 / (1.0 + v), 0.0, 1.0, weight="alg", wvar=(-H - 0.5, 0.0), epsabs=0.0,
                       epsrel=1e-13)[0]
    b = integrate.quad(lambda v: 1.0 / (1.0 + v), 0.0, 1.0, weight="alg", wvar=(H - 0.5, 0.0), epsabs=0.0,
                       epsrel=1e-13)[0]
    return a + b


def kernel_mass_quantile(H: float, mass: float = 0.95) -> float:
    """r with W(r) = mass (brentq; RV-05: 30.369698 at H .14, 46.498710 at H .10 for 0.95)."""
    return float(optimize.brentq(lambda r: kernel_W(r, H) - mass, 1e-12, 1e12, xtol=1e-14, rtol=1e-15,
                                 maxiter=500))


def kernel_weights(H: float, delta: int, K: int = DEFAULT_K, n_hist: int | None = None) -> dict[str, Any]:
    """RF5 weights: raw masses for k < K, then the prefix w[:K_used] renormalized by its sum,
    K_used = min(K, n_hist). ``raw_mass`` = W(K_used/Δ) by ``betainc`` directly (the telescoped sum is the
    library's route; the self-test checks they agree). H must lie in (0, ½) (RF2)."""
    H = _check_H(H, 0.0, 0.5)
    K_used = int(K if n_hist is None else min(K, int(n_hist)))
    if K_used < 1 or int(delta) < 1:
        raise ValueError("need K_used >= 1 and delta >= 1")
    w = kernel_bucket_masses(H, int(delta), int(K))[:K_used]
    return {"weights": w / w.sum(), "raw": w, "raw_mass": kernel_W(K_used / float(delta), H), "K": int(K),
            "K_used": K_used, "short_history": K_used < int(K)}


def c_H(H):
    """E12 constant c(H) = Γ(3/2 − H)/(Γ(H + ½)Γ(2 − 2H)) (vectorized)."""
    H = np.asarray(H, dtype=float)
    out = np.exp(special.gammaln(1.5 - H) - special.gammaln(H + 0.5) - special.gammaln(2.0 - 2.0 * H))
    return float(out) if out.ndim == 0 else out


def c_H_mvn(H: float) -> float:
    """Independent c(H) = c_H²/(2H) from the Mandelbrot-van Ness normalization Var W_1 = 1:
    1/c_H² = 1/(2H) + ∫_0^∞ ((1+s)^{H−½} − s^{H−½})² ds ([1, ∞) mapped by s = 1/v) (RV-01 evidence)."""
    g = lambda s: ((1 + s) ** (H - 0.5) - s ** (H - 0.5)) ** 2  # noqa: E731
    gi = lambda v: ((1 + v) ** (H - 0.5) - 1.0) ** 2 * v ** (-1 - 2 * H) if v > 0 else 0.0  # noqa: E731
    a = integrate.quad(g, 0.0, 1.0, limit=200, epsabs=1e-15, epsrel=1e-12)[0]
    b = integrate.quad(gi, 0.0, 1.0, limit=200, epsabs=1e-15, epsrel=1e-12)[0]
    return 1.0 / (1.0 / (2 * H) + a + b) / (2 * H)


def kernel_predict_last(s_hist, H: float, delta: int, K: int = DEFAULT_K) -> float:
    """ŝ at the last origin by an explicit dot product: Σ_{k<K_used} w_k s_{t−k} (renormalized prefix)."""
    s = np.asarray(s_hist, dtype=float)
    kw = kernel_weights(H, delta, K, n_hist=s.size)
    return float(kw["weights"] @ s[::-1][: kw["K_used"]])


def kernel_predict_path(s, H: float, delta: int, K: int = DEFAULT_K) -> np.ndarray:
    """ŝ_{t+Δ} at every origin t = 0..n−1 by a per-origin Python loop (renormalized short-history prefix)."""
    s = np.asarray(s, dtype=float)
    raw = kernel_bucket_masses(H, delta, K)
    out = np.empty(s.size)
    for t in range(s.size):
        ku = min(K, t + 1)
        w = raw[:ku]
        out[t] = float(w @ s[t::-1][:ku]) / float(w.sum())
    return out


def e12_point_constant(s0: float, *, H: float, nu: float, delta) -> Any:
    """E12 ("paper") on a constant history s0 (ŝ = s0): exp(s0 + 2c(H)ν²Δ^{2H}) (vectorized in Δ)."""
    D = np.asarray(delta, dtype=float)
    out = np.exp(s0 + 2.0 * c_H(H) * nu**2 * D ** (2 * H))
    return float(out) if out.ndim == 0 else out


def e12_total_constant(s0: float, *, H: float, nu: float, horizon: int) -> float:
    """Integrated E12 forecast over (t, t + horizon] on a constant history: Σ_{j≤horizon} exp(s0 + 2cν²j^{2H})."""
    return float(np.sum(e12_point_constant(s0, H=H, nu=nu, delta=np.arange(1, int(horizon) + 1))))


def predict_variance_last(s_hist, *, H: float, nu: float, delta: int, K: int = DEFAULT_K,
                          correction: str = "paper") -> float:
    """E12 at the last origin: exp(ŝ + 2cν²Δ^{2H}) ("paper") or exp(ŝ + 2ν²MSE_unit(w, Δ, H)) ("discrete")."""
    s = np.asarray(s_hist, dtype=float)
    kw = kernel_weights(H, delta, K, n_hist=s.size)
    shat = float(kw["weights"] @ s[::-1][: kw["K_used"]])
    if correction == "paper":
        half_v = 2.0 * c_H(H) * nu**2 * float(delta) ** (2 * H)
    elif correction == "discrete":
        half_v = 2.0 * nu**2 * mse_unit(kw["weights"], delta, H)
    else:
        raise ValueError(f"correction must be 'paper' or 'discrete', got {correction!r}")
    return math.exp(shat + half_v)


def predict_total_variance_last(s_hist, *, H: float, nu: float, horizon: int, K: int = DEFAULT_K,
                                correction: str = "paper") -> tuple[np.ndarray, np.ndarray]:
    """Path E[σ²_{t+j}] = exp(ŝ_j + v_j/2), j = 1..horizon (one kernel per j), and its cumulative sum (the
    integrated-variance forecast over (t, t + horizon]; plan §4 Phase 6)."""
    path = np.array([predict_variance_last(s_hist, H=H, nu=nu, delta=j, K=K, correction=correction)
                     for j in range(1, int(horizon) + 1)])
    return path, np.cumsum(path)


def variogram_point(n, H):
    """G(n) = |n|^{2H}: point-sampled fBM variogram (unit ν)."""
    out = np.abs(np.asarray(n, dtype=float)) ** (2 * H)
    return float(out) if out.ndim == 0 else out


def variogram_daily_average(n, H):
    """Variogram of day-averaged fBM (unit ν): g(n+1) − 2g(n) + g(n−1) − 2g(1), g(x) = |x|^{2H+2}/((2H+1)(2H+2)),
    and 0 at n = 0 (reader ``g2``)."""
    n = np.abs(np.asarray(n, dtype=float))
    g = lambda x: np.abs(x) ** (2 * H + 2) / ((2 * H + 1) * (2 * H + 2))  # noqa: E731
    out = np.where(n == 0, 0.0, g(n + 1) - 2 * g(n) + g(n - 1) - 2 * g(1.0))
    return float(out) if out.ndim == 0 else out


def mse_weights(w, delta: int, H: float, variogram=variogram_point) -> float:
    """Exact prediction-error variance of the level weights w (Σw = 1) predicting Y_{t+Δ} from
    Y_t, …, Y_{t−K+1}: Σ_j w_j G(Δ+j) − ½ Σ_jk w_j w_k G(|j−k|) (Toeplitz product by FFT)."""
    w = np.asarray(w, dtype=float)
    j = np.arange(w.size)
    col = variogram(j, H)
    return float(np.sum(w * variogram(delta + j, H)) - 0.5 * w @ linalg.matmul_toeplitz((col, col), w))


def mse_weights_dense(w, delta: int, H: float, variogram=variogram_point) -> float:
    """``mse_weights`` with an explicit dense matrix (independent check; K ≲ 2000)."""
    w = np.asarray(w, dtype=float)
    j = np.arange(w.size)
    G = variogram(np.abs(j[:, None] - j[None, :]), H)
    return float(np.sum(w * variogram(delta + j, H)) - 0.5 * w @ G @ w)


def mse_unit(w, delta: int, H: float) -> float:
    """MSE_unit(w, Δ, H): ``mse_weights`` on the point-sampled variogram (unit ν; contract §8.1 "discrete")."""
    return mse_weights(w, delta, H, variogram_point)


def mse_blup(delta: int, L: int, H: float, variogram=variogram_point) -> float:
    """Discrete BLUP MSE of Y_{t+Δ} from the last L increments (Levinson by ``solve_toeplitz``):
    G(Δ) − b'C⁻¹b, increment autocovariance c(m) = ½[G(m+1) + G(|m−1|) − 2G(m)], b_m = Σ_{i=1..Δ} c(i+m)."""
    def c(mm):
        mm = np.abs(mm)
        return 0.5 * (variogram(mm + 1, H) + variogram(np.abs(mm - 1), H) - 2 * variogram(mm, H))
    col = c(np.arange(L))
    b = np.zeros(L)
    for i in range(1, int(delta) + 1):
        b += c(np.arange(L) + i)
    return float(variogram(delta, H) - b @ linalg.solve_toeplitz((col, col), b))


def point_correction_ratio(*, H: float, nu: float, delta: int, K: int = DEFAULT_K) -> float:
    """RV-01 clarification: exact unconditional E[σ²_{t+Δ}] / "paper" forecast
    = exp(2ν²(MSE_unit(w, Δ, H) − c(H)Δ^{2H})), left kernel, full history K (1.017503 / 1.009086 / 1.005128
    at Δ 1 / 5 / 20, H .14, ν .3)."""
    w = kernel_weights(H, delta, K)["weights"]
    return float(math.exp(2.0 * nu**2 * (mse_unit(w, delta, H) - c_H(H) * float(delta) ** (2 * H))))


def exact_total_variance_constant(s0: float, *, H: float, nu: float, horizon: int, K: int = DEFAULT_K) -> float:
    """Exact Gaussian conditional expectation of the integrated variance over (t, t + horizon] on a constant
    history s0 with a full K-lag history: Σ_{j≤horizon} exp(s0 + 2ν²MSE_unit(w_j, j, H)) (contract G14b)."""
    tot = 0.0
    for j in range(1, int(horizon) + 1):
        tot += math.exp(s0 + 2.0 * nu**2 * mse_unit(kernel_weights(H, j, K)["weights"], j, H))
    return float(tot)


def total_variance_bias(H: float, nu: float, Delta: int, correction: str = "paper", *, K: int = DEFAULT_K) -> float:
    """Revision 2: exact ratio (exact total) / (forecast total) over (t, t + Δ]:
    Σ_{j≤Δ} exp(2ν²MSE_unit(w_j, j, H)) / Σ_{j≤Δ} exp(v_j/2), v_j/2 = 2c(H)ν²j^{2H} ("paper") or
    2ν²MSE_unit(w_j, j, H) ("discrete", ratio 1). Paper: 1.017503 / 1.012313 / 1.007600 at Δ 1 / 5 / 20
    (H .14, ν .3, K 1000; architect ``arch_rev2/tv_bias.py``)."""
    if correction not in ("paper", "discrete"):
        raise ValueError(f"correction must be 'paper' or 'discrete', got {correction!r}")
    num = den = 0.0
    for j in range(1, int(Delta) + 1):
        exact = math.exp(2.0 * nu**2 * mse_unit(kernel_weights(H, j, K)["weights"], j, H))
        num += exact
        den += math.exp(2.0 * c_H(H) * nu**2 * j ** (2 * H)) if correction == "paper" else exact
    return float(num / den)


# ============================================================================================== #
# long memory (spec §3.9)
# ============================================================================================== #
def fracdiff_weights(d: float, n: int) -> np.ndarray:
    """π_0 = 1, π_j = π_{j−1}(j − 1 − d)/j, j < n (recursion)."""
    pi = np.empty(int(n))
    pi[0] = 1.0
    for j in range(1, int(n)):
        pi[j] = pi[j - 1] * (j - 1 - d) / j
    return pi


def fracdiff_weights_gamma(d: float, n: int) -> np.ndarray:
    """π_j = Γ(j − d)/(Γ(−d)Γ(j + 1)) (sign-aware log-gamma form; d not a non-negative integer)."""
    j = np.arange(int(n), dtype=float)
    sign = special.gammasgn(j - d) * special.gammasgn(-d)
    return sign * np.exp(special.gammaln(j - d) - special.gammaln(-d) - special.gammaln(j + 1))


def fracdiff_partial_sum(d: float, n: int) -> float:
    """Σ_{j=0}^{n} π_j = Γ(n + 1 − d)/(Γ(1 − d)Γ(n + 1)) (0.106298773939 at d .4, n 100)."""
    return float(math.exp(special.gammaln(n + 1 - d) - special.gammaln(1 - d) - special.gammaln(n + 1)))


def fracdiff_direct(x, d: float = 0.4, *, demean: bool = True) -> np.ndarray:
    """(1 − L)^d x truncated at the available history, by a direct O(n²) loop: y_t = Σ_{j≤t} π_j x_{t−j};
    demeaned first by default (ERRATA RV-25)."""
    x = np.asarray(x, dtype=float)
    if demean:
        x = x - x.mean()
    pi = fracdiff_weights(d, x.size)
    return np.array([float(pi[: t + 1] @ x[t::-1]) for t in range(x.size)])


def acf_biased(x, nlags: int) -> np.ndarray:
    """ρ_k = Σ_t z_t z_{t+k} / Σ z², z = x − x̄, k = 0..nlags (ρ_0 = 1)."""
    z = np.asarray(x, dtype=float)
    z = z - z.mean()
    den = float(z @ z)
    return np.array([1.0] + [float(z[:-k] @ z[k:]) / den for k in range(1, int(nlags) + 1)])


def bartlett_se(rho, n: int) -> np.ndarray:
    """SE_k = √((1 + 2Σ_{j=1}^{k−1} ρ_j²)/N), k = 1..len(rho), with ``rho`` = (ρ_1, ρ_2, …) (ρ_0 excluded;
    ERRATA RV-20)."""
    r = np.asarray(rho, dtype=float)
    cum = np.concatenate([[0.0], np.cumsum(r[:-1] ** 2)])
    return np.sqrt((1.0 + 2.0 * cum) / float(n))


def vt_curve(rv, t_max: int = 100) -> np.ndarray:
    """V(t), t = 1..t_max: sample variance (ddof 1) of the overlapping t-sums of rv."""
    cs = np.concatenate([[0.0], np.cumsum(np.asarray(rv, dtype=float))])
    return np.array([np.var(cs[t:] - cs[:-t], ddof=1) for t in range(1, int(t_max) + 1)])


def vt_slope(rv, t_max: int = 100) -> float:
    """OLS slope of log V(t) on log t, t = 1..t_max (γ = 2 − slope)."""
    t = np.arange(1, int(t_max) + 1, dtype=float)
    return ols_line(np.log(t), np.log(vt_curve(rv, t_max)))["slope"]


def vt_expected_iid(N: int, t_max: int = 100) -> np.ndarray:
    """Exact E[V(t)] for iid unit-variance input of length N: n/(n−1)·(t − Var(S̄)), n = N − t + 1,
    Var(S̄) = n⁻² Σ_{|ℓ|<t} (n − |ℓ|)(t − |ℓ|)."""
    out = []
    for t in range(1, int(t_max) + 1):
        n = N - t + 1
        lag = np.arange(-(t - 1), t)
        cnt = np.clip(n - np.abs(lag), 0, None)
        vs = float(np.sum(cnt * (t - np.abs(lag)))) / n**2
        out.append(n / (n - 1) * (t - vs))
    return np.array(out)


def vt_expected_iid_slope(N: int, t_max: int = 100) -> float:
    """Slope of log E[V(t)] on log t for iid input (RV-26: 0.991755 at N 3500, t ≤ 100)."""
    t = np.arange(1, int(t_max) + 1, dtype=float)
    return ols_line(np.log(t), np.log(vt_expected_iid(N, t_max)))["slope"]


# ============================================================================================== #
# benchmarks: Yule-Walker / AR / HAR (spec §3.7, ERRATA RV-06, RV-21)
# ============================================================================================== #
def biased_autocov(y, nlags: int, *, demean: bool = True) -> np.ndarray:
    """γ̂_k = (1/n) Σ_{t=0}^{n−1−k} z_t z_{t+k}, k = 0..nlags, z = y − ȳ."""
    z = np.asarray(y, dtype=float)
    if demean:
        z = z - z.mean()
    n = z.size
    return np.array([float(z[: n - k] @ z[k:]) / n for k in range(int(nlags) + 1)])


def yule_walker_solve(y, p: int, *, demean: bool = True) -> dict[str, Any]:
    """AR(p) by Yule-Walker with p lags (RV-06), biased autocovariance, by ``np.linalg.solve`` on the
    Toeplitz system: φ, σ² = γ0 − φ'γ_{1..p}, the autocovariances and the mean."""
    acv = biased_autocov(y, p, demean=demean)
    phi = np.linalg.solve(linalg.toeplitz(acv[:p]), acv[1: p + 1])
    return {"phi": phi, "sigma2": float(acv[0] - phi @ acv[1: p + 1]), "acov": acv,
            "mean": float(np.mean(y)) if demean else 0.0}


def levinson_durbin(acov, p: int) -> dict[str, Any]:
    """Levinson-Durbin recursion on autocovariances γ_0..γ_p (an independent loop): φ, σ², and the
    reflection coefficients κ_1..κ_p (= PACF)."""
    g = np.asarray(acov, dtype=float)
    phi = np.zeros(0)
    sig = float(g[0])
    kappa = []
    for k in range(1, int(p) + 1):
        acc = g[k] - (phi @ g[k - 1:0:-1] if k > 1 else 0.0)
        kap = acc / sig
        phi = np.concatenate([phi - kap * phi[::-1], [kap]])
        sig *= 1.0 - kap * kap
        kappa.append(kap)
    return {"phi": phi, "sigma2": float(sig), "kappa": np.array(kappa)}


def ar_theoretical_acf(phi, nlags: int) -> np.ndarray:
    """ACF ρ_0..ρ_nlags of a stationary AR(p): solve the first p Yule-Walker equations for ρ_1..ρ_p, then
    ρ_k = Σ_i φ_i ρ_{k−i}. AR(2) (0.5, −0.3): ρ1 = φ1/(1−φ2) = 0.384615…, ρ2 = φ1ρ1 + φ2 = −0.107692…"""
    phi = np.asarray(phi, dtype=float)
    p = phi.size
    # unknowns ρ_1..ρ_p: ρ_k = Σ_i φ_i ρ_{|k−i|}, ρ_0 = 1
    A = np.eye(p)
    b = np.zeros(p)
    for k in range(1, p + 1):
        for i in range(1, p + 1):
            lag = abs(k - i)
            if lag == 0:
                b[k - 1] += phi[i - 1]
            else:
                A[k - 1, lag - 1] -= phi[i - 1]
    rho = [1.0] + list(np.linalg.solve(A, b))
    for k in range(p + 1, int(nlags) + 1):
        rho.append(float(sum(phi[i - 1] * rho[k - i] for i in range(1, p + 1))))
    return np.array(rho[: int(nlags) + 1])


def ar_iterated_forecast(y, phi, horizon: int, *, mean: float | None = None) -> np.ndarray:
    """Iterated AR(p) forecasts of y_{n−1+h}, h = 1..horizon, on the demeaned series (mean defaults to ȳ)."""
    y = np.asarray(y, dtype=float)
    phi = np.asarray(phi, dtype=float)
    mu = float(y.mean()) if mean is None else float(mean)
    hist = list((y - mu)[::-1][: phi.size])
    out = []
    for _ in range(int(horizon)):
        nxt = float(phi @ np.asarray(hist[: phi.size]))
        out.append(nxt + mu)
        hist.insert(0, nxt)
    return np.array(out)


def ar_psi_weights(phi, n: int) -> np.ndarray:
    """MA(∞) weights ψ_0 = 1, ψ_i = Σ_{j=1}^{min(i,p)} φ_j ψ_{i−j}, i < n."""
    phi = np.asarray(phi, dtype=float)
    psi = np.zeros(int(n))
    psi[0] = 1.0
    for i in range(1, int(n)):
        psi[i] = sum(phi[j - 1] * psi[i - j] for j in range(1, min(i, phi.size) + 1))
    return psi


def ar_forecast_error_variance(phi, sigma2: float, horizon: int) -> np.ndarray:
    """h-step forecast-error variance σ²Σ_{i<h}ψ_i², h = 1..horizon (contract VF6, iterated AR / YW)."""
    psi = ar_psi_weights(phi, int(horizon))
    return sigma2 * np.cumsum(psi**2)


def ar_direct_ols_forecast(y, p: int, horizon: int) -> dict[str, Any]:
    """Direct OLS AR: regress y_{t+h} on (1, y_t, …, y_{t−p+1}) over every t with full lags and target,
    forecast at t = n − 1 (``method="direct_ols"``)."""
    y = np.asarray(y, dtype=float)
    n, h = y.size, int(horizon)
    rows = [np.concatenate([[1.0], y[t - p + 1: t + 1][::-1]]) for t in range(p - 1, n - h)]
    X = np.array(rows)
    tgt = y[p - 1 + h:]
    beta = np.linalg.lstsq(X, tgt, rcond=None)[0]
    x_last = np.concatenate([[1.0], y[n - p:][::-1]])
    resid = tgt - X @ beta
    return {"params": beta, "forecast": float(x_last @ beta), "ssr": float(resid @ resid), "nobs": int(tgt.size)}


_HAR_WINDOWS = {"paper": (6, 21, 5.0, 20.0), "paper_means": (6, 21, 6.0, 21.0), "corsi": (5, 22, 5.0, 22.0)}


def har_regressors(y, t: int, convention: str = "paper") -> tuple[float, float, float]:
    """HAR regressors at origin t: (y_t, weekly, monthly). ``"paper"``: (1/5)Σ_{i=0..5} y_{t−i} and
    (1/20)Σ_{i=0..20} (spec-literal; RF8); ``"paper_means"``: the 6- and 21-term means; ``"corsi"``:
    (1/5)Σ_{i=0..4} and (1/22)Σ_{i=0..21}. On y = 0..29 at t 29: 31.8 / 19.95, 26.5 / 19.0, 27.0 / 18.5."""
    if convention not in _HAR_WINDOWS:
        raise ValueError(f"convention must be one of {tuple(_HAR_WINDOWS)}, got {convention!r}")
    nw, nm, dw, dm = _HAR_WINDOWS[convention]
    y = np.asarray(y, dtype=float)
    if t - nm + 1 < 0:
        raise ValueError(f"origin {t} has fewer than {nm} observations")
    return float(y[t]), float(np.sum(y[t - nw + 1: t + 1]) / dw), float(np.sum(y[t - nm + 1: t + 1]) / dm)


def har_direct(y, horizon: int, convention: str = "paper") -> dict[str, Any]:
    """Direct per-horizon HAR: OLS (lstsq) of y_{t+h} on (1, daily, weekly, monthly) over every origin with
    a full monthly window and an observed target; forecast at t = n − 1. RV-21: the divisors rescale the
    coefficients only, so ``"paper"`` and ``"paper_means"`` forecasts agree."""
    y = np.asarray(y, dtype=float)
    n, h = y.size, int(horizon)
    nm = _HAR_WINDOWS[convention][1]
    X = np.array([(1.0,) + har_regressors(y, t, convention) for t in range(nm - 1, n - h)])
    tgt = y[nm - 1 + h:]
    beta = np.linalg.lstsq(X, tgt, rcond=None)[0]
    resid = tgt - X @ beta
    x_last = np.array((1.0,) + har_regressors(y, n - 1, convention))
    return {"params": beta, "forecast": float(x_last @ beta), "resid": resid, "ssr": float(resid @ resid),
            "nobs": int(tgt.size), "k": 4, "X": X, "target": tgt}


# ============================================================================================== #
# goldens (contract Appendix A, this domain)
# ============================================================================================== #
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


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


_S0 = math.log(1e-4)
_G06_X = (0.0, 2.0, 1.0, 4.0, 3.0, 7.0, 5.0, 8.0)


def _rc_G01() -> dict:
    return {"K_q": _t(K_q(DEFAULT_Q_GRID))}


def _rc_G02() -> dict:
    return {"gamma_H0.14": _t(fgn_autocov(np.arange(6), 0.14)),
            "rho1": _t(fgn_rho1([0.10, 0.14, 0.30, 0.53])),
            "e15_double_difference_k2_H0.14": fgn_autocov_via_fbm(2, 0.14),
            "gamma_H0.5": _t(fgn_autocov(np.arange(4), 0.5))}


_G03_H = (0.02, 0.05, 0.10, 0.14, 0.30, 0.45, 0.53, 0.70, 0.95)


def _rc_G03() -> dict:
    return {"min_eig": {n: _t([dh_eigenvalues(n, H).min() for H in _G03_H]) for n in (100, 4096, 84000)}}


def _rc_G04() -> dict:
    return {"gamma_0_3_H0.14": _t(fgn_autocov(np.arange(4), 0.14)), "rho1_H0.14": fgn_rho1(0.14)}


def _rc_G06() -> dict:
    x = np.array(_G06_X)
    return {"offset": tuple(_t(r) for r in m_q_delta_offset(x, (1.0, 2.0), (1, 2, 3))),
            "overlap": tuple(_t(r) for r in m_q_delta_overlap(x, (1.0, 2.0), (1, 2, 3)))}


def _rc_G07() -> dict:
    return {"K_q_nu_q_nu0.3": _t(np.asarray(K_q(DEFAULT_Q_GRID)) * 0.3 ** np.asarray(DEFAULT_Q_GRID))}


def _rc_G08() -> dict:
    Hs = (0.10, 0.14, 0.30, 0.45)
    R = (1e2, 1e4, 1e6)
    return {"identity_quad": _t([kernel_identity_quad(H) for H in Hs]),
            "identity_closed": _t([math.pi / math.cos(H * math.pi) for H in Hs]),
            "tail_r1": {0.14: kernel_Wc(1.0, 0.14), 0.10: kernel_Wc(1.0, 0.10)},
            "r95": {0.14: kernel_mass_quantile(0.14), 0.10: kernel_mass_quantile(0.10)},
            "tails_R_H0.14": _t(kernel_Wc(np.array(R), 0.14)),
            "tail_asymptote_R_H0.14": _t([math.cos(0.14 * math.pi) / math.pi * r ** -(0.14 + 0.5) / (0.14 + 0.5)
                                          for r in R])}


def _rc_G09() -> dict:
    return {"raw_masses_H0.14": {D: _t(kernel_bucket_masses(0.14, D, 6)) for D in (1, 5, 20)},
            "W1_at_H0": kernel_W(1.0, 0.0)}


def _rc_G10() -> dict:
    return {"H0.14_K1000": _t([kernel_W(1000 / D, 0.14) for D in (1, 5, 20)]),
            "H0.10_K1000": _t([kernel_W(1000 / D, 0.10) for D in (1, 5, 20)]),
            "H0.14_K500": _t([kernel_W(500 / D, 0.14) for D in (1, 5, 20)]),
            "H0.06_K1000": _t([kernel_W(1000 / D, 0.06) for D in (1, 5, 20)])}


def _rc_G11() -> dict:
    return {"c_H": _t(c_H([0.05, 0.10, 0.14, 0.30, 0.4999]))}


def _rc_G12() -> dict:
    out = {}
    for H in (0.14, 0.10):
        out[f"H{H:.2f}"] = {"point": _t(e12_point_constant(_S0, H=H, nu=0.3, delta=[1, 5, 20])),
                            "total": _t([e12_total_constant(_S0, H=H, nu=0.3, horizon=h) for h in (1, 5, 20)])}
    return out


def _rc_G13() -> dict:
    H = 0.14

    def left(K):
        return _t([mse_unit(kernel_weights(H, D, K)["weights"], D, H) / D ** (2 * H) for D in (1, 5, 20)])
    cw = kernel_bucket_masses_centered(H, 1, 1000)
    avg = [mse_weights(kernel_weights(H, D, 1000)["weights"], D, H, variogram_daily_average) for D in (1, 5, 20)]
    return {"left_K500": left(500), "left_K1000": left(1000), "left_K8000": left(8000),
            "centered_K1000_D1": mse_unit(cw / cw.sum(), 1, H),
            "blup_L1000": _t([mse_blup(D, 1000, H) / D ** (2 * H) for D in (1, 5, 20)]),
            "blup_L8000": _t([mse_blup(D, 8000, H) / D ** (2 * H) for D in (1, 5, 20)]),
            "daily_average_left_K1000_raw": _t(avg),
            "daily_average_blup_L8000_raw": _t([mse_blup(D, 8000, H, variogram_daily_average) for D in (1, 5, 20)])}


def _rc_G14() -> dict:
    return {"point_ratio": _t([point_correction_ratio(H=0.14, nu=0.3, delta=D) for D in (1, 5, 20)])}


def _rc_G14b() -> dict:
    return {"paper_ratio": _t([total_variance_bias(0.14, 0.3, D, "paper") for D in (1, 5, 20)]),
            "discrete_ratio": _t([total_variance_bias(0.14, 0.3, D, "discrete") for D in (1, 5, 20)]),
            "exact_total_s0": _t([exact_total_variance_constant(_S0, H=0.14, nu=0.3, horizon=D) for D in (1, 5, 20)]),
            "paper_total_s0": _t([e12_total_constant(_S0, H=0.14, nu=0.3, horizon=D) for D in (1, 5, 20)])}


def _rc_G15() -> dict:
    lags = (0, 1, 5, 20, 100)
    out = {}
    for H, a in ((0.53, 0.5), (0.70, 0.3)):
        out[f"H{H:.2f}_a{a}"] = {"var": fou_variance(H, 0.3, a),
                                 "cov": _t([fou_autocov_spectral(D, H, 0.3, a) for D in lags])}
    out["negatives"] = {"H0.14_a0.5_D5": fou_autocov_spectral(5, 0.14, 0.3, 0.5),
                        "H0.14_a0.05_D100": fou_autocov_spectral(100, 0.14, 0.3, 0.05),
                        "H0.30_a0.2_D20": fou_autocov_spectral(20, 0.30, 0.3, 0.2)}
    out["var_cf_negative_cases"] = _t([fou_variance(h, 0.3, a) for h, a in ((0.14, 0.5), (0.14, 0.05), (0.30, 0.2))])
    out["printed_H0.53_a0.5"] = _t([fou_autocov_printed_form(D, 0.53, 0.3, 0.5) for D in lags])
    return out


def _rc_G16() -> dict:
    return {f"a{a:g}": _t([e8_limit_ratio(D, 0.14, 0.3, a) for D in (1, 5, 20)]) for a in (1e-3, 1e-4)}


_G17_H = (0.02, 0.14, 0.30, 0.53, 0.95)
_G17_AD = (50.0, 200.0, 1000.0, 2500.0)


def _rc_G17() -> dict:
    a = 0.5
    ratios = {H: _t([fou_autocov_spectral(x / a, H, 0.3, a) / fou_autocov_asymptote(x / a, H, 0.3, a) - 1.0
                     for x in _G17_AD]) for H in _G17_H}
    c200 = fou_autocov_spectral(200, 0.14, 0.3, 0.5)
    return {"ratio_minus_1_a0.5": ratios,
            "H0.14_a0.5_D200_over_rv13_printed": c200 / (0.5 * fou_autocov_asymptote(200, 0.14, 0.3, 0.5, terms=1)),
            "H0.14_a0.5_D200_over_one_term": c200 / fou_autocov_asymptote(200, 0.14, 0.3, 0.5, terms=1)}


def _rc_G18() -> dict:
    return {"split_H0.14_a0.5_D5000": fou_autocov_spectral(5000, 0.14, 0.3, 0.5),
            "split_H0.30_a0.2_D5000": fou_autocov_spectral(5000, 0.30, 0.3, 0.2),
            "asymptote_H0.14_a0.5_D5000": fou_autocov_asymptote(5000, 0.14, 0.3, 0.5),
            "asymptote_H0.30_a0.2_D5000": fou_autocov_asymptote(5000, 0.30, 0.3, 0.2)}


def _rc_G19() -> dict:
    return {"m2": _t([fou_m2(D, 0.53, 0.3, 0.5) for D in (1, 2, 5, 10, 30, 100)]),
            "two_var": 2.0 * fou_variance(0.53, 0.3, 0.5),
            "rfsv_line_nu0.3_H0.14": _t([0.09 * D ** 0.28 for D in (1, 2, 5, 10, 30, 100)])}


_G20_THETA = (1e-6, 1e-4, 1e-2, 1.0 / 24.0, 0.1, 1.0 / 3.0, 0.5, 1.0, 2.0)


def _rc_G20() -> dict:
    return {"f_H0.14": _t([f_theta(t, 0.14) for t in _G20_THETA]),
            "f1_formula": (2 ** 2.28 - 4) / (1.28 * 2.28),
            "naive_minus_exact_1e-4": f_theta_closed(1e-4, 0.14) - f_theta(1e-4, 0.14)}


def _rc_G21() -> dict:
    out = {}
    for name, grid in (("grid_1_100", range(1, 101)), ("grid_1_30", range(1, 31))):
        t = table_c1(H=0.14, alpha=0.3, windows=(0.0, 1.0 / 24.0, 1.0 / 3.0, 1.0), deltas=tuple(grid))
        out[name] = {w: (r["alpha_hat"], r["H_hat"]) for w, r in t.items()}
    return out


def _rc_G23() -> dict:
    out = {}
    for M in (78, 288, 13):
        r30 = rv_noise_bias(M, H=0.14, nu=0.3, deltas=range(1, 31))
        r100 = rv_noise_bias(M, H=0.14, nu=0.3, deltas=range(1, 101))
        out[M] = {"var_eps": r30["var_eps"], "mean_eps": r30["mean_eps"], "H_hat_1_30": r30["H_hat"],
                  "nu_hat_1_30": r30["nu_hat"], "H_hat_1_100": r100["H_hat"], "nu_hat_1_100": r100["nu_hat"]}
    return out


def _rc_G25() -> dict:
    return {"iid_expected_slope": {3500: vt_expected_iid_slope(3500), 5000: vt_expected_iid_slope(5000)}}


def _rc_G26() -> dict:
    return {"pi_0_6": _t(fracdiff_weights(0.4, 7)), "partial_sum_0_100": fracdiff_partial_sum(0.4, 100)}


def _rc_G27() -> dict:
    rho = np.array([0.5, 0.25, 0.125])
    wrong = np.sqrt((1 + 2 * (1 + np.concatenate([[0.0], np.cumsum(rho[:-1] ** 2)]))) / 100)
    return {"se": _t(bartlett_se(rho, 100)), "se_with_rho0_wrong": _t(wrong)}


def _rc_G28() -> dict:
    y = np.array([1, 2, 3, 4, 5, 4, 3, 2, 1, 2], dtype=float)
    yw = {f"p{p}": {"phi": _t(yule_walker_solve(y, p)["phi"]), "sigma2": yule_walker_solve(y, p)["sigma2"]}
          for p in (1, 2, 3)}
    yy = np.arange(30.0)
    return {"acov_0_3": _t(biased_autocov(y, 3)), "yw": yw,
            "ar2_true_acf_rho1_rho2": _t(ar_theoretical_acf([0.5, -0.3], 2)[1:]),
            "iterated_yw2": _t(ar_iterated_forecast(y, yule_walker_solve(y, 2)["phi"], 3)),
            "har_y0_29_t29": {c: har_regressors(yy, 29, c) for c in ("paper", "paper_means", "corsi")}}


def _rc_G29() -> dict:
    return {"euler_var_H0.3_a0.5_dt0.05_n800": fou_euler_variance(800, H=0.3, nu=0.3, alpha=0.5, dt=0.05),
            "continuous_var_H0.3_a0.5": fou_variance(0.3, 0.3, 0.5),
            "stationary_excess_H0.14_a0.5": _t([fou_euler_stationary_variance(H=0.14, nu=0.3, alpha=0.5, dt=dt)
                                                / fou_variance(0.14, 0.3, 0.5) - 1.0 for dt in (1.0, 0.1, 0.01)])}


def _rc_SCALING_EXACT() -> dict:
    q = np.asarray(DEFAULT_Q_GRID)
    return {"zeta": _t(q * 0.14), "intercept_log_sigma": _t(np.log(np.asarray(K_q(q)) * 0.3**q)),
            "intercept_log_rv": _t(np.log(np.asarray(K_q(q)) * 0.3**q) + q * math.log(2.0))}


_RECOMPUTE = {
    "G01": _rc_G01, "G02": _rc_G02, "G03": _rc_G03, "G04": _rc_G04, "G06": _rc_G06, "G07": _rc_G07,
    "G08": _rc_G08, "G09": _rc_G09, "G10": _rc_G10, "G11": _rc_G11, "G12": _rc_G12, "G13": _rc_G13,
    "G14": _rc_G14, "G14b": _rc_G14b, "G15": _rc_G15, "G16": _rc_G16, "G17": _rc_G17, "G18": _rc_G18,
    "G19": _rc_G19, "G20": _rc_G20, "G21": _rc_G21, "G23": _rc_G23, "G25": _rc_G25, "G26": _rc_G26,
    "G27": _rc_G27, "G28": _rc_G28, "G29": _rc_G29, "SCALING-EXACT": _rc_SCALING_EXACT,
}
#: ids whose deterministic values ``recompute_golden`` regenerates (every key except "documentation")
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except the
    ``"documentation"`` entry) with this module's functions."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'G01': {'K_q': (0.8221789586624586, 0.7978845608028654, 0.8600399873245196, 1.0, 1.5957691216057308)},
 'G02': {'gamma_H0.14': (1.0,
                         -0.3929025578024765,
                         -0.03410869499949898,
                         -0.015940327948021915,
                         -0.00952286236017763,
                         -0.006428550313405168),
         'rho1': (-0.42565082250148256, -0.3929025578024765, -0.242141716744801, 0.042465760841121414),
         'e15_double_difference_k2_H0.14': -0.03410869499949909,
         'gamma_H0.5': (1.0, 0.0, 0.0, 0.0)},
 'G03': {'min_eig': {100: (0.00048092085593598455,
                           0.0015849383644715997,
                           0.005023893439982663,
                           0.010166395374248571,
                           0.09509447912406888,
                           0.5678626511456812,
                           0.9363128524884203,
                           0.5777377427180284,
                           0.08733283360612262),
                     4096: (1.3620543871217805e-05,
                            5.608878781782067e-05,
                            0.00025771639250971035,
                            0.0007018735463644177,
                            0.021538094276024822,
                            0.3917477539114316,
                            0.9363148212275192,
                            0.5777906024781316,
                            0.08759800551843),
                     84000: (7.494658984530389e-07,
                             3.69954779633197e-06,
                             2.2993578546071092e-05,
                             7.974013110789713e-05,
                             0.0064333849086324335,
                             0.289610684998479,
                             0.9363148162158519,
                             0.5777904053400456,
                             0.08749562429048516)}},
 'G04': {'gamma_0_3_H0.14': (1.0, -0.3929025578024765, -0.03410869499949898, -0.015940327948021915),
         'rho1_H0.14': -0.3929025578024765},
 'G06': {'offset': ((2.2857142857142856, 1.8333333333333335, 3.8333333333333335),
                    (6.285714285714286, 3.8333333333333335, 19.166666666666668)),
         'overlap': ((2.2857142857142856, 1.8333333333333333, 3.4),
                     (6.285714285714286, 3.8333333333333335, 15.8))},
 'G07': {'K_q_nu_q_nu0.3': (0.45032596196553604,
                            0.2393653682408596,
                            0.14131899042422894,
                            0.09,
                            0.043085766283354726)},
 'G08': {'identity_quad': (3.303265999194124, 3.4720366118891812, 5.344796660577974, 20.082484079079727),
         'identity_closed': (3.303265999194124, 3.4720366118891817, 5.344796660577975, 20.082484079079737),
         'tail_r1': {0.14: 0.3386855498852669, 0.1: 0.3840919344843944},
         'r95': {0.14: 30.369697988085044, 0.1: 46.49870956781825},
         'tails_R_H0.14': (0.023526000398967763, 0.0012394208067643988, 6.504824150447151e-05),
         'tail_asymptote_R_H0.14': (0.023617598208277257, 0.0012394691732885565, 6.504826688914524e-05)},
 'G09': {'raw_masses_H0.14': {1: (0.6613144501147331,
                                  0.09332341742414088,
                                  0.046712511667872214,
                                  0.029029901208701248,
                                  0.020141055932490437,
                                  0.014955804314790988),
                              5: (0.4268852786754237,
                                  0.09846866474124893,
                                  0.06053378104851992,
                                  0.04285316692134794,
                                  0.03257355872819262,
                                  0.025887849424062914),
                              20: (0.26860750813859,
                                   0.07187744256029593,
                                   0.048841215542071326,
                                   0.03755911243446641,
                                   0.030624321052348136,
                                   0.025855547713393157)},
         'W1_at_H0': 0.5000000000000001},
 'G10': {'H0.14_K1000': (0.9945916309186866, 0.9848737620234154, 0.9634797408050985),
         'H0.10_K1000': (0.9920064000124873, 0.9790359764080196, 0.9521046302121869),
         'H0.14_K500': (0.9915752649010473, 0.9764739996010324, 0.9435209081946185),
         'H0.06_K1000': (0.9883387589168521, 0.9713221903673661, 0.9380008295474496)},
 'G11': {'c_H': (0.5698015304791458,
                 0.6396955625436702,
                 0.6947076306585148,
                 0.8888552730139686,
                 0.9999999671037227)},
 'G12': {'H0.14': {'point': (0.00011332021355676226, 0.00012168181592287888, 0.00013355052510047053),
                   'total': (0.00011332021355676226, 0.000590183240582207, 0.0025232436922999688)},
         'H0.10': {'point': (0.00011220363468332634, 0.00011721846729876182, 0.0001233220735853266),
                   'total': (0.00011220363468332634, 0.0005753956231572037, 0.0023902709360310486)}},
 'G13': {'left_K500': (0.7919690328722503, 0.7279694000803757, 0.709522981908623),
         'left_K1000': (0.7911080381806888, 0.7267271098995357, 0.7069894835984109),
         'left_K8000': (0.7900362528013574, 0.7253338562051106, 0.7043768185496326),
         'centered_K1000_D1': 0.7638790974863592,
         'blup_L1000': (0.7487646029370361, 0.7131508062225467, 0.7017914464686265),
         'blup_L8000': (0.7486795911129236, 0.7128420994123026, 0.7006796983811193),
         'daily_average_left_K1000_raw': (0.2795355115370048, 0.7276649555946787, 1.2622074848221911),
         'daily_average_blup_L8000_raw': (0.27235971453476754, 0.7264929356477223, 1.2573190878699276)},
 'G14': {'point_ratio': (1.0175034951382202, 1.0090858152506612, 1.0051278572302285)},
 'G14b': {'paper_ratio': (1.0175034951382202, 1.0123127140003045, 1.0075997944596524),
          'discrete_ratio': (1.0, 1.0, 1.0),
          'exact_total_s0': (0.00011530371336381523, 0.0005974499980312687, 0.0025424198257330633),
          'paper_total_s0': (0.00011332021355676226, 0.000590183240582207, 0.0025232436922999688)},
 'G15': {'H0.53_a0.5': {'var': 0.09634275097083396,
                        'cov': (0.09634275097083396,
                                0.06183204737475122,
                                0.010626731116732416,
                                0.0007040691475255997,
                                0.00015102463034619978)},
         'H0.70_a0.3': {'var': 0.3015946020542339,
                        'cov': (0.3015946020542339,
                                0.2697702460611402,
                                0.15131756033698404,
                                0.04851509901798745,
                                0.01768585217769154)},
         'negatives': {'H0.14_a0.5_D5': -0.0014909790033898651,
                       'H0.14_a0.05_D100': -0.0014869300152692876,
                       'H0.30_a0.2_D20': -0.0035757084600242287},
         'var_cf_negative_cases': (0.04921414949075977, 0.0937756286226137, 0.10560793088545481),
         'printed_H0.53_a0.5': (0.051083602698868455,
                                0.033880777665832286,
                                0.018168082492382602,
                                0.05194328879346717,
                                0.23593013842318028)},
 'G16': {'a0.001': (0.999997226928589, 0.9999589313116112, 0.9995983675796573),
         'a0.0001': (0.9999999440575835, 0.9999991398891237, 0.9999911062795437)},
 'G17': {'ratio_minus_1_a0.5': {0.02: (1.8501273028492804e-05,
                                       7.265287904623108e-08,
                                       3.571576900895934e-08,
                                       -9.184135407735994e-08),
                                0.14: (1.3326054240092589e-05,
                                       5.134711278387272e-08,
                                       -7.794512812964172e-10,
                                       -9.037967818592563e-09),
                                0.3: (8.145607173437597e-06,
                                      3.1468414762869656e-08,
                                      -9.129141886887737e-12,
                                      -4.659451713351359e-10),
                                0.53: (3.4178990471200876e-06,
                                       1.3208441451695307e-08,
                                       5.827338611652522e-12,
                                       -1.0125278393502413e-10),
                                0.95: (1.1554634316013335e-07,
                                       4.477986870199402e-10,
                                       7.218670106112768e-13,
                                       1.4876988529977098e-14)},
         'H0.14_a0.5_D200_over_rv13_printed': 2.000937329217819,
         'H0.14_a0.5_D200_over_one_term': 1.0004686646089096},
 'G18': {'split_H0.14_a0.5_D5000': -1.5759228281791052e-08,
         'split_H0.30_a0.2_D5000': -1.7898111830652842e-06,
         'asymptote_H0.14_a0.5_D5000': -1.575922842422245e-08,
         'asymptote_H0.30_a0.2_D5000': -1.789811183108963e-06},
 'G19': {'m2': (0.06902140719216548,
                0.11425113670814104,
                0.1714320397082031,
                0.1885221803993462,
                0.19174141637077158,
                0.1923834526809755),
         'two_var': 0.19268550194166792,
         'rfsv_line_nu0.3_H0.14': (0.09,
                                   0.10927753959555422,
                                   0.1412388297963676,
                                   0.17149146461669224,
                                   0.23325795337005534,
                                   0.32677024929309123)},
 'G20': {'f_H0.14': (0.9856819069979682,
                     0.9480141462801097,
                     0.8112490941418359,
                     0.7185047670594421,
                     0.6401775018160896,
                     0.4942614475904371,
                     0.4312091422364138,
                     0.29357851479584285,
                     0.13089298365195742),
         'f1_formula': 0.2935785147958426,
         'naive_minus_exact_1e-4': -4.828570321357972e-09},
 'G21': {'grid_1_100': {0.0: (0.30000000000000004, 0.14),
                        0.041666666666666664: (0.26257460996916276, 0.16118145758265506),
                        0.3333333333333333: (0.22962327547648698, 0.1842283737867406),
                        1.0: (0.19814548055456874, 0.21192407203908276)},
         'grid_1_30': {0.0: (0.3, 0.14000000000000007),
                       0.041666666666666664: (0.2584117388954581, 0.16837812799942747),
                       0.3333333333333333: (0.22073021274401242, 0.2020743585172769),
                       1.0: (0.18291037748839709, 0.24825573332291315)}},
 'G23': {78: {'var_eps': 0.025972566037214765,
              'mean_eps': -0.012875297735829072,
              'H_hat_1_30': 0.12903454246372908,
              'nu_hat_1_30': 0.31948760149655164,
              'H_hat_1_100': 0.13134131848333633,
              'nu_hat_1_100': 0.3178486604055049},
         288: {'var_eps': 0.006968612914556545,
               'mean_eps': -0.0034762409785624726,
               'H_hat_1_30': 0.13686928679399415,
               'nu_hat_1_30': 0.3053344139083051,
               'H_hat_1_100': 0.13755639811153952,
               'nu_hat_1_100': 0.30486740436709137},
         13: {'var_eps': 0.16628453574995827,
              'mean_eps': -0.07889084650165845,
              'H_hat_1_30': 0.09114252496569282,
              'nu_hat_1_30': 0.41063496368958496,
              'H_hat_1_100': 0.099056831770636,
              'nu_hat_1_100': 0.40342118244060626}},
 'G25': {'iid_expected_slope': {3500: 0.9917547882725124, 5000: 0.9942805499548315}},
 'G26': {'pi_0_6': (1.0,
                    -0.4,
                    -0.12,
                    -0.064,
                    -0.041600000000000005,
                    -0.029952000000000006,
                    -0.022963200000000003),
         'partial_sum_0_100': 0.10629877393890162},
 'G27': {'se': (0.1, 0.1224744871391589, 0.12747548783981963),
         'se_with_rho0_wrong': (0.17320508075688773, 0.18708286933869708, 0.1903943276465977)},
 'G28': {'acov_0_3': (1.61, 0.991, 0.07199999999999988, -0.7070000000000001),
         'yw': {'p1': {'phi': (0.615527950310559,), 'sigma2': 1.0000118012422363},
                'p2': {'phi': (0.9466708156860261, -0.5379818499036346), 'sigma2': 0.7105839148482099},
                'p3': {'phi': (0.7634376771737349, -0.21555189296881935, -0.34059353218907384),
                       'sigma2': 0.6281533709569085}},
         'ar2_true_acf_rho1_rho2': (0.3846153846153846, -0.1076923076923077),
         'iterated_yw2': (2.9518995738559606, 3.315053269985729, 3.146735582054781),
         'har_y0_29_t29': {'paper': (29.0, 31.8, 19.95),
                           'paper_means': (29.0, 26.5, 19.0),
                           'corsi': (29.0, 27.0, 18.5)}},
 'G29': {'euler_var_H0.3_a0.5_dt0.05_n800': 0.06199789339092791,
         'continuous_var_H0.3_a0.5': 0.06094422078060047,
         'stationary_excess_H0.14_a0.5': (0.4245320578257865, 0.03708403160814977, 0.00393266335033271)},
 'SCALING-EXACT': {'zeta': (0.07, 0.14, 0.21000000000000002, 0.28, 0.42000000000000004),
                   'intercept_log_sigma': (-0.7977835985163864,
                                           -1.4297641569706634,
                                           -1.9567356004154584,
                                           -2.4079456086518722,
                                           -3.14456258506259),
                   'intercept_log_rv': (-0.4512100082364137,
                                        -0.7366169764107181,
                                        -0.9170148295755405,
                                        -1.0216512475319817,
                                        -1.0651210433827543)}}
#: GOLDENS_LITERALS_END

def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_G: list[Golden] = [
    Golden("G01", {"q": DEFAULT_Q_GRID}, _v("G01"), "R-exact", (), "§7.2 G01",
           "E1 K_q; K_q_quad is the independent quadrature check."),
    Golden("G02", {"H": 0.14, "k": tuple(range(6)), "H_rho1": (0.10, 0.14, 0.30, 0.53), "H_half": 0.5},
           _v("G02"), "R-exact", (), "§7.2 G02",
           "E15 fGn autocovariance; the double difference of the fBM covariance equals γ(2); H = ½ is δ_{k0}."),
    Golden("G03", {"H": _G03_H, "n": (100, 4096, 84000)}, _v("G03"), "R-exact", (), "§7.2 G03",
           "Davies-Harte λ_min > 0 at every (H, n). Across venvs compare at rel 1e-6 (n 84000: FFT rounding "
           "≈ 1e-14 absolute on λ_min ≈ 7.5e-7)."),
    Golden("G04", {"H": 0.14, "autocov": "400 paths x 2000, lags 0..3", "rho1": "one path, n 2e5",
                   "cholesky_vs_dh": "n 16, 20000 paths"},
           _v("G04", {"reader_rho1_hat_n200000_seed12345": -0.39161,
                      "reader_autocov_mean_lags0_3": (1.00281234, -0.39535475, -0.03191163, -0.01725683),
                      "reader_autocov_se_lags0_3": (0.00175951, 0.00130239, 0.00124684, 0.00131486),
                      "reader_max_cov_err_cholesky": 0.01873722843070358,
                      "reader_max_cov_err_dh": 0.020827534846854512, "cov_entry_se": 0.01}),
           "MC", (), "§7.2 G04",
           "Deterministic targets are γ(0..3) and ρ(1); the reader's draws are documentation. Assert within "
           "z_B bands (Bonferroni over the cells), batch split bit-identical (RF3)."),
    Golden("G05", {"nu": 0.3, "T": 3500, "deltas": "1..30", "q_grid": DEFAULT_Q_GRID, "method": "offset"},
           _v("G05", {"per_seed_abs_err_bound": {0.10: 0.04, 0.14: 0.05, 0.30: 0.07},
                      "mean_20_seed_abs_err_bound": {0.10: 0.008, 0.14: 0.010, 0.30: 0.014},
                      "sd_400_seeds": {0.10: 0.0087, 0.14: 0.0107, 0.30: 0.0159},
                      "q99_abs_err_400_seeds": {0.10: 0.023, 0.14: 0.027, 0.30: 0.043},
                      "r2_below_0.95_share_200_seeds_H0.06_by_q": (0.275, 0.08, 0.05, 0.045, 0.06),
                      "zeta_q_decreasing_share": 0.0}),
           "MC / Corrected (RV-09)", ("RV-09", "RV-27"), "§7.2 G05",
           "Closed loop on DH fBM; R² < 0.95 is a warning only (RV-27)."),
    Golden("G06", {"x": _G06_X, "q": (1.0, 2.0), "deltas": (1, 2, 3)},
           _v("G06", {"gap_rule": "|overlap/offset - 1| <= 0.5·Δ/T",
                      "measured_100_seed_max_gap_T3500_D30": {0.10: 1.01e-3, 0.14: 1.08e-3, 0.30: 1.06e-3},
                      "measured_scaled_max_over_D_T": 0.13, "gap_when_D_divides_T": 4.4e-16}),
           "Derived", (), "§7.2 G06",
           "Hand micro-fixture (exact rationals; the self-test recomputes them with fractions.Fraction); "
           "catalog RV.C02 / RV.C04 clarification (§0.4, no id)."),
    Golden("G07", {"H": 0.14, "nu": 0.3, "seeds": 100, "T": 3500},
           _v("G07", {"reader_mean_m_q1_over_Kq_nu_q": (0.99937016, 0.99862267, 0.9977423, 0.99673831,
                                                       0.99426395)}),
           "MC", (), "§7.2 G07", "E1 intercept: 100-seed mean of m(q, 1)/(K_q ν^q) within 1 ± 0.01 (slow)."),
    Golden("G08", {"H": (0.10, 0.14, 0.30, 0.45), "R": (1e2, 1e4, 1e6), "mass": 0.95},
           _v("G08", {"bucket_rel_err_k5000_D1_complement": 1.2752021661e-12,
                      "bucket_rel_err_k5000_D1_naive": 2.2596924332e-10}),
           "R-exact (MC1, RV-05, RV-15)", ("RV-05", "RV-15"), "§8.2 G08",
           "Infinite identity by quadrature; tails Wc(r); r for 0.95 retained mass; bucket-form precision "
           "is Measured documentation."),
    Golden("G09", {"H": 0.14, "deltas": (1, 5, 20), "k": tuple(range(6))}, _v("G09"), "R-exact",
           ("RV-15",), "§8.2 G09",
           "Raw (unnormalized) left-bucket masses; renormalized weights divide the K-prefix by W(K_used/Δ). "
           "W(1) at H = 0 is ½ (betainc(½, ½, ½))."),
    Golden("G10", {"K": (1000, 500), "H": (0.14, 0.10, 0.06), "deltas": (1, 5, 20)}, _v("G10"),
           "R-exact (arch-checked W(50))", ("RV-05",), "§8.2 G10", "Retained mass W(K/Δ)."),
    Golden("G11", {"H": (0.05, 0.10, 0.14, 0.30, 0.4999)}, _v("G11"), "R-exact (arch-checked)", ("RV-01",),
           "§8.2 G11", "c(H); c_H_mvn is the independent Mandelbrot-van Ness quadrature."),
    Golden("G12", {"s0": "log 1e-4", "nu": 0.3, "H": (0.14, 0.10), "deltas": (1, 5, 20)}, _v("G12"),
           "R-exact", ("RV-01",), "§8.2 G12",
           "E12 'paper' on a constant history: points exp(s0 + 2cν²Δ^{2H}) and totals Σ_{j≤Δ}."),
    Golden("G13", {"H": 0.14, "nu": 1.0, "deltas": (1, 5, 20), "K": (500, 1000, 8000), "L": (1000, 8000)},
           _v("G13"), "Derived (RV-01, RV-16)", ("RV-01", "RV-16"), "§8.2 G13",
           "MSE_unit/Δ^{2H} of the left kernel (point-sampled), the centred kernel at Δ 1 (RV.C02 / C04 "
           "clarification 0.7639), discrete BLUP, and the daily-averaged raw MSEs (reader g2)."),
    Golden("G14", {"H": 0.14, "nu": 0.3, "K": 1000, "deltas": (1, 5, 20)},
           _v("G14", {"reader_mc_mean_ratio": (1.02844, 1.01167, 1.00952),
                      "reader_mc_naive_se": (0.02971, 0.03756, 0.04494)}),
           "Derived (RV-01 clarification)", ("RV-01",), "§8.2 G13/G14",
           "Exact unconditional ratio E[σ²]/'paper' forecast = exp(2ν²(MSE_unit − cΔ^{2H}))."),
    Golden("G14b", {"H": 0.14, "nu": 0.3, "K": 1000, "s0": "log 1e-4", "deltas": (1, 5, 20)}, _v("G14b"),
           "Derived (architect Rev 2, arch_rev2/tv_bias.py)", ("RV-01",), "§8.2 G14b",
           "total_variance_bias: Σ exp(2ν²MSE_unit(w_j)) / Σ exp(v_j/2); 'discrete' is 1 by construction. "
           "Re-run from the roughvol folder on both venvs at G0-rough: 1.017503 / 1.012313 / 1.007600."),
    Golden("G15", {"nu": 0.3, "lags": (0, 1, 5, 20, 100), "cases": ((0.53, 0.5), (0.70, 0.3))}, _v("G15"),
           "R-exact (RV-02) / Corrected (RV-13, RV-14)", ("RV-02", "RV-13", "RV-14"), "§7.2 G15",
           "Spectral split quadrature (RF4); equals the corrected closed form for H > ½ and the continued "
           "closed form for every H; the printed u^{2−2H} form (0.051084 at Δ 0) is wrong."),
    Golden("G16", {"H": 0.14, "nu": 0.3, "alpha": (1e-3, 1e-4), "deltas": (1, 5, 20)}, _v("G16"),
           "R-exact (E8 limit)", ("RV-13", "RV-17"), "§7.2 G16", "(Var − Cov)/(½ν²Δ^{2H})."),
    Golden("G17", {"alpha": 0.5, "alpha_delta": _G17_AD, "H": _G17_H, "nu": 0.3}, _v("G17"),
           "Corrected (RV-13 clarification, RV-24)", ("RV-13", "RV-24"), "§7.2 G17/G18",
           "Spectral / two-term CKM asymptote − 1 (|·| ≤ 1e-4 asserted); spectral / RV-13 printed ½-form "
           "= 2.0009 at H .14, α .5, Δ 200."),
    Golden("G18", {"cases": ((0.14, 0.5, 5000), (0.30, 0.2, 5000)), "nu": 0.3},
           _v("G18", {"catalog_recipe_H0.14_a0.5_D5000": 5.785682852793705e-06,
                      "catalog_recipe_H0.30_a0.2_D5000": 3.523195104952787e-06,
                      "catalog_recipe_label": "Measured (QUADPACK-build dependent; IntegrationWarning)"}),
           "Corrected (RV-24)", ("RV-24",), "§7.2 G17/G18",
           "The split quadrature gives the negative asymptotic value; the unsplit catalog recipe returns a "
           "positive number with an IntegrationWarning."),
    Golden("G19", {"H": 0.53, "alpha": 0.5, "nu": 0.3, "deltas": (1, 2, 5, 10, 30, 100)}, _v("G19"),
           "R-exact (RV-02)", ("RV-02",), "§7.2 G19", "Fig 3.4 FSV m2 = 2(Var − Cov) → 2Var."),
    Golden("G20", {"H": 0.14, "theta": _G20_THETA}, _v("G20"), "R-exact (RV-03, RV-18)", ("RV-03", "RV-18"),
           "§7.2 G20", "f(θ) with the exact series below 1e-2; the naive closed form is off by 4.8e-9 at 1e-4."),
    Golden("G21", {"H": 0.14, "alpha": 0.3, "windows": (0.0, 1.0 / 24.0, 1.0 / 3.0, 1.0),
                   "grids": ("1..100", "1..30")}, _v("G21"), "R-exact (RV-04; arch-checked δ 1/24)",
           ("RV-04", "RV-10"), "§7.2 G21", "Table C.1: (α̂, Ĥ) per window and grid."),
    Golden("G22", {"H": 0.14, "nu": 0.3, "m": -5.0, "X0": -5.0, "alpha": 5e-4, "T": 3500,
                   "steps_per_day": 24, "seeds": 20, "deltas": "1..30"},
           _v("G22", {"bias_1_30": {"point": 0.0034, "last_8": 0.0583, "full_day": 0.1063},
                      "se_1_30": {"point": 0.0019, "last_8": 0.0024, "full_day": 0.0027},
                      "bias_1_100": {"point": -0.0044, "last_8": 0.0347, "full_day": 0.0636},
                      "bands_1_30": {"point": (-0.006, 0.010), "last_8": (0.045, 0.072),
                                     "full_day": (0.090, 0.125)},
                      "non_slow": "2 seeds, full-day bias > 0.05"}),
           "MC (RV-10)", ("RV-10",), "§7.2 G22", "Bias closed loop (reader g4); slow."),
    Golden("G23", {"H": 0.14, "nu": 0.3, "M": (78, 288, 13), "grids": ("1..30", "1..100")},
           _v("G23", {"sim_last8_chi2_78_bias_1_30": 0.0363, "sim_last8_no_noise_bias_1_30": 0.0583,
                      "sim_full_day_chi2_78_bias_1_30": 0.0724}),
           "Derived [X]", ("RV-10",), "§7.2 G23",
           "RV-noise closed forms ψ'(M/2), ψ(M/2) − log(M/2) and the implied Ĥ, ν̂ (log σ scale)."),
    Golden("G24", {"seeds": 8, "N": 3500, "H": 0.14, "nu": 0.3, "m": -5.0, "alpha": 5e-4, "steps_per_day": 8,
                   "proxy": "full day", "window": 500, "lookahead": "paper", "refit_every": 1},
           _v("G24", {"full_day_rfsv_lowest_P_all_horizons": "8/8 seeds",
                      "point_sampled_rfsv_worst_at_D1": "8/8 seeds",
                      "har_beats_every_ar_at_D20": "3/8 seeds",
                      "independent_loop": "_p6_oracle.evaluation.horse_race_P (G0-eval)"}),
           "MC (RV-11, RV-16)", ("RV-11", "RV-16"), "§8.2 G24", "Horse race; slow; majority criteria only."),
    Golden("G25", {"t_max": 100, "N": (3500, 5000)},
           _v("G25", {"rfsv_10_seed_mean_slope": 1.805, "rfsv_slope_range": (1.735, 1.895),
                      "iid_lognormal_slope_sd": {3500: 0.0566, 20000: 0.0239, 100000: 0.0107},
                      "single_path_fail_share_N3500": "about 35-40%"}),
           "R-exact (RV-26) / MC (RV-08)", ("RV-08", "RV-26"), "§8.2 G25",
           "Exact expected iid V(t) slope (overlapping windows bias it below 1)."),
    Golden("G26", {"d": 0.4, "n": 100},
           _v("G26", {"demeaned_max_abs_acf_lags1_50_20_seeds_min_median_max": (0.079, 0.099, 0.124),
                      "level_lag1_acf_seed0": 0.822, "undemeaned_lag1_acf_range": (0.27, 0.34)}),
           "R-exact / Corrected (RV-25)", ("RV-25",), "§8.2 G26",
           "Fractional-differencing weights; Σ_{j≤100} π_j = Γ(100.6)/(Γ(0.6)Γ(101))."),
    Golden("G27", {"rho": (0.5, 0.25, 0.125), "N": 100},
           _v("G27", {"iid_share_outside_bands_N3400_lags1_50": 0.047}),
           "R-exact (RV-20)", ("RV-20",), "§8.2 G27", "Bartlett SEs with Σ_{j=1}^{k−1} (ρ_0 excluded)."),
    Golden("G28", {"y": (1, 2, 3, 4, 5, 4, 3, 2, 1, 2), "ar2_phi": (0.5, -0.3), "har_y": "0..29",
                   "har_t": 29}, _v("G28"), "Derived (RV-06, RV-21)", ("RV-06", "RV-21"), "§3.2 G-YW, §8.2 G28",
           "YW fixtures (biased autocovariance, p lags), iterated YW(2) forecasts, spec-literal HAR "
           "regressors (paper 31.8 / 19.95; 6/21-term means 26.5 / 19.0; Corsi 27.0 / 18.5)."),
    Golden("G29", {"H": 0.3, "alpha": 0.5, "nu": 0.3, "dt": 0.05, "n_steps": 800, "paths": 4000,
                   "stationary_case": {"H": 0.14, "alpha": 0.5, "dt": (1.0, 0.1, 0.01)}},
           _v("G29", {"reader_mc_var_4000_paths": 0.062768, "reader_mc_z": 0.55,
                      "prop31_sup_distance_T3500": {5e-4: 0.4697, 5e-5: 0.08183, 5e-6: 0.008761, 0.0: 1.277e-14},
                      "decade_ratio_band": (5.0, 12.0)}),
           "R-exact / Corrected (RV-22)", ("RV-17", "RV-22"), "§7.2 G29",
           "Exact discrete-scheme variance; the stationary Euler excess is ≈ 0.74·αδt (RV-22 clarification)."),
    Golden("RV-23-SIM", {"T": 3500, "nu": 0.3, "seeds": 200, "deltas": "1..30"},
           {"documentation": {"mc_sd_H_hat": {0.10: 0.00889, 0.14: 0.01088, 0.30: 0.01578},
                              "median_ols_se_H_hat": {0.10: 0.00171, 0.14: 0.00175, 0.30: 0.00179},
                              "bootstrap_se_band_H0.14_50_sims": (0.007, 0.015),
                              "trailing_window_sd_H0.14": {300: 0.0343, 500: 0.0282, 1000: 0.0182, 2000: 0.0152}}},
           "MC (RV-23)", ("RV-23", "RV-09"), "§7.2 RV-23 simulation SE",
           "OLS SEs of the scaling regression are descriptive (5–9× too small)."),
    Golden("SCALING-EXACT", {"H": 0.14, "nu": 0.3, "q_grid": DEFAULT_Q_GRID, "deltas": DEFAULT_DELTAS},
           _v("SCALING-EXACT"), "R-exact (RV-12)", ("RV-12",), "§7.2 scaling exact input",
           "Exact power-law m gives ζ_q = qH, b_q = log(K_q ν^q), R² = 1; log RV input shifts b_q by q log 2."),
]

#: every Appendix A id of this domain plus the two named extra rows
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
