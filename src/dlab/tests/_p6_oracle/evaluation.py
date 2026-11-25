"""Forecast-evaluation reference implementations for the Phase 6 tests (sub-gate G0-eval; contract §1.4).

Purpose
    The independent golden source for B5 (``dlab.volforecast.evaluation`` / ``bridge`` / ``providers`` /
    ``vrp``) and for B7's backtest-wiring row (contract §8.2: ``horse_race_P``). Ported from the contract
    readers' scripts ``p6_design/econ_volforecast/g06_eval.py``, ``g06b_mz.py``, ``g07_bridge_vrp.py``,
    ``g11_misc.py`` (and the GARCH(1,1) pieces of ``vf_oracle.py`` they use) and
    ``p6_design/roughvol/g5_horse_race.py`` with the kernel of ``rvlib.py`` (contract Appendix B). Contents:

    * losses: QLIKE in the Patton form h/f + ln f and the normalized form h/f − ln(h/f) − 1 (NaN at a zero
      proxy, ERRATA GV-24), the normalized mean over rows with proxy > 0, MSE;
    * the Newey-West (1994) lag rule, biased autocovariances, the long-run variance (uniform / Bartlett);
    * Diebold-Mariano (uniform or Bartlett kernel, the HLN (1997) factor, t_{n−1} or N(0, 1) p-values,
      the flagged Bartlett fallback when the uniform variance is ≤ 0, ERRATA GV-25), and a pure-Python
      loop transcription;
    * Mincer-Zarnowitz in levels (``"ols"``: h = a + b f) and in the Patton-Sheppard form (``"gls"``:
      h/f = a (1/f) + b), each with Bartlett HAC (no small-sample factor) and the Wald test of
      (a, b) = (0, 1) (ERRATA GV-26), plus a loop-form HAC;
    * the forecast → price bridge on matched total variance (σ_BS = √(TV/T_cal), ERRATA GV-15, GV-23),
      own session counts in (asof, expiry], the GV-15 "spec" mixed-basis σ, the GARCH(1,1) total
      variance, and the VRP arithmetic (ERRATA HP-21) with the MFIV leg from ``_p5_oracle.strip``;
    * the Parkinson range proxy and a Brownian-bridge-extremes Monte Carlo helper;
    * the readers' seeded GARCH(1,1) simulation (scalar and path-vectorized, identical draws), the
      ``arch``-style backcast, loop and ``lfilter`` GARCH / EWMA filters, and ``rolling_eval``: a
      rolling-origin evaluation of the true-parameter GARCH(1,1) forecast against EWMA(0.94);
    * the readers' Monte Carlo size designs (MA(4) loss differential for DM; true variance vs squared
      returns for MZ), replayable draw for draw;
    * ``horse_race_P`` (contract Revision 2): an independent per-origin loop over the RFSV left-bucket
      kernel, AR(p) by Yule-Walker (own Levinson-Durbin) with iterated forecasts, AR(p) by direct OLS and
      HAR by direct OLS on the spec-literal regressors, refitted at **every** origin, and the P ratio.

Conventions
    * Index t is the position in the series; origin t uses data[0..t] only. Targets are
      TV(t, H) = Σ_{s=t+1}^{t+H} proxy_s (rolling evaluation) or the point y_{t+Δ} (horse race).
    * Origins: ``origins="shared"`` (the volforecast evaluator's rule: one origin set with
      t + max(horizons) ≤ n − 1) or ``"per_horizon"`` (the readers' scripts: t + H ≤ n − 1 per H).
    * ``rolling_eval``: window [t − W + 1, t]; backcast bc = Σ_{i<τ} w_i ε²_{i+1}, w_i ∝ 0.94^i,
      τ = min(75, W), from the window's own first τ observations; σ²_{t+1} uses r_t (contract VF3, VF6).
    * ``horse_race_P``: y = log RV. AR(p) has p lags (ERRATA RV-06) and its YW window [t − W + 1, t] is
      demeaned with biased autocovariances. Direct regressions (AR-OLS, HAR) regress y_{s+Δ} on F_s for
      s ∈ [t − W + 1 + lag_need, t − Δ] (features and targets inside the window), lag_need = p − 1 (AR) or
      20 / 21 (HAR paper / Corsi). HAR ``"paper"`` regressors are the spec-literal
      [1, y_s, (1/5)Σ_{i=0..5} y_{s−i}, (1/20)Σ_{i=0..20} y_{s−i}] (contract RF8; the divisors rescale
      coefficients only, ERRATA RV-21). RFSV: w_k = Wc(k/Δ) − Wc((k+1)/Δ),
      Wc(x) = I_{1/(1+x)}(½ + H, ½ − H), k < K, over the expanding history truncated at K and renormalized
      by the prefix mass under short history (contract RF5). P = Σ (y_{t+Δ} − ŷ_t)² / Σ (y_{t+Δ} − ȳ)²,
      ȳ the whole-sample mean (paper) or the expanding mean of y[0..t].

Equations
    QLIKE_P = h/f + ln f;  QLIKE_N = h/f − ln(h/f) − 1 = d − log1p(d), d = (h − f)/f
    γ_k = Σ_{t=k}^{n−1} (x_t − x̄)(x_{t−k} − x̄)/n;  lrv = γ_0 + 2 Σ_{k=1}^{L} w_k γ_k (w_k = 1 or 1 − k/(L+1))
    DM = d̄ / √(lrv/n);  HLN = DM·√((n + 1 − 2h + h(h−1)/n)/n);  NW94 L = ⌊4 (n/100)^{2/9}⌋
    HAC: V = (X'X)⁻¹ [Σ_t s_t s_t' + Σ_{l=1}^{L} (1 − l/(L+1)) Σ_t (s_t s_{t−l}' + s_{t−l} s_t')] (X'X)⁻¹,
         s_t = x_t u_t;  Wald = (β̂ − β₀)' V⁻¹ (β̂ − β₀) ~ χ²₂
    σ_BS = √(TV/T_cal);  TV_GARCH(n) = n σ̄² + (σ²_{t+1} − σ̄²)(1 − Pⁿ)/(1 − P)
    VRP = σ²_MF − TV/τ;  VRP_total = σ²_MF τ − TV;  vol points = 100 (√σ²_MF − √(TV/τ))
    Parkinson: (ln H/L)² / (4 ln 2);  E[(max W − min W)²] = 4 ln 2 · σ² T
    bridge maximum on [0, dt] between a and b: ½ (a + b + √((b − a)² − 2 σ² dt ln U))

Units
    Returns decimal log returns; variances and total variances decimal² (per session / summed); T and τ
    ACT/365F years; σ_BS and MFIV annualized on ACT/365F; vol points ×100; A = 252 sessions per year is
    display annualization (the GV-15 "spec" σ) only. Losses are in the units of their formulas (QLIKE
    dimensionless up to ln f; MSE decimal⁴). Test statistics dimensionless.

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (G-QLIKE, G-MZ, G-DM, G-DMSIZE, G-MZSIZE,
    G-PARK, G-ROLL, G-BRIDGE, G-VRP, G-STRIP) plus the §8.2 backtest-wiring fixture (HORSE-RACE) to its
    setup, its values (computed once with this module at full precision; MC replays are exact
    re-runs of the readers' seeded designs), provenance label and ERRATA ids.
    ``tests/infra/test_p6_oracle_eval.py`` recomputes every value; tests compare against values these
    functions compute inside the test, never against the contract's printed digits.

Limitations
    Slow by design (Python loops per origin). ``horse_race_P`` covers the point log-RV target
    (``target="log_var"``) only: variance-space targets need each model's h-step error variance, which is
    the library's convention (contract VF6) and is checked by B7's own rows. ``rolling_eval`` covers the
    fixed-parameter GARCH(1,1) and EWMA forecasters (no refits). The DM / MZ Monte Carlo helpers reproduce
    the readers' designs; their rejection rates are MC quantities (documented, asserted only within
    bands by the library tests).

Sources: Phase 6 interface contract §0.3 VF6–VF13, RF5, RF8, §1.4, §6.1–§6.3, §8.1–§8.2, Appendix A, Appendix B;
    SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.9, §6 A13, §8 Phase 2; SPEC_ROUGH_VOLATILITY §3.7, §6.7;
    SPEC_heston_pq_box_rates §3.6, §5, §6 A7; ERRATA GV-15, GV-23, GV-24, GV-25, GV-26, HP-20, HP-21, VS-14,
    RV-06, RV-11, RV-16, RV-21.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import signal, special, stats

import dlab.tests._p5_oracle as P5

__all__ = [
    # constants
    "SESSIONS_PER_YEAR", "DAYS_PER_YEAR", "VOL_POINTS", "FOUR_LN2", "BACKCAST_TAU", "BACKCAST_LAMBDA",
    "BRIDGE_CASES", "ONE_YEAR_HOLIDAYS",
    # losses
    "qlike_patton", "qlike_normalized", "qlike", "normalized_mean", "mse",
    # lag rule and long-run variance
    "nw_lags", "autocov", "long_run_variance",
    # Diebold-Mariano
    "hln_factor", "diebold_mariano", "dm_loop", "dm_fallback_series",
    # Mincer-Zarnowitz
    "ols_hac", "ols_hac_loop", "wald", "mincer_zarnowitz",
    # bridge and VRP
    "sessions_between", "sessions_between_loop", "year_fraction", "constant_total_variance",
    "garch11_path", "garch11_total_variance", "bridge_sigma", "bridge_price", "spec_sigma", "vrp",
    "mfiv_strip", "mfiv_flat_bs", "bridge_case",
    # Parkinson
    "parkinson_variance", "brownian_extremes",
    # GARCH(1,1) / EWMA simulation and filters; rolling evaluation
    "simulate_garch11", "backcast", "garch11_filter_loop", "garch11_filter", "ewma_filter_loop",
    "ewma_filter", "rolling_origins", "rolling_eval",
    # Monte Carlo size designs
    "ma_differential", "dm_stat_reported", "dm_size_mc", "mz_size_mc",
    # horse race
    "levinson_durbin", "yule_walker", "ar_iterated_path", "ar_design", "har_regressors",
    "kernel_weights", "kernel_retained_mass", "rfsv_log_forecasts", "ar_yw_forecasts",
    "direct_ols_forecasts", "p_ratio", "horse_race_P", "horse_race_fixture",
    # goldens
    "Golden", "GOLDENS",
]

#: display annualization A (sessions per year) — the GV-15 "spec" mixed basis only
SESSIONS_PER_YEAR = 252
#: ACT/365F
DAYS_PER_YEAR = 365.0
#: vol points per unit vol
VOL_POINTS = 100.0
#: E[(range of a standard Brownian motion on [0, 1])²] = 4 ln 2 (Parkinson 1980)
FOUR_LN2 = 4.0 * math.log(2.0)
#: backcast window and decay (``arch`` convention; contract VF3)
BACKCAST_TAU = 75
BACKCAST_LAMBDA = 0.94

_KERNELS = ("uniform", "bartlett")


def _ro(d: Mapping[str, Any]) -> Mapping[str, Any]:
    return MappingProxyType(dict(d))


def _out(x, *args):
    """Python float when every input is 0-d, else the array."""
    if all(np.ndim(a) == 0 for a in args):
        return float(np.asarray(x).reshape(()))
    return x


def _vec(x, name: str) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1 or a.size == 0:
        raise ValueError(f"{name} must be a non-empty 1-D array")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite")
    return a


# ============================================================================================= #
# losses (contract VF8; ERRATA GV-24)
# ============================================================================================= #
def _hf(proxy, forecast):
    h, f = np.broadcast_arrays(np.asarray(proxy, dtype=float), np.asarray(forecast, dtype=float))
    if not (np.all(np.isfinite(f)) and np.all(f > 0.0)):
        raise ValueError("forecast must be finite and > 0")
    if not (np.all(np.isfinite(h)) and np.all(h >= 0.0)):
        raise ValueError("proxy must be finite and >= 0")
    return h, f


def qlike_patton(proxy, forecast):
    """Patton QLIKE h/f + ln f (defined at a zero proxy; used for averages and DM)."""
    h, f = _hf(proxy, forecast)
    return _out(h / f + np.log(f), proxy, forecast)


def qlike_normalized(proxy, forecast):
    """Normalized QLIKE h/f − ln(h/f) − 1 ≥ 0 (= 0 iff h = f), computed as d − log1p(d) with
    d = (h − f)/f. At a zero proxy the value is +∞ mathematically (ERRATA GV-24); returned as NaN (the
    contract's VF8 convention: NaN plus a diagnostic in the library)."""
    h, f = _hf(proxy, forecast)
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (h - f) / f
        val = d - np.log1p(d)
    val = np.where(h > 0.0, val, np.nan)
    return _out(val, proxy, forecast)


def qlike(proxy, forecast, *, form: str = "patton"):
    if form == "patton":
        return qlike_patton(proxy, forecast)
    if form == "normalized":
        return qlike_normalized(proxy, forecast)
    raise ValueError(f"form must be 'patton' or 'normalized', got {form!r}")


def normalized_mean(proxy, forecast) -> tuple[float, int]:
    """(mean of the normalized QLIKE over rows with proxy > 0, number of excluded rows) (GV-24)."""
    h, f = _hf(proxy, forecast)
    h, f = h.ravel(), f.ravel()
    keep = h > 0.0
    vals = np.asarray(qlike_normalized(h[keep], f[keep]), dtype=float)
    return (float(vals.mean()) if vals.size else math.nan), int(np.count_nonzero(~keep))


def mse(proxy, forecast):
    """Squared error (h − f)² per row."""
    h, f = np.broadcast_arrays(np.asarray(proxy, dtype=float), np.asarray(forecast, dtype=float))
    return _out((h - f) ** 2, proxy, forecast)


# ============================================================================================= #
# lag rule, autocovariance, long-run variance
# ============================================================================================= #
def nw_lags(n: int) -> int:
    """Newey-West (1994) lag rule ⌊4 (n/100)^{2/9}⌋."""
    if int(n) < 1:
        raise ValueError("n must be >= 1")
    return int(math.floor(4.0 * (int(n) / 100.0) ** (2.0 / 9.0)))


def autocov(x, k: int, *, demean: bool = True) -> float:
    """Biased autocovariance γ_k = Σ_{t=k}^{n−1} (x_t − x̄)(x_{t−k} − x̄) / n."""
    x = _vec(x, "x")
    n = x.size
    if not 0 <= int(k) < n:
        raise ValueError("k must be in [0, n)")
    z = x - x.mean() if demean else x
    k = int(k)
    return float(np.dot(z[k:], z[: n - k]) / n)


def long_run_variance(x, lags: int, *, kernel: str = "bartlett", demean: bool = True) -> float:
    """γ_0 + 2 Σ_{k=1}^{L} w_k γ_k with w_k = 1 (uniform) or 1 − k/(L + 1) (Bartlett); not floored."""
    if kernel not in _KERNELS:
        raise ValueError(f"kernel must be one of {_KERNELS}")
    L = int(lags)
    if L < 0:
        raise ValueError("lags must be >= 0")
    x = _vec(x, "x")
    L = min(L, x.size - 1)
    v = autocov(x, 0, demean=demean)
    for k in range(1, L + 1):
        w = 1.0 if kernel == "uniform" else 1.0 - k / (L + 1.0)
        v += 2.0 * w * autocov(x, k, demean=demean)
    return float(v)


# ============================================================================================= #
# Diebold-Mariano (contract VF9; ERRATA GV-25)
# ============================================================================================= #
def hln_factor(n: int, h: int) -> float:
    """Harvey-Leybourne-Newbold (1997) small-sample factor √((n + 1 − 2h + h(h − 1)/n)/n)."""
    return math.sqrt((n + 1.0 - 2.0 * h + h * (h - 1.0) / n) / n)


def diebold_mariano(loss1, loss2, *, h: int = 1, kernel: str = "uniform", hln: bool = True,
                    dist: str = "t", lags: int | None = None, fallback: bool = True) -> dict[str, Any]:
    """Diebold-Mariano test of equal predictive accuracy on d = loss1 − loss2.

    lrv = long-run variance of the demeaned d (autocovariances / n) with lag ``lags`` (default h − 1);
    DM = d̄ / √(lrv/n); HLN = DM × ``hln_factor(n, h)``; the reported statistic is HLN when ``hln`` else
    DM; two-sided p from t_{n−1} (``dist="t"``) or N(0, 1). If the uniform lrv is ≤ 0 and ``fallback``,
    the Bartlett kernel with lag max(h − 1, NW94(n)) is used and flagged (contract VF9); without
    ``fallback`` the statistics are NaN (the readers' scripts)."""
    d = _vec(np.asarray(loss1, dtype=float) - np.asarray(loss2, dtype=float), "loss differential")
    n = d.size
    h = int(h)
    if h < 1 or n < 2:
        raise ValueError("need h >= 1 and n >= 2")
    if kernel not in _KERNELS:
        raise ValueError(f"kernel must be one of {_KERNELS}")
    if dist not in ("t", "normal"):
        raise ValueError("dist must be 't' or 'normal'")
    L = h - 1 if lags is None else int(lags)
    lrv = long_run_variance(d, L, kernel=kernel)
    used_kernel, used_L, fell_back = kernel, L, False
    if kernel == "uniform" and not lrv > 0.0 and fallback:
        used_kernel, used_L, fell_back = "bartlett", max(h - 1, nw_lags(n)), True
        lrv = long_run_variance(d, used_L, kernel="bartlett")
    mean = float(d.mean())
    if lrv > 0.0:
        stat = mean / math.sqrt(lrv / n)
        stat_hln = stat * hln_factor(n, h)
        rep = stat_hln if hln else stat
        p = float(2.0 * (stats.t.sf(abs(rep), n - 1) if dist == "t" else stats.norm.sf(abs(rep))))
    else:
        stat = stat_hln = p = math.nan
    return {"stat": stat, "stat_hln": stat_hln, "pvalue": p, "lrv": float(lrv), "mean_diff": mean,
            "kernel": used_kernel, "lags": int(used_L), "hln": bool(hln), "dist": dist,
            "fallback": fell_back, "n": n, "h": h}


def dm_loop(loss1: Sequence[float], loss2: Sequence[float], *, h: int = 1, kernel: str = "uniform",
            lags: int | None = None) -> tuple[float, float]:
    """Pure-Python (no numpy) transcription of DM (reader ``g06_eval.dm_loop`` with a Bartlett branch):
    returns (lrv, DM) with lag ``lags`` (default h − 1). No fallback."""
    d = [float(a) - float(b) for a, b in zip(loss1, loss2)]
    n = len(d)
    m = sum(d) / n
    L = h - 1 if lags is None else int(lags)
    gam = [sum((d[t] - m) * (d[t - k] - m) for t in range(k, n)) / n for k in range(L + 1)]
    if kernel == "uniform":
        v = gam[0] + 2.0 * sum(gam[1:])
    else:
        v = gam[0] + 2.0 * sum((1.0 - k / (L + 1.0)) * gam[k] for k in range(1, L + 1))
    return v, (m / (v / n) ** 0.5 if v > 0 else math.nan)


def dm_fallback_series(n: int = 12) -> np.ndarray:
    """A loss differential whose uniform h = 2 long-run variance is negative: d_t = 0.1 + (−1)^t,
    t = 1..n (n even: the demeaned series alternates ±1, γ_1 = −(n − 1)/n, so γ_0 + 2γ_1 < 0)."""
    t = np.arange(1, int(n) + 1)
    return 0.1 + np.where(t % 2 == 0, 1.0, -1.0)


# ============================================================================================= #
# OLS with Bartlett HAC; Mincer-Zarnowitz (contract VF10; ERRATA GV-26)
# ============================================================================================= #
def ols_hac(y, X, lags: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """OLS β̂ and the Bartlett HAC covariance (no small-sample factor; NW(L = 0) = HC0), matrix form
    (reader ``g06_eval.ols_hac``): returns (β̂, V, residuals)."""
    y = _vec(y, "y")
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] != y.size:
        raise ValueError("X must be (n, k) with n = len(y)")
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ (X.T @ y)
    u = y - X @ b
    Xu = X * u[:, None]
    S = Xu.T @ Xu
    for lag in range(1, int(lags) + 1):
        G = Xu[lag:].T @ Xu[:-lag]
        S = S + (1.0 - lag / (lags + 1.0)) * (G + G.T)
    return b, XtXi @ S @ XtXi, u


def ols_hac_loop(y: Sequence[float], X: Sequence[Sequence[float]], lags: int
                 ) -> tuple[np.ndarray, np.ndarray]:
    """Loop-form transcription of ``ols_hac`` (explicit sums over t and lags; β̂ from the normal
    equations by ``np.linalg.solve``): returns (β̂, V)."""
    y = [float(v) for v in y]
    X = [[float(v) for v in row] for row in X]
    n, k = len(y), len(X[0])
    XtX = [[sum(X[t][i] * X[t][j] for t in range(n)) for j in range(k)] for i in range(k)]
    Xty = [sum(X[t][i] * y[t] for t in range(n)) for i in range(k)]
    b = np.linalg.solve(np.array(XtX), np.array(Xty))
    u = [y[t] - sum(X[t][i] * b[i] for i in range(k)) for t in range(n)]
    S = [[0.0] * k for _ in range(k)]
    for i in range(k):
        for j in range(k):
            acc = sum(X[t][i] * u[t] * X[t][j] * u[t] for t in range(n))
            for lag in range(1, lags + 1):
                w = 1.0 - lag / (lags + 1.0)
                acc += w * sum(X[t][i] * u[t] * X[t - lag][j] * u[t - lag]
                               + X[t - lag][i] * u[t - lag] * X[t][j] * u[t] for t in range(lag, n))
            S[i][j] = acc
    Ai = np.linalg.inv(np.array(XtX))
    return b, Ai @ np.array(S) @ Ai


def wald(b, V, b0) -> float:
    """(β̂ − β₀)' V⁻¹ (β̂ − β₀)."""
    d = np.asarray(b, dtype=float) - np.asarray(b0, dtype=float)
    return float(d @ np.linalg.solve(np.asarray(V, dtype=float), d))


def mincer_zarnowitz(proxy, forecast, *, form: str = "gls", lags: int | None = None,
                     h: int = 1) -> dict[str, Any]:
    """Mincer-Zarnowitz regression with Bartlett HAC (lags default max(NW94(n), h − 1)) and the Wald
    test of (a, b) = (0, 1) against χ²₂.

    ``"ols"``: proxy = a + b f + u (spec-literal levels). ``"gls"``: proxy/f = a (1/f) + b + u
    (Patton-Sheppard; the inferential form, GV-26). Returns a, b, se (2,), cov (2, 2), wald, pvalue,
    lags, nobs."""
    hh = _vec(proxy, "proxy")
    f = _vec(forecast, "forecast")
    if hh.size != f.size:
        raise ValueError("proxy and forecast must have the same length")
    if form == "gls" and not np.all(f > 0.0):
        raise ValueError("forecast must be > 0 for form='gls'")
    n = f.size
    L = max(nw_lags(n), int(h) - 1) if lags is None else int(lags)
    if form == "ols":
        y, X = hh, np.column_stack([np.ones(n), f])
    elif form == "gls":
        y, X = hh / f, np.column_stack([1.0 / f, np.ones(n)])
    else:
        raise ValueError("form must be 'ols' or 'gls'")
    b, V, _ = ols_hac(y, X, L)
    W = wald(b, V, (0.0, 1.0))
    return {"form": form, "a": float(b[0]), "b": float(b[1]), "se": np.sqrt(np.diag(V)), "cov": V,
            "wald": W, "pvalue": float(stats.chi2.sf(W, 2)), "lags": int(L), "nobs": int(n)}


# ============================================================================================= #
# sessions, bridge, VRP (contract VF11–VF13; ERRATA GV-15, GV-23, HP-21)
# ============================================================================================= #
#: the GV-23 one-year holiday list (2026-11-24 → 2027-11-24; reader g07_bridge_vrp.py; 10 dates)
ONE_YEAR_HOLIDAYS = ("2026-11-26", "2026-12-25", "2027-01-01", "2027-01-18", "2027-02-15", "2027-03-26",
                     "2027-05-31", "2027-06-18", "2027-07-05", "2027-09-06")

#: the GV-15 / GV-23 / HP-21 calendars: key -> (asof, expiry, holidays)
BRIDGE_CASES: Mapping[str, tuple[str, str, tuple[str, ...]]] = _ro({
    "n22": ("2026-11-02", "2026-12-02", ()),
    "n21_thanksgiving": ("2026-11-24", "2026-12-24", ("2026-11-26",)),
    "fri_mon": ("2026-11-20", "2026-11-23", ()),
    "wed_fri_thanksgiving": ("2026-11-25", "2026-11-27", ("2026-11-26",)),
    "thu_fri": ("2026-11-19", "2026-11-20", ()),
    "one_year": ("2026-11-24", "2027-11-24", ONE_YEAR_HOLIDAYS),
})


def sessions_between(start, end, holidays: Sequence[Any] = (), *, weekmask: str = "1111100") -> int:
    """Close-to-close sessions in (start, end] (``numpy.busday_count`` on [start + 1, end + 1))."""
    one = np.timedelta64(1, "D")
    s, e = np.datetime64(start, "D"), np.datetime64(end, "D")
    if e < s:
        raise ValueError("end must be >= start")
    hol = [np.datetime64(x, "D") for x in holidays]
    return int(np.busday_count(s + one, e + one, weekmask=weekmask, holidays=hol))


def sessions_between_loop(start: str, end: str, holidays: Sequence[str] = ()) -> int:
    """Independent stdlib transcription of ``sessions_between`` (Monday–Friday, explicit holidays)."""
    import datetime as _dt
    s, e = _dt.date.fromisoformat(str(start)[:10]), _dt.date.fromisoformat(str(end)[:10])
    hol = {_dt.date.fromisoformat(str(x)[:10]) for x in holidays}
    n, day = 0, s
    while day < e:
        day = day + _dt.timedelta(days=1)
        if day.weekday() < 5 and day not in hol:
            n += 1
    return n


def year_fraction(start, end) -> float:
    """ACT/365F year fraction between two dates."""
    days = (np.datetime64(end, "D") - np.datetime64(start, "D")).astype(int)
    return float(days) / DAYS_PER_YEAR


def constant_total_variance(n: int, var_per_session: float) -> float:
    return float(n) * float(var_per_session)


def garch11_path(n: int, omega: float, alpha: float, beta: float, sigma2_next: float) -> np.ndarray:
    """E_t σ²_{t+h} = σ̄² + P^{h−1}(σ²_{t+1} − σ̄²), h = 1..n (GARCH(1,1), P = α + β)."""
    P = alpha + beta
    vbar = omega / (1.0 - P)
    h = np.arange(1, int(n) + 1, dtype=float)
    return vbar + P ** (h - 1.0) * (sigma2_next - vbar)


def garch11_total_variance(n: int, omega: float, alpha: float, beta: float, sigma2_next: float) -> float:
    """Closed-form TV(n) = n σ̄² + (σ²_{t+1} − σ̄²)(1 − Pⁿ)/(1 − P) (reader g07)."""
    P = alpha + beta
    vbar = omega / (1.0 - P)
    return float(n * vbar + (sigma2_next - vbar) * (1.0 - P ** n) / (1.0 - P))


def bridge_sigma(total_variance, T):
    """σ_BS = √(TV / T_cal) (GV-15: price, discount and carry on T_cal)."""
    return _out(np.sqrt(np.asarray(total_variance, dtype=float) / np.asarray(T, dtype=float)),
                total_variance, T)


def bridge_price(S, K, T, r, q, total_variance, right: str = "call"):
    """BSM price at σ_BS = √(TV/T_cal) (``_p5_oracle.bs``)."""
    return P5.bs(S, K, T, r, bridge_sigma(total_variance, T), q, right)


def spec_sigma(total_variance: float, n: int, A: float = SESSIONS_PER_YEAR) -> float:
    """The GV-15 spec bridge σ = √(A/n · TV) (mixed basis when priced with T_cal; documentation)."""
    return math.sqrt(A / n * total_variance)


def vrp(mfiv: float, total_variance: float, tau: float, *, n: int | None = None,
        A: float = SESSIONS_PER_YEAR) -> dict[str, float]:
    """VRP on matched total variance (contract VF13; HP-21): mfiv_total = σ²_MF τ, vrp_total =
    σ²_MF τ − TV, vrp = σ²_MF − TV/τ, forecast_annualized = TV/τ, vrp_vol_points = 100(√σ²_MF − √(TV/τ)).
    With ``n``: the spec mixed-basis VRP σ²_MF − (A/n) TV and its relative error vs ``vrp``."""
    out = {"mfiv_total": mfiv * tau, "vrp_total": mfiv * tau - total_variance,
           "vrp": mfiv - total_variance / tau, "forecast_annualized": total_variance / tau,
           "vrp_vol_points": VOL_POINTS * (math.sqrt(mfiv) - math.sqrt(total_variance / tau))}
    if n is not None:
        out["vrp_spec_mixed"] = mfiv - A / n * total_variance
        out["mixed_basis_error"] = out["vrp_spec_mixed"] / out["vrp"] - 1.0
    return {k: float(v) for k, v in out.items()}


def mfiv_strip(K, C, P, F, T, *, DF) -> float:
    """CBOE discrete strip variance (``_p5_oracle.strip``; K0 = largest strike ≤ F)."""
    return float(P5.strip(K, C, P, F, T, DF=DF)[0])


def mfiv_flat_bs(S: float, r: float, q: float, sigma: float, T: float, K) -> float:
    """Strip variance of a flat-σ BS chain on strikes K (``_p5_oracle.bs_strip``; O(dK²) bias,
    ERRATA VS-14 / HP-20)."""
    return float(P5.bs_strip(np.asarray(K, dtype=float), S, T, r, q, sigma)[0])


def bridge_case(key: str, *, var_per_session: float = 0.18 ** 2 / SESSIONS_PER_YEAR, S: float = 100.0,
                K: float = 100.0, r: float = 0.04, q: float = 0.01, mfiv: float = 0.04,
                A: float = SESSIONS_PER_YEAR) -> dict[str, float]:
    """Every GV-15 / GV-23 / HP-21 number of one ``BRIDGE_CASES`` calendar under a constant per-session
    forecast: n, T_cal, TV, σ_BS, the ratio A·T_cal/n, the spec σ, matched and spec ATM calls, VRP."""
    asof, expiry, hol = BRIDGE_CASES[key]
    n = sessions_between(asof, expiry, hol)
    T = year_fraction(asof, expiry)
    TV = constant_total_variance(n, var_per_session)
    out = {"n": n, "T": T, "TV": TV, "sigma_bs": float(bridge_sigma(TV, T)), "ratio_A_T_over_n": A * T / n,
           "sigma_spec": spec_sigma(TV, n, A), "call_matched": float(bridge_price(S, K, T, r, q, TV)),
           "call_spec": float(P5.bs(S, K, T, r, spec_sigma(TV, n, A), q, "call"))}
    out.update({f"vrp_{k}": v for k, v in vrp(mfiv, TV, T, n=n, A=A).items()})
    return out


# ============================================================================================= #
# Parkinson range proxy (contract §6.1 parkinson_variance; reader g11_misc.py)
# ============================================================================================= #
def parkinson_variance(high, low):
    """(ln H/L)² / (4 ln 2) per session (decimal²)."""
    H, L = np.asarray(high, dtype=float), np.asarray(low, dtype=float)
    return _out(np.log(H / L) ** 2 / FOUR_LN2, high, low)


def brownian_extremes(n_paths: int, n_steps: int, *, rng: np.random.Generator, sigma: float = 1.0,
                      T: float = 1.0) -> dict[str, np.ndarray]:
    """Brownian motion σW on [0, T] from 0 in ``n_steps`` steps with exact Brownian-bridge extremes
    within each step (reader g11_misc.py; per step the draws are normal(M), uniform(M), uniform(M)).

    Returns log-price extremes ``log_high`` / ``log_low`` (start included), ``log_close``, and the
    discretely monitored ``log_high_grid`` / ``log_low_grid``; E[(log_high − log_low)²] = 4 ln 2 σ² T."""
    M, m = int(n_paths), int(n_steps)
    dt = float(T) / m
    v = sigma * sigma * dt
    w = np.zeros(M)
    hi, lo, hi_d, lo_d = np.zeros(M), np.zeros(M), np.zeros(M), np.zeros(M)
    for _ in range(m):
        dw = rng.standard_normal(M) * math.sqrt(dt) * sigma
        a, b = w, w + dw
        u1, u2 = rng.random(M), rng.random(M)
        mx = 0.5 * (a + b + np.sqrt((b - a) ** 2 - 2.0 * v * np.log(u1)))
        mn = 0.5 * (a + b - np.sqrt((b - a) ** 2 - 2.0 * v * np.log(u2)))
        hi = np.maximum(hi, mx)
        lo = np.minimum(lo, mn)
        w = b
        hi_d = np.maximum(hi_d, w)
        lo_d = np.minimum(lo_d, w)
    return {"log_high": hi, "log_low": lo, "log_close": w, "log_high_grid": hi_d, "log_low_grid": lo_d}


# ============================================================================================= #
# GARCH(1,1) / EWMA: simulation, backcast, filters (readers vf_oracle.py, g06_eval.py)
# ============================================================================================= #
def simulate_garch11(omega: float, alpha: float, beta: float, n: int, rng: np.random.Generator, *,
                     burn: int = 500, n_paths: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Reader ``vf_oracle.simulate_garch11``: z = rng.standard_normal(n + burn), σ²[0] = σ̄²,
    ε[t] = √σ²[t] z[t], σ²[t] = ω + α ε²[t−1] + β σ²[t−1]; returns (ε, σ²) after the burn-in.

    ``n_paths`` simulates that many paths at once from one (n_paths, n + burn) draw: row i equals the
    i-th of n_paths consecutive scalar calls with the same generator (identical draws)."""
    tot = int(n) + int(burn)
    vbar = omega / (1.0 - alpha - beta)
    if n_paths is None:
        z = rng.standard_normal(tot)
        s2, eps = np.empty(tot), np.empty(tot)
        s2[0] = vbar
        eps[0] = np.sqrt(s2[0]) * z[0]
        for t in range(1, tot):
            s2[t] = omega + alpha * eps[t - 1] ** 2 + beta * s2[t - 1]
            eps[t] = np.sqrt(s2[t]) * z[t]
        return eps[burn:], s2[burn:]
    Z = rng.standard_normal((int(n_paths), tot))
    S2, E = np.empty_like(Z), np.empty_like(Z)
    S2[:, 0] = vbar
    E[:, 0] = np.sqrt(S2[:, 0]) * Z[:, 0]
    for t in range(1, tot):
        S2[:, t] = omega + alpha * E[:, t - 1] ** 2 + beta * S2[:, t - 1]
        E[:, t] = np.sqrt(S2[:, t]) * Z[:, t]
    return E[:, burn:], S2[:, burn:]


def backcast(eps, *, tau: int = BACKCAST_TAU, lam: float = BACKCAST_LAMBDA) -> float:
    """bc = Σ_{i<τ} w_i ε²_{i+1}, w_i = λ^i / Σ_j λ^j, τ = min(75, n) (``arch`` convention; VF3)."""
    e = _vec(eps, "eps")
    k = min(int(tau), e.size)
    w = lam ** np.arange(k)
    return float(np.sum(e[:k] ** 2 * (w / w.sum())))


def garch11_filter_loop(eps, omega: float, alpha: float, beta: float, *, bc: float | None = None
                        ) -> np.ndarray:
    """Python-loop GARCH(1,1) σ²_1..σ²_n with pre-sample ε² = σ² = bc."""
    e = _vec(eps, "eps")
    bc = backcast(e) if bc is None else float(bc)
    s2 = np.empty(e.size)
    prev_e2, prev_s2 = bc, bc
    for t in range(e.size):
        s2[t] = omega + alpha * prev_e2 + beta * prev_s2
        prev_e2, prev_s2 = e[t] * e[t], s2[t]
    return s2


def garch11_filter(eps, omega: float, alpha: float, beta: float, *, bc: float | None = None) -> np.ndarray:
    """``scipy.signal.lfilter`` GARCH(1,1) σ²_1..σ²_n (reader ``vf_oracle.filter_garch11``)."""
    e = _vec(eps, "eps")
    bc = backcast(e) if bc is None else float(bc)
    e2lag = np.concatenate([[bc], e[:-1] ** 2])
    s2, _ = signal.lfilter([1.0], [1.0, -beta], omega + alpha * e2lag, zi=[beta * bc])
    return s2


def ewma_filter_loop(eps, lam: float = 0.94, *, bc: float | None = None) -> np.ndarray:
    """Python-loop EWMA: σ²_1 = bc, σ²_t = λ σ²_{t−1} + (1 − λ) ε²_{t−1}."""
    e = _vec(eps, "eps")
    bc = backcast(e) if bc is None else float(bc)
    s2 = np.empty(e.size)
    s2[0] = bc
    for t in range(1, e.size):
        s2[t] = lam * s2[t - 1] + (1.0 - lam) * e[t - 1] * e[t - 1]
    return s2


def ewma_filter(eps, lam: float = 0.94, *, bc: float | None = None) -> np.ndarray:
    """EWMA as GARCH(1,1) with ω = 0, α = 1 − λ, β = λ (reader ``vf_oracle.filter_ewma``)."""
    return garch11_filter(eps, 0.0, 1.0 - lam, lam, bc=bc)


def rolling_origins(n: int, horizon: int, *, window: int, first_origin: int | None = None,
                    step: int = 1) -> np.ndarray:
    """Origins t = first_origin (default W − 1), every ``step``, while t + horizon ≤ n − 1."""
    t0 = int(window) - 1 if first_origin is None else int(first_origin)
    if t0 < int(window) - 1:
        raise ValueError("first_origin must be >= window - 1")
    return np.arange(t0, int(n) - int(horizon), int(step), dtype=np.int64)


def rolling_eval(returns, *, horizons: Sequence[int] = (1,), window: int = 1000,
                 garch: tuple[float, float, float] = (1e-6, 0.08, 0.90), ewma_lam: float = 0.94,
                 first_origin: int | None = None, step: int = 1, origins: str = "shared",
                 proxy=None) -> dict[str, Any]:
    """Rolling-origin evaluation of the fixed-parameter GARCH(1,1) forecast (model ``"garch"``) and
    EWMA(λ) (model ``"ewma"``) on total variance (reader g06_eval.py, rolling-origin sanity).

    At origin t the window is r[t − W + 1 .. t] (backcast from its own first min(75, W) values); GARCH
    σ²_{t+1} = ω + α r_t² + β σ²_t and TV(H) = H σ̄² + (σ²_{t+1} − σ̄²)(1 − P^H)/(1 − P); EWMA σ²_{t+1} =
    λ σ²_t + (1 − λ) r_t² and TV(H) = H σ²_{t+1}. Target TV(t, H) = Σ_{s=t+1}^{t+H} proxy_s (default
    proxy r²). ``origins="shared"``: one origin set for every H (t + max H ≤ n − 1, the volforecast
    evaluator); ``"per_horizon"``: t + H ≤ n − 1 per H (the reader).

    Returns ``origins`` {H: (m,)}, ``sigma2_next`` {model: {H: (m,)}}, ``forecast_tv`` {model: {H: (m,)}},
    ``target_tv`` {H: (m,)}, ``loss`` {model: {H: {"patton", "normalized", "mse"}}} and ``dm`` {H: DM of
    the Patton losses, garch − ewma, contract default (uniform, HLN, t)}."""
    r = _vec(returns, "returns")
    n = r.size
    W = int(window)
    hs = tuple(int(h) for h in horizons)
    if min(hs) < 1:
        raise ValueError("horizons must be >= 1")
    if origins not in ("shared", "per_horizon"):
        raise ValueError("origins must be 'shared' or 'per_horizon'")
    px = r * r if proxy is None else _vec(proxy, "proxy")
    if px.size != n:
        raise ValueError("proxy must align with returns")
    om, al, be = (float(v) for v in garch)
    P = al + be
    vbar = om / (1.0 - P)
    org = {h: rolling_origins(n, max(hs) if origins == "shared" else h, window=W,
                              first_origin=first_origin, step=step) for h in hs}
    every = np.unique(np.concatenate(list(org.values())))
    nxt_g, nxt_e = {}, {}
    for t in every:
        win = r[t - W + 1: t + 1]
        sg = garch11_filter(win, om, al, be)
        nxt_g[int(t)] = om + al * win[-1] ** 2 + be * sg[-1]
        se = ewma_filter(win, ewma_lam)
        nxt_e[int(t)] = ewma_lam * se[-1] + (1.0 - ewma_lam) * win[-1] ** 2
    out: dict[str, Any] = {"origins": {}, "sigma2_next": {"garch": {}, "ewma": {}},
                           "forecast_tv": {"garch": {}, "ewma": {}}, "target_tv": {},
                           "loss": {"garch": {}, "ewma": {}}, "dm": {}}
    for h in hs:
        o = org[h]
        sg_ = np.array([nxt_g[int(t)] for t in o])
        se_ = np.array([nxt_e[int(t)] for t in o])
        fc = {"garch": h * vbar + (sg_ - vbar) * (1.0 - P ** h) / (1.0 - P), "ewma": h * se_}
        tgt = np.array([np.sum(px[t + 1: t + 1 + h]) for t in o])
        out["origins"][h] = o
        out["target_tv"][h] = tgt
        out["sigma2_next"]["garch"][h], out["sigma2_next"]["ewma"][h] = sg_, se_
        for m in ("garch", "ewma"):
            out["forecast_tv"][m][h] = fc[m]
            out["loss"][m][h] = {"patton": qlike_patton(tgt, fc[m]),
                                 "normalized": qlike_normalized(tgt, fc[m]), "mse": mse(tgt, fc[m])}
        out["dm"][h] = diebold_mariano(out["loss"]["garch"][h]["patton"],
                                       out["loss"]["ewma"][h]["patton"], h=h)
    return out


# ============================================================================================= #
# Monte Carlo size designs (readers g06_eval.py, g06b_mz.py; ERRATA GV-25, GV-26)
# ============================================================================================= #
def ma_differential(rng: np.random.Generator, n: int, q: int = 4) -> np.ndarray:
    """MA(q) loss differential as from (q + 1)-step overlapping forecasts: e = rng.standard_normal(n + q),
    d = convolve(e, ones(q + 1)/√(q + 1), "valid")[:n] (unit variance)."""
    e = rng.standard_normal(int(n) + int(q))
    return np.convolve(e, np.ones(q + 1) / math.sqrt(q + 1.0), mode="valid")[: int(n)]


def dm_size_mc(cases: Sequence[tuple[str, int, bool, int | None]], *, R: int, n: int,
               rng: np.random.Generator, draw_iid: bool) -> dict[tuple, float]:
    """Rejection rate at 5% of DM under equal accuracy, replaying the readers' designs draw for draw.

    Per replication: d_MA = ``ma_differential(rng, n)`` and, when ``draw_iid`` (g06_eval.py), an iid
    d_1 = rng.standard_normal(n) next. Each case (kernel, h, hln, lags) tests d_1 when h = 1 else d_MA
    against zero losses, with p from t_{n−1} when hln else N(0, 1), and **no** fallback (a NaN statistic
    is not a rejection), as in the readers' scripts. The statistics use ``dm_stat_reported`` (the same
    arithmetic as ``diebold_mariano``) and the p-values are evaluated once, vectorized. Returns
    case → rejection rate."""
    n = int(n)
    stat = {c: np.empty(int(R)) for c in cases}
    for i in range(int(R)):
        dd = ma_differential(rng, n)
        d1 = rng.standard_normal(n) if draw_iid else None
        for c in cases:
            kernel, h, hln, lags = c
            x = d1 if (h == 1 and d1 is not None) else dd
            stat[c][i] = dm_stat_reported(x, h=h, kernel=kernel, hln=hln, lags=lags)
    out = {}
    for c in cases:
        a = np.abs(stat[c])
        p = 2.0 * (stats.t.sf(a, n - 1) if c[2] else stats.norm.sf(a))
        out[c] = int(np.count_nonzero(p < 0.05)) / R                       # NaN p is not a rejection
    return out


def dm_stat_reported(d, *, h: int, kernel: str, hln: bool, lags: int | None = None) -> float:
    """The DM statistic ``diebold_mariano(d, 0, ...)`` reports (HLN-scaled when ``hln``), without
    validation, fallback or p-value (NaN when the long-run variance is ≤ 0); bit-for-bit the same
    arithmetic as ``autocov`` / ``long_run_variance`` / ``diebold_mariano`` (Monte Carlo inner loop)."""
    n = d.size
    z = d - d.mean()
    L = min(h - 1 if lags is None else int(lags), n - 1)
    v = float(np.dot(z, z) / n)
    for k in range(1, L + 1):
        w = 1.0 if kernel == "uniform" else 1.0 - k / (L + 1.0)
        v += 2.0 * w * float(np.dot(z[k:], z[: n - k]) / n)
    if not v > 0.0:
        return math.nan
    s = float(d.mean()) / math.sqrt(v / n)
    return s * hln_factor(n, h) if hln else s


def mz_size_mc(n: int, *, R: int, rng: np.random.Generator,
               garch: tuple[float, float, float] = (1e-6, 0.08, 0.90)) -> dict[str, float]:
    """Wald size at 5% of MZ (levels and GLS) with the true GARCH(1,1) variance as forecast and ε² as
    proxy (reader g06b_mz.py, NW94 lags); simulation draws as R consecutive ``simulate_garch11`` calls.
    Returns size_ols, size_gls, mean_b_ols, mean_b_gls, median_b_ols, lags."""
    om, al, be = garch
    E, S2 = simulate_garch11(om, al, be, n, rng, n_paths=R)
    L = nw_lags(n)
    rej_o = rej_g = 0
    bo, bg = [], []
    for i in range(int(R)):
        mo = mincer_zarnowitz(E[i] ** 2, S2[i], form="ols", lags=L)
        mg = mincer_zarnowitz(E[i] ** 2, S2[i], form="gls", lags=L)
        rej_o += mo["pvalue"] < 0.05
        rej_g += mg["pvalue"] < 0.05
        bo.append(mo["b"])
        bg.append(mg["b"])
    return {"size_ols": rej_o / R, "size_gls": rej_g / R, "mean_b_ols": float(np.mean(bo)),
            "mean_b_gls": float(np.mean(bg)), "median_b_ols": float(np.median(bo)), "lags": L}


# ============================================================================================= #
# horse race (contract §1.4 Revision 2, §8.2 backtest wiring; reader roughvol/g5_horse_race.py)
# ============================================================================================= #
def levinson_durbin(r, p: int) -> dict[str, Any]:
    """Own Levinson-Durbin recursion on autocovariances r_0..r_p: AR coefficients φ_1..φ_p, final
    prediction-error variance and the reflection coefficients."""
    r = np.asarray(r, dtype=float)
    p = int(p)
    if p < 1 or r.size < p + 1 or not r[0] > 0.0:
        raise ValueError("need p >= 1, len(r) >= p + 1 and r[0] > 0")
    phi = np.zeros(0)
    err = float(r[0])
    refl = []
    for k in range(1, p + 1):
        acc = r[k] - float(np.dot(phi, r[k - 1:0:-1])) if k > 1 else r[1]
        kappa = acc / err
        phi = np.concatenate([phi - kappa * phi[::-1], [kappa]])
        err *= 1.0 - kappa * kappa
        refl.append(kappa)
    return {"phi": phi, "sigma2": err, "reflection": np.array(refl)}


def yule_walker(window, p: int) -> dict[str, Any]:
    """Yule-Walker AR(p) on the demeaned window with biased autocovariances r_j = Σ z_t z_{t+j} / n."""
    w = _vec(window, "window")
    mu = float(w.mean())
    z = w - mu
    n = z.size
    r = np.array([np.dot(z[: n - j], z[j:]) for j in range(int(p) + 1)]) / n
    ld = levinson_durbin(r, p)
    return {"mu": mu, "phi": ld["phi"], "sigma2": ld["sigma2"], "reflection": ld["reflection"], "r": r}


def ar_iterated_path(z_hist, phi, horizon: int) -> np.ndarray:
    """Iterated AR forecasts of the demeaned series: ẑ_{t+j}, j = 1..horizon, from the chronological
    history ``z_hist`` (last = origin) — reader ``rolling_yw``."""
    phi = np.asarray(phi, dtype=float)
    p = phi.size
    hist = list(np.asarray(z_hist, dtype=float)[-p:][::-1])  # most recent first
    out = []
    for _ in range(int(horizon)):
        nxt = float(np.dot(phi, hist[:p]))
        hist.insert(0, nxt)
        out.append(nxt)
    return np.array(out)


def ar_design(y, p: int) -> np.ndarray:
    """F_s = [1, y_s, y_{s−1}, …, y_{s−p+1}] (p lags including today, ERRATA RV-06); NaN before s = p − 1."""
    y = _vec(y, "y")
    N = y.size
    F = np.full((N, int(p) + 1), np.nan)
    F[:, 0] = 1.0
    for i in range(int(p)):
        F[i:, i + 1] = y[: N - i]
    return F


_HAR = {"paper": ((6, 5.0), (21, 20.0)), "paper_means": ((6, 6.0), (21, 21.0)),
        "corsi": ((5, 5.0), (22, 22.0))}


def har_regressors(y, convention: str = "paper") -> np.ndarray:
    """HAR design rows [1, y_s, Σ_{i<n5} y_{s−i} / d5, Σ_{i<n20} y_{s−i} / d20]; NaN where a window is
    incomplete. ``"paper"``: spec-literal (n5, d5) = (6, 5), (n20, d20) = (21, 20) (contract RF8);
    ``"paper_means"``: the 6- / 21-term means (identical forecasts, ERRATA RV-21); ``"corsi"``: 5 / 22."""
    if convention not in _HAR:
        raise ValueError(f"convention must be one of {tuple(_HAR)}")
    y = _vec(y, "y")
    N = y.size
    (n5, d5), (n20, d20) = _HAR[convention]
    F = np.full((N, 4), np.nan)
    F[:, 0] = 1.0
    F[:, 1] = y
    win = np.lib.stride_tricks.sliding_window_view
    if N >= n5:
        F[n5 - 1:, 2] = win(y, n5).sum(axis=1) / d5
    if N >= n20:
        F[n20 - 1:, 3] = win(y, n20).sum(axis=1) / d20
    return F


def _har_lag_need(convention: str) -> int:
    return _HAR[convention][1][0] - 1


def kernel_weights(H: float, delta: int, K: int = 1000) -> np.ndarray:
    """Raw left-bucket RFSV kernel masses w_k = Wc(k/Δ) − Wc((k+1)/Δ), k = 0..K−1, with the complement
    Wc(x) = I_{1/(1+x)}(½ + H, ½ − H) (reader ``rvlib.kernel_left`` before normalization; contract RF5).
    Σ_{k<K} w_k = W(K/Δ) = 1 − Wc(K/Δ)."""
    if not 0.0 < H < 0.5:
        raise ValueError("H must be in (0, 1/2)")
    k = np.arange(int(K), dtype=float)
    Wc = lambda x: special.betainc(0.5 + H, 0.5 - H, 1.0 / (1.0 + x))  # noqa: E731
    return Wc(k / delta) - Wc((k + 1.0) / delta)


def kernel_retained_mass(H: float, delta: int, K: int = 1000) -> float:
    """W(K/Δ) = I_{x/(1+x)}(½ − H, ½ + H), x = K/Δ (the other incomplete-beta route)."""
    x = K / float(delta)
    return float(special.betainc(0.5 - H, 0.5 + H, x / (1.0 + x)))


def rfsv_log_forecasts(s, H: float, delta: int, *, K: int = 1000, method: str = "convolve") -> np.ndarray:
    """RFSV kernel forecast of s_{t+Δ} at every origin t (aligned to t): Σ_{k<K_t} w_k s_{t−k} /
    Σ_{k<K_t} w_k, K_t = min(t + 1, K) (expanding history truncated at K; short-history prefix
    renormalization). ``method="convolve"`` (reader ``rfsv_pred``) or ``"dot"`` (explicit per-origin sum)."""
    s = _vec(s, "s")
    w = kernel_weights(H, delta, K)
    N = s.size
    if method == "convolve":
        conv = np.convolve(s, w)[:N]
        cw = np.cumsum(w)
        return conv / cw[np.minimum(np.arange(N), K - 1)]
    if method == "dot":
        out = np.empty(N)
        for t in range(N):
            ku = min(t + 1, K)
            out[t] = float(np.dot(w[:ku], s[t::-1][:ku]) / np.sum(w[:ku]))
        return out
    raise ValueError("method must be 'convolve' or 'dot'")


def ar_yw_forecasts(y, p: int, horizons: Sequence[int], origins, *, window: int = 500
                    ) -> dict[int, np.ndarray]:
    """Iterated Yule-Walker AR(p) forecasts of y_{t+Δ}, refitted at every origin t on y[t − W + 1 .. t]
    (reader ``rolling_yw``): {Δ: (m,) aligned to ``origins``}."""
    y = _vec(y, "y")
    W = int(window)
    hmax = max(int(h) for h in horizons)
    o = np.asarray(origins, dtype=np.int64)
    paths = np.empty((o.size, hmax))
    for i, t in enumerate(o):
        if t - W + 1 < 0:
            raise ValueError("origin before window - 1")
        yw = yule_walker(y[t - W + 1: t + 1], p)
        z = y[t - W + 1: t + 1] - yw["mu"]
        paths[i] = yw["mu"] + ar_iterated_path(z, yw["phi"], hmax)
    return {int(h): paths[:, int(h) - 1].copy() for h in horizons}


def direct_ols_forecasts(y, F, delta: int, origins, *, window: int = 500, lag_need: int) -> np.ndarray:
    """Direct OLS forecasts: at origin t regress y_{s+Δ} on F_s for s ∈ [t − W + 1 + lag_need, t − Δ]
    (``np.linalg.lstsq``) and forecast F_t b (reader ``rolling_direct``): (m,) aligned to ``origins``."""
    y = _vec(y, "y")
    F = np.asarray(F, dtype=float)
    W, D = int(window), int(delta)
    o = np.asarray(origins, dtype=np.int64)
    out = np.empty(o.size)
    for i, t in enumerate(o):
        lo, hi = t - W + 1 + int(lag_need), t - D
        if lo < 0 or hi < lo:
            raise ValueError("window too short for the regression")
        b = np.linalg.lstsq(F[lo: hi + 1], y[lo + D: hi + D + 1], rcond=None)[0]
        out[i] = F[t] @ b
    return out


def p_ratio(y, forecasts, origins, delta: int, *, ybar: str = "whole_sample") -> float:
    """P = Σ (y_{t+Δ} − ŷ_t)² / Σ (y_{t+Δ} − ȳ)² over ``origins``; ȳ = mean of the whole y (paper;
    an evaluation normalizer) or the expanding mean of y[0..t] (``"expanding"``)."""
    y = _vec(y, "y")
    o = np.asarray(origins, dtype=np.int64)
    tgt = y[o + int(delta)]
    e = tgt - np.asarray(forecasts, dtype=float)
    if ybar == "whole_sample":
        yb = y.mean()
    elif ybar == "expanding":
        yb = (np.cumsum(y) / np.arange(1, y.size + 1))[o]
    else:
        raise ValueError("ybar must be 'whole_sample' or 'expanding'")
    return float(np.sum(e * e) / np.sum((tgt - yb) ** 2))


def _model_forecasts(y, model: str, horizons, org, *, window, H, K) -> dict[int, np.ndarray]:
    if model == "rfsv":
        if H is None:
            raise ValueError("H is required for model 'rfsv'")
        return {h: rfsv_log_forecasts(y, H, h, K=K)[org[h]] for h in horizons}
    if model.startswith("har"):
        conv = {"har": "paper", "har-paper_means": "paper_means", "har-corsi": "corsi"}.get(model)
        if conv is None:
            raise ValueError(f"unknown model {model!r}")
        F = har_regressors(y, conv)
        return {h: direct_ols_forecasts(y, F, h, org[h], window=window, lag_need=_har_lag_need(conv))
                for h in horizons}
    if model.startswith("ar"):
        body, _, kind = model[2:].partition("-")
        p = int(body)
        if kind == "ols":
            F = ar_design(y, p)
            return {h: direct_ols_forecasts(y, F, h, org[h], window=window, lag_need=p - 1)
                    for h in horizons}
        if kind:
            raise ValueError(f"unknown model {model!r}")
        if len({tuple(org[h]) for h in horizons}) == 1:
            return ar_yw_forecasts(y, p, horizons, org[horizons[0]], window=window)
        return {h: ar_yw_forecasts(y, p, (h,), org[h], window=window)[h] for h in horizons}
    raise ValueError(f"unknown model {model!r}")


def horse_race_P(log_rv, *, horizons: Sequence[int] = (1, 5, 20), window: int = 500,
                 H: float | None = None, K: int = 1000,
                 models: Sequence[str] = ("rfsv", "ar5", "ar10", "har"), ybar: str = "whole_sample",
                 origins: str = "shared", first_origin: int | None = None, step: int = 1
                 ) -> dict[str, Any]:
    """Independent per-origin horse race on the point log-RV target (contract §8.2 backtest wiring).

    Models: ``"rfsv"`` (fixed H, expanding history truncated at K), ``"ar{p}"`` (iterated Yule-Walker
    on the W-window, refitted at every origin), ``"ar{p}-ols"`` (direct OLS, p lags), ``"har"``
    (spec-literal regressors, direct OLS), ``"har-paper_means"`` and ``"har-corsi"``. Origins from
    ``first_origin`` (default W − 1) every ``step``: ``"shared"`` (t + max Δ ≤ N − 1 for every Δ) or
    ``"per_horizon"`` (t + Δ ≤ N − 1; the reader's g5 protocol).

    Returns ``P`` {(model, Δ): float}, ``n_origins`` {(model, Δ): int}, ``origins`` {Δ: (m,)},
    ``forecasts`` {(model, Δ): (m,)}, ``targets`` {Δ: (m,)}."""
    y = _vec(log_rv, "log_rv")
    N = y.size
    hs = tuple(int(h) for h in horizons)
    if origins not in ("shared", "per_horizon"):
        raise ValueError("origins must be 'shared' or 'per_horizon'")
    org = {h: rolling_origins(N, max(hs) if origins == "shared" else h, window=window,
                              first_origin=first_origin, step=step) for h in hs}
    out: dict[str, Any] = {"P": {}, "n_origins": {}, "origins": org, "forecasts": {},
                           "targets": {h: y[org[h] + h] for h in hs}}
    for m in models:
        fc = _model_forecasts(y, m, hs, org, window=int(window), H=H, K=int(K))
        for h in hs:
            out["forecasts"][(m, h)] = fc[h]
            out["P"][(m, h)] = p_ratio(y, fc[h], org[h], h, ybar=ybar)
            out["n_origins"][(m, h)] = int(org[h].size)
    return out


def horse_race_fixture(N: int = 700, *, seed: int = 20261124) -> np.ndarray:
    """The seeded log-RV fixture of the HORSE-RACE golden: s_t = ln 1e-4 + x_t + 0.3 η_t with a
    persistent AR(1) x_t = 0.97 x_{t−1} + 0.25 e_t (x_0 = 0.25 e_0 / √(1 − 0.97²)) and measurement noise η;
    (e, η) = ``default_rng(seed).standard_normal((2, N))``."""
    z = np.random.default_rng(int(seed)).standard_normal((2, int(N)))
    x = np.empty(int(N))
    x[0] = 0.25 * z[0, 0] / math.sqrt(1.0 - 0.97 ** 2)
    for t in range(1, int(N)):
        x[t] = 0.97 * x[t - 1] + 0.25 * z[0, t]
    return math.log(1e-4) + x + 0.3 * z[1]


# ============================================================================================= #
# goldens (contract Appendix A; values computed once with this module at full precision)
# ============================================================================================= #
class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision
    results computed once with this module; MC replays are exact re-runs of the readers' seeded designs,
    Measured entries are documentation), provenance ``label``, ``errata`` ids, contract section
    ``where``, and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _deep_ro(setup)
        self.values = _deep_ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


def _deep_ro(d: Mapping[Any, Any]) -> Mapping[Any, Any]:
    return MappingProxyType({k: _deep_ro(v) if isinstance(v, Mapping) else v for k, v in d.items()})


_QL_P = (1.0e-4, 2.0e-4, 0.5e-4, 3.0e-4)
_QL_F1 = (1.2e-4, 1.5e-4, 0.8e-4, 2.0e-4)
_QL_F2 = (0.9e-4, 2.5e-4, 0.4e-4, 2.6e-4)
_MZ_FC = (1.0e-4, 1.2e-4, 0.8e-4, 1.5e-4, 1.1e-4, 0.9e-4, 1.3e-4, 1.0e-4, 1.4e-4, 0.7e-4)
_MZ_PX = (0.8e-4, 1.6e-4, 0.5e-4, 2.1e-4, 0.9e-4, 1.2e-4, 1.1e-4, 0.6e-4, 1.9e-4, 0.4e-4)
_HR_MODELS = ("rfsv", "ar5", "ar10", "ar5-ols", "har", "har-corsi")

_G = [
    Golden("G-QLIKE", {
        "proxy": _QL_P, "f1": _QL_F1, "f2": _QL_F2, "zero_proxy": (0.0, 1e-4),
    }, {
        "normalized_mean_f1": 0.0627111680366029, "normalized_mean_f2": 0.016623976414691332,
        "patton_mean_f1": -7.872976131772553, "patton_mean_f2": -7.9190633233944645,
        "mse_mean_f1": 3.449999999999999e-09, "mse_mean_f2": 1.075e-09,
        "patton_zero_proxy": -9.210340371976182,
        "differential_max_abs_measured": 8.9e-16,
    }, "Derived (arch-checked normalized mean)", ("GV-24",), "§6.3",
        "QLIKE(x, x) normalized = 0; proxy 0 -> normalized NaN (mathematically +inf), Patton = ln f; the "
        "differential max |.| is the reader's measurement with x - ln x - 1 (rounding; this module's "
        "d - log1p(d) form gives 2.5e-16)"),
    Golden("G-MZ", {"forecast": _MZ_FC, "proxy": _MZ_PX, "lags": (0, 2), "forms": ("ols", "gls")}, {
        ("ols", 0): {"a": -0.0001057471264367824, "b": 1.9885057471264476,
                     "se": (2.960357708888776e-05, 0.26810058475823584), "wald": 13.612553011258274,
                     "pvalue": 0.0011068064243533195},
        ("ols", 2): {"a": -0.0001057471264367824, "b": 1.9885057471264476,
                     "se": (2.7838120914008027e-05, 0.27354743277572907), "wald": 14.89796106304639,
                     "pvalue": 0.0005820346758419715},
        ("gls", 0): {"a": -9.224078658463363e-05, "b": 1.8615594152522805,
                     "se": (2.2675282751074225e-05, 0.23361308523206173), "wald": 16.7132212981655,
                     "pvalue": 0.00023483893798207324},
        ("gls", 2): {"a": -9.224078658463363e-05, "b": 1.8615594152522805,
                     "se": (2.6191015781480242e-05, 0.26619420373948854), "wald": 14.180062749067684,
                     "pvalue": 0.0008333712185630231},
        "default_lags": 2,
    }, "Derived (arch-checked MZ a / b)", ("GV-26",), "§6.3",
        "Bartlett HAC, no small-sample factor; default lags max(NW94(10), h - 1) = 2; Wald of (a, b) = "
        "(0, 1) against chi2_2; 'gls' is h/f on [1/f, 1]"),
    Golden("G-DM", {
        "L1": "1 + 0.3 sin(1.7 t) + 0.05 t, t = 1..12", "L2": "1 + 0.25 cos(1.1 t), t = 1..12",
        "fallback_series": "dm_fallback_series(12): d_t = 0.1 + (-1)^t vs zero losses, h = 2",
    }, {
        (1, "uniform"): {"lrv": 0.08361618375536299, "stat": 4.075700367858303,
                         "stat_hln": 3.9021860152800185, "p_t": 0.0024672793631826413,
                         "p_normal": 4.5876060173514025e-05},
        (1, "bartlett"): {"lrv": 0.08361618375536299, "stat": 4.075700367858303,
                          "stat_hln": 3.9021860152800185, "p_t": 0.0024672793631826413,
                          "p_normal": 4.5876060173514025e-05},
        (2, "uniform"): {"lrv": 0.11760153244442231, "stat": 3.4366945115649368,
                         "stat_hln": 3.0036963434892523, "p_t": 0.012000299098452976,
                         "p_normal": 0.0005888593606736774},
        (2, "bartlett"): {"lrv": 0.10060885809989266, "stat": 3.715603043240085,
                          "stat_hln": 3.2474644566984527, "p_t": 0.007770168300427073,
                          "p_normal": 0.00020271962889927963},
        (3, "uniform"): {"lrv": 0.03247287211536572, "stat": 6.540140356609978,
                         "stat_hln": 5.170434936018348, "p_t": 0.0003082942916496721,
                         "p_normal": 6.146112499903066e-11},
        (3, "bartlett"): {"lrv": 0.07789686277171702, "stat": 4.2226728529760065,
                          "stat_hln": 3.3383160072913753, "p_t": 0.006613068101717753,
                          "p_normal": 2.4142211819001118e-05},
        "fallback": {"uniform_lrv": -0.8333333333333333, "lags": 2, "lrv": 0.33333333333333337,
                     "stat": 0.6000000000000002, "stat_hln": 0.5244044240850759, "p_t": 0.6104018169604947},
    }, "Derived (arch-checked DM_HLN h 1)", ("GV-25",), "§6.3",
        "lag h - 1; autocovariances / n on the demeaned differential; p_t from t_{n-1} on the HLN "
        "statistic, p_normal from N(0, 1) on the raw statistic; the fallback row is the flagged Bartlett "
        "lag max(h - 1, NW94(12) = 2)"),
    Golden("G-DMSIZE", {
        "design": "MA(4) differential ma_differential(rng, 200) vs zero losses; R 4000; no fallback",
        "g06": "rng default_rng([2026, 61]); per replication d_MA then iid d_1 (draw_iid=True); cases "
               "(kernel, h, hln): h = 1 tests d_1",
        "g06b": "rng default_rng([2026, 65]); Bartlett + HLN h 5 at L 4, 8, 12 run in that order "
                "(draw_iid=False), 4000 replications each",
        "se_nominal": math.sqrt(0.05 * 0.95 / 4000),
    }, {
        "g06": {("uniform", 1, True): 0.05425, ("uniform", 5, True): 0.055,
                ("bartlett", 5, True): 0.10675, ("uniform", 5, False): 0.06425},
        "g06b_bartlett_hln_h5": {4: 0.108, 8: 0.09625, 12: 0.0815},
    }, "MC (GV-25; exact replay of the readers' seeded designs)", ("GV-25",), "§0.4, §6.3",
        "rejection rates at 5% (se .0034); ERRATA GV-25 prints 0.1067 (g06) and 0.1080 (g06b) for "
        "Bartlett + HLN at L 4"),
    Golden("G-MZSIZE", {
        "design": "true GARCH(1,1) (1e-6, .08, .90) variance as forecast, eps^2 proxy, NW94 lags, R 400; "
                  "rng default_rng([2026, 64, n]) per n; simulate_garch11 burn 500",
        "n": (2000, 10000), "se_nominal": math.sqrt(0.05 * 0.95 / 400),
    }, {
        2000: {"size_ols": 0.165, "size_gls": 0.075, "mean_b_ols": 0.9032895800684014,
               "mean_b_gls": 0.9718595129662869, "median_b_ols": 0.9118645173071882, "lags": 7},
        10000: {"size_ols": 0.1275, "size_gls": 0.0525, "mean_b_ols": 0.9641749995522401,
                "mean_b_gls": 0.9952411435326514, "median_b_ols": 0.9630704808574762, "lags": 11},
    }, "MC (GV-26; exact replay of reader g06b_mz.py)", ("GV-26",), "§0.4, §6.3",
        "ERRATA GV-26 prints levels 0.165 / 0.128 and GLS 0.075 / 0.052 (3 dp)"),
    Golden("G-PARK", {
        "design": "brownian_extremes(200_000, 200, rng=default_rng([2026, 11])), sigma 1, T 1",
        "nonslow_paths": 20_000,
    }, {
        "four_ln2": 2.772588722239781, "mean_range2": 2.7741979686496667,
        "se_range2": 0.0039615260653792185, "discrete_bias": -0.08936447228660516,
    }, "MC (reader g11_misc.py replay)", (), "§6.3",
        "E[(ln H/L)^2] = 4 ln 2 sigma^2 T; the 200-point grid maximum is biased low by 8.94%"),
    Golden("G-ROLL", {
        "data": "simulate_garch11(1e-6, .08, .90, 3000, default_rng([2026, 63])) (burn 500)",
        "window": 1000, "horizons": (1, 5), "garch": (1e-6, 0.08, 0.90), "ewma_lam": 0.94,
        "loss": "Patton QLIKE on total variance", "dm": "garch - ewma",
    }, {
        ("per_horizon", 1): {"n_origins": 2000, "mean_patton_garch": -9.103160549196375,
                             "mean_patton_ewma": -9.08721430076292, "dm_uniform_hln": -2.923743672204017,
                             "p_uniform": 0.003497393540059857},
        ("per_horizon", 5): {"n_origins": 1996, "mean_patton_garch": -7.474194901411662,
                             "mean_patton_ewma": -7.454756589531394, "dm_uniform_hln": -2.4621624021823614,
                             "p_uniform": 0.01389421222099266, "dm_bartlett_hln": -2.9661786634850884,
                             "p_bartlett": 0.003051071993785736},
        ("shared", 1): {"n_origins": 1996, "mean_patton_garch": -9.10286997746116,
                        "mean_patton_ewma": -9.08697649203579, "dm_uniform_hln": -2.90829641398981,
                        "p_uniform": 0.003674209361598587},
        ("shared", 5): {"n_origins": 1996, "mean_patton_garch": -7.474194901411662,
                        "mean_patton_ewma": -7.454756589531394, "dm_uniform_hln": -2.4621624021823614,
                        "p_uniform": 0.01389421222099266, "dm_bartlett_hln": -2.9661786634850884,
                        "p_bartlett": 0.003051071993785736},
    }, "Measured (reader data; sign asserted)", ("GV-25",), "§6.3",
        "the reader's protocol is per_horizon with Bartlett at H 5 (-2.966); the contract evaluator "
        "shares origins (t + 5 <= n - 1) and defaults to the uniform kernel (-2.462, p .0139)"),
    Golden("G-BRIDGE", {
        "cases": BRIDGE_CASES, "var_per_session": "0.18**2 / 252", "A": SESSIONS_PER_YEAR,
        "atm_call": {"S": 100.0, "K": 100.0, "r": 0.04, "q": 0.01},
        "garch": {"omega": 1e-6, "alpha": 0.08, "beta": 0.90, "sigma2_next": "2 * omega / (1 - alpha - beta)",
                  "points": ((21, "30/365"), (63, "91/365"), (252, "1"))},
    }, {
        "n22": {"n": 22, "T": 0.0821917808219178, "sigma_bs": 0.18551087761715138,
                "ratio_A_T_over_n": 0.9414694894146948, "call_matched": 2.24245308229429,
                "call_spec": 2.179643983579311},
        "n21_thanksgiving": {"n": 21, "T": 0.0821917808219178, "sigma_bs": 0.1812456896039186,
                             "ratio_A_T_over_n": 0.9863013698630135, "call_matched": 2.1938412189750665,
                             "call_spec": 2.179643983579311},
        "fri_mon": {"n": 1, "T": 0.00821917808219178, "sigma_bs": 0.1250714081749188,
                    "ratio_A_T_over_n": 2.0712328767123287, "call_matched": 0.464695828873964,
                    "call_spec": 0.6632832079081012},
        "wed_fri_thanksgiving": {"n": 1, "T": 0.005479452054794521, "sigma_bs": 0.15318056571995586,
                                 "ratio_A_T_over_n": 1.3808219178082193, "call_matched": 0.46055922259712645,
                                 "call_spec": 0.5397403426257839},
        "thu_fri": {"n": 1, "T": 0.0027397260273972603, "sigma_bs": 0.21663003353314478,
                    "ratio_A_T_over_n": 0.6904109589041096, "call_matched": 0.4564458117369483,
                    "call_spec": 0.3799651554055572},
        "one_year": {"n": 251, "T": 1.0, "sigma_bs": 0.1796425021297259,
                     "ratio_A_T_over_n": 1.00398406374502, "call_matched": 8.54102132507522,
                     "call_spec": 8.554683721719968},
        ("garch", 21): {"T": 0.0821917808219178, "TV": 0.0019143604692000167, "sigma_bs": 0.15261515556654326},
        ("garch", 63): {"T": 0.2493150684931507, "TV": 0.004949863406308289, "sigma_bs": 0.1409036824522311},
        ("garch", 252): {"T": 1.0, "TV": 0.015084621602469987, "sigma_bs": 0.12281946752233534},
        "long_run_sqrt_A_vbar": 0.1122497216032182, "one_year_session_vol": 0.11202678251204035,
    }, "Corrected (GV-15, GV-23, HP-21; arch-checked sessions 21 / 1)", ("GV-15", "GV-23"), "§0.4, §6.3",
        "sigma_BS = sqrt(TV / T_cal); 'spec' is the GV-15 mixed basis sqrt(A/n TV) priced on T_cal; the "
        "one-year session vol sqrt(sigma_bar^2 n / T_cal) at n 251 vs sqrt(A sigma_bar^2) is the GV-23 "
        "long-run gap (-0.20%)"),
    Golden("G-VRP", {
        "mfiv": 0.04, "var_per_session": "0.18**2 / 252", "cases": ("n21_thanksgiving", "n22", "fri_mon"),
    }, {
        "n21_thanksgiving": {"mfiv_total": 0.003287671232876712, "vrp_total": 0.000587671232876712,
                             "vrp": 0.007149999999999997, "forecast_annualized": 0.032850000000000004,
                             "vrp_vol_points": 1.8754310396081415, "vrp_spec_mixed": 0.007600000000000003,
                             "mixed_basis_error": 0.0629370629370638},
        "n22": {"mfiv_total": 0.003287671232876712, "vrp_total": 0.00045909980430528354,
                "vrp": 0.005585714285714284, "forecast_annualized": 0.03441428571428572,
                "vrp_vol_points": 1.4489122382848634, "vrp_spec_mixed": 0.007600000000000003,
                "mixed_basis_error": 0.36061381074168875},
        "fri_mon": {"mfiv_total": 0.0003287671232876712, "vrp_total": 0.0002001956947162426,
                    "vrp": 0.024357142857142855, "forecast_annualized": 0.015642857142857146,
                    "vrp_vol_points": 7.492859182508122, "vrp_spec_mixed": 0.007600000000000003,
                    "mixed_basis_error": -0.6879765395894426},
    }, "Corrected (HP-21, GV-15)", ("HP-21", "GV-15"), "§0.4, §6.3",
        "VRP = mfiv - TV/tau on the same tau for both legs; the spec mixed basis mfiv - (A/n) TV errs by "
        "+6.29% / +36.06% / -68.80%"),
    Golden("G-STRIP", {
        "S": 100.0, "r": 0.04, "q": 0.01, "sigma": 0.2, "T": "30/365",
        "strikes": "np.arange(50.0, 200.0 + 1e-9, dK)", "dK": (1.0, 0.5, 0.25),
    }, {1.0: 0.040203651084862166, 0.5: 0.04005082254753239, 0.25: 0.04001261434045573},
        "R-exact (VS-14 / HP-20)", ("VS-14", "HP-20"), "§6.3",
        "_p5_oracle.strip on a flat-BS chain; bias above sigma^2 = 0.04 is O(dK^2)"),
    Golden("HORSE-RACE", {
        "fixture": "horse_race_fixture(700, seed=20261124)", "window": 500, "H": 0.14, "K": 1000,
        "horizons": (1, 5, 20), "models": _HR_MODELS,
        "reader_replay": "g5_horse_race.py 'point' seed 0: fOU (H .14, nu .3, m = x0 = -5, alpha 5e-4, "
                         "N 3500, steps_per_day 1, rng default_rng(31000)), per-horizon origins, whole-"
                         "sample ybar; reader models AR5 / AR10 = ar5-ols / ar10-ols, AR5yw / AR10yw = "
                         "ar5 / ar10, RFSV(H) = rfsv",
    }, {
        "shared": {("rfsv", 1): 0.2846912002643056, ("rfsv", 5): 0.508640397100194,
                   ("rfsv", 20): 0.9366973680315982, ("ar5", 1): 0.27312230919324654,
                   ("ar5", 5): 0.4977328630739736, ("ar5", 20): 0.8487468581764727,
                   ("ar10", 1): 0.2768882131091373, ("ar10", 5): 0.5043711695544806,
                   ("ar10", 20): 0.8659914998669305, ("ar5-ols", 1): 0.27382448282478716,
                   ("ar5-ols", 5): 0.5076341616836181, ("ar5-ols", 20): 0.9184172759450779,
                   ("har", 1): 0.2835465060517868, ("har", 5): 0.5096315959233862,
                   ("har", 20): 0.9331995361391493, ("har-corsi", 1): 0.27676540132508454,
                   ("har-corsi", 5): 0.5091298390692321, ("har-corsi", 20): 0.9319583874675889},
        "per_horizon": {("rfsv", 1): 0.24348577076777567, ("rfsv", 5): 0.47166343269557803,
                        ("rfsv", 20): 0.9366973680315982, ("ar5", 1): 0.23828627453236004,
                        ("ar5", 5): 0.4664881192722571, ("ar5", 20): 0.8487468581764727,
                        ("ar10", 1): 0.24065371813882247, ("ar10", 5): 0.47112836064077906,
                        ("ar10", 20): 0.8659914998669305, ("ar5-ols", 1): 0.23925549910813296,
                        ("ar5-ols", 5): 0.4782362547935406, ("ar5-ols", 20): 0.9184172759450779,
                        ("har", 1): 0.24457341349082543, ("har", 5): 0.47523905927239013,
                        ("har", 20): 0.9331995361391493, ("har-corsi", 1): 0.23920411910990594,
                        ("har-corsi", 5): 0.47632011127547097, ("har-corsi", 20): 0.9319583874675889},
        "shared_expanding": {("rfsv", 1): 0.2801880548679775, ("rfsv", 5): 0.49292243337970093,
                             ("rfsv", 20): 0.8844028249924282, ("ar5", 1): 0.26880215645183325,
                             ("ar5", 5): 0.4823519630729207, ("ar5", 20): 0.8013624727612116,
                             ("har", 1): 0.27906146702639156, ("har", 5): 0.4938830022583752,
                             ("har", 20): 0.8811002723082767},
        "reader_point_seed0_printed": {
            1: {"rfsv": "0.296", "ar5-ols": "0.284", "ar10-ols": "0.286", "ar5": "0.284", "ar10": "0.287",
                "har": "0.285"},
            5: {"rfsv": "0.422", "ar5-ols": "0.434", "ar10-ols": "0.438", "ar5": "0.442", "ar10": "0.440",
                "har": "0.434"},
            20: {"rfsv": "0.618", "ar5-ols": "0.684", "ar10-ols": "0.672", "ar5": "0.753", "ar10": "0.721",
                 "har": "0.663"},
        },
    }, "Derived (contract §8.2 backtest wiring vs horse_race_P; reader g5 replay is documentation)",
        ("RV-06", "RV-11", "RV-16", "RV-21"), "§1.4 Revision 2, §8.2",
        "not a contract Appendix A id: the fixture pins horse_race_P; the reader replay reproduces "
        "g5_horse_race.py's printed (3 dp) table, the protocol G24 measured"),
]

#: contract Appendix A golden index for this domain (plus the HORSE-RACE wiring fixture)
GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
del _G
