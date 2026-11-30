"""Statistical-arbitrage figures (Phase 8): scree with the Marchenko-Pastur edge, eigenvalue histogram vs the MP
density, s-score with bands and positions, OU recovery, and the MASTER Phase 4 Kalman-vs-OLS β tracking demo.

Purpose
    Representative outputs of the Phase 8 statarb work (contract §6.1 "viz/statarb.py"; SPEC_DERIVATIVES_LAB §8
    Phase 4, §4 item 14, §6.11) as pure-numpy plot data with captions, measure labels and units, plus lazy
    ``plot_sa_*`` functions. Every plotted number is computed by the library function it illustrates
    (``statarb.factors``, ``statarb.cointegration``, ``statarb.hedge_ratios``); nothing is re-implemented and
    nothing is typed in by hand. ``notebooks/statarb_lab.py`` builds the five figures from synthetic planted data
    with fixed seeds.

API (prefix ``sa_``; frozen, eq=False data objects; outside R1)
    sa_scree_data(pca, *, n_show=30, rule="mp", sigma2=1.0, rescale_bulk=False) -> SaScreeData
        leading eigenvalues, the MP edge λ+ (q = N/T, MS-40) and the factor count with margins
    sa_mp_histogram_data(pca, *, bins=50, n_grid=401, sigma2=1.0) -> SaMpHistogramData
        histogram of all correlation eigenvalues vs the continuous MP density (and its atom)
    sa_s_score_data(rolling, bands, *, column=0) -> SaSScoreData
        one name's s-score path with the band thresholds and the band positions
    sa_ou_recovery_data(X, *, kappa, m, sigma, dt=None, lengths=(60, 120, 250, 500, 1000, 2000, 5000))
        -> SaOuRecoveryData       OU fit on growing prefixes of one exact OU path vs the truth (MS-39 bias)
    sa_hedge_tracking_data(y, x, *, beta_true=None, window=60, q_scale=1e-5, n_init=60,
                           taus=(0.1, 0.25, 0.5, 0.75, 0.9)) -> SaHedgeTrackingData
        static full-sample ``ols_hedge_ratio`` (in-sample), ``rolling_ols`` β, the filtered
        ``KalmanHedgeRatio(q_scale, n_init=n_init).fit(y, x)["beta"]``, the static ``quantile_hedge_ratio`` fan
        over ``taus`` (in-sample), the true β path when supplied, and tracking RMSEs over the common valid range
    plot_sa_scree(d), plot_sa_mp_histogram(d), plot_sa_s_score(d), plot_sa_ou_recovery(d),
    plot_sa_hedge_tracking(d): matplotlib through ``require_extra`` inside each call; save with
    ``dlab.viz.attribution.save_figure``.

Equations
    Scree / count: λ+ = σ²(1 + √q)², q = N/T; k = #{λ_j > λ+} capped at min(N, T − 1) (``n_factors``).
    Histogram: density = count/(N · bin width) over all min(N, T) eigenvalues; MP continuous density
        √((λ+ − x)(x − λ−))/(2π q σ² x) (``marchenko_pastur_pdf``), atom max(0, 1 − 1/q) at 0.
    s-score: s_t = (X_last − m)/σ_eq on the window (t − W, t] (``rolling_s_score``); bands per ``band_signals``.
    OU recovery: ``ou_from_ar1`` on X[:n] for each n; the truth b = e^{−κ dt}, its SE √((1 − b²)/n) and
        Kendall's first-order bias −(1 + 3b)/n (MS-39).
    Tracking RMSE: √mean((β̂_t − β_t)²) over the common valid range t ≥ max(window − 1, n_init) (the static
        rungs broadcast as constants).

Units
    Eigenvalues dimensionless (correlation units); s-scores dimensionless; positions {−1, 0, +1}; κ per year; b
    per bar; m, σ_eq in units of X; σ per √year; β in y units per x unit; RMSE in β units; bars are counts.
    Every data object has a ``units`` entry for every numeric field.

Measures
    Every ``Sa*Data`` carries "P" (estimates from realized / simulated data).

Point-in-time
    ``sa_hedge_tracking_data`` labels the static OLS and the quantile fan "in-sample (full-sample fit)"; the
    rolling-OLS β[t] and the filtered Kalman β[t] use data ≤ t ("point-in-time; same-bar: hold from t, signal on
    t − 1"); the caption names both groups. ``sa_ou_recovery_data`` fits prefixes (data ≤ n).

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973`` (same package); the statarb
    modules load inside the builders; matplotlib only inside the plot functions. ``dlab/__init__`` never imports
    viz.

Sources: Phase 8 interface contract §0.3 FG1, SA3–SA6, §0.5, §6.1 (viz/statarb.py, the MASTER Phase 4 demo), §6.2
    SA-G19; SPEC_DERIVATIVES_LAB §3.11, §4 item 14, §6.11, §8 Phase 4; catalog MS.C31, MS.C32, MS.C33; ERRATA
    MS-24, MS-39, MS-40, MC15. Tag [M].

Limitations
    * Synthetic data only (the real point-in-time equity cross-section is data-gated).
    * AL presets are UNVERIFIED (SA3); the figures label them so.
    * The tracking demo uses one Kalman tuning (q_scale, n_init); MS-24: the gain depends on (Q/R, P0/R) and on
      the units of x, so the RMSE ranking is a property of this design, not a general result.
    * Static figures (no hover layer); every plotted number is in the data object.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .bs1973 import (
    EMPTY,
    _count,
    _plot_kit,
    _require_data,
    _scalar,
    _seal,
    _single_axes,
    _vector,
)

__all__ = [
    "SaScreeData", "sa_scree_data", "plot_sa_scree",
    "SaMpHistogramData", "sa_mp_histogram_data", "plot_sa_mp_histogram",
    "SaSScoreData", "sa_s_score_data", "plot_sa_s_score",
    "SaOuRecoveryData", "sa_ou_recovery_data", "plot_sa_ou_recovery",
    "SaHedgeTrackingData", "sa_hedge_tracking_data", "plot_sa_hedge_tracking",
]

_EIG = "dimensionless correlation eigenvalue"
_SYNTH = "synthetic data"


def _g(x: float) -> str:
    return f"{x:.4g}"


def _pca(pca: Any) -> Any:
    from ..statarb.factors import CorrPCA

    if not isinstance(pca, CorrPCA):
        raise ValueError(f"pca must be a CorrPCA (from statarb.factors.corr_pca), got {type(pca).__name__}")
    return pca


# --------------------------------------------------------------------------------------------- #
# scree with the MP edge
# --------------------------------------------------------------------------------------------- #
_SCREE_UNITS: Mapping[str, str] = MappingProxyType({
    "index": "eigenvalue rank (1 = largest)",
    "eigenvalues": f"{_EIG} (descending)",
    "margins": f"{_EIG}: eigenvalue minus the count threshold",
    "lambda_plus": f"{_EIG}: MP upper edge sigma2 (1 + sqrt(q))^2",
    "lambda_minus": f"{_EIG}: MP lower edge",
    "threshold": f"{_EIG}: count threshold (lambda_plus under rule 'mp')",
    "k": "factors counted",
    "q": "dimensionless N/T",
    "sigma2": "dimensionless bulk variance",
    "n_obs": "bars (T)",
    "n_assets": "names (N)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class SaScreeData:
    """Scree plot data: the ``n_show`` leading eigenvalues (index 1..n_show), margins, the MP edges, the count k
    (``n_factors``), q, sigma2, n_obs, n_assets, rule; caption; measure "P"."""

    index: np.ndarray
    eigenvalues: np.ndarray
    margins: np.ndarray
    lambda_plus: float
    lambda_minus: float
    threshold: float
    k: int
    q: float
    sigma2: float
    n_obs: int
    n_assets: int
    rule: str
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _SCREE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("index", "eigenvalues", "margins"),
              ("lambda_plus", "lambda_minus", "threshold", "q", "sigma2"), ("k", "n_obs", "n_assets"))


def sa_scree_data(pca, *, n_show=30, rule="mp", sigma2=1.0, rescale_bulk=False) -> SaScreeData:
    """Scree data of a ``CorrPCA`` with the factor count of ``statarb.factors.n_factors`` (module docstring).
    ``n_show``: eigenvalues shown (capped at the number available)."""
    from ..statarb.factors import n_factors

    p = _pca(pca)
    n = min(_count(n_show, "n_show"), np.asarray(p.eigenvalues).size)
    c = n_factors(p.eigenvalues, p.n_obs, n_assets=p.n_assets, rule=rule, sigma2=sigma2,
                  rescale_bulk=rescale_bulk)
    lam = np.asarray(p.eigenvalues)[:n]
    cap = (f"Scree of the correlation eigenvalues (N {p.n_assets}, T {p.n_obs}, q = N/T = {_g(c.q)}; {_SYNTH}). "
           f"Dashed: Marchenko-Pastur edge lambda+ = sigma2 (1 + sqrt q)^2 = {_g(c.lambda_plus)} with sigma2 = "
           f"{_g(c.sigma2)}{' (bulk-rescaled, labelled option)' if c.rescaled_bulk else ''}; k = {c.k} eigenvalues "
           "above it (rule '" + c.rule + "', cap min(N, T - 1)). The spec's 'T/N' is the inverse ratio and the "
           "plain edge has finite-sample false positives on pure noise (ERRATA MS-40). Label P.")
    return SaScreeData(index=np.arange(1, n + 1, dtype=float), eigenvalues=lam,
                       margins=np.asarray(c.margins)[:n], lambda_plus=c.lambda_plus, lambda_minus=c.lambda_minus,
                       threshold=c.threshold, k=c.k, q=c.q, sigma2=c.sigma2, n_obs=p.n_obs, n_assets=p.n_assets,
                       rule=c.rule, caption=cap,
                       diagnostics={"rescaled_bulk": c.rescaled_bulk, "k_plain": c.k_plain})


# --------------------------------------------------------------------------------------------- #
# eigenvalue histogram vs MP density
# --------------------------------------------------------------------------------------------- #
_HIST_UNITS: Mapping[str, str] = MappingProxyType({
    "bin_edges": _EIG,
    "density": "per unit eigenvalue: count / (N * bin width)",
    "x": _EIG,
    "pdf": "per unit eigenvalue: continuous MP density",
    "atom": "probability mass at 0 (q > 1)",
    "lambda_plus": _EIG,
    "lambda_minus": _EIG,
    "q": "dimensionless N/T",
    "sigma2": "dimensionless",
    "n_above": "eigenvalues above lambda_plus",
    "max_eigenvalue": _EIG,
    "eigenvalues": _EIG,
})


@dataclass(frozen=True, kw_only=True, eq=False)
class SaMpHistogramData:
    """Histogram of every correlation eigenvalue (bin_edges, density) with the MP continuous density (x, pdf),
    the atom, the edges, q, sigma2, n_above (eigenvalues above λ+, drawn as ticks), max_eigenvalue and the raw
    eigenvalues; caption; measure "P"."""

    bin_edges: np.ndarray
    density: np.ndarray
    x: np.ndarray
    pdf: np.ndarray
    eigenvalues: np.ndarray
    atom: float
    lambda_plus: float
    lambda_minus: float
    q: float
    sigma2: float
    n_above: int
    max_eigenvalue: float
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _HIST_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("bin_edges", "density", "x", "pdf", "eigenvalues"),
              ("atom", "lambda_plus", "lambda_minus", "q", "sigma2", "max_eigenvalue"), ("n_above",))


def sa_mp_histogram_data(pca, *, bins=50, n_grid=401, sigma2=1.0) -> SaMpHistogramData:
    """Eigenvalue histogram of a ``CorrPCA`` against the MP density (module docstring). The histogram covers
    [0, 1.1·max(λ+, bulk eigenvalues)]; eigenvalues above that range are counted in ``n_above`` and listed in
    ``eigenvalues``."""
    from ..statarb.factors import marchenko_pastur_atom, marchenko_pastur_edges, marchenko_pastur_pdf

    p = _pca(pca)
    nb = _count(bins, "bins", 2)
    ng = _count(n_grid, "n_grid", 3)
    s2 = _scalar(sigma2, "sigma2", positive=True)
    lam = np.asarray(p.eigenvalues)
    q = p.n_assets / p.n_obs
    lo, hi = marchenko_pastur_edges(q, sigma2=s2)
    above = lam > hi
    top = 1.1 * max(hi, float(lam[~above].max()) if (~above).any() else hi)
    edges = np.linspace(0.0, top, nb + 1)
    counts, _ = np.histogram(lam[lam <= top], bins=edges)
    dens = counts / (p.n_assets * np.diff(edges))
    xg = np.linspace(max(lo, 0.0), hi, ng)
    pdf = np.asarray(marchenko_pastur_pdf(xg, q, sigma2=s2))
    cap = (f"Histogram of the N = {p.n_assets} correlation eigenvalues (T {p.n_obs}, q = {_g(q)}; {_SYNTH}) "
           f"against the Marchenko-Pastur density with sigma2 = {_g(s2)} (edges {_g(lo)}, {_g(hi)}; atom at 0 "
           f"{_g(float(marchenko_pastur_atom(q)))}). {int(above.sum())} eigenvalue(s) above lambda+ (largest "
           f"{_g(float(lam.max()))}) are the factor spikes (ticks). Label P.")
    return SaMpHistogramData(bin_edges=edges, density=dens, x=xg, pdf=pdf, eigenvalues=lam,
                             atom=float(marchenko_pastur_atom(q)), lambda_plus=hi, lambda_minus=lo, q=q, sigma2=s2,
                             n_above=int(above.sum()), max_eigenvalue=float(lam.max()), caption=cap)


# --------------------------------------------------------------------------------------------- #
# s-score with bands and positions
# --------------------------------------------------------------------------------------------- #
_SS_UNITS: Mapping[str, str] = MappingProxyType({
    "t": "bar index",
    "s": "dimensionless s-score (NaN before the first window / b not in (0, 1))",
    "position": "band position: +1 long, -1 short, 0 flat (NaN where s is NaN)",
    "kappa": "per year",
    "thresholds": "s-score units",
    "column": "name index",
    "window": "bars",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class SaSScoreData:
    """One name's s-score path (t, s, kappa) with the band thresholds and positions; column, window, preset;
    caption; measure "P"."""

    t: np.ndarray
    s: np.ndarray
    position: np.ndarray
    kappa: np.ndarray
    thresholds: Mapping[str, float]
    column: int
    window: int
    preset: str | None
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _SS_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("t", "s", "position", "kappa"), (), ("column", "window"))
        object.__setattr__(self, "thresholds", MappingProxyType({k: float(v) for k, v in self.thresholds.items()}))


def sa_s_score_data(rolling, bands, *, column=0) -> SaSScoreData:
    """Plot data of one column of a ``RollingSScore`` and the matching ``BandSignals`` (same shape)."""
    from ..statarb.cointegration import BandSignals, RollingSScore

    _require_data(rolling, RollingSScore, "statarb.cointegration.rolling_s_score", "rolling")
    _require_data(bands, BandSignals, "statarb.cointegration.band_signals", "bands")
    S = np.asarray(rolling.s)
    P = np.asarray(bands.position)
    P2 = P[:, None] if P.ndim == 1 else P
    if P2.shape != S.shape:
        raise ValueError(f"bands.position must have the shape of rolling.s {S.shape}, got {P.shape}")
    j = _count(column, "column", 0)
    if j >= S.shape[1]:
        raise ValueError(f"column must be < {S.shape[1]}, got {j}")
    th = dict(bands.thresholds)
    pos = P2[:, j]
    n_open = int(np.count_nonzero(np.abs(np.diff(np.nan_to_num(pos))) > 0))
    cap = (f"AL s-score of name {j} on a {rolling.window}-bar trailing window (regression on the factor "
           f"returns, cumulated residual, AR(1) -> OU; {_SYNTH}) with the band preset "
           f"{bands.preset or 'caller thresholds'} (UNVERIFIED AL values, SA3): open long below "
           f"{_g(th['s_open_long'])}, close long above {_g(th['s_close_long'])}, open short above "
           f"{_g(th['s_open_short'])}, close short below {_g(th['s_close_short'])} (strict). Lower panel: band "
           f"position ({n_open} changes); a position formed at close t acts from t + 1; no P&L. Label P.")
    return SaSScoreData(t=np.arange(S.shape[0], dtype=float), s=S[:, j], position=pos,
                        kappa=np.asarray(rolling.kappa)[:, j], thresholds=th, column=j, window=rolling.window,
                        preset=bands.preset, caption=cap)


# --------------------------------------------------------------------------------------------- #
# OU recovery on growing prefixes
# --------------------------------------------------------------------------------------------- #
_OU_UNITS: Mapping[str, str] = MappingProxyType({
    "lengths": "bars in the fitted prefix",
    "b_hat": "dimensionless AR(1) slope per bar",
    "kappa_hat": "per year",
    "m_hat": "units of X",
    "sigma_hat": "units of X per sqrt(year)",
    "b_true": "dimensionless e^(-kappa dt)",
    "b_se": "dimensionless sqrt((1 - b^2)/n)",
    "b_kendall": "dimensionless b + Kendall first-order bias -(1 + 3b)/n",
    "kappa": "per year (truth)",
    "m": "units of X (truth)",
    "sigma": "units of X per sqrt(year) (truth)",
    "dt": "years per bar",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class SaOuRecoveryData:
    """OU fit (``ou_from_ar1``) on the prefixes X[:n] for each n in ``lengths`` vs the truth (kappa, m, sigma):
    b_hat, kappa_hat, m_hat, sigma_hat, b_se, b_kendall (n,), b_true, dt; caption; measure "P"."""

    lengths: np.ndarray
    b_hat: np.ndarray
    kappa_hat: np.ndarray
    m_hat: np.ndarray
    sigma_hat: np.ndarray
    b_se: np.ndarray
    b_kendall: np.ndarray
    b_true: float
    kappa: float
    m: float
    sigma: float
    dt: float
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _OU_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("lengths", "b_hat", "kappa_hat", "m_hat", "sigma_hat", "b_se", "b_kendall"),
              ("b_true", "kappa", "m", "sigma", "dt"))


def sa_ou_recovery_data(X, *, kappa, m, sigma, dt=None, lengths=(60, 120, 250, 500, 1000, 2000, 5000)
                        ) -> SaOuRecoveryData:
    """OU recovery on growing prefixes of one path ``X`` with known (κ, m, σ) (module docstring). Lengths longer
    than X are dropped (at least one must remain)."""
    from ..core.daycount import SESSIONS_PER_YEAR
    from ..statarb.cointegration import ou_from_ar1

    Xv = _vector(X, "X")
    k = _scalar(kappa, "kappa", positive=True)
    mm = _scalar(m, "m")
    sg = _scalar(sigma, "sigma", positive=True)
    dtv = 1.0 / SESSIONS_PER_YEAR if dt is None else _scalar(dt, "dt", positive=True)
    if isinstance(lengths, (str, bytes)) or np.ndim(lengths) != 1:
        raise ValueError(f"lengths must be a 1-D sequence of integers, got {lengths!r}")
    ns = sorted({_count(v, "lengths", 3) for v in lengths if int(v) <= Xv.size})
    if not ns:
        raise ValueError(f"no entry of lengths fits in X (length {Xv.size})")
    fits = [ou_from_ar1(Xv[:n], dt=dtv) for n in ns]
    b = math.exp(-k * dtv)
    nn = np.array([f.n for f in fits], dtype=float)
    cap = (f"OU recovery on growing prefixes of one exact OU path (kappa {_g(k)}/yr, m {_g(mm)}, sigma {_g(sg)}, "
           f"dt {_g(dtv)} yr; {_SYNTH}): AR(1) least squares mapped to OU (MC15). Short samples bias b down and "
           "kappa up beyond Kendall's first order -(1 + 3b)/n (ERRATA MS-39); the band is b_true +/- 2 SE. "
           "Label P.")
    return SaOuRecoveryData(lengths=np.array(ns, dtype=float), b_hat=np.array([f.b for f in fits]),
                            kappa_hat=np.array([f.kappa for f in fits]), m_hat=np.array([f.m for f in fits]),
                            sigma_hat=np.array([f.sigma for f in fits]), b_se=np.sqrt((1.0 - b * b) / nn),
                            b_kendall=b - (1.0 + 3.0 * b) / nn, b_true=b, kappa=k, m=mm, sigma=sg, dt=dtv,
                            caption=cap, diagnostics={"codes": tuple(f.code for f in fits)})


# --------------------------------------------------------------------------------------------- #
# MASTER Phase 4: Kalman-vs-OLS beta tracking
# --------------------------------------------------------------------------------------------- #
_HT_UNITS: Mapping[str, str] = MappingProxyType({
    "t": "bar index",
    "beta_true": "y units per x unit (true beta path)",
    "beta_rolling": "y units per x unit (rolling OLS beta[t], window (t - window, t])",
    "beta_kalman": "y units per x unit (filtered Kalman beta_{t|t})",
    "beta_static": "y units per x unit (full-sample OLS; in-sample)",
    "alpha_static": "y units (full-sample OLS intercept; in-sample)",
    "beta_quantile": "y units per x unit (full-sample quantile regression per tau; in-sample)",
    "taus": "quantile levels",
    "rmse": "y units per x unit (tracking RMSE over t >= common_start)",
    "common_start": "bar index (first bar where rolling and Kalman are both valid)",
    "window": "bars",
    "q_scale": "dimensionless Q/R multiple",
    "n_init": "bars (Kalman burn-in)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class SaHedgeTrackingData:
    """β tracking demo data (module docstring): t, beta_rolling, beta_kalman (n,), beta_true (n,) or None,
    beta_static, alpha_static, beta_quantile and taus (len(taus),), rmse (mapping: "kalman", "rolling_ols",
    "static_ols", "quantile_tau=<tau>"; empty without beta_true), common_start, window, q_scale, n_init, rung
    labels (in_sample / point_in_time); caption; measure "P"."""

    t: np.ndarray
    beta_rolling: np.ndarray
    beta_kalman: np.ndarray
    beta_true: np.ndarray | None
    beta_static: float
    alpha_static: float
    beta_quantile: np.ndarray
    taus: np.ndarray
    rmse: Mapping[str, float]
    common_start: int
    window: int
    q_scale: float
    n_init: int
    in_sample: tuple[str, ...]
    point_in_time: tuple[str, ...]
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _HT_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        arrays = ("t", "beta_rolling", "beta_kalman", "beta_quantile", "taus")
        if self.beta_true is not None:
            arrays += ("beta_true",)
        _seal(self, arrays, ("beta_static", "alpha_static", "q_scale"), ("common_start", "window", "n_init"))
        object.__setattr__(self, "rmse", MappingProxyType({k: float(v) for k, v in self.rmse.items()}))
        object.__setattr__(self, "in_sample", tuple(self.in_sample))
        object.__setattr__(self, "point_in_time", tuple(self.point_in_time))


def _rmse(est: np.ndarray, true: np.ndarray, start: int) -> float:
    d = np.broadcast_to(est, true.shape)[start:] - true[start:]
    return float(np.sqrt(np.mean(d * d)))


def sa_hedge_tracking_data(y, x, *, beta_true=None, window=60, q_scale=1e-5, n_init=60,
                           taus=(0.1, 0.25, 0.5, 0.75, 0.9)) -> SaHedgeTrackingData:
    """The MASTER Phase 4 Kalman-vs-OLS β tracking demo (module docstring): wraps ``ols_hedge_ratio`` (static,
    in-sample), ``rolling_ols(y, x, window=window)``, ``KalmanHedgeRatio(q_scale, n_init=n_init).fit(y, x)
    ["beta"]`` (filtered, point-in-time) and ``quantile_hedge_ratio`` per tau (static, in-sample). With
    ``beta_true`` (same length as y) the tracking RMSEs over t >= max(window − 1, n_init) are reported."""
    from ..statarb.hedge_ratios import KalmanHedgeRatio, ols_hedge_ratio, quantile_hedge_ratio, rolling_ols

    yv = _vector(y, "y")
    xv = _vector(x, "x")
    if xv.size != yv.size:
        raise ValueError(f"x must have the length of y ({yv.size}), got {xv.size}")
    w = _count(window, "window", 8)
    ni = _count(n_init, "n_init", 8)
    qs = _scalar(q_scale, "q_scale", positive=True)
    tv = _vector(taus, "taus")
    if np.any(tv <= 0.0) or np.any(tv >= 1.0) or np.unique(tv).size != tv.size:
        raise ValueError(f"taus must be distinct values in (0, 1), got {tv.tolist()}")
    bt = None
    if beta_true is not None:
        bt = _vector(beta_true, "beta_true")
        if bt.size != yv.size:
            raise ValueError(f"beta_true must have the length of y ({yv.size}), got {bt.size}")
    static = ols_hedge_ratio(yv, xv, cointegration_test=False)
    roll = rolling_ols(yv, xv, window=w)
    kf = KalmanHedgeRatio(q_scale=qs, n_init=ni).fit(yv, xv)
    qb = np.array([quantile_hedge_ratio(yv, xv, tau=float(t))["beta"] for t in tv])
    start = max(w - 1, ni)
    rm: dict[str, float] = {}
    if bt is not None:
        rm = {"kalman": _rmse(np.asarray(kf["beta"]), bt, start),
              "rolling_ols": _rmse(np.asarray(roll["beta"]), bt, start),
              "static_ols": _rmse(np.asarray(static.beta), bt, start)}
        for t, b in zip(tv, qb):
            rm[f"quantile_tau={t:g}"] = _rmse(np.asarray(b), bt, start)
    tail = ("" if bt is None else
            f" Tracking RMSE vs the true beta over t >= {start}: Kalman {_g(rm['kalman'])}, rolling OLS "
            f"{_g(rm['rolling_ols'])}, static OLS {_g(rm['static_ols'])}.")
    cap = (f"Hedge-ratio ladder on one pair (n {yv.size}; {_SYNTH}). Point-in-time rungs: rolling OLS beta[t] on "
           f"(t - {w}, t] and the filtered Kalman beta[t] (q_scale {_g(qs)}, burn-in n_init {ni}; NaN before) use "
           "data <= t (same-bar: hold from t, signal on t - 1). In-sample rungs (full-sample fits, dashed): static "
           f"OLS beta {_g(static.beta)} and the quantile fan tau {', '.join(f'{t:g}' for t in tv)}. The Kalman gain "
           "depends on (Q/R, P0/R) and on the units of x (ERRATA MS-24)." + tail + " Label P.")
    return SaHedgeTrackingData(
        t=np.arange(yv.size, dtype=float), beta_rolling=np.asarray(roll["beta"]), beta_kalman=np.asarray(kf["beta"]),
        beta_true=bt, beta_static=static.beta, alpha_static=static.alpha, beta_quantile=qb, taus=tv, rmse=rm,
        common_start=start, window=w, q_scale=qs, n_init=ni, in_sample=("static_ols", "quantile"),
        point_in_time=("rolling_ols", "kalman"), caption=cap,
        diagnostics={"kalman_first_valid": int(kf["first_valid"]), "kalman_R": float(kf["R"])})


# --------------------------------------------------------------------------------------------- #
# plot functions (matplotlib loaded lazily)
# --------------------------------------------------------------------------------------------- #
def plot_sa_scree(d, *, ax=None):
    """Scree: leading eigenvalues (dots, the k counted ones in slot 1), the MP edge λ+ dashed. Returns the
    Figure."""
    _require_data(d, SaScreeData, "sa_scree_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.4, d.caption)
        above = d.eigenvalues > d.threshold
        ax.plot(d.index, d.eigenvalues, color=INK["muted"], lw=1.0, zorder=1)
        ax.scatter(d.index[~above], d.eigenvalues[~above], s=14, color=INK["secondary"], zorder=2,
                   label="noise bulk", gid="scatter:bulk")
        ax.scatter(d.index[above], d.eigenvalues[above], s=22, color=PALETTE[0], zorder=3,
                   label=f"factors (k = {d.k})", gid="scatter:factors")
        ax.axhline(d.threshold, color=PALETTE[1], lw=1.2, ls=(0, (4, 3)), gid="line:edge",
                   label=f"MP edge lambda+ = {d.lambda_plus:.3f}")
        ax.set_yscale("log")
        ax.set_xlabel("eigenvalue rank")
        ax.set_ylabel("correlation eigenvalue (log scale)")
        ax.legend(frameon=False, loc="upper right")
    return fig


def plot_sa_mp_histogram(d, *, ax=None):
    """Eigenvalue histogram (bars) vs the MP density (line); spikes above λ+ as ticks. Returns the Figure."""
    _require_data(d, SaMpHistogramData, "sa_mp_histogram_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.4, d.caption)
        ax.stairs(d.density, d.bin_edges, fill=True, color=PALETTE[0], alpha=0.35, gid="hist:eigenvalues",
                  label="sample eigenvalues")
        ax.plot(d.x, d.pdf, color=PALETTE[1], lw=2.0, gid="line:mp", label="Marchenko-Pastur density")
        spikes = d.eigenvalues[d.eigenvalues > d.lambda_plus]
        if spikes.size:
            ymax = float(max(d.density.max(), d.pdf.max()))
            ax.vlines(np.minimum(spikes, d.bin_edges[-1]), 0.0, 0.15 * ymax, color=INK["primary"], lw=1.2,
                      gid="ticks:spikes", label=f"{spikes.size} spike(s) above lambda+")
        ax.set_xlabel("correlation eigenvalue")
        ax.set_ylabel("density")
        ax.legend(frameon=False, loc="upper right")
    return fig


def plot_sa_s_score(d):
    """Two panels: the s-score with the four band thresholds, and the band position. Returns the Figure."""
    _require_data(d, SaSScoreData, "sa_s_score_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.6, 5.0, d.caption)
        ax, ax2 = main.subplots(2, 1, sharex=True, height_ratios=[3, 1])
        ax.plot(d.t, d.s, color=PALETTE[0], lw=1.2, gid="line:s", label="s-score")
        th = d.thresholds
        for key, hue, ls in (("s_open_long", PALETTE[5], "-"), ("s_close_long", PALETTE[5], ":"),
                             ("s_open_short", PALETTE[7], "-"), ("s_close_short", PALETTE[7], ":")):
            ax.axhline(th[key], color=hue, lw=1.0, ls=ls, gid=f"line:{key}", label=key.replace("_", " "))
        ax.set_ylabel("s-score")
        ax.legend(frameon=False, ncol=5, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize="small")
        ax2.step(d.t, d.position, where="post", color=INK["secondary"], lw=1.2, gid="line:position")
        ax2.set_yticks([-1, 0, 1])
        ax2.set_ylabel("position")
        ax2.set_xlabel("bar")
    return fig


def plot_sa_ou_recovery(d):
    """Two panels: b̂ with the truth ± 2 SE and Kendall's first-order line; κ̂ vs the truth (log-x in bars).
    Returns the Figure."""
    _require_data(d, SaOuRecoveryData, "sa_ou_recovery_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.6, 4.4, d.caption)
        ax, ax2 = main.subplots(1, 2)
        ax.fill_between(d.lengths, d.b_true - 2 * d.b_se, d.b_true + 2 * d.b_se, color=INK["grid"], lw=0,
                        gid="band:se", label="truth +/- 2 SE")
        ax.axhline(d.b_true, color=INK["secondary"], lw=1.0, gid="line:b_true", label="true b")
        ax.plot(d.lengths, d.b_kendall, color=PALETTE[1], lw=1.2, ls=(0, (4, 3)), gid="line:kendall",
                label="Kendall first order")
        ax.plot(d.lengths, d.b_hat, color=PALETTE[0], marker="o", ms=4, lw=1.2, gid="line:b_hat", label="b-hat")
        ax.set_xscale("log")
        ax.set_xlabel("prefix length (bars)")
        ax.set_ylabel("AR(1) slope b")
        ax.legend(frameon=False, fontsize="small")
        ax2.axhline(d.kappa, color=INK["secondary"], lw=1.0, gid="line:kappa", label="true kappa")
        ax2.plot(d.lengths, d.kappa_hat, color=PALETTE[0], marker="o", ms=4, lw=1.2, gid="line:kappa_hat",
                 label="kappa-hat")
        ax2.set_xscale("log")
        ax2.set_xlabel("prefix length (bars)")
        ax2.set_ylabel("kappa (per year)")
        ax2.legend(frameon=False, fontsize="small")
    return fig


def plot_sa_hedge_tracking(d, *, ax=None):
    """β paths: truth (secondary ink), rolling OLS (slot 1), filtered Kalman (slot 2), static OLS and the
    quantile fan dashed (in-sample). Returns the Figure."""
    _require_data(d, SaHedgeTrackingData, "sa_hedge_tracking_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.6, 4.6, d.caption)
        if d.beta_true is not None:
            ax.plot(d.t, d.beta_true, color=INK["primary"], lw=1.6, gid="line:beta_true", label="true beta")
        ax.plot(d.t, d.beta_rolling, color=PALETTE[0], lw=1.0, gid="line:rolling",
                label=f"rolling OLS ({d.window} bars, point-in-time)")
        ax.plot(d.t, d.beta_kalman, color=PALETTE[1], lw=1.4, gid="line:kalman",
                label="Kalman filtered (point-in-time)")
        ax.axhline(d.beta_static, color=INK["secondary"], lw=1.0, ls=(0, (4, 3)), gid="line:static",
                   label="static OLS (in-sample)")
        for j, b in enumerate(d.beta_quantile):
            ax.axhline(b, color=INK["muted"], lw=0.8, ls=":", gid=f"line:quantile:{j}",
                       label="quantile fan (in-sample)" if j == 0 else None)
        ax.set_xlabel("bar")
        ax.set_ylabel("hedge ratio beta (y per x)")
        ax.legend(frameon=False, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), fontsize="small")
    return fig
