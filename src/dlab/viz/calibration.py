"""Q calibration figures (Phase 7): smile fits, identifiability, SABR density and deltas, bug #15, box rates.

Purpose
    Representative outputs of the Phase 7 calibration and rates work (contract §10.1, §10.2; owner question
    §15 #28) as pure-numpy plot data with a caption that names every parameter, measure labels and units, plus
    lazy ``plot_cal_*`` functions. Every plotted number is computed by the library function it illustrates
    (``model_smile`` of a fit result, ``calibration.least_squares.identifiability``, ``vol.sabr.density_check``,
    ``vol.sabr.price``, ``rates.box_spreads.box_curves`` / ``theo_deviation``); nothing is re-implemented and
    nothing is typed in by hand. ``notebooks/q_calibration.py`` builds the six figures from synthetic data
    with fixed seeds.

API (Phase 7 contract §10.1; prefix ``cal_``; frozen, eq=False data objects)
    cal_smile_fit_data(fit, *, n_grid=61) -> CalSmileFitData             market vs model IV and residuals per
                                                                         slice (any fit result) [M]
    cal_identifiability_data(quotes, params, *, noise_sd=0.005, noise_space="iv",
                             fixed_per_slice=("kappa", "theta"), quad_tol=1e-12) -> CalIdentifiabilityData
                                                                         cond_n and relative SEs: joint Heston
                                                                         vs per slice (ERRATA HP-30) [M]
    cal_sabr_density_data(fit, *, span=6.0, n=401) -> CalSabrDensityData  SABR fit and its risk-neutral
                                                                         density per slice (SB10) [M]
    cal_sabr_deltas_data(*, F=0.05, T=2.0, r=0.0, alpha=0.03, beta=0.5, rho=-0.3, nu=0.4, K=None,
                         right="call") -> CalSabrDeltasData             the four SABR delta conventions vs K
                                                                         (MS-09 parameter set) [M]
    cal_bug15_data(single, multi, params, *, tick=0.05, iv_noise=0.01) -> CalBug15Data
                                                                         FT-G5 sandwich SEs: the quote design,
                                                                         not the residual space (ERRATA MS-34)
    cal_box_curve_data(points, curves, *, curve_measures=None, n_grid=121) -> CalBoxCurveData
                                                                         two-sided box rates, box zero curves
                                                                         and the deviation by tenor (HP-10)
    plot_cal_smile_fit(d), plot_cal_identifiability(d), plot_cal_sabr_density(d), plot_cal_sabr_deltas(d),
    plot_cal_bug15(d), plot_cal_box_curve(d): matplotlib through ``require_extra`` inside each call; save
    with ``dlab.viz.attribution.save_figure``.

Equations
    Smile: model IV σ_model(K, τ) = ``fit.model_smile(K, τ)`` on k = ln(K/F) ∈ [min k_i, max k_i] per slice;
        residual = model_iv − market_iv per quote (the result's ``iv_error``).
    Identifiability (CH6, MS-34): cond_n = s_max/s_min of J D⁻¹ (column-normalized Jacobian of the weighted
        residual); SE from the noise sandwich Cov = B Aᵀ W Σ W A B under iid noise ``noise_sd`` in
        ``noise_space``; relative SE = SE/|θ|. Joint: all five Heston parameters over every slice; per slice:
        all five free ("free") and (ξ, ρ, v0) with ``fixed_per_slice`` held at the given values ("fixed").
    SABR density (SB10): e^{rT} ∂²C/∂K² of the Black-76 calls at σ_B(K) on K = F exp(±span σ_ATM √T).
    SABR deltas (SB6): α-fixed ∂V/∂F|_α, σ_ATM-fixed, sticky-strike (Black at fixed σ_B) and Bartlett.
    Bug #15 (FT-G5): sandwich SE of each estimator (single-expiry calls in price space with unit weights; the
        same quotes in IV space with vega weights; the multi-expiry OTM quotes in IV space with vega weights)
        under iid price noise tick/√12 and under iid IV noise ``iv_noise``.
    Box curve (BX8, HP-10): box zero curves through r_box = −ln(B/D)/τ (bid = borrow, ask = lend) and
        Δ = r_box − curve.zero(τ) on one basis (continuous ACT/365F).

Units
    Strikes and forwards per share; τ in ACT/365F years; implied vols decimal per √year; Heston parameters
    in their own units (κ per year, θ and v0 annualized variance, ξ per √year); SEs in the parameter's
    units, relative SEs dimensionless; densities per currency per share; deltas dimensionless (dV/dF of a
    discounted forward-based price); box rates and deviations decimal per year (continuous ACT/365F). Display
    formatting (percent axes) happens only in the plot functions. Every data object has a ``units`` entry
    for every numeric field.

Measures
    CalSmileFitData (mixed): market_iv "traded"; model_iv, grid_iv "Q-model:<model_id>"; iv_error and
    rmse_iv ("Q-model:<model_id>", "traded"). CalIdentifiabilityData "Q-model:heston"; CalSabrDensityData
    and CalSabrDeltasData "Q-model:sabr"; CalBug15Data "Q-model:merton". CalBoxCurveData (mixed): box rates
    "traded"; the box zero curves "Q-model-free"; the reference curves their caller label (default
    "traded"); deviations ("traded", curve label) as ``theo_deviation``.

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973`` (same package); the
    calibration, vol, rates and models modules load inside the builders that use them; matplotlib only
    inside the plot functions. ``dlab/__init__`` never imports viz.

Sources: Phase 7 interface contract §10.1 (viz/calibration.py), §10.2 (calibration plot data and figures),
    §3, §5.2 (FT-G5), §6.2 (SB-G7, SB-G11), §8.2 (BX-G6, BX-G7), §0.5; SPEC_heston_pq_box_rates §6 A4, §8
    Phase 2-3; SPEC_DERIVATIVES_LAB §2.4 (bug #15), §3.7, §3.9; catalog MS.C26, MS.C28, HP.C07, HP.C14;
    ERRATA HP-10, HP-30, MS-09, MS-33, MS-34, MS-35. Tag [M].

Limitations
    * The figures illustrate synthetic data (no real chain is calibrated in Phase 7; data-gated).
    * ``cal_smile_fit_data`` draws at most eight slices (categorical hues are never cycled).
    * The identifiability bars are local (Jacobian) statistics at the given parameters, not a fit.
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
    _hues,
    _plot_kit,
    _require_data,
    _ro,
    _scalar,
    _seal,
    _vector,
)

__all__ = [
    "CalSmileFitData", "cal_smile_fit_data", "plot_cal_smile_fit",
    "CalIdentifiabilityData", "cal_identifiability_data", "plot_cal_identifiability",
    "CalSabrDensityData", "cal_sabr_density_data", "plot_cal_sabr_density",
    "CalSabrDeltasData", "cal_sabr_deltas_data", "plot_cal_sabr_deltas",
    "CalBug15Data", "cal_bug15_data", "plot_cal_bug15",
    "CalBoxCurveData", "cal_box_curve_data", "plot_cal_box_curve",
]

_IV = "decimal implied vol per sqrt(year)"
_YEARS = "years (ACT/365F)"
_CUR = "currency per share"
_SYNTH = "synthetic data"


def _g(x: float) -> str:
    return f"{x:.6g}"


def _seq(xs: Sequence[float], fmt: str = ".4g") -> str:
    return " / ".join(format(float(x), fmt) for x in xs)


def _shape_check(obj: Any, rows: Sequence[str], shape: tuple[int, ...]) -> None:
    bad = [n for n in rows if getattr(obj, n).shape != shape]
    if bad:
        raise ValueError(f"{type(obj).__name__}: {bad} must have shape {shape}")


def _str_tuple(x: Any) -> tuple[str, ...]:
    return tuple(str(v) for v in x)


# --------------------------------------------------------------------------------------------- #
# smile fit: market vs model IV per slice and residuals (any fit result)
# --------------------------------------------------------------------------------------------- #
_SMILE_UNITS: Mapping[str, str] = MappingProxyType({
    "taus": f"{_YEARS}: fitted slice expiries (sorted)",
    "F": f"{_CUR}: forward of each slice",
    "slice_id": "index into taus per quote",
    "K": f"{_CUR}: quote strikes",
    "k": "forward log-moneyness ln(K/F) per quote",
    "market_iv": f"{_IV}: market (quote) implied vol",
    "model_iv": f"{_IV}: model implied vol at the quote (the fit's model_iv)",
    "iv_error": f"{_IV}: model_iv − market_iv per quote (the fit's iv_error)",
    "rmse_iv": f"{_IV}: per-slice unweighted RMS of iv_error",
    "grid_k": "forward log-moneyness ln(K/F) of the model curve (row = slice)",
    "grid_K": f"{_CUR}: strikes of the model curve (row = slice)",
    "grid_iv": f"{_IV}: fit.model_smile(grid_K, tau) (row = slice)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CalSmileFitData:
    """Market vs model implied vols of a fitted smile, per slice, and the residuals.

    Slices (m,): ``taus``, ``F``, ``rmse_iv``. Quotes (n,): ``slice_id`` (int), ``K``, ``k``, ``market_iv``,
    ``model_iv``, ``iv_error``. Model curve (m, g): ``grid_k``, ``grid_K``, ``grid_iv``. ``model_id``,
    ``scope`` ("joint" | "per_slice"), ``fit_type`` (the input's class name). Mixed ``measures``. Read-only.
    """

    taus: np.ndarray
    F: np.ndarray
    slice_id: np.ndarray
    K: np.ndarray
    k: np.ndarray
    market_iv: np.ndarray
    model_iv: np.ndarray
    iv_error: np.ndarray
    rmse_iv: np.ndarray
    grid_k: np.ndarray
    grid_K: np.ndarray
    grid_iv: np.ndarray
    model_id: str
    scope: str
    fit_type: str
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _SMILE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("taus", "F", "K", "k", "market_iv", "model_iv", "iv_error", "rmse_iv", "grid_k", "grid_K",
                     "grid_iv"), (), int_arrays=("slice_id",))
        m, n = self.taus.size, self.K.size
        _shape_check(self, ("taus", "F", "rmse_iv"), (m,))
        _shape_check(self, ("slice_id", "K", "k", "market_iv", "model_iv", "iv_error"), (n,))
        g = self.grid_K.shape[-1] if self.grid_K.ndim == 2 else -1
        _shape_check(self, ("grid_k", "grid_K", "grid_iv"), (m, g))


def _fit_results(fit: Any, name: str = "fit") -> tuple[list, str, str]:
    """(CalibrationResult children in slice order, model_id, scope) of any fit result."""
    from ..calibration.least_squares import CalibrationResult, SliceFits

    inner = fit.result if hasattr(fit, "result") and not isinstance(fit, (CalibrationResult, SliceFits)) else fit
    if isinstance(inner, CalibrationResult):
        return [inner], inner.model_id, inner.scope
    if isinstance(inner, SliceFits):
        return list(inner.results), inner.model_id, "per_slice"
    raise ValueError(f"{name} must be a fit result (CalibrationResult, SliceFits or a fit object with .result such "
                     f"as HestonFit, MertonFit, SABRFit), got {type(fit).__name__}")


def cal_smile_fit_data(fit, *, n_grid=61) -> CalSmileFitData:
    """Market vs model IV per slice and the residuals of any fit result.

    ``fit``: a ``CalibrationResult``, ``SliceFits`` or a fit object with ``.result`` (``HestonFit``,
    ``MertonFit``, ``SABRFit``); it must carry its model (``model_smile`` works). Quote fields come from the
    fit's own per-quote arrays (``K``, ``k``, ``market_iv``, ``model_iv``, ``iv_error``); the model curve is
    ``fit.model_smile(grid_K, tau)`` on ``n_grid`` (integer ≥ 2) log-moneyness points spanning each slice's
    quotes. At most eight slices. Raises ValueError naming the argument.
    """
    results, model_id, scope = _fit_results(fit)
    g = _count(n_grid, "n_grid", 2)
    taus, Fs, sid, K, k, miv, mod, err = [], [], [], [], [], [], [], []
    for res in results:
        st = np.asarray(res.slice_taus, float)
        for j, t in enumerate(st):
            taus.append(float(t))
            Fs.append(float(res.slice_F[j]))
        idx = np.searchsorted(st, np.asarray(res.tau, float))
        idx = np.clip(idx, 0, st.size - 1)
        base = len(taus) - st.size
        sid.append(base + idx)
        K.append(np.asarray(res.K, float))
        k.append(np.asarray(res.k, float))
        miv.append(np.asarray(res.market_iv, float))
        mod.append(np.asarray(res.model_iv, float))
        err.append(np.asarray(res.iv_error, float))
    t_arr = np.asarray(taus)
    order = np.argsort(t_arr, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    t_arr, F_arr = t_arr[order], np.asarray(Fs)[order]
    sid_a = rank[np.concatenate(sid)]
    K_a, k_a = np.concatenate(K), np.concatenate(k)
    miv_a, mod_a, err_a = np.concatenate(miv), np.concatenate(mod), np.concatenate(err)
    m = t_arr.size
    if m > 8:
        raise ValueError(f"fit has {m} slices; at most 8 can be drawn (categorical hues are never cycled)")
    grid_k = np.empty((m, g))
    grid_K = np.empty((m, g))
    grid_iv = np.empty((m, g))
    rmse = np.empty(m)
    for j in range(m):
        sel = sid_a == j
        ks = k_a[sel]
        lo, hi = float(np.min(ks)), float(np.max(ks))
        if hi <= lo:
            lo, hi = lo - 0.05, hi + 0.05
        grid_k[j] = np.linspace(lo, hi, g)
        grid_K[j] = F_arr[j] * np.exp(grid_k[j])
        grid_iv[j] = np.asarray(fit.model_smile(grid_K[j], float(t_arr[j])), dtype=float).reshape(g)
        e = err_a[sel]
        e = e[np.isfinite(e)]
        rmse[j] = float(np.sqrt(np.mean(e * e))) if e.size else math.nan
    label = "Q-model:" + model_id
    measures = {"market_iv": ("traded",), "model_iv": (label,), "grid_iv": (label,), "iv_error": (label, "traded"),
                "rmse_iv": (label, "traded")}
    caption = (
        f"Calibrated {model_id} smile ({scope} fit, {type(fit).__name__}): market implied vols (dots) and the "
        f"model smile (lines) per expiry τ = {_seq(t_arr)} y (forwards {_seq(F_arr, '.6g')}), with the model − "
        f"market IV residuals below; {K_a.size} quotes; per-slice RMS IV error {_seq(rmse, '.3g')} (decimal "
        f"vol); measures: market 'traded', model '{label}'")
    diag = {"model_id": model_id, "scope": scope, "fit_type": type(fit).__name__, "n_quotes": int(K_a.size),
            "kernel": "fit.model_smile (the fitted model; never re-implemented)"}
    return CalSmileFitData(taus=t_arr, F=F_arr, slice_id=sid_a, K=K_a, k=k_a, market_iv=miv_a, model_iv=mod_a,
                           iv_error=err_a, rmse_iv=rmse, grid_k=grid_k, grid_K=grid_K, grid_iv=grid_iv,
                           model_id=model_id, scope=scope, fit_type=type(fit).__name__, caption=caption,
                           measures=measures, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# identifiability: joint Heston vs per slice (HP-30)
# --------------------------------------------------------------------------------------------- #
_HESTON_NAMES = ("kappa", "theta", "xi", "rho", "v0")
_ID_UNITS: Mapping[str, str] = MappingProxyType({
    "taus": f"{_YEARS}: slice expiries of the quote set",
    "params": "the Heston parameters at which J is evaluated, in param_names order (κ per year, θ and v0 "
              "annualized variance, ξ per sqrt(year), ρ dimensionless)",
    "cond_joint": "dimensionless: cond_n of the joint design (all five free, every slice)",
    "cond_slice_free": "dimensionless: cond_n per slice, all five parameters free",
    "cond_slice_fixed": "dimensionless: cond_n per slice with fixed_per_slice held",
    "se_joint": "parameter units: noise-sandwich SE per parameter, joint design",
    "se_slice_free": "parameter units: SE per (slice, parameter), all five free",
    "se_slice_fixed": "parameter units: SE per (slice, parameter), NaN for the held parameters",
    "rel_se_joint": "dimensionless: se_joint / |params|",
    "rel_se_slice_free": "dimensionless: se_slice_free / |params|",
    "rel_se_slice_fixed": "dimensionless: se_slice_fixed / |params|",
    "cond_warn": "dimensionless: COND_WARN, the weak-identification threshold on cond_n [H]",
    "noise_sd": "decimal vol (noise_space 'iv') or currency per share ('price'): iid quote noise sd",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CalIdentifiabilityData:
    """Heston identifiability: cond_n and relative SEs of the joint design vs single slices (HP-30).

    ``param_names`` (5); ``params`` (5,); ``taus`` (m,); ``cond_joint``; ``cond_slice_free`` and
    ``cond_slice_fixed`` (m,); ``se_joint`` / ``rel_se_joint`` (5,); ``se_slice_free`` / ``se_slice_fixed`` and
    their relative versions (m, 5) (NaN for the held parameters); ``cond_warn``; ``noise_sd``,
    ``noise_space``, ``fixed_per_slice``. Measure "Q-model:heston". Read-only.
    """

    param_names: tuple[str, ...]
    params: np.ndarray
    taus: np.ndarray
    cond_joint: float
    cond_slice_free: np.ndarray
    cond_slice_fixed: np.ndarray
    se_joint: np.ndarray
    se_slice_free: np.ndarray
    se_slice_fixed: np.ndarray
    rel_se_joint: np.ndarray
    rel_se_slice_free: np.ndarray
    rel_se_slice_fixed: np.ndarray
    cond_warn: float
    noise_sd: float
    noise_space: str
    fixed_per_slice: tuple[str, ...]
    caption: str
    measure: str = "Q-model:heston"
    units: Mapping[str, str] = field(default_factory=lambda: _ID_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("params", "taus", "cond_slice_free", "cond_slice_fixed", "se_joint", "se_slice_free",
                     "se_slice_fixed", "rel_se_joint", "rel_se_slice_free", "rel_se_slice_fixed"),
              ("cond_joint", "cond_warn", "noise_sd"))
        p, m = len(self.param_names), self.taus.size
        _shape_check(self, ("params", "se_joint", "rel_se_joint"), (p,))
        _shape_check(self, ("cond_slice_free", "cond_slice_fixed"), (m,))
        _shape_check(self, ("se_slice_free", "se_slice_fixed", "rel_se_slice_free", "rel_se_slice_fixed"), (m, p))


def _heston_mapping(params: Any) -> dict[str, float]:
    if isinstance(params, Mapping):
        src = params
    elif all(hasattr(params, n) for n in _HESTON_NAMES):
        meas = getattr(params, "measure", None)
        if isinstance(meas, str) and not meas.startswith("Q"):
            raise ValueError(f"params must be risk-neutral (Q) Heston parameters, got measure {meas!r}")
        src = {n: getattr(params, n) for n in _HESTON_NAMES}
    else:
        raise ValueError(f"params must be a HestonParams or a mapping over {_HESTON_NAMES}, got "
                         f"{type(params).__name__}")
    missing = [n for n in _HESTON_NAMES if n not in src]
    if missing:
        raise ValueError(f"params is missing {missing}")
    return {n: _scalar(src[n], f"params[{n!r}]") for n in _HESTON_NAMES}


def _se_row(rep: Any, names: Sequence[str]) -> np.ndarray:
    return np.array([float(rep.se[n]) if n in rep.se else math.nan for n in names], dtype=float)


def cal_identifiability_data(quotes, params, *, noise_sd=0.005, noise_space="iv",
                             fixed_per_slice=("kappa", "theta"), quad_tol=1e-12) -> CalIdentifiabilityData:
    """cond_n and noise-sandwich SEs of Heston on ``quotes``: the joint design vs each single slice.

    ``quotes``: a ``calibration.least_squares.QuoteSet`` (its weights are used). ``params``: a Q
    ``HestonParams`` or a mapping over (kappa, theta, xi, rho, v0) inside ``calibration.heston.HESTON_BOUNDS``.
    ``noise_sd`` > 0 in ``noise_space`` ("iv" | "price"). Each number is one
    ``calibration.least_squares.identifiability`` call on a ``CalibrationProblem`` with
    ``calibration.heston.heston_model(quad_tol=quad_tol)`` (never re-implemented): the joint problem, each
    slice (``quotes.select([j])``) with all five free, and each slice with ``fixed_per_slice`` held at
    ``params`` (default κ, θ: the FT1 per-slice scope). Relative SE = SE/|θ|. Raises ValueError naming the
    argument.
    """
    from ..calibration.heston import heston_model
    from ..calibration.least_squares import COND_WARN, CalibrationProblem, QuoteSet, identifiability

    if not isinstance(quotes, QuoteSet):
        raise ValueError(f"quotes must be a QuoteSet, got {type(quotes).__name__}")
    p = _heston_mapping(params)
    sd = _scalar(noise_sd, "noise_sd", positive=True)
    if noise_space not in ("iv", "price"):
        raise ValueError(f"noise_space must be 'iv' or 'price', got {noise_space!r}")
    if isinstance(fixed_per_slice, str):
        fixed_per_slice = (fixed_per_slice,)
    fixed_names = tuple(fixed_per_slice)
    bad = [n for n in fixed_names if n not in _HESTON_NAMES]
    if bad or len(set(fixed_names)) != len(fixed_names) or not 0 < len(fixed_names) < len(_HESTON_NAMES):
        raise ValueError(f"fixed_per_slice must name 1 to 4 distinct Heston parameters, got {fixed_per_slice!r}")
    spec = heston_model(quad_tol=quad_tol)
    names = _HESTON_NAMES
    pv = np.array([p[n] for n in names])

    def report(q, fixed=None):
        prob = CalibrationProblem(quotes=q, model=spec, fixed=fixed or {})
        return identifiability(prob, p, noise_sd=sd, noise_space=noise_space)

    joint = report(quotes)
    m = int(quotes.n_slices)
    cond_free, cond_fixed = np.empty(m), np.empty(m)
    se_free, se_fixed = np.empty((m, 5)), np.empty((m, 5))
    weak_free, weak_fixed = [], []
    for j in range(m):
        qj = quotes.select([j])
        rf = report(qj)
        rx = report(qj, {n: p[n] for n in fixed_names})
        cond_free[j], cond_fixed[j] = rf.cond_n, rx.cond_n
        se_free[j], se_fixed[j] = _se_row(rf, names), _se_row(rx, names)
        weak_free.append(bool(rf.weakly_identified))
        weak_fixed.append(bool(rx.weakly_identified))
    se_joint = _se_row(joint, names)
    scale = np.abs(pv)
    taus = np.asarray(quotes.taus, float)
    caption = (
        f"Heston identifiability on {_SYNTH} ({quotes.n} quotes, {m} expiries τ = {_seq(taus)} y, "
        f"{quotes.weights_kind} weights): column-normalized condition number cond_n of the residual Jacobian "
        f"(left; COND_WARN {COND_WARN:g}) and relative noise-sandwich SE = SE/|θ| under iid {noise_space} noise "
        f"sd {sd:g} (right), joint (all five parameters over every slice) vs single slices with all five free vs "
        f"single slices with {', '.join(fixed_names)} held; at κ {p['kappa']:g}, θ {p['theta']:g}, ξ {p['xi']:g}, "
        f"ρ {p['rho']:g}, v0 {p['v0']:g}; joint cond_n {joint.cond_n:.4g}; per-slice five-free cond_n "
        f"{_seq(cond_free)}; held cond_n {_seq(cond_fixed)} (ERRATA HP-30: fit Heston jointly or fix κ, θ per "
        f"slice); measure Q-model:heston")
    diag = {"kernel": "calibration.least_squares.identifiability on calibration.heston.heston_model",
            "weakly_identified_joint": bool(joint.weakly_identified),
            "weakly_identified_slice_free": tuple(weak_free), "weakly_identified_slice_fixed": tuple(weak_fixed),
            "unidentified_joint": tuple(joint.unidentified), "quad_tol": float(quad_tol),
            "weights_kind": quotes.weights_kind, "n_quotes": int(quotes.n)}
    with np.errstate(divide="ignore", invalid="ignore"):
        rel_j, rel_f, rel_x = se_joint / scale, se_free / scale, se_fixed / scale
    return CalIdentifiabilityData(
        param_names=names, params=pv, taus=taus, cond_joint=float(joint.cond_n), cond_slice_free=cond_free,
        cond_slice_fixed=cond_fixed, se_joint=se_joint, se_slice_free=se_free, se_slice_fixed=se_fixed,
        rel_se_joint=rel_j, rel_se_slice_free=rel_f, rel_se_slice_fixed=rel_x, cond_warn=float(COND_WARN),
        noise_sd=sd, noise_space=noise_space, fixed_per_slice=fixed_names, caption=caption, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# SABR: fit and risk-neutral density per slice (SB10)
# --------------------------------------------------------------------------------------------- #
_DENS_UNITS: Mapping[str, str] = MappingProxyType({
    "taus": f"{_YEARS}: fitted slice expiries",
    "F": f"{_CUR}: forward per slice",
    "r": "continuous rate per slice, decimal per year: −ln(DF)/τ",
    "K": f"{_CUR}: interior grid strikes of density_check (row = slice)",
    "density": "per currency per share: e^(rT) ∂²C/∂K² (risk-neutral density of K; row = slice)",
    "min_density": "per currency per share: minimum density per slice",
    "mass": "dimensionless: trapezoid integral of the density over the grid per slice",
    "passed": "bool per slice: no negative and no NaN density",
    "alpha": "SABR α per slice (F^(1−β) units)",
    "rho": "SABR ρ per slice (dimensionless)",
    "nu": "SABR ν per slice (annualized vol-of-vol, decimal)",
    "beta": "SABR β (dimensionless, fixed in the fit)",
    "span": "dimensionless: grid half-width in ATM standard deviations σ_ATM sqrt(T)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CalSabrDensityData:
    """A SABR fit (``smile``: its ``CalSmileFitData``) and the risk-neutral density of each fitted slice.

    Per slice (m,): ``taus``, ``F``, ``r``, ``alpha``, ``rho``, ``nu``, ``min_density``, ``mass``, ``passed``
    (bool); grids (m, n − 2): ``K``, ``density`` (NaN rows for slices without parameters). ``beta``, ``span``.
    Measure "Q-model:sabr". Read-only.
    """

    smile: CalSmileFitData
    taus: np.ndarray
    F: np.ndarray
    r: np.ndarray
    K: np.ndarray
    density: np.ndarray
    min_density: np.ndarray
    mass: np.ndarray
    passed: np.ndarray
    alpha: np.ndarray
    rho: np.ndarray
    nu: np.ndarray
    beta: float
    span: float
    caption: str
    measure: str = "Q-model:sabr"
    units: Mapping[str, str] = field(default_factory=lambda: _DENS_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "passed", _ro(self.passed, bool))
        _seal(self, ("taus", "F", "r", "K", "density", "min_density", "mass", "alpha", "rho", "nu"),
              ("beta", "span"))
        m = self.taus.size
        _shape_check(self, ("taus", "F", "r", "min_density", "mass", "passed", "alpha", "rho", "nu"), (m,))
        if self.K.ndim != 2 or self.K.shape[0] != m or self.density.shape != self.K.shape:
            raise ValueError(f"CalSabrDensityData: K and density must have shape ({m}, n_grid)")


def cal_sabr_density_data(fit, *, span=6.0, n=401) -> CalSabrDensityData:
    """SABR smile fit and the risk-neutral density of each fitted slice.

    ``fit``: a ``calibration.sabr.SABRFit``. Per slice with parameters: ``vol.sabr.density_check(F, τ, r,
    α, β, ρ, ν, span=span, n=n, warn=False)`` with r = −ln(DF)/τ (the grid without the quote strikes, so
    every slice has n − 2 interior nodes); a slice without parameters gives NaN rows and ``passed`` False.
    The smile panel is ``cal_smile_fit_data(fit)``. ``span`` > 0, ``n`` an integer ≥ 3.
    """
    from ..calibration.sabr import SABRFit
    from ..vol import sabr as _sabr

    if not isinstance(fit, SABRFit):
        raise ValueError(f"fit must be a SABRFit (from calibration.sabr.fit_smile), got {type(fit).__name__}")
    span_v = _scalar(span, "span", positive=True)
    n_v = _count(n, "n", 3)
    smile = cal_smile_fit_data(fit)
    children = list(fit.result.results)
    m = len(children)
    nd = n_v - 2
    taus, Fs, rs = np.empty(m), np.empty(m), np.empty(m)
    K, dens = np.full((m, nd), np.nan), np.full((m, nd), np.nan)
    dmin, mass = np.full(m, np.nan), np.full(m, np.nan)
    passed = np.zeros(m, dtype=bool)
    a, rh, nu = np.full(m, np.nan), np.full(m, np.nan), np.full(m, np.nan)
    codes = []
    for j, (child, prm) in enumerate(zip(children, fit.params)):
        t = float(child.slice_taus[0])
        F = float(child.slice_F[0])
        r = -math.log(float(child.slice_DF[0])) / t
        taus[j], Fs[j], rs[j] = t, F, r
        if prm is None:
            codes.append("no_parameters")
            continue
        a[j], rh[j], nu[j] = prm.alpha, prm.rho, prm.nu
        dc = _sabr.density_check(F, t, r, prm.alpha, prm.beta, prm.rho, prm.nu, span=span_v, n=n_v, warn=False)
        codes.append(str(dc.diagnostics["code"]))
        if dc.K.size == nd:
            K[j], dens[j] = dc.K, dc.density
        dmin[j], mass[j], passed[j] = dc.min_density, dc.mass, bool(dc.passed)
    caption = (
        f"SABR smile fit on {_SYNTH} (β {fit.beta:g} fixed, mode '{fit.mode}'): market vs Hagan implied vols per "
        f"expiry τ = {_seq(taus)} y (left) and the implied risk-neutral density e^(rT)∂²C/∂K² on ±{span_v:g} ATM "
        f"standard deviations ({n_v} grid points; right); fitted α {_seq(a)}, ρ {_seq(rh)}, ν {_seq(nu)}; density "
        f"check {', '.join(codes)}; minimum density {_seq(dmin, '.3g')}; mass {_seq(mass, '.6f')}; measure "
        f"Q-model:sabr")
    diag = {"kernel": "vol.sabr.density_check (warn=False; quote strikes not added)", "codes": tuple(codes),
            "mode": fit.mode, "fit_warnings": tuple(fit.warnings)}
    return CalSabrDensityData(smile=smile, taus=taus, F=Fs, r=rs, K=K, density=dens, min_density=dmin, mass=mass,
                              passed=passed, alpha=a, rho=rh, nu=nu, beta=float(fit.beta), span=span_v,
                              caption=caption, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# SABR deltas: the four conventions vs K (SB6, MS-09)
# --------------------------------------------------------------------------------------------- #
_DELTA_UNITS: Mapping[str, str] = MappingProxyType({
    "K": f"{_CUR}: strike grid",
    "deltas": "dimensionless: dV/dF of the discounted forward-based price per convention (row = convention)",
    "sigma_b": f"{_IV}: Hagan lognormal vol σ_B(K, F)",
    "F": f"{_CUR}: forward",
    "T": _YEARS,
    "r": "continuous rate, decimal per year (discounting only)",
    "alpha": "SABR α (F^(1−β) units)",
    "beta": "SABR β (dimensionless)",
    "rho": "SABR ρ (dimensionless)",
    "nu": "SABR ν (annualized vol-of-vol, decimal)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CalSabrDeltasData:
    """SABR deltas under the four conventions of ``vol.sabr.DELTA_CONVENTIONS`` against the strike.

    ``K`` (n,); ``conventions`` (4); ``deltas`` (4, n), row c = ``sabr.price(..., greeks=True,
    delta_convention=conventions[c]).greeks.delta``; ``sigma_b`` (n,); scalars F, T, r, alpha, beta, rho, nu;
    ``right``. Measure "Q-model:sabr". Read-only.
    """

    K: np.ndarray
    conventions: tuple[str, ...]
    deltas: np.ndarray
    sigma_b: np.ndarray
    F: float
    T: float
    r: float
    alpha: float
    beta: float
    rho: float
    nu: float
    right: str
    series_labels: Mapping[str, str]
    caption: str
    measure: str = "Q-model:sabr"
    units: Mapping[str, str] = field(default_factory=lambda: _DELTA_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("K", "deltas", "sigma_b"), ("F", "T", "r", "alpha", "beta", "rho", "nu"))
        _shape_check(self, ("sigma_b",), self.K.shape)
        _shape_check(self, ("deltas",), (len(self.conventions),) + self.K.shape)
        object.__setattr__(self, "series_labels", MappingProxyType(
            {str(k): str(v) for k, v in self.series_labels.items()}))


_DELTA_LABELS = MappingProxyType({
    "alpha_fixed": "α-fixed (Hagan): ∂V/∂F at fixed α",
    "atm_fixed": "σ_ATM-fixed: α re-solved to hold σ_ATM",
    "sticky_strike": "sticky-strike: Black delta at fixed σ_B",
    "bartlett": "Bartlett: α moves with F (ρν/F^β)",
})


def cal_sabr_deltas_data(*, F=0.05, T=2.0, r=0.0, alpha=0.03, beta=0.5, rho=-0.3, nu=0.4, K=None,
                         right="call") -> CalSabrDeltasData:
    """SABR deltas of a European option under the four conventions against K.

    Defaults: the MS-09 set (F .05, T 2, r 0, α .03, β .5, ρ −.3, ν .4), where all four conventions differ.
    ``K=None`` uses F·linspace(0.6, 1.6, 101); otherwise a strictly increasing array of finite strikes > 0.
    Each row is one ``vol.sabr.price(F, K, T, r, α, β, ρ, ν, right, greeks=True, delta_convention=c)`` call
    (never re-implemented). Raises ValueError naming the argument.
    """
    from ..vol import sabr as _sabr

    F = _scalar(F, "F", positive=True)
    T = _scalar(T, "T", positive=True)
    r = _scalar(r, "r")
    alpha = _scalar(alpha, "alpha", positive=True)
    beta = _scalar(beta, "beta")
    rho = _scalar(rho, "rho")
    nu = _scalar(nu, "nu")
    if right not in ("call", "put"):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    if K is None:
        Kg = F * np.linspace(0.6, 1.6, 101)
        k_note = "default: F·linspace(0.6, 1.6, 101)"
    else:
        Kg = _vector(K, "K")
        if not np.all(Kg > 0.0):
            raise ValueError("K must be > 0")
        if not np.all(np.diff(Kg) > 0.0):
            raise ValueError("K must be strictly increasing (a plot axis)")
        k_note = "caller"
    convs = tuple(_sabr.DELTA_CONVENTIONS)
    rows = []
    sig = None
    for c in convs:
        res = _sabr.price(F, Kg, T, r, alpha, beta, rho, nu, right, greeks=True, delta_convention=c)
        rows.append(np.asarray(res.greeks.delta, dtype=float).reshape(Kg.shape))
        if sig is None:
            sig = np.asarray(res.diagnostics["sigma_b"], dtype=float).reshape(Kg.shape)
    deltas = np.vstack(rows)
    labels = {c: _DELTA_LABELS.get(c, c) for c in convs}
    i_atm = int(np.argmin(np.abs(Kg - F)))
    at = ", ".join(f"{c} {deltas[j, i_atm]:.4f}" for j, c in enumerate(convs))
    caption = (
        f"SABR {right} deltas under four conventions vs strike K ∈ [{Kg[0]:.6g}, {Kg[-1]:.6g}] ({Kg.size} "
        f"points): forward F {F:g}, T {T:g} y, r {r:g}, α {alpha:g}, β {beta:g}, ρ {rho:g}, ν {nu:g} (the MS-09 "
        f"parameter set by default); near K = F ({Kg[i_atm]:.6g}): {at}; the right panel shows each convention "
        f"minus the sticky-strike (Black) delta; vol.sabr.price, measure Q-model:sabr")
    diag = {"kernel": "vol.sabr.price(..., greeks=True, delta_convention=c)", "K_grid": k_note,
            "atm_index": i_atm}
    return CalSabrDeltasData(K=Kg, conventions=convs, deltas=deltas, sigma_b=sig, F=F, T=T, r=r, alpha=alpha,
                             beta=beta, rho=rho, nu=nu, right=right, series_labels=labels, caption=caption,
                             diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# bug #15: SE(σ) by quote design (FT-G5, MS-34)
# --------------------------------------------------------------------------------------------- #
_MERTON_NAMES = ("sigma", "lam", "mu_j", "delta")
_BUG15_ESTIMATORS = ("single_price_unit", "single_iv_vega", "multi_iv_vega")
_BUG15_LABELS = MappingProxyType({
    "single_price_unit": "single expiry, ITM-heavy calls, price space, unit weights",
    "single_iv_vega": "single expiry, same calls, IV space, vega weights",
    "multi_iv_vega": "multi-expiry OTM, IV space, vega weights",
})
_BUG15_UNITS: Mapping[str, str] = MappingProxyType({
    "params": "Merton parameters (σ decimal per sqrt(year), λ per year, μ_J and δ decimal log-jump)",
    "se": "parameter units: noise-sandwich SE per (estimator, noise kind, parameter)",
    "se_sigma": "decimal vol per sqrt(year): SE(σ) per (estimator, noise kind)",
    "ratio_sigma": "dimensionless: SE(σ) single_price_unit / SE(σ) multi_iv_vega per noise kind",
    "noise_sd": "per noise kind: currency per share (price, tick/sqrt(12)) and decimal vol (iv)",
    "tick": f"{_CUR}: price tick (iid uniform rounding noise sd = tick/sqrt(12))",
    "iv_noise": f"{_IV}: iid IV noise sd",
    "n_single": "count: single-expiry quotes",
    "n_multi": "count: multi-expiry quotes",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CalBug15Data:
    """Bug #15 through the quote design (FT-G5): sandwich SEs of three Merton estimators under two noises.

    ``estimators`` (3), ``noise_kinds`` ("price", "iv"), ``param_names`` (4); ``params`` (4,); ``se`` (3, 2, 4);
    ``se_sigma`` (3, 2); ``ratio_sigma`` (2,); ``noise_sd`` (2,); ``tick``, ``iv_noise``; ``n_single``,
    ``n_multi``. Measure "Q-model:merton". Read-only.
    """

    estimators: tuple[str, ...]
    noise_kinds: tuple[str, ...]
    param_names: tuple[str, ...]
    params: np.ndarray
    se: np.ndarray
    se_sigma: np.ndarray
    ratio_sigma: np.ndarray
    noise_sd: np.ndarray
    tick: float
    iv_noise: float
    n_single: int
    n_multi: int
    series_labels: Mapping[str, str]
    caption: str
    measure: str = "Q-model:merton"
    units: Mapping[str, str] = field(default_factory=lambda: _BUG15_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("params", "se", "se_sigma", "ratio_sigma", "noise_sd"), ("tick", "iv_noise"),
              ("n_single", "n_multi"))
        e, k, p = len(self.estimators), len(self.noise_kinds), len(self.param_names)
        _shape_check(self, ("se",), (e, k, p))
        _shape_check(self, ("se_sigma",), (e, k))
        _shape_check(self, ("ratio_sigma", "noise_sd"), (k,))
        object.__setattr__(self, "series_labels", MappingProxyType(
            {str(a): str(b) for a, b in self.series_labels.items()}))


def _reweight(q: Any, weights: str) -> Any:
    from ..calibration.least_squares import QuoteSet

    return QuoteSet.from_arrays(tau=q.tau, K=q.K, F=q.F, DF=q.DF, right=q.right, iv=q.iv, S=q.S, weights=weights,
                                asof=q.asof, underlying=q.underlying, snapshot_id=q.snapshot_id)


def cal_bug15_data(single, multi, params, *, tick=0.05, iv_noise=0.01) -> CalBug15Data:
    """FT-G5: SE of the Merton estimators by quote design under declared iid noise (ERRATA MS-34).

    ``single``: a ``QuoteSet`` of single-expiry (ITM-heavy) quotes; ``multi``: a ``QuoteSet`` of
    multi-expiry OTM quotes (their weights are replaced: unit / vega per estimator). ``params``: a mapping
    over (sigma, lam, mu_j, delta) (the truth at which the Jacobians are taken). Each SE is one
    ``identifiability(CalibrationProblem(quotes, merton_model(), space=...), params, noise_sd=...,
    noise_space=...)`` call: estimators single/price/unit, single/IV/vega and multi/IV/vega; noises iid price
    tick/√12 and iid IV ``iv_noise``. Raises ValueError naming the argument.
    """
    from ..calibration.least_squares import CalibrationProblem, QuoteSet, identifiability
    from ..calibration.merton import merton_model

    for name, q in (("single", single), ("multi", multi)):
        if not isinstance(q, QuoteSet):
            raise ValueError(f"{name} must be a QuoteSet, got {type(q).__name__}")
    if not isinstance(params, Mapping):
        raise ValueError(f"params must be a mapping over {_MERTON_NAMES}, got {type(params).__name__}")
    missing = [n for n in _MERTON_NAMES if n not in params]
    if missing:
        raise ValueError(f"params is missing {missing}")
    p = {n: _scalar(params[n], f"params[{n!r}]") for n in _MERTON_NAMES}
    tick_v = _scalar(tick, "tick", positive=True)
    ivn = _scalar(iv_noise, "iv_noise", positive=True)
    sds = {"price": tick_v / math.sqrt(12.0), "iv": ivn}
    spec = merton_model()
    designs = {"single_price_unit": (_reweight(single, "unit"), "price"),
               "single_iv_vega": (_reweight(single, "vega"), "iv"),
               "multi_iv_vega": (_reweight(multi, "vega"), "iv")}
    kinds = ("price", "iv")
    se = np.empty((3, 2, 4))
    for i, est in enumerate(_BUG15_ESTIMATORS):
        q, space = designs[est]
        prob = CalibrationProblem(quotes=q, model=spec, space=space)
        for j, kind in enumerate(kinds):
            rep = identifiability(prob, p, noise_sd=sds[kind], noise_space=kind)
            se[i, j] = [float(rep.se[n]) for n in _MERTON_NAMES]
    se_sigma = se[:, :, 0]
    ratio = se_sigma[0] / se_sigma[2]
    caption = (
        f"Bug #15 is a quote-design problem (ERRATA MS-34): noise-sandwich SE(σ) of the Merton fit at σ "
        f"{p['sigma']:g}, λ {p['lam']:g}, μ_J {p['mu_j']:g}, δ {p['delta']:g} on {_SYNTH}, for three estimators "
        f"({single.n} single-expiry calls τ = {_seq(single.taus)} y; {multi.n} multi-expiry OTM quotes τ = "
        f"{_seq(multi.taus)} y) under iid price noise tick/sqrt(12) (tick {tick_v:g}) and iid IV noise sd "
        f"{ivn:g}; single-expiry price space / multi-expiry IV space = {_seq(ratio, '.3g')} (price / IV noise); "
        f"measure Q-model:merton")
    diag = {"kernel": "calibration.least_squares.identifiability on calibration.merton.merton_model",
            "spaces": {k: v[1] for k, v in designs.items()}}
    return CalBug15Data(estimators=_BUG15_ESTIMATORS, noise_kinds=kinds, param_names=_MERTON_NAMES,
                        params=np.array([p[n] for n in _MERTON_NAMES]), se=se, se_sigma=se_sigma, ratio_sigma=ratio,
                        noise_sd=np.array([sds[k] for k in kinds]), tick=tick_v, iv_noise=ivn, n_single=single.n,
                        n_multi=multi.n, series_labels=dict(_BUG15_LABELS), caption=caption, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# box rates: two-sided points, box zero curves and the deviation by tenor (BX8, HP-10)
# --------------------------------------------------------------------------------------------- #
_RATE = "continuous rate, decimal per year (ACT/365F)"
_BOX_UNITS: Mapping[str, str] = MappingProxyType({
    "tau": f"{_YEARS}: box tenor between the premium and payoff settlements",
    "rate_bid": f"{_RATE}: borrow rate from the bid package price, −ln(B_bid/D)/τ",
    "rate_mid": f"{_RATE}: mid rate",
    "rate_ask": f"{_RATE}: lend rate from the ask package price",
    "grid_tau": f"{_YEARS}: tenor grid of the curves",
    "curve_bid": f"{_RATE}: box bid zero curve on grid_tau (NaN when the side has no pillar)",
    "curve_mid": f"{_RATE}: box mid zero curve on grid_tau",
    "curve_ask": f"{_RATE}: box ask zero curve on grid_tau",
    "ref_zero": f"{_RATE}: reference curve zero rates on grid_tau (row = curve)",
    "delta_bid": f"{_RATE}: r_bid − curve.zero(τ) per (curve, point)",
    "delta_mid": f"{_RATE}: r_mid − curve.zero(τ) per (curve, point)",
    "delta_ask": f"{_RATE}: r_ask − curve.zero(τ) per (curve, point)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class CalBoxCurveData:
    """Two-sided box rates, the box zero curves and their deviation from reference curves by tenor.

    Points (n,): ``tau``, ``rate_bid``, ``rate_mid``, ``rate_ask``; grid (g,): ``grid_tau``, ``curve_bid``,
    ``curve_mid``, ``curve_ask``; ``ref_names`` (c); ``ref_zero`` (c, g); ``delta_bid`` / ``delta_mid`` /
    ``delta_ask`` (c, n) from ``theo_deviation``. Mixed ``measures``. Read-only.
    """

    tau: np.ndarray
    rate_bid: np.ndarray
    rate_mid: np.ndarray
    rate_ask: np.ndarray
    grid_tau: np.ndarray
    curve_bid: np.ndarray
    curve_mid: np.ndarray
    curve_ask: np.ndarray
    ref_names: tuple[str, ...]
    ref_zero: np.ndarray
    delta_bid: np.ndarray
    delta_mid: np.ndarray
    delta_ask: np.ndarray
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _BOX_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("tau", "rate_bid", "rate_mid", "rate_ask", "grid_tau", "curve_bid", "curve_mid", "curve_ask",
                     "ref_zero", "delta_bid", "delta_mid", "delta_ask"), ())
        n, g, c = self.tau.size, self.grid_tau.size, len(self.ref_names)
        _shape_check(self, ("rate_bid", "rate_mid", "rate_ask"), (n,))
        _shape_check(self, ("curve_bid", "curve_mid", "curve_ask"), (g,))
        _shape_check(self, ("ref_zero",), (c, g))
        _shape_check(self, ("delta_bid", "delta_mid", "delta_ask"), (c, n))


def cal_box_curve_data(points, curves, *, curve_measures=None, n_grid=121) -> CalBoxCurveData:
    """Box rate points, the box bid / mid / ask zero curves and the deviation from reference curves.

    ``points``: ``rates.box_spreads.BoxRatePoint`` objects sharing one premium settlement (``box_curves``
    rule); ``curves``: a non-empty mapping name -> ``core.curves.DiscountCurve`` (read from the premium
    settlement, ``theo_deviation`` with ``curve_origin=None``); ``curve_measures`` as ``theo_deviation``.
    The curves are drawn on ``n_grid`` (integer ≥ 2) tenors linspace(τ_min/2, τ_max). Every number comes from
    ``box_curves`` / ``theo_deviation`` / ``DiscountCurve.zero`` (never re-implemented).
    """
    from ..rates.box_spreads import box_curves, theo_deviation

    pts = tuple(points) if not isinstance(points, (str, bytes)) else points
    if not isinstance(pts, tuple) or not pts:
        raise ValueError("points must be a non-empty sequence of BoxRatePoint")
    g = _count(n_grid, "n_grid", 2)
    bc = box_curves(pts)
    dev = theo_deviation(pts, curves, curve_measures=curve_measures)
    order = np.argsort([p.tau for p in pts], kind="stable")
    srt = [pts[i] for i in order]
    tau = np.array([p.tau for p in srt], dtype=float)
    rb, rm, ra = (np.array([getattr(p, f"rate_{s}") for p in srt], dtype=float) for s in ("bid", "mid", "ask"))
    grid = np.linspace(0.5 * float(tau.min()), float(tau.max()), g)

    def zero(curve):
        return np.full(g, np.nan) if curve is None else np.asarray(curve.zero(grid), dtype=float).reshape(g)

    names = tuple(dev.curve_names)
    ref = np.vstack([np.asarray(curves[nm].zero(grid), dtype=float).reshape(g) for nm in names])
    dev_tau = np.asarray(dev.tau, dtype=float)
    perm = np.argsort(dev_tau, kind="stable")
    dbid, dmid, dask = (np.asarray(getattr(dev, f"delta_{s}"), dtype=float)[:, perm] for s in ("bid", "mid", "ask"))
    curve_labels = dict(dev.diagnostics.get("curve_measures", {}))
    ref_labels = tuple(sorted({str(v) for v in curve_labels.values()})) or ("traded",)
    measures = {"rate_bid": ("traded",), "rate_mid": ("traded",), "rate_ask": ("traded",),
                "curve_bid": ("Q-model-free",), "curve_mid": ("Q-model-free",), "curve_ask": ("Q-model-free",),
                "ref_zero": ref_labels, "delta_bid": tuple(dev.measures["delta_bid"]),
                "delta_mid": tuple(dev.measures["delta_mid"]), "delta_ask": tuple(dev.measures["delta_ask"])}
    caption = (
        f"Box-spread rates on {_SYNTH}: two-sided rates r = −ln(B/D)/τ (bid = borrow, ask = lend) at "
        f"{tau.size} tenors τ = {_seq(tau, '.4f')} y with the log-linear box zero curves (left), and the "
        f"deviation r_box − curve zero by tenor against {', '.join(names)} (right; continuous ACT/365F on both "
        f"sides, ERRATA HP-10); mid deviation {', '.join(_seq(dmid[i], '.3e') for i in range(len(names)))}; "
        f"measures: box rates 'traded', box curves 'Q-model-free', reference {', '.join(ref_labels)}")
    diag = {"kernel": "rates.box_spreads.box_curves / theo_deviation; core.curves.DiscountCurve.zero",
            "origin": str(bc.origin), "curve_measures": curve_labels, "mode": dev.diagnostics.get("mode"),
            "tiers": tuple(p.tier for p in srt)}
    return CalBoxCurveData(tau=tau, rate_bid=rb, rate_mid=rm, rate_ask=ra, grid_tau=grid, curve_bid=zero(bc.bid),
                           curve_mid=zero(bc.mid), curve_ask=zero(bc.ask), ref_names=names, ref_zero=ref,
                           delta_bid=dbid, delta_mid=dmid, delta_ask=dask, caption=caption, measures=measures,
                           diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def _percent(ax: Any, which: str = "y", decimals: int | None = None) -> None:
    """Decimal values shown as percent tick labels (display only; the data stay decimal)."""
    from .._util.compat import require_extra

    ticker = require_extra("matplotlib.ticker")
    axis = ax.yaxis if which == "y" else ax.xaxis
    axis.set_major_formatter(ticker.PercentFormatter(xmax=1.0, decimals=decimals))


def _smile_panels(ax: Any, axr: Any, s: CalSmileFitData, PALETTE: Any, INK: Any, x: str = "k") -> None:
    hues = _hues(PALETTE, s.taus.size, "slices")
    for j, t in enumerate(s.taus):
        sel = s.slice_id == j
        xs = s.k[sel] if x == "k" else s.K[sel]
        xg = s.grid_k[j] if x == "k" else s.grid_K[j]
        ax.plot(xg, s.grid_iv[j], color=hues[j], lw=1.8, zorder=3, gid=f"line:model:{j}",
                label=f"τ = {t:.4g}: model")
        ax.plot(xs, s.market_iv[sel], "o", color=hues[j], ms=5, mec=INK["surface"], mew=1.0, zorder=4,
                gid=f"point:market:{j}")
        if axr is not None:
            axr.plot(xs, s.iv_error[sel], "o-", color=hues[j], ms=4, lw=0.9, mec=INK["surface"], mew=0.8,
                     zorder=3, gid=f"point:residual:{j}", label=f"τ = {t:.4g}: RMS {s.rmse_iv[j]:.2g}")
    _percent(ax)
    ax.set_ylabel("implied vol")
    if axr is not None:
        axr.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        axr.set_ylabel("model − market IV (decimal vol)")
        axr.set_xlabel("log-moneyness k = ln(K/F)" if x == "k" else "strike K")
        axr.ticklabel_format(axis="y", style="sci", scilimits=(-3, 3))


def plot_cal_smile_fit(d):
    """Draw the smile fit: model smile lines and market IV dots per slice (top, k = ln(K/F) axis; one
    categorical slot per slice in expiry order), and the model − market residuals (bottom). Returns the
    Figure."""
    _require_data(d, CalSmileFitData, "cal_smile_fit_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 8.0, 6.2, d.caption)
        ax, axr = main.subplots(2, 1, sharex=True, height_ratios=[2.2, 1.0])
        _smile_panels(ax, axr, d, PALETTE, INK)
        ax.set_title(f"{d.model_id} smile fit: market (dots) vs model (lines)", loc="left")
        ax.legend(loc="upper right")
        axr.legend(loc="lower right", ncol=min(3, d.taus.size))
    return fig


def plot_cal_identifiability(d):
    """Draw identifiability: (left) cond_n on a log axis for the joint design and each slice with all five
    parameters free (slot 2) or with the held parameters (slot 1), with the COND_WARN line; (right) relative
    SEs per parameter on a log axis (joint as bars, per-slice values as markers). Returns the Figure."""
    _require_data(d, CalIdentifiabilityData, "cal_identifiability_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    m = d.taus.size
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 4.6, d.caption)
        axc, axs = main.subplots(1, 2, width_ratios=[1.1, 1.0])
        x = np.arange(m)
        w = 0.38
        held = ", ".join(d.fixed_per_slice)
        b1 = axc.bar(x - w / 2, d.cond_slice_fixed, width=w, color=PALETTE[0], zorder=2,
                     label=f"per slice, {held} held")
        b2 = axc.bar(x + w / 2, d.cond_slice_free, width=w, color=PALETTE[1], zorder=2,
                     label="per slice, all five free")
        for i, p in enumerate(b1.patches):
            p.set_gid(f"bar:cond_fixed:{i}")
        for i, p in enumerate(b2.patches):
            p.set_gid(f"bar:cond_free:{i}")
        axc.axhline(d.cond_joint, color=INK["secondary"], lw=1.6, zorder=3, gid="line:cond_joint",
                    label=f"joint, all five free: {d.cond_joint:.3g}")
        axc.axhline(d.cond_warn, color=INK["muted"], lw=1.0, ls=(0, (4, 3)), zorder=1, gid="line:cond_warn",
                    label=f"COND_WARN {d.cond_warn:g}")
        axc.set_yscale("log")
        axc.set_xticks(x, [f"{t:.4g}" for t in d.taus])
        axc.set_xlabel("slice expiry τ (years)")
        axc.set_ylabel("cond_n (column-normalized)")
        axc.set_title("(a) conditioning: one slice cannot pin five parameters", loc="left", fontsize=9.5)
        axc.legend(loc="upper left")
        xp = np.arange(len(d.param_names))
        bars = axs.bar(xp, d.rel_se_joint, width=0.55, color=INK["neutral"], edgecolor=INK["secondary"], lw=0.8,
                       zorder=2, label="joint")
        for i, p in enumerate(bars.patches):
            p.set_gid(f"bar:rel_se_joint:{i}")
        jit = np.linspace(-0.18, 0.18, m) if m > 1 else np.zeros(1)
        for j in range(m):
            axs.plot(xp + jit[j], d.rel_se_slice_free[j], "^", color=PALETTE[1], ms=5, mec=INK["surface"],
                     mew=0.6, zorder=3, gid=f"point:rel_se_free:{j}", label="per slice, all free" if j == 0 else None)
            axs.plot(xp + jit[j], d.rel_se_slice_fixed[j], "o", color=PALETTE[0], ms=5, mec=INK["surface"],
                     mew=0.6, zorder=4, gid=f"point:rel_se_fixed:{j}",
                     label=f"per slice, {held} held" if j == 0 else None)
        axs.axhline(1.0, color=INK["muted"], lw=1.0, ls=(0, (4, 3)), zorder=1, gid="line:rel_se_one")
        axs.set_yscale("log")
        axs.set_xticks(xp, list(d.param_names))
        axs.set_ylabel("relative SE = SE/|θ|")
        axs.set_title(f"(b) relative SEs under iid {d.noise_space} noise {d.noise_sd:g}", loc="left", fontsize=9.5)
        axs.legend(loc="upper left")
    return fig


def plot_cal_sabr_density(d):
    """Draw the SABR fit (left: market dots, Hagan smile lines vs K) and the implied risk-neutral density
    per slice (right, with the zero line; one categorical slot per slice). Returns the Figure."""
    _require_data(d, CalSabrDensityData, "cal_sabr_density_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, d.taus.size, "slices")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 4.6, d.caption)
        ax, axd = main.subplots(1, 2)
        _smile_panels(ax, None, d.smile, PALETTE, INK, x="K")
        ax.set_xlabel("strike K")
        ax.set_title("(a) SABR fit: market (dots) vs Hagan (lines)", loc="left", fontsize=9.5)
        ax.legend(loc="upper right")
        axd.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        for j, t in enumerate(d.taus):
            axd.plot(d.K[j], d.density[j], color=hues[j], lw=1.8, zorder=3, gid=f"line:density:{j}",
                     label=f"τ = {t:.4g}: {'passed' if d.passed[j] else 'NEGATIVE'}, mass {d.mass[j]:.4f}")
        axd.set_xlabel("strike K")
        axd.set_ylabel("risk-neutral density (per currency)")
        axd.set_title("(b) implied density e^(rT) ∂²C/∂K²", loc="left", fontsize=9.5)
        axd.legend(loc="upper right")
    return fig


def plot_cal_sabr_deltas(d):
    """Draw the SABR deltas: (left) the four conventions vs K (slots 1-4 in ``conventions`` order) with
    K = F marked; (right) each convention minus the sticky-strike (Black) delta. Returns the Figure."""
    _require_data(d, CalSabrDeltasData, "cal_sabr_deltas_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.conventions), "delta conventions")
    ref = d.conventions.index("sticky_strike") if "sticky_strike" in d.conventions else 0
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 4.4, d.caption)
        ax, axd = main.subplots(1, 2)
        for ax_ in (ax, axd):
            ax_.axvline(d.F, color=INK["muted"], lw=0.9, ls=(0, (4, 3)), zorder=1, gid="line:F")
        axd.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        for c, name in enumerate(d.conventions):
            ax.plot(d.K, d.deltas[c], color=hues[c], lw=1.8, zorder=3, gid=f"line:delta:{name}",
                    label=d.series_labels[name])
            axd.plot(d.K, d.deltas[c] - d.deltas[ref], color=hues[c], lw=1.6, zorder=3,
                     gid=f"line:delta_diff:{name}", label=name)
        ax.set_xlabel("strike K")
        ax.set_ylabel(f"{d.right} delta dV/dF")
        ax.set_title("(a) SABR deltas by convention", loc="left", fontsize=9.5)
        ax.legend(loc="upper right" if d.right == "call" else "upper left")
        axd.set_xlabel("strike K")
        axd.set_ylabel("delta − sticky-strike delta")
        axd.set_title("(b) the smile-dynamics part of the hedge", loc="left", fontsize=9.5)
        axd.legend(loc="lower right")
    return fig


def plot_cal_bug15(d):
    """Draw bug #15 (FT-G5): grouped bars of SE(σ) per noise kind (groups) and estimator (slots 1-3, the
    multi-expiry OTM design last), each bar labelled with its value. Returns the Figure."""
    _require_data(d, CalBug15Data, "cal_bug15_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.estimators), "estimators")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 8.2, 4.6, d.caption)
        ax = main.add_subplot()
        x = np.arange(len(d.noise_kinds))
        w = 0.26
        for i, est in enumerate(d.estimators):
            bars = ax.bar(x + (i - 1) * w, d.se_sigma[i], width=w, color=hues[i], zorder=2,
                          label=d.series_labels[est])
            for j, p in enumerate(bars.patches):
                p.set_gid(f"bar:{est}:{d.noise_kinds[j]}")
                ax.annotate(f"{d.se_sigma[i, j]:.4f}", xy=(p.get_x() + p.get_width() / 2, p.get_height()),
                            xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5,
                            color=INK["secondary"], gid=f"label:{est}:{d.noise_kinds[j]}", parse_math=False)
        names = {"price": f"iid price noise tick/√12 ({d.noise_sd[0]:.4g})",
                 "iv": f"iid IV noise ({d.noise_sd[1]:g})"}
        ax.set_xticks(x, [names.get(k, k) for k in d.noise_kinds])
        ax.set_ylabel("SE(σ) (decimal vol)")
        ax.set_title("SE(σ) by quote design: the design, not the residual space", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_cal_box_curve(d):
    """Draw box rates: (left) bid / ask rates as a vertical range per tenor with the mid dot, the box mid
    zero curve (slot 1) and the bid / ask curves (thin), and the reference curves (slots 2..); (right) the
    mid deviation from each reference curve by tenor with bid / ask whiskers. Returns the Figure."""
    _require_data(d, CalBoxCurveData, "cal_box_curve_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    c = len(d.ref_names)
    hues = _hues(PALETTE, 1 + c, "curves")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 4.6, d.caption)
        ax, axd = main.subplots(1, 2)
        ax.vlines(d.tau, d.rate_ask, d.rate_bid, color=INK["secondary"], lw=2.4, zorder=3,
                  gid="range:bid_ask", label="ask (lend) to bid (borrow)")
        ax.plot(d.tau, d.rate_mid, "o", color=hues[0], ms=6, mec=INK["surface"], mew=1.0, zorder=4,
                gid="point:mid", label="box mid rate")
        ax.plot(d.grid_tau, d.curve_mid, color=hues[0], lw=1.8, zorder=2, gid="line:curve_mid",
                label="box mid zero curve")
        for side in ("bid", "ask"):
            ax.plot(d.grid_tau, getattr(d, f"curve_{side}"), color=hues[0], lw=0.8, ls=(0, (3, 2)), zorder=2,
                    gid=f"line:curve_{side}")
        for i, nm in enumerate(d.ref_names):
            ax.plot(d.grid_tau, d.ref_zero[i], color=hues[1 + i], lw=1.4, zorder=2, gid=f"line:ref:{nm}",
                    label=f"reference: {nm}")
        _percent(ax, decimals=2)
        ax.set_xlabel("tenor τ (years)")
        ax.set_ylabel("zero rate (continuous ACT/365F)")
        ax.set_title("(a) two-sided box rates and curves", loc="left", fontsize=9.5)
        ax.legend(loc="lower right")
        axd.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        w = 0.8 * float(np.min(np.diff(d.tau))) / max(c, 1) if d.tau.size > 1 else 0.05
        for i, nm in enumerate(d.ref_names):
            xs = d.tau + (i - (c - 1) / 2) * w
            bars = axd.bar(xs, d.delta_mid[i], width=w, color=hues[1 + i], zorder=2, label=f"mid − {nm}")
            for j, p in enumerate(bars.patches):
                p.set_gid(f"bar:delta_mid:{nm}:{j}")
            axd.vlines(xs, d.delta_ask[i], d.delta_bid[i], color=INK["secondary"], lw=1.0, zorder=3,
                       gid=f"range:delta:{nm}")
        _percent(axd, decimals=3)
        axd.set_xlabel("tenor τ (years)")
        axd.set_ylabel("box rate − curve zero rate")
        axd.set_title("(b) deviation by tenor (one basis)", loc="left", fontsize=9.5)
        axd.legend(loc="upper right")
    return fig
