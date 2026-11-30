"""The smoothness (moment-scaling) estimator of rough volatility: K_q, m(q, Δ), the (H, ν) fit and the split-sample
stability table [R-exact] (K_q) / [M] (m(q, Δ), ``fit_scaling``) / [X] (simulation SE, ``split_sample_H``).

Purpose
    Gatheral, Jaisson and Rosenbaum (2014, §2) estimate the smoothness of log volatility from the empirical moments
    of its increments: for log σ = νW^H, m(q, Δ) = E|log σ_{t+Δ} − log σ_t|^q = K_q ν^q Δ^{qH} (E1), so a regression
    of log m(q, Δ) on log Δ has slope ζ_q = qH and intercept b_q = log(K_q ν^q). ``fit_scaling`` runs that regression
    for every q, reports Ĥ = ζ_2/2 and ν̂ (always on the log σ scale), the per-q R², the monofractality checks and
    the Appendix C proxy-bias context of the grid actually used.

    ``K_q``             E|Z|^q = 2^{q/2} Γ((q+1)/2)/√π                                                    (R1)
    ``m_q_delta``       the empirical m(q, Δ) of a log σ series ((Q, D) array; paper-literal offsets)
    ``fit_scaling``     per-q OLS of log m on log Δ → ``ScalingFit`` (H, ν, ζ_q, b_q, SEs, R², bias context)
    ``split_sample_H``  [X] ``fit_scaling`` on contiguous blocks and on the whole (spec §6.3, Table B.2 analogue)

Equations (spec §3.0–§3.2, E1, E3, E4; contract §7.1; ERRATA RV-12, RV-23, RV-27)
    m(q, Δ), ``method="offset"`` (paper-literal): for each Δ and offset j < Δ the mean of |x_{t+Δ} − x_t|^q over
        t ≡ j (mod Δ), averaged over the Δ offsets (each offset subsample x[j::Δ] is a non-overlapping series);
    ``method="overlap"``: the mean of |x_{t+Δ} − x_t|^q over all t (the overlapping shortcut). The two agree up to
        ≈ 0.13·Δ/T (path-dependent; tests use 0.5·Δ/T) and coincide when Δ divides T (RV.C02 / RV.C04 clarification).
    Regression (``econometrics.regression.ols``, classical): log m(q, Δ) = b_q + ζ_q log Δ + u for each q;
        Ĥ = ζ_2/2.
    Scales (spec §3.0, RV-12): on log σ input ν̂ = exp(b_2/2) (K_2 = 1); on log RV = 2 log σ input every m is
        multiplied by 2^q, so the slopes are unchanged, the log σ intercepts are b_q − q log 2 and ν̂ = ½ exp(b_2/2).
        ``ScalingFit.intercept`` is on the log σ scale; the input-scale intercepts are in
        ``diagnostics["intercept_input_scale"]``. ν is always reported on log σ (``nu_scale="log_sigma"``).
    Monofractality: the slope of ζ_q on q through the origin (≈ H) and the spread max − min of ζ_q/q (≈ 0).

Standard errors (RF13, ERRATA RV-23)
    ``se_method="ols"`` (default): the classical OLS SEs of each per-q line, labelled ``se_kind="ols_descriptive"``.
    They ignore the strong dependence across Δ and understate the sampling sd of Ĥ 5–9× (T 3500: MC sd 0.0089 /
    0.0109 / 0.0158 vs OLS ≈ 0.0017 at H .10 / .14 / .30). ``se_method="simulation"`` [X]: a seeded parametric
    bootstrap: ``n_sims`` exact fBM paths ν̂W^Ĥ of the same length (Davies-Harte, RF3 fGn stream of ``seed``) are
    fitted the same way and ``H_se`` is the sd (ddof 1) of their Ĥ.

Guardrails and warnings
    T < 10·max(Δ) raises ValueError (RF14, the one short-series rule; the spec's §6.2 "exclude Δ ≥ T/10" variant is
    not implemented). Any per-q R² < 0.95 is a UserWarning only (ERRATA RV-27: exact fBM fails the gate at low H).
    Ĥ outside the forecasting guardrail (0.02, 0.45) sets ``forecast_ok = False`` with a UserWarning (spec §6.3).
    A zero or constant series (some m(q, Δ) = 0, log undefined) raises naming ``x``.

Units
    x: log σ (or log RV) in log units, one value per session; Δ in sessions; m(q, Δ) in (log units)^q; ζ_q, Ĥ
    dimensionless; ν per session^H on the log σ scale; b_q in log((log σ units)^q). ``proxy_window_days`` (δ, days)
    and ``steps_per_day`` are metadata of the proxy that produced x (they drive ``bias_context``).

Labels (contract §0.5)
    ``ScalingFit.measure`` = the label of an ``RVSeries`` / ``PreparedRV`` input ("traded" → "P"), "P" for raw
    arrays. ``split_sample_H`` returns the same label.

Sources: SPEC_ROUGH_VOLATILITY §3.0–§3.2 (E1, E3, E4, estimation procedure), §5.1, §6.1–§6.3, §8 Phase 1, §9.1
    (test_scaling), §9.4, §9.5 (Table B.2); specs/COMPONENT_CATALOG.md RV.C02; Phase 6 interface contract §0.3 RF13,
    RF14, §0.5, §7.1, §7.2 (G01, G05–G07, G06, RV-23 SE, split_sample_H, performance); ERRATA RV-08, RV-09, RV-12,
    RV-23, RV-27 and the RV.C02 / RV.C04 clarification.

Limitations
    * Unweighted OLS on log m (the paper's choice); the OLS SEs are descriptive only (RV-23). The per-seed sampling
      sd of Ĥ at T 3500 is ≈ 0.009 / 0.011 / 0.016 at H .10 / .14 / .30 (RV-09 clarification), so a single short
      series pins H only to about ±0.03.
    * Ĥ is biased upward by proxy averaging (Appendix C; ``bias_context``, ERRATA RV-10) and downward by RV noise
      (``bias.rv_noise_bias``); neither bias is corrected here (inverting Table C.1 is deferred, contract §14).
    * The simulation SE costs n_sims fits plus Davies-Harte batches (≈ 1 s for 50 sims at T 3500); one fit costs
      ≈ 10–50 ms at T 3500 (m(q, Δ) ≈ 10–20 ms, five ``ols`` calls), measured on a loaded machine.
"""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from scipy import special

from .._util.arrays import all_scalar, to_output
from .._util.rng import DEFAULT_SEED, make_rng
from ..core.snapshot import EMPTY
from ..data.schemas import RVSeries
from . import bias as _bias
from .adapters import PreparedRV
from .fbm import _check_cells, _fgn, _freeze_fields, _int, _is_bool, _kernel_arg, _real, _short

__all__ = ["DEFAULT_Q_GRID", "DEFAULT_DELTAS", "METHODS", "INPUT_SCALES", "SE_METHODS", "R2_WARN_BELOW",
           "HURST_GUARDRAIL", "K_q", "m_q_delta", "fit_scaling", "ScalingFit", "split_sample_H"]

#: the paper's q grid (spec §3.2; contract §7.1)
DEFAULT_Q_GRID: tuple[float, ...] = (0.5, 1.0, 1.5, 2.0, 3.0)
#: the paper's Δ grid, sessions (spec §3.2; contract §7.1)
DEFAULT_DELTAS: tuple[int, ...] = tuple(range(1, 31))
#: m(q, Δ) estimators
METHODS: tuple[str, ...] = ("offset", "overlap")
#: input scales of an array input (spec §3.0)
INPUT_SCALES: tuple[str, ...] = ("log_sigma", "log_rv")
#: standard-error methods (contract RF13)
SE_METHODS: tuple[str, ...] = ("ols", "simulation")
#: per-q R² below this warns (ERRATA RV-27: a warning, never a gate)
R2_WARN_BELOW = 0.95
#: forecasting guardrail on Ĥ (spec §6.3; contract RF7)
HURST_GUARDRAIL: tuple[float, float] = (0.02, 0.45)
#: RF14: at least this many observations per largest Δ
_MIN_OBS_PER_DELTA = 10
#: cap on doubles held by one Davies-Harte batch of the simulation SE (n_paths·2·2T)
_SIM_BATCH_DOUBLES = 4_000_000

_UNITS: Mapping[str, str] = MappingProxyType({
    "H": "dimensionless (zeta_2 / 2)",
    "nu": "per session^H on the log sigma scale",
    "zeta": "dimensionless (slope of log m(q, Delta) on log Delta, per q)",
    "intercept": "log((log sigma units)^q) (b_q on the log sigma scale)",
    "zeta_se": "dimensionless (classical OLS SE; descriptive, ERRATA RV-23)",
    "intercept_se": "log units (classical OLS SE; descriptive)",
    "r2": "dimensionless (per q)",
    "H_se": "dimensionless",
    "q_grid": "dimensionless (moment orders)",
    "deltas": "sessions",
    "m": "(input log units)^q (empirical m(q, Delta) on the input scale; rows q, columns Delta)",
    "proxy_window_days": "days (RV averaging window delta)",
    "steps_per_day": "simulation steps per session of the proxy (metadata)",
    "monofractal": "dimensionless (slope of zeta_q on q through the origin; spread of zeta_q / q)",
    "n": "observations (sessions in the fitted series)",
})
_SPLIT_UNITS: Mapping[str, str] = MappingProxyType({
    "H": "dimensionless (per block)",
    "nu": "per session^H on the log sigma scale (per block)",
    "H_full": "dimensionless (whole series)",
    "nu_full": "per session^H on the log sigma scale (whole series)",
    "block_bounds": "observation indices [start, stop) per block",
})


# --------------------------------------------------------------------------------------------- #
# K_q (R1)
# --------------------------------------------------------------------------------------------- #
def K_q(q: Any) -> Any:
    """E1: K_q = E|Z|^q = 2^{q/2} Γ((q+1)/2)/√π for Z ~ N(0, 1), q > 0 [R-exact] (K_1 = √(2/π), K_2 = 1).

    Evaluated in log space (``gammaln``). R1; NaN cells propagate; ±inf, bools, None and q ≤ 0 raise naming ``q``.
    Sources: spec §3.1 E1; catalog RV.C02.
    """
    scalar = all_scalar(q)
    qa = _kernel_arg(q, "q")
    with np.errstate(invalid="ignore"):
        _check_cells(qa, "q", qa <= 0.0, "> 0 (a moment order)")
    out = np.exp(0.5 * qa * math.log(2.0) + special.gammaln((qa + 1.0) / 2.0)) / math.sqrt(math.pi)
    return to_output(out, scalar, shape=qa.shape)


# --------------------------------------------------------------------------------------------- #
# inputs
# --------------------------------------------------------------------------------------------- #
def _series(x: Any, name: str) -> np.ndarray:
    """A 1-D finite float series (None, bools, strings, NaN, ±inf and other shapes raise naming ``name``)."""
    if x is None:
        raise ValueError(f"{name} must be a 1-D array of finite values, got None")
    if _is_bool(x) or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a 1-D array of finite values, got {_short(x)}")
    try:
        raw = np.asarray(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 1-D array of finite values, got {_short(x)}") from None
    if raw.dtype.kind not in "iuf":
        raise ValueError(f"{name} must be real-numeric (not bool / object / str), got dtype {raw.dtype}")
    a = raw.astype(np.float64)
    if a.ndim != 1:
        raise ValueError(f"{name} must be 1-D, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        bad = int(np.flatnonzero(~np.isfinite(a))[0])
        raise ValueError(f"{name} must be finite (NaN / +/-inf refused; drop missing days with "
                         f"roughvol.adapters.prepare_rv), got {a[bad]!r} at index {bad}")
    return a


def _q_grid(q_grid: Any) -> np.ndarray:
    if q_grid is None or isinstance(q_grid, (str, bytes)) or np.ndim(q_grid) != 1 or len(q_grid) == 0:
        raise ValueError(f"q_grid must be a non-empty sequence of moment orders > 0, got {_short(q_grid)}")
    q = np.asarray([_real(v, "q_grid", lower=0.0, lower_open=True) for v in q_grid], dtype=float)
    if np.unique(q).size != q.size:
        raise ValueError(f"q_grid must hold distinct values, got {_short(q_grid)}")
    return q


def _delta_grid(deltas: Any, *, min_count: int) -> np.ndarray:
    if deltas is None or isinstance(deltas, (str, bytes)) or np.ndim(deltas) != 1:
        raise ValueError(f"deltas must be a sequence of distinct positive integers, got {_short(deltas)}")
    out = []
    for v in deltas:
        if _is_bool(v) or not isinstance(v, (int, np.integer)) or int(v) < 1:
            raise ValueError(f"deltas must hold positive integers (sessions), got {_short(v)}")
        out.append(int(v))
    if len(out) < min_count or len(set(out)) != len(out):
        raise ValueError(f"deltas must hold >= {min_count} distinct positive integers, got {_short(deltas)}")
    return np.asarray(out, dtype=np.int64)


def _method(method: Any) -> str:
    if not isinstance(method, str) or method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {_short(method)}")
    return method


# --------------------------------------------------------------------------------------------- #
# m(q, Δ)
# --------------------------------------------------------------------------------------------- #
def _m_matrix(x: np.ndarray, q_grid: np.ndarray, deltas: np.ndarray, method: str) -> np.ndarray:
    """(Q, D) m(q, Δ) of the validated series ``x`` (monkeypatchable in tests).

    For each Δ the increments' powers are grouped by residue t mod Δ (one reshape) so that the offset average
    (mean over residues of the per-residue means) and the overlap mean (total over all t / (T − Δ)) use the same
    partial sums: they then coincide to rounding when Δ divides T.
    """
    T = x.size
    Q = q_grid.size
    out = np.empty((Q, deltas.size))
    for j, D in enumerate(deltas):
        D = int(D)
        inc = np.abs(x[D:] - x[:-D])                          # t = 0 .. T − Δ − 1
        n = inc.size
        nb = -(-n // D)                                        # rows of the residue table
        pad = nb * D - n
        counts = np.full(D, nb, dtype=float)
        if pad:
            counts[D - pad:] -= 1.0
        for i in range(Q):
            p = inc ** float(q_grid[i])
            if pad:
                p = np.concatenate([p, np.zeros(pad)])
            S = p.reshape(nb, D).sum(axis=0)                   # per-residue sums
            out[i, j] = np.mean(S / counts) if method == "offset" else S.sum() / n
    return out


def m_q_delta(log_sigma: Any, *, q_grid: Any = DEFAULT_Q_GRID, deltas: Any = DEFAULT_DELTAS,
              method: str = "offset") -> np.ndarray:
    """Empirical m(q, Δ) = mean |x_{t+Δ} − x_t|^q of a log σ series, shape (Q, D) [M] (spec §3.2 E3).

    ``method="offset"`` (paper-literal): for each Δ and offset j < Δ the mean over the non-overlapping subsample
    x[j::Δ], averaged over the Δ offsets; ``"overlap"``: the mean over all overlapping increments. ``log_sigma``:
    1-D finite (NaN, ±inf, bools, None raise naming it), with T ≥ 2·max(Δ) so every offset has an increment;
    ``q_grid`` values > 0; ``deltas`` distinct positive integers. Returns a new (Q, D) float array.
    Sources: spec §3.2; catalog RV.C02; RV.C02 / RV.C04 clarification (offset vs overlap gap).
    """
    x = _series(log_sigma, "log_sigma")
    q = _q_grid(q_grid)
    d = _delta_grid(deltas, min_count=1)
    method = _method(method)
    if x.size < 2 * int(d.max()):
        raise ValueError(f"log_sigma has {x.size} observations < 2·max(deltas) = {2 * int(d.max())}: an offset "
                         "subsample would have no increment")
    return _m_matrix(x, q, d, method)


# --------------------------------------------------------------------------------------------- #
# the fit
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class ScalingFit:
    """The (H, ν) scaling fit (contract §7.1). Label ``measure``; outside R1 (an estimator result).

    ``H`` = ζ_2/2; ``nu`` on the log σ scale (``nu_scale`` "log_sigma"); per q (Q,): ``zeta``, ``intercept`` (log σ
    scale), ``zeta_se``, ``intercept_se`` (classical OLS, descriptive), ``r2``; ``se_kind`` ("ols_descriptive" or
    "simulation") and ``H_se``; ``q_grid`` (Q,), ``deltas`` (D,) sessions, ``m`` (Q, D) on the input scale;
    ``monofractal`` {slope_through_origin, zeta_over_q_spread}; ``forecast_ok`` (Ĥ inside (0.02, 0.45));
    ``bias_context`` (``bias.bias_context`` on the grid used at H = Ĥ when ``proxy_window_days`` is known, else
    empty); ``n``; ``input_scale``; ``estimator``; ``proxy_window_days``; ``steps_per_day``; ``units``;
    ``diagnostics`` (intercept_input_scale, method, r2_min, r2_below_threshold, warnings, se_note, guardrail, and
    for the simulation SE: seed, seed_drawn, n_sims, H_boot). Arrays and mappings are read-only; eq=False.
    """

    H: float
    nu: float
    nu_scale: str
    zeta: np.ndarray
    intercept: np.ndarray
    zeta_se: np.ndarray
    intercept_se: np.ndarray
    r2: np.ndarray
    se_kind: str
    H_se: float | None
    q_grid: np.ndarray
    deltas: np.ndarray
    m: np.ndarray
    monofractal: Mapping[str, float]
    forecast_ok: bool
    bias_context: Mapping[str, float]
    n: int
    input_scale: str
    estimator: str | None
    proxy_window_days: float | None
    steps_per_day: int | None
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: EMPTY)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _freeze_fields(self)


def _check_seed(seed: Any) -> None:
    """R3 seed types, checked without drawing entropy (the seed is used only by the simulation SE)."""
    if seed is None or isinstance(seed, np.random.Generator):
        return
    if _is_bool(seed) or not isinstance(seed, (int, np.integer)) or int(seed) < 0:
        raise ValueError(f"seed must be None, a non-negative int or a numpy.random.Generator, got {_short(seed)}")


def _resolve(x: Any, input_scale: Any, estimator: Any) -> tuple[np.ndarray, str, str | None, str, float | None]:
    """(array, input scale, estimator, measure, proxy window from the input) of a fit input."""
    if isinstance(x, (RVSeries, PreparedRV)):
        if estimator is not None and estimator != x.estimator:
            raise ValueError(f"estimator {_short(estimator)} conflicts with the input's estimator {x.estimator!r}")
        measure = "P" if x.measure == "traded" else x.measure
        if isinstance(x, RVSeries):
            if input_scale is not None and input_scale != "log_rv":
                raise ValueError(f"input_scale must be None or 'log_rv' for an RVSeries (fitted on log RV), got "
                                 f"{_short(input_scale)}")
            v = np.asarray(x.values, dtype=float)
            if np.any(v <= 0.0):
                i = int(np.flatnonzero(v <= 0.0)[0])
                raise ValueError(f"x (an RVSeries) holds a zero RV at index {i}: log RV is undefined; drop zero days "
                                 "with roughvol.adapters.prepare_rv (contract RF11)")
            return np.log(v), "log_rv", x.estimator, measure, None
        if input_scale is None or input_scale == "log_rv":
            return np.array(x.log_rv, dtype=float), "log_rv", x.estimator, measure, x.proxy_window_days
        if input_scale == "log_sigma":
            return np.array(x.log_sigma, dtype=float), "log_sigma", x.estimator, measure, x.proxy_window_days
        raise ValueError(f"input_scale must be one of {INPUT_SCALES} or None, got {_short(input_scale)}")
    if input_scale is None or not isinstance(input_scale, str) or input_scale not in INPUT_SCALES:
        raise ValueError(f"input_scale must be one of {INPUT_SCALES} for an array input (spec §3.0: log sigma = "
                         f"1/2 log RV), got {_short(input_scale)}")
    if estimator is not None and not isinstance(estimator, str):
        raise ValueError(f"estimator must be None or a str tag, got {_short(estimator)}")
    return _series(x, "x"), input_scale, estimator, "P", None


def _regress(m: np.ndarray, deltas: np.ndarray) -> dict[str, np.ndarray]:
    """Per-q classical OLS of log m(q, ·) on [1, log Δ] (``econometrics.regression.ols``)."""
    from ..econometrics.regression import ols

    X = np.log(deltas.astype(float))[:, None]
    icpt, zeta, icpt_se, zeta_se, r2 = [], [], [], [], []
    for row in np.log(m):
        fit = ols(row, X, add_constant=True)
        icpt.append(float(fit.params[0]))
        zeta.append(float(fit.params[1]))
        icpt_se.append(float(fit.bse[0]))
        zeta_se.append(float(fit.bse[1]))
        r2.append(float(fit.r2))
    return {"intercept": np.asarray(icpt), "zeta": np.asarray(zeta), "intercept_se": np.asarray(icpt_se),
            "zeta_se": np.asarray(zeta_se), "r2": np.asarray(r2)}


def _check_m(m: np.ndarray) -> None:
    ok = np.isfinite(m) & (m > 0.0)
    if not np.all(ok):
        raise ValueError("x has m(q, Delta) = 0 (or non-finite) on the grid: the series is constant over some lag "
                         "(log m undefined); a scaling law cannot be fitted")


def _simulation_se(T: int, H: float, nu: float, q: np.ndarray, d: np.ndarray, method: str, n_sims: int,
                   seed: Any) -> tuple[float, dict[str, Any]]:
    """[X] parametric bootstrap sd of Ĥ: n_sims exact fBM paths ν̂W^Ĥ of length T, fitted on the same grid."""
    rng, info = make_rng(seed)
    fgn_rng, _price_rng, _noise_rng = rng.spawn(3)
    diag: dict[str, Any] = {"seed": info["seed"], "seed_drawn": info["seed_drawn"], "n_sims": n_sims}
    if not (0.0 < H < 1.0) or not (math.isfinite(nu) and nu > 0.0):
        diag["code"] = "simulation_unavailable"
        diag["reason"] = f"H_hat {H!r} outside (0, 1) or nu_hat {nu!r} not positive: no fBM to simulate"
        return float("nan"), diag
    per = max(1, _SIM_BATCH_DOUBLES // (4 * T))
    h_boot: list[float] = []
    done = 0
    while done < n_sims:
        k = min(per, n_sims - done)
        inc, _ = _fgn(T - 1, H, k, 1.0, fgn_rng)
        levels = nu * np.concatenate([np.zeros((k, 1)), np.cumsum(inc, axis=1)], axis=1)
        for path in levels:
            m = _m_matrix(path, q, d, method)
            if not np.all(np.isfinite(m) & (m > 0.0)):
                h_boot.append(float("nan"))
                continue
            i2 = int(np.flatnonzero(q == 2.0)[0])
            h_boot.append(float(_regress(m[i2:i2 + 1], d)["zeta"][0]) / 2.0)
        done += k
    hb = np.asarray(h_boot)
    finite = hb[np.isfinite(hb)]
    diag["H_boot"] = hb
    diag["n_boot_failed"] = int(hb.size - finite.size)
    se = float(np.std(finite, ddof=1)) if finite.size >= 2 else float("nan")
    return se, diag


def _fit(arr: np.ndarray, *, scale: str, estimator: str | None, measure: str, window: float | None,
         q: np.ndarray, d: np.ndarray, method: str, steps_per_day: int | None, se_method: str, n_sims: int,
         seed: Any) -> ScalingFit:
    T = arr.size
    need = _MIN_OBS_PER_DELTA * int(d.max())
    if T < need:
        raise ValueError(f"x has T = {T} observations < 10·max(deltas) = {need} (contract RF14: the one short-series "
                         "rule; shorten the Delta grid or use a longer series)")
    m = _m_matrix(arr, q, d, method)
    _check_m(m)
    reg = _regress(m, d)
    i2 = int(np.flatnonzero(q == 2.0)[0])
    zeta, icpt_in = reg["zeta"], reg["intercept"]
    shift = q * math.log(2.0) if scale == "log_rv" else np.zeros_like(q)
    icpt = icpt_in - shift
    H = float(zeta[i2] / 2.0)
    nu = float(math.exp(icpt[i2] / 2.0))
    r2 = reg["r2"]
    emitted: list[str] = []
    r2_min = float(np.min(r2))
    low_r2 = bool(r2_min < R2_WARN_BELOW)
    if low_r2:
        bad = tuple(float(v) for v in q[r2 < R2_WARN_BELOW])
        msg = (f"scaling fit: R² {r2_min:.4f} < {R2_WARN_BELOW} for q in {bad} (ERRATA RV-27: a warning only, the "
               "fit is returned)")
        emitted.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
    lo, hi = HURST_GUARDRAIL
    forecast_ok = bool(lo < H < hi)
    if not forecast_ok:
        msg = (f"scaling fit: H_hat = {H:.4f} lies outside the forecasting guardrail ({lo}, {hi}) (spec §6.3): "
               "forecast_ok = False")
        emitted.append(msg)
        warnings.warn(msg, UserWarning, stacklevel=3)
    if window is not None and 0.0 < H < 1.0:
        context = _bias.bias_context(window=window, deltas=tuple(int(v) for v in d), H=H)
        context_note = "Appendix C at H = H_hat on the grid used"
    else:
        context = EMPTY
        context_note = ("no proxy_window_days: no bias context" if window is None
                        else f"H_hat {H!r} outside (0, 1): no bias context")
    diagnostics: dict[str, Any] = {
        "intercept_input_scale": icpt_in, "method": method, "r2_min": r2_min, "r2_threshold": R2_WARN_BELOW,
        "r2_below_threshold": low_r2, "guardrail": HURST_GUARDRAIL, "warnings": tuple(emitted),
        "bias_context_note": context_note,
        "regression": "per-q classical OLS of log m(q, Delta) on [1, log Delta] (econometrics.regression.ols)",
        "se_note": ("OLS standard errors are descriptive: they ignore the dependence across Delta and understate "
                    "sd(H_hat) 5-9x (ERRATA RV-23); se_method='simulation' gives a parametric-bootstrap SE"),
    }
    if se_method == "ols":
        se_kind, H_se = "ols_descriptive", float(reg["zeta_se"][i2] / 2.0)
    else:
        se_kind = "simulation"
        H_se, sdiag = _simulation_se(T, H, nu, q, d, method, n_sims, seed)
        diagnostics.update(sdiag)
    monofractal = {"slope_through_origin": float(q @ zeta / (q @ q)),
                   "zeta_over_q_spread": float(np.ptp(zeta / q))}
    return ScalingFit(H=H, nu=nu, nu_scale="log_sigma", zeta=zeta, intercept=icpt, zeta_se=reg["zeta_se"],
                      intercept_se=reg["intercept_se"], r2=r2, se_kind=se_kind, H_se=H_se, q_grid=q, deltas=d, m=m,
                      monofractal=monofractal, forecast_ok=forecast_ok, bias_context=context, n=int(T),
                      input_scale=scale, estimator=estimator, proxy_window_days=window, steps_per_day=steps_per_day,
                      measure=measure, units=_UNITS, diagnostics=diagnostics)


def _options(q_grid: Any, deltas: Any, method: Any, proxy_window_days: Any, steps_per_day: Any, se_method: Any,
             n_sims: Any, seed: Any) -> tuple[np.ndarray, np.ndarray, str, float | None, int | None, str, int]:
    q = _q_grid(q_grid)
    if not np.any(q == 2.0):
        raise ValueError(f"q_grid must contain 2 (H = zeta_2 / 2 and nu from b_2), got {_short(q_grid)}")
    d = _delta_grid(deltas, min_count=3)
    method = _method(method)
    window = None if proxy_window_days is None else _real(proxy_window_days, "proxy_window_days", lower=0.0)
    spd = None if steps_per_day is None else _int(steps_per_day, "steps_per_day")
    if not isinstance(se_method, str) or se_method not in SE_METHODS:
        raise ValueError(f"se_method must be one of {SE_METHODS}, got {_short(se_method)}")
    n_sims = _int(n_sims, "n_sims", lower=2)
    _check_seed(seed)
    return q, d, method, window, spd, se_method, n_sims


def fit_scaling(x: Any, *, input_scale: Any = None, q_grid: Any = DEFAULT_Q_GRID, deltas: Any = DEFAULT_DELTAS,
                method: str = "offset", estimator: Any = None, proxy_window_days: Any = None,
                steps_per_day: Any = None, se_method: str = "ols", n_sims: Any = 100,
                seed: Any = DEFAULT_SEED) -> ScalingFit:
    """Fit (H, ν) by the moment-scaling regression of log m(q, Δ) on log Δ [M] (spec §3.2).

    ``x``: an ``RVSeries`` (fitted on log RV; estimator and label from it; a zero RV raises), a ``PreparedRV``
    (log RV, or log σ with ``input_scale="log_sigma"``; its ``proxy_window_days`` is used), or a 1-D array with
    ``input_scale`` "log_sigma" or "log_rv" (required). ``q_grid`` must contain 2; ``deltas`` ≥ 3 distinct positive
    integers; T ≥ 10·max(Δ) (RF14). ``method`` "offset" (paper) or "overlap". ``proxy_window_days`` (δ) and
    ``steps_per_day`` are proxy metadata (δ drives ``bias_context``). ``se_method`` "ols" (descriptive, RV-23) or
    "simulation" [X] (``n_sims`` ≥ 2 bootstrap paths from ``seed``, R3). Warns (never raises) on R² < 0.95 (RV-27)
    and on Ĥ outside (0.02, 0.45) (``forecast_ok`` False). Returns ``ScalingFit``.
    Sources: spec §3.0–§3.2, §6.1–§6.3; catalog RV.C02; contract RF13, RF14, §7.1; ERRATA RV-12, RV-23, RV-27.
    """
    q, d, method, window, spd, se_method, n_sims = _options(q_grid, deltas, method, proxy_window_days,
                                                            steps_per_day, se_method, n_sims, seed)
    arr, scale, est, measure, window_in = _resolve(x, input_scale, estimator)
    if window is None:
        window = window_in
    elif window_in is not None and window_in != window:
        raise ValueError(f"proxy_window_days {window!r} conflicts with the PreparedRV's {window_in!r}")
    return _fit(arr, scale=scale, estimator=est, measure=measure, window=window, q=q, d=d, method=method,
                steps_per_day=spd, se_method=se_method, n_sims=n_sims, seed=seed)


def split_sample_H(x: Any, *, n_splits: Any = 2, input_scale: Any = None, **fit_kwargs: Any) -> Mapping[str, Any]:
    """[X] Split-sample stability of Ĥ (spec §6.3; a Table B.2 analogue on synthetic data in Phase 6).

    ``fit_scaling`` on each of ``n_splits`` contiguous blocks (``numpy.array_split`` sizes: the first T mod k blocks
    get one extra observation) and on the whole series, with the same ``fit_kwargs``. Every block must satisfy RF14
    (≥ 10·max(Δ) observations), else ValueError naming ``n_splits``. Returns a read-only mapping: "H", "nu" (read-only
    (n_splits,) arrays), "H_full", "nu_full", "block_bounds" (((start, stop), …)), "fits" (the block
    ``ScalingFit`` objects), "full_fit", "n_splits", "measure", "units".
    Sources: spec §6.3, §9.5 (Table B.2); contract §7.1, §7.2 (split_sample_H).
    """
    n_splits = _int(n_splits, "n_splits")
    unknown = set(fit_kwargs) - {"q_grid", "deltas", "method", "estimator", "proxy_window_days", "steps_per_day",
                                 "se_method", "n_sims", "seed"}
    if unknown:
        raise ValueError(f"unknown fit_scaling keyword(s) {sorted(unknown)} passed to split_sample_H")
    q, d, method, window, spd, se_method, n_sims = _options(
        fit_kwargs.get("q_grid", DEFAULT_Q_GRID), fit_kwargs.get("deltas", DEFAULT_DELTAS),
        fit_kwargs.get("method", "offset"), fit_kwargs.get("proxy_window_days"), fit_kwargs.get("steps_per_day"),
        fit_kwargs.get("se_method", "ols"), fit_kwargs.get("n_sims", 100), fit_kwargs.get("seed", DEFAULT_SEED))
    seed = fit_kwargs.get("seed", DEFAULT_SEED)
    arr, scale, est, measure, window_in = _resolve(x, input_scale, fit_kwargs.get("estimator"))
    if window is None:
        window = window_in
    T = arr.size
    need = _MIN_OBS_PER_DELTA * int(d.max())
    base, extra = divmod(T, n_splits)
    bounds, start = [], 0
    for i in range(n_splits):
        stop = start + base + (1 if i < extra else 0)
        bounds.append((start, stop))
        start = stop
    short = [(a, b) for a, b in bounds if b - a < need]
    if short:
        a, b = short[0]
        raise ValueError(f"n_splits = {n_splits} gives a block [{a}, {b}) of {b - a} observations < 10·max(deltas) = "
                         f"{need} (contract RF14); use fewer splits or a shorter Delta grid")
    common = dict(scale=scale, estimator=est, measure=measure, window=window, q=q, d=d, method=method,
                  steps_per_day=spd, se_method=se_method, n_sims=n_sims, seed=seed)
    fits = tuple(_fit(arr[a:b], **common) for a, b in bounds)
    full = _fit(arr, **common)
    H = np.asarray([f.H for f in fits])
    nu = np.asarray([f.nu for f in fits])
    H.setflags(write=False)
    nu.setflags(write=False)
    return MappingProxyType({"H": H, "nu": nu, "H_full": full.H, "nu_full": full.nu,
                             "block_bounds": tuple(bounds), "fits": fits, "full_fit": full, "n_splits": n_splits,
                             "measure": measure, "units": _SPLIT_UNITS})
