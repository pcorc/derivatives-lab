"""Black-Scholes (1973): Figure 1 and the hedging illustration as plot data and a text table.

Purpose
    The paper has one figure (Figure 1, "The relation between option value and stock price") and
    one worked hedging illustration (pp. 641-642). This module computes both from dlab's own
    closed form (``dlab.greeks.bsm``) as pure-numpy objects that carry a caption stating every
    parameter, a measure label and units, and prints the illustration as plain text. No number
    shown is typed in by hand: every value comes from the pricer at run time.

API (Phase 5 interface contract §10)
    plot data (pure numpy; frozen, eq=False; caption, units and measure each):
    bs73_figure1_data(*, K=20.0, r=0.05, sigma=0.30, maturities=(1.5, 0.75, 0.25), S=None)
        -> Bs73Figure1Data                                                         (C6) [R-exact]
    bs73_hedging_illustration(*, S=15.0, K=20.0, r=0.05, T=1.0, moves=(5, -5, 1, -1),
                              dts=(1/12, 1/52, 1/252, 1/2520)) -> Bs73HedgingIllustration
                                                                                   (C8) [R-approx]
    bs73_hedging_convergence_data(*, S=100.0, K=100.0, T=0.25, r=0.02, sigma=0.2,
                                  mus=(-0.3, 0.0, 0.3), n_rebalances=(8, 16, …, 512),
                                  n_paths=20_000, seed=DEFAULT_SEED)
        -> Bs73HedgingConvergenceData            (BS.C18 study via dlab.varswaps.hedging_sim) [X]
    text table (pure python):
    format_bs73_hedging_table(illustration) -> str
    figures (matplotlib through ``dlab._util.compat.require_extra``, only inside these calls):
    plot_bs73_figure1(d, *, ax=None) -> Figure
    plot_bs73_hedging_convergence(d) -> Figure
    Save with ``dlab.viz.attribution.save_figure``; ``notebooks/bs1973.py`` writes Figure 1, the
    hedging table and the convergence figure to ``$DLAB_FIGURE_DIR`` or ``docs/figures/bs1973/``.

Equations (q = 0; T in years, ACT/365F; r continuous; N the standard normal cdf)
    Figure 1 (paper Eq. 13 with q = 0): C(S; K, r, σ, T_j) = S N(d1) − K e^{−rT_j} N(d2),
        d1 = [ln(S/K) + (r + σ²/2)T_j]/(σ√T_j), d2 = d1 − σ√T_j, for T1 > T2 > T3, on S ∈ [0, 2K]
        (S = 0 is the S → 0 limit C = 0). Line A: C = S (upper bound). Line B: C = max(S − K, 0),
        drawn as printed in the paper (ERRATA BS-20). Dashed, our addition: the tighter rational
        bound max(S − K e^{−rT_j}, 0), which sits K(1 − e^{−rT_j}) to the left of line B
        (``tighter_offsets``). ``time_value_at_K`` is C(K; T_j) at S = K exactly (intrinsic 0).
        The paper's statements: K-bounds, convexity in S and C increasing in T, which needs
        q = 0 ≤ r (ERRATA BS-11; for r < 0 the caption and diagnostics say it is not guaranteed).
    Hedging illustration (contract §10 C8, normative; ERRATA BS-24, BS-16): σ chosen so that
        Δ = N(d1) = ½ at (S, K), i.e. d1 = 0: σ = sqrt(2[ln(K/S) − rT]/T), which exists iff
        S e^{rT} < K. Position: long 1 share, short h = 1/Δ = 2 calls; equity S − hC.
        Instantaneous move dS (no time passes): P&L(dS) = dS − h[C(S + dS, T) − C(S, T)];
        gamma term −(h/2)Γ dS² = −(1/(2Δ))Γ dS²; remainder = P&L − gamma term (third order and up).
        Asymmetry at a magnitude m with both ±m given: |P&L(+m) − P&L(−m)| / |P&L(+m) + P&L(−m)|.
        One-sd moves over dt (arithmetic move, revaluation at T − dt, equity financed at r):
            pnl± = ±σS√dt − h[C(S ± σS√dt, T − dt) − C(S, T)] − (S − hC)(e^{r dt} − 1),
            mean = (pnl₊ + pnl₋)/2, and |mean| / max(|pnl₊|, |pnl₋|) (→ 0 as dt → 0).
    Discrete-hedge study (contract C7, BS.C18; ``varswaps.hedge_error_study``): the paper's hedger
        (eq. 1) is short 1 call (N = −1) and long Δ shares at Black-Scholes σ, rebalanced at
        t_0 … t_(n−1), cash at r, P&L future value at T, no costs, on GBM paths with a chosen
        physical drift μ and σ_real = σ. Per (μ, n): mean, sd and their SEs; per μ the slope of
        ln sd on ln Δt (≈ ½, verified claim M8); Derman-Kamal √(π/4)·σ·vega·e^{rT}/√n is the [H]
        reference (vega the present-value BS vega, carried to T to sit on the sd's future-value
        basis; the PV values are in ``diagnostics["derman_kamal_pv"]``). At finite Δt the P&L distribution depends on μ (ERRATA BS-07): nothing here
        asserts μ-invariance; the exact invariant is E^Q[P&L] = 0 at μ = r (q = 0).

Units
    S, K, prices, P&L, equity, moves: currency (per share; one share and h calls). r: continuous
    decimal per year; σ: decimal per year^0.5; T, maturities and dt: years (dt as given, e.g.
    1/252 ≈ one trading day). Γ is raw calculus (``dlab.core.result.GREEK_UNITS``). Every object
    has a ``units`` entry for every numeric field.

Measure (contract §0.5)
    Figure 1 and the illustration are Black-Scholes model values: measure "Q", copied from the
    ``bsm`` results (model_id "black_scholes" in ``diagnostics``). The bound lines and the S grid
    are deterministic functions of the inputs and carry units only. The discrete-hedge study is a
    simulation on physical paths: measure "P" (the paths' label from ``hedge_error_study``); the
    hedge Greeks are Black-Scholes Q quantities (``diagnostics["greeks_measure"] = "Q"``).

Parameters (C6, C8)
    The paper states none of r, σ or the maturities of Figure 1 (footnote 4: "purely for
    illustrative purposes"), so the defaults K 20, r 5%, σ 30%, T (1.5, 0.75, 0.25) are chosen and
    every caption says so (SPEC v2 §4.1 proposal; owner question §14 #25). The illustration's
    dollar figures cannot come from Black-Scholes with K = 20 and r ≥ 0 (ERRATA BS-24, which
    supersedes the M14 "verified correct" status): the module pins the chosen-parameter values
    (σ 0.6894665655, C 2.833937, Γ 0.038575, equity 9.332126 at the defaults) and never the
    paper's numbers.

Import rules (contract §10; Phase 3 §11)
    The module level imports only the standard library, numpy and dlab (never matplotlib or
    pandas); matplotlib is loaded through ``require_extra`` inside the ``plot_*`` functions only,
    and ``dlab.varswaps.hedging_sim`` inside ``bs73_hedging_convergence_data``; ``dlab/__init__``
    never imports viz.

Sources: Phase 5 interface contract §10 (C6, C8, acceptance table), §5.1-§5.2, §0.5, §0.3 C6-C8;
    SPEC_black_scholes_1973 v1 §4.1-§4.2, §6.5 and v2 §4.1-§4.2, §6.5, §8 Phase 4;
    specs/COMPONENT_CATALOG.md BS.C17, BS.C18; ERRATA BS-07 (with the Phase 5 clarification: no
    μ-invariance at finite Δt), BS-11 (ordering needs q = 0 ≤ r), BS-16 (the asymmetry is third
    order), BS-20 (line B as printed; the tighter bound is ours), BS-21 (C → S only for q = 0),
    BS-24 (the illustration's numbers are not targets; supersedes M14); verified claim M8 (sd
    slope ½). Tags: Figure 1 [R-exact] (exact formula, chosen parameters, qualitative
    replication); hedging illustration [R-approx]; discrete-hedge study [X], Derman-Kamal [H].

Limitations
    * q = 0 throughout (the paper's setting); the figure has no dividend argument.
    * Figure 1 parameters are figure settings: NaN and ±inf raise instead of propagating. Far
      out-of-the-money cells underflow to C = 0 (counted in ``diagnostics["n_call_underflow"]``);
      only there does C touch the tighter bound.
    * The maturities must be strictly decreasing (the paper's T1 > T2 > T3) and S strictly
      increasing from 0 or above.
    * The illustration needs S e^{rT} < K (a forward out-of-the-money call); otherwise no σ gives
      Δ = ½ and ValueError is raised. Its moves must keep S + dS > 0 and dt < T.
    * The illustration is a deterministic worked example (one-sd moves); the Monte Carlo
      discrete-hedge study is ``bs73_hedging_convergence_data``.
    * The study's Monte Carlo values are not pinned (only the slopes and the documented E^Q
      invariant are tested); its defaults (3 μ × 2e4 nested paths × n up to 512) take tens of
      seconds and are meant for the notebook. Nested paths need every n to divide max(n).
    * Figures are static PNG/PDF/SVG (no hover layer); every plotted number is also in the data
      object (the table view) and in the caption or the notebook printout.
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, fields, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.arrays import as_float_array
from .._util.rng import DEFAULT_SEED
from ..core.result import GREEK_UNITS, validate_measure
from ..greeks import bsm as _bsm

__all__ = [
    "Bs73Figure1Data", "bs73_figure1_data",
    "Bs73HedgingIllustration", "bs73_hedging_illustration",
    "Bs73HedgingConvergenceData", "bs73_hedging_convergence_data",
    "format_bs73_hedging_table", "plot_bs73_figure1", "plot_bs73_hedging_convergence",
]

EMPTY: Mapping[str, Any] = MappingProxyType({})

#: default Figure 1 grid: S ∈ [0, _S_MAX_OVER_K · K] with _N_GRID points (C6: S ∈ [0, 40] at K 20)
_S_MAX_OVER_K = 2.0
_N_GRID = 4001
_PARAMS_NOTE = "chosen, not stated in the paper (footnote 4)"

_UNIT_PRICE = "currency per share"
_UNIT_RATE = "continuous rate, decimal per year"
_UNIT_SIGMA = "Black-Scholes volatility, decimal per year^0.5"
_UNIT_YEARS = "years (ACT/365F)"

_F1_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (stock price grid)",
    "maturities": f"{_UNIT_YEARS}: T1 > T2 > T3",
    "call": f"{_UNIT_PRICE}: European call value C(S; K, r, σ, T_j); row j = maturity j, "
            f"columns = S",
    "line_A": f"{_UNIT_PRICE}: upper bound A, C = S",
    "line_B": f"{_UNIT_PRICE}: lower bound B, max(S − K, 0), as printed in the paper",
    "tighter_bound": f"{_UNIT_PRICE}: max(S − K e^(−r T_j), 0), the tighter rational bound (our "
                     f"addition); row j = maturity j",
    "tighter_offsets": f"{_UNIT_PRICE}: K (1 − e^(−r T_j)), the shift of the tighter bound left of "
                       f"line B, per maturity",
    "time_value_at_K": f"{_UNIT_PRICE}: C(K; T_j) at S = K (intrinsic 0), per maturity",
    "K": f"{_UNIT_PRICE} (strike)",
    "r": _UNIT_RATE,
    "sigma": _UNIT_SIGMA,
    "q": "continuous dividend yield, decimal per year (0: the paper's setting)",
})

_ILLUS_UNITS: Mapping[str, str] = MappingProxyType({
    "S": f"{_UNIT_PRICE} (stock price)",
    "K": f"{_UNIT_PRICE} (strike)",
    "r": _UNIT_RATE,
    "T": _UNIT_YEARS,
    "sigma": f"{_UNIT_SIGMA}: chosen so that Δ = 1/2 at (S, K) (d1 = 0)",
    "call": f"{_UNIT_PRICE}: European call value C(S, T)",
    "delta": GREEK_UNITS["delta"],
    "gamma": GREEK_UNITS["gamma"],
    "hedge_ratio": "calls written per share held: 1/Δ (count)",
    "equity": f"{_UNIT_PRICE}: S − hedge_ratio · C, the hedged position's value",
    "moves": f"{_UNIT_PRICE}: instantaneous stock moves dS",
    "instantaneous_pnl": f"{_UNIT_PRICE}: dS − h [C(S + dS, T) − C(S, T)] per move",
    "gamma_term": f"{_UNIT_PRICE}: −(h/2) Γ dS² per move (second order)",
    "remainder": f"{_UNIT_PRICE}: instantaneous_pnl − gamma_term per move (third order and up)",
    "pair_magnitudes": f"{_UNIT_PRICE}: |dS| values for which both +|dS| and −|dS| are moves",
    "asymmetry_ratio": "dimensionless: |P&L(+m) − P&L(−m)| / |P&L(+m) + P&L(−m)| per magnitude m",
    "dts": "years: rebalancing intervals dt (as given; 1/252 ≈ one trading day)",
    "one_sd_move": f"{_UNIT_PRICE}: σ S √dt per dt (arithmetic one-sd move)",
    "one_sd_up": f"{_UNIT_PRICE}: P&L of the up move over dt, revalued at T − dt, equity "
                 f"financed at r",
    "one_sd_down": f"{_UNIT_PRICE}: P&L of the down move over dt, revalued at T − dt, equity "
                   f"financed at r",
    "one_sd_mean": f"{_UNIT_PRICE}: (one_sd_up + one_sd_down) / 2 per dt",
    "mean_to_max_leg": "dimensionless: |one_sd_mean| / max(|one_sd_up|, |one_sd_down|) per dt",
})


# --------------------------------------------------------------------------------------------- #
# helpers: validation, immutability
# --------------------------------------------------------------------------------------------- #
def _is_bool(x: Any) -> bool:
    return isinstance(x, (bool, np.bool_)) or (isinstance(x, np.ndarray) and x.dtype.kind == "b")


def _has_bool(x: Any) -> bool:
    if _is_bool(x):
        return True
    return (isinstance(x, Sequence) and not isinstance(x, (str, bytes))
            and any(_has_bool(v) for v in x))


def _scalar(x: Any, name: str, *, positive: bool = False) -> float:
    """A finite real scalar (bool, None, str and arrays raise ValueError naming ``name``)."""
    if _is_bool(x) or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must be a finite real number, got {x!r}")
    a = as_float_array(x, name)
    if a.ndim != 0:
        raise ValueError(f"{name} must be a scalar, got shape {a.shape}")
    v = float(a)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite (a figure setting, not a data cell), got {v!r}")
    if positive and not v > 0.0:
        raise ValueError(f"{name} must be > 0, got {v!r}")
    return v


def _vector(x: Any, name: str) -> np.ndarray:
    """A non-empty 1-D array of finite reals (a scalar counts as one element)."""
    if _has_bool(x) or isinstance(x, (str, bytes)):
        raise ValueError(f"{name} must hold finite real numbers, got {x!r}")
    a = as_float_array(x, name)
    if a.ndim > 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {a.shape}")
    a = np.atleast_1d(a)
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} must be finite (NaN and inf are not figure settings), "
                         f"got {a.tolist()}")
    return np.array(a, dtype=np.float64, copy=True)


def _ro(x: Any, dtype: Any = np.float64) -> np.ndarray:
    a = np.array(x, dtype=dtype, copy=True)
    a.setflags(write=False)
    return a


def _freeze(x: Any) -> Any:
    """Read-only deep copy of nested mappings (dict -> MappingProxyType, list/tuple -> tuple,
    ndarray -> read-only copy, numpy scalars -> Python scalars)."""
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x, x.dtype)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return float(x)
    return x


def _is_numeric(v: Any) -> bool:
    if isinstance(v, (bool, int, float, np.number)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, Mapping):
        return any(_is_numeric(x) for x in v.values())
    return False


def _seal(obj: Any, arrays: Sequence[str], floats: Sequence[str], ints: Sequence[str] = (),
          int_arrays: Sequence[str] = ()) -> None:
    """Freeze a plot-data object in place (contract §0.5): read-only array copies (``arrays`` as
    float64, ``int_arrays`` as int64), Python-float / Python-int scalars, read-only mappings, a
    valid ``measure`` (single label) or ``measures`` (mixed: every key names a field, every label
    is valid, never both), and a units entry for every numeric field."""
    put = object.__setattr__
    for name in arrays:
        put(obj, name, _ro(getattr(obj, name)))
    for name in int_arrays:
        put(obj, name, _ro(getattr(obj, name), np.int64))
    for name in floats:
        put(obj, name, float(getattr(obj, name)))
    for name in ints:
        put(obj, name, int(getattr(obj, name)))
    names = {f.name for f in fields(obj)}
    if "measures" in names:
        if "measure" in names:
            raise ValueError(f"{type(obj).__name__} carries both measure and measures (§0.5)")
        out: dict[str, tuple[str, ...]] = {}
        for key, labels in dict(obj.measures).items():
            if key not in names:
                raise ValueError(f"{type(obj).__name__}.measures key {key!r} names no field")
            labels = (labels,) if isinstance(labels, str) else tuple(labels)
            if not labels:
                raise ValueError(f"{type(obj).__name__}.measures[{key!r}] is empty")
            out[key] = tuple(validate_measure(lab) for lab in labels)
        put(obj, "measures", MappingProxyType(out))
    else:
        put(obj, "measure", validate_measure(obj.measure))
    put(obj, "units", MappingProxyType(dict(obj.units)))
    put(obj, "diagnostics", _freeze(dict(obj.diagnostics)))
    missing = [f.name for f in fields(obj)
               if f.name not in ("units", "diagnostics", "measures")
               and _is_numeric(getattr(obj, f.name)) and f.name not in obj.units]
    if missing:
        raise ValueError(f"{type(obj).__name__}.units has no entry for the numeric field(s) "
                         f"{missing}")


def _count(x: Any, name: str, minimum: int = 1) -> int:
    """An integer count >= ``minimum`` (Python or numpy integer; bool, float and str raise
    ValueError naming ``name``)."""
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer >= {minimum}, got {x!r}")
    v = int(x)
    if v < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {v}")
    return v


def _counts(x: Any, name: str, minimum: int = 1) -> np.ndarray:
    """A non-empty 1-D tuple of distinct integer counts >= ``minimum`` (ValueError naming
    ``name``)."""
    if isinstance(x, (str, bytes)) or np.ndim(x) != 1 or len(x) == 0:
        raise ValueError(f"{name} must be a non-empty 1-D sequence of integers >= {minimum}, "
                         f"got {x!r}")
    vals = [_count(v, f"{name}[{i}]", minimum) for i, v in enumerate(list(x))]
    if len(set(vals)) != len(vals):
        raise ValueError(f"{name} must hold distinct values, got {vals}")
    return np.array(vals, dtype=np.int64)


def _call(S: Any, K: float, T: Any, r: float, sigma: float):
    """Black-Scholes European call (q = 0) from the single-owner closed form."""
    return _bsm.price(S, K, T, r, sigma, 0.0, "call")


def _years(T: float) -> str:
    return f"{T:g}"


def _dt_text(dt: float) -> str:
    """'1/12' when dt is 1/n to rounding, else the year fraction."""
    n = round(1.0 / dt)
    if n >= 1 and abs(n * dt - 1.0) <= 1e-12:
        return f"1/{n}"
    return f"{dt:.6g}"


# --------------------------------------------------------------------------------------------- #
# Figure 1 (C6)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class Bs73Figure1Data:
    """BS-73 Figure 1: European call value vs stock price for three maturities between the bounds.

    Grid arrays: ``S`` (n,); ``call`` and ``tighter_bound`` (m, n), row j = maturity j;
    ``line_A`` = S and ``line_B`` = max(S − K, 0) (n,). Per maturity (m,): ``maturities``
    (T1 > T2 > T3), ``tighter_offsets`` K(1 − e^{−rT_j}), ``time_value_at_K`` C(K; T_j).
    ``curve_labels`` (one per maturity) and ``series_labels`` (line_A, line_B, tighter_bound) are
    the legend texts. Parameters K, r, sigma (q = 0). Measure "Q". Arrays and mappings are
    read-only; scalars are Python floats.
    """

    S: np.ndarray
    maturities: np.ndarray
    call: np.ndarray
    line_A: np.ndarray
    line_B: np.ndarray
    tighter_bound: np.ndarray
    tighter_offsets: np.ndarray
    time_value_at_K: np.ndarray
    K: float
    r: float
    sigma: float
    curve_labels: tuple[str, ...]
    series_labels: Mapping[str, str]
    caption: str
    q: float = 0.0
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _F1_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("S", "maturities", "call", "line_A", "line_B", "tighter_bound",
                     "tighter_offsets", "time_value_at_K"), ("K", "r", "sigma", "q"))
        n, m = self.S.shape, self.maturities.shape
        if self.S.ndim != 1 or self.maturities.ndim != 1:
            raise ValueError("Bs73Figure1Data.S and .maturities must be one-dimensional")
        for name, shape in (("call", m + n), ("tighter_bound", m + n), ("line_A", n), ("line_B", n),
                            ("tighter_offsets", m), ("time_value_at_K", m)):
            if getattr(self, name).shape != shape:
                raise ValueError(f"Bs73Figure1Data.{name} must have shape {shape}, "
                                 f"got {getattr(self, name).shape}")
        object.__setattr__(self, "curve_labels", tuple(str(x) for x in self.curve_labels))
        if len(self.curve_labels) != m[0]:
            raise ValueError("Bs73Figure1Data.curve_labels needs one label per maturity")
        object.__setattr__(self, "series_labels", MappingProxyType(
            {str(k): str(v) for k, v in self.series_labels.items()}))


def _maturities(x: Any, name: str = "maturities", *, increasing: bool = False) -> np.ndarray:
    """Finite maturities > 0 (years), strictly decreasing (BS-73: T1 > T2 > T3) or, with
    ``increasing``, strictly increasing (Merton-73: τ1 < τ2); ValueError naming ``name``."""
    a = _vector(x, name)
    if not np.all(a > 0.0):
        raise ValueError(f"{name} must be > 0 (years), got {a.tolist()}")
    steps = np.diff(a)
    if increasing and not np.all(steps > 0.0):
        raise ValueError(f"{name} must be strictly increasing, got {a.tolist()}")
    if not increasing and not np.all(steps < 0.0):
        raise ValueError(f"{name} must be strictly decreasing (the paper's T1 > T2 > T3), "
                         f"got {a.tolist()}")
    return a


def _spot_grid(S: Any, K: float, *, s_max_over_k: float = _S_MAX_OVER_K,
               n: int = _N_GRID) -> tuple[np.ndarray, str]:
    """(grid, note): ``None`` -> ``n`` points on [0, s_max_over_k · K]; else a strictly increasing
    1-D array of finite stock prices >= 0 (a scalar is one point; ValueError naming S)."""
    if S is None:
        return np.linspace(0.0, s_max_over_k * K, n), (
            f"default: {n} points on [0, {s_max_over_k:g}K]")
    a = _vector(S, "S")
    if not np.all(a >= 0.0):
        raise ValueError(f"S must be >= 0 (stock prices), got {a.tolist()}")
    if not np.all(np.diff(a) > 0.0):
        raise ValueError(f"S must be strictly increasing (a plot axis), got {a.tolist()}")
    return a, "caller"


def _ordering_note(r: float, *, value: str = "C", maturity: str = "T") -> str:
    """The maturity-ordering statement for a q = 0 call figure (ERRATA BS-11)."""
    if r >= 0.0:
        return (f"{value} increases with {maturity} for q = 0 ≤ r (ERRATA BS-11): the maturity "
                f"curves do not cross")
    return (f"maturity ordering not guaranteed for r = {r:g} < 0 (ERRATA BS-11: deep in-the-money "
            f"calls can lose value with {maturity})")


def bs73_figure1_data(*, K=20.0, r=0.05, sigma=0.30, maturities=(1.5, 0.75, 0.25),
                      S=None) -> Bs73Figure1Data:
    """Figure 1 plot data (C6): C(S) for T1 > T2 > T3, bounds A and B, and the tighter bound.

    ``S=None`` uses 4001 points on [0, 2K] (S ∈ [0, 40] at K 20); otherwise ``S`` is a strictly
    increasing array of finite stock prices ≥ 0 (a scalar is one point). ``maturities`` are
    finite, > 0 and strictly decreasing. K > 0, sigma > 0 and r are finite (r < 0 is allowed and
    flagged: the maturity ordering is then not guaranteed, ERRATA BS-11). Prices come from
    ``dlab.greeks.bsm.price`` (q = 0); the time value at S = K is priced at K exactly. Raises
    ValueError naming the argument for invalid settings.
    """
    K = _scalar(K, "K", positive=True)
    r = _scalar(r, "r")
    sigma = _scalar(sigma, "sigma", positive=True)
    T = _maturities(maturities)
    grid, grid_note = _spot_grid(S, K)

    res = _call(grid[None, :], K, T[:, None], r, sigma)
    atm = _call(K, K, T, r, sigma)
    if res.measure != atm.measure:
        raise ValueError(f"the pricer labels its curves {res.measure!r} and its strike values "
                         f"{atm.measure!r}")
    call = np.asarray(res.price, dtype=np.float64).reshape(T.size, grid.size)
    tv = np.asarray(atm.price, dtype=np.float64).reshape(T.size)
    offsets = -K * np.expm1(-r * T)                       # K (1 − e^{−rT}), cancellation-free
    tighter = np.maximum(grid[None, :] - K * np.exp(-r * T)[:, None], 0.0)
    line_b = np.maximum(grid - K, 0.0)
    underflow = int(np.count_nonzero((call == 0.0) & (grid[None, :] > 0.0)))
    ordering = _ordering_note(r)

    curve_labels = tuple(f"T{j + 1} = {_years(t)} y" for j, t in enumerate(T))
    series_labels = {
        "line_A": "A: C = S (upper bound)",
        "line_B": "B: C = max(S − K, 0) (lower bound, as printed)",
        "tighter_bound": "max(S − K e^{−rT}, 0): tighter bound (our addition)",
    }
    mats = " > ".join(f"T{j + 1} {_years(t)}" for j, t in enumerate(T))
    tv_sep = " > " if np.all(np.diff(tv) < 0.0) else " / "
    caption = (
        f"BS-73 Figure 1 (the relation between option value and stock price): Black-Scholes "
        f"European call value C(S) vs S ∈ [{grid[0]:g}, {grid[-1]:g}] ({grid.size} points) for "
        f"K {K:g}, r {r:g}, σ {sigma:g}, q 0 and maturities {mats} y; r, σ and the maturities are "
        f"{_PARAMS_NOTE}; line A: C = S (upper bound); line B: C = max(S − K, 0) (lower bound, as "
        f"printed); dashed: the tighter bound max(S − K e^(−rT), 0) (our addition; ERRATA BS-20), "
        f"K(1 − e^(−rT)) = {' / '.join(f'{x:.4f}' for x in offsets)} left of line B; time value "
        f"at S = K {tv_sep.join(f'{x:.6f}' for x in tv)}"
        + ("" if r >= 0.0 else f"; {ordering}"))
    diagnostics = {
        "engine": "dlab.greeks.bsm.price (q = 0)",
        "model_id": res.model_id,
        "parameters": _PARAMS_NOTE,
        "line_B": "drawn as printed, max(S − K, 0) (ERRATA BS-20)",
        "maturity_ordering": ordering,
        "n_call_underflow": underflow,
        "s_grid": grid_note,
        "tag": "R-exact (exact formula, chosen parameters; qualitative replication, SPEC v1 §4.1)",
    }
    return Bs73Figure1Data(
        S=grid, maturities=T, call=call, line_A=grid, line_B=line_b, tighter_bound=tighter,
        tighter_offsets=offsets, time_value_at_K=tv, K=K, r=r, sigma=sigma,
        curve_labels=curve_labels, series_labels=series_labels, caption=caption,
        measure=validate_measure(res.measure), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# hedging illustration (C8)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class Bs73HedgingIllustration:
    """BS-73 hedging illustration (pp. 641-642) at chosen parameters (C8; ERRATA BS-24).

    Scalars: S, K, r, T; ``sigma`` (Δ = ½ at (S, K)); ``call``, ``delta``, ``gamma``;
    ``hedge_ratio`` = 1/Δ (calls written per share); ``equity`` = S − hedge_ratio · call.
    Per instantaneous move (k,): ``moves``, ``instantaneous_pnl``, ``gamma_term``, ``remainder``.
    Per paired magnitude (p,): ``pair_magnitudes``, ``asymmetry_ratio``. Per interval (d,): ``dts``,
    ``one_sd_move``, ``one_sd_up``, ``one_sd_down``, ``one_sd_mean``, ``mean_to_max_leg``.
    Measure "Q". Arrays are read-only; scalars are Python floats.
    """

    S: float
    K: float
    r: float
    T: float
    sigma: float
    call: float
    delta: float
    gamma: float
    hedge_ratio: float
    equity: float
    moves: np.ndarray
    instantaneous_pnl: np.ndarray
    gamma_term: np.ndarray
    remainder: np.ndarray
    pair_magnitudes: np.ndarray
    asymmetry_ratio: np.ndarray
    dts: np.ndarray
    one_sd_move: np.ndarray
    one_sd_up: np.ndarray
    one_sd_down: np.ndarray
    one_sd_mean: np.ndarray
    mean_to_max_leg: np.ndarray
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _ILLUS_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("moves", "instantaneous_pnl", "gamma_term", "remainder", "pair_magnitudes",
                     "asymmetry_ratio", "dts", "one_sd_move", "one_sd_up", "one_sd_down",
                     "one_sd_mean", "mean_to_max_leg"),
              ("S", "K", "r", "T", "sigma", "call", "delta", "gamma", "hedge_ratio", "equity"))
        for group in (("moves", "instantaneous_pnl", "gamma_term", "remainder"),
                      ("pair_magnitudes", "asymmetry_ratio"),
                      ("dts", "one_sd_move", "one_sd_up", "one_sd_down", "one_sd_mean",
                       "mean_to_max_leg")):
            shape = getattr(self, group[0]).shape
            bad = [g for g in group
                   if getattr(self, g).ndim != 1 or getattr(self, g).shape != shape]
            if bad:
                raise ValueError(f"Bs73HedgingIllustration: {bad} must be 1-D with the shape "
                                 f"{shape} of {group[0]}")


def _pairs(moves: np.ndarray, pnl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Magnitudes m > 0 with both +m and −m among the moves (first occurrence order) and the
    asymmetry |P&L(+m) − P&L(−m)| / |P&L(+m) + P&L(−m)|."""
    mags, ratios = [], []
    for m in moves:
        m = float(m)
        if m <= 0.0 or m in mags:
            continue
        up = np.flatnonzero(moves == m)
        down = np.flatnonzero(moves == -m)
        if up.size and down.size:
            a, b = float(pnl[up[0]]), float(pnl[down[0]])
            mags.append(m)
            ratios.append(abs(a - b) / abs(a + b))
    return np.array(mags, dtype=np.float64), np.array(ratios, dtype=np.float64)


def bs73_hedging_illustration(*, S=15.0, K=20.0, r=0.05, T=1.0, moves=(5, -5, 1, -1),
                              dts=(1 / 12, 1 / 52, 1 / 252, 1 / 2520)) -> Bs73HedgingIllustration:
    """The hedging illustration (C8): long 1 share, short 1/Δ calls with Δ = ½ at (S, K).

    σ = sqrt(2[ln(K/S) − rT]/T) makes d1 = 0 (needs S e^{rT} < K; otherwise ValueError naming
    S). ``moves`` are instantaneous stock moves dS (finite, S + dS > 0); ``dts`` are rebalancing
    intervals (finite, 0 < dt < T). Every value comes from ``dlab.greeks.bsm.price`` (q = 0) per
    the contract §10 definition (module docstring). Raises ValueError naming the argument.
    """
    S = _scalar(S, "S", positive=True)
    K = _scalar(K, "K", positive=True)
    r = _scalar(r, "r")
    T = _scalar(T, "T", positive=True)
    dS = _vector(moves, "moves")
    if not np.all(S + dS > 0.0):
        raise ValueError(f"moves must keep the stock price positive (S + dS > 0 with S {S:g}), "
                         f"got {dS.tolist()}")
    dt = _vector(dts, "dts")
    if not (np.all(dt > 0.0) and np.all(dt < T)):
        raise ValueError(f"dts must lie in (0, T) with T {T:g} (revaluation at T − dt), "
                         f"got {dt.tolist()}")
    excess = math.log(K / S) - r * T                       # σ²T/2 at d1 = 0
    if not excess > 0.0:
        raise ValueError(f"no volatility gives Δ = 1/2: d1 = 0 needs S e^(rT) < K, got S {S:g}, "
                         f"K {K:g}, r {r:g}, T {T:g} (S e^(rT) = {S * math.exp(r * T):.6g})")
    sigma = math.sqrt(2.0 * excess / T)

    base = _bsm.price(S, K, T, r, sigma, 0.0, "call", greeks=True)
    C, delta, gamma = float(base.price), float(base.greeks.delta), float(base.greeks.gamma)
    h = 1.0 / delta
    equity = S - h * C

    moved = _call(S + dS, K, T, r, sigma)
    inst = dS - h * (np.asarray(moved.price, dtype=np.float64).reshape(dS.size) - C)
    gamma_term = -0.5 * h * gamma * dS * dS
    remainder = inst - gamma_term
    mags, ratios = _pairs(dS, inst)

    move = sigma * S * np.sqrt(dt)
    later = _call(np.stack([S + move, S - move]), K, T - dt, r, sigma)
    later_px = np.asarray(later.price, dtype=np.float64).reshape(2, dt.size)
    financing = equity * np.expm1(r * dt)
    up = move - h * (later_px[0] - C) - financing
    down = -move - h * (later_px[1] - C) - financing
    mean = 0.5 * (up + down)
    ratio = np.abs(mean) / np.maximum(np.abs(up), np.abs(down))

    labels = {base.measure, moved.measure, later.measure}
    if len(labels) != 1:
        raise ValueError(f"the pricer labels disagree: {sorted(labels)}")
    pairs_text = "; ".join(f"±{m:g}: {x:.4f}" for m, x in zip(mags, ratios)) or "none"
    caption = (
        f"BS-73 hedging illustration (pp. 641-642; worked example, [R-approx]): long 1 share, "
        f"short {h:g} calls (Δ = ½ at S {S:g}, K {K:g}), equity S − {h:g}C = {equity:.4f}; "
        f"σ {sigma:.10f} chosen so that d1 = 0 at r {r:g}, T {_years(T)} (q 0; chosen: the "
        f"paper's dollar figures are illustrative, footnote 4, and are not targets, ERRATA BS-24); "
        f"C {C:.6f}, Γ {gamma:.6f}. Instantaneous moves dS "
        f"{', '.join(f'{x:+g}' for x in dS)}: P&L {' / '.join(f'{x:.6f}' for x in inst)} (a loss "
        f"in both directions: second order, gamma term −(1/(2Δ))Γ dS²; the asymmetry is third "
        f"order, ERRATA BS-16; |up − down|/|up + down| {pairs_text}). One-sd moves ±σS√dt over dt "
        f"{', '.join(_dt_text(x) for x in dt)} y, revalued at T − dt with the equity financed at "
        f"r: mean {' / '.join(f'{x:.3g}' for x in mean)}; |mean|/max|leg| "
        f"{' / '.join(f'{x:.2g}' for x in ratio)} (the hedge becomes riskless as dt → 0)")
    diagnostics = {
        "engine": "dlab.greeks.bsm.price (q = 0)",
        "model_id": base.model_id,
        "parameters": "chosen so that Δ = 1/2 at (S, K); the paper's numbers are illustrative "
                      "(footnote 4) and not targets (ERRATA BS-24, supersedes M14)",
        "definition": "Phase 5 interface contract §10 C8 (normative): arithmetic one-sd move, "
                      "revaluation at T − dt, equity financed at r",
        "tag": "R-approx (chosen parameters)",
    }
    return Bs73HedgingIllustration(
        S=S, K=K, r=r, T=T, sigma=sigma, call=C, delta=delta, gamma=gamma, hedge_ratio=h,
        equity=equity, moves=dS, instantaneous_pnl=inst, gamma_term=gamma_term,
        remainder=remainder, pair_magnitudes=mags, asymmetry_ratio=ratios, dts=dt,
        one_sd_move=move, one_sd_up=up, one_sd_down=down, one_sd_mean=mean,
        mean_to_max_leg=ratio, caption=caption, measure=validate_measure(base.measure),
        diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# text table
# --------------------------------------------------------------------------------------------- #
def _g(x: float) -> str:
    """Ten significant digits with an explicit sign (parsable, rtol ~5e-11)."""
    return f"{float(x):+.10g}"


def _table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    out = ["  " + "  ".join(h.ljust(w) for h, w in zip(headers, widths)).rstrip()]
    out += ["  " + "  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows]
    return out


def format_bs73_hedging_table(illustration) -> str:
    """The hedging illustration as a plain-text table (UTF-8; ten significant digits).

    Rows: the chosen parameters and position; one row per instantaneous move ("dS +5": P&L,
    gamma term, remainder); one row per paired magnitude ("|dS| 5": P&L up, P&L down, asymmetry);
    one row per interval ("dt 1/12": one-sd move, up, down, mean, |mean|/max|leg|). Raises
    ValueError naming ``illustration`` for anything but a ``Bs73HedgingIllustration``.
    """
    d = illustration
    if not isinstance(d, Bs73HedgingIllustration):
        raise ValueError(f"illustration must be a Bs73HedgingIllustration (from "
                         f"bs73_hedging_illustration), got {type(d).__name__}")
    h = d.hedge_ratio
    lines = [
        f"BS-73 hedging illustration (chosen parameters; ERRATA BS-24: the paper's dollar figures "
        f"are not targets; measure {d.measure})",
        f"S {d.S:g}, K {d.K:g}, r {d.r:g}, T {_years(d.T)} y, q 0; "
        f"σ {d.sigma:.10g} (Δ = ½, d1 = 0); "
        f"C {d.call:.10g}; Γ {d.gamma:.10g}",
        f"position: long 1 share, short {h:g} calls; equity S − {h:g}C = {d.equity:.10g}",
        "",
        "Instantaneous moves (no time passes): P&L = dS − h[C(S + dS) − C(S)], gamma term "
        "−(h/2)Γ dS², remainder = P&L − gamma term",
    ]
    rows = [(f"dS {m:+g}", _g(p), _g(g), _g(q)) for m, p, g, q in
            zip(d.moves, d.instantaneous_pnl, d.gamma_term, d.remainder)]
    lines += _table(("move", "P&L", "gamma term", "remainder"), rows)
    lines += ["", "Asymmetry (third order, ERRATA BS-16): "
                  "|P&L(+m) − P&L(−m)| / |P&L(+m) + P&L(−m)|"]
    if d.pair_magnitudes.size:
        inst = dict(zip(d.moves.tolist(), d.instantaneous_pnl.tolist()))
        rows = [(f"|dS| {m:g}", _g(inst[m]), _g(inst[-m]), f"{x:.10g}")
                for m, x in zip(d.pair_magnitudes.tolist(), d.asymmetry_ratio.tolist())]
        lines += _table(("magnitude", "P&L up", "P&L down", "asymmetry"), rows)
    else:
        lines.append("  (no ± pairs among the moves)")
    lines += ["", "One-sd moves dS = ±σS√dt over dt, revalued at T − dt, equity financed at r "
                  "(the hedge becomes riskless as dt → 0)"]
    rows = [(f"dt {_dt_text(t)}", f"{m:.10g}", _g(u), _g(w), _g(a), f"{x:.10g}")
            for t, m, u, w, a, x in zip(d.dts, d.one_sd_move, d.one_sd_up, d.one_sd_down,
                                        d.one_sd_mean, d.mean_to_max_leg)]
    lines += _table(("interval", "1-sd move", "P&L up", "P&L down", "mean", "|mean|/max|leg|"),
                    rows)
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- #
# discrete-hedge convergence study (BS.C18 through dlab.varswaps.hedging_sim)
# --------------------------------------------------------------------------------------------- #
_CONV_UNITS: Mapping[str, str] = MappingProxyType({
    "mus": "decimal per year: physical (P) price drift μ of each row (chosen)",
    "n_rebalances": "count: equal hedge intervals over [0, T] (rebalancing at t_0 … t_(n−1))",
    "dt": f"{_UNIT_YEARS}: hedge interval Δt = T / n per column",
    "mean": "currency per option (N = −1 applied), future value at T: mean hedged P&L (row μ, "
            "column n)",
    "stderr_mean": "currency per option, future value at T: standard error of the mean (iid paths)",
    "sd": "currency per option, future value at T: sample sd of the hedged P&L (ddof 1)",
    "stderr_sd": "currency per option, future value at T: sd·√((κ − 1)/(4 n_paths)), κ the sample "
                 "kurtosis",
    "slope": "dimensionless: least-squares slope of ln sd on ln Δt per μ (≈ ½)",
    "derman_kamal": "currency per option, future value at T (the sd's basis): "
                    "√(π/4)·σ·vega_BS·e^{rT}/√n per column, vega_BS the present-value Black-Scholes "
                    "vega ([H] reference at σ_real = σ_implied; PV values in "
                    "diagnostics['derman_kamal_pv'])",
    "S": f"{_UNIT_PRICE} (initial stock price)",
    "K": f"{_UNIT_PRICE} (strike)",
    "T": _UNIT_YEARS,
    "r": _UNIT_RATE,
    "sigma": f"{_UNIT_SIGMA}: σ_real of the paths = σ_implied of the hedge",
    "N": "count: signed number of options (−1: the BS-73 short-option hedger, paper eq. 1)",
    "n_paths": "count: simulated paths per μ (common random numbers across μ and n)",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class Bs73HedgingConvergenceData:
    """BS-73 discrete-hedge study (BS.C18): hedged P&L statistics per drift μ and rebalance count.

    Per row μ (a,): ``mus``, ``slope``. Per column n (b,): ``n_rebalances`` (int), ``dt``,
    ``derman_kamal``. Grids (a, b): ``mean``, ``stderr_mean``, ``sd``, ``stderr_sd``. Scalars S, K,
    T, r, sigma, N (−1); ``n_paths`` (int). ``curve_labels`` (one per μ). Measure "P" (the paths'
    label; the hedge uses Black-Scholes Q Greeks, ``diagnostics["greeks_measure"]``). Arrays and
    mappings are read-only; scalars are Python floats / ints.
    """

    mus: np.ndarray
    n_rebalances: np.ndarray
    dt: np.ndarray
    mean: np.ndarray
    stderr_mean: np.ndarray
    sd: np.ndarray
    stderr_sd: np.ndarray
    slope: np.ndarray
    derman_kamal: np.ndarray
    S: float
    K: float
    T: float
    r: float
    sigma: float
    N: float
    n_paths: int
    curve_labels: tuple[str, ...]
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _CONV_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("mus", "dt", "mean", "stderr_mean", "sd", "stderr_sd", "slope",
                     "derman_kamal"), ("S", "K", "T", "r", "sigma", "N"), ints=("n_paths",),
              int_arrays=("n_rebalances",))
        a, b = self.mus.shape, self.n_rebalances.shape
        for name, shape in (("mean", a + b), ("stderr_mean", a + b), ("sd", a + b),
                            ("stderr_sd", a + b), ("slope", a), ("dt", b), ("derman_kamal", b)):
            if getattr(self, name).shape != shape:
                raise ValueError(f"Bs73HedgingConvergenceData.{name} must have shape {shape}, "
                                 f"got {getattr(self, name).shape}")
        object.__setattr__(self, "curve_labels", tuple(str(x) for x in self.curve_labels))
        if len(self.curve_labels) != a[0]:
            raise ValueError("Bs73HedgingConvergenceData.curve_labels needs one label per μ")


def bs73_hedging_convergence_data(*, S=100.0, K=100.0, T=0.25, r=0.02, sigma=0.2,
                                  mus=(-0.3, 0.0, 0.3), n_rebalances=(8, 16, 32, 64, 128, 256, 512),
                                  n_paths=20_000, seed=DEFAULT_SEED) -> Bs73HedgingConvergenceData:
    """The BS-73 discrete-hedge study (C7, BS.C18) through ``dlab.varswaps.hedge_error_study``.

    The paper's hedger (eq. 1): short 1 call (N = −1) hedged with Black-Scholes deltas at
    ``sigma``, rebalanced at the n path times t_0 … t_(n−1), cash at ``r``, P&L future value at T,
    no costs (flagged), q = 0; GBM paths with each chosen physical drift in ``mus`` and
    σ_real = ``sigma``; nested paths (common random numbers across μ and n: every n must divide
    max(n_rebalances)). ``seed`` per R3 (``None`` draws and records entropy in
    ``diagnostics["seed"]``). Raises ValueError naming the argument.
    """
    S = _scalar(S, "S", positive=True)
    K = _scalar(K, "K", positive=True)
    T = _scalar(T, "T", positive=True)
    r = _scalar(r, "r")
    sigma = _scalar(sigma, "sigma", positive=True)
    mu = _vector(mus, "mus")
    ns = _counts(n_rebalances, "n_rebalances")
    P = _count(n_paths, "n_paths", minimum=2)
    from ..varswaps.hedging_sim import hedge_error_study

    st = hedge_error_study(S, K, T, r, 0.0, sigma, mus=tuple(mu.tolist()), sigma_real=sigma,
                           n_rebalances=tuple(ns.tolist()), n_paths=P, right="call", N=-1.0,
                           cost_rate=0.0, discount="fv", nested=True, seed=seed)
    dts = T / ns.astype(np.float64)
    curve_labels = tuple(f"μ = {m:g}" for m in mu)
    slopes = " / ".join(f"{s:.3f}" for s in np.asarray(st.slope))
    caption = (
        f"BS-73 discrete-hedge study (BS.C18; paper eq. 1): short 1 call (N = −1) delta-hedged at "
        f"Black-Scholes σ {sigma:g}, rebalanced n ∈ {{{', '.join(str(n) for n in ns)}}} times "
        f"over T {_years(T)} y, cash at r {r:g}, q 0, no costs, P&L future value at T; GBM paths "
        f"with σ_real = σ and physical drifts μ ∈ {{{', '.join(f'{m:g}' for m in mu)}}} (explicit "
        f"drift, conventions §7), S {S:g}, K {K:g}; S, K, T, r, σ and μ are chosen (the paper "
        f"states none; contract §5.2 market); {P:,} paths per μ, common random numbers across μ "
        f"and n (seed {st.diagnostics['seed']}). The sd of the P&L falls like √Δt: log-log "
        f"slopes {slopes} (μ order; the continuous-hedge limit, verified claim M8); at finite Δt "
        f"the P&L distribution depends on μ (ERRATA BS-07: never μ-invariant; only E^Q[P&L] = 0 "
        f"at μ = r); dashed: Derman-Kamal √(π/4)·σ·vega·e^(rT)/√n ([H], σ_real = σ_implied; "
        f"future value at T like the sd)")
    diagnostics = {
        "engine": "dlab.varswaps.hedging_sim.hedge_error_study (nested=True, N=-1, discount='fv')",
        "ledger": "dlab.attribution.variance.hedged_pnl_ledger (the only hedging ledger, V14)",
        "seed": st.diagnostics["seed"],
        "seed_drawn": st.diagnostics["seed_drawn"],
        "crn": st.diagnostics["crn"],
        "flags": tuple(st.flags),
        "greeks_measure": st.diagnostics["greeks_measure"],
        "kurtosis": st.diagnostics["kurtosis"],
        "parameters": "chosen (contract §5.2 market; the paper states no hedging parameters)",
        "note": "no μ-invariance at finite Δt (ERRATA BS-07); E^Q[P&L] = 0 at μ = r − q with "
                "σ_real = σ_implied and no costs (contract C7)",
        "derman_kamal_pv": st.derman_kamal,
        "derman_kamal_basis": "future value at T (hedge_error_study diagnostics "
                              "'derman_kamal_on_sd_basis'): the PV reference × e^{rT}",
        "tag": "X (hedge-error study); Derman-Kamal H",
    }
    return Bs73HedgingConvergenceData(
        mus=mu, n_rebalances=ns, dt=dts, mean=st.mean, stderr_mean=st.stderr_mean, sd=st.sd,
        stderr_sd=st.stderr_sd, slope=st.slope,
        derman_kamal=np.asarray(st.diagnostics["derman_kamal_on_sd_basis"], dtype=float), S=S, K=K,
        T=T, r=r,
        sigma=sigma, N=-1.0, n_paths=P, curve_labels=curve_labels, caption=caption,
        measure=validate_measure(st.measure), diagnostics=diagnostics)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def _plot_kit() -> tuple[Any, Any, Any, Any, Any]:
    """(pyplot, _figure, PALETTE, INK, RC_PARAMS), loaded lazily (``viz.attribution`` owns the
    captioned figure layout and ``save_figure``)."""
    from ._style import INK, PALETTE, RC_PARAMS
    from .attribution import _figure, _pyplot

    return _pyplot(), _figure, PALETTE, INK, RC_PARAMS


def _require_data(d: Any, cls: type, maker: str, name: str = "d") -> None:
    if not isinstance(d, cls):
        raise ValueError(f"{name} must be a {cls.__name__} (from {maker}), got {type(d).__name__}")


def _single_axes(plt: Any, figure: Any, ax: Any, width: float, height: float,
                 caption: str) -> tuple[Any, Any]:
    """(figure, axes): a new captioned figure, or the figure of a caller's axes (no caption)."""
    if ax is None:
        fig, main = figure(plt, width, height, caption)
        return fig, main.add_subplot()
    return ax.figure, ax


def _plain_ticks(ax: Any, which: str, values: Any) -> None:
    """Major ticks exactly at ``values`` labelled with ``:g`` (no scientific mantissa on log
    axes) and no minor tick labels."""
    ticker = _require_ticker()
    axis = ax.xaxis if which == "x" else ax.yaxis
    vals = [float(v) for v in np.atleast_1d(values)]
    axis.set_major_locator(ticker.FixedLocator(vals))
    axis.set_major_formatter(ticker.FixedFormatter([f"{v:g}" for v in vals]))
    axis.set_minor_formatter(ticker.NullFormatter())


def _thousands(ax: Any, which: str = "y") -> None:
    """Axis tick labels with thousands separators (no offset text such as '1e6')."""
    ticker = _require_ticker()
    axis = ax.xaxis if which == "x" else ax.yaxis
    axis.set_major_formatter(ticker.FuncFormatter(lambda v, _pos: f"{v:,.0f}"))


def _require_ticker() -> Any:
    from .._util.compat import require_extra

    return require_extra("matplotlib.ticker")


def _hues(PALETTE: Sequence[str], k: int, what: str) -> Sequence[str]:
    """The first ``k`` categorical slots in fixed order (dataviz: hues are never cycled)."""
    if k > len(PALETTE):
        raise ValueError(f"at most {len(PALETTE)} {what} can be coloured (hues are never cycled); "
                         f"got {k}")
    return PALETTE[:k]


def plot_bs73_figure1(d, *, ax=None):
    """Draw BS-73 Figure 1: C(S) for T1 > T2 > T3 (series slots 1-3), line A (C = S, muted),
    line B (max(S − K, 0) as printed, secondary ink) and the tighter bounds max(S − K e^{−rT_j}, 0)
    dashed in each maturity's hue ("our addition"). With ``ax=None`` a captioned figure
    (``d.caption``) is created. Returns the Figure."""
    _require_data(d, Bs73Figure1Data, "bs73_figure1_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.curve_labels), "maturities")
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.2, 4.8, d.caption)
        ax.plot(d.S, d.line_A, color=INK["muted"], lw=1.0, zorder=1, gid="line:A",
                label=d.series_labels["line_A"])
        ax.plot(d.S, d.line_B, color=INK["secondary"], lw=1.0, zorder=1, gid="line:B",
                label=d.series_labels["line_B"])
        for j in range(len(d.curve_labels)):
            ax.plot(d.S, d.tighter_bound[j], color=hues[j], lw=0.9, ls=(0, (4, 3)), zorder=2,
                    gid=f"line:tighter:{j}",
                    label=d.series_labels["tighter_bound"] if j == 0 else None)
        for j, label in enumerate(d.curve_labels):
            ax.plot(d.S, d.call[j], color=hues[j], lw=2.0, zorder=3, gid=f"line:call:{j}",
                    label=label)
        ax.axvline(d.K, color=INK["grid"], lw=1.0, zorder=0)
        ax.annotate(f"K = {d.K:g}", xy=(d.K, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(3, -4), textcoords="offset points", va="top", fontsize=7.5,
                    color=INK["muted"])
        ax.set_xlim(float(d.S[0]), float(d.S[-1]))
        top = float(np.max(d.call))
        ax.set_ylim(0.0, 1.08 * max(top, float(d.S[-1]) - d.K))
        ax.set_xlabel("stock price S")
        ax.set_ylabel("call value C (per share)")
        ax.set_title("BS-73 Figure 1: option value vs stock price", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_bs73_hedging_convergence(d):
    """Draw the BS-73 discrete-hedge study: (left) sd of the hedged P&L vs Δt on log-log axes,
    one line per μ (series slots in μ order) with the Derman-Kamal reference dashed; (right) the
    mean P&L ± 1.96 SE vs n per μ against zero. The caption is ``d.caption``. Returns the
    Figure."""
    _require_data(d, Bs73HedgingConvergenceData, "bs73_hedging_convergence_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    hues = _hues(PALETTE, len(d.curve_labels), "drifts")
    n = d.n_rebalances.astype(np.float64)
    k = len(d.curve_labels)
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 10.5, 4.4, d.caption)
        ax, axm = main.subplots(1, 2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        for a, label in enumerate(d.curve_labels):
            ax.plot(d.dt, d.sd[a], "o-", color=hues[a], lw=1.8, ms=5, mec=INK["surface"],
                    mew=1.2, zorder=3, gid=f"line:sd:{a}",
                    label=f"{label} (slope {d.slope[a]:.3f})")
        ax.plot(d.dt, d.derman_kamal, color=INK["muted"], lw=1.0, ls=(0, (4, 3)), zorder=2,
                gid="line:derman_kamal", label="Derman-Kamal √(π/4)σ·vega·e^(rT)/√n [H]")
        ax.set_xlabel("hedge interval Δt = T/n (years)")
        ax.set_ylabel("sd of the hedged P&L (per option)")
        ax.set_title("sd falls like √Δt", loc="left", fontsize=9.5)
        ax.legend(loc="upper left")
        axm.set_xscale("log", base=2)
        axm.axhline(0.0, color=INK["baseline"], lw=0.9, zorder=1)
        for a, label in enumerate(d.curve_labels):
            shift = 1.0 + 0.04 * (a - (k - 1) / 2.0)          # dodge the error bars
            eb = axm.errorbar(n * shift, d.mean[a], yerr=1.96 * d.stderr_mean[a], fmt="o-",
                              color=hues[a], lw=1.4, ms=4.5, capsize=2.0, label=label)
            eb.lines[0].set_gid(f"line:mean:{a}")
            for bar in eb.lines[2]:
                bar.set_gid(f"errorbar:mean:{a}")
        axm.set_xticks(n)
        axm.set_xticklabels([str(int(v)) for v in d.n_rebalances])
        axm.minorticks_off()
        axm.set_xlabel("rebalances n")
        axm.set_ylabel("mean hedged P&L ± 1.96 SE (per option)")
        axm.set_title("the mean → 0 as Δt → 0 for every μ", loc="left", fontsize=9.5)
        axm.legend(loc="lower right")
    return fig
