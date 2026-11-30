"""Bachelier (1900) figures (Phase 8): the paper's Figs 1-11 and the lab's new figures, as plot data plus plots.

Purpose
    Representative outputs of the Bachelier (1900) lab (contract §3.1; catalog BA.C18; spec §4). Every plotted
    number comes from the ``dlab.bachelier`` / ``dlab.models.bachelier`` function it illustrates (``carry``,
    ``primes``, ``first_passage``, ``bridge``, ``replication``, ``price_forward``, ``implied_normal_vol``,
    ``paths.simulate_paths``); nothing is typed in by hand. ``notebooks/bachelier1900.py`` builds the figures.

API (prefix ``ba_``; frozen, eq=False data objects with ``measure`` / ``measures``, ``units``, ``caption``)
    ba_fig1_2_data()   -> BaCarryData        Figs 1-2: the true price line (slope b) and the forward's monthly
                                             liquidation steps (schematic) [R-approx]
    ba_fig3_data()     -> BaForwardPayoffData Fig 3: the forward payoff y = x
    ba_fig4_6_data()   -> BaPrimePayoffData  Figs 4 / 6: prime payoffs with a positive / negative foot
    ba_fig5_data()     -> BaPrimeDensityData Fig 5: the density with the foot m and the spread m + h marked
    ba_fig7_10_data()  -> BaCombinationData  Figs 7-10: combinations of forwards and primes at the calculated
                                             spreads for h in {50, 25, 10}, a = 5 sqrt 30 ("calculated, not as
                                             printed")
    ba_fig11_data()    -> BaAbsorbedData     Fig 11: free density, image and absorbed density (curve DKM)
    ba_density_fan_data()   -> BaDensityFanData   new: densities widening like sqrt(t)
    ba_prime_curve_data()   -> BaPrimeCurveData   new: h(m) with -dh/dm = P_ex and d2h/dm2 = density
    ba_fp_density_data()    -> BaFirstPassageData new: first-passage density with mode / median / relative median
    ba_touch_rule_data()    -> BaTouchRuleData    new: the touch "2x rule" against bridge-corrected MC (seeded)
    ba_bs_comparison_data() -> BaBsComparisonData new: Bachelier vs Black-76 price ratio and the vol-translation
                                                   error surfaces
    ba_hedging_data()       -> BaHedgingData      new: the delta-hedging illustration (project extension [X])
    plot_ba_*(d): matplotlib through ``require_extra`` inside each call (a captioned Figure; save with
    ``dlab.viz.attribution.save_figure``).

Equations
    Paper units by default: centimes, calendar days, k = 5 c per sqrt(day), sigma_n = k sqrt(2 pi) per sqrt(day),
    sigma_T = sigma_n sqrt(t), a = k sqrt(t); b = 0.264 c / day. Fig 1-2: true price quoted + j b; the forward's
    quote steps by n b at each monthly liquidation (n = 30 days) and stays flat in between (schematic: the paper's
    figures are line drawings with no data). Primes: h = E[(X - m)+] solved for m (``primes.prime``). Fig 11: p_abs
    = (1/sigma_T)[phi(x/sigma_T) - phi((2c - x)/sigma_T)], mass 1 - P_touch (``first_passage``). Bridge
    comparison: sigma_n = exact ATM translation of sigma_ln (``bridge.normal_from_lognormal``); ratio Bachelier /
    Black-76 price per (K/F, sigma sqrt T); vol-translation error implied_normal_vol(Black-76)/sigma_n^ATM - 1.

Units
    Every data object carries a ``units`` entry for every numeric field (price units are centimes in the paper
    figures, currency per share elsewhere; times in days for the paper figures, years for the hedging data).

Measures
    "Q-model:bachelier" for the fair-game figures; "P" for the carry schematic (a drift) and the hedging P&L
    (P paths; hedge priced under "Q-model:bachelier", recorded in diagnostics); the Black-76 comparison carries
    ``measures`` (field -> ("Q-model:bachelier", "Q")).

Import rules
    Module level: standard library, numpy and private helpers of ``dlab.viz.bs1973``; ``dlab.bachelier``,
    ``dlab.models`` and ``dlab.vol`` load inside the builders; matplotlib only inside the plot functions.

Sources: Phase 8 interface contract §0.3 BA10, BA11, FG1, FG2, §3.1, §3.2 BL-G17; SPEC_bachelier_1900 §3.6-§3.11,
    §4 (figures 1-11 and the new figures), §6.5; catalog BA.C18; ERRATA BA-06, BA-10, BA-13, BA-26. Tags
    [R-approx] (paper figures: schematic / calculated, not as printed), [X] (hedging, comparison surfaces).

Limitations
    * The paper's figures are line drawings: Figs 1-10 are reproduced as shapes from formulas, with the
      calculated quotes (the printed example quotes are unreadable in the source); no observed data.
    * Static figures (no hover layer); every plotted number is in the data object.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.rng import DEFAULT_SEED
from .bs1973 import EMPTY, _count, _hues, _plot_kit, _require_data, _scalar, _seal, _vector

__all__ = [
    "BaCarryData", "ba_fig1_2_data", "plot_ba_fig1_2",
    "BaForwardPayoffData", "ba_fig3_data", "plot_ba_fig3",
    "BaPrimePayoffData", "ba_fig4_6_data", "plot_ba_fig4_6",
    "BaPrimeDensityData", "ba_fig5_data", "plot_ba_fig5",
    "BaCombinationData", "ba_fig7_10_data", "plot_ba_fig7_10",
    "BaAbsorbedData", "ba_fig11_data", "plot_ba_fig11",
    "BaDensityFanData", "ba_density_fan_data", "plot_ba_density_fan",
    "BaPrimeCurveData", "ba_prime_curve_data", "plot_ba_prime_curve",
    "BaFirstPassageData", "ba_fp_density_data", "plot_ba_fp_density",
    "BaTouchRuleData", "ba_touch_rule_data", "plot_ba_touch_rule",
    "BaBsComparisonData", "ba_bs_comparison_data", "plot_ba_bs_comparison",
    "BaHedgingData", "ba_hedging_data", "plot_ba_hedging",
]

_Q = "Q-model:bachelier"
_C = "centimes"
_D = "calendar days"
_PAPER = ("Paper units: centimes and calendar days; k = 5 c per sqrt(day), sigma_n = k sqrt(2 pi), a = k sqrt(t), "
          "b = 0.264 c/day (Bachelier 1900; spec §3.0)")
_SOURCES = "Sources: SPEC_bachelier_1900 §3.6-§3.11, §4; catalog BA.C18; dlab.bachelier"
_SQ2PI = math.sqrt(2.0 * math.pi)


def _k_sigma() -> float:
    from ..bachelier.estimation import sigma_n_from_k
    from ..bachelier.replication import K_1900

    return float(sigma_n_from_k(K_1900))


def _grid(x, default: np.ndarray, name: str) -> np.ndarray:
    return default if x is None else _vector(x, name)


def _density(x: np.ndarray, sT: float) -> np.ndarray:
    return np.exp(-0.5 * (x / sT) ** 2) / (_SQ2PI * sT)


# ------------------------------------------------------------------------------------------------ Figs 1-2
@dataclass(frozen=True, kw_only=True, eq=False)
class BaCarryData:
    """Figs 1-2 (schematic): ``days`` (n,), ``true_price`` = quoted + j b (n,), ``forward_quote`` (n,) the quote
    that steps by n b at each liquidation, ``liquidations`` (days of the steps), ``b``, ``quoted``,
    ``coupon_accrual`` and ``contango`` per period, ``period`` (days). measure "P" (a carry drift)."""

    days: np.ndarray
    true_price: np.ndarray
    forward_quote: np.ndarray
    liquidations: np.ndarray
    b: float
    quoted: float
    coupon_accrual: float
    contango: float
    period: int
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "days": _D, "true_price": _C + " (quoted + j b)", "forward_quote": _C + " (steps of n b at liquidations)",
        "liquidations": _D, "b": _C + " per calendar day", "quoted": _C, "coupon_accrual": _C + " per period",
        "contango": _C + " per period", "period": _D}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("days", "true_price", "forward_quote", "liquidations"),
              ("b", "quoted", "coupon_accrual", "contango"), ("period",))


def ba_fig1_2_data(*, quoted=0.0, contango=None, n_periods=3) -> BaCarryData:
    """Figs 1-2: the true price line and the forward's liquidation steps over ``n_periods`` monthly periods
    (30 calendar days). ``contango`` per period defaults to the value that gives b = 0.264 c/day with the coupon
    accrual 300 x 30/365 (``carry.carry_per_day``). Deterministic; outside R1."""
    from ..bachelier.carry import B_1900, carry_per_day, cash_drift, true_price

    period = 30
    q = _scalar(quoted, "quoted")
    acc = float(cash_drift(period))
    con = acc - period * B_1900 if contango is None else _scalar(contango, "contango")
    n_p = _count(n_periods, "n_periods")
    b = carry_per_day(acc, con, period)
    days = np.arange(0, n_p * period + 1, dtype=np.float64)
    tp = np.asarray(true_price(q, days, b), dtype=np.float64)
    fwd = q + period * b * np.floor(days / period)
    liq = np.arange(period, n_p * period + 1, period, dtype=np.float64)
    cap = (f"Bachelier (1900) Figs 1-2 (schematic). True price j days ahead = quoted + j b with b = (coupon accrual "
           f"{acc:.2f} - contango {con:.2f})/{period} = {b:.4f} c/day (carry.carry_per_day; BA-07, BA-17, BA-24); "
           f"the forward's quote steps by n b = {period * b:.2f} c at each monthly liquidation. Line drawings in "
           f"the paper: shapes only, no data. {_PAPER}. Measure P (a drift). {_SOURCES}.")
    return BaCarryData(days=days, true_price=tp, forward_quote=fwd, liquidations=liq, b=b, quoted=q,
                       coupon_accrual=acc, contango=con, period=period, caption=cap)


# ------------------------------------------------------------------------------------------------ Fig 3
@dataclass(frozen=True, kw_only=True, eq=False)
class BaForwardPayoffData:
    """Fig 3: the forward (firm) purchase payoff ``payoff`` = ``x`` (deviation from the true price). Measure
    "Q-model:bachelier" (fair game: E[X] = 0)."""

    x: np.ndarray
    payoff: np.ndarray
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({"x": _C + " (X_T, deviation from the forward)",
                                                 "payoff": _C + " (buyer)"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "payoff"), ())


def ba_fig3_data(*, x=None) -> BaForwardPayoffData:
    """Fig 3: y = x on ``x`` (default [-100, 100] centimes). Deterministic."""
    xs = _grid(x, np.linspace(-100.0, 100.0, 201), "x")
    cap = (f"Bachelier (1900) Fig 3: the forward purchase pays X_T - 0 = x (a fair game, E[X_T] = 0). {_PAPER}. "
           f"Measure Q-model:bachelier. {_SOURCES}.")
    return BaForwardPayoffData(x=xs, payoff=xs.copy(), caption=cap)


# ------------------------------------------------------------------------------------------------ Figs 4 / 6
def _quotes(premia, t_days: float):
    from ..bachelier.primes import prime

    s = _k_sigma()
    return [prime(float(h), s, t_days) for h in premia]


_PP_UNITS = MappingProxyType({
    "x": _C + " (X_T)", "payoff": _C + " (buyer, (x - m)+ - h); row j = premium j", "h": _C + " (premia)",
    "m": _C + " (calculated feet)", "spread": _C + " (m + h)", "t_days": _D, "sigma_T": _C})


@dataclass(frozen=True, kw_only=True, eq=False)
class BaPrimePayoffData:
    """Figs 4 / 6: prime payoffs (x - m)+ - h for a small premium (positive foot, Fig 4) and a large premium
    (negative foot, Fig 6) at ``t_days``: ``x`` (n,), ``payoff`` (2, n), ``h``, ``m``, ``spread`` (2,), ``sigma_T``.
    Feet calculated by ``primes.prime`` ("calculated, not as printed")."""

    x: np.ndarray
    payoff: np.ndarray
    h: np.ndarray
    m: np.ndarray
    spread: np.ndarray
    t_days: float
    sigma_T: float
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: _PP_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "payoff", "h", "m", "spread"), ("t_days", "sigma_T"))


def ba_fig4_6_data(*, t_days=30.0, premia=(10.0, 50.0), x=None) -> BaPrimePayoffData:
    """Figs 4 / 6 at ``t_days`` (default 30) for ``premia`` (default 10 c: foot m > 0; 50 c: m < 0)."""
    t = _scalar(t_days, "t_days", positive=True)
    hs = _vector(premia, "premia")
    qs = _quotes(hs, t)
    xs = _grid(x, np.linspace(-150.0, 150.0, 301), "x")
    m = np.array([q.m for q in qs])
    pay = np.maximum(xs[None, :] - m[:, None], 0.0) - hs[:, None]
    parts = "; ".join(f"h {q.h:g}: m {q.m:+.2f}, spread {q.spread:.2f}" for q in qs)
    cap = (f"Bachelier (1900) Figs 4 and 6: prime payoffs (x - m)+ - h at {t:g} days ({parts}); feet calculated by "
           f"inverting h = E[(X - m)+] (primes.prime; BA-11, BA-26), not read from the paper. {_PAPER}. Measure "
           f"Q-model:bachelier. {_SOURCES}.")
    return BaPrimePayoffData(x=xs, payoff=pay, h=hs, m=m, spread=m + hs, t_days=t, sigma_T=qs[0].sigma_T,
                             caption=cap)


# ------------------------------------------------------------------------------------------------ Fig 5
@dataclass(frozen=True, kw_only=True, eq=False)
class BaPrimeDensityData:
    """Fig 5: the density of X_T with the foot ``m`` and the spread ``spread`` = m + h marked; ``p_exercise`` =
    P(X > m), ``p_profit`` = P(X > m + h)."""

    x: np.ndarray
    density: np.ndarray
    h: float
    m: float
    spread: float
    p_exercise: float
    p_profit: float
    t_days: float
    sigma_T: float
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "x": _C, "density": "per centime", "h": _C, "m": _C, "spread": _C, "p_exercise": "probability",
        "p_profit": "probability", "t_days": _D, "sigma_T": _C}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "density"), ("h", "m", "spread", "p_exercise", "p_profit", "t_days", "sigma_T"))


def ba_fig5_data(*, t_days=30.0, h=25.0, x=None) -> BaPrimeDensityData:
    """Fig 5 at ``t_days`` for the premium ``h`` (default 25 c at 30 days: m = 4.91, spread 29.91)."""
    t = _scalar(t_days, "t_days", positive=True)
    q = _quotes([_scalar(h, "h", positive=True)], t)[0]
    xs = _grid(x, np.linspace(-4.0, 4.0, 401) * q.sigma_T, "x")
    cap = (f"Bachelier (1900) Fig 5: density of X_T at {t:g} days (sigma_T {q.sigma_T:.2f} c) with the foot m = "
           f"{q.m:.2f} and the spread m + h = {q.spread:.2f} of the prime h = {q.h:g}: P(exercise) = "
           f"{q.p_exercise:.4f}, P(profit) = {q.p_profit:.4f} (calculated). {_PAPER}. Measure Q-model:bachelier. "
           f"{_SOURCES}.")
    return BaPrimeDensityData(x=xs, density=_density(xs, q.sigma_T), h=q.h, m=q.m, spread=q.spread,
                              p_exercise=q.p_exercise, p_profit=q.p_profit, t_days=t, sigma_T=q.sigma_T, caption=cap)


# ------------------------------------------------------------------------------------------------ Figs 7-10
#: figure -> ((instrument, quantity), ...): "forward" or a premium in centimes (calculated feet at 30 days)
BA_COMBINATIONS: Mapping[str, tuple[tuple[Any, int], ...]] = MappingProxyType({
    "Fig 7": (("forward", 1), (25.0, -1)),
    "Fig 8": (("forward", 1), (25.0, -2)),
    "Fig 9": ((50.0, 1), (10.0, -1)),
    "Fig 10": ((50.0, 1), (10.0, -2)),
})
_COMBO_TEXT = {"Fig 7": "forward bought, prime 25 sold", "Fig 8": "forward bought, two primes 25 sold",
               "Fig 9": "prime 50 bought, prime 10 sold", "Fig 10": "prime 50 bought, two primes 10 sold"}


@dataclass(frozen=True, kw_only=True, eq=False)
class BaCombinationData:
    """Figs 7-10: combination payoffs (``BA_COMBINATIONS``) on ``x`` (n,): ``payoff`` (4, n) row per figure;
    the calculated ``h`` (3,) = (50, 25, 10), ``m``, ``spread`` (3,) at ``t_days`` (a = 5 sqrt(t)). Labelled
    "calculated, not as printed"."""

    figures: tuple[str, ...]
    descriptions: tuple[str, ...]
    x: np.ndarray
    payoff: np.ndarray
    h: np.ndarray
    m: np.ndarray
    spread: np.ndarray
    t_days: float
    a: float
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "x": _C + " (X_T)", "payoff": _C + " (row j = figure j)", "h": _C, "m": _C, "spread": _C, "t_days": _D,
        "a": _C + " (5 sqrt t)"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "payoff", "h", "m", "spread"), ("t_days", "a"))


def ba_fig7_10_data(*, t_days=30.0, x=None) -> BaCombinationData:
    """Figs 7-10 at ``t_days`` (default 30, a = 5 sqrt 30) with the calculated spreads at h in {50, 25, 10}."""
    t = _scalar(t_days, "t_days", positive=True)
    hs = np.array([50.0, 25.0, 10.0])
    qs = _quotes(hs, t)
    feet = {float(q.h): q for q in qs}
    xs = _grid(x, np.linspace(-150.0, 150.0, 301), "x")
    rows = []
    for fig, legs in BA_COMBINATIONS.items():
        y = np.zeros_like(xs)
        for inst, qty in legs:
            if inst == "forward":
                y = y + qty * xs
            else:
                q = feet[float(inst)]
                y = y + qty * (np.maximum(xs - q.m, 0.0) - q.h)
        rows.append(y)
    m = np.array([q.m for q in qs])
    cap = (f"Bachelier (1900) Figs 7-10: combinations of forwards and primes at {t:g} days ("
           + "; ".join(f"{f}: {_COMBO_TEXT[f]}" for f in BA_COMBINATIONS)
           + "). Spreads m + h = " + ", ".join(f"{q.spread:.2f} (h {q.h:g})" for q in qs)
           + f" with a = 5 sqrt {t:g} = {5.0 * math.sqrt(t):.3f}: calculated, not as printed (the paper's example "
           f"quotes are unreadable in the source; BA-26). {_PAPER}. Measure Q-model:bachelier. {_SOURCES}.")
    return BaCombinationData(figures=tuple(BA_COMBINATIONS),
                             descriptions=tuple(_COMBO_TEXT[f] for f in BA_COMBINATIONS),
                             x=xs, payoff=np.array(rows), h=hs, m=m, spread=m + hs, t_days=t,
                             a=5.0 * math.sqrt(t), caption=cap)


# ------------------------------------------------------------------------------------------------ Fig 11
@dataclass(frozen=True, kw_only=True, eq=False)
class BaAbsorbedData:
    """Fig 11 (curve DKM): ``free`` density, ``image`` term and ``absorbed`` = free - image on the start side of the
    barrier ``c`` (0 beyond); ``mass`` (quadrature of the library density) and ``no_touch_mass`` = 1 - P_touch
    (closed form), ``touch_prob``."""

    x: np.ndarray
    free: np.ndarray
    image: np.ndarray
    absorbed: np.ndarray
    c: float
    t_days: float
    sigma_T: float
    mass: float
    no_touch_mass: float
    touch_prob: float
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "x": _C, "free": "per centime", "image": "per centime", "absorbed": "per centime", "c": _C + " (barrier)",
        "t_days": _D, "sigma_T": _C, "mass": "probability (quadrature)", "no_touch_mass": "probability (closed form)",
        "touch_prob": "probability"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "free", "image", "absorbed"),
              ("c", "t_days", "sigma_T", "mass", "no_touch_mass", "touch_prob"))


def ba_fig11_data(*, t_days=30.0, c=None, x=None) -> BaAbsorbedData:
    """Fig 11 at ``t_days`` with the barrier ``c`` (default a = 5 sqrt(t) centimes). The mass is computed by
    scipy quadrature of ``first_passage.absorbed_density`` (checked against 1 - P_touch)."""
    from scipy import integrate

    from ..bachelier import first_passage as fp

    t = _scalar(t_days, "t_days", positive=True)
    s = _k_sigma()
    sT = s * math.sqrt(t)
    cv = 5.0 * math.sqrt(t) if c is None else _scalar(c, "c", positive=True)
    xs = _grid(x, np.linspace(-4.0 * sT, cv + 0.6 * sT, 401), "x")
    free = _density(xs, sT)
    image = _density(2.0 * cv - xs, sT)
    absorbed = np.asarray(fp.absorbed_density(xs, cv, s, t), dtype=np.float64)
    mass = integrate.quad(lambda v: fp.absorbed_density(v, cv, s, t), -40.0 * sT, cv, epsabs=1e-14, epsrel=1e-12,
                          limit=400, points=[0.0])[0]
    ntm = float(fp.no_touch_mass(cv, s, t))
    cap = (f"Bachelier (1900) Fig 11 (curve DKM): free density, image term and the absorbed (no-touch) density for a "
           f"barrier c = {cv:.2f} c at {t:g} days (method of images, spec §3.8). Mass {mass:.10f} = 1 - P_touch = "
           f"{ntm:.10f}. {_PAPER}. Measure Q-model:bachelier. {_SOURCES}.")
    return BaAbsorbedData(x=xs, free=free, image=image, absorbed=absorbed, c=cv, t_days=t,
                          sigma_T=sT, mass=mass, no_touch_mass=ntm, touch_prob=float(fp.touch_prob(cv, s, t)),
                          caption=cap)


# ------------------------------------------------------------------------------------------------ density fan
@dataclass(frozen=True, kw_only=True, eq=False)
class BaDensityFanData:
    """Densities of X_t for ``t_days`` (k,) on ``x`` (n,): ``density`` (k, n); ``sigma_T`` and ``a`` (k,) grow like
    sqrt(t) (the "law of the square root of time")."""

    x: np.ndarray
    t_days: np.ndarray
    density: np.ndarray
    sigma_T: np.ndarray
    a: np.ndarray
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({"x": _C, "t_days": _D, "density": "per centime (row j = t_j)",
                                                 "sigma_T": _C, "a": _C + " (ATM value k sqrt t)"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x", "t_days", "density", "sigma_T", "a"), ())


def ba_density_fan_data(*, t_days=(1.0, 5.0, 10.0, 20.0, 30.0, 45.0), x=None) -> BaDensityFanData:
    """Density fan: N(0, sigma_n^2 t) densities for ``t_days`` (default 1 ... 45 days), paper units."""
    from ..bachelier.primes import atm_quantities

    ts = _vector(t_days, "t_days")
    if np.any(ts <= 0):
        raise ValueError("t_days must be > 0")
    s = _k_sigma()
    atm = [atm_quantities(s, float(t)) for t in ts]
    sT = np.array([r.sigma_T for r in atm])
    xs = _grid(x, np.linspace(-3.5, 3.5, 401) * float(sT.max()), "x")
    dens = np.array([_density(xs, v) for v in sT])
    cap = (f"Density of the deviation X_t at {', '.join(f'{t:g}' for t in ts)} days: the spread widens like sqrt(t) "
           f"(a = k sqrt t = {', '.join(f'{r.a:.2f}' for r in atm)} c). New figure (not in the paper; spec §4 item "
           f"7). {_PAPER}. Measure Q-model:bachelier. {_SOURCES}.")
    return BaDensityFanData(x=xs, t_days=ts, density=dens, sigma_T=sT, a=np.array([r.a for r in atm]), caption=cap)


# ------------------------------------------------------------------------------------------------ h(m) curve
@dataclass(frozen=True, kw_only=True, eq=False)
class BaPrimeCurveData:
    """h(m) = E[(X - m)+] on ``m`` with its derivatives: ``h``; ``p_exercise`` = Phi(-m/sigma_T) and ``fd_slope``
    = -dh/dm by central differences of the library value; ``density`` and ``fd_curvature`` = d2h/dm2; ``law`` =
    h (m + h)/a^2 (BA-11)."""

    m: np.ndarray
    h: np.ndarray
    p_exercise: np.ndarray
    fd_slope: np.ndarray
    density: np.ndarray
    fd_curvature: np.ndarray
    law: np.ndarray
    t_days: float
    sigma_T: float
    a: float
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "m": _C + " (foot)", "h": _C + " (premium)", "p_exercise": "probability", "fd_slope": "probability (-dh/dm)",
        "density": "per centime", "fd_curvature": "per centime (d2h/dm2)", "law": "dimensionless", "t_days": _D,
        "sigma_T": _C, "a": _C}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("m", "h", "p_exercise", "fd_slope", "density", "fd_curvature", "law"),
              ("t_days", "sigma_T", "a"))


def ba_prime_curve_data(*, t_days=30.0, m=None) -> BaPrimeCurveData:
    """h(m) at ``t_days`` (paper units) with -dh/dm = P_ex and d2h/dm2 = density overlays (finite differences of
    ``primes.prime_value`` with step 1e-4 sigma_T)."""
    from scipy.special import ndtr

    from ..bachelier.primes import prime_value

    t = _scalar(t_days, "t_days", positive=True)
    s = _k_sigma()
    sT = s * math.sqrt(t)
    a = sT / _SQ2PI
    ms = _grid(m, np.linspace(-2.5, 2.5, 201) * sT, "m")
    e = 1e-4 * sT
    h = np.asarray(prime_value(ms, s, t), dtype=np.float64)
    up = np.asarray(prime_value(ms + e, s, t), dtype=np.float64)
    dn = np.asarray(prime_value(ms - e, s, t), dtype=np.float64)
    cap = (f"Prime value h(m) = E[(X - m)+] at {t:g} days (sigma_T {sT:.2f} c): its slope is minus the exercise "
           f"probability P(X > m) and its curvature is the density (finite differences of the library value lie on "
           f"the closed forms); h (m + h) ~ a^2 only near m = 0 (BA-11). New figure. {_PAPER}. Measure "
           f"Q-model:bachelier. {_SOURCES}.")
    return BaPrimeCurveData(m=ms, h=h, p_exercise=ndtr(-ms / sT), fd_slope=-(up - dn) / (2 * e),
                            density=_density(ms, sT), fd_curvature=(up - 2 * h + dn) / (e * e),
                            law=h * (ms + h) / (a * a), t_days=t, sigma_T=sT, a=a, caption=cap)


# ------------------------------------------------------------------------------------------------ FP density
@dataclass(frozen=True, kw_only=True, eq=False)
class BaFirstPassageData:
    """First-passage density ``density`` and cdf ``cdf`` on ``tau`` (days) for a level ``c``; ``mode``, ``median``,
    ``relative_median`` (within ``horizon``) and ``touch_prob`` at the horizon."""

    tau: np.ndarray
    density: np.ndarray
    cdf: np.ndarray
    c: float
    horizon: float
    mode: float
    median: float
    relative_median: float
    touch_prob: float
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "tau": _D, "density": "per day", "cdf": "probability", "c": _C, "horizon": _D, "mode": _D, "median": _D,
        "relative_median": _D, "touch_prob": "probability"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("tau", "density", "cdf"), ("c", "horizon", "mode", "median", "relative_median", "touch_prob"))


def ba_fp_density_data(*, horizon=30.0, c=None, tau=None) -> BaFirstPassageData:
    """First-passage density of the level ``c`` (default a = 5 sqrt(horizon) centimes) over ``tau`` in days."""
    from ..bachelier import first_passage as fp

    T = _scalar(horizon, "horizon", positive=True)
    s = _k_sigma()
    cv = 5.0 * math.sqrt(T) if c is None else _scalar(c, "c", positive=True)
    taus = _grid(tau, np.linspace(0.0, 2.0 * T, 401), "tau")
    r = fp.first_passage(cv, s, T)
    cap = (f"First-passage time to c = {cv:.2f} c (sigma_n = 5 sqrt(2 pi) c per sqrt day): mode {r.mode:.2f} d "
           f"(c^2/(3 sigma^2)), median {r.median:.2f} d (6.59 x mode), mean infinite; within a {T:g}-day horizon the "
           f"touch probability is {r.touch_prob:.4f} and half of the touches happen by {r.relative_median:.2f} d "
           f"(relative median; BA-04). New figure. {_PAPER}. Measure Q-model:bachelier. {_SOURCES}.")
    return BaFirstPassageData(tau=taus, density=np.asarray(fp.fp_density(taus, cv, s), dtype=np.float64),
                              cdf=np.asarray(fp.fp_cdf(taus, cv, s), dtype=np.float64), c=cv, horizon=T,
                              mode=r.mode, median=r.median, relative_median=r.relative_median,
                              touch_prob=r.touch_prob, caption=cap)


# ------------------------------------------------------------------------------------------------ touch rule
@dataclass(frozen=True, kw_only=True, eq=False)
class BaTouchRuleData:
    """Touch probability against Monte Carlo for barriers ``c_over_a`` (k,) at sigma_n = T = 1: ``closed`` =
    2 (1 - Phi(c)) (the 2x terminal-tail rule), ``mc_bridge`` (bridge-corrected, unbiased) and ``mc_grid``
    (grid dates only, biased low) with their standard errors. Seeded (R3; ``diagnostics["seed"]``)."""

    c_over_a: np.ndarray
    c: np.ndarray
    closed: np.ndarray
    terminal_tail_x2: np.ndarray
    mc_bridge: np.ndarray
    se_bridge: np.ndarray
    mc_grid: np.ndarray
    se_grid: np.ndarray
    n_paths: int
    n_steps: int
    caption: str
    measure: str = _Q
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "c_over_a": "dimensionless (c / a)", "c": "price units (sigma_n = T = 1)", "closed": "probability",
        "terminal_tail_x2": "probability (2 P(X_T > c))", "mc_bridge": "probability", "se_bridge": "probability",
        "mc_grid": "probability", "se_grid": "probability", "n_paths": "count", "n_steps": "count"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("c_over_a", "c", "closed", "terminal_tail_x2", "mc_bridge", "se_bridge", "mc_grid", "se_grid"),
              (), ("n_paths", "n_steps"))


def ba_touch_rule_data(*, c_over_a=(0.25, 0.5, 1.0, 1.5, 2.0, 3.0), n_paths=20000, n_steps=50,
                       seed=DEFAULT_SEED) -> BaTouchRuleData:
    """Touch "2x rule" against exact ABM Monte Carlo (``paths.simulate_paths``, Brownian-bridge barrier; BA-13).
    One child stream per barrier from ``make_rng(seed)[0].spawn(k)`` and two grand-children (bridge, grid) per
    barrier; ``seed`` per R3 (default ``DEFAULT_SEED``; None draws and records fresh entropy; a Generator is
    used in place and recorded as "generator"). Outside R1."""
    from scipy.special import ndtr

    from .._util.rng import make_rng
    from ..bachelier.first_passage import touch_prob
    from ..models.paths import BarrierSpec, simulate_paths

    ratios = _vector(c_over_a, "c_over_a")
    if np.any(ratios <= 0):
        raise ValueError("c_over_a must be > 0")
    n_p = _count(n_paths, "n_paths", 2)
    n_s = _count(n_steps, "n_steps")
    rng, info = make_rng(seed)
    cs = ratios / _SQ2PI
    est = {"bridge": [], "grid": []}
    se = {"bridge": [], "grid": []}
    for c, child in zip(cs, rng.spawn(len(cs))):
        a, b = child.spawn(2)
        for key, gen, bridge in (("bridge", a, True), ("grid", b, False)):
            sim = simulate_paths(0.0, 1.0, n_s, n_p, model="abm", mu=0.0, sigma=1.0, measure=_Q, r=0.0, q=0.0,
                                 seed=gen, barrier=BarrierSpec(level=float(c), side="up", bridge=bridge))
            y = 1.0 - np.asarray(sim.barrier.survival_weight)
            est[key].append(y.mean())
            se[key].append(y.std(ddof=1) / math.sqrt(n_p))
    closed = np.asarray(touch_prob(cs, 1.0, 1.0), dtype=np.float64)
    cap = (f"Touch probability of a level c (c/a = {', '.join(f'{v:g}' for v in ratios)}; sigma_n = T = 1): closed "
           f"form 2 (1 - Phi(c/sigma_T)) = twice the terminal tail (reflection), exact ABM Monte Carlo with the "
           f"Brownian-bridge crossing rule (an endpoint at or beyond c counts as touched; BA-13) and the same "
           f"simulation monitored on its {n_s} grid dates only (biased low). {n_p} paths per point, seed "
           f"{info['seed']}. New figure. Measure Q-model:bachelier. {_SOURCES}.")
    return BaTouchRuleData(c_over_a=ratios, c=cs, closed=closed, terminal_tail_x2=2.0 * ndtr(-cs),
                           mc_bridge=np.array(est["bridge"]), se_bridge=np.array(se["bridge"]),
                           mc_grid=np.array(est["grid"]), se_grid=np.array(se["grid"]), n_paths=n_p, n_steps=n_s,
                           caption=cap, diagnostics={"seed": info["seed"], "seed_drawn": info["seed_drawn"],
                                                     "streams": "make_rng(seed)[0].spawn(k), then .spawn(2)"})


# ------------------------------------------------------------------------------------------------ BS comparison
@dataclass(frozen=True, kw_only=True, eq=False)
class BaBsComparisonData:
    """Bachelier against Black-76 on a (``moneyness`` K/F (n,), ``vol_sqrt_T`` sigma_ln sqrt T (k,)) grid with
    sigma_n the exact ATM translation: ``price_ratio`` (k, n) = Bachelier / Black-76 and ``vol_error`` (k, n) =
    implied_normal_vol(Black-76) / sigma_n^ATM - 1. ``measures``: both fields ("Q-model:bachelier", "Q")."""

    moneyness: np.ndarray
    vol_sqrt_T: np.ndarray
    price_ratio: np.ndarray
    vol_error: np.ndarray
    F: float
    T: float
    caption: str
    measures: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({"price_ratio": (_Q, "Q"), "vol_error": (_Q, "Q")}))
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "moneyness": "K / F (dimensionless)", "vol_sqrt_T": "sigma_ln sqrt(T) (dimensionless)",
        "price_ratio": "dimensionless (Bachelier / Black-76 price)", "vol_error": "dimensionless (relative)",
        "F": "price units", "T": "years"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("moneyness", "vol_sqrt_T", "price_ratio", "vol_error"), ("F", "T"))


def ba_bs_comparison_data(*, moneyness=None, vol_sqrt_T=None, F=100.0, T=1.0) -> BaBsComparisonData:
    """Price-ratio and vol-translation error surfaces (calls; r = 0: the discount factor cancels)."""
    from ..bachelier.bridge import normal_from_lognormal
    from ..models.bachelier import price_forward
    from ..models.black_scholes import black76_price
    from ..vol.implied import implied_normal_vol

    Fv = _scalar(F, "F", positive=True)
    Tv = _scalar(T, "T", positive=True)
    mny = _grid(moneyness, np.linspace(0.7, 1.3, 61), "moneyness")
    vst = _grid(vol_sqrt_T, np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.6]), "vol_sqrt_T")
    if np.any(mny <= 0) or np.any(vst <= 0):
        raise ValueError("moneyness and vol_sqrt_T must be > 0")
    K = Fv * mny[None, :]
    sig = (vst / math.sqrt(Tv))[:, None]
    sn = np.asarray(normal_from_lognormal(sig, Fv, Tv), dtype=np.float64)
    b76 = np.asarray(black76_price(Fv, K, Tv, 0.0, sig, "call").price, dtype=np.float64)
    bach = np.asarray(price_forward(Fv, K, Tv, sn, "call").price, dtype=np.float64)
    ivn = np.asarray(implied_normal_vol(b76, Fv, K, Tv, "call"), dtype=np.float64)
    cap = (f"Bachelier against Black-76 (F {Fv:g}, T {Tv:g}, calls, same discounting): price ratio with sigma_n the "
           f"exact ATM-forward translation of sigma_ln (equal to 1 at K = F by construction; BA-10), and the "
           f"strike-by-strike normal vol implied from the Black-76 price relative to that ATM sigma_n (the normal "
           f"model has no skew, the lognormal one has a normal-vol skew). New figure. Measures Q-model:bachelier "
           f"and Q. {_SOURCES}; dlab.vol.implied.implied_normal_vol.")
    return BaBsComparisonData(moneyness=mny, vol_sqrt_T=vst, price_ratio=bach / b76, vol_error=ivn / sn - 1.0, F=Fv,
                              T=Tv, caption=cap)


# ------------------------------------------------------------------------------------------------ hedging
@dataclass(frozen=True, kw_only=True, eq=False)
class BaHedgingData:
    """The delta-hedging illustration (``replication.hedging_illustration``; project extension [X]): per
    rebalancing count, ``mean_pnl``, ``sd_pnl``, ``se_mean_pnl``, ``mean_costs``; ``slope`` the log-log slope of the
    sd against N (~ -1/2); the P&L samples ``pnl_coarse`` / ``pnl_fine`` at the smallest / largest count."""

    n_rebalances: np.ndarray
    mean_pnl: np.ndarray
    sd_pnl: np.ndarray
    se_mean_pnl: np.ndarray
    mean_costs: np.ndarray
    pnl_coarse: np.ndarray
    pnl_fine: np.ndarray
    slope: float
    premium: float
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "n_rebalances": "count", "mean_pnl": "time-T price units", "sd_pnl": "time-T price units",
        "se_mean_pnl": "time-T price units", "mean_costs": "time-T price units", "pnl_coarse": "time-T price units",
        "pnl_fine": "time-T price units", "slope": "dimensionless (log sd per log N)",
        "premium": "price units at t = 0"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("mean_pnl", "sd_pnl", "se_mean_pnl", "mean_costs", "pnl_coarse", "pnl_fine"),
              ("slope", "premium"), int_arrays=("n_rebalances",))


def ba_hedging_data(*, sigma_n=20.0, T=0.5, K=100.0, F0=100.0, mu=0.0, financing_rate=0.0,
                    n_rebalances=(4, 8, 16, 32, 64, 128), n_paths=4000, transaction_cost=0.0,
                    seed=0) -> BaHedgingData:
    """Wraps ``hedging_illustration`` (explicit drift ``mu`` and ``financing_rate``; R3 ``seed``)."""
    from ..bachelier.replication import hedging_illustration

    out = hedging_illustration(sigma_n=sigma_n, T=T, K=K, F0=F0, mu=mu, financing_rate=financing_rate,
                               n_rebalances=n_rebalances, n_paths=n_paths, transaction_cost=transaction_cost,
                               seed=seed)
    n = np.asarray(out["n_rebalances"], dtype=np.float64)
    sd = np.asarray(out["sd_pnl"])
    slope = float(np.polyfit(np.log(n), np.log(sd), 1)[0]) if n.size > 1 else math.nan
    inp = out["inputs"]
    cap = (f"Delta-hedged short Bachelier call (sigma_n {inp['sigma_n']:g}, T {inp['T']:g} y, K {inp['K']:g}, F0 "
           f"{inp['F0']:g}; P drift {inp['mu']:g} per year, financing {inp['financing_rate']:g}, transaction cost "
           f"{inp['transaction_cost']:g}{'' if out['costs_booked'] else ' (costs not booked)'}): the P&L sd falls "
           f"like N^(-1/2) (fitted slope {slope:.3f}) as the hedge is rebalanced N times; {inp['n_paths']} paths, "
           f"seed {out['diagnostics']['seed']}. Project extension [X], not in the 1900 paper. Measure P (hedge priced "
           f"under Q-model:bachelier). {_SOURCES}.")
    order = np.argsort(n)
    return BaHedgingData(n_rebalances=out["n_rebalances"], mean_pnl=out["mean_pnl"], sd_pnl=sd,
                         se_mean_pnl=out["se_mean_pnl"], mean_costs=out["mean_costs"],
                         pnl_coarse=out["pnl"][order[0]], pnl_fine=out["pnl"][order[-1]], slope=slope,
                         premium=out["premium"], caption=cap,
                         diagnostics={"seed": out["diagnostics"]["seed"], "costs_booked": out["costs_booked"],
                                      "flags": out["flags"], "pricing_measure": out["pricing_measure"],
                                      "tag": out["tag"]})


# ------------------------------------------------------------------------------------------------ plots
@contextmanager
def _canvas(d, cls, maker, width=7.2, height=4.2, ncols=1):
    """(figure, axes, PALETTE, INK) inside the dlab rc context; matplotlib loaded lazily."""
    _require_data(d, cls, maker)
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, width, height, d.caption)
        yield fig, main.subplots(1, ncols), PALETTE, INK


def plot_ba_fig1_2(d):
    """Figs 1-2: the true price line (series slot 1) and the forward's liquidation steps (slot 2)."""
    with _canvas(d, BaCarryData, "ba_fig1_2_data") as (fig, ax, P, INK):
        ax.plot(d.days, d.true_price, color=P[0], lw=1.5, gid="line:true_price", label="true price quoted + j b")
        ax.step(d.days, d.forward_quote, where="post", color=P[1], lw=1.3, gid="line:forward_steps",
                label="forward quote (monthly liquidation steps)")
        for t in d.liquidations:
            ax.axvline(t, color=INK["grid"], lw=0.8, zorder=0)
        ax.set_xlabel("calendar days j")
        ax.set_ylabel("centimes above the quoted price")
        ax.set_title("Figs 1-2: true price and forward liquidations (schematic)", loc="left")
        ax.legend(frameon=False)
        return fig


def plot_ba_fig3(d):
    """Fig 3: the forward payoff y = x."""
    with _canvas(d, BaForwardPayoffData, "ba_fig3_data", 5.6, 4.0) as (fig, ax, P, INK):
        ax.axhline(0.0, color=INK["baseline"], lw=0.8)
        ax.axvline(0.0, color=INK["baseline"], lw=0.8)
        ax.plot(d.x, d.payoff, color=P[0], lw=1.5, gid="line:forward")
        ax.set_xlabel("X_T (centimes)")
        ax.set_ylabel("payoff (centimes)")
        ax.set_title("Fig 3: forward purchase", loc="left")
        return fig


def plot_ba_fig4_6(d):
    """Figs 4 / 6: prime payoffs, one panel per premium, foot and spread marked."""
    _require_data(d, BaPrimePayoffData, "ba_fig4_6_data")
    with _canvas(d, BaPrimePayoffData, "ba_fig4_6_data", 9.6, 4.0, ncols=len(d.h)) as (fig, axes, P, INK):
        axes = np.atleast_1d(axes)
        for j, ax in enumerate(axes):
            ax.axhline(0.0, color=INK["baseline"], lw=0.8)
            ax.plot(d.x, d.payoff[j], color=P[j], lw=1.5, gid=f"line:prime:{j}")
            ax.axvline(d.m[j], color=INK["muted"], lw=0.8, ls=(0, (2, 2)), gid=f"line:foot:{j}")
            ax.axvline(d.spread[j], color=INK["secondary"], lw=0.8, ls=(0, (4, 2)), gid=f"line:spread:{j}")
            ax.set_title(f"Fig {4 if d.m[j] >= 0 else 6}: h {d.h[j]:g}, m {d.m[j]:+.2f}", loc="left")
            ax.set_xlabel("X_T (centimes)")
        axes[0].set_ylabel("buyer's payoff (centimes)")
        return fig


def plot_ba_fig5(d):
    """Fig 5: the density with the foot m and the spread m + h; the exercise region shaded."""
    with _canvas(d, BaPrimeDensityData, "ba_fig5_data") as (fig, ax, P, INK):
        ax.plot(d.x, d.density, color=P[0], lw=1.5, gid="line:density")
        ax.fill_between(d.x, 0.0, d.density, where=d.x >= d.m, color=P[0], alpha=0.18, gid="fill:exercise")
        ax.axvline(d.m, color=INK["secondary"], lw=0.9, gid="line:foot", label=f"foot m = {d.m:.2f}")
        ax.axvline(d.spread, color=INK["muted"], lw=0.9, ls=(0, (4, 2)), gid="line:spread",
                   label=f"spread m + h = {d.spread:.2f}")
        ax.set_xlabel("X_T (centimes)")
        ax.set_ylabel("density per centime")
        ax.set_title(f"Fig 5: prime h = {d.h:g} ({d.t_days:g} days)", loc="left")
        ax.legend(frameon=False)
        return fig


def plot_ba_fig7_10(d):
    """Figs 7-10: four combination payoffs (series slots 1-4) in a 2 x 2 grid."""
    _require_data(d, BaCombinationData, "ba_fig7_10_data")
    plt, figure, P, INK, RC = _plot_kit()
    hues = _hues(P, len(d.figures), "figures")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 9.6, 6.4, d.caption)
        axes = main.subplots(2, 2).ravel()
        for j, ax in enumerate(axes[: len(d.figures)]):
            ax.axhline(0.0, color=INK["baseline"], lw=0.8)
            ax.plot(d.x, d.payoff[j], color=hues[j], lw=1.5, gid=f"line:combo:{j}")
            ax.set_title(f"{d.figures[j]}: {d.descriptions[j]}", loc="left", fontsize=9)
            ax.set_xlabel("X_T (centimes)")
    return fig


def plot_ba_fig11(d):
    """Fig 11: free density (muted), image term (dashed) and the absorbed density (slot 1), barrier marked."""
    with _canvas(d, BaAbsorbedData, "ba_fig11_data") as (fig, ax, P, INK):
        ax.plot(d.x, d.free, color=INK["muted"], lw=1.0, gid="line:free", label="free density")
        ax.plot(d.x, d.image, color=INK["secondary"], lw=1.0, ls=(0, (4, 3)), gid="line:image", label="image term")
        ax.plot(d.x, d.absorbed, color=P[0], lw=1.6, gid="line:absorbed", label=f"absorbed (mass {d.mass:.4f})")
        ax.axvline(d.c, color=P[7], lw=0.9, gid="line:barrier", label=f"barrier c = {d.c:.2f}")
        ax.set_xlabel("X_T (centimes)")
        ax.set_ylabel("density per centime")
        ax.set_title("Fig 11: absorbed density (curve DKM)", loc="left")
        ax.legend(frameon=False)
        return fig


def plot_ba_density_fan(d):
    """Density fan: one curve per horizon (series slots in order)."""
    with _canvas(d, BaDensityFanData, "ba_density_fan_data") as (fig, ax, P, INK):
        hues = _hues(P, len(d.t_days), "horizons")
        for j, t in enumerate(d.t_days):
            ax.plot(d.x, d.density[j], color=hues[j], lw=1.3, gid=f"line:density:{j}", label=f"{t:g} days")
        ax.set_xlabel("X_t (centimes)")
        ax.set_ylabel("density per centime")
        ax.set_title("Density fan: spread grows like sqrt(t)", loc="left")
        ax.legend(frameon=False)
        return fig


def plot_ba_prime_curve(d):
    """h(m) (left) and its derivatives (right): closed forms as lines, finite differences as markers."""
    with _canvas(d, BaPrimeCurveData, "ba_prime_curve_data", 9.6, 4.0, ncols=2) as (fig, (ax, ax2), P, INK):
        ax.plot(d.m, d.h, color=P[0], lw=1.5, gid="line:h")
        ax.set_xlabel("foot m (centimes)")
        ax.set_ylabel("premium h(m) (centimes)")
        ax.set_title("h(m) = E[(X - m)+]", loc="left")
        ax2.plot(d.m, d.p_exercise, color=P[1], lw=1.4, gid="line:p_exercise", label="P(X > m)")
        ax2.plot(d.m[::10], d.fd_slope[::10], "o", color=P[1], ms=3, gid="marker:fd_slope", label="-dh/dm (FD)")
        ax3 = ax2.twinx()
        ax3.plot(d.m, d.density, color=P[2], lw=1.4, gid="line:density", label="density")
        ax3.plot(d.m[::10], d.fd_curvature[::10], "s", color=P[2], ms=3, gid="marker:fd_curvature",
                 label="d2h/dm2 (FD)")
        ax2.set_xlabel("foot m (centimes)")
        ax2.set_ylabel("probability")
        ax3.set_ylabel("density per centime")
        ax2.set_title("slope = -P(exercise), curvature = density", loc="left")
        h2, l2 = ax2.get_legend_handles_labels()
        h3, l3 = ax3.get_legend_handles_labels()
        ax2.legend(h2 + h3, l2 + l3, frameon=False, loc="center left", fontsize=8)
        return fig


def plot_ba_fp_density(d):
    """First-passage density with the mode, median and relative-median markers."""
    with _canvas(d, BaFirstPassageData, "ba_fp_density_data") as (fig, ax, P, INK):
        ax.plot(d.tau, d.density, color=P[0], lw=1.5, gid="line:fp_density")
        for x, name, k in ((d.mode, "mode", 1), (d.median, "median", 2), (d.relative_median, "relative median", 4)):
            ax.axvline(x, color=P[k], lw=0.9, ls=(0, (3, 2)), gid=f"line:{name.replace(' ', '_')}",
                       label=f"{name} {x:.2f} d")
        ax.axvline(d.horizon, color=INK["muted"], lw=0.8, gid="line:horizon", label=f"horizon {d.horizon:g} d")
        ax.set_xlabel("first-passage time (days)")
        ax.set_ylabel("density per day")
        ax.set_title(f"First passage to c = {d.c:.2f} c", loc="left")
        ax.legend(frameon=False)
        return fig


def plot_ba_touch_rule(d):
    """Touch probability: closed form (line), bridge MC and grid-only MC (markers with 2 SE bars)."""
    with _canvas(d, BaTouchRuleData, "ba_touch_rule_data") as (fig, ax, P, INK):
        ax.plot(d.c_over_a, d.closed, color=INK["secondary"], lw=1.4, gid="line:closed", label="2 (1 - Phi(c/sigma_T))")
        ax.errorbar(d.c_over_a, d.mc_bridge, yerr=2 * d.se_bridge, fmt="o", color=P[0], ms=4, gid="marker:bridge",
                    label="MC, bridge-corrected")
        ax.errorbar(d.c_over_a, d.mc_grid, yerr=2 * d.se_grid, fmt="s", color=P[1], ms=4, gid="marker:grid",
                    label=f"MC, {d.n_steps} grid dates only")
        ax.set_xlabel("barrier c / a")
        ax.set_ylabel("touch probability")
        ax.set_title("Touch = 2 x terminal tail", loc="left")
        ax.legend(frameon=False)
        return fig


def plot_ba_bs_comparison(d):
    """Price ratio (left) and vol-translation error (right) against K/F, one curve per sigma sqrt T."""
    with _canvas(d, BaBsComparisonData, "ba_bs_comparison_data", 9.6, 4.0, ncols=2) as (fig, (ax, ax2), P, INK):
        hues = _hues(P, len(d.vol_sqrt_T), "vol levels")
        for j, v in enumerate(d.vol_sqrt_T):
            ax.plot(d.moneyness, d.price_ratio[j], color=hues[j], lw=1.3, gid=f"line:ratio:{j}", label=f"σ√T {v:g}")
            ax2.plot(d.moneyness, d.vol_error[j], color=hues[j], lw=1.3, gid=f"line:vol_error:{j}")
        ax.axhline(1.0, color=INK["baseline"], lw=0.8)
        ax2.axhline(0.0, color=INK["baseline"], lw=0.8)
        ax.set_xlabel("K / F")
        ax2.set_xlabel("K / F")
        ax.set_ylabel("Bachelier / Black-76 price")
        ax2.set_ylabel("normal IV / ATM sigma_n - 1")
        ax.set_title("Price ratio", loc="left")
        ax2.set_title("Vol-translation error", loc="left")
        ax.legend(frameon=False, fontsize=8)
        return fig


def plot_ba_hedging(d):
    """Hedge P&L sd against N on log axes (left, with the N^-1/2 reference) and the P&L histograms (right)."""
    with _canvas(d, BaHedgingData, "ba_hedging_data", 9.6, 4.0, ncols=2) as (fig, (ax, ax2), P, INK):
        n = d.n_rebalances.astype(float)
        ax.loglog(n, d.sd_pnl, "o-", color=P[0], lw=1.4, ms=4, gid="line:sd")
        ref = d.sd_pnl[0] * np.sqrt(n[0] / n)
        ax.loglog(n, ref, color=INK["muted"], lw=0.9, ls=(0, (4, 3)), gid="line:reference", label="N^(-1/2)")
        ax.set_xlabel("rebalancing intervals N")
        ax.set_ylabel("sd of the hedge P&L")
        ax.set_title(f"Hedge error (slope {d.slope:.3f})", loc="left")
        ax.legend(frameon=False)
        lo = float(min(d.pnl_coarse.min(), d.pnl_fine.min()))
        hi = float(max(d.pnl_coarse.max(), d.pnl_fine.max()))
        bins = np.linspace(lo, hi, 61)
        ax2.hist(d.pnl_coarse, bins=bins, color=P[1], alpha=0.6, gid="hist:coarse", label=f"N = {int(n.min())}")
        ax2.hist(d.pnl_fine, bins=bins, color=P[0], alpha=0.6, gid="hist:fine", label=f"N = {int(n.max())}")
        ax2.set_xlabel("hedge P&L (time-T price units)")
        ax2.set_title("P&L distribution", loc="left")
        ax2.legend(frameon=False)
        return fig
