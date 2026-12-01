"""Book builder: a hand-entered option book, its display Greeks and its P&L across spot (M03, Could tier).

``gl_book_builder_data(legs=...)`` prices every leg with the Black-Scholes closed form
(``dlab.models.black_scholes.price``, ``greeks=True``), scales each leg's raw Greeks to position display
Greeks with ``dlab.greeks.units.to_display`` (the only place display scaling happens, AGENTS.md), sums them
over the book, and revalues the book on a spot grid today and at the first expiry (legs still alive at that
date are repriced, expired legs pay their intrinsic value). The notebook adds and removes legs with widgets;
this module holds the computation, so the book is tested without a browser.

A leg is ``(right, strike, expiry_years, quantity)``: right ``"call"`` or ``"put"``, strike > 0 in currency per
share, expiry > 0 in years (ACT/365F), quantity a signed number of contracts. All legs share the underlying, the
rates and one implied vol (a flat-vol book; a smile is out of scope here).

Sources: docs/milestones/M03_visualization-complete/PLAN.md (chart 21); docs/conventions.md section 4
(measure labels) and the dlab.greeks.units module docstring (display units).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlBookBuilderData", "gl_book_builder_data", "plot_gl_book_builder", "GL_DEFAULT_LEGS"]

#: a long call spread plus a short put: a small book with Greeks of both signs
GL_DEFAULT_LEGS: tuple[tuple[str, float, float, float], ...] = (
    ("call", 100.0, 0.5, 10.0), ("call", 110.0, 0.5, -10.0), ("put", 90.0, 0.25, -5.0))
_KEYS = ("delta_dollars", "gamma_pnl_1pct", "vega", "theta")
_CUR = "currency per share"


@dataclass(frozen=True, kw_only=True, eq=False)
class GlBookBuilderData:
    """A flat-vol option book: per-leg values and display Greeks, totals, and P&L across spot."""

    legs: tuple[tuple[str, float, float, float], ...]
    leg_value: np.ndarray
    leg_greeks: Mapping[str, np.ndarray]
    total_greeks: Mapping[str, float]
    greek_units: Mapping[str, str]
    book_value: float
    spot_grid: np.ndarray
    pnl_today: np.ndarray
    pnl_at_horizon: np.ndarray
    horizon: float
    S: float
    sigma: float
    r: float
    q: float
    multiplier: float
    caption: str
    measure: str = "Q-model:black_scholes"
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "leg_value": "currency (position value n*M*price)", "book_value": "currency",
        "spot_grid": _CUR, "pnl_today": "currency (book value at the grid spot minus today's value)",
        "pnl_at_horizon": "currency (book value at the first expiry minus today's value; rates and vol fixed)",
        "horizon": "years (ACT/365F)", "S": _CUR, "sigma": "decimal per sqrt(year)",
        "r": "decimal per year, continuous", "q": "decimal per year, continuous",
        "multiplier": "shares per contract", "leg_greeks": "see greek_units", "total_greeks": "see greek_units"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("leg_value", "spot_grid", "pnl_today", "pnl_at_horizon"),
              ("book_value", "horizon", "S", "sigma", "r", "q", "multiplier"))


def _check_legs(legs: Any) -> tuple[tuple[str, float, float, float], ...]:
    if isinstance(legs, (str, bytes)) or not hasattr(legs, "__iter__"):
        raise ValueError("legs must be a sequence of (right, strike, expiry_years, quantity)")
    out = []
    for i, leg in enumerate(legs):
        if len(leg) != 4:
            raise ValueError(f"leg {i}: expected (right, strike, expiry_years, quantity), got {leg!r}")
        right, K, T, n = leg
        if right not in ("call", "put"):
            raise ValueError(f"leg {i}: right must be 'call' or 'put', got {right!r}")
        K, T, n = float(K), float(T), float(n)
        if not (math.isfinite(K) and K > 0):
            raise ValueError(f"leg {i}: strike must be finite and > 0, got {K}")
        if not (math.isfinite(T) and T > 0):
            raise ValueError(f"leg {i}: expiry must be finite and > 0 years, got {T}")
        if not math.isfinite(n):
            raise ValueError(f"leg {i}: quantity must be finite, got {n}")
        out.append((right, K, T, n))
    if not out:
        raise ValueError("legs is empty: add at least one leg")
    return tuple(out)


def _book_value(legs, S, t, sigma, r, q, M) -> np.ndarray:
    """Book value at spot(s) S after ``t`` years: live legs at Black-Scholes, expired legs at intrinsic value."""
    from dlab.models import black_scholes
    S = np.asarray(S, dtype=float)
    total = np.zeros_like(S)
    for right, K, T, n in legs:
        tau = T - t
        if tau > 1e-12:
            v = np.asarray(black_scholes.price(S, K, tau, r, sigma, q, right).price, dtype=float)
        else:
            v = np.maximum(S - K, 0.0) if right == "call" else np.maximum(K - S, 0.0)
        total = total + n * M * v
    return total


def gl_book_builder_data(*, legs: Any = GL_DEFAULT_LEGS, S: float = 100.0, sigma: float = 0.2, r: float = 0.03,
                         q: float = 0.01, multiplier: float = 100.0, spot_range: float = 0.3,
                         n_grid: int = 121) -> GlBookBuilderData:
    """Price a flat-vol book leg by leg, sum display Greeks, and revalue it across spot today and at the horizon."""
    from dlab.greeks.units import display_units, to_display
    from dlab.models import black_scholes
    legs = _check_legs(legs)
    for name, v in (("S", S), ("sigma", sigma), ("multiplier", multiplier)):
        if not (isinstance(v, (int, float)) and math.isfinite(v) and v > 0):
            raise ValueError(f"{name} must be finite and > 0, got {v!r}")
    for name, v in (("r", r), ("q", q)):
        if not (isinstance(v, (int, float)) and math.isfinite(v)):
            raise ValueError(f"{name} must be finite, got {v!r}")
    if not (0 < spot_range < 1):
        raise ValueError(f"spot_range must lie in (0, 1), got {spot_range}")
    if int(n_grid) < 3:
        raise ValueError(f"n_grid must be >= 3, got {n_grid}")
    values, per_key = [], {k: [] for k in _KEYS}
    for right, K, T, n in legs:
        res = black_scholes.price(S, K, T, r, sigma, q, right, greeks=True)
        values.append(n * multiplier * float(res.price))
        disp = to_display(res.greeks, spot=S, quantity=n, multiplier=multiplier)
        for k in _KEYS:
            per_key[k].append(float(disp.values[k]))
    units = display_units()
    greek_units = MappingProxyType({k: units[k] if isinstance(units[k], str) else str(units[k]) for k in _KEYS})
    leg_greeks = MappingProxyType({k: np.array(v) for k, v in per_key.items()})
    total = MappingProxyType({k: float(np.sum(v)) for k, v in per_key.items()})
    base = float(np.sum(values))
    grid = np.linspace(S * (1 - spot_range), S * (1 + spot_range), int(n_grid))
    horizon = min(T for _, _, T, _ in legs)
    pnl_today = _book_value(legs, grid, 0.0, sigma, r, q, multiplier) - base
    pnl_h = _book_value(legs, grid, horizon, sigma, r, q, multiplier) - base
    return GlBookBuilderData(
        legs=legs, leg_value=np.array(values), leg_greeks=leg_greeks, total_greeks=total, greek_units=greek_units,
        book_value=base, spot_grid=grid, pnl_today=pnl_today, pnl_at_horizon=pnl_h, horizon=horizon, S=S,
        sigma=sigma, r=r, q=q, multiplier=multiplier,
        caption=(f"{len(legs)} leg(s), Black-Scholes at flat vol {sigma:g}, S {S:g}, r {r:g}, q {q:g}, "
                 f"multiplier {multiplier:g}; book value {base:,.0f}. P&L at the first expiry ({horizon:g} y) "
                 "holds vol and rates fixed; expired legs pay intrinsic value."),
        diagnostics={"n_legs": len(legs)})


def plot_gl_book_builder(d: GlBookBuilderData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.9), gridspec_kw={"width_ratios": (1.4, 1.0)})
    ax1.plot(d.spot_grid, d.pnl_today, label="today")
    ax1.plot(d.spot_grid, d.pnl_at_horizon, ls="--", label=f"at first expiry ({d.horizon:g} y)")
    ax1.axhline(0.0, color="0.6", lw=0.8)
    ax1.axvline(d.S, color="0.6", lw=0.8, ls=":")
    ax1.set_xlabel("spot (currency per share)")
    ax1.set_ylabel("book P&L (currency)")
    ax1.set_title("Book P&L across spot")
    ax1.legend(fontsize=8)
    names = {"delta_dollars": "delta $", "gamma_pnl_1pct": "gamma P&L 1%", "vega": "vega / vol pt",
             "theta": "theta / day"}
    vals = [d.total_greeks[k] for k in _KEYS]
    ax2.barh([names[k] for k in _KEYS], vals, color=["#4f7fbf" if v >= 0 else "#c0504d" for v in vals])
    ax2.axvline(0.0, color="0.6", lw=0.8)
    ax2.set_xlabel("currency (per the display unit of each Greek)")
    ax2.set_ylabel("display Greek")
    ax2.set_title("Book Greeks")
    for i, v in enumerate(vals):
        ax2.text(v, i, f" {v:,.0f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    fig.text(0.01, 0.01, d.caption, fontsize=7)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    return fig
