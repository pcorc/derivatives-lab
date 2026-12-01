"""Spot x vol P&L grid of a book (M03 gallery chart ``spot_vol_pnl``; prefix ``gl_`` / ``Gl``).

Purpose
    Heat-map of the full-revaluation P&L of a small demo option book over a tensor grid of relative spot
    shocks and absolute (sticky-strike) implied-vol shocks, next to the error of the Level B Taylor
    (delta-gamma-vega-vanna-volga) approximation of the same moves. Every number comes from
    ``dlab.exposure.scenarios.revalue_grid`` (the single book revaluation and Taylor engine); the error panel
    is drawn by ``dlab.viz.attribution.plot_taylor_error_heatmap``. Nothing here reprices or multiplies a Greek.

Books
    ``book="demo"``: a bullish risk-reversal-plus-call-spread on one underlying (contract multiplier 100):
    -10 puts at 0.9 S, +10 calls at S, -10 calls at 1.1 S, all European, expiry T, one flat implied vol sigma.
    ``book="single_call"``: +1 European call at S with multiplier 1 (the golden-test case).

Equations (revalue_grid, horizon 0, r and q held)
    pnl[i, j] = sum_k N_k [V_k(S (1 + ds_i), sigma + dv_j) - V_k(S, sigma)]          currency
    taylor[i, j] = sum_k N_k [Delta dS + 1/2 Gamma dS^2 + Vega dv + Vanna dS dv + 1/2 Volga dv^2]
    error = pnl - taylor (third order in (dS, dv); ERRATA GP-09, GP-16, GP-24)

Units: shocks are relative decimals (spot) and absolute decimals of BS implied vol (0.01 = 1 vol point);
P&L in currency with N = quantity x multiplier applied. Measure: the grid's pricing label (Black-Scholes, Q).

Limitations
    Sticky-strike vol move only (DO-17); one flat implied vol for every contract (no skew); a vol shock below
    -sigma makes the column NaN (counted in ``n_invalid``; revalue_grid has no floor).

Sources: SPEC_GREEK_PNL_ATTRIBUTION section 6 A9; SPEC_DEFINED_OUTCOME_STRUCTURES T3; catalog GP.C13, DO.C12;
ERRATA GP-09, GP-16, GP-24, DO-17; docs/milestones/M03_visualization-complete/PLAN.md chart 2 (M02 Should 3).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlSpotVolPnlData", "gl_spot_vol_pnl_data", "plot_gl_spot_vol_pnl"]

_CUR = "currency (N = quantity x multiplier applied)"
_AS_OF = "2026-11-20T21:00:00Z"
_BOOKS = ("demo", "single_call")

_UNITS = MappingProxyType({
    "spot_shocks": "relative decimal spot shock (0.01 = +1%)",
    "vol_shocks": "absolute decimal shock of the BS implied vol (0.01 = 1 vol point); sticky-strike",
    "pnl": _CUR + ": full revaluation, sum N [V(shocked) - V(base)]",
    "taylor": _CUR + ": Level B Taylor estimate at the base Greeks",
    "error": _CUR + ": pnl - taylor",
    "base_value": _CUR + ": sum N V(base)",
    "n_invalid": "count of positions per cell with sigma + dv < 0 (cell P&L NaN)",
    "S": "currency per share", "T": "years (ACT/365F)", "r": "decimal per year, continuous",
    "sigma": "decimal per sqrt(year)", "q": "decimal per year, continuous",
    "spot_range": "relative decimal (half-width of the spot shock grid)",
    "vol_range": "absolute decimal of implied vol (half-width of the vol shock grid)",
    "n_spot": "count of spot shocks", "n_vol": "count of vol shocks",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlSpotVolPnlData:
    """Full-revaluation P&L and Level B Taylor error of a book on a spot x vol grid (cells (n_spot, n_vol))."""

    book: str
    positions: tuple[str, ...]
    spot_shocks: np.ndarray
    vol_shocks: np.ndarray
    pnl: np.ndarray
    taylor: np.ndarray
    error: np.ndarray
    base_value: float
    n_invalid: np.ndarray
    S: float
    T: float
    r: float
    sigma: float
    q: float
    spot_range: float
    vol_range: float
    n_spot: int
    n_vol: int
    grid: Any
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("spot_shocks", "vol_shocks", "pnl", "taylor", "error"),
              ("base_value", "S", "T", "r", "sigma", "q", "spot_range", "vol_range"), ("n_spot", "n_vol"),
              int_arrays=("n_invalid",))


def _check(name: str, v: Any, lo: float, hi: float, *, lo_open: bool = True) -> float:
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {type(v).__name__}")
    x = float(v)
    if not np.isfinite(x) or (x <= lo if lo_open else x < lo) or x > hi:
        raise ValueError(f"{name} must be finite and in {'(' if lo_open else '['}{lo:g}, {hi:g}], got {v!r}")
    return x


def gl_spot_vol_pnl_data(*, S: float = 100.0, T: float = 0.25, r: float = 0.04, sigma: float = 0.25,
                         q: float = 0.01, spot_range: float = 0.20, vol_range: float = 0.10, n_spot: int = 9,
                         n_vol: int = 9, book: str = "demo") -> GlSpotVolPnlData:
    """Revalue the demo (or single-call) book on spot shocks linspace(-spot_range, spot_range, n_spot) x vol
    shocks linspace(-vol_range, vol_range, n_vol) with ``revalue_grid`` (Level B Taylor, horizon 0)."""
    from dlab.core.snapshot import MarketSnapshot
    from dlab.exposure.book import Book
    from dlab.exposure.scenarios import revalue_grid

    S = _check("S", S, 0.0, 1e12)
    T = _check("T", T, 0.0, 100.0)
    r = _check("r", r, -1.0, 1.0, lo_open=False)
    q = _check("q", q, -1.0, 1.0, lo_open=False)
    sigma = _check("sigma", sigma, 0.0, 5.0)
    spot_range = _check("spot_range", spot_range, 0.0, 0.99)
    vol_range = _check("vol_range", vol_range, 0.0, 0.99)
    for name, n in (("n_spot", n_spot), ("n_vol", n_vol)):
        if isinstance(n, bool) or not isinstance(n, (int, np.integer)) or not 2 <= int(n) <= 201:
            raise ValueError(f"{name} must be an int in [2, 201], got {n!r}")
    if book not in _BOOKS:
        raise ValueError(f"book must be one of {_BOOKS}, got {book!r}")

    if book == "demo":
        pids = ("P90 short", "C100 long", "C110 short")
        iids = ("P-90", "C-100", "C-110")
        rights = ("put", "call", "call")
        strikes = (0.9 * S, S, 1.1 * S)
        qty = (-10.0, 10.0, -10.0)
        mult = 100.0
    else:
        pids, iids, rights, strikes, qty, mult = ("C100 long",), ("C-100",), ("call",), (S,), (1.0,), 1.0
    bk = Book.from_arrays(position_id=list(pids), instrument_id=list(iids), underlying_id="U",
                          quantity=list(qty), multiplier=mult, as_of=_AS_OF, right=list(rights),
                          strike=list(strikes), expiry=T)
    snap = MarketSnapshot(_AS_OF, {"U": S}, r, div_yield={"U": q}, implied_vol={i: sigma for i in iids},
                          source="gallery spot_vol_pnl demo")
    ds = np.linspace(-spot_range, spot_range, int(n_spot))
    dv = np.linspace(-vol_range, vol_range, int(n_vol))
    grid = revalue_grid(bk, snap, spot_shocks=ds, vol_shocks=dv, taylor_level="B")
    measures = tuple(grid.measures)
    measure = measures[0] if len(measures) == 1 else "Q"
    n_nan = int(np.sum(~np.isfinite(grid.pnl)))
    legs = ", ".join(f"{n:+g} {rt} K {k:g}" for n, rt, k in zip(qty, rights, strikes))
    return GlSpotVolPnlData(
        book=book, positions=pids, spot_shocks=grid.spot_shocks, vol_shocks=grid.vol_shocks, pnl=grid.pnl,
        taylor=grid.taylor, error=grid.error, base_value=grid.base_value, n_invalid=grid.n_invalid, S=S, T=T,
        r=r, sigma=sigma, q=q, spot_range=spot_range, vol_range=vol_range, n_spot=int(n_spot), n_vol=int(n_vol),
        grid=grid, measure=measure,
        caption=(f"Full revaluation P&L of the {book} book ({legs}; multiplier {mult:g}; S {S:g}, T {T:g} y, "
                 f"r {r:g}, q {q:g}, implied vol {sigma:g}) over spot shocks +-{spot_range:.0%} x sticky-strike "
                 f"vol shocks +-{vol_range * 100:g} vol points; base value {grid.base_value:,.2f}; right panel: "
                 f"error of the Level B Taylor approximation (P&L - Taylor). Measures {', '.join(measures)}; "
                 f"NaN cells {n_nan}."),
        diagnostics={"measures": measures, "n_nan_cells": n_nan, "grid_diagnostics_keys": tuple(grid.diagnostics)})


def _cell(v: float) -> str:
    if not np.isfinite(v):
        return "n/a"
    if abs(v) >= 1e3:
        return f"{v / 1e3:+.1f}k"
    return f"{v:+.0f}" if abs(v) >= 10 else f"{v:+.2g}"


def plot_gl_spot_vol_pnl(d: GlSpotVolPnlData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    from dlab.viz.attribution import plot_taylor_error_heatmap

    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
    pnl = np.ma.masked_invalid(d.pnl)
    span = float(np.nanmax(np.abs(d.pnl))) if np.isfinite(d.pnl).any() else 1.0
    span = span if span > 0.0 else 1.0
    img = ax.imshow(pnl, cmap="RdBu", vmin=-span, vmax=span, origin="lower", aspect="auto",
                    interpolation="nearest")
    vp = d.vol_shocks * 100.0
    if np.isfinite(d.pnl).any() and float(np.nanmax(d.pnl)) > 0.0 > float(np.nanmin(d.pnl)):
        cs = ax.contour(np.arange(d.n_vol), np.arange(d.n_spot), d.pnl, levels=[0.0], colors="k", linewidths=1.0)
        cs.set_label("zero P&L")
    if d.n_spot * d.n_vol <= 121:
        for i in range(d.n_spot):
            for j in range(d.n_vol):
                v = float(d.pnl[i, j])
                ax.text(j, i, _cell(v), ha="center", va="center", fontsize=6,
                        color="w" if np.isfinite(v) and abs(v) > 0.6 * span else "k")
    ax.set_xticks(np.arange(d.n_vol), [f"{v:+.3g}" for v in vp])
    ax.set_yticks(np.arange(d.n_spot), [f"{s:+.1%}" for s in d.spot_shocks])
    ax.set_xlabel("vol shock (absolute, vol points)")
    ax.set_ylabel("spot shock (relative, %)")
    bar = fig.colorbar(img, ax=ax, shrink=0.92)
    bar.set_label("full revaluation P&L (currency, N applied)")
    ax.set_title(f"Spot x vol P&L grid of the {d.book} book ({d.measure})", fontsize=10, loc="left")
    plot_taylor_error_heatmap(d.grid, ax=ax2)
    ax2.title.set_fontsize(10)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig
