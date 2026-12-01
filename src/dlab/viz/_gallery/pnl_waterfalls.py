"""P&L attribution waterfalls of one option move: Taylor, step-wise and Shapley side by side (M03 gallery).

``gl_pnl_waterfalls_data`` books one European option position (``quantity`` contracts of ``multiplier`` shares)
at t0, moves the market to t1 = t0 + ``days`` calendar days (spot by ``spot_move_pct``, implied vol by
``vol_move_pts``, rate by ``rate_move_bp``) and runs ``dlab.attribution.report.attribute`` once with the Taylor
method and the step-wise and Shapley revaluation blocks as cross-checks. Each block is turned into the library F5
waterfall by ``dlab.viz.attribution.waterfall_data``; nothing is recomputed here. The identities shown are the
library's:

* every block: Σ explain bars + residual = total = N·(V1 − V0) (full Black-Scholes revaluation, N = n·M);
* step-wise and Shapley: residual = 0 to rounding (exact decompositions); the step-wise split depends on the
  factor order (t, S, σ, r, q by default), the Shapley split is the average over all orders;
* Taylor (Level ``level``, Greeks at t0): the truncation error is the explicit residual bar.

``shapley_order_gap`` reruns the Shapley block with the factor order reversed and reports the largest component
difference (order invariance; should be at rounding level).

Measure: ``Q`` (Black-Scholes model prices under the pricing measure; the library labels these rows "Q").

Limitations: one position; sticky-strike vol move (``vol_move="sticky_strike"``, the only library option); the
dividend yield is held fixed, so the ``div`` / ``epsilon`` bars are zero by construction.

Sources: SPEC_GREEK_PNL_ATTRIBUTION §3.6-§3.8 (Taylor levels, step-wise, Shapley); Phase 3 interface contract §9
(``attribute``) and F5 (waterfall); docs/milestones/M03_visualization-complete/PLAN.md (Should chart, exposure
tab); ERRATA GP-03, GP-11; docs/conventions.md sections 3-4 (theta per calendar year, vega per 1.00 σ).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlPnlWaterfallsData", "gl_pnl_waterfalls_data", "plot_gl_pnl_waterfalls"]

_CUR = "currency for the position (N = quantity · multiplier applied)"
_T0 = "2026-11-19T21:00:00Z"
_US_PER_YEAR = 365 * 86_400 * 1_000_000
METHODS = ("taylor", "stepwise", "shapley")
_TITLES = {"taylor": "Taylor (Greeks at t0)", "stepwise": "Step-wise revaluation", "shapley": "Shapley"}

_UNITS = MappingProxyType({
    "total": _CUR + "; full revaluation N·(V1 − V0)",
    "explained": _CUR + "; Σ explain bars per method (taylor, stepwise, shapley)",
    "residual": _CUR + "; total − explained per method (taylor, stepwise, shapley)",
    "shapley_order_gap": _CUR + "; max |Shapley component (reversed factor order) − Shapley component|",
    "S": "currency per share (spot at t0)", "S1": "currency per share (spot at t1)",
    "K": "currency per share", "T": "years to expiry at t0 (ACT/365F)",
    "r": "decimal per year, continuous (t0)", "r1": "decimal per year, continuous (t1)",
    "sigma": "decimal per sqrt(year) (implied vol at t0)", "sigma1": "decimal per sqrt(year) (implied vol at t1)",
    "q": "decimal per year, continuous (held fixed)", "quantity": "contracts (signed)",
    "multiplier": "shares per contract", "days": "calendar days (t1 − t0)", "dt": "years, ACT/365F (t1 − t0)",
    "spot_move_pct": "percent of S", "vol_move_pts": "vol points (1 = 0.01 σ)", "rate_move_bp": "basis points",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlPnlWaterfallsData:
    """One P&L move decomposed three ways; ``waterfalls`` holds the library F5 ``Waterfall`` of each method."""

    methods: tuple[str, ...]
    waterfalls: tuple[Any, ...]
    total: float
    explained: np.ndarray
    residual: np.ndarray
    shapley_order_gap: float
    S: float
    K: float
    T: float
    r: float
    sigma: float
    q: float
    right: str
    quantity: float
    multiplier: float
    days: float
    dt: float
    spot_move_pct: float
    vol_move_pts: float
    rate_move_bp: float
    S1: float
    sigma1: float
    r1: float
    level: str
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        object.__setattr__(self, "methods", tuple(self.methods))
        object.__setattr__(self, "waterfalls", tuple(self.waterfalls))
        _seal(self, ("explained", "residual"),
              ("total", "shapley_order_gap", "S", "K", "T", "r", "sigma", "q", "quantity",
               "multiplier", "days", "dt", "spot_move_pct", "vol_move_pts", "rate_move_bp", "S1", "sigma1", "r1"))


def _real(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def gl_pnl_waterfalls_data(*, S: float = 100.0, K: float = 100.0, T: float = 0.5, r: float = 0.03,
                           sigma: float = 0.2, q: float = 0.0, right: str = "call", quantity: float = 10.0,
                           multiplier: float = 100.0, days: float = 5.0, spot_move_pct: float = -5.0,
                           vol_move_pts: float = 5.0, rate_move_bp: float = 0.0,
                           level: str = "B") -> GlPnlWaterfallsData:
    """Attribute one option's P&L from t0 to t0 + ``days`` by Taylor, step-wise and Shapley (``attribute``).

    Raises ValueError for non-finite inputs, S, K, T, sigma or multiplier <= 0, quantity = 0, days outside
    (0, 365·T), a move that makes the spot or the vol non-positive, a right other than call / put, and a Taylor
    level other than "A", "B", "B+".
    """
    from dlab.attribution.report import attribute
    from dlab.attribution.result import AttributionConfig
    from dlab.attribution.states import FACTORS
    from dlab.core.daycount import to_utc_instant
    from dlab.core.snapshot import MarketSnapshot
    from dlab.exposure.book import Book
    from dlab.viz.attribution import waterfall_data

    vals = {n: _real(v, n) for n, v in (("S", S), ("K", K), ("T", T), ("r", r), ("sigma", sigma), ("q", q),
                                         ("quantity", quantity), ("multiplier", multiplier), ("days", days),
                                         ("spot_move_pct", spot_move_pct), ("vol_move_pts", vol_move_pts),
                                         ("rate_move_bp", rate_move_bp))}
    for n in ("S", "K", "T", "sigma", "multiplier"):
        if vals[n] <= 0.0:
            raise ValueError(f"{n} must be > 0, got {vals[n]!r}")
    if vals["quantity"] == 0.0:
        raise ValueError("quantity must be non-zero")
    if not (0.0 < vals["days"] < 365.0 * vals["T"]):
        raise ValueError(f"days must be in (0, 365·T) = (0, {365.0 * vals['T']:.6g}), got {vals['days']!r}")
    if right not in ("call", "put"):
        raise ValueError(f"right must be 'call' or 'put', got {right!r}")
    if level not in ("A", "B", "B+"):
        raise ValueError(f"level must be 'A', 'B' or 'B+', got {level!r}")
    S1 = vals["S"] * (1.0 + vals["spot_move_pct"] / 100.0)
    sigma1 = vals["sigma"] + vals["vol_move_pts"] / 100.0
    r1 = vals["r"] + vals["rate_move_bp"] / 10_000.0
    if S1 <= 0.0:
        raise ValueError(f"spot_move_pct = {vals['spot_move_pct']!r} makes the t1 spot {S1!r} <= 0")
    if sigma1 <= 0.0:
        raise ValueError(f"vol_move_pts = {vals['vol_move_pts']!r} makes the t1 vol {sigma1!r} <= 0")

    t0 = to_utc_instant(_T0, "t0")
    expiry_at = t0 + np.timedelta64(int(round(vals["T"] * _US_PER_YEAR)), "us")
    t1 = t0 + np.timedelta64(int(round(vals["days"] / 365.0 * _US_PER_YEAR)), "us")
    iid = f"U-{right[0].upper()}-{vals['K']:g}"
    book = Book.from_arrays(position_id=["P1"], instrument_id=[iid], underlying_id="U", quantity=vals["quantity"],
                            multiplier=vals["multiplier"], as_of=t0, right=right, strike=vals["K"],
                            expiry=vals["T"], expiry_at=expiry_at, fund_id="F")
    snap0 = MarketSnapshot(t0, {"U": vals["S"]}, vals["r"], div_yield={"U": vals["q"]},
                           implied_vol={iid: vals["sigma"]})
    snap1 = MarketSnapshot(t1, {"U": S1}, r1, div_yield={"U": vals["q"]}, implied_vol={iid: sigma1})
    res = attribute(book, snap0, snap1,
                    config=AttributionConfig(method="taylor", level=level, cross_check=("stepwise", "shapley")))
    wfs = tuple(waterfall_data(res, method=m) for m in METHODS)

    rev = tuple(reversed(FACTORS))
    res_rev = attribute(book, snap0, snap1, config=AttributionConfig(method="shapley", factors=rev))
    wf_rev = waterfall_data(res_rev, method="shapley")
    base = dict(zip(wfs[2].components, wfs[2].values.tolist()))
    gap = max(abs(v - base[c]) for c, v in zip(wf_rev.components, wf_rev.values.tolist()))

    total = wfs[0].total
    measures = sorted({m for w in wfs for m in w.measures})
    if measures != ["Q"]:
        raise ValueError(f"unexpected attribution measure labels {measures}; this panel expects model prices (Q)")
    explained = np.array([w.explained for w in wfs])
    residual = np.array([w.residual for w in wfs])
    caption = (f"{vals['quantity']:g} × {vals['multiplier']:g} {right}s K {vals['K']:g}, T {vals['T']:g} y; over "
               f"{vals['days']:g} calendar days spot {vals['S']:g} → {S1:.6g}, vol {vals['sigma']:.4g} → "
               f"{sigma1:.4g}, rate {vals['r']:.4g} → {r1:.4g}, q {vals['q']:.4g} fixed. Full revaluation P&L "
               f"{total:+,.2f}; residual Taylor (Level {level}) {residual[0]:+,.2f}, step-wise "
               f"{residual[1]:+.2g}, Shapley {residual[2]:+.2g}; Shapley order gap {gap:.2g}. Measure Q "
               "(Black-Scholes model prices).")
    return GlPnlWaterfallsData(
        methods=METHODS, waterfalls=wfs, total=total, explained=explained, residual=residual,
        shapley_order_gap=gap, S=vals["S"], K=vals["K"], T=vals["T"], r=vals["r"],
        sigma=vals["sigma"], q=vals["q"], right=right, quantity=vals["quantity"], multiplier=vals["multiplier"],
        days=vals["days"], dt=float(res.dt), spot_move_pct=vals["spot_move_pct"],
        vol_move_pts=vals["vol_move_pts"], rate_move_bp=vals["rate_move_bp"], S1=S1, sigma1=sigma1, r1=r1,
        level=level, caption=caption,
        diagnostics={"identity_gap": tuple(w.diagnostics["identity_gap"] for w in wfs),
                     "step_order": tuple(res.config.step_order), "shapley_factors": tuple(res.config.factors),
                     "truncation": wfs[0].truncation, "flags": tuple(w.flag_names for w in wfs)})


def plot_gl_pnl_waterfalls(d: GlPnlWaterfallsData):
    """Three waterfalls side by side on a shared P&L axis (library ``plot_waterfall`` on each panel)."""
    from dlab._util.compat import require_extra
    from dlab.viz.attribution import plot_waterfall

    if not isinstance(d, GlPnlWaterfallsData):
        raise ValueError(f"d must be a GlPnlWaterfallsData, got {type(d).__name__}")
    plt = require_extra("matplotlib.pyplot")
    widths = [len(w.bars) for w in d.waterfalls]
    fig, axes = plt.subplots(1, 3, figsize=(15.0, 5.4), sharey=True, gridspec_kw={"width_ratios": widths},
                             layout="constrained")
    for ax, m, wf in zip(axes, d.methods, d.waterfalls):
        res = wf.residual
        res_txt = f"{res:+,.2f}" if abs(res) >= 0.005 else f"{res:+.1e} (rounding)"
        plot_waterfall(wf, ax=ax, title=f"{_TITLES[m]}: residual {res_txt}")
        ax.set_xlabel("component (bar height in currency)")
        ax.set_ylabel("P&L (currency, N applied)")
        for lab in ax.get_xticklabels():
            lab.set_rotation(35)
            lab.set_ha("right")
    lo = min(a.get_ylim()[0] for a in axes)
    hi = max(a.get_ylim()[1] for a in axes)
    axes[0].set_ylim(lo, hi)
    fig.suptitle("P&L attribution waterfalls: Taylor, step-wise and Shapley "
                 f"(total {d.total:+,.2f}, measure {d.measure})")
    return fig
