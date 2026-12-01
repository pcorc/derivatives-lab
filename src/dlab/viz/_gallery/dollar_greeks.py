"""Dollar-Greek bars by underlying, structure and fund (M03 gallery chart ``gl_dollar_greeks``).

Purpose
    Show how a small fixed demo book of European options rolls up into dollar Greeks at three reporting
    levels: by underlying, by structure type and by fund. The builder prices every position with the
    Black-Scholes closed form (``dlab.models.black_scholes.price``, raw Greeks), aggregates them with
    ``dlab.exposure.aggregate`` (net sums of N x Greek per group) and reads the display values that
    ``dlab.greeks.units`` produces under the default ``ConventionSet`` (decision D5). Nothing is scaled here.

Demo book (fixed, no randomness; multiplier 100 per contract)
    Three underlyings AAA (S 100, q 1%), BBB (S 250, q 0%), CCC (S 50, q 2%); per-row implied vol
    sigma_i = base_u - 0.10 ln(K_i / S_u) + vol_shift (a mild put skew); three funds:
    Growth (long call, long call, call spread), Income (short strangle, put spread, long put) and
    Buffer (a defined-outcome package on AAA, one year: deep-ITM long call K = 1, long ATM put, short
    90% put, short 115% call cap; the FLEX-option replication of a buffer fund).
    ``spot_shift`` moves every spot by the same fraction (strikes fixed); ``vol_shift`` adds to every IV.

Equations (N_i = n_i M_i; raw Greeks per unit of underlying, theta per calendar year)
    delta_dollars   = sum_i N_i delta_i S_i                          currency
    gamma_pnl_1pct  = sum_i N_i 1/2 gamma_i (0.01 S_i)^2             currency (P&L of a +/-1% move)
    vega            = sum_i N_i vega_i * 0.01                        currency per vol point
    theta           = sum_i N_i theta_i / 365                        currency per calendar day
    All four keys are currency amounts, so they add across underlyings (``CROSS_UNDERLYING_KEYS``).

Measure
    Q: model values under the Black-Scholes risk-neutral measure (the pricer's label); no P inputs.

Sources: SPEC_GREEK_PNL_ATTRIBUTION §3.9 (aggregation hierarchy), §3.10 (dollar Greeks); specs/COMPONENT_CATALOG.md
    GP.C03, GP.C06, BS.C14; ERRATA GP-12 (cash gamma label; the default gamma_pnl_1pct is used), MS-11, GP-05/GP-06
    (theta per calendar day, /365); docs/conventions.md §2-§3; docs/milestones/M03_visualization-complete/PLAN.md.

Limitations
    * Net sums only; position-level gross is available from ``dlab.exposure`` but not drawn.
    * One flat rate r for every underlying and a stylised skew; the book is illustrative, not calibrated.
    * Display conventions are the library defaults (per vol point, per calendar day, 1% gamma P&L).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlDollarGreeksData", "gl_dollar_greeks_data", "plot_gl_dollar_greeks"]

#: display keys drawn, in order (all currency-denominated; dlab.greeks.units names)
GREEK_KEYS: tuple[str, ...] = ("delta_dollars", "gamma_pnl_1pct", "vega", "theta")
_LEVELS: tuple[str, ...] = ("underlying", "structure", "fund")
_LEVEL_KEYS = {"underlying": ("underlying_id",), "structure": ("structure_id",), "fund": ("fund_id",)}
_AS_OF = "2026-11-20T21:00:00Z"

#: underlying id -> (spot, dividend yield, base implied vol)
_UNDERLYINGS = {"AAA": (100.0, 0.01, 0.20), "BBB": (250.0, 0.00, 0.30), "CCC": (50.0, 0.02, 0.25)}

#: (position_id, underlying, fund, structure, right, strike as a fraction of spot, expiry years, contracts)
_POSITIONS: tuple[tuple[str, str, str, str, str, float, float, float], ...] = (
    ("G1", "AAA", "Growth", "long call", "call", 1.00, 0.50, 20.0),
    ("G2", "BBB", "Growth", "long call", "call", 1.04, 0.25, 10.0),
    ("G3", "CCC", "Growth", "call spread", "call", 1.00, 0.50, 30.0),
    ("G4", "CCC", "Growth", "call spread", "call", 1.10, 0.50, -30.0),
    ("I1", "AAA", "Income", "short strangle", "put", 0.90, 0.25, -25.0),
    ("I2", "AAA", "Income", "short strangle", "call", 1.10, 0.25, -25.0),
    ("I3", "BBB", "Income", "put spread", "put", 0.96, 0.50, 15.0),
    ("I4", "BBB", "Income", "put spread", "put", 0.88, 0.50, -15.0),
    ("I5", "CCC", "Income", "long put", "put", 0.90, 1.00, 40.0),
    ("B1", "AAA", "Buffer", "buffer package", "call", 0.01, 1.00, 10.0),
    ("B2", "AAA", "Buffer", "buffer package", "put", 1.00, 1.00, 10.0),
    ("B3", "AAA", "Buffer", "buffer package", "put", 0.90, 1.00, -10.0),
    ("B4", "AAA", "Buffer", "buffer package", "call", 1.15, 1.00, -10.0),
)
_SKEW = 0.10
_MULT = 100.0

_UNITS = MappingProxyType({
    "underlying_values": "columns in GREEK_KEYS order: currency; currency (P&L of a +/-1% spot move); "
                         "currency per vol point; currency per calendar day",
    "structure_values": "as underlying_values",
    "fund_values": "as underlying_values",
    "book_total": "as underlying_values",
    "position_values": "as underlying_values (per position, n*M*display Greek)",
    "pos_strike": "currency per unit of underlying",
    "pos_expiry": "years (ACT/365F)",
    "pos_quantity": "contracts (signed)",
    "pos_multiplier": "units of underlying per contract",
    "pos_spot": "currency per unit of underlying",
    "pos_sigma": "decimal per sqrt(year) (Black-Scholes implied vol)",
    "pos_q": "decimal per year, continuous",
    "r": "decimal per year, continuous",
    "spot_shift": "fraction of spot (dimensionless)",
    "vol_shift": "decimal per sqrt(year), added to every implied vol",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlDollarGreeksData:
    """Net dollar Greeks of the demo book by underlying, structure and fund (rows: groups; columns: GREEK_KEYS)."""

    greek_keys: tuple[str, ...]
    greek_units: Mapping[str, str]
    underlying_labels: tuple[str, ...]
    underlying_values: np.ndarray
    structure_labels: tuple[str, ...]
    structure_values: np.ndarray
    fund_labels: tuple[str, ...]
    fund_values: np.ndarray
    book_total: np.ndarray
    pos_id: tuple[str, ...]
    pos_underlying: tuple[str, ...]
    pos_structure: tuple[str, ...]
    pos_fund: tuple[str, ...]
    pos_right: tuple[str, ...]
    pos_strike: np.ndarray
    pos_expiry: np.ndarray
    pos_quantity: np.ndarray
    pos_multiplier: np.ndarray
    pos_spot: np.ndarray
    pos_sigma: np.ndarray
    pos_q: np.ndarray
    position_values: np.ndarray
    r: float
    spot_shift: float
    vol_shift: float
    caption: str
    measure: str = "Q"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("underlying_values", "structure_values", "fund_values", "book_total", "pos_strike",
                     "pos_expiry", "pos_quantity", "pos_multiplier", "pos_spot", "pos_sigma", "pos_q",
                     "position_values"), ("r", "spot_shift", "vol_shift"))
        object.__setattr__(self, "greek_units", MappingProxyType(dict(self.greek_units)))

    def values(self, level: str) -> tuple[tuple[str, ...], np.ndarray]:
        """(labels, values) of one level: 'underlying', 'structure' or 'fund'."""
        if level not in _LEVELS:
            raise ValueError(f"level must be one of {_LEVELS}, got {level!r}")
        return getattr(self, f"{level}_labels"), getattr(self, f"{level}_values")


def _real(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not np.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def gl_dollar_greeks_data(*, r: float = 0.03, spot_shift: float = 0.0, vol_shift: float = 0.0) -> GlDollarGreeksData:
    """Dollar delta, 1% gamma P&L, vega per vol point and theta per day of the demo book, by three levels.

    r: flat continuous rate (|r| <= 0.2); spot_shift: fractional move of every spot (> -0.9, <= 1.0);
    vol_shift: added to every implied vol (every resulting vol must be > 0.01). ValueError otherwise.
    """
    from dlab.exposure import Book, aggregate
    from dlab.greeks.units import ConventionSet, display_units
    from dlab.models import black_scholes

    r = _real(r, "r")
    spot_shift = _real(spot_shift, "spot_shift")
    vol_shift = _real(vol_shift, "vol_shift")
    if abs(r) > 0.2:
        raise ValueError(f"r must lie in [-0.2, 0.2], got {r}")
    if not (-0.9 < spot_shift <= 1.0):
        raise ValueError(f"spot_shift must lie in (-0.9, 1.0], got {spot_shift}")
    cols = list(zip(*_POSITIONS))
    pid, und, fund, struct, right = (tuple(c) for c in cols[:5])
    k_frac, tau, qty = (np.array(c, dtype=float) for c in cols[5:])
    S0 = np.array([_UNDERLYINGS[u][0] for u in und])
    q = np.array([_UNDERLYINGS[u][1] for u in und])
    base = np.array([_UNDERLYINGS[u][2] for u in und])
    K = k_frac * S0                                  # strikes fixed at the unshifted spot
    S = S0 * (1.0 + spot_shift)
    sigma = base - _SKEW * np.log(K / S0) + vol_shift
    # the deep-ITM call (K = 1% of spot) sits far left on the skew: cap its vol at the ATM level
    sigma = np.where(k_frac < 0.5, base + vol_shift, sigma)
    if not np.all(sigma > 0.01):
        raise ValueError(f"vol_shift {vol_shift} leaves an implied vol <= 0.01 (min {sigma.min():.4f})")
    res = black_scholes.price(S, K, tau, r, sigma, q, np.array(right), greeks=True)
    book = Book.from_arrays(position_id=list(pid), instrument_id=[f"{u} {rt} K{k:g} T{t:g}" for u, rt, k, t
                                                                 in zip(und, right, K, tau)],
                            underlying_id=list(und), quantity=qty, as_of=_AS_OF, right=list(right),
                            strike=K, expiry=tau, multiplier=_MULT, fund_id=list(fund), structure_id=list(struct))
    conv = ConventionSet()
    ex = aggregate(book, res.greeks, spot=S, measure=res.measure, levels=dict(_LEVEL_KEYS, position=("position_id",)),
                   conventions=conv)
    out: dict[str, Any] = {}
    for lv in _LEVELS + ("position",):
        t = ex.table(lv)
        out[f"{lv}_labels"] = tuple(str(x) for x in t.labels[:, 0].tolist())
        out[f"{lv}_values"] = np.column_stack([t.display_net[k] for k in GREEK_KEYS])
    # position table rows come back in sorted id order: re-index to the book order
    order = [out["position_labels"].index(p) for p in pid]
    position_values = out["position_values"][order]
    book_total = np.column_stack([ex.table("underlying").display_net[k] for k in GREEK_KEYS]).sum(axis=0)
    du = display_units(conv)
    greek_units = {k: du[k] for k in GREEK_KEYS}
    bt = dict(zip(GREEK_KEYS, book_total))
    caption = (f"Demo book: {len(pid)} European option positions on 3 underlyings in 3 funds, priced by Black-Scholes "
               f"(r {r:g}, spot shift {spot_shift:+.1%}, vol shift {vol_shift:+.2f}); net sums via dlab.exposure."
               f"aggregate in dlab.greeks.units display units. Book: delta $ {bt['delta_dollars']:,.0f}, 1% gamma "
               f"P&L {bt['gamma_pnl_1pct']:,.0f}, vega/vol pt {bt['vega']:,.0f}, theta/day {bt['theta']:,.0f}.")
    return GlDollarGreeksData(
        greek_keys=GREEK_KEYS, greek_units=greek_units,
        underlying_labels=out["underlying_labels"], underlying_values=out["underlying_values"],
        structure_labels=out["structure_labels"], structure_values=out["structure_values"],
        fund_labels=out["fund_labels"], fund_values=out["fund_values"], book_total=book_total,
        pos_id=pid, pos_underlying=und, pos_structure=struct, pos_fund=fund, pos_right=right,
        pos_strike=K, pos_expiry=tau, pos_quantity=qty, pos_multiplier=np.full(len(pid), _MULT), pos_spot=S,
        pos_sigma=sigma, pos_q=q, position_values=position_values, r=r, spot_shift=spot_shift,
        vol_shift=vol_shift, measure=res.measure, caption=caption,
        diagnostics={"source": "dlab.models.black_scholes.price -> dlab.exposure.aggregate -> dlab.greeks.units",
                     "as_of": _AS_OF, "measures": tuple(ex.measures), "conventions": repr(conv),
                     "not_applicable": tuple(str(x) for x in ex.diagnostics.get("not_applicable", ()))})


_YLABEL = {"delta_dollars": "delta dollars\n(currency)", "gamma_pnl_1pct": "gamma P&L, ±1% move\n(currency)",
           "vega": "vega\n(currency per vol point)", "theta": "theta\n(currency per calendar day)"}
_XLABEL = {"underlying": "underlying (category)", "structure": "structure type (category)",
           "fund": "fund (category)"}


def plot_gl_dollar_greeks(d: GlDollarGreeksData):
    """Grid of bar charts: one row per dollar Greek, one column per level (underlying, structure, fund)."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    nk, nl = len(d.greek_keys), len(_LEVELS)
    fig, axes = plt.subplots(nk, nl, figsize=(12.0, 2.3 * nk + 1.2), squeeze=False,
                             gridspec_kw={"width_ratios": [3, 5, 3]})
    for j, lv in enumerate(_LEVELS):
        labels, vals = d.values(lv)
        x = np.arange(len(labels))
        for i, key in enumerate(d.greek_keys):
            ax = axes[i, j]
            v = vals[:, i]
            ax.bar(x, v, color=np.where(v >= 0.0, "#4c72b0", "#c44e52"), width=0.65)
            ax.axhline(0.0, color="0.3", lw=0.8)
            ax.set_xticks(x, labels if i == nk - 1 else [""] * len(labels),
                          rotation=30 if lv == "structure" else 0, ha="right" if lv == "structure" else "center",
                          fontsize=8)
            ax.set_xlabel(_XLABEL[lv], fontsize=7 if i < nk - 1 else 8)
            ax.set_ylabel(_YLABEL[key], fontsize=8)
            ax.tick_params(axis="y", labelsize=7)
            ax.grid(axis="y", alpha=0.3)
            if i == 0:
                ax.set_title(f"by {lv}", fontsize=10)
    fig.suptitle("Dollar-Greek bars by underlying, structure and fund (net, measure Q)", fontsize=11)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.05, 1, 0.97))
    return fig
