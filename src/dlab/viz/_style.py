"""Shared colours and figure styling for ``dlab.viz`` (pure data; never imports matplotlib).

Purpose
    One place for every colour and style setting the dlab figures use, so a colour follows its
    entity across figures (Δ is the same hue in the F3 sign table, the F4 value curve and the F5
    waterfall). Plot functions apply ``RC_PARAMS`` through ``matplotlib.rc_context`` after loading
    matplotlib lazily with ``dlab._util.compat.require_extra``; this module only holds data.

Contents
    PALETTE           the eight categorical series hues in their fixed order (light surface)
    INK               neutral chart inks: surface, primary, secondary, muted, grid, baseline, neutral
    COMPONENT_COLORS  delta, gamma, vega, theta + rho, epsilon, cross_terms, residual, total
    CROSS_TERMS       explain components drawn in the cross_terms colour
    component_color(name) -> str   colour of any explain / residual / actual component name
    SIGN_SYMBOLS, MISSING_SYMBOL, SIGN_COLORS   F3 sign glyphs (+, −, 0, n/a) and their colours
    CURVE_COLORS      F4 value curve, tangents, marked points, intrinsic bound, Δ and Γ panels
    RC_PARAMS         matplotlib rcParams as a plain read-only mapping

Colour rules (dataviz method; validated, not eyeballed)
    * Categorical identity: the series slots are assigned in fixed order, never cycled:
      delta, gamma, vega, theta, rho, epsilon, cross_terms = slots 1..7 (blue, orange, aqua, yellow,
      magenta, green, violet). This order is the colour-vision-deficiency safety mechanism. On the
      adjacent pairlist (bars and lines) the seven slots pass every hard gate on the light surface
      #fcfcfb: worst adjacent CVD ΔE 9.1 (target ≥ 8; OKLab ×100, Machado 2009 protan/deutan) and
      worst adjacent normal-vision ΔE 19.6 (floor 15). Checked with the dataviz validate_palette
      script on 2026-11-23.
    * Contrast relief: aqua, yellow and magenta sit below 3:1 against the surface (2.74, 2.11,
      2.62). Every figure that fills with them must therefore carry visible direct labels (the
      waterfall labels each bar with its value and name) or ship a table view.
    * residual and total are neutral inks, not series hues: the residual is "unexplained" and the
      total is the actual P&L.
    * Signs (F3) use a diverging pair, blue (+) and red (−), with a neutral grey midpoint (0). The
      glyph is always drawn too, so a sign is never shown by colour alone. The Taylor-error heat
      map uses the same pair on a symmetric scale (negative error red, positive blue) and prints
      every cell's value.
    * Text uses INK colours, never a series colour.
    The base hues stand in for the infographic's four colours, whose hex values the spec does not
    give (SPEC §4.5); the owner may supply them, and only this module changes.

Units
    Colours are "#rrggbb" hex strings; RC_PARAMS sizes are in points.

Sources: Phase 3 interface contract §11 (COMPONENT_COLORS; import rules), §12.1; SPEC_GREEK_PNL_ATTRIBUTION
    §4.3 (F3), §4.4 (F4), §4.5 (F5 "the same four colors as the graphic"); specs/COMPONENT_CATALOG.md
    GP.C18; dataviz reference palette (light mode) and its six checks.

Limitations
    * Light surface only. A dark theme needs its own steps from the same ramps and is not provided.
    * The colours are a validated placeholder palette, not the infographic's colours (not in the spec).
    * ``component_color`` knows the explain / residual / actual names of
      ``attribution._schema.COMPONENTS`` plus "total". Event, cash and info components have no
      colour: the F5 waterfall shows held-position P&L only (explain, residual, actual), and the
      event and cash rows stay in ``AttributionResult.totals``.
"""
from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

__all__ = [
    "PALETTE", "INK", "COMPONENT_COLORS", "CROSS_TERMS", "component_color",
    "SIGN_SYMBOLS", "MISSING_SYMBOL", "SIGN_COLORS", "CURVE_COLORS", "RC_PARAMS",
]

#: the eight categorical series hues, fixed order (light surface): blue, orange, aqua, yellow, magenta,
#: green, violet, red
PALETTE: tuple[str, ...] = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948",
)

#: neutral chart inks (light surface); text always wears these, never a series colour
INK: Mapping[str, str] = MappingProxyType({
    "surface": "#fcfcfb",      # chart surface (figure and axes background)
    "primary": "#0b0b0b",      # titles, values
    "secondary": "#52514e",    # labels, legend text, the total bar, the F4 value curve
    "muted": "#898781",        # axis tick labels, the residual bar, the intrinsic bound
    "grid": "#e1e0d9",         # hairline grid
    "baseline": "#c3c2b7",     # axis / zero line
    "neutral": "#f0efec",      # diverging midpoint (sign 0)
})

#: component -> colour (contract §11): the four base colours (slots 1-4), rho, epsilon, cross terms
#: (slots 5-7), then neutral inks for residual and total
COMPONENT_COLORS: Mapping[str, str] = MappingProxyType({
    "delta": PALETTE[0],
    "gamma": PALETTE[1],
    "vega": PALETTE[2],
    "theta": PALETTE[3],
    "rho": PALETTE[4],
    "epsilon": PALETTE[5],
    "cross_terms": PALETTE[6],
    "residual": INK["muted"],
    "total": INK["secondary"],
})

#: explain components drawn in the cross_terms colour (second-order cross / higher terms and the
#: revaluation "other" bucket of unlisted factors, GP-11)
CROSS_TERMS: tuple[str, ...] = ("vanna", "volga", "charm", "veta", "theta_tt", "other")

# revaluation / alias component -> COMPONENT_COLORS key (the Taylor component it corresponds to)
_ALIASES: Mapping[str, str] = MappingProxyType({
    "time": "theta", "spot": "delta", "vol": "vega", "rate": "rho", "div": "epsilon",
    "spot_delta": "delta", "spot_gamma_higher": "gamma", "actual": "total",
    **{name: "cross_terms" for name in CROSS_TERMS},
})


def component_color(name: str) -> str:
    """The colour of an attribution component name (Taylor, revaluation, residual, actual or total).

    Taylor base components map to themselves; vanna, volga, charm, veta, theta_tt and "other" map to
    cross_terms; revaluation components map to their Taylor counterpart (time → theta, spot → delta,
    vol → vega, rate → rho, div → epsilon, spot_delta → delta, spot_gamma_higher → gamma); actual
    and total map to total. Any other name raises ValueError.
    """
    if isinstance(name, str):
        if name in COMPONENT_COLORS:
            return COMPONENT_COLORS[name]
        if name in _ALIASES:
            return COMPONENT_COLORS[_ALIASES[name]]
    known = sorted(set(COMPONENT_COLORS) | set(_ALIASES))
    raise ValueError(f"unknown attribution component {name!r} for a colour; known: {known}")


#: F3 sign glyphs (the minus is U+2212)
SIGN_SYMBOLS: Mapping[int, str] = MappingProxyType({1: "+", -1: "−", 0: "0"})
#: glyph for a cell whose computed Greek is not finite (never drawn as a sign)
MISSING_SYMBOL: str = "n/a"
#: sign glyph -> cell colour: the diverging poles blue (+) and red (−), a grey midpoint (0); missing
#: cells use the surface colour (the plot hatches them and prints MISSING_SYMBOL)
SIGN_COLORS: Mapping[str, str] = MappingProxyType({
    "+": PALETTE[0], "−": PALETTE[7], "0": INK["neutral"], MISSING_SYMBOL: INK["surface"],
})

#: F4 colours: Δ and its tangents in the delta hue and Γ in the gamma hue (entity-consistent with the
#: waterfall); the value curve in secondary ink, the forward-intrinsic bound in muted ink (dashed)
CURVE_COLORS: Mapping[str, str] = MappingProxyType({
    "value": INK["secondary"],
    "tangent": COMPONENT_COLORS["delta"],
    "point": COMPONENT_COLORS["delta"],
    "intrinsic": INK["muted"],
    "delta": COMPONENT_COLORS["delta"],
    "gamma": COMPONENT_COLORS["gamma"],
})

#: matplotlib rcParams, applied by the plot functions with ``plt.rc_context(dict(RC_PARAMS))``.
#: Thin marks, recessive grid and axes, system sans.
RC_PARAMS: Mapping[str, object] = MappingProxyType({
    "figure.facecolor": INK["surface"],
    "axes.facecolor": INK["surface"],
    "savefig.facecolor": INK["surface"],
    "axes.edgecolor": INK["baseline"],
    "axes.labelcolor": INK["secondary"],
    "axes.titlecolor": INK["primary"],
    "axes.titlesize": 11.0,
    "axes.labelsize": 9.0,
    "axes.grid": True,
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": INK["grid"],
    "grid.linewidth": 0.6,
    "xtick.color": INK["muted"],
    "ytick.color": INK["muted"],
    "xtick.labelcolor": INK["secondary"],
    "ytick.labelcolor": INK["secondary"],
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "legend.frameon": False,
    "legend.fontsize": 8.0,
    "lines.linewidth": 2.0,
    "lines.markersize": 8.0,
    "font.family": "sans-serif",
    "text.color": INK["primary"],
})
