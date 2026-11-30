"""Greeks labs figures G1-G4 and the shadow-gamma figure (prefix ``gk_`` / ``Gk``; Phase 8 contract §8.1, GR3).

Purpose
    Pure-numpy plot-data builders plus lazy ``plot_gk_*`` functions for the GREEKS spec figures:

    G1  ``gk_atlas_data``   every raw Greek through third order (the ``GreekVector`` fields, the b-fixed
                            ``rho_b`` and the dual delta) of one option versus S/K, one curve per sessions-to-
                            expiry panel (default 60, 20, 5, 1); units from ``dlab.core.result.GREEK_UNITS``;
                            badge "Q".                                                         [R-exact]
    G2  ``gk_helvia_data``  the Helvia trio (volga, vanna_futures, charm_futures) of a position over (S x
                            sessions) - or any (S x y) axis, e.g. ``y_axis="sigma"`` - from
                            ``greeks.surfaces.option_surface(kind="display")``; any Book / structure through
                            ``gk_helvia_data_from_surfaces`` on ``book_surface`` / ``structure_surface``
                            output. Hedge-flow sign colouring, a flip plane at tau* sessions (default 4),
                            the assumed conventions and the U6 vanna-tick note.                 [R-approx]
    G3  ``gk_flip_map_data``  the vega-vs-gamma dominance map R(sessions, S) with its flip line
                            (``greeks.regimes``; single option, or a position from legs).        [HEUR]
    G4  ``gk_timeline_data``  |volga|, |vanna|, |charm| (display) versus sessions to expiry with the declared
                            floor, argmax markers and the narrative reported, not asserted (GV-34).  [HEUR]
        ``gk_shadow_data``  Gamma versus shadow Gamma (s the spot-vol beta) and their ratio over (S x
                            sessions) (``greeks.surfaces.option_shadow_surface``).                [X]

    Every plotted number is computed by dlab at build time and held in a frozen data object (read-only
    arrays) with a caption, labels, units and a source / assumption footer; nothing is typed in by hand and no
    display value is rescaled here (GR3: display values come from ``dlab.greeks.units`` through the surfaces).

Equations
    Dual delta dV/dK = (V - S Delta)/K (Euler's identity for the degree-1 homogeneous BSM price; equal to
    -w e^{-r tau} N(w d2)). Hedge flow per unit move x (``dlab.greeks.units``): Flow = -(dD/dx) dx / m_f, so the
    flow per +1 vol point is -vanna_futures and per +1 elapsed session -charm_futures: the hedge-flow sign is
    OPPOSITE to the display sign (a short call has vanna_futures < 0 below the strike and the hedger buys).
    Flip ratio and timeline: ``dlab.greeks.regimes`` (module docstring there). Shadow gamma:
    Gamma_sh = Gamma + 2 (s/S) vanna + (s/S)^2 volga (ERRATA GV-05).

Units
    S, K: currency per share; sessions: trading sessions to expiry (tau = sessions / A, A =
    ``dlab.core.daycount.SESSIONS_PER_YEAR``; trading-time clock, ERRATA GV-15); raw Greeks per
    ``GREEK_UNITS``; display values per ``dlab.greeks.units.display_units`` (named in each object's ``units``).

Labels
    G1 / G2 / G4 data "Q" (pricer Greeks); G3 ``measures`` ("Q", "P") (Q Greeks weighed by the declared P
    vol-of-vol); shadow data ``measures`` (greeks label, beta label) per field (contract §0.5).

Colours (``dlab.viz._style``; dataviz method)
    Categorical slots in fixed order for the G1 session panels and the G4 trio; the diverging blue / red
    pair with a grey midpoint for signs (hedge flow buy / sell; R > 1 gamma / R < 1 vega on a symmetric log2
    scale); references (flip plane, floor, R = 1) in muted / secondary ink. Static figures (matplotlib only,
    3-D axes for the Helvia trio; no plotly, GR3).

Import rules
    Module level: the standard library, numpy and dlab only; matplotlib loads lazily through
    ``dlab._util.compat.require_extra`` (via ``dlab.viz.bs1973._plot_kit``) inside the ``plot_gk_*`` functions.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.2, §3.3, §3.5.3, §3.6, §4.2, §4.5 (G1-G4), §8 Phases 1 and 4;
    catalog GV.C04 (rendering acceptance), GV.C05, GV.C08; Phase 8 interface contract §0.3 GR1-GR4, FG1, FG2,
    §8.1, §8.2; ERRATA GV-02, GV-03, GV-04, GV-05, GV-08, GV-15, GV-16, GV-17, GV-30, GV-34.

Limitations
    * Flat sigma, sticky strike, single underlying; the trading-time sessions clock (GV-15).
    * G2 replicates the Helvia figure's magnitudes, not the picture: the printed vanna ticks (+/-15) disagree
      with the computed +/-28 ES per vol point under m_f = 50 (U6 / GV-08); m_f = 100 halves vanna and charm.
      The volga extremum sits on the S-window edge (GV-17).
    * G3 / G4 are [HEUR] figures (GV-04, GV-34); the G4 narrative is reported, never asserted.
    * Static 3-D figures (no interactive rotation; plotly surfaces are deferred).
"""
from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.daycount import SESSIONS_PER_YEAR
from ..core.result import GREEK_FIELDS, GREEK_UNITS, validate_measure
from ..greeks import bsm as _bsm
from ..greeks import regimes as _regimes
from ..greeks import surfaces as _surfaces
from ..greeks.units import ConventionSet

__all__ = [
    "GK_HELVIA_CONVENTIONS", "GK_ATLAS_FIELDS",
    "GkAtlasData", "gk_atlas_data", "GkHelviaData", "gk_helvia_data", "gk_helvia_data_from_surfaces",
    "GkFlipMapData", "gk_flip_map_data", "GkTimelineData", "gk_timeline_data", "GkShadowData", "gk_shadow_data",
    "plot_gk_atlas", "plot_gk_helvia", "plot_gk_flip_map", "plot_gk_timeline", "plot_gk_shadow",
]

#: the Helvia display conventions (SPEC_GREEKS §4.2, contract §15 q21): ES futures multiplier 50, per session
GK_HELVIA_CONVENTIONS = ConventionSet(time_basis=int(SESSIONS_PER_YEAR), futures_multiplier=50.0)
#: G1 atlas fields: price, every GreekVector field (order 1-3) and the extras rho_b and dual_delta
GK_ATLAS_FIELDS: tuple[str, ...] = ("price",) + tuple(GREEK_FIELDS) + ("rho_b", "dual_delta")

_HELVIA = MappingProxyType({"K": 7500.0, "sigma": 0.18, "quantity": -1000.0, "multiplier": 100.0,
                            "S_lo": 7200.0, "S_hi": 7800.0, "n_S": 241, "n_lo": 1.0, "n_hi": 60.0, "n_n": 120})
_TRIO_KEYS = ("volga", "vanna_futures", "charm_futures")
_FLOW_OF = {"vanna_futures": "per +1 vol point", "vanna": "per +1 vol point",
            "charm_futures": "per +1 elapsed session / day", "charm": "per +1 elapsed session / day"}
_U6_NOTE = ("U6 / ERRATA GV-08: the printed Helvia vanna ticks run +/-15 while BSM with m_f = 50 gives about "
            "+/-28 ES per vol point; m_f = 100 would halve vanna and charm. Magnitude replication only; the "
            "volga extremum location depends on the S window (GV-17).")
_FOOTER_G = ("Sources: SPEC_GREEKS §3.2-§3.6, §4.2, §4.5; dlab.greeks (bsm, units, surfaces, regimes, shadow). "
             "Assumptions: generalized BSM, flat sigma (sticky strike), trading-time clock tau = sessions / A "
             "(GV-15), raw calculus Greeks displayed only through dlab.greeks.units.")
_ATLAS_GLYPH = {"price": "V", "delta": "Δ", "gamma": "Γ", "vega": "ν", "theta": "Θ", "rho": "ρ (q fixed)",
                "epsilon": "ε", "vanna": "vanna", "volga": "volga", "charm": "charm", "veta": "veta",
                "speed": "speed", "zomma": "zomma", "color": "color", "ultima": "ultima",
                "rho_b": "ρ_b (b fixed)", "dual_delta": "dual Δ"}


# --------------------------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _ro(a: Any, dtype: Any = np.float64) -> np.ndarray:
    out = np.array(a, dtype=dtype)
    out.flags.writeable = False
    return out


def _freeze(x: Any) -> Any:
    if isinstance(x, Mapping):
        return MappingProxyType({k: _freeze(v) for k, v in x.items()})
    if isinstance(x, (list, tuple)):
        return tuple(_freeze(v) for v in x)
    if isinstance(x, np.ndarray):
        return _ro(x, x.dtype)
    return x


def _set(obj: Any, **kw: Any) -> None:
    for k, v in kw.items():
        object.__setattr__(obj, k, v)


def _labels(m: Any) -> Mapping[str, tuple[str, ...]]:
    out = {}
    for k, labs in dict(m).items():
        labs = (labs,) if isinstance(labs, str) else tuple(labs)
        if not labs:
            raise ValueError(f"measures[{k!r}] is empty")
        out[k] = tuple(validate_measure(x) for x in labs)
    return MappingProxyType(out)


def _common(obj: Any) -> None:
    if (obj.measure is None) == (getattr(obj, "measures", None) is None):
        raise ValueError(f"{type(obj).__name__} needs exactly one of measure and measures")
    if obj.measure is not None:
        validate_measure(obj.measure)
    else:
        _set(obj, measures=_labels(obj.measures))
    for name in ("caption", "footer"):
        v = getattr(obj, name)
        if not (isinstance(v, str) and v.strip()):
            raise ValueError(f"{type(obj).__name__}.{name} must be a non-empty string")
    _set(obj, units=_freeze(dict(obj.units)), diagnostics=_freeze(dict(obj.diagnostics)))


def _grid(x: Any, name: str, *, minimum: int = 2) -> np.ndarray:
    if isinstance(x, (str, bool, np.bool_)) or x is None:
        raise ValueError(f"{name} must be a 1-D array of finite numbers > 0, got {_short(x)}")
    a = np.asarray(x, dtype=np.float64) if not isinstance(x, np.ndarray) or x.dtype != bool else None
    if a is None:
        raise ValueError(f"{name} must be real-numeric, not bool")
    if a.ndim != 1 or a.size < minimum or not np.all(np.isfinite(a)) or np.any(a <= 0.0) \
            or np.any(np.diff(a) <= 0.0):
        raise ValueError(f"{name} must be a 1-D, finite, > 0, strictly increasing grid of at least {minimum} "
                         f"points, got {_short(x)}")
    return a


def _real(x: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(x, (str, bool, np.bool_)) or x is None or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a finite real number, got {_short(x)}")
    v = float(x)
    if not math.isfinite(v) or (positive and v <= 0.0):
        raise ValueError(f"{name} must be a finite real number{' > 0' if positive else ''}, got {v!r}")
    return v


def _require_data(d: Any, cls: type, maker: str) -> None:
    if not isinstance(d, cls):
        raise ValueError(f"d must be a {cls.__name__} (from {maker}), got {type(d).__name__}")


# --------------------------------------------------------------------------------------------- #
# G1 atlas
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class GkAtlasData:
    """G1 atlas: ``values[field]`` (n_sessions, n_moneyness) raw Greeks of one option at S = K x moneyness,
    tau = sessions / A, for every field of ``GK_ATLAS_FIELDS``; ``units[field]`` from GREEK_UNITS."""

    moneyness: np.ndarray
    S: np.ndarray
    sessions: np.ndarray
    fields: tuple[str, ...]
    values: Mapping[str, np.ndarray]
    K: float
    sigma: float
    r: float
    q: float
    right: str
    badge: str
    measure: str | None
    caption: str
    footer: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    measures: Mapping[str, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        shape = (np.size(self.sessions), np.size(self.moneyness))
        vals = {}
        for f in self.fields:
            a = np.asarray(self.values[f], dtype=np.float64)
            if a.shape != shape:
                raise ValueError(f"GkAtlasData.values[{f!r}] must have shape {shape}, got {a.shape}")
            vals[f] = _ro(a)
        _set(self, moneyness=_ro(self.moneyness), S=_ro(self.S), sessions=_ro(self.sessions),
             fields=tuple(self.fields), values=MappingProxyType(vals))
        _common(self)


def gk_atlas_data(*, K=100.0, sigma=0.18, r=0.0, q=0.0, right="call", moneyness=None,
                  sessions=(60.0, 20.0, 5.0, 1.0), sessions_per_year=SESSIONS_PER_YEAR) -> GkAtlasData:
    """G1: one ``dlab.greeks.bsm.price(greeks=True, order=3)`` call on the (sessions x S) mesh, S = K x
    moneyness (default linspace(0.8, 1.2, 401)), tau = sessions / A; dual delta = (V - S Delta)/K. [R-exact]"""
    K = _real(K, "K", positive=True)
    sig = _real(sigma, "sigma", positive=True)
    r = _real(r, "r")
    q = _real(q, "q")
    if right not in ("call", "put"):
        raise ValueError(f"right must be 'call' or 'put', got {_short(right)}")
    m = np.linspace(0.8, 1.2, 401) if moneyness is None else _grid(moneyness, "moneyness", minimum=1)
    n = np.asarray(sessions, dtype=np.float64)
    if n.ndim != 1 or n.size == 0 or not np.all(np.isfinite(n)) or np.any(n <= 0.0):
        raise ValueError(f"sessions must be a non-empty 1-D array of finite numbers > 0, got {_short(sessions)}")
    A = _real(sessions_per_year, "sessions_per_year", positive=True)
    S = K * m
    res = _bsm.price(S[None, :], K, (n / A)[:, None], r, sig, q, right, greeks=True, order=3)
    g = res.greeks
    shape = (n.size, m.size)
    V = np.broadcast_to(np.asarray(res.price, dtype=np.float64), shape)
    vals = {"price": V}
    for f in GREEK_FIELDS:
        vals[f] = np.broadcast_to(np.asarray(getattr(g, f), dtype=np.float64), shape)
    vals["rho_b"] = np.broadcast_to(np.asarray(g.extras["rho_b"], dtype=np.float64), shape)
    vals["dual_delta"] = (V - S[None, :] * vals["delta"]) / K
    units = {f: GREEK_UNITS[f] for f in GREEK_FIELDS}
    units.update({"price": "currency per share (option value)", "rho_b": "dV/dr with b = r - q fixed: price "
                  "units per 1.00 of r (ERRATA GV-02)", "dual_delta": "dV/dK: price units per 1 unit of strike",
                  "moneyness": "S/K, dimensionless", "S": "currency per share",
                  "sessions": f"sessions to expiry (tau = sessions / {A:g}; GV-15)"})
    sess_txt = ", ".join(f"{x:g}" for x in n)
    caption = (f"G1 Greek atlas: every raw Greek through third order of a {right} vs S/K (K {K:g}, sigma "
               f"{sig:g}, r {r:g}, q {q:g}) at {sess_txt} sessions to expiry. Raw calculus (vega per 1.00 sigma, "
               "time Greeks per calendar year); rho at q fixed and rho_b at b fixed (GV-02); ultima in the GV-16 "
               "form. Badge Q.")
    return GkAtlasData(moneyness=m, S=S, sessions=n, fields=GK_ATLAS_FIELDS, values=vals, K=K, sigma=sig, r=r,
                       q=q, right=right, badge="Q", measure=validate_measure(res.measure), caption=caption,
                       footer=_FOOTER_G, units=units,
                       diagnostics={"sessions_per_year": A, "tau": n / A,
                                    "warnings": tuple(res.diagnostics.get("warnings", ()))})


# --------------------------------------------------------------------------------------------- #
# G2 Helvia trio
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class GkHelviaData:
    """G2: ``values[key]`` (n_x, n_y) display surfaces (x spot, y the surface axis); ``flow[key]`` the hedge
    flow (-value: per +1 vol point for vanna, per +1 elapsed session for charm) or None (volga: a vega change,
    coloured by its display sign); ``flip_sessions`` the flip-plane position (sessions axis only, else None);
    ``extremes[key]`` min / max with their (x, y)."""

    x: np.ndarray
    y: np.ndarray
    y_name: str
    keys: tuple[str, ...]
    values: Mapping[str, np.ndarray]
    flow: Mapping[str, np.ndarray | None]
    flip_sessions: float | None
    extremes: Mapping[str, Mapping[str, float]]
    notes: tuple[str, ...]
    measure: str | None
    caption: str
    footer: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    measures: Mapping[str, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        shape = (np.size(self.x), np.size(self.y))
        vals, flow = {}, {}
        for k in self.keys:
            a = np.asarray(self.values[k], dtype=np.float64)
            if a.shape != shape:
                raise ValueError(f"GkHelviaData.values[{k!r}] must have shape {shape}, got {a.shape}")
            vals[k] = _ro(a)
            fl = self.flow.get(k)
            flow[k] = None if fl is None else _ro(fl)
        _set(self, x=_ro(self.x), y=_ro(self.y), keys=tuple(self.keys), values=MappingProxyType(vals),
             flow=MappingProxyType(flow), notes=tuple(self.notes), extremes=_freeze(dict(self.extremes)),
             flip_sessions=None if self.flip_sessions is None else float(self.flip_sessions))
        _common(self)


def gk_helvia_data_from_surfaces(surfaces, *, flip_sessions=None, title="position") -> GkHelviaData:
    """G2 data from display ``GreekSurface`` objects (``option_surface`` / ``book_surface`` /
    ``structure_surface`` with ``kind="display"``; one to three keys, typically volga, vanna_futures,
    charm_futures). ``flip_sessions`` (sessions axis only) places the flip plane. Values are taken as computed
    (GR3: never rescaled here)."""
    if not isinstance(surfaces, Mapping) or not surfaces or len(surfaces) > 3:
        raise ValueError(f"surfaces must be a mapping of 1-3 display GreekSurface objects, got {_short(surfaces)}")
    items = list(surfaces.items())
    first = items[0][1]
    for k, s in items:
        if not isinstance(s, _surfaces.GreekSurface) or s.kind != "display":
            raise ValueError(f"surfaces[{k!r}] must be a display GreekSurface, got {_short(s)}")
        if s.values.shape != first.values.shape or s.y_name != first.y_name:
            raise ValueError("surfaces must share one (x, y) mesh")
    if flip_sessions is not None:
        if first.y_name != "sessions":
            raise ValueError(f"flip_sessions needs the 'sessions' axis, the surfaces use {first.y_name!r}")
        flip_sessions = _real(flip_sessions, "flip_sessions", positive=True)
    if not isinstance(title, str) or not title.strip():
        raise ValueError(f"title must be a non-empty string, got {_short(title)}")
    keys = tuple(k for k, _ in items)
    vals = {k: s.values for k, s in items}
    flow = {k: (-s.values if s.greek in _FLOW_OF else None) for k, s in items}
    ext = {}
    X, Y = np.meshgrid(first.x, first.y, indexing="ij")
    for k, v in vals.items():
        fin = np.where(np.isfinite(v), v, np.nan)
        i, j = np.unravel_index(int(np.nanargmin(fin)), v.shape)
        a, b = np.unravel_index(int(np.nanargmax(fin)), v.shape)
        ext[k] = {"min": float(v[i, j]), "min_x": float(X[i, j]), "min_y": float(Y[i, j]),
                  "max": float(v[a, b]), "max_x": float(X[a, b]), "max_y": float(Y[a, b])}
    labels: set[str] = set()
    for _, s in items:
        labels |= {s.measure} if s.measure is not None else set(s.measures["values"])
    measure = next(iter(labels)) if len(labels) == 1 else None
    measures = None if measure is not None else {k: tuple(sorted(labels)) for k in keys}
    units = {k: s.units for k, s in items}
    units.update({"x": first.x_units, "y": first.y_units,
                  "flow": "hedge flow = -(display value): futures contracts (+ buy, - sell) per +1 vol point "
                          "(vanna) / per +1 elapsed time unit (charm)",
                  "flip_sessions": "sessions to expiry of the flip plane"})
    conv = first.conventions
    notes = ("display sign and hedge-flow sign are opposite: flow = -(display value) (dlab.greeks.units)",
             f"conventions: {conv!r}; vol point {conv.vol_point:g}; time basis {conv.time_basis}",
             _U6_NOTE)
    rng = ", ".join(f"{k} [{ext[k]['min']:.4g}, {ext[k]['max']:.4g}]" for k in keys)
    caption = (f"G2 Helvia-style surfaces of the {title}: {', '.join(keys)} over spot x {first.y_name}; colour = "
               "hedge-flow sign (blue buy, red sell; volga by its own display sign). " + rng + ". "
               + ("" if flip_sessions is None else f"Translucent plane: vega-to-gamma flip at {flip_sessions:g} "
                  "sessions ([HEUR], GV-04). ") + _U6_NOTE)
    return GkHelviaData(x=first.x, y=first.y, y_name=first.y_name, keys=keys, values=vals, flow=flow,
                        flip_sessions=flip_sessions, extremes=ext, notes=notes, measure=measure, measures=measures,
                        caption=caption, footer=_FOOTER_G, units=units,
                        diagnostics={"conventions": repr(conv), "source_diagnostics_keys":
                                     tuple(sorted(first.diagnostics))})


def gk_helvia_data(S_grid=None, K=7500.0, T=0.0, r=0.0, sigma=0.18, q=0.0, right="call", *, y_axis="sessions",
                   y_grid=None, quantity=-1000.0, multiplier=100.0, conventions=GK_HELVIA_CONVENTIONS,
                   flip_sessions=4.0, fields=_TRIO_KEYS) -> GkHelviaData:
    """G2 for one option: ``option_surface(..., y_axis, y_grid, fields, kind="display")`` (defaults: the Helvia
    figure, S linspace(7200, 7800, 241) x sessions geomspace(1, 60, 120), short 1000 x 100, ES m_f 50, per
    session), then ``gk_helvia_data_from_surfaces``. ``flip_sessions`` only on the sessions axis (None
    elsewhere, e.g. the (S x sigma) panels with ``y_axis="sigma"``). [R-approx]"""
    H = _HELVIA
    S = np.linspace(H["S_lo"], H["S_hi"], H["n_S"]) if S_grid is None else S_grid
    if y_grid is None:
        if y_axis != "sessions":
            raise ValueError(f"y_grid is required for y_axis {y_axis!r}")
        y_grid = np.geomspace(H["n_lo"], H["n_hi"], H["n_n"])
    surf = _surfaces.option_surface(S, K, T, r, sigma, q, right, y_axis=y_axis, y_grid=y_grid, quantity=quantity,
                                    multiplier=multiplier, fields=fields, kind="display", conventions=conventions)
    flip = flip_sessions if y_axis == "sessions" else None
    side = "short" if float(quantity) < 0 else "long"
    title = f"{side} {abs(float(quantity)):g} x {float(multiplier):g} {right} K {float(K):g}"
    return gk_helvia_data_from_surfaces(surf, flip_sessions=flip, title=title)


# --------------------------------------------------------------------------------------------- #
# G3 flip map
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class GkFlipMapData:
    """G3: R (n_y, n_S) on sessions x spot, log2R, the flip line (n_S,) (sessions where R crosses 1 along each
    spot column; NaN when it does not), dominance (+1 gamma, -1 vega, 0 undefined), ``is_plane`` (the flip
    line constant to 1e-6 relative). [HEUR]"""

    S_grid: np.ndarray
    y_grid: np.ndarray
    R: np.ndarray
    log2R: np.ndarray
    flip_line: np.ndarray
    dominance: np.ndarray
    is_plane: bool
    basis: str
    d: float
    sigma_sigma: float
    position: str
    measure: str | None
    measures: Mapping[str, tuple[str, ...]] | None
    caption: str
    footer: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        shape = (np.size(self.y_grid), np.size(self.S_grid))
        for name in ("R", "log2R", "dominance"):
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(f"GkFlipMapData.{name} must have shape {shape}")
        _set(self, S_grid=_ro(self.S_grid), y_grid=_ro(self.y_grid), R=_ro(self.R), log2R=_ro(self.log2R),
             flip_line=_ro(self.flip_line), dominance=_ro(self.dominance, np.int8), is_plane=bool(self.is_plane),
             d=float(self.d), sigma_sigma=float(self.sigma_sigma))
        _common(self)


def _crossing(y: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Per column: the first y where R crosses 1 (log-log interpolation between grid rows), NaN if none."""
    out = np.full(R.shape[1], np.nan)
    with np.errstate(all="ignore"):
        lr = np.log(R)
    ly = np.log(y)
    for j in range(R.shape[1]):
        c = lr[:, j]
        for i in range(y.size - 1):
            a, b = c[i], c[i + 1]
            if np.isfinite(a) and np.isfinite(b) and (a == 0.0 or a * b < 0.0):
                t = 0.0 if a == 0.0 else a / (a - b)
                out[j] = float(np.exp(ly[i] + t * (ly[i + 1] - ly[i])))
                break
    return out


def _legs(legs: Any) -> list[tuple[float, float, float, float, str]]:
    if isinstance(legs, (str, bytes)) or not isinstance(legs, Sequence) or not legs:
        raise ValueError(f"legs must be a non-empty sequence of (K, sigma, weight[, extra_sessions[, right]]), "
                         f"got {_short(legs)}")
    out = []
    for i, leg in enumerate(legs):
        if not isinstance(leg, Sequence) or not 3 <= len(leg) <= 5:
            raise ValueError(f"legs[{i}] must be (K, sigma, weight[, extra_sessions[, right]]), got {_short(leg)}")
        K = _real(leg[0], f"legs[{i}] K", positive=True)
        s = _real(leg[1], f"legs[{i}] sigma", positive=True)
        w = _real(leg[2], f"legs[{i}] weight")
        e = _real(leg[3], f"legs[{i}] extra_sessions") if len(leg) > 3 else 0.0
        if e < 0.0:
            raise ValueError(f"legs[{i}] extra_sessions must be >= 0, got {e!r}")
        rt = leg[4] if len(leg) > 4 else "call"
        if rt not in ("call", "put"):
            raise ValueError(f"legs[{i}] right must be 'call' or 'put', got {_short(rt)}")
        out.append((K, s, w, e, rt))
    return out


def gk_flip_map_data(S_grid, K, r, sigma, q=0.0, right="call", *, sessions_grid, d, basis="mean_vs_sd",
                     legs=None, sessions_per_year=SESSIONS_PER_YEAR) -> GkFlipMapData:
    """G3 dominance map. Single option (``legs=None``): ``greeks.regimes.regime_map``. Position: ``legs`` =
    (K_i, sigma_i, weight_i[, extra_sessions_i[, right_i]]) - leg i has sessions + extra_sessions_i to expiry
    (a calendar's back leg), its own sigma_i; Gamma and nu are summed with the weights
    (``dlab.greeks.bsm``) and R = ``regimes.flip_ratio`` with the ONE declared numerator ``sigma`` (GV-04(c)).
    K / right then only label the axis. [HEUR]"""
    A = _real(sessions_per_year, "sessions_per_year", positive=True)
    if legs is None:
        m = _regimes.regime_map(S_grid, K, r, sigma, q, right, sessions_grid=sessions_grid, d=d, basis=basis,
                                sessions_per_year=A)
        S, y, R, ss, dd = m.S_grid, m.y_grid, m.R, m.sigma_sigma, m.d
        position = f"one {right} K {float(K):g}, sigma {float(sigma):g}"
        measures = dict(m.measures)
        diag = {"source": "greeks.regimes.regime_map", "flip_sessions_closed": m.flip_sessions,
                "nan_cells": dict(m.diagnostics["nan_cells"])}
    else:
        S = _grid(S_grid, "S_grid")
        y = _grid(sessions_grid, "sessions_grid", minimum=2)
        sig = _real(sigma, "sigma", positive=True)
        rr = _real(r, "r")
        qq = _real(q, "q")
        dd = _real(d, "d", positive=True)
        spec = _legs(legs)
        G = np.zeros((y.size, S.size))
        nu = np.zeros((y.size, S.size))
        labs: set[str] = set()
        for Ki, si, wi, ei, ri in spec:
            res = _bsm.price(S[None, :], Ki, ((y + ei) / A)[:, None], rr, si, qq, ri, greeks=True, order=1)
            labs.add(res.measure)
            G += wi * np.asarray(res.greeks.gamma, dtype=np.float64)
            nu += wi * np.asarray(res.greeks.vega, dtype=np.float64)
        ss = float(_regimes.sigma_sigma_from_d(dd, sessions_per_year=A))
        R = _regimes.flip_ratio(G, nu, np.broadcast_to(S[None, :], G.shape), sig, sigma_sigma=ss, dt=1.0 / A,
                                basis=basis)
        position = "position " + " + ".join(f"{w:+g} x {rt} K {k:g} (sigma {s:g}, +{e:g} s)"
                                            for k, s, w, e, rt in spec)
        gm = sorted(labs)[0]
        measures = {"R": (gm, "P"), "flip_line": (gm, "P"), "dominance": (gm, "P")}
        n_nan = int(np.count_nonzero(np.isnan(R)))
        diag = {"source": "dlab.greeks.bsm + greeks.regimes.flip_ratio", "legs": tuple(spec),
                "numerator_sigma": sig, "nan_cells": {"zero_vega": n_nan} if n_nan else {}}
    with np.errstate(all="ignore"):
        log2R = np.log2(R)
    dom = np.zeros(R.shape, dtype=np.int8)
    with np.errstate(invalid="ignore"):
        dom[R > 1.0] = 1
        dom[R < 1.0] = -1
    line = _crossing(np.asarray(y), np.asarray(R))
    fin = line[np.isfinite(line)]
    plane = bool(fin.size == line.size and fin.size > 0 and np.ptp(fin) <= 1e-6 * float(np.max(fin)))
    caption = (f"G3 vega-vs-gamma dominance map [HEUR] of the {position}: R = gamma P&L scale / vega P&L scale "
               f"(basis {basis}) with d = {dd:g} vol points per session (sigma_sigma {ss:.4g}); blue R > 1 "
               "(gamma dominates), red R < 1 (vega dominates), black line R = 1. "
               + ("The flip is a plane (strike independent)." if plane else
                  "The flip is not a plane for this position (GV-04(c)).")
               + " The heuristic ignores Corr(dS, dsigma) (GV-04).")
    units = {"S_grid": "spot: currency per share", "y_grid": f"sessions to expiry (tau = sessions / {A:g})",
             "R": "dimensionless flip ratio", "log2R": "log2 of R (0 = flip)",
             "flip_line": "sessions to expiry where R = 1 per spot column (NaN if no crossing)",
             "dominance": "int8 +1 gamma / -1 vega / 0 undefined", "d": "vol points per session",
             "sigma_sigma": "decimal vol of implied vol per sqrt(year) (declared P assumption)"}
    return GkFlipMapData(S_grid=S, y_grid=y, R=R, log2R=log2R, flip_line=line, dominance=dom, is_plane=plane,
                         basis=basis, d=dd, sigma_sigma=ss, position=position, measure=None, measures=measures,
                         caption=caption, footer=_FOOTER_G + " [HEUR] SPEC_GREEKS §3.5.3; ERRATA GV-04.",
                         units=units, diagnostics=diag)


# --------------------------------------------------------------------------------------------- #
# G4 timeline
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class GkTimelineData:
    """G4: the ``RegimeTimeline`` curves (|display| per Greek, normalized over sessions >= floor), argmax
    sessions, dominant Greek per session and the reported narrative flag. [HEUR]"""

    sessions: np.ndarray
    keys: tuple[str, ...]
    curves: Mapping[str, np.ndarray]
    normalized: Mapping[str, np.ndarray]
    argmax_sessions: Mapping[str, float]
    argmax_index: Mapping[str, int]
    dominant: np.ndarray
    floor_sessions: float
    mode: str
    narrative_supported: bool
    measure: str | None
    caption: str
    footer: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]
    measures: Mapping[str, tuple[str, ...]] | None = None

    def __post_init__(self) -> None:
        _set(self, sessions=_ro(self.sessions), keys=tuple(self.keys),
             curves=MappingProxyType({k: _ro(v) for k, v in self.curves.items()}),
             normalized=MappingProxyType({k: _ro(v) for k, v in self.normalized.items()}),
             argmax_sessions=MappingProxyType(dict(self.argmax_sessions)),
             argmax_index=MappingProxyType(dict(self.argmax_index)),
             dominant=_ro(self.dominant, np.asarray(self.dominant).dtype),
             floor_sessions=float(self.floor_sessions), narrative_supported=bool(self.narrative_supported))
        _common(self)


def gk_timeline_data(S=7125.0, K=7500.0, r=0.0, sigma=0.18, q=0.0, right="call", *, sessions=None,
                     floor_sessions=1.0, band=None, quantity=-1000.0, multiplier=100.0,
                     conventions=GK_HELVIA_CONVENTIONS) -> GkTimelineData:
    """G4: ``greeks.regimes.regime_timeline`` (default S/K .95 as in GV-34 - at the money volga is about 0 - ,
    sessions geomspace(0.1, 252, 2001), floor 1 session) as
    plot data; the narrative flag is reported in the caption, never asserted (GV-34). [HEUR]"""
    n = np.geomspace(0.1, float(SESSIONS_PER_YEAR), 2001) if sessions is None else sessions
    t = _regimes.regime_timeline(S, K, r, sigma, q, right, sessions=n, floor_sessions=floor_sessions, band=band,
                                 quantity=quantity, multiplier=multiplier, conventions=conventions)
    where = (f"band max over S in [{t.band_spots[0]:g}, {t.band_spots[-1]:g}]" if t.mode == "band_max"
             else f"S {float(S):g}")
    am = ", ".join(f"{k} {t.argmax_sessions[k]:.4g}" for k in ("volga", "vanna", "charm"))
    caption = (f"G4 regime timeline [HEUR]: |{t.keys[0]}|, |{t.keys[1]}|, |{t.keys[2]}| ({where}, K {float(K):g}, "
               f"sigma {float(sigma):g}) vs sessions to expiry, each normalized to its own max over sessions >= "
               f"{t.floor_sessions:g} (declared floor). Peaks at sessions: {am}. 'Months volga, weeks vanna, last "
               f"sessions charm' narrative supported: {t.narrative_supported} (reported, not asserted; GV-34).")
    units = dict(t.units)
    return GkTimelineData(sessions=t.sessions, keys=t.keys, curves=t.curves, normalized=t.normalized,
                          argmax_sessions=t.argmax_sessions, argmax_index=t.argmax_index, dominant=t.dominant,
                          floor_sessions=t.floor_sessions, mode=t.mode, narrative_supported=t.narrative_supported,
                          measure=t.measure, caption=caption, footer=_FOOTER_G + " ERRATA GV-03, GV-34.",
                          units=units, diagnostics={**dict(t.diagnostics), "session_range": t.session_range})


# --------------------------------------------------------------------------------------------- #
# shadow gamma
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class GkShadowData:
    """Shadow-gamma figure: raw gamma and gamma_shadow (n_x, n_y) of the position, their ratio, the display
    gamma_units pair, the number of cells where the shadow gamma's sign differs from gamma's."""

    x: np.ndarray
    y: np.ndarray
    y_name: str
    gamma: np.ndarray
    gamma_shadow: np.ndarray
    ratio: np.ndarray
    gamma_units: np.ndarray
    gamma_units_shadow: np.ndarray
    sign_flips: int
    beta: float
    beta_label: str
    beta_source: str
    measure: str | None
    measures: Mapping[str, tuple[str, ...]] | None
    caption: str
    footer: str
    units: Mapping[str, str]
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        shape = (np.size(self.x), np.size(self.y))
        for name in ("gamma", "gamma_shadow", "ratio", "gamma_units", "gamma_units_shadow"):
            if np.shape(getattr(self, name)) != shape:
                raise ValueError(f"GkShadowData.{name} must have shape {shape}")
            _set(self, **{name: _ro(getattr(self, name))})
        _set(self, x=_ro(self.x), y=_ro(self.y), sign_flips=int(self.sign_flips), beta=float(self.beta))
        _common(self)


def gk_shadow_data(S_grid=None, K=7500.0, T=0.0, r=0.0, sigma=0.18, q=0.0, right="call", *, spot_vol_beta=-0.8,
                   y_axis="sessions", y_grid=None, quantity=-1000.0, multiplier=100.0) -> GkShadowData:
    """Gamma vs shadow gamma of one option: ``option_surface`` / ``option_shadow_surface`` (raw and display
    gamma_units) on the Helvia mesh by default; beta labels as the shadow surfaces (GR2). [X]"""
    H = _HELVIA
    S = np.linspace(H["S_lo"], H["S_hi"], H["n_S"]) if S_grid is None else S_grid
    if y_grid is None:
        if y_axis != "sessions":
            raise ValueError(f"y_grid is required for y_axis {y_axis!r}")
        y_grid = np.geomspace(H["n_lo"], H["n_hi"], H["n_n"])
    kw = dict(y_axis=y_axis, y_grid=y_grid)
    sh = _surfaces.option_shadow_surface(S, K, T, r, sigma, q, right, spot_vol_beta=spot_vol_beta,
                                         fields=("gamma_shadow",), kind="raw", **kw)["gamma_shadow"]
    shd = _surfaces.option_shadow_surface(S, K, T, r, sigma, q, right, spot_vol_beta=spot_vol_beta,
                                          quantity=quantity, multiplier=multiplier,
                                          fields=("gamma_units_shadow",), **kw)["gamma_units_shadow"]
    g = _surfaces.option_surface(S, K, T, r, sigma, q, right, fields=("gamma",), kind="raw", **kw)["gamma"]
    gd = _surfaces.option_surface(S, K, T, r, sigma, q, right, quantity=quantity, multiplier=multiplier,
                                  fields=("gamma_units",), **kw)["gamma_units"]
    with np.errstate(all="ignore"):
        ratio = sh.values / g.values
    flips = int(np.count_nonzero(np.sign(sh.values) != np.sign(g.values)))
    dg = sh.diagnostics
    labels = tuple(sh.measures["values"])
    caption = (f"Shadow gamma (GV-05) of a {right} K {float(K):g}, sigma {float(sigma):g}, spot-vol beta "
               f"{dg['beta']:g} ({dg['beta_source']}, label {dg['beta_label']}): Gamma_sh = Gamma + 2 (s/S) vanna + "
               f"(s/S)^2 volga over spot x {y_axis}. Ratio Gamma_sh / Gamma in [{np.nanmin(ratio):.4f}, "
               f"{np.nanmax(ratio):.4f}]; {flips} cell(s) where the shadow gamma's sign differs. A Q sensitivity "
               "moved along the declared spot-vol co-movement; surfaces priced sticky strike.")
    units = {"x": g.x_units, "y": g.y_units, "gamma": g.units, "gamma_shadow": sh.units,
             "ratio": "dimensionless Gamma_sh / Gamma", "gamma_units": gd.units, "gamma_units_shadow": shd.units,
             "beta": "absolute vol (decimal) per unit simple return"}
    return GkShadowData(x=g.x, y=g.y, y_name=y_axis, gamma=g.values, gamma_shadow=sh.values, ratio=ratio,
                        gamma_units=gd.values, gamma_units_shadow=shd.values, sign_flips=flips, beta=dg["beta"],
                        beta_label=dg["beta_label"], beta_source=dg["beta_source"], measure=None,
                        measures={"gamma": (g.measure,), "gamma_shadow": labels, "ratio": labels,
                                  "gamma_units": (gd.measure,), "gamma_units_shadow": labels},
                        caption=caption, footer=_FOOTER_G + " ERRATA GV-05, GV-30.", units=units,
                        diagnostics={"rule": dg["rule"], "shadow_note": dg["shadow_note"]})


# --------------------------------------------------------------------------------------------- #
# plotting (matplotlib loaded lazily)
# --------------------------------------------------------------------------------------------- #
def _kit() -> tuple[Any, Any, Any, Any, Any]:
    from .bs1973 import _plot_kit

    return _plot_kit()


def _diverging(PALETTE: Sequence[str], INK: Mapping[str, str]) -> Any:
    from .._util.compat import require_extra

    colors = require_extra("matplotlib.colors")
    return colors.LinearSegmentedColormap.from_list("gk_diverging", [PALETTE[7], INK["neutral"], PALETTE[0]])


def _log_sessions_axis(ax: Any, which: str = "x") -> None:
    from .bs1973 import _plain_ticks

    (ax.set_xscale if which == "x" else ax.set_yscale)("log")
    _plain_ticks(ax, which, [v for v in (0.1, 1, 2, 5, 10, 20, 60, 252)])


def plot_gk_atlas(d, *, fields=None):
    """G1: one small-multiple panel per field (default every ``GK_ATLAS_FIELDS`` entry), one curve per sessions
    panel (categorical slots in fixed order, legend), x = S/K. Returns the Figure."""
    _require_data(d, GkAtlasData, "gk_atlas_data")
    fl = d.fields if fields is None else tuple(fields)
    for f in fl:
        if f not in d.fields:
            raise ValueError(f"fields: {f!r} is not in the atlas ({d.fields})")
    plt, figure, PALETTE, INK, RC = _kit()
    from .bs1973 import _hues

    hues = _hues(PALETTE, d.sessions.size, "sessions panels")
    ncol = 4
    nrow = int(math.ceil(len(fl) / ncol))
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 12.0, 2.3 * nrow, d.caption)
        axes = main.subplots(nrow, ncol, squeeze=False)
        for idx, f in enumerate(fl):
            ax = axes[idx // ncol][idx % ncol]
            for j, n in enumerate(d.sessions):
                ax.plot(d.moneyness, d.values[f][j], color=hues[j], lw=1.4, gid=f"line:{f}:{j}",
                        label=f"{n:g} sessions" if idx == 0 else None)
            ax.axvline(1.0, color=INK["grid"], lw=0.8, zorder=0)
            ax.set_title(_ATLAS_GLYPH.get(f, f), loc="left", fontsize=9)
            ax.tick_params(labelsize=7)
        for idx in range(len(fl), nrow * ncol):
            axes[idx // ncol][idx % ncol].set_visible(False)
        main.legend(loc="upper right", ncol=d.sessions.size, fontsize=8)
        main.supxlabel("S / K", fontsize=9, color=INK["secondary"])
        main.suptitle(f"G1 Greek atlas (badge {d.badge})", x=0.01, ha="left", fontsize=11)
    return fig


def plot_gk_helvia(d):
    """G2: one 3-D surface per key (matplotlib 3-D axes), faces coloured by the hedge-flow sign (blue buy, red
    sell, grey 0; volga by its display sign), a translucent flip plane at ``d.flip_sessions`` (log10 sessions
    axis) and the conventions / U6 notes in the caption. Returns the Figure."""
    _require_data(d, GkHelviaData, "gk_helvia_data")
    plt, figure, PALETTE, INK, RC = _kit()
    cmap = _diverging(PALETTE, INK)
    logy = d.y_name == "sessions"
    yy = np.log10(d.y) if logy else d.y
    X, Y = np.meshgrid(d.x, yy, indexing="ij")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 5.0 * len(d.keys), 5.0, d.caption)
        for i, k in enumerate(d.keys):
            ax = main.add_subplot(1, len(d.keys), i + 1, projection="3d")
            z = d.values[k]
            sign = np.sign(d.flow[k] if d.flow[k] is not None else z)
            face = cmap(np.nan_to_num(0.5 + 0.5 * sign, nan=0.5))
            surf = ax.plot_surface(X, Y, z, facecolors=face, rstride=4, cstride=4, linewidth=0.0,
                                   antialiased=False, shade=True)
            surf.set_gid(f"surface:{k}")
            if d.flip_sessions is not None:
                xs = np.array([d.x[0], d.x[-1]])
                zs = np.array([np.nanmin(z), np.nanmax(z)])
                PX, PZ = np.meshgrid(xs, zs, indexing="ij")
                plane = ax.plot_surface(PX, np.full_like(PX, math.log10(d.flip_sessions)), PZ, color=INK["muted"],
                                        alpha=0.25, linewidth=0.0, shade=False)
                plane.set_gid(f"flip_plane:{k}")
            ax.set_xlabel("spot S", fontsize=8)
            ax.set_ylabel("log10 sessions left" if logy else d.y_name, fontsize=8)
            ax.set_title(k + ("  (flow = -value)" if d.flow[k] is not None else "  (display sign)"), loc="left",
                         fontsize=9)
            ax.tick_params(labelsize=7)
            ax.set_facecolor(INK["surface"])
        main.suptitle("G2 Helvia trio: display values; colour = hedge flow (blue buy / red sell)", x=0.01,
                      ha="left", fontsize=11)
    return fig


def plot_gk_flip_map(d, *, ax=None):
    """G3: heat map of log2 R on spot x sessions (log y), symmetric diverging scale (blue gamma, red vega),
    the R = 1 contour and the flip line. Returns the Figure."""
    _require_data(d, GkFlipMapData, "gk_flip_map_data")
    plt, figure, PALETTE, INK, RC = _kit()
    from .bs1973 import _single_axes

    cmap = _diverging(PALETTE, INK)
    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.6, 5.0, d.caption)
        fin = d.log2R[np.isfinite(d.log2R)]
        lim = float(np.max(np.abs(fin))) if fin.size else 1.0
        mesh = ax.pcolormesh(d.S_grid, d.y_grid, np.ma.masked_invalid(d.log2R), cmap=cmap, vmin=-lim, vmax=lim,
                             shading="nearest")
        mesh.set_gid("mesh:log2R")
        ax.plot(d.S_grid, d.flip_line, color=INK["primary"], lw=1.6, gid="line:flip")
        ax.set_yscale("log")
        ax.set_xlabel("spot S")
        ax.set_ylabel("sessions to expiry")
        cb = fig.colorbar(mesh, ax=ax, shrink=0.85)
        cb.set_label("log2 R  (> 0 gamma dominates, < 0 vega dominates)", fontsize=8)
        ax.set_title(f"G3 vega-vs-gamma map [HEUR], basis {d.basis}", loc="left")
    return fig


def plot_gk_timeline(d, *, ax=None):
    """G4: normalized |volga|, |vanna|, |charm| vs sessions (log x), slots 1-3 in fixed order, argmax markers,
    the declared floor (muted, dashed). Returns the Figure."""
    _require_data(d, GkTimelineData, "gk_timeline_data")
    plt, figure, PALETTE, INK, RC = _kit()
    from .bs1973 import _single_axes

    with plt.rc_context(dict(RC)):
        fig, ax = _single_axes(plt, figure, ax, 7.6, 4.6, d.caption)
        for i, name in enumerate(("volga", "vanna", "charm")):
            ax.plot(d.sessions, d.normalized[name], color=PALETTE[i], lw=2.0, gid=f"line:{name}",
                    label=f"|{d.keys[i]}|")
            k = d.argmax_index[name]
            ax.plot([d.sessions[k]], [1.0], "o", color=PALETTE[i], ms=8, mec=INK["surface"], mew=2.0,
                    gid=f"marker:{name}")
        ax.axvline(d.floor_sessions, color=INK["muted"], lw=1.0, ls=(0, (4, 3)), gid="line:floor")
        _log_sessions_axis(ax, "x")
        ax.set_xlim(float(d.sessions[0]), float(d.sessions[-1]))
        ax.set_ylim(0.0, 1.08)
        ax.invert_xaxis()
        ax.set_xlabel("sessions to expiry (time runs left to right)")
        ax.set_ylabel("|display| / own max (sessions >= floor)")
        ax.set_title(f"G4 regime timeline [HEUR]; narrative supported: {d.narrative_supported}", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_gk_shadow(d, *, columns=None):
    """Shadow gamma: left, gamma_units and gamma_units_shadow vs spot at a few y columns (slots in fixed order,
    shadow dashed); right, heat map of Gamma_sh / Gamma (diverging around 1 on a log2 scale). Returns the
    Figure."""
    _require_data(d, GkShadowData, "gk_shadow_data")
    plt, figure, PALETTE, INK, RC = _kit()
    cmap = _diverging(PALETTE, INK)
    if columns is None:
        columns = sorted({0, d.y.size // 3, 2 * d.y.size // 3, d.y.size - 1})
    cols = [int(c) for c in columns]
    if not cols or len(cols) > 4 or any(c < 0 or c >= d.y.size for c in cols):
        raise ValueError(f"columns must be 1-4 indices into d.y, got {_short(columns)}")
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 12.0, 4.6, d.caption)
        a1, a2 = main.subplots(1, 2)
        for i, c in enumerate(cols):
            a1.plot(d.x, d.gamma_units[:, c], color=PALETTE[i], lw=1.4, gid=f"line:gamma:{c}",
                    label=f"{d.y_name} {d.y[c]:.3g}")
            a1.plot(d.x, d.gamma_units_shadow[:, c], color=PALETTE[i], lw=1.4, ls=(0, (4, 2)),
                    gid=f"line:gamma_shadow:{c}")
        a1.axhline(0.0, color=INK["baseline"], lw=0.8)
        a1.set_xlabel("spot S")
        a1.set_ylabel("gamma_units (solid) / shadow (dashed)")
        a1.legend(loc="best")
        a1.set_title("position gamma vs shadow gamma", loc="left")
        with np.errstate(all="ignore"):
            lr = np.log2(d.ratio)
        fin = lr[np.isfinite(lr)]
        lim = float(np.max(np.abs(fin))) if fin.size else 1.0
        mesh = a2.pcolormesh(d.x, d.y, np.ma.masked_invalid(lr.T), cmap=cmap, vmin=-lim, vmax=lim,
                             shading="nearest")
        mesh.set_gid("mesh:ratio")
        if d.y_name == "sessions":
            a2.set_yscale("log")
        a2.set_xlabel("spot S")
        a2.set_ylabel(d.y_name)
        cb = fig.colorbar(mesh, ax=a2, shrink=0.85)
        cb.set_label("log2(Gamma_sh / Gamma)", fontsize=8)
        a2.set_title(f"ratio, beta {d.beta:g} ({d.beta_source})", loc="left")
    return fig
