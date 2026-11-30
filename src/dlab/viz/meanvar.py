"""Markowitz (1952) figures: the attainable cloud (Fig. 1), the three-security geometry (Figs. 2 / 3), the
efficient frontier with its corners (Fig. 6), the equal-variance segment (Fig. 7) and the corner table.

Purpose
    Qualitative reproductions of the paper's schematic figures (catalog MK.C13; Phase 8 contract §4.1, FG1) as
    pure-numpy plot data with a caption that names every input, measure label and units, plus lazy ``plot_mv_*``
    functions. Every plotted number is computed by the ``dlab.meanvar`` function it illustrates
    (``frontier.efficient_frontier``, ``geometry.three_asset``, ``analytic.unconstrained_frontier``,
    ``portfolio.segment_variance``); nothing is typed in by hand. The paper prints no numbers (spec §4): the
    inputs are synthetic and the figures are schematic, validated structurally (parallel isomeans, ellipses
    centred at X̄, a straight critical line, a monotone path, a convex frontier). ``notebooks/markowitz1952.py``
    builds the five figures and prints the corner table.

API (prefix ``mv_`` / ``Mv``; frozen, eq=False data objects; outside R1)
    mv_cloud_data(inputs, *, n_draws=4000, n_points=40, seed=DEFAULT_SEED, method=None) -> MvCloudData
        Fig. 1: (E, V) of flat-Dirichlet long-only portfolios (seed recorded, R3) and the efficient frontier.
    mv_geometry_data(inputs, *, n_isomeans=7, n_levels=6, grid_n=161) -> MvGeometryData
        Figs. 2 / 3: triangle, isomean lines, isovariance contour grid, critical line through X̄, efficient path.
    mv_frontier_data(inputs, *, n_points=50, method=None, n_parabola=101) -> MvFrontierData
        Fig. 6: the long-only frontier, its corners, the analytic parabola on the interior (full-support) stretch
        and the unconstrained frontier (post-1952 extension) for comparison.
    mv_segment_data(inputs, x, y, *, n=101, grid_n=121) -> MvSegmentData
        Fig. 7: V(λx + (1 − λ)y) and, for N = 3, the segment on the isovariance map.
    mv_corner_table_data(frontier) -> MvCornerTableData;  mv_corner_table_text(d) -> str
    plot_mv_cloud(d), plot_mv_geometry(d), plot_mv_frontier(d), plot_mv_segment(d): matplotlib through
        ``require_extra`` inside each call; save with ``dlab.viz.attribution.save_figure``.

Equations
    E = μ'x, V = x'Σx (P2, P3); footnote 8 V(X₁, X₂) = X'HX + 2b'X + σ₃₃; isomean E₀: X₂ = (E₀ − μ₃)/g₂ − (g₁/g₂)X₁;
    critical line X̄ + tH⁻¹g; unconstrained frontier V(E) = (AE² − 2BE + C)/D; footnote 12 V(λ) =
    V(λx + (1 − λ)y). See ``dlab.meanvar`` for the derivations and ERRATA.

Units
    E decimal per input period, V decimal² per period, weights / X fractions, λ dimensionless; every data object
    has a ``units`` entry for each numeric field. Display formatting happens only in the plot functions.

Measures
    Every data object carries the inputs' label ("P" or "P-forecast:<model>").

Sources: SPEC_markowitz_1952 §4 (Figs. 1, 2, 3, 6, 7), §3.4, §3.5; catalog MK.C13; Phase 8 contract §0.3 FG1, FG2,
§4.1, §4.2 MV-G24; ERRATA MK-03, MK-05, MK-07, MK-12, MK-15, MK-20, MK-21, MK-25.

Limitations
    Figs. 4 / 5 (four-asset tetrahedron, paraboloid) are Deferred (MK.C13 optional). The figures are schematic
    reproductions on synthetic inputs, not replications of printed numbers. Light theme only (``viz._style``).
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from .._util.rng import DEFAULT_SEED, make_rng
from .bs1973 import EMPTY, _count, _plot_kit, _require_data, _seal

__all__ = [
    "MvCloudData", "mv_cloud_data", "plot_mv_cloud",
    "MvGeometryData", "mv_geometry_data", "plot_mv_geometry",
    "MvFrontierData", "mv_frontier_data", "plot_mv_frontier",
    "MvSegmentData", "mv_segment_data", "plot_mv_segment",
    "MvCornerTableData", "mv_corner_table_data", "mv_corner_table_text",
]

_E = "decimal expected return per input period"
_V = "decimal^2 variance per input period"
_W = "fraction of wealth"
_SRC = "Sources: Markowitz (1952); SPEC_markowitz_1952 §4; dlab.meanvar."
_SCHEMATIC = "Schematic reproduction on synthetic inputs (the paper prints no numbers)."


def _inputs(inputs: Any):
    from ..meanvar.types import MeanVarInputs

    if not isinstance(inputs, MeanVarInputs):
        raise ValueError(f"inputs must be a dlab.meanvar MeanVarInputs, got {type(inputs).__name__}")
    return inputs


def _auto_method(inputs: Any, method: Any) -> str:
    if method is None:
        return "active_set" if inputs.n <= 12 else "slsqp"
    return method


def _seq(xs, fmt=".4g") -> str:
    return ", ".join(format(float(v), fmt) for v in np.ravel(xs))


def _moments_text(inp: Any) -> str:
    sd = np.sqrt(np.diag(inp.sigma))
    return (f"assets {', '.join(inp.assets)}; mu ({_seq(inp.mu)}); sd ({_seq(sd)}); "
            f"measure {inp.measure}" + (f"; periodicity {inp.periodicity}" if inp.periodicity else ""))


# --------------------------------------------------------------------------------------------- #
# Fig. 1: attainable cloud and the efficient frontier
# --------------------------------------------------------------------------------------------- #
_CLOUD_UNITS: Mapping[str, str] = MappingProxyType({
    "cloud_E": f"{_E}: flat-Dirichlet long-only portfolios", "cloud_V": f"{_V}: same portfolios",
    "frontier_E": f"{_E}: efficient frontier points", "frontier_V": f"{_V}: efficient frontier points",
    "corners_E": f"{_E}: corner portfolios", "corners_V": f"{_V}: corner portfolios",
    "gmv_E": f"{_E}: long-only GMV", "gmv_V": f"{_V}: long-only GMV",
    "asset_E": f"{_E}: single assets", "asset_V": f"{_V}: single assets", "n_draws": "count",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MvCloudData:
    """Fig. 1 data: the attainable (E, V) cloud and the efficient boundary. Read-only arrays; ``measure``."""

    cloud_E: np.ndarray
    cloud_V: np.ndarray
    frontier_E: np.ndarray
    frontier_V: np.ndarray
    corners_E: np.ndarray
    corners_V: np.ndarray
    gmv_E: float
    gmv_V: float
    asset_E: np.ndarray
    asset_V: np.ndarray
    assets: tuple[str, ...]
    n_draws: int
    method: str
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _CLOUD_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("cloud_E", "cloud_V", "frontier_E", "frontier_V", "corners_E", "corners_V", "asset_E",
                     "asset_V"), ("gmv_E", "gmv_V"), ints=("n_draws",))


def mv_cloud_data(inputs, *, n_draws=4000, n_points=40, seed=DEFAULT_SEED, method=None) -> MvCloudData:
    """Fig. 1: ``n_draws`` flat-Dirichlet long-only portfolios (R3: ``seed`` recorded in diagnostics; a
    Generator is recorded as "generator") and the efficient frontier (``method`` None → "active_set" for
    N ≤ 12, else "slsqp")."""
    from ..meanvar.frontier import efficient_frontier

    inp = _inputs(inputs)
    nd = _count(n_draws, "n_draws", 1)
    gen, info = make_rng(seed)
    X = gen.dirichlet(np.ones(inp.n), size=nd)
    S = np.asarray(inp.sigma)
    cE = X @ np.asarray(inp.mu)
    cV = np.einsum("ij,jk,ik->i", X, S, X)
    m = _auto_method(inp, method)
    fr = efficient_frontier(inp, n_points=n_points, method=m)
    caption = (f"Fig. 1 (Markowitz 1952, p. 82): attainable (E, V) of {nd} flat-Dirichlet long-only portfolios "
               f"(seed {info['seed']}) and the efficient boundary (long-only frontier, {m}; corners marked). "
               f"{_moments_text(inp)}. {_SCHEMATIC} {_SRC}")
    return MvCloudData(cloud_E=cE, cloud_V=cV, frontier_E=fr.E, frontier_V=fr.V, corners_E=fr.corners_E,
                       corners_V=fr.corners_V, gmv_E=fr.gmv.E, gmv_V=fr.gmv.V, asset_E=inp.mu,
                       asset_V=np.diag(S), assets=inp.assets, n_draws=nd, method=m, caption=caption,
                       measure=inp.measure, diagnostics={**info, "frontier_statuses": fr.statuses})


# --------------------------------------------------------------------------------------------- #
# Figs. 2 / 3: three-security geometry
# --------------------------------------------------------------------------------------------- #
_GEO_UNITS: Mapping[str, str] = MappingProxyType({
    "triangle": f"{_W}: (X1, X2) vertices of the attainable triangle (closed polygon)",
    "X1": f"{_W}: grid of X1", "X2": f"{_W}: grid of X2",
    "V_grid": f"{_V}: footnote-8 V(X1, X2) (row = X2, column = X1)",
    "levels": f"{_V}: isovariance contour levels",
    "isomean_E": f"{_E}: isomean levels", "isomean_X1": f"{_W}: isomean segment X1 ends (row = level)",
    "isomean_X2": f"{_W}: isomean segment X2 ends (row = level)",
    "critical_X": f"{_W}: critical-line segment ends (X1, X2) in the plot box",
    "x_bar": f"{_W}: (X1, X2) of X-bar", "x3_bar": _W, "path_X": f"{_W}: efficient path vertices (X1, X2)",
    "path_E": f"{_E}: efficient path vertices", "gmv_X": f"{_W}: long-only GMV (X1, X2)",
    "isomean_slope": "dimensionless dX2/dX1", "critical_direction": "fraction of wealth per unit (H^-1 g)",
    "eig_2H": f"{_V}: eigenvalues of 2H", "inside": "flag: X-bar inside the attainable triangle",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MvGeometryData:
    """Figs. 2 / 3 data in the (X₁, X₂) plane (X₃ = 1 − X₁ − X₂). Read-only arrays; ``measure``."""

    triangle: np.ndarray
    X1: np.ndarray
    X2: np.ndarray
    V_grid: np.ndarray
    levels: np.ndarray
    isomean_E: np.ndarray
    isomean_X1: np.ndarray
    isomean_X2: np.ndarray
    critical_X: np.ndarray
    x_bar: np.ndarray
    x3_bar: float
    path_X: np.ndarray
    path_E: np.ndarray
    gmv_X: np.ndarray
    isomean_slope: float
    critical_direction: np.ndarray
    eig_2H: np.ndarray
    inside: bool
    regime: str
    assets: tuple[str, ...]
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _GEO_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("triangle", "X1", "X2", "V_grid", "levels", "isomean_E", "isomean_X1", "isomean_X2",
                     "critical_X", "x_bar", "path_X", "path_E", "gmv_X", "critical_direction", "eig_2H"),
              ("x3_bar", "isomean_slope"))
        object.__setattr__(self, "inside", bool(self.inside))


def _clip_line(p0: np.ndarray, d: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """The two ends of the line p0 + t d inside the square [lo, hi]² (NaN when it misses the box)."""
    tmin, tmax = -math.inf, math.inf
    for k in range(2):
        if d[k] == 0.0:
            if not lo <= p0[k] <= hi:
                return np.full((2, 2), np.nan)
            continue
        t1, t2 = (lo - p0[k]) / d[k], (hi - p0[k]) / d[k]
        tmin, tmax = max(tmin, min(t1, t2)), min(tmax, max(t1, t2))
    if tmin > tmax:
        return np.full((2, 2), np.nan)
    return np.array([p0 + tmin * d, p0 + tmax * d])


def mv_geometry_data(inputs, *, n_isomeans=7, n_levels=6, grid_n=161) -> MvGeometryData:
    """Figs. 2 / 3 (``geometry.three_asset``; N = 3): the triangle, ``n_isomeans`` isomean lines evenly spaced
    in E over [min μ, max μ], the footnote-8 V on a ``grid_n`` × ``grid_n`` grid over a box holding the triangle
    and X̄, ``n_levels`` isovariance levels above V(X̄), the critical line through X̄ and the efficient path."""
    from ..meanvar.geometry import three_asset

    inp = _inputs(inputs)
    geo = three_asset(inp)
    ni = _count(n_isomeans, "n_isomeans", 2)
    nl = _count(n_levels, "n_levels", 1)
    gn = _count(grid_n, "grid_n", 11)
    mu = np.asarray(inp.mu)
    lo = min(-0.1, float(geo.x_bar.min()) - 0.15)
    hi = max(1.1, float(geo.x_bar.max()) + 0.15)
    X1 = np.linspace(lo, hi, gn)
    X2 = np.linspace(lo, hi, gn)
    G1, G2 = np.meshgrid(X1, X2, indexing="xy")
    V = geo.variance_at(G1, G2)
    v_top = float(np.max(np.diag(inp.sigma)))
    levels = geo.V_bar + (v_top - geo.V_bar) * np.linspace(1.0 / nl, 1.0, nl) ** 2
    iso_E = np.linspace(float(mu.min()), float(mu.max()), ni)
    g = np.array([mu[0] - mu[2], mu[1] - mu[2]])
    ends1, ends2 = [], []
    for e in iso_E:
        if g[1] != 0.0:
            p0 = np.array([0.0, (e - mu[2]) / g[1]])
            d = np.array([1.0, -g[0] / g[1]])
        elif g[0] != 0.0:
            p0 = np.array([(e - mu[2]) / g[0], 0.0])
            d = np.array([0.0, 1.0])
        else:
            p0, d = np.array([np.nan, np.nan]), np.array([1.0, 0.0])
        seg = _clip_line(p0, d, lo, hi) if np.all(np.isfinite(p0)) else np.full((2, 2), np.nan)
        ends1.append(seg[:, 0])
        ends2.append(seg[:, 1])
    crit = _clip_line(geo.x_bar, geo.critical_direction, lo, hi)
    tri = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 0.0]])
    fig = "Fig. 2 (p. 85; X-bar inside)" if geo.inside else "Fig. 3 (p. 86; X-bar outside)"
    caption = (f"{fig}: three-security geometry in the (X1, X2) plane, X3 = 1 - X1 - X2. Dashed: isomean lines "
               f"(slope {geo.isomean_slope:.4g}); contours: isovariance ellipses centred at X-bar = "
               f"({geo.x_bar[0]:.4f}, {geo.x_bar[1]:.4f}), X3 {geo.x3_bar:.4f}; line: the critical line l "
               f"through X-bar; thick: the long-only efficient path (supports "
               f"{' -> '.join('{' + ','.join(str(i + 1) for i in s) + '}' for s in geo.path_supports)}). "
               f"{_moments_text(inp)}. {_SCHEMATIC} {_SRC}")
    return MvGeometryData(triangle=tri, X1=X1, X2=X2, V_grid=V, levels=levels, isomean_E=iso_E,
                          isomean_X1=np.array(ends1), isomean_X2=np.array(ends2), critical_X=crit,
                          x_bar=geo.x_bar, x3_bar=geo.x3_bar, path_X=np.asarray(geo.path_x)[:, :2],
                          path_E=geo.path_E, gmv_X=np.asarray(geo.gmv_x)[:2], isomean_slope=geo.isomean_slope,
                          critical_direction=geo.critical_direction, eig_2H=geo.eig_2H, inside=geo.inside,
                          regime=geo.regime, assets=inp.assets, caption=caption, measure=inp.measure,
                          diagnostics={"path_supports": geo.path_supports, "box": (lo, hi),
                                       "isomean_form": geo.diagnostics.get("isomean_form")})


# --------------------------------------------------------------------------------------------- #
# Fig. 6: efficient frontier, corners and the analytic parabola on the interior stretch
# --------------------------------------------------------------------------------------------- #
_FRONT_UNITS: Mapping[str, str] = MappingProxyType({
    "E": f"{_E}: frontier points", "V": f"{_V}: frontier points",
    "corners_E": f"{_E}: corner portfolios", "corners_V": f"{_V}: corner portfolios",
    "parabola_E": f"{_E}: interior (full-support) stretch", "parabola_V": f"{_V}: analytic V(E) on that stretch",
    "unconstrained_E": f"{_E}: unconstrained frontier grid [X post-1952]",
    "unconstrained_V": f"{_V}: unconstrained frontier V(E) [X post-1952]",
    "asset_E": f"{_E}: single assets", "asset_V": f"{_V}: single assets",
    "gmv_E": f"{_E}: long-only GMV", "gmv_V": f"{_V}: long-only GMV",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MvFrontierData:
    """Fig. 6 data: the long-only frontier with corners, the analytic parabola on the interior stretch (empty
    when no stretch has full support or Σ is ill-conditioned) and the unconstrained frontier."""

    E: np.ndarray
    V: np.ndarray
    statuses: tuple[str, ...]
    corners_E: np.ndarray
    corners_V: np.ndarray
    corner_supports: tuple[tuple[int, ...], ...]
    parabola_E: np.ndarray
    parabola_V: np.ndarray
    unconstrained_E: np.ndarray
    unconstrained_V: np.ndarray
    asset_E: np.ndarray
    asset_V: np.ndarray
    gmv_E: float
    gmv_V: float
    assets: tuple[str, ...]
    method: str
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _FRONT_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("E", "V", "corners_E", "corners_V", "parabola_E", "parabola_V", "unconstrained_E",
                     "unconstrained_V", "asset_E", "asset_V"), ("gmv_E", "gmv_V"))
        object.__setattr__(self, "statuses", tuple(self.statuses))
        object.__setattr__(self, "corner_supports", tuple(tuple(int(i) for i in s) for s in self.corner_supports))


def mv_frontier_data(inputs, *, n_points=50, method=None, n_parabola=101) -> MvFrontierData:
    """Fig. 6: ``frontier.efficient_frontier`` (``method`` None → "active_set" for N ≤ 12, else "slsqp"); the
    analytic parabola (``analytic.unconstrained_frontier``) on the stretch whose support is every asset; the
    unconstrained frontier over [min μ, max μ] for comparison (labelled post-1952 extension)."""
    from ..meanvar.analytic import unconstrained_frontier
    from ..meanvar.frontier import efficient_frontier

    inp = _inputs(inputs)
    npb = _count(n_parabola, "n_parabola", 2)
    m = _auto_method(inp, method)
    fr = efficient_frontier(inp, n_points=n_points, method=m)
    full = tuple(range(inp.n))
    pE = pV = uE = uV = np.zeros(0)
    note = None
    try:
        af = unconstrained_frontier(inp)
    except ValueError as exc:
        af = None
        note = f"no analytic overlay: {exc}"
    if af is not None:
        mu = np.asarray(inp.mu)
        uE = np.linspace(float(mu.min()), float(mu.max()), npb)
        uV = np.asarray(af.variance(uE))
        if fr.corner_supports and fr.corner_supports[0] == full:
            pE = np.linspace(fr.corners_E[0], fr.corners_E[1], npb)
            pV = np.asarray(af.variance(pE))
        else:
            note = "no full-support stretch: the long-only GMV is on the boundary"
    sup_txt = " -> ".join("{" + ",".join(inp.assets[i] for i in s) + "}" for s in fr.corner_supports)
    caption = (f"Fig. 6 (p. 88): the long-only efficient frontier V(E) ({m}, {len(fr.points)} points), "
               f"connected parabola segments meeting at the corner portfolios (supports {sup_txt}); dashed: the "
               f"analytic parabola (AE^2 - 2BE + C)/D on the interior full-support stretch; dotted: the "
               f"unconstrained (short sales allowed) frontier, a post-1952 extension. {_moments_text(inp)}. "
               f"{_SCHEMATIC} {_SRC}")
    return MvFrontierData(E=fr.E, V=fr.V, statuses=fr.statuses, corners_E=fr.corners_E, corners_V=fr.corners_V,
                          corner_supports=fr.corner_supports, parabola_E=pE, parabola_V=pV, unconstrained_E=uE,
                          unconstrained_V=uV, asset_E=inp.mu, asset_V=np.diag(inp.sigma), gmv_E=fr.gmv.E,
                          gmv_V=fr.gmv.V, assets=inp.assets, method=m, caption=caption, measure=inp.measure,
                          diagnostics={"note": note, "corners_complete": fr.diagnostics.get("corners_complete",
                                                                                            True)})


# --------------------------------------------------------------------------------------------- #
# Fig. 7: equal-variance segment (footnote 12)
# --------------------------------------------------------------------------------------------- #
_SEG_UNITS: Mapping[str, str] = MappingProxyType({
    "lam": "dimensionless weight on x", "V": f"{_V}: V(lam x + (1 - lam) y)", "x": _W, "y": _W,
    "V_x": _V, "V_y": _V, "rho": "dimensionless correlation of the two portfolio returns",
    "X1": f"{_W}: grid of X1 (N = 3 only)", "X2": f"{_W}: grid of X2 (N = 3 only)",
    "V_grid": f"{_V}: footnote-8 V(X1, X2) (N = 3 only)", "segment_X": f"{_W}: (X1, X2) along the segment",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MvSegmentData:
    """Fig. 7 data: V along the segment between two portfolios (footnote 12) and, for N = 3, the segment on the
    isovariance map (``X1``, ``X2``, ``V_grid``, ``segment_X``; empty arrays otherwise)."""

    lam: np.ndarray
    V: np.ndarray
    x: np.ndarray
    y: np.ndarray
    V_x: float
    V_y: float
    rho: float
    X1: np.ndarray
    X2: np.ndarray
    V_grid: np.ndarray
    segment_X: np.ndarray
    assets: tuple[str, ...]
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _SEG_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("lam", "V", "x", "y", "X1", "X2", "V_grid", "segment_X"), ("V_x", "V_y", "rho"))


def mv_segment_data(inputs, x, y, *, n=101, grid_n=121) -> MvSegmentData:
    """Fig. 7: V(λx + (1 − λ)y) on ``n`` values of λ ∈ [0, 1] (``portfolio.segment_variance``), the two end
    variances and ρ = x'Σy/√(V_x V_y) (NaN when an end is riskless). For N = 3 the footnote-8 map on a
    ``grid_n`` grid and the segment in the (X₁, X₂) plane are included."""
    from ..meanvar.portfolio import segment_variance

    inp = _inputs(inputs)
    nn = _count(n, "n", 2)
    gn = _count(grid_n, "grid_n", 11)
    lam = np.linspace(0.0, 1.0, nn)
    V = segment_variance(x, y, inp, lam)
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    S = np.asarray(inp.sigma)
    vx, vy, cxy = float(xa @ S @ xa), float(ya @ S @ ya), float(xa @ S @ ya)
    rho = cxy / math.sqrt(vx * vy) if vx > 0.0 and vy > 0.0 else math.nan
    X1 = X2 = np.zeros(0)
    Vg = np.zeros((0, 0))
    seg = np.zeros((0, 2))
    if inp.n == 3:
        P = lam[:, None] * xa + (1.0 - lam[:, None]) * ya
        seg = P[:, :2]
        lo = min(-0.05, float(seg.min()) - 0.1)
        hi = max(1.05, float(seg.max()) + 0.1)
        X1 = np.linspace(lo, hi, gn)
        X2 = np.linspace(lo, hi, gn)
        G1, G2 = np.meshgrid(X1, X2, indexing="xy")
        G3 = 1.0 - G1 - G2
        W = np.stack([G1, G2, G3], axis=-1)
        Vg = np.einsum("...i,ij,...j->...", W, S, W)
    caption = (f"Fig. 7 (p. 90; footnote 12): V(lam x + (1 - lam) y) between two portfolios with V_x "
               f"{vx:.5g}, V_y {vy:.5g}, rho {rho:.4g}; for equal V the segment cuts inside the isovariance "
               f"ellipse and V(lam) = V[1 - 2 lam (1 - lam)(1 - rho)] <= V, with equality iff rho = +1 (ERRATA "
               f"MK-05, MK-15). {_moments_text(inp)}. {_SCHEMATIC} {_SRC}")
    return MvSegmentData(lam=lam, V=V, x=xa, y=ya, V_x=vx, V_y=vy, rho=rho, X1=X1, X2=X2, V_grid=Vg,
                         segment_X=seg, assets=inp.assets, caption=caption, measure=inp.measure)


# --------------------------------------------------------------------------------------------- #
# corner table
# --------------------------------------------------------------------------------------------- #
_TABLE_UNITS: Mapping[str, str] = MappingProxyType({
    "E": f"{_E}: corner portfolios", "V": f"{_V}: corner portfolios",
    "sd": "decimal standard deviation per sqrt(input period)", "weights": f"{_W}: row = corner",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class MvCornerTableData:
    """Corner portfolios of a frontier: E, V, sd (k,), weights (k, N), the stretch supports (k − 1, as asset
    names), assets, method."""

    E: np.ndarray
    V: np.ndarray
    sd: np.ndarray
    weights: np.ndarray
    stretches: tuple[tuple[str, ...], ...]
    assets: tuple[str, ...]
    method: str
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _TABLE_UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("E", "V", "sd", "weights"), ())


def mv_corner_table_data(frontier) -> MvCornerTableData:
    """The corner table of a ``FrontierResult`` (``frontier.efficient_frontier`` or ``solvers.exact_frontier``)."""
    from ..meanvar.types import FrontierResult

    if not isinstance(frontier, FrontierResult):
        raise ValueError(f"frontier must be a dlab.meanvar FrontierResult, got {type(frontier).__name__}")
    V = np.asarray(frontier.corners_V)
    names = frontier.assets
    stretches = tuple(tuple(names[i] for i in s) for s in frontier.corner_supports)
    caption = (f"Corner portfolios of the long-only frontier ({frontier.method}): E_GMV to max mu; the support "
               f"changes at each interior corner. {_SRC}")
    return MvCornerTableData(E=frontier.corners_E, V=V, sd=np.sqrt(np.maximum(V, 0.0)),
                             weights=frontier.corners_x, stretches=stretches, assets=names,
                             method=frontier.method, caption=caption, measure=frontier.measure)


def mv_corner_table_text(d) -> str:
    """A fixed-width text rendering of ``MvCornerTableData`` (one row per corner, then the stretch supports)."""
    _require_data(d, MvCornerTableData, "mv_corner_table_data")
    head = f"{'corner':>6} {'E':>10} {'V':>12} {'sd':>9}  " + " ".join(f"{a:>8}" for a in d.assets)
    lines = [head, "-" * len(head)]
    for k in range(d.E.size):
        w = " ".join(f"{v:8.4f}" for v in d.weights[k])
        lines.append(f"{k:>6d} {d.E[k]:10.6f} {d.V[k]:12.8f} {d.sd[k]:9.6f}  {w}")
    for k, s in enumerate(d.stretches):
        lines.append(f"stretch {k} -> {k + 1}: support {{{', '.join(s)}}}")
    lines.append(f"measure {d.measure}; method {d.method}")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------------- #
# plots (matplotlib through require_extra inside each function; never at import time)
# --------------------------------------------------------------------------------------------- #
def plot_mv_cloud(d):
    """Draw Fig. 1: the attainable cloud (muted dots), the efficient frontier (slot 1) with corners, the GMV
    and the single assets (labelled). E on the horizontal axis, V on the vertical. Returns the Figure."""
    _require_data(d, MvCloudData, "mv_cloud_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.8, d.caption)
        ax = main.add_subplot()
        ax.scatter(d.cloud_E, d.cloud_V, s=3, color=INK["muted"], alpha=0.35, linewidths=0,
                   label="attainable (random long-only)")
        ax.plot(d.frontier_E, d.frontier_V, color=PALETTE[0], lw=2.2, label="efficient frontier")
        ax.plot(d.corners_E, d.corners_V, "o", color=PALETTE[0], ms=5, label="corner portfolios")
        ax.plot([d.gmv_E], [d.gmv_V], "D", color=PALETTE[1], ms=6, label="long-only GMV")
        ax.plot(d.asset_E, d.asset_V, "s", color=INK["secondary"], ms=5)
        for e, v, a in zip(d.asset_E, d.asset_V, d.assets):
            ax.annotate(a, (e, v), xytext=(4, 3), textcoords="offset points", color=INK["secondary"])
        ax.set_xlabel("E (expected return per period)")
        ax.set_ylabel("V (variance per period)")
        ax.set_title("Attainable E-V combinations and the efficient boundary", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_mv_geometry(d):
    """Draw Figs. 2 / 3: triangle, isovariance contours, dashed isomeans, the critical line through X̄ and the
    efficient path with its corners. Equal axes. Returns the Figure."""
    _require_data(d, MvGeometryData, "mv_geometry_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 6.6, 6.0, d.caption)
        ax = main.add_subplot()
        ax.contour(d.X1, d.X2, d.V_grid, levels=np.sort(d.levels), colors=[PALETTE[2]], linewidths=0.9)
        ax.plot(d.triangle[:, 0], d.triangle[:, 1], color=INK["secondary"], lw=1.2)
        for k in range(d.isomean_E.size):
            ax.plot(d.isomean_X1[k], d.isomean_X2[k], ls="--", color=INK["muted"], lw=0.8,
                    label="isomean lines" if k == 0 else None)
        ax.plot(d.critical_X[:, 0], d.critical_X[:, 1], color=PALETTE[6], lw=1.2, label="critical line l")
        ax.plot(d.path_X[:, 0], d.path_X[:, 1], color=PALETTE[0], lw=3.0, label="efficient path")
        ax.plot(d.path_X[:, 0], d.path_X[:, 1], "o", color=PALETTE[0], ms=5)
        ax.plot([d.x_bar[0]], [d.x_bar[1]], "x", color=PALETTE[7], ms=8, mew=2, label="X-bar")
        for (px, py), name in zip(((1.0, 0.0), (0.0, 1.0), (0.0, 0.0)), d.assets):
            ax.annotate(name, (px, py), xytext=(5, 5), textcoords="offset points", color=INK["primary"])
        lo, hi = d.diagnostics["box"]
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")
        ax.set_xlabel(f"X1 (weight of {d.assets[0]})")
        ax.set_ylabel(f"X2 (weight of {d.assets[1]})")
        ax.set_title(f"Three-security geometry: X-bar {d.regime} the attainable triangle", loc="left")
        ax.legend(loc="upper right")
    return fig


def plot_mv_frontier(d):
    """Draw Fig. 6: the long-only frontier (slot 1) with corners, the analytic parabola on the interior stretch
    (dashed, slot 2), the unconstrained frontier (dotted, muted) and the single assets. Returns the Figure."""
    _require_data(d, MvFrontierData, "mv_frontier_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        fig, main = figure(plt, 7.2, 4.8, d.caption)
        ax = main.add_subplot()
        if d.unconstrained_E.size:
            ax.plot(d.unconstrained_E, d.unconstrained_V, ls=":", color=INK["muted"], lw=1.2,
                    label="unconstrained frontier (extension)")
        ax.plot(d.E, d.V, color=PALETTE[0], lw=2.4, label="long-only efficient frontier")
        if d.parabola_E.size:
            ax.plot(d.parabola_E, d.parabola_V, ls="--", color=PALETTE[1], lw=1.6,
                    label="analytic parabola (interior stretch)")
        ax.plot(d.corners_E, d.corners_V, "o", color=PALETTE[0], ms=6, label="corner portfolios")
        ax.plot(d.asset_E, d.asset_V, "s", color=INK["secondary"], ms=5)
        for e, v, a in zip(d.asset_E, d.asset_V, d.assets):
            ax.annotate(a, (e, v), xytext=(4, 3), textcoords="offset points", color=INK["secondary"])
        ax.set_xlabel("E (expected return per period)")
        ax.set_ylabel("V (variance per period)")
        ax.set_title("Efficient frontier: connected parabola segments", loc="left")
        ax.legend(loc="upper left")
    return fig


def plot_mv_segment(d):
    """Draw Fig. 7: V(λ) along the segment with the end variances (left) and, for N = 3, the segment on the
    isovariance map with the contour through x (right). Returns the Figure."""
    _require_data(d, MvSegmentData, "mv_segment_data")
    plt, figure, PALETTE, INK, RC = _plot_kit()
    with plt.rc_context(dict(RC)):
        two = d.V_grid.size > 0
        fig, main = figure(plt, 9.6 if two else 6.0, 4.4, d.caption)
        axes = main.subplots(1, 2) if two else [main.add_subplot()]
        ax = axes[0]
        ax.plot(d.lam, d.V, color=PALETTE[0], lw=2.2, label="V(lam x + (1 - lam) y)")
        ax.axhline(d.V_x, color=INK["muted"], ls="--", lw=1.0, label="V at the ends")
        ax.axhline(d.V_y, color=INK["muted"], ls="--", lw=1.0)
        ax.set_xlabel("lam (weight on x)")
        ax.set_ylabel("V (variance per period)")
        ax.set_title(f"Combining two portfolios (rho {d.rho:.3g})", loc="left")
        ax.legend(loc="center")
        if two:
            ax2 = axes[1]
            lv = sorted({d.V_x, d.V_y})
            if len(lv) == 1 or lv[1] - lv[0] <= 1e-12 * lv[1]:
                lv = [lv[0]]
            ax2.contour(d.X1, d.X2, d.V_grid, levels=lv, colors=[PALETTE[2]], linewidths=1.2)
            ax2.plot([0, 1, 0, 0], [0, 0, 1, 0], color=INK["secondary"], lw=1.0)
            ax2.plot(d.segment_X[:, 0], d.segment_X[:, 1], color=PALETTE[0], lw=2.2, label="segment x -> y")
            ax2.plot(d.segment_X[[0, -1], 0], d.segment_X[[0, -1], 1], "o", color=PALETTE[0], ms=5)
            ax2.set_aspect("equal")
            ax2.set_xlabel("X1")
            ax2.set_ylabel("X2")
            ax2.set_title("The segment cuts inside the isovariance curve", loc="left")
            ax2.legend(loc="upper right")
    return fig
