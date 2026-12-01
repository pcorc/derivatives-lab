"""3-D implied-vol surface (M03 chart 9; prefix ``gl_`` / ``Gl``).

``gl_surface_3d_data`` builds an arbitrage-checked surface with ``dlab.vol.surface.build_surface`` on the same
synthetic Black-Scholes chain as ``dlab.viz.explore.xp_surface_data`` (``dlab.data.synthetic.bs_chain``, spot 100,
r = 3%, q = 1%, strikes 70..130 step 5, expiries 0.25 / 0.5 / 1 year, 2% relative spread, quadratic smile
sigma(k) = atm + skew k + curvature k^2 with k = ln(K / (S e^{(r - q) tau}))). It then evaluates the surface's own
total variance ``VolSurface.total_variance(k, tau)`` on a (tau, k) grid and converts it to implied vol,

    iv(k, tau) = sqrt(w(k, tau) / tau),

with w interpolated in k per slice (PCHIP in total variance) and linearly in tau at fixed k between slices
(SF7). The grid covers the log-moneyness range quoted on every slice and [tau_1, tau_N], with the slice expiries
included as grid rows, so no value is extrapolated. ``plot_gl_surface_3d`` draws it as an mplot3d surface with
the market nodes (traded implied vols of the OTM quotes) scattered on top.

Measures: grid values "Q-model-free" (the surface's ``iv_interpolated`` label, model id
``vol_surface:pchip``); node vols "traded"; the forwards "Q-model-free" (parity fit).

Units: k = ln(K/F) dimensionless; tau years (ACT/365F); iv decimal per sqrt(year); w = iv^2 tau decimal^2.

Limitations: the chain is synthetic and noise-free (only a bid-ask spread), so the surface is smooth by
construction; the time interpolation between expiries is a convention (linear total variance), not market
information; the surface is not extended beyond the quoted strike range or the expiry range.

Sources: docs/milestones/M03_visualization-complete/PLAN.md section Scope, chart 9 (M02 Could tier);
dlab.vol.surface module docstring SF6-SF8 (SPEC_heston_pq_box_rates section 5, catalog HP.C06); ERRATA VS-23,
HP-31 (forward handling of build_surface); docs/conventions.md sections 1, 4 and 5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlSurface3dData", "gl_surface_3d_data", "plot_gl_surface_3d"]

_S0, _R0, _Q0 = 100.0, 0.03, 0.01
_TAUS = (0.25, 0.5, 1.0)
_STRIKES = np.arange(70.0, 131.0, 5.0)


@dataclass(frozen=True, kw_only=True, eq=False)
class GlSurface3dData:
    """Implied vol on a (tau, k) grid of a checked surface, with the market nodes and the arbitrage status."""

    tau_grid: np.ndarray
    k_grid: np.ndarray
    iv_grid: np.ndarray
    w_grid: np.ndarray
    slice_taus: np.ndarray
    forwards: np.ndarray
    node_tau: np.ndarray
    node_k: np.ndarray
    node_iv: np.ndarray
    atm: float
    skew: float
    curvature: float
    passed: bool
    findings: tuple[str, ...]
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({
        "tau_grid": "years (ACT/365F)", "k_grid": "log-moneyness k = ln(K/F), dimensionless",
        "iv_grid": "Black-Scholes implied vol, decimal per sqrt(year); rows tau_grid, columns k_grid",
        "w_grid": "total implied variance iv² τ, decimal²", "slice_taus": "years (ACT/365F)",
        "forwards": "currency per share (forward F per slice)", "node_tau": "years (ACT/365F)",
        "node_k": "log-moneyness k = ln(K/F), dimensionless", "node_iv": "implied vol, decimal per sqrt(year)",
        "atm": "decimal per sqrt(year)", "skew": "decimal vol per unit log-moneyness",
        "curvature": "decimal vol per unit log-moneyness squared",
        "passed": "flag: True when the arbitrage battery found nothing"}))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("tau_grid", "k_grid", "iv_grid", "w_grid", "slice_taus", "forwards", "node_tau", "node_k",
                     "node_iv"), ("atm", "skew", "curvature"))


def _finite(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {x!r}")
    v = float(x)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {v!r}")
    return v


def _count(x: Any, name: str, lower: int) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)) or int(x) < lower:
        raise ValueError(f"{name} must be an integer >= {lower}, got {x!r}")
    return int(x)


def gl_surface_3d_data(*, atm: float = 0.20, skew: float = -0.10, curvature: float = 0.15, n_k: int = 41,
                       n_tau: int = 25) -> GlSurface3dData:
    """Surface of the synthetic chain on an ``n_tau`` x ``n_k`` grid (plus the slice expiries as rows).

    ``atm`` > 0, ``skew`` and ``curvature`` finite: the smile parameters of the chain (decimal vol); every chain
    vol must be positive. ``n_k`` >= 2, ``n_tau`` >= 2: grid sizes. Raises ValueError otherwise.
    """
    atm = _finite(atm, "atm")
    if atm <= 0.0:
        raise ValueError(f"atm must be > 0, got {atm!r}")
    skew = _finite(skew, "skew")
    curvature = _finite(curvature, "curvature")
    n_k = _count(n_k, "n_k", 2)
    n_tau = _count(n_tau, "n_tau", 2)

    from dlab.data.synthetic import bs_chain
    from dlab.vol.surface import build_surface

    def smile(K, tau):
        k = np.log(K / (_S0 * np.exp((_R0 - _Q0) * tau)))
        return atm + skew * k + curvature * k ** 2

    k_chain = np.log(_STRIKES[None, :] / (_S0 * np.exp((_R0 - _Q0) * np.asarray(_TAUS)[:, None])))
    v_chain = atm + skew * k_chain + curvature * k_chain ** 2
    if not np.all(v_chain > 0.0):
        raise ValueError(f"the smile atm + skew k + curvature k² must be > 0 at every chain strike; minimum "
                         f"{float(v_chain.min())!r} for atm={atm!r}, skew={skew!r}, curvature={curvature!r}")

    snap = bs_chain(_S0, _R0, _Q0, smile, list(_TAUS), _STRIKES, rel_spread=0.02)
    surf = build_surface(snap)
    ok = [s for s in surf.slices if s.status == "ok"]
    if len(ok) < 2:
        raise ValueError(f"the surface has {len(ok)} usable slice(s); a 3-D surface needs at least 2")
    k_lo = max(float(np.min(np.asarray(s.k, float))) for s in ok)
    k_hi = min(float(np.max(np.asarray(s.k, float))) for s in ok)
    k_grid = np.linspace(k_lo, k_hi, n_k)
    slice_taus = np.array([s.tau for s in ok], float)
    tau_grid = np.union1d(np.linspace(slice_taus[0], slice_taus[-1], n_tau), slice_taus)
    w = np.asarray(surf.total_variance(k_grid[None, :], tau_grid[:, None]), float)
    if not np.all(np.isfinite(w) & (w > 0.0)):
        raise ValueError("the surface returned non-positive or NaN total variance on the grid")
    iv = np.sqrt(w / tau_grid[:, None])

    node_tau = np.concatenate([np.full(len(s.k), s.tau) for s in ok])
    node_k = np.concatenate([np.asarray(s.k, float) for s in ok])
    node_iv = np.concatenate([np.asarray(s.iv, float) for s in ok])
    findings = tuple(f"{f.check}: slices {tuple(f.slices)} at k = {f.k:+.3f}, size {f.magnitude:.6f}"
                     for f in surf.arbitrage.findings)
    m = dict(surf.measures)
    interp = tuple(m["iv_interpolated"])          # KeyError, never a guessed label, if the library drops it
    return GlSurface3dData(
        tau_grid=tau_grid, k_grid=k_grid, iv_grid=iv, w_grid=w, slice_taus=slice_taus,
        forwards=np.array([s.F for s in ok], float), node_tau=node_tau, node_k=node_k, node_iv=node_iv,
        atm=atm, skew=skew, curvature=curvature, passed=bool(surf.arbitrage.passed), findings=findings,
        measures={"iv_grid": interp, "w_grid": interp, "node_iv": tuple(m["iv"]),
                  "forwards": tuple(m["F"])},
        caption=(f"Synthetic chain, smile {atm:g} {skew:+g}·k {curvature:+g}·k² at three expiries; parity forwards, "
                 "PCHIP in total variance across strikes, linear total variance across expiries. Dots: market "
                 "nodes (traded)."),
        diagnostics=MappingProxyType({"n_nodes": int(node_iv.size), "n_slices": len(ok),
                                      "k_range": (k_lo, k_hi), "interpolation": ok[0].interpolation}))


def plot_gl_surface_3d(d: GlSurface3dData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig = plt.figure(figsize=(7.5, 5.4))
    ax = fig.add_subplot(1, 1, 1, projection="3d")
    KK, TT = np.meshgrid(d.k_grid, d.tau_grid)
    ax.plot_surface(KK, TT, d.iv_grid, cmap="viridis", alpha=0.75, linewidth=0, antialiased=True)
    ax.scatter(d.node_k, d.node_tau, d.node_iv, color="black", s=8, depthshade=False, label="market nodes (traded)")
    ax.set_xlabel("log-moneyness k = ln(K/F) (dimensionless)")
    ax.set_ylabel("maturity τ (years)")
    ax.set_zlabel("implied vol (decimal per √year)")
    status = "no arbitrage found" if d.passed else f"{len(d.findings)} arbitrage finding(s)"
    ax.set_title(f"3-D implied-vol surface ({', '.join(d.measures['iv_grid'])}; {status})", fontsize=10)
    ax.view_init(elev=25, azim=-60)
    ax.legend(fontsize=8, loc="upper left")
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    return fig
