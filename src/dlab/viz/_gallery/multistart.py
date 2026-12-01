"""Latin-hypercube multistart spread of a SABR smile calibration (M03 Should chart ``gl_multistart``; tab qcal).

Purpose
    Show what the CH4 multistart of ``dlab.calibration`` does on one fit: every start (the model seed start and
    ``n_starts`` Latin-hypercube draws) is run to convergence by the bounded trust-region solver, and the start
    with the lowest objective is kept. The chart shows the final objective of each start (strip plot, log scale)
    and the starting and fitted parameters of each start in parallel coordinates, scaled to the bound box, with
    the best start highlighted. Starts that end away from the best are local minima (or bound-pinned plateaus)
    that a single-start fit could have returned.

Equations
    Quotes: one synthetic expiry, IV_i = σ_B^Hagan(K_i; F, τ, α, β, ρ, ν) + noise_vol_pts/100 · ε_i, ε_i iid N(0, 1)
        (``vol.sabr.hagan_vol``, Hagan 2002 eq. 2.17a), α = atm_vol · F^(1 − β) (leading-order ATM level).
    Fit: ``calibration.sabr.fit_smile(mode="free")`` → ``calibration.least_squares.calibrate`` (CH3, CH4):
        cost_s = ½ Σ_i w_i (IV_model − IV_mkt)², unit weights w_i = 1/n; best = argmin_s cost_s.
    LHS (CH4): u_ij = (perm_j[i] + U_ij)/n, x = lb + u (ub − lb); ``lhs_u`` maps each LHS start back to u
        (clamped 1e-10 of the box inside the bounds, so the stratum ⌊n u⌋ is unchanged).
    Randomness: ``make_rng(seed).spawn(2)`` → (noise stream, fit stream); the fit stream seeds ``fit_smile``.

Units
    Strikes and forward currency per share; τ years (ACT/365F); vols decimal per √year; α in vol · F^(1−β)
    (currency^(1−β) per √year), ρ dimensionless, ν per √year; cost half the sum of squared weighted residuals
    (decimal vol squared); ``u`` and ``lhs_u`` fractions of the bound box.

Measures
    Fitted parameters and start points "Q-model:sabr"; market IVs "traded" (synthetic); cost and RMSE mixed
    ("Q-model:sabr", "traded"), as ``CalibrationResult.measures``.

Limitations
    One expiry, synthetic Hagan quotes; SABR free mode only (fast closed-form vols keep the panel live). The
    Heston harness uses the same ``calibrate`` multistart but is too slow for a live panel. The chart shows the
    library's recorded starts (``CalibrationResult.starts``); it computes no objective itself.

Sources: docs/milestones/M03_visualization-complete/PLAN.md (Should chart "multistart"); Phase 7 interface
contract CH3, CH4 (``calibration/least_squares.py``), SB9 (``calibration/sabr.py``); Hagan et al. (2002)
eq. (2.17a); ERRATA MS-09, MS-35 (Hagan breakdown handling, via the library).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _count, _seal

__all__ = ["GlMultistartData", "gl_multistart_data", "plot_gl_multistart"]

_MODEL = "Q-model:sabr"
_MIXED = (_MODEL, "traded")

_UNITS = MappingProxyType({
    "start_index": "start ordinal (0 = first start)",
    "x0": "model units per free parameter (alpha vol·F^(1-beta), rho dimensionless, nu per sqrt(year))",
    "x": "model units per free parameter (alpha vol·F^(1-beta), rho dimensionless, nu per sqrt(year))",
    "u0": "fraction of the bound box (0 = lower bound, 1 = upper bound)",
    "u": "fraction of the bound box (0 = lower bound, 1 = upper bound)",
    "lhs_u": "fraction of the bound box (CH4 unit-cube coordinate)",
    "lb": "model units per free parameter", "ub": "model units per free parameter",
    "cost": "half the sum of squared weighted IV residuals (decimal vol squared)",
    "nfev": "count of residual evaluations per start",
    "best_index": "start ordinal", "best_cost": "half the sum of squared weighted IV residuals (decimal vol squared)",
    "rmse_vol_pts": "vol points", "K": "currency per share", "market_iv": "decimal vol per sqrt(year)",
    "F": "currency per share", "tau": "years (ACT/365F)", "beta": "dimensionless CEV exponent",
    "atm_vol": "decimal vol per sqrt(year)", "rho": "dimensionless", "nu": "per sqrt(year) (vol of vol)",
    "noise_vol_pts": "vol points (standard deviation of the quote noise)", "n_starts": "count of LHS starts",
    "success": "flag per start (scipy success)",
    "best_params": "fitted SABR parameters in model units (alpha vol·F^(1-beta), rho dimensionless, nu per "
                   "sqrt(year))",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlMultistartData:
    """Every multistart run of one SABR smile fit: start and end points, final objective, best start."""

    param_names: tuple[str, ...]
    kinds: tuple[str, ...]
    start_index: np.ndarray
    x0: np.ndarray
    x: np.ndarray
    u0: np.ndarray
    u: np.ndarray
    lhs_u: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    cost: np.ndarray
    nfev: np.ndarray
    success: tuple[bool, ...]
    best_index: int
    best_cost: float
    best_params: Mapping[str, float]
    rmse_vol_pts: float
    K: np.ndarray
    market_iv: np.ndarray
    F: float
    tau: float
    beta: float
    atm_vol: float
    rho: float
    nu: float
    noise_vol_pts: float
    n_starts: int
    caption: str
    measures: Mapping[str, tuple[str, ...]]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("x0", "x", "u0", "u", "lhs_u", "lb", "ub", "cost", "K", "market_iv"),
              ("best_cost", "rmse_vol_pts", "F", "tau", "beta", "atm_vol", "rho", "nu", "noise_vol_pts"),
              ("best_index", "n_starts"), ("start_index", "nfev"))


def _real(v: Any, name: str, lo: float, hi: float, *, lo_open: bool = False, hi_open: bool = False) -> float:
    if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a real number, got {v!r}")
    x = float(v)
    bad = (not math.isfinite(x) or (x <= lo if lo_open else x < lo) or (x >= hi if hi_open else x > hi))
    if bad:
        raise ValueError(f"{name} must lie in {'(' if lo_open else '['}{lo:g}, {hi:g}{')' if hi_open else ']'}, "
                         f"got {v!r}")
    return x


def gl_multistart_data(*, n_starts: int = 8, beta: float = 0.5, atm_vol: float = 0.2, rho: float = -0.3,
                       nu: float = 0.6, noise_vol_pts: float = 0.3, seed: Any = 3) -> GlMultistartData:
    """Fit SABR (free mode, given ``beta``) to one noisy synthetic Hagan smile with the model seed start plus
    ``n_starts`` Latin-hypercube starts, and return every start's path ends and objective."""
    import warnings

    from dlab._util.rng import make_rng
    from dlab.calibration.least_squares import QuoteSet
    from dlab.calibration.sabr import fit_smile
    from dlab.vol.sabr import NU_MAX, hagan_vol

    n = _count(n_starts, "n_starts", 1)
    b = _real(beta, "beta", 0.0, 1.0)
    a_vol = _real(atm_vol, "atm_vol", 0.0, 5.0, lo_open=True)
    rh = _real(rho, "rho", -1.0, 1.0, lo_open=True, hi_open=True)
    vv = _real(nu, "nu", 0.0, NU_MAX, lo_open=True)
    nz = _real(noise_vol_pts, "noise_vol_pts", 0.0, 10.0)
    rng, seed_info = make_rng(seed)
    noise_rng, fit_rng = rng.spawn(2)

    F, tau, r = 100.0, 0.5, 0.03
    K = np.arange(70.0, 131.0, 5.0)
    alpha = a_vol * F ** (1.0 - b)
    iv_true = np.asarray(hagan_vol(K, F, tau, alpha, b, rh, vv), float)
    if not np.all(np.isfinite(iv_true)):
        raise ValueError("the synthetic Hagan smile breaks down for these parameters (NaN vols); "
                         "lower nu or move rho away from +-1")
    iv = iv_true + nz / 100.0 * noise_rng.standard_normal(K.size)
    if np.any(iv <= 0.0):
        raise ValueError(f"noise_vol_pts {nz:g} drives a synthetic quote to a non-positive vol")
    DF = math.exp(-r * tau)
    quotes = QuoteSet.from_arrays(tau=np.full(K.size, tau), K=K, F=np.full(K.size, F), DF=np.full(K.size, DF),
                                  right=np.where(K >= F, "call", "put"), iv=iv, S=F * DF, weights="unit",
                                  asof="2026-11-20T21:00:00Z", underlying="SYN", snapshot_id="synthetic:sabr")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = fit_smile(quotes, beta=b, mode="free", n_starts=n, seed=fit_rng, density=False)
    res = fit.result.results[0]
    names = tuple(res.free)
    bounds = fit.result.model.bounds if fit.result.model is not None else None
    if bounds is None:
        bounds = {"alpha": fit.diagnostics["alpha_bounds"], "rho": (-0.999, 0.999), "nu": (0.0, NU_MAX)}
    lb = np.array([float(bounds[p][0]) for p in names])
    ub = np.array([float(bounds[p][1]) for p in names])
    starts = res.starts
    x0 = np.array([s.x0 for s in starts], float)
    x = np.array([s.x for s in starts], float)
    cost = np.array([s.cost for s in starts], float)
    kinds = tuple(s.kind for s in starts)
    lhs_mask = np.array([k == "lhs" for k in kinds])
    best = int(res.diagnostics["best_start"])
    span = ub - lb
    # CH4 unit-cube coordinate of each LHS start; log-uniform dimensions (ModelSpec.log_scale) map back in logs
    log_names = set(getattr(fit.result.model, "log_scale", ()) or ())
    lhs_x0 = x0[lhs_mask]
    lhs_u = (lhs_x0 - lb) / span
    for j, p in enumerate(names):
        if p in log_names:
            lhs_u[:, j] = (np.log(lhs_x0[:, j]) - math.log(lb[j])) / (math.log(ub[j]) - math.log(lb[j]))
    return GlMultistartData(
        param_names=names, kinds=kinds, start_index=np.array([s.index for s in starts]), x0=x0, x=x,
        u0=(x0 - lb) / span, u=(x - lb) / span, lhs_u=lhs_u, lb=lb, ub=ub, cost=cost,
        nfev=np.array([s.nfev for s in starts]), success=tuple(bool(s.success) for s in starts), best_index=best,
        best_cost=float(cost[best]), best_params=MappingProxyType({p: float(res.params[p]) for p in names}),
        rmse_vol_pts=float(res.rmse_vol_pts), K=K, market_iv=iv, F=F, tau=tau, beta=b, atm_vol=a_vol, rho=rh,
        nu=vv, noise_vol_pts=nz, n_starts=n,
        measures={"x0": (_MODEL,), "x": (_MODEL,), "u0": (_MODEL,), "u": (_MODEL,), "lhs_u": (_MODEL,),
                  "best_params": (_MODEL,), "market_iv": ("traded",), "cost": _MIXED, "best_cost": _MIXED,
                  "rmse_vol_pts": _MIXED},
        caption=(f"SABR (beta {b:g}, free alpha, rho, nu) fitted to one synthetic Hagan smile (F {F:g}, tau "
                 f"{tau:g} y, ATM {a_vol:g}, rho {rh:g}, nu {vv:g}, noise {nz:g} vol pts) from the model seed start "
                 f"and {n} Latin-hypercube starts; best start {best} ({kinds[best]}), cost {cost[best]:.3e}, "
                 f"RMSE {res.rmse_vol_pts:.3f} vol pts; fitted " +
                 ", ".join(f"{p} {float(res.params[p]):.4g}" for p in names) + "."),
        diagnostics={"seed": seed_info["seed"], "seed_drawn": seed_info["seed_drawn"],
                     "fit_status": res.status, "multistart_dispersion": dict(res.diagnostics["multistart_dispersion"]),
                     "fit_warnings": tuple(res.warnings), "caught_warnings": tuple(str(w.message) for w in caught),
                     "random_streams": "make_rng(seed).spawn(2) -> (quote noise, fit_smile seed)"})


def plot_gl_multistart(d: GlMultistartData):
    if not isinstance(d, GlMultistartData):
        raise ValueError(f"plot_gl_multistart needs a GlMultistartData, got {type(d).__name__}")
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.8), gridspec_kw={"width_ratios": (1.0, 1.4)})
    idx = np.asarray(d.start_index)
    finite = np.isfinite(d.cost)
    if not (np.isfinite(d.best_cost) and d.best_cost > 0.0):
        # an exact (zero-cost) fit has no meaningful ratio: plot the raw cost instead of dividing by zero
        rel, ylab, ref = np.where(finite, d.cost, np.nan), "final cost (decimal vol squared, log)", None
        finite = finite & (rel > 0.0)
    else:
        with np.errstate(divide="ignore", invalid="ignore"):
            rel = np.where(finite, d.cost / d.best_cost, np.nan)
        ylab, ref = "final cost / best cost (dimensionless, log)", 1.0
    colors = ["#c44e52" if i == d.best_index else ("#8172b2" if k != "lhs" else "#4c72b0")
              for i, k in zip(idx, d.kinds)]
    a1.scatter(idx[finite], rel[finite], c=[c for c, f in zip(colors, finite) if f], s=36, zorder=3)
    if ref is not None:
        a1.axhline(ref, color="#999999", lw=0.8, ls="--")
    a1.set_yscale("log")
    a1.set_xticks(idx, [f"{i}\n{k}" for i, k in zip(idx, d.kinds)], fontsize=7)
    a1.set_xlabel("start (ordinal and kind)")
    a1.set_ylabel(ylab)
    a1.set_title(f"Objective per start (best: start {d.best_index})", fontsize=9)
    pos = np.arange(len(d.param_names))
    for i in range(idx.size):
        is_best = i == d.best_index
        a2.plot(pos, d.u0[i], color=colors[i], lw=0.8, ls=":", alpha=0.6)
        a2.plot(pos, d.u[i], color=colors[i], lw=2.4 if is_best else 1.0, alpha=1.0 if is_best else 0.7,
                marker="o", ms=4, zorder=4 if is_best else 2,
                label=f"best fit (start {d.best_index})" if is_best else None)
    a2.plot([], [], color="#4c72b0", lw=1.0, label="LHS start, fitted")
    a2.plot([], [], color="#8172b2", lw=1.0, label="model seed start, fitted")
    a2.plot([], [], color="#777777", lw=0.8, ls=":", label="starting point")
    a2.set_xticks(pos, [f"{p}\n[{lo:.3g}, {hi:.3g}]" for p, lo, hi in zip(d.param_names, d.lb, d.ub)], fontsize=7)
    a2.set_ylim(-0.05, 1.05)
    a2.set_xlabel("free SABR parameter [bound box in model units]")
    a2.set_ylabel("position in bound box (fraction, 0 = lower)")
    a2.set_title("Starting and fitted parameters (parallel coordinates)", fontsize=9)
    a2.legend(fontsize=7, loc="upper right")
    fig.suptitle("Latin-hypercube multistart spread of a calibration", fontsize=10)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return fig
