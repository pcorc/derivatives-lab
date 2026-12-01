"""American put across the American engines of ``dlab.models`` (M04 gallery chart ``american_engines``).

Purpose
    One American put, seven engines, one picture: value and early-exercise premium across spot, each engine's
    difference from a fine CRR lattice reference, and the cost (wall time) against the accuracy of each engine.
    The builder computes nothing the library does not provide; it calls the engines and lines them up.

Engines (all GBM, constant r, q, sigma; measure labels as returned by the engines)
    ``crr``            ``binomial.price(style="american", method="crr", steps=crr_steps)``             "Q"
    ``fd_projection``  ``finite_difference.price(style="american")`` (Crank-Nicolson, projection)       "Q"
    ``fd_psor``        ``finite_difference.price(style="american", american_solver="psor")``            "Q"
    ``baw``            ``approximations.price(method="baw")`` (Barone-Adesi and Whaley 1987)              "Q"
    ``bjs``            ``approximations.price(method="bjs")`` (Bjerksund and Stensland 1993)              "Q"
    ``bjs2002``        ``approximations.price(method="bjs2002")`` (Bjerksund and Stensland 2002)          "Q"
    ``lsm``            ``lsm.price(style="american", n_paths=lsm_paths, n_steps=lsm_steps)``     "Q-model:lsm"
    Reference: the CRR lattice at ``reference_steps`` and ``reference_steps + 1`` steps, averaged (the odd / even
    average removes most of the CRR sawtooth; at the defaults its distance from a 4000/4001-step average is
    below 5e-4 over the default spots). European value: ``black_scholes.price`` (closed form, "Q").

Equations
    premium(s)  = V_american(s) - V_european(s)        (early-exercise premium, currency per share)
    error(s)    = V_engine(s) - V_reference(s)
    Homogeneity of GBM vanillas, V(s, K) = (s / K) V(K, K^2 / s), is used for the lattice, the reference and the
    two finite-difference solvers: each is called once at spot K with the strike vector K^2 / s (the engines
    vectorise over strikes, not spots), which is exact for these engines and gives the same numbers as a call
    per spot (to 1e-9 for PSOR, its stopping tolerance). The approximations and LSM are called per spot.
    LSM uses an independent child generator per spot (``Generator.spawn``), so its errors are independent and
    the +/- 2 SE band is per point. LSM out of sample is low-biased for the ``lsm_steps``-date Bermudan, about
    0.006-0.009 below the American put at 50 dates per year (``dlab.models.lsm`` docstring).

Units
    Prices, premiums and errors in currency per share; spots and K currency per share; T years (ACT/365F); r, q
    continuous decimal per year; sigma decimal per sqrt(year); run times wall-clock seconds for all spots.

Limitations
    * Put only (the call with q <= r has no early exercise). Wall times are measured on the calling machine and
      are not reproducible; they are diagnostic, every other field is deterministic for a given seed.
    * Sample sizes, step counts and the spot grid are not live dashboard controls (cost).
    * The reference is itself a lattice: differences below about 5e-4 are not resolved.

Sources: docs/milestones/M04_engines/PLAN.md (engines: approximations bjs2002, finite_difference psor, lsm); catalog
    MS.C23 (LSM); Barone-Adesi and Whaley (1987); Bjerksund and Stensland (1993, 2002); Cox, Ross and Rubinstein
    (1979); Longstaff and Schwartz (2001); docs/conventions.md section 4 (measure labels).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _count, _seal

__all__ = ["GlAmericanEnginesData", "gl_american_engines_data", "plot_gl_american_engines"]

ENGINES: tuple[str, ...] = ("crr", "fd_projection", "fd_psor", "baw", "bjs", "bjs2002", "lsm")
_LABELS = MappingProxyType({
    "crr": "CRR binomial", "fd_projection": "FD (projection)", "fd_psor": "FD (PSOR)",
    "baw": "Barone-Adesi-Whaley", "bjs": "Bjerksund-Stensland 1993", "bjs2002": "Bjerksund-Stensland 2002",
    "lsm": "Longstaff-Schwartz MC"})
_CUR = "currency per share"
_UNITS = MappingProxyType({
    "spots": f"{_CUR} (spot grid)",
    "value": f"{_CUR}: American put value, row i = engines[i], column = spots",
    "premium": f"{_CUR}: value - European Black-Scholes put",
    "error": f"{_CUR}: value - reference",
    "reference": f"{_CUR}: CRR American put, mean of reference_steps and reference_steps + 1 steps",
    "european": f"{_CUR}: Black-Scholes European put (closed form)",
    "lsm_stderr": f"{_CUR}: Monte Carlo standard error of the LSM value",
    "max_abs_error": f"{_CUR}: max over spots of |error| per engine",
    "run_time": "seconds (wall clock, all spots, per engine; not reproducible)",
    "K": _CUR, "T": "years (ACT/365F)", "r": "decimal per year, continuous", "q": "decimal per year, continuous",
    "sigma": "decimal per sqrt(year)", "lsm_paths": "count of pricing paths (and as many training paths)",
    "lsm_steps": "count of exercise dates", "crr_steps": "count of lattice steps",
    "reference_steps": "count of lattice steps (reference, averaged with one more)",
})
_MEASURE_FIELDS = ("value", "premium", "error", "max_abs_error")


@dataclass(frozen=True, kw_only=True, eq=False)
class GlAmericanEnginesData:
    """American put value, premium and error against a fine CRR reference, per engine and spot."""

    engines: tuple[str, ...]
    engine_labels: tuple[str, ...]
    spots: np.ndarray
    value: np.ndarray
    premium: np.ndarray
    error: np.ndarray
    reference: np.ndarray
    european: np.ndarray
    lsm_stderr: np.ndarray
    max_abs_error: np.ndarray
    run_time: np.ndarray
    K: float
    T: float
    r: float
    q: float
    sigma: float
    lsm_paths: int
    lsm_steps: int
    crr_steps: int
    reference_steps: int
    caption: str
    measures: Mapping[str, Any]
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("spots", "value", "premium", "error", "reference", "european", "lsm_stderr", "max_abs_error",
                     "run_time"), ("K", "T", "r", "q", "sigma"),
              ("lsm_paths", "lsm_steps", "crr_steps", "reference_steps"))


def _real(x: Any, name: str, *, positive: bool = False) -> float:
    if isinstance(x, (bool, np.bool_)) or np.ndim(x) != 0:
        raise ValueError(f"{name} must be a real scalar, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a real scalar, got {x!r}") from None
    if not math.isfinite(v) or (positive and v <= 0.0):
        raise ValueError(f"{name} must be finite{' and > 0' if positive else ''}, got {v!r}")
    return v


def _spot_grid(spots: Any, K: float) -> np.ndarray:
    if spots is None:
        return K * np.linspace(0.7, 1.3, 9)
    if isinstance(spots, (str, bytes)) or np.ndim(spots) != 1 or len(spots) < 2:
        raise ValueError(f"spots must be a 1-D sequence of at least two positive spots, got {spots!r}")
    try:
        s = np.array(spots, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"spots must be real numbers, got {spots!r}") from None
    if not np.all(np.isfinite(s)) or np.any(s <= 0.0) or np.any(np.diff(s) <= 0.0):
        raise ValueError(f"spots must be finite, > 0 and strictly increasing, got {spots!r}")
    return s


def gl_american_engines_data(*, K: float = 100.0, T: float = 1.0, r: float = 0.05, sigma: float = 0.3,
                             q: float = 0.0, spots: Any = None, lsm_paths: int = 4000, lsm_steps: int = 50,
                             crr_steps: int = 501, reference_steps: int = 2000,
                             seed: Any = 0) -> GlAmericanEnginesData:
    """American put across ``spots`` (default K x linspace(0.7, 1.3, 9)) for every engine (module docstring).

    ``lsm_paths`` (>= 100), ``lsm_steps`` (>= 1), ``crr_steps`` (>= 10) and ``reference_steps`` (> crr_steps)
    are integers; ``seed`` is a non-negative int or a ``numpy.random.Generator`` (``dlab._util.rng.make_rng``).
    Invalid input raises ValueError naming the argument.
    """
    from dlab._util.rng import make_rng
    from dlab.models import approximations, binomial, black_scholes, finite_difference, lsm

    K = _real(K, "K", positive=True)
    T = _real(T, "T", positive=True)
    sigma = _real(sigma, "sigma", positive=True)
    r = _real(r, "r")
    q = _real(q, "q")
    s = _spot_grid(spots, K)
    lsm_paths = _count(lsm_paths, "lsm_paths", 100)
    lsm_steps = _count(lsm_steps, "lsm_steps", 1)
    crr_steps = _count(crr_steps, "crr_steps", 10)
    reference_steps = _count(reference_steps, "reference_steps", crr_steps + 1)
    rng, seed_info = make_rng(seed)

    scale = s / K                       # V(s, K) = (s / K) V(K, K^2 / s)
    k_eq = K * K / s
    put = "put"
    labels: dict[str, str] = {}
    warnings: list[str] = []

    t0 = time.perf_counter()
    ref_a = binomial.price(K, k_eq, T, r, sigma, q, put, style="american", steps=reference_steps)
    ref_b = binomial.price(K, k_eq, T, r, sigma, q, put, style="american", steps=reference_steps + 1)
    reference = scale * 0.5 * (np.asarray(ref_a.price) + np.asarray(ref_b.price))
    ref_time = time.perf_counter() - t0
    eu = black_scholes.price(s, K, T, r, sigma, q, put)
    european = np.asarray(eu.price, dtype=float)

    values, times = [], []
    lsm_se = np.full(s.shape, np.nan)
    for eng in ENGINES:
        t0 = time.perf_counter()
        if eng == "crr":
            res = binomial.price(K, k_eq, T, r, sigma, q, put, style="american", steps=crr_steps)
            v = scale * np.asarray(res.price)
        elif eng.startswith("fd_"):
            res = finite_difference.price(K, k_eq, T, r, sigma, q, put, style="american",
                                          american_solver=eng[3:])
            v = scale * np.asarray(res.price)
            warnings += [f"{eng}: {w}" for w in (res.diagnostics.get("warnings") or ())]
        elif eng == "lsm":
            out = []
            for i, (si, child) in enumerate(zip(s, rng.spawn(len(s)))):
                res = lsm.price(float(si), K, T, r, sigma, q, put, style="american", n_paths=lsm_paths,
                                n_steps=lsm_steps, seed=child)
                out.append(res.price)
                lsm_se[i] = res.stderr
            v = np.array(out, dtype=float)
        else:
            out = []
            for si in s:
                res = approximations.price(float(si), K, T, r, sigma, q, put, method=eng)
                out.append(res.price)
            v = np.array(out, dtype=float)
        times.append(time.perf_counter() - t0)
        labels[eng] = res.measure
        values.append(v)

    value = np.vstack(values)
    premium = value - european
    error = value - reference
    max_abs = np.max(np.abs(error), axis=1)
    engine_measures = tuple(dict.fromkeys(labels[e] for e in ENGINES))
    measures = {f: engine_measures for f in _MEASURE_FIELDS}
    measures.update(reference=ref_a.measure, european=eu.measure, lsm_stderr=labels["lsm"])
    best = ENGINES[int(np.argmin(max_abs[:-1]))]
    caption = (f"American put, K {K:g}, T {T:g} y, r {r:g}, q {q:g}, sigma {sigma:g}; reference CRR "
               f"{reference_steps}/{reference_steps + 1} steps averaged. Max |error| vs reference: "
               + ", ".join(f"{e} {m:.1e}" for e, m in zip(ENGINES, max_abs))
               + f" (closest deterministic engine: {best}). LSM {lsm_paths} paths, {lsm_steps} dates, seed "
               f"{seed_info['seed']}: max 2 SE {2.0 * np.nanmax(lsm_se):.3f}. Run times are wall clock.")
    diag = {"reference_time": ref_time, "engine_measures": dict(labels), "warnings": tuple(warnings),
            "homogeneity": "V(s, K) = (s / K) V(K, K^2 / s) for crr, fd_*, reference", **seed_info,
            "source": "dlab.models.{binomial, finite_difference, approximations, lsm, black_scholes}"}
    return GlAmericanEnginesData(
        engines=ENGINES, engine_labels=tuple(_LABELS[e] for e in ENGINES), spots=s, value=value,
        premium=premium, error=error, reference=reference, european=european, lsm_stderr=lsm_se,
        max_abs_error=max_abs, run_time=np.array(times), K=K, T=T, r=r, q=q, sigma=sigma, lsm_paths=lsm_paths,
        lsm_steps=lsm_steps, crr_steps=crr_steps, reference_steps=reference_steps, caption=caption,
        measures=measures, diagnostics=diag)


_COLORS = ("#4c72b0", "#55a868", "#2ca02c", "#c44e52", "#dd8452", "#8172b3", "#937860")
_MARKERS = ("o", "s", "D", "^", "v", "<", "x")


def plot_gl_american_engines(d: GlAmericanEnginesData):
    """Four panels: value, early-exercise premium, difference from the reference (symlog y; LSM +/- 2 SE bars), and
    wall time against max |error| per engine."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, ((a1, a2), (a3, a4)) = plt.subplots(2, 2, figsize=(11.0, 8.0))
    i_lsm = d.engines.index("lsm")
    a1.plot(d.spots, d.reference, color="k", lw=1.6, label="reference (fine CRR)")
    a1.plot(d.spots, d.european, color="0.5", lw=1.0, ls="--", label="European (Black-Scholes)")
    a1.plot(d.spots, np.maximum(d.K - d.spots, 0.0), color="0.7", lw=0.8, ls=":", label="intrinsic K - S")
    a2.plot(d.spots, d.reference - d.european, color="k", lw=1.6, label="reference")
    for i, lab in enumerate(d.engine_labels):
        kw = dict(color=_COLORS[i % len(_COLORS)], marker=_MARKERS[i % len(_MARKERS)], ms=4, lw=0.8, label=lab)
        a1.plot(d.spots, d.value[i], ls="none", **{k: v for k, v in kw.items() if k != "lw"})
        a2.plot(d.spots, d.premium[i], ls="none", **{k: v for k, v in kw.items() if k != "lw"})
        if i == i_lsm:   # Monte Carlo: markers with +/- 2 SE bars, no connecting line
            a3.errorbar(d.spots, d.error[i], yerr=2.0 * d.lsm_stderr, ls="none", capsize=2, elinewidth=0.8,
                        color=kw["color"], marker=kw["marker"], ms=4, label=f"{lab} (+/- 2 SE)")
        else:
            a3.plot(d.spots, d.error[i], **kw)
    a3.axhline(0.0, color="0.4", lw=0.7)
    a3.set_yscale("symlog", linthresh=1e-3)   # lattice / PDE errors (~1e-3) and approximations (~1e-1) both visible
    a1.set_title("American put value", fontsize=10)
    a2.set_title("Early-exercise premium (American - European)", fontsize=10)
    a3.set_title("Difference from the fine CRR reference (symlog, linear below 1e-3)", fontsize=10)
    for ax in (a1, a2, a3):
        ax.set_xlabel("spot S (currency per share)")
    a1.set_ylabel("put value (currency per share)")
    a2.set_ylabel("premium (currency per share)")
    a3.set_ylabel("engine - reference (currency per share)")
    a1.legend(fontsize=7)
    a3.legend(fontsize=6, ncol=2)
    for i, lab in enumerate(d.engine_labels):
        a4.loglog([max(d.run_time[i], 1e-5)], [max(d.max_abs_error[i], 1e-12)], ls="none",
                  marker=_MARKERS[i % len(_MARKERS)], color=_COLORS[i % len(_COLORS)], ms=7, label=lab)
    a4.set_xlabel("wall time for all spots (seconds)")
    a4.set_ylabel("max |engine - reference| (currency per share)")
    a4.set_title("Cost against accuracy", fontsize=10)
    a4.legend(fontsize=6)
    fig.suptitle(f"American put engines (K {d.K:g}, T {d.T:g} y, sigma {d.sigma:g}; Q, Q-model:lsm)",
                 fontsize=11)
    fig.text(0.01, 0.025, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    return fig
