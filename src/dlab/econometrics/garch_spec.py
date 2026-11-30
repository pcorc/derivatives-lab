"""GARCH specification search: every (p, o, q, dist, mean) cell of a grid fitted on the same sample and ranked by
BIC [M]; ``bic_pct`` [X].

Purpose
    The "specification search over (p, q) ranked by BIC" rung of the P-measure pipeline (SPEC_DERIVATIVES_LAB
    §3.10, §6.10: grid with p ≥ 1, BIC table and argmin; catalog MS.C30). Every cell is fitted by the library's
    own QMLE, ``dlab.volforecast.garch.fit`` (contract VF4; never the `arch` package, which is a test oracle
    only), on the SAME n observations, and the result reports the log-likelihood, k, AIC, BIC, BIC on the ×100
    return scale (``bic_pct``), the convergence and boundary flags of every cell, and the BIC argmin. The
    table is the data of the MASTER §4 item 8 heatmap (p × q; ``SpecSearchResult.as_grid("bic")``).

Index convention (ERRATA MS-32: the `arch` package's, stated in ``SpecSearchResult.convention``)
    p = number of ARCH ε² lags (p ≥ 1), o = number of asymmetric GJR lags (o ∈ {0, 1}, o ≤ p in P6), q = number
    of GARCH σ² lags (q = 0 is ARCH(p)):
        σ²_t = ω + Σ_{i≤p} α_i ε²_{t−i} + Σ_{i≤o} γ_i ε²_{t−i}·1(ε_{t−i} < 0) + Σ_{j≤q} β_j σ²_{t−j}
    Bollerslev (1986) counts the other way round (his p is the number of σ² lags).

Equations
    ℓ = the maximized log-likelihood on DECIMAL returns (``FitResult.loglik``: the re-filter at the estimate);
    k = 1 + p + o + q (+ 1 for a constant mean μ, + 1 for the t's ν) = ``FitResult.k``;
    AIC = −2ℓ + 2k;  BIC = −2ℓ + k ln n;
    bic_pct = BIC + 2n ln 100 (ERRATA GV-10: ℓ of 100·r at the mapped parameters is ℓ − n ln 100, so this is
        the BIC a fit on ×100 returns reports; the 100 is ``volforecast.base.PCT_SCALE``);
    argmin = the converged cell with the smallest finite BIC; on an exact tie the first cell in grid order.
    Same n (contract EC11): every cell uses all n observations, because the backcast (VF3) supplies the
    pre-sample lags, so no cell drops max(p, q) initial observations and the BICs are comparable.

Grid order
    Cells are enumerated by nested loops over ``means``, ``dists``, ``o_grid``, ``p_grid``, ``q_grid`` (q
    fastest). ``as_grid(field)`` reshapes a cell field to ``diagnostics["grid_shape"]`` = (len(means),
    len(dists), len(o_grid), len(p_grid), len(q_grid)), axes ``diagnostics["grid_axes"]``; the default grid
    gives the MS-32 order (1,0), (1,1), (1,2), (2,0), (2,1), (2,2) and ``as_grid("bic")[0, 0, 0]`` is the p × q
    heatmap.

Boundary
    ``boundary[i]`` is True when the estimate of cell i lies on the boundary of the admissible set: a parameter
    within 1e-6 of a box bound (``FitResult.boundary``; names in ``diagnostics["boundary_params"]``), or the
    persistence at its constraint α + κ⁻γ + β ≤ 1 − 1e-6 (``diagnostics["persistence_at_bound"]``). A typical
    case is β₂ = 0 in an over-parameterized cell: it nests the smaller model with the same ℓ and pays ln n more
    BIC.

Units
    p, o, q, k, n counts; ℓ in nats on decimal log returns; AIC, BIC on decimal returns; ``bic_pct`` on ×100
    returns (both dimensionless information criteria). Per-cell parameters (``diagnostics["params"]``) in
    natural decimal units with the `arch` names (``volforecast.garch``).

Labels and point in time
    ``measure`` is "P": every cell is a ``garch.fit``, which refuses a ``ReturnSeries`` labelled other than "P"
    (VF14), so the label is inherited from the fits and there is no ``measure=`` keyword. The search is an
    IN-SAMPLE model selection over the whole sample: it is not a forecast and has no ``point_in_time`` flag. A
    forecast evaluation on the same sample with the selected specification carries a model-selection
    look-ahead, which the caller labels (e.g. ``ParamForecaster(..., lookahead="full_sample")``).

Input policy (contract §0.2)
    Grids are validated before any fit, and each error names its argument. ``p_grid``, ``q_grid`` and ``o_grid``
    must be non-empty 1-D sequences of integers without repeats (bools and floats are refused); p ≥ 1 (ValueError
    naming ``p_grid``, MS-32), q ≥ 0, o ≥ 0, each within the range ``volforecast.garch.GarchSpec`` accepts
    (p, q ≤ 9; o ≤ 1, o ≤ p). ``dists`` and ``means`` must be non-empty sequences of names (a bare str is
    refused) without repeats, each accepted by ``GarchSpec`` (dist "normal" / "t"; mean "zero" / "constant",
    EC10). ``returns`` follows ``garch.fit``: a P-labelled ``ReturnSeries`` or a 1-D array of finite decimal log
    returns, n ≥ 100, residual RMS > 0; otherwise ValueError naming ``returns``. A cell whose optimizer does not
    converge is reported (``converged`` False, its ℓ and BIC as returned, ``diagnostics["codes"]``) and is
    excluded from the argmin; no converged cell gives an argmin of None values and a NaN BIC with
    ``diagnostics["code"] = "no_converged_cell"`` (nothing raises).

Sources: Phase 6 interface contract §0.3 EC10, EC11, VF3, VF4, VF14, §0.5, §2.3, §2.4 (G-BIC, bic_pct), §13.4;
    SPEC_DERIVATIVES_LAB §3.10, §4 item 8 (BIC heatmap), §6.10; specs/COMPONENT_CATALOG.md MS.C30;
    ERRATA MS-32 (index convention), GV-10 (bic_pct = BIC + 2n ln 100). Tags: [M]; ``bic_pct`` [X].

Limitations
    * Ranked by BIC only (AIC reported; its argmin index in ``diagnostics["aic_argmin_index"]``).
    * Each cell is an optimizer statement: SLSQP stops at slightly different points on scipy 1.11 and 1.18, so
      a cell's BIC can move by ≈ 1e-6 between versions (the G-BIC test compares with the oracle QMLE at
      absolute 1e-3). ``garch.fit`` also computes standard errors for every cell, which the search does not use
      (about 40% of the run time; ≈ 1 s for the 6 default cells at n 5000).
    * Zero or constant mean only (EC10; no ARMA mean), GARCH / ARCH / GJR(o = 1) with normal or standardized-t
      innovations; EGARCH / APARCH are deferred (contract §14).
    * ``bic_pct`` compares with a study only on the same return definition: the MASTER heatmap uses ×100 SIMPLE
      returns, dlab fits decimal LOG returns (runbook §2).
"""
from __future__ import annotations

import math
import operator
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np

from ..core.result import validate_measure
from ..core.snapshot import EMPTY

__all__ = ["CONVENTION", "GRID_AXES", "CELL_FIELDS", "SpecSearchResult", "spec_search"]

#: the GARCH index convention every result states (ERRATA MS-32)
CONVENTION = "arch: p = ARCH lags, q = GARCH lags"
#: axes of ``SpecSearchResult.as_grid`` (the nesting order of the cell loops; q fastest)
GRID_AXES: tuple[str, ...] = ("mean", "dist", "o", "p", "q")

_INT_FIELDS = ("p", "o", "q", "k")
_FLOAT_FIELDS = ("loglik", "aic", "bic", "bic_pct")
_BOOL_FIELDS = ("converged", "boundary")
_STR_FIELDS = ("dist", "mean")
#: the (m,) per-cell fields, in declaration order
CELL_FIELDS: tuple[str, ...] = ("p", "o", "q", "dist", "mean", "loglik", "k", "aic", "bic", "bic_pct",
                                "converged", "boundary")
_ARGMIN_KEYS = ("p", "o", "q", "dist", "mean", "bic")
_NO_CONVERGED = "no_converged_cell"

_UNITS: Mapping[str, str] = MappingProxyType({
    "p": "count (ARCH eps^2 lags; arch index convention, ERRATA MS-32)",
    "o": "count (asymmetric GJR lags)",
    "q": "count (GARCH sigma^2 lags)",
    "dist": "innovation law name",
    "mean": "mean equation name",
    "loglik": "log-likelihood on decimal returns (nats)",
    "k": "estimated parameters (count)",
    "aic": "Akaike information criterion on decimal returns: -2 loglik + 2 k",
    "bic": "Bayesian information criterion on decimal returns: -2 loglik + k ln n",
    "bic_pct": "BIC on x100 returns: bic + 2 n ln 100 (ERRATA GV-10)",
    "converged": "flag (the cell's optimizer converged)",
    "boundary": "flag (estimate at a parameter bound or at the persistence constraint)",
    "argmin": "the converged cell with the smallest BIC (bic on decimal returns)",
    "n": "observations (the same n in every cell)",
})


# --------------------------------------------------------------------------------------------- #
# private helpers
# --------------------------------------------------------------------------------------------- #
def _short(x: Any) -> str:
    text = repr(x)
    return text if len(text) <= 80 else text[:77] + "..."


def _freeze(v: Any) -> Any:
    """Read-only deep copy for diagnostics: mappings → MappingProxyType, lists / tuples → tuples, arrays →
    read-only copies, numpy bools / ints / floats → Python scalars (datetime64 origins are kept as they are)."""
    if isinstance(v, np.ndarray):
        out = v.copy()
        out.setflags(write=False)
        return out
    if isinstance(v, Mapping):
        return MappingProxyType({str(k): _freeze(x) for k, x in v.items()})
    if isinstance(v, (list, tuple)):
        return tuple(_freeze(x) for x in v)
    if isinstance(v, (np.bool_, np.integer, np.floating)):
        return v.item()
    return v


def _items(x: Any, name: str, what: str) -> list[Any]:
    """The elements of a non-empty 1-D grid (a list, tuple, range or 1-D array; not a str, a mapping or a
    scalar)."""
    bad = (x is None or isinstance(x, (str, bytes, Mapping, bool, np.bool_))
           or (isinstance(x, np.ndarray) and x.ndim != 1) or not isinstance(x, Iterable))
    if bad:
        raise ValueError(f"{name} must be a non-empty 1-D sequence of {what}, got {_short(x)}")
    items = list(x)
    if not items:
        raise ValueError(f"{name} must not be empty (a grid of {what})")
    return items


def _no_repeats(values: list[Any], name: str) -> None:
    if len(set(values)) != len(values):
        raise ValueError(f"{name} must not repeat a value (each cell is fitted once), got {tuple(values)}")


def _int_grid(x: Any, name: str, *, lo: int, what: str) -> tuple[int, ...]:
    out: list[int] = []
    for v in _items(x, name, what):
        if isinstance(v, (bool, np.bool_)):
            raise ValueError(f"{name} must hold integers ({what}), got the bool {v!r}")
        try:
            iv = int(operator.index(v))
        except TypeError:
            raise ValueError(f"{name} must hold integers ({what}), got {_short(v)}") from None
        if iv < lo:
            rule = (" (at least one ARCH eps^2 term: p counts the ARCH lags in the arch index convention, "
                    "ERRATA MS-32)" if name == "p_grid" else "")
            raise ValueError(f"{name} entries must be >= {lo}{rule}, got {iv}")
        out.append(iv)
    _no_repeats(out, name)
    return tuple(out)


def _name_grid(x: Any, name: str, what: str) -> tuple[str, ...]:
    out: list[str] = []
    for v in _items(x, name, what):
        if not isinstance(v, str):
            raise ValueError(f"{name} must hold names ({what}), got {_short(v)}")
        out.append(v)
    _no_repeats(out, name)
    return tuple(out)


def _spec(garch: Any, name: str, **kw: Any) -> Any:
    """``garch.GarchSpec(**kw)``, its ValueError re-raised naming the grid ``name``."""
    try:
        return garch.GarchSpec(**kw)
    except ValueError as exc:
        raise ValueError(f"{name}: {exc}") from exc


# --------------------------------------------------------------------------------------------- #
# result
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class SpecSearchResult:
    """The BIC table of a GARCH specification search (module docstring).

    Per cell, (m,) read-only arrays in grid order: ``p``, ``o``, ``q`` (int), ``dist``, ``mean`` (str), ``loglik``,
    ``aic``, ``bic``, ``bic_pct`` (float, on decimal returns except ``bic_pct``), ``k`` (int), ``converged``,
    ``boundary`` (bool). ``argmin``: read-only {"p", "o", "q", "dist", "mean", "bic"} of the converged cell with
    the smallest BIC (None values and a NaN bic when no cell converged). ``n``: observations (every cell);
    ``convention``: ``CONVENTION`` (MS-32); ``measure`` "P"; ``units``; ``diagnostics`` (model_ids, params,
    nobs, codes, messages, boundary_params, persistence_at_bound, persistence, argmin_index, argmin_model_id,
    aic_argmin_index, delta_bic, excluded_from_argmin, n_converged, n_cells, grid, grid_axes, grid_shape,
    bic_pct_offset, pct_scale, ln_n, init, cov_type, fit, origin; ``code`` "no_converged_cell" when no cell
    converged). eq=False; outside R1 (a result object; scalars are Python ints / floats / str).
    """

    p: np.ndarray
    o: np.ndarray
    q: np.ndarray
    dist: np.ndarray
    mean: np.ndarray
    loglik: np.ndarray
    k: np.ndarray
    aic: np.ndarray
    bic: np.ndarray
    bic_pct: np.ndarray
    converged: np.ndarray
    boundary: np.ndarray
    argmin: Mapping[str, Any]
    n: int
    convention: str = CONVENTION
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        size: int | None = None
        for names, dtype in ((_INT_FIELDS, np.int64), (_FLOAT_FIELDS, np.float64), (_BOOL_FIELDS, np.bool_),
                             (_STR_FIELDS, str)):
            for name in names:
                a = np.array(getattr(self, name), dtype=dtype, copy=True)
                if a.ndim != 1 or a.size == 0:
                    raise ValueError(f"SpecSearchResult.{name} must be a non-empty 1-D array (one entry per "
                                     f"cell), got shape {a.shape}")
                if size is None:
                    size = a.size
                elif a.size != size:
                    raise ValueError(f"SpecSearchResult.{name} must have one entry per cell ({size}), got {a.size}")
                a.setflags(write=False)
                put(self, name, a)
        if not isinstance(self.argmin, Mapping) or set(self.argmin) != set(_ARGMIN_KEYS):
            raise ValueError(f"SpecSearchResult.argmin must be a mapping with the keys {_ARGMIN_KEYS}, got "
                             f"{_short(self.argmin)}")
        put(self, "argmin", MappingProxyType({key: self.argmin[key] for key in _ARGMIN_KEYS}))
        if isinstance(self.n, (bool, np.bool_)) or not isinstance(self.n, (int, np.integer)) or self.n < 1:
            raise ValueError(f"SpecSearchResult.n must be an int >= 1, got {_short(self.n)}")
        put(self, "n", int(self.n))
        if self.convention != CONVENTION:
            raise ValueError(f"SpecSearchResult.convention must be {CONVENTION!r} (ERRATA MS-32), got "
                             f"{_short(self.convention)}")
        put(self, "measure", validate_measure(self.measure))
        put(self, "units", MappingProxyType({str(k): str(v) for k, v in self.units.items()}))
        diag = _freeze(dict(self.diagnostics))
        shape = diag.get("grid_shape")
        if shape is not None and math.prod(shape) != size:
            raise ValueError(f"SpecSearchResult.diagnostics['grid_shape'] {shape} does not hold {size} cells")
        put(self, "diagnostics", diag)

    def as_grid(self, field: str) -> np.ndarray:
        """The per-cell ``field`` (one of ``CELL_FIELDS``) reshaped to ``diagnostics["grid_shape"]``, axes
        ``GRID_AXES`` = (mean, dist, o, p, q): a read-only view. ``as_grid("bic")[0, 0, 0]`` is the p × q BIC
        table of the first mean / dist / o (the heatmap of SPEC_DERIVATIVES_LAB §4 item 8)."""
        if not isinstance(field, str) or field not in CELL_FIELDS:
            raise ValueError(f"field must be one of {CELL_FIELDS}, got {_short(field)}")
        shape = self.diagnostics.get("grid_shape")
        if shape is None:
            raise ValueError("field: this result has no diagnostics['grid_shape'] (not built by spec_search)")
        return getattr(self, field).reshape(tuple(shape))


# --------------------------------------------------------------------------------------------- #
# the search
# --------------------------------------------------------------------------------------------- #
def spec_search(returns: Any, *, p_grid: Any = (1, 2), q_grid: Any = (0, 1, 2), o_grid: Any = (0,),
                dists: Any = ("normal",), means: Any = ("zero",)) -> SpecSearchResult:
    """Fit every (p, o, q, dist, mean) cell of the grid with ``dlab.volforecast.garch.fit`` on the same n
    observations of ``returns`` and rank the cells by BIC (module docstring; `arch` index convention, ERRATA
    MS-32: p = ARCH ε² lags ≥ 1, q = GARCH σ² lags).

    Returns a ``SpecSearchResult`` with per-cell ℓ, k, AIC = −2ℓ + 2k, BIC = −2ℓ + k ln n, bic_pct = BIC +
    2n ln 100 (GV-10), the convergence / boundary flags and the BIC argmin over the converged cells (the first
    cell in grid order on an exact tie). Grid errors raise ValueError naming the grid before any fit; returns
    errors raise ValueError naming ``returns`` (``garch.fit``'s rules).
    """
    from ..volforecast import garch as _garch           # inside the function only (contract EC11, §13.4)
    from ..volforecast.base import PCT_SCALE

    ps = _int_grid(p_grid, "p_grid", lo=1, what="ARCH lag counts p >= 1")
    qs = _int_grid(q_grid, "q_grid", lo=0, what="GARCH lag counts q >= 0")
    os_ = _int_grid(o_grid, "o_grid", lo=0, what="asymmetric lag counts o in {0, 1}")
    ds = _name_grid(dists, "dists", "innovation law names")
    ms = _name_grid(means, "means", "mean equation names")
    for name, values, key in (("p_grid", ps, "p"), ("q_grid", qs, "q"), ("dists", ds, "dist"),
                              ("means", ms, "mean")):
        for v in values:
            _spec(_garch, name, **{key: v})
    for o in os_:
        _spec(_garch, "o_grid", p=max(ps), o=o)
    specs = [_spec(_garch, "o_grid", p=p, o=o, q=q, dist=d, mean=m)
             for m in ms for d in ds for o in os_ for p in ps for q in qs]

    fits = [_garch.fit(returns, spec) for spec in specs]      # returns are validated by the first fit
    nobs = tuple(int(f.nobs) for f in fits)
    n = nobs[0]
    if any(v != n for v in nobs):                             # unreachable: every fit sees the same returns
        raise RuntimeError(f"spec_search: the cells were fitted on different samples {sorted(set(nobs))}")

    loglik = np.array([f.loglik for f in fits], dtype=np.float64)
    k = np.array([f.k for f in fits], dtype=np.int64)
    ln_n = math.log(n)
    aic = -2.0 * loglik + 2.0 * k
    bic = -2.0 * loglik + k * ln_n
    offset = 2.0 * n * math.log(PCT_SCALE)
    bic_pct = bic + offset
    converged = np.array([f.converged for f in fits], dtype=np.bool_)
    boundary_params = tuple(tuple(name for name, flag in f.boundary.items() if flag) for f in fits)
    at_bound = tuple(bool(f.diagnostics.get("persistence_at_bound", False)) for f in fits)
    boundary = np.array([bool(bp) or pb for bp, pb in zip(boundary_params, at_bound)], dtype=np.bool_)

    eligible = converged & np.isfinite(bic)
    model_ids = tuple(spec.model_id for spec in specs)
    diagnostics: dict[str, Any] = {
        "model_ids": model_ids,
        "params": tuple(f.params for f in fits),
        "nobs": nobs,
        "codes": tuple(f.diagnostics.get("code") for f in fits),
        "messages": tuple(str(f.diagnostics.get("message", "")) for f in fits),
        "boundary_params": boundary_params,
        "persistence_at_bound": at_bound,
        "persistence": tuple(float(f.persistence) for f in fits),
        "excluded_from_argmin": tuple(int(i) for i in np.flatnonzero(~eligible)),
        "n_converged": int(converged.sum()),
        "n_cells": len(specs),
        "grid": {"p_grid": ps, "q_grid": qs, "o_grid": os_, "dists": ds, "means": ms},
        "grid_axes": GRID_AXES,
        "grid_shape": (len(ms), len(ds), len(os_), len(ps), len(qs)),
        "bic_pct_offset": offset,
        "pct_scale": float(PCT_SCALE),
        "ln_n": ln_n,
        "init": "backcast",
        "cov_type": "robust",
        "fit": "dlab.volforecast.garch.fit (own QMLE, contract VF4; init 'backcast', VF3)",
        "origin": fits[0].origin,
    }
    if eligible.any():
        idx = np.flatnonzero(eligible)
        j = int(idx[np.argmin(bic[idx])])                     # numpy argmin: the first cell on an exact tie
        spec = specs[j]
        argmin = {"p": spec.p, "o": spec.o, "q": spec.q, "dist": spec.dist, "mean": spec.mean,
                  "bic": float(bic[j])}
        diagnostics["argmin_index"] = j
        diagnostics["argmin_model_id"] = model_ids[j]
        diagnostics["aic_argmin_index"] = int(idx[np.argmin(aic[idx])])
        diagnostics["delta_bic"] = np.where(eligible, bic - bic[j], np.nan)
    else:
        argmin = {**dict.fromkeys(_ARGMIN_KEYS[:-1]), "bic": math.nan}
        diagnostics["argmin_index"] = None
        diagnostics["argmin_model_id"] = None
        diagnostics["aic_argmin_index"] = None
        diagnostics["delta_bic"] = np.full(len(specs), np.nan)
        diagnostics["code"] = _NO_CONVERGED
    return SpecSearchResult(
        p=[s.p for s in specs], o=[s.o for s in specs], q=[s.q for s in specs],
        dist=[s.dist for s in specs], mean=[s.mean for s in specs],
        loglik=loglik, k=k, aic=aic, bic=bic, bic_pct=bic_pct, converged=converged, boundary=boundary,
        argmin=argmin, n=n, convention=CONVENTION, measure=fits[0].measure, units=_UNITS, diagnostics=diagnostics)
