"""The long-only global minimum-variance portfolio and the efficient frontier sweep with exact corners [M].

Purpose
    Algorithm C of SPEC_markowitz_1952 §6 (catalog MK.C08, MK.C09; contract MV4): the long-only GMV (the
    paper's attainable minimum-variance point; distinct from the unconstrained Σ⁻¹1/A of ``analytic``, MK-01)
    and the efficient frontier E ∈ [E_GMV(long-only), max μ] as a warm-started sweep of ``solvers`` target
    solves, with the corner portfolios localized exactly.

Method (contract MV4)
    * Grid: ``n_points`` (default 50, D7) linear in E on [E_GMV, max μ], or a strictly increasing ``e_grid`` in
      [min μ, max μ] (outside raises naming e_grid with the range; points below E_GMV are feasible but
      ``efficient=False``). Each point is warm-started from the previous one; retries from equal weights and the
      previous corner (MV3 d).
    * The endpoint E = max μ is **never** solved with the target equality (ERRATA MK-25): it is the GMV
      restricted to argmax μ (one asset → that vertex; a tie → the minimum-variance mix of the tied assets,
      ``tie`` flagged, MK-13), status "endpoint". A grid point at E_GMV reuses the GMV solution.
    * Corners: from the support changes between consecutive polished points, localized exactly on the affine
      piece x_S(Ẽ) = a + bẼ of the polished support (no bisection): at the piece's upper end the binding bound
      (an asset whose weight reaches 0 leaves) or slack (an asset whose KKT slack reaches 0 enters) defines the
      next support — one critical-line step — repeated until the next polished point's support (and finally
      max μ) is reached. ``diagnostics["corners_complete"]`` is False when a step cannot be resolved.
    * Degenerate cases: equal μ (footnote 9) → the GMV as a single point, ``degenerate=True``; a GMV that already
      has the maximal mean → the single endpoint.
    * Conditioning (MV5): cond(Σ) > ``cond_warn`` (1e10, scale-invariant) records an advisory warning in
      diagnostics (never ``warnings.warn``).

Units
    E decimal per input period; V decimal² per period; weights fractions.

Measures
    The inputs' label ("P" or "P-forecast:<model>") on every point and result.

Performance (MK-09)
    ≈ 0.1 s per point at N = 50 with SLSQP (a 50-point frontier ≈ 5 s); N ≤ 12 can use ``method="active_set"``.

Sources: SPEC_markowitz_1952 §3.3, §3.4 (corner portfolios), §6 Algorithm C, §9.3.3–§9.3.5; catalog MK.C08,
MK.C09; plan §7 "Markowitz solver", D7; Phase 8 contract §0.3 MV3, MV4, MV5, §4.1; ERRATA MK-01, MK-07, MK-08,
MK-13, MK-16, MK-21, MK-23, MK-25.

Limitations
    Long-only, fully invested only (``long_only=False`` raises naming long_only: MK.C14 Deferred, MK-23). Corner
    localization relies on polished points; an unpolished stretch is bridged by critical-line steps and flagged
    when a step fails. Σ singular on a support (non-unique minimizers) can make E_GMV ill-defined (MK-07).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .solvers import (
    E_RTOL,
    FTOL,
    KKT_TOL,
    MAXITER,
    W_TOL,
    _endpoint,
    _exact_gmv,
    _exact_point,
    _iterative_point,
    _Piece,
    _point,
    _Problem,
    _assemble,
    _check_method,
    _corners_from_pieces,
    _require_inputs,
    degenerate_mu,
)
from .types import FrontierPoint, FrontierResult, int_scalar, real_array, real_scalar

__all__ = ["gmv", "efficient_frontier", "COND_WARN"]

COND_WARN = 1e10


def _cond_note(inp, cond_warn: float) -> str | None:
    cond = float(inp.diagnostics.get("cond", math.inf))
    if cond > cond_warn:
        return (f"cond(Sigma) = {cond:.3g} > {cond_warn:g}: weights are ill-determined (advisory; the KKT check "
                "still applies)")
    return None


def gmv(inputs: Any, *, method: str = "slsqp", cond_warn: Any = COND_WARN) -> FrontierPoint:
    """The long-only, fully invested global minimum-variance portfolio (catalog MK.C08).

    min x'Σx s.t. 1'x = 1, x ≥ 0. ``method`` "slsqp" (normalized SLSQP + polish + KKT), "active_set" (exact
    enumeration, N ≤ 12) or "cvxpy" (the ``opt`` extra). ``E_target`` is None; ``efficient`` True; cond(Σ) above
    ``cond_warn`` is recorded in ``diagnostics["warnings"]``. Outside R1.
    """
    inp = _require_inputs(inputs)
    method = _check_method(method, inp.n)
    cw = real_scalar(cond_warn, "cond_warn", lo=0.0, lo_open=True)
    prob = _Problem(inp.mu, inp.sigma)
    note = _cond_note(inp, cw)
    extra = {"warnings": (note,) if note else (), "cond": float(inp.diagnostics.get("cond", math.inf))}
    if method == "active_set":
        p = _exact_gmv(prob, inp, w_tol=W_TOL)
        if note:
            diag = dict(p.diagnostics)
            diag.update(extra)
            return _point(prob, inp, None, np.asarray(p.x), p.status, efficient=True, w_tol=W_TOL,
                          diagnostics=diag)
        return p
    return _iterative_point(prob, inp, None, method=method, x0=None, corner=None, w_tol=W_TOL, ftol=FTOL,
                            maxiter=MAXITER, kkt_tol=KKT_TOL, efficient=True, extra=extra)


def _walk_corners(prob: _Problem, gmv_pt: FrontierPoint, interior, endpoint: FrontierPoint):
    """(pieces, complete) along the efficient branch from the GMV through the polished interior points to max μ
    (module docstring, "Corners")."""
    egn = prob.en(gmv_pt.E)
    emax = prob.en(prob.mu_max)
    tol = 1e-9
    pieces: list[_Piece] = []
    complete = True
    cur = prob.piece(gmv_pt.support) if len(gmv_pt.support) >= 2 else None
    if cur is not None and not (cur.lo <= egn + 1e-7 and cur.hi > egn + 1e-12):
        cur = None
    if cur is not None:
        pieces.append(cur)
    for p in interior:
        if p.status != "polished":
            continue
        S = tuple(p.support)
        En = prob.en(p.E)
        if cur is None:
            cand = prob.piece(S)
            if cand is None or not (cand.lo - 1e-7 <= En <= cand.hi + 1e-7):
                complete = False
                continue
            if cand.lo > egn + 1e-7:
                complete = False                       # a stretch between the GMV and this point is unresolved
            cur = _Piece(cand.support, max(cand.lo, egn), cand.hi, cand.a, cand.b, cand.nu, cand.g, cand.s0,
                         cand.s1)
            pieces.append(cur)
            continue
        steps = 0
        while cur.support != S and cur.hi < En + tol and steps <= 2 * prob.n:
            nxt = prob.next_piece(cur)
            if nxt is None:
                break
            cur = nxt
            pieces.append(cur)
            steps += 1
        if cur.support != S:
            complete = False
            cand = prob.piece(S)
            if cand is not None and cand.lo - 1e-7 <= En <= cand.hi + 1e-7:
                cur = cand
                pieces.append(cur)
    steps = 0
    while cur is not None and cur.hi < emax - tol and steps <= 2 * prob.n:
        nxt = prob.next_piece(cur)
        if nxt is None:
            complete = False
            break
        cur = nxt
        pieces.append(cur)
        steps += 1
    if cur is None or cur.hi < emax - tol:
        complete = False
    return pieces, complete


def _grid(e_grid: Any, n_points: Any, lo: float, hi: float, mu_min: float, mu_max: float, tolE: float):
    if e_grid is None:
        n = int_scalar(n_points, "n_points", lo=2)
        return np.linspace(lo, hi, n)
    g = real_array(e_grid, "e_grid")
    if g.ndim != 1 or g.size == 0:
        raise ValueError(f"e_grid must be a non-empty 1-D array, got shape {g.shape}")
    if g.size > 1 and not np.all(np.diff(g) > 0.0):
        raise ValueError("e_grid must be strictly increasing")
    if g[0] < mu_min - tolE or g[-1] > mu_max + tolE:
        raise ValueError(f"e_grid must lie in the feasible long-only range [min mu, max mu] = [{mu_min!r}, "
                         f"{mu_max!r}], got [{float(g[0])!r}, {float(g[-1])!r}]")
    return g


def efficient_frontier(inputs: Any, *, n_points: Any = 50, e_grid: Any = None, method: str = "slsqp",
                       long_only: bool = True) -> FrontierResult:
    """The long-only efficient frontier (catalog MK.C09; module docstring).

    ``n_points`` (≥ 2) linear in E on [E_GMV, max μ] unless ``e_grid`` (strictly increasing, within
    [min μ, max μ]) is given; ``method`` "slsqp" | "active_set" (N ≤ 12) | "cvxpy"; ``long_only=False`` raises
    naming long_only (MK.C14 Deferred). Returns a ``FrontierResult`` (points ascending in E_target, corners
    E_GMV … max μ, the GMV and the endpoint). Outside R1.
    """
    inp = _require_inputs(inputs)
    if not isinstance(long_only, (bool, np.bool_)):
        raise ValueError(f"long_only must be a bool, got {long_only!r}")
    if not long_only:
        raise ValueError("long_only=False is out of scope in Phase 8 (long / short and box bounds are catalog "
                         "MK.C14, Deferred; the unbounded short frontier is analytic.unconstrained_frontier, "
                         "ERRATA MK-23)")
    method = _check_method(method, inp.n)
    prob = _Problem(inp.mu, inp.sigma)
    g0 = gmv(inp, method=method)
    note = _cond_note(inp, COND_WARN)
    diag: dict[str, Any] = {"cond": float(inp.diagnostics.get("cond", math.inf)),
                            "warnings": (note,) if note else (), "method": method}
    tolE = E_RTOL * max(prob.ptp, abs(prob.mu_max), 1e-300)
    if degenerate_mu(prob):
        if e_grid is not None:
            _grid(e_grid, n_points, prob.mu_min, prob.mu_max, prob.mu_min, prob.mu_max, tolE)
        diag["degenerate"] = "equal mu (footnote 9): every portfolio has the same E; the frontier is the GMV"
        corners = {"E": (g0.E,), "x": (g0.x,), "V": (g0.V,), "supports": ()}
        return _assemble(prob, inp, (g0,), gmv=g0, endpoint=None, corners=corners, degenerate=True,
                         method=method, diagnostics=diag)
    if g0.status == "failed":
        diag["failure"] = "the GMV failed the KKT check; no grid can be formed"
        corners = {"E": (), "x": (), "V": (), "supports": ()}
        return _assemble(prob, inp, (g0,), gmv=g0, endpoint=None, corners=corners, degenerate=False,
                         method=method, diagnostics=diag)
    endpoint = _endpoint(prob, inp, "max", w_tol=W_TOL, ftol=FTOL, maxiter=MAXITER)
    e_gmv = g0.E
    if e_gmv >= prob.mu_max - tolE:
        diag["single_point"] = "the long-only GMV already has the maximal mean"
        corners = {"E": (endpoint.E_target,), "x": (endpoint.x,), "V": (endpoint.V,), "supports": ()}
        return _assemble(prob, inp, (endpoint,), gmv=g0, endpoint=endpoint, corners=corners, degenerate=False,
                         method=method, diagnostics=diag)
    grid = _grid(e_grid, n_points, e_gmv, prob.mu_max, prob.mu_min, prob.mu_max, tolE)
    pieces_exact = prob.enumerate_pieces() if method == "active_set" else None
    points: list[FrontierPoint] = []
    prev_x = None
    last_corner = None
    prev_support = None
    for E in grid:
        E = float(E)
        eff = bool(E >= e_gmv - tolE)
        if abs(E - prob.mu_max) <= tolE:
            pt = endpoint
        elif abs(E - e_gmv) <= tolE:
            pt = FrontierPoint(E_target=E, x=g0.x, E=g0.E, V=g0.V, sigma=g0.sigma, support=g0.support,
                               status=g0.status, kkt=g0.kkt, efficient=True, assets=g0.assets, measure=g0.measure,
                               units=g0.units, diagnostics={**dict(g0.diagnostics), "reused": "gmv"})
        elif abs(E - prob.mu_min) <= tolE:
            pt = _endpoint(prob, inp, "min", w_tol=W_TOL, ftol=FTOL, maxiter=MAXITER)
        elif method == "active_set":
            pt = _exact_point(prob, inp, E, pieces_exact, w_tol=W_TOL, efficient=eff)
        else:
            pt = _iterative_point(prob, inp, E, method=method, x0=prev_x, corner=last_corner, w_tol=W_TOL,
                                  ftol=FTOL, maxiter=MAXITER, kkt_tol=KKT_TOL, efficient=eff)
        points.append(pt)
        if pt.status != "failed":
            if prev_support is not None and tuple(pt.support) != prev_support:
                last_corner = np.asarray(pt.x)
            prev_support = tuple(pt.support)
            prev_x = np.asarray(pt.x)
    if method == "active_set":
        egn = prob.en(e_gmv)
        pieces = [_Piece(p.support, max(p.lo, egn), p.hi, p.a, p.b, p.nu, p.g, p.s0, p.s1)
                  for p in pieces_exact if p.hi > egn + 1e-12]
        complete = True
    else:
        interior = [p for p in points if p.efficient and p.status == "polished" and p.E_target is not None
                    and e_gmv + tolE < p.E_target < prob.mu_max - tolE]
        pieces, complete = _walk_corners(prob, g0, interior, endpoint)
    diag["corners_complete"] = bool(complete)
    diag["n_corner_pieces"] = len(pieces)
    corners = _corners_from_pieces(prob, g0, endpoint, pieces) if pieces else \
        {"E": (g0.E,), "x": (g0.x,), "V": (g0.V,), "supports": ()}
    return _assemble(prob, inp, points, gmv=g0, endpoint=endpoint, corners=corners, degenerate=False,
                     method=method, diagnostics=diag)

