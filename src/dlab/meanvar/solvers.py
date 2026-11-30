"""Long-only mean-variance solvers: normalized SLSQP + active-set polish + KKT verification, and the exact
parametric active-set enumeration [M] [R-exact].

Purpose
    The QP layer of Algorithm C of SPEC_markowitz_1952 §6 (catalog MK.C07; contract MV3): the minimum-variance
    long-only portfolio at a target mean,

        min x'Σx  s.t.  1'x = 1,  μ'x = E,  x ≥ 0,

    solved so that a reported success is never a point that fails the KKT conditions (ERRATA MK-08, MK-25), and
    an exact enumeration of the parametric active sets for N ≤ 12 (the oracle-grade reference of the frontier).

Method (contract MV3 (a)–(f))
    (a) Normalization: Σ̃ = Σ/(trace Σ/N), μ̃ = (μ − mean μ)/ptp μ, Ẽ = (E − mean μ)/ptp μ (same feasible set).
    (b) SLSQP (``scipy.optimize.minimize``) with analytic jacobians (2Σ̃x and the constraint gradients),
        ``ftol=1e-12``, ``maxiter=1000``, bounds (0, None), every keyword explicit, under the warning-safety
        pattern (``np.errstate(all="ignore")`` and ``warnings.catch_warnings(record=True)``; the messages go to
        diagnostics, no RuntimeWarning is emitted).
    (c) Active-set polish: support S = {x_i > w_tol = 1e-8}; solve the equality KKT system on S
        [Σ̃_SS −1 −μ̃_S; 1' 0 0; μ̃_S' 0 0][x_S; ν̃; γ̃] = [0; 1; Ẽ] with ``numpy.linalg.solve``; a negative x_S
        drops that asset, a violated off-support slack (Σ̃x)_j − ν̃ − γ̃μ̃_j < −1e-10·Ṽ adds it (a bounded
        primal-dual active-set loop, no cycling); accepted when primal and dual feasible and the original-unit
        KKT residuals are at rounding level → status "polished". A support whose KKT system is singular (a
        rank-deficient Σ, e.g. ``from_returns`` with T ≤ N, MK-14) is first reduced Carathéodory-style along the
        null directions of the reduced Hessian (they leave x'Σx, the budget and the target unchanged) to a
        non-singular sub-support (review R2-1).
    (d) KKT residuals of every returned point (``kkt_residuals``): relative stationarity max|((Σx) − ν1 − γμ)_S|/V
        with ν, γ by least squares on S, dual infeasibility max(0, −min_{j∉S} slack_j)/V, |1'x − 1|,
        |μ'x − E|/ptp μ, max(0, −x); the stationarity and slack residuals are taken net of the floating-point
        bound 8(N + 2)·eps·max(|Σ||x|) of forming Σx, so a zero-variance optimum (V = 0, the floored denominator)
        is not rejected for rounding (review R2-1). A raw point with stationarity or dual infeasibility above ``kkt_tol`` (1e-4)
        is rejected; retries from a fresh equal-weight start, then from the previous corner (frontier sweeps);
        if every attempt fails the status is "failed" with NaN weights.
    (e) ``method="active_set"`` / ``exact_frontier``: every support S (2^N − 1 of them, N ≤ 12) with its affine
        KKT solution x_S(Ẽ) = a + bẼ, ν(Ẽ), γ(Ẽ) and the Ẽ-interval on which x ≥ 0 and the off-support slacks are
        ≥ 0; the GMV by enumeration of the supports of the γ-free system. Above N = 12 ``method="active_set"``
        raises naming method.
    (f) ``method="cvxpy"``: through ``require_extra("cvxpy")`` (the ``opt`` extra), then the same polish / KKT.
    Endpoints (MK-25, MK-13): E = max μ is never solved with the target equality (LICQ fails there and SLSQP can
    report a false success): it is the GMV restricted to argmax μ (one asset → that vertex; a tie → the
    minimum-variance mix of the tied assets, flagged), status "endpoint". E = min μ likewise (argmin μ).
    Efficiency of a single target point: γ ≥ 0 (the target multiplier; E_GMV is where γ = 0), tolerance
    −1e-9 in normalized units.

Units
    μ, E decimal per input period; V decimal² per period; ν in V units, γ in V per unit of E; normalized
    quantities are dimensionless. Tolerances: w_tol on weights (fractions), kkt_tol relative to V.

Measures
    Every FrontierPoint / FrontierResult carries the inputs' label ("P" or "P-forecast:<model>").

Performance (MK-09; contract MV-G22)
    One cold normalized SLSQP solve at N = 100 takes ≈ 0.04 s on scipy 1.18 (ERRATA quotes 0.33 s unnormalized).
    The enumeration costs 2^N small solves (≈ 0.1 s at N = 12).

Sources: SPEC_markowitz_1952 §3.3, §3.9.1, §6 Algorithm C; catalog MK.C07, MK.C08, MK.C09; plan §7 "Markowitz
solver"; Phase 8 contract §0.3 MV3, MV4, §4.1; ERRATA MK-07, MK-08, MK-09, MK-13, MK-16, MK-21, MK-25.

Limitations
    The enumeration assumes Σ positive definite on every support (singular supports are skipped); it is
    exponential in N (N ≤ 12). The E = max μ endpoint with more than 12 tied assets uses an SLSQP sub-problem whose
    result is KKT-verified on the tied pool (status "failed" with NaN weights and ``diagnostics["failure"]``
    otherwise; review R2-2). SLSQP weights are accurate to ≈ √(ftol/λ_min) before the polish (MK-08); the
    polish needs a correctly identified support up to the bounded active-set repair. ``long_only=False`` is out of
    scope (MK.C14 Deferred). The cvxpy backend is untested in CI (the extra is installed in neither venv).
"""
from __future__ import annotations

import itertools
import math
import warnings
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize

from .types import (
    FrontierPoint,
    units_for,
    FrontierResult,
    MeanVarInputs,
    int_scalar,
    real_array,
    real_scalar,
)

__all__ = ["solve_target", "kkt_residuals", "exact_frontier", "METHODS", "W_TOL", "KKT_TOL",
           "ACTIVE_SET_MAX_N"]

METHODS = ("slsqp", "active_set", "cvxpy")
W_TOL = 1e-8
KKT_TOL = 1e-4
FTOL = 1e-12
MAXITER = 1000
ACTIVE_SET_MAX_N = 12
#: dual feasibility of the polish, relative to the normalized variance (contract MV3 c)
DUAL_RTOL = 1e-10
#: residual bounds a polished point must meet in original units (rounding level)
POLISH_STAT_TOL = 1e-9
#: relative tie / endpoint tolerance on μ (scale ptp μ)
E_RTOL = 1e-12
#: efficiency of a single target point: normalized γ̃ ≥ −GAMMA_TOL
GAMMA_TOL = 1e-9
#: feasibility of a raw SLSQP point (budget, target / ptp μ, negativity)
RAW_FEAS_TOL = 1e-8
#: null directions of the reduced Hessian in ``_Problem.reduce_support`` (relative eigenvalue)
NULL_RTOL = 1e-12


def _round_bound(abs_sigma: np.ndarray, x: np.ndarray) -> float:
    """Floating-point bound on a residual of Σx − ν1 − γμ: 8(N + 2)·eps·max_i (|Σ||x|)_i (the dot-product
    error bound γ_N(|Σ||x|) with headroom for the multiplier fit). Residuals at or below it are rounding."""
    n = x.size
    return float(8.0 * (n + 2) * np.finfo(np.float64).eps * float(np.max(abs_sigma @ np.abs(x))))


# --------------------------------------------------------------------------------------------- #
# the normalized problem
# --------------------------------------------------------------------------------------------- #
class _Piece:
    """Affine KKT solution on one support in normalized units: x(Ẽ) = a + bẼ, ν̃ = nu[0] + nu[1]Ẽ,
    γ̃ = g[0] + g[1]Ẽ, off-support slacks s0 + s1Ẽ, valid on [lo, hi]."""

    __slots__ = ("support", "lo", "hi", "a", "b", "nu", "g", "s0", "s1")

    def __init__(self, support, lo, hi, a, b, nu, g, s0, s1):
        self.support = tuple(int(i) for i in support)
        self.lo, self.hi = float(lo), float(hi)
        self.a, self.b, self.nu, self.g, self.s0, self.s1 = a, b, nu, g, s0, s1

    def x(self, En: float) -> np.ndarray:
        return self.a + self.b * En


class _Problem:
    """(μ, Σ) with the contract MV3 (a) normalization and the KKT linear algebra in normalized units."""

    def __init__(self, mu: np.ndarray, sigma: np.ndarray):
        self.mu = np.asarray(mu, dtype=np.float64)
        self.sigma = np.asarray(sigma, dtype=np.float64)
        self.n = self.mu.size
        tr = float(np.trace(self.sigma))
        self.c = tr / self.n if tr > 0.0 else 1.0
        self.Sn = self.sigma / self.c
        self.mbar = float(self.mu.mean())
        self.ptp = float(np.ptp(self.mu))
        self.p = self.ptp if self.ptp > 0.0 else 1.0
        self.mun = (self.mu - self.mbar) / self.p
        self.mu_max = float(self.mu.max())
        self.mu_min = float(self.mu.min())

    # unit maps
    def en(self, E: float) -> float:
        return (E - self.mbar) / self.p

    def e(self, En: float) -> float:
        return self.mbar + self.p * En

    def gamma_orig(self, gn: float) -> float:
        return self.c * gn / self.p

    def nu_orig(self, nun: float, gn: float) -> float:
        return self.c * nun - self.gamma_orig(gn) * self.mbar

    # KKT systems
    def _K(self, S: Sequence[int], target: bool, Sn: np.ndarray | None = None) -> np.ndarray:
        Sn = self.Sn if Sn is None else Sn
        k = len(S)
        m = k + 1 + int(target)
        K = np.zeros((m, m))
        K[:k, :k] = Sn[np.ix_(S, S)]
        K[:k, k] = -1.0
        K[k, :k] = 1.0
        if target:
            K[:k, k + 1] = -self.mun[list(S)]
            K[k + 1, :k] = self.mun[list(S)]
        return K

    def solve_support(self, S: Sequence[int], En: float | None):
        """(x (n,), ν̃, γ̃) of the equality KKT system on S (γ̃ = 0 without a target) or None if singular."""
        S = list(S)
        k = len(S)
        target = En is not None
        if k == 0 or (target and (k < 2 or float(np.ptp(self.mun[S])) == 0.0)):
            return None
        K = self._K(S, target)
        rhs = np.zeros(K.shape[0])
        rhs[k] = 1.0
        if target:
            rhs[k + 1] = En
        try:
            with np.errstate(all="ignore"):
                z = np.linalg.solve(K, rhs)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(z)) or np.max(np.abs(K @ z - rhs)) > 1e-9 * (1.0 + np.max(np.abs(rhs))):
            return None
        x = np.zeros(self.n)
        x[S] = z[:k]
        return x, float(z[k]), float(z[k + 1]) if target else 0.0

    def reduce_support(self, S: Sequence[int], x: np.ndarray, En: float | None) -> list[int]:
        """Carathéodory reduction of a support whose equality KKT system is singular (rank-deficient Σ̃_SS on the
        constraint null space, e.g. a sample Σ with T ≤ N; review R2-1). Directions d with Σ̃_SS d = 0, 1'd = 0
        (and μ̃_S'd = 0) leave x'Σ̃x, the budget and the target unchanged; moving the (clipped) point along one
        until a weight reaches 0 drops that asset. Repeats until the reduced Hessian Z'Σ̃_SS Z is non-singular
        (relative eigenvalue tolerance ``NULL_RTOL``). The exact solve on the returned support follows in
        ``polish`` (which still checks primal / dual feasibility)."""
        S = [int(i) for i in S]
        xs = np.clip(np.asarray(x, dtype=np.float64)[S], 0.0, None)
        m = 1 + int(En is not None)
        while len(S) > m:
            A = np.vstack([np.ones(len(S))] + ([self.mun[S]] if En is not None else []))
            _, sv_, vt = np.linalg.svd(A)
            r = int(np.sum(sv_ > 1e-12 * sv_.max()))
            Z = vt[r:].T
            if Z.shape[1] == 0:
                break
            H = Z.T @ self.Sn[np.ix_(S, S)] @ Z
            w, U = np.linalg.eigh(0.5 * (H + H.T))
            null = w <= NULL_RTOL * max(float(np.abs(w).max()), 1.0)
            if not null.any():
                break
            d = Z @ U[:, int(np.flatnonzero(null)[0])]
            best = None
            for sgn in (1.0, -1.0):
                dd = sgn * d
                neg = dd < -1e-14 * float(np.abs(d).max())
                if not neg.any():
                    continue
                ratios = xs[neg] / -dd[neg]
                i = int(np.argmin(ratios))
                if best is None or ratios[i] < best[0]:
                    best = (float(ratios[i]), int(np.flatnonzero(neg)[i]), dd)
            if best is None:
                break
            t, i, dd = best
            xs = np.clip(xs + t * dd, 0.0, None)
            S.pop(i)
            xs = np.delete(xs, i)
        return S

    def polish(self, x_raw: np.ndarray, En: float | None, w_tol: float):
        """Contract MV3 (c): (x, ν̃, γ̃, support) of the exact KKT point near ``x_raw`` or None. A support whose
        KKT system is singular is first reduced (``reduce_support``; review R2-1)."""
        S = [int(i) for i in np.flatnonzero(x_raw > w_tol)]
        xcur = np.asarray(x_raw, dtype=np.float64)
        seen: set[tuple[int, ...]] = set()
        absS = np.abs(self.Sn)
        for _ in range(4 * self.n + 4):
            key = tuple(S)
            if not S or key in seen:
                return None
            seen.add(key)
            sol = self.solve_support(S, En)
            if sol is None:
                R = self.reduce_support(S, xcur, En)
                if len(R) == len(S):
                    return None
                S = R
                continue
            x, nun, gn = sol
            xcur = x
            xs = x[S]
            if xs.min() < 0.0:
                S.remove(S[int(np.argmin(xs))])
                continue
            Vn = float(x @ self.Sn @ x)
            slack = self.Sn @ x - nun - gn * self.mun
            off = np.ones(self.n, dtype=bool)
            off[S] = False
            if off.any():
                # dual feasibility relative to Ṽ, net of the floating-point bound of forming Σ̃x (review R2-1:
                # at Ṽ = 0 a rounding-level slack is not a violation)
                rb = _round_bound(absS, x)
                j = int(np.flatnonzero(off)[np.argmin(slack[off])])
                if slack[j] < -DUAL_RTOL * max(Vn, 1e-300) - rb:
                    S = sorted(S + [j])
                    continue
            return x, nun, gn, tuple(S)
        return None

    def piece(self, S: Sequence[int]) -> _Piece | None:
        """The affine KKT piece on support S (≥ 2 assets with non-constant μ̃_S) with its feasibility interval
        (lo > hi when empty); None when the system is singular."""
        S = [int(i) for i in S]
        k = len(S)
        if k < 2 or float(np.ptp(self.mun[S])) == 0.0:
            return None
        K = self._K(S, True)
        R = np.zeros((k + 2, 2))
        R[k, 0] = 1.0
        R[k + 1, 1] = 1.0
        try:
            with np.errstate(all="ignore"):
                Z = np.linalg.solve(K, R)
        except np.linalg.LinAlgError:
            return None
        if not np.all(np.isfinite(Z)):
            return None
        a = np.zeros(self.n)
        b = np.zeros(self.n)
        a[S] = Z[:k, 0]
        b[S] = Z[:k, 1]
        nu = (float(Z[k, 0]), float(Z[k, 1]))
        g = (float(Z[k + 1, 0]), float(Z[k + 1, 1]))
        s0 = self.Sn @ a - nu[0] - g[0] * self.mun
        s1 = self.Sn @ b - nu[1] - g[1] * self.mun
        lo, hi = float(self.mun[S].min()), float(self.mun[S].max())
        off = np.ones(self.n, dtype=bool)
        off[S] = False
        cons = [(a[i], b[i]) for i in S] + [(s0[j], s1[j]) for j in np.flatnonzero(off)]
        for c0, c1 in cons:
            if abs(c1) < 1e-14:
                if c0 < -1e-12:
                    return _Piece(S, 1.0, 0.0, a, b, nu, g, s0, s1)
                continue
            e = -c0 / c1
            if c1 > 0.0:
                lo = max(lo, e)
            else:
                hi = min(hi, e)
        return _Piece(S, lo, hi, a, b, nu, g, s0, s1)

    def next_piece(self, cur: _Piece, tol: float = 1e-9) -> _Piece | None:
        """One critical-line step at Ẽ = cur.hi: assets whose weight reaches 0 leave, assets whose slack reaches
        0 enter; the new piece must start at cur.hi (to 1e-7) and extend beyond it."""
        hi = cur.hi
        S = set(cur.support)
        leaving = {i for i in cur.support if cur.b[i] < 0.0 and abs(-cur.a[i] / cur.b[i] - hi) <= tol}
        entering = {j for j in range(self.n) if j not in S and cur.s1[j] < 0.0
                    and abs(-cur.s0[j] / cur.s1[j] - hi) <= tol}
        new = sorted((S - leaving) | entering)
        if tuple(new) == cur.support:
            return None
        nxt = self.piece(new)
        if nxt is None or abs(nxt.lo - hi) > 1e-7 or nxt.hi <= hi + 1e-12:
            return None
        return nxt

    def enumerate_pieces(self) -> list[_Piece]:
        """Every non-empty feasible piece over [min μ̃, max μ̃] (contract MV3 e), sorted by lo."""
        out = []
        for k in range(2, self.n + 1):
            for sup in itertools.combinations(range(self.n), k):
                p = self.piece(sup)
                if p is not None and p.hi > p.lo + 1e-12:
                    out.append(p)
        out.sort(key=lambda p: p.lo)
        return out

    def gmv_enumerate(self, pool: Sequence[int] | None = None):
        """(x, ν̃, support) of the long-only GMV by enumeration of supports within ``pool`` (others held at 0)."""
        pool = tuple(range(self.n)) if pool is None else tuple(int(i) for i in pool)
        best = None
        for k in range(1, len(pool) + 1):
            for sup in itertools.combinations(pool, k):
                sol = self.solve_support(sup, None)
                if sol is None:
                    continue
                x, nun, _ = sol
                if x.min() < -1e-14:
                    continue
                slack = self.Sn @ x - nun
                if any(slack[j] < -1e-13 * max(1.0, abs(nun)) for j in pool if j not in sup):
                    continue
                Vn = float(x @ self.Sn @ x)
                if best is None or Vn < best[0] - 1e-18:
                    best = (Vn, np.where(x < 0.0, 0.0, x), nun, tuple(sup))
        if best is None:
            return None
        return best[1], best[2], best[3]


# --------------------------------------------------------------------------------------------- #
# KKT residuals
# --------------------------------------------------------------------------------------------- #
def _kkt(x: np.ndarray, mu: np.ndarray, sigma: np.ndarray, E: float | None, w_tol: float = W_TOL) -> dict:
    nan = math.nan
    if not np.all(np.isfinite(x)):
        return {"stationarity": nan, "dual_infeasibility": nan, "budget": nan, "target": nan, "negativity": nan,
                "nu": nan, "gamma": nan, "V": nan, "support": ()}
    g = sigma @ x
    V = float(x @ g)
    sup = x > w_tol
    budget = float(abs(x.sum() - 1.0))
    ptp = float(np.ptp(mu))
    target = 0.0 if E is None else float(abs(mu @ x - E) / (ptp if ptp > 0.0 else 1.0))
    neg = float(max(0.0, -float(x.min())))
    support = tuple(int(i) for i in np.flatnonzero(sup))
    if not sup.any():
        return {"stationarity": nan, "dual_infeasibility": nan, "budget": budget, "target": target,
                "negativity": neg, "nu": nan, "gamma": nan, "V": V, "support": support}
    denom = max(V, 1e-12 * float(np.trace(sigma)) / sigma.shape[0], 1e-300)
    use_gamma = E is not None and float(np.ptp(mu[sup])) > 0.0
    M = np.column_stack([np.ones(mu.size)] + ([mu] if use_gamma else []))
    coef = np.linalg.lstsq(M[sup], g[sup], rcond=None)[0]
    r = g - M @ coef
    # residuals net of the floating-point bound of forming Σx (review R2-1: at V = 0 a rounding-level residual
    # divided by the floored V is not a KKT violation)
    rb = _round_bound(np.abs(sigma), x)
    r = np.sign(r) * np.maximum(np.abs(r) - rb, 0.0)
    stat = float(np.max(np.abs(r[sup])) / denom)
    gamma = float(coef[1]) if use_gamma else 0.0
    off = ~sup
    if not off.any():
        dual = 0.0
    elif E is not None and not use_gamma:
        # μ constant (= m) on S (the E = max μ / min μ endpoints): γ is not identified by stationarity. With
        # ν + γm held at its fitted value, slack_j(γ) = r_j + γ(m − μ_j); minimize the worst violation over γ
        # exactly (a convex piecewise-linear function: the optimum is at a hinge or a pairwise crossing).
        d = float(mu[sup][0]) - mu[off]
        r0 = r[off]
        cands = [0.0] + [float(-r0[i] / d[i]) for i in range(d.size) if d[i] != 0.0]
        cands += [float((r0[j] - r0[i]) / (d[i] - d[j])) for i in range(d.size) for j in range(i + 1, d.size)
                  if d[i] != d[j]]
        worst = [max(0.0, -float(np.min(r0 + c * d))) for c in cands]
        i_best = int(np.argmin(worst))
        gamma = cands[i_best]
        dual = worst[i_best] / denom
    else:
        dual = float(max(0.0, -float(r[off].min())) / denom)
    return {"stationarity": stat, "dual_infeasibility": dual, "budget": budget, "target": target,
            "negativity": neg, "nu": float(coef[0]), "gamma": gamma, "V": V, "support": support}


def kkt_residuals(x: Any, inputs: Any, *, E: Any = None) -> Mapping[str, Any]:
    """KKT residuals of a long-only point (contract MV3 d; module docstring).

    ``x`` (N,) weights; ``E`` the target mean (None for the GMV problem: γ = 0). Returns a read-only mapping:
    stationarity (relative to V), dual_infeasibility (relative to V), budget |1'x − 1|, target |μ'x − E|/ptp μ,
    negativity max(0, −x), nu, gamma (fitted multipliers; at an endpoint, where μ is constant on the support, γ
    minimizes the dual infeasibility exactly), V, support (x_i > 1e-8). V in the denominators is floored at
    1e-12·trace(Σ)/N; residuals are net of the rounding bound 8(N + 2)·eps·max(|Σ||x|). NaN weights give NaN
    residuals.
    """
    inp = _require_inputs(inputs)
    w = real_array(x, "x", allow_nan=True)
    if w.shape != (inp.n,):
        raise ValueError(f"x must have shape ({inp.n},), got {w.shape}")
    e = None if E is None else real_scalar(E, "E")
    return MappingProxyType(_kkt(w, np.asarray(inp.mu), np.asarray(inp.sigma), e))


# --------------------------------------------------------------------------------------------- #
# SLSQP (contract MV3 b) and the point drivers
# --------------------------------------------------------------------------------------------- #
def _run_slsqp(Sn: np.ndarray, mun: np.ndarray, En: float | None, x0: np.ndarray, ftol: float,
               maxiter: int) -> tuple[np.ndarray, dict]:
    """One normalized SLSQP solve (VF4 warning-safety pattern). ``En`` None: the GMV problem (no target
    equality). Never called with the target equality at Ẽ = max μ̃ (MK-25)."""
    n = mun.size
    ones = np.ones(n)
    cons = [{"type": "eq", "fun": lambda x: float(x.sum() - 1.0), "jac": lambda x: ones}]
    if En is not None:
        cons.append({"type": "eq", "fun": lambda x: float(mun @ x - En), "jac": lambda x: mun})

    def fun(x):
        return float(x @ Sn @ x)

    def jac(x):
        return 2.0 * (Sn @ x)

    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            res = optimize.minimize(fun, np.array(x0, dtype=np.float64), args=(), method="SLSQP", jac=jac,
                                    bounds=[(0.0, None)] * n, constraints=cons, tol=None, callback=None,
                                    options={"ftol": float(ftol), "maxiter": int(maxiter), "disp": False})
    return np.array(res.x, dtype=np.float64), {"success": bool(res.success), "message": str(res.message),
                                                "warnings": tuple(str(w.message) for w in rec)}


def _run_cvxpy(Sn: np.ndarray, mun: np.ndarray, En: float | None) -> tuple[np.ndarray, dict]:
    """One cvxpy solve of the normalized QP (``require_extra("cvxpy")``: the ``opt`` extra)."""
    from .._util.compat import require_extra

    cp = require_extra("cvxpy")
    n = mun.size
    xv = cp.Variable(n)
    cons = [cp.sum(xv) == 1, xv >= 0]
    if En is not None:
        cons.append(mun @ xv == En)
    prob = cp.Problem(cp.Minimize(cp.quad_form(xv, cp.psd_wrap(Sn))), cons)
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with np.errstate(all="ignore"):
            prob.solve()
    val = xv.value
    x = np.full(n, np.nan) if val is None else np.array(val, dtype=np.float64).ravel()
    return x, {"success": prob.status == "optimal", "message": str(prob.status),
               "warnings": tuple(str(w.message) for w in rec)}


def _units(inp: MeanVarInputs) -> Mapping[str, str]:
    return units_for(inp.periodicity, sigma_is_sd=True)


def _point(prob: _Problem, inp: MeanVarInputs, E_target: float | None, x: np.ndarray, status: str, *,
           efficient: bool, w_tol: float, diagnostics: Mapping[str, Any]) -> FrontierPoint:
    if status == "failed" or not np.all(np.isfinite(x)):
        nan = math.nan
        xx = np.full(prob.n, nan)
        return FrontierPoint(E_target=E_target, x=xx, E=nan, V=nan, sigma=nan, support=(), status="failed",
                             kkt=_kkt(xx, prob.mu, prob.sigma, E_target, w_tol), efficient=efficient,
                             assets=inp.assets, measure=inp.measure, units=_units(inp), diagnostics=diagnostics)
    V = float(x @ prob.sigma @ x)
    tol = 1e-12 * float(np.trace(prob.sigma)) / prob.n
    if abs(V) < tol:
        V = 0.0
    k = _kkt(x, prob.mu, prob.sigma, E_target, w_tol)
    return FrontierPoint(E_target=E_target, x=x, E=float(prob.mu @ x), V=V, sigma=math.sqrt(max(V, 0.0)),
                         support=tuple(int(i) for i in np.flatnonzero(x > w_tol)), status=status, kkt=k,
                         efficient=efficient, assets=inp.assets, measure=inp.measure, units=_units(inp),
                         diagnostics=diagnostics)


def _iterative_point(prob: _Problem, inp: MeanVarInputs, E: float | None, *, method: str, x0, corner,
                     w_tol: float, ftol: float, maxiter: int, kkt_tol: float, efficient: bool | None = None,
                     extra: Mapping[str, Any] | None = None) -> FrontierPoint:
    """SLSQP / cvxpy, polish, KKT check, retries (contract MV3 b–d, f)."""
    En = None if E is None else prob.en(E)
    eq = np.full(prob.n, 1.0 / prob.n)
    starts = [("x0", np.asarray(x0, dtype=np.float64))] if x0 is not None else [("equal_weight", eq)]
    if method == "slsqp":
        if x0 is not None:
            starts.append(("equal_weight", eq))
        if corner is not None:
            starts.append(("corner", np.asarray(corner, dtype=np.float64)))
    else:
        starts = starts[:1]
    attempts = []
    chosen = None
    for i, (kind, st) in enumerate(starts):
        if method == "slsqp":
            xr, info = _run_slsqp(prob.Sn, prob.mun, En, st, ftol, maxiter)
        else:
            xr, info = _run_cvxpy(prob.Sn, prob.mun, En)
        rec = {"start": kind, **info}
        if not np.all(np.isfinite(xr)):
            rec["outcome"] = "non_finite"
            attempts.append(rec)
            continue
        pol = prob.polish(xr, En, w_tol)
        if pol is not None:
            xp, nun, gn, S = pol
            k = _kkt(xp, prob.mu, prob.sigma, E, w_tol)
            if (k["stationarity"] <= POLISH_STAT_TOL and k["dual_infeasibility"] <= POLISH_STAT_TOL
                    and k["budget"] <= 1e-12 and k["target"] <= 1e-10):
                rec["outcome"] = "polished"
                rec["raw_max_abs_dx"] = float(np.max(np.abs(xr - xp)))
                attempts.append(rec)
                chosen = (xp, "polished", gn, {"polished": True, "nu_normalized": nun, "gamma_normalized": gn,
                                               "raw_x": xr})
                break
        k = _kkt(xr, prob.mu, prob.sigma, E, w_tol)
        rec["stationarity"] = k["stationarity"]
        rec["dual_infeasibility"] = k["dual_infeasibility"]
        ok = (k["stationarity"] <= kkt_tol and k["dual_infeasibility"] <= kkt_tol and k["budget"] <= RAW_FEAS_TOL
              and k["target"] <= RAW_FEAS_TOL and k["negativity"] <= RAW_FEAS_TOL)
        if ok:
            rec["outcome"] = "accepted_raw"
            attempts.append(rec)
            gn = k["gamma"] * prob.p / prob.c if E is not None else 0.0
            chosen = (xr, "converged" if i == 0 else "retried", gn, {"polished": False})
            break
        rec["outcome"] = "kkt_rejected"
        attempts.append(rec)
    diag: dict[str, Any] = {"method": method, "attempts": tuple(attempts), "retries": max(0, len(attempts) - 1),
                            "w_tol": w_tol, "ftol": ftol, "maxiter": maxiter, "kkt_tol": kkt_tol}
    if extra:
        diag.update(extra)
    if chosen is None:
        diag["failure"] = (f"no attempt met the KKT check (stationarity / dual infeasibility <= {kkt_tol:g}); "
                           "weights NaN")
        return _point(prob, inp, E, np.full(prob.n, np.nan), "failed", efficient=bool(efficient), w_tol=w_tol,
                      diagnostics=diag)
    x, status, gn, more = chosen
    diag.update(more)
    eff = (gn >= -GAMMA_TOL) if efficient is None else efficient
    return _point(prob, inp, E, x, status, efficient=eff, w_tol=w_tol, diagnostics=diag)


def _gmv_restricted(prob: _Problem, pool: Sequence[int], *, w_tol: float, ftol: float, maxiter: int):
    """(x, record) of the GMV restricted to ``pool``: the vertex for one asset, enumeration for ≤ 12, else a
    normalized SLSQP GMV on the sub-problem plus polish."""
    pool = tuple(int(i) for i in pool)
    if len(pool) == 1:
        x = np.zeros(prob.n)
        x[pool[0]] = 1.0
        return x, {"route": "vertex"}
    if len(pool) <= ACTIVE_SET_MAX_N:
        sol = prob.gmv_enumerate(pool)
        if sol is not None:
            return sol[0], {"route": "enumeration"}
    # SLSQP on the sub-problem + polish, every point KKT-verified on the pool's GMV problem (MK-25; review R2-2):
    # a polished point must meet the rounding-level bounds, a raw one kkt_tol; starts equal weight, then the
    # inverse-variance mix; else NaN weights with a failure diagnostic (never an unverified point).
    sig_p = prob.sigma[np.ix_(pool, pool)]
    sub = _Problem(np.zeros(len(pool)), sig_p)
    dg = np.diag(sig_p)
    inv = np.where(dg > 0.0, 1.0 / np.where(dg > 0.0, dg, 1.0), 0.0)
    starts = [("equal_weight", np.full(len(pool), 1.0 / len(pool)))]
    if inv.sum() > 0.0:
        starts.append(("inverse_variance", inv / inv.sum()))
    zero_mu = np.zeros(len(pool))
    attempts = []
    for kind, st in starts:
        xr, info = _run_slsqp(sub.Sn, sub.mun, None, st, ftol, maxiter)
        rec = {"start": kind, **info}
        if not np.all(np.isfinite(xr)):
            attempts.append({**rec, "outcome": "non_finite"})
            continue
        pol = sub.polish(xr, None, w_tol)
        if pol is not None:
            k = _kkt(pol[0], zero_mu, sig_p, None, w_tol)
            if (k["stationarity"] <= POLISH_STAT_TOL and k["dual_infeasibility"] <= POLISH_STAT_TOL
                    and k["budget"] <= 1e-12):
                x = np.zeros(prob.n)
                x[list(pool)] = pol[0]
                attempts.append({**rec, "outcome": "polished"})
                return x, {"route": "slsqp_subproblem", "polished": True, **info, "attempts": tuple(attempts)}
        k = _kkt(xr, zero_mu, sig_p, None, w_tol)
        rec.update(stationarity=k["stationarity"], dual_infeasibility=k["dual_infeasibility"])
        if (k["stationarity"] <= KKT_TOL and k["dual_infeasibility"] <= KKT_TOL and k["budget"] <= RAW_FEAS_TOL
                and k["negativity"] <= RAW_FEAS_TOL):
            x = np.zeros(prob.n)
            x[list(pool)] = np.clip(xr, 0.0, None)
            attempts.append({**rec, "outcome": "accepted_raw"})
            return x, {"route": "slsqp_subproblem", "polished": False, **info, "attempts": tuple(attempts)}
        attempts.append({**rec, "outcome": "kkt_rejected"})
    return np.full(prob.n, np.nan), {"route": "slsqp_subproblem", "polished": False, "attempts": tuple(attempts),
                                     "failure": (f"the restricted GMV on the {len(pool)} tied assets met no KKT "
                                                 f"check (stationarity / dual infeasibility <= {KKT_TOL:g}); "
                                                 "weights NaN")}


def _endpoint(prob: _Problem, inp: MeanVarInputs, which: str, *, w_tol: float, ftol: float, maxiter: int,
              efficient: bool | None = None) -> FrontierPoint:
    """The E = max μ (``which="max"``) or E = min μ endpoint: the GMV restricted to the arg-extreme set
    (MK-25, MK-13); never via the target equality. Status "endpoint"."""
    m = prob.mu_max if which == "max" else prob.mu_min
    scale = max(prob.ptp, abs(m), 1e-300)
    tied = tuple(int(i) for i in np.flatnonzero(np.abs(prob.mu - m) <= E_RTOL * scale))
    x, rec = _gmv_restricted(prob, tied, w_tol=w_tol, ftol=ftol, maxiter=maxiter)
    if efficient is None:
        if which == "max":
            efficient = True
        else:
            # efficient only if it is the (unrestricted) GMV: γ = 0 KKT check of the GMV problem
            k = _kkt(x, prob.mu, prob.sigma, None, w_tol)
            efficient = bool(k["stationarity"] <= POLISH_STAT_TOL and k["dual_infeasibility"] <= POLISH_STAT_TOL)
    diag = {"endpoint": which, "tied": tied, "tie": len(tied) > 1, "route": rec,
            "rule": "GMV restricted to the arg-extreme mu set (MK-25: never solved with the target equality)"}
    if "failure" in rec:
        diag["failure"] = rec["failure"]
    pt = _point(prob, inp, m, x, "endpoint", efficient=efficient, w_tol=w_tol, diagnostics=diag)
    return pt


def _exact_point(prob: _Problem, inp: MeanVarInputs, E: float, pieces: Sequence[_Piece], *, w_tol: float,
                 efficient: bool | None = None) -> FrontierPoint:
    """The exact long-only point at E from the enumerated pieces (status "polished")."""
    En = prob.en(E)
    best = None
    for p in pieces:
        if p.lo - 1e-12 <= En <= p.hi + 1e-12:
            best = p
            break
    diag: dict[str, Any] = {"method": "active_set"}
    if best is None:
        diag["failure"] = "E lies in no enumerated piece (singular supports?)"
        return _point(prob, inp, E, np.full(prob.n, np.nan), "failed", efficient=bool(efficient), w_tol=w_tol,
                      diagnostics=diag)
    x = best.x(En)
    x = np.where(np.abs(x) < 1e-15, 0.0, x)
    gn = best.g[0] + best.g[1] * En
    diag.update({"piece_support": best.support, "piece_E": (prob.e(best.lo), prob.e(best.hi)),
                 "gamma_normalized": gn, "polished": True})
    eff = (gn >= -GAMMA_TOL) if efficient is None else efficient
    return _point(prob, inp, E, x, "polished", efficient=eff, w_tol=w_tol, diagnostics=diag)


def _exact_gmv(prob: _Problem, inp: MeanVarInputs, *, w_tol: float) -> FrontierPoint:
    sol = prob.gmv_enumerate()
    if sol is None:
        return _point(prob, inp, None, np.full(prob.n, np.nan), "failed", efficient=True, w_tol=w_tol,
                      diagnostics={"method": "active_set", "failure": "no feasible support"})
    x, nun, S = sol
    return _point(prob, inp, None, x, "polished", efficient=True, w_tol=w_tol,
                  diagnostics={"method": "active_set", "support_enumerated": S, "nu_normalized": nun,
                               "polished": True})


# --------------------------------------------------------------------------------------------- #
# validation helpers shared with frontier.py
# --------------------------------------------------------------------------------------------- #
def _require_inputs(inputs: Any) -> MeanVarInputs:
    if not isinstance(inputs, MeanVarInputs):
        raise ValueError(f"inputs must be a MeanVarInputs, got {type(inputs).__name__}")
    return inputs


def _check_method(method: Any, n: int) -> str:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")
    if method == "active_set" and n > ACTIVE_SET_MAX_N:
        raise ValueError(f"method='active_set' enumerates 2^N supports and is limited to N <= "
                         f"{ACTIVE_SET_MAX_N}, got N = {n}; use method='slsqp'")
    return method


def _options(w_tol: Any, ftol: Any, maxiter: Any, kkt_tol: Any) -> tuple[float, float, int, float]:
    return (real_scalar(w_tol, "w_tol", lo=0.0, lo_open=True), real_scalar(ftol, "ftol", lo=0.0, lo_open=True),
            int_scalar(maxiter, "maxiter", lo=1), real_scalar(kkt_tol, "kkt_tol", lo=0.0, lo_open=True))


def degenerate_mu(prob: _Problem) -> bool:
    """Equal μ (footnote 9): ptp μ ≤ 1e-14·max|μ| (or μ ≡ 0)."""
    return prob.ptp <= 1e-14 * float(np.max(np.abs(prob.mu)))


def solve_target(inputs: Any, E: Any, *, method: str = "slsqp", x0: Any = None, w_tol: Any = W_TOL,
                 ftol: Any = FTOL, maxiter: Any = MAXITER, kkt_tol: Any = KKT_TOL) -> FrontierPoint:
    """The long-only minimum-variance point at target mean ``E`` (contract MV3; module docstring).

    ``E`` must lie in [min μ, max μ] (else ValueError naming E with the range); E = max μ and E = min μ return the
    analytic endpoints (status "endpoint"; MK-25); equal μ (footnote 9) returns the GMV when E equals the common
    mean. ``method``: "slsqp" (default; normalized SLSQP + polish + KKT, retries from equal weights), "active_set"
    (exact enumeration, N ≤ 12, else raises naming method) or "cvxpy" (the ``opt`` extra). ``x0`` an optional
    (N,) warm start. ``efficient`` is γ ≥ 0 (E ≥ E_GMV). Outside R1.
    """
    inp = _require_inputs(inputs)
    method = _check_method(method, inp.n)
    w_tol, ftol, maxiter, kkt_tol = _options(w_tol, ftol, maxiter, kkt_tol)
    e = real_scalar(E, "E")
    prob = _Problem(inp.mu, inp.sigma)
    tolE = E_RTOL * max(prob.ptp, abs(prob.mu_max), 1e-300)
    if e < prob.mu_min - tolE or e > prob.mu_max + tolE:
        raise ValueError(f"E must lie in the feasible long-only range [min mu, max mu] = [{prob.mu_min!r}, "
                         f"{prob.mu_max!r}], got {e!r}")
    start = None
    if x0 is not None:
        start = real_array(x0, "x0")
        if start.shape != (inp.n,):
            raise ValueError(f"x0 must have shape ({inp.n},), got {start.shape}")
    if degenerate_mu(prob):
        from .frontier import gmv

        g = gmv(inp, method=method)
        diag = dict(g.diagnostics)
        diag["degenerate"] = "equal mu (footnote 9): every portfolio has the same E; the GMV is returned"
        return FrontierPoint(E_target=e, x=g.x, E=g.E, V=g.V, sigma=g.sigma, support=g.support, status=g.status,
                             kkt=g.kkt, efficient=True, assets=g.assets, measure=g.measure, units=g.units,
                             diagnostics=diag)
    if abs(e - prob.mu_max) <= tolE:
        return _endpoint(prob, inp, "max", w_tol=w_tol, ftol=ftol, maxiter=maxiter)
    if abs(e - prob.mu_min) <= tolE:
        return _endpoint(prob, inp, "min", w_tol=w_tol, ftol=ftol, maxiter=maxiter)
    if method == "active_set":
        return _exact_point(prob, inp, e, prob.enumerate_pieces(), w_tol=w_tol)
    return _iterative_point(prob, inp, e, method=method, x0=start, corner=None, w_tol=w_tol, ftol=ftol,
                            maxiter=maxiter, kkt_tol=kkt_tol)


# --------------------------------------------------------------------------------------------- #
# result assembly (shared with frontier.py)
# --------------------------------------------------------------------------------------------- #
def _assemble(prob: _Problem, inp: MeanVarInputs, points: Sequence[FrontierPoint], *, gmv: FrontierPoint,
              endpoint: FrontierPoint | None, corners: Mapping[str, Any], degenerate: bool, method: str,
              diagnostics: Mapping[str, Any]) -> FrontierResult:
    pts = tuple(points)
    n = prob.n
    nan = math.nan
    E_t = np.array([nan if p.E_target is None else p.E_target for p in pts], dtype=np.float64)
    tie = bool(endpoint is not None and endpoint.diagnostics.get("tie", False))
    statuses = tuple(p.status for p in pts)
    diag = dict(diagnostics)
    diag["status_counts"] = {s: statuses.count(s) for s in sorted(set(statuses))}
    diag["n_failed"] = statuses.count("failed")
    if tie and endpoint is not None:
        diag["tied_assets"] = endpoint.diagnostics.get("tied")
    cx = np.array(corners["x"], dtype=np.float64).reshape(-1, n) if len(corners["x"]) else np.zeros((0, n))
    return FrontierResult(points=pts, E_target=E_t, E=np.array([p.E for p in pts], dtype=np.float64),
                          V=np.array([p.V for p in pts], dtype=np.float64),
                          x=np.array([p.x for p in pts], dtype=np.float64).reshape(len(pts), n),
                          statuses=statuses, corners_E=np.array(corners["E"], dtype=np.float64),
                          corners_x=cx, corners_V=np.array(corners["V"], dtype=np.float64),
                          corner_supports=tuple(corners["supports"]), gmv=gmv, endpoint=endpoint,
                          degenerate=degenerate, tie=tie, method=method, assets=inp.assets, measure=inp.measure,
                          units=_units(inp), diagnostics=diag)


def _corners_from_pieces(prob: _Problem, gmv: FrontierPoint, endpoint: FrontierPoint | None,
                         pieces: Sequence[_Piece]) -> dict:
    """Corner E, x, V (E_GMV … max μ) and the stretch supports of consecutive efficient pieces; a corner's x
    is the right-hand piece at the corner (equal to the left one in exact arithmetic)."""
    E = [gmv.E]
    X = [np.asarray(gmv.x)]
    V = [gmv.V]
    sups = []
    for i, p in enumerate(pieces):
        sups.append(p.support)
        if i + 1 < len(pieces):
            q = pieces[i + 1]
            En = p.hi
            x = q.x(En)
            x = np.where(np.abs(x) < 1e-15, 0.0, x)
            E.append(prob.e(En))
            X.append(x)
            V.append(float(x @ prob.sigma @ x))
    if endpoint is not None and pieces:
        E.append(endpoint.E_target if endpoint.E_target is not None else endpoint.E)
        X.append(np.asarray(endpoint.x))
        V.append(endpoint.V)
    return {"E": tuple(E), "x": tuple(X), "V": tuple(V), "supports": tuple(sups)}


def exact_frontier(inputs: Any, *, max_n: Any = ACTIVE_SET_MAX_N) -> FrontierResult:
    """The exact long-only efficient frontier by parametric active-set enumeration (contract MV3 e) [R-exact].

    N ≤ ``max_n`` ≤ 12 (else ValueError naming inputs / max_n). Points are the corners: the long-only GMV,
    every support change on the efficient branch (status "polished") and the E = max μ endpoint (GMV restricted
    to argmax μ, status "endpoint"). Equal μ → a single degenerate point. ``method`` "active_set". Outside R1.
    """
    inp = _require_inputs(inputs)
    mx = int_scalar(max_n, "max_n", lo=1, hi=ACTIVE_SET_MAX_N)
    if inp.n > mx:
        raise ValueError(f"inputs has N = {inp.n} assets; exact_frontier enumerates 2^N supports and is limited "
                         f"to N <= max_n = {mx} (use frontier.efficient_frontier(method='slsqp'))")
    prob = _Problem(inp.mu, inp.sigma)
    gmv = _exact_gmv(prob, inp, w_tol=W_TOL)
    diag: dict[str, Any] = {"n_supports": 2 ** inp.n - 1}
    if degenerate_mu(prob):
        corners = {"E": (gmv.E,), "x": (gmv.x,), "V": (gmv.V,), "supports": ()}
        diag["degenerate"] = "equal mu (footnote 9): the frontier is the GMV alone"
        return _assemble(prob, inp, (gmv,), gmv=gmv, endpoint=None, corners=corners, degenerate=True,
                         method="active_set", diagnostics=diag)
    egn = prob.en(gmv.E)
    pieces = [p for p in prob.enumerate_pieces() if p.hi > egn + 1e-12]
    clipped = [_Piece(p.support, max(p.lo, egn), p.hi, p.a, p.b, p.nu, p.g, p.s0, p.s1) for p in pieces]
    endpoint = _endpoint(prob, inp, "max", w_tol=W_TOL, ftol=FTOL, maxiter=MAXITER)
    diag["pieces"] = tuple((p.support, prob.e(p.lo), prob.e(p.hi)) for p in clipped)
    if not clipped:
        corners = {"E": (gmv.E,), "x": (gmv.x,), "V": (gmv.V,), "supports": ()}
        diag["single_point"] = "the long-only GMV already has the maximal mean"
        return _assemble(prob, inp, (gmv,), gmv=gmv, endpoint=endpoint, corners=corners, degenerate=False,
                         method="active_set", diagnostics=diag)
    corners = _corners_from_pieces(prob, gmv, endpoint, clipped)
    pts = [gmv]
    for Ec in corners["E"][1:-1]:
        pts.append(_exact_point(prob, inp, Ec, clipped, w_tol=W_TOL, efficient=True))
    pts.append(endpoint)
    return _assemble(prob, inp, pts, gmv=gmv, endpoint=endpoint, corners=corners, degenerate=False,
                     method="active_set", diagnostics=diag)
