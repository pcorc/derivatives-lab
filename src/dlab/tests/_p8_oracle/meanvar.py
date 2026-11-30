"""Markowitz (1952) mean-variance reference implementations for the Phase 8 tests (sub-gate G0-meanvar).

Purpose
    The independent golden source for B3 (``dlab.meanvar`` and the ``viz.meanvar`` plot data). Ported from
    the contract reader scripts ``p8_design/meanvar/mk_oracle.py`` (enumeration, Cholesky frontier, geometry,
    errata checks, SLSQP sweep), ``mk_tie_probe.py`` (MK-25) and ``mk_kkt_probe.py`` (KKT thresholds)
    (contract Appendix B). numpy, scipy and the standard library only; nothing here imports ``dlab``.
    Contents:

    * fixtures: U4 (annual decimal), the Fig-2 (X̄ inside) and Fig-3 (X̄ outside) three-asset universes, the
      MK-13 / MK-25 tie universe, the S1 6×3 panel, the MK-04 / MK-17 degenerate Σ, the footnote-12 rank-1
      universes, the seeded 6-asset daily-scale universes of MV-G10;
    * the exact long-only GMV by enumeration of supports (N ≤ 12), the GMV restricted to an index set
      (the MK-25 endpoint);
    * the exact parametric active-set frontier: on every support S with an affine KKT solution
      x_S(E) = a + bE, the E-interval on which x ≥ 0 and the off-support slacks are ≥ 0; corners, supports
      and points of the efficient part [E_GMV(long-only), max μ];
    * the unconstrained (two-fund) frontier by Cholesky solves: A = 1'Σ⁻¹1, B = 1'Σ⁻¹μ, C = μ'Σ⁻¹μ,
      D = AC − B², x(E), V(E) (MK-01; "standard extension, not in the 1952 paper");
    * two-asset forms (MK-02, MK-18) and three-asset geometry (footnote-8 reduced matrix H, b, X̄, isomean
      slope, critical-line direction H⁻¹g, tangency points, the long-only path; MK-03, MK-04, MK-12, MK-17,
      MK-20);
    * a KKT residual calculator (contract MV3 d) and the reader's SLSQP (normalized Σ and μ, analytic
      jacobians; a scipy-version-dependent documentation reference, never a golden);
    * portfolio analytics (risk contributions, effective number of holdings, diversification ratio, PCA risk
      shares, ENB; MK-11, MK-24), the S1 panel moments (MK-22), annualization (MK-10), footnote-12 segment
      variance (MK-05, MK-15) and the uncorrelated-asset diversification oracle (MK-06).

Conventions
    Weights x sum to 1; long-only means x ≥ 0. E = μ'x, V = x'Σx (decimal per period of μ / Σ). The KKT
    system of min x'Σx s.t. 1'x = 1, μ'x = E, x ≥ 0 uses the half-gradient: on the support S,
    (Σx)_S = ν 1 + γ μ_S, and off the support the slack (Σx)_j − ν − γμ_j ≥ 0. Supports are tuples of
    0-based asset indices. Three-asset geometry eliminates X₃ = 1 − X₁ − X₂ (paper footnote 8):
    V = X'HX + 2b'X + σ₃₃ with X = (X₁, X₂); the Hessian of V is 2H (the MK-04 / MK-17 clarification).

Equations
    piece on support S (k assets):  [Σ_SS −1 −μ_S; 1' 0 0; μ_S' 0 0] [x_S; ν; γ] = [0; 1; E]
    unconstrained: x(E) = λΣ⁻¹1 + γΣ⁻¹μ, λ = (C − BE)/D, γ = (AE − B)/D, V(E) = (AE² − 2BE + C)/D,
                   GMV x = Σ⁻¹1/A, E = B/A, V = 1/A
    two-asset: w* = (σ₂² − ρσ₁σ₂)/(σ₁² + σ₂² − 2ρσ₁σ₂); long-only clip(w*, 0, 1)
    H = [[σ11 − 2σ13 + σ33, σ12 − σ13 − σ23 + σ33], [·, σ22 − 2σ23 + σ33]], b = (σ13 − σ33, σ23 − σ33),
    X̄ = −H⁻¹b, g = (μ1 − μ3, μ2 − μ3), critical direction H⁻¹g, isomean slope −g1/g2
    KKT residuals: stationarity max|((Σx) − ν1 − γμ)_S|/V (ν, γ by least squares on S), dual infeasibility
                   max(0, −min_j∉S slack_j)/V, budget |1'x − 1|, target |μ'x − E|/ptp μ, negativity max(0, −x)
    MK-10: linear (kμ, kΣ); compound μ_k = (1 + μ)^k − 1, Σ_k,ij = ((1+μ_i)(1+μ_j) + σ_ij)^k − ((1+μ_i)(1+μ_j))^k
    MK-06: V_new = 1/(1/V_old + 1/s²) for an added uncorrelated asset of variance s² (long-only and
           unconstrained); MK-05: V(λx + (1−λ)y) = V[1 − 2λ(1−λ)(1−ρ)] for equal-V x, y
    S1 (MK-22): r_p = R x, M3 = mean((r_p − r̄)³), g1 = M3/m2^{3/2} (= scipy skew bias=True),
                G1 = g1 √(T(T−1))/(T − 2)

Constants
    ``GOLDENS`` maps each contract Appendix A id of this domain (MV-G3 … MV-G20) to its setup, its values
    (computed once with this module at full precision on numpy 2.5.5 / scipy 1.18.1; reader measurements of
    SLSQP and random draws are "documentation", never asserted as exact), a provenance label, ERRATA ids and
    the contract section. ``recompute_golden(gid)`` regenerates every deterministic value;
    ``tests/infra/test_p8_oracle_meanvar.py`` compares at rtol 1e-11 (atol 1e-13 on values that are zero in
    exact arithmetic).

Limitations
    Enumeration is exponential in N (2^N supports; N ≤ 12 by contract). Pieces use the reader's absolute
    tolerances (1e-12 on slacks, 1e-13 on interval width) and assume Σ PD on every support (singular supports
    are skipped). The geometry functions require N = 3. ``slsqp_reference`` results depend on the scipy
    version (MK-25) and are documentation only.

Sources: Phase 8 interface contract §0.3 MV1–MV7, §1.4, §4, Appendix A, Appendix B; SPEC_markowitz_1952
§2–§7, §9; ERRATA MK-01 … MK-06, MK-10 … MK-18, MK-20 … MK-22, MK-24, MK-25.
"""
from __future__ import annotations

import itertools
import math
from fractions import Fraction
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import numpy as np
from scipy import optimize

__all__ = [
    # fixtures
    "U4_MU", "U4_SD", "U4_CORR", "FIG2_MU", "FIG2_SD", "FIG2_CORR", "FIG3_MU", "FIG3_SD", "FIG3_CORR",
    "TIE_MU", "TIE_SIGMA", "S1_PANEL", "S1_X", "MK19_SIGMA", "MK19_DUP_SIGMA", "FN12_NEG", "FN12_POS",
    "FN12_LAMBDAS", "MK25_FALSE_SUCCESS_X", "MV_G10_SEED", "UNCORR_SD", "corr_to_cov", "universe",
    "random_universe", "random_universes",
    # exact long-only
    "Piece", "gmv_enumeration", "restricted_gmv", "parametric_pieces", "efficient_pieces", "exact_target",
    "exact_corners", "max_e_endpoint",
    # unconstrained / two-asset / geometry
    "analytic_abcd", "analytic_weights", "analytic_variance", "two_asset_wstar", "two_asset_long_only",
    "two_asset_variance", "reduced_hessian", "geometry3", "tangency_points", "eig_2h",
    # KKT and SLSQP
    "kkt_residuals", "slsqp_reference",
    # analytics
    "portfolio_analytics", "panel_skew", "annualize_linear", "annualize_compound", "segment_variance",
    "add_uncorrelated_asset", "dirichlet_variances", "sample_cov_rank",
    # golden index
    "Golden", "GOLDENS", "APPENDIX_A_IDS", "RECOMPUTABLE", "recompute_golden",
]


# --------------------------------------------------------------------------------------------- #
# fixtures (tuples: immutable; ``universe`` returns fresh arrays)
# --------------------------------------------------------------------------------------------- #
U4_MU = (0.06, 0.08, 0.10, 0.13)
U4_SD = (0.12, 0.16, 0.20, 0.28)
U4_CORR = ((1.0, 0.30, 0.20, 0.10),
           (0.30, 1.0, 0.45, 0.35),
           (0.20, 0.45, 1.0, 0.55),
           (0.10, 0.35, 0.55, 1.0))
FIG2_MU = (0.05, 0.09, 0.14)
FIG2_SD = (0.10, 0.18, 0.30)
FIG2_CORR = ((1.0, 0.2, 0.1), (0.2, 1.0, 0.4), (0.1, 0.4, 1.0))
FIG3_MU = (0.04, 0.07, 0.12)
FIG3_SD = (0.08, 0.15, 0.25)
FIG3_CORR = ((1.0, -0.2, 0.5), (-0.2, 1.0, 0.1), (0.5, 0.1, 1.0))
TIE_MU = (0.10, 0.10, 0.05)
TIE_SIGMA = ((0.04, 0.002, 0.001), (0.002, 0.04, 0.001), (0.001, 0.001, 0.02))
#: MV-G6 S1 panel (6 periods × 3 assets, decimal simple returns) and weights
S1_PANEL = ((0.01, -0.02, 0.03), (0.02, 0.01, -0.01), (-0.03, 0.04, 0.00),
            (0.05, -0.01, 0.02), (0.00, 0.02, 0.01), (-0.01, -0.03, 0.04))
S1_X = (0.5, 0.3, 0.2)
#: MV-G19: R2 = 2 R1 (Σ singular, H PD) and the duplicate R2 = R1 + c (H singular)
MK19_SIGMA = ((0.01, 0.02, 0.0), (0.02, 0.04, 0.0), (0.0, 0.0, 0.04))
MK19_DUP_SIGMA = ((0.01, 0.01, 0.0), (0.01, 0.01, 0.0), (0.0, 0.0, 0.04))
#: MV-G20 footnote 12 (MK-05 / MK-15): rank-1 Σ = vv' with (v, x, y)
FN12_NEG = ((0.2, -0.1, 0.15), (2.0 / 3.0, 1.0 / 3.0, 0.0), (0.0, 1.0, 0.0))
FN12_POS = ((0.2, 0.1, 0.15), (0.0, 0.5, 0.5), (0.25, 0.75, 0.0))
FN12_LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)
#: MV-G20 / MK-06: sd of the added uncorrelated asset
UNCORR_SD = 0.15
#: MK-25 evidence: the scipy 1.18.1 false success at E = max μ on the tie universe (as printed in ERRATA)
MK25_FALSE_SUCCESS_X = (0.414934847063, 0.585065152937, 0.0)
#: MV-G10 seed of the 40 random 6-asset daily-scale universes
MV_G10_SEED = 20261129

_UNIVERSES = {"U4": (U4_MU, U4_SD, U4_CORR), "FIG2": (FIG2_MU, FIG2_SD, FIG2_CORR),
              "FIG3": (FIG3_MU, FIG3_SD, FIG3_CORR)}


def corr_to_cov(sd, corr) -> np.ndarray:
    """Σ = diag(sd) · corr · diag(sd)."""
    sd = np.asarray(sd, dtype=float)
    return np.outer(sd, sd) * np.asarray(corr, dtype=float)


def universe(name: str) -> tuple[np.ndarray, np.ndarray]:
    """(μ, Σ) as fresh float arrays for "U4", "FIG2", "FIG3" or "TIE"."""
    if name == "TIE":
        return np.array(TIE_MU, dtype=float), np.array(TIE_SIGMA, dtype=float)
    mu, sd, corr = _UNIVERSES[name]
    return np.array(mu, dtype=float), corr_to_cov(sd, corr)


def random_universe(rng: np.random.Generator, n: int = 6) -> tuple[np.ndarray, np.ndarray]:
    """One MV-G10 universe at daily scale (reader order of draws: Z (n, n+3), sd U(.1, .4), μ U(.02, .15))."""
    z = rng.standard_normal((n, n + 3))
    corr = np.corrcoef(z)
    sd = rng.uniform(0.1, 0.4, n)
    sigma = corr_to_cov(sd, corr) / 252.0
    mu = rng.uniform(0.02, 0.15, n) / 252.0
    return mu, sigma


def random_universes(seed: int = MV_G10_SEED, count: int = 40, n: int = 6) -> list:
    """The first ``count`` MV-G10 universes from one ``default_rng(seed)`` stream."""
    rng = np.random.default_rng(seed)
    return [random_universe(rng, n) for _ in range(count)]


# --------------------------------------------------------------------------------------------- #
# exact long-only: enumeration and parametric pieces
# --------------------------------------------------------------------------------------------- #
def gmv_enumeration(sigma, *, subset: Sequence[int] | None = None) -> tuple[np.ndarray, float, tuple]:
    """Long-only GMV (min x'Σx, 1'x = 1, x ≥ 0) by enumeration of supports.

    With ``subset`` the problem is restricted to those assets (others held at 0); the returned x has the full
    length. Returns (x, V, support)."""
    S = np.asarray(sigma, dtype=float)
    n = S.shape[0]
    pool = tuple(range(n)) if subset is None else tuple(int(i) for i in subset)
    best = None
    for k in range(1, len(pool) + 1):
        for sup in itertools.combinations(pool, k):
            idx = list(sup)
            A = np.zeros((k + 1, k + 1))
            A[:k, :k] = S[np.ix_(idx, idx)]
            A[:k, k] = -1.0
            A[k, :k] = 1.0
            rhs = np.zeros(k + 1)
            rhs[k] = 1.0
            try:
                sol = np.linalg.solve(A, rhs)
            except np.linalg.LinAlgError:
                continue
            x = np.zeros(n)
            x[idx] = sol[:k]
            nu = sol[k]
            if x.min() < -1e-14:
                continue
            g = S @ x - nu
            if any(g[j] < -1e-13 * max(1.0, abs(nu)) for j in pool):
                continue
            V = float(x @ S @ x)
            if best is None or V < best[1] - 1e-18:
                best = (x, V, tuple(idx))
    if best is None:
        raise ValueError("no feasible support found")
    return best


def restricted_gmv(sigma, idx: Sequence[int]) -> tuple[np.ndarray, float, tuple]:
    """GMV restricted to the assets ``idx`` (the MK-25 / MK-13 endpoint when idx = argmax μ)."""
    return gmv_enumeration(sigma, subset=idx)


class Piece(tuple):
    """(lo, hi, support, a, b): x(E) = a + bE is the exact long-only frontier point for E ∈ [lo, hi]."""

    __slots__ = ()

    def __new__(cls, lo, hi, support, a, b):
        return super().__new__(cls, (float(lo), float(hi), tuple(support), a, b))

    lo = property(lambda self: self[0])
    hi = property(lambda self: self[1])
    support = property(lambda self: self[2])
    a = property(lambda self: self[3])
    b = property(lambda self: self[4])


def parametric_pieces(mu, sigma) -> list[Piece]:
    """Every support (≥ 2 assets, non-constant μ_S) whose affine KKT solution is feasible on a non-empty
    E-interval, sorted by lo. Covers [min μ, max μ) including the inefficient part below E_GMV."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    n = len(mu)
    pieces = []
    for k in range(2, n + 1):
        for sup in itertools.combinations(range(n), k):
            idx = list(sup)
            mS = mu[idx]
            if np.ptp(mS) == 0:
                continue
            A = np.zeros((k + 2, k + 2))
            A[:k, :k] = S[np.ix_(idx, idx)]
            A[:k, k] = -1.0
            A[:k, k + 1] = -mS
            A[k, :k] = 1.0
            A[k + 1, :k] = mS
            r0 = np.zeros(k + 2)
            r0[k] = 1.0                     # value at E = 0
            r1 = np.zeros(k + 2)
            r1[k + 1] = 1.0                 # derivative in E
            try:
                s0 = np.linalg.solve(A, r0)
                s1 = np.linalg.solve(A, r1)
            except np.linalg.LinAlgError:
                continue
            a = np.zeros(n)
            b = np.zeros(n)
            a[idx] = s0[:k]
            b[idx] = s1[:k]
            nu0, nu1 = s0[k], s1[k]
            g0, g1 = s0[k + 1], s1[k + 1]
            lo, hi = float(mS.min()), float(mS.max())
            cons = [(a[i], b[i]) for i in idx]
            Sa, Sb = S @ a, S @ b
            for j in range(n):
                if j in idx:
                    continue
                cons.append((Sa[j] - nu0 - g0 * mu[j], Sb[j] - nu1 - g1 * mu[j]))
            ok = True
            for c0, c1 in cons:
                if abs(c1) < 1e-15:
                    if c0 < -1e-12:
                        ok = False
                        break
                    continue
                e = -c0 / c1
                if c1 > 0:
                    lo = max(lo, e)
                else:
                    hi = min(hi, e)
            if ok and hi > lo + 1e-13:
                pieces.append(Piece(lo, hi, idx, a, b))
    pieces.sort(key=lambda p: p.lo)
    return pieces


def efficient_pieces(mu, sigma) -> list[Piece]:
    """Pieces of the efficient part [E_GMV(long-only), max μ], lo clipped to E_GMV."""
    mu = np.asarray(mu, dtype=float)
    xg, _, _ = gmv_enumeration(sigma)
    eg = float(xg @ mu)
    out = []
    for p in parametric_pieces(mu, sigma):
        if p.hi < eg - 1e-12:
            continue
        out.append(Piece(max(p.lo, eg), p.hi, p.support, p.a, p.b))
    return out


def exact_target(mu, sigma, E: float, pieces: Sequence[Piece] | None = None) -> tuple[np.ndarray, tuple]:
    """Exact long-only min-variance point at target E (x, support). E = max μ with a unique argmax gives
    that vertex; E outside every piece raises."""
    mu = np.asarray(mu, dtype=float)
    pieces = parametric_pieces(mu, sigma) if pieces is None else pieces
    for p in pieces:
        if p.lo - 1e-13 <= E <= p.hi + 1e-13:
            x = p.a + p.b * E
            return x, tuple(int(i) for i in p.support)
    i = int(np.argmax(mu))
    if abs(E - mu[i]) < 1e-13:
        x = np.zeros(len(mu))
        x[i] = 1.0
        return x, (i,)
    raise ValueError("E outside the exact pieces")


def exact_corners(mu, sigma) -> dict:
    """Corners of the efficient long-only frontier: E (E_GMV … max μ), x and V at each corner (x from the
    piece on the right of the corner), ``supports`` of each stretch between consecutive corners
    (len(E) − 1). The last corner is the E = max μ endpoint from ``max_e_endpoint`` (the GMV restricted to
    argmax μ, MK-25) when the last piece reaches max μ within 1e-10·ptp μ (always, in exact arithmetic),
    else the last piece at its upper end."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    pcs = efficient_pieces(mu, S)
    if not pcs:                                     # GMV is the max-E vertex (or μ constant)
        xg, vg, sup = gmv_enumeration(S)
        return {"E": (float(xg @ mu),), "x": (xg,), "V": (vg,), "supports": (), "pieces": ()}
    E, X, V, sups = [], [], [], []
    for p in pcs:
        x = p.a + p.b * p.lo
        E.append(p.lo)
        X.append(x)
        V.append(float(x @ S @ x))
        sups.append(tuple(int(i) for i in p.support))
    last = pcs[-1]
    if abs(last.hi - mu.max()) <= 1e-10 * float(np.ptp(mu)):
        ep = max_e_endpoint(mu, S)
        E.append(float(mu.max()))
        X.append(ep["x"])
        V.append(ep["V"])
    else:
        xe = last.a + last.b * last.hi
        E.append(last.hi)
        X.append(xe)
        V.append(float(xe @ S @ xe))
    return {"E": tuple(E), "x": tuple(X), "V": tuple(V), "supports": tuple(sups), "pieces": tuple(pcs)}


def max_e_endpoint(mu, sigma, *, tie_rtol: float = 0.0) -> dict:
    """The E = max μ endpoint as the GMV restricted to argmax μ (MK-13, MK-25); never via the target
    equality. ``tied`` lists the argmax indices (|μ_i − max μ| ≤ tie_rtol·|max μ|)."""
    mu = np.asarray(mu, dtype=float)
    m = mu.max()
    tied = tuple(int(i) for i in np.flatnonzero(np.abs(mu - m) <= tie_rtol * abs(m)))
    x, V, sup = restricted_gmv(sigma, tied)
    return {"x": x, "V": V, "E": float(x @ mu), "tied": tied, "tie": len(tied) > 1, "support": sup}


# --------------------------------------------------------------------------------------------- #
# unconstrained frontier (Cholesky only), two-asset forms, three-asset geometry
# --------------------------------------------------------------------------------------------- #
def _chol_solve(S: np.ndarray, v: np.ndarray) -> np.ndarray:
    L = np.linalg.cholesky(S)
    return np.linalg.solve(L.T, np.linalg.solve(L, v))


def analytic_abcd(mu, sigma) -> dict:
    """A, B, C, D, unconstrained GMV (x, E = B/A, V = 1/A) and Σ⁻¹1, Σ⁻¹μ by Cholesky solves (MK-01)."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    one = np.ones(len(mu))
    si1 = _chol_solve(S, one)
    sim = _chol_solve(S, mu)
    A, B, C = float(one @ si1), float(one @ sim), float(mu @ sim)
    return {"A": A, "B": B, "C": C, "D": A * C - B * B, "x_gmv": si1 / A, "E_gmv": B / A, "V_gmv": 1.0 / A,
            "Si1": si1, "Sim": sim}


def analytic_weights(mu, sigma, E: float) -> np.ndarray:
    """Unconstrained frontier weights x(E) = λΣ⁻¹1 + γΣ⁻¹μ."""
    d = analytic_abcd(mu, sigma)
    lam = (d["C"] - d["B"] * E) / d["D"]
    gam = (d["A"] * E - d["B"]) / d["D"]
    return lam * d["Si1"] + gam * d["Sim"]


def analytic_variance(mu, sigma, E):
    """V(E) = (AE² − 2BE + C)/D (array-friendly in E)."""
    d = analytic_abcd(mu, sigma)
    E = np.asarray(E, dtype=float)
    out = (d["A"] * E * E - 2.0 * d["B"] * E + d["C"]) / d["D"]
    return float(out) if out.ndim == 0 else out


def two_asset_wstar(s1: float, s2: float, rho: float) -> float:
    """Unconstrained two-asset min-variance weight on asset 1 (MK-02); NaN when the denominator is 0."""
    den = s1 * s1 + s2 * s2 - 2.0 * rho * s1 * s2
    if den == 0.0:
        return math.nan
    return (s2 * s2 - rho * s1 * s2) / den


def two_asset_long_only(s1: float, s2: float, rho: float) -> float:
    """Long-only GMV weight clip(w*, 0, 1) (MK-02)."""
    return min(max(two_asset_wstar(s1, s2, rho), 0.0), 1.0)


def two_asset_variance(w, s1: float, s2: float, rho: float):
    """σ_p² = w²σ₁² + (1 − w)²σ₂² + 2w(1 − w)ρσ₁σ₂ (array-friendly in w)."""
    w = np.asarray(w, dtype=float)
    out = w * w * s1 * s1 + (1 - w) ** 2 * s2 * s2 + 2 * w * (1 - w) * rho * s1 * s2
    return float(out) if out.ndim == 0 else out


def reduced_hessian(sigma) -> tuple[np.ndarray, np.ndarray, float]:
    """Footnote-8 reduction for N = 3: V = X'HX + 2b'X + σ₃₃ with X = (X₁, X₂), X₃ = 1 − X₁ − X₂."""
    S = np.asarray(sigma, dtype=float)
    if S.shape != (3, 3):
        raise ValueError("reduced_hessian needs a 3 x 3 sigma")
    H = np.array([[S[0, 0] - 2 * S[0, 2] + S[2, 2], S[0, 1] - S[0, 2] - S[1, 2] + S[2, 2]],
                  [S[0, 1] - S[0, 2] - S[1, 2] + S[2, 2], S[1, 1] - 2 * S[1, 2] + S[2, 2]]])
    b = np.array([S[0, 2] - S[2, 2], S[1, 2] - S[2, 2]])
    return H, b, float(S[2, 2])


def eig_2h(sigma) -> np.ndarray:
    """Eigenvalues (ascending) of the Hessian 2H of V in (X₁, X₂) (MK-04 / MK-17 degeneracy guard)."""
    H, _, _ = reduced_hessian(sigma)
    return np.linalg.eigvalsh(2.0 * H)


def tangency_points(mu, sigma, E_grid) -> np.ndarray:
    """(X₁, X₂) minimizing V on the isomean E₀ for each E₀ (the 3 × 3 KKT system of MK-03); shape (n, 2)."""
    mu = np.asarray(mu, dtype=float)
    H, b, _ = reduced_hessian(sigma)
    g = np.array([mu[0] - mu[2], mu[1] - mu[2]])
    K = np.array([[H[0, 0], H[0, 1], g[0]], [H[1, 0], H[1, 1], g[1]], [g[0], g[1], 0.0]])
    return np.array([np.linalg.solve(K, np.r_[-b, e0 - mu[2]])[:2] for e0 in np.asarray(E_grid, float)])


def geometry3(mu, sigma) -> dict:
    """Three-asset geometry: H, b, σ₃₃, X̄, X̄₃, inside, E(X̄), V(X̄), isomean slope, critical direction
    H⁻¹g, eig(2H), the long-only GMV and the efficient path (corner E, corner x, stretch supports)."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    H, b, s33 = reduced_hessian(S)
    g = np.array([mu[0] - mu[2], mu[1] - mu[2]])
    xbar = np.linalg.solve(H, -b)
    x3 = 1.0 - xbar.sum()
    full = np.r_[xbar, x3]
    inside = bool(xbar.min() >= 0 and x3 >= 0)
    xg, vg, sup = gmv_enumeration(S)
    cor = exact_corners(mu, S)
    return {"H": H, "b": b, "sigma33": s33, "x_bar": xbar, "x3_bar": float(x3), "inside": inside,
            "E_bar": float(mu @ full), "V_bar": float(full @ S @ full), "isomean_slope": float(-g[0] / g[1]),
            "critical_direction": np.linalg.solve(H, g), "eig_2H": np.linalg.eigvalsh(2.0 * H),
            "gmv_x": xg, "gmv_E": float(xg @ mu), "gmv_V": vg, "gmv_support": sup,
            "path_E": cor["E"], "path_x": cor["x"], "path_supports": cor["supports"]}


# --------------------------------------------------------------------------------------------- #
# KKT residuals and the reader's SLSQP
# --------------------------------------------------------------------------------------------- #
def kkt_residuals(x, mu, sigma, E: float | None = None, *, w_tol: float = 1e-8) -> dict:
    """Contract MV3 (d) residuals of a long-only point (relative to V; ν, γ by least squares on the support
    S = {x_i > w_tol}; γ is dropped for the GMV (E None) or when μ is constant on S). When E is given and μ
    is constant on S (the E = max μ endpoint, MK-25), γ is not identified by stationarity and the dual
    infeasibility is minimized over γ exactly, so the true endpoint reports 0."""
    x = np.asarray(x, dtype=float)
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    g = S @ x
    V = float(x @ g)
    sup = x > w_tol
    use_gamma = E is not None and np.ptp(mu[sup]) > 0
    M = np.column_stack([np.ones(len(mu))] + ([mu] if use_gamma else []))
    coef, *_ = np.linalg.lstsq(M[sup], g[sup], rcond=None)
    r = g - M @ coef
    stat = float(np.abs(r[sup]).max() / V)
    gamma = float(coef[1]) if use_gamma else 0.0
    off = ~sup
    if not off.any():
        dual = 0.0
    elif E is not None and not use_gamma:
        # μ constant on S (e.g. the E = max μ endpoint): γ is not identified on S. With ν' = ν + γμ_S held
        # by stationarity, slack_j(γ) = r_j + γ(μ_S − μ_j); minimize the worst violation over γ exactly
        # (convex piecewise linear: the optimum is at a breakpoint or a pairwise crossing).
        d = float(mu[sup][0]) - mu[off]
        r0 = r[off]
        cands = [0.0] + [float(-r0[i] / d[i]) for i in range(len(d)) if d[i] != 0.0]
        cands += [float((r0[j] - r0[i]) / (d[i] - d[j])) for i in range(len(d)) for j in range(i + 1, len(d))
                  if d[i] != d[j]]
        best = min(cands, key=lambda gm: max(0.0, -float(np.min(r0 + gm * d))))
        gamma = best
        dual = max(0.0, -float(np.min(r0 + best * d))) / V
    else:
        dual = float(max(0.0, -r[off].min()) / V)
    target = 0.0 if E is None else float(abs(mu @ x - E) / max(float(np.ptp(mu)), 1e-300))
    return {"stationarity": stat, "dual_infeasibility": dual, "budget": float(abs(x.sum() - 1.0)),
            "target": target, "negativity": float(max(0.0, -x.min())), "nu": float(coef[0]),
            "gamma": gamma, "V": V, "support": tuple(int(i) for i in np.flatnonzero(sup))}


def slsqp_reference(mu, sigma, E: float | None = None, *, normalize: bool = True, ftol: float | None = 1e-12,
                    maxiter: int = 1000, x0=None):
    """The reader's SLSQP (Σ/(trace Σ/N), (μ − mean μ)/ptp μ, analytic jacobians, bounds (0, None)).

    Documentation reference only: its answer depends on the scipy version (MK-25). Returns (x, result)."""
    mu = np.asarray(mu, dtype=float)
    S = np.asarray(sigma, dtype=float)
    n = len(mu)
    if normalize:
        Sn = S / (np.trace(S) / n)
        rng_mu = float(np.ptp(mu)) if np.ptp(mu) > 0 else 1.0
        mbar = float(mu.mean())
        mun = (mu - mbar) / rng_mu
        En = None if E is None else (E - mbar) / rng_mu
    else:
        Sn, mun, En = S, mu, E
    cons = [{"type": "eq", "fun": lambda x: x.sum() - 1.0, "jac": lambda x: np.ones(n)}]
    if En is not None:
        cons.append({"type": "eq", "fun": lambda x: mun @ x - En, "jac": lambda x: mun})
    start = np.full(n, 1.0 / n) if x0 is None else np.asarray(x0, dtype=float)
    opts: dict[str, Any] = {"maxiter": maxiter}
    if ftol is not None:
        opts["ftol"] = ftol
    res = optimize.minimize(lambda x: x @ Sn @ x, start, jac=lambda x: 2.0 * Sn @ x, method="SLSQP",
                            bounds=[(0.0, None)] * n, constraints=cons, options=opts)
    return res.x, res


# --------------------------------------------------------------------------------------------- #
# analytics
# --------------------------------------------------------------------------------------------- #
def portfolio_analytics(x, sigma) -> dict:
    """E-free risk analytics of weights x: V, risk contributions x_i(Σx)_i, pct, marginal variance 2Σx,
    Herfindahl, effective number of holdings 1/Σx² (MK-11), diversification ratio x'sd/√V, PCA risk shares
    (ascending eigenvalues) and ENB = exp(entropy of the shares). V counts as 0 when |V| < 1e-12·trace Σ/N
    (the contract MV7 clamp); pct, shares, DR and ENB are then NaN (MK-24)."""
    x = np.asarray(x, dtype=float)
    S = np.asarray(sigma, dtype=float)
    sx = S @ x
    V = float(x @ sx)
    if abs(V) < 1e-12 * float(np.trace(S)) / S.shape[0]:
        V = 0.0
    rc = x * sx
    pct = rc / V if V != 0.0 else np.full_like(rc, np.nan)
    sd = np.sqrt(np.diag(S))
    w, Q = np.linalg.eigh(S)
    f = Q.T @ x
    shares = f * f * w / V if V != 0.0 else np.full_like(f, np.nan)
    with np.errstate(divide="ignore", invalid="ignore"):
        ent = -float(np.sum(np.where(shares > 0, shares * np.log(np.where(shares > 0, shares, 1.0)), 0.0)))
    herf = float(x @ x)
    return {"V": V, "rc": rc, "pct_rc": pct, "marginal_variance": 2.0 * sx, "herfindahl": herf,
            "effective_n_holdings": 1.0 / herf, "diversification_ratio": float(x @ sd) / math.sqrt(V)
            if V > 0 else math.nan, "pca_risk_shares": shares, "enb": math.exp(ent) if V != 0.0 else math.nan,
            "eigenvalues": w}


def panel_skew(panel, x) -> dict:
    """S1 (MK-22): r_p = panel @ x, M3 (1/T), g1 (biased), G1 (adjusted)."""
    rp = np.asarray(panel, dtype=float) @ np.asarray(x, dtype=float)
    d = rp - rp.mean()
    m2 = float((d ** 2).mean())
    m3 = float((d ** 3).mean())
    n = len(rp)
    g1 = m3 / m2 ** 1.5
    return {"r_p": rp, "M3": m3, "g1": g1, "G1": g1 * math.sqrt(n * (n - 1)) / (n - 2)}


def annualize_linear(mu, sigma, k: float):
    """(kμ, kΣ): exact for summed log returns, first order for simple returns (MK-10)."""
    return k * np.asarray(mu, dtype=float), k * np.asarray(sigma, dtype=float)


def annualize_compound(mu, sigma, k: int):
    """Exact i.i.d. compounding of simple returns (MK-10): μ_k = (1 + μ)^k − 1,
    Σ_k,ij = ((1+μ_i)(1+μ_j) + σ_ij)^k − ((1+μ_i)(1+μ_j))^k. Scalars give scalars.

    Evaluated in exact rational arithmetic (``fractions.Fraction`` on the float inputs) and rounded once: the
    float difference of two powers of ≈ 1.22 cancels ≈ 3 digits (review R2-5; the earlier float form put the
    MV-G3 golden 9.9e-13 relative off)."""
    mu_a = np.asarray(mu, dtype=float)
    sig_a = np.asarray(sigma, dtype=float)
    if mu_a.ndim == 0:
        g = 1 + Fraction(float(mu_a))
        return float(g ** k - 1), float((g * g + Fraction(float(sig_a))) ** k - (g * g) ** k)
    g = [1 + Fraction(float(v)) for v in mu_a]
    n = len(g)
    mk = np.array([float(gi ** k - 1) for gi in g])
    sk = np.array([[float((g[i] * g[j] + Fraction(float(sig_a[i, j]))) ** k - (g[i] * g[j]) ** k)
                    for j in range(n)] for i in range(n)])
    return mk, sk


def segment_variance(x, y, sigma, lam):
    """V(λx + (1 − λ)y) (footnote 12), array over λ."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    S = np.asarray(sigma, dtype=float)
    lam = np.atleast_1d(np.asarray(lam, dtype=float))
    P = lam[:, None] * x + (1.0 - lam[:, None]) * y
    return np.einsum("ij,jk,ik->i", P, S, P)


def add_uncorrelated_asset(sigma, sd_new: float) -> dict:
    """MK-06 oracle: GMV variance after adding an uncorrelated asset of sd ``sd_new``: long-only by
    enumeration, unconstrained 1/A (A = 1'Σ⁻¹1 by Cholesky), and the formula 1/(1/V_old + 1/s²) for each."""
    S = np.asarray(sigma, dtype=float)
    n = S.shape[0]
    s2 = sd_new * sd_new
    S5 = np.zeros((n + 1, n + 1))
    S5[:n, :n] = S
    S5[n, n] = s2
    _, v_old, _ = gmv_enumeration(S)
    _, v_new, _ = gmv_enumeration(S5)
    a_old = float(np.ones(n) @ _chol_solve(S, np.ones(n)))
    a_new = float(np.ones(n + 1) @ _chol_solve(S5, np.ones(n + 1)))
    return {"V_old_long_only": v_old, "V_new_long_only": v_new,
            "formula_long_only": 1.0 / (1.0 / v_old + 1.0 / s2),
            "V_old_unconstrained": 1.0 / a_old, "V_new_unconstrained": 1.0 / a_new,
            "formula_unconstrained": 1.0 / (a_old + 1.0 / s2)}


def dirichlet_variances(sigma, n_draws: int, seed: int) -> np.ndarray:
    """x'Σx for ``n_draws`` flat Dirichlet weights (MV-G11 cloud; stream not promised across numpy)."""
    S = np.asarray(sigma, dtype=float)
    X = np.random.default_rng(seed).dirichlet(np.ones(S.shape[0]), size=n_draws)
    return np.einsum("ij,jk,ik->i", X, S, X)


def sample_cov_rank(T: int, N: int, ddof: int, seed: int = 7) -> int:
    """Rank of np.cov of a (T, N) standard-normal panel (MK-14: min(N, T − 1))."""
    X = np.random.default_rng(seed).standard_normal((T, N))
    return int(np.linalg.matrix_rank(np.cov(X, rowvar=False, ddof=ddof)))


# --------------------------------------------------------------------------------------------- #
# golden index
# --------------------------------------------------------------------------------------------- #
def _ro(obj):
    if isinstance(obj, dict):
        return MappingProxyType({k: _ro(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return tuple(_ro(v) for v in obj)
    return obj


class Golden:
    """One contract Appendix A entry of this domain: ``setup`` (inputs), ``values`` (full-precision results
    computed once with this module; reader measurements under "documentation"), provenance ``label``,
    ``errata`` ids, contract section ``where`` and ``note``."""

    __slots__ = ("id", "setup", "values", "label", "errata", "where", "note")

    def __init__(self, id: str, setup: Mapping[str, Any], values: Mapping[str, Any], label: str,
                 errata: Sequence[str] = (), where: str = "", note: str = ""):
        self.id = id
        self.setup = _ro(setup)
        self.values = _ro(values)
        self.label = label
        self.errata = tuple(errata)
        self.where = where
        self.note = note

    def __repr__(self) -> str:
        return f"Golden({self.id!r}, label={self.label!r}, errata={self.errata!r})"


def _t(a) -> tuple:
    return tuple(float(v) for v in np.asarray(a, dtype=float).ravel())


_G4_PAIR = (0.2, 0.3)
_G9_E = (0.08, 0.10)
_G10_DOC_UNIVERSES = 3
_G15_CASES = ((0.2, 0.3, 0.4), (0.1, 0.3, 0.6), (0.2, 0.3, 1.0), (0.2, 0.3, -1.0))


def _rc_MV_G3() -> dict:
    lm, lv = annualize_linear(4e-4, 0.01 ** 2, 252)
    cm, cv = annualize_compound(4e-4, 0.01 ** 2, 252)
    return {"linear_E": float(lm), "linear_V": float(lv), "compound_E": float(cm), "compound_V": float(cv)}


def _rc_MV_G4() -> dict:
    s1, s2 = _G4_PAIR
    w = s2 / (s1 + s2)
    return {"effective_n_2_m1": portfolio_analytics([2.0, -1.0], np.eye(2))["effective_n_holdings"],
            "rho_m1_w": w, "rho_m1_V": two_asset_variance(w, s1, s2, -1.0)}


def _rc_MV_G5() -> dict:
    mu, S = universe("U4")
    x, _, _ = gmv_enumeration(S)
    a = portfolio_analytics(x, S)
    return {"effective_n_holdings": a["effective_n_holdings"], "diversification_ratio": a["diversification_ratio"],
            "pca_risk_shares": _t(a["pca_risk_shares"]), "enb": a["enb"], "rc": _t(a["rc"]),
            "pct_rc": _t(a["pct_rc"]), "V": a["V"]}


def _rc_MV_G6() -> dict:
    s = panel_skew(S1_PANEL, S1_X)
    return {"r_p": _t(s["r_p"]), "M3": s["M3"], "g1": s["g1"], "G1": s["G1"]}


def _rc_MV_G7() -> dict:
    mu, S = universe("U4")
    d = analytic_abcd(mu, S)
    x, V, sup = gmv_enumeration(S)
    return {"A": d["A"], "B": d["B"], "C": d["C"], "D": d["D"], "x_gmv_unconstrained": _t(d["x_gmv"]),
            "E_gmv_unconstrained": d["E_gmv"], "V_gmv_unconstrained": d["V_gmv"],
            "x_gmv_long_only": _t(x), "E_gmv_long_only": float(x @ mu), "V_gmv_long_only": V,
            "support_long_only": sup}


def _rc_MV_G8() -> dict:
    mu, S = universe("U4")
    c = exact_corners(mu, S)
    return {"corners_E": _t(c["E"]), "corners_V": _t(c["V"]), "corners_x": tuple(_t(x) for x in c["x"]),
            "supports": c["supports"]}


def _rc_MV_G9() -> dict:
    mu, S = universe("U4")
    out = {}
    for E in _G9_E:
        x, sup = exact_target(mu, S, E)
        out[f"E{E}"] = {"x": _t(x), "V": float(x @ S @ x), "support": sup,
                        "analytic_V": analytic_variance(mu, S, E)}
    return out


def _rc_MV_G10() -> dict:
    out = []
    for mu, S in random_universes(MV_G10_SEED, _G10_DOC_UNIVERSES):
        c = exact_corners(mu, S)
        out.append({"gmv_V": c["V"][0], "corners_E": _t(c["E"]), "supports": c["supports"]})
    return {"first_universes": tuple(out)}


def _rc_MV_G12() -> dict:
    mu, S = universe("TIE")
    ep = max_e_endpoint(mu, S)
    k = kkt_residuals(MK25_FALSE_SUCCESS_X, mu, S, 0.10)
    return {"x": _t(ep["x"]), "V": ep["V"], "tied": ep["tied"],
            "false_success_V": float(np.asarray(MK25_FALSE_SUCCESS_X) @ S @ np.asarray(MK25_FALSE_SUCCESS_X)),
            "false_success_stationarity": k["stationarity"]}


def _rc_MV_G14() -> dict:
    mu, S = universe("U4")
    d = analytic_abcd(mu, S)
    return {"V_at_B_over_A": analytic_variance(mu, S, d["B"] / d["A"]), "inv_A": 1.0 / d["A"]}


def _rc_MV_G15() -> dict:
    return {"w_star": _t([two_asset_wstar(*c) for c in _G15_CASES]),
            "w_long_only": _t([two_asset_long_only(*c) for c in _G15_CASES]),
            "rho1_sigma_p": abs(two_asset_wstar(0.2, 0.3, 1.0) * 0.2 + (1 - two_asset_wstar(0.2, 0.3, 1.0)) * 0.3)}


def _geo_values(name: str) -> dict:
    mu, S = universe(name)
    g = geometry3(mu, S)
    return {"H": _t(g["H"]), "b": _t(g["b"]), "x_bar": _t(g["x_bar"]), "x3_bar": g["x3_bar"],
            "inside": g["inside"], "E_bar": g["E_bar"], "isomean_slope": g["isomean_slope"],
            "critical_direction": _t(g["critical_direction"]), "gmv_x": _t(g["gmv_x"]), "gmv_E": g["gmv_E"],
            "path_E": _t(g["path_E"]), "path_x": tuple(_t(x) for x in g["path_x"]),
            "path_supports": g["path_supports"]}


def _rc_MV_G16() -> dict:
    return _geo_values("FIG2")


def _rc_MV_G17() -> dict:
    return _geo_values("FIG3")


def _rc_MV_G19() -> dict:
    S = np.array(MK19_SIGMA)
    H, b, _ = reduced_hessian(S)
    xbar = np.linalg.solve(H, -b)
    full = np.r_[xbar, 1 - xbar.sum()]
    return {"eig_2H": _t(eig_2h(S)), "x_bar": _t(xbar), "V_bar": float(full @ S @ full),
            "eig_sigma": _t(np.linalg.eigvalsh(S)), "dup_eig_2H": _t(eig_2h(MK19_DUP_SIGMA))}


def _rc_MV_G20() -> dict:
    out = {}
    for tag, (v, x, y) in (("neg", FN12_NEG), ("pos", FN12_POS)):
        S = np.outer(v, v)
        out[f"fn12_{tag}_V"] = _t(segment_variance(x, y, S, FN12_LAMBDAS))
    _, S = universe("U4")
    out["uncorrelated"] = add_uncorrelated_asset(S, UNCORR_SD)
    return out


_RECOMPUTE = {"MV-G3": _rc_MV_G3, "MV-G4": _rc_MV_G4, "MV-G5": _rc_MV_G5, "MV-G6": _rc_MV_G6,
              "MV-G7": _rc_MV_G7, "MV-G8": _rc_MV_G8, "MV-G9": _rc_MV_G9, "MV-G10": _rc_MV_G10,
              "MV-G12": _rc_MV_G12, "MV-G14": _rc_MV_G14, "MV-G15": _rc_MV_G15, "MV-G16": _rc_MV_G16,
              "MV-G17": _rc_MV_G17, "MV-G19": _rc_MV_G19, "MV-G20": _rc_MV_G20}
#: ids whose deterministic values ``recompute_golden`` regenerates (MV-G11, MV-G18 are documentation only)
RECOMPUTABLE: tuple[str, ...] = tuple(_RECOMPUTE)


def recompute_golden(gid: str) -> dict:
    """Recompute the deterministic part of ``GOLDENS[gid].values`` (everything except "documentation")."""
    if gid not in _RECOMPUTE:
        raise KeyError(f"{gid!r} has no deterministic values to recompute")
    return _RECOMPUTE[gid]()


#: GOLDENS_LITERALS_BEGIN
_STORED: dict[str, dict] = {'MV-G3': {'linear_E': 0.1008,
           'linear_V': 0.0252,
           'compound_E': 0.10603311665110604,
           'compound_V': 0.031192247903151126},
 'MV-G4': {'effective_n_2_m1': 0.2, 'rho_m1_w': 0.6, 'rho_m1_V': 0.0},
 'MV-G5': {'effective_n_holdings': 2.0713901783163173,
           'diversification_ratio': 1.33913494831459,
           'pca_risk_shares': (0.24806495300097584,
                               0.1269252103348569,
                               0.3219095095190273,
                               0.30310032714513946),
           'enb': 3.7980963215648287,
           'rc': (0.00731836678985188, 0.002417879039382112, 0.0011128623058716746, 0.0003714684080041387),
           'pct_rc': (0.6522273398104355, 0.21548616776442328, 0.09918049233887608, 0.03310600008626522),
           'V': 0.011220576543109805},
 'MV-G6': {'r_p': (0.005,
                   0.011000000000000001,
                   -0.002999999999999999,
                   0.026000000000000002,
                   0.008,
                   -0.0059999999999999975),
           'M3': 6.740740740740746e-07,
           'g1': 0.5966639757952634,
           'G1': 0.8170157969844556},
 'MV-G7': {'A': 89.12198015476024,
           'B': 6.291509423215141,
           'C': 0.5044524406738236,
           'D': 5.374709584347954,
           'x_gmv_unconstrained': (0.6522273398104352,
                                   0.21548616776442348,
                                   0.09918049233887605,
                                   0.033106000086265235),
           'E_gmv_unconstrained': 0.07059436305488209,
           'V_gmv_unconstrained': 0.011220576543109801,
           'x_gmv_long_only': (0.6522273398104355,
                               0.21548616776442336,
                               0.0991804923388761,
                               0.03310600008626523),
           'E_gmv_long_only': 0.07059436305488209,
           'V_gmv_long_only': 0.011220576543109805,
           'support_long_only': (0, 1, 2, 3)},
 'MV-G8': {'corners_E': (0.07059436305488209, 0.10982827619687248, 0.1196911196911197, 0.13),
           'corners_V': (0.011220576543109807, 0.03674483168482428, 0.05239349443210428, 0.07840000000000001),
           'corners_x': ((0.6522273398104355, 0.2154861677644232, 0.09918049233887621, 0.03310600008626541),
                         (0.0, 0.20908951420802468, 0.3239082697575429, 0.4670022160344327),
                         (0.0, 0.0, 0.3436293436293463, 0.6563706563706533),
                         (0.0, 0.0, 0.0, 1.0)),
           'supports': ((0, 1, 2, 3), (1, 2, 3), (2, 3))},
 'MV-G9': {'E0.08': {'x': (0.49586736771855167, 0.2139526831793542, 0.15305500335778982, 0.13712494574430467),
                     'V': 0.012687495925073207,
                     'support': (0, 1, 2, 3),
                     'analytic_V': 0.012687495925073193},
           'E0.1': {'x': (0.16338595682793877, 0.21069190542657276, 0.26761292502385575, 0.3583092127216331),
                    'V': 0.025558656783697294,
                    'support': (0, 1, 2, 3),
                    'analytic_V': 0.025558656783697307}},
 'MV-G10': {'first_universes': ({'gmv_V': 7.269200948273651e-06,
                                 'corners_E': (0.00033377710464714766,
                                               0.0003467209871458684,
                                               0.0005003944982236935,
                                               0.0005070137266974986,
                                               0.0005079546829690747),
                                 'supports': ((0, 1, 2, 3, 5), (0, 2, 3, 5), (0, 2, 5), (0, 2))},
                                {'gmv_V': 1.4452341657598504e-05,
                                 'corners_E': (0.0003409235889960559,
                                               0.0003427295921025476,
                                               0.00035988655147985236,
                                               0.00041136421796518426,
                                               0.0005040578103154263,
                                               0.0005487484040969141,
                                               0.0005748597822994912,
                                               0.0005938207119055416),
                                 'supports': ((1, 2, 3, 5),
                                              (1, 3, 5),
                                              (0, 1, 3, 5),
                                              (0, 1, 3, 4, 5),
                                              (0, 1, 3, 4),
                                              (0, 1, 4),
                                              (0, 1))},
                                {'gmv_V': 3.980120186581457e-06,
                                 'corners_E': (0.00029904778264303435,
                                               0.00035832756077353115,
                                               0.00036182744774123184,
                                               0.00040651073328400373,
                                               0.00042774400549255766,
                                               0.00042820292033068463),
                                 'supports': ((0, 1, 2, 3, 4, 5),
                                              (0, 2, 3, 4, 5),
                                              (2, 3, 4, 5),
                                              (3, 4, 5),
                                              (3, 4))})},
 'MV-G12': {'x': (0.4999999999999999, 0.5000000000000001, 0.0),
            'V': 0.021,
            'tied': (0, 1),
            'false_success_V': 0.021549942098558837,
            'false_success_stationarity': 0.14999928059306403},
 'MV-G14': {'V_at_B_over_A': 0.011220576543109803, 'inv_A': 0.011220576543109801},
 'MV-G15': {'w_star': (0.8048780487804877, 1.125, 2.9999999999999973, 0.6),
            'w_long_only': (0.8048780487804877, 1.0, 1.0, 0.6),
            'rho1_sigma_p': 3.3306690738754696e-16},
 'MV-G16': {'H': (0.094, 0.06899999999999999, 0.06899999999999999, 0.07919999999999999),
            'b': (-0.087, -0.06839999999999999),
            'x_bar': (0.8088531187122735, 0.15895372233400423),
            'x3_bar': 0.03219315895372232,
            'inside': True,
            'E_bar': 0.05925553319919518,
            'isomean_slope': -1.7999999999999996,
            'critical_direction': (-1.3704448915716518, 0.5626350696773226),
            'gmv_x': (0.8088531187122735, 0.15895372233400415, 0.03219315895372235),
            'gmv_E': 0.05925553319919518,
            'path_E': (0.05925553319919518, 0.11544861337683525, 0.14),
            'path_x': ((0.8088531187122736, 0.158953722334004, 0.03219315895372232),
                       (0.0, 0.49102773246329523, 0.508972267536705),
                       (0.0, 0.0, 1.0)),
            'path_supports': ((0, 1, 2), (1, 2))},
 'MV-G17': {'H': (0.0489, 0.04635, 0.04635, 0.0775),
            'b': (-0.0525, -0.05875),
            'x_bar': (0.8198275586341767, 0.26775474396523746),
            'x3_bar': -0.08758230259941424,
            'inside': False,
            'E_bar': 0.04102605811100399,
            'isomean_slope': -1.6,
            'critical_direction': (-2.365319211479033, 0.7694521993813317),
            'gmv_x': (0.7388724035608307, 0.2611275964391692, 0.0),
            'gmv_E': 0.04783382789317507,
            'path_E': (0.04783382789317507, 0.04929948463447224, 0.09327752736638763, 0.12),
            'path_x': ((0.738872403560831, 0.26112759643916905, 0.0),
                       (0.6900171788509252, 0.3099828211490749, 0.0),
                       (0.0, 0.5344494526722456, 0.46555054732775436),
                       (0.0, 0.0, 1.0)),
            'path_supports': ((0, 1), (0, 1, 2), (1, 2))},
 'MV-G19': {'eig_2H': (0.006306831231470189, 0.2536931687685298),
            'x_bar': (1.9999999999999958, -0.9999999999999969),
            'V_bar': 9.244463733058732e-32,
            'eig_sigma': (0.0, 0.04, 0.05),
            'dup_eig_2H': (0.0, 0.2)},
 'MV-G20': {'fn12_neg_V': (0.010000000000000002,
                           0.0025000000000000005,
                           0.0,
                           0.0025000000000000005,
                           0.010000000000000002),
            'fn12_pos_V': (0.015625000000000003, 0.015625000000000003, 0.015625, 0.015625, 0.015625),
            'uncorrelated': {'V_old_long_only': 0.011220576543109805,
                             'V_new_long_only': 0.007486911497412012,
                             'formula_long_only': 0.007486911497412013,
                             'V_old_unconstrained': 0.011220576543109801,
                             'V_new_unconstrained': 0.0074869114974120115,
                             'formula_unconstrained': 0.0074869114974120115}}}
#: GOLDENS_LITERALS_END


def _v(gid: str, documentation: Mapping[str, Any] | None = None) -> dict:
    out = dict(_STORED.get(gid, {}))
    if documentation is not None:
        out["documentation"] = documentation
    return out


_U4_SETUP = {"mu": U4_MU, "sd": U4_SD, "corr": U4_CORR}

_G: list[Golden] = [
    Golden("MV-G3", {"m": 4e-4, "s": 0.01, "k": 252}, _v("MV-G3"), "spec✓ MK-10", ("MK-10",), "§4.2 MV-G3",
           "Linear kμ, kσ² vs exact i.i.d. compounding of simple returns."),
    Golden("MV-G4", {"x": (2.0, -1.0), "pair_sd": _G4_PAIR, "rho": -1.0}, _v("MV-G4"), "own (MK-11, MK-24)",
           ("MK-11", "MK-24"), "§4.2 MV-G4",
           "1/Σx² = 0.2 for x = (2, −1) (ill-behaved for long / short); the ρ = −1 riskless mix w = σ₂/(σ₁ + σ₂) "
           "has V ≈ 0 (pct risk contributions NaN, MK-24)."),
    Golden("MV-G5", _U4_SETUP, _v("MV-G5"), "own (MK-11)", ("MK-11",), "§4.2 MV-G5",
           "Analytics of the U4 long-only GMV (= the unconstrained GMV: interior). PCA shares in ascending "
           "eigenvalue order; ENB = exp(entropy) labelled post-1952 extension."),
    Golden("MV-G6", {"panel": S1_PANEL, "x": S1_X}, _v("MV-G6"), "own (MK-22 convention)", ("MK-22",),
           "§4.2 MV-G6", "M3 with 1/T; g1 = scipy skew bias=True; G1 adjusted."),
    Golden("MV-G7", _U4_SETUP, _v("MV-G7"), "own (exact enumeration = Cholesky to 2e-18)", ("MK-01",),
           "§4.2 MV-G7", "U4 is interior: the long-only GMV equals the unconstrained Σ⁻¹1/A."),
    Golden("MV-G8", _U4_SETUP, _v("MV-G8"), "own", ("MK-07", "MK-21"), "§4.2 MV-G8",
           "Corners from the exact pieces: full support to 0.10983, asset 1 leaves, then {3, 4} from 31/259 "
           "(x (0, 0, 89/259, 170/259)), vertex 4 at 0.13 (V .0784)."),
    Golden("MV-G9", {**_U4_SETUP, "E": _G9_E}, _v("MV-G9"), "own", ("MK-08",), "§4.2 MV-G9",
           "Interior points on the full-support piece (= analytic V(E))."),
    Golden("MV-G10", {"seed": MV_G10_SEED, "n_universes": 40, "n_assets": 6, "points": 23, "scale": "daily /252",
                      "w_tol": 1e-8},
           _v("MV-G10", {"reader_worst_abs_dx": 1.338e-6, "reader_worst_rel_dV": 3.714e-11,
                         "reader_worst_stationarity": 2.324e-5, "reader_failures": 0,
                         "reader_support_mismatches": 0, "slsqp": "normalized, ftol 1e-12, warm sweep"}),
           "spec✓ MK-07 order of magnitude", ("MK-07", "MK-08", "MK-25"), "§4.2 MV-G10",
           "Deterministic part: exact corners of the first universes of the seeded stream (PCG64 "
           "standard_normal / uniform are stable across numpy versions). SLSQP measurements are documentation."),
    Golden("MV-G11", {**_U4_SETUP, "n_draws": 10_000, "rtol": 1e-9},
           _v("MV-G11", {"rule": "V_GMV <= V(x)(1 + 1e-9) over flat Dirichlet draws; seed recorded (R3)"}),
           "own (MK-16)", ("MK-16",), "§4.2 MV-G11", "Documentation: Dirichlet streams are not promised."),
    Golden("MV-G12", {"mu": TIE_MU, "sigma": TIE_SIGMA, "false_success_x": MK25_FALSE_SUCCESS_X},
           _v("MV-G12", {"scipy_1.18.1_slsqp": MK25_FALSE_SUCCESS_X, "scipy_1.11.4_slsqp": (0.5, 0.5, 0.0)}),
           "spec✓ MK-13 V; errata-fix MK-25", ("MK-13", "MK-25"), "§0.4, §4.2 MV-G12",
           "Endpoint = GMV restricted to argmax μ (tie {0, 1}) → (.5, .5, 0), V .021; the scipy 1.18.1 false "
           "success has relative stationarity 0.150 (V +2.62%)."),
    Golden("MV-G14", _U4_SETUP, _v("MV-G14", {"reader_diff": 1.734723475976807e-18}), "spec✓ MK-01", ("MK-01",),
           "§4.2 MV-G14", "V(B/A) = 1/A."),
    Golden("MV-G15", {"cases_s1_s2_rho": _G15_CASES}, _v("MV-G15"), "spec✓ MK-02, MK-18", ("MK-02", "MK-18"),
           "§4.2 MV-G15", "w* 33/41, 1.125 (long-only 1), 3 (ρ = 1 riskless short), .6 (ρ = −1)."),
    Golden("MV-G16", {"mu": FIG2_MU, "sd": FIG2_SD, "corr": FIG2_CORR}, _v("MV-G16"), "own (MK-12 sequence ✓)",
           ("MK-03", "MK-12", "MK-20"), "§4.2 MV-G16", "X̄ inside: path {1,2,3} then {2,3} to the vertex."),
    Golden("MV-G17", {"mu": FIG3_MU, "sd": FIG3_SD, "corr": FIG3_CORR}, _v("MV-G17"), "own (MK-12 sequence ✓)",
           ("MK-12",), "§4.2 MV-G17", "X̄ outside (X₃ < 0): initial edge {1,2}, then {1,2,3}, then {2,3}."),
    Golden("MV-G18", {"universes": ("FIG2", "FIG3"), "E_points": 9},
           _v("MV-G18", {"reader_sv2": (1.833629362848e-16, 2.173512437857e-16), "bound": 1e-12}),
           "own (MK-20)", ("MK-03", "MK-20"), "§4.2 MV-G18",
           "Documentation: the second singular value of the centred tangency points is rounding noise."),
    Golden("MV-G19", {"sigma": MK19_SIGMA, "dup_sigma": MK19_DUP_SIGMA}, _v("MV-G19"),
           "spec✓ MK-04 / MK-17 with the 2H clarification", ("MK-04", "MK-17"), "§4.2 MV-G19",
           "Σ singular (R₂ = 2R₁) but eig(2H) > 0; the duplicate R₂ = R₁ + c gives eig(2H) (0, .2)."),
    Golden("MV-G20", {"fn12_neg": FN12_NEG, "fn12_pos": FN12_POS, "lambdas": FN12_LAMBDAS, **_U4_SETUP,
                      "uncorr_sd": UNCORR_SD}, _v("MV-G20"), "spec✓ MK-05, MK-15; MK-06 formula on own fixture",
           ("MK-05", "MK-06", "MK-15"), "§4.2 MV-G20",
           "ρ = −1 pair: V(½) = 0; same-sign v: V constant; uncorrelated σ .15 added to U4."),
]

#: every Appendix A id of this domain
APPENDIX_A_IDS: tuple[str, ...] = tuple(g.id for g in _G)

GOLDENS: Mapping[str, Golden] = _ro({g.id: g for g in _G})
