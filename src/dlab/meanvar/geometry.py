"""Three-security geometry of Markowitz (1952), Figs. 2 and 3: isomeans, isovariance ellipses, the critical line
and the efficient path [R-exact].

Purpose
    Algorithm E of SPEC_markowitz_1952 §6 (catalog MK.C12; paper pp. 83–87): the (X₁, X₂) plane after
    eliminating X₃ = 1 − X₁ − X₂ (G1), with the attainable triangle, the parallel isomean lines (G2), the
    concentric isovariance ellipses of the footnote-8 polynomial centred at X̄, the critical line l (the locus of
    isomean / ellipse tangency, a straight line through X̄) and the long-only efficient path from the attainable
    minimum-variance point to the max-E vertex.

Equations
    (G2) E = μ₃ + X₁(μ₁ − μ₃) + X₂(μ₂ − μ₃) = μ₃ + g'X, g = (μ₁ − μ₃, μ₂ − μ₃).
    Isomean E = E₀: X₂ = (E₀ − μ₃)/g₂ − (g₁/g₂)X₁ (slope −g₁/g₂; vertical lines X₁ = (E₀ − μ₃)/g₁ when g₂ = 0).
    Footnote 8: V(X₁, X₂) = X'HX + 2b'X + σ₃₃ with
        H = [[σ₁₁ − 2σ₁₃ + σ₃₃, σ₁₂ − σ₁₃ − σ₂₃ + σ₃₃], [·, σ₂₂ − 2σ₂₃ + σ₃₃]], b = (σ₁₃ − σ₃₃, σ₂₃ − σ₃₃).
    The Hessian of V is 2H (the printed eigenvalues of MK-04 / MK-17 are those of 2H; the PD conclusion is the
    same). X̄ = −H⁻¹b (the ellipse centre, the unconstrained-in-the-plane minimizer).
    Critical line (ERRATA MK-03): the 3 × 3 KKT system [H g; g' 0][X; ν] = [−b; E₀ − μ₃] (2 weights + 1
    multiplier), equivalently X(E₀) = X̄ + t H⁻¹g with t = (E₀ − E(X̄))/(g'H⁻¹g): affine in E₀, a straight line
    through X̄ with direction H⁻¹g (``critical_direction``).
    Efficient path (ERRATA MK-12): the long-only critical-line (active-set) sequence for E from E_GMV(long-only)
    to max μ — an initial edge leg when X̄ lies outside the triangle (Fig. 3), the critical line inside it, edges
    to the max-E vertex — taken from ``solvers.exact_frontier`` (exact enumeration, N = 3).
    Degeneracy guard (MK-04, MK-17): ellipses need H ≻ 0 (no nonzero zero-sum d with d'Σd = 0), tested on
    eig(2H) ≤ 1e-12·max|eig| — never on cond(Σ) (Σ = [[.01, .02, 0], [.02, .04, 0], [0, 0, .04]] is singular,
    R₂ = 2R₁, yet eig(2H) = (0.0063, 0.2537) > 0 with X̄ = (2, −1) riskless; a duplicate R₂ = R₁ + c gives
    eig(2H) = (0, 0.2) and the guard fires).

Units
    X fractions of wealth; E decimal per period; H, b, σ₃₃, V decimal² per period.

Measures
    The inputs' label ("P" or "P-forecast:<model>").

Sources: SPEC_markowitz_1952 §3.4, §4 Figs. 2, 3, 7, §6 Algorithm E, §9.3.6; catalog MK.C12; Phase 8 contract
§0.3 MV5, §4.1; ERRATA MK-03, MK-04, MK-12, MK-17, MK-20 and the Phase 8 MK-04 / MK-17 clarification.

Limitations
    N = 3 only (else ValueError naming inputs); the Figs. 4 / 5 four-asset tetrahedron and paraboloid are
    Deferred (MK.C13 optional). A degenerate H raises (the ellipses do not exist).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .solvers import exact_frontier
from .types import GeometryResult, MeanVarInputs

__all__ = ["three_asset", "H_RTOL"]

H_RTOL = 1e-12


def three_asset(inputs: Any) -> GeometryResult:
    """The three-asset geometry of the 1952 paper (module docstring). ``inputs`` must have N = 3 (else
    ValueError naming inputs); a degenerate reduced matrix H (eig(2H) ≤ 1e-12·max) raises naming inputs."""
    if not isinstance(inputs, MeanVarInputs):
        raise ValueError(f"inputs must be a MeanVarInputs, got {type(inputs).__name__}")
    if inputs.n != 3:
        raise ValueError(f"inputs must have exactly N = 3 assets for the three-security geometry, got N = "
                         f"{inputs.n}")
    S = np.asarray(inputs.sigma)
    mu = np.asarray(inputs.mu)
    h12 = S[0, 1] - S[0, 2] - S[1, 2] + S[2, 2]
    H = np.array([[S[0, 0] - 2.0 * S[0, 2] + S[2, 2], h12], [h12, S[1, 1] - 2.0 * S[1, 2] + S[2, 2]]])
    b = np.array([S[0, 2] - S[2, 2], S[1, 2] - S[2, 2]])
    s33 = float(S[2, 2])
    eig2 = np.linalg.eigvalsh(2.0 * H)
    big = float(np.max(np.abs(eig2)))
    if not eig2[0] > H_RTOL * big:
        raise ValueError(f"inputs: the reduced footnote-8 matrix is not positive definite (eig(2H) = "
                         f"{eig2.tolist()}): two distinct budget portfolios differ only by a constant, so the "
                         "isovariance ellipses degenerate (ERRATA MK-04, MK-17)")
    x_bar = np.linalg.solve(H, -b)
    x3 = 1.0 - float(x_bar.sum())
    full = np.array([x_bar[0], x_bar[1], x3])
    inside = bool(x_bar.min() >= 0.0 and x3 >= 0.0)
    g = np.array([mu[0] - mu[2], mu[1] - mu[2]])
    diag: dict[str, Any] = {}
    if g[1] != 0.0:
        slope = float(-g[0] / g[1])
        diag["isomean_form"] = "X2 = intercept(E0) + slope X1"
    else:
        slope = math.nan
        diag["isomean_form"] = ("vertical: X1 = (E0 - mu3)/(mu1 - mu3) (mu2 = mu3)" if g[0] != 0.0 else
                                "degenerate: mu1 = mu2 = mu3, every portfolio has the same E (footnote 9)")
    direction = np.linalg.solve(H, g)
    fr = exact_frontier(inputs)
    diag["path_method"] = "solvers.exact_frontier (parametric active-set enumeration, N = 3)"
    diag["degenerate_mu"] = fr.degenerate
    return GeometryResult(mu=mu, sigma=S, H=H, b=b, sigma33=s33, eig_2H=eig2, x_bar=x_bar, x3_bar=x3,
                          inside=inside, E_bar=float(mu @ full), V_bar=float(full @ S @ full), isomean_slope=slope,
                          critical_direction=direction, path_E=fr.corners_E, path_x=fr.corners_x,
                          path_supports=fr.corner_supports, regime="inside" if inside else "outside",
                          gmv_x=fr.gmv.x, assets=inputs.assets, measure=inputs.measure, units=inputs.units,
                          diagnostics=diag)
