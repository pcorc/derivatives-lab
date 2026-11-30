"""Closed-form mean-variance oracles: the unconstrained two-fund frontier and the two-asset forms [R-exact].

"Standard extension, not in the 1952 paper." The paper's baseline is long-only (P5); dropping x ≥ 0 gives the
classical closed forms used here as validation oracles and for the analytic parabola of Fig. 6 on the interior
stretch (where the long-only solution has full support and the two frontiers coincide).

Equations (Algorithm D; catalog MK.C10, MK.C11)
    A = 1'Σ⁻¹1, B = 1'Σ⁻¹μ, C = μ'Σ⁻¹μ, D = AC − B² (> 0 unless μ ∝ 1, Cauchy–Schwarz; MK-01).
    Unconstrained GMV: x = Σ⁻¹1/A, E_gmv = B/A, V_gmv = 1/A (named the *unconstrained* GMV: the long-only GMV of
    §3.3 is ``frontier.gmv``; they agree only when Σ⁻¹1/A ≥ 0, ERRATA MK-01).
    Frontier: x(E) = λΣ⁻¹1 + γΣ⁻¹μ, λ = (C − BE)/D, γ = (AE − B)/D; V(E) = (AE² − 2BE + C)/D, a parabola
    symmetric about B/A with V(B/A) = 1/A and dV/dE = 0 there.
    Two assets (MK-02, MK-18): σ_p² = w²σ₁² + (1 − w)²σ₂² + 2w(1 − w)ρσ₁σ₂; the unconstrained minimizer
    w* = (σ₂² − ρσ₁σ₂)/(σ₁² + σ₂² − 2ρσ₁σ₂) (it can leave [0, 1]: σ (.1, .3), ρ .6 gives 1.125); long-only
    w = clip(w*, 0, 1); V_min = σ₁²σ₂²(1 − ρ²)/(σ₁² + σ₂² − 2ρσ₁σ₂). ρ = 1, σ₁ ≠ σ₂: w* = σ₂/(σ₂ − σ₁) outside
    [0, 1], a riskless short-sale combination (σ (.2, .3): w* 3, MK-18); ρ = −1: riskless long-only mix at
    w = σ₂/(σ₁ + σ₂). The denominator Var(R₁ − R₂) is 0 iff σ₁ = σ₂ and ρ = 1: every w has the same σ_p
    (``degenerate``; w* NaN).

Numerics (contract MV5)
    Cholesky solves only (``scipy.linalg.cho_factor`` / ``cho_solve``; Σ⁻¹ is never formed). Raises ValueError
    naming inputs when cond(Σ) = λmax/λmin > ``cond_max`` (default 1e10; singular Σ counts as inf) or when
    D ≤ 1e-12·AC (μ ∝ 1: the frontier degenerates to the GMV, footnote 9).

Units
    A in 1/(decimal² per period), B in 1/decimal, C dimensionless, D in 1/(decimal² per period); E, V as in
    ``types``.

Measures
    The inputs' label ("P" or "P-forecast:<model>"); ``two_asset`` results carry "P" (pure closed forms of the
    supplied P moments).

Sources: SPEC_markowitz_1952 §3.5, §3.6, §3.9.5, §6 Algorithm D; catalog MK.C10, MK.C11; Phase 8 contract §0.3
MV5, §4.1; ERRATA MK-01, MK-02, MK-18, MK-24.

Limitations
    The unconstrained frontier allows unbounded short sales (no box bounds; MK.C14 Deferred).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
from scipy import linalg as sla

from .types import AnalyticFrontier, MeanVarInputs, TwoAssetResult, real_scalar

__all__ = ["unconstrained_frontier", "two_asset", "COND_MAX", "D_RTOL"]

COND_MAX = 1e10
D_RTOL = 1e-12
TAG = "standard extension, not in the 1952 paper"


def unconstrained_frontier(inputs: Any, *, cond_max: Any = COND_MAX) -> AnalyticFrontier:
    """The unconstrained (short sales allowed, fully invested) frontier by Cholesky solves (module docstring).

    Raises ValueError naming inputs when cond(Σ) > ``cond_max`` or D ≤ 1e-12·AC. Returns an
    ``AnalyticFrontier`` (``weights(E)``, ``variance(E)``); labelled "standard extension, not in the 1952 paper".
    """
    if not isinstance(inputs, MeanVarInputs):
        raise ValueError(f"inputs must be a MeanVarInputs, got {type(inputs).__name__}")
    cmax = real_scalar(cond_max, "cond_max", lo=1.0)
    S = np.asarray(inputs.sigma)
    mu = np.asarray(inputs.mu)
    ev = np.linalg.eigvalsh(S)
    cond = float(ev[-1] / ev[0]) if ev[0] > 0.0 else math.inf
    if cond > cmax:
        raise ValueError(f"inputs: cond(Sigma) = {cond:.6g} exceeds cond_max = {cmax:g}; the closed-form "
                         "frontier needs a well-conditioned positive definite Sigma (use frontier.gmv / "
                         "efficient_frontier, or repair / regularize Sigma)")
    with np.errstate(all="ignore"):
        cf = sla.cho_factor(S, lower=True, check_finite=True)
        one = np.ones(mu.size)
        si1 = sla.cho_solve(cf, one, check_finite=True)
        sim = sla.cho_solve(cf, mu, check_finite=True)
    A, B, C = float(one @ si1), float(one @ sim), float(mu @ sim)
    D = A * C - B * B
    if not D > D_RTOL * A * C:
        raise ValueError(f"inputs: D = AC - B^2 = {D!r} <= {D_RTOL:g} AC: mu is proportional to 1 (equal means, "
                         "footnote 9) and the frontier degenerates to the GMV")
    return AnalyticFrontier(A=A, B=B, C=C, D=D, E_gmv=B / A, V_gmv=1.0 / A, x_gmv=si1 / A, si1=si1, sim=sim,
                            tag=TAG, assets=inputs.assets, measure=inputs.measure, units=inputs.units,
                            diagnostics={"cond": cond, "cond_max": cmax, "solver": "cholesky (scipy.linalg)",
                                         "note": "unconstrained GMV (B/A, 1/A), not the long-only GMV (MK-01)"})


def two_asset(sigma1: Any, sigma2: Any, rho: Any, *, mu1: Any = None, mu2: Any = None) -> TwoAssetResult:
    """Two-asset closed forms (module docstring; catalog MK.C11; ERRATA MK-02, MK-18).

    ``sigma1``, ``sigma2`` ≥ 0 (decimal per √period); ``rho`` in [−1, 1]; optional means ``mu1``, ``mu2`` (both
    or neither) give E_star / E_long_only. Weights are on asset 1.
    """
    s1 = real_scalar(sigma1, "sigma1", lo=0.0)
    s2 = real_scalar(sigma2, "sigma2", lo=0.0)
    r = real_scalar(rho, "rho", lo=-1.0, hi=1.0)
    if (mu1 is None) != (mu2 is None):
        raise ValueError("mu1 and mu2 must be given together (or neither)")
    m1 = None if mu1 is None else real_scalar(mu1, "mu1")
    m2 = None if mu2 is None else real_scalar(mu2, "mu2")
    den = s1 * s1 + s2 * s2 - 2.0 * r * s1 * s2
    scale = s1 * s1 + s2 * s2
    degenerate = not den > 1e-15 * scale if scale > 0.0 else True
    notes = []
    if degenerate:
        w_star = math.nan
        w_lo = math.nan
        v_min = s1 * s1
        v_lo = s1 * s1
        notes.append("Var(R1 - R2) = 0 (sigma1 = sigma2, rho = 1): every w has the same variance (MK-02)")
    else:
        w_star = (s2 * s2 - r * s1 * s2) / den
        w_lo = min(max(w_star, 0.0), 1.0)
        v_min = s1 * s1 * s2 * s2 * (1.0 - r * r) / den
        v_lo = w_lo * w_lo * s1 * s1 + (1.0 - w_lo) ** 2 * s2 * s2 + 2.0 * w_lo * (1.0 - w_lo) * r * s1 * s2
        if v_lo < 0.0 and abs(v_lo) < 1e-15 * scale:
            v_lo = 0.0
    riskless_short = bool(r == 1.0 and not degenerate and (w_star < 0.0 or w_star > 1.0))
    if riskless_short:
        notes.append("rho = 1: the unconstrained minimizer is a riskless short-sale combination (MK-18); "
                     "'no diversification benefit' holds only for 0 <= w <= 1")
    riskless_long = bool(r == -1.0 and not degenerate)
    if riskless_long:
        notes.append("rho = -1: riskless long-only mix at w = sigma2/(sigma1 + sigma2)")
    E_star = E_lo = None
    if m1 is not None and m2 is not None:
        if not degenerate:
            E_star = w_star * m1 + (1.0 - w_star) * m2
            E_lo = w_lo * m1 + (1.0 - w_lo) * m2
        else:
            E_star = E_lo = math.nan
    units = {"sigma1": "decimal per sqrt(period)", "sigma2": "decimal per sqrt(period)", "rho": "dimensionless",
             "w_star_unconstrained": "fraction of wealth in asset 1", "w_long_only": "fraction of wealth in asset 1",
             "V_min": "decimal^2 per period", "V_long_only": "decimal^2 per period",
             "E_star": "decimal per period", "E_long_only": "decimal per period", "degenerate": "flag",
             "riskless_short": "flag", "riskless_long": "flag"}
    return TwoAssetResult(sigma1=s1, sigma2=s2, rho=r, w_star_unconstrained=w_star, w_long_only=w_lo,
                          V_min=v_min, V_long_only=v_lo, degenerate=degenerate, riskless_short=riskless_short,
                          riskless_long=riskless_long, E_star=E_star, E_long_only=E_lo, tags=(TAG,), measure="P",
                          units=units, diagnostics={"denominator": den, "notes": tuple(notes)})
