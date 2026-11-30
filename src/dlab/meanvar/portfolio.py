"""Portfolio statistics of a weight vector: E, V, risk contributions, concentration and diversification [R-exact] [X].

Purpose
    Algorithm B of SPEC_markowitz_1952 §6 (catalog MK.C06; contract MV7): the (E, V) of a weight vector, the
    Euler risk decomposition, concentration (Herfindahl, effective number of holdings), the post-1952
    diversification analytics, the S1 third-moment diagnostic of a returns panel, and the footnote-12 segment
    variance V(λx + (1 − λ)y) of Fig. 7.

Equations
    (P2) E = μ'x;  (P3 / E6) V = x'Σx = Σ_i x_i²σ_ii + 2Σ_{i<j} x_i x_j σ_ij;  σ = √V.
    Euler: RC_i = x_i (Σx)_i, Σ_i RC_i = V; pct_i = RC_i / V (NaN with a diagnostic when V = 0, MK-24);
    marginal variance ∂V/∂x_i = 2(Σx)_i.
    Herfindahl HHI = Σx_i²; effective number of holdings 1/HHI (MK-11: not "effective number of bets";
    ill-behaved for long / short weights: x = (2, −1) gives 0.2).
    [X post-1952] diversification ratio DR = x'σ_vec/√V; PCA risk shares p_k = (q_k'x)² λ_k / V on the
    eigenvectors of Σ (ascending λ); ENB = exp(−Σ p_k ln p_k) (Meucci 2009). With tied eigenvalues (within
    1e-12·max λ) the principal components are not unique, so the shares and ENB are NaN plus a diagnostic.
    (S1, MK-22) r_p = R x per period of the panel; M3 = (1/T) Σ (r_p − r̄_p)³; g1 = M3 / m2^{3/2} (scipy
    ``skew(bias=True)``); G1 = g1 √(T(T − 1))/(T − 2). None without a panel.
    Footnote 12 (MK-05, MK-15): V(λx + (1 − λ)y); for equal-V x, y it is V[1 − 2λ(1 − λ)(1 − ρ)], equal to V on
    (0, 1) iff ρ(x, y) = +1.

Units
    E decimal per input period; V, RC, marginal variance decimal² per period; σ decimal per √period; pct, shares
    fractions; HHI, DR, counts dimensionless; M3 decimal³ per period.

Numerics (MV7, MK-19)
    V is clamped to 0 when |V| < 1e-12·trace(Σ)/N (Σ is PSD after validation, so a negative V is rounding); the
    clamp is recorded. Weights that do not sum to 1 are reported raw with a diagnostics warning (never
    renormalized); negative weights are allowed (statistics are constraint-free).

Measures
    ``PortfolioStats`` carries the inputs' label ("P" or "P-forecast:<model>").

Sources: SPEC_markowitz_1952 §3.2 (E6), §3.3 (P2, P3), §3.7 (S1), §4 Fig. 7, §6 Algorithm B; catalog MK.C06;
Phase 8 contract §0.3 MV7, §4.1; ERRATA MK-05, MK-06, MK-11, MK-15, MK-19, MK-22, MK-24.

Limitations
    S1 is a reported sample statistic only (no optimization over M3). DR / PCA shares / ENB are post-1952
    extensions labelled [X].
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from .types import MeanVarInputs, PortfolioStats, real_array, units_for

__all__ = ["portfolio_stats", "segment_variance"]

#: relative clamp of a rounding-level V (contract MV7)
V_CLAMP_RTOL = 1e-12
#: relative tie tolerance of the eigenvalues for the PCA shares / ENB (contract MV7)
EIG_TIE_RTOL = 1e-12


def _require_inputs(inputs: Any) -> MeanVarInputs:
    if not isinstance(inputs, MeanVarInputs):
        raise ValueError(f"inputs must be a MeanVarInputs, got {type(inputs).__name__}")
    return inputs


def _weights(x: Any, n: int, name: str = "x") -> np.ndarray:
    a = real_array(x, name)
    if a.shape != (n,):
        raise ValueError(f"{name} must have shape ({n},), got {a.shape}")
    return a


def _clamped_variance(x: np.ndarray, sigma: np.ndarray) -> tuple[float, np.ndarray, bool]:
    """(V, Σx, clamped): V = x'Σx clamped to 0 when |V| < 1e-12·trace(Σ)/N."""
    sx = sigma @ x
    v = float(x @ sx)
    tol = V_CLAMP_RTOL * float(np.trace(sigma)) / sigma.shape[0]
    if abs(v) < tol or v == 0.0:
        return 0.0, sx, v != 0.0
    if v < 0.0:            # cannot happen for a validated PSD Σ beyond rounding; never a plausible wrong number
        raise ValueError(f"x'Sigma x = {v!r} < 0 beyond rounding: sigma is not PSD on x")
    return v, sx, False


def portfolio_stats(x: Any, inputs: Any, *, returns: Any = None) -> PortfolioStats:
    """Statistics of the weights ``x`` (N,) under ``inputs`` (catalog MK.C06; module docstring).

    ``returns``: an optional (T, N) panel for the S1 third-moment diagnostic; None uses ``inputs.returns`` when
    present (recorded in ``diagnostics["panel_source"]``), else m3 / skew_g1 / skew_G1 are None. Outside R1.
    """
    inp = _require_inputs(inputs)
    n = inp.n
    w = _weights(x, n)
    S = np.asarray(inp.sigma)
    mu = np.asarray(inp.mu)
    warnings_: list[str] = []
    V, sx, clamped = _clamped_variance(w, S)
    if clamped:
        warnings_.append("V clamped to 0 (|x'Sigma x| < 1e-12 trace(Sigma)/N)")
    E = float(mu @ w)
    rc = w * sx
    sd = np.sqrt(np.diag(S))
    total = float(w.sum())
    if abs(total - 1.0) > 1e-12:
        warnings_.append(f"weights sum to {total!r}, not 1 (reported raw; never renormalized)")
    herf = float(w @ w)
    eff_n = 1.0 / herf if herf > 0.0 else math.nan
    if herf == 0.0:
        warnings_.append("all weights are zero: effective_n_holdings is NaN")
    lam, Q = np.linalg.eigh(S)
    tied = bool(lam.size > 1 and np.any(np.diff(lam) <= EIG_TIE_RTOL * max(float(np.max(np.abs(lam))), 0.0)))
    if V > 0.0:
        pct = rc / V
        dr = float(w @ sd) / math.sqrt(V)
        f = Q.T @ w
        shares = f * f * lam / V
        if tied:
            shares = np.full(n, np.nan)
            enb = math.nan
            warnings_.append("eigenvalues of Sigma tie within 1e-12 relative: PCA risk shares and ENB are not "
                             "unique (NaN)")
        else:
            pos = shares > 0.0
            ent = -float(np.sum(shares[pos] * np.log(shares[pos])))
            enb = math.exp(ent)
    else:
        pct = np.full(n, np.nan)
        shares = np.full(n, np.nan)
        dr = math.nan
        enb = math.nan
        warnings_.append("V = 0 (riskless portfolio): pct_rc, pca_risk_shares, diversification_ratio and enb "
                         "are undefined (NaN; MK-24)")
    m3 = g1 = G1 = None
    if returns is not None:
        panel = real_array(returns, "returns", ndim=2)
        source = "argument"
    elif inp.returns is not None:
        panel = np.asarray(inp.returns)
        source = "inputs.returns"
    else:
        panel = None
        source = None
    if panel is not None:
        if panel.shape[1] != n:
            raise ValueError(f"returns must have N = {n} columns, got shape {panel.shape}")
        rp = panel @ w
        T = rp.size
        d = rp - rp.mean()
        m2 = float(np.mean(d * d))
        m3 = float(np.mean(d * d * d))
        if m2 > 0.0:
            g1 = m3 / m2 ** 1.5
            G1 = g1 * math.sqrt(T * (T - 1)) / (T - 2) if T > 2 else math.nan
        else:
            g1 = G1 = math.nan
            warnings_.append("portfolio return panel has zero variance: skewness undefined (NaN)")
    diag = {"V_clamped": clamped, "eigenvalues": lam, "eigenvalues_tied": tied, "panel_source": source,
            "warnings": tuple(warnings_),
            "extensions": "diversification_ratio, pca_risk_shares, enb: post-1952 extensions [X]"}
    return PortfolioStats(x=w, E=E, V=V, sigma=math.sqrt(V), rc=rc, pct_rc=pct, marginal_variance=2.0 * sx,
                          herfindahl=herf, effective_n_holdings=eff_n, diversification_ratio=dr,
                          pca_risk_shares=shares, enb=enb, m3=m3, skew_g1=g1, skew_G1=G1, weights_sum=total,
                          assets=inp.assets, measure=inp.measure,
                          units=units_for(inp.periodicity, sigma_is_sd=True), diagnostics=diag)


def segment_variance(x: Any, y: Any, inputs: Any, lam: Any) -> Any:
    """V(λx + (1 − λ)y) for λ in ``lam`` (footnote 12, Fig. 7; ERRATA MK-05, MK-15): a float for a scalar λ,
    else an array of λ's shape. No clamp: the raw quadratic form (rounding-level negatives possible at V ≈ 0)."""
    inp = _require_inputs(inputs)
    n = inp.n
    a = _weights(x, n, "x")
    b = _weights(y, n, "y")
    lm = real_array(lam, "lam")
    flat = np.atleast_1d(lm).ravel()
    P = flat[:, None] * a + (1.0 - flat[:, None]) * b
    v = np.einsum("ij,jk,ik->i", P, np.asarray(inp.sigma), P)
    if lm.ndim == 0:
        return float(v[0])
    return v.reshape(lm.shape)
