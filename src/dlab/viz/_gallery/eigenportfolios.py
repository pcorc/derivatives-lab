"""Eigenportfolio weights of a seeded synthetic factor panel (M03 gallery chart 14; prefix ``gl_`` / ``Gl``).

Purpose
    Show what the Avellaneda-Lee eigenportfolios of ``dlab.statarb.factors`` look like: the weights of the top-k
    eigenportfolios as bars per asset, with the share of total correlation variance each one explains. The
    builder only simulates the synthetic panel; the correlation PCA and the weights come from the library
    (``statarb.factors.corr_pca`` and ``statarb.factors.eigenportfolios``), nothing is re-implemented.

Panel (seeded, point-in-time irrelevant: a single in-sample window)
    R = F B' + E, T = ``n_obs`` bars, N = ``n_assets`` names, ``n_planted`` Gaussian factors. Factor 1 is a
    market factor (loadings |z|·0.6 + 0.5 > 0), the others have loadings z·0.6; factor returns sd
    ``factor_vol`` per bar; idiosyncratic sd per name drawn uniform on [0.5, 1.5]·``idio_vol`` per bar, so the
    names have different return sd and the AL weights v_ij/σ_i differ visibly from the eigenvectors.

Equations (from the library, statarb.factors module docstring)
    C = corr(R); C v_j = λ_j v_j, λ descending, Σλ = N; sign rule Σ_i v_ij > 0; AL weights Q_ij = v_ij/σ_i
    ("al2010_unverified", UNVERIFIED preset SA3) or Q = V ("eigenvector"). Explained share s_j = λ_j / Σ_m λ_m
    (= λ_j / N); cumulative share Σ_{m<=j} s_m <= 1.

Units
    Returns decimal per bar; AL weights 1/(decimal return per bar) (per unit return sd); eigenvector weights
    dimensionless; eigenvalues dimensionless; shares dimensionless fractions. Measure "P" (statistical, physical
    measure: estimated from simulated realized returns).

Limitations
    * Single in-sample window; no re-estimation or eigenvector alignment (``rolling_eigenportfolio_returns``
      does that). The panel is synthetic Gaussian, no fat tails or volatility clustering.
    * The AL weights are an UNVERIFIED preset (SA3: the 2010 PDF is not in the repository).
    * Eigenvector signs follow the library sign rule (weights sum > 0); a vector whose sum is near 0 can flip
      sign between seeds.

Sources: docs/milestones/M03_visualization-complete/PLAN.md chart 14; SPEC_DERIVATIVES_LAB §3.11; catalog MS.C31;
Phase 8 contract §0.3 SA3, §6.1; Avellaneda & Lee (2010) (UNVERIFIED weights, SA3); ERRATA MS-40 (MP q = N/T,
not used for the chart but relevant to choosing k).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _count, _seal

__all__ = ["GlEigenportfoliosData", "gl_eigenportfolios_data", "plot_gl_eigenportfolios"]

_UNITS_AL = "1 / (decimal return per bar): Avellaneda-Lee weight v_ij / sigma_i (UNVERIFIED preset SA3)"
_UNITS_EV = "dimensionless unit-norm eigenvector weight"


def _units(preset: str) -> Mapping[str, str]:
    return MappingProxyType({
        "weights": _UNITS_AL if preset == "al2010_unverified" else _UNITS_EV,
        "vectors": "dimensionless unit-norm eigenvectors of the correlation matrix (column j = eigenportfolio j)",
        "sd": "decimal return per bar (column sd, ddof 1)",
        "eigenvalues": "dimensionless correlation-matrix eigenvalues, descending (sum = n_assets)",
        "share": "dimensionless fraction of total correlation variance (lambda_j / sum lambda)",
        "cum_share": "dimensionless cumulative fraction of total correlation variance",
        "returns": "decimal return per bar (simulated panel, T x N)",
        "k": "count of eigenportfolios shown", "n_assets": "count of names (N)", "n_obs": "bars (T)",
        "n_planted": "count of planted factors", "factor_vol": "decimal return per bar (factor sd)",
        "idio_vol": "decimal return per bar (mean idiosyncratic sd)",
    })


@dataclass(frozen=True, kw_only=True, eq=False)
class GlEigenportfoliosData:
    """Top-k eigenportfolio weights (N, k), their eigenvectors, all eigenvalues with explained shares, and the
    simulated panel they were estimated from. Measure "P"."""

    weights: np.ndarray
    vectors: np.ndarray
    sd: np.ndarray
    eigenvalues: np.ndarray
    share: np.ndarray
    cum_share: np.ndarray
    returns: np.ndarray
    k: int
    n_assets: int
    n_obs: int
    n_planted: int
    factor_vol: float
    idio_vol: float
    preset: str
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _units("al2010_unverified"))
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        _seal(self, ("weights", "vectors", "sd", "eigenvalues", "share", "cum_share", "returns"),
              ("factor_vol", "idio_vol"), ("k", "n_assets", "n_obs", "n_planted"))


def _pos(x: Any, name: str) -> float:
    if isinstance(x, (bool, np.bool_)):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}") from None
    if not (np.isfinite(v) and v > 0.0):
        raise ValueError(f"{name} must be a positive finite number, got {x!r}")
    return v


def gl_eigenportfolios_data(*, n_assets: int = 12, n_obs: int = 500, n_planted: int = 3, k: int = 3,
                            factor_vol: float = 0.01, idio_vol: float = 0.012,
                            weights: str = "al2010_unverified", seed: Any = 7) -> GlEigenportfoliosData:
    """Top-``k`` eigenportfolios (``statarb.factors.eigenportfolios``) of a seeded ``n_planted``-factor panel of
    ``n_obs`` bars and ``n_assets`` names (module docstring). Invalid counts or vols raise ValueError."""
    from dlab.statarb import factors as fa
    N = _count(n_assets, "n_assets", 2)
    T = _count(n_obs, "n_obs", 3)
    m = _count(n_planted, "n_planted", 1)
    kk = _count(k, "k", 1)
    if kk > min(N, T - 1):
        raise ValueError(f"k must be <= min(n_assets, n_obs - 1) = {min(N, T - 1)}, got {kk}")
    fv = _pos(factor_vol, "factor_vol")
    iv = _pos(idio_vol, "idio_vol")
    if weights not in fa.WEIGHT_PRESETS:
        raise ValueError(f"weights must be one of {fa.WEIGHT_PRESETS}, got {weights!r}")
    rng = np.random.default_rng(seed)
    if isinstance(seed, (int, np.integer)) and not isinstance(seed, bool):
        seed_txt = str(seed)
    else:
        seed_txt = "None (unseeded)" if seed is None else "Generator"
    B = rng.standard_normal((N, m)) * 0.6
    B[:, 0] = np.abs(B[:, 0]) + 0.5
    F = rng.standard_normal((T, m)) * fv
    idio = iv * rng.uniform(0.5, 1.5, N)
    R = F @ B.T + rng.standard_normal((T, N)) * idio
    pca = fa.corr_pca(R)
    ep = fa.eigenportfolios(pca, kk, weights=weights)
    lam = np.asarray(pca.eigenvalues)
    share = lam / lam.sum()
    cum = np.cumsum(share)
    return GlEigenportfoliosData(
        weights=ep.weights, vectors=ep.vectors, sd=ep.sd, eigenvalues=lam, share=share, cum_share=cum, returns=R,
        k=kk, n_assets=N, n_obs=T, n_planted=m, factor_vol=fv, idio_vol=iv, preset=weights,
        caption=(f"Synthetic {m}-factor panel, N {N} names, T {T} bars (seed {seed_txt}); correlation PCA "
                 f"(statarb.factors.corr_pca), top {kk} eigenportfolios explain {cum[kk - 1]:.1%} of the "
                 f"correlation variance. Weights: "
                 + ("Avellaneda-Lee v/sigma (UNVERIFIED preset SA3)." if weights == "al2010_unverified"
                    else "plain eigenvectors.") + " Measure P."),
        units=_units(weights),
        diagnostics={"seed": seed_txt, "preset_note": ep.diagnostics.get("preset_note", ""),
                     "sign_rule": pca.sign_rule, "trace": float(lam.sum())})


def plot_gl_eigenportfolios(d: GlEigenportfoliosData):
    """Bars of the weight per asset for each eigenportfolio (one row each), plus the explained-variance scree."""
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    k = d.k
    fig, axes = plt.subplots(k + 1, 1, figsize=(7.5, 1.9 * k + 2.4), squeeze=False)
    names = [f"A{i + 1}" for i in range(d.n_assets)]
    x = np.arange(d.n_assets)
    wl = ("v/sigma weight\n(1 / decimal sd per bar)" if d.preset == "al2010_unverified"
          else "weight\n(dimensionless)")
    for j in range(k):
        ax = axes[j, 0]
        w = d.weights[:, j]
        ax.bar(x, w, color=np.where(w >= 0, "#4c72b0", "#c44e52"))
        ax.axhline(0.0, color="0.3", lw=0.6)
        ax.set_xticks(x, names, fontsize=7)
        ax.set_xlabel("asset (index, dimensionless)", fontsize=8)
        ax.set_ylabel(wl, fontsize=8)
        ax.set_title(f"Eigenportfolio {j + 1}: lambda {d.eigenvalues[j]:.2f}, explains {d.share[j]:.1%}",
                     fontsize=9)
    ax = axes[k, 0]
    n = d.eigenvalues.size
    idx = np.arange(1, n + 1)
    ax.bar(idx, d.share, color=["#4c72b0" if i < k else "0.7" for i in range(n)], label="share of variance")
    ax.plot(idx, d.cum_share, "o-", color="#dd8452", ms=3, lw=1, label="cumulative share")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlabel("eigenvalue rank (dimensionless)", fontsize=8)
    ax.set_ylabel("explained share (fraction)", fontsize=8)
    ax.set_title("Explained correlation variance (top k highlighted)", fontsize=9)
    ax.legend(fontsize=7, loc="center right")
    fig.suptitle("Eigenportfolio weights", fontsize=11)
    fig.text(0.01, 0.005, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.04, 1, 0.97))
    return fig
