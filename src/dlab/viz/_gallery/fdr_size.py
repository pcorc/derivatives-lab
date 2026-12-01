"""False discovery rate and test-size panels (M03 gallery chart ``fdr_size``; prefix ``gl_`` / ``Gl``).

Purpose
    Show the multiple-testing machinery of ``dlab.attribution.identification`` (ID6) and the size of the test it
    feeds on, the OLS slope t-test of ``dlab.econometrics.regression.ols``:

    (a) a planted family of m regressions y_i = beta_i x_i + e_i (n_obs rows each, intercept fitted, classical
        covariance), m_alt of them with a non-zero slope beta_i = effect / sqrt(n_obs) (so the expected |t| is
        about ``effect``), the rest under H0: beta_i = 0. The slope p-values are sorted, p_(1) <= ... <= p_(m),
        and drawn against the Benjamini-Hochberg line alpha i / m; ``adjust_pvalues(method="bh")`` gives the
        discoveries (the k smallest, k = max{i : p_(i) <= alpha i / m}). Bonferroni and Holm counts are kept for
        comparison in the caption.
    (b) the empirical size of the same slope t-test under H0 (beta = 0, normal errors, so the t(n - 2) law is
        exact): over n_rep seeded replications, size(a) = #{p <= a} / n_rep at nominal levels a, with the
        binomial standard error sqrt(a (1 - a) / n_rep), against the 45-degree line size = a.

    Nothing here computes a p-value or an adjustment: both come from the library.

Units
    p-values, nominal levels, empirical size, its standard error, alpha: dimensionless probabilities; ranks, m,
    m_alt, n_obs, n_rep, counts: counts; effect: standardized effect (expected |t| of a planted slope).

Measure
    "P": a synthetic regression fixture under the data-generating (physical) law, as the planted fixtures of
    ``identify`` (ID8) and ``ols`` (default measure "P").

Sources: docs/milestones/M03_visualization-complete/PLAN.md row 15 (M02 Could tier, FDR and size panels);
    Phase 8 interface contract ID6 (``adjust_pvalues``: Bonferroni, Holm, BH step-up); Benjamini and Hochberg
    (1995), step-up rule; ``dlab.econometrics.regression`` (OLS, classical t(n - k) p-values).

Limitations
    * The family in (a) is independent across tests; BH controls the FDR at alpha m0 / m there (and under PRDS),
      not under arbitrary dependence.
    * The size study in (b) uses i.i.d. normal errors with the classical covariance, where the t law is exact;
      it says nothing about the HAC / cluster p-values on overlapping panels (their size is asymptotic).
    * Monte Carlo: the size curve has binomial noise of about sqrt(a (1 - a) / n_rep) per level.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping

import numpy as np

from dlab.viz.bs1973 import EMPTY, _seal

__all__ = ["GlFdrSizeData", "gl_fdr_size_data", "plot_gl_fdr_size"]

#: nominal levels of the size study (panel b)
_LEVELS = (0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50)

_UNITS = MappingProxyType({
    "p_values": "probability (two-sided OLS slope p-value, input order)",
    "adjusted": "probability (BH-adjusted p-value, input order)",
    "reject": "flag: BH discovery (input order)",
    "is_alt": "flag: planted non-zero slope (input order)",
    "p_sorted": "probability (sorted p-values p_(i))",
    "rank": "count (rank i of p_(i), 1-based)",
    "bh_line": "probability (alpha i / m)",
    "reject_sorted": "flag: BH discovery (sorted order)",
    "is_alt_sorted": "flag: planted non-zero slope (sorted order)",
    "levels": "probability (nominal test level a)",
    "size": "probability (empirical rejection rate under H0)",
    "size_se": "probability (binomial standard error sqrt(a (1 - a) / n_rep))",
    "alpha": "probability (BH level q)", "effect": "standardized effect (expected |t| of a planted slope)",
    "m": "count of tests", "m_alt": "count of planted non-zero slopes", "n_obs": "count of rows per regression",
    "n_rep": "count of null replications", "n_discoveries": "count", "n_false_discoveries": "count",
    "n_bonferroni": "count", "n_holm": "count",
})


@dataclass(frozen=True, kw_only=True, eq=False)
class GlFdrSizeData:
    """BH discoveries on a planted family of OLS slope tests, and the empirical size of that test under H0."""

    p_values: np.ndarray
    adjusted: np.ndarray
    reject: np.ndarray
    is_alt: np.ndarray
    p_sorted: np.ndarray
    rank: np.ndarray
    bh_line: np.ndarray
    reject_sorted: np.ndarray
    is_alt_sorted: np.ndarray
    levels: np.ndarray
    size: np.ndarray
    size_se: np.ndarray
    alpha: float
    effect: float
    m: int
    m_alt: int
    n_obs: int
    n_rep: int
    n_discoveries: int
    n_false_discoveries: int
    n_bonferroni: int
    n_holm: int
    caption: str
    measure: str = "P"
    units: Mapping[str, str] = field(default_factory=lambda: _UNITS)
    diagnostics: Mapping[str, Any] = field(default_factory=lambda: EMPTY)

    def __post_init__(self) -> None:
        put = object.__setattr__
        for name in ("reject", "is_alt", "reject_sorted", "is_alt_sorted"):
            arr = np.array(getattr(self, name), dtype=bool)
            arr.setflags(write=False)
            put(self, name, arr)
        _seal(self, ("p_values", "adjusted", "p_sorted", "bh_line", "levels", "size", "size_se"),
              ("alpha", "effect"),
              ("m", "m_alt", "n_obs", "n_rep", "n_discoveries", "n_false_discoveries", "n_bonferroni", "n_holm"),
              ("rank",))


def _int(x: Any, name: str, lo: int, hi: int | None = None) -> int:
    if isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer)):
        raise ValueError(f"{name} must be an integer, got {x!r}")
    v = int(x)
    if v < lo or (hi is not None and v > hi):
        raise ValueError(f"{name} must lie in [{lo}, {hi if hi is not None else 'inf'}], got {v}")
    return v


def gl_fdr_size_data(*, m: int = 40, m_alt: int = 10, effect: float = 3.0, alpha: float = 0.10, n_obs: int = 60,
                     n_rep: int = 600, seed: Any = 0) -> GlFdrSizeData:
    """Planted family of ``m`` OLS slope tests (``m_alt`` alternatives at expected |t| ``effect``) with BH at
    level ``alpha``, and the size of the slope t-test over ``n_rep`` null replications (module docstring)."""
    from dlab._util.rng import make_rng
    from dlab.attribution.identification import adjust_pvalues
    from dlab.econometrics.regression import ols

    m = _int(m, "m", 1)
    m_alt = _int(m_alt, "m_alt", 0, m)
    n_obs = _int(n_obs, "n_obs", 4)
    n_rep = _int(n_rep, "n_rep", 10)
    if isinstance(effect, (bool, np.bool_)) or not isinstance(effect, (int, float, np.integer, np.floating)) \
            or not math.isfinite(float(effect)):
        raise ValueError(f"effect must be a finite number, got {effect!r}")
    effect = float(effect)
    if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) \
            or not 0.0 < float(alpha) < 1.0:
        raise ValueError(f"alpha must be a number in (0, 1), got {alpha!r}")
    alpha = float(alpha)
    rng, info = make_rng(seed)

    def slope_p(beta: float) -> tuple[float, str]:
        x = rng.standard_normal(n_obs)
        y = beta * x + rng.standard_normal(n_obs)
        fit = ols(y, x, add_constant=True, cov="classical")
        return float(fit.pvalues[1]), fit.measure

    # (a) planted family: the first m_alt tests carry the effect (order is irrelevant to BH)
    is_alt = np.arange(m) < m_alt
    beta = np.where(is_alt, effect / math.sqrt(n_obs), 0.0)
    fam = [slope_p(float(b)) for b in beta]
    p = np.array([v for v, _ in fam])
    measure = fam[0][1]
    bh = adjust_pvalues(p, method="bh", alpha=alpha)
    n_bonf = adjust_pvalues(p, method="bonferroni", alpha=alpha)["n_reject"]
    n_holm = adjust_pvalues(p, method="holm", alpha=alpha)["n_reject"]
    order = np.argsort(p, kind="stable")
    rank = np.arange(1, m + 1)
    reject = np.asarray(bh["reject"])
    n_disc = int(bh["n_reject"])
    n_false = int(np.sum(reject & ~is_alt))

    # (b) size of the slope t-test under H0
    p0 = np.array([slope_p(0.0)[0] for _ in range(n_rep)])
    levels = np.array(_LEVELS)
    size = np.mean(p0[None, :] <= levels[:, None], axis=1)
    size_se = np.sqrt(levels * (1.0 - levels) / n_rep)

    return GlFdrSizeData(
        p_values=p, adjusted=np.asarray(bh["adjusted"]), reject=reject, is_alt=is_alt, p_sorted=p[order],
        rank=rank, bh_line=alpha * rank / m, reject_sorted=reject[order], is_alt_sorted=is_alt[order],
        levels=levels, size=size, size_se=size_se, alpha=alpha, effect=effect, m=m, m_alt=m_alt, n_obs=n_obs,
        n_rep=n_rep, n_discoveries=n_disc, n_false_discoveries=n_false, n_bonferroni=int(n_bonf),
        n_holm=int(n_holm), measure=measure,
        diagnostics={"seed": info.get("seed"), "test": "OLS slope t-test, classical covariance, t(n_obs - 2)",
                     "procedure": "adjust_pvalues(method='bh') (dlab.attribution.identification, ID6)"},
        caption=(f"(a) {m} OLS slope tests, {m_alt} planted at expected |t| {effect:g} (n {n_obs} rows each): BH at "
                 f"{alpha:g} finds {n_disc} ({n_false} false); Bonferroni {int(n_bonf)}, Holm {int(n_holm)}. "
                 f"(b) Size of the same test under H0 over {n_rep} seeded replications; bars are 2 binomial SE."))


def plot_gl_fdr_size(d: GlFdrSizeData):
    from dlab._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10.0, 3.9))
    alt, null = d.is_alt_sorted, ~d.is_alt_sorted
    a1.plot(d.rank, d.bh_line, color="#333333", lw=1.2, label=f"BH line {d.alpha:g}·i/m")
    a1.scatter(d.rank[alt], d.p_sorted[alt], marker="^", s=22, color="#4c72b0", label="planted effect")
    a1.scatter(d.rank[null], d.p_sorted[null], marker="o", s=16, color="#8c8c8c", label="true null")
    if d.reject_sorted.any():
        a1.scatter(d.rank[d.reject_sorted], d.p_sorted[d.reject_sorted], s=70, facecolors="none",
                   edgecolors="#c44e52", lw=1.2, label=f"BH discovery ({d.n_discoveries})")
    a1.set_yscale("log")
    a1.set_xlabel("rank i of the sorted p-value (count)")
    a1.set_ylabel("p-value p_(i) (probability, log scale)")
    a1.set_title("(a) Benjamini-Hochberg step-up", fontsize=10)
    a1.legend(fontsize=7, loc="lower right")
    lim = float(max(d.levels.max(), (d.size + 2 * d.size_se).max())) * 1.05
    a2.plot([0, lim], [0, lim], color="#333333", lw=1, ls="--", label="size = nominal")
    a2.errorbar(d.levels, d.size, yerr=2 * d.size_se, fmt="o", ms=4, color="#4c72b0", capsize=2,
                label=f"empirical size ({d.n_rep} null reps)")
    a2.set_xlim(0, lim)
    a2.set_ylim(0, lim)
    a2.set_xlabel("nominal level a (probability)")
    a2.set_ylabel("empirical size under H0 (probability)")
    a2.set_title("(b) Size of the OLS slope t-test", fontsize=10)
    a2.legend(fontsize=7, loc="upper left")
    fig.suptitle("False discovery rate and test-size panels", fontsize=11)
    fig.text(0.01, 0.01, d.caption, fontsize=7, wrap=True)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    return fig
