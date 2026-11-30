"""The 44 edges of the Track D relationship graph and their exact identities / limit distances [R-exact].

Purpose
    The spec §4.1 relationship table (GREEKS Image 1) as data: 44 directed edges among the 21 nodes of
    ``dlab.distributions.catalog`` (ERRATA GV-13), each with its type (transform 17, special case 10, limit 10,
    closure 7 = the self-loops), its statement in the one convention the graph adopts (SciPy loc / scale, λ a
    scale; edge 39 corrected to e^{−X/λ}, ERRATA GV-31), the statement as printed, the parameters the A10
    verification uses and the verification method (ERRATA GV-32):

    * ``"exact_pmf"`` for the 7 discrete edges 1, 2, 3, 5, 9, 10, 12: an exact pmf / convolution identity,
      ``discrete_identity_error`` (max |pmf difference|; float rounding only);
    * ``"exact_limit"`` for the 10 limit edges 4, 6, 7, 8, 11, 13, 20, 21, 24, 29: the exact sup-CDF distance
      sup_x |F_k(x) − F(x)| along the ladder k = 10, 100, 1000, ``limit_distance`` (strictly decreasing);
    * ``"ks"`` for the 27 continuous transform / special / closure edges (28 statements: closure edge 26 has
      26a, the mean of 5 Cauchys, and 26b, 1/X): a one-sample Kolmogorov-Smirnov test of the transformed
      draws against the exact target CDF (``dlab.distributions.sampling.verify_edge``).

API (Phase 8 interface contract §9.1; module-level names beyond the contract are marked [+])
    EDGE_TYPES, METHODS[+]                   vocabularies
    EdgeSpec                                 frozen value type (eq by value): id, source, target, type,
                                             statement, printed_statement, method, parameters, convention_note,
                                             ks_statements; ``params`` (dict view of ``parameters``)
    EDGES                                    the 44 EdgeSpec in id order 1..44
    RelationshipGraph, relationship_graph()  nodes, edges, degree (a self-loop counts twice), type_counts;
                                             ``edges_of(name)``, ``edge(id)``; ``measure`` is None (measure-free)
    KSStatement[+], KS_STATEMENTS[+]         the 28 KS statements: sources (node, params, count), transform,
                                             target (node, params)
    KS_SCALE[+]                              λ = 2, the scale of the exponential-family statements (λ ≠ 1 so the
                                             edge-39 convention error is visible, GV-31)
    DEFAULT_LADDER[+], limit_parameter[+]    k = 10**j, j = 1, 2, 3; the limit parameter at k (edge 7: urn size
                                             N = 10·k ≥ 10 × draws, GV-32)
    limit_distance(edge_id, k)[+]            exact sup-CDF distance of a limit edge at k
    binomial_normal_distance(n, p)[+]        edge 11 (and D5's companion panel): Kolmogorov distance of
                                             Binomial(n, p) from Normal(np, np(1 − p)), no continuity correction
    discrete_identity_error(edge_id)[+]      max |pmf difference| of a discrete edge's exact identity
    edge39_printed_distance(lam)[+]          sup_u |u^{1/λ²} − u|, the exact KS distance of the printed e^{−λX}

Equations
    Edge 2 (trials / failures shift): X_i ~ Geometric(p) on {1, 2, …} ⇒ Σ_{i≤n} X_i = n + NB(n, p) (failures).
    Edge 4: NB(k, p = 1 − λ/k) → Poisson(λ), λ = 2. Edge 6: BetaBinomial(20, 0.3k, 0.7k) → Binomial(20, 0.3).
    Edge 7: Hypergeometric(N = 10k, 0.3N successes, 10 draws) → Binomial(10, 0.3). Edge 8: Binomial(k, λ/k) →
    Poisson(λ). Edge 11: Binomial(k, ½) → Normal(k/2, k/4). Edge 13: Poisson(k) → Normal(k, k). Edge 20:
    (B − ½)/√(1/(4(2k + 1))), B ~ Beta(k, k) → N(0, 1). Edge 21: (G − kλ)/(√k λ), G ~ Gamma(k, scale λ) →
    N(0, 1). Edge 24: t(k) → N(0, 1). Edge 29: 3X, X ~ F(3, k) → χ²(3).
    Discrete-discrete distances: max over the integer support of |F_k(j) − F(j)| (both CDFs step at integers).
    Discrete-continuous: the supremum is attained at a jump, from one side or the other; both sides are
    evaluated (exact). Continuous: the maximum over a fine grid, refined by a bounded scalar search around the
    grid argmax (the true supremum to ~1e-12 relative).
    Edge 39 printed: X ~ Exponential(scale λ) ⇒ P(e^{−λX} ≤ u) = u^{1/λ²}; sup_u |u^{1/λ²} − u| at
    u* = λ^{2λ²/(1 − λ²)} (0.4724704 at λ = 2); the corrected e^{−X/λ} is Uniform(0, 1).

Units
    Dimensionless probabilities, distances and pmf differences; ladder values are counts / shape parameters.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.10, §4.1 (edge table, parameterization warning), §6 A10;
    specs/COMPONENT_CATALOG.md GV.C16; Phase 8 interface contract §0.3 DG1, DG2, §9.1, §9.2 (DG-G1, DG-G3 …
    DG-G5, DG-G8); ERRATA GV-13 (21 nodes), GV-31 (edge 39: e^{−X/λ}), GV-32 (exact distances for limit edges,
    exact identities for discrete edges, KS only for continuous targets; N ≥ 10K for the hypergeometric).
    Tags: [R-exact] (graph facts, identities, distances); the KS sampling is [M] (``sampling``).

Limitations
    * Scalar parameters; one fixed parameter set per edge (``EdgeSpec.parameters``); the graph is
      measure-free (no measure label; contract §0.5 named exemption).
    * Discrete pmfs / CDFs are SciPy's (``scipy.stats``; agree with exact rational arithmetic to ~1e-13
      relative at k = 1000); ``discrete_identity_error`` is float rounding, not exact zero.
    * Continuous limit distances are a refined grid maximum: the grid (≥ 40 001 points over the stated range)
      must contain the global argmax's neighbourhood; the ranges are wide (|z| ≤ 8, |x| ≤ 12, x ∈ [0, 60]).
    * Import rule: no ``dlab.volforecast`` / ``dlab.econometrics`` / ``dlab.roughvol`` (any level).
"""
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Mapping

import numpy as np
from scipy import optimize, stats
from scipy.special import ndtr

from .catalog import NODES, node

__all__ = [
    "EDGE_TYPES", "METHODS", "EdgeSpec", "EDGES", "RelationshipGraph", "relationship_graph",
    "KSStatement", "KS_STATEMENTS", "KS_SCALE", "DEFAULT_LADDER", "LIMIT_LAMBDA", "limit_parameter",
    "limit_distance", "binomial_normal_distance", "discrete_identity_error", "edge39_printed_distance",
]

EDGE_TYPES: tuple[str, ...] = ("transform", "special", "limit", "closure")
#: verification methods (ERRATA GV-32)
METHODS: tuple[str, ...] = ("ks", "exact_pmf", "exact_limit")
#: λ, the scale of the exponential-family KS statements (λ ≠ 1: edge 39's convention error is invisible at 1)
KS_SCALE = 2.0
#: Poisson limit mean of edges 4 and 8, Gamma scale of edge 21
LIMIT_LAMBDA = 2.0
#: the limit ladder k = 10**j, j = 1, 2, 3 (contract DG2: no literal 10000 in distributions/)
DEFAULT_LADDER: tuple[int, ...] = tuple(10 ** j for j in (1, 2, 3))
#: the discrete edges' exact identities hold to float rounding
EXACT_PMF_TOL = 1e-12

_DISCRETE_EXACT = (1, 2, 3, 5, 9, 10, 12)


# --------------------------------------------------------------------------------------------- #
# the KS statements (27 continuous edges, 28 statements)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class KSStatement:
    """One KS statement: draw ``count`` iid copies of each source (node, params) in order, combine them with
    ``transform`` (a callable taking the list of (count, n) arrays), compare with the target law's CDF."""

    statement: str
    edge_id: int
    sources: tuple[tuple[str, Mapping[str, Any], int], ...]
    transform: Callable[[list[np.ndarray]], np.ndarray]
    transform_text: str
    target: str
    target_params: Mapping[str, Any]

    def __post_init__(self) -> None:
        put = object.__setattr__
        put(self, "sources", tuple((s, MappingProxyType(dict(p)), int(c)) for s, p, c in self.sources))
        put(self, "target_params", MappingProxyType(dict(self.target_params)))
        for s, p, _ in self.sources:
            node(s).params(**p)
        node(self.target).params(**self.target_params)

    def target_cdf(self) -> Callable[[np.ndarray], np.ndarray]:
        """The exact target CDF (``scipy.stats`` frozen law in the SciPy convention)."""
        spec = node(self.target)
        return getattr(stats, spec.scipy_name)(**dict(spec.params(**self.target_params))).cdf


_LAM = KS_SCALE
_E01 = math.exp(0.1)


def _ks(st: str, eid: int, sources, fn, text: str, target: str, tparams: Mapping[str, Any]) -> KSStatement:
    return KSStatement(statement=st, edge_id=eid, sources=tuple(sources), transform=fn, transform_text=text,
                       target=target, target_params=tparams)


_KS: tuple[KSStatement, ...] = (
    _ks("14", 14, [("Normal", {"loc": 0.1, "scale": 0.3}, 1)], lambda a: np.exp(a[0][0]), "e^X",
        "Lognormal", {"s": 0.3, "scale": _E01}),
    _ks("15", 15, [("Lognormal", {"s": 0.3, "scale": _E01}, 1)], lambda a: np.log(a[0][0]), "log X",
        "Normal", {"loc": 0.1, "scale": 0.3}),
    _ks("16", 16, [("Lognormal", {"s": 0.3, "scale": _E01}, 3)], lambda a: np.prod(a[0], axis=0),
        "X1 X2 X3", "Lognormal", {"s": 0.3 * math.sqrt(3.0), "scale": math.exp(0.3)}),
    _ks("17", 17, [("Normal", {"loc": 1.0, "scale": 2.0}, 3)], lambda a: np.sum(a[0], axis=0), "X1 + X2 + X3",
        "Normal", {"loc": 3.0, "scale": 2.0 * math.sqrt(3.0)}),
    _ks("18", 18, [("Normal", {"loc": 1.0, "scale": 2.0}, 1)], lambda a: (a[0][0] - 1.0) / 2.0,
        "(X − μ)/σ, μ = 1, σ = 2", "StdNormal", {}),
    _ks("19", 19, [("StdNormal", {}, 1)], lambda a: 1.0 + 2.0 * a[0][0], "μ + σX, μ = 1, σ = 2",
        "Normal", {"loc": 1.0, "scale": 2.0}),
    _ks("22", 22, [("StdNormal", {}, 2)], lambda a: a[0][0] / a[0][1], "X1/X2", "Cauchy", {}),
    _ks("23", 23, [("StdNormal", {}, 4)], lambda a: np.sum(a[0] ** 2, axis=0), "X1² + … + X4²",
        "ChiSquared", {"df": 4.0}),
    _ks("25", 25, [("t", {"df": 1.0}, 1)], lambda a: a[0][0], "ν = 1", "Cauchy", {}),
    _ks("26a", 26, [("Cauchy", {}, 5)], lambda a: np.mean(a[0], axis=0), "(X1 + … + X5)/5", "Cauchy", {}),
    _ks("26b", 26, [("Cauchy", {}, 1)], lambda a: 1.0 / a[0][0], "1/X", "Cauchy", {}),
    _ks("27", 27, [("t", {"df": 5.0}, 1)], lambda a: a[0][0] ** 2, "X², ν = 5", "F", {"dfn": 1.0, "dfd": 5.0}),
    _ks("28", 28, [("ChiSquared", {"df": 3.0}, 1), ("ChiSquared", {"df": 7.0}, 1)],
        lambda a: (a[0][0] / 3.0) / (a[1][0] / 7.0), "(X1/ν1)/(X2/ν2), ν1 = 3, ν2 = 7", "F",
        {"dfn": 3.0, "dfd": 7.0}),
    _ks("30", 30, [("ChiSquared", {"df": 3.0}, 1), ("ChiSquared", {"df": 4.0}, 1)],
        lambda a: a[0][0] + a[1][0], "X1 + X2, ν 3 + 4", "ChiSquared", {"df": 7.0}),
    _ks("31", 31, [("Gamma", {"a": 2.5, "scale": 2.0}, 1)], lambda a: a[0][0], "r = ν/2, λ = 2 (ν = 5)",
        "ChiSquared", {"df": 5.0}),
    _ks("32", 32, [("ChiSquared", {"df": 2.0}, 1)], lambda a: a[0][0], "ν = 2", "Exponential", {"scale": 2.0}),
    _ks("33", 33, [("Exponential", {"scale": 2.0}, 1)], lambda a: a[0][0], "λ = 2", "ChiSquared", {"df": 2.0}),
    _ks("34", 34, [("Gamma", {"a": 2.0, "scale": 1.5}, 1), ("Gamma", {"a": 3.0, "scale": 1.5}, 1)],
        lambda a: a[0][0] / (a[0][0] + a[1][0]), "X1/(X1 + X2), common scale", "Beta", {"a": 2.0, "b": 3.0}),
    _ks("35", 35, [("Gamma", {"a": 1.0, "scale": _LAM}, 1)], lambda a: a[0][0], "r = 1", "Exponential",
        {"scale": _LAM}),
    _ks("36", 36, [("Exponential", {"scale": _LAM}, 4)], lambda a: np.sum(a[0], axis=0), "X1 + … + X4",
        "Gamma", {"a": 4.0, "scale": _LAM}),
    _ks("37", 37, [("Beta", {"a": 1.0, "b": 1.0}, 1)], lambda a: a[0][0], "α = β = 1", "Uniform", {}),
    _ks("38", 38, [("Uniform", {}, 1)], lambda a: -_LAM * np.log(a[0][0]), "−λ log X", "Exponential",
        {"scale": _LAM}),
    _ks("39", 39, [("Exponential", {"scale": _LAM}, 1)], lambda a: np.exp(-a[0][0] / _LAM),
        "e^{−X/λ} (corrected; printed e^{−λX}, ERRATA GV-31)", "Uniform", {}),
    _ks("40", 40, [("Exponential", {"scale": _LAM}, 3)], lambda a: np.min(a[0], axis=0), "min(X1, X2, X3)",
        "Exponential", {"scale": _LAM / 3.0}),
    _ks("41", 41, [("Weibull", {"c": 1.0, "scale": _LAM}, 1)], lambda a: a[0][0], "γ = 1", "Exponential",
        {"scale": _LAM}),
    _ks("42", 42, [("Exponential", {"scale": _LAM}, 1)], lambda a: np.sqrt(a[0][0]), "X^{1/γ}, γ = 2",
        "Weibull", {"c": 2.0, "scale": math.sqrt(_LAM)}),
    _ks("43", 43, [("Exponential", {"scale": _LAM}, 2)], lambda a: a[0][0] - a[0][1], "X1 − X2",
        "DoubleExponential", {"loc": 0.0, "scale": _LAM}),
    _ks("44", 44, [("DoubleExponential", {"loc": 0.0, "scale": _LAM}, 1)], lambda a: np.abs(a[0][0]), "|X|",
        "Exponential", {"scale": _LAM}),
)
#: the 28 KS statements by id ("14" … "44"; edge 26 has "26a" and "26b")
KS_STATEMENTS: Mapping[str, KSStatement] = MappingProxyType({s.statement: s for s in _KS})


# --------------------------------------------------------------------------------------------- #
# the edge table (spec §4.1; direction as printed)
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True)
class EdgeSpec:
    """One edge of the graph (value type: equality by value). ``statement`` is the label in the adopted
    SciPy loc / scale convention (edge 39 corrected, GV-31), ``printed_statement`` the spec's label;
    ``parameters`` the (name, value) pairs the A10 verification uses; ``method`` one of ``METHODS``;
    ``ks_statements`` the KS statement ids (empty for exact edges)."""

    id: int
    source: str
    target: str
    type: str
    statement: str
    printed_statement: str
    method: str
    parameters: tuple[tuple[str, Any], ...] = ()
    convention_note: str = ""
    ks_statements: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.type not in EDGE_TYPES:
            raise ValueError(f"type must be one of {EDGE_TYPES}, got {self.type!r}")
        if self.method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, got {self.method!r}")
        node(self.source)
        node(self.target)
        object.__setattr__(self, "parameters", tuple((str(k), v) for k, v in self.parameters))
        object.__setattr__(self, "ks_statements", tuple(self.ks_statements))

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.parameters)

    @property
    def self_loop(self) -> bool:
        return self.source == self.target


_SCALE_NOTE = "SciPy loc / scale: λ is a scale (mean of Exponential(λ) is λ)"

#: (id, source, target, type, statement, printed, parameters, convention note)
_TABLE: tuple[tuple[Any, ...], ...] = (
    (1, "Geometric", "Geometric", "closure", "min X_i (m iid): Geometric(1 − (1 − p)^m)", "min X_i",
     {"m": 3, "p": 0.3}, "Geometric counts trials (support 1, 2, …)"),
    (2, "Geometric", "NegBinomial", "transform", "Σ_{i≤n} X_i = n + NB(n, p) (trials → failures shift)",
     "Σ X_i", {"n": 3, "p": 0.3},
     "Geometric counts trials, NegBinomial failures: the sum of n trials-geometrics is NB(n, p) shifted by n"),
    (3, "NegBinomial", "Geometric", "special", "n = 1: NB(1, p) = Geometric(p) − 1 (failures)", "n = 1",
     {"p": 0.3}, "NB(1, p) counts failures: it is the Geometric trials count minus one"),
    (4, "NegBinomial", "Poisson", "limit", "λ = n(1 − p), n → ∞", "λ = n(1 − p), n → ∞",
     {"lambda": LIMIT_LAMBDA, "ladder": "n = k"}, "NegBinomial counts failures (spec §4.1 note)"),
    (5, "BetaBinomial", "DiscreteUniform", "special", "α = β = 1: DiscreteUniform{0, …, n}", "α = β = 1",
     {"n": 7}, "DiscreteUniform as SciPy randint(0, n + 1)"),
    (6, "BetaBinomial", "Binomial", "limit", "p = α/(α + β), α + β → ∞", "p = α/(α + β), α + β → ∞",
     {"n": 20, "p": 0.3, "ladder": "α = 0.3k, β = 0.7k"}, ""),
    (7, "Hypergeometric", "Binomial", "limit", "p = K/N, n draws, N → ∞", "p = M/N, n = K, N → ∞",
     {"draws": 10, "p": 0.3, "ladder": "N = 10k (N ≥ 10 × draws, GV-32)"},
     "SciPy hypergeom(M = N total, n = 0.3N successes, N = 10 draws); N = 10 with 10 draws is degenerate (GV-32)"),
    (8, "Binomial", "Poisson", "limit", "λ = np, n → ∞", "λ = np, n → ∞",
     {"lambda": LIMIT_LAMBDA, "ladder": "n = k"}, ""),
    (9, "Bernoulli", "Binomial", "transform", "Σ_{i≤n} X_i = Binomial(n, p)", "Σ X_i", {"n": 3, "p": 0.3}, ""),
    (10, "Binomial", "Bernoulli", "special", "n = 1", "n = 1", {"p": 0.3}, ""),
    (11, "Binomial", "Normal", "limit", "μ = np, σ² = np(1 − p), n → ∞",
     "μ = np, σ² = np(1 − p), n → ∞", {"p": 0.5, "ladder": "n = k"},
     "no continuity correction (D5 in pricing form)"),
    (12, "Poisson", "Poisson", "closure", "Σ X_i: Poisson(λ1) + Poisson(λ2) = Poisson(λ1 + λ2)", "Σ X_i",
     {"lambda1": 2.0, "lambda2": 3.5}, ""),
    (13, "Poisson", "Normal", "limit", "μ = σ² = λ, λ → ∞", "λ = σ² (μ = σ² = λ), λ → ∞",
     {"ladder": "λ = k"}, ""),
    (14, "Normal", "Lognormal", "transform", "e^X", "e^X", {}, "Lognormal(s = σ, scale = e^μ)"),
    (15, "Lognormal", "Normal", "transform", "log X", "log X", {}, "Lognormal(s = σ, scale = e^μ)"),
    (16, "Lognormal", "Lognormal", "closure", "Π X_i", "Π X_i", {}, ""),
    (17, "Normal", "Normal", "closure", "Σ X_i", "Σ X_i", {}, ""),
    (18, "Normal", "StdNormal", "transform", "(X − μ)/σ", "(X − μ)/σ", {}, ""),
    (19, "StdNormal", "Normal", "transform", "μ + σX", "μ + αX (read as μ + σX; glyph error)", {},
     "printed 'μ + αX' read as μ + σX"),
    (20, "Beta", "Normal", "limit", "α = β → ∞ (standardized)", "α = β → ∞",
     {"ladder": "α = β = k; (B − ½)/√(1/(4(2k + 1)))"}, "after standardization"),
    (21, "Gamma", "Normal", "limit", "μ = rλ, σ² = rλ², r → ∞", "μ = rλ, σ² = rλ², r → ∞",
     {"lambda": LIMIT_LAMBDA, "ladder": "r = k; (G − kλ)/(√k λ)"}, _SCALE_NOTE),
    (22, "StdNormal", "Cauchy", "transform", "X1/X2", "X1/X2", {}, ""),
    (23, "StdNormal", "ChiSquared", "transform", "Σ X_i² (ν terms)", "Σ X_i²", {}, ""),
    (24, "t", "StdNormal", "limit", "ν → ∞", "ν → ∞", {"ladder": "ν = k"}, ""),
    (25, "t", "Cauchy", "special", "ν = 1", "ν = 1", {}, "printed as t ↔ Cauchy; direction t → Cauchy"),
    (26, "Cauchy", "Cauchy", "closure", "Σ X_i / n; 1/X", "Σ X_i; 1/X", {},
     "two statements: 26a mean of 5 (the stable sum, rescaled), 26b reciprocal"),
    (27, "t", "F", "transform", "X² ~ F(1, ν)", "X²", {}, ""),
    (28, "ChiSquared", "F", "transform", "(X1/ν1)/(X2/ν2)", "(X1/ν1)/(X2/ν2)", {}, ""),
    (29, "F", "ChiSquared", "limit", "ν1 X, ν2 → ∞", "ν1 X, ν2 → ∞", {"nu1": 3, "ladder": "ν2 = k"}, ""),
    (30, "ChiSquared", "ChiSquared", "closure", "Σ X_i", "Σ X_i", {}, ""),
    (31, "Gamma", "ChiSquared", "special", "r = ν/2, λ = 2", "r = ν/2, λ = 2", {}, _SCALE_NOTE),
    (32, "ChiSquared", "Exponential", "special", "ν = 2", "ν = 2", {}, "χ²(2) = Exponential(scale 2)"),
    (33, "Exponential", "ChiSquared", "special", "λ = 2", "λ = 2", {}, _SCALE_NOTE),
    (34, "Gamma", "Beta", "transform", "X1/(X1 + X2)", "X1/(X1 + X2)", {}, "common scale"),
    (35, "Gamma", "Exponential", "special", "r = 1", "r = 1", {}, ""),
    (36, "Exponential", "Gamma", "transform", "Σ X_i", "Σ X_i", {}, _SCALE_NOTE),
    (37, "Beta", "Uniform", "special", "α = β = 1", "α = β = 1", {}, ""),
    (38, "Uniform", "Exponential", "transform", "−λ log X", "−λ log X", {}, _SCALE_NOTE),
    (39, "Exponential", "Uniform", "transform", "e^{−X/λ}", "e^{−λX}", {},
     "corrected to e^{−X/λ} under the scale convention (ERRATA GV-31); the printed e^{−λX} has law u^{1/λ²} "
     "and is wrong unless λ = 1"),
    (40, "Exponential", "Exponential", "closure", "min X_i", "min X_i", {}, "min of m: Exponential(λ/m)"),
    (41, "Weibull", "Exponential", "special", "γ = 1", "γ = 1", {}, _SCALE_NOTE),
    (42, "Exponential", "Weibull", "transform", "X^{1/γ}", "(unlabeled)", {},
     "Weibull(c = γ, scale λ^{1/γ}) from Exponential(scale λ)"),
    (43, "Exponential", "DoubleExponential", "transform", "X1 − X2", "X1 − X2", {}, _SCALE_NOTE),
    (44, "DoubleExponential", "Exponential", "transform", "|X|", "|X|", {}, _SCALE_NOTE),
)


def _method(eid: int, etype: str) -> str:
    if eid in _DISCRETE_EXACT:
        return "exact_pmf"
    return "exact_limit" if etype == "limit" else "ks"


def _ks_of(eid: int) -> tuple[str, ...]:
    return tuple(s.statement for s in _KS if s.edge_id == eid)


def _ks_params(eid: int) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for s in _KS:
        if s.edge_id == eid:
            out[f"{s.statement}:target"] = f"{s.target}{dict(s.target_params)}"
    return out


EDGES: tuple[EdgeSpec, ...] = tuple(
    EdgeSpec(id=eid, source=src, target=tgt, type=etype, statement=stmt, printed_statement=printed,
             method=_method(eid, etype), parameters=tuple({**params, **_ks_params(eid)}.items()),
             convention_note=note, ks_statements=_ks_of(eid))
    for eid, src, tgt, etype, stmt, printed, params, note in _TABLE)


def _edge(eid: Any, name: str = "edge_id") -> EdgeSpec:
    if isinstance(eid, (bool, np.bool_)) or not isinstance(eid, (int, np.integer)) or not 1 <= int(eid) <= 44:
        raise ValueError(f"{name} must be an int edge id in 1..44 (spec §4.1), got {eid!r}")
    return EDGES[int(eid) - 1]


# --------------------------------------------------------------------------------------------- #
# the graph object
# --------------------------------------------------------------------------------------------- #
@dataclass(frozen=True, kw_only=True, eq=False)
class RelationshipGraph:
    """The relationship graph: ``nodes`` (name -> NodeSpec), ``edges`` (44 EdgeSpec), ``degree`` (in + out;
    a self-loop counts twice), ``type_counts`` (per ``EDGE_TYPES``), ``methods`` (per ``METHODS``). Read-only
    mappings. ``measure`` is None: pure probability facts carry no measure label (contract §0.5)."""

    nodes: Mapping[str, Any]
    edges: tuple[EdgeSpec, ...]
    degree: Mapping[str, int]
    type_counts: Mapping[str, int]
    methods: Mapping[str, int]
    measure: None = None

    def __post_init__(self) -> None:
        if self.measure is not None:
            raise ValueError("RelationshipGraph is measure-free: measure must be None")
        put = object.__setattr__
        put(self, "nodes", MappingProxyType(dict(self.nodes)))
        put(self, "edges", tuple(self.edges))
        put(self, "degree", MappingProxyType({k: int(v) for k, v in self.degree.items()}))
        put(self, "type_counts", MappingProxyType({k: int(v) for k, v in self.type_counts.items()}))
        put(self, "methods", MappingProxyType({k: int(v) for k, v in self.methods.items()}))

    def edges_of(self, name: Any) -> tuple[EdgeSpec, ...]:
        """Edges incident to node ``name`` (as source or target; a self-loop once), in id order."""
        node(name)
        return tuple(e for e in self.edges if name in (e.source, e.target))

    def edge(self, edge_id: Any) -> EdgeSpec:
        """The edge with id ``edge_id`` (1..44)."""
        return _edge(edge_id)


def relationship_graph() -> RelationshipGraph:
    """The 21-node, 44-edge graph of spec §4.1 (ERRATA GV-13): type counts transform 17, special 10, limit 10,
    closure 7; degree Exponential 12, Normal 10, ChiSquared 8 (self-loops twice)."""
    deg = {n: 0 for n in NODES}
    for e in EDGES:
        deg[e.source] += 1
        deg[e.target] += 1
    types = {t: sum(e.type == t for e in EDGES) for t in EDGE_TYPES}
    methods = {m: sum(e.method == m for e in EDGES) for m in METHODS}
    return RelationshipGraph(nodes=NODES, edges=EDGES, degree=deg, type_counts=types, methods=methods)


# --------------------------------------------------------------------------------------------- #
# exact discrete identities (edges 1, 2, 3, 5, 9, 10, 12)
# --------------------------------------------------------------------------------------------- #
def discrete_identity_error(edge_id: Any) -> float:
    """max |pmf difference| of the exact identity of discrete edge ``edge_id`` (1, 2, 3, 5, 9, 10, 12) at the
    edge's ``parameters`` (float rounding only; ≤ ``EXACT_PMF_TOL``). Other ids raise ValueError naming
    ``edge_id``."""
    e = _edge(edge_id)
    if e.method != "exact_pmf":
        raise ValueError(f"edge_id {e.id} is not a discrete exact-identity edge {_DISCRETE_EXACT}")
    p = e.params.get("p", 0.3)
    with np.errstate(all="ignore"):
        if e.id == 1:      # min of m iid Geometric(p) (trials) = Geometric(1 − (1 − p)^m)
            m, k = int(e.params["m"]), np.arange(1, 80)
            sf = stats.geom.sf(np.arange(0, 80), p)                       # P(X > j), j = 0..79
            pmf_min = sf[k - 1] ** m - sf[k] ** m
            return float(np.max(np.abs(pmf_min - stats.geom.pmf(k, 1.0 - (1.0 - p) ** m))))
        if e.id == 2:      # sum of n trials-geometrics = n + NB(n, p) failures
            n, L = int(e.params["n"]), 240
            g = stats.geom.pmf(np.arange(L), p)                           # index = value; g[0] = 0
            conv = g
            for _ in range(n - 1):
                conv = np.convolve(conv, g)[:L]
            k = np.arange(60)
            return float(max(np.max(np.abs(conv[k + n] - stats.nbinom.pmf(k, n, p))), np.max(np.abs(conv[:n]))))
        if e.id == 3:      # NB(1, p) failures = Geometric(p) trials − 1
            k = np.arange(60)
            return float(np.max(np.abs(stats.nbinom.pmf(k, 1, p) - stats.geom.pmf(k + 1, p))))
        if e.id == 5:      # BetaBinomial(n, 1, 1) = DiscreteUniform{0, …, n}
            n = int(e.params["n"])
            k = np.arange(n + 1)
            return float(np.max(np.abs(stats.betabinom.pmf(k, n, 1.0, 1.0) - stats.randint.pmf(k, 0, n + 1))))
        if e.id == 9:      # sum of n Bernoulli(p) = Binomial(n, p)
            n = int(e.params["n"])
            b = stats.bernoulli.pmf(np.arange(2), p)
            conv = b
            for _ in range(n - 1):
                conv = np.convolve(conv, b)
            return float(np.max(np.abs(conv - stats.binom.pmf(np.arange(n + 1), n, p))))
        if e.id == 10:     # Binomial(1, p) = Bernoulli(p)
            k = np.arange(2)
            return float(np.max(np.abs(stats.binom.pmf(k, 1, p) - stats.bernoulli.pmf(k, p))))
        l1, l2 = float(e.params["lambda1"]), float(e.params["lambda2"])   # edge 12
        k = np.arange(100)
        conv = np.convolve(stats.poisson.pmf(k, l1), stats.poisson.pmf(k, l2))[:60]
        return float(np.max(np.abs(conv - stats.poisson.pmf(np.arange(60), l1 + l2))))


# --------------------------------------------------------------------------------------------- #
# exact limit distances (edges 4, 6, 7, 8, 11, 13, 20, 21, 24, 29)
# --------------------------------------------------------------------------------------------- #
def _k(k: Any, name: str = "k", minimum: int = 1) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)) or int(k) < minimum:
        raise ValueError(f"{name} must be an int >= {minimum}, got {k!r}")
    return int(k)


#: smallest admissible ladder value per limit edge (edge 4 needs p = 1 − λ/k > 0, edge 8 p = λ/k ≤ 1)
_K_MIN: Mapping[int, int] = MappingProxyType({4: 3, 6: 1, 7: 1, 8: 2, 11: 1, 13: 1, 20: 1, 21: 1, 24: 1, 29: 1})


def limit_parameter(edge_id: Any, k: Any) -> int:
    """The limit parameter of limit edge ``edge_id`` at ladder value ``k``: the urn size N = 10·k for edge 7
    (N ≥ 10 × the 10 draws, ERRATA GV-32), k itself otherwise (n, α + β via α = 0.3k, λ, α = β, r, ν, ν₂)."""
    e = _edge(edge_id)
    if e.method != "exact_limit":
        raise ValueError(f"edge_id {e.id} is not a limit edge")
    k = _k(k, "k", _K_MIN[e.id])
    return 10 * k if e.id == 7 else k


def binomial_normal_distance(n: Any, p: Any) -> float:
    """Exact Kolmogorov distance sup_x |F_{Bin(n,p)}(x) − Φ((x − np)/√(np(1 − p)))| (no continuity
    correction): the supremum is attained at a jump x = j ∈ {0, …, n}, from the left or the right."""
    n = _k(n, "n")
    if isinstance(p, (bool, np.bool_)) or not isinstance(p, (int, float, np.integer, np.floating)) \
            or not 0.0 < float(p) < 1.0:
        raise ValueError(f"p must be a real in (0, 1), got {p!r}")
    p = float(p)
    j = np.arange(n + 1)
    return _lattice_vs_continuous(stats.binom.pmf(j, n, p), stats.binom.cdf(j, n, p), j,
                                  lambda x: ndtr((x - n * p) / math.sqrt(n * p * (1.0 - p))))


def _lattice_vs_continuous(pmf: np.ndarray, cdf: np.ndarray, j: np.ndarray, F: Callable) -> float:
    Fc = F(j.astype(np.float64))
    left = cdf - pmf
    return float(max(np.max(np.abs(cdf - Fc)), np.max(np.abs(left - Fc))))


def _sup_continuous(g: Callable[[np.ndarray], np.ndarray], lo: float, hi: float, points: int) -> float:
    """max |g| over a grid on [lo, hi], refined by a bounded scalar search around the grid argmax."""
    x = np.linspace(lo, hi, points)
    with np.errstate(all="ignore"):
        vals = np.abs(g(x))
    i = int(np.argmax(vals))
    a, b = x[max(i - 1, 0)], x[min(i + 1, points - 1)]
    with warnings.catch_warnings(record=True), np.errstate(all="ignore"):
        warnings.simplefilter("always")
        res = optimize.minimize_scalar(lambda t: -abs(float(g(np.array([t]))[0])), bounds=(a, b),
                                       method="bounded", options={"xatol": 1e-13})
    return float(max(vals[i], -float(res.fun)))


_GRID = 40_001


def limit_distance(edge_id: Any, k: Any) -> float:
    """Exact sup-CDF distance of limit edge ``edge_id`` at ladder value ``k`` (module docstring; ERRATA GV-32).
    Discrete-discrete edges (4, 6, 7, 8): max over the integer support; discrete-continuous (11, 13): both
    sides of every jump; continuous (20, 21, 24, 29): a refined grid supremum."""
    e = _edge(edge_id)
    m = limit_parameter(e.id, k)
    lam = LIMIT_LAMBDA
    with np.errstate(all="ignore"):
        if e.id == 4:
            j = np.arange(0, 400)
            return float(np.max(np.abs(stats.nbinom.cdf(j, m, 1.0 - lam / m) - stats.poisson.cdf(j, lam))))
        if e.id == 6:
            n, p = int(e.params["n"]), float(e.params["p"])
            j = np.arange(0, n + 1)
            return float(np.max(np.abs(stats.betabinom.cdf(j, n, p * m, (1.0 - p) * m) - stats.binom.cdf(j, n, p))))
        if e.id == 7:
            draws = int(e.params["draws"])
            succ = (3 * m) // 10                                  # 0.3 N, exact for N = 10k
            j = np.arange(0, draws + 1)
            return float(np.max(np.abs(stats.hypergeom.cdf(j, m, succ, draws) - stats.binom.cdf(j, draws, 0.3))))
        if e.id == 8:
            j = np.arange(0, 200)
            return float(np.max(np.abs(stats.binom.cdf(j, m, lam / m) - stats.poisson.cdf(j, lam))))
        if e.id == 11:
            return binomial_normal_distance(m, float(e.params["p"]))
        if e.id == 13:
            j = np.arange(0, int(m + 40 * math.sqrt(m)) + 1)
            return _lattice_vs_continuous(stats.poisson.pmf(j, m), stats.poisson.cdf(j, m), j,
                                          lambda x: ndtr((x - m) / math.sqrt(m)))
        if e.id == 20:
            sd = math.sqrt(1.0 / (4.0 * (2 * m + 1)))
            return _sup_continuous(lambda z: stats.beta.cdf(0.5 + sd * z, m, m) - ndtr(z), -8.0, 8.0, _GRID)
        if e.id == 21:
            return _sup_continuous(lambda z: stats.gamma.cdf(m * lam + math.sqrt(m) * lam * z, m, scale=lam)
                                   - ndtr(z), -8.0, 8.0, _GRID)
        if e.id == 24:
            return _sup_continuous(lambda x: stats.t.cdf(x, m) - ndtr(x), -12.0, 12.0, _GRID)
    nu1 = float(e.params["nu1"])                                  # edge 29
    return _sup_continuous(lambda x: stats.f.cdf(x / nu1, nu1, m) - stats.chi2.cdf(x, nu1), 0.0, 60.0, 2 * _GRID)


def edge39_printed_distance(lam: Any = KS_SCALE) -> float:
    """Exact KS distance sup_u |u^{1/λ²} − u| of the printed edge-39 form e^{−λX}, X ~ Exponential(scale λ),
    from Uniform(0, 1) (ERRATA GV-31; 0 at λ = 1; 0.4724704 at λ = 2)."""
    if isinstance(lam, (bool, np.bool_)) or not isinstance(lam, (int, float, np.integer, np.floating)) \
            or not (math.isfinite(float(lam)) and float(lam) > 0.0):
        raise ValueError(f"lam must be a finite real > 0, got {lam!r}")
    lam = float(lam)
    if lam == 1.0:
        return 0.0
    a = 1.0 / (lam * lam)
    u = a ** (1.0 / (1.0 - a))                    # argmax of u^a − u: a u^{a−1} = 1
    return float(abs(u ** a - u))
