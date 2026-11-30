"""The 21-node law catalog of the Track D relationship graph (GREEKS Image 1; ERRATA GV-13) [R-exact].

Purpose
    One value-type record per distribution of the spec §4.1 relationship table: its kind (continuous /
    discrete), the SciPy family and parameter names it maps to (the one convention every edge is stated in:
    SciPy ``loc`` / ``scale``, so λ is a *scale* everywhere, ERRATA GV-31), its support, its default
    parameters and its Track D role (spec §3.8 "Admissibility of chart nodes" table). The relationships
    (``dlab.distributions.relationships``) and the samplers (``dlab.distributions.sampling``) read the node
    records from here; nothing is typed twice.

API (Phase 8 interface contract §9.1)
    NodeSpec        frozen value type (eq by value; no arrays): name, kind, scipy_name, parameters, defaults,
                    convention, support, track_d_role, notes; ``params(**overrides)`` resolves a full
                    parameter mapping (defaults plus overrides; unknown names raise).
    NODES           read-only mapping name -> NodeSpec, exactly the 21 names of ERRATA GV-13 in sorted order.
    node(name)      the NodeSpec of ``name`` (ValueError naming ``name`` for an unknown node).
    NODE_KINDS      ("continuous", "discrete").
    TRACK_D_ROLES   the role vocabulary (spec §3.8 table, condensed).

Conventions (spec §4.1 "Parameterization warning"; ERRATA GV-13, GV-31)
    * 21 nodes, not the "28" of spec §2.1 S1: the edge table references exactly these (GV-13); ``StdNormal``
      (Normal(0, 1)) is kept separate from ``Normal`` as the table prints it (edges 18, 19, 22, 23, 24).
    * Continuous laws in the SciPy loc / scale convention: Exponential(scale λ) has mean λ; Gamma(a = r,
      scale λ) mean rλ; χ²(ν) = Gamma(ν/2, scale 2); Laplace(scale λ) ("double exponential"); Weibull
      (shape c = γ, scale λ); Lognormal(s = σ, scale = e^μ).
    * Discrete: Geometric counts **trials** (support 1, 2, …; scipy ``geom``, numpy ``Generator.geometric``);
      NegBinomial counts **failures** before the n-th success (support 0, 1, …; scipy ``nbinom``) — edge 2 is
      therefore "sum of n trials-geometrics = n + NB(n, p)" (the explicit shift) and edge 4's Poisson limit
      holds for the failures count (spec §4.1 note). Hypergeometric in SciPy's (M total, n successes, N draws);
      DiscreteUniform is SciPy ``randint(low, high)`` on {low, …, high − 1}.

Units
    Dimensionless probability laws (parameters in the units of the variable; counts are integers).

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST §3.8 (role table), §3.10, §4.1 (edge table, parameterization
    warning); specs/COMPONENT_CATALOG.md GV.C16; Phase 8 interface contract §0.3 DG1, §9.1; ERRATA GV-13 (21
    nodes), GV-21 (χ² sampling law of a variance needs a known mean), GV-31 (scale convention). Tag [R-exact].

Limitations
    * A catalog, not a law library: densities, cdfs and pmfs are SciPy's (``scipy.stats``), draws are numpy
      ``Generator`` methods (``sampling``); the Track D pricing laws are ``dlab.distributions.laws``.
    * Measure-free (pure probability facts): no measure label (contract §0.5 named exemption).
    * Import rule: no ``dlab.volforecast`` / ``dlab.econometrics`` / ``dlab.roughvol`` (any level).
"""
from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping

__all__ = ["NODE_KINDS", "TRACK_D_ROLES", "NodeSpec", "NODES", "node"]

#: node kinds
NODE_KINDS: tuple[str, ...] = ("continuous", "discrete")

#: Track D roles (spec §3.8 admissibility table, condensed; the figure colours nodes by these)
TRACK_D_ROLES: tuple[str, ...] = (
    "log-return law",          # Normal (BS baseline), Laplace, truncated t: priced by the law pricer
    "inadmissible",            # Cauchy: must raise (no mean), the failure demo
    "terminal price law",      # Lognormal: the BS law of S_T
    "standardized shape",      # StdNormal: the Z of X = μ + sZ
    "jump count",              # Poisson: Merton mixture weights
    "lattice",                 # Bernoulli, Binomial: CRR one-step / n-step law (D5)
    "component",               # Gamma, Exponential: subordinator, jump sizes, waiting times
    "inference",               # ChiSquared, F: sampling laws of variances / variance ratios
    "sampling source",         # Uniform: inverse-transform source
    "catalog only",            # no pricing role: relationship verification only
)


@dataclass(frozen=True, kw_only=True)
class NodeSpec:
    """One node of the relationship graph (a value type: equality by value, hashable).

    ``parameters`` are the SciPy parameter names in order and ``defaults`` the (name, value) pairs used when
    a parameter is not given (``params()``); ``convention`` states the parameterization in words,
    ``support`` the support, ``track_d_role`` one of ``TRACK_D_ROLES``."""

    name: str
    kind: str
    scipy_name: str
    parameters: tuple[str, ...]
    defaults: tuple[tuple[str, Any], ...]
    convention: str
    support: str
    track_d_role: str
    notes: str = ""

    def __post_init__(self) -> None:
        if self.kind not in NODE_KINDS:
            raise ValueError(f"kind must be one of {NODE_KINDS}, got {self.kind!r}")
        if self.track_d_role not in TRACK_D_ROLES:
            raise ValueError(f"track_d_role must be one of {TRACK_D_ROLES}, got {self.track_d_role!r}")
        object.__setattr__(self, "parameters", tuple(str(p) for p in self.parameters))
        object.__setattr__(self, "defaults", tuple((str(k), v) for k, v in self.defaults))
        unknown = [k for k, _ in self.defaults if k not in self.parameters]
        if unknown:
            raise ValueError(f"{self.name}: defaults name unknown parameters {unknown}")

    @property
    def discrete(self) -> bool:
        return self.kind == "discrete"

    def params(self, **overrides: Any) -> Mapping[str, Any]:
        """Defaults updated by ``overrides`` (read-only mapping in ``parameters`` order). An unknown name, or a
        parameter with neither a default nor an override, raises ValueError naming it."""
        unknown = [k for k in overrides if k not in self.parameters]
        if unknown:
            raise ValueError(f"params: {self.name} has parameters {self.parameters}; unknown {unknown}")
        merged = {**dict(self.defaults), **overrides}
        missing = [p for p in self.parameters if p not in merged]
        if missing:
            raise ValueError(f"params: {self.name} needs {missing} (no default)")
        return MappingProxyType({p: merged[p] for p in self.parameters})


def _n(name: str, kind: str, scipy_name: str, parameters: tuple[str, ...], defaults: dict[str, Any],
       convention: str, support: str, role: str, notes: str = "") -> NodeSpec:
    return NodeSpec(name=name, kind=kind, scipy_name=scipy_name, parameters=parameters,
                    defaults=tuple(defaults.items()), convention=convention, support=support, track_d_role=role,
                    notes=notes)


_C, _D = "continuous", "discrete"
_SPECS: tuple[NodeSpec, ...] = (
    _n("Bernoulli", _D, "bernoulli", ("p",), {"p": 0.3}, "success probability p", "{0, 1}", "lattice",
       "CRR one-step law"),
    _n("Beta", _C, "beta", ("a", "b"), {"a": 2.0, "b": 3.0}, "shapes a = α, b = β", "[0, 1]", "catalog only"),
    _n("BetaBinomial", _D, "betabinom", ("n", "a", "b"), {"n": 20, "a": 1.0, "b": 1.0},
       "n trials, Beta(a, b) success probability", "{0, …, n}", "catalog only"),
    _n("Binomial", _D, "binom", ("n", "p"), {"n": 10, "p": 0.3}, "n trials, success probability p",
       "{0, …, n}", "lattice", "CRR n-step law; edge 11 is D5 in pricing form"),
    _n("Cauchy", _C, "cauchy", ("loc", "scale"), {"loc": 0.0, "scale": 1.0}, "location, scale",
       "(−∞, ∞)", "inadmissible", "no mean: an inadmissible log-return law (must raise in the law pricer)"),
    _n("ChiSquared", _C, "chi2", ("df",), {"df": 3.0}, "ν = df; χ²(ν) = Gamma(ν/2, scale 2)", "[0, ∞)",
       "inference", "σ̂² ~ σ²χ²_n/n needs a known zero mean, χ²_{n−1} otherwise (ERRATA GV-21)"),
    _n("DiscreteUniform", _D, "randint", ("low", "high"), {"low": 0, "high": 8},
       "SciPy randint: {low, …, high − 1}", "{low, …, high − 1}", "catalog only"),
    _n("DoubleExponential", _C, "laplace", ("loc", "scale"), {"loc": 0.0, "scale": 2.0},
       "Laplace(loc, scale λ)", "(−∞, ∞)", "log-return law",
       "the Track D Laplace law is its standardized form (scale 1/√2)"),
    _n("Exponential", _C, "expon", ("scale",), {"scale": 2.0}, "scale λ (mean λ; a scale, not a rate)",
       "[0, ∞)", "component", "jump sizes (Kou), waiting times"),
    _n("F", _C, "f", ("dfn", "dfd"), {"dfn": 3.0, "dfd": 7.0}, "ν₁ = dfn, ν₂ = dfd", "[0, ∞)", "inference",
       "variance-ratio law"),
    _n("Gamma", _C, "gamma", ("a", "scale"), {"a": 2.5, "scale": 2.0}, "shape a = r, scale λ (mean rλ)",
       "[0, ∞)", "component", "subordinator (VG, deferred); integrated-variance proxy"),
    _n("Geometric", _D, "geom", ("p",), {"p": 0.3}, "trials to the first success (support starts at 1)",
       "{1, 2, …}", "catalog only"),
    _n("Hypergeometric", _D, "hypergeom", ("M", "n", "N"), {"M": 100, "n": 30, "N": 10},
       "SciPy: M items, n successes, N draws without replacement", "{max(0, N − M + n), …, min(n, N)}",
       "catalog only"),
    _n("Lognormal", _C, "lognorm", ("s", "scale"), {"s": 0.3, "scale": 1.0},
       "s = σ of ln X, scale = e^μ", "(0, ∞)", "terminal price law", "the Black-Scholes law of S_T"),
    _n("NegBinomial", _D, "nbinom", ("n", "p"), {"n": 3, "p": 0.3},
       "failures before the n-th success (support starts at 0)", "{0, 1, …}", "catalog only"),
    _n("Normal", _C, "norm", ("loc", "scale"), {"loc": 0.0, "scale": 1.0}, "mean loc = μ, sd scale = σ",
       "(−∞, ∞)", "log-return law", "the Black-Scholes log-return law (baseline); the Bachelier price law"),
    _n("Poisson", _D, "poisson", ("mu",), {"mu": 2.0}, "mean mu = λ", "{0, 1, …}", "jump count",
       "Merton jump count (normal mixture)"),
    _n("StdNormal", _C, "norm", (), {}, "Normal(0, 1)", "(−∞, ∞)", "standardized shape",
       "the standardized Z of X = μ + sZ"),
    _n("Uniform", _C, "uniform", ("loc", "scale"), {"loc": 0.0, "scale": 1.0}, "on [loc, loc + scale]",
       "[loc, loc + scale]", "sampling source", "inverse-transform sampling source (edge 38)"),
    _n("Weibull", _C, "weibull_min", ("c", "scale"), {"c": 2.0, "scale": 2.0}, "shape c = γ, scale λ",
       "[0, ∞)", "catalog only"),
    _n("t", _C, "t", ("df",), {"df": 5.0}, "ν = df (Student t)", "(−∞, ∞)", "log-return law",
       "raw t is inadmissible as a log-return law (M_Z = ∞); Track D prices the truncated t only"),
)

#: the 21 nodes of ERRATA GV-13, sorted by name (read-only)
NODES: Mapping[str, NodeSpec] = MappingProxyType({s.name: s for s in sorted(_SPECS, key=lambda s: s.name)})


def node(name: Any) -> NodeSpec:
    """The ``NodeSpec`` of ``name`` (one of ``NODES``); anything else raises ValueError naming ``name``."""
    if not isinstance(name, str) or name not in NODES:
        raise ValueError(f"name must be one of the 21 graph nodes {tuple(NODES)}, got {name!r}")
    return NODES[name]
