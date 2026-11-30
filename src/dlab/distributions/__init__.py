"""dlab.distributions — standardized innovation laws and the terminal-law option pricer (Track D).

Phase 6 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 6; Phase 6 interface contract §4). The submodules
landed with builder B3; the exports below were added by the lead at gate G10.

Submodules (contract DL1–DL9):
    laws     — Normal, Laplace, StudentT (innovation-only), TruncatedStudentT (reading B, c = 10),
               PoissonNormalMixture (Merton terminal law), Cauchy (inadmissible demo); moments, the
               κ⁻ = E[z²·1(z < 0)] method (ERRATA GV-07), standardized log-densities.
    pricing  — ``law_price``: European prices under a variance-matched terminal law, deterministic
               composite Gauss-Legendre in payoff form with strike-relative limits (ERRATA GV-22,
               GV-28); the Laplace closed form (GV-06); typed ``InadmissibleLawError``.
    smile    — law smiles through ``dlab.vol.implied_vol`` and ``compare_laws`` (ERRATA GV-29).

Phase 8 submodules (Phase 8 interface contract §1.2, §9; imported after ``smile`` from gate G0, names exported
by the lead at gate G10):
    catalog       — the 21 nodes of the Track D relationship graph (spec §4.1).
    relationships — the 44 edges and their A10 verification (ERRATA GV-13, GV-31, GV-32).
    sampling      — ``sample_node`` through numpy ``Generator`` methods only.

Exports (contract §12, gate G10): the laws, the protocol, the pricer and the smile functions and types.
Submodule names never appear in ``__all__``.

Units: prices in currency; σ and rates decimal annualized on ACT/365F; T in years. Law prices are labelled
"Q-model:law:<name>" (an assumed terminal law, even when its shape was estimated under P).

Import rule: this package imports no ``dlab.volforecast``, ``dlab.econometrics`` or ``dlab.roughvol``.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST Track D §3.8, §5.2–§5.3, §6 A9, §8 Phase 1;
specs/COMPONENT_CATALOG.md GV.C13–GV.C15; ERRATA GV-06, GV-07, GV-11, GV-22, GV-28, GV-29.
"""

from . import laws, pricing, smile
from . import catalog, relationships, sampling  # noqa: I001  (Phase 8 G0: after smile)
from .laws import (
    Cauchy,
    InadmissibleLawError,
    Laplace,
    Normal,
    PoissonNormalMixture,
    StandardizedLaw,
    StudentT,
    TruncatedStudentT,
    std_normal_logpdf,
    std_t_logpdf,
)
from .pricing import law_price
from .smile import LawComparison, LawSmile, compare_laws, law_smile, smile_from_prices
from .catalog import NODES, NodeSpec, node  # noqa: E402,I001  (Phase 8 §12.1)
from .relationships import (  # noqa: E402,I001
    EDGE_TYPES,
    EDGES,
    EdgeSpec,
    RelationshipGraph,
    relationship_graph,
)
from .sampling import EdgeVerdict, sample_node, verify_edge, verify_graph  # noqa: E402,I001

__all__ = [
    "StandardizedLaw", "Normal", "Laplace", "StudentT", "TruncatedStudentT", "PoissonNormalMixture",
    "Cauchy", "std_normal_logpdf", "std_t_logpdf", "InadmissibleLawError", "law_price", "law_smile",
    "smile_from_prices", "LawSmile", "compare_laws", "LawComparison",
    # Phase 8 (contract §9, §12.1): the Track D relationship graph and A10
    "NodeSpec", "NODES", "node", "EdgeSpec", "EDGES", "EDGE_TYPES", "RelationshipGraph",
    "relationship_graph", "sample_node", "EdgeVerdict", "verify_edge", "verify_graph",
]
