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

Exports (contract §12, gate G10): the laws, the protocol, the pricer and the smile functions and types.
Submodule names never appear in ``__all__``.

Units: prices in currency; σ and rates decimal annualized on ACT/365F; T in years. Law prices are labelled
"Q-model:law:<name>" (an assumed terminal law, even when its shape was estimated under P).

Import rule: this package imports no ``dlab.volforecast``, ``dlab.econometrics`` or ``dlab.roughvol``.

Sources: SPEC_GREEKS_DISTRIBUTIONS_VOLFORECAST Track D §3.8, §5.2–§5.3, §6 A9, §8 Phase 1;
specs/COMPONENT_CATALOG.md GV.C13–GV.C15; ERRATA GV-06, GV-07, GV-11, GV-22, GV-28, GV-29.
"""

from . import laws, pricing, smile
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

__all__ = [
    "StandardizedLaw", "Normal", "Laplace", "StudentT", "TruncatedStudentT", "PoissonNormalMixture",
    "Cauchy", "std_normal_logpdf", "std_t_logpdf", "InadmissibleLawError", "law_price", "law_smile",
    "smile_from_prices", "LawSmile", "compare_laws", "LawComparison",
]
