"""dlab.greeks — Greeks as a first-class layer (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 2).

Submodules (Phase 2):

bsm        — closed-form generalized-BSM Greeks to third order (single owner of that math;
             catalog GP.C01, GV.C01, BS.C02, BS.C03, MS.C05).
numerical  — model-agnostic central-difference Greeks over the pricer contract
             (GP.C12, GV.C02, MS.C12).
units      — display conventions: ConventionSet, to_display / from_display, dollar Greeks,
             hedge flow; the ONLY place display scaling happens (GP.C03, GV.C03, GP.C15).

Submodules (Phase 6, contract §9):

surfaces   — Greek surfaces over (S, τ) / (S, σ) / (S, sessions) grids for an option, a book or a
             structure, with the τ_min clamp (GV.C04; ERRATA GV-03, GV-08, GV-17).
shadow     — shadow (smile-dynamics) Greeks and the trailing spot-vol β (GV.C08; ERRATA GV-05).

Every value here is raw calculus (docs/conventions.md §2) unless it comes out of ``units``.
"""
from . import bsm, numerical, units
from .numerical import BumpConfig, numerical_greeks
from .units import ConventionSet, DisplayGreeks, from_display, hedge_flow, to_display
from . import surfaces, shadow  # noqa: E402,I001  (Phase 6 contract §12; after bsm / units)
from .shadow import ShadowGreeks, SpotVolBeta, shadow_greeks, trailing_spot_vol_beta
from .surfaces import GreekSurface, book_surface, option_surface, structure_surface
from . import regimes  # noqa: E402,I001  (Phase 8 §12.1; after surfaces / shadow)
from .regimes import (  # noqa: E402,I001
    RegimeMap,
    RegimeTimeline,
    flip_ratio,
    flip_tau,
    regime_map,
    regime_timeline,
    sigma_sigma_from_d,
)
from .surfaces import book_shadow_surface, option_shadow_surface  # noqa: E402,I001

__all__ = [
    "bsm", "numerical", "units", "numerical_greeks", "BumpConfig",
    "ConventionSet", "DisplayGreeks", "to_display", "from_display", "hedge_flow",
    "surfaces", "shadow", "GreekSurface", "option_surface", "book_surface", "structure_surface",
    "ShadowGreeks", "shadow_greeks", "SpotVolBeta", "trailing_spot_vol_beta",
    # Phase 8 (contract §8, §12.1): regimes [HEUR] and the shadow surfaces
    "regimes", "flip_ratio", "flip_tau", "sigma_sigma_from_d", "regime_map", "RegimeMap",
    "regime_timeline", "RegimeTimeline", "option_shadow_surface", "book_shadow_surface",
]
