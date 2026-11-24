"""dlab.greeks — Greeks as a first-class layer (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 2).

Submodules (Phase 2):

bsm        — closed-form generalized-BSM Greeks to third order (single owner of that math;
             catalog GP.C01, GV.C01, BS.C02, BS.C03, MS.C05).
numerical  — model-agnostic central-difference Greeks over the pricer contract
             (GP.C12, GV.C02, MS.C12).
units      — display conventions: ConventionSet, to_display / from_display, dollar Greeks,
             hedge flow; the ONLY place display scaling happens (GP.C03, GV.C03, GP.C15).

Every value here is raw calculus (docs/conventions.md §2) unless it comes out of ``units``.
"""
from . import bsm, numerical, units
from .numerical import BumpConfig, numerical_greeks
from .units import ConventionSet, DisplayGreeks, from_display, hedge_flow, to_display

__all__ = [
    "bsm", "numerical", "units", "numerical_greeks", "BumpConfig",
    "ConventionSet", "DisplayGreeks", "to_display", "from_display", "hedge_flow",
]
