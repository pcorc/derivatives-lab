"""dlab — derivatives-lab: vectorized option pricing, Greeks, P-vs-Q measures,
and stat-arb hedge-ratio estimation. Python >= 3.11; numpy + scipy core
(optional extras are imported lazily — see dlab._util.compat).

Greeks contract: raw calculus (theta = dV/dt), OPT-IN via greeks=True on
every pricer — PricingResult.greeks is None otherwise (fast path).
Plan of record: IMPLEMENTATION_PLAN.md; conventions: docs/conventions.md.
"""
from . import data, diagnostics, greeks, measures, models, statarb
from ._version import __version__
from .api import price
from .core import GreekVector, Market, Option, Position, PricingResult
from .core.market import scenario_grid
from .vol.implied import implied_vol

__all__ = [
    "price", "implied_vol", "models", "statarb", "diagnostics", "measures", "greeks", "data",
    "Option", "Position", "Market", "GreekVector", "PricingResult",
    "scenario_grid", "__version__",
]
