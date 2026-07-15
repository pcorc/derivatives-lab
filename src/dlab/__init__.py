"""dlab — derivatives-lab: vectorized option pricing, Greeks, and stat-arb
hedge-ratio estimation. Python >= 3.11; numpy + scipy only.

Greeks contract: raw calculus (theta = dV/dt), OPT-IN via greeks=True on
every pricer — PricingResult.greeks is None otherwise (fast path).
"""
from . import diagnostics, models, statarb
from .api import price
from .core import GreekVector, Market, Option, Position, PricingResult
from .vol.implied import implied_vol

__version__ = "0.1.0"
__all__ = [
    "price", "implied_vol", "models", "statarb", "diagnostics",
    "Option", "Position", "Market", "GreekVector", "PricingResult",
    "__version__",
]
