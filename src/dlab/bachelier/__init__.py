"""dlab.bachelier — the Bachelier (1900) research lab (Phase 8).

Phase 8 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 8; Phase 8 interface contract §3). Created empty at
gate G0; builder B2 landed the submodules and the lead added the imports and exports at gate G10 (contract
§12.1); the submodules are imported here and never listed in ``__all__``. The function
``first_passage.first_passage`` stays namespaced: §12.1 lists it, but exporting it would rebind the package
attribute ``dlab.bachelier.first_passage`` from the submodule to the function (§11: no package re-exports a
function under one of its own submodule names). The pricing kernel itself lives
in ``dlab.models.bachelier`` (builder B1); this package is the paper's research layer built on it.

Submodules (contract §3.1):
    primes         — option premia ("primes") and the h(m) inversion; calls-of-more.
    first_passage  — first-passage (touch) probabilities, densities and the absorbed density.
    strategies     — the take-profit strategy (closed, printed and quadrature forms).
    estimation     — σ_N / k estimators from data ≤ origin (named ``estimation``, not ``calibration``).
    carry          — carry per day, the true price and the drift-carrying probabilities ("P").
    bridge         — the normal ↔ lognormal volatility bridge.
    replication    — ``reproduce_1900()``: the paper's tables, every value tagged "calculated".

Units: σ_N in price units per √year (ACT/365F); the paper's units (calendar days, the 365/307 trading-day
factor, centimes) only in ``carry``, ``estimation`` and ``replication``, through named converters.

Sources: SPEC_bachelier_1900 (all); specs/COMPONENT_CATALOG.md BA.C01–BA.C19; ERRATA BA-01 … BA-28.
"""

from . import primes, first_passage, strategies, estimation, carry, bridge, replication  # noqa: I001
from .primes import (
    AtmResult,
    CallOfMoreResult,
    PrimeQuote,
    atm_quantities,
    call_of_more,
    prime,
    prime_series,
    prime_value,
)
from .first_passage import (
    FirstPassageResult,
    absorbed_density,
    fp_cdf,
    fp_density,
    fp_mean,
    fp_median,
    fp_mode,
    no_touch_mass,
    relative_median,
    touch_prob,
    truncated_mean,
)
from .strategies import TakeProfitResult, take_profit
from .estimation import k_from_sigma_n, k_hat, normality_ratio, sigma_n_from_k, sigma_n_hat
from .carry import buyer_advantage, carry_per_day, directional_probability, true_price
from .bridge import lognormal_from_normal, normal_from_lognormal
from .replication import hedging_illustration, reproduce_1900

__all__ = [
    "AtmResult", "atm_quantities", "prime_value", "PrimeQuote", "prime", "prime_series",
    "CallOfMoreResult", "call_of_more", "touch_prob", "fp_density", "fp_cdf", "fp_mode", "fp_median",
    "fp_mean", "truncated_mean", "relative_median", "absorbed_density", "no_touch_mass",
    "FirstPassageResult", "TakeProfitResult", "take_profit", "sigma_n_hat", "k_hat",
    "normality_ratio", "sigma_n_from_k", "k_from_sigma_n", "carry_per_day", "true_price",
    "directional_probability", "buyer_advantage", "normal_from_lognormal", "lognormal_from_normal",
    "reproduce_1900", "hedging_illustration",
]
