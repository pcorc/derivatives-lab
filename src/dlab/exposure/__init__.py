"""dlab.exposure — book-level exposure: aggregation, translation, scenarios, parity quality
(IMPLEMENTATION_PLAN.md §2.2, §3, §4 Phase 3).

Turns a columnar book of option and equity positions plus one market snapshot into raw-Greek and
display-unit exposures grouped by position, underlying, structure and fund; translates them into
delta notional, elasticity and beta-adjusted views; revalues the book on spot × vol scenario grids
with the Taylor surface alongside; and checks put-call parity quality of a chain.

Submodules (Phase 3 interface contract; import order book, pricing, aggregation, translate, quality,
then scenarios last):

book         — Book: the columnar, validated position table built once (§1.6; GP.C04, GP.C05).
pricing      — the single book revaluation adapter: PricerSpec, PricingPolicy, BookPrices,
               resolve_book_seed, price_positions, snapshot_states, price_snapshot (§1.7). Never
               imports dlab.attribution.
aggregation  — aggregate / exposure, GroupTable, Exposure: net and gross Σ N·Greek per group,
               display views via dlab.greeks.units (§2; GP.C06, BS.C14, MS.C34).
translate    — delta notional, elasticity Ω, beta-adjusted notional, Translation (§4; BS.C13,
               BS.C16). The function ``translate`` is not re-exported here (it would shadow the
               submodule).
quality      — put-call parity quality of an option chain (§5; BS.C15, ME.C12 parity only).
scenarios    — revalue_scenarios / revalue_grid with the Taylor error surface (§3; GP.C13,
               MS.C34, HP.C15 mechanism).

Conventions: N = n·M signed units of the underlying; raw Greeks per unit of underlying; display
scaling only through dlab.greeks.units; every result carries a measure label (model values the
pricer's Q label, equity and marks "traded", beta outputs the BookRow P label; P and Q never summed).

Sources: Phase 3 interface contract §1.6–§5, §12.1; IMPLEMENTATION_PLAN.md §3 cards exposure.*;
SPEC_GREEK_PNL_ATTRIBUTION §3.9–§3.11; SPEC_black_scholes_1973 §3.4, §3.6, §6.4;
SPEC_DERIVATIVES_LAB §3.12; specs/COMPONENT_CATALOG.md GP.C04–GP.C06, GP.C13, BS.C13–BS.C16, MS.C34;
ERRATA BS-08, BS-17, MS-11, GP-09, GP-12, GP-16, GP-24, GP-27, DO-17, DO-22, HP-28.

Exports: the frozen public names of contract §1.6–§5 (plus a few named constants). The function
``translate.translate`` is reached as ``dlab.exposure.translate.translate``; ``exposure`` is the
aggregation entry point (``dlab.exposure.exposure(book, snapshot)``; the top-level ``dlab`` facade
exports only this subpackage, never the function). ``scenarios`` is imported last because it imports
``dlab.attribution.taylor`` at module level (the single Taylor engine; exposure never duplicates
Taylor terms).
"""
from .book import NO_FUND, UNSTRUCTURED, Book
from .pricing import (
    RESERVED_PARAMS,
    VOL_BASES_BUILTIN,
    BookPrices,
    PricerSpec,
    PricingPolicy,
    price_positions,
    price_snapshot,
    resolve_book_seed,
    snapshot_states,
)
from .aggregation import (
    CROSS_UNDERLYING_KEYS,
    CROSS_UNDERLYING_RAW,
    DEFAULT_LEVELS,
    Exposure,
    GroupTable,
    aggregate,
    exposure,
)
from .translate import Translation, delta_notional, elasticity, translate_priced
from .quality import QUALITY_STATUS, ParityQuality, parity_quality
from .scenarios import (
    DEFAULT_SPOT_SHOCKS,
    DEFAULT_VOL_SHOCKS,
    GridResult,
    ScenarioResult,
    revalue_grid,
    revalue_scenarios,
)
from .p_scenarios import (  # noqa: E402,I001  (Phase 8 §12.1: after scenarios)
    DRIFT_CONVENTIONS,
    PShockSample,
    VaRResult,
    shocks_from_garch,
    shocks_from_heston,
    shocks_from_rfsv,
    var_es,
    var_report,
)

__all__ = [
    # book (§1.6)
    "Book", "UNSTRUCTURED", "NO_FUND",
    # pricing (§1.7)
    "PricerSpec", "PricingPolicy", "BookPrices", "resolve_book_seed", "price_positions",
    "snapshot_states", "price_snapshot", "VOL_BASES_BUILTIN", "RESERVED_PARAMS",
    # aggregation (§2)
    "aggregate", "exposure", "GroupTable", "Exposure", "DEFAULT_LEVELS", "CROSS_UNDERLYING_KEYS",
    "CROSS_UNDERLYING_RAW",
    # translate (§4; the function ``translate`` stays in its submodule)
    "delta_notional", "elasticity", "translate_priced", "Translation",
    # quality (§5)
    "parity_quality", "ParityQuality", "QUALITY_STATUS",
    # scenarios (§3)
    "revalue_scenarios", "revalue_grid", "ScenarioResult", "GridResult", "DEFAULT_SPOT_SHOCKS",
    "DEFAULT_VOL_SHOCKS",
    # p_scenarios (Phase 8 contract §10, §12.1: the HP.C15 P-scenario VaR)
    "PShockSample", "shocks_from_garch", "shocks_from_rfsv", "shocks_from_heston", "var_es", "VaRResult",
    "var_report", "DRIFT_CONVENTIONS",
]
