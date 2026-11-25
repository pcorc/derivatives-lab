"""dlab.structural — Black-Scholes (1973) corporate liabilities: structural debt/equity and warrants.

Phase 5 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 5 bullet 7; Phase 5 interface contract §9,
decision C1). A reference implementation of the paper's results with firm value V and asset volatility
σ_V as inputs; the (E, σ_E) → (V, σ_V) inversion is out of scope (Merton 1974).

Submodules (imported here in this order; contract §11):
    bs1973    — ``structural_value`` (equity, debt, default discount, credit spread; C2–C4),
                ``StructuralResult`` and ``CompoundOptionError`` (coupon bonds refused).
    warrants  — ``warrant_price`` (general dilution [X]), ``warrant_price_doubling`` and
                ``warrant_price_from_equity`` ([R-exact]; C5), ``WarrantResult``. Distinct from the
                Merton (1973) perpetual callable warrant in ``dlab.models.perpetuals``.

Exports (contract §11, gate G10): ``structural_value, StructuralResult, CompoundOptionError,
warrant_price, warrant_price_doubling, warrant_price_from_equity, WarrantResult``. No name exported
here shadows a submodule. This package imports no ``dlab.varswaps``.

Sources: SPEC_black_scholes_1973.md + SPEC_black_scholes_1973_v2.md (one merged requirement set, D8);
specs/COMPONENT_CATALOG.md BS.C10–BS.C12, BS.C16; ERRATA BS-01, BS-02, BS-06, BS-12, BS-13, BS-15,
BS-18, BS-22, BS-25.
"""
from .bs1973 import CompoundOptionError, StructuralResult, structural_value
from .warrants import (
    WarrantResult,
    warrant_price,
    warrant_price_doubling,
    warrant_price_from_equity,
)

__all__ = [
    "structural_value", "StructuralResult", "CompoundOptionError",
    "warrant_price", "warrant_price_doubling", "warrant_price_from_equity", "WarrantResult",
]
