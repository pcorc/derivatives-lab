"""dlab.structures — defined-outcome (buffer / cap) structures engine (IMPLEMENTATION_PLAN.md §2.2,
§2.4, §3 cards ``structures.*``, §4 Phase 4).

Solves, marks and stresses the four-leg FLEX package of a buffer ETF: a deep in-the-money call
(K_d), a long put at the buffer start (K_a), a short put at the buffer end (K_b) and a short call
at the cap (K_c, the "plug" solved so that the package costs the budget m x reference). Strikes
come off the strike-setting level L and caps are reported against L (primary) and the reference
(owner decision D6); the cash sleeve accrues at the sleeve rate (D7). Every number carries a
measure label (the pricer's Q label, "Q-model-free" for contractual payoffs, "traded" for cash)
and a unit.

Submodules (Phase 4 interface contract §13.1; imported here in this order, which
``tests/infra/test_p4_imports.py`` pins):

_schema      — shared constants, unit texts and the typed exceptions (StructureError,
               PlugExistenceError, DeepLegError, MarksArbitrageError, ClockError) (§1.1).
definitions  — Leg, BufferCapTerms, SetStructure, Clock, result dataclasses, sleeve_value,
               structure_instant (§2; DO.C01).
marks        — VolMarks, FlatVol, LogMoneynessSkew, PerLegMarks, ShiftedMarks (§4; DO.C02).
pricing      — PackagePricer adapters (BS marks, lattice, PDE, Merton, Heston), deep-leg check,
               implied smiles, variance_matched_sigma (§5; DO.C04-DO.C06).
ladder       — QuoteLadder, LadderPricer, LadderArbitrageError (Phase 6 contract §1.2, §10; DO.C03,
               DO.C07, DO.C14; a stub until Phase 6 gate G9).
bridge      — a structure as a four-row dlab.exposure Book; price_structure (§3; DO.C10, DO.C12).
fixtures     — Ticket A / B, the shared mock, F1 / F2 / F5 inputs and pricer builders (§3.2).
roll         — solve_plug (§6; DO.C08).
mark         — mark_structure, payoff_profile, mark_curve (§7; DO.C09, DO.C13).
sensitivity  — cap_curve, leg_bump_jacobian, compare_engines, method_check (§8; DO.C11).
scenarios    — structure_scenario_grid (§9; DO.C12).

Exports (contract §13.1 "Public exports"): the typed exceptions of ``_schema`` and every public
name of the other submodules. The shared constants (CONTRACT_MULTIPLIER, BP, DEFAULT_BRACKET, ...)
stay in ``dlab.structures._schema``. No name is re-exported under the name of a submodule
(``mark`` / ``marks`` / ``roll`` / ``pricing`` / ... stay modules).

Dependencies: ``structures`` imports ``dlab.exposure`` (book, pricing, aggregation, scenarios) and
``dlab.attribution.events``; neither of those imports ``structures``. ``dlab.viz.structures``
imports ``structures``; nothing here imports ``dlab.viz``, matplotlib or pandas.

Conventions: numpy + scipy only (owner decision D2; no pandas, no matplotlib, no RNG: S12); display
scaling only through dlab.greeks.units / dlab.exposure.aggregate (no /365, *0.01 here); Greeks
opt-in (greeks=False); per-share values in currency per share, caps decimal, T in ACT/365F years.

Sources: Phase 4 interface contract §0-§13; IMPLEMENTATION_PLAN.md §2.2, §2.4, §3, §4 Phase 4,
owner decisions D2, D6, D7; SPEC_DEFINED_OUTCOME_STRUCTURES; specs/COMPONENT_CATALOG.md
DO.C01-DO.C18 (DO.C03, DO.C07, DO.C14, DO.C17, DO.C19 deferred); ERRATA DO-01 to DO-27.
The build contract is archived as docs/contracts/phase4_contract.md.
"""
from ._schema import (
    ClockError,
    DeepLegError,
    MarksArbitrageError,
    PlugExistenceError,
    StructureError,
)
from .definitions import (
    BufferCapTerms,
    Clock,
    Leg,
    LegRow,
    MarkResult,
    RollResult,
    SetStructure,
    sleeve_value,
    structure_instant,
)
from .marks import (
    CalibratedSurfaceAdapter,
    FlatVol,
    LogMoneynessSkew,
    PerLegMarks,
    ShiftedMarks,
    VolMarks,
)
from .pricing import (
    BSMarksPricer,
    DeepLegCheck,
    FDMPricer,
    HestonPricer,
    LatticePricer,
    MertonPricer,
    PackagePricer,
    SmileResult,
    deep_leg_check,
    implied_smile,
    variance_matched_sigma,
)
from .ladder import LadderArbitrageError, LadderPricer, QuoteLadder
from .bridge import (
    StructurePricing,
    price_structure,
    structure_book,
    structure_policy,
    structure_snapshot,
)
from .fixtures import (
    F1_PARAMS,
    F2_PARAMS,
    F5_MARK,
    MOCK_MARKET,
    TICKET_A,
    TICKET_B,
    f5_pricer,
    f5_skew,
    mock_pricers,
    mock_skew,
    ticket_a_terms,
    ticket_b_d6_pricer,
    ticket_b_structure,
    ticket_b_terms,
)
from .roll import solve_plug
from .mark import MarkCurve, PayoffProfile, mark_curve, mark_structure, payoff_profile
from .sensitivity import (
    CapCurve,
    EngineRow,
    EngineTable,
    LegJacobian,
    MethodCheck,
    cap_curve,
    compare_engines,
    leg_bump_jacobian,
    method_check,
)
from .scenarios import StructureGrid, structure_scenario_grid

__all__ = [
    # _schema (§1.1): the typed exceptions (constants stay in dlab.structures._schema)
    "StructureError", "PlugExistenceError", "DeepLegError", "MarksArbitrageError", "ClockError",
    # definitions (§2)
    "Leg", "BufferCapTerms", "SetStructure", "Clock", "LegRow", "RollResult", "MarkResult",
    "sleeve_value", "structure_instant",
    # marks (§4)
    "VolMarks", "FlatVol", "LogMoneynessSkew", "PerLegMarks", "ShiftedMarks",
    "CalibratedSurfaceAdapter",
    # pricing (§5)
    "PackagePricer", "BSMarksPricer", "LatticePricer", "FDMPricer", "MertonPricer", "HestonPricer",
    "DeepLegCheck", "deep_leg_check", "SmileResult", "implied_smile", "variance_matched_sigma",
    # ladder (Phase 6 contract §1.2, §10.1; G0 stub, B9 at G9)
    "QuoteLadder", "LadderPricer", "LadderArbitrageError",
    # bridge (§3.1)
    "structure_book", "structure_policy", "structure_snapshot", "price_structure",
    "StructurePricing",
    # fixtures (§3.2)
    "TICKET_A", "TICKET_B", "MOCK_MARKET", "F5_MARK", "F1_PARAMS", "F2_PARAMS", "ticket_a_terms",
    "ticket_b_structure", "ticket_b_terms", "mock_skew", "f5_skew", "mock_pricers", "f5_pricer",
    "ticket_b_d6_pricer",
    # roll (§6)
    "solve_plug",
    # mark (§7)
    "mark_structure", "payoff_profile", "mark_curve", "PayoffProfile", "MarkCurve",
    # sensitivity (§8)
    "cap_curve", "leg_bump_jacobian", "compare_engines", "method_check", "CapCurve", "LegJacobian",
    "EngineRow", "EngineTable", "MethodCheck",
    # scenarios (§9)
    "structure_scenario_grid", "StructureGrid",
]
