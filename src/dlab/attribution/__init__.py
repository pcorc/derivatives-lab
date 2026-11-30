"""dlab.attribution — P&L attribution engine (IMPLEMENTATION_PLAN.md §2.2, §3, §4 Phase 3).

Explains the change in value of a book between two market snapshots (t0 -> t1) by a Taylor expansion
in raw Greeks (with an explicit residual) and by residual-free revaluation methods (step-wise,
Shapley, full revaluation), plus the intra-period event and cash buckets that close the NAV
identity. Every row carries a measure label, a role, a component name and a uint32 flag mask.

Submodules (Phase 3 interface contract; import order fixed so no module imports another at module
level except through ``_schema``):

_schema      — shared constants: ROLES, COMPONENTS, FLAGS (+ flag_bit / flags_of / has_flag /
               flag_names), FACTORS, FACTOR_COMPONENT, TAYLOR_LEVELS, GREEK_EVAL (§9.1). Imports
               only numpy; the B5/B6 cycle breaker.
taylor       — the single Taylor engine: taylor_terms (Levels A, B, B+ at t0 Greeks; exclusive
               "avg" mode), bsm_theta_tt, truncation labels (§6; catalog GP.C07, GV.C07).
variance     — gamma–theta decomposition and the point-in-time hedged-P&L ledger (§8; GP.C11).
infographic  — the SPEC_GREEK_PNL §4 infographic fixture, its reproduction and the A11 parameter
               inference diagnostic (§9.6, §10; GP.C15).
states       — factor states at t0 / t1 per held position, self-consistent IV (§7; GP.C08).
revaluation  — full revaluation, step-wise and Shapley attribution over the generic subset cores
               (§7; GP.C09, GP.C10).
result       — AttributionConfig, AttributionResult (long format), Pivot (§9.1; GP.C14).
events       — new / closed / intraperiod / fees / expiry buckets and cash lines (§9.4; GP.C16).
report       — ``attribute`` orchestration, edge-case routing and explain diagnostics (§9.2–9.5;
               GP.C17).
recalibration — Phase 7: the two-bucket market / calibration decomposition of a Heston book's value
               change (market-first, calibration-first, Shapley; Phase 7 contract §7; GP.C20). It
               imports ``dlab.models.heston`` only inside functions and never ``dlab.structures``.

Conventions: raw Greeks per unit of underlying (dlab.core.result.GREEK_UNITS); every P&L component
is currency for the whole position (N = n·M applied); Δt in ACT/365F calendar years; display scaling
only through dlab.greeks.units (docs/conventions.md §2, §4, §7).

Sources: Phase 3 interface contract §6–§10, §12.1; IMPLEMENTATION_PLAN.md §3 cards attribution.*;
SPEC_GREEK_PNL_ATTRIBUTION §1.2–§3.11, §5.2, §6; specs/COMPONENT_CATALOG.md GP.C07–GP.C17, GV.C07;
ERRATA GP-03, GP-04, GP-08, GP-11, GP-16, GP-19, GP-24, GP-25, GP-26, GP-27, HP-28.

Exports: the frozen public names of contract §6–§10 plus the shared ``_schema`` constants. The
import order below is binding: ``taylor`` loads before ``states`` because
``dlab.exposure.scenarios`` imports ``dlab.attribution.taylor`` while ``states`` / ``revaluation`` /
``events`` / ``report`` import ``dlab.exposure.book`` / ``dlab.exposure.pricing``, so either package
can be imported first.
"""
from ._schema import (
    COMPONENT_ROLE,
    COMPONENTS,
    FACTOR_COMPONENT,
    FACTORS,
    FLAGS,
    GREEK_EVAL,
    ROLES,
    TAYLOR_LEVELS,
    flag_bit,
    flag_names,
    flags_of,
    has_flag,
)
from .taylor import DELTA_CONVEXITY_LABEL, TRUNCATION, TaylorTerms, bsm_theta_tt, taylor_terms
from .variance import GAMMA_THETA_LABEL, GammaTheta, LedgerResult, gamma_theta, hedged_pnl_ledger
from .infographic import (
    INFERRED_SIGMA,
    INFERRED_TAU,
    INFOGRAPHIC_F1,
    InfographicRow,
    InfographicTable,
    ParameterInference,
    TaylorAccuracyTable,
    infer_bs_parameters,
    reproduce_infographic,
    taylor_accuracy_table,
)
from .states import FactorStates, factor_states, self_consistent_iv
from .revaluation import (
    MAX_CORE_FACTORS,
    RevalResult,
    full_revaluation,
    shapley_attribution,
    shapley_core,
    stepwise_attribution,
    stepwise_core,
)
from .result import AttributionConfig, AttributionResult, Pivot
from .events import (
    CASH_COMPONENTS,
    EVENT_COMPONENTS,
    TRADE_COMPONENTS,
    PositionSplit,
    check_contract_identity,
    event_values,
    financing,
    option_payoff,
    roll_book,
    settlement_prices,
    split_positions,
)
from .report import (
    PROVISIONAL_LABEL,
    ExplainDiagnostics,
    ExplainThresholds,
    attribute,
    explain_diagnostics,
)
from .recalibration import (  # noqa: E402,I001  (Phase 7 §12: imported last)
    MarketState,
    RecalibrationResult,
    RecalPositions,
    recalibration_decomposition,
)
from .panel import AttributionPanel, PairSet, build_pairs  # noqa: E402,I001  (Phase 8 §12.1: after recalibration)
from .identification import (  # noqa: E402,I001
    MULTIPLE_TESTING,
    IdentificationReport,
    adjust_pvalues,
    bonferroni_power,
    identify,
)
from .synthetic import (  # noqa: E402,I001
    planted_exposure_panel,
    simulate_bs_world,
    simulate_heston_world,
    simulate_linear_spot_vol_world,
)

__all__ = [
    # _schema (§9.1)
    "TAYLOR_LEVELS", "GREEK_EVAL", "FACTORS", "FACTOR_COMPONENT", "ROLES", "COMPONENTS",
    "COMPONENT_ROLE", "FLAGS", "flag_bit", "flags_of", "has_flag", "flag_names",
    # taylor (§6)
    "taylor_terms", "bsm_theta_tt", "TaylorTerms", "TRUNCATION", "DELTA_CONVEXITY_LABEL",
    # variance (§8)
    "gamma_theta", "GammaTheta", "hedged_pnl_ledger", "LedgerResult", "GAMMA_THETA_LABEL",
    # infographic and A11 (§9.6, §10)
    "INFOGRAPHIC_F1", "INFERRED_SIGMA", "INFERRED_TAU", "reproduce_infographic", "InfographicRow",
    "InfographicTable", "taylor_accuracy_table", "TaylorAccuracyTable", "infer_bs_parameters",
    "ParameterInference",
    # states and revaluation (§7)
    "FactorStates", "factor_states", "self_consistent_iv", "shapley_core", "stepwise_core",
    "full_revaluation", "stepwise_attribution", "shapley_attribution", "RevalResult",
    "MAX_CORE_FACTORS",
    # result (§9.1)
    "AttributionConfig", "AttributionResult", "Pivot",
    # events and cash (§9.4)
    "split_positions", "PositionSplit", "check_contract_identity", "roll_book", "event_values",
    "settlement_prices", "option_payoff", "financing", "EVENT_COMPONENTS", "TRADE_COMPONENTS",
    "CASH_COMPONENTS",
    # report (§9.2, §9.5)
    "attribute", "ExplainThresholds", "ExplainDiagnostics", "explain_diagnostics",
    "PROVISIONAL_LABEL",
    # recalibration (Phase 7 contract §7, §12)
    "recalibration_decomposition", "RecalibrationResult", "MarketState", "RecalPositions",
    # Track A identification lab (Phase 8 contract §7, §12.1)
    "AttributionPanel", "PairSet", "build_pairs", "IdentificationReport", "identify", "adjust_pvalues",
    "bonferroni_power", "MULTIPLE_TESTING", "simulate_bs_world", "simulate_linear_spot_vol_world",
    "simulate_heston_world", "planted_exposure_panel",
]
