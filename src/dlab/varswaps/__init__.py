"""dlab.varswaps — variance-swap contract math, fair strike, mark-to-market and hedging studies.

Phase 5 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 5; Phase 5 interface contract §4–§5).

Submodules (imported here in this order; contract §11):
    conventions  — the only home of the vol-pt / var-pt unit factors (×1e4, ×100) and the session
                   count A = 252 (decision V8; enforced by a tokenize hygiene scan);
                   ``VarSwapTerms`` and ``expected_observations``.
    notional     — vega / variance notional, payoff, convexity gap (pure kernels).
    realized     — realized variance from closes (log close-to-close, no mean, A/N_exp; V9).
    fair_strike  — fair strike from the single MFIV implementation in ``dlab.measures`` (V5, V10).
    mtm          — mid-life mark-to-market (realized leg "traded", remaining leg "Q-model-free"; V11).
    hedging_sim  — option-hedge and log-contract replication studies on the P3 hedged-P&L ledger
                   (V14), the exact and continuous expected accumulators, and the BS-73
                   discrete-hedge error study.
    jumps        — Merton jump bias of the model-free variance (V15).
    convexity    — Phase 7: volatility-swap convexity under the Heston (CIR) variance law (CIR Laplace
                   transform and moments, exact K_vol, Brockhaus-Long, the discrete-monitoring floor,
                   the capped variance expectation; Phase 7 contract §10).

Exports (Phase 5 contract §11, gate G10; Phase 7 contract §12 appends the convexity names): the public
functions and result types of the submodules above.
Module constants (``VAR_POINTS_PER_UNIT``, ``DIVISORS``, ``FAIR_STRIKE_FLAGS``, ``HEDGE_MODELS``, ...)
stay one level down. No name exported here shadows a submodule.

Units: contract quantities in vol pts / var pts inside this package (docs/conventions.md §10, contract
§0.5); display scaling only through ``dlab.greeks.units``. Variance-swap vega is not a BS σ-derivative
and never enters ``dlab.exposure`` in Phase 5 (L11, V12).

Import rule: this package imports neither ``dlab.exposure`` nor ``dlab.structures``; ``dlab.data``,
``dlab.attribution``, ``dlab.models.paths`` and ``dlab.models.merton`` are imported lazily inside the
functions that need them.

Sources: SPEC_variance_swaps; specs/COMPONENT_CATALOG.md VS.C01–VS.C10, VS.C12, VS.C16, VS.C17;
ERRATA VS-01 … VS-23.
"""
from .conventions import (
    VarSwapTerms,
    expected_observations,
    from_var_points,
    from_vol_points,
    to_var_points,
    to_vol_points,
)
from .notional import (
    linearization_gap,
    payoff,
    tangent_payoff,
    variance_to_vega_notional,
    vega_to_variance_notional,
)
from .realized import RealizedVariance, realized_variance
from .fair_strike import (  # noqa: I001  (contract §11 order: conventions … fair_strike, mtm, …)
    FairStrike,
    fair_strike_from_chain,
    fair_strike_from_mfiv,
    fair_strike_from_prices,
)
from .mtm import VarSwapMark, mark_variance_swap
from .hedging_sim import (
    AccumulatorExpectation,
    HedgeErrorStudy,
    HedgeSimResult,
    LogContractReplication,
    continuous_accumulator,
    expected_accumulator,
    hedge_error_study,
    log_contract_replication,
    option_hedge_sim,
)
from .jumps import JumpBias, jump_bias
from . import convexity  # noqa: E402,I001,F401  (Phase 7 §12: after jumps)
from .convexity import (  # noqa: E402,I001
    BrockhausLong,
    CappedVariance,
    IVMoments,
    VolSwapStrike,
    brockhaus_long,
    capped_variance_expectation,
    cir_laplace,
    discrete_monitoring_ratio,
    integrated_variance_moments,
    vol_swap_strike,
)

__all__ = [
    "VarSwapTerms", "to_var_points", "from_var_points", "to_vol_points", "from_vol_points",
    "expected_observations",
    "vega_to_variance_notional", "variance_to_vega_notional", "payoff", "tangent_payoff",
    "linearization_gap",
    "realized_variance", "RealizedVariance",
    "fair_strike_from_mfiv", "fair_strike_from_prices", "fair_strike_from_chain", "FairStrike",
    "mark_variance_swap", "VarSwapMark",
    "expected_accumulator", "continuous_accumulator", "AccumulatorExpectation",
    "option_hedge_sim", "HedgeSimResult", "hedge_error_study", "HedgeErrorStudy",
    "log_contract_replication", "LogContractReplication",
    "jump_bias", "JumpBias",
    "cir_laplace", "integrated_variance_moments", "IVMoments", "vol_swap_strike", "VolSwapStrike",
    "brockhaus_long", "BrockhausLong", "discrete_monitoring_ratio", "capped_variance_expectation",
    "CappedVariance",
]
