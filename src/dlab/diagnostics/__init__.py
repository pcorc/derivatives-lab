"""dlab.diagnostics — no-arbitrage diagnostics (Merton 1973, Part I).

Phase 5 turns the former single module ``dlab/diagnostics.py`` into this package (Phase 5 interface
contract §1.1, decision M10). The legacy European strike-ladder check moved verbatim to
``dlab.diagnostics.rational_bounds`` and stays importable from here under its original dotted name
``dlab.diagnostics.rational_bounds_report`` (its 11 check names are pinned by the Phase 1 tests).

Submodules
    rational_bounds — ``rational_bounds_report`` (Phase 1; frozen verbatim) and, below it, the
                      Phase 5 bounds battery (contract §8): ``check_chain`` (European, American,
                      normal-mode and Monte Carlo chains), ``check_snapshot`` (an
                      ``OptionChainSnapshot`` in market mode), ``check_model`` (comparative statics
                      of a pricer on a grid), ``check_portfolio`` (B15, Theorem 7), the report and
                      policy types ``BoundsReport``, ``Finding``, ``TolerancePolicy`` and the check
                      registry ``CHECK_IDS`` (check id -> theorem / equation reference).

Exports (contract §11, gate G10): ``rational_bounds_report, check_chain, check_snapshot,
check_model, check_portfolio, BoundsReport, Finding, TolerancePolicy, CHECK_IDS``. The module
constants ``SEVERITIES``, ``MODEL_FAMILIES``, ``POLICY_MODES`` and ``FINDING_UNITS`` stay one level
down in ``dlab.diagnostics.rational_bounds``.

Import rule: this package is imported by ``dlab/__init__`` before ``dlab.greeks`` and ``dlab.models``,
so nothing here imports ``dlab.models`` at module level (the battery imports the router and the
engines lazily, inside the functions that need them).

Sources: SPEC_MERTON_1973_RATIONAL_OPTION_PRICING §3.2, §6.2; IMPLEMENTATION_PLAN.md §2.2
(``diagnostics/`` package); Phase 5 interface contract §8, §11; ERRATA ME-09, ME-11, ME-14, ME-15,
ME-21.
"""
from .rational_bounds import (
    CHECK_IDS,
    BoundsReport,
    Finding,
    TolerancePolicy,
    check_chain,
    check_model,
    check_portfolio,
    check_snapshot,
    rational_bounds_report,
)

__all__ = [
    "rational_bounds_report", "check_chain", "check_snapshot", "check_model", "check_portfolio",
    "BoundsReport", "Finding", "TolerancePolicy", "CHECK_IDS",
]
