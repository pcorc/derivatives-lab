"""dlab.meanvar — Markowitz (1952) mean-variance portfolio selection (Phase 8).

Phase 8 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 8, §7 "Markowitz solver"; Phase 8 interface
contract §4). Created empty at gate G0; builder B3 landed the submodules and the lead added the imports and
exports at gate G10 (contract §12.1). The submodules are imported here (never listed in ``__all__``).

Submodules (contract MV1):
    types       — ``MeanVarInputs`` (numpy arrays plus an ``assets`` tuple), result types, ``STATUSES``.
    estimators  — moments from a (T, N) panel of simple or log returns; explicit ``annualize``.
    portfolio   — ``portfolio_stats``, ``segment_variance``, diversification analytics.
    solvers     — normalized SLSQP + active-set polish + KKT residuals; the exact parametric active-set
                  enumeration (N ≤ 12); an optional cvxpy backend through ``require_extra("opt")``.
    frontier    — GMV and the efficient frontier with exact corner localization; the analytic endpoint.
    analytic    — the unconstrained (long / short) frontier by Cholesky solves (a post-1952 extension).
    geometry    — the two- and three-asset geometry of the 1952 paper (footnote 8, critical lines).

Units: μ and E decimal per input period, V decimal² per period, weights fractions; no implicit
annualization. Every result carries "P" or the caller's "P-forecast:<model>" label; a Q label raises.

Sources: SPEC_markowitz_1952 Phases 1, 2, 4; specs/COMPONENT_CATALOG.md MK.C01–MK.C03, MK.C05–MK.C13,
MK.C15, MK.C16; ERRATA MK-01 … MK-25.
"""

from . import types, estimators, portfolio, solvers, frontier, analytic, geometry  # noqa: I001  (MV1 order)
from .types import (
    STATUSES,
    AnalyticFrontier,
    FrontierPoint,
    FrontierResult,
    GeometryResult,
    MeanVarInputs,
    PortfolioStats,
    TwoAssetResult,
)
from .estimators import annualize
from .portfolio import portfolio_stats, segment_variance
from .solvers import exact_frontier, kkt_residuals, solve_target
from .frontier import efficient_frontier, gmv
from .analytic import two_asset, unconstrained_frontier
from .geometry import three_asset

__all__ = [
    "MeanVarInputs", "PortfolioStats", "FrontierPoint", "FrontierResult", "AnalyticFrontier",
    "TwoAssetResult", "GeometryResult", "STATUSES", "annualize", "portfolio_stats", "segment_variance",
    "solve_target", "kkt_residuals", "exact_frontier", "gmv", "efficient_frontier", "unconstrained_frontier",
    "two_asset", "three_asset",
]
