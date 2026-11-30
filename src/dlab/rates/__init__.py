"""dlab.rates — option-implied financing rates from box spreads (Phase 7).

Phase 7 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 7; Phase 7 interface contract §8). Created empty
at gate G0; builder B7 landed the submodule and the lead added the imports and exports at gate G10.

Submodules (contract BX):
    box_spreads — box payoff and rate kernels, quote assembly from option legs, quality control, the
                  source waterfall, box curves (consumed as ``dlab.core.curves.DiscountCurve``) and the
                  deviation from a reference curve.

Units: rates decimal per year, continuously compounded ACT/365F; time between the caller's premium and
payoff settlement instants; display conventions only through ``dlab.core.curves``. Box quotes and the
rates derived from them carry the measure label "traded"; interpolated curve values "Q-model-free".

Sources: SPEC_heston_pq_box_rates §3.8, §5, §6 A5–A6; specs/COMPONENT_CATALOG.md HP.C14; ERRATA HP-10,
HP-29.
"""

from . import box_spreads  # noqa: I001
from .box_spreads import (
    BoxConfig,
    BoxCurves,
    BoxQuote,
    BoxRatePoint,
    DeviationReport,
    box_curves,
    box_package_from_legs,
    box_payoff,
    box_quotes_from_records,
    box_rate,
    box_rate_points,
    boxes_from_snapshot,
    theo_deviation,
)

__all__ = [
    "BoxQuote", "BoxConfig", "BoxRatePoint", "BoxCurves", "DeviationReport",
    "box_payoff", "box_rate", "box_package_from_legs", "box_quotes_from_records",
    "boxes_from_snapshot", "box_rate_points", "box_curves", "theo_deviation",
]
