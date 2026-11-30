"""dlab — derivatives-lab: vectorized option pricing, Greeks, P-vs-Q measures,
and stat-arb hedge-ratio estimation. Python >= 3.11; numpy + scipy core
(optional extras are imported lazily — see dlab._util.compat).

Greeks contract: raw calculus (theta = dV/dt), OPT-IN via greeks=True on
every pricer — PricingResult.greeks is None otherwise (fast path).
Plan of record: IMPLEMENTATION_PLAN.md; conventions: docs/conventions.md.

Phase 3 subpackages: ``dlab.exposure`` (book exposure, translation, scenarios, parity quality) and
``dlab.attribution`` (Taylor / revaluation P&L attribution). Phase 4 subpackage:
``dlab.structures`` (defined-outcome buffer / cap structures: plug solve, marks, sensitivities,
scenario grids). Phase 5 subpackages: ``dlab.varswaps`` (variance-swap contract math, fair strike,
mark-to-market, hedging studies, jump bias) and ``dlab.structural`` (Black-Scholes 1973 corporate
liabilities and warrants); Phase 5 also adds ``dlab.models.paths`` / ``perpetuals`` / ``barriers`` /
``exercise`` and the ``dlab.diagnostics`` bounds battery. Phase 6 subpackages (P-measure
volatility): ``dlab.econometrics`` (OLS / HAC, covariance, unit-root and residual tests, GARCH spec
search), ``dlab.distributions`` (innovation laws and the terminal-law pricer), ``dlab.volforecast``
(GARCH / EWMA forecasting, evaluation, the forecast bridge and the VRP) and ``dlab.roughvol``
(RFSV simulation, estimation and forecasting); Phase 6 also adds ``dlab.greeks.surfaces`` /
``shadow`` and ``dlab.structures.ladder``. Phase 7 subpackages (Q calibration and rates):
``dlab.calibration`` (the least-squares calibration harness and the Heston / Merton / SABR fits) and
``dlab.rates`` (box-spread implied financing rates); Phase 7 also adds ``dlab.vol.surface`` /
``dlab.vol.sabr``, ``dlab.attribution.recalibration`` and ``dlab.varswaps.convexity``. Phase 8
subpackages (reference replications and research labs): ``dlab.meanvar`` (Markowitz 1952 mean-variance)
and ``dlab.bachelier`` (the Bachelier 1900 research lab; its pricing kernel is ``dlab.models.bachelier``).
Only the subpackages are exported here, never the ``exposure()`` function.
``dlab.viz`` (figures; the optional [plot] extra) is never imported by this module.
"""
from . import data, diagnostics, greeks, measures, models, statarb
from ._version import __version__
from .api import price
from .core import GreekVector, Market, Option, Position, PricingResult
from .core.market import scenario_grid
from .vol.implied import implied_vol
from . import exposure, attribution  # noqa: E402,I001  (after the core facade; scenarios -> taylor)
from . import structures  # noqa: E402,I001  (after exposure and attribution; Phase 4 §13.1)
from . import varswaps, structural  # noqa: E402,I001  (after structures; Phase 5 §11)
from . import econometrics, distributions, volforecast, roughvol  # noqa: E402,I001  (Phase 6 §12)
from . import calibration, rates  # noqa: E402,I001  (Phase 7 §12: after the Phase 6 packages)
from . import meanvar, bachelier  # noqa: E402,I001  (Phase 8 §12.1: after calibration, rates)

__all__ = [
    "price", "implied_vol", "models", "statarb", "diagnostics", "measures", "greeks", "data",
    "exposure", "attribution", "structures", "varswaps", "structural",
    "econometrics", "distributions", "volforecast", "roughvol",
    "calibration", "rates",
    "meanvar", "bachelier",
    "Option", "Position", "Market", "GreekVector", "PricingResult",
    "scenario_grid", "__version__",
]
