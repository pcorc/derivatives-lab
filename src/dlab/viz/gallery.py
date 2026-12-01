"""Dashboard charts added in M03 and M04 (prefix ``gl_`` / ``Gl``; one private module per chart in ``viz/_gallery``).

Every chart M02 deferred, plus one chart each for the two packages that had no dashboard panel
(``dlab.diagnostics``, ``dlab.structural``) and the book builder of the dashboard notebook. Each ``gl_*_data``
builder wraps library results in a frozen, labelled dataclass; each ``plot_gl_*`` draws it with matplotlib,
imported inside the function through ``require_extra``. The modules:

* ``american_engines``: American put across the American engines of ``dlab.models`` (M04 gallery chart ``american_engines``).
* ``book_builder``: Book builder: a hand-entered option book, its display Greeks and its P&L across spot (M03, Could tier).
* ``dm_matrix``: Diebold-Mariano matrix and QLIKE / MSE loss table (M03 gallery chart ``gl_dm_matrix``; Should tier item 4).
* ``dollar_greeks``: Dollar-Greek bars by underlying, structure and fund (M03 gallery chart ``gl_dollar_greeks``).
* ``eigenportfolios``: Eigenportfolio weights of a seeded synthetic factor panel (M03 gallery chart 14; prefix ``gl_`` / ``Gl``).
* ``fair_strike``: Fair variance strike against realised variance (M03 gallery chart ``fair_strike``; tab "variance").
* ``fdr_size``: False discovery rate and test-size panels (M03 gallery chart ``fdr_size``; prefix ``gl_`` / ``Gl``).
* ``garch_diagnostics``: GARCH fit diagnostics on a seeded simulated series (M03 gallery chart 16; prefix ``gl_`` / ``Gl``).
* ``heston_schemes``: Heston Monte Carlo bias by discretisation scheme, and the Bates smile (M04 gallery chart ``heston_schemes``).
* ``jump_bias``: Jump bias of the variance-swap replication under Merton jumps (M03 gallery chart ``jump_bias``).
* ``mincer_zarnowitz``: Mincer-Zarnowitz scatter of variance forecasts against realised variance (M03 gallery, id ``mincer_zarnowitz``).
* ``multistart``: Latin-hypercube multistart spread of a SABR smile calibration (M03 Should chart ``gl_multistart``; tab qcal).
* ``pnl_waterfalls``: P&L attribution waterfalls of one option move: Taylor, step-wise and Shapley side by side (M03 gallery).
* ``rational_bounds``: No-arbitrage bounds check of an option chain (M03 gallery chart ``rational_bounds``; tab "variance").
* ``rolling_losses``: Rolling-origin loss paths of volatility forecasters (M03 gallery chart ``rolling_losses``; prefix ``gl_`` / ``Gl``).
* ``sabr_risk``: SABR risk bars (M03 gallery chart ``sabr_risk``; tab "qcal").
* ``sabr_smile``: SABR smile from raw parameters (M03 gallery chart ``sabr_smile``; tab "qcal").
* ``spot_vol_pnl``: Spot x vol P&L grid of a book (M03 gallery chart ``spot_vol_pnl``; prefix ``gl_`` / ``Gl``).
* ``structural``: Structural credit spread and warrant value, Black-Scholes (1973) (M03 gallery chart ``structural``; tab "variance").
* ``surface_3d``: 3-D implied-vol surface (M03 chart 9; prefix ``gl_`` / ``Gl``).
* ``var_fan``: VaR fan with the P-scenario sample (M03 gallery chart ``var_fan``; dashboard tab "labs").
* ``vrp_history``: Variance risk premium history: model-free implied variance against the subsequently realized variance (M03.
* ``vs_mtm_path``: Variance-swap mark-to-market along one seeded price path (M03 chart ``vs_mtm_path``, tab "variance").

M04 added ``american_engines`` and ``heston_schemes`` for the new engines (LSM, PSOR, BJS 2002, QE, Bates).

Sources: docs/milestones/M03_visualization-complete/PLAN.md; docs/milestones/M04_engines/PLAN.md; each module's own Sources line.
"""
from __future__ import annotations

from dlab.viz._gallery.american_engines import (  # noqa: F401
    GlAmericanEnginesData, gl_american_engines_data, plot_gl_american_engines,
)
from dlab.viz._gallery.book_builder import (  # noqa: F401
    GlBookBuilderData, gl_book_builder_data, plot_gl_book_builder, GL_DEFAULT_LEGS,
)
from dlab.viz._gallery.dm_matrix import (  # noqa: F401
    GlDmMatrixData, gl_dm_matrix_data, plot_gl_dm_matrix,
)
from dlab.viz._gallery.dollar_greeks import (  # noqa: F401
    GlDollarGreeksData, gl_dollar_greeks_data, plot_gl_dollar_greeks,
)
from dlab.viz._gallery.eigenportfolios import (  # noqa: F401
    GlEigenportfoliosData, gl_eigenportfolios_data, plot_gl_eigenportfolios,
)
from dlab.viz._gallery.fair_strike import (  # noqa: F401
    GlFairStrikeData, gl_fair_strike_data, plot_gl_fair_strike,
)
from dlab.viz._gallery.fdr_size import (  # noqa: F401
    GlFdrSizeData, gl_fdr_size_data, plot_gl_fdr_size,
)
from dlab.viz._gallery.garch_diagnostics import (  # noqa: F401
    GlGarchDiagnosticsData, gl_garch_diagnostics_data, plot_gl_garch_diagnostics,
)
from dlab.viz._gallery.heston_schemes import (  # noqa: F401
    GlHestonSchemesData, gl_heston_schemes_data, plot_gl_heston_schemes,
)
from dlab.viz._gallery.jump_bias import (  # noqa: F401
    GlJumpBiasData, gl_jump_bias_data, plot_gl_jump_bias,
)
from dlab.viz._gallery.mincer_zarnowitz import (  # noqa: F401
    GlMincerZarnowitzData, gl_mincer_zarnowitz_data, plot_gl_mincer_zarnowitz,
)
from dlab.viz._gallery.multistart import (  # noqa: F401
    GlMultistartData, gl_multistart_data, plot_gl_multistart,
)
from dlab.viz._gallery.pnl_waterfalls import (  # noqa: F401
    GlPnlWaterfallsData, gl_pnl_waterfalls_data, plot_gl_pnl_waterfalls,
)
from dlab.viz._gallery.rational_bounds import (  # noqa: F401
    GlRationalBoundsData, gl_rational_bounds_data, plot_gl_rational_bounds,
)
from dlab.viz._gallery.rolling_losses import (  # noqa: F401
    GlRollingLossesData, gl_rolling_losses_data, plot_gl_rolling_losses,
)
from dlab.viz._gallery.sabr_risk import (  # noqa: F401
    GlSabrRiskData, gl_sabr_risk_data, plot_gl_sabr_risk,
)
from dlab.viz._gallery.sabr_smile import (  # noqa: F401
    GlSabrSmileData, gl_sabr_smile_data, plot_gl_sabr_smile,
)
from dlab.viz._gallery.spot_vol_pnl import (  # noqa: F401
    GlSpotVolPnlData, gl_spot_vol_pnl_data, plot_gl_spot_vol_pnl,
)
from dlab.viz._gallery.structural import (  # noqa: F401
    GlStructuralData, gl_structural_data, plot_gl_structural,
)
from dlab.viz._gallery.surface_3d import (  # noqa: F401
    GlSurface3dData, gl_surface_3d_data, plot_gl_surface_3d,
)
from dlab.viz._gallery.var_fan import (  # noqa: F401
    GlVarFanData, gl_var_fan_data, plot_gl_var_fan,
)
from dlab.viz._gallery.vrp_history import (  # noqa: F401
    GlVrpHistoryData, gl_vrp_history_data, plot_gl_vrp_history,
)
from dlab.viz._gallery.vs_mtm_path import (  # noqa: F401
    GlVsMtmPathData, gl_vs_mtm_path_data, plot_gl_vs_mtm_path,
)

__all__ = [
    "GlAmericanEnginesData", "gl_american_engines_data", "plot_gl_american_engines",
    "GlBookBuilderData", "gl_book_builder_data", "plot_gl_book_builder", "GL_DEFAULT_LEGS",
    "GlDmMatrixData", "gl_dm_matrix_data", "plot_gl_dm_matrix",
    "GlDollarGreeksData", "gl_dollar_greeks_data", "plot_gl_dollar_greeks",
    "GlEigenportfoliosData", "gl_eigenportfolios_data", "plot_gl_eigenportfolios",
    "GlFairStrikeData", "gl_fair_strike_data", "plot_gl_fair_strike",
    "GlFdrSizeData", "gl_fdr_size_data", "plot_gl_fdr_size",
    "GlGarchDiagnosticsData", "gl_garch_diagnostics_data", "plot_gl_garch_diagnostics",
    "GlHestonSchemesData", "gl_heston_schemes_data", "plot_gl_heston_schemes",
    "GlJumpBiasData", "gl_jump_bias_data", "plot_gl_jump_bias",
    "GlMincerZarnowitzData", "gl_mincer_zarnowitz_data", "plot_gl_mincer_zarnowitz",
    "GlMultistartData", "gl_multistart_data", "plot_gl_multistart",
    "GlPnlWaterfallsData", "gl_pnl_waterfalls_data", "plot_gl_pnl_waterfalls",
    "GlRationalBoundsData", "gl_rational_bounds_data", "plot_gl_rational_bounds",
    "GlRollingLossesData", "gl_rolling_losses_data", "plot_gl_rolling_losses",
    "GlSabrRiskData", "gl_sabr_risk_data", "plot_gl_sabr_risk",
    "GlSabrSmileData", "gl_sabr_smile_data", "plot_gl_sabr_smile",
    "GlSpotVolPnlData", "gl_spot_vol_pnl_data", "plot_gl_spot_vol_pnl",
    "GlStructuralData", "gl_structural_data", "plot_gl_structural",
    "GlSurface3dData", "gl_surface_3d_data", "plot_gl_surface_3d",
    "GlVarFanData", "gl_var_fan_data", "plot_gl_var_fan",
    "GlVrpHistoryData", "gl_vrp_history_data", "plot_gl_vrp_history",
    "GlVsMtmPathData", "gl_vs_mtm_path_data", "plot_gl_vs_mtm_path",
]
