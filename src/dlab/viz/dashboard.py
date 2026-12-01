"""Panel registry for the dynamic dashboard ``notebooks/dlab_dashboard.ipynb`` (M02 WP4).

The dashboard draws nothing itself: every panel pairs an existing ``dlab.viz`` data builder (``*_data``) with its
``plot_*`` function, so the builders stay the single source of chart data (project summary D.2, D.4). This module
holds, per panel, the tab, the builder and plot names, the live controls and the default parameters, and one
``render(panel_id, **params)`` that

* builds the data (cached per panel and parameter set, so changing a control re-runs only that builder; the
  expensive inputs of the adapter panels — a calibration, a roll solve, a simulation — are computed once);
* draws it with the existing ``plot_*`` function (never edited: the committed figures stay byte-identical);
* adds a footer with the measure label(s) of the data and its source builder;
* closes the panel's previous figure (``plot_*`` functions open a new figure each call); matplotlib's warning
  for more than 20 open figures is lifted only while a panel draws, since a dashboard holds one per panel.

Widget code lives in the notebook only (DESIGN.md Amendment 2): this module imports neither ipywidgets nor, at
module level, matplotlib. ``callback(panel_id)`` returns the function a notebook binds with
``ipywidgets.interactive_output``; it records any exception in ``errors()`` before re-raising, because a widget's
output area swallows exceptions and a headless run would otherwise pass with broken panels.

Controls are derived from the builder's signature (scalar numeric defaults, ±50% around the default) unless a panel
lists them explicitly; sample sizes, grids and seeds are never live (performance, D.3.5). Panels whose builders take
seconds at their defaults run with reduced sample sizes and have no live controls.

Sources: project summary Part D.3, D.4, D.5; docs/milestones/M02_visualization/PLAN.md section 2.3 and WP4;
docs/conventions.md section 4 (measure labels).
"""
from __future__ import annotations

import functools
import importlib
import inspect
import math
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping

import numpy as np

__all__ = ["TABS", "Control", "Panel", "PANELS", "panel", "panels", "controls", "render", "callback", "errors",
           "clear_errors", "measure_text", "build_data"]

TABS: tuple[tuple[str, str], ...] = (
    ("pricing", "1. Pricing, implied vol and Greeks (Phases 1-2)"),
    ("exposure", "2. Exposure, attribution and defined outcome (Phases 3-4)"),
    ("variance", "3. Model-free variance, Merton-73, BS-73 (Phase 5)"),
    ("pmeasure", "4. P-measure volatility (Phase 6)"),
    ("qcal", "5. Q calibration and Monte Carlo (Phase 7)"),
    ("labs", "6. Reference replications and labs (Phase 8)"),
    ("stats", "7. Performance and risk statistics (dlab.analytics)"),
)
_TAB_IDS = {t for t, _ in TABS}
NOT_LIVE = frozenset({"seed", "n_paths", "n_steps", "n_draws", "steps", "points", "n", "bins", "n_grid",
                      "n_points", "n_rebalances", "n_show", "grid_n", "n_isomeans", "n_levels", "n_parabola",
                      "quad_tol", "chunk_elements"})


@dataclass(frozen=True)
class Control:
    """One live control: a float or int slider, or a choice among ``options``."""

    name: str
    kind: str
    default: Any
    low: float | None = None
    high: float | None = None
    step: float | None = None
    options: tuple[Any, ...] = ()


@dataclass(frozen=True)
class Panel:
    """A dashboard panel: ``builder`` and ``plot`` name ``dlab.viz`` callables (``module:function``) or adapters."""

    id: str
    tab: str
    title: str
    builder: str
    plot: str
    fixed: Mapping[str, Any] = field(default_factory=dict)
    controls: tuple[Control, ...] | None = None
    live: bool = True
    axes_exempt: str | None = None
    fill_labels: Mapping[str, str] = field(default_factory=dict)


def _p(pid, tab, title, builder, plot, **kw) -> Panel:
    return Panel(id=pid, tab=tab, title=title, builder=builder, plot=plot, **kw)


def _f(name, default, low, high, step=None) -> Control:
    return Control(name=name, kind="float", default=default, low=low, high=high, step=step or (high - low) / 100)


def _i(name, default, low, high) -> Control:
    return Control(name=name, kind="int", default=default, low=low, high=high, step=1)


def _g(pid, tab, title, **kw) -> Panel:
    """An M03 panel from ``dlab.viz.gallery`` (builder ``gl_<id>_data``, plot ``plot_gl_<id>``)."""
    return _p("gl_" + pid, tab, title, f"gallery:gl_{pid}_data", f"gallery:plot_gl_{pid}", **kw)


PANELS: tuple[Panel, ...] = (
    # 1. pricing and Greeks
    _p("sign_table", "pricing", "Greek sign table across moneyness and maturity", "attribution:sign_table_data",
       "attribution:plot_sign_table", axes_exempt="table of signs (no axes)"),
    _p("value_curve", "pricing", "Option value, delta and gamma across spot", "attribution:value_curve_data",
       "attribution:plot_value_curve",  # K stays fixed: the marked spots must lie in the plotted spot window
       controls=(_f("sigma", 0.5403702434442518, 0.27, 0.81), _f("tau", 0.138793726912051, 0.07, 0.21))),
    _p("gk_atlas", "pricing", "Greek atlas to third order (small multiples)", "greeks:gk_atlas_data",
       "greeks:plot_gk_atlas", axes_exempt="small multiples titled by Greek; shared axes described in the caption"),
    _p("gk_helvia", "pricing", "Position Greeks near expiry (Helvia trio)", "greeks:gk_helvia_data",
       "greeks:plot_gk_helvia", axes_exempt="3-D surfaces labelled by panel titles"),
    _p("gk_timeline", "pricing", "Greek regime timeline to expiry", "greeks:gk_timeline_data",
       "greeks:plot_gk_timeline"),
    _p("gk_shadow", "pricing", "Shadow Greeks under a spot-vol beta", "greeks:gk_shadow_data", "greeks:plot_gk_shadow"),
    _p("xp_model_prices", "pricing", "One option, five engines: errors against the closed form",
       "explore:xp_model_prices_data", "explore:plot_xp_model_prices"),
    _p("law_price_diff", "pricing", "Non-Gaussian law prices minus Black-Scholes", "distributions:law_price_diff_data",
       "distributions:plot_law_price_diff"),
    # 2. exposure, attribution, defined outcome
    _p("binomial_convergence", "exposure", "Binomial convergence (CRR vs Leisen-Reimer)",
       "structures:binomial_convergence_data", "structures:plot_binomial_convergence"),
    _p("dynamics_smiles", "exposure", "Smiles of the BS, Merton and Heston engines", "structures:dynamics_smile_data",
       "structures:plot_dynamics_smiles"),
    _p("payoff", "exposure", "Defined-outcome payoff with the corrected bounds (ERRATA DO-04)", "@payoff",
       "structures:plot_payoff", live=False),
    _p("engine_smiles", "exposure", "Cap across pricing engines", "@engine_smiles", "structures:plot_engine_smiles",
       live=False),
    _p("cost_curve", "exposure", "Package cost against the plug strike", "@cost_curve", "structures:plot_cost_curve",
       live=False),
    _p("xp_leg_jacobian", "exposure", "Leg-bump Jacobian of the cap", "explore:xp_leg_jacobian_data",
       "explore:plot_xp_leg_jacobian"),
    _p("cap_curves", "exposure", "Cap against ATM vol and skew slope", "@cap_curves", "structures:plot_cap_curves",
       live=False),
    # 3. variance, Merton-73, BS-73
    _p("vs_payoff", "variance", "Variance-swap payoff", "varswaps:vs_payoff_data", "varswaps:plot_vs_payoff"),
    _p("vs_strip_weights", "variance", "MFIV strip weights and contributions per strike", "varswaps:vs_strip_weights_data",
       "varswaps:plot_vs_strip_weights"),
    _p("vs_replication_error", "variance", "Replication error: truncation vs discretisation",
       "varswaps:vs_replication_error_data", "varswaps:plot_vs_replication_error", live=False),
    _p("vs_gamma_pnl", "variance", "Delta-hedged variance-swap P&L distribution", "varswaps:vs_gamma_pnl_data",
       "varswaps:plot_vs_gamma_pnl", fixed={"n_paths": 4000}, live=False),
    _p("vs_jensen_gap", "variance", "Vol-swap convexity (Jensen gap)", "varswaps:vs_jensen_gap_data",
       "varswaps:plot_vs_jensen_gap"),
    _p("me73_figure1", "variance", "Merton (1973) Figure 1", "merton1973:me73_figure1_data", "merton1973:plot_me73_figure1"),
    _p("me73_figure2", "variance", "Merton (1973) Figure 2", "merton1973:me73_figure2_data", "merton1973:plot_me73_figure2",
       # Eq. 46 needs E > d/r: with E >= 80, r >= 0.04 and d <= 3 the ranges stay inside it
       controls=(_f("K", 100.0, 80.0, 150.0), _f("r", 0.05, 0.04, 0.075), _f("sigma", 0.3, 0.15, 0.45),
                 _f("d", 3.0, 1.5, 3.0))),
    _p("me73_figure3", "variance", "Merton (1973) Figure 3 (American, CRR)", "merton1973:me73_figure3_data",
       "merton1973:plot_me73_figure3", live=False),
    _p("me73_figure4", "variance", "Merton (1973) Figure 4", "merton1973:me73_figure4_data", "merton1973:plot_me73_figure4",
       # the barrier ratio b lies in (0, 1] (ERRATA ME-19)
       controls=(_f("K", 100.0, 50.0, 150.0), _f("r", 0.05, 0.025, 0.075), _f("sigma", 0.3, 0.15, 0.45),
                 _f("b", 0.7, 0.35, 1.0))),
    _p("bs73_figure1", "variance", "Black-Scholes (1973) Figure 1", "bs1973:bs73_figure1_data", "bs1973:plot_bs73_figure1"),
    _p("bs73_hedging", "variance", "Discrete-hedging error against rebalancing frequency",
       "bs1973:bs73_hedging_convergence_data", "bs1973:plot_bs73_hedging_convergence", fixed={"n_paths": 2000},
       live=False),
    # 4. P-measure volatility
    _p("vf_paths", "pmeasure", "GARCH-family conditional volatility paths", "volforecast:vf_paths_data",
       "volforecast:plot_vf_paths"),
    _p("vf_term_structure", "pmeasure", "Forecast term structure of total variance", "volforecast:vf_term_structure_data",
       "volforecast:plot_vf_term_structure"),
    _p("vf_nic", "pmeasure", "News-impact curves", "volforecast:vf_nic_data", "volforecast:plot_vf_nic"),
    _p("vf_forecast_value", "pmeasure", "Value of a volatility forecast", "volforecast:vf_forecast_value_data",
       "volforecast:plot_vf_forecast_value", fill_labels={"x": "forecast model (category)"}),
    _p("vf_dashboard", "pmeasure", "Volatility-forecast dashboard", "volforecast:vf_dashboard_data",
       "volforecast:plot_vf_dashboard"),
    _p("rough_scaling", "pmeasure", "Rough volatility: scaling of log-vol increments (H estimate)", "@rough_scaling",
       "roughvol:plot_rough_scaling", live=False),
    _p("rough_fsv_m2", "pmeasure", "Rough volatility: second moment of increments", "roughvol:rough_fsv_m2_data",
       "roughvol:plot_rough_fsv_m2"),
    _p("rough_f_theta", "pmeasure", "Rough volatility: f(theta)", "roughvol:rough_f_theta_data", "roughvol:plot_rough_f_theta"),
    _p("rough_m_delta", "pmeasure", "Rough volatility: m(q, Delta)", "roughvol:rough_m_delta_data", "roughvol:plot_rough_m_delta"),
    _p("rough_kernel_weights", "pmeasure", "Rough volatility: forecast kernel weights", "roughvol:rough_kernel_weights_data",
       "roughvol:plot_rough_kernel_weights"),
    # 5. Q calibration and Monte Carlo
    _p("cal_sabr_deltas", "qcal", "SABR deltas (Bartlett vs Hagan)", "calibration:cal_sabr_deltas_data",
       "calibration:plot_cal_sabr_deltas"),
    _p("xp_surface", "qcal", "Implied-vol surface slices and total variance, arbitrage-checked",
       "explore:xp_surface_data", "explore:plot_xp_surface"),
    _p("xp_surface_inverted", "qcal", "An inverted term structure: the calendar-arbitrage finding",
       "explore:xp_surface_data", "explore:plot_xp_surface", fixed={"inverted": True}, live=False),
    _p("xp_calibration_residuals", "qcal", "Heston calibration residuals by expiry and strike",
       "explore:xp_calibration_residuals_data", "explore:plot_xp_calibration_residuals", live=False),
    _p("xp_heston_vega", "qcal", "Heston four-way vega across strikes", "explore:xp_heston_vega_data",
       "explore:plot_xp_heston_vega",  # rho must stay inside (-1, 1)
       controls=(_f("T", 1.0, 0.25, 2.0), _f("kappa", 1.5, 0.5, 3.0), _f("theta", 0.04, 0.01, 0.09),
                 _f("xi", 0.6, 0.1, 1.0), _f("rho", -0.7, -0.95, 0.5), _f("v0", 0.03, 0.01, 0.09))),
    _p("mc_se_ladder", "qcal", "Monte Carlo standard-error ladder by control variate", "@mc_se_ladder",
       "mc_lab:plot_mc_se_ladder", live=False, fill_labels={"y": "estimator (category)"}),
    _p("mc_merton_smile", "qcal", "Merton jump-diffusion smile", "@mc_merton_smile", "mc_lab:plot_mc_merton_smile",
       controls=(_f("lam", 1.0, 0.2, 3.0), _f("mu_j", -0.1, -0.3, 0.1), _f("delta", 0.3, 0.05, 0.6),
                 _f("sigma", 0.2, 0.05, 0.5))),
    # 6. labs
    _p("ba_fig1_2", "labs", "Bachelier: forward carry (Figures 1-2)", "bachelier:ba_fig1_2_data", "bachelier:plot_ba_fig1_2"),
    _p("ba_fig3", "labs", "Bachelier: forward payoff (Figure 3)", "bachelier:ba_fig3_data", "bachelier:plot_ba_fig3"),
    _p("ba_fig4_6", "labs", "Bachelier: prime payoffs (Figures 4-6)", "bachelier:ba_fig4_6_data", "bachelier:plot_ba_fig4_6"),
    _p("ba_fig5", "labs", "Bachelier: prime density (Figure 5)", "bachelier:ba_fig5_data", "bachelier:plot_ba_fig5"),
    _p("ba_fig7_10", "labs", "Bachelier: combinations (Figures 7-10)", "bachelier:ba_fig7_10_data",
       "bachelier:plot_ba_fig7_10", axes_exempt="four payoff panels titled by combination; axes as in the paper"),
    _p("ba_fig11", "labs", "Bachelier: absorbed density (Figure 11)", "bachelier:ba_fig11_data", "bachelier:plot_ba_fig11"),
    _p("ba_density_fan", "labs", "Bachelier: density fan", "bachelier:ba_density_fan_data", "bachelier:plot_ba_density_fan"),
    _p("ba_prime_curve", "labs", "Bachelier: prime curve", "bachelier:ba_prime_curve_data", "bachelier:plot_ba_prime_curve"),
    _p("ba_fp_density", "labs", "Bachelier: first-passage density", "bachelier:ba_fp_density_data",
       "bachelier:plot_ba_fp_density"),
    _p("ba_touch_rule", "labs", "Bachelier: touch rule by Monte Carlo", "bachelier:ba_touch_rule_data",
       "bachelier:plot_ba_touch_rule", live=False),
    _p("ba_bs_comparison", "labs", "Bachelier vs Black-Scholes prices and vols", "bachelier:ba_bs_comparison_data",
       "bachelier:plot_ba_bs_comparison"),
    _p("ba_hedging", "labs", "Bachelier: discrete hedging", "bachelier:ba_hedging_data", "bachelier:plot_ba_hedging",
       live=False),
    _p("mv_frontier", "labs", "Markowitz frontier with the GMV point", "@mv_frontier", "meanvar:plot_mv_frontier",
       live=False),
    _p("xp_frontier_weights", "labs", "Markowitz frontier weights and the effective number of holdings",
       "explore:xp_frontier_weights_data", "explore:plot_xp_frontier_weights", live=False),
    _p("sa_scree", "labs", "Stat-arb: eigenvalue scree vs the Marchenko-Pastur edge", "@sa_scree", "statarb:plot_sa_scree",
       live=False),
    _p("sa_mp_histogram", "labs", "Stat-arb: eigenvalue histogram vs the Marchenko-Pastur law", "@sa_mp_histogram",
       "statarb:plot_sa_mp_histogram", live=False),
    _p("h93_fig1", "labs", "Heston (1993) Figure 1: densities", "heston93:h93_fig1_data", "heston93:plot_h93_fig1"),
    _p("h93_fig2", "labs", "Heston (1993) Figure 2", "heston93:h93_fig2_data", "heston93:plot_h93_fig2"),
    _p("h93_fig3", "labs", "Heston (1993) Figure 3: smiles", "heston93:h93_fig3_data", "heston93:plot_h93_fig3"),
    _p("h93_fig4", "labs", "Heston (1993) Figure 4", "heston93:h93_fig4_data", "heston93:plot_h93_fig4"),
    _p("id_power", "labs", "Greek identification: power by sample size", "identification:id_power_data",
       "identification:plot_id_power"),
    _p("dg_graph", "labs", "Distribution relationship graph", "dgraph:dg_graph_data", "dgraph:plot_dg_graph",
       axes_exempt="network graph (no axes)", live=False),
    _p("dg_d5", "labs", "Lattice convergence envelope (D5)", "dgraph:dg_d5_data", "dgraph:plot_dg_d5", live=False),
    _p("dg_dashboard", "labs", "Distributions dashboard", "dgraph:dg_dashboard_data", "dgraph:plot_dg_dashboard",
       live=False),
    # 7. statistics (dlab.analytics)
    _p("xp_return_stats", "stats", "Return, drawdown and VaR / ES statistics of a seeded return series",
       "explore:xp_return_stats_data", "explore:plot_xp_return_stats", axes_exempt=None),
    # M03 (dlab.viz.gallery): every chart M02 deferred, the book builder, and one panel each for the packages that
    # had none (diagnostics, structural). Ranges are explicit wherever a derived +/-50% range would leave the valid
    # region (GARCH alpha + beta < 1, a sign that must flip, a vol shock down to -sigma) or pin a default of 0.
    _g("book_builder", "exposure", "Book builder: a flat-vol option book, its Greeks and P&L across spot",
       controls=(_f("S", 100.0, 50.0, 150.0), _f("sigma", 0.2, 0.05, 0.8), _f("r", 0.03, -0.01, 0.1),
                 _f("q", 0.01, 0.0, 0.08))),
    _g("dollar_greeks", "exposure", "Dollar Greeks by underlying, structure and fund",
       controls=(_f("r", 0.03, 0.0, 0.08), _f("spot_shift", 0.0, -0.2, 0.2), _f("vol_shift", 0.0, -0.08, 0.15))),
    _g("spot_vol_pnl", "exposure", "Spot x vol P&L grid of a book, with the Taylor error",
       controls=(_f("S", 100.0, 80.0, 120.0), _f("T", 0.25, 0.05, 1.0), _f("sigma", 0.25, 0.15, 0.4),
                 _f("spot_range", 0.2, 0.05, 0.3), _f("vol_range", 0.1, 0.02, 0.12))),
    _g("pnl_waterfalls", "exposure", "P&L attribution three ways: Taylor, step-wise and Shapley",
       controls=(_f("spot_move_pct", -5.0, -15.0, 15.0), _f("vol_move_pts", 5.0, -8.0, 10.0),
                 _f("rate_move_bp", 0.0, -100.0, 100.0), _f("days", 5.0, 1.0, 60.0), _f("sigma", 0.2, 0.1, 0.4),
                 _f("T", 0.5, 0.1, 2.0), _f("K", 100.0, 80.0, 120.0), _f("quantity", 10.0, -20.0, 20.0))),
    _g("rational_bounds", "variance", "No-arbitrage bounds check of an option chain (dlab.diagnostics)",
       controls=(_f("violation_size", 0.5, 0.0, 1.0), _i("violation_index", 2, 1, 4), _f("sigma", 0.2, 0.1, 0.3),
                 _f("T", 0.5, 0.25, 0.75)),
       axes_exempt="the check-list strip is a pass / fail bar per check: labelled x, no ticks"),
    _g("structural", "variance", "Structural credit spreads and warrant dilution (Black-Scholes 1973)",
       controls=(_f("sigma_V", 0.25, 0.125, 0.375), _f("r", 0.03, 0.015, 0.045), _f("T", 5.0, 2.5, 7.5),
                 _f("lev_low", 0.3, 0.15, 0.45), _f("lev_high", 0.9, 0.6, 1.35), _f("sigma_E", 0.3, 0.15, 0.45),
                 _f("dilution", 0.5, 0.25, 0.75), _f("warrant_strike", 100.0, 50.0, 150.0))),
    _g("vs_mtm_path", "variance", "Variance-swap mark-to-market along a path",
       controls=(_f("sigma_real", 0.25, 0.05, 0.6), _f("sigma_implied", 0.2, 0.05, 0.6), _f("mu", 0.05, -0.2, 0.3),
                 _f("r", 0.03, 0.0, 0.1), _f("S0", 100.0, 50.0, 200.0), _i("N_exp", 126, 21, 252),
                 _f("notional_vega", 100000.0, 10000.0, 1000000.0))),
    _g("fair_strike", "variance", "Fair variance strike against realised variance",
       controls=(_f("sigma_low", 0.12, 0.06, 0.16), _f("sigma_high", 0.36, 0.2, 0.6), _f("vol_premium", 0.02, 0.0, 0.05),
                 _f("mu", 0.06, -0.1, 0.2), _f("calendar_days", 30.0, 10.0, 90.0), _i("n_sessions", 21, 5, 63))),
    _g("jump_bias", "variance", "Jump bias of the variance-swap replication (Merton jumps)",
       controls=(_f("sigma", 0.2, 0.1, 0.4), _f("lam", 0.5, 0.0, 2.0), _f("mu_j", -0.05, -0.2, 0.2),
                 _f("delta", 0.15, 0.02, 0.3), _f("T", 0.5, 0.1, 2.0))),
    _g("dm_matrix", "pmeasure", "Diebold-Mariano matrix and QLIKE / MSE loss table",
       controls=(_f("alpha", 0.12, 0.04, 0.13), _f("beta", 0.86, 0.70, 0.86), _f("ann_vol", 0.2, 0.1, 0.4),
                 _i("horizon", 1, 1, 5), _i("hist_window", 60, 20, 120), _f("significance", 0.05, 0.01, 0.1))),
    _g("mincer_zarnowitz", "pmeasure", "Mincer-Zarnowitz regression of realised on forecast variance",
       controls=(_f("omega", 2e-06, 1e-06, 4e-06), _f("alpha", 0.08, 0.03, 0.09), _f("beta", 0.9, 0.8, 0.9),
                 _f("lam", 0.94, 0.9, 0.99))),
    _g("rolling_losses", "pmeasure", "Rolling-origin QLIKE losses of volatility forecasters",
       controls=(_f("gamma", 0.09, 0.045, 0.13), _i("horizon", 1, 1, 10), _i("roll_window", 100, 50, 200))),
    _g("garch_diagnostics", "pmeasure", "GARCH(1,1) fit diagnostics: residuals, QQ, ACF, parameters",
       controls=(_f("omega", 2e-06, 5e-07, 1e-05), _f("alpha", 0.08, 0.02, 0.09), _f("beta", 0.9, 0.6, 0.9),
                 _f("nu", 6.0, 3.0, 30.0), _i("nlags", 20, 5, 40))),
    _g("surface_3d", "qcal", "Implied-vol surface in 3-D",
       axes_exempt="3-D axes (matplotlib sets axison False): x, y and z labels are set and tested in the module tests",
       controls=(_f("atm", 0.2, 0.12, 0.6), _f("skew", -0.1, -0.25, 0.25), _f("curvature", 0.15, 0.0, 1.0))),
    _g("multistart", "qcal", "Latin-hypercube multistart spread of a SABR calibration"),
    _g("sabr_risk", "qcal", "SABR risk bars: delta, vega and parameter sensitivities",
       controls=(_f("F", 100.0, 50.0, 150.0), _f("T", 1.0, 0.5, 1.5), _f("alpha", 2.0, 1.0, 3.0),
                 _f("beta", 0.5, 0.25, 0.75), _f("rho", -0.3, -0.45, -0.15), _f("nu", 0.5, 0.25, 0.75),
                 _f("width", 0.1, 0.05, 0.15))),
    _g("sabr_smile", "qcal", "SABR smile from raw parameters (Hagan)",
       controls=(_f("alpha", 0.035, 0.01, 0.08), _f("beta", 0.5, 0.0, 1.0), _f("rho", -0.3, -0.9, 0.9),
                 _f("nu", 0.45, 0.0, 1.2), _f("F", 0.05, 0.025, 0.075), _f("T", 1.0, 0.1, 3.0))),
    _g("var_fan", "labs", "VaR fan of a book from the P-scenario sample",
       controls=(_i("horizon_max", 21, 1, 63), _f("alpha", 0.01, 0.005, 0.1), _f("vol0", 0.2, 0.05, 0.8),
                 _f("mu", 0.0003, -0.002, 0.002), _f("garch_alpha", 0.08, 0.01, 0.09),
                 _f("garch_beta", 0.9, 0.5, 0.9))),
    _g("vrp_history", "labs", "Variance risk premium history: model-free implied against realised",
       controls=(_f("vol_mean", 0.18, 0.05, 0.6), _f("kappa", 4.0, 0.5, 20.0), _f("logvar_sd", 0.45, 0.05, 1.0),
                 _f("premium", 0.15, -0.5, 1.0), _i("horizon", 21, 5, 63), _i("step", 5, 1, 10))),
    _g("eigenportfolios", "labs", "Eigenportfolio weights and explained variance",
       controls=(_i("n_assets", 12, 6, 30), _i("n_planted", 3, 1, 6), _i("k", 3, 1, 6),
                 _f("factor_vol", 0.01, 0.002, 0.03), _f("idio_vol", 0.012, 0.002, 0.04))),
    _g("fdr_size", "labs", "False discovery rate (Benjamini-Hochberg) and test size under the null",
       controls=(_i("m_alt", 10, 0, 40), _f("effect", 3.0, 0.0, 8.0), _f("alpha", 0.1, 0.01, 0.3))),
    # M04 (new engines): lattice / PDE / approximation / LSM comparison and the Heston QE vs Euler bias. Path
    # counts, step ladders and the spot grid stay fixed (NOT_LIVE); only cheap market and model inputs are live.
    _g("american_engines", "pricing", "American put across engines: CRR, FD (projection, PSOR), BAW, BJS, LSM",
       controls=(_f("sigma", 0.3, 0.1, 0.6), _f("r", 0.05, 0.0, 0.1), _f("q", 0.0, 0.0, 0.08),
                 _f("T", 1.0, 0.25, 2.0))),
    _g("heston_schemes", "qcal", "Heston MC bias: full-truncation Euler vs QE against the CF; Bates smile",
       controls=(_f("xi", 0.8, 0.3, 1.0), _f("rho", -0.7, -0.9, 0.3), _f("kappa", 1.5, 0.5, 3.0),
                 _f("lam", 0.5, 0.0, 2.0), _f("mu_j", -0.1, -0.3, 0.1), _f("delta", 0.15, 0.05, 0.4))),
)


# ----------------------------------------------------------------------------- adapters (expensive inputs, cached)

@functools.lru_cache(maxsize=None)
def _structures_inputs():
    from dlab.structures import fixtures
    from dlab.structures.roll import solve_plug
    from dlab.structures.sensitivity import compare_engines
    terms = fixtures.ticket_a_terms(term_years=fixtures.MOCK_MARKET["term_years"])
    pricers = fixtures.mock_pricers()
    skew = pricers["bs_skew"]
    return terms, pricers, skew, solve_plug(terms, skew), compare_engines(terms, pricers)


def _payoff():
    from dlab.viz import structures as vs
    _, _, skew, roll, _ = _structures_inputs()
    return vs.payoff_figure_data(roll.structure, pricing_rate=skew.r)


def _engine_smiles():
    from dlab.viz import structures as vs
    return vs.engine_smile_data(_structures_inputs()[4])


def _cost_curve():
    from dlab.viz import structures as vs
    terms, _, skew, _, _ = _structures_inputs()
    return vs.cost_curve_data(terms, skew)


def _cap_curves():
    from dlab.viz import structures as vs
    terms, _, skew, _, _ = _structures_inputs()
    return vs.cap_curve_panels(terms, skew.marks, spot=skew.spot, r=skew.r, q=skew.q, T=skew.T)


def _rough_scaling():
    from dlab.roughvol.rfsv import simulate_rfsv
    from dlab.viz import roughvol as vr
    sim = simulate_rfsv(1500, steps_per_day=1, n_paths=1, seed=20261126, H=0.14, nu=0.3, alpha=5e-4, m=-5.0)
    return vr.rough_scaling_data(np.asarray(sim.log_sigma[:, 1:])[0], input_scale="log_sigma")


def _mc_se_ladder():
    from dlab.models import paths
    from dlab.viz import mc_lab as vm
    ladder = paths.se_ladder(100.0, np.array([90.0, 100.0, 110.0]), 1.0, 0.08, 0.25, 0.03, "call", n_steps=52,
                             n_paths=10_000, seed=20261130)
    return vm.mc_se_ladder_data(ladder)


def _mc_merton_smile(lam=1.0, mu_j=-0.1, delta=0.3, sigma=0.2):
    from dlab.viz import mc_lab as vm
    x = np.round(np.arange(-0.40, 0.4001, 0.025), 10)
    return vm.mc_merton_smile_data(S=100.0, K=100.0 * np.exp(x), T=np.array([0.1, 0.25, 1.0]), r=0.03, q=0.0,
                                   lam=lam, mu_j=mu_j, delta=delta, sigma=sigma)


def _mv_frontier():
    from dlab.meanvar import MeanVarInputs
    from dlab.viz import meanvar as vm
    sd = np.array([0.12, 0.16, 0.20, 0.28])
    corr = np.array([(1.0, 0.30, 0.20, 0.10), (0.30, 1.0, 0.45, 0.35), (0.20, 0.45, 1.0, 0.55),
                     (0.10, 0.35, 0.55, 1.0)])
    u4 = MeanVarInputs.from_moments(np.array([0.06, 0.08, 0.10, 0.13]), np.outer(sd, sd) * corr,
                                    assets=("A1", "A2", "A3", "A4"), periodicity="annual")
    return vm.mv_frontier_data(u4, n_points=40, method="slsqp")


@functools.lru_cache(maxsize=None)
def _planted_pca():
    """Correlation PCA of a seeded 3-factor panel (T = 400 bars, N = 60 names), as notebooks/statarb_lab.py."""
    from dlab.core.daycount import SESSIONS_PER_YEAR
    from dlab.statarb import factors as fa
    rng = np.random.default_rng(20261129)
    T, N, k, dt = 400, 60, 3, 1.0 / SESSIONS_PER_YEAR
    B = rng.standard_normal((N, k)) * 0.6
    B[:, 0] = np.abs(B[:, 0]) + 0.5
    F = rng.standard_normal((T, k)) * 0.01
    b = np.exp(-rng.uniform(20.0, 60.0, N) * dt)
    sz = 0.02 * np.sqrt(1.0 - b * b)
    X = np.zeros((T + 1, N))
    for t in range(1, T + 1):
        X[t] = b * X[t - 1] + sz * rng.standard_normal(N)
    return fa.corr_pca(F @ B.T + np.diff(X, axis=0))


def _sa_scree():
    from dlab.viz import statarb as vs
    return vs.sa_scree_data(_planted_pca(), n_show=30)


def _sa_mp_histogram():
    from dlab.viz import statarb as vs
    return vs.sa_mp_histogram_data(_planted_pca())


_ADAPTERS: dict[str, Callable[..., Any]] = {
    "payoff": _payoff, "engine_smiles": _engine_smiles, "cost_curve": _cost_curve, "cap_curves": _cap_curves,
    "rough_scaling": _rough_scaling, "mc_se_ladder": _mc_se_ladder, "mc_merton_smile": _mc_merton_smile,
    "mv_frontier": _mv_frontier, "sa_scree": _sa_scree, "sa_mp_histogram": _sa_mp_histogram,
}

# ----------------------------------------------------------------------------- registry access

_BY_ID = {p.id: p for p in PANELS}


def panel(panel_id: str) -> Panel:
    try:
        return _BY_ID[panel_id]
    except KeyError:
        raise ValueError(f"unknown dashboard panel {panel_id!r}") from None


def panels(tab: str | None = None) -> tuple[Panel, ...]:
    if tab is not None and tab not in _TAB_IDS:
        raise ValueError(f"unknown dashboard tab {tab!r}; one of {sorted(_TAB_IDS)}")
    return tuple(p for p in PANELS if tab is None or p.tab == tab)


def _resolve(ref: str) -> Callable[..., Any]:
    if ref.startswith("@"):
        return _ADAPTERS[ref[1:]]
    module, name = ref.split(":")
    return getattr(importlib.import_module(f"dlab.viz.{module}"), name)


def controls(panel_id: str) -> tuple[Control, ...]:
    """The live controls of a panel: explicit ones, or scalar numeric builder defaults at ±50%."""
    p = panel(panel_id)
    if not p.live:
        return ()
    if p.controls is not None:
        return p.controls
    out = []
    for prm in inspect.signature(_resolve(p.builder)).parameters.values():
        d = prm.default
        if prm.name in NOT_LIVE or prm.name in p.fixed or isinstance(d, bool) or d is inspect.Parameter.empty:
            continue
        if isinstance(d, int) and d > 0:
            out.append(Control(name=prm.name, kind="int", default=d, low=max(1, d // 2), high=2 * d, step=1))
        elif isinstance(d, float) and d != 0.0 and math.isfinite(d):
            lo, hi = sorted((0.5 * d, 1.5 * d))
            out.append(Control(name=prm.name, kind="float", default=d, low=lo, high=hi, step=(hi - lo) / 100))
    return tuple(out)


def _freeze(params: Mapping[str, Any]) -> tuple:
    return tuple(sorted(params.items()))


@functools.lru_cache(maxsize=512)
def _build_cached(panel_id: str, frozen: tuple) -> Any:
    p = panel(panel_id)
    return _resolve(p.builder)(**{**p.fixed, **dict(frozen)})


def build_data(panel_id: str, **params: Any) -> Any:
    """The panel's data object for ``params`` (cached; unknown parameter names raise ``ValueError``)."""
    allowed = {c.name for c in controls(panel_id)}
    unknown = sorted(set(params) - allowed)
    if unknown:
        raise ValueError(f"panel {panel_id!r} has no live control(s) {unknown}; live: {sorted(allowed)}")
    return _build_cached(panel_id, _freeze(params))


def measure_text(data: Any) -> str:
    """The measure label(s) of a data object, for the figure footer."""
    m = getattr(data, "measure", None)
    if isinstance(m, str):
        return m
    ms = getattr(data, "measures", None)
    labels: list[str] = []
    if isinstance(ms, Mapping):
        for v in ms.values():
            for lab in ((v,) if isinstance(v, str) else v):
                if lab not in labels:
                    labels.append(lab)
    return ", ".join(labels) if labels else "none (a function of model parameters)"


_LAST: dict[str, Any] = {}
_ERRORS: list[tuple[str, str]] = []


def _figure_of(obj: Any) -> Any:
    if hasattr(obj, "savefig"):
        return obj
    if hasattr(obj, "figure") and hasattr(obj.figure, "savefig"):
        return obj.figure
    if isinstance(obj, (tuple, list)):
        for o in obj:
            fig = _figure_of(o)
            if fig is not None:
                return fig
    return None


def render(panel_id: str, **params: Any) -> Any:
    """Build (cached) and draw a panel; returns the matplotlib Figure with a measure and source footer."""
    from .._util.compat import require_extra
    plt = require_extra("matplotlib.pyplot")  # lazily: only drawing needs matplotlib
    p = panel(panel_id)
    data = build_data(panel_id, **params)
    old = _LAST.pop(panel_id, None)
    if old is not None:
        plt.close(old)
    # The dashboard keeps one live figure per panel (about 60), above matplotlib's default warning threshold of
    # 20 open figures; the threshold is lifted only while a panel draws. Each panel's previous figure is closed.
    with plt.rc_context({"figure.max_open_warning": 0}):
        fig = _figure_of(_resolve(p.plot)(data))
    if fig is None:
        raise RuntimeError(f"{p.plot} returned no matplotlib figure for panel {panel_id!r}")
    for ax in fig.axes:  # categorical axes some plot_* leave unlabelled; existing labels are never changed
        if "x" in p.fill_labels and ax.axison and not ax.get_xlabel():
            ax.set_xlabel(p.fill_labels["x"])
        if "y" in p.fill_labels and ax.axison and not ax.get_ylabel():
            ax.set_ylabel(p.fill_labels["y"])
    source = p.builder[1:] + " (dashboard adapter)" if p.builder.startswith("@") else "dlab.viz." + p.builder.replace(":", ".")
    fig.text(0.005, 0.002, f"measure: {measure_text(data)}  |  data: {source}", fontsize=7, color="#555555",
             ha="left", va="bottom")
    _LAST[panel_id] = fig
    return fig


def callback(panel_id: str) -> Callable[..., None]:
    """A function for ``ipywidgets.interactive_output``: render, show, and log any exception before re-raising."""
    def draw(**params: Any) -> None:
        from .._util.compat import require_extra
        plt = require_extra("matplotlib.pyplot")
        try:
            fig = render(panel_id, **params)
            plt.show()
            plt.close(fig)
            _LAST.pop(panel_id, None)
        except Exception as exc:  # noqa: BLE001 - recorded for errors(), then re-raised
            _ERRORS.append((panel_id, f"{type(exc).__name__}: {exc}"))
            raise
    return draw


def errors() -> tuple[tuple[str, str], ...]:
    """Exceptions raised inside widget callbacks since the last ``clear_errors()`` (panel id, message)."""
    return tuple(_ERRORS)


def clear_errors() -> None:
    _ERRORS.clear()
