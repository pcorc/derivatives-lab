"""dlab.viz — figures (the [plot] extra; IMPLEMENTATION_PLAN.md §2.2, owner decision D2).

matplotlib is optional: it is imported lazily inside each plot function through
``dlab._util.compat.require_extra("matplotlib.pyplot")``, never at module level, so every module here
imports on a numpy + scipy install. Plot-data builders are pure numpy and return labelled data
objects (measure, units, caption) that the plot functions only draw.

Submodules (Phase 3):

attribution  — Greek P&L figures: sign table (F3), value curve with tangents and Δ/Γ panels (F4),
               attribution waterfall (F5) and the Taylor-error heat map; COMPONENT_COLORS and
               save_figure (Phase 3 interface contract §11; catalog GP.C18).
_style       — shared colours and figure styling.

Submodules (Phase 4):

structures   — defined-outcome figures F1-F7 (binomial convergence, three-dynamics smiles, cost
               vs plug, payoff with the D7 sleeve, mark walk, engine smiles, cap curves) as pure
               numpy plot data plus lazy ``plot_*`` functions, and the T1-T3 / blotter text tables
               (Phase 4 interface contract §12; catalog DO.C18).

Submodules (Phase 5):

varswaps     — variance-swap figures F1-F4 (payoff vs tangent and convexity gap, strip weights with
               the aggregate dollar gamma e^{-rT}, hedge P&L histograms with the E[acc] benchmark,
               log-contract and strip replication error) and, from Phase 7, F5 (the vol-swap
               Jensen gap under the Heston variance law; catalog VS.C16).
merton1973   — Merton (1973) Figures 1-4 (Eq. 21 call bounds, Eq. 46 perpetual call with a dollar
               dividend, Eq. 52 perpetual put with CRR boundary markers, Eq. 57 perpetual
               down-and-out call; catalog ME.C20).
bs1973       — Black-Scholes (1973) Figure 1 (chosen parameters, footnote 4), the hedging
               illustration table (ERRATA BS-24) and the discrete-hedge convergence study
               (catalog BS.C17, BS.C18).

Submodules (Phase 6):

distributions — Track D figures D1-D4 (law densities, law - BS price differences, law smiles,
                law Greek profiles; Phase 6 contract §4.5; catalog GV.C13-GV.C15).
roughvol      — the synthetic RFSV figure suite (scaling, increments, autocovariance, FSV m2, proxy
                bias, σ paths, V(t), ACF, f(θ), m^δ / Table C.1, kernel weights, split-sample H;
                Phase 6 contract §8.3; catalog RV.C11).

Submodules (Phase 7):

calibration   — Q-calibration figures: smile fits, Heston identifiability (joint vs per slice), the
                SABR fit and density, SABR deltas under the four conventions, the bug #15 sandwich
                standard errors and the two-sided box curves with deviations (Phase 7 contract
                §10.1).

Submodules (Phase 8):

bachelier      — Bachelier (1900) figures (Figs 1-11, density fan, prime curve, first passage, touch rule,
                 BS comparison, hedging illustration); prefix ``ba_`` / ``Ba``.
meanvar        — Markowitz (1952) figures (Dirichlet cloud, three-asset geometry, frontier, footnote-12
                 segment, corner table); prefix ``mv_`` / ``Mv``.
heston93       — Heston (1993) Figs 1-4 and the caption anchors; prefix ``h93_`` / ``H93``.
mc_lab         — the MASTER Phase 4 charts (SE ladder, Merton IV-smile generation); prefix ``mc_`` / ``Mc``.
statarb        — scree, MP histogram, s-score, OU recovery and the Kalman-vs-OLS beta tracking demo;
                 prefix ``sa_`` / ``Sa``.
identification — Track A figures A1, A2, A4, the R6 shadow-gamma scatter and power curves; prefix
                 ``id_`` / ``Id``.
greeks         — Greeks labs G1 atlas, G2 Helvia trio, G3 flip map, G4 timeline, shadow surfaces; prefix
                 ``gk_`` / ``Gk``.
dgraph         — the Track D relationship graph, D5 CRR -> BS and the Track D dashboard; prefix ``dg_`` /
                 ``Dg``.
volforecast    — Track V figures V1-V4 and the Track V dashboard; prefix ``vf_`` / ``Vf``.
risk           — the P-scenario VaR fan and the VRP-history template; prefix ``risk_`` / ``Risk``.

Submodules (M02, the dashboard):

explore        — Should-tier dashboard charts (model-vs-model prices, leg Jacobian, surface slices,
                 calibration residuals, frontier weights, Heston vega, the statistics panel); prefix
                 ``xp_`` / ``Xp``.
gallery        — M03: every chart M02 deferred (dollar Greeks, spot x vol grid, P&L waterfalls, Diebold-Mariano,
                 Mincer-Zarnowitz, rolling losses, VaR fan, VRP history, 3-D surface, multistart, variance-swap
                 MTM, fair strike, jump bias, eigenportfolios, FDR and size, GARCH diagnostics, SABR risk and
                 smile), the book builder, and the diagnostics and structural panels; prefix ``gl_`` / ``Gl``.
                 M04 added the American-engine comparison (CRR, FD projection and PSOR, BAW, BJS 1993 / 2002,
                 LSM) and the Heston scheme bias (Euler vs QE) with the Bates smile. One private module per
                 chart in ``viz/_gallery``.
dashboard      — the panel registry of ``notebooks/dlab_dashboard.ipynb`` (``render``, ``callback``,
                 ``controls``); import it as ``dlab.viz.dashboard``. It adds no builders: every panel
                 pairs an existing builder with its plot function.

Export names are unique across ``dlab.viz`` (prefixes ``vs_``, ``me73_``, ``bs73_``; Phase 5 contract
§10; ``law_`` / ``Law`` and ``rough_`` / ``Rough``, Phase 6 contract §12; ``cal_`` / ``Cal``, Phase 7
contract §12).

``dlab/__init__`` never imports this package.

Sources: Phase 3 interface contract §11, §12.1; Phase 4 interface contract §12, §13.1; Phase 5
interface contract §10, §11; Phase 6 interface contract §4.5, §8.3, §12; Phase 7 interface contract
§10.1, §12;
IMPLEMENTATION_PLAN.md §4 Phase 3 bullet 3, §4 Phase 4 bullet 2, §8; SPEC_GREEK_PNL_ATTRIBUTION
§4.3–§4.5; SPEC_DEFINED_OUTCOME_STRUCTURES §4; specs/COMPONENT_CATALOG.md GP.C18, DO.C18; ERRATA
GP-05, GP-06, DO-08, DO-09, DO-10, DO-25.

Exports are lazy (PEP 562 module ``__getattr__``): ``import dlab.viz`` imports no submodule, and
``dlab.viz.<name>`` / ``from dlab.viz import <name>`` imports the defining submodule on first use.
Resolving a name never imports matplotlib; only calling a ``plot_*`` function does.
"""
from __future__ import annotations

import importlib
from typing import Any

#: exported name -> defining submodule (Phase 3 contract §11; Phase 4 §12; Phase 5 §10; Phase 6 §12;
#: Phase 7 §12; Phase 8 §12.1)
_EXPORTS: dict[str, str] = {
    **dict.fromkeys(("COMPONENT_COLORS", "SignTable", "SignCell", "sign_table_data", "ValueCurve",
                     "value_curve_data", "Waterfall", "waterfall_data", "plot_sign_table",
                     "plot_value_curve", "plot_waterfall", "plot_taylor_error_heatmap",
                     "save_figure"), "attribution"),
    **dict.fromkeys(("component_color",), "_style"),
    **dict.fromkeys(("ConvergenceData", "binomial_convergence_data", "DynamicsSmiles",
                     "dynamics_smile_data", "CostCurve", "cost_curve_data", "PayoffFigureData",
                     "payoff_figure_data", "MarkWalkData", "mark_walk_data", "EngineSmileData",
                     "engine_smile_data", "CapCurvePanels", "cap_curve_panels", "format_blotter",
                     "format_t1", "format_t2", "format_t3", "plot_binomial_convergence",
                     "plot_dynamics_smiles", "plot_cost_curve", "plot_payoff", "plot_mark_walk",
                     "plot_engine_smiles", "plot_cap_curves"), "structures"),
    **dict.fromkeys(("VsPayoffData", "vs_payoff_data", "VsStripWeightsData",
                     "vs_strip_weights_data", "VsGammaPnLData", "vs_gamma_pnl_data",
                     "VsReplicationErrorData", "vs_replication_error_data", "plot_vs_payoff",
                     "plot_vs_strip_weights", "plot_vs_gamma_pnl", "plot_vs_replication_error",
                     "VsJensenGapData", "vs_jensen_gap_data", "plot_vs_jensen_gap"),
                    "varswaps"),
    **dict.fromkeys(("Me73Figure1Data", "me73_figure1_data", "Me73Figure2Data", "me73_figure2_data",
                     "Me73Figure3Data", "me73_figure3_data", "Me73Figure4Data", "me73_figure4_data",
                     "plot_me73_figure1", "plot_me73_figure2", "plot_me73_figure3",
                     "plot_me73_figure4"), "merton1973"),
    **dict.fromkeys(("Bs73Figure1Data", "bs73_figure1_data", "Bs73HedgingIllustration",
                     "bs73_hedging_illustration", "Bs73HedgingConvergenceData",
                     "bs73_hedging_convergence_data", "format_bs73_hedging_table",
                     "plot_bs73_figure1", "plot_bs73_hedging_convergence"), "bs1973"),
    **dict.fromkeys(("LawDensityData", "law_density_data", "LawPriceDiffData",
                     "law_price_diff_data", "LawSmileData", "law_smile_data",
                     "LawGreekProfileData", "law_greek_profile_data", "plot_law_densities",
                     "plot_law_price_diff", "plot_law_smiles", "plot_law_greek_profiles"),
                    "distributions"),
    **dict.fromkeys(("RoughScalingData", "rough_scaling_data", "RoughIncrementsData",
                     "rough_increments_data", "RoughAutocovData", "rough_autocov_data",
                     "RoughFSVData", "rough_fsv_m2_data", "RoughProxyBiasData",
                     "rough_proxy_bias_data", "RoughSigmaPathData", "rough_sigma_path_data",
                     "RoughVTData", "rough_vt_data", "RoughACFData", "rough_acf_data",
                     "RoughFThetaData", "rough_f_theta_data", "RoughMDeltaData",
                     "rough_m_delta_data", "RoughKernelData", "rough_kernel_weights_data",
                     "RoughSplitSampleData", "rough_split_sample_data",
                     "format_rough_split_sample", "plot_rough_scaling", "plot_rough_increments",
                     "plot_rough_autocov", "plot_rough_fsv_m2", "plot_rough_proxy_bias",
                     "plot_rough_sigma_path", "plot_rough_vt", "plot_rough_acf",
                     "plot_rough_f_theta", "plot_rough_m_delta", "plot_rough_kernel_weights"),
                    "roughvol"),
    **dict.fromkeys(("CalSmileFitData", "cal_smile_fit_data", "plot_cal_smile_fit",
                     "CalIdentifiabilityData", "cal_identifiability_data",
                     "plot_cal_identifiability", "CalSabrDensityData", "cal_sabr_density_data",
                     "plot_cal_sabr_density", "CalSabrDeltasData", "cal_sabr_deltas_data",
                     "plot_cal_sabr_deltas", "CalBug15Data", "cal_bug15_data", "plot_cal_bug15",
                     "CalBoxCurveData", "cal_box_curve_data", "plot_cal_box_curve"),
                    "calibration"),
    # Phase 8 (contract §12.1, FG1)
    **dict.fromkeys(("BaCarryData", "ba_fig1_2_data", "plot_ba_fig1_2", "BaForwardPayoffData", "ba_fig3_data",
                     "plot_ba_fig3", "BaPrimePayoffData", "ba_fig4_6_data", "plot_ba_fig4_6",
                     "BaPrimeDensityData", "ba_fig5_data", "plot_ba_fig5", "BaCombinationData", "ba_fig7_10_data",
                     "plot_ba_fig7_10", "BaAbsorbedData", "ba_fig11_data", "plot_ba_fig11", "BaDensityFanData",
                     "ba_density_fan_data", "plot_ba_density_fan", "BaPrimeCurveData", "ba_prime_curve_data",
                     "plot_ba_prime_curve", "BaFirstPassageData", "ba_fp_density_data", "plot_ba_fp_density",
                     "BaTouchRuleData", "ba_touch_rule_data", "plot_ba_touch_rule", "BaBsComparisonData",
                     "ba_bs_comparison_data", "plot_ba_bs_comparison", "BaHedgingData", "ba_hedging_data",
                     "plot_ba_hedging"),
                    "bachelier"),
    **dict.fromkeys(("MvCloudData", "mv_cloud_data", "plot_mv_cloud", "MvGeometryData", "mv_geometry_data",
                     "plot_mv_geometry", "MvFrontierData", "mv_frontier_data", "plot_mv_frontier",
                     "MvSegmentData", "mv_segment_data", "plot_mv_segment", "MvCornerTableData",
                     "mv_corner_table_data", "mv_corner_table_text"),
                    "meanvar"),
    **dict.fromkeys(("H93_CASES", "H93_CASE_LABELS", "H93AnchorData", "h93_anchor_data", "H93Fig1Data",
                     "h93_fig1_data", "plot_h93_fig1", "H93DiffCurveData", "h93_fig2_data", "plot_h93_fig2",
                     "h93_fig4_data", "plot_h93_fig4", "H93Fig3Data", "h93_fig3_data", "plot_h93_fig3"),
                    "heston93"),
    **dict.fromkeys(("McSeLadderData", "mc_se_ladder_data", "plot_mc_se_ladder", "McMertonSmileData",
                     "mc_merton_smile_data", "plot_mc_merton_smile"),
                    "mc_lab"),
    **dict.fromkeys(("SaScreeData", "sa_scree_data", "plot_sa_scree", "SaMpHistogramData", "sa_mp_histogram_data",
                     "plot_sa_mp_histogram", "SaSScoreData", "sa_s_score_data", "plot_sa_s_score",
                     "SaOuRecoveryData", "sa_ou_recovery_data", "plot_sa_ou_recovery", "SaHedgeTrackingData",
                     "sa_hedge_tracking_data", "plot_sa_hedge_tracking"),
                    "statarb"),
    **dict.fromkeys(("IdA1RecoveryData", "id_a1_recovery_data", "plot_id_a1_recovery", "IdA2DecileData",
                     "id_a2_decile_data", "plot_id_a2_deciles", "IdA4WorldCompareData",
                     "id_a4_world_compare_data", "plot_id_a4_world_compare", "IdShadowScatterData",
                     "id_shadow_scatter_data", "plot_id_shadow_scatter", "IdPowerData", "id_power_data",
                     "plot_id_power"),
                    "identification"),
    **dict.fromkeys(("GK_HELVIA_CONVENTIONS", "GK_ATLAS_FIELDS", "GkAtlasData", "gk_atlas_data", "GkHelviaData",
                     "gk_helvia_data", "gk_helvia_data_from_surfaces", "GkFlipMapData", "gk_flip_map_data",
                     "GkTimelineData", "gk_timeline_data", "GkShadowData", "gk_shadow_data", "plot_gk_atlas",
                     "plot_gk_helvia", "plot_gk_flip_map", "plot_gk_timeline", "plot_gk_shadow"),
                    "greeks"),
    **dict.fromkeys(("DG_LAYOUT", "DG_ROLE_ORDER", "DgGraphData", "dg_graph_data", "DgD5Data", "dg_d5_data",
                     "DgDashboardData", "dg_dashboard_data", "plot_dg_graph", "plot_dg_d5", "plot_dg_dashboard"),
                    "dgraph"),
    **dict.fromkeys(("VF_MODEL_IDS", "VF_MODELS", "VF_VALUE_MODELS", "VfPathsData", "vf_paths_data",
                     "VfTermStructureData", "vf_term_structure_data", "VfNICData", "vf_nic_data",
                     "VfForecastValueData", "vf_forecast_value_data", "VfDashboardData", "vf_dashboard_data",
                     "plot_vf_paths", "plot_vf_term_structure", "plot_vf_nic", "plot_vf_forecast_value",
                     "plot_vf_dashboard"),
                    "volforecast"),
    **dict.fromkeys(("RiskVarFanData", "risk_var_fan_data", "plot_risk_var_fan", "RiskVrpHistoryData",
                     "risk_vrp_records", "risk_vrp_history_data", "plot_risk_vrp_history"),
                    "risk"),
    # M02 (dashboard Should tier): new module, prefix xp_ / Xp
    **dict.fromkeys(("XpModelPricesData", "xp_model_prices_data", "plot_xp_model_prices",
                     "XpLegJacobianData", "xp_leg_jacobian_data", "plot_xp_leg_jacobian",
                     "XpSurfaceData", "xp_surface_data", "plot_xp_surface",
                     "XpCalibrationResidualsData", "xp_calibration_residuals_data", "plot_xp_calibration_residuals",
                     "XpFrontierWeightsData", "xp_frontier_weights_data", "plot_xp_frontier_weights",
                     "XpHestonVegaData", "xp_heston_vega_data", "plot_xp_heston_vega",
                     "XpReturnStatsData", "xp_return_stats_data", "plot_xp_return_stats"),
                    "explore"),
    # M03: every chart M02 deferred, the book builder, diagnostics and structural panels; M04: the American
    # engines and Heston scheme charts; prefix gl_ / Gl / GL_
    **dict.fromkeys((
                     "GlAmericanEnginesData", "gl_american_engines_data", "plot_gl_american_engines",
                     "GlBookBuilderData", "gl_book_builder_data", "plot_gl_book_builder", "GL_DEFAULT_LEGS",
                     "GlDmMatrixData", "gl_dm_matrix_data", "plot_gl_dm_matrix", "GlDollarGreeksData",
                     "gl_dollar_greeks_data", "plot_gl_dollar_greeks", "GlEigenportfoliosData",
                     "gl_eigenportfolios_data", "plot_gl_eigenportfolios", "GlFairStrikeData", "gl_fair_strike_data",
                     "plot_gl_fair_strike", "GlFdrSizeData", "gl_fdr_size_data", "plot_gl_fdr_size",
                     "GlGarchDiagnosticsData", "gl_garch_diagnostics_data", "plot_gl_garch_diagnostics",
                     "GlHestonSchemesData", "gl_heston_schemes_data", "plot_gl_heston_schemes",
                     "GlJumpBiasData", "gl_jump_bias_data", "plot_gl_jump_bias", "GlMincerZarnowitzData",
                     "gl_mincer_zarnowitz_data", "plot_gl_mincer_zarnowitz", "GlMultistartData",
                     "gl_multistart_data", "plot_gl_multistart", "GlPnlWaterfallsData", "gl_pnl_waterfalls_data",
                     "plot_gl_pnl_waterfalls", "GlRationalBoundsData", "gl_rational_bounds_data",
                     "plot_gl_rational_bounds", "GlRollingLossesData", "gl_rolling_losses_data",
                     "plot_gl_rolling_losses", "GlSabrRiskData", "gl_sabr_risk_data", "plot_gl_sabr_risk",
                     "GlSabrSmileData", "gl_sabr_smile_data", "plot_gl_sabr_smile", "GlSpotVolPnlData",
                     "gl_spot_vol_pnl_data", "plot_gl_spot_vol_pnl", "GlStructuralData", "gl_structural_data",
                     "plot_gl_structural", "GlSurface3dData", "gl_surface_3d_data", "plot_gl_surface_3d",
                     "GlVarFanData", "gl_var_fan_data", "plot_gl_var_fan", "GlVrpHistoryData", "gl_vrp_history_data",
                     "plot_gl_vrp_history", "GlVsMtmPathData", "gl_vs_mtm_path_data", "plot_gl_vs_mtm_path"),
                    "gallery"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    sub = _EXPORTS.get(name)
    if sub is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f"{__name__}.{sub}"), name)
    globals()[name] = value              # cache: later lookups bypass __getattr__
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
