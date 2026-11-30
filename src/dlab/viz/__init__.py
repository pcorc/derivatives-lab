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
#: Phase 7 §12)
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
