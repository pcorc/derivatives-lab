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

``dlab/__init__`` never imports this package.

Sources: Phase 3 interface contract §11, §12.1; Phase 4 interface contract §12, §13.1;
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

#: exported name -> defining submodule (Phase 3 contract §11; Phase 4 contract §12)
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
