"""dlab.calibration — Q-measure model calibration to option quotes (Phase 7).

Phase 7 subpackage (IMPLEMENTATION_PLAN.md §2.2, §4 Phase 7, §7; Phase 7 interface contract §3, §5, §6).
Created empty at gate G0; the builders landed the submodules and the lead added the imports and exports
at gate G10 (contract §12).

Submodules (contract CH1, FT, SB1):
    least_squares — the model-agnostic harness: quote sets, residual spaces (IV, vega-scaled price, price),
                    bounded trust-region least squares with a Latin-hypercube multistart, standard errors
                    (classical / sandwich) and identifiability diagnostics.
    synthetic     — ``model_chain``: synthetic option chains priced by any K-vectorized pricer.
    heston        — Heston adapter and fits (joint default; per-slice fits fix kappa*, theta*).
    merton        — Merton jump-diffusion adapter and fits.
    sabr          — SABR smile adapter and fits.

Units: parameters in their model units; residuals in decimal vol (IV space) or currency (price spaces).
Every result carries a measure label ("Q-model:<model_id>" for fitted quantities, "traded" for market
inputs).

Sources: SPEC_heston_pq_box_rates §5, §6 A4, §7; SPEC_DERIVATIVES_LAB §2.4 (bug #15), §3.7, §3.9;
specs/COMPONENT_CATALOG.md HP.C07, MS.C18, MS.C28; ERRATA HP-30, HP-33, MS-33, MS-34.
"""

from . import least_squares, synthetic, heston, merton, sabr  # noqa: I001  (contract §12 order)
from .least_squares import (
    CalibrationProblem,
    CalibrationResult,
    IdentifiabilityReport,
    IdentifiabilityWarning,
    ModelSpec,
    QuoteSet,
    SliceFits,
    StartRecord,
    calibrate,
    identifiability,
    latin_hypercube,
)
from .synthetic import model_chain
from .heston import HESTON_BOUNDS, HESTON_BOUNDS_EQUITY, HestonFit, fit_heston, heston_model
from .merton import (
    MERTON_BOUNDS,
    MertonFit,
    fit_merton,
    jump_mean_multiplier,
    merton_model,
    merton_start,
)
from .sabr import SABRFit, fit_smile, sabr_model

__all__ = [
    "QuoteSet", "ModelSpec", "CalibrationProblem", "calibrate", "CalibrationResult", "SliceFits",
    "StartRecord", "identifiability", "IdentifiabilityReport", "IdentifiabilityWarning",
    "latin_hypercube", "model_chain",
    "HESTON_BOUNDS", "HESTON_BOUNDS_EQUITY", "heston_model", "fit_heston", "HestonFit",
    "MERTON_BOUNDS", "merton_model", "merton_start", "fit_merton", "MertonFit", "jump_mean_multiplier",
    "sabr_model", "fit_smile", "SABRFit",
]
