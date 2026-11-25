"""Phase 7 architect: read-only signature probe on the 2cc035c export (p7_inventory/tree/src)."""
import inspect, importlib, sys

import dlab
print("dlab from:", dlab.__file__)

def sig(modname, name):
    m = importlib.import_module(modname)
    obj = getattr(m, name)
    try:
        s = str(inspect.signature(obj))
    except (TypeError, ValueError):
        s = "<no signature>"
    print(f"{modname}.{name}{s}")

targets = [
    ("dlab.vol.implied", "implied_vol"),
    ("dlab.models.heston", "price"),
    ("dlab.models.heston", "price_mc"),
    ("dlab.models.merton", "price"),
    ("dlab.models.monte_carlo", "price"),
    ("dlab.models.monte_carlo", "gbm_paths"),
    ("dlab.models.paths", "simulate_paths"),
    ("dlab.models.black_scholes", "black76_price"),
    ("dlab.models.black_scholes", "price"),
    ("dlab.greeks.bsm", "price"),
    ("dlab.greeks.bsm", "black76"),
    ("dlab.data.schemas", "OptionChainSnapshot"),
    ("dlab.data.synthetic", "bs_chain"),
    ("dlab.core.curves", "DiscountCurve"),
    ("dlab.core.curves", "convert_rate"),
    ("dlab.core.curves", "df_to_rate"),
    ("dlab.core.curves", "rate_to_df"),
    ("dlab.core.daycount", "year_fraction"),
    ("dlab.core.daycount", "at_time"),
    ("dlab.core.daycount", "to_utc_instant"),
    ("dlab.measures", "interpolate_total_variance"),
    ("dlab.measures", "q_density_from_calls"),
    ("dlab.measures", "heston_p_to_q"),
    ("dlab.measures", "heston_q_to_p"),
    ("dlab.measures", "mfiv_term_structure"),
    ("dlab.measures", "log_contract_variance"),
    ("dlab.diagnostics", "check_chain"),
    ("dlab.diagnostics", "TolerancePolicy"),
    ("dlab.structures.marks", "PerLegMarks"),
    ("dlab.structures.marks", "CalibratedSurfaceAdapter"),
    ("dlab.structures.pricing", "variance_matched_sigma"),
    ("dlab.structures.pricing", "HestonPricer"),
    ("dlab.attribution.revaluation", "shapley_core"),
    ("dlab.attribution.revaluation", "stepwise_core"),
    ("dlab.exposure.pricing", "PricerSpec"),
    ("dlab.exposure.pricing", "price_positions"),
    ("dlab.varswaps.mtm", "mark_variance_swap"),
    ("dlab._util.rng", "make_rng"),
    ("dlab._util.validate", "central_bump"),
    ("dlab._util.arrays", "finalize"),
    ("dlab.tests._helpers", "assert_mc_within"),
    ("dlab.tests.oracles.heston_lewis", "heston_call_lewis"),
]
for t in targets:
    try:
        sig(*t)
    except Exception as e:  # noqa: BLE001
        print("ERR", t, type(e).__name__, e)

from dlab.core import result
print("VEGA_KINDS", result.VEGA_KINDS)
print("MEASURE_LABELS", result.MEASURE_LABELS, result.MEASURE_PREFIXES)
from dlab.vol import implied
print("REASON_CODES", getattr(implied, "REASON_CODES", None))
from dlab.core import curves
print("RATE_CONVENTIONS", curves.RATE_CONVENTIONS)
print("DiscountCurve methods", [m for m in dir(curves.DiscountCurve) if not m.startswith("_")])
from dlab.data import schemas
print("OCS methods", [m for m in dir(schemas.OptionChainSnapshot) if not m.startswith("_")])
print("parity_forward", inspect.signature(schemas.OptionChainSnapshot.parity_forward))
print("filter_quotes", inspect.signature(schemas.OptionChainSnapshot.filter_quotes))
print("matched_pairs", inspect.signature(schemas.OptionChainSnapshot.matched_pairs))
pf = schemas.ParityForwardFit if hasattr(schemas, "ParityForwardFit") else None
if pf is not None:
    import dataclasses
    print("ParityForwardFit fields", [f.name for f in dataclasses.fields(pf)])
print("DiscountCurve.from_discount_factors", inspect.signature(curves.DiscountCurve.from_discount_factors))
print("DiscountCurve.from_zero_rates", inspect.signature(curves.DiscountCurve.from_zero_rates))
print("DiscountCurve.flat", inspect.signature(curves.DiscountCurve.flat))
import dlab.models as dm
print("models.__all__", dm.__all__)
import dlab.varswaps as vs
print("varswaps.__all__", vs.__all__)
print("dlab.__all__", dlab.__all__)
import dlab.attribution as at
print("attribution.__all__ len", len(at.__all__))
from dlab.varswaps import mtm
print("CAP_REASON", getattr(mtm, "CAP_REASON", None))
from dlab.structures import marks
print("marks.__all__", marks.__all__)
from dlab.attribution import result as ares
print("VOL_MOVES", getattr(ares, "VOL_MOVES", None))
from dlab.exposure import pricing as ep
print("VOL_BASES_BUILTIN", getattr(ep, "VOL_BASES_BUILTIN", None))
import numpy, scipy
print("numpy", numpy.__version__, "scipy", scipy.__version__)
from dlab.vol import implied_vol
import numpy as np
r = implied_vol(np.array([10.4505835722]), 100.0, 100.0, 1.0, 0.05)
print("implied_vol shape-(1,) ->", type(r).__name__)
