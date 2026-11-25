"""Phase 5 result types: measure labels, units, dataclass flags (lead integration test, gate G10).

Written from the Phase 5 interface contract §0.5 and §11 ("tests/infra/test_p5_labels.py"): a smoke
run of every new result type, built through the public package exports with small inputs, checks

* exactly one of ``measure`` / ``measures`` (single-or-mixed rule), each label valid under
  ``dlab.core.result.validate_measure``; ``measures`` keys name fields of the object and map to
  non-empty tuples of valid labels;
* the label VALUES of the contract §0.5 table (e.g. ``MFIVResult.implied_variance`` "Q-model-free",
  or "Q-model:bs_flat_edge" once extrapolated; ``VarSwapMark.value`` ("traded", fair label);
  ``JumpBias`` "Q-model:merton"; ``BoundsReport`` passes the input label through; hedging results
  carry the paths' P label and ``diagnostics["greeks_measure"] == "Q"``);
* a ``units`` entry for every numeric field (scalars, numeric arrays, tuples of numbers and the
  keys of numeric mappings such as ``StructuralResult.greeks``); no ``gamma_usd`` anywhere;
* ``@dataclass(frozen=True, kw_only=True, eq=False)`` on every result type of the §0.5 list (the
  value / specification types listed there keep ``eq=True`` and are exempt), read-only arrays and
  mappings, Python scalars (no numpy scalar leaks);
* every new pricer's ``PricingResult.measure`` / ``model_id`` against the contract strings;
* ``RouteResult`` and ``FreeBoundaryConditions`` carry no measure (a decision / a specification)
  and are checked for units only.

Builder notes honoured (G10 reports): ``BarrierPaths`` carries ``measure`` and ``units`` (B1);
``WarrantResult.iterations`` is an int and ``StructuralResult.greeks`` has six keys (B8);
``VarSwapMark.strike_leg`` is labelled ("traded",) (B3); ``VsPayoffData`` is "Q-model-free" (B9).

Sources: Phase 5 interface contract §0.1 (R1), §0.2 (D-measure), §0.5, §11; docs/conventions.md §4
(measure vocabulary); AGENTS.md "Every new result carries a measure label ... every sensitivity
states its kind/unit".
"""
from __future__ import annotations

import dataclasses
import math
import numbers
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pytest

from dlab import diagnostics as D
from dlab import measures as M
from dlab import structural as ST
from dlab import varswaps as VS
from dlab.core.curves import DividendSchedule
from dlab.core.result import PricingResult, validate_measure
from dlab.models import barriers, exercise, paths, perpetuals
from dlab.models.black_scholes import price_generalized
from dlab.tests import _p5_oracle as O

#: contract §0.5 "Result types": frozen, kw_only, eq=False (module path, class name)
RESULT_TYPES = (
    ("dlab.models.paths", "SimulatedPaths"), ("dlab.models.paths", "PathEstimate"),
    ("dlab.models.paths", "BarrierPaths"),
    ("dlab.measures", "MFIVResult"), ("dlab.measures", "MFIVTermStructure"),
    ("dlab.measures", "QuadratureVariance"), ("dlab.measures", "AlgorithmEResult"),
    ("dlab.varswaps", "RealizedVariance"), ("dlab.varswaps", "FairStrike"),
    ("dlab.varswaps", "VarSwapMark"), ("dlab.varswaps", "AccumulatorExpectation"),
    ("dlab.varswaps", "HedgeSimResult"), ("dlab.varswaps", "HedgeErrorStudy"),
    ("dlab.varswaps", "LogContractReplication"), ("dlab.varswaps", "JumpBias"),
    ("dlab.diagnostics", "BoundsReport"),
    ("dlab.structural", "StructuralResult"), ("dlab.structural", "WarrantResult"),
    ("dlab.viz.bs1973", "Bs73Figure1Data"), ("dlab.viz.bs1973", "Bs73HedgingIllustration"),
    ("dlab.viz.bs1973", "Bs73HedgingConvergenceData"),
    ("dlab.viz.merton1973", "Me73Figure1Data"), ("dlab.viz.merton1973", "Me73Figure2Data"),
    ("dlab.viz.merton1973", "Me73Figure3Data"), ("dlab.viz.merton1973", "Me73Figure4Data"),
    ("dlab.viz.varswaps", "VsPayoffData"), ("dlab.viz.varswaps", "VsStripWeightsData"),
    ("dlab.viz.varswaps", "VsGammaPnLData"), ("dlab.viz.varswaps", "VsReplicationErrorData"),
)
#: contract §0.5: value / specification types without ndarray fields (default eq=True, exempt)
VALUE_TYPES = (
    ("dlab.models.paths", "BarrierSpec"), ("dlab.varswaps", "VarSwapTerms"),
    ("dlab.models.exercise", "ConstantDollarDividend"), ("dlab.models.exercise", "StrikeSchedule"),
    ("dlab.models.exercise", "RouteCheck"), ("dlab.models.exercise", "RouteResult"),
    ("dlab.models.exercise", "FreeBoundaryConditions"), ("dlab.diagnostics", "Finding"),
    ("dlab.diagnostics", "TolerancePolicy"),
)
#: fields that carry labels, metadata or text, never a number needing a unit
NON_VALUE_FIELDS = frozenset({"measure", "measures", "units", "diagnostics", "flags", "model_id",
                              "caption"})

# G11 market and grid (contract §3.4)
S0, T0, R0, Q0, SIG0 = (O.G11[k] for k in ("S", "T", "r", "q", "sigma"))
F0 = S0 * math.exp((R0 - Q0) * T0)
DF0 = math.exp(-R0 * T0)
K0 = np.arange(50.0, 200.0, 2.5)


def _cls(mod: str, name: str) -> type:
    import importlib
    return getattr(importlib.import_module(mod), name)


# --------------------------------------------------------------------------------------------- #
# smoke objects (built once per module through the package exports; oracle prices as inputs)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def objs() -> dict[str, object]:
    from dlab.data.synthetic import bs_chain
    from dlab.viz import bs1973 as VB
    from dlab.viz import merton1973 as VM
    from dlab.viz import varswaps as VV

    out: dict[str, object] = {}
    sp = paths.simulate_paths(100.0, 1.0, 12, 64, mu=0.05, sigma=0.2,
                              barrier=paths.BarrierSpec(level=90.0, side="down"))
    out["SimulatedPaths"] = sp
    out["BarrierPaths"] = sp.barrier
    out["PathEstimate"] = paths.path_expectation(lambda b: b.paths[:, -1], 100.0, 1.0, 12, 64,
                                                 mu=0.05, sigma=0.2)
    C = O.bs(S0, K0, T0, R0, SIG0, Q0, "call")
    P = O.bs(S0, K0, T0, R0, SIG0, Q0, "put")
    mf = M.mfiv_from_prices(K0, C, P, T=T0, F=F0, DF=DF0)
    out["MFIVResult"] = mf
    out["MFIVResult_flat_edge"] = M.mfiv_from_prices(K0, C, P, T=T0, F=F0, DF=DF0,
                                                     wing_extrapolation="flat_edge_vol")
    snap = bs_chain(S0, R0, Q0, SIG0, [0.25, 0.5], K0)
    out["MFIVTermStructure"] = M.mfiv_term_structure(snap)
    out["MFIVTermStructure_flat_edge"] = M.mfiv_term_structure(snap,
                                                               wing_extrapolation="flat_edge_vol")
    out["QuadratureVariance"] = M.log_contract_variance(
        lambda k: O.bs(S0, k, T0, R0, SIG0, Q0, "put" if k < F0 else "call"), F=F0, T=T0, DF=DF0,
        measure="Q")
    KA = np.arange(0.05 * 745.38, 3 * 745.38, 1.0)
    out["AlgorithmEResult"] = M.algorithm_e(KA, O.bs(745.38, KA, 1.0, 0.042, 0.16, 0.0118, "call"),
                                            S=745.38, T=1.0, r=0.042, q=0.0118, mu_p=0.08,
                                            sigma_p=0.16)
    rv = VS.realized_variance(np.array([100.0, 101.0, 99.0, 100.0]), N_exp=6)
    out["RealizedVariance"] = rv
    out["FairStrike"] = VS.fair_strike_from_mfiv(mf, N_rem=126)
    out["FairStrike_flat_edge"] = VS.fair_strike_from_mfiv(out["MFIVResult_flat_edge"], N_rem=126)
    terms = VS.VarSwapTerms(strike_vol_pts=20.0, notional_variance=2500.0, N_exp=6)
    out["VarSwapMark"] = VS.mark_variance_swap(terms, realized_elapsed=rv,
                                               fair_var_pts_remaining=324.0, discount=1.0)
    out["AccumulatorExpectation"] = VS.expected_accumulator(100.0, 100.0, 0.25, 0.0, 0.0, 0.2,
                                                            mu=0.0, sigma_real=0.25, n_steps=52)
    out["HedgeSimResult"] = VS.option_hedge_sim(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mu=0.0,
                                                sigma_real=0.25, n_steps=12, n_paths=64,
                                                decompose=True)
    out["HedgeErrorStudy"] = VS.hedge_error_study(100.0, 100.0, 0.25, 0.0, 0.0, 0.2, mus=(0.0,),
                                                  sigma_real=0.2, n_rebalances=(4, 8), n_paths=64)
    gp = paths.simulate_paths(100.0, 1.0, 12, 64, mu=0.0, sigma=0.2)
    out["LogContractReplication"] = VS.log_contract_replication(gp, 1.0)
    qp = paths.simulate_paths(100.0, 1.0, 12, 64, mu=0.03, sigma=0.2, measure="Q", r=0.03, q=0.0)
    out["LogContractReplication_Q"] = VS.log_contract_replication(qp, 1.0)
    out["JumpBias"] = VS.jump_bias(0.2, 0.5, -0.05, 0.15, 0.5)
    out["StructuralResult"] = ST.structural_value(100.0, 80.0, 5.0, 0.05, 0.25, greeks=True)
    out["WarrantResult"] = ST.warrant_price(10.0, 10.0, 1.0, 0.05, 0.3, n_shares=1.0,
                                            n_warrants=3.0)
    out["BoundsReport"] = D.check_chain(S0, [K0], [T0], [C], [P], r=R0, q=Q0, measure="Q")
    out["BoundsReport_traded"] = D.check_chain(S0, [K0], [T0], [C], [P], r=R0, q=Q0)
    out["RouteResult"] = exercise.route("put", 100.0, 1.0, r=0.05)
    out["FreeBoundaryConditions"] = exercise.FreeBoundaryConditions(right="put", K=100.0, r=0.05,
                                                                    sigma=0.3)
    out["Bs73Figure1Data"] = VB.bs73_figure1_data()
    out["Bs73HedgingIllustration"] = VB.bs73_hedging_illustration()
    out["Bs73HedgingConvergenceData"] = VB.bs73_hedging_convergence_data(
        n_paths=200, n_rebalances=(8, 16), mus=(0.0,))
    out["Me73Figure1Data"] = VM.me73_figure1_data()
    out["Me73Figure2Data"] = VM.me73_figure2_data()
    out["Me73Figure3Data"] = VM.me73_figure3_data(steps=40, S=np.linspace(20.0, 200.0, 7))
    out["Me73Figure4Data"] = VM.me73_figure4_data()
    out["VsPayoffData"] = VV.vs_payoff_data()
    out["VsStripWeightsData"] = VV.vs_strip_weights_data()
    out["VsGammaPnLData"] = VV.vs_gamma_pnl_data(n_paths=200, n_steps=12)
    out["VsReplicationErrorData"] = VV.vs_replication_error_data(n_paths=100, n_grid=(12, 52))
    return out


LABELLED = ("SimulatedPaths", "BarrierPaths", "PathEstimate", "MFIVResult", "MFIVResult_flat_edge",
            "MFIVTermStructure", "MFIVTermStructure_flat_edge", "QuadratureVariance",
            "AlgorithmEResult", "RealizedVariance", "FairStrike", "FairStrike_flat_edge",
            "VarSwapMark", "AccumulatorExpectation", "HedgeSimResult", "HedgeErrorStudy",
            "LogContractReplication", "LogContractReplication_Q", "JumpBias", "StructuralResult",
            "WarrantResult", "BoundsReport", "BoundsReport_traded", "Bs73Figure1Data",
            "Bs73HedgingIllustration", "Bs73HedgingConvergenceData", "Me73Figure1Data",
            "Me73Figure2Data", "Me73Figure3Data", "Me73Figure4Data", "VsPayoffData",
            "VsStripWeightsData", "VsGammaPnLData", "VsReplicationErrorData")
UNITS_ONLY = ("RouteResult", "FreeBoundaryConditions")


def _is_number(v) -> bool:
    return (isinstance(v, (numbers.Real, np.number)) and not isinstance(v, (bool, np.bool_)))


def _numeric_kind(v) -> str | None:
    """'scalar' | 'array' | 'sequence' | 'mapping' for a value needing a unit, else None."""
    if _is_number(v):
        return "scalar"
    if isinstance(v, np.ndarray):
        return "array" if v.dtype.kind in "iuf" else None
    if isinstance(v, (tuple, list)) and v and all(_is_number(x) for x in v):
        return "sequence"
    if isinstance(v, Mapping) and v and all(_is_number(x) or isinstance(x, np.ndarray)
                                            for x in v.values()):
        return "mapping"
    return None


# --------------------------------------------------------------------------------------------- #
# dataclass flags
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("mod,name", RESULT_TYPES, ids=[n for _, n in RESULT_TYPES])
def test_result_types_are_frozen_kw_only_and_eq_false(mod, name):
    cls = _cls(mod, name)
    assert dataclasses.is_dataclass(cls), name
    params = cls.__dataclass_params__
    assert params.frozen, f"{name} is not frozen"
    assert params.eq is False, f"{name} must be eq=False (contract §0.5)"
    assert all(f.kw_only for f in dataclasses.fields(cls)), f"{name} is not kw_only"


@pytest.mark.parametrize("mod,name", VALUE_TYPES, ids=[n for _, n in VALUE_TYPES])
def test_value_and_specification_types_are_frozen_dataclasses(mod, name):
    cls = _cls(mod, name)
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen, name
    assert all(f.kw_only for f in dataclasses.fields(cls)), f"{name} is not kw_only"


# --------------------------------------------------------------------------------------------- #
# labels: single-or-mixed rule
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", LABELLED)
def test_measure_or_measures_never_both_and_every_label_is_valid(objs, key):
    o = objs[key]
    names = {f.name for f in dataclasses.fields(o)}
    has_measure, has_measures = "measure" in names, "measures" in names
    assert has_measure != has_measures, f"{key}: exactly one of measure / measures"
    if has_measure:
        assert isinstance(o.measure, str)
        assert validate_measure(o.measure) == o.measure, key
    else:
        ms = o.measures
        assert isinstance(ms, Mapping) and ms, key
        for field, labels in ms.items():
            assert field in names, f"{key}.measures key {field!r} names no field"
            assert isinstance(labels, tuple) and labels, (key, field)
            for lab in labels:
                assert validate_measure(lab) == lab, (key, field, lab)


@pytest.mark.parametrize("key", UNITS_ONLY)
def test_route_and_free_boundary_conditions_carry_units_only(objs, key):
    o = objs[key]
    names = {f.name for f in dataclasses.fields(o)}
    assert "measure" not in names and "measures" not in names, key
    assert not hasattr(o, "measure") and not hasattr(o, "measures"), key
    assert isinstance(o.units, Mapping) and o.units, key
    for name in names - NON_VALUE_FIELDS:
        if _numeric_kind(getattr(o, name)) is not None:
            assert name in o.units, f"{key}.{name} has no units entry"
    if key == "RouteResult":
        assert o.checks, "the route records its checks"
        assert any(k.startswith("checks.") for k in o.units)


def test_contract_label_values(objs):
    """The §0.5 table, field by field."""
    o = objs
    for k in ("SimulatedPaths", "BarrierPaths", "PathEstimate", "RealizedVariance",
              "AccumulatorExpectation", "HedgeSimResult", "HedgeErrorStudy",
              "LogContractReplication", "Bs73HedgingConvergenceData", "VsGammaPnLData"):
        assert o[k].measure == "P", k
    assert o["LogContractReplication_Q"].measure == "Q"          # the paths' label, whatever it is
    for k in ("HedgeSimResult", "HedgeErrorStudy", "AccumulatorExpectation"):
        assert o[k].diagnostics["greeks_measure"] == "Q", k
    # MFIV: model-free strip, flat-edge truncation estimate, relabel once extrapolated
    mf, mfx = o["MFIVResult"].measures, o["MFIVResult_flat_edge"].measures
    for f in ("strip_variance", "contributions", "atm_correction", "put_wing_total",
              "call_wing_total", "k0_contribution", "edge_share_lo", "edge_share_hi",
              "discretization_estimate"):
        assert mf[f] == ("Q-model-free",) and mfx[f] == ("Q-model-free",), f
    assert mf["truncation_estimate"] == mfx["truncation_estimate"] == ("Q-model:bs_flat_edge",)
    assert mf["implied_variance"] == mf["implied_vol"] == ("Q-model-free",)
    assert mfx["implied_variance"] == mfx["implied_vol"] == ("Q-model:bs_flat_edge",)
    for key, lab in (("MFIVTermStructure", "Q-model-free"),
                     ("MFIVTermStructure_flat_edge", "Q-model:bs_flat_edge")):
        ts = o[key].measures
        assert ts["implied_variance"] == ts["total_variance"] == (lab,), key
    assert o["QuadratureVariance"].measure == "Q"                  # caller-declared label
    ae = o["AlgorithmEResult"].measures
    assert ae["q_density"] == ae["bl_mass"] == ae["bl_mean"] == ("Q",)
    assert ae["p_density"] == ("P-forecast:lognormal",)
    assert ae["fear_ratio"] == ae["sdf"] == ("Q", "P-forecast:lognormal")
    # variance swaps
    assert o["FairStrike"].measure == "Q-model-free"
    assert o["FairStrike_flat_edge"].measure == "Q-model:bs_flat_edge"
    vm = o["VarSwapMark"].measures
    assert vm["value"] == ("traded", "Q-model-free")
    assert vm["realized_leg"] == ("traded",)
    for f in ("remaining_leg", "variance_vega", "vol_vega"):
        assert vm[f] == ("Q-model-free",), f
    assert vm["strike_leg"] == ("traded",)                         # B3 note (fixed leg)
    assert o["JumpBias"].measure == "Q-model:merton"
    # bounds battery: the input marks' label passed through ("traded" default)
    assert o["BoundsReport"].measure == "Q" and o["BoundsReport_traded"].measure == "traded"
    # BS-73 corporate liabilities
    assert (o["StructuralResult"].measure, o["StructuralResult"].model_id) == (
        "Q", "bs1973:structural")
    assert (o["WarrantResult"].measure, o["WarrantResult"].model_id) == ("Q", "bs1973:warrant")
    for k in ("Bs73Figure1Data", "Bs73HedgingIllustration", "Me73Figure1Data", "Me73Figure2Data",
              "Me73Figure3Data", "Me73Figure4Data"):
        assert o[k].measure == "Q", k
    sw = o["VsStripWeightsData"].measures
    assert sw["dollar_gamma"] == sw["weights"] == ("Q",)           # strip weights / gamma: Q
    assert o["VsPayoffData"].measure == "Q-model-free"             # B9 note (contractual payoff)


def test_warrant_variants_carry_their_model_ids():
    S, K, T, r, s = 10.0, 10.0, 1.0, 0.05, 0.3
    assert ST.warrant_price_doubling(S, K, T, r, s).model_id == "bs1973:warrant_doubling"
    eq = ST.warrant_price_from_equity(22.0, K, T, r, s, n_shares=1.0, n_warrants=1.0)
    assert eq.model_id == "bs1973:warrant_equity"
    for res in (ST.warrant_price_doubling(S, K, T, r, s), eq):
        assert res.measure == "Q"


def test_path_labels_follow_v2():
    """P default; Q / Q-model:merton need r, q and mu = r - q; invalid labels raise."""
    kw = dict(mu=0.03, sigma=0.2)
    assert paths.simulate_paths(100.0, 1.0, 4, 8, **kw).measure == "P"
    assert paths.simulate_paths(100.0, 1.0, 4, 8, measure="Q", r=0.04, q=0.01, **kw).measure == "Q"
    mj = paths.simulate_paths(100.0, 1.0, 4, 8, model="merton", lam=0.5, mu_j=-0.05, delta=0.15,
                              measure="Q-model:merton", r=0.03, q=0.0, **kw)
    assert mj.measure == "Q-model:merton"
    assert paths.simulate_paths(100.0, 1.0, 4, 8, measure="P-forecast:garch", **kw).measure == (
        "P-forecast:garch")
    with pytest.raises(ValueError, match="r"):
        paths.simulate_paths(100.0, 1.0, 4, 8, measure="Q", **kw)
    with pytest.raises(ValueError, match="mu"):
        paths.simulate_paths(100.0, 1.0, 4, 8, measure="Q", r=0.05, q=0.0, **kw)
    with pytest.raises(ValueError, match="measure"):
        paths.simulate_paths(100.0, 1.0, 4, 8, measure="QQ", **kw)
    with pytest.raises(ValueError, match="measure"):
        D.check_chain(S0, [K0], [T0], [O.bs(S0, K0, T0, R0, SIG0, Q0)], r=R0, q=Q0, measure="X")


# --------------------------------------------------------------------------------------------- #
# units, read-only containers, Python scalars, no gamma_usd
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", LABELLED)
def test_units_cover_every_numeric_field(objs, key):
    o = objs[key]
    units = o.units
    assert isinstance(units, Mapping) and units, key
    assert all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in units.items())
    missing = []
    for f in dataclasses.fields(o):
        if f.name in NON_VALUE_FIELDS:
            continue
        v = getattr(o, f.name)
        kind = _numeric_kind(v)
        if kind is None:
            continue
        if kind == "mapping":
            if f.name not in units and not all(k in units or f"{f.name}.{k}" in units for k in v):
                missing.append(f.name)
        elif f.name not in units:
            missing.append(f.name)
    assert not missing, f"{key}: numeric fields without a units entry: {missing}"


@pytest.mark.parametrize("key", LABELLED + UNITS_ONLY)
def test_containers_are_read_only_and_scalars_are_python_types(objs, key):
    o = objs[key]
    for f in dataclasses.fields(o):
        v = getattr(o, f.name)
        assert not isinstance(v, np.generic), f"{key}.{f.name} is a numpy scalar {type(v)}"
        assert not isinstance(v, dict), f"{key}.{f.name} is a mutable dict"
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f"{key}.{f.name} is a writeable array"
        if f.name in ("units", "measures", "diagnostics") and v is not None:
            assert isinstance(v, MappingProxyType), f"{key}.{f.name} is not read-only"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(o, dataclasses.fields(o)[0].name, None)


def _walk_keys(x, depth=0):
    if depth > 3:
        return
    if isinstance(x, Mapping):
        for k, v in x.items():
            yield str(k)
            yield from _walk_keys(v, depth + 1)


@pytest.mark.parametrize("key", LABELLED + UNITS_ONLY)
def test_no_gamma_usd_anywhere(objs, key):
    o = objs[key]
    names = [f.name for f in dataclasses.fields(o)]
    keys = list(_walk_keys(getattr(o, "units", {}))) + list(_walk_keys(getattr(o, "measures", {})))
    keys += list(_walk_keys(getattr(o, "diagnostics", {}) or {}))
    keys += list(_walk_keys(getattr(o, "greeks", None) or {}))
    assert not [n for n in names + keys if "gamma_usd" in n.lower()], key


# --------------------------------------------------------------------------------------------- #
# PricingResult producers: measure and model_id (contract §0.5 table)
# --------------------------------------------------------------------------------------------- #
PRICERS = {
    "knock_out_call_mc:bridge:weighted": (
        lambda: paths.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=4,
                                        n_paths=200), "paths:knock_out_call:bridge:weighted"),
    "knock_out_call_mc:discrete:sampled": (
        lambda: paths.knock_out_call_mc(100.0, 100.0, 1.0, 0.05, 0.25, 0.02, H=90.0, n_steps=4,
                                        n_paths=200, bridge=False, estimator="sampled"),
        "paths:knock_out_call:discrete:sampled"),
    "price_generalized": (lambda: price_generalized(100.0, 100.0, math.exp(-0.05), 0.04, greeks=True,
                                                    tau=1.0), "black_scholes:generalized"),
    "perpetual_american_put": (lambda: perpetuals.perpetual_american_put(100.0, 100.0, 0.05, 0.3,
                                                                         greeks=True),
                               "merton73:perpetual_put"),
    "perpetual_american_put_q": (lambda: perpetuals.perpetual_american_put_q(
        100.0, 100.0, 0.05, 0.3, 0.02, greeks=True), "merton73:perpetual_put_q"),
    "perpetual_call_constant_dividend": (lambda: perpetuals.perpetual_call_constant_dividend(
        100.0, 100.0, 0.05, 0.3, 3.0, greeks=True), "merton73:perpetual_call_const_div"),
    "callable_warrant_perpetual": (lambda: perpetuals.callable_warrant_perpetual(100.0, 50.0, 50.0),
                                   "merton73:callable_warrant"),
    "down_and_out_call": (lambda: barriers.down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, b=0.9,
                                                             greeks=True), "merton73:down_and_out"),
    "perpetual_down_and_out_call": (lambda: barriers.perpetual_down_and_out_call(
        100.0, 100.0, 0.05, 0.3, b=0.7), "merton73:perpetual_down_and_out"),
    "escrowed_binomial_price": (lambda: exercise.escrowed_binomial_price(
        150.0, 100.0, 1.0, 0.05, 0.3, dividends=DividendSchedule([0.5], [3.0]), steps=101),
        "binomial:crr_escrowed"),
}


@pytest.mark.parametrize("name", sorted(PRICERS))
def test_new_pricers_label_measure_q_and_their_model_id(name):
    fn, model_id = PRICERS[name]
    res = fn()
    assert isinstance(res, PricingResult)
    assert res.measure == "Q" and validate_measure(res.measure) == "Q"
    assert res.model_id == model_id
    assert type(res.price) is float and np.isfinite(res.price)
    if res.greeks is not None:
        g = res.greeks
        assert g.vega_kind == "sigma"
        assert "gamma_usd" not in (g.extras or {})
