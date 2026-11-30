"""Phase 8 result types: measure labels, units, dataclass flags, persistence records (lead integration test,
gate G10).

Written from the Phase 8 interface contract §0.2 (D-measure), §0.5 (label table, dataclasses) and §11
("tests/infra/test_p8_labels.py"): a smoke run of every new result type, built through the public APIs with small
deterministic inputs, checks

* exactly one of ``measure`` / ``measures`` (single-or-mixed rule), each label valid under
  ``dlab.core.result.validate_measure``; ``measures`` keys name fields of the object (or a documented non-field
  output, below) and map to non-empty tuples of valid labels;
* the label VALUES of the §0.5 table, type by type (incl. the new sanctioned mixed tuples: identification
  loadings, regimes, shadow surfaces, V4, VaR, the panel / pair maps);
* a ``units`` entry for every numeric field of every type that carries a ``units`` mapping;
* ``@dataclass(frozen=True, kw_only=True, eq=False)`` on every result type and every plot-data type; the §0.5
  value types without arrays (``PrimeQuote``, ``NodeSpec``, ``EdgeSpec``) keep ``eq=True``;
* every ``to_record()`` (``VaRResult``, ``FrontierResult``, ``IdentificationReport``) is plain JSON
  (``json.dumps(allow_nan=False)``) and carries a valid ``measure`` / ``measures`` entry;
* the measure-free exemptions **by name only**: the graph objects (``RelationshipGraph``, ``EdgeVerdict`` with
  ``measure=None``; ``KSStatement`` and the ``DgGraphData`` plot data, which carry no label — pure probability
  law facts) and ``NormalScenarioGrid`` (a deterministic scenario specification, no measure field).

G10 notes (recorded in the lead report, not weakening any rule):

* **Documented non-field ``measures`` keys.** ``PairSet.measures`` labels the per-horizon pair fields (the keys of
  ``pairs[h]``: ``dS``, ``dsigma``, ``dV``, ``y`` and the Greek columns), which are not dataclass fields (B6
  report). ``AttributionPanel`` / ``IdentificationReport`` / VaR keys are checked against the fields and the
  documented extras in ``DOCUMENTED_NON_FIELD_KEYS``.
* **Types without a ``units`` field.** ``NodeSpec`` / ``EdgeSpec`` / ``KSStatement`` / ``RelationshipGraph`` /
  ``EdgeVerdict`` (pure probability facts, no physical unit) are exempt by name in ``NO_UNITS_FIELD``.

Sources: Phase 8 interface contract §0.2 (D-measure), §0.3 BA3, MV6, ID8, VR2, §0.5 (label table, dataclasses,
exemptions), §11; docs/conventions.md §4 (measure vocabulary); AGENTS.md "Every new result carries a measure label
... every sensitivity states its kind/unit".
"""
from __future__ import annotations

import dataclasses
import importlib
import json
import warnings
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.result import validate_measure
from dlab.tests.infra.test_p5_labels import NON_VALUE_FIELDS, _numeric_kind

A = 252.0
T30 = 30.0 / DAYS_PER_YEAR

#: every Phase 8 module whose public dataclasses are result / plot-data types
P8_TYPE_MODULES = (
    "dlab.models.bachelier", "dlab.bachelier.primes", "dlab.bachelier.first_passage", "dlab.bachelier.strategies",
    "dlab.meanvar.types", "dlab.statarb.factors", "dlab.statarb.cointegration", "dlab.econometrics.regression",
    "dlab.greeks.regimes", "dlab.distributions.catalog", "dlab.distributions.relationships",
    "dlab.distributions.sampling", "dlab.attribution.panel", "dlab.attribution.identification",
    "dlab.exposure.p_scenarios",
    "dlab.viz.bachelier", "dlab.viz.meanvar", "dlab.viz.heston93", "dlab.viz.mc_lab", "dlab.viz.statarb",
    "dlab.viz.identification", "dlab.viz.greeks", "dlab.viz.dgraph", "dlab.viz.volforecast", "dlab.viz.risk",
)
#: the Phase 8 types appended to an existing module (not in that module's earlier phases)
P8_APPENDED_TYPES = (("dlab.models.heston", "LogReturnCumulants"), ("dlab.models.heston", "LogReturnDensity"),
                     ("dlab.econometrics.regression", "MultiOLS"))
#: types in the scanned modules that predate Phase 8 (not re-checked here)
PRE_P8 = {("dlab.econometrics.regression", "OLSResult"), ("dlab.econometrics.regression", "RollingOLS")}
#: §0.5 value types without arrays (eq=True allowed)
VALUE_TYPES = {"PrimeQuote", "NodeSpec", "EdgeSpec"}
#: §0.5 measure-free exemptions, by name only
MEASURE_FREE = {"RelationshipGraph", "EdgeVerdict", "KSStatement", "NormalScenarioGrid", "NodeSpec", "EdgeSpec",
                "DgGraphData"}
#: pure probability facts without a units mapping
NO_UNITS_FIELD = {"NodeSpec", "EdgeSpec", "KSStatement", "RelationshipGraph", "EdgeVerdict"}
#: dimensionless counts / configuration (no physical unit): ``n_*`` fields, R3 seeds, index counts, flags
COUNT_FIELDS = {"seed", "n", "k", "m", "overlap", "ddof", "window", "cap", "k_plain"}
#: §0.5 / ID8 labels of outputs that are not dataclass fields
DOCUMENTED_NON_FIELD_KEYS: dict[str, set[str]] = {}


def _p8_dataclasses() -> list[tuple[str, str]]:
    out = []
    for mod in P8_TYPE_MODULES:
        m = importlib.import_module(mod)
        for name in m.__all__:
            obj = getattr(m, name)
            if isinstance(obj, type) and dataclasses.is_dataclass(obj) and (mod, name) not in PRE_P8:
                out.append((mod, name))
    return out + list(P8_APPENDED_TYPES)


ALL_TYPES = _p8_dataclasses()


# --------------------------------------------------------------------------------------------- #
# smoke objects (small deterministic inputs through the public APIs)
# --------------------------------------------------------------------------------------------- #
def build_objects() -> dict[str, object]:
    """One instance of every Phase 8 library result type (and a few variants); keys name the type."""
    from dlab import bachelier as B
    from dlab import meanvar as MV
    from dlab.attribution import identification as ID
    from dlab.attribution import panel as PN
    from dlab.attribution import synthetic as SY
    from dlab.distributions import relationships as REL
    from dlab.distributions import sampling as SMP
    from dlab.econometrics import regression as RG
    from dlab.exposure import p_scenarios as PS
    from dlab.greeks import regimes as RE
    from dlab.models import bachelier as MB
    from dlab.models import heston as H
    from dlab.statarb import cointegration as CO
    from dlab.statarb import factors as FA
    from dlab.tests.risk.test_shock_adapters import ONE_DAY, UND, call_book, garch_sim, snapshot

    o: dict[str, object] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        # Bachelier kernel and lab
        o["price_forward"] = MB.price_forward(100.0, 101.0, 0.5, 12.0, greeks=True)
        o["price_spot"] = MB.price(100.0, 101.0, 0.5, 0.03, 12.0, 0.01, greeks=True)
        o["NormalScenarioGrid"] = MB.normal_scenario_grid(100.0, 12.0, level_shifts=[-5.0, 0.0, 5.0],
                                                          vol_shifts=[-2.0, 0.0, 2.0])
        o["AtmResult"] = B.atm_quantities(20.0, T30)
        o["PrimeQuote"] = B.prime(25.0, 20.0, T30)
        o["CallOfMoreResult"] = B.call_of_more(2, 20.0, T30)
        o["FirstPassageResult"] = B.first_passage.first_passage(5.0, 20.0, T30)
        o["TakeProfitResult"] = B.take_profit(5.0, 20.0, T30)
        # meanvar
        mu = np.array([0.06, 0.08, 0.11, 0.07])
        sd = np.array([0.10, 0.15, 0.22, 0.12])
        corr = np.array([[1.0, 0.3, 0.2, 0.1], [0.3, 1.0, 0.4, 0.2], [0.2, 0.4, 1.0, 0.3], [0.1, 0.2, 0.3, 1.0]])
        inp = MV.MeanVarInputs.from_moments(mu, corr * np.outer(sd, sd), assets=("a", "b", "c", "d"))
        o["MeanVarInputs"] = inp
        rng = np.random.default_rng(3)
        o["MeanVarInputs_returns"] = MV.MeanVarInputs.from_returns(rng.normal(0.001, 0.01, (200, 3)))
        o["PortfolioStats"] = MV.portfolio_stats(np.full(4, 0.25), inp)
        o["FrontierPoint"] = MV.gmv(inp)
        o["FrontierResult"] = MV.efficient_frontier(inp, n_points=6)
        o["AnalyticFrontier"] = MV.unconstrained_frontier(inp)
        o["TwoAssetResult"] = MV.two_asset(0.1, 0.2, 0.3, mu1=0.05, mu2=0.08)
        o["GeometryResult"] = MV.three_asset(MV.MeanVarInputs.from_moments(mu[:3], (corr * np.outer(sd, sd))[:3, :3]))
        # Heston (1993) utilities
        hp = H.HESTON93_TABLE1
        o["LogReturnCumulants"] = H.log_return_cumulants(0.5, params=hp)
        o["LogReturnDensity"] = H.log_return_density(np.array([-0.1, 0.0, 0.1]), 0.5, params=hp)
        # statarb
        R = rng.normal(0.0, 0.01, (300, 12)) + rng.normal(0.0, 0.01, (300, 1))
        pca = FA.corr_pca(R)
        o["CorrPCA"] = pca
        o["FactorCount"] = FA.n_factors(pca.eigenvalues, 300, n_assets=12)
        ep = FA.eigenportfolios(pca, 2)
        o["Eigenportfolios"] = ep
        F = FA.factor_returns(R, ep)
        o["Alignment"] = FA.align_eigenvectors(pca.eigenvectors[:, :2], pca.eigenvectors[:, :2])
        o["FactorResiduals"] = FA.factor_residuals(R, F)
        X = np.zeros(400)
        for t in range(1, 400):
            X[t] = 0.9 * X[t - 1] + rng.normal(0.0, 0.1)
        o["OUFit"] = CO.ou_from_ar1(X)
        rs = CO.rolling_s_score(R[:, :3], F, window=60)
        o["RollingSScore"] = rs
        o["BandSignals"] = CO.band_signals(rs.s[:, 0])
        x = np.cumsum(rng.normal(0.0, 1.0, 300)) + 100.0
        o["GateResult"] = CO.cointegration_gate(1.5 * x + rng.normal(0.0, 0.5, 300), x)
        o["MultiOLS"] = RG.ols_multi(R[:, :3], F)
        # regimes and shadow surfaces
        o["RegimeMap"] = RE.regime_map([7400.0, 7500.0, 7600.0], 7500.0, 0.0, 0.18, sessions_grid=[1.0, 5.0, 20.0],
                                       d=2.25)
        o["RegimeTimeline"] = RE.regime_timeline(7125.0, 7500.0, 0.0, 0.18, sessions=np.arange(1.0, 61.0))
        from dlab.greeks import surfaces as SF
        o["shadow_surfaces"] = SF.option_shadow_surface([95.0, 100.0, 105.0], 100.0, 0.25, 0.0, 0.2,
                                                        spot_vol_beta=-0.8, y_grid=[0.1, 0.25])
        # graph
        o["RelationshipGraph"] = REL.relationship_graph()
        o["NodeSpec"] = o["RelationshipGraph"].nodes[0] if isinstance(o["RelationshipGraph"].nodes, tuple) else (
            next(iter(o["RelationshipGraph"].nodes.values())))
        o["EdgeSpec"] = next(iter(REL.EDGES.values())) if isinstance(REL.EDGES, Mapping) else REL.EDGES[0]
        o["KSStatement"] = next(iter(REL.KS_STATEMENTS.values()))
        o["EdgeVerdict"] = SMP.verify_edge(14, n=2000, seed=1)
        # Track A
        lin = SY.simulate_linear_spot_vol_world(s=-0.8, sigma0=0.18, eta_sd=0.0, r=0.0, q=0.0, S0=100.0,
                                                moves=(-0.01, 0.01, 0.02), moneyness=(0.95, 1.0, 1.05),
                                                taus_sessions=(10.0, 30.0), dt=1 / A)
        o["AttributionPanel"] = lin
        ps = PN.build_pairs(lin, horizons=("1d",), moneyness_edges=[0.9, 0.975, 1.025, 1.1],
                            maturity_edges=[0.0, 0.1, 1.0])
        o["PairSet"] = ps
        o["IdentificationReport"] = ID.identify(ps, regressions=("R2", "R6"), cov="classical", spot_vol_beta=-0.8)
        o["PairSet_planted"] = SY.planted_exposure_panel(loadings=np.array([[1.0, 0.5], [0.8, 0.0]]), n_per_bucket=50,
                                                         noise_sd=0.1, seed=1)
        # VaR
        sim = garch_sim(1, 2000, seed=5)
        sample = PS.shocks_from_garch(sim, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
        o["PShockSample"] = sample
        o["VaRResult"] = PS.var_report(call_book(), snapshot(), sample, financing="premium")
    return o


@pytest.fixture(scope="module")
def objs() -> dict[str, object]:
    return build_objects()


LABELLED = ("price_forward", "price_spot", "AtmResult", "PrimeQuote", "CallOfMoreResult", "FirstPassageResult",
            "TakeProfitResult", "MeanVarInputs", "MeanVarInputs_returns", "PortfolioStats", "FrontierPoint",
            "FrontierResult", "AnalyticFrontier", "TwoAssetResult", "GeometryResult", "LogReturnCumulants",
            "LogReturnDensity", "CorrPCA", "FactorCount", "Eigenportfolios", "Alignment", "FactorResiduals",
            "OUFit", "RollingSScore", "BandSignals", "GateResult", "MultiOLS", "RegimeMap", "RegimeTimeline",
            "AttributionPanel", "PairSet", "IdentificationReport", "PairSet_planted", "PShockSample", "VaRResult")
DATACLASS_OBJECTS = tuple(k for k in LABELLED if not k.startswith("price_"))


def _type_key(key: str) -> str:
    return key.split("_")[0] if key.endswith(("_returns", "_planted")) else key


# --------------------------------------------------------------------------------------------- #
# dataclass flags
# --------------------------------------------------------------------------------------------- #
def test_the_type_scan_is_not_vacuous():
    names = {n for _, n in ALL_TYPES}
    for must in ("NormalScenarioGrid", "FrontierResult", "VaRResult", "PShockSample", "IdentificationReport",
                 "RegimeMap", "RelationshipGraph", "EdgeVerdict", "OUFit", "LogReturnDensity", "MultiOLS",
                 "BaHedgingData", "MvFrontierData", "H93Fig1Data", "McSeLadderData", "SaHedgeTrackingData",
                 "IdPowerData", "GkShadowData", "DgD5Data", "VfDashboardData", "RiskVarFanData"):
        assert must in names, must
    assert len(ALL_TYPES) >= 80, len(ALL_TYPES)


@pytest.mark.parametrize("mod,name", ALL_TYPES, ids=[f"{m.rsplit('.', 1)[-1]}.{n}" for m, n in ALL_TYPES])
def test_types_are_frozen_kw_only_and_eq_false_unless_value_types(mod, name):
    cls = getattr(importlib.import_module(mod), name)
    params = cls.__dataclass_params__
    assert params.frozen, f"{name} is not frozen"
    assert all(f.kw_only for f in dataclasses.fields(cls)), f"{name} is not kw_only"
    if name in VALUE_TYPES:
        for f in dataclasses.fields(cls):
            assert "ndarray" not in str(f.type), (name, f.name)
    else:
        assert params.eq is False, f"{name} must be eq=False (contract §0.5)"


def test_value_types_compare_by_value(objs):
    from dlab import bachelier as B
    from dlab.distributions import catalog, relationships
    assert B.prime(25.0, 20.0, T30) == objs["PrimeQuote"]
    edges = relationships.EDGES
    e0 = next(iter(edges.values())) if isinstance(edges, Mapping) else edges[0]
    n0 = next(iter(catalog.NODES.values())) if isinstance(catalog.NODES, Mapping) else catalog.NODES[0]
    assert e0 == objs["EdgeSpec"] and hash(e0)
    assert dataclasses.replace(n0) == n0 and hash(n0) == hash(dataclasses.replace(n0))


# --------------------------------------------------------------------------------------------- #
# labels: single-or-mixed rule
# --------------------------------------------------------------------------------------------- #
def _check_single_or_mixed(key: str, o) -> None:
    names = {f.name for f in dataclasses.fields(o)}
    has_measure, has_measures = "measure" in names, "measures" in names
    if not (has_measure or has_measures) and isinstance(getattr(type(o), "measure", None), property):
        # PShockSample: the label is the field ``distribution_measure``, exposed as the ``measure`` property
        assert validate_measure(o.measure) == o.measure, (key, o.measure)
        return
    assert has_measure or has_measures, f"{key}: no measure / measures field"
    m = getattr(o, "measure", None) if has_measure else None
    ms = getattr(o, "measures", None) if has_measures else None
    populated_ms = isinstance(ms, Mapping) and len(ms) > 0
    assert (m is not None) != populated_ms, f"{key}: exactly one of measure / measures (measure={m!r})"
    if m is not None:
        assert isinstance(m, str) and validate_measure(m) == m, (key, m)
        return
    allowed = names | DOCUMENTED_NON_FIELD_KEYS.get(_type_key(key), set())
    if _type_key(key) == "PairSet":      # ID8: per-horizon pair fields (keys of pairs[h]), not dataclass fields
        for h in o.horizons:
            allowed |= set(o.pairs[h])
    for field, labels in ms.items():
        assert field in allowed, f"{key}.measures key {field!r} names no field"
        assert isinstance(labels, tuple) and labels, (key, field)
        for lab in labels:
            assert validate_measure(lab) == lab, (key, field, lab)


@pytest.mark.parametrize("key", DATACLASS_OBJECTS)
def test_measure_xor_measures_and_every_label_is_valid(objs, key):
    _check_single_or_mixed(key, objs[key])


def test_bachelier_pricers_are_labelled(objs):
    for key, mid in (("price_forward", "bachelier:forward"), ("price_spot", "bachelier")):
        r = objs[key]
        assert (r.measure, r.model_id) == ("Q-model:bachelier", mid), key
        assert r.greeks.vega_kind == "normal_sigma", key
        assert r.diagnostics["greek_space"] == ("forward" if key == "price_forward" else "spot")


def test_contract_label_values(objs):
    """The §0.5 table, type by type."""
    o = objs
    for key in ("AtmResult", "PrimeQuote", "CallOfMoreResult", "FirstPassageResult", "TakeProfitResult"):
        assert o[key].measure == "Q-model:bachelier", key
    for key in ("MeanVarInputs", "MeanVarInputs_returns", "PortfolioStats", "FrontierPoint", "FrontierResult",
                "AnalyticFrontier", "TwoAssetResult", "GeometryResult"):
        assert o[key].measure == "P", key
    for key in ("LogReturnCumulants", "LogReturnDensity"):
        assert o[key].measure == "Q-model:heston", key
    for key in ("CorrPCA", "FactorCount", "Eigenportfolios", "Alignment", "FactorResiduals", "OUFit",
                "RollingSScore", "BandSignals", "GateResult", "MultiOLS"):
        assert o[key].measure == "P", key
    # regimes: Greeks Q, declared sigma_sigma a P assumption (mixed) for the map; the timeline is Greeks only
    rm = o["RegimeMap"].measures
    assert set().union(*rm.values()) == {"Q", "P"}, dict(rm)
    assert o["RegimeTimeline"].measure == "Q"          # B7 deviation: no P input enters the timeline
    # Track A (ID8)
    pan = o["AttributionPanel"].measures
    assert dict(pan) == {"S": ("P",), "V": ("Q",), "iv": ("Q",)}, dict(pan)
    pm = o["PairSet"].measures
    for f in ("delta", "gamma", "vega", "theta"):
        assert pm[f] == ("Q",), (f, pm[f])
    assert pm["dS"] == ("P",) and pm["y"] == ("Q", "P")
    assert set().union(*o["PairSet_planted"].measures.values()) == {"P"}
    rep = o["IdentificationReport"].measures
    assert ("Q", "P") in set(rep.values()), dict(rep)
    assert all(set(v) <= {"Q", "P"} for v in rep.values()), dict(rep)
    # VaR: distribution P label x pricing measures
    s = o["PShockSample"]
    assert s.distribution_measure in ("P",) or s.distribution_measure.startswith("P-forecast:"), s
    v = o["VaRResult"]
    assert v.distribution_measure == s.distribution_measure
    for f in ("var", "es"):
        assert v.measures[f][0] == s.distribution_measure and "Q" in v.measures[f][1:], (f, v.measures[f])
    # shadow surfaces: shadow fields -> (greeks measure, beta label)
    for key, surf in o["shadow_surfaces"].items():
        labs = surf.measures if hasattr(surf, "measures") else None
        assert labs is not None, key
        flat = set().union(*labs.values()) if isinstance(labs, Mapping) else set(labs)
        assert {"Q", "P"} <= flat, (key, labs)


def test_measure_free_exemptions_are_by_name(objs):
    g, v = objs["RelationshipGraph"], objs["EdgeVerdict"]
    assert g.measure is None and v.measure is None
    assert "measure" not in {f.name for f in dataclasses.fields(objs["KSStatement"])}
    grid = objs["NormalScenarioGrid"]
    names = {f.name for f in dataclasses.fields(grid)}
    assert "measure" not in names and "measures" not in names
    # the exemption list names only types that exist and nothing labelled slips in
    existing = {n for _, n in ALL_TYPES}
    assert MEASURE_FREE <= existing, MEASURE_FREE - existing
    for mod, name in ALL_TYPES:
        if name in MEASURE_FREE:
            continue
        cls = getattr(importlib.import_module(mod), name)
        flds = {f.name for f in dataclasses.fields(cls)}
        if name == "PShockSample":      # §0.5 "its generator's P label": distribution_measure + a measure property
            assert "distribution_measure" in flds and isinstance(cls.measure, property)
            continue
        assert flds & {"measure", "measures"}, f"{name} carries no measure field and is not an exemption"


# --------------------------------------------------------------------------------------------- #
# units, read-only containers, Python scalars
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", DATACLASS_OBJECTS + ("NormalScenarioGrid",))
def test_units_cover_every_numeric_field(objs, key):
    o = objs[key]
    units = o.units
    assert isinstance(units, Mapping) and units, key
    missing = []
    for f in dataclasses.fields(o):
        if f.name in NON_VALUE_FIELDS or f.name.startswith("_") or f.name in COUNT_FIELDS \
                or f.name.startswith("n_"):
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


@pytest.mark.parametrize("key", DATACLASS_OBJECTS + ("NormalScenarioGrid",))
def test_arrays_and_mappings_are_read_only_and_scalars_are_python(objs, key):
    o = objs[key]
    for f in dataclasses.fields(o):
        v = getattr(o, f.name)
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f"{key}.{f.name} is writeable"
        elif isinstance(v, Mapping) and f.name in ("measures", "units", "diagnostics"):
            assert isinstance(v, MappingProxyType), f"{key}.{f.name} is not read-only"
        elif isinstance(v, np.generic):
            raise AssertionError(f"{key}.{f.name} is a numpy scalar {type(v).__name__}")


# --------------------------------------------------------------------------------------------- #
# persistence records
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", ("VaRResult", "FrontierResult", "IdentificationReport"))
def test_to_record_is_plain_json_with_a_valid_label(objs, key):
    rec = objs[key].to_record()
    assert isinstance(rec, dict)
    text = json.dumps(rec, allow_nan=False)
    back = json.loads(text)
    has_m, has_ms = "measure" in back, "measures" in back
    assert has_m or has_ms, f"{key}: a record without a measure tag"
    if has_m and back["measure"] is not None:
        assert validate_measure(back["measure"]) == back["measure"]
    if has_ms and back["measures"]:
        for field, labels in back["measures"].items():
            for lab in labels:
                assert validate_measure(lab) == lab, (key, field, lab)


# --------------------------------------------------------------------------------------------- #
# plot data (FG1): cheap default builders, labelled and unit-complete
# --------------------------------------------------------------------------------------------- #
def _cheap_plot_data():
    from dlab.viz import bachelier as VB
    from dlab.viz import dgraph as VD
    from dlab.viz import greeks as VG
    from dlab.viz import identification as VI
    return {
        "BaCarryData": lambda: VB.ba_fig1_2_data(),
        "BaForwardPayoffData": lambda: VB.ba_fig3_data(),
        "BaPrimePayoffData": lambda: VB.ba_fig4_6_data(),
        "BaPrimeDensityData": lambda: VB.ba_fig5_data(),
        "BaAbsorbedData": lambda: VB.ba_fig11_data(),
        "BaDensityFanData": lambda: VB.ba_density_fan_data(),
        "BaBsComparisonData": lambda: VB.ba_bs_comparison_data(),
        "IdPowerData": lambda: VI.id_power_data(),
        "GkAtlasData": lambda: VG.gk_atlas_data(),
        "GkTimelineData": lambda: VG.gk_timeline_data(),
        "GkFlipMapData": lambda: VG.gk_flip_map_data([7400.0, 7500.0, 7600.0], 7500.0, 0.0, 0.18,
                                                     sessions_grid=[1.0, 5.0, 20.0], d=2.25),
        "DgGraphData": lambda: VD.dg_graph_data(),
    }


@pytest.mark.parametrize("name", sorted(_cheap_plot_data()))
def test_plot_data_labels_and_units(name):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        d = _cheap_plot_data()[name]()
    assert type(d).__name__ == name
    names = {f.name for f in dataclasses.fields(d)}
    assert "caption" in names and "units" in names, name
    if name in MEASURE_FREE:
        ms = getattr(d, "measures", None)
        assert getattr(d, "measure", None) is None and not ms, name
        return
    _check_single_or_mixed(name, d)
