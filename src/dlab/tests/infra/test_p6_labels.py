"""Phase 6 result types: measure labels, units, dataclass flags (lead integration test, gate G10).

Written from the Phase 6 interface contract §0.5 and §11 ("tests/infra/test_p6_labels.py"): a smoke run of
every new result type, built through the public package exports with small seeded inputs, checks

* exactly one of ``measure`` / ``measures`` (single-or-mixed rule), each label valid under
  ``dlab.core.result.validate_measure``; ``measures`` keys name fields of the object and map to non-empty
  tuples of valid labels;
* the label VALUES of the §0.5 table (econometrics and roughvol estimates "P"; fits, filters and GARCH
  simulations "P"; forecasts "P-forecast:<model_id>"; evaluator / MZ / DM / VRP / backtest mixed tuples;
  law prices "Q-model:law:<name>"; shadow Greeks (pricer label,) / ("P",) / (pricer label, "P");
  QuoteLadder ("traded",) nodes and ("Q-model-free",) interpolants; LadderPricer
  "Q-model:quote_ladder_sticky_strike");
* a ``units`` entry for every numeric field; no ``gamma_usd`` anywhere;
* ``@dataclass(frozen=True, kw_only=True, eq=False)`` on every result type (the §0.5 value /
  specification types keep ``eq=True`` and are exempt), read-only arrays and mappings, Python scalars;
* the "none" types of §0.5 (``KernelWeights``, ``TableC1``) carry no label and are checked for units only;
  the laws carry no label (they are specifications; see the note in ``test_laws_carry_no_label``);
* every ``ForecastResult`` produced by a Phase 6 forecaster or provider is labelled
  ``"P-forecast:" + model_id``.

Sources: Phase 6 interface contract §0.2 (D-measure), §0.5, §11; docs/conventions.md §4 (measure
vocabulary); AGENTS.md "Every new result carries a measure label ... every sensitivity states its kind/unit".
"""
from __future__ import annotations

import dataclasses
import importlib
from collections.abc import Mapping
from types import MappingProxyType

import numpy as np
import pytest

from dlab import distributions as Di
from dlab import econometrics as E
from dlab import measures as M
from dlab import roughvol as R
from dlab import volforecast as V
from dlab.core.result import PricingResult, validate_measure
from dlab.data import ReturnSeries, synthetic
from dlab.greeks import bsm
from dlab.greeks import shadow as SH
from dlab.greeks import surfaces as SF
from dlab.roughvol import benchmarks as RB
from dlab.roughvol import forecast as RF
from dlab.roughvol import longmemory as RL
from dlab.structures.ladder import LadderPricer, QuoteLadder
from dlab.tests._p6_oracle import evaluation as OEV
from dlab.tests._p6_oracle import greeks_ladder as OGL
from dlab.tests.infra.test_p5_labels import NON_VALUE_FIELDS, _numeric_kind, _walk_keys
from dlab.volforecast import garch as G

#: contract §0.5: result types (module, class): frozen, kw_only, eq=False
RESULT_TYPES = (
    ("dlab.econometrics._result", "StatTestResult"), ("dlab.econometrics.regression", "OLSResult"),
    ("dlab.econometrics.regression", "RollingOLS"), ("dlab.econometrics.covariance", "LongRunCov"),
    ("dlab.econometrics.covariance", "EWMACov"), ("dlab.econometrics.covariance", "PSDRepair"),
    ("dlab.econometrics.garch_spec", "SpecSearchResult"),
    ("dlab.econometrics.timeseries_tests", "YuleWalker"),
    ("dlab.volforecast.base", "ForecastResult"), ("dlab.volforecast.base", "FitResult"),
    ("dlab.volforecast.base", "FilterResult"), ("dlab.volforecast.garch", "SimulatedGarch"),
    ("dlab.volforecast.evaluation", "RollingForecasts"),
    ("dlab.volforecast.evaluation", "EvaluationResult"),
    ("dlab.volforecast.evaluation", "MZResult"), ("dlab.volforecast.evaluation", "DMResult"),
    ("dlab.volforecast.vrp", "VRPResult"), ("dlab.volforecast.vrp", "VRPRows"),
    ("dlab.distributions.smile", "LawSmile"), ("dlab.distributions.smile", "LawComparison"),
    ("dlab.roughvol.fbm", "FGNPaths"), ("dlab.roughvol.rfsv", "RFSVPaths"),
    ("dlab.roughvol.rfsv", "DailyProxy"), ("dlab.roughvol.scaling", "ScalingFit"),
    ("dlab.roughvol.longmemory", "VTScan"), ("dlab.roughvol.longmemory", "ACFBands"),
    ("dlab.roughvol.longmemory", "CovStructure"), ("dlab.roughvol.adapters", "PreparedRV"),
    ("dlab.roughvol.benchmarks", "ARFit"), ("dlab.roughvol.benchmarks", "HARFit"),
    ("dlab.roughvol.forecast", "KernelWeights"), ("dlab.roughvol.bias", "TableC1"),
    ("dlab.roughvol.forecast", "KernelPrediction"), ("dlab.roughvol.evaluate", "BacktestTable"),
    ("dlab.greeks.surfaces", "GreekSurface"), ("dlab.greeks.shadow", "ShadowGreeks"),
    ("dlab.greeks.shadow", "SpotVolBeta"), ("dlab.structures.ladder", "QuoteLadder"),
)
#: contract §0.5: value / specification types without ndarray fields (default eq=True, exempt)
VALUE_TYPES = (
    ("dlab.volforecast.garch", "GarchSpec"), ("dlab.distributions.laws", "Normal"),
    ("dlab.distributions.laws", "Laplace"), ("dlab.distributions.laws", "StudentT"),
    ("dlab.distributions.laws", "TruncatedStudentT"),
    ("dlab.distributions.laws", "PoissonNormalMixture"), ("dlab.distributions.laws", "Cauchy"),
    ("dlab.volforecast.providers", "ConstantVarianceProvider"),
)
GARCH_PARAMS = {"omega": 1e-6, "alpha[1]": 0.08, "beta[1]": 0.90}
MOCK = OGL.MOCK


def _cls(mod: str, name: str) -> type:
    return getattr(importlib.import_module(mod), name)


# --------------------------------------------------------------------------------------------- #
# smoke objects (built once per module; small seeded inputs)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def objs() -> dict[str, object]:
    out: dict[str, object] = {}
    rng = np.random.default_rng(20261125)
    n = 400
    x = rng.standard_normal(n)
    X = np.column_stack([np.ones(n), rng.standard_normal(n), rng.standard_normal(n)])
    y = X @ np.array([0.1, 0.5, -0.2]) + rng.standard_normal(n)
    ols = E.ols(y, X)
    out["OLSResult"] = ols
    out["RollingOLS"] = E.rolling_ols(y, X[:, 1], window=50)
    out["LongRunCov"] = E.long_run_cov(x, 3)
    out["EWMACov"] = E.ewma_cov(X[:, 1:])
    out["PSDRepair"] = E.psd_repair(np.array([[1.0, 0.9, -0.9], [0.9, 1.0, 0.9], [-0.9, 0.9, 1.0]]))
    out["StatTestResult_adf"] = E.adf(np.cumsum(x))
    out["StatTestResult_wald"] = E.wald_test(ols, np.array([[0.0, 1.0, 0.0]]))
    out["YuleWalker"] = E.yule_walker(x, 2)
    rets = np.asarray(OEV.simulate_garch11(1e-6, 0.08, 0.9, 600, np.random.default_rng(7))[0])
    out["SpecSearchResult"] = E.spec_search(rets, p_grid=(1,), q_grid=(1,))
    # distributions
    law = Di.Laplace()
    K3 = np.array([90.0, 100.0, 110.0])
    out["law_price"] = Di.law_price(100.0, 110.0, 0.5, 0.03, 0.2, 0.01, law=law)
    out["LawSmile"] = Di.law_smile(law, 100.0, K3, 0.5, 0.03, 0.2, 0.01)
    out["LawComparison"] = Di.compare_laws([Di.Normal(), law], 100.0, K3, 0.5, 0.03, 0.2, 0.01,
                                           density_points=41)
    # volforecast
    fit = G.fit(rets)
    out["FitResult"] = fit
    out["FilterResult"] = V.ewma_variance(rets)
    out["ForecastResult"] = G.forecast(fit, 5)
    out["SimulatedGarch"] = G.simulate(V.GarchSpec(), GARCH_PARAMS, 50)
    dates = np.busday_offset("2024-01-02", np.arange(len(rets)), roll="forward")
    rs = ReturnSeries(dates.astype("datetime64[D]"), rets)
    out["returns_series"] = rs
    fcs = [V.EWMAForecaster(), V.ParamForecaster(V.GarchSpec(), GARCH_PARAMS, forecaster_id="true")]
    out["RollingForecasts"] = V.rolling_origin(fcs, returns=rs, horizon=2, window=300, step=10)
    out["EvaluationResult"] = V.evaluate(fcs, returns=rs, horizons=(1, 2), window=300, step=5,
                                         proxy="squared_returns")
    f1 = rng.uniform(0.5, 1.5, 200) * 1e-4
    prox = f1 * rng.chisquare(1, 200)
    out["MZResult"] = V.mincer_zarnowitz(prox, f1, forecast_label="P-forecast:ewma")
    out["DMResult"] = V.diebold_mariano(V.qlike(prox, f1), V.qlike(prox, 1.1 * f1),
                                        labels=("P-forecast:a", "P-forecast:b"))
    out["forecast_value"] = V.forecast_value(100.0, 100.0, 30 / 365, 0.04, out["ForecastResult"],
                                             sessions=5)
    K = np.arange(50.0, 200.0, 1.0)
    snap = synthetic.bs_chain(100.0, 0.04, 0.01, 0.2, [30 / 365], K, rel_spread=0.0,
                              asof=np.datetime64("2026-11-24T21:00"))
    term = M.mfiv_term_structure(snap)
    const = V.ConstantVarianceProvider(var_per_session=0.18 ** 2 / 252)
    out["VRPResult"] = V.vrp_term_structure(term, const, asof="2026-11-24", expiries=["2026-12-24"],
                                            mfiv_asof=snap.asof)
    out["VRPRows"] = V.vrp_rows(["2026-11-24"], [term], const, expiries_by_asof=[["2026-12-24"]],
                                mfiv_asof_by_asof=[snap.asof])
    # roughvol
    out["FGNPaths"] = R.simulate_fgn(256, 0.14)
    paths = R.simulate_rfsv(1200, H=0.14, nu=0.3, alpha=0.005, m=np.log(0.01), steps_per_day=4)
    out["RFSVPaths"] = paths
    dp = R.daily_proxy(paths)
    out["DailyProxy"] = dp
    rvs = dp.to_rvseries()
    out["rv_series"] = rvs
    prep = R.prepare_rv(rvs)
    out["PreparedRV"] = prep
    out["ScalingFit"] = R.fit_scaling(prep)
    out["KernelWeights"] = R.kernel_weights(0.14, 5)
    out["TableC1"] = R.table_c1()
    lrv = np.asarray(prep.log_rv)
    out["KernelPrediction"] = RF.predict_variance(lrv, H=0.14, nu_log_sigma=0.3, delta=1)
    out["ARFit"] = RB.fit_ar(lrv, 5)
    out["HARFit"] = RB.fit_har(lrv)
    out["VTScan"] = R.vt_scan(rvs)
    out["ACFBands"] = R.acf_bartlett(lrv, 10)
    out["CovStructure"] = RL.covariance_structure(lrv / 2, H=0.14, deltas=tuple(range(1, 11)))
    out["BacktestTable"] = R.backtest(rvs, horizons=(1,), window=500, refit_every=50,
                                      models={"ar5": R.ARForecaster(5, window=500),
                                              "har": R.HARForecaster(window=500)})
    # greeks / ladder
    out["GreekSurface"] = SF.option_surface(K3, 100.0, 0.5, 0.03, 0.2, y_axis="tau",
                                           y_grid=[0.25, 0.5])["delta_units"]
    pr = bsm.price(100.0, 100.0, 0.5, 0.03, 0.2, greeks=True, order=2)
    out["ShadowGreeks"] = SH.shadow_greeks(pr.greeks, spot=100.0, beta=-0.8)
    syn = OGL.synthetic_spot_iv(200, -0.8)
    spot, iv = (syn[0], syn[1]) if isinstance(syn, tuple) else (syn["spot"], syn["iv"])
    out["SpotVolBeta"] = SH.trailing_spot_vol_beta(spot, iv, window=60)
    Kl, Cl = OGL.ladder_nodes(0.70, 1.50, 0.05)
    lad = QuoteLadder(strikes=Kl, calls=Cl, spot=MOCK["spot"], r=MOCK["r"], q=MOCK["q"],
                      T=MOCK["T"])
    out["QuoteLadder"] = lad
    out["LadderPricer"] = LadderPricer(ladder=lad)
    return out


LABELLED = ("OLSResult", "RollingOLS", "LongRunCov", "EWMACov", "PSDRepair", "StatTestResult_adf",
            "StatTestResult_wald", "YuleWalker", "SpecSearchResult", "LawSmile", "LawComparison",
            "FitResult", "FilterResult", "ForecastResult", "SimulatedGarch", "RollingForecasts",
            "EvaluationResult", "MZResult", "DMResult", "VRPResult", "VRPRows", "FGNPaths",
            "RFSVPaths", "DailyProxy", "PreparedRV", "ScalingFit", "KernelPrediction", "ARFit",
            "HARFit", "VTScan", "ACFBands", "CovStructure", "BacktestTable", "GreekSurface",
            "ShadowGreeks", "SpotVolBeta", "QuoteLadder")
UNITS_ONLY = ("KernelWeights", "TableC1")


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
def test_value_and_specification_types_are_frozen_dataclasses_without_arrays(mod, name):
    cls = _cls(mod, name)
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen, name
    for f in dataclasses.fields(cls):
        assert "ndarray" not in str(f.type), (name, f.name)


# --------------------------------------------------------------------------------------------- #
# labels: single-or-mixed rule
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", LABELLED)
def test_measure_or_measures_never_both_and_every_label_is_valid(objs, key):
    o = objs[key]
    names = {f.name for f in dataclasses.fields(o)}
    has_measure, has_measures = "measure" in names, "measures" in names
    if has_measure and has_measures:      # a type may declare both fields: one must be empty
        assert (o.measure is None) != (not o.measures), f"{key}: both measure and measures set"
        has_measure = o.measure is not None
        has_measures = not has_measure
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
def test_closed_form_specifications_carry_units_only(objs, key):
    o = objs[key]
    assert getattr(o, "measure", None) is None and not getattr(o, "measures", None), key
    _assert_units_cover(o, key)


def test_laws_carry_no_label():
    """§0.5: laws are specifications ("none"). They expose no ``measure`` / ``measures``; their
    parameters are dimensionless shape parameters (ν, c, λ, μ_J, δ, σ_d, the horizon in years) stated in
    the ``dlab.distributions.laws`` docstring — the law classes carry no ``units`` mapping (G10 note)."""
    for law in (Di.Normal(), Di.Laplace(), Di.StudentT(nu=5.0), Di.TruncatedStudentT(nu=4.0),
                Di.PoissonNormalMixture.from_merton(lam=0.5, mu_j=-0.05, delta=0.15, sigma_d=0.2,
                                                    T=0.5), Di.Cauchy()):
        assert not hasattr(law, "measure") and not hasattr(law, "measures"), type(law).__name__
        assert isinstance(law.name, str) and law.name


def test_contract_label_values(objs):
    """The §0.5 table, type by type."""
    o = objs
    for k in ("OLSResult", "RollingOLS", "LongRunCov", "EWMACov", "PSDRepair", "StatTestResult_adf",
              "StatTestResult_wald", "YuleWalker", "SpecSearchResult", "FitResult", "FilterResult",
              "SimulatedGarch", "FGNPaths", "RFSVPaths", "DailyProxy", "PreparedRV", "ScalingFit",
              "ARFit", "HARFit", "VTScan", "ACFBands", "CovStructure", "SpotVolBeta"):
        assert o[k].measure == "P", (k, o[k].measure)
    fr = o["ForecastResult"]
    assert fr.measure == "P-forecast:" + fr.model_id == "P-forecast:garch11-normal"
    assert o["KernelPrediction"].measure == "P-forecast:rfsv"
    # the evaluator: forecast fields per model, targets the series label, losses mixed
    ev = o["EvaluationResult"].measures
    # each model's label is its forecasts' label, "P-forecast:" + the ForecastResult model_id
    ids = ("P-forecast:ewma", "P-forecast:garch11-normal")
    assert set(ev["forecast_tv"]) == set(ids), ev["forecast_tv"]
    assert ev["target_tv"] == ("P",)
    assert set(ev["loss"]) == set(ids) | {"P"}, ev["loss"]
    rf = o["RollingForecasts"].measures
    assert set(rf["variance"]) == set(ids), rf
    for f, labels in o["MZResult"].measures.items():
        assert labels == ("P-forecast:ewma", "P"), (f, labels)
    for f, labels in o["DMResult"].measures.items():
        assert labels == ("P-forecast:a", "P-forecast:b", "P"), (f, labels)
    # bridge
    fv = o["forecast_value"]
    assert isinstance(fv, PricingResult)
    assert fv.measure == "P-forecast:garch11-normal"
    assert fv.model_id == "black_scholes:forecast_bridge"
    # VRP: implied leg Q-model-free, forecast leg P-forecast:constant, the premium mixed
    vr = o["VRPResult"].measures
    assert vr["mfiv"] == vr["mfiv_total"] == ("Q-model-free",)
    assert vr["forecast_total"] == vr["forecast_annualized"] == ("P-forecast:constant",)
    for f in ("vrp", "vrp_total", "vrp_vol_points"):
        assert vr[f] == ("Q-model-free", "P-forecast:constant"), (f, vr[f])
    rows = o["VRPRows"].measures
    assert rows["mfiv"] == ("Q-model-free",) and rows["vrp"] == ("Q-model-free", "P-forecast:constant")
    # law pricer and smiles
    lp = o["law_price"]
    assert (lp.measure, lp.model_id) == ("Q-model:law:laplace", "law:laplace")
    assert o["LawSmile"].measure == "Q-model:law:laplace"
    lc = o["LawComparison"].measures
    flat = {lab for labels in lc.values() for lab in labels}
    assert {"Q-model:law:normal", "Q-model:law:laplace", "Q"} <= flat, flat
    # backtest: per row ("P-forecast:<model>", "P")
    bt = o["BacktestTable"]
    assert set(bt.measures["p"]) == {"P-forecast:ar5", "P-forecast:har", "P"}, bt.measures
    # surfaces, shadow, ladder
    assert o["GreekSurface"].measure == "Q"
    sh = o["ShadowGreeks"].measures
    for f in ("delta", "gamma", "vega", "vanna", "volga"):
        assert sh[f] == ("Q",), (f, sh[f])
    assert sh["beta"] == ("P",)
    assert sh["delta_shadow"] == sh["gamma_shadow"] == ("Q", "P")
    ql = o["QuoteLadder"].measures
    assert ql["strikes"] == ql["calls"] == ("traded",)
    assert ql["interpolated"] == ("Q-model-free",)
    lp = o["LadderPricer"]
    assert lp.measure == "Q-model:quote_ladder_sticky_strike"
    spec = lp.pricer_spec()
    assert getattr(spec, "measure", None) == "Q-model:quote_ladder_sticky_strike"


def test_simulated_garch_refuses_a_q_label():
    """§0.5: ``SimulatedGarch`` accepts "P" alone in P6 (a Q label needs a change of measure, §14)."""
    with pytest.raises(ValueError, match="measure"):
        G.simulate(V.GarchSpec(), GARCH_PARAMS, 10, measure="Q")


# --------------------------------------------------------------------------------------------- #
# every ForecastResult: "P-forecast:" + model_id
# --------------------------------------------------------------------------------------------- #
def test_every_forecast_result_is_labelled_p_forecast_model_id(objs):
    rs = objs["returns_series"]
    rvs = objs["rv_series"]
    n = len(rs.values)
    win = V.ForecastInput(origin_index=n - 1, origin_date=rs.dates[-1], dates=rs.dates,
                          returns=np.asarray(rs.values), returns_measure="P")
    rv_win = V.ForecastInput(origin_index=len(rvs.values) - 1, origin_date=rvs.dates[-1],
                             dates=rvs.dates, rv=np.asarray(rvs.values),
                             rv_estimator=rvs.estimator, rv_measure="P")
    results = {
        "garch.forecast": objs["ForecastResult"],
        "forecast_with_params": G.forecast_with_params(np.asarray(rs.values), V.GarchSpec(),
                                                       GARCH_PARAMS, 3),
        "EWMAForecaster": V.EWMAForecaster().forecast(win, 3, refit=True),
        "ParamForecaster": V.ParamForecaster(V.GarchSpec(), GARCH_PARAMS).forecast(win, 3, refit=True),
        "GarchForecaster": V.GarchForecaster().forecast(win, 3, refit=True),
        "ConstantVarianceProvider": V.ConstantVarianceProvider(var_per_session=1e-4).forecast(
            "2026-11-24", 3),
        "ArrayProvider": V.ArrayProvider(["2026-11-23", "2026-11-24"], np.full((2, 3), 1e-4),
                                         provider_id="arr").forecast("2026-11-24", 3),
        "ModelProvider": V.ModelProvider(V.EWMAForecaster(), returns=rs, window=300).forecast(
            rs.dates[-1], 3),
        "RFSVForecaster": R.RFSVForecaster(H=0.14, nu=0.3, params_provenance="given_ex_ante").forecast(
            rv_win, 3, refit=True),
        "ARForecaster": R.ARForecaster(5).forecast(rv_win, 3, refit=True),
        "HARForecaster": R.HARForecaster().forecast(rv_win, 3, refit=True),
    }
    for name, fr in results.items():
        assert isinstance(fr, V.ForecastResult), name
        assert fr.measure == "P-forecast:" + fr.model_id, (name, fr.measure, fr.model_id)
        assert validate_measure(fr.measure) == fr.measure, name


# --------------------------------------------------------------------------------------------- #
# units, read-only containers, Python scalars, no gamma_usd
# --------------------------------------------------------------------------------------------- #
def _assert_units_cover(o, key):
    if key == "GreekSurface":     # §9.1: one Greek per surface, units as strings (values, x, y)
        for f in ("units", "x_units", "y_units"):
            assert isinstance(getattr(o, f), str) and getattr(o, f).strip(), (key, f)
        assert isinstance(o.n_clamped, int) and o.tau_min_years is None or isinstance(
            o.tau_min_years, float)
        return
    units = o.units
    assert isinstance(units, Mapping) and units, key
    assert all(isinstance(k, str) and isinstance(v, str) and v.strip() for k, v in units.items()), key
    missing = []
    for f in dataclasses.fields(o):
        if f.name in NON_VALUE_FIELDS or f.name.startswith("_"):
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


@pytest.mark.parametrize("key", LABELLED)
def test_units_cover_every_numeric_field(objs, key):
    _assert_units_cover(objs[key], key)


@pytest.mark.parametrize("key", LABELLED + UNITS_ONLY)
def test_containers_are_read_only_and_scalars_are_python_types(objs, key):
    o = objs[key]
    for f in dataclasses.fields(o):
        v = getattr(o, f.name)
        assert not isinstance(v, np.generic) or isinstance(v, np.datetime64), (
            f"{key}.{f.name} is a numpy scalar {type(v)}")
        assert not isinstance(v, dict), f"{key}.{f.name} is a mutable dict"
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f"{key}.{f.name} is a writeable array"
        if f.name in ("units", "measures", "diagnostics") and isinstance(v, Mapping):
            assert isinstance(v, MappingProxyType), f"{key}.{f.name} is not read-only"
    with pytest.raises(dataclasses.FrozenInstanceError):
        setattr(o, dataclasses.fields(o)[0].name, None)


@pytest.mark.parametrize("key", LABELLED + UNITS_ONLY)
def test_no_gamma_usd_anywhere(objs, key):
    o = objs[key]
    names = [f.name for f in dataclasses.fields(o)]
    keys = list(_walk_keys(getattr(o, "units", {}))) + list(_walk_keys(getattr(o, "measures", {}) or {}))
    keys += list(_walk_keys(getattr(o, "diagnostics", {}) or {}))
    assert not [k for k in names + keys if "gamma_usd" in k.lower()], key


@pytest.mark.parametrize("key", ("law_price", "forecast_value"))
def test_new_pricers_return_a_labelled_pricing_result(objs, key):
    res = objs[key]
    assert isinstance(res, PricingResult)
    assert validate_measure(res.measure) == res.measure and res.model_id
    assert type(res.price) is float and np.isfinite(res.price)
