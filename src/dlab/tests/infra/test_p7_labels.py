"""Phase 7 result types: measure labels, units, dataclass flags, persistence records (lead integration test,
gate G10).

Written from the Phase 7 interface contract §0.5 and §11 ("tests/infra/test_p7_labels.py"): a smoke run of
every new result type, built through the public package exports with small deterministic inputs, checks

* exactly one of ``measure`` / ``measures`` (single-or-mixed rule), each label valid under
  ``dlab.core.result.validate_measure``; ``measures`` keys name fields of the object (or one of the documented
  non-field outputs below) and map to non-empty tuples of valid labels;
* the label VALUES of the §0.5 table, type by type; every ``CalibrationResult`` / ``SliceFits`` label is
  ``"Q-model:" + model_id``;
* a ``units`` entry for every numeric field of every type that carries a ``units`` mapping;
* ``@dataclass(frozen=True, kw_only=True, eq=False)`` on every result type (the §0.5 value types
  ``HestonParams``, ``SABRParams``, ``ModelSpec``, ``MarketState``, ``BoxQuote``, ``BoxConfig`` keep
  ``eq=True`` and are exempt; ``ModelSpec`` may be ``eq=False``); read-only arrays and mappings, Python scalars;
* every ``to_record()`` of the §0.5 persistence list (``CalibrationResult``, ``SliceFits``, ``HestonFit``,
  ``MertonFit``, ``SABRFit``, ``BoxRatePoint``, ``BoxCurves``, ``DeviationReport``, ``RecalibrationResult``) is
  plain JSON (``json.dumps(allow_nan=False)``) and carries a valid ``measure`` / ``measures`` entry (HP §9
  Group 4 "no row written without a measure tag").

G10 notes (recorded in the lead report, not weakening any rule):

* **Non-field ``measures`` keys.** ``VolSurface.measures`` labels the node fields of its slices (``K``, ``iv``,
  ``w``, ``vega``, ``iv_half_spread``, ``F``, ``DF`` are ``SurfaceSlice`` fields, §0.5 "SurfaceSlice /
  VolSurface (mixed)"). The §0.5 table also labels three outputs that are not dataclass fields:
  ``VolSurface.measures["iv_interpolated"]`` (the values the ``iv`` / ``total_variance`` queries return),
  ``ArbitrageReport.measures["node_findings" / "interpolant_findings" / "calendar_findings"]`` (the partition of
  the ``findings`` field by check kind) and ``BoxCurves.measures["interpolated"]`` (the curves' query values).
  They are allowed by name in ``DOCUMENTED_NON_FIELD_KEYS``; every other key must name a field.
* **Types without a ``units`` field.** The frozen §2.1 / §3.1 / §5.1 / §6.1 / §8.1 field lists give
  ``ArbitrageReport``, ``OTMPrice``, ``SliceFits``, ``IdentifiabilityReport``, ``HestonFit``, ``MertonFit``,
  ``SABRFit``, ``DensityCheck``, ``BackboneFit``, ``BoxRatePoint`` and ``BoxCurves`` no ``units`` mapping (their
  units are stated in the module docstrings and conventions §12). The units rule is asserted for every type that
  carries ``units``; ``test_types_without_units_field_are_the_frozen_list`` pins the exempt list so a new
  ``units`` field is picked up by the full check.

Sources: Phase 7 interface contract §0.2 (D-measure), §0.5 (label table, dataclasses, persistence records), §11;
docs/conventions.md §4 (measure vocabulary); AGENTS.md "Every new result carries a measure label ... every
sensitivity states its kind/unit"; SPEC_heston_pq_box_rates §9 Group 4.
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

from dlab import calibration as C
from dlab import rates as Rt
from dlab import varswaps as VS
from dlab.attribution import recalibration as RC
from dlab.core.result import PricingResult, validate_measure
from dlab.data import synthetic
from dlab.models import heston as H
from dlab.models import paths as P
from dlab.structures.marks import CalibratedSurfaceAdapter
from dlab.tests._p7_oracle import calib as oc
from dlab.tests.infra.test_p5_labels import NON_VALUE_FIELDS, _numeric_kind, _walk_keys
from dlab.vol import sabr as SB
from dlab.vol import surface as SF

#: contract §0.5: result types (module, class): frozen, kw_only, eq=False
RESULT_TYPES = (
    ("dlab.vol.surface", "SurfaceSlice"), ("dlab.vol.surface", "VolSurface"),
    ("dlab.vol.surface", "ArbitrageFinding"), ("dlab.vol.surface", "ArbitrageReport"),
    ("dlab.vol.surface", "OTMPrice"), ("dlab.vol.surface", "SkewBeta"),
    ("dlab.calibration.least_squares", "QuoteSet"), ("dlab.calibration.least_squares", "CalibrationProblem"),
    ("dlab.calibration.least_squares", "StartRecord"), ("dlab.calibration.least_squares", "CalibrationResult"),
    ("dlab.calibration.least_squares", "SliceFits"), ("dlab.calibration.least_squares", "IdentifiabilityReport"),
    ("dlab.calibration.heston", "HestonFit"), ("dlab.calibration.merton", "MertonFit"),
    ("dlab.calibration.sabr", "SABRFit"),
    ("dlab.models.heston", "HestonPaths"), ("dlab.models.heston", "HestonVegaReport"),
    ("dlab.models.paths", "SELadder"),
    ("dlab.vol.sabr", "SABRRisks"), ("dlab.vol.sabr", "DensityCheck"), ("dlab.vol.sabr", "BackboneFit"),
    ("dlab.attribution.recalibration", "RecalPositions"),
    ("dlab.attribution.recalibration", "RecalibrationResult"),
    ("dlab.rates.box_spreads", "BoxRatePoint"), ("dlab.rates.box_spreads", "BoxCurves"),
    ("dlab.rates.box_spreads", "DeviationReport"),
    ("dlab.varswaps.convexity", "IVMoments"), ("dlab.varswaps.convexity", "VolSwapStrike"),
    ("dlab.varswaps.convexity", "BrockhausLong"), ("dlab.varswaps.convexity", "CappedVariance"),
    ("dlab.viz.calibration", "CalSmileFitData"), ("dlab.viz.calibration", "CalIdentifiabilityData"),
    ("dlab.viz.calibration", "CalSabrDensityData"), ("dlab.viz.calibration", "CalSabrDeltasData"),
    ("dlab.viz.calibration", "CalBug15Data"), ("dlab.viz.calibration", "CalBoxCurveData"),
    ("dlab.viz.varswaps", "VsJensenGapData"),
)
#: contract §0.5: value types without ndarray fields (eq=True allowed; exempt from eq=False)
VALUE_TYPES = (
    ("dlab.models.heston", "HestonParams"), ("dlab.vol.sabr", "SABRParams"),
    ("dlab.calibration.least_squares", "ModelSpec"), ("dlab.attribution.recalibration", "MarketState"),
    ("dlab.rates.box_spreads", "BoxQuote"), ("dlab.rates.box_spreads", "BoxConfig"),
)
#: the frozen field lists give these types no ``units`` mapping (module docstring, G10 note)
NO_UNITS_FIELD = ("ArbitrageReport", "OTMPrice", "SliceFits", "IdentifiabilityReport", "HestonFit", "MertonFit",
                  "SABRFit", "DensityCheck", "BackboneFit", "BoxRatePoint", "BoxCurves")
#: §0.5 labels of outputs that are not dataclass fields (module docstring, G10 note)
DOCUMENTED_NON_FIELD_KEYS = {
    "VolSurface": {"iv_interpolated"},
    "ArbitrageReport": {"node_findings", "interpolant_findings", "calendar_findings"},
    "BoxCurves": {"interpolated"},
}
#: §0.5 persistence list
RECORD_TYPES = ("CalibrationResult", "SliceFits", "HestonFit", "HestonFit_slice", "MertonFit", "SABRFit",
                "BoxRatePoint", "BoxCurves", "DeviationReport", "RecalibrationResult")

ASOF = np.datetime64("2026-11-20T21:00:00", "us")
A0 = np.datetime64("2026-01-02T21:00:00", "us")
HP = H.HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
F_S = 0.05


def _cls(mod: str, name: str) -> type:
    return getattr(importlib.import_module(mod), name)


# --------------------------------------------------------------------------------------------- #
# smoke objects (built once per module; small deterministic inputs)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def objs() -> dict[str, object]:
    out: dict[str, object] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)        # Feller / identifiability / density warnings
        K = np.linspace(70.0, 130.0, 25)
        snap = synthetic.bs_chain(100.0, 0.03, 0.01, lambda K_, t: 0.2 - 0.1 * np.log(K_ / 100.0),
                                  [0.25, 0.5, 1.0], K, asof=ASOF)
        surf = SF.build_surface(snap)
        out["VolSurface"] = surf
        out["SurfaceSlice"] = surf.slices[0]
        out["ArbitrageReport"] = surf.arbitrage
        out["OTMPrice"] = SF.build_surface(snap, extrapolation="flat").otm_price(0.5)
        out["SkewBeta"] = SF.skew_spot_vol_beta(surf, 0.5, rule="sticky_moneyness")
        q = C.QuoteSet.from_surface(surf)
        out["QuoteSet"] = q
        mf = C.fit_merton(q, n_starts=1, seed=1)
        out["MertonFit"] = mf
        out["CalibrationResult"] = mf.result
        out["StartRecord"] = mf.result.starts[0]
        # Heston quotes from the oracle Lewis pricer (never the code under test)
        design = oc.QuoteDesign(np.repeat([0.5, 1.0], 9), np.tile(np.linspace(80.0, 120.0, 9), 2), S=100.0,
                                r=0.03, q=0.01)
        iv = np.asarray(oc.heston_quotes(tuple(HP.as_kwargs().values()), design).iv, float)
        hq = C.QuoteSet.from_arrays(tau=design.tau, K=design.K, F=design.F, DF=design.DF,
                                    right=np.where(design.call, "call", "put"), iv=iv, S=design.S, asof=ASOF,
                                    snapshot_id="oracle:p7_labels")
        out["heston_quotes"] = hq
        hf = C.fit_heston(hq, x0=HP.as_kwargs(), n_starts=0)
        out["HestonFit"] = hf
        hs = C.fit_heston(hq, scope="per_slice", from_joint=hf, n_starts=0)
        out["HestonFit_slice"] = hs
        out["SliceFits"] = hs.result
        out["IdentifiabilityReport"] = C.identifiability(
            C.CalibrationProblem(quotes=hq, model=C.heston_model()), HP.as_kwargs())
        Ks = F_S * np.exp(np.linspace(-0.4, 0.4, 9))
        ivs = SB.hagan_vol(Ks, F_S, 1.0, 0.03, 0.5, -0.3, 0.4)
        sq = C.QuoteSet.from_arrays(tau=np.full(9, 1.0), K=Ks, F=np.full(9, F_S), DF=np.full(9, 0.97),
                                    right="call", iv=ivs, S=F_S * 0.97, asof=ASOF)
        out["SABRFit"] = C.fit_smile(sq, beta=0.5, n_starts=1)
        out["SABRRisks"] = SB.sabr_risks(F_S, F_S, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4)
        out["DensityCheck"] = SB.density_check(F_S, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4)
        f_hist = F_S * np.exp(np.linspace(-0.2, 0.2, 30))
        out["BackboneFit"] = SB.backbone_beta(f_hist, 0.2 * (f_hist / F_S) ** -0.5
                                              * (1.0 + 0.01 * np.sin(np.arange(30))))
        out["sabr.price"] = SB.price(F_S, Ks, 1.0, 0.03, 0.03, 0.5, -0.3, 0.4, greeks=True)
        out["HestonVegaReport"] = H.vega_report(100.0, 100.0, 0.5, 0.03, 0.01, params=HP)
        out["price_grid"] = H.price_grid(100.0, K, 0.5, 0.03, 0.01, params=HP, greeks=True)
        out["HestonPaths"] = H.simulate_paths(HP, 100.0, 0.5, 8, 200, mu=0.05, lam=0.0)
        out["HestonPaths_Q"] = H.simulate_paths(HP, 100.0, 0.5, 8, 200, mu=0.02, measure="Q", r=0.03, q=0.01)
        out["price_mc_vr"] = H.price_mc_vr(100.0, 100.0, 0.5, 0.03, 0.01, params=HP, n_paths=2000, n_steps=8)
        out["hedge_cv_price"] = P.hedge_cv_price(100.0, np.array([90.0, 100.0]), 0.5, 0.03, 0.2, 0.01, n_steps=8,
                                                 n_paths=2000)
        out["SELadder"] = P.se_ladder(100.0, 100.0, 0.5, 0.03, 0.2, 0.01, n_steps=8, n_paths=2000)
        out["IVMoments"] = VS.integrated_variance_moments(kappa=2.0, theta=0.04, xi=0.5, v0=0.04, T=0.5)
        out["VolSwapStrike"] = VS.vol_swap_strike(0.5, params=HP)
        out["BrockhausLong"] = VS.brockhaus_long(0.04, 1e-4)
        out["BrockhausLong_mixed"] = VS.brockhaus_long(0.04, 1e-4, k_var_measure="Q-model-free")
        out["CappedVariance"] = VS.capped_variance_expectation(0.5, 0.1, params=HP)
        pos = RC.RecalPositions(K=[90.0, 100.0], expiry=[A0 + np.timedelta64(182, "D")] * 2, right="call",
                                units=[1.0, 1.0])
        out["RecalPositions"] = pos
        m0 = RC.MarketState(S=100.0, r=0.03, q=0.01, asof=A0)
        m1 = RC.MarketState(S=101.0, r=0.03, q=0.01, asof=A0 + np.timedelta64(1, "D"))
        out["RecalibrationResult"] = RC.recalibration_decomposition(pos, m0, m1, HP, HP.replace(v0=0.045))
        quotes = []
        for days, price in ((30, 24.9), (91, 24.7), (182, 24.45)):
            for side, dp in (("bid", -0.01), ("ask", 0.01)):
                quotes.append(Rt.BoxQuote(k1=100.0, k2=125.0, side=side, package_price=price + dp,
                                          source="complex_order_book", firmness="firm", timestamp=ASOF,
                                          premium_settlement=ASOF,
                                          payoff_settlement=ASOF + np.timedelta64(days, "D")))
        pts = Rt.box_rate_points(quotes, asof=ASOF)
        out["box_points"] = pts
        out["BoxRatePoint"] = pts[0]
        cv = Rt.box_curves(pts)
        out["BoxCurves"] = cv
        ref = cv.mid.from_zero_rates([0.1, 1.0], [0.04, 0.04]) if hasattr(cv.mid, "from_zero_rates") else cv.mid
        out["DeviationReport"] = Rt.theo_deviation(pts, {"ref": ref}, curve_measures={"ref": "Q-model-free"})
        out["adapter_surface"] = CalibratedSurfaceAdapter(surf, tau=0.5)
        out["adapter_model"] = CalibratedSurfaceAdapter(hf, tau=0.5)
    return out


LABELLED = ("VolSurface", "SurfaceSlice", "ArbitrageReport", "OTMPrice", "SkewBeta", "QuoteSet", "MertonFit",
            "CalibrationResult", "HestonFit", "HestonFit_slice", "SliceFits", "IdentifiabilityReport", "SABRFit",
            "SABRRisks", "DensityCheck", "BackboneFit", "HestonVegaReport", "HestonPaths", "HestonPaths_Q",
            "SELadder", "IVMoments", "VolSwapStrike", "BrockhausLong", "BrockhausLong_mixed", "CappedVariance",
            "RecalibrationResult", "BoxRatePoint", "BoxCurves", "DeviationReport")
PRICERS = ("sabr.price", "price_grid", "price_mc_vr", "hedge_cv_price")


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
def test_value_types_are_frozen_kw_only_dataclasses_without_arrays(mod, name):
    cls = _cls(mod, name)
    assert dataclasses.is_dataclass(cls) and cls.__dataclass_params__.frozen, name
    assert all(f.kw_only for f in dataclasses.fields(cls)), name
    for f in dataclasses.fields(cls):
        t = str(f.type)
        assert "ndarray" not in t or t.startswith("Callable"), (name, f.name)   # a callable may return one
    if name != "ModelSpec":                         # ModelSpec holds callables; eq=False is also acceptable
        assert cls.__dataclass_params__.eq, f"{name} is a value type (eq=True)"


def test_value_types_compare_and_hash_by_value():
    a = H.HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.04)
    assert a == HP and hash(a) == hash(HP)
    assert SB.SABRParams(alpha=0.03, beta=0.5, rho=-0.3, nu=0.4) == SB.SABRParams(alpha=0.03, beta=0.5,
                                                                                    rho=-0.3, nu=0.4)
    assert RC.MarketState(S=100.0, r=0.03, q=0.0, asof=A0) == RC.MarketState(S=100.0, r=0.03, q=0.0, asof=A0)
    assert Rt.BoxConfig() == Rt.BoxConfig()


# --------------------------------------------------------------------------------------------- #
# labels: single-or-mixed rule
# --------------------------------------------------------------------------------------------- #
def _type_key(key: str) -> str:
    return key.split("_")[0] if key.endswith(("_slice", "_Q", "_mixed")) else key


@pytest.mark.parametrize("key", LABELLED)
def test_measure_or_measures_never_both_and_every_label_is_valid(objs, key):
    o = objs[key]
    names = {f.name for f in dataclasses.fields(o)}
    has_measure, has_measures = "measure" in names, "measures" in names
    assert has_measure != has_measures, f"{key}: exactly one of measure / measures"
    if has_measure:
        assert isinstance(o.measure, str)
        assert validate_measure(o.measure) == o.measure, key
        return
    ms = o.measures
    assert isinstance(ms, Mapping) and ms, key
    allowed = names | DOCUMENTED_NON_FIELD_KEYS.get(_type_key(key), set())
    if key == "VolSurface":            # §0.5: the surface labels its slices' node fields (K, iv, w, vega, F, DF)
        allowed |= {f.name for f in dataclasses.fields(o.slices[0])}
    for field, labels in ms.items():
        assert field in allowed, f"{key}.measures key {field!r} names no field"
        assert isinstance(labels, tuple) and labels, (key, field)
        for lab in labels:
            assert validate_measure(lab) == lab, (key, field, lab)


def test_documented_non_field_keys_are_used_and_are_not_fields(objs):
    for key, extra in DOCUMENTED_NON_FIELD_KEYS.items():
        o = objs[key]
        names = {f.name for f in dataclasses.fields(o)}
        assert not (extra & names), key
        assert extra <= set(o.measures), (key, sorted(o.measures))


@pytest.mark.parametrize("key", PRICERS)
def test_new_pricers_return_a_labelled_pricing_result(objs, key):
    res = objs[key]
    assert isinstance(res, PricingResult)
    assert validate_measure(res.measure) == res.measure and res.model_id
    assert np.all(np.isfinite(np.asarray(res.price, float)))


def test_contract_label_values(objs):
    """The §0.5 table, type by type."""
    o = objs
    # surface (mixed): nodes traded; parity F model-free; DF from the snapshot's r "Q"; queries model-free
    vs = o["VolSurface"].measures
    for f in ("K", "iv", "w", "vega", "iv_half_spread"):
        assert vs[f] == ("traded",), (f, vs[f])
    assert vs["F"] == ("Q-model-free",) and vs["DF"] == ("Q",)
    assert vs["iv_interpolated"] == ("Q-model-free",)
    assert o["VolSurface"].model_id.startswith("vol_surface:")
    sl = o["SurfaceSlice"].measures
    assert sl["iv"] == sl["K"] == ("traded",) and sl["F"] == ("Q-model-free",)
    ar = o["ArbitrageReport"].measures
    assert ar["node_findings"] == ("traded",)
    assert ar["interpolant_findings"] == ar["calendar_findings"] == ("Q-model-free",)
    assert o["OTMPrice"].measure == "Q-model:flat_wing"
    sk = o["SkewBeta"].measures
    assert sk["skew"] == ("Q-model-free",) and sk["beta"] == ("Q-model:smile_dynamics:sticky_moneyness",)
    qs = o["QuoteSet"].measures
    assert qs["iv"] == qs["vega"] == qs["iv_half_spread"] == ("traded",)
    assert qs["F"] == vs["F"] and qs["DF"] == vs["DF"]
    # calibration: every label built from "Q-model:" + model_id
    for key, mid in (("CalibrationResult", "merton"),):
        r = o[key]
        assert r.model_id == mid
        lab = "Q-model:" + r.model_id
        for f in ("params", "model_iv", "se_classical", "se_sandwich", "cov", "corr"):
            assert r.measures[f] == (lab,), (f, r.measures[f])
        assert r.measures["market_iv"] == ("traded",)
        for f in ("residuals", "iv_error", "rmse_iv", "rmse_vol_pts", "rmse_weighted"):
            assert r.measures[f] == (lab, "traded"), (f, r.measures[f])
    sf = o["SliceFits"]
    assert sf.model_id == "heston"
    assert sf.measures["params_table"] == ("Q-model:" + sf.model_id,)
    for child in sf.results:
        assert child.model_id == sf.model_id
        assert child.measures["params"] == ("Q-model:" + child.model_id,)
        assert child.measures["residuals"] == ("Q-model:" + child.model_id, "traded")
    hfr = o["HestonFit"].result
    assert hfr.model_id == "heston" and hfr.measures["params"] == ("Q-model:heston",)
    assert o["IdentifiabilityReport"].measure == "Q-model:heston"
    for key, mid in (("HestonFit", "heston"), ("HestonFit_slice", "heston"), ("MertonFit", "merton"),
                     ("SABRFit", "sabr")):
        assert o[key].measure == "Q-model:" + mid, key
    assert o["SABRFit"].result.model_id == "sabr"
    # Heston parameters (Eq. 27 wrappers)
    assert HP.measure == "Q-model:heston"
    assert HP.to_p(0.5, provenance="test: Eq. 27 label").measure == "P"
    pg = o["price_grid"]
    assert (pg.measure, pg.model_id) == ("Q-model:heston", "heston") and pg.diagnostics["engine"] == "grid"
    assert o["HestonVegaReport"].measure == "Q-model:heston"
    assert o["HestonPaths"].measure == "P"                        # default; the caller's label
    assert o["HestonPaths_Q"].measure in ("Q", "Q-model:heston")
    mc = o["price_mc_vr"]
    assert mc.measure == "Q-model:heston" and mc.model_id == "heston_mc:conditional_cv"
    # SABR
    sp = o["sabr.price"]
    assert (sp.measure, sp.model_id) == ("Q-model:sabr", "sabr")
    for key in ("SABRRisks", "DensityCheck"):
        assert o[key].measure == "Q-model:sabr", key
    assert o["BackboneFit"].measure == "P"
    # recalibration and the adapter
    assert o["RecalibrationResult"].measure == "Q-model:heston"
    assert o["adapter_surface"].measure == "Q-model-free"
    assert o["adapter_model"].measure == "Q-model:heston"
    # boxes
    assert o["BoxRatePoint"].measure == "traded"
    assert all(p.measure == "traded" for p in o["box_points"])
    bc = o["BoxCurves"].measures
    assert bc["pillars"] == ("traded",) and bc["interpolated"] == ("Q-model-free",)
    dv = o["DeviationReport"].measures
    for f in ("rate_bid", "rate_mid", "rate_ask"):
        assert dv[f] == ("traded",), (f, dv[f])
    for f in ("delta_bid", "delta_mid", "delta_ask"):
        assert dv[f] == ("traded", "Q-model-free"), (f, dv[f])
    # control variates
    cv = o["hedge_cv_price"]
    assert cv.measure == "Q" and cv.model_id == "paths:hedge_cv:delta_gamma_cv"
    assert o["SELadder"].measure == "Q"
    # convexity
    for key in ("IVMoments", "VolSwapStrike", "CappedVariance"):
        assert o[key].measure == "Q-model:heston", key
    bl = o["BrockhausLong"]
    assert bl.measures["k_vol"] == ("Q-model:heston",) and bl.model_dependent is True and bl.tag == "[H]"
    assert set(o["BrockhausLong_mixed"].measures["k_vol"]) == {"Q-model-free", "Q-model:heston"}


# --------------------------------------------------------------------------------------------- #
# units, read-only containers, Python scalars, no gamma_usd
# --------------------------------------------------------------------------------------------- #
def test_types_without_units_field_are_the_frozen_list(objs):
    for key in LABELLED:
        o = objs[key]
        has_units = "units" in {f.name for f in dataclasses.fields(o)}
        assert has_units == (_type_key(key) not in NO_UNITS_FIELD), key


@pytest.mark.parametrize("key", [k for k in LABELLED if k.split("_")[0] not in NO_UNITS_FIELD])
def test_units_cover_every_numeric_field(objs, key):
    o = objs[key]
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


@pytest.mark.parametrize("key", LABELLED + ("StartRecord", "RecalPositions"))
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


@pytest.mark.parametrize("key", LABELLED)
def test_no_gamma_usd_anywhere(objs, key):
    o = objs[key]
    names = [f.name for f in dataclasses.fields(o)]
    keys = list(_walk_keys(getattr(o, "units", {}) or {})) + list(_walk_keys(getattr(o, "measures", {}) or {}))
    keys += list(_walk_keys(getattr(o, "diagnostics", {}) or {}))
    assert not [k for k in names + keys if "gamma_usd" in k.lower()], key


# --------------------------------------------------------------------------------------------- #
# persistence records (§0.5; HP §9 Group 4)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", RECORD_TYPES)
def test_to_record_is_plain_json_with_a_valid_measure_entry(objs, key):
    rec = objs[key].to_record()
    assert isinstance(rec, dict), key
    text = json.dumps(rec, allow_nan=False)          # NaN must be None, arrays lists, instants ISO text
    back = json.loads(text)
    has_measure, has_measures = "measure" in back, "measures" in back
    assert has_measure or has_measures, f"{key}: record without a measure tag"
    if has_measure and back["measure"] is not None:
        assert validate_measure(back["measure"]) == back["measure"], key
    if has_measures and back["measures"] is not None:
        ms = back["measures"]
        assert isinstance(ms, dict) and ms, key
        for field, labels in ms.items():
            assert isinstance(labels, list) and labels, (key, field)
            for lab in labels:
                assert validate_measure(lab) == lab, (key, field, lab)
    assert (has_measure and back["measure"]) or (has_measures and back["measures"]), key


def test_every_box_point_record_carries_traded(objs):
    for p in objs["box_points"]:
        rec = json.loads(json.dumps(p.to_record(), allow_nan=False))
        assert rec["measure"] == "traded"
