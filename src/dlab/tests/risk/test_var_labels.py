"""Measure labels of the P-scenario pipeline (Phase 8 contract §10.2 VR-G8; VR2; §0.5 label table).

Rules (exact): a ``PShockSample`` carries its generator's P label ("P" or "P-forecast:<model>"; also the
``measure`` property); a deterministic or Q-labelled source raises naming the argument (GARCH ``sim``, RFSV /
Heston ``paths``, a hand-built sample ``distribution_measure``); ``VaRResult`` records the distribution label and
the pricing measures of the revaluation (``ScenarioResult.measures``) and is mixed: var, es, var_ci, es_se, the
Taylor fields and the P&L arrays → (distribution label, *pricing measures); base_value and financing_component →
the pricing measures; no single ``measure`` field; every label passes ``validate_measure``; ``to_record()`` is
JSON-serializable and carries the labels; the revaluation is called with ``shock_source`` = the P label; every
numeric field has a ``units`` entry; result types are ``eq=False`` dataclasses with read-only arrays.

Sources: Phase 8 interface contract §0.3 VR2, §0.5 (labels, dataclasses), §10.2 VR-G8; conventions §4.
"""
from __future__ import annotations

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest

from dlab.core.result import validate_measure
from dlab.exposure.p_scenarios import PShockSample, VaRResult, shocks_from_garch, var_report
from dlab.tests.risk.test_shock_adapters import (ONE_DAY, UND, call_book, equity_book, garch_sample, garch_sim,
                                                  snapshot)

MIXED = ("var", "es", "var_ci", "es_se", "pnl", "var_taylor", "es_taylor", "taylor_error", "pnl_taylor")


@pytest.fixture(scope="module")
def res():
    s = garch_sample(1, 1000, seed=8)
    return var_report(call_book(), snapshot(), s, financing="premium")


def test_sample_carries_the_generator_p_label():
    s = garch_sample(1, 10)
    assert s.distribution_measure == "P" and s.measure == "P"
    validate_measure(s.measure)


def test_p_forecast_label_passes_through():
    sim = garch_sim(2, 4)
    duck = SimpleNamespace(returns=sim.returns, spec=sim.spec, params=sim.params, measure="P-forecast:garch11",
                           diagnostics=dict(sim.diagnostics))
    s = shocks_from_garch(duck, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    assert s.distribution_measure == "P-forecast:garch11"
    r = var_report(equity_book(), snapshot(), s, financing="none")
    assert r.distribution_measure == "P-forecast:garch11"
    assert r.measures["var"] == ("P-forecast:garch11", "traded")


@pytest.mark.parametrize("label", ["Q", "Q-model:heston", "Q-model-free", "traded", "deterministic", None, "p"])
def test_non_p_sources_raise_naming_the_argument(label):
    sim = garch_sim(2, 4)
    duck = SimpleNamespace(returns=sim.returns, spec=sim.spec, params=sim.params, measure=label,
                           diagnostics=dict(sim.diagnostics))
    with pytest.raises(ValueError, match="sim"):
        shocks_from_garch(duck, underlying=UND, horizon_sessions=1, horizon_years=ONE_DAY)
    good = garch_sample(1, 4)
    fields = {f.name: getattr(good, f.name) for f in dataclasses.fields(good)}
    fields["distribution_measure"] = label
    with pytest.raises(ValueError, match="distribution_measure"):
        PShockSample(**fields)


def test_var_result_labels_are_mixed_and_valid(res):
    assert res.distribution_measure == "P" and res.pricing_measures == ("Q",)
    names = {f.name for f in dataclasses.fields(res)}
    assert "measure" not in names and "measures" in names
    for k in MIXED:
        assert res.measures[k] == ("P", "Q"), k
    assert res.measures["base_value"] == ("Q",) and res.measures["financing_component"] == ("Q",)
    for k, labs in res.measures.items():
        assert k in names, k
        for lab in labs:
            validate_measure(lab)
    assert res.diagnostics["revaluation"]["shock_source"] == "P"


def test_equity_rows_add_the_traded_label():
    s = garch_sample(1, 200, seed=2)
    book_e = equity_book()
    r = var_report(book_e, snapshot(), s, financing="none")
    assert r.pricing_measures == ("traded",) and r.measures["var"] == ("P", "traded")


def test_units_cover_every_numeric_field(res):
    for f in dataclasses.fields(res):
        v = getattr(res, f.name)
        numeric = isinstance(v, (int, float, np.ndarray)) and not isinstance(v, bool)
        if f.name in ("var", "es", "var_ci", "es_se", "var_taylor", "es_taylor", "taylor_error", "pnl_taylor",
                      "alpha"):
            numeric = True
        if numeric and f.name not in ("seed",):
            assert f.name in res.units and res.units[f.name], f.name
    s = garch_sample(1, 4)
    for name in ("spot_shocks", "v_T", "horizon_sessions", "horizon_years", "drift", "n_paths", "n_invalid"):
        assert s.units[name], name


def test_result_types_are_frozen_eq_false_and_read_only(res):
    for cls in (PShockSample, VaRResult):
        assert dataclasses.is_dataclass(cls)
        assert cls.__dataclass_params__.eq is False and cls.__dataclass_params__.frozen is True
    assert not res.pnl.flags.writeable and not res.pnl_taylor["A"].flags.writeable
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.var = {}                                        # type: ignore[misc]
    with pytest.raises(TypeError):
        res.var[0.01] = 0.0                                 # type: ignore[index]
    assert isinstance(res.var[0.01], float) and isinstance(res.base_value, float)
    assert isinstance(res.n_scenarios, int) and isinstance(res.horizon_sessions, int)


def test_to_record_is_json_serializable_with_labels(res):
    rec = res.to_record()
    text = json.dumps(rec, allow_nan=False)
    back = json.loads(text)
    assert back["distribution_measure"] == "P" and back["pricing_measures"] == ["Q"]
    assert back["measures"]["var"] == ["P", "Q"]
    for lab in back["pricing_measures"] + [back["distribution_measure"]]:
        validate_measure(lab)
    assert set(back["var"]) == {"0.01", "0.025"}
    assert back["financing"] == "premium" and back["transaction_costs"] == 0.0
    assert back["point_in_time"] is False and back["reason"] == "origin_state_unverified"
    assert "pnl" not in back
