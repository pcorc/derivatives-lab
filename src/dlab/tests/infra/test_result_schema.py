"""Tests for the Phase 2 result schema in dlab.core.result (contract §2).

Covers: the frozen positional order of GreekVector / PricingResult (every Phase 1 construction
keeps working, keyword and positional); the new keyword-only GreekVector fields (epsilon and the
eight higher-order Greeks) and ``vega_kind`` validation; the module constants (FIRST_ORDER,
HIGHER_ORDER, GREEK_FIELDS, GREEK_UNITS, VEGA_KINDS, MEASURE_LABELS, MEASURE_PREFIXES);
``validate_measure`` over the docs/conventions.md §4 vocabulary (incl. ``Q-model:`` with an empty
suffix rejected); and the new ``PricingResult.measure`` / ``model_id`` fields (D-measure).
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

import dlab
from dlab.core import result as R
from dlab.core.result import (
    FIRST_ORDER, GREEK_FIELDS, GREEK_UNITS, HIGHER_ORDER, MEASURE_LABELS, MEASURE_PREFIXES,
    VEGA_KINDS, GreekVector, PricingResult, validate_measure,
)
from dlab.tests._helpers import assert_close

# ---------------------------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------------------------


def test_field_constants_exact():
    assert FIRST_ORDER == ("delta", "gamma", "vega", "theta", "rho", "epsilon")
    assert HIGHER_ORDER == ("vanna", "volga", "charm", "veta", "speed", "zomma", "color", "ultima")
    assert GREEK_FIELDS == FIRST_ORDER + HIGHER_ORDER
    assert len(set(GREEK_FIELDS)) == len(GREEK_FIELDS) == 14
    assert VEGA_KINDS == ("sigma", "sqrt_v0", "normal_sigma")
    assert MEASURE_LABELS == ("Q", "Q-model-free", "P", "traded")
    assert MEASURE_PREFIXES == ("Q-model:", "P-forecast:")


def test_every_greek_field_is_a_dataclass_field():
    names = {f.name for f in dataclasses.fields(GreekVector)}
    assert set(GREEK_FIELDS) <= names
    assert names == set(GREEK_FIELDS) | {"extras", "vega_kind"}


def test_greek_units_cover_every_field_with_raw_calculus_text():
    assert set(GREEK_UNITS) == set(GREEK_FIELDS)
    for name, text in GREEK_UNITS.items():
        assert isinstance(text, str) and text.strip(), name
    # raw-calculus conventions (docs/conventions.md §2): per 1.00 sigma, per calendar year,
    # q-fixed rho
    assert "1.00" in GREEK_UNITS["vega"] and "vega_kind" in GREEK_UNITS["vega"]
    for name in ("theta", "charm", "veta", "color"):
        assert "per calendar year" in GREEK_UNITS[name], name
    assert "q fixed" in GREEK_UNITS["rho"] and "r fixed" in GREEK_UNITS["epsilon"]
    # display scaling never appears in the raw layer
    for text in GREEK_UNITS.values():
        assert "per day" not in text and "vol point" not in text and "per 1%" not in text


# ---------------------------------------------------------------------------------------------
# GreekVector
# ---------------------------------------------------------------------------------------------


def test_greekvector_legacy_positional_and_keyword_constructions():
    """Every Phase 1 construction keeps working unchanged (positional order is frozen)."""
    extras = {"dv0": 1.0}
    g = GreekVector(0.5, 0.02, 37.5, -6.4, 53.2, extras)
    assert_close([g.delta, g.gamma, g.vega, g.theta, g.rho], [0.5, 0.02, 37.5, -6.4, 53.2],
                 rtol=1e-15, label="positional order delta, gamma, vega, theta, rho")
    assert g.extras is extras
    g = GreekVector(delta=0.5, gamma=0.02, vega=37.5, theta=-6.4, rho=53.2)
    assert g.extras == {} and g.vega_kind == "sigma"
    for f in HIGHER_ORDER + ("epsilon",):
        assert getattr(g, f) is None, f
    g = GreekVector(**{k: np.arange(3.0) for k in ("delta", "gamma", "vega", "theta", "rho")})
    assert g.delta.shape == (3,)
    assert GreekVector().delta is None


def test_greekvector_extras_default_is_not_shared():
    a, b = GreekVector(), GreekVector()
    a.extras["x"] = 1.0
    assert b.extras == {}


def test_greekvector_new_fields_are_keyword_only():
    with pytest.raises(TypeError):
        GreekVector(0.5, 0.02, 37.5, -6.4, 53.2, {}, -50.0)   # epsilon cannot be positional
    vals = {f: float(i) for i, f in enumerate(GREEK_FIELDS)}
    g = GreekVector(**vals, extras={"rho_b": -1.87}, vega_kind="sqrt_v0")
    assert_close([getattr(g, f) for f in GREEK_FIELDS], [vals[f] for f in GREEK_FIELDS],
                 atol=1e-15, label="every field stored under its own name")
    assert_close(g.extras["rho_b"], -1.87, rtol=1e-15, label="extras rho_b")
    assert g.vega_kind == "sqrt_v0"


def test_greekvector_keeps_slots():
    g = GreekVector()
    assert not hasattr(g, "__dict__")
    with pytest.raises(AttributeError):
        g.not_a_greek = 1.0  # slots: no ad-hoc attributes (typos fail loudly)


@pytest.mark.parametrize("kind", VEGA_KINDS)
def test_vega_kind_accepts_vocabulary(kind):
    assert GreekVector(vega=1.0, vega_kind=kind).vega_kind == kind


@pytest.mark.parametrize("kind", ["", "Sigma", "sqrtv0", "vol", "normal", " sigma", None, 1,
                                  ["sigma"]])
def test_vega_kind_rejects_everything_else(kind):
    with pytest.raises(ValueError, match="vega_kind"):
        GreekVector(vega=1.0, vega_kind=kind)


# ---------------------------------------------------------------------------------------------
# validate_measure
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("label", ["Q", "Q-model-free", "P", "traded", "Q-model:merton",
                                   "Q-model:heston", "Q-model:binomial:crr", "P-forecast:garch",
                                   "P-forecast:har-rv"])
def test_validate_measure_accepts_vocabulary(label):
    assert validate_measure(label) == label


@pytest.mark.parametrize("label", [
    "", "q", "p", "Q-model", "Q-model:", "P-forecast", "P-forecast:", "Q-model: heston",
    "Q-model:he ston", "Q-model:heston ", " Q", "Q ", "risk-neutral", "physical",
    "Q-forecast:garch", "P-model:x", "Traded", "dQ/dP (dimensionless reweighting)", None, 1, b"Q",
])
def test_validate_measure_rejects_everything_else(label):
    with pytest.raises(ValueError, match="measure"):
        validate_measure(label)


def test_validate_measure_error_names_vocabulary():
    with pytest.raises(ValueError) as exc:
        validate_measure("Q-model:")
    msg = str(exc.value)
    assert "Q-model:" in msg and "non-empty" in msg and "'Q-model:'" in msg


# ---------------------------------------------------------------------------------------------
# PricingResult
# ---------------------------------------------------------------------------------------------


def test_pricingresult_legacy_constructions_and_defaults():
    r = PricingResult(10.45)
    assert_close(r.price, 10.45, rtol=1e-15, label="price")
    assert r.greeks is None and r.stderr is None and r.diagnostics == {}
    assert r.measure == "Q" and r.model_id is None
    g, diag = GreekVector(delta=0.6), {"model": "x"}
    r = PricingResult(10.45, g, 0.01, diag)                      # positional, Phase 1 order
    assert r.greeks is g and r.diagnostics is diag
    assert_close(r.stderr, 0.01, rtol=1e-15, label="stderr (third positional)")
    r = PricingResult(price=np.ones(2), greeks=g, stderr=None, diagnostics={"a": 1})
    assert r.price.shape == (2,) and r.measure == "Q"
    a, b = PricingResult(1.0), PricingResult(2.0)
    a.diagnostics["k"] = 1
    assert b.diagnostics == {}


def test_pricingresult_measure_and_model_id_fields():
    r = PricingResult(1.0, measure="Q-model:merton", model_id="merton")
    assert (r.measure, r.model_id) == ("Q-model:merton", "merton")
    r = PricingResult(1.0, None, None, {}, "Q-model:heston", "heston")  # after diagnostics
    assert (r.measure, r.model_id) == ("Q-model:heston", "heston")
    for mid in ("black_scholes", "binomial:crr", "finite_difference:cn", "monte_carlo:asian",
                "heston_mc"):
        assert PricingResult(1.0, model_id=mid).model_id == mid
    assert not hasattr(r, "__dict__")


@pytest.mark.parametrize("label", ["Q-model:", "risk_neutral", "", None])
def test_pricingresult_rejects_invalid_measure(label):
    with pytest.raises(ValueError, match="measure"):
        PricingResult(1.0, measure=label)


@pytest.mark.parametrize("mid", ["", "   ", 3, ("heston",)])
def test_pricingresult_rejects_invalid_model_id(mid):
    with pytest.raises(ValueError, match="model_id"):
        PricingResult(1.0, model_id=mid)


def test_public_reexports():
    """dlab.core re-exports the schema; the top-level facade keeps its Phase 1 names."""
    from dlab import core
    for name in ("GreekVector", "PricingResult", "validate_measure", "GREEK_FIELDS",
                 "FIRST_ORDER", "HIGHER_ORDER", "GREEK_UNITS", "VEGA_KINDS", "MEASURE_LABELS",
                 "MEASURE_PREFIXES"):
        assert getattr(core, name) is getattr(R, name), name
    assert dlab.GreekVector is GreekVector and dlab.PricingResult is PricingResult


def test_existing_pricers_still_build_results():
    """Smoke: a Phase 1 pricer output is still a valid PricingResult under the new schema."""
    from dlab.models import black_scholes
    res = black_scholes.price(100.0, 100.0, 1.0, 0.05, 0.2, greeks=True)
    assert isinstance(res, PricingResult) and isinstance(res.greeks, GreekVector)
    assert res.measure == "Q" and res.greeks.vega_kind == "sigma"
