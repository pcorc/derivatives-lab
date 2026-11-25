"""``dlab.structural.bs1973.structural_value``: goldens, opt-in sensitivities, R1 shapes, result type and
input policy (Phase 5 contract §9.1, §9.3; decisions C2, C4, R1, D-inf, D-measure).

Goldens come from ``dlab.tests._p5_oracle`` (own BSM on ``scipy.special.ndtr``; contract Appendix A
"BS-structural") and from central finite differences of the oracle, never from the code under test.

Sources: SPEC_black_scholes_1973 v1 §3.5, §6.2; v2 §3.7, §6.3; catalog BS.C10, BS.C16; ERRATA BS-15,
BS-19, BS-25, M15; Phase 5 interface contract §0.5, §9.
"""
from __future__ import annotations

import dataclasses
import math
import warnings
from types import MappingProxyType

import numpy as np
import pytest

from dlab.structural.bs1973 import StructuralResult, structural_value
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

BASE = dict(V=100.0, F=80.0, T=5.0, r=0.05, sigma=0.25)
VALUE_FIELDS = ("equity", "debt", "default_discount", "credit_spread", "riskless_debt")
GREEK_KEYS = ("dE_dV", "dD_dV", "dD_dF", "gamma_E", "q_default", "elasticity_D_F")
#: StructuralResult greek key -> the oracle's key (contract §9.3 "Extras")
ORACLE_GREEK = {"dE_dV": "N_d1", "dD_dV": "N_minus_d1", "dD_dF": "dD_dF", "q_default": "q_default",
                "elasticity_D_F": "elasticity_F"}


# --------------------------------------------------------------------------- goldens

@pytest.mark.replication
def test_golden_base_case_catalog_bs_c10():
    """Exact replication of catalog BS.C10 (V 100, F 80, T 5, r 5%, sigma_V 25%): E 42.4669272031,
    D 57.5330727969, discount 4.7709898489, spread 0.015933334629, F e^{-rT} 62.3040626457 (rtol 1e-12)."""
    res = structural_value(**BASE)
    gold = O.GOLDENS["BS-structural"].values["base"]
    live = O.structural(*BASE.values())
    for f in VALUE_FIELDS:
        assert_close(getattr(res, f), gold[f], rtol=1e-12, label=f"golden {f}")
        assert_close(getattr(res, f), live[f], rtol=1e-12, label=f"oracle {f}")
    # the contract's printed digits (documentation, S15) are consistent with the full-precision goldens
    for f, printed in (("equity", 42.4669272031), ("debt", 57.5330727969),
                       ("default_discount", 4.7709898489), ("credit_spread", 0.015933334629),
                       ("riskless_debt", 62.3040626457)):
        assert_close(getattr(res, f), printed, rtol=5e-11, label=f"printed {f}")


@pytest.mark.replication
def test_golden_extras_contract_9_3():
    """Exact: N(d1) 0.8698946809, N(-d1) 0.1301053191, dD/dF 0.5565317611, D-elasticity in F
    0.7738599509, N(-d2) 0.2853990735 (rtol 1e-10); gamma_E = phi(d1)/(V sigma sqrt T) vs the oracle."""
    res = structural_value(**BASE, greeks=True)
    gold = O.GOLDENS["BS-structural"].values["base"]
    for k, ok in ORACLE_GREEK.items():
        assert_close(res.greeks[k], gold[ok], rtol=1e-10, label=k)
    for k, printed in (("dE_dV", 0.8698946809), ("dD_dV", 0.1301053191), ("dD_dF", 0.5565317611),
                       ("elasticity_D_F", 0.7738599509), ("q_default", 0.2853990735)):
        assert_close(res.greeks[k], printed, rtol=1e-9, label=f"printed {k}")
    assert_close(res.greeks["gamma_E"], O.bs_gamma(100.0, 80.0, 5.0, 0.05, 0.25), rtol=1e-12,
                 label="gamma_E")
    assert set(res.greeks) == set(GREEK_KEYS)


def test_sensitivities_are_opt_in():
    assert structural_value(**BASE).greeks is None
    assert structural_value(**BASE, greeks=False).greeks is None
    for bad in ("yes", 1, None):
        with pytest.raises(ValueError, match="greeks"):
            structural_value(**BASE, greeks=bad)


@pytest.mark.parametrize("V,F,T,r,s", [(100.0, 80.0, 5.0, 0.05, 0.25), (60.0, 80.0, 2.0, -0.01, 0.4),
                                       (150.0, 50.0, 0.5, 0.03, 0.15)])
def test_sensitivities_match_oracle_finite_differences(V, F, T, r, s):
    """Raw calculus against central differences of the oracle's E and D (independent of dlab)."""
    res = structural_value(V, F, T, r, s, greeks=True)
    g = res.greeks
    h = 1e-4 * V
    E = lambda v: O.structural(v, F, T, r, s)["equity"]                     # noqa: E731
    D = lambda v, f=F: O.structural(v, f, T, r, s)["debt"]                  # noqa: E731
    assert_close(g["dE_dV"], (E(V + h) - E(V - h)) / (2 * h), atol=1e-8, label="dE/dV")
    assert_close(g["dD_dV"], (D(V + h) - D(V - h)) / (2 * h), atol=1e-8, label="dD/dV")
    # second difference: rounding noise ~ 4 eps E / h^2 (~4e-10 here) sets the atol
    assert_close(g["gamma_E"], (E(V + h) - 2 * E(V) + E(V - h)) / h**2, rtol=1e-5, atol=1e-8,
                 label="gamma")
    hf = 1e-4 * F
    assert_close(g["dD_dF"], (D(V, F + hf) - D(V, F - hf)) / (2 * hf), atol=1e-8, label="dD/dF")
    assert_close(g["elasticity_D_F"], F * g["dD_dF"] / res.debt, rtol=1e-14, label="elasticity")
    # q_default is the Q probability N(-d2): d(discount)/dF = e^{-rT} N(-d2)
    P = lambda f: O.structural(V, f, T, r, s)["default_discount"]           # noqa: E731
    assert_close(g["q_default"], (P(F + hf) - P(F - hf)) / (2 * hf) * math.exp(r * T), atol=1e-8,
                 label="N(-d2)")
    assert_close(g["dE_dV"] + g["dD_dV"], 1.0, rtol=1e-15, label="N(d1) + N(-d1)")


# --------------------------------------------------------------------------- identities

def test_value_identities_on_a_small_grid():
    V = np.geomspace(1.0, 500.0, 17)[:, None]
    s = np.array([0.02, 0.2, 0.9])[None, :]
    res = structural_value(V, 100.0, 3.0, 0.04, s)
    FD = 100.0 * math.exp(-0.12)
    scale = np.maximum(V, FD)
    assert_close(res.equity + res.debt - V, 0.0, atol=0.0 + 1e-14 * scale.max(), label="E + D = V")
    assert np.all(np.abs(res.equity + res.debt - V) <= 1e-14 * scale)
    assert_close(res.riskless_debt, FD, rtol=1e-15, label="F e^{-rT}")
    assert_close(res.default_discount, res.riskless_debt - res.debt, atol=1e-13 * FD,
                 label="discount = F e^{-rT} - D")


def test_negative_rates_are_priced():
    res = structural_value(100.0, 80.0, 5.0, -0.02, 0.25)
    ref = O.structural(100.0, 80.0, 5.0, -0.02, 0.25)
    for f in VALUE_FIELDS:
        assert_close(getattr(res, f), ref[f], rtol=1e-12, label=f)


# --------------------------------------------------------------------------- R1 shapes and result type

def test_r1_scalar_inputs_give_python_floats():
    res = structural_value(**BASE, greeks=True)
    for f in VALUE_FIELDS:
        assert type(getattr(res, f)) is float, f
    for k in GREEK_KEYS:
        assert type(res.greeks[k]) is float, k
    # numpy 0-d scalars count as scalars
    res0 = structural_value(np.float64(100.0), np.array(80.0), 5.0, 0.05, 0.25)
    assert type(res0.equity) is float


def test_r1_arrays_broadcast_and_one_element_arrays_stay_arrays():
    one = structural_value(np.array([100.0]), 80.0, 5.0, 0.05, 0.25, greeks=True)
    for f in VALUE_FIELDS:
        assert isinstance(getattr(one, f), np.ndarray) and getattr(one, f).shape == (1,), f
    for k in GREEK_KEYS:
        assert one.greeks[k].shape == (1,), k
    V = np.array([[50.0], [100.0], [150.0]])
    s = np.array([0.1, 0.2, 0.3, 0.4])
    res = structural_value(V, 80.0, 5.0, 0.05, s, greeks=True)
    for f in VALUE_FIELDS:
        a = getattr(res, f)
        assert a.shape == (3, 4) and a.dtype == np.float64, f
        assert not a.flags.writeable, f
    for k in GREEK_KEYS:
        assert res.greeks[k].shape == (3, 4) and not res.greeks[k].flags.writeable, k
    ref = O.structural(V, 80.0, 5.0, 0.05, s)
    for f in VALUE_FIELDS:
        assert_close(getattr(res, f), ref[f], rtol=1e-12, label=f)
    # cell-by-cell equality with scalar calls
    for i in range(3):
        for j in range(4):
            c = structural_value(float(V[i, 0]), 80.0, 5.0, 0.05, float(s[j]))
            assert_close(res.debt[i, j], c.debt, rtol=1e-15, label="cell")


def test_empty_input_gives_empty_arrays():
    res = structural_value(np.array([]), 80.0, 5.0, 0.05, 0.25, greeks=True)
    for f in VALUE_FIELDS:
        assert getattr(res, f).shape == (0,)
    assert res.diagnostics["n_spread_infinite"] == 0


def test_result_type_labels_units_and_immutability():
    res = structural_value(**BASE, greeks=True)
    assert isinstance(res, StructuralResult)
    params = StructuralResult.__dataclass_params__
    assert params.frozen and not params.eq
    assert res.measure == "Q" and res.model_id == "bs1973:structural"
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.equity = 1.0
    assert isinstance(res.units, MappingProxyType) and isinstance(res.diagnostics, MappingProxyType)
    assert isinstance(res.greeks, MappingProxyType)
    for f in VALUE_FIELDS + GREEK_KEYS + ("greeks",):
        assert isinstance(res.units.get(f), str) and res.units[f], f
    assert "probab" in res.units["q_default"].lower()
    assert "continuously compounded" in res.units["credit_spread"]
    with pytest.raises(TypeError):
        res.units["equity"] = "x"
    assert isinstance(res.diagnostics["warnings"], tuple)
    with pytest.raises(ValueError, match="measure"):
        StructuralResult(equity=1.0, debt=1.0, default_discount=0.0, credit_spread=0.0,
                         riskless_debt=1.0, greeks=None, measure="Q-model: bad", units={},
                         diagnostics={})


def test_docstring_states_scope_and_observability():
    doc = structural_value.__doc__ or ""
    import dlab.structural.bs1973 as mod
    text = (mod.__doc__ or "") + doc
    for needle in ("not observable", "Merton (1974)", "Sources:", "BS-25", "[R-exact]", "[X]",
                   "compound option"):
        assert needle in text, needle


# --------------------------------------------------------------------------- input policy

@pytest.mark.parametrize("arg,value,name", [
    ("V", -1.0, "V"), ("F", 0.0, "F"), ("F", -5.0, "F"), ("T", -0.1, "T"), ("sigma", -0.2, "sigma"),
    ("V", np.array([1.0, -1.0]), "V"),
])
def test_domain_violations_raise_naming_the_argument(arg, value, name):
    p = dict(BASE)
    p[arg] = value
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        structural_value(**p)


@pytest.mark.parametrize("arg,name", [("V", "V"), ("F", "F"), ("T", "T"), ("r", "r"),
                                      ("sigma", "sigma")])
@pytest.mark.parametrize("bad", [math.inf, -math.inf, None, "abc", [1.0, None], 1 + 2j])
def test_inf_none_and_non_numeric_raise_naming_the_argument(arg, name, bad):
    p = dict(BASE)
    p[arg] = bad
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        structural_value(**p)


def test_nan_propagates_per_cell_without_warnings():
    V = np.array([100.0, np.nan, 100.0, 100.0])
    s = np.array([0.25, 0.25, np.nan, 0.25])
    r = np.array([0.05, 0.05, 0.05, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = structural_value(V, 80.0, 5.0, r, s, greeks=True)
    for f in VALUE_FIELDS[:-1]:
        a = getattr(res, f)
        assert np.isfinite(a[0]) and np.all(np.isnan(a[1:])), f
    assert np.isnan(res.riskless_debt[3]) and np.isfinite(res.riskless_debt[:3]).all()
    for k in GREEK_KEYS:
        assert np.isfinite(res.greeks[k][0]) and np.all(np.isnan(res.greeks[k][1:])), k
    assert_close(res.equity[0], O.GOLDENS["BS-structural"].values["base"]["equity"], rtol=1e-12)
