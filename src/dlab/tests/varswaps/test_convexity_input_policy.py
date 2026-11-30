"""Input policy, measure rule and hygiene of ``dlab.varswaps.convexity`` (contract §10.2 "input policy" row).

kappa <= 0, theta <= 0, v0 < 0, xi < 0, T <= 0, +-inf, NaN, None and bools raise ValueError naming the
argument; ``params`` together with scalars raises; a Q ``HestonParams`` is accepted and a "P" one raises
naming params (VC1); the P5 varswaps unit-literal scan passes on ``convexity.py``; ``convexity`` imports no
``exposure``, ``structures`` or ``models`` module at any level (VC1); the module exports exactly the
contract names.

Sources: Phase 7 interface contract §0.2 (D-inf), §0.3 VC1, VC7, §10.1, §10.2, §13.4 pitfalls;
docs/conventions.md §2.
"""
from __future__ import annotations

import ast
import math
import pathlib
import types

import pytest

from dlab.models.heston import HestonParams
from dlab.tests.varswaps.test_varswaps_hygiene import unit_hygiene_findings
from dlab.varswaps import convexity as C

GOOD = dict(kappa=2.0, theta=0.04, xi=0.4, v0=0.04)
SOURCE = pathlib.Path(C.__file__)

BAD_PARAMS = [
    ("kappa", 0.0), ("kappa", -1.0), ("theta", 0.0), ("theta", -0.01), ("v0", -1e-9), ("xi", -0.1),
    ("kappa", math.inf), ("theta", -math.inf), ("xi", math.inf), ("v0", math.nan), ("kappa", None),
    ("xi", None), ("theta", True), ("v0", "0.04"), ("kappa", [2.0]),
]


@pytest.mark.parametrize("name,value", BAD_PARAMS)
def test_parameter_refusals_in_every_function(name, value):
    kw = {**GOOD, name: value}
    with pytest.raises(ValueError, match=name):
        C.cir_laplace(1.0, T=1.0, **kw)
    with pytest.raises(ValueError, match=name):
        C.integrated_variance_moments(T=1.0, **kw)
    with pytest.raises(ValueError, match=name):
        C.vol_swap_strike(1.0, **kw)
    with pytest.raises(ValueError, match=name):
        C.capped_variance_expectation(1.0, 0.25, **kw)


@pytest.mark.parametrize("T", [0.0, -1.0, math.inf, math.nan, None, True])
def test_maturity_refusals(T):
    with pytest.raises(ValueError, match="T"):
        C.cir_laplace(1.0, T=T, **GOOD)
    with pytest.raises(ValueError, match="T"):
        C.integrated_variance_moments(T=T, **GOOD)
    with pytest.raises(ValueError, match="T"):
        C.vol_swap_strike(T, **GOOD)
    with pytest.raises(ValueError, match="T"):
        C.capped_variance_expectation(T, 0.25, **GOOD)


@pytest.mark.parametrize("s", [-1e-3, math.inf, -math.inf, [1.0, -2.0], "x", None, True])
def test_cir_laplace_refuses_bad_s(s):
    with pytest.raises(ValueError, match="s"):
        C.cir_laplace(s, T=1.0, **GOOD)


@pytest.mark.parametrize("rho", [math.inf, math.nan, 1.5, -1.01, True, "0"])
def test_rho_is_validated_even_though_it_is_ignored(rho):
    with pytest.raises(ValueError, match="rho"):
        C.vol_swap_strike(1.0, rho=rho, **GOOD)
    with pytest.raises(ValueError, match="rho"):
        C.capped_variance_expectation(1.0, 0.25, rho=rho, **GOOD)


def test_params_and_scalars_are_exclusive_and_complete():
    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
    for fn, args in ((C.vol_swap_strike, (1.0,)), (C.capped_variance_expectation, (1.0, 0.25))):
        with pytest.raises(ValueError, match="params"):
            fn(*args, params=hp, kappa=2.0)
        with pytest.raises(ValueError, match="params"):
            fn(*args, params=hp, rho=0.0)
        with pytest.raises(ValueError, match="xi"):
            fn(*args, kappa=2.0, theta=0.04, v0=0.04)            # xi missing
        with pytest.raises(ValueError, match="params"):
            fn(*args, params=types.SimpleNamespace(kappa=2.0, theta=0.04, v0=0.04))   # no xi attribute
        with pytest.raises(ValueError, match="xi"):
            fn(*args, params=types.SimpleNamespace(kappa=2.0, theta=0.04, xi=-1.0, v0=0.04))


def test_p_labelled_params_are_refused_naming_params():
    hp = HestonParams(kappa=2.0, theta=0.04, xi=0.4, rho=-0.7, v0=0.04)
    p = hp.to_p(0.5, provenance="test")
    with pytest.raises(ValueError, match="params"):
        C.vol_swap_strike(1.0, params=p)
    with pytest.raises(ValueError, match="params"):
        C.capped_variance_expectation(1.0, 0.25, params=p)
    duck_p = types.SimpleNamespace(kappa=2.0, theta=0.04, xi=0.4, v0=0.04, measure="P")
    with pytest.raises(ValueError, match="params"):
        C.vol_swap_strike(1.0, params=duck_p)
    # a Q label and the scalar form are accepted
    assert math.isfinite(C.vol_swap_strike(1.0, params=hp).k_vol)


def test_feller_violation_is_allowed():
    r = C.vol_swap_strike(1.0, kappa=0.5, theta=0.02, xi=1.5, v0=0.0)
    assert math.isfinite(r.k_vol) and r.diagnostics["feller_satisfied"] is False


def test_v0_zero_is_allowed():
    assert math.isfinite(C.vol_swap_strike(0.5, kappa=2.0, theta=0.04, xi=0.4, v0=0.0).k_vol)


def test_unit_literal_hygiene_passes_on_convexity():
    assert unit_hygiene_findings(SOURCE.read_text(encoding="utf-8")) == []


def test_convexity_imports_no_exposure_structures_or_models():
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    banned = ("exposure", "structures", "models", "viz", "calibration")
    found = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [("." * node.level) + (node.module or "")] + [
                ("." * node.level) + (node.module + "." if node.module else "") + a.name for a in node.names]
        else:
            continue
        for m in mods:
            parts = m.replace(".", " ").split()
            if any(p in banned for p in parts):
                found.append(m)
    assert not found, found


def test_public_names():
    assert set(C.__all__) == {
        "BASIS", "TAYLOR_UNRELIABLE_SD_OVER_MEAN", "cir_laplace", "integrated_variance_moments", "IVMoments",
        "vol_swap_strike", "VolSwapStrike", "brockhaus_long", "BrockhausLong", "discrete_monitoring_ratio",
        "capped_variance_expectation", "CappedVariance"}
    assert C.BASIS == "continuous_qv_act365f"
    assert C.TAYLOR_UNRELIABLE_SD_OVER_MEAN == 0.5


@pytest.mark.parametrize("rho", [7.0, -1.01, math.inf, math.nan, True, "abc", [0.1]])
def test_params_rho_gets_the_same_validation_as_the_scalar_route(rho):
    """Review R5-03: a duck-typed params.rho is validated like the scalar ``rho`` keyword (finite real in
    [-1, 1]) and the error names params.rho; it is never recorded silently in diagnostics["rho_ignored"]."""
    p = types.SimpleNamespace(kappa=2.0, theta=0.04, xi=0.4, v0=0.04, rho=rho)
    with pytest.raises(ValueError, match=r"params\.rho"):
        C.vol_swap_strike(1.0, params=p)
    with pytest.raises(ValueError, match=r"params\.rho"):
        C.capped_variance_expectation(1.0, 0.25, params=p)


def test_valid_params_rho_and_missing_rho_are_accepted():
    for rho, recorded in ((-1.0, -1.0), (0.3, 0.3), (None, None)):
        p = types.SimpleNamespace(kappa=2.0, theta=0.04, xi=0.4, v0=0.04, rho=rho)
        assert C.vol_swap_strike(1.0, params=p).diagnostics["rho_ignored"] == recorded
