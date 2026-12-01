"""Plot-data and text-table tests for ``dlab.viz.structures`` (Phase 4 contract §12; catalog DO.C18).

Pure numpy; always runs (the numpy-1.26 venv has no matplotlib and runs these too).

Wave 1 (builder B6, part A) covers:
- F1 ``binomial_convergence_data``: CRR and Leisen-Reimer European call values for odd n 11…401,
  their signed errors against the closed form, the DO-08 anchor at n = 201 (LR −7.406702e-6,
  CRR +4.043070e-3, |LR(201) − BS| < 1e-5) and the empirical log-log orders (CRR ≈ −1, LR ≈ −2).
- F2 ``dynamics_smile_data``: one call chain under flat BS 22%, Merton and Heston at the DO-09
  market (S = K = 100, T .5, r .05, q .01), inverted to BS implied vols; ATM calls 7.1433 /
  9.1557 / 6.7993; per-series measure labels (§0.5: "Q", "Q-model:merton", "Q-model:heston").
- ``format_blotter``, ``format_t1``, ``format_t2``, ``format_t3`` against the contract types (§2.5,
  §8, §9), exercised with test-local stand-ins built from oracle numbers.
- Import rules (§12): ``import dlab.viz.structures`` imports neither matplotlib nor (checked with
  the fixtures module purged first, since the package imports it after G7)
  ``dlab.structures.fixtures``; the module has no module-level fixtures import, and params=None is
  resolved at call time (a patched fixtures mapping is the one used).

Part B (gate G6) covers, on the real ``dlab.structures`` results:
- F3 ``cost_curve_data``: Π(1.02 / 1.1568 / 1.5 · S0) = 700.989125 / 737.113240 / 751.839993,
  the budget 737.106282, the crossing at the plug (|Π(K_plug) − budget| ≤ 1e-6), a typed solve
  failure kept as a NaN plug, the clock check.
- F4 ``payoff_figure_data``: the DO-04 static and D7 plateaus (mock and Ticket B), nav_T vs the
  oracle, the buffer band and the kinks on the grid.
- F5 ``mark_walk_data``: the curve at today's spot equals the F5 package (rtol 1e-12), the package
  vs the oracle closed form across spot, the expiry outcome vs the oracle nav_T.
- F6 ``engine_smile_data``: the §5.2 smile values (flat, skew, Merton, Heston at 0.70 / 1.00 /
  1.30), the structure-strike IVs vs oracle prices inverted by the oracle BS, the plug zone.
- F7 ``cap_curve_panels``: the endpoints 11.4898 / 25.1509% and 16.2182 / 15.3695% (1e-8).
- T1, T2, T3 and the blotter printed from the real EngineTable, LegJacobian, StructureGrid and
  RollResult blotter.
- Every plot-data object: frozen, eq=False, read-only arrays and mappings, a units entry per numeric
  field, measure or measures per §0.5 (keys name a field or a series; no P label; the full mapping
  for F4 and F5), a caption that states its parameters.

Part C covers owner decision D6 where the bases differ (Ticket B: ref 734.53, L 739.17; the mock
has ref = L = spot): F3 strikes, fixed legs and plug ratio off L and both caps (G20 row); F6 smile
abscissa and buffer-put markers vs ref, caps vs L; F7 both cap bases; F5 returns vs ref; the F4
caption's two cap bases.

Goldens come from ``dlab.tests._p4_oracle`` (own BSM, CRR, LR, Merton series, the repo Lewis
oracle for Heston), computed at runtime or taken from its constants; never from the engines that
``dlab.viz.structures`` calls. The F1 / F2 anchor tests are replication tests (R-exact: DO-08 and
the DO-09 market).

Sources: Phase 4 interface contract §12, §0.5 (measure labels, units, eq=False), §13.4; SPEC
DEFINED_OUTCOME_STRUCTURES §4 (F1, F2, T1-T3), §9 item 11; specs/COMPONENT_CATALOG.md DO.C18;
ERRATA DO-01, DO-08, DO-09, DO-25.
"""
from __future__ import annotations

import ast
import dataclasses
import math
import os
import pathlib
import subprocess
import sys
import textwrap
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest

import dlab.viz.structures as VS
from dlab.core.result import validate_measure
from dlab.structures._schema import BP, LEG_ROLES, SMILE_RATIOS, T3_SPOT_SHOCKS, T3_VOL_SHOCKS
from dlab.tests import _p4_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

MODULE_PATH = pathlib.Path(VS.__file__).resolve()
SRC_ROOT = MODULE_PATH.parents[2]          # the directory that contains the dlab package

# canonical parameter mappings built from the oracle inputs (SPEC F1; F2 market INFERRED per DO-09)
F1_PARAMS = {k: O.F1[k] for k in ("S", "K", "T", "r", "q", "sigma")}
F2_PARAMS = {
    **{k: O.F2[k] for k in ("S", "K", "T", "r", "q")},
    "bs": dict(O.F2["bs"]), "merton": dict(O.F2["merton"]), "heston": dict(O.F2["heston"]),
}
SERIES = ("bs", "merton", "heston")
F2_MEASURES = {"bs": ("Q",), "merton": ("Q-model:merton",), "heston": ("Q-model:heston",)}


@pytest.fixture(scope="module")
def f1():
    return VS.binomial_convergence_data(params=F1_PARAMS)


@pytest.fixture(scope="module")
def f2():
    return VS.dynamics_smile_data(params=F2_PARAMS)


def _f1_oracle(kind: str, n: int) -> float:
    p = O.F1
    fn = O.crr if kind == "crr" else O.lr
    return fn(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], n, 1)


def _f1_bs() -> float:
    p = O.F1
    return O.bs(p["S"], p["K"], p["T"], p["r"], p["q"], p["sigma"], 1)


def _f2_oracle(series: str, K: float) -> float:
    p = O.F2
    S, T, r, q = p["S"], p["T"], p["r"], p["q"]
    if series == "bs":
        return O.bs(S, K, T, r, q, p["bs"]["sigma"], 1)
    if series == "merton":
        m = p["merton"]
        return O.merton_series(S, K, T, r, q, m["sigma"], m["lam"], m["mu_j"], m["delta"], 1)
    h = p["heston"]
    return O.heston_lewis(S, K, T, r, q, h["kappa"], h["theta"], h["xi"], h["rho"], h["v0"], 1)


# --------------------------------------------------------------------------------------------- #
# shared checks: labels, units, immutability (contract §0.5)
# --------------------------------------------------------------------------------------------- #
def _is_numeric(v) -> bool:
    if isinstance(v, (bool, int, float, np.number)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, MappingProxyType) or isinstance(v, dict):
        return any(_is_numeric(x) for x in v.values())
    return False


def _check_labels_units_frozen(obj, *, mixed: bool) -> None:
    cls = type(obj)
    assert dataclasses.is_dataclass(obj)
    params = cls.__dataclass_params__
    assert params.frozen and not params.eq, "plot data must be frozen with eq=False (§0.5)"
    assert all(f.kw_only for f in dataclasses.fields(obj))
    if mixed:
        assert not hasattr(obj, "measure"), "a mixed-label object carries measures only"
        assert isinstance(obj.measures, MappingProxyType) and obj.measures
        for key, labels in obj.measures.items():
            assert isinstance(labels, tuple) and labels
            for lab in labels:
                validate_measure(lab)
    else:
        assert not hasattr(obj, "measures"), "a single-label object carries measure only"
        validate_measure(obj.measure)
    assert isinstance(obj.units, MappingProxyType)
    skip = {"units", "diagnostics", "measures"}
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if f.name not in skip and _is_numeric(v):
            assert f.name in obj.units, f"no units entry for numeric field {f.name!r}"
        if isinstance(v, np.ndarray):
            assert not v.flags.writeable, f"{f.name} must be read-only"
        if isinstance(v, dict):
            raise AssertionError(f"{f.name} must be a read-only mapping, got dict")
        if isinstance(v, MappingProxyType):
            for x in v.values():
                if isinstance(x, np.ndarray):
                    assert not x.flags.writeable, f"{f.name} arrays must be read-only"
    assert isinstance(obj.caption, str) and obj.caption
    with pytest.raises(dataclasses.FrozenInstanceError):
        obj.caption = "x"


# --------------------------------------------------------------------------------------------- #
# F1 binomial convergence
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_f1_anchor_errors_at_201_match_oracle(f1):
    """R-exact (DO-08): signed LR(201) − BS and CRR(201) − BS vs the oracle lattices at runtime."""
    bs = _f1_bs()
    lr201 = _f1_oracle("lr", 201) - bs
    crr201 = _f1_oracle("crr", 201) - bs
    assert f1.anchor_steps == 201
    assert_close(f1.lr_error_at_anchor, lr201, atol=1e-9)
    assert_close(f1.crr_error_at_anchor, crr201, atol=1e-7)
    assert_close(f1.lr_error_at_anchor, O.F1_VALUES["lr201_minus_bs"], atol=1e-9)
    assert_close(f1.crr_error_at_anchor, O.F1_VALUES["crr201_minus_bs"], atol=1e-7)
    assert f1.lr_error_at_anchor < 0.0 < f1.crr_error_at_anchor          # signed (contract G16)
    assert abs(f1.lr_error_at_anchor) < 1e-5 and f1.anchor_holds is True  # SPEC §9 item 11
    assert_close(f1.anchor_bound, 1e-5, rtol=1e-15)
    i = int(np.flatnonzero(f1.steps == 201)[0])
    assert_close(f1.lr_error[i], f1.lr_error_at_anchor, rtol=1e-15, atol=0.0)
    assert_close(f1.crr_error[i], f1.crr_error_at_anchor, rtol=1e-15, atol=0.0)


def test_f1_default_steps_and_curves_match_oracle(f1):
    assert f1.steps.tolist() == list(range(11, 402, 10))
    assert f1.steps.dtype.kind == "i"
    bs = _f1_bs()
    assert_close(f1.bs, bs, rtol=1e-13)
    assert_close(f1.bs, O.F1_VALUES["bs"], rtol=1e-12)
    crr = np.array([_f1_oracle("crr", int(n)) for n in f1.steps])
    lr = np.array([_f1_oracle("lr", int(n)) for n in f1.steps])
    assert_close(f1.crr, crr, atol=1e-11)
    assert_close(f1.lr, lr, atol=1e-11)
    assert_close(f1.crr_error, crr - bs, atol=1e-11)
    assert_close(f1.lr_error, lr - bs, atol=1e-11)


def test_f1_empirical_orders(f1):
    """CRR converges like 1/n (oscillating), LR like 1/n² (contract §5: −0.987 / −1.976)."""
    bs = _f1_bs()
    n = f1.steps.astype(float)
    crr_err = np.array([_f1_oracle("crr", int(k)) for k in f1.steps]) - bs
    lr_err = np.array([_f1_oracle("lr", int(k)) for k in f1.steps]) - bs
    assert -1.2 < f1.crr_slope < -0.8
    assert -2.2 < f1.lr_slope < -1.8
    # the slope is fitted to errors ~1e-5 of prices ~10: Linux CI 5e-8 apart from this recomputation
    assert_close(f1.crr_slope, loglog_slope(n, crr_err), atol=5e-7)
    assert_close(f1.lr_slope, loglog_slope(n, lr_err), atol=5e-7)
    # LR is orders of magnitude better than CRR at every n (the "cure")
    assert np.all(np.abs(f1.lr_error) < 0.05 * np.abs(f1.crr_error))


def test_f1_anchor_is_reported_when_201_is_not_on_the_grid(f1):
    d = VS.binomial_convergence_data(params=F1_PARAMS, steps=(11, 21, 31))
    assert d.steps.tolist() == [11, 21, 31]
    assert_close(d.lr_error_at_anchor, f1.lr_error_at_anchor, rtol=1e-15, atol=0.0)
    assert_close(d.crr_error_at_anchor, f1.crr_error_at_anchor, rtol=1e-15, atol=0.0)
    assert np.isfinite(d.crr_slope) and np.isfinite(d.lr_slope)


def test_f1_caption_states_parameters(f1):
    c = f1.caption
    for s in ("F1", "S 100", "K 105", "T 0.5", "r 0.05", "q 0.01", "σ 0.22", "odd n 11…401",
              "CRR", "Leisen-Reimer", "|LR(201) − BS| = 7.4067e-6 < 1e-5", "DO-08",
              "CRR(201) − BS = +4.0431e-3"):
        assert s in c, (s, c)


def test_f1_measure_units_and_immutability(f1):
    _check_labels_units_frozen(f1, mixed=False)
    assert f1.measure == "Q"
    for name in ("bs", "crr_slope", "lr_slope", "crr_error_at_anchor", "lr_error_at_anchor",
                 "anchor_bound", "S", "K", "T", "r", "q", "sigma"):
        assert type(getattr(f1, name)) is float, name
    assert type(f1.anchor_steps) is int and f1.right == "call" and f1.style == "european"
    assert f1.params_source == "caller"
    for name in ("crr", "lr", "crr_error", "lr_error", "steps"):
        assert getattr(f1, name).shape == (40,)


def test_f1_is_deterministic(f1):
    d = VS.binomial_convergence_data(params=F1_PARAMS)
    for name in ("crr", "lr", "crr_error", "lr_error"):
        assert_close(getattr(d, name), getattr(f1, name), rtol=1e-15, atol=0.0)
    assert d.caption == f1.caption


@pytest.mark.parametrize("steps", [
    (11, 20, 31),            # even n (LR needs odd)
    (11, 11, 21),            # not strictly increasing
    (21, 11),
    (11,),                   # one point: no convergence order
    (),
    (11.0, 21.0),            # floats are not step counts
    (True, 3),
    (-1, 3),
    "11,21",
    np.array([[11, 21]]),
])
def test_f1_invalid_steps_raise_naming_steps(steps):
    with pytest.raises(ValueError, match="steps"):
        VS.binomial_convergence_data(params=F1_PARAMS, steps=steps)


@pytest.mark.parametrize("change, name", [
    ({"sigma": None}, "sigma"),
    ({"S": float("nan")}, "S"),
    ({"K": -105.0}, "K"),
    ({"T": 0.0}, "T"),
    ({"sigma": 0.0}, "sigma"),
    ({"r": float("inf")}, "r"),
    ({"q": True}, "q"),
])
def test_f1_invalid_params_raise_naming_the_key(change, name):
    p = dict(F1_PARAMS)
    for k, v in change.items():
        if v is None:
            del p[k]
        else:
            p[k] = v
    with pytest.raises(ValueError, match=f"'{name}'"):
        VS.binomial_convergence_data(params=p)


def test_f1_params_must_be_a_mapping():
    with pytest.raises(ValueError, match="params"):
        VS.binomial_convergence_data(params=[100.0, 105.0])


def test_f1_accepts_spot_strike_aliases_and_ignores_metadata(f1):
    p = {"tag": "SPEC", "source": "SPEC §4 F1", "spot": 100.0, "strike": 105.0,
         **{k: F1_PARAMS[k] for k in ("T", "r", "q", "sigma")}}
    d = VS.binomial_convergence_data(params=p)
    assert_close(d.crr, f1.crr, rtol=1e-15, atol=0.0)
    assert "[SPEC]" in d.caption
    with pytest.raises(ValueError, match="S"):
        VS.binomial_convergence_data(params={**p, "S": 101.0})     # conflicting alias


def test_f1_params_none_resolves_fixtures_lazily(f1):
    pytest.importorskip("dlab.structures.fixtures",
                        reason="dlab.structures.fixtures arrives at gate G1 (builder B1)")
    d = VS.binomial_convergence_data()
    assert d.params_source == "dlab.structures.fixtures.F1_PARAMS"
    for name in ("S", "K", "T", "r", "q", "sigma", "bs"):
        assert_close(getattr(d, name), getattr(f1, name), rtol=1e-15, atol=0.0)
    assert_close(d.crr, f1.crr, rtol=1e-15, atol=0.0)
    assert_close(d.lr, f1.lr, rtol=1e-15, atol=0.0)


# --------------------------------------------------------------------------------------------- #
# F2 three dynamics
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_f2_atm_values_match_oracle(f2):
    """R-exact at the DO-09 market: BS 7.143268427414, Merton 9.155656795338, Heston
    6.799271139612 (contract §5 tolerances), vs the oracle at runtime and its constants."""
    K = O.F2["K"]
    assert_close(f2.atm_strike, K, rtol=1e-15)
    assert_close(f2.atm_price["bs"], _f2_oracle("bs", K), rtol=1e-12)
    assert_close(f2.atm_price["merton"], _f2_oracle("merton", K), atol=1e-10)
    assert_close(f2.atm_price["heston"], _f2_oracle("heston", K), atol=1e-9)
    assert_close(f2.atm_price["bs"], O.F2_VALUES["bs"], rtol=1e-12)
    assert_close(f2.atm_price["merton"], O.F2_VALUES["merton"], atol=1e-10)
    assert_close(f2.atm_price["heston"], O.F2_VALUES["heston"], atol=1e-9)
    for s in SERIES:
        assert type(f2.atm_price[s]) is float and type(f2.atm_iv[s]) is float
        p = O.F2
        assert_close(f2.atm_iv[s], O.bs_iv(f2.atm_price[s], p["S"], K, p["T"], p["r"], p["q"], 1),
                     atol=1e-10)
    assert_close(f2.atm_iv["bs"], O.F2["bs"]["sigma"], atol=1e-12)


@pytest.mark.parametrize("ratio", [0.70, 0.85, 1.00, 1.15, 1.30])
def test_f2_smiles_match_oracle(f2, ratio):
    i = int(np.argmin(np.abs(f2.ratios - ratio)))
    assert_close(f2.ratios[i], ratio, atol=1e-12)
    K = f2.strikes[i]
    p = O.F2
    for s in SERIES:
        ref = _f2_oracle(s, K)
        assert_close(f2.prices[s][i], ref, atol=1e-9)
        assert f2.codes[s][i] == "ok"
        assert_close(f2.iv[s][i], O.bs_iv(ref, p["S"], K, p["T"], p["r"], p["q"], 1), atol=1e-8)


def test_f2_grid_layout_and_shapes(f2):
    n = len(SMILE_RATIOS)
    assert f2.series == SERIES
    assert_close(f2.ratios, np.asarray(SMILE_RATIOS), rtol=1e-15, atol=0.0)
    assert_close(f2.strikes, np.asarray(SMILE_RATIOS) * O.F2["S"], rtol=1e-15, atol=0.0)
    for s in SERIES:
        assert f2.prices[s].shape == (n,) and f2.iv[s].shape == (n,) and f2.codes[s].shape == (n,)
        assert np.all(f2.codes[s] == "ok") and np.all(np.isfinite(f2.iv[s]))
    # the shapes the figure demonstrates: flat line vs jump skew vs SV skew
    assert_close(f2.iv["bs"], np.full(n, O.F2["bs"]["sigma"]), atol=1e-10)
    for s in ("merton", "heston"):
        assert f2.iv[s][0] > f2.atm_iv[s]
    assert f2.iv["heston"][0] > f2.iv["heston"][-1]


def test_f2_measures_follow_the_contract_table(f2):
    _check_labels_units_frozen(f2, mixed=True)
    assert dict(f2.measures) == F2_MEASURES
    assert set(f2.measures) <= set(f2.series)
    assert dict(f2.model_ids) == {"bs": "black_scholes", "merton": "merton", "heston": "heston"}
    for name in ("S", "T", "r", "q", "atm_strike"):
        assert type(getattr(f2, name)) is float, name
    assert f2.params_source == "caller"
    for model in ("merton", "heston"):
        want = O.F2[model]
        assert set(f2.model_params[model]) == set(want), model
        assert_close([f2.model_params[model][k] for k in want], list(want.values()), rtol=1e-15)


def test_f2_caption_states_parameters(f2):
    c = f2.caption
    for s in ("F2", "S = K = 100", "T 0.5", "r 0.05", "q 0.01", "DO-09", "σ 0.22", "λ 0.75",
              "μ_J -0.1", "δ 0.25", "κ 2", "θ 0.05", "ξ 0.6", "ρ -0.7", "v0 0.0484",
              "ATM call 7.1433 / 9.1557 / 6.7993", "[0.7, 1.3]", "61 strikes"):
        assert s in c, (s, c)


@pytest.mark.parametrize("ratios", [(), (1.0,), (0.9, 0.9, 1.0), (1.1, 1.0), (0.0, 1.0),
                                    (0.7, float("nan")), [[0.7, 1.0]], "0.7", (True, 1.0)])
def test_f2_invalid_ratios_raise_naming_ratios(ratios):
    with pytest.raises(ValueError, match="ratios"):
        VS.dynamics_smile_data(params=F2_PARAMS, ratios=ratios)


@pytest.mark.parametrize("drop, name", [("merton", "merton"), ("heston", "heston"), ("bs", "bs"),
                                        ("T", "T")])
def test_f2_missing_parameters_raise(drop, name):
    p = {k: v for k, v in F2_PARAMS.items() if k != drop}
    with pytest.raises(ValueError, match=f"'{name}'"):
        VS.dynamics_smile_data(params=p)


def test_f2_missing_model_parameter_raises_naming_it():
    p = dict(F2_PARAMS)
    p["heston"] = {k: v for k, v in F2_PARAMS["heston"].items() if k != "xi"}
    with pytest.raises(ValueError, match="xi"):
        VS.dynamics_smile_data(params=p)
    p = dict(F2_PARAMS)
    p["merton"] = {**F2_PARAMS["merton"], "lam": float("nan")}
    with pytest.raises(ValueError, match="lam"):
        VS.dynamics_smile_data(params=p)


def test_f2_custom_ratios(f2):
    d = VS.dynamics_smile_data(params=F2_PARAMS, ratios=(0.8, 1.0, 1.2))
    assert d.strikes.shape == (3,)
    for s in SERIES:
        assert_close(d.prices[s][1], f2.atm_price[s], rtol=1e-13)
    assert "[0.8, 1.2]" in d.caption and "3 strikes" in d.caption


def test_f2_params_none_resolves_fixtures_lazily(f2):
    pytest.importorskip("dlab.structures.fixtures",
                        reason="dlab.structures.fixtures arrives at gate G1 (builder B1)")
    d = VS.dynamics_smile_data()
    assert d.params_source == "dlab.structures.fixtures.F2_PARAMS"
    for s in SERIES:
        assert_close(d.prices[s], f2.prices[s], rtol=1e-15, atol=0.0)
        assert_close(d.atm_price[s], f2.atm_price[s], rtol=1e-15, atol=0.0)


# --------------------------------------------------------------------------------------------- #
# text tables against the contract types (test-local stand-ins; real types at G1 / G3 / G5)
# --------------------------------------------------------------------------------------------- #
T1_KIND = {"bs_flat": "model", "crr801": "method-check", "lr801": "method-check",
           "fdm301": "method-check", "bs_skew": "model", "merton": "model", "heston": "model"}
T1_MEASURE = {"merton": "Q-model:merton", "heston": "Q-model:heston"}


def _deep_leg(name: str):
    row = O.T1[name]
    model = name in ("merton", "heston")
    return SimpleNamespace(
        strike=0.01 * O.MOCK["spot"], price=row["C_d"],
        reference="forward_intrinsic" if model else "bs_closed_form",
        reference_price=O.MOCK_FORWARD_INTRINSIC, forward_intrinsic=O.MOCK_FORWARD_INTRINSIC,
        deep_put_value=row["C_d"] - O.MOCK_FORWARD_INTRINSIC,
        residual=row["C_d"] - O.MOCK_FORWARD_INTRINSIC, tol=1e-6, ok=True, kind=None)


def _engine_row(key: str, name: str, *, baseline_cap=None):
    row = O.T1[name]
    cap = row["cap"]
    method = T1_KIND[name] == "method-check"
    flat = O.T1["bs_flat"]["cap"]
    return SimpleNamespace(
        name=key, pricer_name=name, kind=T1_KIND[name], measure=T1_MEASURE.get(name, "Q"),
        model_id=name, vega_kind="sigma", vol_basis="bs_iv", plug=row["plug"],
        cap_vs_level=cap, cap_vs_reference=cap,
        dcap_bp_vs_bs_flat=(cap - flat) / BP if method else math.nan,
        dcap_bp_vs_baseline=math.nan if baseline_cap is None else (cap - baseline_cap) / BP,
        deep_leg=_deep_leg(name),
        structure_iv=MappingProxyType({"K_a": 0.16, "K_b": 0.17, "K_plug": None}),
        units=MappingProxyType({}))


def _engine_table(names, keys=None, baseline=None):
    keys = keys or list(names)
    base = None if baseline is None else O.T1[baseline]["cap"]
    rows = tuple(_engine_row(k, n, baseline_cap=base) for k, n in zip(keys, names))
    return SimpleNamespace(rows=rows,
                           measures=MappingProxyType({r.name: (r.measure,) for r in rows}),
                           units=MappingProxyType({}), diagnostics=MappingProxyType({}))


T1_ROWS = ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston")


def test_format_t1_shows_keys_caps_and_bp():
    text = VS.format_t1(_engine_table(T1_ROWS))
    for key in T1_ROWS:
        assert any(line.startswith(key + " ") for line in text.splitlines()), key
    for cap in ("16.2182%", "16.2088%", "16.2198%", "15.6756%", "15.7565%", "13.8086%"):
        assert cap in text, cap
    # Δcap vs BS flat on the method rows, in bp (contract §8: CRR −0.94, LR +0.0002, FDM +0.16)
    flat = O.T1["bs_flat"]["cap"]
    for name, bp in (("crr801", "-0.9419"), ("lr801", "+0.0002"), ("fdm301", "+0.1619")):
        assert_close((O.T1[name]["cap"] - flat) / BP, float(bp), atol=5e-5)
        assert bp in text, bp
    assert "866.267118" in text and "848.306606" in text        # plugs
    assert "bs_closed_form" in text and "forward_intrinsic" in text
    assert "Q-model:heston" in text and "method-check" in text
    assert "K_plug" in text                                     # the structure-IV block


def test_format_t1_rows_are_identified_by_key_not_pricer_name():
    table = _engine_table(("bs_flat", "bs_skew"), keys=["a", "b"], baseline="bs_flat")
    text = VS.format_t1(table)
    lines = text.splitlines()
    assert any(line.startswith("a ") for line in lines)
    assert any(line.startswith("b ") for line in lines)
    assert "-54.2542" in text          # (15.675644 − 16.218186)% in bp vs the baseline row "a"


def test_format_t2_jacobian_strings():
    roles = np.array(LEG_ROLES)
    base = O.T2["base"]
    bumped = np.array([O.T2[r] for r in LEG_ROLES])
    jac = SimpleNamespace(roles=roles, cap_base=base, cap_bumped=bumped, dcap=bumped - base,
                          parallel_cap=O.T2["parallel"], parallel_dcap=O.T2["parallel"] - base,
                          bump=0.01, basis="cap_vs_level", measure="Q",
                          units=MappingProxyType({}), diagnostics=MappingProxyType({}))
    text = VS.format_t2(jac)
    for s in ("15.6756%", "14.0154%", "17.0251%", "17.1439%", "16.6261%", "+0.000000",
              "-1.660226", "+1.349475", "+1.468210", "+0.950438", "parallel", "cap_vs_level"):
        assert s in text, s
    for role in LEG_ROLES:
        assert any(line.startswith(role + " ") for line in text.splitlines()), role


def _t3_grid(sleeve=0.0, horizon=0.0):
    pnl = np.array(O.T3_PNL)
    return SimpleNamespace(
        spot_shocks=np.array(T3_SPOT_SHOCKS), vol_shocks=np.array(T3_VOL_SHOCKS), horizon=horizon,
        options_pnl_usd=pnl, sleeve_pnl_usd=sleeve, nav_pnl_usd=pnl + sleeve,
        base_options_value_usd=O.T3_BASE_VALUE_USD,
        measures=MappingProxyType({"options": ("Q",), "sleeve": ("traded",),
                                   "nav": ("Q", "traded")}),
        units=MappingProxyType({}), diagnostics=MappingProxyType({}),
        vol_move="sticky_strike", forward="frozen")


#: T3 column headers: the vol shocks -3 / 0 / +3 vol points (SPEC §4 T3, contract §9, ERRATA
#: DO-25), printed with their unit; a raw decimal "dv -0.03" reads as 0.03 vol points (review R5-13)
T3_HEADERS = ("dv -3 vol pts", "dv +0 vol pts", "dv +3 vol pts")


def test_format_t3_cells_and_reading():
    text = VS.format_t3(_t3_grid())
    for s in ("-926,618.38", "-962,191.94", "-1,015,302.64", "37,869.27", "0.00", "-72,751.22",
              "911,988.44", "797,387.20", "677,722.43", "15,275,066.13", "-10%", "+10%",
              "sticky_strike", "7 of 7"):
        assert s in text, s
    assert "-0.00" not in text


def test_format_t3_headers_state_vol_points():
    """The vol-shock columns are labelled in vol points (1 vol point = 0.01 of absolute σ), never
    as raw decimals."""
    assert_close(np.asarray(T3_VOL_SHOCKS), [-0.03, 0.0, 0.03], atol=1e-15)   # contract §9 grid
    text = VS.format_t3(_t3_grid())
    header = next(line for line in text.splitlines() if line.startswith("spot \\ vol"))
    pos = [header.find(h) for h in T3_HEADERS]
    assert all(p > 0 for p in pos) and pos == sorted(pos), (header, pos)
    for raw in ("dv -0.03", "dv +0.03"):
        assert raw not in text, raw
    assert "vol point" in text.splitlines()[0]             # the title names the unit


def test_format_t3_prints_nav_grid_when_the_sleeve_moves():
    text = VS.format_t3(_t3_grid(sleeve=123.45, horizon=1.0 / 365.0))
    assert "123.45" in text and "-926,494.93" in text     # NAV = options + sleeve


def _blotter_rows():
    rows = []
    s = O.TICKET_B
    for i, role in enumerate(LEG_ROLES):
        K = s["strikes"][i]
        side = s["sides"][i]
        price = O.F5_LEG_VALUES[i]
        deep = role == "deep"
        rows.append(SimpleNamespace(
            role=role, strike=K, right=s["rights"][i], side=side,
            ratio_vs_level=K / s["strike_setting_level"], ratio_vs_reference=K / s["reference"],
            price=price, vol_input=O.F5_SIGMAS[i], iv=None if deep else O.F5_SIGMAS[i],
            iv_code="deep_leg_suppressed" if deep else "ok",
            iv_engine_code="at_lower_bound" if deep else "ok",
            value_usd=side * price * s["contracts"] * O.CONTRACT_MULTIPLIER,
            measure="Q", model_id="black_scholes", units=MappingProxyType({})))
    return tuple(rows)


def test_format_blotter_rows_and_totals():
    text = VS.format_blotter(_blotter_rows(), title="Ticket B at F5")
    lines = text.splitlines()
    assert lines[0] == "Ticket B at F5"
    for s in ("7.3900", "739.1700", "665.2500", "865.4900", "BYO", "SLO", "deep_leg_suppressed",
              "at_lower_bound", "0.550489", "0.157879", "741.508065", "15,275,066.13",
              "black_scholes"):
        assert s in text, s
    for role in LEG_ROLES:
        assert any(line.startswith(role + " ") for line in lines), role
    deep = next(line for line in lines if line.startswith("deep "))
    assert "—" in deep                                     # deep-leg IV is None (S7)
    assert VS.format_blotter(_blotter_rows()).splitlines()[0] != "Ticket B at F5"


@pytest.mark.parametrize("fn, bad, name", [
    (VS.format_t1, object(), "table"),
    (VS.format_t2, object(), "jac"),
    (VS.format_t3, object(), "grid"),
    (VS.format_blotter, (object(),), "rows"),
    (VS.format_blotter, (), "rows"),
    (VS.format_blotter, 3, "rows"),
])
def test_format_functions_name_a_malformed_argument(fn, bad, name):
    with pytest.raises(ValueError, match=name):
        fn(bad)


# --------------------------------------------------------------------------------------------- #
# import rules (§12): no matplotlib; params=None resolved lazily (no module-level fixtures import)
# --------------------------------------------------------------------------------------------- #
def _run(code: str, cwd) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in (str(SRC_ROOT), env.get("PYTHONPATH", "")) if p)
    return subprocess.run([sys.executable, "-c", textwrap.dedent(code)], cwd=str(cwd),
                          capture_output=True, text=True, timeout=120, env=env)


def test_import_does_not_import_fixtures(tmp_path):
    """``import dlab.viz.structures`` adds no import of ``dlab.structures.fixtures``.

    Since the G7 integration the package ``dlab.structures`` imports its fixtures itself (contract
    §13.1 import order), so "fixtures absent from ``sys.modules`` after importing viz" cannot be
    observed directly. The check that can still fail: import ``dlab.structures``, then remove
    ``dlab.structures.fixtures`` from ``sys.modules`` and from the package namespace, then import
    ``dlab.viz.structures`` (not yet loaded). Any module-level ``import`` / ``from … import
    fixtures`` reached by that import, in viz or in a module it pulls in, re-executes the fixtures
    module and puts it back in ``sys.modules``. (Before G7 the removal is a no-op and this is the
    literal contract check.)"""
    code = """
        import sys
        import dlab.structures as pkg
        assert "dlab.viz.structures" not in sys.modules, "viz was imported before the check"
        sys.modules.pop("dlab.structures.fixtures", None)
        pkg.__dict__.pop("fixtures", None)
        import dlab.viz.structures
        assert "dlab.structures.fixtures" not in sys.modules, (
            "import dlab.viz.structures imported dlab.structures.fixtures")
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-2000:]


def test_params_none_is_resolved_at_call_time(monkeypatch):
    """``params=None`` reads ``fixtures.F1_PARAMS`` / ``F2_PARAMS`` when the function runs (contract
    §12: resolved lazily inside the function), not a copy taken at import: a patched mapping is
    the one the call uses. Goldens: the oracle BS closed form at the patched parameters."""
    from dlab.structures import fixtures as fx
    p1 = {**F1_PARAMS, "sigma": 0.25}
    monkeypatch.setattr(fx, "F1_PARAMS", MappingProxyType(p1))
    d1 = VS.binomial_convergence_data(steps=(11, 21, 31))
    assert d1.params_source == "dlab.structures.fixtures.F1_PARAMS"
    assert_close(d1.sigma, 0.25, rtol=1e-15)
    assert_close(d1.bs, O.bs(p1["S"], p1["K"], p1["T"], p1["r"], p1["q"], 0.25, 1), rtol=1e-13)
    p2 = {**F2_PARAMS, "T": 0.75}
    monkeypatch.setattr(fx, "F2_PARAMS", MappingProxyType(p2))
    d2 = VS.dynamics_smile_data(ratios=(0.9, 1.0, 1.1))
    assert d2.params_source == "dlab.structures.fixtures.F2_PARAMS"
    assert_close(d2.T, 0.75, rtol=1e-15)
    assert_close(d2.atm_price["bs"], O.bs(p2["S"], p2["K"], 0.75, p2["r"], p2["q"],
                                          p2["bs"]["sigma"], 1), rtol=1e-12)


def test_no_module_level_fixtures_import():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    offenders = []
    for node in tree.body:                                     # module level only
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or ""] + [a.name for a in node.names]
        else:
            continue
        if any("fixtures" in n for n in names):
            offenders.append(node.lineno)
    assert not offenders, offenders


def test_import_and_plot_data_work_with_matplotlib_blocked(tmp_path):
    code = f"""
        import importlib.abc, sys
        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == "matplotlib" or name.startswith("matplotlib."):
                    raise ImportError("matplotlib blocked by the test")
                return None
        sys.meta_path.insert(0, Block())
        import dlab.viz.structures as VS
        VS.binomial_convergence_data(params={F1_PARAMS!r}, steps=(11, 21, 31))
        VS.dynamics_smile_data(params={F2_PARAMS!r}, ratios=(0.9, 1.0, 1.1))
        assert not [m for m in sys.modules if m.split(".")[0] == "matplotlib"]
        print("OK")
    """
    res = _run(code, tmp_path)
    assert res.returncode == 0 and "OK" in res.stdout, res.stderr[-2000:]


def test_public_names():
    for name in ("ConvergenceData", "binomial_convergence_data", "DynamicsSmiles",
                 "dynamics_smile_data", "format_blotter", "format_t1", "format_t2", "format_t3",
                 "CostCurve", "cost_curve_data", "PayoffFigureData", "payoff_figure_data",
                 "MarkWalkData", "mark_walk_data", "EngineSmileData", "engine_smile_data",
                 "CapCurvePanels", "cap_curve_panels", "plot_binomial_convergence",
                 "plot_dynamics_smiles", "plot_cost_curve", "plot_payoff", "plot_mark_walk",
                 "plot_engine_smiles", "plot_cap_curves"):
        assert name in VS.__all__ and hasattr(VS, name), name


# ============================================================================================= #
# Part B (gate G6): F3-F7 plot data on the real dlab.structures results, and the T1-T3 / blotter
# printouts on the real result types. Goldens: _p4_oracle (runtime closed forms and constants).
# ============================================================================================= #
from dlab.structures._schema import ClockError  # noqa: E402
from dlab.structures.definitions import SetStructure  # noqa: E402
from dlab.structures.marks import FlatVol  # noqa: E402
from dlab.structures.roll import solve_plug  # noqa: E402
from dlab.structures.scenarios import structure_scenario_grid  # noqa: E402
from dlab.structures.sensitivity import compare_engines, leg_bump_jacobian  # noqa: E402
from dlab.tests import _p4_structures as P  # noqa: E402

M = O.MOCK
S0, R, Q = M["spot"], M["r"], M["q"]
SKEW = M["skew"]
TB = O.TICKET_B


def _skew_sigma(K):
    return O.skew(K, SKEW["atm"], SKEW["slope"], SKEW["floor"], O.MOCK_F0)


def _skew_call(K):
    return O.bs(S0, K, M["T"], R, Q, _skew_sigma(K), 1)


def _check_measure_keys(obj) -> None:
    """Every ``measures`` key names a field or an entry of ``series`` (contract §13.1)."""
    names = {f.name for f in dataclasses.fields(obj)} | set(getattr(obj, "series", ()))
    for key, labels in obj.measures.items():
        assert key in names, key
        assert not any(lab == "P" or lab.startswith("P-") for lab in labels), (key, labels)


@pytest.fixture(scope="module")
def mock_terms():
    return P.ticket_a_mock()


@pytest.fixture(scope="module")
def pricers():
    return P.t1_pricers()


@pytest.fixture(scope="module")
def mock_structure(mock_terms):
    """The mock structure at the ORACLE skew plug (inputs only; no dlab solve involved)."""
    return SetStructure.from_terms(mock_terms, O.T1["bs_skew"]["plug"])


@pytest.fixture(scope="module")
def f3(mock_terms, pricers):
    return VS.cost_curve_data(mock_terms, pricers["bs_skew"])


@pytest.fixture(scope="module")
def engine_table(mock_terms, pricers):
    return compare_engines(mock_terms, pricers)


@pytest.fixture(scope="module")
def f6(engine_table):
    return VS.engine_smile_data(engine_table)


@pytest.fixture(scope="module")
def f7(mock_terms, pricers):
    return VS.cap_curve_panels(mock_terms, pricers["bs_skew"].marks, spot=S0, r=R, q=Q, T=M["T"])


F5_SPOTS = np.unique(np.r_[np.linspace(0.6, 1.4, 161) * TB["reference"], O.F5["spot"]])


@pytest.fixture(scope="module")
def f5():
    return VS.mark_walk_data(P.ticket_b(), P.f5_pricer(), valuation=P.F5_VALUATION, spots=F5_SPOTS)


# --------------------------------------------------------------------------------------------- #
# F3 package cost vs plug strike
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_f3_cost_points_match_oracle(mock_terms, pricers):
    """R-exact (G18): Π(K) = fixed − C(K) at K = 1.02, 1.1568, 1.5 × S0 under the mock skew."""
    d = VS.cost_curve_data(mock_terms, pricers["bs_skew"], ratios=(1.02, 1.1568, 1.5))
    fixed = O.T1["bs_skew"]["fixed"]
    for i, x in enumerate((1.02, 1.1568, 1.5)):
        K = x * S0
        assert_close(d.strikes[i], K, rtol=1e-15)
        assert_close(d.cost[i], fixed - _skew_call(K), atol=1e-9)
        assert_close(d.cost[i], O.F3_POINTS[x], atol=1e-9)
        assert_close(d.call[i], _skew_call(K), atol=1e-9)
    assert_close(d.fixed, fixed, atol=1e-9)
    for role, key in (("deep", "C_d"), ("buffer_start", "P_a"), ("buffer_end", "P_b")):
        assert_close(d.fixed_legs[role], O.T1["bs_skew"][key], atol=1e-9)


def test_f3_default_grid_budget_and_the_crossing_is_the_solve(f3):
    assert f3.ratios.shape == (241,) and f3.cost.shape == (241,)
    assert_close(f3.ratios[[0, -1]], [1.02, 1.5], rtol=1e-15)
    assert_close(f3.cost[[0, -1]], [O.F3_POINTS[1.02], O.F3_POINTS[1.5]], atol=1e-9)
    assert_close(f3.budget, O.MOCK_BUDGET, rtol=1e-12)
    assert_close(f3.required_credit, O.T1["bs_skew"]["c_star"], atol=1e-9)
    # the intersection is the solve (contract §12: crosses the budget at the plug to 1e-6)
    assert abs(f3.cost_at_plug - f3.budget) <= 1e-6
    assert_close(f3.plug, O.T1["bs_skew"]["plug"], atol=1e-5)
    assert_close(f3.cap_vs_level, O.T1["bs_skew"]["cap"], atol=1e-8)
    assert_close(f3.cap_vs_reference, O.T1["bs_skew"]["cap"], atol=1e-8)
    assert_close(f3.plug_ratio, f3.plug / f3.level, rtol=1e-15)
    gap = f3.cost - f3.budget
    i = int(np.searchsorted(f3.strikes, f3.plug))
    assert gap[i - 1] < 0.0 < gap[i]                       # the grid curve brackets the plug
    assert np.all(np.diff(f3.cost) > 0.0)                  # Π increases in K (C decreases)
    assert f"{O.T1['bs_skew']['cap']:.4%}" == "15.6756%"
    assert "15.6756%" in f3.caption


def test_f3_caption_states_parameters(f3):
    for s in ("F3", "fixed − C(K)", "budget", "0.9889", "745.38", "737.106282", "862.2231",
              "15.6756%", "atm 0.16", "slope 0.55", "floor 0.09", "768.2338", "r 0.042",
              "q 0.0118", "[1.02, 1.5]", "241", "PROPOSED"):
        assert s in f3.caption, (s, f3.caption)


def test_f3_labels_units_frozen(f3):
    _check_labels_units_frozen(f3, mixed=False)
    assert f3.measure == "Q"
    for name in ("fixed", "budget", "plug", "cap_vs_level", "cost_at_plug", "level", "reference"):
        assert type(getattr(f3, name)) is float, name


def test_f3_failed_solve_keeps_the_curve_and_reports_nan(mock_terms, pricers):
    terms = dataclasses.replace(mock_terms, multiplier=1.01)      # c* <= 0: case "a" (DO-06)
    d = VS.cost_curve_data(terms, pricers["bs_skew"], ratios=(1.02, 1.2, 1.5))
    assert np.all(np.isfinite(d.cost))
    assert math.isnan(d.plug) and math.isnan(d.cap_vs_level) and math.isnan(d.cost_at_plug)
    fail = d.diagnostics["solve_failure"]
    assert fail["type"] == "PlugExistenceError" and fail["case"] == "a"
    assert "no plug" in d.caption


def test_f3_clock_mismatch_and_bad_arguments_raise(pricers):
    dates = P.ticket_a_dates()                                    # T 364/365 vs pricer T 1.0
    with pytest.raises(ClockError):
        VS.cost_curve_data(dates, pricers["bs_skew"])
    terms = P.ticket_a_mock()
    with pytest.raises(ValueError, match="ratios"):
        VS.cost_curve_data(terms, pricers["bs_skew"], ratios=(1.5, 1.02))
    with pytest.raises(ValueError, match="terms"):
        VS.cost_curve_data(P.ticket_b(), pricers["bs_skew"])
    with pytest.raises(ValueError, match="pricer"):
        VS.cost_curve_data(terms, object())


# --------------------------------------------------------------------------------------------- #
# F4 defined-outcome payoff (D7 accrual and the static sleeve)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("case", ["mock", "ticket_b"])
def test_f4_plateaus_and_curves_match_oracle(case, mock_structure):
    """DO-04 static (r_s = 0, e = 0) and D7 (r_s = r = 4.2%) plateaus, sleeves and nav_T."""
    s = mock_structure if case == "mock" else P.ticket_b()
    d = VS.payoff_figure_data(s, pricing_rate=R)
    K = [float(k) for k in s.strikes]
    ref = float(s.reference)
    for series, rate in (("d7", R), ("static", 0.0)):
        golden = O.PLATEAUS[(case, rate)]
        assert_close(d.sleeve[series], golden["sleeve_T"], rtol=1e-12)
        for k in ("upside", "buffer", "shift_below_buffer_end"):
            assert_close(d.plateaus[series][k], golden[k], rtol=1e-12, atol=1e-15)
        nav = O.nav_T(d.S_T, K, TB["rights"], TB["sides"], golden["sleeve_T"])
        assert_close(getattr(d, f"nav_T_{series}"), nav, rtol=1e-12, atol=1e-12 * ref)
        assert_close(getattr(d, f"fund_return_{series}"), nav / ref - 1.0, rtol=1e-12, atol=1e-14)
    assert d.sleeve_rate_source["d7"] == "pricing_rate"
    assert_close([d.sleeve_rate["d7"], d.sleeve_rate["static"]], [R, 0.0], rtol=1e-15, atol=1e-300)
    assert_close(d.spot_return, d.S_T / ref - 1.0, rtol=1e-15, atol=1e-16)


def test_f4_grid_band_and_kinks(mock_structure):
    d = VS.payoff_figure_data(mock_structure, pricing_rate=R, n=401)
    ref = S0
    K_d, K_a, K_b, K_c = (float(k) for k in mock_structure.strikes)
    assert_close(d.S_T[[0, -1]], [0.6 * ref, 1.4 * ref], rtol=1e-15)
    assert np.all(np.diff(d.S_T) > 0.0)
    for k in (K_b, K_a, K_c):                                  # kinks inside the range
        assert np.min(np.abs(d.S_T - k)) <= 1e-12 * k, k
    # grid points within 1e-9 K of a kink are replaced by it (here 0.9 ref and 1.0 ref)
    grid = np.linspace(0.6, 1.4, 401) * ref
    replaced = sum(int(np.any(np.abs(grid - k) <= 1e-9 * k)) for k in (K_b, K_a, K_c))
    assert replaced == 2
    assert d.S_T.size == 401 - replaced + 3
    assert_close(d.buffer_band, [-0.10, 0.0], atol=1e-15)
    assert_close(d.kinks, [K_d, K_b, K_a, K_c], rtol=1e-15)
    assert_close(d.cap_return, K_c / ref - 1.0, rtol=1e-15)
    tb = VS.payoff_figure_data(P.ticket_b(), pricing_rate=R)
    assert_close(tb.buffer_band, [665.25 / 734.53 - 1.0, 739.17 / 734.53 - 1.0], rtol=1e-12)
    assert_close(tb.cap_return, O.TICKET_B_CAP_VS_REFERENCE, rtol=1e-12)
    assert_close(tb.cap_vs_level, O.TICKET_B_CAP_VS_LEVEL, rtol=1e-12)


#: every labelled value of PayoffFigureData (contract §0.5: nav_T_d7, nav_T_static and sleeve; the
#: returns, plateaus and bounds are functions of nav_T, so they carry its labels)
F4_MEASURES = {
    **{k: ("Q-model-free", "traded") for k in ("nav_T_d7", "nav_T_static", "fund_return_d7",
                                               "fund_return_static", "plateaus", "bounds")},
    "sleeve": ("traded",),
}
#: every labelled value of MarkWalkData for a BS pricer (contract §0.5: package (pricer), nav
#: (pricer, traded), payoff (Q-model-free, traded); today's point, the returns and the sleeves
#: follow the quantity they are made of)
F5_MEASURES = {
    "package": ("Q",), "today_package": ("Q",),
    "nav": ("Q", "traded"), "fund_return": ("Q", "traded"), "today_nav": ("Q", "traded"),
    "today_return": ("Q", "traded"),
    "payoff": ("Q-model-free", "traded"), "payoff_return": ("Q-model-free", "traded"),
    "sleeve": ("traded",), "sleeve_T": ("traded",),
}


def test_f4_caption_labels_units(mock_structure):
    d = VS.payoff_figure_data(mock_structure, pricing_rate=R)
    _check_labels_units_frozen(d, mixed=True)
    _check_measure_keys(d)
    assert dict(d.measures) == F4_MEASURES
    for s in ("F4", "buffer band [-10.00%, +0.00%]", "+15.6756%", "45°", "r_s = 4.2%", "D7",
              "+15.8333%", "+0.1576%", "+10.1576%", "+15.7856%", "+0.1100%", "+10.1100%",
              "DO-04", "745.38", "8.628615", "8.273718"):
        assert s in d.caption, (s, d.caption)


@pytest.mark.parametrize("kw, name", [
    ({"pricing_rate": float("nan")}, "pricing_rate"),
    ({"pricing_rate": None}, "pricing_rate"),
    ({"pricing_rate": R, "s_ratio": (1.4, 0.6)}, "s_ratio"),
    ({"pricing_rate": R, "s_ratio": (0.6,)}, "s_ratio"),
    ({"pricing_rate": R, "n": 1}, "n"),
    ({"pricing_rate": R, "n": True}, "n"),
])
def test_f4_invalid_arguments_raise(mock_structure, kw, name):
    with pytest.raises(ValueError, match=name):
        VS.payoff_figure_data(mock_structure, **kw)


# --------------------------------------------------------------------------------------------- #
# F5 the mark walks down to the outcome
# --------------------------------------------------------------------------------------------- #
def test_f5_curve_at_todays_spot_is_the_f5_package(f5):
    """Contract §12: the curve at today's spot equals the F5 package (rtol 1e-12); the package is
    the oracle closed form (sticky strike, σ_i frozen at the F5 marks)."""
    i = int(np.argmin(np.abs(f5.spots - O.F5["spot"])))
    assert_close(f5.spots[i], O.F5["spot"], rtol=1e-15)
    assert_close(f5.package[i], f5.today_package, rtol=1e-12)
    assert_close(f5.today_package, O.F5_PACKAGE["price"], atol=1e-9)
    assert_close(f5.today_spot, O.F5["spot"], rtol=1e-15)
    assert_close(f5.sleeve, O.TICKET_B_SLEEVE_60D, rtol=1e-12)
    assert_close(f5.today_nav, O.F5_PACKAGE["price"] + O.TICKET_B_SLEEVE_60D, rtol=1e-12)
    assert_close(f5.today_return, f5.today_nav / TB["reference"] - 1.0, rtol=1e-14)
    assert_close(f5.nav[i], f5.today_nav, rtol=1e-12)
    for S in (500.0, 650.0, 900.0, 1000.0):
        j = int(np.argmin(np.abs(f5.spots - S)))
        ref = O.package_value(f5.spots[j], TB["strikes"], TB["rights"], TB["sides"], O.F5["T"],
                              O.F5["r"], O.F5["q"], O.F5_SIGMAS)
        assert_close(f5.package[j], ref, rtol=1e-12, atol=1e-9)
    assert_close(f5.T_years, 307 / 365, rtol=1e-12)
    assert_close(f5.t_elapsed, 60 / 365, rtol=1e-12)


def test_f5_payoff_is_the_expiry_outcome(f5):
    sleeve_T = O.PLATEAUS[("ticket_b", 0.042)]["sleeve_T"]
    assert_close(f5.sleeve_T, sleeve_T, rtol=1e-12)
    nav = O.nav_T(f5.payoff_spots, TB["strikes"], TB["rights"], TB["sides"], sleeve_T)
    assert_close(f5.payoff, nav, rtol=1e-12, atol=1e-12 * TB["reference"])
    assert_close(f5.payoff_return, nav / TB["reference"] - 1.0, rtol=1e-12, atol=1e-14)
    for k in TB["strikes"][1:]:                       # the expiry kinks are on the payoff grid
        assert np.min(np.abs(f5.payoff_spots - k)) <= 1e-12 * k, k
    assert np.all(np.diff(f5.payoff_spots) > 0.0)
    assert_close(f5.buffer_band, [665.25 / 734.53 - 1.0, 739.17 / 734.53 - 1.0], rtol=1e-12)


def test_f5_caption_labels_units(f5):
    _check_labels_units_frozen(f5, mixed=True)
    _check_measure_keys(f5)
    assert dict(f5.measures) == F5_MEASURES
    for s in ("F5", "2026-07-18", "745.38", "307/365", "60/365", "734.53", "739.17",
              "8.209769", "741.508065", "INFERRED", "inferred", "Ticket-A spot", "sticky-strike",
              "atm 0.155"):
        assert s in f5.caption, (s, f5.caption)


def test_f5_clock_mismatch_raises():
    with pytest.raises(ClockError):
        VS.mark_walk_data(P.ticket_b(), P.f5_pricer().with_market(T=0.85),
                          valuation=P.F5_VALUATION, spots=(700.0, 745.38))


# --------------------------------------------------------------------------------------------- #
# F6 engine smiles with the structure strikes marked
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("ratio", [0.70, 1.00, 1.30])
def test_f6_smiles_match_section_5_2(f6, ratio):
    i = int(np.argmin(np.abs(f6.ratios - ratio)))
    assert_close(f6.ratios[i], ratio, atol=1e-12)
    for series, key in (("bs_flat", "flat"), ("bs_skew", "skew"), ("merton", "merton"),
                        ("heston", "heston")):
        assert f6.codes[series][i] == "ok"
        assert_close(f6.iv[series][i], O.SMILES[key][ratio], atol=1e-8)


def test_f6_series_markers_and_plug_zone(f6):
    assert f6.series == ("bs_flat", "bs_skew", "merton", "heston")
    assert f6.excluded == ("crr801", "lr801", "fdm301")
    assert_close(f6.ratios, np.asarray(SMILE_RATIOS), rtol=1e-15)
    assert_close(f6.put_ratios, [0.9, 1.0], atol=1e-15)
    plugs = [O.T1[k]["plug"] for k in ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew",
                                       "merton", "heston")]
    assert_close(f6.plug_zone, [min(plugs) / S0, max(plugs) / S0], atol=1e-8)
    for series in f6.series:
        assert_close(f6.plugs[series], O.T1[series]["plug"], atol=1e-5)
        assert_close(f6.caps[series], O.T1[series]["cap"], atol=1e-8)


def _oracle_price(series: str, K: float) -> float:
    T = M["T"]
    if series == "bs_flat":
        return O.bs(S0, K, T, R, Q, M["flat_sigma"], 1)
    if series == "bs_skew":
        return _skew_call(K)
    if series == "merton":
        m = M["merton"]
        return O.merton_series(S0, K, T, R, Q, O.MERTON_SIGMA_DIFF, m["lam"], m["mu_j"],
                               m["delta"], 1)
    h = M["heston"]
    return O.heston_lewis(S0, K, T, R, Q, h["kappa"], h["theta"], h["xi"], h["rho"], h["v0"], 1)


@pytest.mark.parametrize("series", ["bs_flat", "bs_skew", "merton", "heston"])
def test_f6_structure_ivs_match_oracle(f6, series):
    """IVs at K_a, K_b (the buffer puts) and K_plug (the cap call), from each engine's own prices
    (oracle: price by the independent engine, invert with the oracle BS)."""
    for key in ("K_a", "K_b", "K_plug"):
        K = f6.structure_strikes[series][key]
        right = 1 if key == "K_plug" else -1
        if series == "bs_skew":
            px = O.bs(S0, K, M["T"], R, Q, _skew_sigma(K), right)
        elif right == 1:
            px = _oracle_price(series, K)
        else:                                              # put by parity on the oracle call
            px = _oracle_price(series, K) - O.forward_intrinsic(S0, K, M["T"], R, Q)
        iv = O.bs_iv(px, S0, K, M["T"], R, Q, right)
        assert_close(f6.structure_iv[series][key], iv, atol=1e-8)


def test_f6_caption_labels_units(f6):
    _check_labels_units_frozen(f6, mixed=True)
    _check_measure_keys(f6)
    assert dict(f6.measures) == {"bs_flat": ("Q",), "bs_skew": ("Q",),
                                 "merton": ("Q-model:merton",), "heston": ("Q-model:heston",)}
    for s in ("F6", "flat σ 0.16", "atm 0.16", "slope 0.55", "λ 0.5", "μ_J -0.08", "δ 0.15",
              "0.105594", "κ 2", "θ 0.0256", "ξ 0.5", "ρ -0.7", "Feller", "-0.1476",
              "adaptive quadrature", "uncalibrated", "[H]", "plug zone", "113.81%", "116.22%",
              "K_b 670.842", "K_a 745.38", "crr801", "PROPOSED"):
        assert s in f6.caption, (s, f6.caption)
    # the zone is computed, and the caption says it is not the spec's typed band (review R5-12)
    assert "computed from the table rows" in f6.caption
    assert "not the band typed in SPEC §4 F6" in f6.caption


def test_f6_rejects_non_tables():
    with pytest.raises(ValueError, match="table"):
        VS.engine_smile_data(object())


# --------------------------------------------------------------------------------------------- #
# F7 cap vs vol level and skew slope
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_f7_panel_endpoints_match_oracle(f7):
    """R-exact (DO-13): atm 0.10 → 11.4898%, 0.25 → 25.1509%; slope 0 → 16.2182%, 1 → 15.3695%
    (|Δcap| ≤ 1e-8 vs the oracle constants, plus one runtime oracle solve)."""
    assert f7.atm_grid.shape == (61,) and f7.slope_grid.shape == (41,)
    assert_close(f7.atm_cap[[0, -1]], [O.CAP_GRIDS["f7_atm_endpoints"][0.1],
                                       O.CAP_GRIDS["f7_atm_endpoints"][0.25]], atol=1e-8)
    assert_close(f7.slope_cap[[0, -1]], [O.CAP_GRIDS["slope"][0.0], O.CAP_GRIDS["slope"][1.0]],
                 atol=1e-8)
    i = int(np.flatnonzero(np.isclose(f7.atm_grid, 0.2))[0])
    sk = O.CAP_GRIDS["atm"][0.2]
    assert_close(f7.atm_cap[i], sk, atol=1e-8)

    def price(K, cp):                                     # oracle at atm 0.25 (F7 endpoint)
        return O.bs(S0, K, M["T"], R, Q, O.skew(K, 0.25, SKEW["slope"], SKEW["floor"],
                                                O.MOCK_F0), cp)
    ref = O.oracle_solve_plug(price, S0, M["multiplier"])
    assert_close(f7.atm_cap[-1], ref["cap_vs_level"], atol=1e-8)
    assert_close(f7.base_cap, O.T1["bs_skew"]["cap"], atol=1e-8)
    assert_close([f7.base_atm, f7.base_slope], [SKEW["atm"], SKEW["slope"]], rtol=1e-15)
    assert dict(f7.n_failures) == {"atm": 0, "slope": 0}
    for s in ("11.4898%", "25.1509%", "16.2182%", "15.3695%"):
        assert s in f7.caption, s


def test_f7_caption_labels_units(f7):
    _check_labels_units_frozen(f7, mixed=False)
    assert f7.measure == "Q"
    for s in ("F7", "σ_ATM ∈ [0.1, 0.25]", "slope 0.55", "s ∈ [0, 1]", "σ_ATM 0.16",
              "direction empirical (DO-13, DO-16)", "floor 0.09", "768.2338", "61", "41"):
        assert s in f7.caption, (s, f7.caption)


def test_f7_flat_marks_raise(mock_terms):
    with pytest.raises(ValueError):
        VS.cap_curve_panels(mock_terms, FlatVol(0.16), spot=S0, r=R, q=Q, T=M["T"],
                            atm_grid=(0.12, 0.16), slope_grid=(0.0, 0.5))


# --------------------------------------------------------------------------------------------- #
# T1-T3 and the blotter on the real result types
# --------------------------------------------------------------------------------------------- #
def test_format_t1_on_the_real_engine_table(engine_table):
    text = VS.format_t1(engine_table)
    lines = text.splitlines()
    for key in T1_ROWS:
        assert any(line.startswith(key + " ") for line in lines), key
    for row in engine_table.rows:                          # 1e-8 vs the oracle, then the 4-dp text
        assert_close(row.cap_vs_level, O.T1[row.name]["cap"], atol=1e-8)
    for cap in ("16.2182%", "16.2088%", "16.2198%", "15.6756%", "15.7565%", "13.8086%"):
        assert cap in text, cap
    for bp in ("-0.9419", "+0.0002", "+0.1619"):
        assert bp in text, bp
    assert "bs_closed_form" in text and "forward_intrinsic" in text and "K_plug" in text


def test_format_t2_on_the_real_jacobian(mock_terms, pricers):
    jac = leg_bump_jacobian(mock_terms, pricers["bs_skew"].marks, spot=S0, r=R, q=Q, T=M["T"])
    for role in LEG_ROLES:
        assert_close(jac.cap_bumped[LEG_ROLES.index(role)], O.T2[role], atol=1e-8)
    text = VS.format_t2(jac)
    for s in ("15.6756%", "14.0154%", "17.0251%", "17.1439%", "16.6261%", "+0.000000",
              "-1.660226", "+1.349475", "+1.468210", "+0.950438", "cap_vs_level"):
        assert s in text, s


def test_format_t3_on_the_real_grid():
    g = structure_scenario_grid(P.ticket_b(), P.f5_pricer(), valuation=P.F5_VALUATION)
    assert_close(g.options_pnl_usd, np.array(O.T3_PNL), rtol=1e-10, atol=1e-6)
    text = VS.format_t3(g)
    for s in ("-926,618.38", "-962,191.94", "-1,015,302.64", "37,869.27", "-72,751.22",
              "911,988.44", "797,387.20", "677,722.43", "15,275,066.13", "7 of 7",
              "options Q", "nav Q+traded", *T3_HEADERS):
        assert s in text, s
    assert "-0.00" not in text and "dv -0.03" not in text


def test_format_blotter_on_a_real_roll(mock_terms, pricers):
    roll = solve_plug(mock_terms, pricers["bs_skew"])
    text = VS.format_blotter(roll.blotter, title="mock inception")
    for s in ("7.4538", "745.3800", "670.8420", "862.2231", "deep_leg_suppressed",
              "at_lower_bound", "737.106282", "black_scholes", "0.567913", "0.162658",
              "0.171929"):
        assert s in text, s
    deep = next(line for line in text.splitlines() if line.startswith("deep "))
    assert "—" in deep


# ============================================================================================= #
# Part C: the D6 basis where it can be seen. Owner decision D6: strikes and the plug ratio come
# off the strike-setting level L, caps are reported vs L (primary) and vs ref, and returns are vs
# ref. The shared mock has ref = L = pricing spot (745.38), so Part B cannot tell the bases apart;
# Ticket B can (ref 734.53, L 739.17 INFERRED, ERRATA DO-11). Goldens: the contract G20 row
# (_p4_oracle.D6: plug 845.8980, cap 14.4389% vs L, 15.1618% vs ref at pricing spot 734.53, budget
# m·ref) and runtime oracle solves with the oracle's own BS and skew, F re-anchored at the spot
# (contract §0.4 DO-24 / DO-11); never the engines under test.
# ============================================================================================= #
TB_REF, TB_L, TB_M = TB["reference"], TB["strike_setting_level"], TB["multiplier"]
TB_SPOT = 734.53                 # the G20 pricing spot (= ref); O.D6 is keyed by it
TB_T = TB["T_dates"]             # 367/365 by dates
G20 = O.D6[(734.53, "m*ref")]
TB_RATIOS = (1.02, 1.10, 1.15, 1.20, 1.5)


def _tb_price(K, cp, *, sigma=None, atm=None):
    """Oracle BS value on the Ticket-B D6 market: spot 734.53, T 367/365, the mock r and q, the
    mock skew (atm overridable) with F = spot e^{(r − q)T}, or a flat ``sigma``."""
    if sigma is None:
        F = TB_SPOT * math.exp((R - Q) * TB_T)
        sigma = O.skew(K, SKEW["atm"] if atm is None else atm, SKEW["slope"], SKEW["floor"], F)
    return O.bs(TB_SPOT, K, TB_T, R, Q, sigma, cp)


def _tb_solve(**kw):
    """Oracle plug solve on the Ticket-B terms: strikes 0.01 / 1.00 / 0.90 × L, budget m·ref."""
    return O.oracle_solve_plug(lambda K, cp: _tb_price(K, cp, **kw), TB_REF, TB_M, level=TB_L)


@pytest.fixture(scope="module")
def tb_terms():
    return P.ticket_b_terms()


@pytest.fixture(scope="module")
def tb_pricer():
    return P.ticket_b_d6_pricer(TB_SPOT)


def test_d6_ticket_b_inputs_separate_the_bases(tb_terms, tb_pricer):
    """The precondition of Part C: L, ref and the pricing spot are the G20 inputs, and L ≠ ref."""
    assert_close([tb_terms.level, tb_terms.reference, tb_terms.multiplier], [TB_L, TB_REF, TB_M],
                 rtol=1e-15)
    assert_close([tb_pricer.spot, tb_pricer.T], [TB_SPOT, TB_T], rtol=1e-15)
    assert abs(TB_L / TB_REF - 1.0) > 6e-3                 # about 63 bp apart
    assert f"{G20['cap_vs_level']:.4%}" == "14.4389%"        # contract §0.4 DO-24 table
    assert f"{G20['cap_vs_reference']:.4%}" == "15.1618%"


def test_f3_d6_strikes_come_off_the_level_and_caps_on_both_bases(tb_terms, tb_pricer):
    """F3 on Ticket B: the curve's strikes are ratio × L and so are the fixed legs; the budget is
    m·ref; Π(K) is the oracle's fixed − C(K); the plug and both caps are the G20 row; plug_ratio
    is K_plug/L; the caption states both bases."""
    d = VS.cost_curve_data(tb_terms, tb_pricer, ratios=TB_RATIOS)
    o = _tb_solve()
    assert_close([d.level, d.reference], [TB_L, TB_REF], rtol=1e-15)
    assert_close(d.ratios, TB_RATIOS, rtol=1e-15)
    assert_close(d.strikes, np.asarray(TB_RATIOS) * TB_L, rtol=1e-15)
    assert_close([d.fixed_strikes[role] for role in ("deep", "buffer_start", "buffer_end")],
                 [o["K_d"], o["K_a"], o["K_b"]], rtol=1e-15)
    for i, x in enumerate(TB_RATIOS):
        assert_close(d.call[i], _tb_price(x * TB_L, 1), atol=1e-9)
        assert_close(d.cost[i], o["fixed"] - _tb_price(x * TB_L, 1), atol=1e-9)
    assert_close(d.fixed, o["fixed"], atol=1e-9)
    assert_close(d.budget, TB_M * TB_REF, rtol=1e-15)
    assert_close(d.required_credit, o["c_star"], atol=1e-9)
    assert_close([d.plug, d.plug], [o["plug"], G20["plug"]], atol=1e-5)
    assert_close(d.plug_ratio, G20["plug"] / TB_L, atol=1e-8)
    assert_close(d.plug_ratio, d.plug / TB_L, rtol=1e-15)
    assert_close(d.cap_vs_level, G20["cap_vs_level"], atol=1e-8)
    assert_close(d.cap_vs_reference, G20["cap_vs_reference"], atol=1e-8)
    assert abs(d.cost_at_plug - d.budget) <= 1e-6           # the intersection is the solve
    for s in (f"L {TB_L:g}, ref {TB_REF:g}", f"budget line m·ref = {TB_M:g} × {TB_REF:g}",
              f"(K/L {G20['plug'] / TB_L:.6f})",
              f"cap {G20['cap_vs_level']:.4%} vs L ({G20['cap_vs_reference']:.4%} vs ref; D6)"):
        assert s in d.caption, (s, d.caption)


def test_f6_d6_markers_and_ratios_vs_reference_caps_vs_level(tb_terms, tb_pricer):
    """F6 on Ticket B (two model rows, flat 16% and the mock skew): the smile abscissa and the
    buffer-put markers are K/ref, the plugs and caps (vs L, D6 primary) are the oracle solves, the
    plug zone is [min, max] K_plug/ref."""
    flat = dataclasses.replace(tb_pricer, marks=FlatVol(M["flat_sigma"]), name="bs_flat")
    e = VS.engine_smile_data(compare_engines(tb_terms, {"bs_flat": flat, "bs_skew": tb_pricer}))
    assert_close([e.reference, e.level], [TB_REF, TB_L], rtol=1e-15)
    assert_close(e.strikes, np.asarray(SMILE_RATIOS) * TB_REF, rtol=1e-15)
    assert_close(e.ratios, np.asarray(SMILE_RATIOS), rtol=1e-15)         # K/ref, not K/L
    K_a, K_b = TB_L, 0.9 * TB_L
    assert_close(e.put_ratios, [K_b / TB_REF, K_a / TB_REF], rtol=1e-15)  # 0.905685, 1.006317
    oracle = {"bs_flat": _tb_solve(sigma=M["flat_sigma"]), "bs_skew": _tb_solve()}
    for s, o in oracle.items():
        assert_close([e.structure_strikes[s]["K_a"], e.structure_strikes[s]["K_b"]],
                     [o["K_a"], o["K_b"]], rtol=1e-15)
        assert_close(e.plugs[s], o["plug"], atol=1e-5)
        assert_close(e.caps[s], o["cap_vs_level"], atol=1e-8)
    assert_close(e.caps["bs_skew"], G20["cap_vs_level"], atol=1e-8)
    plugs = [o["plug"] for o in oracle.values()]
    assert_close(e.plug_zone, [min(plugs) / TB_REF, max(plugs) / TB_REF], atol=1e-8)
    for s in (f"ref {TB_REF:g}, L {TB_L:g}", f"K_b {K_b:g} ({K_b / TB_REF:.2%} of ref)",
              f"K_a {K_a:g} ({K_a / TB_REF:.2%})"):
        assert s in e.caption, (s, e.caption)


def test_f7_d6_panels_report_both_cap_bases(tb_terms, tb_pricer):
    """F7 on Ticket B: the base solve is the G20 row on both bases, the base marks sit on both
    grids, every point's two caps describe one plug (K/L − 1 and K/ref − 1), and the atm 0.18
    end point is the oracle re-solve."""
    d = VS.cap_curve_panels(tb_terms, tb_pricer.marks, spot=TB_SPOT, r=R, q=Q, T=TB_T,
                            atm_grid=(0.14, SKEW["atm"], 0.18),
                            slope_grid=(0.0, SKEW["slope"], 1.0))
    assert_close([d.base_cap, d.base_cap_vs_reference],
                 [G20["cap_vs_level"], G20["cap_vs_reference"]], atol=1e-8)
    assert_close(d.base_plug, G20["plug"], atol=1e-5)
    assert_close([d.atm_cap[1], d.slope_cap[1]], [G20["cap_vs_level"]] * 2, atol=1e-8)
    assert_close([d.atm_cap_vs_reference[1], d.slope_cap_vs_reference[1]],
                 [G20["cap_vs_reference"]] * 2, atol=1e-8)
    for cap, cap_ref, plug in ((d.atm_cap, d.atm_cap_vs_reference, d.atm_plug),
                               (d.slope_cap, d.slope_cap_vs_reference, d.slope_plug)):
        assert_close(cap, plug / TB_L - 1.0, atol=1e-14)
        assert_close(cap_ref, plug / TB_REF - 1.0, atol=1e-14)
    o = _tb_solve(atm=0.18)
    assert_close([d.atm_cap[-1], d.atm_cap_vs_reference[-1]],
                 [o["cap_vs_level"], o["cap_vs_reference"]], atol=1e-8)
    assert_close([d.level, d.reference], [TB_L, TB_REF], rtol=1e-15)


def test_f5_d6_returns_are_measured_against_the_reference(f5):
    """F5 marks Ticket B (ref 734.53 ≠ L 739.17): every return series is vs ref. spot_return =
    spots/ref − 1; fund_return = (oracle package + D7 sleeve at t)/ref − 1 across spot; today's
    point likewise; the payoff abscissa, the kink returns and the cap return vs ref."""
    assert_close([f5.reference, f5.level], [TB_REF, TB_L], rtol=1e-15)
    assert_close(f5.spots, F5_SPOTS, rtol=1e-15)
    assert_close(f5.spot_return, F5_SPOTS / TB_REF - 1.0, rtol=1e-14, atol=1e-15)
    assert_close(f5.today_spot_return, O.F5["spot"] / TB_REF - 1.0, rtol=1e-14)
    for S in (500.0, 650.0, TB_REF, O.F5["spot"], 900.0):
        j = int(np.argmin(np.abs(f5.spots - S)))
        pkg = O.package_value(f5.spots[j], TB["strikes"], TB["rights"], TB["sides"], O.F5["T"],
                              O.F5["r"], O.F5["q"], O.F5_SIGMAS)
        assert_close(f5.fund_return[j], (pkg + O.TICKET_B_SLEEVE_60D) / TB_REF - 1.0, atol=1e-11)
    assert_close(f5.fund_return, f5.nav / TB_REF - 1.0, rtol=1e-13, atol=1e-15)
    assert_close(f5.today_return, (O.F5_PACKAGE["price"] + O.TICKET_B_SLEEVE_60D) / TB_REF - 1.0,
                 atol=1e-11)
    assert_close(f5.payoff_spot_return, f5.payoff_spots / TB_REF - 1.0, rtol=1e-14, atol=1e-15)
    K_d, K_a, K_b, K_c = TB["strikes"]
    assert_close(f5.kink_returns, np.array([K_d, K_b, K_a, K_c]) / TB_REF - 1.0, rtol=1e-14)
    assert_close(f5.cap_return, O.TICKET_B_CAP_VS_REFERENCE, rtol=1e-12)


def test_f4_d6_ticket_b_caption_states_both_cap_bases():
    """F4 on Ticket B marks the observed cap K_c 865.49 at +17.8291% vs ref and states +17.0894%
    vs L (D6; contract §0.4 DO-24), each under its own label."""
    d = VS.payoff_figure_data(P.ticket_b(), pricing_rate=R)
    vs_ref = f"cap K_c marked at {O.TICKET_B_CAP_VS_REFERENCE:+.4%} vs ref"
    vs_L = f"({O.TICKET_B_CAP_VS_LEVEL:+.4%} vs L, D6)"
    assert (vs_ref[-16:], vs_L) == ("+17.8291% vs ref", "(+17.0894% vs L, D6)")
    assert vs_ref in d.caption and vs_L in d.caption, d.caption
    assert_close([d.reference, d.level], [TB_REF, TB_L], rtol=1e-15)
    assert_close([d.cap_return, d.cap_vs_level],
                 [O.TICKET_B_CAP_VS_REFERENCE, O.TICKET_B_CAP_VS_LEVEL], rtol=1e-12)
    assert f"ref {TB_REF:g}, L {TB_L:g}" in d.caption
