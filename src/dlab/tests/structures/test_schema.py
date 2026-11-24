"""``dlab.structures._schema``: the shared constants, unit texts and typed exceptions (gate G0).

Pins the Phase 4 interface contract §1.1 list value by value (the contract text is the golden),
the read-only mappings, the DOLLAR_KEYS / display-key agreement (ERRATA DO-22), the units mapping
and the typed exceptions: hierarchy (every one is a ValueError), attributes stored as Python floats
and read-only mappings, constructor validation, the §6 diagnosis wording, and pickling.

Sources: Phase 4 interface contract §0.3 (S1-S7, S15), §0.5, §1.1, §6, §13.4; ERRATA DO-06,
DO-21, DO-22, DO-26.
"""
from __future__ import annotations

import ast
import copy
import pathlib
import pickle
import sys
from types import MappingProxyType

import numpy as np
import pytest

from dlab.core import snapshot
from dlab.core.result import GREEK_UNITS
from dlab.greeks.units import DISPLAY_KEYS, ConventionSet, display_units
from dlab.structures import _schema as S
from dlab.tests._helpers import assert_close


def test_roles_and_vocabularies():
    assert S.LEG_ROLES == ("deep", "buffer_start", "buffer_end", "cap")
    assert dict(S.SIDES) == {"BYO": 1, "SLO": -1}
    assert dict(S.ROLE_RIGHT) == {"deep": "call", "buffer_start": "put", "buffer_end": "put",
                                  "cap": "call"}
    assert dict(S.ROLE_SIDE) == {"deep": 1, "buffer_start": 1, "buffer_end": -1, "cap": -1}
    assert tuple(S.ROLE_RIGHT) == S.LEG_ROLES and tuple(S.ROLE_SIDE) == S.LEG_ROLES
    assert all(type(v) is int for v in (*S.SIDES.values(), *S.ROLE_SIDE.values()))
    assert sum(S.ROLE_SIDE.values()) == 0
    assert S.PRICER_KINDS == ("model", "method-check", "quotes")
    assert S.CAP_BASES == ("strike_level", "reference")                       # primary first (D6)
    assert S.DEEP_LEG_REFERENCES == ("bs_closed_form", "forward_intrinsic")
    assert dict(S.DEEP_LEG_ASSUMPTIONS) == {"bs_closed_form": "exact reference",
                                            "forward_intrinsic": "negligible deep put"}
    assert S.DEEP_LEG_FAILURE_KINDS == ("vs_reference", "arbitrage", "negligibility")
    assert S.ON_DEEP_LEG == ("raise", "flag")
    assert S.PLUG_EXISTENCE_CASES == ("a", "b", "c", "d")
    assert S.CLOCKS == ("dates", "term_years")
    assert S.SLEEVE_RATE_SOURCES == ("terms", "pricing_rate")
    assert S.IV_CODE_DEEP_SUPPRESSED == "deep_leg_suppressed"
    assert S.VOL_MOVE == "sticky_strike"
    assert S.STRUCTURE_TIME_OF_DAY == "20:00"


def test_numeric_policies_are_the_contract_values():
    expected = {
        "CONTRACT_MULTIPLIER": 100.0, "BP": 1e-4, "BRACKET_EXPANSION_CAP": 10.0,
        "DEFAULT_XTOL": 1e-6, "BUDGET_RTOL": 1e-8, "MONOTONICITY_RTOL": 1e-12,
        "DEEP_LEG_ATOL": 1e-6, "DEEP_LEG_RTOL_GRID": 1e-5, "DEEP_LEG_MIN_LOG_MONEYNESS": 3.0,
        "METHOD_CHECK_BP": 5.0, "CLOCK_ATOL": 1e-12,
    }
    for name, value in expected.items():
        got = getattr(S, name)
        assert isinstance(got, float), name
        assert_close(got, value, rtol=1e-15, label=name)
    assert S.MONOTONICITY_POINTS == 400 and isinstance(S.MONOTONICITY_POINTS, int)
    assert_close(np.array(S.DEFAULT_BRACKET), np.array([1.01, 3.0]), rtol=1e-15)
    assert S.DEFAULT_BRACKET[1] < S.BRACKET_EXPANSION_CAP
    assert_close(np.array(S.T3_SPOT_SHOCKS), np.array([-0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10]),
                 rtol=1e-15, atol=1e-17)
    assert_close(np.array(S.T3_VOL_SHOCKS), np.array([-0.03, 0.0, 0.03]), rtol=1e-15, atol=1e-17)
    # PDE deep-leg tolerance at the mock spot: 1e-5 x 745.38 = 7.4538e-3 (S5 table "7.45e-3")
    assert_close(S.DEEP_LEG_RTOL_GRID * 745.38, 7.4538e-3, rtol=1e-12)


def test_smile_ratios():
    r = S.SMILE_RATIOS
    assert isinstance(r, tuple) and len(r) == 61 and all(type(x) is float for x in r)
    assert_close(np.array(r), 0.70 + 0.01 * np.arange(61), atol=1e-15)
    assert_close(r[30], 1.0, atol=1e-15)


def test_mappings_are_read_only():
    for m in (S.SIDES, S.ROLE_RIGHT, S.ROLE_SIDE, S.DEEP_LEG_ASSUMPTIONS, S.UNITS, S.EMPTY):
        assert isinstance(m, MappingProxyType)
        with pytest.raises(TypeError):
            m["x"] = 1                                                         # type: ignore[index]
    assert S.EMPTY is snapshot.EMPTY and len(S.EMPTY) == 0


def test_dollar_keys_are_display_keys_and_never_gamma_usd():
    """ERRATA DO-22: the spec's gamma_usd keys map to gamma_pnl_1pct / cash_gamma_1pct."""
    assert S.DOLLAR_KEYS == ("delta_dollars", "gamma_pnl_1pct", "cash_gamma_1pct", "vega",
                             "theta", "rho", "rho_b", "epsilon")
    assert set(S.DOLLAR_KEYS) <= set(DISPLAY_KEYS)
    produced = set(display_units(ConventionSet())) | set(display_units(ConventionSet(
        gamma="cash_1pct")))
    assert set(S.DOLLAR_KEYS) <= produced
    assert "cash_gamma_1pct" not in display_units(ConventionSet())           # needs gamma=cash_1pct
    assert not any(k.startswith("gamma_usd") for k in (*S.DOLLAR_KEYS, *S.UNITS))


def test_units_mapping():
    canonical = ("strike", "price", "value_usd", "cap", "dcap", "dcap_bp", "iv", "T", "t_elapsed",
                 "rate", "sleeve", "nav", "return", "residual")
    for k in canonical:
        assert isinstance(S.UNITS[k], str) and S.UNITS[k].strip(), k
    for k, v in GREEK_UNITS.items():
        assert S.UNITS[k] == v                                                 # passthrough
    assert "ACT/365F" in S.UNITS["T"] and "BP" in S.UNITS["dcap_bp"]
    assert "CONTRACT_MULTIPLIER" in S.UNITS["value_usd"]


def test_all_lists_every_public_name_and_imports_stay_light():
    public = {n for n in vars(S) if not n.startswith("_") and n.isupper()} | {
        n for n, v in vars(S).items() if isinstance(v, type) and issubclass(v, Exception)}
    # GREEK_UNITS is imported, not re-exported; EMPTY is re-exported (contract §1.1)
    assert public - {"GREEK_UNITS"} == set(S.__all__)
    assert "EMPTY" in S.__all__
    assert len(S.__all__) == len(set(S.__all__))
    tree = ast.parse(pathlib.Path(S.__file__).read_text(encoding="utf-8"))
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mods.add(node.module)
        elif isinstance(node, ast.Import):
            mods.update(a.name for a in node.names)
    third = {m for m in mods if m.split(".")[0] not in sys.stdlib_module_names}
    assert third <= {"numpy", "dlab.core.result", "dlab.core.snapshot"}, third


# --------------------------------------------------------------------------------------------- #
# typed exceptions
# --------------------------------------------------------------------------------------------- #
def _examples():
    return [
        S.PlugExistenceError(case="c", c_star=58.6869, threshold=54.7662251,
                             detail={"K_lo": 752.8338, "pricer": "bs_skew"}),
        S.DeepLegError(kind="arbitrage", pricer="legacy_heston",
                       check={"strike": 7.4538, "price": 721.454433,
                              "reference": "forward_intrinsic",
                              "reference_price": 729.4889822720, "residual": -8.0345, "tol": 1e-6,
                              "ok": False, "measures": {"price": ("Q-model:heston",)}}),
        S.MarksArbitrageError(max_increase=1.0355e-2, at_K=2236.14, grid=(752.8338, 2236.14)),
        S.ClockError(kind="after_expiry", clock="dates",
                     values={"T_term": 367 / 365, "t_elapsed": 367 / 365 + 1e-9,
                             "expiry_instant": np.datetime64("2027-05-21T20:00:00", "us")}),
    ]


def test_exception_hierarchy():
    for cls in (S.PlugExistenceError, S.DeepLegError, S.MarksArbitrageError, S.ClockError):
        assert issubclass(cls, S.StructureError) and issubclass(cls, ValueError)
    assert issubclass(S.StructureError, ValueError)
    with pytest.raises(ValueError, match="plain message"):
        raise S.StructureError("plain message")
    for exc in _examples():
        with pytest.raises(ValueError):
            raise exc


def test_plug_existence_error_attributes_and_wording():
    for case, phrase in (("a", "no short call needed (cap unbounded)"),
                         ("b", "required credit unattainable"),
                         ("c", "plug below K_lo (cap < lower-bracket ratio): lower K_lo"),
                         ("d", "plug above 10·L")):
        e = S.PlugExistenceError(case=case, c_star=np.float64(1.5), threshold=2)
        assert e.case == case and type(e.c_star) is float and type(e.threshold) is float
        assert_close(e.c_star, 1.5, rtol=1e-15)
        assert isinstance(e.detail, MappingProxyType) and len(e.detail) == 0
        assert phrase in str(e)
        assert "budget unattainably small" not in str(e)                       # DO-06 wording
    e = _examples()[0]
    assert dict(e.detail) == {"K_lo": 752.8338, "pricer": "bs_skew"}
    with pytest.raises(TypeError):
        e.detail["x"] = 1                                                      # type: ignore[index]
    with pytest.raises(ValueError, match="case"):
        S.PlugExistenceError(case="e", c_star=1.0, threshold=0.0)
    with pytest.raises(TypeError):
        S.PlugExistenceError("a", 1.0, 0.0)                                    # keywords only


def test_deep_leg_error_attributes_and_wording():
    src = {"strike": 7.4538, "price": 729.49, "reference": "forward_intrinsic",
           "reference_price": 729.4889822720, "residual": 1.4712e-5, "tol": 1e-6}
    e = S.DeepLegError(kind="negligibility", check=src)
    src["residual"] = 0.0                                                      # copy, not a view
    assert e.kind == "negligibility" and e.pricer is None
    assert_close(e.check["residual"], 1.4712e-5, rtol=1e-15)
    msg = str(e)
    assert "genuine" in msg and "on_deep_leg='flag'" in msg and "forward_intrinsic" in msg
    a = _examples()[1]
    assert a.kind == "arbitrage" and a.pricer == "legacy_heston" and "no-arbitrage" in str(a)
    assert "-8.0345" in str(a) and "1e-06" in str(a)                           # residual, tol named
    v = S.DeepLegError(kind="vs_reference", check={"reference": "bs_closed_form"})
    assert "BS closed form" in str(v)
    with pytest.raises(ValueError, match="kind"):
        S.DeepLegError(kind="other", check={})
    with pytest.raises(ValueError, match="check"):
        S.DeepLegError(kind="arbitrage", check=[("residual", 1.0)])   # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pricer"):
        S.DeepLegError(kind="arbitrage", check={}, pricer=3)          # type: ignore[arg-type]


_NAN = float("nan")
_HESTON_TEXT = ("heston: quadrature did not reach quad_tol for 1 of 1 cells; those prices are "
                "returned as NaN")


def test_deep_leg_error_vs_reference_tail_names_the_cause():
    """Review R2-F1 / R2-F2 / R4 (cross-area): the "vs_reference" explanation follows the check.
    - A NaN deep price is a numerical failure: the message says the engine returned NaN and
      quotes the engine's own texts (``check["diagnostics"]["engine_warnings"]``). Under the
      forward-intrinsic reference (model engines) it never gives the BS / PDE hint.
    - A finite miss against the BS closed form names the PDE spatial error (its leading term in
      carry and variance, n_space) and the lattice step count, never the withdrawn "validated sigma
      sqrt(T) domain", and says which entry points offer on_deep_leg='flag'."""
    heston_nan = {"strike": 7.4538, "price": _NAN, "reference": "forward_intrinsic",
                  "reference_price": 729.4889822720, "residual": _NAN, "tol": 1e-6,
                  "diagnostics": {"engine_nan": True, "engine_warnings": (_HESTON_TEXT,)}}
    msg = str(S.DeepLegError(kind="vs_reference", check=heston_nan, pricer="heston"))
    assert "returned NaN" in msg and _HESTON_TEXT in msg
    for wrong in ("BS closed form", "PDE", "n_space", "sigma sqrt(T)", "lattice"):
        assert wrong not in msg, wrong
    # a NaN from a pricer that is not a dlab adapter: no engine texts, still no BS / PDE hint
    bare = {k: v for k, v in heston_nan.items() if k != "diagnostics"}
    msg = str(S.DeepLegError(kind="vs_reference", check=bare))
    assert "returned NaN" in msg and "no diagnostic" in msg
    assert "PDE" not in msg and "BS closed form" not in msg
    # a NaN under the BS reference (PDE cell-Peclet refusal): the NaN cause, not the grid error
    fdm_nan = dict(heston_nan, reference="bs_closed_form",
                   diagnostics={"engine_nan": True, "engine_warnings": ("cell Peclet 4.2 > 3",)})
    msg = str(S.DeepLegError(kind="vs_reference", check=fdm_nan, pricer="fdm"))
    assert "returned NaN" in msg and "cell Peclet 4.2 > 3" in msg and "n_space" not in msg
    # a finite miss against the BS closed form (FDM 301x200 at T 2, sigma .10: +7.5662e-3)
    grid = {"strike": 7.4538, "price": 711.66, "reference": "bs_closed_form",
            "reference_price": 711.6524, "residual": 7.5662e-3, "tol": 7.4538e-3,
            "diagnostics": {"engine_nan": False, "engine_warnings": ()}}
    msg = str(S.DeepLegError(kind="vs_reference", check=grid, pricer="fdm"))
    assert "BS closed form" in msg and "returned NaN" not in msg
    assert "spatial" in msg and "(r - q)/6 - sigma^2/24" in msg and "n_space" in msg
    assert "steps" in msg
    assert "validated sigma sqrt(T) domain" not in msg
    assert "solve_plug" in msg and "mark_structure" in msg and "on_deep_leg='flag'" in msg
    assert "mark_curve" in msg and "structure_scenario_grid" in msg
    assert "ERRATA DO-26" in msg


def test_marks_arbitrage_error_attributes_and_wording():
    e = _examples()[2]
    assert type(e.max_increase) is float and type(e.at_K) is float
    assert e.grid == pytest.approx((752.8338, 2236.14), rel=1e-15) and isinstance(e.grid, tuple)
    assert "marks admit call-spread arbitrage on the bracket; plug may not be unique" in str(e)
    with pytest.raises(ValueError, match="grid"):
        S.MarksArbitrageError(max_increase=1.0, at_K=1.0, grid=(1.0, 2.0, 3.0))


def test_clock_error_attributes_and_wording():
    e = _examples()[3]
    assert e.kind == "after_expiry" and e.clock == "dates"
    assert "after expiry" in str(e) and "2027-05-21T20:00:00" in str(e)
    assert isinstance(e.values, MappingProxyType)
    m = S.ClockError(kind="mismatch", clock="term_years", values={"pricer_T": 0.85,
                                                                  "T_remaining": 307 / 365})
    assert "pricer_T=0.85" in str(m) and "CLOCK_ATOL" in str(m)
    assert "before trade_date" in str(S.ClockError(kind="before_trade"))
    for kind in S.CLOCK_ERROR_KINDS:
        assert str(S.ClockError(kind=kind))
    with pytest.raises(ValueError, match="kind"):
        S.ClockError(kind="late")
    with pytest.raises(ValueError, match="clock"):
        S.ClockError(kind="mismatch", clock="calendar")


@pytest.mark.parametrize("idx", range(4))
def test_exceptions_pickle_and_copy(idx):
    e = _examples()[idx]
    for clone in (pickle.loads(pickle.dumps(e)), copy.copy(e), copy.deepcopy(e)):
        assert type(clone) is type(e) and str(clone) == str(e)
        for attr in ("case", "kind", "c_star", "threshold", "max_increase", "at_K", "grid",
                     "clock", "pricer"):
            if hasattr(e, attr):
                assert getattr(clone, attr) == getattr(e, attr), attr
        for attr in ("detail", "check", "values"):
            if hasattr(e, attr):
                assert dict(getattr(clone, attr)).keys() == dict(getattr(e, attr)).keys()
                assert isinstance(getattr(clone, attr), MappingProxyType)
    plain = pickle.loads(pickle.dumps(S.StructureError("x")))
    assert type(plain) is S.StructureError and str(plain) == "x"
