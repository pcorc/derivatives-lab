"""Tests for the SPEC_GREEK_PNL infographic fixture and its reproduction (contract §10; catalog GP.C15).

- ``data/fixtures/greek_pnl_infographic.json`` holds the printed F1 values verbatim and
  ``INFOGRAPHIC_F1`` mirrors it (strings ==, numbers rtol 1e-15; skipped without the repo root).
- ``INFERRED_SIGMA`` / ``INFERRED_TAU`` follow GP-05 step 1 (σ = √0.292, τ = 0.075/σ), recomputed here
  from the printed numbers with the calendar-day / per-vol-point reading (F-2, F-3).
- ``reproduce_infographic`` reproduces every §9.4 number at approx rel 1e-12 (58.00000000000001, never
  ==), never produces the 0.15 "literal-units trap" in a P&L or portfolio row, and under
  ``ConventionSet(time_basis=252)`` reads theta as −20.16/yr and flags the mismatch.
- ``taylor_accuracy_table`` reproduces the corrected §9.6 table (goldens of contract §6, GP-08).

The expected values below are typed from the contract / SPEC §9.4 table, never taken from the module.

Sources: Phase 3 interface contract §10, §6; SPEC_GREEK_PNL_ATTRIBUTION §4.1, §4.2 (F-1..F-5), §6 A10,
§9.4, §9.6; ERRATA GP-05, GP-06, GP-07, GP-08, GP-20, GP-22, GV-09.
"""
from __future__ import annotations

import json
import math
import pathlib
from types import MappingProxyType

import numpy as np
import pytest

from dlab.attribution import infographic as I
from dlab.core.result import validate_measure
from dlab.greeks.units import ConventionSet
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

REPO_ROOT = pathlib.Path(__file__).resolve().parents[4]
FIXTURE = REPO_ROOT / "data" / "fixtures" / "greek_pnl_infographic.json"

# contract §10 key / expected / tag table (SPEC §9.4)
EXPECTED = {
    "portfolio_delta": (50.0, "OBSERVED"),
    "pnl_delta_up": (50.0, "OBSERVED"),
    "pnl_delta_down": (-50.0, "OBSERVED"),
    "new_delta_up": (0.52, "OBSERVED"),
    "new_delta_down": (0.48, "INFERRED"),
    "new_portfolio_delta": (52.0, "OBSERVED"),
    "portfolio_vega": (15.0, "OBSERVED"),
    "pnl_vega_up": (15.0, "OBSERVED"),
    "pnl_vega_down": (-15.0, "OBSERVED"),
    "portfolio_theta": (-8.0, "OBSERVED"),
    "pnl_delta_gamma_up": (51.0, "INFERRED"),
    "pnl_delta_gamma_down": (-49.0, "INFERRED"),
    "pnl_combined_raw": (58.0, "PROPOSED"),
    "pnl_combined_display": (58.0, "PROPOSED"),
    "raw_vega_per_option": (15.0, "INFERRED"),
    "raw_theta_per_option": (-29.2, "INFERRED"),
}


# --------------------------------------------------------------------------------------------- #
# fixture and package mirror
# --------------------------------------------------------------------------------------------- #
def _compare(mirror, raw, path="F1"):
    if isinstance(raw, dict):
        assert set(mirror) == set(raw), path
        for k in raw:
            _compare(mirror[k], raw[k], f"{path}.{k}")
    elif isinstance(raw, list):
        assert len(mirror) == len(raw), path
        for i, (m, r) in enumerate(zip(mirror, raw)):
            _compare(m, r, f"{path}[{i}]")
    elif isinstance(raw, str):
        assert mirror == raw, path
    else:
        assert_close(mirror, raw, rtol=1e-15, atol=1e-300, label=path)


@pytest.mark.skipif(not FIXTURE.exists(), reason="repo root (data/fixtures) not available")
def test_fixture_json_equals_package_mirror():
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    _compare(I.INFOGRAPHIC_F1, raw)


@pytest.mark.skipif(not FIXTURE.exists(), reason="repo root (data/fixtures) not available")
def test_fixture_holds_the_printed_values_verbatim():
    raw = json.loads(FIXTURE.read_text(encoding="utf-8"))
    assert raw["id"] == "greek_pnl_infographic_F1"
    assert raw["position"] == "Long 100 Call Options"
    assert raw["footnote"] == "(Greeks are per option)"
    assert (raw["quantity"], raw["strike"], raw["spot"]) == (100, 100, 100)
    assert_close([raw["delta"], raw["gamma"], raw["vega"], raw["theta"]], [0.50, 0.02, 0.15, -0.08], rtol=1e-15)
    assert raw["reading"]["tag"] == "INFERRED" and raw["reading"]["multiplier"] == 1


def test_mirror_is_read_only():
    assert isinstance(I.INFOGRAPHIC_F1, MappingProxyType)
    assert isinstance(I.INFOGRAPHIC_F1["reading"], MappingProxyType)
    assert isinstance(I.INFOGRAPHIC_F1["not_printed"], tuple)
    with pytest.raises(TypeError):
        I.INFOGRAPHIC_F1["delta"] = 0.54


def test_inferred_parameters():
    # GP-05 step 1 from the printed numbers: raw Θ = −0.08 × 365 (calendar day), raw ν = 0.15 / 0.01
    theta_raw, gamma, vega_raw, S = -0.08 * 365, 0.02, 0.15 / 0.01, 100.0
    sigma = math.sqrt(-2.0 * theta_raw / (S**2 * gamma))
    tau = vega_raw / (S**2 * sigma * gamma)
    assert_close(I.INFERRED_SIGMA, sigma, rtol=1e-12)
    assert_close(I.INFERRED_TAU, tau, rtol=1e-12)
    assert_close(I.INFERRED_SIGMA, 0.540370243444252, rtol=1e-12)
    assert_close(I.INFERRED_TAU, 0.138793726912051, rtol=1e-12)
    assert isinstance(I.INFERRED_SIGMA, float) and isinstance(I.INFERRED_TAU, float)
    # the two identities hold exactly in BSM at these parameters (r = q = 0): Θ/Γ and ν/Γ
    g = O.greeks(100.0, 100.0, I.INFERRED_TAU, 0.0, I.INFERRED_SIGMA)
    assert_close(g["theta"] / g["gamma"], theta_raw / gamma, rtol=1e-12)
    assert_close(g["vega"] / g["gamma"], vega_raw / gamma, rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# reproduce_infographic
# --------------------------------------------------------------------------------------------- #
def test_reproduce_every_expected_value():
    table = I.reproduce_infographic()
    for key, (expected, tag) in EXPECTED.items():
        row = table.get(key)
        assert row is not None, key
        assert row.key == key and row.tag == tag, key
        assert row.value == pytest.approx(expected, rel=1e-12), key
        assert_close(row.expected, expected, rtol=1e-15, label=key)
        assert row.matches, key
        assert isinstance(row.label, str) and row.label
        assert isinstance(row.unit, str) and row.unit
        assert isinstance(row.formula, str) and row.formula
    assert table.mismatches == ()
    assert table.get("no such key") is None
    with pytest.raises(KeyError):
        table["no such key"]


def test_combined_fixture_is_58_by_both_routes():
    table = I.reproduce_infographic()
    raw = table.get("pnl_combined_raw").value
    disp = table.get("pnl_combined_display").value
    assert raw == pytest.approx(58.00000000000001, rel=1e-12)
    assert disp == pytest.approx(58.0, rel=1e-12)
    assert "taylor_terms" in table.get("pnl_combined_raw").formula
    assert table.get("pnl_combined_raw").formula != table.get("pnl_combined_display").formula


def test_tags_and_finding_labels():
    table = I.reproduce_infographic()
    assert {r.tag for r in table.rows} <= {"OBSERVED", "INFERRED", "PROPOSED"}
    for key, finding in (("new_delta_down", "F-5"), ("pnl_delta_gamma_up", "F-1"), ("pnl_delta_gamma_down", "F-1"),
                         ("raw_vega_per_option", "F-2"), ("raw_theta_per_option", "F-3")):
        assert finding in table.get(key).label, key


def test_literal_units_trap_never_produced():
    table = I.reproduce_infographic()
    printed = [r for r in table.rows if r.tag == "OBSERVED" and r.value == pytest.approx(0.15, rel=1e-9)]
    assert printed, "the printed per-option vega 0.15 is an OBSERVED input row"
    for r in table.rows:
        if r.key.startswith(("pnl_", "portfolio_")):
            assert r.value != pytest.approx(0.15, rel=1e-9), r.key


def test_trading_day_basis_flags_theta_mismatch():
    table = I.reproduce_infographic(ConventionSet(time_basis=252))
    row = table.get("raw_theta_per_option")
    assert_close(row.value, -0.08 * 252, rtol=1e-12)
    assert_close(row.value, -20.16, rtol=1e-12)
    assert not row.matches
    assert "raw_theta_per_option" in table.mismatches
    assert table.conventions.time_basis == 252
    # the calendar reading has no mismatch
    assert I.reproduce_infographic(ConventionSet()).mismatches == ()


def test_labels_measure_units():
    table = I.reproduce_infographic()
    assert validate_measure(table.measure) == "Q"
    assert table.note == "inferred BS (display input)"
    keys = [r.key for r in table.rows]
    assert len(keys) == len(set(keys))
    for k in keys:
        assert isinstance(table.units[k], str) and table.units[k]
    assert set(EXPECTED) <= set(keys)
    text = str(table)
    assert "pnl_combined_raw" in text and "58" in text
    assert text.isascii()          # printable on a cp1252 console (notebook output)


def test_reproduce_rejects_non_conventionset():
    with pytest.raises(ValueError):
        I.reproduce_infographic(conventions={"time_basis": 365})


# --------------------------------------------------------------------------------------------- #
# taylor_accuracy_table (§9.6 corrected; goldens of contract §6)
# --------------------------------------------------------------------------------------------- #
TABLE_96 = np.array([
    [47.0335339505, 47.1080494399, 47.1080494399, 47.0686160971],
    [61.7295027542, 61.8955529726, 61.9681041618, 61.9286708191],
    [300.6585878377, 301.5910963124, 301.9593975723, 301.7622308585],
    [-445.0997366269, -449.3921558840, -449.3921558840, -448.9978224565],
    [-384.0103139020, -375.4546382202, -379.1861723148, -378.7918388872],
])


def test_taylor_accuracy_table_default():
    t = I.taylor_accuracy_table()
    for j, name in enumerate(("full", "level_a", "a_vanna_volga", "level_b")):
        arr = getattr(t, name)
        assert isinstance(arr, np.ndarray) and arr.shape == (5,)
        assert_close(arr, TABLE_96[:, j], rtol=1e-9, label=name)
    assert_close(t.dS, [1, 1, 5, -10, -10], rtol=1e-15)
    assert_close(t.dsigma, [0, 0.01, 0.01, 0, 0.05], atol=1e-15)
    assert_close(t.residual_a, TABLE_96[:, 0] - TABLE_96[:, 1], rtol=1e-7, atol=1e-8)
    assert_close(t.residual_b, TABLE_96[:, 0] - TABLE_96[:, 3], rtol=1e-7, atol=1e-8)
    assert t.sigma == I.INFERRED_SIGMA and t.tau == I.INFERRED_TAU
    assert validate_measure(t.measure) == "Q"
    # "returns full, level_a, a_vanna_volga and level_b arrays": also unpackable in that order
    full, a, avv, b = t
    assert full is t.full and a is t.level_a and avv is t.a_vanna_volga and b is t.level_b
    for name in ("full", "level_a", "a_vanna_volga", "level_b", "residual_a", "residual_b", "dS", "dsigma", "dt"):
        assert t.units[name]


def test_taylor_accuracy_table_custom_moves_vs_oracle():
    t = I.taylor_accuracy_table(moves=((2.0, -0.02),), N=3.0, dt=2 / 365)
    sig, tau = 0.540370243444252, 0.138793726912051
    full = 3.0 * (O.price(102.0, 100.0, tau - 2 / 365, 0.0, sig - 0.02) - O.price(100.0, 100.0, tau, 0.0, sig))
    assert t.full.shape == (1,)
    assert_close(t.full, full, rtol=1e-12)
    with pytest.raises(ValueError):
        I.taylor_accuracy_table(moves=((1.0,),))
    with pytest.raises(ValueError):
        I.taylor_accuracy_table(dt=-1.0)


def test_taylor_accuracy_table_custom_moves_every_column_vs_oracle():
    """R1-02(c): every column (not only ``full``) under non-default moves, N and dt, from oracle
    Greeks and typed Taylor formulas (Level A; A + vanna + volga; true Level B with charm)."""
    sig, tau = 0.540370243444252, 0.138793726912051
    N, dt = 3.0, 2 / 365
    moves = ((2.0, -0.02), (-3.0, 0.015), (0.5, 0.0))
    t = I.taylor_accuracy_table(moves=moves, N=N, dt=dt)
    d = O.greeks(100.0, 100.0, tau, 0.0, sig)
    full, a, avv, b = [], [], [], []
    for dS, ds in moves:
        full.append(N * (O.price(100.0 + dS, 100.0, tau - dt, 0.0, sig + ds) - O.price(100.0, 100.0, tau, 0.0, sig)))
        level_a = N * (d["delta"] * dS + 0.5 * d["gamma"] * dS**2 + d["vega"] * ds + d["theta"] * dt)
        vv = N * (d["vanna"] * dS * ds + 0.5 * d["volga"] * ds**2)
        a.append(level_a)
        avv.append(level_a + vv)
        b.append(level_a + vv + N * d["charm"] * dS * dt)           # Δr = Δq = 0: rho, epsilon terms are 0
    assert t.N == N and t.dt == dt
    assert_close(t.full, full, rtol=1e-12)
    assert_close(t.level_a, a, rtol=1e-12)
    assert_close(t.a_vanna_volga, avv, rtol=1e-12)
    assert_close(t.level_b, b, rtol=1e-12)
    assert_close(t.residual_b, np.array(full) - np.array(b), rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("kw", [dict(N="100"), dict(dt="0.01"), dict(N=None), dict(dt=None),
                                dict(N=np.array([1.0, 2.0])), dict(dt=np.array([0.01])), dict(N=True),
                                dict(dt=np.bool_(False)), dict(N=np.nan), dict(dt=np.inf), dict(N=-np.inf),
                                dict(N=[100.0])])
def test_taylor_accuracy_table_rejects_invalid_scalars(kw):
    """R1-05: N and dt are real 0-d numbers; strings, None, booleans, arrays and non-finite values
    raise ValueError naming the argument (they were coerced with float() or raised TypeError)."""
    name = next(iter(kw))
    with pytest.raises(ValueError, match=name):
        I.taylor_accuracy_table(**kw)


@pytest.mark.parametrize("moves", [(("1", "0"),), ((True, 0.0),), ((1.0, np.bool_(True)),), ((1.0, None),),
                                   ((1.0, np.inf),), ((np.nan, 0.0),), ((1.0, 0.0), (1.0,)), (), "10",
                                   np.array([[True, False]]), None])
def test_taylor_accuracy_table_rejects_invalid_moves(moves):
    """R1-05: moves are (ΔS, Δσ) pairs of finite real numbers."""
    with pytest.raises(ValueError, match="moves"):
        I.taylor_accuracy_table(moves=moves)


def test_taylor_accuracy_table_accepts_numeric_scalar_types():
    ref = I.taylor_accuracy_table()
    for kw in (dict(N=100), dict(N=np.float64(100.0)), dict(N=np.array(100.0)), dict(N=np.int64(100)),
               dict(dt=np.float64(1 / 365)), dict(dt=np.array(1 / 365))):
        t = I.taylor_accuracy_table(**kw)
        assert isinstance(t.N, float) and isinstance(t.dt, float)
        assert_close(t.full, ref.full, rtol=1e-12)
    t = I.taylor_accuracy_table(moves=np.array([[1.0, 0.0], [5.0, 0.01]]))
    assert_close(t.full, ref.full[[0, 2]], rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# review R1-08: both routes on the same Δt under every convention; unit text follows conventions
# --------------------------------------------------------------------------------------------- #
def test_trading_day_basis_routes_agree():
    """R1-08(a): Δt is one calendar day (ACT/365F, L1) in both routes. Under the trading-session
    reading (raw Θ = −0.08 × 252 = −20.16/yr) the display route charges theta for 252/365 of a
    session, so both give 50 + 1 + 15 + 100·(−20.16)/365 = 60.476712..., and both are flagged."""
    table = I.reproduce_infographic(ConventionSet(time_basis=252))
    expect = 50.0 + 1.0 + 15.0 + 100.0 * (-0.08 * 252) / 365.0
    assert_close(table["pnl_combined_raw"].value, expect, rtol=1e-12)
    assert_close(table["pnl_combined_display"].value, expect, rtol=1e-12)
    assert {"pnl_combined_raw", "pnl_combined_display", "raw_theta_per_option"} <= set(table.mismatches)
    assert table.routes_agree is True
    assert_close(table.moves["dt_display_periods"], 252 / 365, rtol=1e-12)
    assert I.reproduce_infographic().routes_agree is True
    assert_close(I.reproduce_infographic().moves["dt_display_periods"], 1.0, rtol=1e-15)


def test_vol_point_basis_routes_agree():
    """Under vol_point = 1.0 (printed vega read per 1.00 σ: raw ν = 0.15) both routes give
    50 + 1 + 100·0.15·0.01 − 8 = 43.15."""
    table = I.reproduce_infographic(ConventionSet(vol_point=1.0))
    expect = 50.0 + 1.0 + 100.0 * 0.15 * 0.01 - 8.0
    assert_close(table["pnl_combined_raw"].value, expect, rtol=1e-12)
    assert_close(table["pnl_combined_display"].value, expect, rtol=1e-12)
    assert table.routes_agree is True


def test_printed_units_follow_the_conventions():
    """R1-08(b): the reading stated on the printed vega / theta rows follows ``conventions``."""
    default = I.reproduce_infographic()
    assert "calendar day" in default["printed_theta"].unit
    assert "vol point" in default["printed_vega"].unit
    session = I.reproduce_infographic(ConventionSet(time_basis=252))
    assert "trading session" in session["printed_theta"].unit
    assert "calendar day" not in session["printed_theta"].unit and "per day" not in session["printed_theta"].unit
    whole = I.reproduce_infographic(ConventionSet(vol_point=1.0))
    assert "1.00" in whole["printed_vega"].unit and "vol point" not in whole["printed_vega"].unit
    for table in (default, session, whole):
        assert str(table).isascii()
