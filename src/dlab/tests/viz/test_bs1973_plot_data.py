"""Plot-data and text-table tests for ``dlab.viz.bs1973`` (Phase 5 contract §10, C6, C8; catalog
BS.C17, BS.C18).

Pure numpy; always runs (the numpy-1.26 venv has no matplotlib and runs these too).

Wave 1 (builder B9, part A) covers:
- Figure 1 ``bs73_figure1_data`` (C6): Black-Scholes call values at S 10/15/20/25/30/40 for T 1.5,
  0.75, 0.25 (K 20, r 5%, σ 30%; chosen, footnote 4), the tighter-bound offsets K(1 − e^{−rT}), the
  time value at S = K, and the paper's shape statements on S ∈ [0.01, 40] (n 4000): C < S (line
  A), C ≥ the tighter bound ≥ line B, convexity, strict maturity ordering (q = 0 ≤ r; ERRATA BS-11).
  Line B is drawn as printed, (S − K)+, and the tighter bound is labelled "our addition" (BS-20).
- The hedging illustration ``bs73_hedging_illustration`` (C8, BS-24, BS-16): σ with Δ = ½ at S 15,
  K 20, the instantaneous ±5 / ±1 losses, their gamma terms and third-order remainders, the
  one-sd moves over dt 1/12 … 1/2520 (contract §10 normative definition), the asymmetry ratios
  and the shrinking |mean| / max|leg|.
- ``format_bs73_hedging_table``: every printed number equals the oracle to rtol 1e-8.
- Labels (§0.5: both objects "Q"), units for every numeric field, frozen / eq=False / read-only,
  captions naming every parameter, input validation (ValueError naming the argument), the
  import rule (no matplotlib at import) and unique export names across ``dlab.viz``.

Part B (gate G9) covers ``bs73_hedging_convergence_data`` (C7, BS.C18 via
``dlab.varswaps.hedge_error_study``): with the contract's reduced arguments (2,000 paths, n 16 /
32 / 64, one μ) the sd slope is 0.5 ± 0.1 (verified claim M8) and the sd falls with n; the
Derman-Kamal reference equals the oracle; the statistics are ``hedge_error_study``'s (wiring);
E^Q[P&L] = 0 at μ = r within Bonferroni bands (the C7 invariant; no μ-invariance is asserted,
ERRATA BS-07); label "P", units, caption, R3 replay, input validation; the defaults (≈ 45 s)
run in one @slow test (slopes per μ; MC values are documentation, never pinned).

Goldens come from ``dlab.tests._p5_oracle`` (its own BSM on ``scipy.special.ndtr`` and its own
``bs73_illustration``, ``derman_kamal``, computed at runtime, plus the contract Appendix A
constants "BS-figure" and "BS-hedge"); never from ``dlab.greeks.bsm`` or the hedging engine the
module under test calls (the wiring test says so).

Sources: Phase 5 interface contract §10 (C6-C8 and the acceptance table), §5.2, §0.5, §12.4;
SPEC_black_scholes_1973 v1 §4.1–§4.2, §6.5, v2 §4.1–§4.2, §6.5; specs/COMPONENT_CATALOG.md
BS.C17, BS.C18; ERRATA BS-07, BS-11, BS-16, BS-20, BS-21, BS-24 (supersedes M14); verified claim
M8.
"""
from __future__ import annotations

import ast
import dataclasses
import math
import pathlib
import re
import subprocess
import sys
import textwrap
from types import MappingProxyType

import numpy as np
import pytest

import dlab.viz.bs1973 as VB
from dlab.core.result import validate_measure
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close, assert_mc_within, loglog_slope

MODULE_PATH = pathlib.Path(VB.__file__).resolve()
SRC_ROOT = MODULE_PATH.parents[2]          # the directory that contains the dlab package
FIG = O.GOLDENS["BS-figure"].values
HEDGE = O.GOLDENS["BS-hedge"].values
MATURITIES = (1.5, 0.75, 0.25)
K, R, SIGMA = 20.0, 0.05, 0.30


@pytest.fixture(scope="module")
def fig1():
    return VB.bs73_figure1_data()


@pytest.fixture(scope="module")
def fig1_points():
    return VB.bs73_figure1_data(S=np.array(FIG["S"]))


@pytest.fixture(scope="module")
def fig1_dense():
    return VB.bs73_figure1_data(S=np.linspace(0.01, 40.0, 4000))


@pytest.fixture(scope="module")
def illus():
    return VB.bs73_hedging_illustration()


@pytest.fixture(scope="module")
def oracle_illus():
    return O.bs73_illustration()


# --------------------------------------------------------------------------------------------- #
# shared checks: labels, units, immutability (contract §0.5)
# --------------------------------------------------------------------------------------------- #
def _is_numeric(v) -> bool:
    if isinstance(v, (bool, int, float, np.number)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, (MappingProxyType, dict)):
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
        names = {f.name for f in dataclasses.fields(obj)}
        for key, labels in obj.measures.items():
            assert key in names, f"measures key {key!r} names no field"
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
        if isinstance(v, (float, np.floating)):
            assert type(v) is float, f"{f.name} must be a Python float"
    assert isinstance(obj.diagnostics, MappingProxyType)
    assert isinstance(obj.caption, str) and obj.caption
    with pytest.raises(dataclasses.FrozenInstanceError):
        obj.caption = "x"


def _fig_oracle(S, T):
    return np.array([O.bs(s, K, T, R, SIGMA) for s in np.atleast_1d(S)])


# --------------------------------------------------------------------------------------------- #
# Figure 1 (C6)
# --------------------------------------------------------------------------------------------- #
def test_figure1_values_match_the_appendix_a_goldens(fig1_points):
    """Derived goldens (chosen parameters; contract §10 row "BS Figure 1 (C6)")."""
    d = fig1_points
    assert_close(d.S, np.array(FIG["S"]), rtol=1e-15)
    assert d.call.shape == (3, 6)
    for j, T in enumerate(MATURITIES):
        gold = np.array(FIG[T])
        assert_close(d.call[j], gold, rtol=1e-10, atol=1e-14, label=f"T {T}")
        assert_close(d.call[j], _fig_oracle(FIG["S"], T), rtol=1e-12, atol=1e-15, label=f"T {T} oracle")


def test_figure1_tighter_offsets_and_bounds_match_the_oracle(fig1):
    assert_close(fig1.tighter_offsets, np.array(FIG["tighter_offsets"]), rtol=1e-10)
    for j, T in enumerate(MATURITIES):
        expect = np.maximum(fig1.S - K * math.exp(-R * T), 0.0)
        assert_close(fig1.tighter_bound[j], expect, rtol=1e-15, atol=1e-13)
        assert_close(fig1.tighter_offsets[j], K * -math.expm1(-R * T), rtol=1e-14)
    assert_close(fig1.line_A, fig1.S, rtol=1e-15)
    assert_close(fig1.line_B, np.maximum(fig1.S - K, 0.0), rtol=1e-15)


def test_figure1_time_value_at_the_strike(fig1):
    """C(K; T_j) at S = K (intrinsic 0): 3.590101 > 2.418142 > 1.316617, computed at S = K exactly."""
    gold = [FIG[T][2] for T in MATURITIES]            # FIG["S"][2] == 20 == K
    assert FIG["S"][2] == K
    assert_close(fig1.time_value_at_K, np.array(gold), rtol=1e-10)
    assert np.all(np.diff(fig1.time_value_at_K) < 0.0)


def test_figure1_default_grid(fig1):
    """S ∈ [0, 40] = [0, 2K] (C6); S = 0 is the bsm S = 0 limit (C = 0)."""
    assert fig1.S.ndim == 1 and fig1.S.size >= 401
    assert fig1.S[0] == 0.0 and fig1.S[-1] == pytest.approx(2.0 * K, rel=1e-15)
    assert np.all(np.diff(fig1.S) > 0.0)
    assert fig1.call.shape == (3, fig1.S.size)
    assert_close(fig1.call[:, 0], np.zeros(3), atol=1e-300)
    assert_close(fig1.maturities, np.array(MATURITIES), rtol=1e-15)
    for j, T in enumerate(MATURITIES):
        idx = np.linspace(0, fig1.S.size - 1, 41).astype(int)
        assert_close(fig1.call[j, idx], _fig_oracle(fig1.S[idx], T), rtol=1e-12, atol=1e-14)


@pytest.mark.replication
def test_figure1_shape_statements_on_the_dense_grid(fig1_dense):
    """Replication, approximate (qualitative; SPEC v1 §4.1: shape, bounds, ordering, convexity).
    The formula is exact; the parameters are chosen (footnote 4), so only the paper's statements
    are asserted: line A, line B, the tighter bound, convexity and T1 > T2 > T3 ordering (q = 0,
    r ≥ 0: ERRATA BS-11)."""
    d = fig1_dense
    S, C = d.S, d.call
    assert S.size == 4000
    # line A (upper bound C = S): C − S ≤ −0.01 on S ∈ [0.01, 40]
    assert np.max(C - S[None, :]) <= -0.01 + 1e-15
    # tighter bound and line B: C ≥ (S − K e^{−rT})+ ≥ (S − K)+; equality only where C underflows
    assert np.all(C >= d.tighter_bound)
    assert np.all(d.tighter_bound >= d.line_B[None, :])
    eq = C == d.tighter_bound
    assert np.all(C[eq] == 0.0), "C may equal the tighter bound only where C underflows to 0"
    # convexity: second differences ≥ −1e-12 · max C (per maturity)
    for j in range(C.shape[0]):
        d2 = C[j, 2:] - 2.0 * C[j, 1:-1] + C[j, :-2]
        assert np.min(d2) >= -1e-12 * np.max(C[j])
    # maturity ordering, strict where C(T3) > 1e-12 · S
    mask = C[2] > 1e-12 * S
    assert mask.sum() > 3000
    assert np.all(C[0, mask] > C[1, mask]) and np.all(C[1, mask] > C[2, mask])
    assert np.all(C[0] >= C[1]) and np.all(C[1] >= C[2])
    assert d.diagnostics["n_call_underflow"] == int(np.count_nonzero((C == 0.0) & (S[None, :] > 0)))


def test_figure1_caption_names_every_parameter(fig1):
    c = fig1.caption
    for s in ("Figure 1", "K 20", "r 0.05", "σ 0.3", "q 0", "1.5", "0.75", "0.25",
              "chosen", "footnote 4", "line A", "line B", "as printed", "our addition", "BS-20",
              "3.590101", "2.418142", "1.316617", "1.4451", "0.7361", "0.2484", "4001"):
        assert s in c, (s, c)


def test_figure1_labels_units_and_immutability(fig1):
    _check_labels_units_frozen(fig1, mixed=False)
    assert fig1.measure == "Q"
    for name in ("K", "r", "sigma", "q"):
        assert type(getattr(fig1, name)) is float, name
    assert fig1.q == 0.0
    assert fig1.diagnostics["model_id"] == "black_scholes"
    assert "BS-11" in fig1.diagnostics["maturity_ordering"]
    assert len(fig1.curve_labels) == 3 and all(isinstance(x, str) for x in fig1.curve_labels)
    assert isinstance(fig1.series_labels, MappingProxyType)
    assert "our addition" in fig1.series_labels["tighter_bound"]
    assert "as printed" in fig1.series_labels["line_B"]


def test_figure1_negative_rate_is_flagged_not_refused():
    """r < 0 is a valid input; the maturity-ordering statement is not guaranteed (ERRATA BS-11)."""
    d = VB.bs73_figure1_data(r=-0.02, S=np.array([10.0, 20.0, 30.0]))
    assert "not guaranteed" in d.diagnostics["maturity_ordering"]
    assert "not guaranteed" in d.caption
    for j, T in enumerate(MATURITIES):
        expect = np.array([O.bs(s, K, T, -0.02, SIGMA) for s in (10.0, 20.0, 30.0)])
        assert_close(d.call[j], expect, rtol=1e-12)


def test_figure1_custom_parameters_follow_the_oracle():
    d = VB.bs73_figure1_data(K=50.0, r=0.01, sigma=0.45, maturities=(2.0, 0.5), S=[0.0, 25.0, 50.0, 80.0])
    assert d.call.shape == (2, 4)
    for j, T in enumerate((2.0, 0.5)):
        expect = np.array([O.bs(s, 50.0, T, 0.01, 0.45) for s in (0.0, 25.0, 50.0, 80.0)])
        assert_close(d.call[j], expect, rtol=1e-12, atol=1e-15)
    assert_close(d.time_value_at_K, np.array([O.bs(50.0, 50.0, T, 0.01, 0.45) for T in (2.0, 0.5)]),
                 rtol=1e-12)
    assert "K 50" in d.caption and "σ 0.45" in d.caption and "r 0.01" in d.caption


def test_figure1_is_deterministic(fig1):
    d = VB.bs73_figure1_data()
    assert_close(d.call, fig1.call, rtol=1e-15, atol=0.0)
    assert d.caption == fig1.caption


@pytest.mark.parametrize("kwargs, name", [
    ({"K": 0.0}, "K"), ({"K": -1.0}, "K"), ({"K": math.nan}, "K"), ({"K": math.inf}, "K"),
    ({"K": True}, "K"), ({"K": "20"}, "K"), ({"K": [20.0, 30.0]}, "K"),
    ({"r": math.nan}, "r"), ({"r": -math.inf}, "r"),
    ({"sigma": 0.0}, "sigma"), ({"sigma": -0.3}, "sigma"), ({"sigma": math.nan}, "sigma"),
    ({"maturities": ()}, "maturities"), ({"maturities": (0.25, 0.75)}, "maturities"),
    ({"maturities": (1.0, 1.0)}, "maturities"), ({"maturities": (1.0, 0.0)}, "maturities"),
    ({"maturities": (1.0, -0.5)}, "maturities"), ({"maturities": (1.0, math.nan)}, "maturities"),
    ({"maturities": ((1.0, 0.5),)}, "maturities"), ({"maturities": "1.5"}, "maturities"),
    ({"maturities": (True, 0.5)}, "maturities"),
    ({"S": [-1.0, 10.0]}, "S"), ({"S": [10.0, 5.0]}, "S"), ({"S": [10.0, 10.0]}, "S"),
    ({"S": [10.0, math.nan]}, "S"), ({"S": [10.0, math.inf]}, "S"), ({"S": []}, "S"),
    ({"S": [[10.0, 20.0]]}, "S"), ({"S": "10"}, "S"), ({"S": [True, 2.0]}, "S"),
])
def test_figure1_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VB.bs73_figure1_data(**kwargs)


def test_figure1_scalar_S_is_one_point():
    d = VB.bs73_figure1_data(S=20.0)
    assert d.S.shape == (1,) and d.call.shape == (3, 1)
    assert_close(d.call[:, 0], d.time_value_at_K, rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# hedging illustration (C8)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_illustration_chosen_parameters_match_the_goldens(illus, oracle_illus):
    """Replication, approximate ([R-approx]; ERRATA BS-24): σ chosen so that Δ = ½ at S 15, K 20
    (r 5%, T 1); C, Γ, equity S − 2C pinned to the chosen-parameter values, never $5 / $4.25."""
    assert_close(illus.sigma, HEDGE["sigma"], rtol=1e-10)
    assert_close(illus.sigma, oracle_illus["sigma"], rtol=1e-14)
    assert_close(illus.call, HEDGE["C"], rtol=1e-10)
    assert_close(illus.call, oracle_illus["C"], rtol=1e-13)
    assert_close(illus.gamma, HEDGE["gamma"], rtol=1e-10)
    assert_close(illus.gamma, oracle_illus["gamma"], rtol=1e-13)
    assert_close(illus.equity, HEDGE["equity"], rtol=1e-10)
    assert_close(illus.delta, 0.5, rtol=1e-14)
    assert_close(illus.hedge_ratio, 2.0, rtol=1e-14)
    # printed digits (documentation, S15)
    assert f"{illus.sigma:.10f}" == "0.6894665655"
    assert (f"{illus.call:.6f}", f"{illus.gamma:.6f}", f"{illus.equity:.6f}") == (
        "2.833937", "0.038575", "9.332126")


@pytest.mark.replication
def test_illustration_instantaneous_moves(illus, oracle_illus):
    """Replication, approximate: P&L(dS) = dS − 2[C(S + dS) − C(S)] for dS +5/−5/+1/−1, its gamma
    term −(1/(2Δ))Γ dS² and the third-order remainder (ERRATA BS-16)."""
    moves = (5.0, -5.0, 1.0, -1.0)
    assert_close(illus.moves, np.array(moves), rtol=1e-15)
    inst = np.array([oracle_illus["instantaneous"][m] for m in moves])
    rem = np.array([oracle_illus["remainder"][m] for m in moves])
    gam = np.array([oracle_illus["gamma_term"][m] for m in moves])
    assert_close(illus.instantaneous_pnl, inst, rtol=1e-10)
    assert_close(illus.instantaneous_pnl, np.array([HEDGE["instantaneous"][m] for m in moves]), rtol=1e-10)
    assert_close(illus.gamma_term, gam, rtol=1e-12)
    assert_close(illus.remainder, rem, rtol=1e-9)
    assert_close(illus.remainder, np.array([HEDGE["remainder"][m] for m in moves]), rtol=1e-9)
    # printed digits: −0.859247 / −1.065182 / −0.037717 / −0.039429; gamma −0.964374, −0.038575
    assert [f"{x:.6f}" for x in illus.instantaneous_pnl] == ["-0.859247", "-1.065182", "-0.037717", "-0.039429"]
    assert [f"{x:.6f}" for x in illus.gamma_term] == ["-0.964374", "-0.964374", "-0.038575", "-0.038575"]
    assert [f"{x:+.6f}" for x in illus.remainder] == ["+0.105127", "-0.100807", "+0.000858", "-0.000854"]
    # the loss is direction-independent to leading order (both changes < 0)
    assert np.all(illus.instantaneous_pnl < 0.0)
    assert_close(illus.instantaneous_pnl, illus.gamma_term + illus.remainder, rtol=1e-15, atol=1e-15)


def test_illustration_asymmetry_is_third_order(illus):
    """|up − down| / |up + down| < 0.05 at ±1 (0.0222) and < 0.2 at ±5 (0.1070)."""
    assert_close(illus.pair_magnitudes, np.array([5.0, 1.0]), rtol=1e-15)
    inst = dict(zip(illus.moves.tolist(), illus.instantaneous_pnl.tolist()))
    expect = [abs(inst[m] - inst[-m]) / abs(inst[m] + inst[-m]) for m in (5.0, 1.0)]
    assert_close(illus.asymmetry_ratio, np.array(expect), rtol=1e-14)
    r5, r1 = illus.asymmetry_ratio
    assert r1 < 0.05 and r5 < 0.2
    assert (f"{r5:.4f}", f"{r1:.4f}") == ("0.1070", "0.0222")
    assert r1 < r5                                      # shrinks with the move (third order)


@pytest.mark.replication
def test_illustration_one_sd_moves(illus, oracle_illus):
    """Replication, approximate (contract §10 normative definition): pnl± = ±σS√dt −
    2[C(S ± σS√dt, T − dt) − C(S, T)] − (S − 2C)(e^{r dt} − 1); mean = (pnl₊ + pnl₋)/2."""
    dts = (1 / 12, 1 / 52, 1 / 252, 1 / 2520)
    assert_close(illus.dts, np.array(dts), rtol=1e-15)
    up = np.array([oracle_illus["one_sd"][dt]["up"] for dt in dts])
    down = np.array([oracle_illus["one_sd"][dt]["down"] for dt in dts])
    mean = np.array([oracle_illus["one_sd"][dt]["mean"] for dt in dts])
    assert_close(illus.one_sd_up, up, rtol=1e-10)
    assert_close(illus.one_sd_down, down, rtol=1e-10)
    assert_close(illus.one_sd_mean, mean, rtol=1e-8, atol=1e-16)
    gold_up = np.array([HEDGE["one_sd"][dt][0] for dt in dts])
    gold_down = np.array([HEDGE["one_sd"][dt][1] for dt in dts])
    assert_close(illus.one_sd_up, gold_up, rtol=1e-10)
    assert_close(illus.one_sd_down, gold_down, rtol=1e-10)
    assert_close(illus.one_sd_move, illus.sigma * 15.0 * np.sqrt(np.array(dts)), rtol=1e-15)
    # printed digits (documentation): dt 1/12 +1.014e-1 / −1.158e-1 / −7.21e-3 … 1/2520 −1.63e-7
    assert [f"{x:.3e}" for x in illus.one_sd_up] == ["1.014e-01", "1.140e-02", "1.083e-03", "3.455e-05"]
    assert [f"{x:.3e}" for x in illus.one_sd_down] == ["-1.158e-01", "-1.217e-02", "-1.115e-03", "-3.488e-05"]
    assert [f"{x:.2e}" for x in illus.one_sd_mean] == ["-7.21e-03", "-3.84e-04", "-1.63e-05", "-1.63e-07"]


def test_illustration_mean_shrinks_relative_to_the_legs(illus):
    """|mean| / max|leg| decreases as dt → 0 (0.062, 0.032, 0.015, 0.0047): riskless in the limit."""
    ratio = np.abs(illus.one_sd_mean) / np.maximum(np.abs(illus.one_sd_up), np.abs(illus.one_sd_down))
    assert_close(illus.mean_to_max_leg, ratio, rtol=1e-14)
    assert np.all(np.diff(illus.mean_to_max_leg) < 0.0)
    assert [f"{x:.2g}" for x in illus.mean_to_max_leg] == ["0.062", "0.032", "0.015", "0.0047"]


def test_illustration_caption_and_labels(illus):
    _check_labels_units_frozen(illus, mixed=False)
    assert illus.measure == "Q"
    c = illus.caption
    for s in ("S 15", "K 20", "r 0.05", "T 1", "σ 0.6894665655", "Δ = ½", "short 2 calls", "chosen",
              "footnote 4", "BS-24", "BS-16", "9.3321", "1/12", "1/2520"):
        assert s in c, (s, c)
    assert "$5" not in c and "4.25" not in c, "the paper's dollar figures are not targets (BS-24)"
    for name in ("S", "K", "r", "T", "sigma", "call", "delta", "gamma", "hedge_ratio", "equity"):
        assert type(getattr(illus, name)) is float, name
    assert illus.diagnostics["model_id"] == "black_scholes"


def test_illustration_custom_parameters_follow_the_oracle():
    kw = dict(S=40.0, K=50.0, r=0.03, T=0.5, moves=(2.0, -2.0, 0.5), dts=(0.1, 0.01))
    d = VB.bs73_hedging_illustration(**kw)
    o = O.bs73_illustration(**kw)
    assert_close(d.sigma, o["sigma"], rtol=1e-14)
    assert_close(d.instantaneous_pnl, np.array([o["instantaneous"][m] for m in kw["moves"]]), rtol=1e-10)
    assert_close(d.one_sd_up, np.array([o["one_sd"][dt]["up"] for dt in kw["dts"]]), rtol=1e-10)
    assert_close(d.one_sd_down, np.array([o["one_sd"][dt]["down"] for dt in kw["dts"]]), rtol=1e-10)
    assert_close(d.pair_magnitudes, np.array([2.0]), rtol=1e-15)   # 0.5 has no partner
    assert d.asymmetry_ratio.shape == (1,)


@pytest.mark.parametrize("kwargs, name", [
    ({"S": 25.0}, "S"),                 # forward ITM: no σ gives Δ = ½
    ({"S": 20.0 * math.exp(-0.05)}, "S"),   # forward at the money: σ = 0
    ({"S": 0.0}, "S"), ({"S": math.nan}, "S"), ({"K": -20.0}, "K"), ({"K": math.inf}, "K"),
    ({"r": math.nan}, "r"), ({"T": 0.0}, "T"), ({"T": -1.0}, "T"), ({"T": True}, "T"),
    ({"moves": ()}, "moves"), ({"moves": (5.0, -15.0)}, "moves"), ({"moves": (5.0, math.nan)}, "moves"),
    ({"moves": ((5.0, -5.0),)}, "moves"), ({"moves": "5"}, "moves"),
    ({"dts": ()}, "dts"), ({"dts": (0.0,)}, "dts"), ({"dts": (1.0,)}, "dts"), ({"dts": (2.0,)}, "dts"),
    ({"dts": (-0.1,)}, "dts"), ({"dts": (math.nan,)}, "dts"),
])
def test_illustration_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VB.bs73_hedging_illustration(**kwargs)


# --------------------------------------------------------------------------------------------- #
# the text table
# --------------------------------------------------------------------------------------------- #
_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")


def _row_numbers(table: str, tag: str) -> list[float]:
    lines = [ln for ln in table.splitlines() if ln.strip().startswith(tag)]
    assert len(lines) == 1, (tag, lines)
    return [float(x) for x in _NUM.findall(lines[0][len(lines[0].split(tag, 1)[0]) + len(tag):])]


def test_hedging_table_prints_the_oracle_numbers(illus, oracle_illus):
    t = VB.format_bs73_hedging_table(illus)
    assert isinstance(t, str) and t.endswith("\n") is False
    for s in ("chosen", "BS-24", "BS-16", "short 2 calls", "Δ = ½"):
        assert s in t, s
    # header: σ, C, Γ, equity at 10 significant digits
    for x in (oracle_illus["sigma"], oracle_illus["C"], oracle_illus["gamma"], oracle_illus["equity"]):
        assert f"{x:.10g}" in t, x
    # instantaneous rows: "dS +5" -> P&L, gamma term, remainder
    for m in (5.0, -5.0, 1.0, -1.0):
        vals = _row_numbers(t, f"dS {m:+g} ")
        assert_close(np.array(vals), np.array([oracle_illus["instantaneous"][m], oracle_illus["gamma_term"][m],
                                               oracle_illus["remainder"][m]]), rtol=1e-8)
    # one-sd rows: "dt 1/12" -> 1-sd move, up, down, mean, |mean|/max|leg|
    for dt, tag in ((1 / 12, "1/12"), (1 / 52, "1/52"), (1 / 252, "1/252"), (1 / 2520, "1/2520")):
        o = oracle_illus["one_sd"][dt]
        vals = _row_numbers(t, f"dt {tag} ")
        ratio = abs(o["mean"]) / max(abs(o["up"]), abs(o["down"]))
        assert_close(np.array(vals), np.array([oracle_illus["sigma"] * 15.0 * math.sqrt(dt), o["up"], o["down"],
                                               o["mean"], ratio]), rtol=1e-8)
    # asymmetry rows
    for m in (5.0, 1.0):
        vals = _row_numbers(t, f"|dS| {m:g} ")
        up, down = oracle_illus["instantaneous"][m], oracle_illus["instantaneous"][-m]
        assert_close(vals[-1], abs(up - down) / abs(up + down), rtol=1e-8)


@pytest.mark.parametrize("bad", [None, {"sigma": 0.69}, "table", 1.0])
def test_hedging_table_refuses_other_types(bad):
    with pytest.raises(ValueError, match=r"\billustration\b"):
        VB.format_bs73_hedging_table(bad)


# --------------------------------------------------------------------------------------------- #
# Part B. Discrete-hedge convergence study (BS.C18 via dlab.varswaps.hedge_error_study)
# --------------------------------------------------------------------------------------------- #
REDUCED = {"n_paths": 2000, "n_rebalances": (16, 32, 64), "mus": (0.0,)}


@pytest.fixture(scope="module")
def conv():
    """Contract §10 non-slow reduced arguments: 2,000 paths, n (16, 32, 64), one μ."""
    return VB.bs73_hedging_convergence_data(**REDUCED)


def test_convergence_slope_is_one_half(conv):
    """Verified claim M8 / BS.C18 (i): the sd of the hedged P&L falls like √Δt: slope 0.5 ± 0.1
    per μ; the sd decreases with n (BS-07 (ii)); MC values are not pinned."""
    assert conv.slope.shape == (1,)
    assert abs(conv.slope[0] - 0.5) <= 0.1
    assert np.all(np.diff(conv.sd[0]) < 0.0)
    assert_close(conv.slope[0], loglog_slope(conv.dt, conv.sd[0]), rtol=1e-12)
    assert_close(conv.dt, 0.25 / np.array([16.0, 32.0, 64.0]), rtol=1e-15)


def test_convergence_derman_kamal_equals_the_oracle(conv):
    """[H] Derman-Kamal √(π/4)·σ·vega_BS/√n from the oracle's own (present-value) vega, carried to
    the sd's basis, future value at T: × e^{rT} (rtol 1e-12; review R2-VS-04 cross-area: the PV
    reference beside the FV sd was a 0.5% basis gap at r 2%, T .25). The PV values stay in
    diagnostics["derman_kamal_pv"]."""
    grow = math.exp(0.02 * 0.25)
    for b, n in enumerate(conv.n_rebalances):
        pv = O.derman_kamal(100.0, 100.0, 0.25, 0.02, 0.0, 0.2, int(n))
        assert_close(conv.derman_kamal[b], pv * grow, rtol=1e-12)
        assert_close(conv.diagnostics["derman_kamal_pv"][b], pv, rtol=1e-12)
    assert "future value at T" in conv.units["derman_kamal"]
    assert "e^{rT}" in conv.caption or "e^(rT)" in conv.caption


def test_wiring_convergence_data_is_hedge_error_study(conv):
    """Wiring test: every statistic is ``hedge_error_study``'s (short call N = −1, FV, nested,
    q 0, σ_real = σ_implied) for the same seed."""
    from dlab.varswaps.hedging_sim import hedge_error_study
    st = hedge_error_study(100.0, 100.0, 0.25, 0.02, 0.0, 0.2, mus=(0.0,), sigma_real=0.2,
                           n_rebalances=(16, 32, 64), n_paths=2000, N=-1.0, nested=True, seed=0)
    for name in ("mean", "stderr_mean", "sd", "stderr_sd", "slope"):
        assert_close(getattr(conv, name), getattr(st, name), rtol=1e-15, atol=1e-300)
    assert_close(conv.derman_kamal, st.diagnostics["derman_kamal_on_sd_basis"], rtol=1e-15)
    assert_close(conv.diagnostics["derman_kamal_pv"], st.derman_kamal, rtol=1e-15)
    assert conv.diagnostics["crn"] is True and conv.diagnostics["seed"] == 0


def test_convergence_e_q_pnl_is_zero_at_mu_equal_r():
    """Contract C7 invariant: E^Q[P&L] = 0 at μ = r (q 0, σ_real = σ_implied, no costs) within
    Bonferroni bands over the n cells (ERRATA BS-07 clarification); no μ-invariance is asserted."""
    d = VB.bs73_hedging_convergence_data(mus=(0.02,), n_rebalances=(8, 32), n_paths=20_000,
                                         seed=11)
    assert_mc_within(d.mean[0], d.stderr_mean[0], np.zeros(2), n_tests=2,
                     label="BS-73 E^Q[P&L] at mu = r")


def test_convergence_labels_units_and_caption(conv):
    _check_labels_units_frozen(conv, mixed=False)
    assert conv.measure == "P" and conv.diagnostics["greeks_measure"] == "Q"
    assert conv.n_rebalances.dtype == np.int64 and type(conv.n_paths) is int
    assert_close(conv.N, -1.0, rtol=1e-15)
    assert "transaction_costs_zero" in conv.diagnostics["flags"]
    c = conv.caption
    for s in ("BS.C18", "N = −1", "σ 0.2", "T 0.25 y", "r 0.02", "S 100", "K 100", "chosen",
              "μ ∈ {0}", "2,000 paths", "BS-07", "√Δt", "Derman-Kamal", "seed 0"):
        assert s in c, (s, c)


def test_convergence_seed_replays_r3():
    kw = {"n_paths": 40, "n_rebalances": (4, 8), "mus": (0.1,)}
    a = VB.bs73_hedging_convergence_data(seed=None, **kw)
    s = a.diagnostics["seed"]
    assert a.diagnostics["seed_drawn"] is True and isinstance(s, int)
    b = VB.bs73_hedging_convergence_data(seed=s, **kw)
    assert_close(b.sd, a.sd, rtol=1e-15)
    assert_close(b.mean, a.mean, rtol=1e-15)


@pytest.mark.parametrize("kwargs, name", [
    ({"S": 0.0}, "S"), ({"K": math.nan}, "K"), ({"T": -1.0}, "T"), ({"r": math.inf}, "r"),
    ({"sigma": 0.0}, "sigma"), ({"mus": ()}, "mus"), ({"mus": (math.nan,)}, "mus"),
    ({"n_rebalances": (4, 4)}, "n_rebalances"), ({"n_rebalances": (4.0, 8)}, "n_rebalances"),
    ({"n_rebalances": (3, 8)}, "n_rebalances"),        # nested paths: 3 does not divide 8
    ({"n_paths": 1}, "n_paths"), ({"n_paths": 10.5}, "n_paths"), ({"seed": -3}, "seed"),
])
def test_convergence_invalid_inputs_raise_naming_the_argument(kwargs, name):
    base = {"n_paths": 10, "n_rebalances": (4, 8), "mus": (0.0,)}
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VB.bs73_hedging_convergence_data(**{**base, **kwargs})


@pytest.mark.slow
def test_convergence_defaults_slopes_per_mu():
    """The notebook defaults (3 μ × 20,000 nested paths × n 8 … 512; ≈ 45 s): slope 0.5 ± 0.1 for
    every μ (contract §10; documentation only: std(512) ≈ .1540 / .1423 / .1448)."""
    d = VB.bs73_hedging_convergence_data()
    assert d.sd.shape == (3, 7)
    assert np.all(np.abs(d.slope - 0.5) <= 0.1)
    assert np.all(np.diff(d.sd, axis=1) < 0.0)
    for a in (0, 2):                                    # μ = ±0.3: the mean → 0 (BS-07 (ii))
        assert abs(d.mean[a, -1]) < abs(d.mean[a, 0])


# --------------------------------------------------------------------------------------------- #
# import rules and export names (contract §10, §0.1 D2)
# --------------------------------------------------------------------------------------------- #
def test_module_exports():
    assert set(VB.__all__) >= {"Bs73Figure1Data", "bs73_figure1_data", "Bs73HedgingIllustration",
                               "bs73_hedging_illustration", "format_bs73_hedging_table"}
    for name in VB.__all__:
        assert hasattr(VB, name), name
        assert name.lower().startswith(("bs73", "plot_bs73", "format_bs73")), name


def test_importing_the_module_loads_no_matplotlib():
    code = textwrap.dedent("""
        import sys
        import dlab.viz.bs1973
        bad = sorted(m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas"))
        print(bad)
        assert not bad, bad
    """)
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         env={**__import__("os").environ, "PYTHONPATH": str(SRC_ROOT)})
    assert out.returncode == 0, out.stdout + out.stderr


def test_module_level_imports_exclude_optional_packages():
    tree = ast.parse(MODULE_PATH.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            for n in names:
                assert n.split(".")[0] not in ("matplotlib", "pandas"), n


def _all_names(path: pathlib.Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
            return [ast.literal_eval(e) for e in node.value.elts]
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            return [ast.literal_eval(e) for e in node.value.elts]
    return []


def test_viz_export_names_are_unique_across_modules():
    """Contract §10: export names are unique across the public dlab.viz modules (prefixes vs_,
    me73_, bs73_). The private ``_style`` module is skipped: ``attribution`` re-exports its
    ``COMPONENT_COLORS`` object on purpose (Phase 3 contract §11)."""
    seen: dict[str, str] = {}
    dupes = []
    for p in sorted(MODULE_PATH.parent.glob("*.py")):
        if p.name.startswith("_"):
            continue
        for name in _all_names(p):
            if name in seen:
                dupes.append(f"{name}: {seen[name]} and {p.name}")
            seen[name] = p.name
    assert not dupes, dupes
    assert "bs73_figure1_data" in seen
