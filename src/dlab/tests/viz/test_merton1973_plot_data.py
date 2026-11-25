"""Plot-data tests for ``dlab.viz.merton1973`` (Phase 5 contract §10; catalog ME.C20).

Pure numpy; always runs (the numpy-1.26 venv has no matplotlib and runs these too).

Wave 1 (builder B9, part A) covers Figure 1 (``me73_figure1_data``): the rational warrant price
F(S, τ; E) of Eq. 21 (the Black-Scholes European call, q = 0) for τ 0.25, 1, 5 over S ∈ [0, 250]
(E 100, r 5%, σ 30%; chosen, the paper's figure is schematic), the τ = 0 payoff, the τ = ∞ line S
(Theorem 3), the floors max(S − E P(τ), 0) and max(S − E, 0) and the cap S. Asserted: values vs
the oracle, bounds floors ≤ F ≤ S, convexity (second differences ≥ −1e-12 · max F), maturity
ordering, S = 0, the caption, labels (§0.5: "Q"), units, immutability, input validation, the
import rule and the export-name prefix.

Part B (gate G9) covers Figures 2-4:
- F2 (Eq. 46, E 100, r 5%, σ 30%, d 3 on (0, 400]): GV-ME-07 values (2e-12 relative), the whole
  curve vs the oracle's gammaincc form, W(400) − 340 = 3.4787238586 (rtol 1e-10), W(0⁺) → 0,
  convexity, max(S − d/r, 0) ≤ W ≤ S, the Eq. 13 gate.
- F3 (Eq. 52 + CRR τ 1, 10 at reduced steps): C* 52.6315789474 (rtol 1e-10), slope −1 at C*,
  the finite curves and the §7.4 boundary markers vs the oracle CRR (rtol 1e-10 / 1e-12),
  S*(τ 10) < S*(τ 1) by more than one node spacing, same-parity monotonicity, the caption says
  "engine-dependent".
- F4 (Eq. 57, b 0.7 on [70, 400]): f(100) 52.903921017204 (rtol 1e-12), f(bE) = 0, concavity
  (perpetual only, ERRATA ME-04), max(S − E, 0) ≤ f < S, GV-ME-13 at b 0.5 / 0.9.

Goldens come from ``dlab.tests._p5_oracle`` (its own BSM on ``scipy.special.ndtr``, Eq. 46 / 52 /
57 and CRR with boundary capture) and its Appendix A constants GV-ME-05, GV-ME-07-09, GV-ME-10-13;
never from the library code the module under test calls (wiring tests say so).

Sources: Phase 5 interface contract §10 (ME F1-F4 rows), §6.2-§6.4, §7.4, §0.5, §12.4;
SPEC_MERTON_1973 §4 Figures 1-4; specs/COMPONENT_CATALOG.md ME.C20; ERRATA ME-01, ME-04, ME-12,
ME-17 (Theorem 3 needs q = 0), ME-19, ME-25, BS-11, BS-21.
"""
from __future__ import annotations

import ast
import dataclasses
import math
import pathlib
import subprocess
import sys
import textwrap
from types import MappingProxyType

import numpy as np
import pytest

import dlab.viz.merton1973 as VM
from dlab.core.result import validate_measure
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

MODULE_PATH = pathlib.Path(VM.__file__).resolve()
SRC_ROOT = MODULE_PATH.parents[2]
E, R, SIGMA, TAUS = 100.0, 0.05, 0.30, (0.25, 1.0, 5.0)


@pytest.fixture(scope="module")
def f1():
    return VM.me73_figure1_data()


def _is_numeric(v) -> bool:
    if isinstance(v, (bool, int, float, np.number)):
        return True
    if isinstance(v, np.ndarray):
        return v.dtype.kind in "biuf"
    if isinstance(v, (MappingProxyType, dict)):
        return any(_is_numeric(x) for x in v.values())
    return False


def _check_labels_units_frozen(obj) -> None:
    params = type(obj).__dataclass_params__
    assert params.frozen and not params.eq, "plot data must be frozen with eq=False (§0.5)"
    assert all(f.kw_only for f in dataclasses.fields(obj))
    assert not hasattr(obj, "measures"), "a single-label object carries measure only"
    validate_measure(obj.measure)
    assert isinstance(obj.units, MappingProxyType)
    for f in dataclasses.fields(obj):
        v = getattr(obj, f.name)
        if f.name not in ("units", "diagnostics") and _is_numeric(v):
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


# --------------------------------------------------------------------------------------------- #
# Figure 1
# --------------------------------------------------------------------------------------------- #
def test_figure1_default_grid_and_values_match_the_oracle(f1):
    """Eq. 21 (BS call, q = 0) at E 100, r 5%, σ 30%, τ .25 / 1 / 5 on S ∈ [0, 250] = [0, 2.5E]."""
    assert f1.S[0] == 0.0 and f1.S[-1] == pytest.approx(2.5 * E, rel=1e-15)
    assert f1.S.ndim == 1 and f1.S.size >= 501 and np.all(np.diff(f1.S) > 0.0)
    assert_close(f1.taus, np.array(TAUS), rtol=1e-15)
    assert f1.warrant.shape == (3, f1.S.size)
    idx = np.linspace(0, f1.S.size - 1, 51).astype(int)
    for j, tau in enumerate(TAUS):
        expect = np.array([O.bs(s, E, tau, R, SIGMA) for s in f1.S[idx]])
        assert_close(f1.warrant[j, idx], expect, rtol=1e-12, atol=1e-13, label=f"tau {tau}")
    assert_close(f1.warrant[:, 0], np.zeros(3), atol=1e-300)            # S = 0: F = 0


def test_figure1_bounding_lines(f1):
    """τ = 0: max(S − E, 0); τ = ∞: S (Theorem 3, q = 0); floors max(S − E P(τ), 0), P = e^{−rτ}."""
    assert_close(f1.payoff, np.maximum(f1.S - E, 0.0), rtol=1e-15)
    assert_close(f1.perpetual, f1.S, rtol=1e-15)
    P = np.exp(-R * np.array(TAUS))
    assert_close(f1.discount_factors, P, rtol=1e-15)
    for j in range(3):
        assert_close(f1.floors[j], np.maximum(f1.S - E * P[j], 0.0), rtol=1e-15, atol=1e-13)


@pytest.mark.replication
def test_figure1_bounds_convexity_and_maturity_ordering(f1):
    """Replication, approximate (qualitative; the figure is schematic): floors ≤ F ≤ S (B1-B3, B7),
    convexity in S, F increasing in τ (B4) between the τ = 0 payoff and the τ = ∞ line S."""
    W, S = f1.warrant, f1.S
    tol = 1e-12 * E
    assert np.all(W >= f1.floors - tol)
    assert np.all(f1.floors >= f1.payoff[None, :])
    assert np.all(W <= S[None, :] + tol)
    assert np.all(W[:, 1:] < S[None, 1:])                    # strictly below the cap for S > 0
    for j in range(3):
        d2 = W[j, 2:] - 2.0 * W[j, 1:-1] + W[j, :-2]
        assert np.min(d2) >= -1e-12 * np.max(W[j])
    assert np.all(W[0] >= f1.payoff - tol)
    assert np.all(W[1] >= W[0]) and np.all(W[2] >= W[1])
    live = W[0] > 1e-12 * E
    assert live.sum() > 0.5 * S.size
    assert np.all(W[1, live] > W[0, live]) and np.all(W[2, live] > W[1, live])
    assert "q = 0 ≤ r" in f1.diagnostics["maturity_ordering"]


def test_figure1_caption_names_every_parameter(f1):
    c = f1.caption
    for s in ("Merton (1973) Figure 1", "Eq. 21", "E 100", "r 0.05", "σ 0.3", "q 0", "0.25", "1", "5",
              "chosen", "schematic", "Theorem 3", "max(S − E P(τ), 0)", "max(S − E, 0)", "[0, 250]",
              "0.9876", "0.9512", "0.7788"):
        assert s in c, (s, c)


def test_figure1_labels_units_and_immutability(f1):
    _check_labels_units_frozen(f1)
    assert f1.measure == "Q"
    for name in ("K", "r", "sigma", "q"):
        assert type(getattr(f1, name)) is float, name
    assert f1.K == E and f1.q == 0.0
    assert f1.diagnostics["model_id"] == "black_scholes"
    assert len(f1.curve_labels) == 3
    assert set(f1.series_labels) >= {"payoff", "perpetual", "floors", "cap"}


def test_figure1_custom_parameters_and_scalar_grid():
    d = VM.me73_figure1_data(K=50.0, r=0.02, sigma=0.4, taus=(0.5, 2.0), S=[0.0, 30.0, 50.0, 90.0])
    for j, tau in enumerate((0.5, 2.0)):
        expect = np.array([O.bs(s, 50.0, tau, 0.02, 0.4) for s in (0.0, 30.0, 50.0, 90.0)])
        assert_close(d.warrant[j], expect, rtol=1e-12, atol=1e-15)
    assert "E 50" in d.caption and "σ 0.4" in d.caption
    one = VM.me73_figure1_data(S=100.0)
    assert one.S.shape == (1,) and one.warrant.shape == (3, 1)


def test_figure1_negative_rate_is_flagged_not_refused():
    d = VM.me73_figure1_data(r=-0.01, S=[50.0, 100.0, 150.0])
    assert "not guaranteed" in d.diagnostics["maturity_ordering"] and "not guaranteed" in d.caption
    for j, tau in enumerate(TAUS):
        expect = np.array([O.bs(s, E, tau, -0.01, SIGMA) for s in (50.0, 100.0, 150.0)])
        assert_close(d.warrant[j], expect, rtol=1e-12)


def test_figure1_is_deterministic(f1):
    d = VM.me73_figure1_data()
    assert_close(d.warrant, f1.warrant, rtol=1e-15)
    assert d.caption == f1.caption


@pytest.mark.parametrize("kwargs, name", [
    ({"K": 0.0}, "K"), ({"K": math.nan}, "K"), ({"K": math.inf}, "K"), ({"K": True}, "K"),
    ({"r": math.nan}, "r"), ({"sigma": 0.0}, "sigma"), ({"sigma": -0.1}, "sigma"),
    ({"sigma": math.inf}, "sigma"),
    ({"taus": ()}, "taus"), ({"taus": (1.0, 0.25)}, "taus"), ({"taus": (1.0, 1.0)}, "taus"),
    ({"taus": (0.0, 1.0)}, "taus"), ({"taus": (math.nan,)}, "taus"), ({"taus": (math.inf,)}, "taus"),
    ({"taus": "1"}, "taus"), ({"taus": ((0.5, 1.0),)}, "taus"),
    ({"S": [-1.0, 10.0]}, "S"), ({"S": [10.0, 5.0]}, "S"), ({"S": [10.0, math.nan]}, "S"),
    ({"S": []}, "S"), ({"S": [[1.0, 2.0]]}, "S"), ({"S": [True, 2.0]}, "S"),
])
def test_figure1_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VM.me73_figure1_data(**kwargs)


# --------------------------------------------------------------------------------------------- #
# Part B. Figure 2: perpetual warrant with a constant dollar dividend (Eq. 46; GV-ME-07-09)
# --------------------------------------------------------------------------------------------- #
GV07 = O.GOLDENS["GV-ME-07-09"].values
GV05 = O.GOLDENS["GV-ME-05,05b"].values
GV13 = O.GOLDENS["GV-ME-10-13"].values
D_DIV = 3.0


@pytest.fixture(scope="module")
def f2():
    return VM.me73_figure2_data()


def test_figure2_values_match_gv_me_07(f2):
    """Eq. 46 at E 100, r 5%, σ 30%, d 3 on the default grid (0, 400] (S_k = 0.4k): the GV-ME-07
    values at S 20 / 50 / 60 / 100 / 200 / 400 (2e-12 relative) and the whole curve vs the
    oracle's gammaincc form (rtol 1e-12 where W > 1e-300)."""
    S = f2.S
    assert S.size == 1000
    assert_close(S, 0.4 * np.arange(1, 1001), rtol=1e-15)
    for s in (20.0, 50.0, 60.0, 100.0, 200.0, 400.0):
        i = int(np.argmin(np.abs(S - s)))
        assert_close(S[i], s, rtol=1e-15)
        assert_close(f2.warrant[i], GV07["W"][s], rtol=2e-12)
    ora = np.array([O.eq46_call(s, R, SIGMA, D_DIV) for s in S])
    big = ora > 1e-300
    assert_close(f2.warrant[big], ora[big], rtol=1e-12)


@pytest.mark.replication
def test_figure2_asymptote_convexity_and_bounds(f2):
    """Replication (exact): W(400) − 340 = 3.4787238586 (rtol 1e-10); W(0⁺) → 0; convex (second
    differences ≥ −1e-12·max W on the uniform grid); max(S − d/r, 0) ≤ W ≤ S."""
    assert_close(f2.asymptote_gap_at_max, GV07["W400_minus_340"], rtol=1e-10)
    assert_close(f2.warrant[-1] - (400.0 - 60.0), GV07["W400_minus_340"], rtol=1e-10)
    assert 0.0 <= f2.warrant[0] < 1e-60
    assert np.min(np.diff(f2.warrant, 2)) >= -1e-12 * float(np.max(f2.warrant))
    tol = 1e-12 * f2.S
    assert np.all(f2.warrant <= f2.S + tol)
    assert np.all(f2.warrant >= np.maximum(f2.S - 60.0, 0.0) - tol)
    assert_close(f2.d_over_r, 60.0, rtol=1e-15)
    assert_close(f2.line_S, f2.S, rtol=1e-15)
    assert_close(f2.asymptote, f2.S - 60.0, rtol=1e-15, atol=1e-13)
    assert_close(f2.exercise_line, f2.S - 100.0, rtol=1e-15, atol=1e-13)
    assert_close(f2.gamma_exponent, 2.0 * R / SIGMA**2, rtol=1e-15)


def test_wiring_figure2_uses_perpetual_call_constant_dividend(f2):
    from dlab.models import perpetuals
    lib = perpetuals.perpetual_call_constant_dividend(f2.S, 100.0, R, SIGMA, D_DIV)
    assert_close(f2.warrant, np.asarray(lib.price), rtol=1e-15, atol=1e-300)
    assert f2.diagnostics["model_id"] == lib.model_id


def test_figure2_labels_caption_and_custom_grid(f2):
    _check_labels_units_frozen(f2)
    assert f2.measure == "Q"
    for s in ("Figure 2", "Eq. 46", "E 100", "d 3", "r 0.05", "σ 0.3", "chosen", "ME-01",
              "d/r = 60", "E > d/r", "3.4787238586"):
        assert s in f2.caption, (s, f2.caption)
    d = VM.me73_figure2_data(S=[50.0, 100.0], d=1.0)
    assert_close(d.warrant, [O.eq46_call(50.0, R, SIGMA, 1.0), O.eq46_call(100.0, R, SIGMA, 1.0)],
                 rtol=1e-12)


def test_figure2_caption_states_the_plotted_domain_closed(f2):
    """Review R5-06: the first grid point 0.4 is plotted (S_k = 0.4k, k = 1 … 1000), so the
    caption's domain is the closed interval [0.4, 400], never the open-left (0.4, 400]; a caller
    grid is reported the same way."""
    assert_close(f2.S[[0, -1]], [0.4, 400.0], rtol=1e-15)
    assert "S ∈ [0.4, 400] (1000 points)" in f2.caption, f2.caption
    assert "(0.4, 400]" not in f2.caption
    d = VM.me73_figure2_data(S=[50.0, 100.0], d=1.0)
    assert "S ∈ [50, 100] (2 points)" in d.caption, d.caption


@pytest.mark.parametrize("kwargs, name", [
    ({"d": 6.0}, "d"),                           # E = d/r: no Eq. 46 (Eq. 13 gate)
    ({"d": 0.0}, "d"), ({"d": math.nan}, "d"), ({"r": 0.0}, "r"), ({"r": -0.01}, "r"),
    ({"sigma": 0.0}, "sigma"), ({"K": 0.0}, "K"),
    ({"S": [0.0, 10.0]}, "S"), ({"S": [10.0, 5.0]}, "S"), ({"S": [math.inf]}, "S"),
])
def test_figure2_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VM.me73_figure2_data(**kwargs)


# --------------------------------------------------------------------------------------------- #
# Part B. Figure 3: American put (Eq. 52 + engine-dependent CRR curves, boundary markers)
# --------------------------------------------------------------------------------------------- #
STEPS3 = 200
GRID3 = np.linspace(0.0, 250.0, 11)


@pytest.fixture(scope="module")
def f3():
    """Reduced settings for speed: CRR 200 steps on 11 spots (the default is 500 steps, 101)."""
    return VM.me73_figure3_data(steps=STEPS3, S=GRID3)


def test_figure3_perpetual_boundary_and_high_contact(f3):
    """GV-ME-05: C* = 52.6315789474 (rtol 1e-10); slope −1 at C* (the Eq. 52 delta at C*, rtol
    1e-10; the one-sided difference with h 1e-6 within 1e-5 of −1); the curve equals the oracle
    Eq. 52 (rtol 1e-12)."""
    assert_close(f3.C_star, GV05["C_star"], rtol=1e-10)
    assert_close(f3.gamma_exponent, GV05["gamma"], rtol=1e-15)
    assert_close(f3.perpetual_slope_at_boundary, -1.0, rtol=1e-10)
    assert abs(f3.perpetual_fd_slope + 1.0) <= 1e-5
    assert_close(f3.perpetual, [O.perpetual_put(s, 100.0, R, SIGMA) if s > 0 else 100.0
                                for s in f3.S], rtol=1e-12)
    assert_close(f3.intrinsic, np.maximum(100.0 - f3.S, 0.0), rtol=1e-15, atol=1e-13)


def test_figure3_finite_curves_equal_the_oracle_crr(f3):
    """Each finite-τ curve equals the oracle's own American CRR at the same steps (rtol 1e-10)."""
    for j, t in enumerate(f3.taus):
        ora = [O.crr(s, 100.0, float(t), R, SIGMA, 0.0, "put", american=True, n=STEPS3)
               if s > 0 else 100.0 for s in f3.S]
        assert_close(f3.finite[j], ora, rtol=1e-10, atol=1e-12)


@pytest.mark.replication
def test_figure3_boundary_markers(f3):
    """Replication (approximate, engine-dependent): the markers are the engine's §7.4
    ``boundary_at_valuation`` (equal to the oracle CRR's at the same step, rtol 1e-12); the
    boundary at τ 10 lies below the one at τ 1 by more than one node spacing, both above C*;
    value matching at the marker; the CRR delta at S* is −1 up to the node spacing."""
    for j, t in enumerate(f3.taus):
        _, curve = O.crr(100.0, 100.0, float(t), R, SIGMA, 0.0, "put", american=True, n=STEPS3,
                         boundary=True)
        bv = curve["boundary_at_valuation"]
        assert int(f3.boundary_step[j]) == bv["step"]
        assert_close(f3.boundary[j], bv["S_star"], rtol=1e-12)
        assert_close(f3.boundary_tau[j], bv["tau"], rtol=1e-12)
        assert_close(f3.boundary_tau_gap[j], bv["tau_gap"], rtol=1e-12, atol=1e-15)
        assert_close(f3.boundary_spacing[j], curve["node_spacing"][bv["step"]], rtol=1e-12)
        assert abs(f3.boundary_delta[j] + 1.0) < 0.05
    assert_close(f3.boundary_value, 100.0 - f3.boundary, rtol=1e-15)
    assert f3.boundary[1] + f3.boundary_spacing[1] < f3.boundary[0]
    assert np.all(f3.boundary > f3.C_star)
    assert f3.diagnostics["boundary_ordered"] is True


def test_figure3_boundary_curves_are_monotone_within_each_parity(f3):
    """Contract §7.4: raw CRR S*_i is monotone in τ only within a step parity; for the put the
    boundary falls (toward C*) as τ grows, i.e. S* is non-increasing in τ on even and on odd
    steps separately, with one node spacing of slack. The highest exercised node lies within one
    node spacing below the true boundary, which is above C*: S* + spacing > C* (at 200 steps
    over 10 years the spacing is ≈ 7)."""
    for curve in f3.diagnostics["boundary_curves"]:
        tau, s_star, sp = (np.asarray(curve[k]) for k in ("tau", "S_star", "node_spacing"))
        for parity in (0, 1):
            idx = np.arange(parity, tau.size, 2)
            ok = idx[np.isfinite(s_star[idx])]
            order = ok[np.argsort(tau[ok])]               # increasing τ
            assert np.all(np.diff(s_star[order]) <= sp[order][1:] + 1e-12)
            assert np.all(s_star[ok] + sp[ok] > f3.C_star)


def test_figure3_curve_ordering_and_bounds(f3):
    """intrinsic ≤ G(τ 1) ≤ G(τ 10) ≤ G(∞) (American puts increase with τ; the perpetual is the
    limit), up to rounding."""
    tol = 1e-10 * 100.0
    assert np.all(f3.finite[0] >= f3.intrinsic - tol)
    assert np.all(f3.finite[1] >= f3.finite[0] - tol)
    assert np.all(f3.perpetual >= f3.finite[1] - tol)


def test_figure3_caption_labels_and_defaults(f3):
    _check_labels_units_frozen(f3)
    assert f3.measure == "Q" and type(f3.steps) is int and f3.steps == STEPS3
    assert f3.boundary_step.dtype == np.int64
    c = f3.caption
    for s in ("Figure 3", "engine-dependent", "not replicable from closed forms",
              f"{STEPS3} steps", "dlab.models.binomial.price", "Eq. 52", "52.6315789474",
              "E 100", "r 0.05", "σ 0.3", "chosen", "τ 1, 10 y"):
        assert s in c, (s, c)
    assert "engine-dependent" in f3.diagnostics["replicability"]
    assert len(f3.curve_labels) == 2 and all(f"{STEPS3} steps" in s for s in f3.curve_labels)


@pytest.mark.parametrize("fake_s_star, ordered, above", [
    ((61.0, 70.0), False, True),      # S* rises with τ: the "not ordered" caption branch
    ((70.0, 40.0), True, False),      # ordered, but one marker below C* 52.63
    ((40.0, 70.0), False, False),     # both fallback branches at once
])
def test_figure3_unordered_and_low_marker_caption_branches(monkeypatch, fake_s_star, ordered,
                                                           above):
    """Review R5-02: the defensive caption / flag branches cannot be reached on a real CRR lattice
    (32 (τ, steps) settings probed, all ordered), so the marker reader is patched to plant S* per
    τ. ``diagnostics["boundary_ordered"]`` is the planted order and the caption takes the matching
    branch; the planted S* reach the data unchanged."""
    real = VM._boundary_marker
    planted = dict(zip((1.0, 10.0), fake_s_star))

    def fake(res, tau):
        m = dict(real(res, tau))
        m["S_star"] = planted[tau]
        return m

    monkeypatch.setattr(VM, "_boundary_marker", fake)
    d = VM.me73_figure3_data(steps=20, S=[50.0, 100.0])
    assert_close(d.boundary, fake_s_star, rtol=1e-15)
    assert d.diagnostics["boundary_ordered"] is ordered
    c = d.caption
    assert ("C(τ) falls toward C* as τ grows" in c) is ordered
    assert ("the boundary markers are not ordered in τ on this lattice" in c) is (not ordered)
    assert ("all markers above C*" in c) is above
    assert ("a marker at or below C*" in c) is (not above)


@pytest.mark.parametrize("kwargs, name", [
    ({"r": 0.0}, "r"), ({"sigma": 0.0}, "sigma"), ({"taus": (10.0, 1.0)}, "taus"),
    ({"taus": (0.0,)}, "taus"), ({"steps": 5}, "steps"), ({"steps": 200.0}, "steps"),
    ({"steps": True}, "steps"), ({"S": [-1.0, 10.0]}, "S"), ({"K": math.nan}, "K"),
])
def test_figure3_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VM.me73_figure3_data(**{"steps": 20, "S": [50.0, 100.0], **kwargs})


# --------------------------------------------------------------------------------------------- #
# Part B. Figure 4: perpetual down-and-out call (Eq. 57; GV-ME-13)
# --------------------------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def f4():
    return VM.me73_figure4_data()


@pytest.mark.replication
def test_figure4_values_concavity_and_bounds(f4):
    """Replication (exact): f(100) = 52.903921017204 (rtol 1e-12), f(bE) = 0, concave (divided-
    difference slopes non-increasing; ERRATA ME-04: perpetual only), max(S − E, 0) ≤ f < S, and
    the curve equals the oracle Eq. 57 (rtol 1e-12)."""
    assert_close(f4.value_at_K, GV13["eq57"][(0.7, 100.0)], rtol=1e-12)
    i = int(np.argmin(np.abs(f4.S - 100.0)))
    assert_close(f4.S[i], 100.0, rtol=1e-15)                # the default grid contains E
    assert_close(f4.down_and_out[i], GV13["eq57"][(0.7, 100.0)], rtol=1e-12)
    assert_close(f4.S[[0, -1]], [70.0, 400.0], rtol=1e-15)
    assert_close(f4.down_and_out[0], 0.0, atol=1e-12 * 100.0)
    slopes = np.diff(f4.down_and_out) / np.diff(f4.S)
    assert np.all(np.diff(slopes) <= 1e-9)
    tol = 1e-12 * f4.S
    assert np.all(f4.down_and_out >= np.maximum(f4.S - 100.0, 0.0) - tol)
    assert np.all(f4.down_and_out[1:] < f4.S[1:])
    ora = np.array([O.eq57_perpetual_doc(s, 100.0, R, SIGMA, 0.7) for s in f4.S])
    assert_close(f4.down_and_out, ora, rtol=1e-12, atol=1e-12)
    assert_close(f4.barrier, 70.0, rtol=1e-15)


def test_figure4_other_barrier_levels_match_gv_me_13():
    d = VM.me73_figure4_data(b=0.5, S=[80.0, 100.0, 150.0])
    assert_close(d.down_and_out, [GV13["eq57"][(0.5, s)] for s in (80.0, 100.0, 150.0)],
                 rtol=1e-12)
    d = VM.me73_figure4_data(b=0.9)
    assert_close(d.value_at_K, GV13["eq57"][(0.9, 100.0)], rtol=1e-12)


def test_figure4_labels_and_caption(f4):
    _check_labels_units_frozen(f4)
    assert f4.measure == "Q"
    for s in ("Figure 4", "Eq. 57", "bE = 70", "b 0.7", "E 100", "r 0.05", "σ 0.3", "chosen",
              "concave", "ME-04", "52.903921017204"):
        assert s in f4.caption, (s, f4.caption)
    assert_close(f4.line_S, f4.S, rtol=1e-15)
    assert_close(f4.exercise_line, f4.S - 100.0, rtol=1e-15, atol=1e-13)


@pytest.mark.parametrize("kwargs, name", [
    ({"b": 1.2}, "b"), ({"b": 0.0}, "b"), ({"b": math.nan}, "b"), ({"r": 0.0}, "r"),
    ({"sigma": -0.3}, "sigma"), ({"S": [0.0, 80.0]}, "S"), ({"S": [90.0, 80.0]}, "S"),
])
def test_figure4_invalid_inputs_raise_naming_the_argument(kwargs, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        VM.me73_figure4_data(**kwargs)


# --------------------------------------------------------------------------------------------- #
# import rules and export names
# --------------------------------------------------------------------------------------------- #
def test_module_exports():
    assert set(VM.__all__) >= {"Me73Figure1Data", "me73_figure1_data"}
    for name in VM.__all__:
        assert hasattr(VM, name), name
        assert name.lower().startswith(("me73", "plot_me73", "format_me73")), name


def test_importing_the_module_loads_no_matplotlib():
    code = textwrap.dedent("""
        import sys
        import dlab.viz.merton1973
        bad = sorted(m for m in sys.modules if m.split(".")[0] in ("matplotlib", "pandas"))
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
