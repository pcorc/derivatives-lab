"""Tests for ``dlab.attribution.revaluation`` (contract §7): the generic step-wise core, the
telescoping / efficiency properties of both revaluation cores on oracle value functions, and the
book-level wrappers ``full_revaluation`` / ``stepwise_attribution`` (with ``split_spot``) /
``RevalResult`` (``shapley_attribution`` book tests live in test_shapley.py).

Goldens never come from the code under test: toy value functions with closed-form steps, and the
contract §7 values regenerated in-test from ``tests/_p3_oracle`` (independent generalized BSM). The
telescoping tolerance is 1e-12·max(|V0|, |V1|)·|N| per position, and 1e-12·Σ|N·V| at structure level,
never relative to the P&L (ERRATA GP-19: the P&L may be ≈ 0).

Sources: Phase 3 interface contract §0.2 (L4a, L12), §7 (generic cores and book wrappers;
acceptance GP-11, Telescoping / efficiency, Order, Null factor, Model-parameter rows, Seeds, Shapes),
§9.3 (engine failure, IV failure routes); SPEC_GREEK_PNL_ATTRIBUTION §3.7, §3.8, §6 A5–A7; catalog
GP.C08, GP.C09, GP.C10; ERRATA GP-11, GP-19.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from dlab.attribution._schema import FLAGS, has_flag
from dlab.attribution.revaluation import (
    RevalResult,
    full_revaluation,
    shapley_core,
    stepwise_attribution,
    stepwise_core,
)
from dlab.attribution.states import factor_states
from dlab.core.daycount import DAYS_PER_YEAR
from dlab.core.result import validate_measure
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close

DT = 1.0 / 365.0
FACTORS5 = ("t", "S", "sigma", "r", "q")


# --------------------------------------------------------------------------------------------- #
# independent helpers (never call the code under test)
# --------------------------------------------------------------------------------------------- #
def _product_rows(k: int) -> np.ndarray:
    """The contract's subset matrix: rows of itertools.product([False, True], repeat=k)."""
    return np.array(list(itertools.product([False, True], repeat=k)), dtype=bool).reshape(2**k, k)


def _table_game(table: np.ndarray):
    """Value function looking up V(A) in a (2^k, *batch) table indexed by the product row order."""
    k = int(round(math.log2(table.shape[0])))
    weights = 2 ** np.arange(k - 1, -1, -1)

    def vf(masks):
        return table[np.asarray(masks, dtype=np.int64) @ weights]

    return vf


def _oracle_value_fn(st0: dict, st1: dict, factors, *, K, right="call", N=1.0, kind=None):
    """Value function on oracle prices with N applied: factor j of ``factors`` at t1 where
    masks[:, j] is True, unlisted factors at t0. K, right, N (and kind: "option" / "equity") may
    be arrays over a batch of positions; an equity row's value is S. Returns (m, n)."""
    factors = tuple(factors)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    n = K.size
    right = np.broadcast_to(np.atleast_1d(right), (n,))
    N = np.broadcast_to(np.atleast_1d(np.asarray(N, dtype=float)), (n,))
    is_eq = np.zeros(n, bool) if kind is None else (np.broadcast_to(np.atleast_1d(kind), (n,)) == "equity")

    def vf(masks):
        m = np.asarray(masks, dtype=bool)
        state = {}
        for f in FACTORS5:
            a, b = st0[f], st1[f]
            if f in factors:
                state[f] = np.where(m[:, factors.index(f)][:, None], b, a)
            else:
                state[f] = np.full((m.shape[0], 1), a)
        opt = O.price(state["S"], K[None, :], state["t"], state["r"], state["sigma"], state["q"],
                      right[None, :])
        v = np.where(is_eq[None, :], np.broadcast_to(state["S"], opt.shape), opt)
        return v * N[None, :]

    return vf


# GP-11 point (contract §7)
GP11_0 = {"t": 0.5, "S": 100.0, "sigma": 0.30, "r": 0.05, "q": 0.02}
GP11_1 = {"t": 0.5 - DT, "S": 101.0, "sigma": 0.31, "r": 0.051, "q": 0.025}
GP11_K = 95.0
GP11_STEPWISE = {"t": -0.0248521486, "S": 0.6642149942, "sigma": 0.2528819710, "r": 0.0274072587,
                 "q": -0.1676650335}
GP11_V0, GP11_V1, GP11_FULL = 11.660451871450, 12.412438913221, 0.751987041771

# Four-leg structure (contract §7): legs (qty x 100) +C K100, -C K110, -P K95, +P K85
LEG_N = np.array([100.0, -100.0, -100.0, 100.0])
LEG_RIGHT = np.array(["call", "call", "put", "put"])
LEG_K = np.array([100.0, 110.0, 95.0, 85.0])
LEG_0 = {"t": 1.0, "S": 100.0, "sigma": 0.18, "r": 0.04, "q": 0.013}
LEG_1 = {"t": 1.0 - DT, "S": 100.3, "sigma": 0.181, "r": 0.0401, "q": 0.0131}
LEG_DV_QUOTED = np.array([20.152, -14.106, 6.007, -2.085])  # contract, 3 dp


def _oracle_scalar(st, K, right):
    return O.price(st["S"], K, st["t"], st["r"], st["sigma"], st["q"], right)


# --------------------------------------------------------------------------------------------- #
# protocol
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 3, 5, 10])
def test_stepwise_value_function_gets_whole_subset_matrix_in_one_call(k):
    seen = []

    def vf(masks):
        seen.append(np.array(masks, copy=True))
        return np.asarray(masks, dtype=float).sum(axis=1)

    order = tuple(f"f{j}" for j in range(k))
    steps = stepwise_core(vf, order)
    assert len(seen) == 1
    assert seen[0].dtype == bool and seen[0].shape == (2**k, k)
    np.testing.assert_array_equal(seen[0], _product_rows(k))
    assert tuple(steps) == order  # keys in step order
    for v in steps.values():
        assert_close(v, 1.0, rtol=1e-15)


def test_stepwise_subset_matrix_is_read_only():
    def vf(masks):
        with pytest.raises(ValueError):
            masks[0, 0] = True
        return np.zeros(masks.shape[0])

    stepwise_core(vf, ("x", "y"))


# --------------------------------------------------------------------------------------------- #
# closed-form toy games
# --------------------------------------------------------------------------------------------- #
def test_stepwise_bilinear_game_both_orders():
    # V = x * y. Order (x, y): dx*y0, x1*dy. Order (y, x): dy*x0, dx*y1 (cross term to the later step).
    x0, x1, y0, y1 = 2.0, 2.5, -3.0, -2.2

    def vf_xy(masks):
        return np.where(masks[:, 0], x1, x0) * np.where(masks[:, 1], y1, y0)

    def vf_yx(masks):
        return np.where(masks[:, 1], x1, x0) * np.where(masks[:, 0], y1, y0)

    s = stepwise_core(vf_xy, ("x", "y"))
    assert_close(s["x"], (x1 - x0) * y0, rtol=1e-15)
    assert_close(s["y"], x1 * (y1 - y0), rtol=1e-14)
    s2 = stepwise_core(vf_yx, ("y", "x"))
    assert tuple(s2) == ("y", "x")
    assert_close(s2["y"], x0 * (y1 - y0), rtol=1e-14)
    assert_close(s2["x"], (x1 - x0) * y1, rtol=1e-14)


def test_stepwise_k1_is_the_full_change():
    s = stepwise_core(lambda m: np.where(np.asarray(m)[:, :1], [5.0, 1.0], [2.0, 1.5]), ("only",))
    assert_close(s["only"], [3.0, -0.5], rtol=1e-15)


@pytest.mark.parametrize("k", [1, 2, 4, 7, 10])
def test_stepwise_random_game_matches_chain_differences(k):
    rng = np.random.default_rng(200 + k)
    table = rng.normal(loc=10.0, size=(2**k, 6))
    order = tuple(f"x{j}" for j in range(k))
    steps = stepwise_core(_table_game(table), order)
    # chain rows: the first j columns at t1 -> index sum_{m<j} 2^(k-1-m)
    chain = [sum(2 ** (k - 1 - m) for m in range(j)) for j in range(k + 1)]
    for j, name in enumerate(order):
        assert_close(steps[name], table[chain[j + 1]] - table[chain[j]], atol=1e-15 * 20, label=name)


def test_stepwise_ignores_rows_off_the_chain_including_nan():
    rng = np.random.default_rng(9)
    k = 3
    table = rng.normal(size=(2**k, 2))
    chain = {0, 4, 6, 7}
    for i in range(2**k):
        if i not in chain:
            table[i] = np.nan  # subsets the step-wise path never visits
    steps = stepwise_core(_table_game(table), ("a", "b", "c"))
    for v in steps.values():
        assert np.all(np.isfinite(v))


def test_stepwise_nan_on_a_chain_row_affects_only_adjacent_steps():
    rng = np.random.default_rng(10)
    table = rng.normal(size=(8, 3))
    table[4, 0] = np.nan  # V(a) of position 0: steps "a" and "b" of position 0 are NaN
    steps = stepwise_core(_table_game(table), ("a", "b", "c"))
    assert np.isnan(steps["a"][0]) and np.isnan(steps["b"][0])
    assert np.isfinite(steps["c"][0])
    for v in steps.values():
        assert np.all(np.isfinite(v[1:]))


def test_stepwise_batch_shapes():
    rng = np.random.default_rng(4)
    for shape in ((), (1,), (2, 5)):
        steps = stepwise_core(_table_game(rng.normal(size=(4,) + shape)), ("a", "b"))
        for v in steps.values():
            assert isinstance(v, np.ndarray) and v.shape == shape and v.dtype == np.float64


# --------------------------------------------------------------------------------------------- #
# GP-11 point (contract §7; ERRATA GP-11)
# --------------------------------------------------------------------------------------------- #
def test_gp11_stepwise_goldens_and_telescoping():
    steps = stepwise_core(_oracle_value_fn(GP11_0, GP11_1, FACTORS5, K=GP11_K), FACTORS5)
    assert tuple(steps) == FACTORS5
    # in-test regeneration from the oracle, by the step-wise definition
    moved: dict = dict(GP11_0)
    ref = {}
    for f in FACTORS5:
        before = _oracle_scalar(moved, GP11_K, "call")
        moved[f] = GP11_1[f]
        ref[f] = _oracle_scalar(moved, GP11_K, "call") - before
    vmax = max(GP11_V0, GP11_V1)
    for f in FACTORS5:
        assert steps[f].shape == (1,)
        assert_close(steps[f], GP11_STEPWISE[f], atol=1e-9, label=f"contract {f}")
        assert_close(steps[f], ref[f], atol=1e-12 * vmax, label=f"oracle {f}")
    v0 = _oracle_scalar(GP11_0, GP11_K, "call")
    v1 = _oracle_scalar(GP11_1, GP11_K, "call")
    assert_close(v0, GP11_V0, atol=1e-9)
    assert_close(v1, GP11_V1, atol=1e-9)
    total = float(sum(steps[f] for f in FACTORS5)[0])
    assert abs(total - (v1 - v0)) <= 1e-12 * max(abs(v0), abs(v1))
    assert_close(total, GP11_FULL, atol=1e-9)


def test_gp11_stepwise_without_q_leaves_other_as_the_last_step():
    # factors (t, S, sigma, r): the steps telescope to V(F) - V0 = 0.919652; the q effect
    # V1 - V(F) = -0.1676650335 equals the q step of the full order (stepwise last-step form).
    f4 = ("t", "S", "sigma", "r")
    steps = stepwise_core(_oracle_value_fn(GP11_0, GP11_1, f4, K=GP11_K), f4)
    for f in f4:
        assert_close(steps[f], GP11_STEPWISE[f], atol=1e-9, label=f)
    total = float(sum(steps[f] for f in f4)[0])
    assert_close(total, 0.919652, atol=1e-6)
    v0 = _oracle_scalar(GP11_0, GP11_K, "call")
    v1 = _oracle_scalar(GP11_1, GP11_K, "call")
    vF = _oracle_scalar(dict(GP11_1, q=GP11_0["q"]), GP11_K, "call")
    assert abs(total - (vF - v0)) <= 1e-12 * v1
    other = v1 - vF
    assert_close(other, -0.1676650335, atol=1e-9)
    assert abs(total + other - (v1 - v0)) <= 1e-12 * v1


def test_gp11_order_permutation_changes_components_not_total():
    vmax = max(GP11_V0, GP11_V1)
    totals, s_steps = [], []
    for p in itertools.permutations(FACTORS5):
        steps = stepwise_core(_oracle_value_fn(GP11_0, GP11_1, p, K=GP11_K), p)
        assert tuple(steps) == p
        totals.append(float(sum(steps[f] for f in p)[0]))
        s_steps.append(float(steps["S"][0]))
    assert len(totals) == 120
    assert max(abs(t - GP11_FULL) for t in totals) <= 1e-9
    assert max(totals) - min(totals) <= 1e-12 * vmax
    assert max(s_steps) - min(s_steps) > 1e-3  # components do depend on the order


def test_gp11_shapley_equals_its_own_stepwise_mean_and_both_telescope():
    phi = shapley_core(_oracle_value_fn(GP11_0, GP11_1, FACTORS5, K=GP11_K), FACTORS5)
    total = float(sum(phi[f] for f in FACTORS5)[0])
    assert abs(total - GP11_FULL) <= 1e-9
    v0 = _oracle_scalar(GP11_0, GP11_K, "call")
    v1 = _oracle_scalar(GP11_1, GP11_K, "call")
    assert abs(total - (v1 - v0)) <= 1e-12 * max(v0, v1)


# --------------------------------------------------------------------------------------------- #
# four-leg structure (contract §7 Telescoping / efficiency; ERRATA GP-19)
# --------------------------------------------------------------------------------------------- #
def test_four_leg_fixture_matches_contract_quotes():
    v0 = np.array([_oracle_scalar(LEG_0, k, rt) for k, rt in zip(LEG_K, LEG_RIGHT)])
    v1 = np.array([_oracle_scalar(LEG_1, k, rt) for k, rt in zip(LEG_K, LEG_RIGHT)])
    dv = LEG_N * (v1 - v0)
    assert_close(dv, LEG_DV_QUOTED, atol=5e-4)
    assert_close(dv.sum(), 9.968, atol=5e-4)
    assert_close(float(np.sum(LEG_N * v0)), 150.31, atol=5e-3)
    net_delta = sum(n * O.delta(LEG_0["S"], k, LEG_0["t"], LEG_0["r"], LEG_0["sigma"], LEG_0["q"], rt)
                    for n, k, rt in zip(LEG_N, LEG_K, LEG_RIGHT))
    assert_close(net_delta, 37.706, atol=5e-4)  # NOT hedged


@pytest.mark.parametrize("core", ["stepwise", "shapley"])
def test_four_leg_per_position_telescoping(core):
    vf = _oracle_value_fn(LEG_0, LEG_1, FACTORS5, K=LEG_K, right=LEG_RIGHT, N=LEG_N)
    comps = (stepwise_core if core == "stepwise" else shapley_core)(vf, FACTORS5)
    v0 = np.array([_oracle_scalar(LEG_0, k, rt) for k, rt in zip(LEG_K, LEG_RIGHT)])
    v1 = np.array([_oracle_scalar(LEG_1, k, rt) for k, rt in zip(LEG_K, LEG_RIGHT)])
    full = LEG_N * (v1 - v0)
    total = sum(comps[f] for f in FACTORS5)
    assert total.shape == (4,)
    err = np.abs(total - full)
    tol = 1e-12 * np.maximum(np.abs(v0), np.abs(v1)) * np.abs(LEG_N)
    print(f"{core}: per-position telescoping error {err} (tol {tol})")
    assert np.all(err <= tol)


@pytest.mark.parametrize("core", ["stepwise", "shapley"])
def test_structure_level_near_zero_net_telescoping(core):
    # Four legs + E shares, E = -(sum_legs N dV) / dS (in-test, from the oracle): net actual ~ 0.
    # The tolerance is relative to sum |N V| over the structure (GP-19); one relative to the net
    # P&L would be ill-posed here.
    v0 = np.array([_oracle_scalar(LEG_0, k, rt) for k, rt in zip(LEG_K, LEG_RIGHT)])
    v1 = np.array([_oracle_scalar(LEG_1, k, rt) for k, rt in zip(LEG_K, LEG_RIGHT)])
    E = -float(np.sum(LEG_N * (v1 - v0))) / (LEG_1["S"] - LEG_0["S"])
    assert_close(E, -33.228, atol=5e-4)
    N = np.append(LEG_N, E)
    K = np.append(LEG_K, 1.0)  # the oracle needs K > 0; equity rows ignore it
    right = np.append(LEG_RIGHT, "call")
    kind = np.array(["option"] * 4 + ["equity"])
    vf = _oracle_value_fn(LEG_0, LEG_1, FACTORS5, K=K, right=right, N=N, kind=kind)
    comps = (stepwise_core if core == "stepwise" else shapley_core)(vf, FACTORS5)
    V0 = np.append(v0, LEG_0["S"])
    V1 = np.append(v1, LEG_1["S"])
    full_rows = N * (V1 - V0)
    net_actual = float(np.sum(full_rows))
    assert abs(net_actual) <= 1e-12 * float(np.sum(np.abs(N * V0)))  # ~ 0 to rounding
    comp_sum = float(np.sum(sum(comps[f] for f in FACTORS5)))
    scale = float(np.sum(np.abs(N * V0)))
    print(f"{core}: structure |sum comps - sum full| = {abs(comp_sum - net_actual):.3e}, scale {scale:.3f}")
    assert abs(comp_sum - net_actual) <= 1e-12 * scale
    # the equity row is all spot (S is its only input): every other component is 0 (measured
    # exactly 0.0) and the spot component is E dS (contract §9.7 equity scale 1e-12 |E| S)
    eq_scale = abs(E) * LEG_1["S"]
    for f in ("t", "sigma", "r", "q"):
        assert abs(float(comps[f][4])) <= 1e-15 * eq_scale, f
    assert_close(comps["S"][4], E * (LEG_1["S"] - LEG_0["S"]), atol=1e-12 * eq_scale)


# --------------------------------------------------------------------------------------------- #
# input validation (ValueError, naming the argument)
# --------------------------------------------------------------------------------------------- #
def _ok(masks):
    return np.zeros(np.asarray(masks).shape[0])


@pytest.mark.parametrize("order", [
    "tS", (), ("a", "a"), ("a", ""), ("a", 2.0), tuple(f"f{j}" for j in range(11)), None,
])
def test_stepwise_invalid_order_raises(order):
    with pytest.raises(ValueError, match="order"):
        stepwise_core(_ok, order)


def test_stepwise_non_callable_raises():
    with pytest.raises(ValueError, match="value_of_subsets"):
        stepwise_core("not callable", ("a",))


@pytest.mark.parametrize("bad", [
    lambda m: 0.0,
    lambda m: np.zeros(3),
    lambda m: np.full(m.shape[0], np.inf),
    lambda m: np.zeros(m.shape[0], dtype=complex),
    lambda m: [None] * m.shape[0],
])
def test_stepwise_invalid_value_function_output_raises(bad):
    with pytest.raises(ValueError, match="value_of_subsets"):
        stepwise_core(bad, ("a", "b"))


# ============================================================================================= #
# book-level wrappers (part B): full_revaluation, stepwise_attribution, RevalResult
# ============================================================================================= #
COMP = {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}


def _gp11_book(qty=1.0, mult=1.0):
    return Book.from_arrays(position_id=["GP11"], instrument_id=["G-C-95"], underlying_id="G",
                            quantity=qty, multiplier=mult, as_of=B.T_THU, right="call", strike=95.0,
                            expiry_at=[B.instant_after(B.T_THU, 0.5)])


def _gp11_snaps(r1=0.051):
    s0 = MarketSnapshot(B.T_THU, {"G": 100.0}, 0.05, div_yield={"G": 0.02},
                        implied_vol={"G-C-95": 0.30}, source="GP-11 t0")
    s1 = MarketSnapshot(B.T_FRI, {"G": 101.0}, r1, div_yield={"G": 0.025},
                        implied_vol={"G-C-95": 0.31}, source="GP-11 t1")
    return s0, s1


def _vmax(rv):
    return np.maximum(np.abs(rv.V0), np.abs(rv.V1))


def _assert_telescopes(rv, N, label=""):
    total = sum(rv.components.values())
    err = np.abs(total - rv.full)
    tol = 1e-12 * _vmax(rv) * np.abs(N)
    print(f"{label} telescoping error / (max|V| |N|): {np.max(err / (_vmax(rv) * np.abs(N))):.2e}")
    assert np.all(err <= tol), (err, tol)


def test_book_full_revaluation_gp11():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    rv = full_revaluation(book, st)
    assert isinstance(rv, RevalResult)
    assert rv.method == "full" and dict(rv.components) == {}
    for a in (rv.V0, rv.V1, rv.full, rv.flags, rv.measure, rv.model_id):
        assert isinstance(a, np.ndarray) and a.shape == (1,)
    assert_close(rv.V0, GP11_V0, atol=1e-9)
    assert_close(rv.V1, GP11_V1, atol=1e-9)
    assert_close(rv.full, GP11_FULL, atol=1e-9)
    ref1 = O.price(101.0, 95.0, float(st.tau1[0]), 0.051, 0.31, 0.025, "call")
    assert_close(rv.V1, ref1, rtol=1e-12)
    assert rv.measure.tolist() == ["Q"] and rv.model_id.tolist() == ["black_scholes"]
    assert rv.flags.dtype == np.uint32 and int(rv.flags[0]) == 0


def test_book_stepwise_gp11_goldens_and_telescoping():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    rv = stepwise_attribution(book, st)
    assert rv.method == "stepwise" and rv.order_or_factors == FACTORS5
    assert tuple(rv.components) == ("time", "spot", "vol", "rate", "div")
    # in-test oracle regeneration at the exact states
    s0 = {"t": float(st.tau0[0]), "S": 100.0, "sigma": 0.30, "r": 0.05, "q": 0.02}
    s1 = {"t": float(st.tau1[0]), "S": 101.0, "sigma": 0.31, "r": 0.051, "q": 0.025}
    moved = dict(s0)
    for f in FACTORS5:
        before = _oracle_scalar(moved, GP11_K, "call")
        moved[f] = s1[f]
        ref = _oracle_scalar(moved, GP11_K, "call") - before
        assert_close(rv.components[COMP[f]], GP11_STEPWISE[f], atol=1e-9, label=f)
        assert_close(rv.components[COMP[f]], ref, atol=1e-12 * GP11_V1, label=f"oracle {f}")
    _assert_telescopes(rv, book.units, "GP-11 stepwise")
    assert not has_flag(rv.flags, "unlisted_factor_moved").any()


def test_book_stepwise_without_q_reports_other_and_flags_it():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    rv = stepwise_attribution(book, st, order=("t", "S", "sigma", "r"))
    assert tuple(rv.components) == ("time", "spot", "vol", "rate", "other")
    assert_close(rv.components["other"], -0.1676650335, atol=1e-9)
    for f in ("t", "S", "sigma", "r"):
        assert_close(rv.components[COMP[f]], GP11_STEPWISE[f], atol=1e-9, label=f)
    assert_close(sum(rv.components[COMP[f]] for f in ("t", "S", "sigma", "r")), 0.919652, atol=1e-6)
    _assert_telescopes(rv, book.units, "GP-11 stepwise without q")
    assert has_flag(rv.flags, "unlisted_factor_moved").tolist() == [True]
    assert rv.diagnostics["unlisted"] == ("q",)


def test_book_stepwise_unlisted_factor_that_does_not_move_is_not_flagged():
    book = _gp11_book()
    s0, s1 = _gp11_snaps(r1=0.05)
    st = factor_states(book, s0, s1)
    rv = stepwise_attribution(book, st, order=("t", "S", "sigma", "q"))
    assert abs(float(rv.components["other"][0])) <= 1e-15 * float(_vmax(rv)[0])
    assert not has_flag(rv.flags, "unlisted_factor_moved").any()


def test_book_order_permutation_changes_components_not_total():
    book = _gp11_book(qty=3.0, mult=100.0)
    st = factor_states(book, *_gp11_snaps())
    full = float(full_revaluation(book, st).full[0])
    totals, spots = [], []
    for p in itertools.permutations(FACTORS5):
        rv = stepwise_attribution(book, st, order=p)
        assert rv.order_or_factors == p
        assert tuple(rv.components) == tuple(COMP[f] for f in p)
        totals.append(float(sum(rv.components.values())[0]))
        spots.append(float(rv.components["spot"][0]))
    scale = 1e-12 * max(GP11_V0, GP11_V1) * 300.0
    assert max(abs(t - full) for t in totals) <= scale
    assert max(spots) - min(spots) > 0.1


@pytest.mark.parametrize("method", ["stepwise", "full"])
def test_book_four_leg_per_position_telescoping(method):
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    rv = stepwise_attribution(book, st) if method == "stepwise" else full_revaluation(book, st)
    N = book.units
    # full = N (V1 - V0) against the oracle at the exact states
    ref0 = np.append(O.price(100.0, LEG_K, st.tau0[:4], 0.04, 0.18, 0.013, LEG_RIGHT), 100.0)
    ref1 = np.append(O.price(100.3, LEG_K, st.tau1[:4], 0.0401, 0.181, 0.0131, LEG_RIGHT), 100.3)
    assert_close(rv.V0, ref0, rtol=1e-12)
    assert_close(rv.V1, ref1, rtol=1e-12)
    assert_close(rv.full[:4], LEG_DV_QUOTED, atol=5e-4)
    assert_close(rv.full[4], 100.0 * 0.3, rtol=1e-12)
    if method == "stepwise":
        _assert_telescopes(rv, N, "four-leg stepwise")


def test_book_structure_level_near_zero_net_telescoping():
    book = B.four_leg_near_zero_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    rv = stepwise_attribution(book, st)
    N = book.units
    net_actual = float(np.sum(rv.full))
    scale = float(np.sum(np.abs(N * rv.V0)))
    assert abs(net_actual) <= 1e-12 * scale
    comp_sum = float(np.sum(sum(rv.components.values())))
    print(f"structure: |sum comps - sum full| = {abs(comp_sum - net_actual):.3e}, scale {scale:.3f}")
    assert abs(comp_sum - net_actual) <= 1e-12 * scale


def test_book_equity_row_is_exact():
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    for rv in (stepwise_attribution(book, st),
               stepwise_attribution(book, st, order=("S", "q", "sigma", "r", "t"))):
        E = float(book.units[4])
        assert_close(rv.components["spot"][4], E * (100.3 - 100.0), rtol=1e-12)
        for c in ("time", "vol", "rate", "div"):
            assert abs(float(rv.components[c][4])) <= 1e-15 * abs(E) * 100.3, c
        assert rv.measure[4] == "traded" and rv.model_id[4] == "equity"


def test_book_null_factor_gets_zero():
    book = _gp11_book()
    s0, s1 = _gp11_snaps(r1=0.05)                          # r does not move
    st = factor_states(book, s0, s1)
    rv = stepwise_attribution(book, st)
    print(f"null rate step = {float(rv.components['rate'][0])!r}")
    assert abs(float(rv.components["rate"][0])) <= 1e-15 * float(_vmax(rv)[0])


def test_split_spot_default_order_uses_the_delta_at_the_spot_step_base():
    book = _gp11_book(qty=2.0, mult=100.0)
    st = factor_states(book, *_gp11_snaps())
    rv = stepwise_attribution(book, st, split_spot=True)
    assert tuple(rv.components) == ("time", "spot_delta", "spot_gamma_higher", "vol", "rate", "div")
    plain = stepwise_attribution(book, st)
    N = 200.0
    # default order t, S, ...: the spot step's base state is (S0, sigma0, tau1, r0, q0)
    d_base = O.delta(100.0, 95.0, float(st.tau1[0]), 0.05, 0.30, 0.02, "call")
    assert_close(rv.components["spot_delta"], N * d_base * 1.0, rtol=1e-12)
    assert_close(rv.components["spot_delta"] + rv.components["spot_gamma_higher"],
                 plain.components["spot"], rtol=1e-13)
    _assert_telescopes(rv, book.units, "split spot")
    assert rv.diagnostics["spot_step_base"] == ("t",)
    # S first: the base is the t0 state
    rv2 = stepwise_attribution(book, st, order=("S", "t", "sigma", "r", "q"), split_spot=True)
    d0 = O.delta(100.0, 95.0, float(st.tau0[0]), 0.05, 0.30, 0.02, "call")
    assert_close(rv2.components["spot_delta"], N * d0 * 1.0, rtol=1e-12)
    assert rv2.diagnostics["spot_step_base"] == ()


def test_split_spot_on_equity_is_all_delta():
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    rv = stepwise_attribution(book, st, split_spot=True)
    E = float(book.units[4])
    assert_close(rv.components["spot_delta"][4], E * 0.3, rtol=1e-12)
    assert abs(float(rv.components["spot_gamma_higher"][4])) <= 1e-12 * abs(E) * 100.3
    _assert_telescopes(rv, book.units, "four-leg split spot")


def test_split_spot_validation():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    with pytest.raises(ValueError, match="split_spot"):
        stepwise_attribution(book, st, order=("t", "sigma"), split_spot=True)
    with pytest.raises(ValueError, match="split_spot"):
        stepwise_attribution(book, st, split_spot="yes")


def _mixed_model_book():
    at = B.instant_after(B.T_THU, 0.5)
    return Book.from_arrays(
        position_id=["BS", "ME", "HE", "SH"], instrument_id=["M-BS", "M-ME", "M-HE", "M-SH"],
        underlying_id="M", quantity=[1.0, 2.0, -1.0, 30.0], as_of=B.T_THU,
        kind=["option"] * 3 + ["equity"], right=["call", "call", "put", ""],
        style=["european"] * 3 + [""], strike=[100.0, 105.0, 95.0, np.nan], expiry_at=[at] * 3 + [None])


def _mixed_model_snaps():
    s0 = MarketSnapshot(B.T_THU, {"M": 100.0}, 0.03, div_yield={"M": 0.01},
                        implied_vol={"M-BS": 0.2, "M-ME": 0.3, "M-HE": 0.4}, source="mixed t0")
    s1 = MarketSnapshot(B.T_FRI, {"M": 101.0}, 0.031, div_yield={"M": 0.011},
                        implied_vol={"M-BS": 0.21, "M-ME": 0.5, "M-HE": 0.6}, source="mixed t1")
    return s0, s1


def test_model_parameter_rows_have_a_zero_vol_component_and_are_flagged():
    book = _mixed_model_book()
    pol = PricingPolicy(by_position={"ME": B.merton_spec(), "HE": B.heston_spec()})
    st = factor_states(book, *_mixed_model_snaps(), policy=pol)
    rv = stepwise_attribution(book, st, policy=pol)
    vmax = _vmax(rv) * np.abs(book.units)
    print(f"model rows: vol steps {rv.components['vol'][1:3]!r}")
    assert np.all(np.abs(rv.components["vol"][1:3]) <= 1e-15 * vmax[1:3])
    assert abs(float(rv.components["vol"][0])) > 1e-3                 # the BS row's IV moved
    assert has_flag(rv.flags, "model_state_frozen").tolist() == [False, True, True, False]
    assert rv.measure.tolist() == ["Q", "Q-model:merton", "Q-model:heston", "traded"]
    _assert_telescopes(rv, book.units, "mixed models")


def test_engine_failure_gives_nan_components_and_the_flag_without_aborting():
    at = B.instant_after(B.T_THU, 0.5)
    book = Book.from_arrays(position_id=["AM", "BS"], instrument_id=["F-AM", "F-BS"], underlying_id="F",
                            quantity=1.0, as_of=B.T_THU, right=["put", "call"],
                            style=["american", "european"], strike=[95.0, 100.0], expiry_at=[at, at])
    pol = PricingPolicy(american=PricerSpec("binomial", {"steps": 201}))
    s0 = MarketSnapshot(B.T_THU, {"F": 100.0}, 0.05, div_yield={"F": 0.02},
                        implied_vol={"F-AM": 0.2, "F-BS": 0.2})
    s1 = MarketSnapshot(B.T_FRI, {"F": 100.5}, 0.05, div_yield={"F": 0.02},
                        implied_vol={"F-AM": 0.001, "F-BS": 0.21})
    st = factor_states(book, s0, s1, policy=pol)
    rv = stepwise_attribution(book, st, policy=pol)
    assert np.isnan(rv.V1[0]) and np.isnan(rv.full[0])
    for c, v in rv.components.items():
        assert np.isnan(v[0]), c
        assert np.isfinite(v[1]), c
    assert has_flag(rv.flags, "engine_error").tolist() == [True, False]
    assert rv.diagnostics["n_engine_errors"] >= 1
    assert rv.diagnostics["engine_errors"][0][0] == "AM"


def test_iv_failure_at_t1_makes_every_revaluation_component_nan():
    book = _gp11_book()
    tau1 = 0.5 - 1.0 / DAYS_PER_YEAR
    m0 = O.price(100.0, 95.0, 0.5, 0.05, 0.3, 0.02, "call")
    below = 0.5 * O.price(101.0, 95.0, tau1, 0.051, 0.0, 0.025, "call")
    s0 = MarketSnapshot(B.T_THU, {"G": 100.0}, 0.05, div_yield={"G": 0.02}, option_mark={"G-C-95": m0})
    s1 = MarketSnapshot(B.T_FRI, {"G": 101.0}, 0.051, div_yield={"G": 0.025}, option_mark={"G-C-95": below})
    st = factor_states(book, s0, s1, iv="self_consistent")
    assert st.iv_failed1[0] and np.isfinite(st.sigma0[0])
    rv = stepwise_attribution(book, st)
    assert np.isfinite(rv.V0[0]) and np.isnan(rv.V1[0])
    for c, v in rv.components.items():
        assert np.isnan(v[0]), c
    assert has_flag(rv.flags, "iv_failed").tolist() == [True]


def test_one_position_book_returns_shape_1():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    for rv in (full_revaluation(book, st), stepwise_attribution(book, st, split_spot=True)):
        for v in rv.components.values():
            assert isinstance(v, np.ndarray) and v.shape == (1,)
        assert rv.V0.shape == rv.V1.shape == rv.full.shape == rv.flags.shape == (1,)
        assert rv.stderr.shape == (2, 1)


def test_reval_result_labels_units_and_diagnostics():
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    rv = stepwise_attribution(book, st, seed=12345)
    for m in rv.measure.tolist():
        assert validate_measure(m) == m
    for key in ("components", "V0", "V1", "full", "stderr", "flags"):
        assert key in rv.units, key
    assert "currency" in rv.units["components"]
    assert rv.diagnostics["seed"] == 12345 and rv.diagnostics["crn"] is True
    assert np.isnan(rv.stderr).all()                          # deterministic engines
    with pytest.raises(ValueError, match="measure"):
        RevalResult(components={}, V0=rv.V0, V1=rv.V1, full=rv.full, stderr=rv.stderr,
                    measure=np.array(["Q"] * 4 + ["nope"]), model_id=rv.model_id, method="stepwise",
                    order_or_factors=FACTORS5, flags=rv.flags, units=rv.units, diagnostics={})
    with pytest.raises(ValueError, match="method"):
        RevalResult(components={}, V0=rv.V0, V1=rv.V1, full=rv.full, stderr=rv.stderr,
                    measure=rv.measure, model_id=rv.model_id, method="taylor",
                    order_or_factors=FACTORS5, flags=rv.flags, units=rv.units, diagnostics={})


def test_book_wrapper_input_validation():
    book = B.four_leg_book(B.T_THU)
    st = factor_states(book, *B.four_leg_snapshots())
    with pytest.raises(ValueError, match="positions"):
        stepwise_attribution(book.select([0, 1]), st)
    with pytest.raises(ValueError, match="FactorStates"):
        full_revaluation(book, {"S0": 1.0})
    with pytest.raises(ValueError, match="Book"):
        full_revaluation(None, st)
    with pytest.raises(ValueError, match="order"):
        stepwise_attribution(book, st, order=("t", "x"))
    with pytest.raises(ValueError, match="order"):
        stepwise_attribution(book, st, order=("t", "t"))
    # states built under another policy (different vol basis per row) are refused
    pol = PricingPolicy(by_position={"L1": B.merton_spec()})
    with pytest.raises(ValueError, match="vol_basis"):
        stepwise_attribution(book, st, policy=pol)


def test_expired_rows_must_be_routed_before_pricing():
    at = B.instant_after(B.T_THU, 0.5 / DAYS_PER_YEAR)
    book = Book.from_arrays(position_id=["X1"], instrument_id=["X-C"], underlying_id="G", quantity=1.0,
                            as_of=B.T_THU, right="call", strike=95.0, expiry_at=[at])
    s0, s1 = _gp11_snaps()
    s0 = MarketSnapshot(s0.as_of, s0.spot, s0.rate, div_yield=s0.div_yield, implied_vol={"X-C": 0.3})
    st = factor_states(book, s0, s1)
    assert st.tau1[0] < 0
    with pytest.raises(ValueError, match="tau"):
        full_revaluation(book, st)
    assert "expired_in_period" in FLAGS


def test_monte_carlo_row_reproducible_with_one_seed_base():
    at = B.instant_after(B.T_THU, 0.5)
    book = Book.from_arrays(position_id=["MC"], instrument_id=["G-C-95"], underlying_id="G", quantity=1.0,
                            multiplier=1.0, as_of=B.T_THU, right="call", strike=95.0, expiry_at=[at])
    pol = PricingPolicy(european=PricerSpec("monte_carlo", {"n_paths": 4000}))
    st = factor_states(book, *_gp11_snaps(), policy=pol)
    a = stepwise_attribution(book, st, policy=pol, seed=None)
    assert a.diagnostics["seed_drawn"] is True and isinstance(a.diagnostics["seed"], int)
    b = stepwise_attribution(book, st, policy=pol, seed=a.diagnostics["seed"])
    for c in a.components:
        assert_close(b.components[c], a.components[c], rtol=1e-15, atol=1e-300)
    _assert_telescopes(a, book.units, "MC stepwise")
    assert has_flag(a.flags, "monte_carlo").tolist() == [True]
    assert np.all(np.isfinite(a.stderr)) and np.all(a.stderr > 0)
    assert "MC" in a.diagnostics["position_seeds"]
    g = stepwise_attribution(book, st, policy=pol, seed=np.random.default_rng(3))
    assert g.diagnostics["seed_from_generator"] is True
    _assert_telescopes(g, book.units, "MC stepwise (Generator seed)")


# --------------------------------------------------------------------------------------------- #
# review R2-F4: states belong to one book (row order) and one IV engine
# --------------------------------------------------------------------------------------------- #
def _two_underlying_book_and_snaps(pids=("P1", "P2")):
    at = B.instant_after(B.T_THU, 0.5)
    book = Book.from_arrays(position_id=list(pids), instrument_id=["A-C", "B-P"], underlying_id=["A", "B"],
                            quantity=1.0, multiplier=1.0, as_of=B.T_THU, right=["call", "put"],
                            strike=[100.0, 400.0], expiry_at=[at, at])
    s0 = MarketSnapshot(B.T_THU, {"A": 100.0, "B": 400.0}, 0.05, div_yield={"A": 0.0, "B": 0.0},
                        implied_vol={"A-C": 0.2, "B-P": 0.5})
    s1 = MarketSnapshot(B.T_FRI, {"A": 102.0, "B": 390.0}, 0.05, div_yield={"A": 0.0, "B": 0.0},
                        implied_vol={"A-C": 0.21, "B-P": 0.52})
    return book, s0, s1


def test_states_of_another_row_order_or_book_raise():
    from dlab.attribution.revaluation import shapley_attribution

    book, s0, s1 = _two_underlying_book_and_snaps()
    st = factor_states(book, s0, s1)
    assert st.position_id.tolist() == ["P1", "P2"]
    swapped = book.select([1, 0])
    for fn in (full_revaluation, stepwise_attribution, shapley_attribution):
        with pytest.raises(ValueError, match=r"position_id 'P1'.*'P2'"):
            fn(swapped, st)
    other, _, _ = _two_underlying_book_and_snaps(("Q1", "Q2"))
    with pytest.raises(ValueError, match=r"position_id 'P1'.*'Q1'"):
        full_revaluation(other, st)
    # the same rows selected from both revalue correctly (independent oracle at each row's states)
    st_sw = st.select([1, 0])
    assert st_sw.position_id.tolist() == ["P2", "P1"]
    rv = full_revaluation(swapped, st_sw)
    tau0, tau1 = 0.5, 0.5 - 1.0 / 365.0
    want = [O.price(390.0, 400.0, tau1, 0.05, 0.52, 0.0, "put")
            - O.price(400.0, 400.0, tau0, 0.05, 0.5, 0.0, "put"),
            O.price(102.0, 100.0, tau1, 0.05, 0.21, 0.0, "call")
            - O.price(100.0, 100.0, tau0, 0.05, 0.2, 0.0, "call")]
    assert_close(rv.full, want, rtol=1e-12, atol=1e-12)
    assert st.select(np.array([False, True])).position_id.tolist() == ["P2"]


def test_factor_states_position_id_is_validated():
    import dataclasses

    book, s0, s1 = _two_underlying_book_and_snaps()
    st = factor_states(book, s0, s1)
    with pytest.raises(ValueError, match="position_id"):
        dataclasses.replace(st, position_id=np.array([1, 2]))
    with pytest.raises(ValueError, match="position_id"):
        dataclasses.replace(st, position_id=np.array(["P1"]))
    assert not st.position_id.flags.writeable
    # hand-built states without ids (position_id=None) skip the id check (documented)
    anon = dataclasses.replace(st, position_id=None)
    assert anon.position_id is None and anon.select([1, 0]).position_id is None
    full_revaluation(book, anon)


def test_self_consistent_states_revalued_under_another_engine_are_flagged():
    from dlab.attribution.revaluation import shapley_attribution

    book = B.four_leg_book(B.T_THU).select([0, 1, 2, 3])
    s0, s1 = B.four_leg_snapshots()                              # oracle marks
    st = factor_states(book, s0, s1, iv="self_consistent")
    marks0 = np.array([s0.option_mark[i] for i in book.instrument_id.tolist()])
    # the engine the IVs were solved for: V0 reproduces the marks, no flag
    bs = full_revaluation(book, st)
    assert_close(bs.V0, marks0, rtol=1e-10, atol=1e-12)
    assert not has_flag(bs.flags, "iv_not_self_consistent").any()
    assert bs.diagnostics["iv_engine_mismatch"] == []
    # another bs_iv engine: the solved IVs are no longer self-consistent, which must be flagged
    pol = PricingPolicy(european=PricerSpec("binomial", {"steps": 25}))
    for fn in (full_revaluation, stepwise_attribution, shapley_attribution):
        rv = fn(book, st, policy=pol)
        assert has_flag(rv.flags, "iv_not_self_consistent").all(), fn.__name__
        assert rv.diagnostics["iv_engine_mismatch"] == ["L1", "L2", "L3", "L4"], fn.__name__
    # snapshot IVs are engine-neutral inputs: no flag under another engine
    st_snap = factor_states(book, s0, s1)
    rv = full_revaluation(book, st_snap, policy=pol)
    assert not has_flag(rv.flags, "iv_not_self_consistent").any()
