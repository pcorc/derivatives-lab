"""Tests for the generic Shapley core ``dlab.attribution.revaluation.shapley_core`` (contract §7).

The core receives a value function over the whole (2^k, k) boolean subset matrix (one batched call)
and returns the Shapley value of every factor. Goldens never come from the code under test:
  * toy value functions with closed-form Shapley values (additive, bilinear, symmetric);
  * an in-test, pure-Python Shapley by the subset formula (math.factorial weights) on random games;
  * an in-test Shapley by the permutation definition (mean of the k! marginal contributions);
  * the contract §7 GP-11 values, regenerated in-test from ``tests/_p3_oracle`` (independent BSM);
  * leading-order agreement with Taylor terms built from the oracle's Greeks (slopes, loglog_slope).

Axioms checked (SPEC_GREEK_PNL §6 A7): efficiency (Σφ = V(F) − V(∅) to 1e-12·max|V|, ERRATA GP-19
scaling), symmetry, null factor, linearity, order independence (mean over all orderings).

The book-level ``shapley_attribution`` (part B) is tested at the end: GP-11 goldens through a Book and
two MarketSnapshots, the "other" component for unlisted factors, equality with the mean of the 120
book-level step-wise orders, the null factor, leading-order agreement on synthetic factor states,
model-parameter rows, Monte Carlo seeds (L12) and engine failures.

Sources: Phase 3 interface contract §0.2 (L4a, L12), §7 (generic cores and book wrappers,
acceptance: GP-11, Order, Null factor, Symmetry, Leading-order agreement, Model-parameter rows,
Seeds, Shapes); SPEC_GREEK_PNL_ATTRIBUTION §3.8, §6 A7; catalog GP.C10; ERRATA GP-11, GP-19.
"""
from __future__ import annotations

import dataclasses
import itertools
import math

import numpy as np
import pytest

from dlab.attribution._schema import has_flag
from dlab.attribution.revaluation import (
    full_revaluation,
    shapley_attribution,
    shapley_core,
    stepwise_attribution,
    stepwise_core,
)
from dlab.attribution.states import factor_states
from dlab.core.snapshot import MarketSnapshot
from dlab.exposure.book import Book
from dlab.exposure.pricing import PricerSpec, PricingPolicy
from dlab.tests import _p3_books as B
from dlab.tests import _p3_oracle as O
from dlab.tests._helpers import assert_close, loglog_slope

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
        idx = np.asarray(masks, dtype=np.int64) @ weights
        return table[idx]

    return vf


def _shapley_subset_formula(table: np.ndarray, k: int) -> np.ndarray:
    """Pure-Python Shapley by the subset formula; table rows in itertools.product order."""
    rows = [tuple(r) for r in itertools.product([False, True], repeat=k)]
    index = {r: i for i, r in enumerate(rows)}
    out = np.zeros((k,) + table.shape[1:])
    for i in range(k):
        for r in rows:
            if r[i]:
                continue
            s = sum(r)
            w = math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k)
            with_i = r[:i] + (True,) + r[i + 1:]
            out[i] = out[i] + w * (table[index[with_i]] - table[index[r]])
    return out


def _shapley_permutations(V, factors) -> dict[str, float]:
    """Shapley by its definition: the mean over all k! orderings of the marginal contributions."""
    phi = {f: 0.0 for f in factors}
    perms = list(itertools.permutations(factors))
    for p in perms:
        moved: set[str] = set()
        for f in p:
            phi[f] += V(moved | {f}) - V(moved)
            moved = moved | {f}
    return {f: phi[f] / len(perms) for f in factors}


def _oracle_value_fn(st0: dict, st1: dict, factors, *, K, right="call", N=1.0):
    """Value function on oracle prices: factor j of ``factors`` at t1 where masks[:, j] is True.

    States map "t" -> tau, "S", "sigma", "r", "q"; factors not listed stay at t0. K, right and N
    may be arrays (a batch of positions); the result is (m, *batch) with N applied.
    """
    factors = tuple(factors)

    def vf(masks):
        m = np.asarray(masks, dtype=bool)
        state = {}
        for f in ("t", "S", "sigma", "r", "q"):
            a, b = st0[f], st1[f]
            if f in factors:
                col = m[:, factors.index(f)]
                state[f] = np.where(col[:, None], b, a)
            else:
                state[f] = np.full((m.shape[0], 1), a)
        v = O.price(state["S"], np.atleast_1d(K)[None, :], state["t"], state["r"], state["sigma"],
                    state["q"], np.atleast_1d(right)[None, :])
        return np.asarray(v) * np.atleast_1d(N)[None, :]

    return vf


def _oracle_V(st0, st1, *, K, right="call"):
    """V(A) as a Python function of the moved-factor set A (scalar oracle; permutation reference)."""

    def V(moved):
        s = {f: (st1[f] if f in moved else st0[f]) for f in FACTORS5}
        return O.price(s["S"], K, s["t"], s["r"], s["sigma"], s["q"], right)

    return V


# GP-11 point (contract §7): call, K = 95, tau0 = .5, dt = 1/365; S 100->101, sigma .30->.31,
# r .05->.051, q .02->.025, N = 1.
GP11_0 = {"t": 0.5, "S": 100.0, "sigma": 0.30, "r": 0.05, "q": 0.02}
GP11_1 = {"t": 0.5 - DT, "S": 101.0, "sigma": 0.31, "r": 0.051, "q": 0.025}
GP11_K = 95.0
GP11_SHAPLEY = {"t": -0.0247720098, "S": 0.6603641248, "sigma": 0.2547530753, "r": 0.0270879288,
                "q": -0.1654460774}
GP11_V0, GP11_V1, GP11_FULL = 11.660451871450, 12.412438913221, 0.751987041771


# --------------------------------------------------------------------------------------------- #
# protocol: one batched call over the whole (2^k, k) subset matrix
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 2, 3, 5, 10])
def test_value_function_gets_whole_subset_matrix_in_one_call(k):
    seen = []

    def vf(masks):
        seen.append(np.array(masks, copy=True))
        return np.asarray(masks, dtype=float).sum(axis=1)

    names = tuple(f"f{j}" for j in range(k))
    shapley_core(vf, names)
    assert len(seen) == 1
    m = seen[0]
    assert m.dtype == bool
    assert m.shape == (2**k, k)
    np.testing.assert_array_equal(m, _product_rows(k))


def test_subset_matrix_columns_follow_factor_order():
    # V depends on factor "a" only: whichever column "a" occupies must carry its credit.
    moves = {"a": 3.0, "b": 0.0, "c": 0.0}
    for names in (("a", "b", "c"), ("c", "a", "b"), ("b", "c", "a")):
        def vf(masks, names=names):
            return np.asarray(masks, dtype=float) @ np.array([moves[n] for n in names])

        phi = shapley_core(vf, names)
        assert tuple(phi) == names  # keys in factors order
        assert_close(phi["a"], 3.0, rtol=1e-15)
        assert_close(phi["b"], 0.0, atol=1e-15 * 3.0)
        assert_close(phi["c"], 0.0, atol=1e-15 * 3.0)


def test_subset_matrix_is_read_only():
    def vf(masks):
        with pytest.raises(ValueError):
            masks[0, 0] = True
        return np.zeros(masks.shape[0])

    shapley_core(vf, ("x", "y"))


# --------------------------------------------------------------------------------------------- #
# closed-form toy games
# --------------------------------------------------------------------------------------------- #
def test_additive_game_gives_each_factor_its_own_move():
    a = np.array([1.5, -2.0, 0.25, 4.0])
    x0 = np.array([1.0, 2.0, 3.0, 4.0])
    x1 = np.array([1.1, 1.7, 3.5, 4.0])  # last factor null

    def vf(masks):
        x = np.where(masks, x1, x0)
        return x @ a

    phi = shapley_core(vf, ("p", "q", "r", "s"))
    expected = a * (x1 - x0)
    for j, name in enumerate(("p", "q", "r", "s")):
        assert_close(phi[name], expected[j], rtol=1e-13, atol=1e-15, label=name)


def test_bilinear_game_splits_the_interaction_equally():
    # V = x * y: phi_x = 1/2 dx (y0 + y1), phi_y = 1/2 dy (x0 + x1)
    x0, x1, y0, y1 = 2.0, 2.5, -3.0, -2.2

    def vf(masks):
        x = np.where(masks[:, 0], x1, x0)
        y = np.where(masks[:, 1], y1, y0)
        return x * y

    phi = shapley_core(vf, ("x", "y"))
    assert_close(phi["x"], 0.5 * (x1 - x0) * (y0 + y1), rtol=1e-15)
    assert_close(phi["y"], 0.5 * (y1 - y0) * (x0 + x1), rtol=1e-15)


def test_symmetry_product_with_equal_moves():
    # contract §7 "Symmetry": V = x1*x2 with equal moves -> phi1 = phi2
    def vf(masks):
        x = np.where(masks, 1.7, 1.2)
        return x[:, 0] * x[:, 1]

    phi = shapley_core(vf, ("x1", "x2"))
    assert_close(phi["x1"], phi["x2"], rtol=1e-15)
    assert_close(phi["x1"] + phi["x2"], 1.7 * 1.7 - 1.2 * 1.2, rtol=1e-14)


def test_symmetry_in_a_nonlinear_game_with_a_third_factor():
    # V symmetric in (u, v); w enters asymmetrically. Equal moves of u and v -> equal credit.
    def vf(masks):
        u = np.where(masks[:, 0], 0.9, 0.4)
        w = np.where(masks[:, 1], 2.0, -1.0)
        v = np.where(masks[:, 2], 0.9, 0.4)
        return np.exp(u * v) + u * v * w + np.sin(u + v) * w**2

    phi = shapley_core(vf, ("u", "w", "v"))
    assert_close(phi["u"], phi["v"], rtol=1e-14)


def test_null_factor_gets_exactly_zero_credit():
    # contract §7 "Null factor": |phi| <= 1e-15 max|V| (measured 0)
    def vf(masks):
        x = np.where(masks[:, 0], 1.3, 1.0)
        z = np.where(masks[:, 1], 7.0, 7.0)  # does not move
        y = np.where(masks[:, 2], -0.4, 0.6)
        return np.exp(x) * y + x * y * z

    phi = shapley_core(vf, ("x", "z", "y"))
    vmax = np.max(np.abs(vf(_product_rows(3))))
    assert abs(float(phi["z"])) <= 1e-15 * vmax


def test_linearity_in_the_value_function():
    rng = np.random.default_rng(11)
    k = 4
    t1 = rng.normal(size=(2**k, 3))
    t2 = rng.normal(size=(2**k, 3))
    names = ("a", "b", "c", "d")
    p1 = shapley_core(_table_game(t1), names)
    p2 = shapley_core(_table_game(t2), names)
    p12 = shapley_core(_table_game(2.5 * t1 - 0.75 * t2), names)
    for n in names:
        assert_close(p12[n], 2.5 * p1[n] - 0.75 * p2[n], rtol=1e-12, atol=1e-14, label=n)


# --------------------------------------------------------------------------------------------- #
# independent references: subset formula and permutation definition
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 2, 3, 4, 5, 6, 8, 10])
def test_random_game_matches_pure_python_subset_formula(k):
    rng = np.random.default_rng(100 + k)
    table = rng.normal(loc=5.0, scale=3.0, size=(2**k, 7))
    names = tuple(f"x{j}" for j in range(k))
    phi = shapley_core(_table_game(table), names)
    ref = _shapley_subset_formula(table, k)
    vmax = np.max(np.abs(table))
    for j, n in enumerate(names):
        assert phi[n].shape == (7,)
        assert_close(phi[n], ref[j], atol=1e-13 * vmax, label=n)


def test_random_game_equals_mean_over_all_orderings():
    rng = np.random.default_rng(7)
    k = 4
    table = rng.normal(size=2**k)
    names = ("a", "b", "c", "d")
    w = 2 ** np.arange(k - 1, -1, -1)

    def V(moved):
        return float(table[sum(w[j] for j, n in enumerate(names) if n in moved)])

    ref = _shapley_permutations(V, names)
    phi = shapley_core(_table_game(table), names)
    for n in names:
        assert_close(phi[n], ref[n], atol=1e-14 * np.max(np.abs(table)), label=n)


def test_shapley_equals_mean_of_stepwise_core_over_all_120_orders_gp11():
    # contract §7 "Order": Shapley = mean over all 120 step-wise orders (|diff| <= 1e-12 max|V|)
    vmax = max(GP11_V0, GP11_V1)
    phi = shapley_core(_oracle_value_fn(GP11_0, GP11_1, FACTORS5, K=GP11_K), FACTORS5)
    acc = {f: np.zeros(1) for f in FACTORS5}
    perms = list(itertools.permutations(FACTORS5))
    for p in perms:
        steps = stepwise_core(_oracle_value_fn(GP11_0, GP11_1, p, K=GP11_K), p)
        for f in FACTORS5:
            acc[f] = acc[f] + steps[f]
    for f in FACTORS5:
        assert_close(phi[f], acc[f] / len(perms), atol=1e-12 * vmax, label=f)


# --------------------------------------------------------------------------------------------- #
# efficiency (GP-19 scaling: 1e-12 max|V| per position, never relative to the P&L)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("k", [1, 2, 5, 8, 10])
def test_efficiency_random_smooth_game(k):
    rng = np.random.default_rng(1000 + k)
    n = 50
    x0 = rng.uniform(50.0, 150.0, size=(k, n))
    x1 = x0 * (1.0 + rng.normal(scale=0.01, size=(k, n)))
    coef = rng.normal(size=(k, n))

    def vf(masks):
        x = np.where(np.asarray(masks)[:, :, None], x1[None], x0[None])  # (m, k, n)
        lin = np.einsum("mkn,kn->mn", x, coef)
        return lin + 1e-3 * np.prod(x[:, : min(k, 3)], axis=1) + np.sqrt(x[:, 0])

    names = tuple(f"x{j}" for j in range(k))
    phi = shapley_core(vf, names)
    vals = vf(_product_rows(k))
    total = sum(phi[nm] for nm in names)
    vmax = np.max(np.abs(vals), axis=0)
    err = np.abs(total - (vals[-1] - vals[0]))
    assert np.all(err <= 1e-12 * vmax), float(np.max(err / vmax))


def test_efficiency_large_values_small_net():
    # GP-19 failure mode: |V| ~ 1e6, net change ~ 1e-3; the tolerance scales with max|V|.
    def vf(masks):
        x = np.where(masks, [1e6 + 1e-3, 2e6 - 5e-4, 3.0], [1e6, 2e6, 3.0])
        return x[:, 0] - 0.5 * x[:, 1] + x[:, 0] * x[:, 2] * 1e-9

    phi = shapley_core(vf, ("a", "b", "c"))
    vals = vf(_product_rows(3))
    total = phi["a"] + phi["b"] + phi["c"]
    assert abs(float(total) - (vals[-1] - vals[0])) <= 1e-12 * np.max(np.abs(vals))


# --------------------------------------------------------------------------------------------- #
# GP-11 point (contract §7): Shapley k = 5 goldens; k = 4 without q leaves the q effect unexplained
# --------------------------------------------------------------------------------------------- #
def test_gp11_oracle_point_values():
    V = _oracle_V(GP11_0, GP11_1, K=GP11_K)
    assert_close(V(set()), GP11_V0, atol=1e-9)
    assert_close(V(set(FACTORS5)), GP11_V1, atol=1e-9)
    assert_close(V(set(FACTORS5)) - V(set()), GP11_FULL, atol=1e-9)


def test_gp11_shapley_k5_goldens_and_efficiency():
    phi = shapley_core(_oracle_value_fn(GP11_0, GP11_1, FACTORS5, K=GP11_K), FACTORS5)
    ref = _shapley_permutations(_oracle_V(GP11_0, GP11_1, K=GP11_K), FACTORS5)
    vmax = max(GP11_V0, GP11_V1)
    for f in FACTORS5:
        assert phi[f].shape == (1,)
        assert_close(phi[f], GP11_SHAPLEY[f], atol=1e-9, label=f"contract {f}")
        assert_close(phi[f], ref[f], atol=1e-12 * vmax, label=f"permutation reference {f}")
    total = sum(phi[f] for f in FACTORS5)
    V = _oracle_V(GP11_0, GP11_1, K=GP11_K)
    full = V(set(FACTORS5)) - V(set())
    assert abs(float(total[0]) - full) <= 1e-12 * vmax


def test_gp11_without_q_sums_to_v_of_listed_factors_not_full():
    # ERRATA GP-11: factors (t, S, sigma, r) telescope to V(S1, sigma1, t1, r1, q0) - V0 = 0.919652,
    # not the full revaluation; the unlisted q effect V1 - V(F) = -0.1676650335 closes the gap.
    f4 = ("t", "S", "sigma", "r")
    phi = shapley_core(_oracle_value_fn(GP11_0, GP11_1, f4, K=GP11_K), f4)
    V = _oracle_V(GP11_0, GP11_1, K=GP11_K)
    total = float(sum(phi[f] for f in f4)[0])
    assert_close(total, 0.919652, atol=1e-6)
    assert_close(total, V(set(f4)) - V(set()), atol=1e-12 * GP11_V1)
    other = V(set(FACTORS5)) - V(set(f4))
    assert_close(other, -0.1676650335, atol=1e-9)
    assert abs(total + other - GP11_FULL) <= 1e-9
    assert abs(total - GP11_FULL) > 0.16  # without the "other" term it does not telescope


def test_gp11_null_factors_get_zero():
    # Same point with r and q not moving: their Shapley values are 0 (|phi| <= 1e-15 max|V|).
    st1 = dict(GP11_1, r=GP11_0["r"], q=GP11_0["q"])
    phi = shapley_core(_oracle_value_fn(GP11_0, st1, FACTORS5, K=GP11_K), FACTORS5)
    vmax = max(GP11_V0, GP11_V1)
    assert abs(float(phi["r"][0])) <= 1e-15 * vmax
    assert abs(float(phi["q"][0])) <= 1e-15 * vmax
    assert abs(float(phi["S"][0])) > 0.1


# --------------------------------------------------------------------------------------------- #
# leading-order agreement with Taylor (contract §7; SPEC §6 A7 validation)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("K,tau,r,q,sig", [(100.0, 0.25, 0.0, 0.0, 0.2), (95.0, 0.5, 0.05, 0.02, 0.3)])
def test_leading_order_agreement_with_taylor(K, tau, r, q, sig):
    # (S, sigma) moves h (2, .01), t, r, q null, k = 5; oracle Greeks at t0.
    hs = np.array([1.0, 0.5, 0.25, 0.125])
    g = O.greeks(100.0, K, tau, r, sig, q, "call")
    e_s2, e_v2, e_s1 = [], [], []
    for h in hs:
        dS, dv = 2.0 * h, 0.01 * h
        st0 = {"t": tau, "S": 100.0, "sigma": sig, "r": r, "q": q}
        st1 = {"t": tau, "S": 100.0 + dS, "sigma": sig + dv, "r": r, "q": q}
        phi = shapley_core(_oracle_value_fn(st0, st1, FACTORS5, K=K), FACTORS5)
        phS, phV = float(phi["S"][0]), float(phi["sigma"][0])
        e_s2.append(phS - (g["delta"] * dS + 0.5 * g["gamma"] * dS**2 + 0.5 * g["vanna"] * dS * dv))
        e_v2.append(phV - (g["vega"] * dv + 0.5 * g["volga"] * dv**2 + 0.5 * g["vanna"] * dS * dv))
        e_s1.append(phS - g["delta"] * dS)
        for f in ("t", "r", "q"):
            assert phi[f][0] == pytest.approx(0.0, abs=1e-15 * 100.0)
    s_s2, s_v2, s_s1 = loglog_slope(hs, e_s2), loglog_slope(hs, e_v2), loglog_slope(hs, e_s1)
    print(f"slopes K={K}: phi_S-2nd {s_s2:.3f}, phi_sigma-2nd {s_v2:.3f}, phi_S-delta {s_s1:.3f}")
    assert 2.85 <= s_s2 <= 3.15
    assert 2.85 <= s_v2 <= 3.15
    assert 1.85 <= s_s1 <= 2.15


# --------------------------------------------------------------------------------------------- #
# shapes and NaN propagation
# --------------------------------------------------------------------------------------------- #
def test_batch_shapes():
    names = ("a", "b")

    def make(shape):
        rng = np.random.default_rng(3)
        table = rng.normal(size=(4,) + shape)
        return _table_game(table)

    out0 = shapley_core(make(()), names)
    assert all(isinstance(v, np.ndarray) and v.shape == () and v.dtype == np.float64 for v in out0.values())
    out1 = shapley_core(make((1,)), names)
    assert all(v.shape == (1,) for v in out1.values())
    out2 = shapley_core(make((3, 4)), names)
    assert all(v.shape == (3, 4) for v in out2.values())


def test_list_return_and_integer_values_are_accepted():
    def vf(masks):
        return [int(r.sum()) for r in masks]  # a plain list of ints

    phi = shapley_core(vf, ("a", "b", "c"))
    for v in phi.values():
        assert v.dtype == np.float64
        assert_close(v, 1.0, rtol=1e-15)


def test_nan_in_any_subset_makes_that_batch_element_nan_only():
    rng = np.random.default_rng(5)
    table = rng.normal(size=(8, 3))
    table[5, 1] = np.nan  # one subset of position 1 failed (engine error)
    phi = shapley_core(_table_game(table), ("a", "b", "c"))
    for v in phi.values():
        assert np.isnan(v[1])
        assert np.all(np.isfinite(v[[0, 2]]))


# --------------------------------------------------------------------------------------------- #
# input validation (ValueError, naming the argument)
# --------------------------------------------------------------------------------------------- #
def _ok(masks):
    return np.zeros(np.asarray(masks).shape[0])


@pytest.mark.parametrize("factors", [
    "tS",                   # a bare string is not a sequence of names
    (),                     # k = 0
    ("a", "a"),             # duplicate
    ("a", ""),              # empty name
    ("a", 1),               # non-str
    tuple(f"f{j}" for j in range(11)),  # k > 10
    None,
])
def test_invalid_factors_raise(factors):
    with pytest.raises(ValueError, match="factors"):
        shapley_core(_ok, factors)


def test_non_callable_raises():
    with pytest.raises(ValueError, match="value_of_subsets"):
        shapley_core(np.zeros(4), ("a", "b"))


@pytest.mark.parametrize("bad", [
    lambda m: 1.0,                                        # 0-d
    lambda m: np.zeros(3),                                # wrong leading length
    lambda m: np.zeros((2, 4)),                           # leading axis is not the subset axis
    lambda m: np.where(np.asarray(m)[:, 0], np.inf, 0.0),  # +inf
    lambda m: np.full(m.shape[0], -np.inf),               # -inf
    lambda m: np.array(["x"] * m.shape[0]),               # non-numeric
    lambda m: np.zeros(m.shape[0], dtype=complex),        # complex
    lambda m: None,
])
def test_invalid_value_function_output_raises(bad):
    with pytest.raises(ValueError, match="value_of_subsets"):
        shapley_core(bad, ("a", "b"))


def test_factors_may_be_any_sequence_of_names():
    phi = shapley_core(lambda m: np.asarray(m, float) @ [1.0, 2.0], ["alpha", "beta"])
    assert tuple(phi) == ("alpha", "beta")
    assert_close(phi["beta"], 2.0, rtol=1e-15)


# ============================================================================================= #
# book-level shapley_attribution (part B)
# ============================================================================================= #
COMP = {"t": "time", "S": "spot", "sigma": "vol", "r": "rate", "q": "div"}


def _gp11_book(qty=1.0, mult=1.0, pid="GP11"):
    return Book.from_arrays(position_id=[pid], instrument_id=["G-C-95"], underlying_id="G",
                            quantity=qty, multiplier=mult, as_of=B.T_THU, right="call", strike=95.0,
                            expiry_at=[B.instant_after(B.T_THU, 0.5)])


def _gp11_snaps(r1=0.051):
    s0 = MarketSnapshot(B.T_THU, {"G": 100.0}, 0.05, div_yield={"G": 0.02},
                        implied_vol={"G-C-95": 0.30}, source="GP-11 t0")
    s1 = MarketSnapshot(B.T_FRI, {"G": 101.0}, r1, div_yield={"G": 0.025},
                        implied_vol={"G-C-95": 0.31}, source="GP-11 t1")
    return s0, s1


def _book_telescopes(rv, N, label=""):
    vmax = np.maximum(np.abs(rv.V0), np.abs(rv.V1)) * np.abs(N)
    err = np.abs(sum(rv.components.values()) - rv.full)
    print(f"{label}: telescoping error / (max|V| |N|) = {np.max(err / vmax):.2e}")
    assert np.all(err <= 1e-12 * vmax)


def test_book_shapley_gp11_goldens_and_efficiency():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    rv = shapley_attribution(book, st)
    assert rv.method == "shapley" and rv.order_or_factors == FACTORS5
    assert tuple(rv.components) == ("time", "spot", "vol", "rate", "div")
    # in-test permutation reference at the exact states
    s0 = {"t": float(st.tau0[0]), "S": 100.0, "sigma": 0.30, "r": 0.05, "q": 0.02}
    s1 = {"t": float(st.tau1[0]), "S": 101.0, "sigma": 0.31, "r": 0.051, "q": 0.025}
    ref = _shapley_permutations(_oracle_V(s0, s1, K=GP11_K), FACTORS5)
    for f in FACTORS5:
        assert rv.components[COMP[f]].shape == (1,)
        assert_close(rv.components[COMP[f]], GP11_SHAPLEY[f], atol=1e-9, label=f)
        assert_close(rv.components[COMP[f]], ref[f], atol=1e-12 * GP11_V1, label=f"oracle {f}")
    assert_close(rv.full, GP11_FULL, atol=1e-9)
    _book_telescopes(rv, book.units, "GP-11 shapley")
    assert int(rv.flags[0]) == 0


def test_book_shapley_without_q_reports_other():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    rv = shapley_attribution(book, st, factors=("t", "S", "sigma", "r"))
    assert tuple(rv.components) == ("time", "spot", "vol", "rate", "other")
    assert_close(rv.components["other"], -0.1676650335, atol=1e-9)
    assert_close(sum(rv.components[COMP[f]] for f in ("t", "S", "sigma", "r")), 0.919652, atol=1e-6)
    _book_telescopes(rv, book.units, "GP-11 shapley without q")
    assert has_flag(rv.flags, "unlisted_factor_moved").tolist() == [True]


def test_book_shapley_equals_mean_of_the_120_stepwise_orders():
    book = _gp11_book(qty=-2.0, mult=100.0)
    st = factor_states(book, *_gp11_snaps())
    phi = shapley_attribution(book, st)
    acc = {COMP[f]: 0.0 for f in FACTORS5}
    for p in itertools.permutations(FACTORS5):
        rv = stepwise_attribution(book, st, order=p)
        for c in acc:
            acc[c] = acc[c] + rv.components[c]
    vmax = max(GP11_V0, GP11_V1) * 200.0
    diff = max(abs(float(phi.components[c][0] - acc[c][0] / 120.0)) for c in acc)
    print(f"|Shapley - mean of 120 step-wise orders| = {diff:.2e} (max|V||N| {vmax:.1f})")
    assert diff <= 1e-12 * vmax


def test_book_shapley_null_factor():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps(r1=0.05))
    rv = shapley_attribution(book, st)
    print(f"null rate phi = {float(rv.components['rate'][0])!r}")
    assert abs(float(rv.components["rate"][0])) <= 1e-15 * max(GP11_V0, GP11_V1)


@pytest.mark.parametrize("K,tau,r,q,sig", [(100.0, 0.25, 0.0, 0.0, 0.2), (95.0, 0.5, 0.05, 0.02, 0.3)])
def test_book_leading_order_agreement_with_taylor(K, tau, r, q, sig):
    # (S, sigma) moves h (2, .01), t, r, q null (synthetic states: tau1 = tau0), k = 5
    hs = np.array([1.0, 0.5, 0.25, 0.125])
    g = O.greeks(100.0, K, tau, r, sig, q, "call")
    book = Book.from_arrays(position_id=["P"], instrument_id=["L-C"], underlying_id="L", quantity=1.0,
                            multiplier=1.0, as_of=B.T_THU, right="call", strike=K,
                            expiry_at=[B.instant_after(B.T_THU, tau)])
    e_s2, e_v2, e_s1 = [], [], []
    for h in hs:
        dS, dv = 2.0 * h, 0.01 * h
        s0 = MarketSnapshot(B.T_THU, {"L": 100.0}, r, div_yield={"L": q}, implied_vol={"L-C": sig})
        s1 = MarketSnapshot(B.T_FRI, {"L": 100.0 + dS}, r, div_yield={"L": q},
                            implied_vol={"L-C": sig + dv})
        st = factor_states(book, s0, s1)
        st = dataclasses.replace(st, tau1=st.tau0)
        rv = shapley_attribution(book, st)
        phS, phV = float(rv.components["spot"][0]), float(rv.components["vol"][0])
        e_s2.append(phS - (g["delta"] * dS + 0.5 * g["gamma"] * dS**2 + 0.5 * g["vanna"] * dS * dv))
        e_v2.append(phV - (g["vega"] * dv + 0.5 * g["volga"] * dv**2 + 0.5 * g["vanna"] * dS * dv))
        e_s1.append(phS - g["delta"] * dS)
        for c in ("time", "rate", "div"):
            assert abs(float(rv.components[c][0])) <= 1e-15 * 100.0
    s_s2, s_v2, s_s1 = loglog_slope(hs, e_s2), loglog_slope(hs, e_v2), loglog_slope(hs, e_s1)
    print(f"book slopes K={K}: phi_S-2nd {s_s2:.3f}, phi_sigma-2nd {s_v2:.3f}, phi_S-delta {s_s1:.3f}")
    assert 2.85 <= s_s2 <= 3.15
    assert 2.85 <= s_v2 <= 3.15
    assert 1.85 <= s_s1 <= 2.15


def test_book_shapley_four_leg_and_near_zero_structure():
    for book in (B.four_leg_book(B.T_THU), B.four_leg_near_zero_book(B.T_THU)):
        st = factor_states(book, *B.four_leg_snapshots())
        rv = shapley_attribution(book, st)
        _book_telescopes(rv, book.units, "four-leg shapley")
        scale = float(np.sum(np.abs(book.units * rv.V0)))
        net = float(np.sum(rv.full))
        assert abs(float(np.sum(sum(rv.components.values()))) - net) <= 1e-12 * scale
        E = float(book.units[4])
        assert_close(rv.components["spot"][4], E * (100.3 - 100.0), rtol=1e-12)
        for c in ("time", "vol", "rate", "div"):
            assert abs(float(rv.components[c][4])) <= 1e-15 * abs(E) * 100.3


def test_book_shapley_model_parameter_rows():
    at = B.instant_after(B.T_THU, 0.5)
    book = Book.from_arrays(
        position_id=["BS", "ME", "HE"], instrument_id=["M-BS", "M-ME", "M-HE"], underlying_id="M",
        quantity=[1.0, 2.0, -1.0], as_of=B.T_THU, right=["call", "call", "put"],
        strike=[100.0, 105.0, 95.0], expiry_at=[at] * 3)
    pol = PricingPolicy(by_position={"ME": B.merton_spec(), "HE": B.heston_spec()})
    s0 = MarketSnapshot(B.T_THU, {"M": 100.0}, 0.03, div_yield={"M": 0.01},
                        implied_vol={"M-BS": 0.2, "M-ME": 0.3, "M-HE": 0.4})
    s1 = MarketSnapshot(B.T_FRI, {"M": 101.0}, 0.031, div_yield={"M": 0.011},
                        implied_vol={"M-BS": 0.21, "M-ME": 0.5, "M-HE": 0.6})
    st = factor_states(book, s0, s1, policy=pol)
    rv = shapley_attribution(book, st, policy=pol)
    vmax = np.maximum(np.abs(rv.V0), np.abs(rv.V1)) * np.abs(book.units)
    print(f"model rows: Shapley vol {rv.components['vol'][1:]!r}")
    assert np.all(np.abs(rv.components["vol"][1:]) <= 1e-15 * vmax[1:])
    assert has_flag(rv.flags, "model_state_frozen").tolist() == [False, True, True]
    _book_telescopes(rv, book.units, "mixed-model shapley")


def test_book_shapley_monte_carlo_seeds():
    book = _gp11_book(pid="MC")
    pol = PricingPolicy(european=PricerSpec("monte_carlo", {"n_paths": 2000}))
    st = factor_states(book, *_gp11_snaps(), policy=pol)
    a = shapley_attribution(book, st, policy=pol, seed=None)
    assert a.diagnostics["seed_drawn"] is True and isinstance(a.diagnostics["seed"], int)
    _book_telescopes(a, book.units, "MC shapley seed=None")
    b = shapley_attribution(book, st, policy=pol, seed=a.diagnostics["seed"])
    for c in a.components:
        assert_close(b.components[c], a.components[c], rtol=1e-15, atol=1e-300)
    g = shapley_attribution(book, st, policy=pol, seed=np.random.default_rng(11))
    assert g.diagnostics["seed_from_generator"] is True and isinstance(g.diagnostics["seed"], int)
    _book_telescopes(g, book.units, "MC shapley Generator seed")
    assert has_flag(a.flags, "monte_carlo").tolist() == [True]
    assert a.diagnostics["crn"] is True and list(a.diagnostics["position_seeds"]) == ["MC"]


def test_book_shapley_engine_failure_in_one_subset_only():
    # American put whose t1 IV is tiny: every subset with sigma at t1 fails in the engine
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
    rv = shapley_attribution(book, st, policy=pol)
    for c, v in rv.components.items():
        assert np.isnan(v[0]) and np.isfinite(v[1]), c
    assert has_flag(rv.flags, "engine_error").tolist() == [True, False]


def test_book_shapley_validation():
    book = _gp11_book()
    st = factor_states(book, *_gp11_snaps())
    for bad in (("t", "t"), ("t", "x"), (), "tS", None):
        with pytest.raises(ValueError, match="factors"):
            shapley_attribution(book, st, factors=bad)
    full = full_revaluation(book, st)
    assert full.method == "full"


def test_book_shapley_efficiency_scale_is_the_largest_subset_value_deep_otm():
    """Review R2-F3: efficiency is exact to rounding of the LARGEST subset value max_A |V(A)|.

    A deep-OTM short-dated put whose intermediate subset values (e.g. the t1 vol at the t0 tau)
    are ~1e10 times both endpoints V0 and V1: the efficiency error is a few ulps of max_A |V(A)|,
    which can exceed 1e-12·max(|V0|, |V1|) (the GP-19 scale written in the contract) without any
    economic effect. The bound pinned here uses the subset scale; max_A |V(A)| comes from the
    independent oracle over all 32 subset states built in-test (never from the code under test).
    """
    book = Book.from_arrays(position_id=["P"], instrument_id=["I"], underlying_id="U", quantity=1.0,
                            multiplier=1.0, as_of=B.T_FRI, right="put", strike=41.3, expiry=0.037)
    s0 = MarketSnapshot(B.T_FRI, {"U": 100.0}, -0.005, div_yield={"U": 0.03}, implied_vol={"I": 0.2864})
    s1 = MarketSnapshot(B.T_MON, {"U": 97.0}, 0.002, div_yield={"U": 0.028}, implied_vol={"I": 0.3037})
    rv = shapley_attribution(book, factor_states(book, s0, s1, tau_source="roll"))
    # independent subset values: (tau, S, sigma, r, q) at t0 / t1 in FACTORS order, roll tau1 = tau0 - 3/365
    t0_state = (0.037, 100.0, 0.2864, -0.005, 0.03)
    t1_state = (0.037 - 3.0 / 365.0, 97.0, 0.3037, 0.002, 0.028)
    vals = []
    for row in itertools.product([False, True], repeat=5):
        tau, S, sig, r, q = (b if on else a for a, b, on in zip(t0_state, t1_state, row))
        vals.append(O.price(S, 41.3, tau, r, sig, q, "put"))
    vals = np.array(vals)
    vmax_subsets = float(np.max(np.abs(vals)))
    vmax_ends = max(abs(vals[0]), abs(vals[-1]))
    assert vmax_subsets > 1e6 * vmax_ends              # the case really exercises the scale gap
    assert_close(rv.V0, vals[0], rtol=1e-6)            # deep-OTM tail: CDF implementations differ at ~1e-8
    assert_close(rv.V1, vals[-1], rtol=1e-6)
    err = abs(math.fsum(float(v[0]) for v in rv.components.values()) - float(rv.full[0]))
    assert err <= 1e-12 * vmax_subsets * 1.0            # |N| = 1
    for v in rv.components.values():
        assert np.isfinite(v[0])
