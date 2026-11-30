"""HE-G3: characteristic-function table caching of ``heston.price_grid`` (contract HE4, §4.2, Appendix C F3).

A CF-table pass is one evaluation of C(u), D(u) of both Gil-Pelaez integrands on one node set
(``heston._cf_tables``, looked up as a module global so a counter can be monkeypatched in):
(a) the counter equals ``diagnostics["n_cf_table_passes"]``;
(b) prices only: per T group, passes = 1 + ``n_refinements[T]`` (each adaptive doubling is a new node set),
    bounded by 1 + the refinement cap and independent of the 6150 S x K x v0 elements;
(c) greeks=True adds exactly 2 passes per bumped quantity among T, kappa, theta, xi, rho (10 per T group)
    and none for the S, r, q, v0 bumps; the same count holds on a 2 x 2 x 1 grid;
(d) a repeated call is bitwise identical.
"""
from __future__ import annotations

import numpy as np
import pytest

from dlab.models import heston
from dlab.models.heston import HestonParams

P = HestonParams(kappa=2.0, theta=0.04, xi=0.5, rho=-0.7, v0=0.03)
R, Q = 0.03, 0.01


@pytest.fixture
def counter(monkeypatch):
    calls = []
    orig = heston._cf_tables

    def counting(u, T, p4):
        calls.append((float(T), tuple(p4), int(np.size(u))))
        return orig(u, T, p4)

    monkeypatch.setattr(heston, "_cf_tables", counting)
    return calls


def _big_grid():
    S = np.linspace(80.0, 120.0, 41)[:, None, None]
    K = np.linspace(60.0, 140.0, 50)[None, :, None]
    V = np.array([0.01, 0.04, 0.09])[None, None, :]
    return S, K, V


@pytest.mark.parametrize("T", [0.25, 1.0])
def test_prices_one_pass_per_node_set_independent_of_elements(counter, T):
    S, K, V = _big_grid()
    res = heston.price_grid(S, K, T, R, Q, params=P, v0=V)
    assert res.price.shape == (41, 50, 3)
    d = res.diagnostics
    n_ref = d["n_refinements"][T]
    assert d["n_cf_table_passes"] == len(counter) == 1 + n_ref
    assert 1 <= 1 + n_ref <= 1 + heston._MAX_REFINE
    assert np.all(d["quad_converged"])
    # every pass is for the group's own (T, kappa, theta, xi, rho)
    assert {c[:2] for c in counter} == {(T, (P.kappa, P.theta, P.xi, P.rho))}


def test_several_T_groups_add_their_own_passes(counter):
    Ts = np.array([0.25, 1.0, 0.25, 2.0])
    res = heston.price_grid(100.0, np.array([[90.0], [110.0]]), Ts, R, Q, params=P)
    d = res.diagnostics
    assert set(d["n_refinements"]) == {0.25, 1.0, 2.0}
    assert d["n_cf_table_passes"] == len(counter) == sum(1 + n for n in d["n_refinements"].values())


@pytest.mark.parametrize("shape", [(5, 4, 3), (2, 2, 1)])
def test_greeks_add_two_passes_per_table_bump(counter, shape):
    nK, nS, nV = shape
    K = np.linspace(80.0, 120.0, nK)[:, None, None]
    S = np.linspace(90.0, 110.0, nS)[None, :, None]
    V = np.array([0.02, 0.03, 0.05][:nV])[None, None, :]
    T = 0.5
    base = heston.price_grid(S, K, T, R, Q, params=P, v0=V)
    n0 = len(counter)
    assert n0 == base.diagnostics["n_cf_table_passes"] == 1 + base.diagnostics["n_refinements"][T]
    res = heston.price_grid(S, K, T, R, Q, params=P, v0=V, greeks=True)
    passes = len(counter) - n0
    assert res.diagnostics["n_cf_table_passes"] == passes
    assert res.diagnostics["n_refinements"] == base.diagnostics["n_refinements"]
    assert passes == n0 + 10
    # the extra passes are the T legs and the kappa, theta, xi, rho legs: two each, none at the base state
    extra = counter[n0 + n0:]
    base_state = (T, (P.kappa, P.theta, P.xi, P.rho))
    assert len(extra) == 10 and all(c[:2] != base_state for c in extra)
    Ts = sorted({c[0] for c in extra if c[0] != T})
    assert len(Ts) == 2 and Ts[0] < T < Ts[1]
    for i in range(4):
        vals = sorted({c[1][i] for c in extra if c[1][i] != base_state[1][i]})
        assert len(vals) == 2, (i, vals)


def test_greek_pass_count_is_the_same_on_a_tiny_grid(counter):
    T = 0.5
    small = heston.price_grid(np.array([95.0, 105.0]), np.array([[90.0], [110.0]]), T, R, Q, params=P,
                              greeks=True)
    big = heston.price_grid(np.linspace(90, 110, 4)[None, :, None], np.linspace(80, 120, 5)[:, None, None], T,
                            R, Q, params=P, v0=np.array([0.02, 0.03, 0.05]), greeks=True)
    for res in (small, big):
        d = res.diagnostics
        assert d["n_cf_table_passes"] == 1 + d["n_refinements"][T] + 10


def test_repeated_call_is_bitwise_identical():
    S, K, V = _big_grid()
    a = heston.price_grid(S[::8], K[:, ::7], 0.5, R, Q, params=P, v0=V, greeks=True)
    b = heston.price_grid(S[::8], K[:, ::7], 0.5, R, Q, params=P, v0=V, greeks=True)
    np.testing.assert_array_equal(a.price, b.price)
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon"):
        np.testing.assert_array_equal(getattr(a.greeks, f), getattr(b.greeks, f))
    for k in a.greeks.extras:
        np.testing.assert_array_equal(a.greeks.extras[k], b.greeks.extras[k])
    assert a.diagnostics["n_cf_table_passes"] == b.diagnostics["n_cf_table_passes"]


def test_xi_zero_prices_need_no_table_pass(counter):
    p0 = P.replace(xi=0.0)
    res = heston.price_grid(100.0, np.array([90.0, 110.0]), 0.5, R, Q, params=p0)
    assert res.diagnostics["n_cf_table_passes"] == 0 == len(counter)
