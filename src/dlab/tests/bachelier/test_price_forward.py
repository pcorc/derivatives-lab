"""Forward-space Bachelier prices (Phase 8 contract §2.2 BA-G1 … BA-G6; builder B1, gate G1a).

Goldens come from ``dlab.tests._p8_oracle.bachelier`` (closed forms, the naive textbook form and an independent
quadrature of the payoff against the normal density) and from ``_p5_oracle.bachelier``; never from the code under
test. The contract's printed digits are documentation; the tests recompute.

Sources: SPEC_bachelier_1900 §3.0-§3.2, §9.1, §9.2; catalog BA.C01; ERRATA BA-12, BA-23; contract §0.3 BA1, BA3,
BA4, §2.1, §2.2.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from dlab.models import bachelier
from dlab.tests import _p5_oracle
from dlab.tests._helpers import assert_close
from dlab.tests._p8_oracle import bachelier as O


def _pf(*a, **k):
    return bachelier.price_forward(*a, **k).price


# --------------------------------------------------------------------------------------------- #
# BA-G1 … BA-G3 goldens
# --------------------------------------------------------------------------------------------- #
def test_ba_g1_atm_forward_price_is_phi0_sigma_T():
    assert_close(_pf(0.0, 0.0, 1.0, 1.0), 1.0 / math.sqrt(2.0 * math.pi), rtol=1e-14)
    assert_close(_pf(0.0, 0.0, 1.0, 1.0), O.recompute("BA-G1")["call"], rtol=1e-14)
    assert_close(_pf(3.0, 3.0, 4.0, 2.5, "put"), 2.5 * 2.0 / math.sqrt(2.0 * math.pi), rtol=1e-14)


def test_ba_g2_gv_me_26_and_atm_put_match_both_oracles():
    g = O.recompute("BA-G2")
    assert_close(_pf(100.0, 1.0, 1.0, 100.0), g["call"], rtol=1e-12)
    assert_close(_pf(100.0, 100.0, 1.0, 100.0, "put"), g["put"], rtol=1e-12)
    # the Phase 5 oracle (naive textbook form, r = 0) and the quadrature reference
    assert_close(_pf(100.0, 1.0, 1.0, 100.0), _p5_oracle.bachelier(100.0, 1.0, 1.0, 0.0, 100.0), rtol=1e-12)
    assert_close(_pf(100.0, 100.0, 1.0, 100.0, "put"),
                 _p5_oracle.bachelier(100.0, 100.0, 1.0, 0.0, 100.0, "put"), rtol=1e-12)
    assert_close(_pf(100.0, 1.0, 1.0, 100.0), O.price_quad(100.0, 1.0, 1.0, 100.0), rtol=1e-12)


def test_ba_g3_negative_forward_and_strike():
    g = O.recompute("BA-G3")
    assert_close(_pf(-0.5, -1.0, 1.0, 0.8), g["call"], rtol=1e-13)
    assert_close(_pf(-0.5, -1.0, 1.0, 0.8, "put"), g["put"], rtol=1e-13)
    assert_close(_pf(-0.5, -1.0, 1.0, 0.8), O.price_quad(-0.5, -1.0, 1.0, 0.8), rtol=1e-13)
    assert_close(_pf(-0.5, -1.0, 1.0, 0.8, "put"), O.price_quad(-0.5, -1.0, 1.0, 0.8, "put"), rtol=1e-13)


_LATTICE = [(F, F - d * s * math.sqrt(T), T, s, right)
            for F, d, T, s, right in itertools.product((-1.0, 0.0, 0.02, 100.0), (-5.0, -2.0, -0.3, 0.0, 0.7, 4.0),
                                                       (1.0 / 365.0, 0.5, 7.0), (0.003, 0.4, 25.0), ("call", "put"))]


def test_prices_match_the_quadrature_and_naive_references_on_a_lattice():
    F, K, T, s, r = (np.array(c) for c in zip(*_LATTICE))
    got = bachelier.price_forward(F, K, T, s, r).price
    quad = np.array([O.price_quad(*c) for c in _LATTICE])
    naive = np.array([O.price_naive(*c) for c in _LATTICE])
    sT = s * np.sqrt(T)
    # relative to the price (the OTM side is computed directly), floored at eps-level absolute in sigma_T
    assert_close(got, quad, rtol=2e-13, atol=0.0, label="vs quadrature")
    assert_close(got, naive, rtol=1e-12, label="vs naive (|d| <= 5)")
    assert np.all(got >= 0.0) and np.all(got <= np.abs(F - K) + sT)


# --------------------------------------------------------------------------------------------- #
# BA-G4 parity, BA-G5 translation / homogeneity, BA-G6 shape
# --------------------------------------------------------------------------------------------- #
def test_ba_g4_forward_put_call_parity():
    F, K, T, s, _ = (np.array(c) for c in zip(*_LATTICE))
    C = bachelier.price_forward(F, K, T, s, "call").price
    P = bachelier.price_forward(F, K, T, s, "put").price
    scale = np.maximum(1.0, np.maximum(np.abs(F), np.abs(K)))
    err = np.abs((C - P) - (F - K)) / scale
    assert np.all(err <= 1e-12), err.max()


def test_ba_g5_translation_invariance_and_degree_one_homogeneity():
    rng = np.random.default_rng(20261130)
    F = rng.uniform(-5.0, 5.0, 200)
    K = F + rng.normal(0.0, 1.5, 200)
    T = rng.uniform(0.05, 3.0, 200)
    s = rng.uniform(0.1, 2.0, 200)
    shift = rng.uniform(-50.0, 50.0, 200)
    lam = rng.uniform(0.1, 20.0, 200)
    for right in ("call", "put"):
        base = bachelier.price_forward(F, K, T, s, right).price
        # translation (BA-23 renames the spec's "homogeneity" C(F+s, K+s) = C(F, K)); the shift is exact in floats
        # only up to the rounding of F + s and K + s, so compare relative to max(price, eps (|F| + |s|) / sigma_T)
        trans = bachelier.price_forward(F + shift, K + shift, T, s, right).price
        tol = 1e-12 * np.maximum(base, 1.0) + 64 * np.finfo(float).eps * (np.abs(F) + np.abs(shift) + np.abs(K))
        assert np.all(np.abs(trans - base) <= tol), right
        homo = bachelier.price_forward(lam * F, lam * K, T, lam * s, right).price
        assert_close(homo, lam * base, rtol=1e-12, label=f"homogeneity {right}")


def test_ba_g6_monotone_in_sigma_and_convex_in_strike():
    sig = np.linspace(0.0, 3.0, 61)
    for F, K in ((0.0, 0.5), (1.0, 1.0), (2.0, -1.0)):
        for right in ("call", "put"):
            c = bachelier.price_forward(F, K, 0.75, sig, right).price
            assert np.all(np.diff(c) >= 0.0), (F, K, right)
    Kl = np.linspace(-3.0, 3.0, 121)
    for right in ("call", "put"):
        c = bachelier.price_forward(0.2, Kl, 1.0, 0.9, right).price
        assert np.all(np.diff(c, 2) >= 0.0), right
        dc = np.diff(c)
        assert np.all(dc <= 0.0) if right == "call" else np.all(dc >= 0.0)


# --------------------------------------------------------------------------------------------- #
# labels, diagnostics, R1
# --------------------------------------------------------------------------------------------- #
def test_measure_model_id_and_diagnostics():
    res = bachelier.price_forward(0.3, 0.1, 2.0, 0.5)
    assert res.measure == "Q-model:bachelier" and res.model_id == "bachelier:forward"
    assert res.greeks is None and res.stderr is None
    d = res.diagnostics
    assert d["greek_space"] == "forward" and d["discounted"] is False
    assert d["codes"] == "ok" and isinstance(d["codes"], str)
    assert d["n_underflow"] == 0 and d["n_degenerate"] == 0 and d["n_overflow"] == 0
    assert "price units per sqrt(year)" in d["units"]["sigma_n"]
    assert "warnings" not in d


def test_r1_shapes():
    assert isinstance(_pf(1.0, 0.9, 1.0, 0.2), float)
    assert isinstance(_pf(np.float64(1.0), np.array(0.9), 1, 0.2), float)
    one = bachelier.price_forward([1.0], 0.9, 1.0, 0.2, greeks=True)
    assert isinstance(one.price, np.ndarray) and one.price.shape == (1,)
    assert one.greeks.delta.shape == (1,) and one.greeks.extras["dual_delta"].shape == (1,)
    assert one.diagnostics["codes"].shape == (1,)
    grid = bachelier.price_forward(np.linspace(-1, 1, 5)[:, None], np.array([0.0, 0.5, 1.0]), 1.0, 0.3,
                                   right=["call", "put", "call"])
    assert grid.price.shape == (5, 3) and grid.diagnostics["codes"].shape == (5, 3)
    put_col = bachelier.price_forward(np.linspace(-1, 1, 5), 0.5, 1.0, 0.3, "put").price
    assert_close(grid.price[:, 1], put_col, rtol=1e-15)
    empty = bachelier.price_forward(np.array([]), 0.0, 1.0, 0.2)
    assert empty.price.shape == (0,)


def test_nan_propagates_per_cell_with_a_code():
    res = bachelier.price_forward(np.array([1.0, np.nan, 1.0]), np.array([0.5, 0.5, np.nan]), 1.0, 0.2,
                                  greeks=True)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1:]).all()
    assert list(res.diagnostics["codes"]) == ["ok", "nan_input", "nan_input"]
    assert np.isnan(res.greeks.delta[1:]).all() and np.isfinite(res.greeks.delta[0])


def test_values_beyond_the_double_range_are_nan_with_overflow_code():
    res = bachelier.price_forward(np.array([1e308, 1.0]), np.array([-1e308, 0.5]), 1.0, 0.2, greeks=True)
    assert np.isnan(res.price[0]) and np.isfinite(res.price[1])
    assert list(res.diagnostics["codes"]) == ["overflow", "ok"] and res.diagnostics["n_overflow"] == 1
    assert np.isnan(res.greeks.gamma[0])


@pytest.mark.parametrize("right", ["call", "put"])
def test_price_bounds(right):
    F = np.linspace(-2.0, 2.0, 41)
    c = bachelier.price_forward(F, 0.1, 0.5, 0.7, right).price
    w = 1.0 if right == "call" else -1.0
    intrinsic = np.maximum(w * (F - 0.1), 0.0)
    assert np.all(c >= intrinsic) and np.all(c <= intrinsic + 0.7 * math.sqrt(0.5) / math.sqrt(2 * math.pi) + 1e-15)
