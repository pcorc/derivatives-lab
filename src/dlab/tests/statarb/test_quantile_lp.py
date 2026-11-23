"""Sparse quantile-regression LP (plan Phase 1, IMPLEMENTATION_PLAN §1.2 "dense quantile LP").

Defect 4: ``quantile_hedge_ratio`` built a dense n x (2 + 2n) equality matrix plus two dense n x n
identities -- O(n^2) memory (n = 20000 needs 6.4 GB for A_eq alone). The fix builds A_eq sparse.

Golden values: the dense formulation solved here with a different HiGHS algorithm, a brute-force
enumeration of all two-point interpolating lines (an optimal LP vertex interpolates p = 2 points,
Koenker & Bassett 1978), and the subgradient quantile property of the fit.
"""
from __future__ import annotations

import time
import tracemalloc
import warnings

import numpy as np
import pytest
from scipy.optimize import linprog

from dlab.statarb import quantile_hedge_ratio
from dlab.tests._helpers import assert_close, independent_seeds


def _pinball(r, tau):
    return np.where(r >= 0.0, tau * r, (tau - 1.0) * r)


def _dense_lp(y, x, tau):
    """The original dense primal LP, solved with dual simplex (independent of the code's path)."""
    n = y.size
    c = np.concatenate([[0.0, 0.0], np.full(n, tau), np.full(n, 1.0 - tau)])
    A = np.zeros((n, 2 + 2 * n))
    A[:, 0] = 1.0
    A[:, 1] = x
    A[:, 2:2 + n] = np.eye(n)
    A[:, 2 + n:] = -np.eye(n)
    bounds = [(None, None), (None, None)] + [(0, None)] * (2 * n)
    res = linprog(c, A_eq=A, b_eq=y, bounds=bounds, method="highs-ds")
    assert res.success, res.message
    return float(res.x[0]), float(res.x[1]), float(res.fun) / n


def _brute_force(y, x, tau):
    """Minimum pinball loss over all lines through two data points (contains an LP optimum)."""
    i, j = np.triu_indices(y.size, 1)
    keep = x[i] != x[j]
    i, j = i[keep], j[keep]
    b = (y[j] - y[i]) / (x[j] - x[i])
    a = y[i] - b * x[i]
    loss = _pinball(y[None, :] - a[:, None] - b[:, None] * x[None, :], tau).mean(axis=1)
    order = np.argsort(loss)
    return a[order[0]], b[order[0]], loss[order[0]], loss[order[1]]


def _sample(n, rng, heavy=True):
    x = rng.standard_normal(n) * 10.0 + 50.0
    eps = rng.standard_t(3, n) if heavy else rng.standard_normal(n)
    return 2.0 + 0.8 * x + eps * (1.0 + 0.02 * (x - 50.0)), x   # heteroskedastic: tails fan out


@pytest.mark.parametrize("n", [2000])
def test_constraint_matrix_memory_is_not_quadratic(n):
    """Defect 4: peak traced allocation at n = 2000 stays far below the 64 MB that the dense
    n x (2 + 2n) float64 A_eq alone needs (the old code peaked above it)."""
    (g,) = independent_seeds(1, base=61)
    y, x = _sample(n, g)
    dense_bytes = n * (2 + 2 * n) * 8
    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    try:
        base, _ = tracemalloc.get_traced_memory()
        tracemalloc.reset_peak()
        quantile_hedge_ratio(y, x, tau=0.3)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        if not was_tracing:
            tracemalloc.stop()
    used = peak - base
    assert used < dense_bytes / 8, (
        f"peak {used / 2**20:.1f} MiB vs dense A_eq {dense_bytes / 2**20:.1f} MiB")


@pytest.mark.crossval
@pytest.mark.parametrize("tau", [0.1, 0.37, 0.5, 0.9])
def test_sparse_lp_matches_dense_formulation(tau):
    """Defect 4: the sparse build solves the same LP as the dense formulation (n = 41, so tau*n is
    never an integer and the optimum is unique almost surely)."""
    for g in independent_seeds(3, base=62):
        y, x = _sample(41, g)
        a_d, b_d, loss_d = _dense_lp(y, x, tau)
        res = quantile_hedge_ratio(y, x, tau=tau)
        assert_close(res["pinball_loss"], loss_d, atol=1e-12, rtol=1e-9, label="loss")
        assert_close(res["beta"], b_d, atol=1e-9, rtol=1e-8, label="beta")
        assert_close(res["alpha"], a_d, atol=1e-8, rtol=1e-8, label="alpha")
        for method in ("highs", "highs-ds"):
            alt = quantile_hedge_ratio(y, x, tau=tau, method=method)
            assert_close(alt["beta"], b_d, atol=1e-9, rtol=1e-8, label=f"beta {method}")


@pytest.mark.crossval
@pytest.mark.parametrize("tau", [0.05, 0.5, 0.95])
def test_lp_matches_brute_force_two_point_enumeration(tau):
    """The LP optimum equals the best line through two data points (pinball loss recomputed
    independently from the residuals)."""
    for g in independent_seeds(2, base=63):
        y, x = _sample(31, g)
        a_bf, b_bf, loss_bf, loss_2nd = _brute_force(y, x, tau)
        assert loss_2nd - loss_bf > 1e-9      # unique optimum on this sample
        res = quantile_hedge_ratio(y, x, tau=tau)
        loss = float(_pinball(y - res["alpha"] - res["beta"] * x, tau).mean())
        assert_close(loss, loss_bf, atol=1e-12, rtol=1e-9, label="recomputed loss")
        assert_close(res["pinball_loss"], loss_bf, atol=1e-12, rtol=1e-9, label="reported loss")
        assert_close(res["beta"], b_bf, atol=1e-9, rtol=1e-8, label="beta")
        assert_close(res["alpha"], a_bf, atol=1e-8, rtol=1e-8, label="alpha")


@pytest.mark.invariant
@pytest.mark.parametrize("tau", [0.1, 0.5, 0.75])
def test_quantile_subgradient_property(tau):
    """With an intercept, #(r < 0) <= tau n <= #(r <= 0) at the optimum (Koenker-Bassett)."""
    (g,) = independent_seeds(1, base=64)
    y, x = _sample(500, g)
    res = quantile_hedge_ratio(y, x, tau=tau)
    r = y - res["alpha"] - res["beta"] * x
    eps = 1e-8 * np.max(np.abs(y))
    n_neg = int(np.sum(r < -eps))
    n_le = int(np.sum(r <= eps))
    assert n_neg <= tau * r.size <= n_le, (n_neg, tau * r.size, n_le)


@pytest.mark.slow
def test_large_n_runs_comfortably():
    """Defect 4: n = 20000 (dense A_eq would be 6.4 GB) solves in seconds and recovers beta.
    Marked slow (review r0[6]): 0.6 s unloaded but 3-5 s measured under parallel load, at the
    AGENTS 5 s threshold; the n = 2000 memory test is the fast regression guard."""
    (g,) = independent_seeds(1, base=65)
    y, x = _sample(20_000, g)
    t = time.perf_counter()
    res = quantile_hedge_ratio(y, x, tau=0.5)
    elapsed = time.perf_counter() - t
    # median slope: 0.8 exactly (median of scaled t3 noise is 0); LAD SE ~ 1e-3 here
    assert abs(res["beta"] - 0.8) < 0.01, res["beta"]
    assert elapsed < 60.0, elapsed


def test_input_validation():
    """Invalid tau, mismatched lengths, too few points or a constant regressor raise ValueError."""
    (g,) = independent_seeds(1, base=66)
    y, x = _sample(50, g)
    for bad in (0.0, 1.0, -0.1, 1.5, float("nan")):
        with pytest.raises(ValueError, match=r"tau in \(0, 1\)"):
            quantile_hedge_ratio(y, x, tau=bad)
    with pytest.raises(ValueError, match="equal length"):
        quantile_hedge_ratio(y, x[:-1])
    with pytest.raises(ValueError, match="at least 2 observations"):
        quantile_hedge_ratio(y[:1], x[:1])
    with pytest.raises(ValueError, match="x is constant"):
        quantile_hedge_ratio(y, np.full_like(x, 3.0))   # beta not identified
    with pytest.raises(ValueError, match="method must be one of"):
        quantile_hedge_ratio(y, x, method="simplex")
    yy = y.copy()
    yy[7] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        quantile_hedge_ratio(yy, x)


def test_tau_accepts_size_one_array_and_rejects_non_scalar():
    """Review r0[7]: tau = np.array([0.3]) was accepted at HEAD and raised TypeError (numpy 2.x) /
    DeprecationWarning (1.26) after the rewrite. A size-1 array-like is a scalar tau; anything
    else raises ValueError (never TypeError)."""
    (g,) = independent_seeds(1, base=67)
    y, x = _sample(41, g)
    ref = quantile_hedge_ratio(y, x, tau=0.3)
    with warnings.catch_warnings():
        warnings.simplefilter("error")                  # no DeprecationWarning on numpy 1.26
        for tau in (np.array([0.3]), np.array(0.3), [0.3], np.float64(0.3), np.array([[0.3]])):
            res = quantile_hedge_ratio(y, x, tau=tau)
            assert type(res["tau"]) is float
            assert_close(res["tau"], 0.3, atol=0.0, rtol=1e-15, label="tau")
            assert_close(res["beta"], ref["beta"], atol=1e-12, rtol=1e-12, label="beta")
            assert_close(res["alpha"], ref["alpha"], atol=1e-10, rtol=1e-12, label="alpha")
    for bad in (np.array([0.3, 0.5]), [0.1, 0.9], np.array([])):
        with pytest.raises(ValueError, match="tau must be a scalar"):
            quantile_hedge_ratio(y, x, tau=bad)
    for bad in (None, "abc", object()):
        with pytest.raises(ValueError, match="tau must be a real number"):
            quantile_hedge_ratio(y, x, tau=bad)
