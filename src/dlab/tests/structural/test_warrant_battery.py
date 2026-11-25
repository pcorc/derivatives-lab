"""Warrant solver battery: the vectorized Newton on a 540-cell stress grid and loud non-convergence
(Phase 5 contract decision C5, §9.1, §9.3; ERRATA BS-02; catalog BS.C11 "loud failure on
non-convergence").

g(W) = W - lam BS(S + (m/n) W, K) is increasing and concave, and W0 = lam BS(S, K) has g(W0) <= 0, so
Newton converges monotonically from below. Acceptance: <= 13 iterations; residual <= 1e-12 S (recomputed
here with the oracle BSM); |W - W_brent| <= 1e-12 S (1 + m/n) against the oracle's Brent on [0, S]; rtol
1e-10 against an in-test Brent with a solution-relative xtol for m/n <= 1e3. A cell that does not meet the
residual test within ``warrants._MAX_ITER`` Newton steps is NaN with code ``no_convergence`` and nothing
finite, and the other cells are unaffected.

Sources: ERRATA BS-02 (Brent / Newton, residual tolerance, no damped iteration); catalog BS.C11; Phase 5
interface contract §0.3 C5, §9.1, §9.3.
"""
from __future__ import annotations

import itertools
import time

import numpy as np
import pytest
from scipy.optimize import brentq

import dlab.structural.warrants as warrants
from dlab.structural.warrants import warrant_price
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

K = 10.0
S_GRID = (1.0, 5.0, 9.5, 10.0, 20.0, 100.0)
A_GRID = (1e-6, 0.1, 1.0, 1e3, 1e6)
SIG_GRID = (0.01, 0.3, 2.0)
T_GRID = (0.01, 1.0, 30.0)
R_GRID = (-0.02, 0.05)
_EPS = float(np.finfo(float).eps)


def _refined_brent(S, a, T, r, s):
    """In-test reference with an xtol relative to the solution's scale (the oracle's absolute xtol of 1e-15
    cannot resolve tiny warrants to rtol 1e-10). Bracket [W0, S]: g(W0) <= 0 <= g(S) in exact arithmetic.
    Far out of the money the oracle BSM's own rounding (~1e-13 relative there) can make g(W0) slightly
    positive (measured 3.4e-28 at W0 1.8e-15, S 1, m/n 1); W0 is then the root to that rounding."""
    lam = 1.0 / (1.0 + a)
    W0 = lam * O.bs(S, K, T, r, s)
    g = lambda w: w - lam * O.bs(S + a * w, K, T, r, s)     # noqa: E731
    if W0 == 0.0 or g(W0) >= 0.0:
        return W0
    return brentq(g, W0, S, xtol=max(1e-3 * _EPS * W0, 1e-300), rtol=4 * _EPS, maxiter=2000)


@pytest.fixture(scope="module")
def stress():
    cells = list(itertools.product(S_GRID, A_GRID, SIG_GRID, T_GRID, R_GRID))
    S, a, s, T, r = (np.array(c) for c in zip(*cells))
    out = {"S": S, "a": a, "s": s, "T": T, "r": r, "W": np.empty(S.size), "it": np.empty(S.size, int),
           "res": np.empty(S.size), "codes": []}
    t0 = time.perf_counter()
    for ai in A_GRID:                      # n_shares / n_warrants are scalars: one vectorized call per m/n
        m = a == ai
        rr = warrant_price(S[m], K, T[m], r[m], s[m], n_shares=1.0, n_warrants=ai)
        out["W"][m], out["it"][m], out["res"][m] = rr.price, rr.iterations, rr.residual
        assert np.all(rr.diagnostics["codes"] == "ok")
    out["seconds"] = time.perf_counter() - t0
    return out


def test_stress_grid_iterations_and_residuals(stress):
    S, a, s, T, r, W = (stress[k] for k in ("S", "a", "s", "T", "r", "W"))
    assert S.size == 540
    assert stress["it"].max() <= 13, int(stress["it"].max())
    assert np.all(stress["res"] <= 1e-12 * S)
    lam = 1.0 / (1.0 + a)
    resid = np.abs(W - lam * O.bs(S + a * W, K, T, r, s))       # oracle BSM, independent of dlab
    assert np.all(resid <= 1e-12 * S + 4 * _EPS * S), float((resid / S).max())
    assert np.all(W >= 0.0) and np.all(W <= S)
    assert np.all(W >= lam * O.bs(S, K, T, r, s) - 1e-15 * S)  # monotone from W0 = lam BS(S, K)


def test_stress_grid_against_the_oracle_brent(stress):
    S, a, s, T, r, W = (stress[k] for k in ("S", "a", "s", "T", "r", "W"))
    ref = np.array([O.warrant_brentq(*c) if O.bs(c[0], K, c[2], c[3], c[4]) > 0.0 else 0.0
                    for c in zip(S, itertools.repeat(K), T, r, s, a)])
    assert np.all(np.abs(W - ref) <= 1e-12 * S * (1.0 + a)), float((np.abs(W - ref) / (S * (1 + a))).max())


def test_stress_grid_relative_accuracy_up_to_m_over_n_1e3(stress):
    S, a, s, T, r, W = (stress[k] for k in ("S", "a", "s", "T", "r", "W"))
    sel = a <= 1e3
    ref = np.array([_refined_brent(S[i], a[i], T[i], r[i], s[i]) for i in np.flatnonzero(sel)])
    assert_close(W[sel], ref, rtol=1e-10, atol=1e-300, label="Newton vs refined Brent")


@pytest.mark.performance
def test_stress_grid_runtime(stress):
    """Reported timing (generous bound): five vectorized calls over 540 cells."""
    assert stress["seconds"] < 2.0, stress["seconds"]


def test_loud_non_convergence(monkeypatch):
    """BS.C11: with the cap at 1 Newton step a cell that needs more (m/n 1e3, sigma 2, T 30) is NaN with
    code ``no_convergence`` and no finite value; cells that converge within the cap are unaffected."""
    # cell 0 needs many Newton steps; cells 1, 2 are exact at the start value (W = 0); cell 3 is ordinary
    S = np.array([10.0, 0.0, 1.0, 20.0])
    s = np.array([2.0, 2.0, 0.01, 0.3])
    T = np.array([30.0, 30.0, 0.01, 1.0])
    base = warrant_price(S, K, T, 0.05, s, n_shares=1.0, n_warrants=1e3)
    assert base.iterations[0] > 1 and np.all(base.diagnostics["codes"] == "ok")
    assert base.iterations[1] == 0 and base.iterations[2] == 0
    monkeypatch.setattr(warrants, "_MAX_ITER", 1)
    capped = warrant_price(S, K, T, 0.05, s, n_shares=1.0, n_warrants=1e3)
    codes = capped.diagnostics["codes"]
    assert codes[0] == "no_convergence" and codes[1] == "ok" and codes[2] == "ok"
    for f in ("price", "residual", "kappa", "cond"):
        a = getattr(capped, f)
        assert np.isnan(a[0]), f
        assert_close(a[1:3], getattr(base, f)[1:3], rtol=1e-15, atol=1e-300, label=f)
    assert capped.iterations[0] == 1
    # any other cell is either accepted (a verified residual <= 1e-12 S) or NaN with the code
    for i in range(S.size):
        if codes[i] == "ok":
            assert capped.residual[i] <= 1e-12 * S[i] and np.isfinite(capped.price[i])
        else:
            assert codes[i] == "no_convergence" and np.isnan(capped.price[i])
    assert capped.diagnostics["n_no_convergence"] == int(np.count_nonzero(codes == "no_convergence"))
    assert any("no_convergence" in w for w in capped.diagnostics["warnings"])
    assert capped.diagnostics["max_iter"] == 1
    # scalar call: NaN price, code string
    one = warrant_price(10.0, K, 30.0, 0.05, 2.0, n_shares=1.0, n_warrants=1e3)
    assert np.isnan(one.price) and one.diagnostics["codes"] == "no_convergence"


def test_default_cap_is_fifty():
    assert warrants._MAX_ITER == 50


def test_refinement_after_the_residual_test(monkeypatch):
    """Acceptance is absolute: the contract's residual test plus the verified error bound |W - W*| <= 1e-12 S
    (review finding R4-01). Alone it leaves W << S cells up to ~8e-9 relative from the root (S 10, m/n 1,
    sigma .01, T 1, r -2%); the <= 2 verified refinement steps bring them within rtol 1e-10 of the refined
    Brent (deviation recorded at G8). Before R4-01 the contract's literal residual stop alone left 3.6e-6
    relative (2.5e-11 absolute > 1e-12 S) at S 10, m/n 1e3, sigma .01, T .01, r -2%; the verified bound
    now keeps that cell within 1e-12 S even without refinement."""
    S, a, T, r, s = (10.0, 1.0, 1.0, -0.02, 0.01)
    ref = _refined_brent(S, a, T, r, s)
    good = warrant_price(S, K, T, r, s, n_shares=1.0, n_warrants=a)
    assert_close(good.price, ref, rtol=1e-10, label="refined")
    assert good.residual <= 1e-12 * S
    S2, a2, T2, r2, s2 = (10.0, 1e3, 0.01, -0.02, 0.01)
    ref2 = _refined_brent(S2, a2, T2, r2, s2)
    assert_close(warrant_price(S2, K, T2, r2, s2, n_shares=1.0, n_warrants=a2).price, ref2, rtol=1e-10,
                 label="refined (pre-R4-01 cell)")
    monkeypatch.setattr(warrants, "_POLISH", 0)
    plain = warrant_price(S, K, T, r, s, n_shares=1.0, n_warrants=a)
    assert plain.residual <= 1e-12 * S and plain.diagnostics["codes"] == "ok"
    assert abs(plain.price - ref) <= 1e-12 * S                  # the verified absolute bound
    assert abs(plain.price / ref - 1.0) > 1e-10                 # ... is not the contract's rtol 1e-10
    assert plain.iterations < good.iterations <= plain.iterations + 2
    plain2 = warrant_price(S2, K, T2, r2, s2, n_shares=1.0, n_warrants=a2)
    assert plain2.diagnostics["codes"] == "ok" and abs(plain2.price - ref2) <= 1e-12 * S2
