"""``FreeBoundaryConditions`` (contract §7.2; catalog ME.C11; SPEC_MERTON §3.6 Eqs. 44, 44a, 44b, 45,
§10.2): the value-matching / smooth-pasting specification of an American free boundary.

Goldens: the perpetual American put Eq. 52 and the Eq. 46 call of ``dlab.tests._p5_oracle``; the
perpetual American call with a continuous yield q (in-test closed form: V = (C - K)(S/C)^b, b the
root > 1 of s^2 b^2/2 + (r - q - s^2/2) b - r = 0, C = K b/(b - 1)), all exact solutions of the
free-boundary problem.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.models.exercise import FreeBoundaryConditions
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

K, R, SIG = 100.0, 0.05, 0.30


def test_fields_properties_and_texts():
    fb = FreeBoundaryConditions(right="put", K=K, r=R, sigma=SIG)
    assert_close((fb.q, fb.d), (0.0, 0.0), atol=1e-300)
    assert fb.exercise_side == "below"
    assert FreeBoundaryConditions(right="call", K=K, r=R, sigma=SIG, q=0.02).exercise_side == "above"
    assert "44a" in fb.value_matching and "44b" in fb.smooth_pasting
    assert fb.boundary_note == ("C[tau] does not depend on the current S (Merton footnote 60 / Eq. 45)")
    for name in ("K", "r", "sigma", "q", "d"):
        assert fb.units[name]
    with pytest.raises(dataclasses.FrozenInstanceError):
        fb.K = 1.0
    assert fb == FreeBoundaryConditions(right="put", K=100, r=0.05, sigma=0.3)
    with pytest.raises(TypeError):
        FreeBoundaryConditions("put", K, R, SIG)   # keyword-only


def test_intrinsic_r1_shapes():
    put = FreeBoundaryConditions(right="put", K=K, r=R, sigma=SIG)
    call = FreeBoundaryConditions(right="call", K=K, r=R, sigma=SIG)
    assert type(put.intrinsic(90.0)) is float
    assert_close(put.intrinsic(90.0), 10.0, rtol=1e-15)
    assert_close(call.intrinsic(90.0), 0.0, atol=1e-300)
    out = call.intrinsic(np.array([90.0, 120.0]))
    assert isinstance(out, np.ndarray) and out.shape == (2,)
    assert_close(out, [0.0, 20.0], atol=1e-15)
    assert put.intrinsic(np.array([50.0])).shape == (1,)


def test_eq52_solves_the_pde_and_the_free_boundary_conditions():
    """Eq. 52 (perpetual put, V_tau = 0): PDE residual ~ 0 in the continuation region; value matching
    <= 1e-12 K; one-sided continuation slope at C* within 1e-5 of -1 (contract §7.5)."""
    fb = FreeBoundaryConditions(right="put", K=K, r=R, sigma=SIG)
    c_star = O.perpetual_put_boundary(K, R, SIG)
    S = np.array([60.0, 80.0, 100.0, 150.0, 300.0])
    V = np.array([O.perpetual_put(s, K, R, SIG) for s in S])
    g = [O.perpetual_put_greeks(s, K, R, SIG) for s in S]
    res = fb.pde_residual(S, V, np.array([x["delta"] for x in g]), np.array([x["gamma"] for x in g]), 0.0)
    assert_close(res, 0.0, atol=1e-12 * K)
    h = 1e-5
    grid = np.r_[np.linspace(c_star - 1.0, c_star, 11), c_star + h * np.arange(1, 6)]
    vals = np.array([O.perpetual_put(s, K, R, SIG) for s in grid])
    vm, sp = fb.residuals(grid, vals, c_star)
    assert type(vm) is float and type(sp) is float
    assert abs(vm) <= 1e-12 * K
    assert abs(sp) <= 1e-5
    # the oracle's own one-sided slope at C*+ (h 1e-5) is -0.99999979
    assert_close(sp - 1.0, O.GOLDENS["GV-ME-05,05b"].values["slope_at_C_star"], atol=2e-7)


def test_eq46_solves_the_pde_with_a_dollar_dividend():
    """Eq. 46 (perpetual call, dividend flow d): 1/2 s^2 S^2 W'' + (rS - d) W' - r W = 0."""
    d = 3.0
    fb = FreeBoundaryConditions(right="call", K=K, r=R, sigma=SIG, d=d)
    for s in (20.0, 50.0, 100.0, 400.0):
        W = O.eq46_call(s, R, SIG, d)
        gk = O.eq46_greeks(s, R, SIG, d)
        res = fb.pde_residual(s, W, gk["delta"], gk["gamma"], 0.0)
        assert type(res) is float
        assert abs(res) <= 1e-10 * max(W, 1.0), (s, res)


def _perpetual_call_q(S, K, r, q, sigma):
    a, b, c = 0.5 * sigma**2, r - q - 0.5 * sigma**2, -r
    beta = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    C = K * beta / (beta - 1.0)
    S = np.asarray(S, dtype=float)
    return np.where(S < C, (C - K) * (S / C) ** beta, S - K), C, beta


def test_call_side_residuals_on_the_perpetual_call_with_yield():
    """Call branch: value matching V(C) = C - K and smooth pasting slope +1 from the continuation
    side (S < C); PDE with D = q S."""
    q = 0.04
    fb = FreeBoundaryConditions(right="call", K=K, r=R, sigma=SIG, q=q)
    _, C, beta = _perpetual_call_q(1.0, K, R, q, SIG)
    grid = np.r_[C - 1e-5 * np.arange(5, 0, -1), np.linspace(C, C + 2.0, 9)]
    V, _, _ = _perpetual_call_q(grid, K, R, q, SIG)
    vm, sp = fb.residuals(grid, V, C)
    assert abs(vm) <= 1e-12 * K and abs(sp) <= 1e-5
    s = np.array([80.0, 120.0])
    v, _, _ = _perpetual_call_q(s, K, R, q, SIG)
    A = (C - K) / C**beta
    vs, vss = A * beta * s ** (beta - 1), A * beta * (beta - 1) * s ** (beta - 2)
    assert_close(fb.pde_residual(s, v, vs, vss, np.zeros(2)), 0.0, atol=1e-11 * K)


def test_wiring_free_boundary_on_the_perpetuals_module():
    """Wiring (contract §12.2): ``dlab.models.perpetuals`` Eq. 52 with its derived Greeks solves the
    PDE (V_tau = 0) and meets value matching / smooth pasting at the oracle C*; its Eq. 46 call
    solves the PDE with the dollar dividend flow. (Value goldens are B5's tests.) The module is
    imported unconditionally: an ImportError inside it fails this test (review R5-07)."""
    import dlab.models.perpetuals as P
    fb = FreeBoundaryConditions(right="put", K=K, r=R, sigma=SIG)
    S = np.array([60.0, 80.0, 100.0, 150.0, 300.0])
    res = P.perpetual_american_put(S, K, R, SIG, greeks=True)
    assert_close(fb.pde_residual(S, res.price, res.greeks.delta, res.greeks.gamma, 0.0), 0.0,
                 atol=1e-12 * K)
    c_star = O.perpetual_put_boundary(K, R, SIG)
    grid = np.r_[np.linspace(c_star - 1.0, c_star, 11), c_star + 1e-5 * np.arange(1, 6)]
    vm, sp = fb.residuals(grid, P.perpetual_american_put(grid, K, R, SIG).price, c_star)
    assert abs(vm) <= 1e-12 * K and abs(sp) <= 1e-5
    fb46 = FreeBoundaryConditions(right="call", K=K, r=R, sigma=SIG, d=3.0)
    for s in (20.0, 100.0, 400.0):
        w = P.perpetual_call_constant_dividend(s, K, R, SIG, 3.0, greeks=True)
        assert abs(fb46.pde_residual(s, w.price, w.greeks.delta, w.greeks.gamma, 0.0)) <= 1e-10 * max(
            w.price, 1.0)


def test_residuals_detect_a_wrong_boundary():
    fb = FreeBoundaryConditions(right="put", K=K, r=R, sigma=SIG)
    c_star = O.perpetual_put_boundary(K, R, SIG)
    grid = np.linspace(40.0, 80.0, 4001)
    vals = np.array([O.perpetual_put(s, K, R, SIG) for s in grid])
    vm, sp = fb.residuals(grid, vals, c_star + 5.0)     # inside the continuation region
    assert vm > 1e-3 and abs(sp) > 1e-3


@pytest.mark.parametrize("kw, name", [
    (dict(right="straddle"), "right"), (dict(K=0.0), "K"), (dict(K=math.nan), "K"),
    (dict(r=math.inf), "r"), (dict(sigma=-0.1), "sigma"), (dict(q=math.nan), "q"),
    (dict(d=-1.0), "d"), (dict(d=math.inf), "d"),
])
def test_invalid_fields_raise(kw, name):
    a = dict(right="put", K=K, r=R, sigma=SIG)
    a.update(kw)
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        FreeBoundaryConditions(**a)


def test_residuals_input_validation():
    fb = FreeBoundaryConditions(right="put", K=K, r=R, sigma=SIG)
    grid = np.linspace(40.0, 80.0, 11)
    vals = np.maximum(K - grid, 0.0)
    with pytest.raises(ValueError, match="boundary"):
        fb.residuals(grid, vals, 90.0)               # outside the grid
    with pytest.raises(ValueError, match="boundary"):
        fb.residuals(grid, vals, 80.0)               # no continuation-side node beyond it
    with pytest.raises(ValueError, match="S_grid"):
        fb.residuals(grid[::-1], vals, 60.0)
    with pytest.raises(ValueError, match="V"):
        fb.residuals(grid, vals[:-1], 60.0)
