"""``dlab.models.perpetuals.perpetual_call_constant_dividend``: Merton (1973) Eq. 46, the perpetual
call on a stock paying a constant dollar dividend rate d (Phase 5 contract §6.2, §6.4; M5).

Goldens: ``dlab.tests._p5_oracle`` (Eq. 46 via ``gammaincc``, and the independent
positive-integrand Tricomi-U quadrature ``eq46_reference`` that has no cancellation; the derived
Greeks). The ODE cross-check (ME.C17) is in ``test_eq46_ode.py``; the code-token scan banning the
Kummer / hyp1f1 / hyperu forms is ``test_eq46_hygiene.py`` (lead).

Sources: contract §0.3 M5, §6.2, §6.4 (GV-ME-07 … GV-ME-09, gate); SPEC_MERTON_1973 §3.7, §6.5,
§9.4; catalog ME.C06; ERRATA ME-01, ME-12 (gammaincc form), ME-10 (homogeneity only with d scaled),
ME-17 (asymptote S - d/r, not S), M10 (Eq. 13 gate E > d/r verified correct).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.models.perpetuals import perpetual_call_constant_dividend as eq46
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

G7 = O.GOLDENS["GV-ME-07-09"].values
GD = O.GOLDENS["Derived Greeks"].values["eq46"]
K, R, SIG, D = 100.0, 0.05, 0.30, 3.0          # d/r = 60 < K
S_GOLD = tuple(G7["W"])


@pytest.mark.replication
@pytest.mark.parametrize("S", S_GOLD)
def test_gv_me_07_values(S):
    """Exact replication (relative 2e-12) against the gammaincc oracle and the cancellation-free
    quadrature reference."""
    res = eq46(S, K, R, SIG, D)
    assert isinstance(res.price, float)
    assert_close(res.price, O.eq46_call(S, R, SIG, D), rtol=2e-12, label=f"oracle W({S})")
    assert_close(res.price, G7["W"][S], rtol=2e-12, label=f"constant W({S})")
    assert_close(res.price, O.eq46_reference(S, R, SIG, D), rtol=2e-12, label=f"quad W({S})")


def test_vectorized_matches_scalar_and_labels():
    S = np.array(S_GOLD)
    res = eq46(S, K, R, SIG, D)
    assert res.price.shape == S.shape
    assert_close(res.price, [G7["W"][s] for s in S_GOLD], rtol=2e-12, label="vector")
    assert res.measure == "Q" and res.model_id == "merton73:perpetual_call_const_div"
    d = res.diagnostics
    assert_close(d["gamma_exponent"], 2 * R / SIG**2, rtol=1e-15, label="gamma")
    assert_close(d["d_over_r"], 60.0, rtol=1e-15, label="d/r")


def test_greeks_vs_oracle():
    for S in (20.0, 100.0, 400.0, 2.0):
        g = eq46(S, K, R, SIG, D, True).greeks
        o = O.eq46_greeks(S, R, SIG, D)
        assert_close(g.delta, o["delta"], rtol=1e-10, label=f"delta S={S}")
        assert_close(g.gamma, o["gamma"], rtol=1e-10, label=f"gamma S={S}")
        assert_close(g.theta, 0.0, atol=1e-300, label="theta")
        assert g.vega is None and g.rho is None and g.epsilon is None
    assert_close(eq46(100.0, K, R, SIG, D, True).greeks.delta, GD["delta_100"], rtol=1e-10, label="Δ100")
    assert_close(eq46(20.0, K, R, SIG, D, True).greeks.delta, GD["delta_20"], rtol=1e-10, label="Δ20")
    assert_close(eq46(100.0, K, R, SIG, D, True).greeks.gamma, GD["gamma_100"], rtol=1e-10, label="Γ100")


@pytest.mark.parametrize("S", [20.0, 60.0, 100.0, 400.0])
def test_greeks_vs_central_differences(S):
    """Contract steps: h_S = 1e-6 for delta, 1e-4 S for gamma (rtol 1e-6). At S = 60 (= d/r) W is
    a difference of terms of size ~44 that gammaincc evaluates to ~1e-14 relative, so the price
    second difference at h 1e-4 S is round-off limited (measured 2.1e-6): there it is checked at
    1e-5, and every S is also checked against the central difference of the analytic delta (the
    contract's alternative for gamma; measured 8e-9 at S = 60)."""
    g = eq46(S, K, R, SIG, D, True).greeks
    h = 1e-6
    fd_delta = (eq46(S + h, K, R, SIG, D).price - eq46(S - h, K, R, SIG, D).price) / (2 * h)
    assert_close(g.delta, fd_delta, rtol=1e-6, label="FD delta")
    hS = 1e-4 * S
    fd_gamma = (eq46(S + hS, K, R, SIG, D).price - 2 * eq46(S, K, R, SIG, D).price
                + eq46(S - hS, K, R, SIG, D).price) / hS**2
    assert_close(g.gamma, fd_gamma, rtol=1e-5 if S == 60.0 else 1e-6, label="FD gamma (price)")
    fd_gamma_d = (eq46(S + hS, K, R, SIG, D, True).greeks.delta
                  - eq46(S - hS, K, R, SIG, D, True).greeks.delta) / (2 * hS)
    assert_close(g.gamma, fd_gamma_d, rtol=1e-6, label="FD gamma (analytic delta)")


# --------------------------------------------------------------------------------------------- #
# GV-ME-09 limits and properties
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_gv_me_09_asymptote_and_small_dividend_limits():
    W = eq46(1e4, K, R, SIG, D).price
    assert_close(W - (1e4 - 60.0), G7["asymptote_gap_1e4"], rtol=1e-10, label="W - (S - d/r) at 1e4")
    assert_close(W - (1e4 - 60.0), 0.1029523, rtol=1e-6, label="0.1029523")
    assert_close(eq46(100.0, K, R, SIG, 1e-3).price, G7["W_d1e-3"], rtol=1e-10, label="d 1e-3")
    assert_close(eq46(100.0, K, R, SIG, 1e-3).price, O.eq46_call(100.0, R, SIG, 1e-3), rtol=1e-10,
                 label="d 1e-3 oracle")
    assert_close(eq46(100.0, K, R, SIG, 1e-6).price, G7["W_d1e-6"], rtol=1e-10, label="d 1e-6")
    assert_close(eq46(400.0, K, R, SIG, D).price - 340.0, G7["W400_minus_340"], rtol=1e-10,
                 label="W(400) - 340")
    # the gap to the asymptote shrinks as S grows
    gaps = eq46(np.array([1e3, 1e4, 1e5]), K, R, SIG, D).price - (np.array([1e3, 1e4, 1e5]) - 60.0)
    assert np.all(gaps > 0) and np.all(np.diff(gaps) < 0)


@pytest.mark.replication
def test_gv_me_09_homogeneity_needs_d_scaled():
    """ERRATA ME-10: W(100; d 3) = 53.732100 is not 2 W(50; d 3) = 28.414862; W(100; d 6) is."""
    w100 = eq46(100.0, K, R, SIG, 3.0).price
    w50 = eq46(50.0, K, R, SIG, 3.0).price
    w100_d6 = eq46(100.0, 2 * K, R, SIG, 6.0).price
    assert_close(w100, 53.732100, rtol=1e-7, label="W(100; d 3)")
    assert_close(2 * w50, 28.414862, rtol=1e-7, label="2 W(50; d 3)")
    assert_close(w100_d6, 2 * w50, rtol=1e-12, label="W(100; d 6) = 2 W(50; d 3)")
    assert abs(w100 - 2 * w50) > 1.0


@pytest.mark.invariant
@pytest.mark.parametrize("k", [0.01, 7.0, 1e3])
def test_homogeneity_with_d_and_K_scaled(k):
    S = np.array([2.0, 20.0, 60.0, 100.0, 400.0, 1e4])
    assert_close(eq46(k * S, k * K, R, SIG, k * D).price, k * eq46(S, K, R, SIG, D).price,
                 rtol=1e-12, label=f"k={k}")


@pytest.mark.invariant
def test_convex_bounded_and_through_the_origin():
    S = np.linspace(0.0, 600.0, 3001)
    W = eq46(S, K, R, SIG, D).price
    assert_close(W[0], 0.0, atol=1e-300, label="W(0) = 0")
    assert np.all(W >= np.maximum(S - 60.0, 0.0) - 1e-12 * np.maximum(S, 1.0))
    assert np.all(W <= S + 1e-12 * np.maximum(S, 1.0))
    assert np.all(np.diff(W, 2) >= -1e-12 * np.maximum(S[1:-1], 1.0))
    assert np.all(np.diff(W) >= 0.0)
    assert 0.0 <= W[1] < 1e-100       # W(0.2): x = 333, far below W(0.5) = 1e-58


def test_zero_dividend_is_the_stock_theorem_3():
    S = np.array([0.0, 1.0, 100.0, 1e4])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = eq46(S, K, R, SIG, 0.0, True)
    assert_close(res.price, S, rtol=1e-15, atol=1e-300, label="d = 0: W = S")
    assert_close(res.greeks.delta, 1.0, rtol=1e-15, label="delta 1")
    assert_close(res.greeks.gamma, 0.0, atol=1e-300, label="gamma 0")


def test_zero_spot_and_tiny_spot_no_warning():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = eq46(np.array([0.0, 1e-300, 0.5, 1e-3]), K, R, SIG, D, True)
    assert_close(res.price, [0.0, 0.0, G7["W"][0.5], 0.0], atol=1e-300, rtol=2e-12, label="small S")
    assert_close(res.greeks.delta[[0, 1]], 0.0, atol=1e-300, label="delta at 0")
    assert_close(res.greeks.gamma[[0, 1]], 0.0, atol=1e-300, label="gamma at 0")


# --------------------------------------------------------------------------------------------- #
# gate (Eq. 13), domain, input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("K_bad", [60.0, 50.0, np.array([100.0, 59.0])])
def test_gate_k_le_d_over_r_raises(K_bad):
    with pytest.raises(ValueError, match="d/r") as exc:
        eq46(100.0, K_bad, R, SIG, D)
    assert "numerical" in str(exc.value)


def test_price_does_not_depend_on_k():
    a = eq46(np.array([20.0, 100.0]), 61.0, R, SIG, D).price
    b = eq46(np.array([20.0, 100.0]), 1e6, R, SIG, D).price
    assert_close(a, b, rtol=1e-15, label="K irrelevant above d/r")


@pytest.mark.parametrize("kw, name", [
    (dict(r=0.0), "r"), (dict(r=-0.01), "r"), (dict(sigma=0.0), "sigma"), (dict(d=-1.0), "d"),
    (dict(S=-1.0), "S"), (dict(K=0.0), "K"), (dict(S=math.inf), "S"), (dict(d=math.inf), "d"),
    (dict(r=math.inf), "r"), (dict(sigma=math.inf), "sigma"), (dict(K=math.inf), "K"),
])
def test_domain_and_dinf_raise(kw, name):
    a = dict(S=100.0, K=K, r=R, sigma=SIG, d=D)
    a.update(kw)
    with pytest.raises(ValueError, match=name):
        eq46(a["S"], a["K"], a["r"], a["sigma"], a["d"])


def test_r1_and_nan():
    one = eq46(np.array([100.0]), K, R, SIG, D, True)
    assert one.price.shape == (1,) and one.greeks.delta.shape == (1,)
    sc = eq46(100.0, K, R, SIG, D, True)
    assert isinstance(sc.greeks.gamma, float) and isinstance(sc.diagnostics["gamma_exponent"], float)
    res = eq46(np.array([100.0, np.nan, 100.0]), K, R, SIG, np.array([D, D, np.nan]), True)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1]) and np.isnan(res.price[2])
    assert np.isnan(res.greeks.delta[1]) and np.isnan(res.greeks.gamma[2])
