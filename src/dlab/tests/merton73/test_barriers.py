"""``dlab.models.barriers``: Merton (1973) Eq. 53-55 (down-and-out call, barrier B(tau) = b K e^{-eta
tau}, q = 0) and Eq. 56-57 (its perpetual) (Phase 5 contract §6.3, §6.4; decision M6).

Goldens: ``dlab.tests._p5_oracle`` (Eq. 55 in the paper's erfc form, the image form
BS(S) - (S/B)^{1 - dbar} BS(B^2/S), Reiner-Rubinstein's continuous down-and-out call, Eq. 57) and
in-test central differences of the oracle image form for the Greeks. The Monte Carlo wiring of the
path engine against ``down_and_out_call`` is builder B1's test (``paths/test_barrier_harness.py``).

Near-barrier note: at S = B (1 + 1e-9) the value 8.848e-8 is the difference of two terms of size 8
(the vanilla and the image), so every double-precision evaluation, the oracle's included, carries
a cancellation error of order eps x 8 / 8.8e-8 ~ 2e-7 relative. That cell is pinned with the
cancellation bound 64 eps BS(S) (absolute) and against the first-order expansion
f'(B+) (S - B), not at the contract's rtol 1e-12 (unattainable in double precision; reported).

Sources: contract §0.3 M6, §6.3, §6.4 (GV-ME-10 … GV-ME-13, Eq. 55 -> Eq. 57 bound, homogeneity);
SPEC_MERTON_1973 §3.9, §6.6, §9.2, §9.4, §9.5; catalog ME.C07, ME.C08; ERRATA ME-03 (b = 0
branch; image form), ME-04 (no finite-tau concavity; Eq. 55 -> 57 gap bounded by K e^{-r tau}),
ME-19 (b > 1 is an error), ME-22 (b = 0 and b = 1e-6 tests), ME-24 (eta is the barrier growth
rate), ME-25 (goldens), ME-10 (homogeneity).
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.greeks import bsm
from dlab.models.barriers import down_and_out_call, perpetual_down_and_out_call
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

EPS = float(np.finfo(float).eps)
GB = O.GOLDENS["GV-ME-10-13"].values
CASES = list(GB["eq55"].items())


# --------------------------------------------------------------------------------------------- #
# Eq. 55 values (GV-ME-10)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("key, value", CASES, ids=[f"case{i}" for i in range(len(CASES))])
def test_gv_me_10_eq55_cases(key, value):
    """Exact replication (rtol 1e-10) incl. dbar < 0 (S 100, b .8, eta .2)."""
    S, K, T, r, sig, b, eta = key
    res = down_and_out_call(S, K, T, r, sig, b=b, eta=eta)
    assert isinstance(res.price, float)
    assert_close(res.price, O.eq55_down_and_out(S, K, T, r, sig, b, eta), rtol=1e-10, label="erfc form")
    assert_close(res.price, O.eq55_image(S, K, T, r, sig, b, eta), rtol=1e-10, label="image form")
    assert_close(res.price, value, rtol=1e-10, label="constant")
    assert res.measure == "Q" and res.model_id == "merton73:down_and_out"
    d = res.diagnostics
    assert_close(d["barrier"], b * K * math.exp(-eta * T), rtol=1e-15, label="B(T)")
    assert_close(d["delta_bar"], 2 * (r - eta) / sig**2, rtol=1e-15, label="dbar")
    assert d["knocked_out"] is False


@pytest.mark.replication
@pytest.mark.parametrize("S, b", [(100.0, 0.9), (110.0, 1.0)])
def test_eq55_equals_reiner_rubinstein_at_eta_zero(S, b):
    res = down_and_out_call(S, 100.0, 1.0, 0.05, 0.30, b=b)
    rr = O.doc_reiner_rubinstein(S, 100.0, b * 100.0, 1.0, 0.05, 0.0, 0.30)
    assert_close(res.price, rr, rtol=1e-10, label="Reiner-Rubinstein")


def test_vectorized_lattice_matches_oracle():
    S = np.array([75.0, 91.0, 100.0, 120.0, 200.0])[:, None, None]
    b = np.array([0.0, 0.3, 0.7, 1.0])[None, :, None]
    eta = np.array([0.0, 0.03, 0.2])[None, None, :]
    res = down_and_out_call(S, 100.0, 0.8, 0.04, 0.25, b=b, eta=eta)
    assert res.price.shape == (5, 4, 3)
    ref = np.vectorize(lambda s, bb, e: O.eq55_down_and_out(s, 100.0, 0.8, 0.04, 0.25, bb, e))(S, b, eta)
    assert_close(res.price, ref, rtol=1e-10, atol=1e-13, label="lattice")


# --------------------------------------------------------------------------------------------- #
# GV-ME-11 edges
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("K, eta", [(100.0, 0.0), (100.0, 0.1), (90.0, 0.1)])
def test_gv_me_11_b_zero_is_the_vanilla_branch(K, eta):
    """b = 0 is the explicit vanilla branch (``bsm.price`` exactly; ERRATA ME-03, ME-22); the
    GV-ME-11 constant 14.231254785985826 is the S = K = 100, tau 1, r 5 %, sigma 30 % vanilla."""
    res = down_and_out_call(100.0, K, 1.0, 0.05, 0.30, b=0.0, eta=eta)
    van = bsm.price(100.0, K, 1.0, 0.05, 0.30).price
    assert_close(res.price, van, rtol=1e-15, label="b = 0 is bsm.price")
    assert_close(res.price, O.bs(100.0, K, 1.0, 0.05, 0.30), rtol=1e-12, label="oracle vanilla")
    if K == 100.0:
        assert_close(res.price, GB["vanilla_b0"], rtol=1e-12, label="14.231254785985826")
    assert res.diagnostics["knocked_out"] is False and res.diagnostics["flags"] == ()
    tiny = down_and_out_call(100.0, K, 1.0, 0.05, 0.30, b=1e-6, eta=eta)
    assert abs(tiny.price - van) <= 1e-15 * 100.0


@pytest.mark.replication
def test_gv_me_11_just_above_the_barrier():
    S, K, T, r, sig, b = 0.9 * 100.0 * (1 + 1e-9), 100.0, 1.0, 0.05, 0.30, 0.9
    res = down_and_out_call(S, K, T, r, sig, b=b)
    van = O.bs(S, K, T, r, sig)
    assert abs(res.price - GB["S_at_B_plus"]) <= 64 * EPS * van, "cancellation bound vs oracle"
    # first-order expansion f'(B+) (S - B): Richardson slope of the oracle image form (the
    # one-sided quotient f(h) = f' + f'' B h / 2 + O(h^2) has an O(h) error, so 2 f(h) - f(2h))
    B = b * K
    f = lambda h: O.eq55_image(B * (1 + h), K, T, r, sig, b) / (B * h)  # noqa: E731
    slope = 2.0 * f(1e-5) - f(2e-5)
    assert_close(res.price, slope * (S - B), rtol=1e-6, label="f'(B+) (S - B)")
    assert res.price > 0.0
    # the analytic delta at B+ is that slope
    d_b = down_and_out_call(B * (1 + 1e-12), K, T, r, sig, b=b, greeks=True).greeks.delta
    assert_close(d_b, slope, rtol=1e-8, label="delta(B+) = f'(B+)")


@pytest.mark.replication
def test_gv_me_11_short_maturity_is_the_payoff():
    res = down_and_out_call(105.0, 100.0, 1e-8, 0.05, 0.30, b=0.9)
    assert_close(res.price, GB["tau1e-8"], rtol=1e-12, label="tau 1e-8")
    assert_close(res.price, 5.00000005, rtol=1e-9, label="5.00000005")


def test_expiry_payoff_and_knock_out():
    S = np.array([80.0, 90.0, 95.0, 100.0, 120.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = down_and_out_call(S, 100.0, 0.0, 0.05, 0.30, b=0.9)
    assert_close(res.price, [0.0, 0.0, 0.0, 0.0, 20.0], atol=1e-300, rtol=1e-15, label="T = 0")
    assert res.diagnostics["knocked_out"].tolist() == [True, True, False, False, False]


@pytest.mark.parametrize("b", [1.2, -0.1, 1.0000001])
def test_b_outside_unit_interval_raises_me_19(b):
    with pytest.raises(ValueError, match="b"):
        down_and_out_call(125.0, 100.0, 1.0, 0.05, 0.30, b=b)
    with pytest.raises(ValueError, match="b"):
        perpetual_down_and_out_call(125.0, 100.0, 0.05, 0.30, b=b)


def test_negative_eta_raises():
    with pytest.raises(ValueError, match="eta"):
        down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.30, b=0.9, eta=-0.01)


def test_knocked_out_cells_are_zero_and_flagged():
    S = np.array([50.0, 89.0, 90.0, 90.0 * (1 + 1e-12), 100.0])
    res = down_and_out_call(S, 100.0, 1.0, 0.05, 0.30, b=0.9, greeks=True)
    ko = res.diagnostics["knocked_out"]
    assert ko.tolist() == [True, True, True, False, False]
    assert_close(res.price[:3], 0.0, atol=1e-300, label="knocked out")
    assert_close(res.greeks.delta[:3], 0.0, atol=1e-300, label="delta 0")
    assert_close(res.greeks.gamma[:3], 0.0, atol=1e-300, label="gamma 0")
    assert "knocked_out" in res.diagnostics["flags"] and res.diagnostics["n_knocked_out"] == 3
    assert 0.0 <= res.price[3] < 1e-9


# --------------------------------------------------------------------------------------------- #
# GV-ME-12 shape (finite tau)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
@pytest.mark.parametrize("b, eta, T", [(0.2, 0.0, 1.0), (0.5, 0.0, 1.0), (0.9, 0.0, 1.0),
                                       (0.9, 0.1, 2.0), (1.0, 0.0, 0.5)])
def test_gv_me_12_bounds_and_elasticity(b, eta, T):
    K, r, sig = 100.0, 0.05, 0.30
    B = b * K * math.exp(-eta * T)
    S = np.linspace(B * 1.001, 300.0, 600)
    res = down_and_out_call(S, K, T, r, sig, b=b, eta=eta, greeks=True)
    f = res.price
    van = O.bs(S, K, T, r, sig)
    assert np.all(f <= van + 1e-12 * S)
    assert np.all(f >= np.maximum(S - K, 0.0) - 1e-12 * S)          # B <= K, r >= 0
    live = f > 1e-8
    assert np.all(S[live] * res.greeks.delta[live] / f[live] > 1.0)  # elasticity > 1


@pytest.mark.invariant
def test_me_04_finite_tau_is_not_concave():
    """ERRATA ME-04: concavity is a perpetual-only property; at tau 1, b .2 the price has positive
    second differences (max +1.33e-4 near S = 83), so no concavity is asserted at finite tau."""
    S = np.linspace(21.0, 300.0, 280)
    f = down_and_out_call(S, 100.0, 1.0, 0.05, 0.30, b=0.2).price
    assert float(np.max(np.diff(f, 2))) > 1e-4


# --------------------------------------------------------------------------------------------- #
# Greeks (delta, gamma only)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("key", [k for k, _ in CASES])
def test_greeks_vs_oracle_image_form_differences(key):
    S, K, T, r, sig, b, eta = key
    g = down_and_out_call(S, K, T, r, sig, b=b, eta=eta, greeks=True).greeks
    f = lambda s: O.eq55_image(s, K, T, r, sig, b, eta)  # noqa: E731
    h = 1e-5 * S
    fd_delta = (8 * (f(S + h) - f(S - h)) - (f(S + 2 * h) - f(S - 2 * h))) / (12 * h)
    hS = 1e-3 * S
    fd_gamma = (-f(S + 2 * hS) + 16 * f(S + hS) - 30 * f(S) + 16 * f(S - hS) - f(S - 2 * hS)) / (12 * hS**2)
    assert_close(g.delta, fd_delta, rtol=1e-8, label="delta vs oracle FD")
    assert_close(g.gamma, fd_gamma, rtol=1e-6, label="gamma vs oracle FD")
    assert g.vega is None and g.theta is None and g.rho is None and g.epsilon is None


def test_greeks_vs_oracle_chain_rule_with_bsm_greeks():
    """Chain rule on the image form with the oracle's BSM delta/gamma (contract §6.3)."""
    S, K, T, r, sig, b, eta = 100.0, 100.0, 1.0, 0.05, 0.30, 0.8, 0.2
    B = b * K * math.exp(-eta * T)
    a = 1.0 - 2.0 * (r - eta) / sig**2
    X = B * B / S
    F, F1, F2 = (S / B) ** a, a * (S / B) ** a / S, a * (a - 1.0) * (S / B) ** a / S**2
    I = O.bs(X, K, T, r, sig)
    I1 = O.bs_delta(X, K, T, r, sig) * (-B * B / S**2)
    I2 = O.bs_gamma(X, K, T, r, sig) * (B * B / S**2) ** 2 + O.bs_delta(X, K, T, r, sig) * 2 * B * B / S**3
    delta = O.bs_delta(S, K, T, r, sig) - (F1 * I + F * I1)
    gamma = O.bs_gamma(S, K, T, r, sig) - (F2 * I + 2 * F1 * I1 + F * I2)
    g = down_and_out_call(S, K, T, r, sig, b=b, eta=eta, greeks=True).greeks
    assert_close(g.delta, delta, rtol=1e-11, label="delta chain rule")
    assert_close(g.gamma, gamma, rtol=1e-10, label="gamma chain rule")


def test_greeks_self_consistency_central_differences():
    S = np.array([92.0, 100.0, 130.0])
    g = down_and_out_call(S, 100.0, 0.5, 0.03, 0.2, b=0.85, eta=0.05, greeks=True).greeks
    px = lambda s: down_and_out_call(s, 100.0, 0.5, 0.03, 0.2, b=0.85, eta=0.05).price  # noqa: E731
    h = 1e-6
    assert_close(g.delta, (px(S + h) - px(S - h)) / (2 * h), rtol=1e-6, label="FD delta")
    hS = 1e-4 * S
    assert_close(g.gamma, (px(S + hS) - 2 * px(S) + px(S - hS)) / hS**2, rtol=1e-5, label="FD gamma")


# --------------------------------------------------------------------------------------------- #
# low volatility, sigma = 0, homogeneity, input policy
# --------------------------------------------------------------------------------------------- #
def test_low_vol_with_eta_above_r_is_finite():
    """(S/B)^{-dbar} overflows a double when eta > r and sigma is small; the log-space image
    term stays finite (here it is negligible: the deterministic path stays above the barrier)."""
    S, K, T, r, b, eta = 110.8, 100.0, 1.0, 0.05, 0.9, 0.15
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for sig in (0.05, 0.02, 0.01, 0.005, 0.001):
            res = down_and_out_call(S, K, T, r, sig, b=b, eta=eta, greeks=True)
            van = O.bs(S, K, T, r, sig)
            assert np.isfinite(res.price) and np.isfinite(res.greeks.delta) and np.isfinite(res.greeks.gamma)
            assert -1e-12 * S <= res.price <= van + 1e-12 * S
            if sig <= 0.02:
                assert_close(res.price, van, rtol=1e-12, label=f"image negligible sigma={sig}")
    res = down_and_out_call(S, K, T, r, 0.05, b=b, eta=eta)
    assert_close(res.price, O.eq55_down_and_out(S, K, T, r, 0.05, b, eta), rtol=1e-9, label="sigma 5 %")


def test_sigma_zero_is_the_deterministic_limit():
    S = np.array([80.0, 92.0, 99.0, 120.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = down_and_out_call(S, 100.0, 1.0, 0.05, 0.0, b=0.9, eta=0.1)
    B = 90.0 * math.exp(-0.1)
    exp = np.where(S > B, np.maximum(S - 100.0 * math.exp(-0.05), 0.0), 0.0)
    assert_close(res.price, exp, atol=1e-300, rtol=1e-14, label="sigma = 0")
    assert "sigma_zero_limit" in res.diagnostics["flags"]


@pytest.mark.invariant
@pytest.mark.parametrize("k", [0.01, 7.0, 1e3])
def test_homogeneity_eq55_and_eq57(k):
    S = np.array([85.0, 92.0, 100.0, 140.0, 300.0])
    a = down_and_out_call(k * S, k * 100.0, 1.0, 0.05, 0.3, b=0.8, eta=0.1).price
    assert_close(a, k * down_and_out_call(S, 100.0, 1.0, 0.05, 0.3, b=0.8, eta=0.1).price,
                 rtol=1e-12, label=f"Eq. 55 k={k}")
    p = perpetual_down_and_out_call(k * S, k * 100.0, 0.05, 0.3, b=0.7).price
    assert_close(p, k * perpetual_down_and_out_call(S, 100.0, 0.05, 0.3, b=0.7).price, rtol=1e-12,
                 label=f"Eq. 57 k={k}")


def test_input_policy_eq55():
    one = down_and_out_call(np.array([100.0]), 100.0, 1.0, 0.05, 0.3, b=0.9, greeks=True)
    assert one.price.shape == (1,) and one.greeks.gamma.shape == (1,)
    assert one.diagnostics["barrier"].shape == (1,)
    res = down_and_out_call(np.array([100.0, np.nan]), 100.0, 1.0, 0.05, 0.3, b=np.array([0.9, 0.9]))
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    for kw, name in ((dict(S=math.inf), "S"), (dict(K=0.0), "K"), (dict(T=-1.0), "T"),
                     (dict(sigma=-0.1), "sigma"), (dict(r=math.inf), "r"), (dict(b=math.inf), "b"),
                     (dict(eta=math.inf), "eta")):
        a = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.3, b=0.9, eta=0.0)
        a.update(kw)
        with pytest.raises(ValueError, match=name):
            down_and_out_call(a["S"], a["K"], a["T"], a["r"], a["sigma"], b=a["b"], eta=a["eta"])
    with pytest.raises(TypeError):
        down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, 0.9)      # b is keyword-only
    with pytest.raises(ValueError, match="greeks"):
        down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, b=0.9, greeks="yes")
    with pytest.raises(ValueError, match="b"):
        down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, b=None)
    sc = down_and_out_call(100.0, 100.0, 1.0, 0.05, 0.3, b=0.9, greeks=True)
    assert isinstance(sc.greeks.delta, float) and isinstance(sc.diagnostics["barrier"], float)
    assert sc.greeks.extras == {} and sc.greeks.vega_kind == "sigma"


def test_negative_rate_and_flags_on_eq55():
    """Eq. 55 holds for any r (the image method needs no sign); diagnostics flags are a tuple. At
    r < 0 the value is European only (flag ``negative_rate_european_only``, review R3-F4)."""
    res = down_and_out_call(np.array([95.0, 120.0]), 100.0, 1.0, -0.01, 0.25, b=0.9, eta=0.02)
    ref = [O.eq55_down_and_out(s, 100.0, 1.0, -0.01, 0.25, 0.9, 0.02) for s in (95.0, 120.0)]
    assert_close(res.price, ref, rtol=1e-10, label="r < 0")
    assert res.diagnostics["flags"] == ("negative_rate_european_only",)
    assert res.diagnostics["n_knocked_out"] == 0


# --------------------------------------------------------------------------------------------- #
# Eq. 57 (GV-ME-13) and the tau -> infinity limit
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
@pytest.mark.parametrize("bS, value", list(GB["eq57"].items()))
def test_gv_me_13_eq57_values(bS, value):
    b, S = bS
    res = perpetual_down_and_out_call(S, 100.0, 0.05, 0.30, b=b)
    assert isinstance(res.price, float)
    assert_close(res.price, O.eq57_perpetual_doc(S, 100.0, 0.05, 0.30, b), rtol=1e-12, label="oracle")
    assert_close(res.price, value, rtol=1e-12, label="constant")
    assert res.measure == "Q" and res.model_id == "merton73:perpetual_down_and_out"


@pytest.mark.invariant
@pytest.mark.parametrize("b", [0.2, 0.5, 0.7, 0.9, 1.0])
def test_eq57_concave_and_bounded(b):
    S = np.linspace(b * 100.0, 400.0, 2001)
    f = perpetual_down_and_out_call(S, 100.0, 0.05, 0.30, b=b).price
    assert_close(f[0], 0.0, atol=1e-300, label="f(bK) = 0")
    assert np.all(np.diff(f, 2) <= 1e-12 * S[1:-1])
    assert np.all(f >= S - b * 100.0 - 1e-12 * S)
    assert np.all(f <= S + 1e-12 * S)


def test_eq57_edges():
    res = perpetual_down_and_out_call(np.array([50.0, 70.0, 100.0]), 100.0, 0.05, 0.3, b=0.7)
    assert res.diagnostics["knocked_out"].tolist() == [True, True, False]
    assert_close(res.price[:2], 0.0, atol=1e-300, label="knocked out")
    zero = perpetual_down_and_out_call(np.array([0.0, 50.0]), 100.0, 0.05, 0.3, b=0.0)
    assert_close(zero.price, [0.0, 50.0], atol=1e-300, rtol=1e-15, label="b = 0: S")
    with pytest.raises(ValueError, match="r"):
        perpetual_down_and_out_call(100.0, 100.0, 0.0, 0.3, b=0.7)
    s0 = perpetual_down_and_out_call(np.array([60.0, 100.0]), 100.0, 0.05, 0.0, b=0.7)
    assert_close(s0.price, [0.0, 100.0], atol=1e-300, rtol=1e-15, label="sigma = 0")


@pytest.mark.invariant
@pytest.mark.parametrize("tau", [600.0, 1000.0])
def test_eq55_tends_to_eq57_with_explicit_bound(tau):
    """ME-04 clarification: at r tau >= 30, |Eq55 - Eq57| <= K e^{-r tau} + 1e-12 S."""
    K, r, sig = 100.0, 0.05, 0.30
    for b in np.linspace(0.1, 1.0, 10):
        S = np.geomspace(b * K * 1.0001, 20 * K, 60)
        a = down_and_out_call(S, K, tau, r, sig, b=b).price
        p = perpetual_down_and_out_call(S, K, r, sig, b=b).price
        assert np.all(np.abs(a - p) <= K * math.exp(-r * tau) + 1e-12 * S)


def test_me_04_gap_at_tau_300_is_not_1e_8():
    """ME-04: the catalog's 'Eq. 55 at tau 300 matches Eq. 57 to ~1e-8' is false (2.3e-5)."""
    S = np.geomspace(70.0 * 1.0001, 2000.0, 200)
    gap = np.abs(down_and_out_call(S, 100.0, 300.0, 0.05, 0.3, b=0.7).price
                 - perpetual_down_and_out_call(S, 100.0, 0.05, 0.3, b=0.7).price)
    assert float(np.max(gap)) > 1e-6
    assert float(np.max(gap)) <= 100.0 * math.exp(-0.05 * 300.0)


def test_input_policy_eq57():
    one = perpetual_down_and_out_call(np.array([100.0]), 100.0, 0.05, 0.3, b=0.7)
    assert one.price.shape == (1,)
    assert isinstance(perpetual_down_and_out_call(100.0, 100.0, 0.05, 0.3, b=0.7).price, float)
    res = perpetual_down_and_out_call(np.array([100.0, np.nan]), 100.0, 0.05, 0.3, b=0.7)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
    for kw, name in ((dict(S=math.inf), "S"), (dict(K=0.0), "K"), (dict(sigma=-0.1), "sigma"),
                     (dict(r=math.inf), "r"), (dict(b=-0.5), "b")):
        a = dict(S=100.0, K=100.0, r=0.05, sigma=0.3, b=0.7)
        a.update(kw)
        with pytest.raises(ValueError, match=name):
            perpetual_down_and_out_call(a["S"], a["K"], a["r"], a["sigma"], b=a["b"])
