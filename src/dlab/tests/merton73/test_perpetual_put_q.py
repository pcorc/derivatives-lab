"""``dlab.models.perpetuals.perpetual_american_put_q`` ([X] perpetual American put with a continuous
yield q) and ``perpetual_exponent`` (the generalized root) (Phase 5 contract §6.2, §6.4; M2, M7).

The q-put is a project extension of Eq. 52 (replication before innovation, M2): it must equal
Eq. 52 at q = 0 (rtol 1e-14). Goldens come from ``dlab.tests._p5_oracle`` (its own root by the
textbook quadratic formula, boundary and value; envelope-theorem Greeks; the CRR-20000 200-year
lattice). ``perpetual_exponent`` is wired against the private FDM helper
``finite_difference._perpetual_boundary`` (a wiring test; FDM is not edited), paired with the
oracle root checks.

Sources: contract §0.3 M2, M7, §6.2, §6.4 (GV-ME-06, q-put Greeks, CRR 200 y, wiring row);
catalog ME.C05 gap (generalize the gamma root); ERRATA ME-10 (homogeneity), ME-25.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.models import finite_difference as fdm
from dlab.models.perpetuals import (perpetual_american_put, perpetual_american_put_q,
                                    perpetual_exponent)
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

G6 = O.GOLDENS["GV-ME-06"].values
GD = O.GOLDENS["Derived Greeks"].values["q_put_q2"]
K, R, SIG = 100.0, 0.05, 0.30


@pytest.mark.parametrize("q, key", [(0.0, "q0"), (0.02, "q2"), (0.05, "q5")])
def test_gv_me_06_root_boundary_value(q, key):
    res = perpetual_american_put_q(100.0, K, R, SIG, q)
    o = O.perpetual_put_q(100.0, K, R, q, SIG)
    gold = G6[key]
    d = res.diagnostics
    assert_close(d["root"], o["root"], rtol=1e-12, label="root vs oracle")
    assert_close(d["root"], gold["root"], rtol=1e-12, label="root constant")
    assert_close(d["exercise_boundary"], o["S_star"], rtol=1e-12, label="S*")
    assert_close(d["exercise_boundary"], gold["S_star"], rtol=1e-12, label="S* constant")
    assert_close(res.price, o["value"], rtol=1e-12, label="value")
    assert_close(res.price, gold["value"], rtol=1e-12, label="value constant")
    assert res.measure == "Q" and res.model_id == "merton73:perpetual_put_q"


def test_q_zero_equals_eq52():
    """M2: the [X] function reproduces Eq. 52 at q = 0 (rtol 1e-14), Greeks included."""
    S = np.array([10.0, 52.0, 53.0, 60.0, 100.0, 150.0, 400.0, 1e3])
    for r, s in ((0.05, 0.3), (0.02, 0.15), (0.08, 0.6), (0.05, 0.05)):
        a = perpetual_american_put_q(S, K, r, s, 0.0, True)
        b = perpetual_american_put(S, K, r, s, True)
        assert_close(a.price, b.price, rtol=1e-14, label=f"price r={r} s={s}")
        assert_close(a.diagnostics["root"], -2 * r / s**2, rtol=1e-14, label="root = -gamma")
        for name in ("delta", "gamma", "vega", "rho"):
            assert_close(getattr(a.greeks, name), getattr(b.greeks, name), rtol=1e-13,
                         atol=1e-300, label=f"{name} r={r} s={s}")


def test_slope_at_boundary_is_minus_one():
    Sb = O.perpetual_put_q(100.0, K, R, 0.02, SIG)["S_star"]
    h = 1e-5
    v0 = perpetual_american_put_q(Sb, K, R, SIG, 0.02).price
    v1 = perpetual_american_put_q(Sb + h, K, R, SIG, 0.02).price
    assert_close(v0, K - Sb, rtol=1e-12, label="value matching")
    slope = (v1 - v0) / h
    assert abs(slope + 1.0) <= 1e-5, slope
    assert_close(slope, -0.9999998, atol=5e-8, label="slope at S*+ (contract)")


def test_greeks_vs_oracle_q2():
    g = perpetual_american_put_q(100.0, K, R, SIG, 0.02, True).greeks
    o = O.perpetual_put_q_greeks(100.0, K, R, 0.02, SIG)
    for name in ("delta", "gamma", "vega", "rho", "epsilon"):
        assert_close(getattr(g, name), o[name], rtol=1e-10, label=f"oracle {name}")
        assert_close(getattr(g, name), GD[name], rtol=1e-10, label=f"constant {name}")
    assert_close(g.theta, 0.0, atol=1e-300, label="theta 0")


def test_greeks_vs_central_differences_q2():
    S, q = 100.0, 0.02
    g = perpetual_american_put_q(S, K, R, SIG, q, True).greeks

    def px(S=S, r=R, s=SIG, q=q):
        return perpetual_american_put_q(S, K, r, s, q).price

    h = 1e-6
    assert_close(g.delta, (px(S=S + h) - px(S=S - h)) / (2 * h), rtol=1e-6, label="FD delta")
    hS = 1e-4 * S
    assert_close(g.gamma, (px(S=S + hS) - 2 * px() + px(S=S - hS)) / hS**2, rtol=1e-6,
                 label="FD gamma")
    assert_close(g.vega, (px(s=SIG + h) - px(s=SIG - h)) / (2 * h), rtol=1e-6, label="FD vega")
    assert_close(g.rho, (px(r=R + h) - px(r=R - h)) / (2 * h), rtol=1e-6, label="FD rho")
    assert_close(g.epsilon, (px(q=q + h) - px(q=q - h)) / (2 * h), rtol=1e-6, label="FD epsilon")


def test_exercise_region_and_boundary_flags():
    """The boundary cell is the reported S* (the oracle's textbook-formula root may differ from the
    cancellation-free root in the last bit, so S* is first checked against the oracle)."""
    Sb = perpetual_american_put_q(100.0, K, R, SIG, 0.02).diagnostics["exercise_boundary"]
    assert_close(Sb, O.perpetual_put_q(100.0, K, R, 0.02, SIG)["S_star"], rtol=1e-14, label="S*")
    S = np.array([0.0, 30.0, Sb, 90.0])
    res = perpetual_american_put_q(S, K, R, SIG, 0.02, True)
    assert_close(res.price[:3], K - S[:3], rtol=1e-15, label="K - S")
    assert res.diagnostics["exercise_now"].tolist() == [True, True, True, False]
    g = res.greeks
    assert_close(g.delta[:3], -1.0, rtol=1e-12, label="delta -1")
    for name in ("vega", "rho", "epsilon"):
        assert_close(getattr(g, name)[:3], 0.0, atol=1e-300, label=name)
    root = res.diagnostics["root"][2]
    assert_close(g.gamma[2], root * (root - 1.0) * (K - Sb) / Sb**2, rtol=1e-12, label="gamma at S*")
    assert res.diagnostics["gamma_one_sided_at_boundary"].tolist() == [False, False, True, False]


@pytest.mark.invariant
@pytest.mark.parametrize("k", [0.01, 7.0, 1e3])
def test_homogeneity(k):
    S = np.array([30.0, 47.0, 60.0, 100.0, 250.0])
    assert_close(perpetual_american_put_q(k * S, k * K, R, SIG, 0.02).price,
                 k * perpetual_american_put_q(S, K, R, SIG, 0.02).price, rtol=1e-12, label=f"k={k}")


@pytest.mark.replication
def test_long_maturity_crr_constants_within_0_1_percent():
    """Approximate replication: the oracle's CRR-20000 American put at T = 200 y (26.851847 at
    q 2 %, 32.566159 at q 5 %) lies within 0.1 % of the perpetual [X] value; a CRR-4000 recompute
    (fast) agrees too."""
    for q in (0.02, 0.05):
        v = perpetual_american_put_q(100.0, K, R, SIG, q).price
        assert abs(G6["crr20000_200y"][q] / v - 1.0) <= 1e-3
        assert abs(O.crr(100.0, K, 200.0, R, SIG, q, "put", american=True, n=4000) / v - 1.0) <= 1e-3


@pytest.mark.slow
@pytest.mark.replication
def test_long_maturity_crr_20000_recomputed():
    """Approximate replication (contract §6.4 row, @slow: about 5.5 s per lattice measured)."""
    for q in (0.02, 0.05):
        v = perpetual_american_put_q(100.0, K, R, SIG, q).price
        crr = O.crr(100.0, K, 200.0, R, SIG, q, "put", american=True, n=20000)
        assert_close(crr, G6["crr20000_200y"][q], rtol=1e-10, label="oracle lattice constant")
        assert abs(crr / v - 1.0) <= 1e-3


# --------------------------------------------------------------------------------------------- #
# perpetual_exponent
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("q, right", [(0.0, "put"), (0.02, "put"), (0.02, "call"), (0.05, "call"),
                                      (-0.01, "put")])
def test_wiring_perpetual_exponent_vs_fdm_boundary(q, right):
    """Wiring: K g/(g - 1) equals the FDM private ``_perpetual_boundary`` (rtol 1e-14)."""
    g = perpetual_exponent(R, q, SIG, right)
    assert isinstance(g, float)
    assert_close(K * g / (g - 1.0), fdm._perpetual_boundary(K, R, q, SIG, right), rtol=1e-14,
                 label=f"{right} q={q}")


def test_perpetual_exponent_contract_values_and_quadratic():
    assert_close(K * (g := perpetual_exponent(R, 0.0, SIG)) / (g - 1.0), 52.6315789474, rtol=1e-11,
                 label="C* q 0")
    assert_close(K * (g := perpetual_exponent(R, 0.02, SIG)) / (g - 1.0), 47.3828410963, rtol=1e-11,
                 label="S* q 2 %")
    assert_close(K * (g := perpetual_exponent(R, 0.02, SIG, "call")) / (g - 1.0), 527.6171589,
                 rtol=1e-9, label="call boundary q 2 %")
    r = np.array([0.01, 0.05, 0.2])[:, None]
    q = np.array([-0.02, 0.0, 0.03])[None, :]
    for right in ("put", "call"):
        qq = np.where(q > 0, q, 0.03) if right == "call" else q
        g = perpetual_exponent(r, qq, 0.25, right)
        assert g.shape == (3, 3)
        resid = 0.5 * 0.25**2 * g**2 + (r - qq - 0.5 * 0.25**2) * g - r
        # residual within 1e-15 max(1, g^2) per cell (as a ratio to that budget)
        assert_close(resid / np.maximum(1.0, g**2), 0.0, atol=1e-15, label=f"quadratic {right}")
        assert np.all(g < 0) if right == "put" else np.all(g > 1)


def test_perpetual_exponent_domain():
    with pytest.raises(ValueError, match="r"):
        perpetual_exponent(0.0, 0.0, SIG, "put")
    with pytest.raises(ValueError, match="q"):
        perpetual_exponent(R, 0.0, SIG, "call")
    with pytest.raises(ValueError, match="sigma"):
        perpetual_exponent(R, 0.0, 0.0, "put")
    with pytest.raises(ValueError, match="right"):
        perpetual_exponent(R, 0.0, SIG, "straddle")
    with pytest.raises(ValueError, match="r"):
        perpetual_exponent(math.inf, 0.0, SIG)
    assert np.isnan(perpetual_exponent(np.array([np.nan]), 0.0, SIG)[0])


# --------------------------------------------------------------------------------------------- #
# domain and input policy
# --------------------------------------------------------------------------------------------- #
def test_domain_raises():
    with pytest.raises(ValueError, match="r"):
        perpetual_american_put_q(100.0, K, 0.0, SIG, 0.02)
    with pytest.raises(ValueError, match="sigma"):
        perpetual_american_put_q(100.0, K, R, 0.0, 0.02)
    with pytest.raises(ValueError, match="q"):
        perpetual_american_put_q(100.0, K, R, SIG, math.inf)
    with pytest.raises(ValueError, match="K"):
        perpetual_american_put_q(100.0, 0.0, R, SIG, 0.02)


def test_r1_and_nan():
    one = perpetual_american_put_q(np.array([100.0]), K, R, SIG, 0.02, True)
    assert one.price.shape == (1,) and one.greeks.epsilon.shape == (1,)
    sc = perpetual_american_put_q(100.0, K, R, SIG, 0.02, True)
    assert isinstance(sc.price, float) and isinstance(sc.diagnostics["root"], float)
    res = perpetual_american_put_q(100.0, K, R, SIG, np.array([0.02, np.nan]))
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1])
