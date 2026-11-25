"""``dlab.models.perpetuals.perpetual_american_put``: Merton (1973) Eq. 49-52, the perpetual American
put (Phase 5 contract §6.2, §6.4; decisions M2, M7).

Goldens: ``dlab.tests._p5_oracle`` (Eq. 52 in the spec's literal log form, the derived Greeks, the
CRR-5000 100-year lattice constant) and an in-test 50-digit ``decimal`` evaluation of Eq. 52 (exact
arithmetic on the binary inputs) where the oracle's literal form loses digits: at sigma = 1 % the
spec form ``ln S + ln(1 + gamma) - ln gamma - ln K`` cancels (relative error 9.1e-13 at S = 110,
1.6e-10 at sigma = 0.1 %), so those cells are pinned to the decimal reference at rtol 1e-12 and to
the oracle at its own conditioning (2e-12). Central differences of the dlab price check the Greeks
are derivatives of the price.

Sources: contract §0.3 M2, M7, §6.2, §6.4 (GV-ME-05, Eq. 52 Greeks and properties, r <= 0, sigma =
0); SPEC_MERTON_1973 §3.8, §6.4, §9.2, §9.5; catalog ME.C05; ERRATA ME-25 (goldens; no gamma floor),
ME-02 (CRR 100 y within 0.1 %), ME-10 (homogeneity), M2 (Eq. 52 verified correct).
"""
from __future__ import annotations

import math
import warnings
from decimal import Decimal, localcontext

import numpy as np
import pytest

from dlab.models.perpetuals import perpetual_american_put
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close

G5 = O.GOLDENS["GV-ME-05,05b"].values
GD = O.GOLDENS["Derived Greeks"].values["eq52"]
K, R, SIG = 100.0, 0.05, 0.30


def eq52_decimal(S: float, K: float, r: float, sigma: float) -> float:
    """Eq. 52 in 50-digit decimal arithmetic on the exact binary inputs (independent reference)."""
    with localcontext() as ctx:
        ctx.prec = 50
        S_, K_, r_, s_ = (Decimal(float(x)) for x in (S, K, r, sigma))
        g = 2 * r_ / (s_ * s_)
        Cs = g * K_ / (1 + g)
        if S_ <= Cs:
            return float(K_ - S_)
        lnG = (K_ / (1 + g)).ln() - g * ((1 + g) * S_ / (g * K_)).ln()
        return float(lnG.exp())


# --------------------------------------------------------------------------------------------- #
# GV-ME-05 goldens
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_gv_me_05_value_boundary_and_exponent():
    """Exact replication of the ME-25 supplement: gamma, C*, G at S = K = 100, r 5 %, sigma 30 %."""
    res = perpetual_american_put(100.0, K, R, SIG)
    assert isinstance(res.price, float)
    assert_close(res.price, O.perpetual_put(100.0, K, R, SIG), rtol=1e-12, label="oracle G")
    assert_close(res.price, G5["G"], rtol=1e-12, label="G 23.2146791256")
    assert_close(res.price, eq52_decimal(100.0, K, R, SIG), rtol=1e-14, label="decimal G")
    d = res.diagnostics
    assert_close(d["gamma_exponent"], G5["gamma"], rtol=1e-15, label="gamma")
    assert_close(d["exercise_boundary"], G5["C_star"], rtol=1e-14, label="C*")
    assert_close(d["exercise_boundary"], O.perpetual_put_boundary(K, R, SIG), rtol=1e-14, label="C*")
    assert res.measure == "Q" and res.model_id == "merton73:perpetual_put"
    assert d["exercise_now"] is False
    assert res.diagnostics["flags"] == ()


@pytest.mark.replication
def test_gv_me_05_value_matching_and_high_contact():
    Cs = O.perpetual_put_boundary(K, R, SIG)
    at = perpetual_american_put(Cs, K, R, SIG)
    assert_close(at.price, K - Cs, rtol=1e-12, label="G(C*) = K - C*")
    assert_close(at.price, 47.3684210526, rtol=1e-11, label="47.3684210526")
    h = 1e-5
    slope = (perpetual_american_put(Cs + h, K, R, SIG).price - at.price) / h
    assert abs(slope + 1.0) <= 1e-5, slope                      # contract: within 1e-5 of -1
    # the quotient amplifies the ~1e-14 value rounding by 1/h, so the documented oracle slope
    # (-0.99999979426) and the second-order expansion -1 + gamma_S(C*+) h/2 agree to ~1e-8 only
    gam = 2 * R / SIG**2
    second = -1.0 + 0.5 * gam * (gam + 1.0) * (K - Cs) / Cs**2 * h
    assert_close(slope, second, atol=1e-8, label="slope vs -1 + gamma h/2")
    assert_close(slope, G5["slope_at_C_star"], atol=1e-8, label="oracle slope at C*+")


@pytest.mark.replication
@pytest.mark.parametrize("S, key", [(100.0, "sigma1pct_G100"), (110.0, "sigma1pct_G110")])
def test_gv_me_05_low_vol_against_decimal_reference(S, key):
    res = perpetual_american_put(S, K, R, 0.01)
    assert_close(res.diagnostics["exercise_boundary"], G5["sigma1pct_C_star"], rtol=1e-14,
                 label="C* at sigma 1 %")
    assert_close(res.price, eq52_decimal(S, K, R, 0.01), rtol=1e-12, label="decimal")
    # the oracle uses the spec's literal log form (9.1e-13 relative error at S = 110)
    assert_close(res.price, G5[key], rtol=2e-12, label="oracle constant")


@pytest.mark.replication
def test_gv_me_05_tiny_rate_no_gamma_floor():
    """ME-25: no gamma floor; r = 1e-6 gives 99.973971."""
    res = perpetual_american_put(100.0, K, 1e-6, SIG)
    assert_close(res.price, G5["r1e-6_G100"], rtol=1e-12, label="r 1e-6")
    assert_close(res.price, O.perpetual_put(100.0, K, 1e-6, SIG), rtol=1e-12, label="oracle")


def test_decimal_reference_grid_including_huge_gamma():
    """The log form used here keeps full accuracy where the spec's literal form cancels
    (gamma up to 1e5: sigma 0.1 %)."""
    S = np.array([60.0, 99.0, 100.0, 101.0, 120.0, 400.0, 1e4])
    for r, s in ((0.05, 0.3), (0.02, 0.6), (0.05, 0.01), (0.05, 0.001), (0.10, 0.05), (1e-4, 1.0)):
        got = perpetual_american_put(S, K, r, s).price
        ref = np.array([eq52_decimal(x, K, r, s) for x in S])
        pos = ref > 0
        lnG = np.abs(np.log(np.where(pos, ref, 1.0)))
        tol = 64.0 * np.finfo(float).eps * np.maximum(1.0, lnG)
        # per-cell relative tolerance 64 eps max(1, |ln G|), as a ratio to the cell's budget
        rel = (got[pos] - ref[pos]) / (ref[pos] * tol[pos])
        assert_close(rel, 0.0, atol=1.0, label=f"decimal grid r={r} sigma={s} (err / budget)")


@pytest.mark.replication
def test_crr_5000_at_100_years_within_0_1_percent():
    """ME-02: the CRR-5000 American put at tau = 100 y is within 0.1 % of Eq. 52 (lattice constant
    from the oracle; B6 owns the engine-side long-maturity tests)."""
    G = perpetual_american_put(100.0, K, R, SIG).price
    assert abs(G5["crr5000_100y"] / G - 1.0) <= 1e-3


# --------------------------------------------------------------------------------------------- #
# Greeks (continuation side; exercise region; boundary)
# --------------------------------------------------------------------------------------------- #
def test_greeks_vs_oracle():
    g = perpetual_american_put(100.0, K, R, SIG, True).greeks
    o = O.perpetual_put_greeks(100.0, K, R, SIG)
    for name in ("delta", "gamma", "vega", "rho"):
        assert_close(getattr(g, name), o[name], rtol=1e-10, label=f"oracle {name}")
        assert_close(getattr(g, name), GD[name], rtol=1e-10, label=f"constant {name}")
    assert_close(g.theta, 0.0, atol=1e-300, label="theta = 0 (perpetual)")
    assert g.epsilon is None


def test_greeks_vs_central_differences():
    S = 100.0
    g = perpetual_american_put(S, K, R, SIG, True).greeks

    def px(S=S, r=R, s=SIG):
        return perpetual_american_put(S, K, r, s).price

    h = 1e-6
    assert_close(g.delta, (px(S=S + h) - px(S=S - h)) / (2 * h), rtol=1e-6, label="FD delta")
    hS = 1e-4 * S
    assert_close(g.gamma, (px(S=S + hS) - 2 * px() + px(S=S - hS)) / hS**2, rtol=1e-6,
                 label="FD gamma")
    assert_close(g.vega, (px(s=SIG + h) - px(s=SIG - h)) / (2 * h), rtol=1e-6, label="FD vega")
    assert_close(g.rho, (px(r=R + h) - px(r=R - h)) / (2 * h), rtol=1e-6, label="FD rho")


def test_exercise_region_and_boundary_cell():
    Cs = O.perpetual_put_boundary(K, R, SIG)
    S = np.array([0.0, 20.0, Cs, 80.0])
    res = perpetual_american_put(S, K, R, SIG, True)
    assert_close(res.price[:3], K - S[:3], rtol=1e-15, label="K - S in the exercise region")
    assert res.diagnostics["exercise_now"].tolist() == [True, True, True, False]
    g = res.greeks
    assert_close(g.delta[:3], -1.0, rtol=1e-12, label="delta -1")
    assert_close(g.gamma[:2], 0.0, atol=1e-300, label="gamma 0 inside")
    assert_close(g.vega[:3], 0.0, atol=1e-300, label="vega 0")
    assert_close(g.rho[:3], 0.0, atol=1e-300, label="rho 0")
    # S = C*: continuation-side gamma gamma (gamma + 1)(K - C*)/C*^2, flagged (M7)
    gam = 2 * R / SIG**2
    assert_close(g.gamma[2], gam * (gam + 1.0) * (K - Cs) / Cs**2, rtol=1e-12, label="gamma at C*")
    assert res.diagnostics["gamma_one_sided_at_boundary"].tolist() == [False, False, True, False]
    assert "gamma_one_sided_at_boundary" in res.diagnostics["flags"]
    assert "exercise_now" in res.diagnostics["flags"]
    assert res.diagnostics["n_exercise_now"] == 3


@pytest.mark.invariant
def test_properties_bounds_and_monotonicity():
    S = np.linspace(0.0, 400.0, 801)
    res = perpetual_american_put(S, K, R, SIG, True)
    G = res.price
    assert np.all(G >= np.maximum(K - S, 0.0) - 1e-12 * K)
    assert np.all(G <= K + 1e-12 * K)
    assert np.all(np.diff(G) <= 1e-12 * K)                      # non-increasing in S
    assert np.all(res.greeks.vega >= 0.0) and np.all(res.greeks.rho <= 0.0)
    assert_close(res.greeks.theta, 0.0, atol=1e-300, label="theta 0")


@pytest.mark.invariant
@pytest.mark.parametrize("k", [0.01, 7.0, 1e3])
def test_homogeneity(k):
    S = np.array([30.0, 52.0, 60.0, 100.0, 250.0, 1e4])
    assert_close(perpetual_american_put(k * S, k * K, R, SIG).price,
                 k * perpetual_american_put(S, K, R, SIG).price, rtol=1e-12, label=f"k={k}")


# --------------------------------------------------------------------------------------------- #
# domain: r <= 0 raises; sigma = 0 limit; input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("r", [0.0, -0.01, np.array([0.05, 0.0])])
def test_nonpositive_rate_raises(r):
    with pytest.raises(ValueError, match="r"):
        perpetual_american_put(100.0, K, r, SIG)


def test_sigma_zero_deterministic_limit():
    S = np.array([50.0, 99.0, 100.0, 101.0, 150.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = perpetual_american_put(S, K, R, 0.0, True)
    assert_close(res.price, np.maximum(K - S, 0.0), atol=1e-300, rtol=1e-15, label="(K - S)+")
    assert res.diagnostics["sigma_zero_limit"].tolist() == [True] * 5
    assert "sigma_zero_limit" in res.diagnostics["flags"]
    g = res.greeks
    assert_close(g.delta[[0, 1, 3, 4]], [-1.0, -1.0, 0.0, 0.0], atol=1e-300, rtol=1e-15, label="delta")
    assert np.isnan(g.gamma[2]) and any("gamma" in m for m in res.diagnostics["warnings"])
    assert_close(g.gamma[[0, 1, 3, 4]], 0.0, atol=1e-300, label="gamma off the kink")
    assert_close(g.vega, 0.0, atol=1e-300, label="vega")


def test_gamma_underflow_is_the_r_to_zero_limit():
    """2r/sigma^2 underflowing to 0 (r = 5e-324, sigma = 10) gives the gamma -> 0+ limit G = K with
    finite Greeks (ln gamma is taken in logs), not NaN / inf."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        res = perpetual_american_put(np.array([50.0, 100.0]), K, 5e-324, 10.0, True)
    assert_close(res.price, K, rtol=1e-15, label="G -> K")
    g = res.greeks
    for name in ("delta", "gamma", "vega", "rho", "theta"):
        assert np.all(np.isfinite(getattr(g, name))), name
    assert_close(g.delta, 0.0, atol=1e-300, label="delta -> 0")
    # rho = -2 G ln(S/C*)/sigma^2 with ln(S/C*) = ln(S/K) - ln(gamma) (log divergence as r -> 0)
    ln_gamma = math.log(2 * 5e-324) - 2 * math.log(10.0)
    assert_close(g.rho, -2.0 * K * (np.log(np.array([50.0, 100.0]) / K) - ln_gamma) / 100.0,
                 rtol=1e-12, label="rho")
    assert res.diagnostics["flags"] == ()


def test_r1_nan_and_dinf():
    one = perpetual_american_put(np.array([100.0]), K, R, SIG, True)
    assert one.price.shape == (1,) and one.greeks.vega.shape == (1,)
    assert one.diagnostics["exercise_boundary"].shape == (1,)
    sc = perpetual_american_put(100.0, K, R, SIG, True)
    assert isinstance(sc.greeks.delta, float) and isinstance(sc.diagnostics["exercise_boundary"], float)
    res = perpetual_american_put(np.array([100.0, np.nan, 100.0]), K, np.array([R, R, np.nan]), SIG)
    assert np.isfinite(res.price[0]) and np.isnan(res.price[1]) and np.isnan(res.price[2])
    for kw, name in ((dict(S=math.inf), "S"), (dict(K=math.inf), "K"), (dict(r=math.inf), "r"),
                     (dict(sigma=math.inf), "sigma"), (dict(K=0.0), "K"), (dict(S=-1.0), "S"),
                     (dict(sigma=-0.1), "sigma")):
        a = dict(S=100.0, K=K, r=R, sigma=SIG)
        a.update(kw)
        with pytest.raises(ValueError, match=name):
            perpetual_american_put(a["S"], a["K"], a["r"], a["sigma"])
    with pytest.raises(ValueError, match="greeks"):
        perpetual_american_put(100.0, K, R, SIG, "yes")
