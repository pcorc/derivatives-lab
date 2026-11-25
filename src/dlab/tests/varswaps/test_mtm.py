"""Tests for ``dlab.varswaps.mtm.mark_variance_swap`` (Phase 5 contract §4.5, §4.6; decisions
V11, V12, V13).

Goldens: ``_p5_oracle`` G06 / G07 (seasoned MTM 186,250 at DF 1 and 181,651.471115 at r 5%,
tau 0.5; the mid-life example on prices [100, 101, 99, 100] with N_exp 6, n_t 3, K 20, K_tT 18:
35,047.253745 at r 0 and 35,028.055031 with the calendar DF e^{-0.04 x 5/365} =
0.999452204889079) and G09 (vol vega 9,512,294.2450 raw = 95,122.942450 per vol pt at inception,
K 20, r 5%, T 1; the +1 vol-pt bump 102,500; the central difference 100,000; the seasoned vega
43,888.946041 per vol pt), plus exact arithmetic for the limits. The finite-difference checks
(VS-05) are run on ``mark_variance_swap`` itself against those goldens.

Sources: SPEC_variance_swaps §3.6, §6.4, §9; catalog VS.C07, VS.C13; ERRATA VS-04, VS-05, VS-12;
contract §0.3 V11-V13, §0.5, §4.5, §4.6, §14 #4, #11, #32.
"""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve
from dlab.core.result import GreekVector
from dlab.data.schemas import PriceSeries
from dlab.greeks.units import to_display
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.varswaps import mtm as mt
from dlab.varswaps.conventions import VarSwapTerms
from dlab.varswaps.mtm import CAP_REASON, VarSwapMark, mark_variance_swap
from dlab.varswaps.notional import payoff
from dlab.varswaps.realized import realized_variance

G6 = O.GOLDENS["G06,G07"].values
G9 = O.GOLDENS["G09"].values
G1 = O.GOLDENS["G01-G03"].values
PRICES = np.array(G1["prices"])
NVAR = 2500.0
NUMERIC_FIELDS = ("value", "realized_leg", "remaining_leg", "strike_leg", "variance_vega",
                  "vol_vega", "weight_elapsed", "discount_factor")


def _terms(N_exp, **kw):
    base = dict(strike_vol_pts=20.0, notional_variance=NVAR, N_exp=N_exp)
    base.update(kw)
    return VarSwapTerms(**base)


def _per_vol_pt(m: VarSwapMark) -> float:
    return to_display(GreekVector(vega=m.vol_vega), spot=1.0)["vega"]


# --------------------------------------------------------------------------------------------- #
# values
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_seasoned_mtm_g06():
    """Exact replication (VS-04 check): half realized at 25 (625 var pts), remaining 18 (324),
    K 20 (400): 2500 (0.5 625 + 0.5 324 - 400) = 186,250 at DF 1."""
    t = _terms(2)
    m = mark_variance_swap(t, realized_elapsed=625.0, n_elapsed=1, fair_var_pts_remaining=324.0,
                           discount=1.0)
    assert_close(m.value, G6["mtm_DF1"], rtol=1e-12, label="MTM DF 1 (G06)")
    assert_close(m.value, O.mtm_value(notional_var=NVAR, sigma2_elapsed=625.0, K2_remaining=324.0,
                                      K2=400.0, w=0.5), rtol=1e-15)
    df = math.exp(-0.05 * 0.5)
    m5 = mark_variance_swap(t, realized_elapsed=625.0, n_elapsed=1, fair_var_pts_remaining=324.0,
                            discount=df)
    assert_close(m5.value, G6["mtm_r5_tau05"], rtol=1e-12, label="MTM r 5% tau .5 (G06)")
    mc = mark_variance_swap(t, realized_elapsed=625.0, n_elapsed=1, fair_var_pts_remaining=324.0,
                            discount=DiscountCurve.flat(0.05), tau_remaining=0.5)
    assert_close(mc.value, G6["mtm_r5_tau05"], rtol=1e-12, label="curve route")
    assert_close(mc.discount_factor, df, rtol=1e-15)
    # legs: realized + remaining + strike = value
    assert_close(m5.realized_leg, NVAR * df * 0.5 * 625.0, rtol=1e-15)
    assert_close(m5.remaining_leg, NVAR * df * 0.5 * 324.0, rtol=1e-15)
    assert_close(m5.strike_leg, -NVAR * df * 400.0, rtol=1e-15)
    assert_close(m5.realized_leg + m5.remaining_leg + m5.strike_leg, m5.value, rtol=1e-12)
    assert_close(m5.weight_elapsed, 0.5, rtol=1e-15)


@pytest.mark.replication
def test_mid_life_g07_float_route():
    """Derived (VS-04, VS-12): prices [100, 101, 99, 100] give sigma^2_{0,t} = 504.0378 on the
    elapsed basis A/n_t; N_exp 6, n_t 3, K_tT 18. The value 2500 (0.5 sigma^2 + 0.5 324 - 400)
    cancels about 18x, so the G07 goldens are 60-digit decimal values (review R5-10;
    tests/infra/test_p5_oracle_exact.py): rtol 1e-12 then leaves ~1000x headroom for an accurate
    log return, where the earlier log-difference golden left 1.5x."""
    t = _terms(6)
    s2 = G6["elapsed_A_over_nt"]
    m0 = mark_variance_swap(t, realized_elapsed=s2, n_elapsed=3, fair_var_pts_remaining=18.0**2,
                            discount=1.0)
    assert_close(m0.value, G6["midlife_r0"], rtol=1e-12, label="G07 r 0")
    df = G6["DF_r4_5d"]
    assert_close(df, math.exp(-0.04 * 5.0 / 365.0), rtol=1e-15)       # hand value
    m4 = mark_variance_swap(t, realized_elapsed=s2, n_elapsed=3, fair_var_pts_remaining=324.0,
                            discount=df)
    assert_close(m4.value, G6["midlife_r4_5d"], rtol=1e-12, label="G07 r 4%, 5 calendar days")


def test_mid_life_g07_object_route_equals_float_route():
    t = _terms(6)
    rv = realized_variance(PRICES, N_exp=6)
    a = mark_variance_swap(t, realized_elapsed=rv, fair_var_pts_remaining=324.0, discount=1.0)
    b = mark_variance_swap(t, realized_elapsed=rv.var_points_elapsed, n_elapsed=3,
                           fair_var_pts_remaining=324.0, discount=1.0)
    for f in NUMERIC_FIELDS:
        assert_close(getattr(a, f), getattr(b, f), rtol=1e-15, atol=1e-300, label=f)
    assert_close(a.value, G6["midlife_r0"], rtol=1e-12)
    # n_elapsed may repeat the object's count, never contradict it
    c = mark_variance_swap(t, realized_elapsed=rv, n_elapsed=3, fair_var_pts_remaining=324.0,
                           discount=1.0)
    assert_close(c.value, a.value, rtol=1e-15)
    with pytest.raises(ValueError, match="n_elapsed"):
        mark_variance_swap(t, realized_elapsed=rv, n_elapsed=2, fair_var_pts_remaining=324.0,
                           discount=1.0)
    assert a.diagnostics["realized_source"] == "RealizedVariance"
    assert b.diagnostics["realized_source"] == "float"


def test_object_route_never_uses_the_contract_basis_partial_accrual():
    """VS-04: the A/N_exp partial accrual (252.0189) would double-weight by n_t/N_exp."""
    t = _terms(6)
    rv = realized_variance(PRICES, N_exp=6)
    m = mark_variance_swap(t, realized_elapsed=rv, fair_var_pts_remaining=324.0, discount=1.0)
    wrong = O.mtm_value(notional_var=NVAR, sigma2_elapsed=G6["contract_partial_N6"],
                        K2_remaining=324.0, K2=400.0, w=0.5)
    assert abs(m.value - wrong) > 1e5
    assert_close(m.realized_leg, NVAR * 0.5 * G6["elapsed_A_over_nt"], rtol=1e-12)


def test_object_route_consistency_checks():
    rv = realized_variance(PRICES, N_exp=6)
    with pytest.raises(ValueError, match="realized_elapsed"):        # A basis mismatch
        mark_variance_swap(_terms(6, A=260), realized_elapsed=rv, fair_var_pts_remaining=324.0,
                           discount=1.0)
    with pytest.raises(ValueError, match="realized_elapsed"):        # N_exp mismatch
        mark_variance_swap(_terms(8), realized_elapsed=rv, fair_var_pts_remaining=324.0,
                           discount=1.0)
    # a RealizedVariance without N_exp is accepted (its elapsed basis does not depend on it)
    m = mark_variance_swap(_terms(8), realized_elapsed=realized_variance(PRICES),
                           fair_var_pts_remaining=324.0, discount=1.0)
    assert_close(m.weight_elapsed, 3.0 / 8.0, rtol=1e-15)
    with pytest.raises(ValueError, match="n_elapsed"):               # more returns than N_exp
        mark_variance_swap(_terms(2), realized_elapsed=realized_variance(PRICES),
                           fair_var_pts_remaining=324.0, discount=1.0)


def test_object_route_refuses_the_actual_divisor_before_the_last_observation():
    """R2-VS-02: ``divisor="actual"`` with n_obs < N_exp is a final-settlement disruption policy (A/n
    on a short window); the mark weights the elapsed variance by n_t/N_exp and cannot apply it, so it
    refuses the object (ValueError naming realized_elapsed) instead of silently returning the A/N_exp
    settlement. On prices [100, 101, 99, 100] with N_exp 4 the two policies settle at
    2500 (504.0378029962 − 400) = 260,094.507 ("actual") vs 2500 (378.0283522472 − 400) = −54,929.119
    ("expected", G01-G03 goldens); the mark returned the latter for both."""
    t4 = _terms(4)
    act = realized_variance(PRICES, N_exp=4, divisor="actual")
    assert set(act.flags) == {"n_obs_lt_expected", "divisor_actual_n"}
    with pytest.raises(ValueError, match="realized_elapsed"):
        mark_variance_swap(t4, realized_elapsed=act, fair_var_pts_remaining=0.0, discount=1.0)
    # the default policy: the fair-0 mark is the A/N_exp settlement, and the policy is recorded
    exp = realized_variance(PRICES, N_exp=4)
    m = mark_variance_swap(t4, realized_elapsed=exp, fair_var_pts_remaining=0.0, discount=1.0)
    assert_close(m.value, NVAR * (G1["realized_N4"] - 400.0), rtol=1e-12, label="A/N_exp settlement")
    assert m.diagnostics["realized_flags"] == ("n_obs_lt_expected",)
    assert m.diagnostics["realized_divisor"] == "expected"
    # "actual" on a complete window (n_obs = N_exp) is the same number and is accepted
    t3 = _terms(3)
    m3 = mark_variance_swap(t3, realized_elapsed=realized_variance(PRICES, N_exp=3, divisor="actual"),
                            fair_var_pts_remaining=math.nan, discount=1.0)
    assert_close(m3.value, NVAR * (G1["realized_N3"] - 400.0), rtol=1e-12, label="complete window")
    assert m3.diagnostics["realized_flags"] == ("divisor_actual_n",)
    assert m3.diagnostics["realized_divisor"] == "actual"
    # the float route has no realized object: nothing to record
    f = mark_variance_swap(t4, realized_elapsed=500.0, n_elapsed=3, fair_var_pts_remaining=0.0,
                           discount=1.0)
    assert f.diagnostics["realized_flags"] == () and f.diagnostics["realized_divisor"] is None


def test_object_route_refuses_a_forecast_realized_variance():
    """R2-VS-03 consequence: the realized leg is a fixing of traded closes ("traded", V11); a
    RealizedVariance of a forecast series ("P-forecast:<m>") is not, and is refused naming
    realized_elapsed (the mark would otherwise relabel a forecast as traded)."""
    ps = PriceSeries(["2026-01-02", "2026-01-05", "2026-01-06", "2026-01-07"], PRICES,
                     measure="P-forecast:garch")
    rv = realized_variance(ps, N_exp=6)
    assert rv.measure == "P-forecast:garch"
    with pytest.raises(ValueError, match="realized_elapsed"):
        mark_variance_swap(_terms(6), realized_elapsed=rv, fair_var_pts_remaining=324.0, discount=1.0)


def test_discount_routes_and_refusals():
    t = _terms(6)
    kw = dict(realized_elapsed=500.0, n_elapsed=3, fair_var_pts_remaining=324.0)
    curve = DiscountCurve.flat(0.04)
    m = mark_variance_swap(t, discount=curve, tau_remaining=5.0 / 365.0, **kw)
    assert_close(m.discount_factor, G6["DF_r4_5d"], rtol=1e-15, label="curve.df(5/365)")
    assert m.diagnostics["discount_source"] == "curve"
    assert_close(m.diagnostics["tau_remaining"], 5.0 / 365.0, rtol=1e-15)
    with pytest.raises(ValueError, match="tau_remaining"):
        mark_variance_swap(t, discount=curve, **kw)
    with pytest.raises(ValueError, match="tau_remaining"):
        mark_variance_swap(t, discount=0.99, tau_remaining=0.5, **kw)
    for bad in (0.0, -0.5, math.nan, math.inf, "0.99", None, True, np.array([0.99])):
        with pytest.raises(ValueError, match="discount"):
            mark_variance_swap(t, discount=bad, **kw)
    for bad_tau in (-0.1, math.nan, math.inf, "0.5", True):
        with pytest.raises(ValueError, match="tau_remaining"):
            mark_variance_swap(t, discount=curve, tau_remaining=bad_tau, **kw)
    # a pillar curve: DF read at tau_remaining
    pc = DiscountCurve.from_discount_factors([0.5, 1.0], [0.98, 0.955])
    mp = mark_variance_swap(t, discount=pc, tau_remaining=0.75, **kw)
    assert_close(mp.discount_factor, math.sqrt(0.98 * 0.955), rtol=1e-14)   # log-linear midpoint
    assert mark_variance_swap(t, discount=0.99, **kw).diagnostics["discount_source"] == "float"


# --------------------------------------------------------------------------------------------- #
# vegas (V12, VS-05)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_inception_vega_g09():
    """Exact replication (VS-05 correction): inception swap vega = N_vega e^{-rT} per vol pt
    (95,122.94 at r 5%, T 1); raw per 1.00 decimal fair vol = 100x; r 0 gives N_vega."""
    t = _terms(252)
    df = math.exp(-0.05)
    m = mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0, fair_var_pts_remaining=400.0,
                           discount=df)
    assert_close(m.vol_vega, G9["vol_vega_raw"], rtol=1e-12, label="raw vol vega")
    assert_close(_per_vol_pt(m), G9["vega_per_vol_pt"], rtol=1e-12, label="display per vol pt")
    assert_close(m.variance_vega, NVAR * df, rtol=1e-15)
    m0 = mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0, fair_var_pts_remaining=400.0,
                            discount=1.0)
    assert_close(_per_vol_pt(m0), G9["vega_r0_per_vol_pt"], rtol=1e-12, label="= N_vega at r 0")
    assert_close(_per_vol_pt(m0), t.N_vega, rtol=1e-12)
    assert_close(m0.value, 0.0, atol=1e-9 * NVAR, label="V_0 = 0 at the fair strike")


@pytest.mark.replication
def test_vs05_finite_differences_on_the_mark():
    """VS-05: at r 0 the central +-1 vol pt difference is exactly 100,000 (V is quadratic in
    K_tT); the one-sided +1 bump gives N_var(2K + 1) = 102,500, which is not the vega."""
    t = _terms(252)

    def v(k):
        return mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0,
                                  fair_var_pts_remaining=k * k, discount=1.0).value

    central = (v(21.0) - v(19.0)) / 2.0
    bump = v(21.0) - v(20.0)
    assert_close(central, G9["central_1"], rtol=1e-12, label="central")
    assert_close(bump, G9["bump_plus_1"], rtol=1e-12, label="+1 bump")
    m = mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0, fair_var_pts_remaining=400.0,
                           discount=1.0)
    assert_close(_per_vol_pt(m), central, rtol=1e-12)
    # variance vega is the exact slope in K^2_tT (V is linear in it)
    h = 7.0
    vv = (mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0, fair_var_pts_remaining=400.0 + h,
                             discount=1.0).value - m.value) / h
    assert_close(vv, m.variance_vega, rtol=1e-12)


def test_seasoned_vega_g09():
    t = _terms(2)
    m = mark_variance_swap(t, realized_elapsed=625.0, n_elapsed=1, fair_var_pts_remaining=324.0,
                           discount=math.exp(-0.05 * 0.5))
    assert_close(_per_vol_pt(m), G9["seasoned_per_vol_pt"], rtol=1e-12, label="seasoned")
    assert_close(m.vol_vega, 100.0 * G9["seasoned_per_vol_pt"], rtol=1e-12)
    assert_close(_per_vol_pt(m), O.swap_vega_per_vol_pt(NVAR, 18.0, 0.5, math.exp(-0.025)),
                 rtol=1e-15)
    assert_close(m.variance_vega, NVAR * 0.5 * math.exp(-0.025), rtol=1e-15)


# --------------------------------------------------------------------------------------------- #
# limits and the cap (V13, VS.C13)
# --------------------------------------------------------------------------------------------- #
def test_limits_inception_and_expiry():
    df = math.exp(-0.03 * 0.75)
    t = _terms(10)
    m0 = mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0, fair_var_pts_remaining=441.0,
                            discount=df)
    assert_close(m0.value, NVAR * df * (441.0 - 400.0), rtol=1e-12, label="n_t = 0")
    assert_close(m0.realized_leg, 0.0, atol=1e-300)
    assert_close(m0.weight_elapsed, 0.0, atol=1e-300)
    s2 = 529.0
    mT = mark_variance_swap(t, realized_elapsed=s2, n_elapsed=10, fair_var_pts_remaining=361.0,
                            discount=1.0)
    exp = payoff(math.sqrt(s2), strike_vol_pts=20.0, notional_variance=NVAR)
    assert_close(mT.value, exp, rtol=1e-12, label="n_t = N_exp -> payoff")
    for f in ("remaining_leg", "variance_vega", "vol_vega"):
        assert_close(getattr(mT, f), 0.0, atol=1e-300, label=f)
    assert_close(mT.weight_elapsed, 1.0, rtol=1e-15)
    # a fair variance that no longer matters cannot spoil the expiry value
    mN = mark_variance_swap(t, realized_elapsed=s2, n_elapsed=10, fair_var_pts_remaining=math.nan,
                            discount=1.0)
    assert_close(mN.value, exp, rtol=1e-12)
    # R2-VS-07(a): at expiry no fair-variance component enters the value: label ("traded",)
    for m in (mT, mN):
        assert m.measures["value"] == ("traded",)
        assert m.measures["realized_leg"] == ("traded",) and m.measures["strike_leg"] == ("traded",)
    capped = mark_variance_swap(_terms(10, capped=True), realized_elapsed=s2, n_elapsed=10,
                                fair_var_pts_remaining=math.nan, discount=1.0)
    assert capped.measures["value"] == ("traded",)
    assert m0.measures["value"] == ("traded", "Q-model-free")     # before expiry: mixed (V11)


@pytest.mark.invariant
def test_v0_is_zero_at_the_fair_strike():
    for K, df in ((20.0, 1.0), (17.3, 0.97), (45.0, math.exp(-0.05))):
        t = VarSwapTerms(strike_vol_pts=K, notional_vega=100_000.0, N_exp=63)
        m = mark_variance_swap(t, realized_elapsed=0.0, n_elapsed=0,
                               fair_var_pts_remaining=K * K, discount=df)
        assert_close(m.value, 0.0, atol=1e-9 * abs(t.N_var), label=f"K {K}")


def test_capped_expiry_agrees_with_uncapped_below_the_cap_and_caps_above():
    plain, capped = _terms(4), _terms(4, capped=True)
    for s2 in (100.0, 400.0, 2500.0):                       # <= (2.5 K)^2
        a = mark_variance_swap(plain, realized_elapsed=s2, n_elapsed=4,
                               fair_var_pts_remaining=0.0, discount=0.98)
        b = mark_variance_swap(capped, realized_elapsed=s2, n_elapsed=4,
                               fair_var_pts_remaining=0.0, discount=0.98)
        assert_close(b.value, a.value, rtol=1e-15, atol=1e-300, label=f"s2 {s2}")
    hi = mark_variance_swap(capped, realized_elapsed=3600.0, n_elapsed=4,
                            fair_var_pts_remaining=0.0, discount=1.0)
    assert_close(hi.value, O.GOLDENS["G05,G10"].values["capped_payoff_sigma60"], rtol=1e-15)
    assert "cap_applied" in hi.diagnostics["flags"]
    huge = _terms(4, capped=True, cap_multiple=1e6)
    a = mark_variance_swap(plain, realized_elapsed=3600.0, n_elapsed=4,
                           fair_var_pts_remaining=0.0, discount=1.0)
    b = mark_variance_swap(huge, realized_elapsed=3600.0, n_elapsed=4,
                           fair_var_pts_remaining=0.0, discount=1.0)
    assert_close(b.value, a.value, rtol=1e-15)


@pytest.mark.parametrize("n_t", [0, 1, 3])
def test_capped_before_expiry_is_nan_with_diagnostic(n_t):
    t = _terms(4, capped=True)
    m = mark_variance_swap(t, realized_elapsed=500.0, n_elapsed=n_t, fair_var_pts_remaining=324.0,
                           discount=0.99)
    for f in ("value", "remaining_leg", "variance_vega", "vol_vega"):
        assert math.isnan(getattr(m, f)), f
    assert m.diagnostics["reason"] == CAP_REASON == "cap_requires_vol_of_vol_model (P7)"
    assert_close(m.strike_leg, -NVAR * 0.99 * 400.0, rtol=1e-15)


def test_missing_fair_variance_propagates_mid_life():
    m = mark_variance_swap(_terms(6), realized_elapsed=500.0, n_elapsed=3,
                           fair_var_pts_remaining=math.nan, discount=1.0)
    for f in ("value", "remaining_leg", "vol_vega"):
        assert math.isnan(getattr(m, f)), f
    assert m.diagnostics["reason"] == "fair_variance_missing"
    assert_close(m.variance_vega, NVAR * 0.5, rtol=1e-15)       # does not depend on the level


def test_short_swap_negates_value_and_vegas():
    kw = dict(realized_elapsed=500.0, n_elapsed=3, fair_var_pts_remaining=324.0, discount=0.97)
    lo = mark_variance_swap(_terms(6), **kw)
    sh = mark_variance_swap(_terms(6, notional_variance=-NVAR), **kw)
    for f in ("value", "realized_leg", "remaining_leg", "strike_leg", "variance_vega", "vol_vega"):
        assert_close(getattr(sh, f), -getattr(lo, f), rtol=1e-15, label=f)


# --------------------------------------------------------------------------------------------- #
# labels, units, input policy
# --------------------------------------------------------------------------------------------- #
def test_labels_are_mixed_per_v11():
    m = mark_variance_swap(_terms(6), realized_elapsed=500.0, n_elapsed=3,
                           fair_var_pts_remaining=324.0, discount=1.0)
    assert not hasattr(m, "measure")
    assert dict(m.measures) == {
        "value": ("traded", "Q-model-free"), "realized_leg": ("traded",),
        "remaining_leg": ("Q-model-free",), "strike_leg": ("traded",),
        "variance_vega": ("Q-model-free",), "vol_vega": ("Q-model-free",),
    }
    for k in m.measures:
        assert k in VarSwapMark.__dataclass_fields__
    x = mark_variance_swap(_terms(6), realized_elapsed=500.0, n_elapsed=3,
                           fair_var_pts_remaining=324.0, discount=1.0,
                           fair_measure="Q-model:bs_flat_edge")
    assert x.measures["value"] == ("traded", "Q-model:bs_flat_edge")
    assert x.measures["vol_vega"] == ("Q-model:bs_flat_edge",)
    # a dealer-quoted remaining strike is a traded quote
    d = mark_variance_swap(_terms(6), realized_elapsed=500.0, n_elapsed=3,
                           fair_var_pts_remaining=324.0, discount=1.0, fair_measure="traded")
    assert d.measures["remaining_leg"] == ("traded",)
    for bad in ("P", "P-forecast:garch", "Q-model:", "q", None, 1):
        with pytest.raises(ValueError, match="fair_measure"):
            mark_variance_swap(_terms(6), realized_elapsed=500.0, n_elapsed=3,
                               fair_var_pts_remaining=324.0, discount=1.0, fair_measure=bad)


def test_result_type_units_and_immutability():
    m = mark_variance_swap(_terms(6), realized_elapsed=500.0, n_elapsed=3,
                           fair_var_pts_remaining=324.0, discount=1.0)
    params = VarSwapMark.__dataclass_params__
    assert params.frozen and not params.eq
    with pytest.raises(dataclasses.FrozenInstanceError):
        m.value = 0.0  # type: ignore[misc]
    for f in NUMERIC_FIELDS:
        assert type(getattr(m, f)) is float, f
        assert f in m.units and m.units[f].strip(), f
    assert isinstance(m.units, Mapping) and isinstance(m.measures, Mapping)
    with pytest.raises(TypeError):
        m.units["value"] = "x"  # type: ignore[index]
    with pytest.raises(TypeError):
        m.measures["value"] = ("P",)  # type: ignore[index]
    with pytest.raises(TypeError):
        m.diagnostics["x"] = 1  # type: ignore[index]
    # V12: vega units name the model-free fair vol, never a BS sigma
    assert "not a Black-Scholes" in m.units["vol_vega"]
    assert "dlab.greeks.units" in m.units["vol_vega"]
    assert "var pt" in m.units["variance_vega"]


def test_input_policy():
    t = _terms(6)
    kw = dict(realized_elapsed=500.0, n_elapsed=3, fair_var_pts_remaining=324.0, discount=1.0)

    def call(**over):
        args = dict(kw)
        args.update(over)
        return mark_variance_swap(args.pop("terms", t), **args)

    with pytest.raises(ValueError, match="terms"):
        call(terms={"strike_vol_pts": 20.0})
    with pytest.raises(ValueError, match="N_exp"):
        call(terms=VarSwapTerms(strike_vol_pts=20.0, notional_variance=NVAR))
    for bad in (-1, 7, 2.0, True, None, math.nan):
        with pytest.raises(ValueError, match="n_elapsed"):
            call(n_elapsed=bad)
    for bad in (-1.0, math.nan, math.inf, "500", None, True, np.array([500.0])):
        with pytest.raises(ValueError, match="realized_elapsed"):
            call(realized_elapsed=bad)
    for bad in (-1.0, math.inf, -math.inf, "324", None, True, np.array([324.0])):
        with pytest.raises(ValueError, match="fair_var_pts_remaining"):
            call(fair_var_pts_remaining=bad)
    # mark_variance_swap is keyword-only after terms
    with pytest.raises(TypeError):
        mark_variance_swap(t, 500.0, 3, 324.0, 1.0)  # type: ignore[misc]


def test_module_exports():
    assert set(mt.__all__) >= {"mark_variance_swap", "VarSwapMark", "CAP_REASON"}
