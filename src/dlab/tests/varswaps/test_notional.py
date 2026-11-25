"""Tests for ``dlab.varswaps.notional``: notional conversion, exact payoff, vega-notional tangent,
linearization gap and the cap (Phase 5 contract §4.2, §4.6).

Goldens: ``_p5_oracle`` G05 / G10 (N_vega 100,000 at K 20 -> N_var 2,500; the payoff / tangent /
gap table at sigma_R 10/15/20/25/35 vol pts; the capped payoff 5,250,000 at sigma_R 60) and exact
arithmetic. The VS.C13 uncapped limit compares the capped and uncapped kernels.

Sources: SPEC_variance_swaps §3.2, §3.8, §6.1, §9; catalog VS.C02, VS.C13; ERRATA verified claims
VS1, VS2, VS14; contract §0.3 V8, V13, §4.2, §4.6.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.varswaps import notional as nt
from dlab.varswaps.conventions import VarSwapTerms
from dlab.varswaps.notional import (
    linearization_gap, payoff, tangent_payoff, variance_to_vega_notional,
    vega_to_variance_notional,
)

G = O.GOLDENS["G05,G10"].values
K, NVEGA = G["strike_vol_pts"], G["notional_vega"]
NVAR = G["notional_variance"]
TABLE = G["payoff_tangent_gap"]
SIGMAS = np.array(sorted(TABLE))


def test_notional_conversion_g05():
    assert_close(vega_to_variance_notional(NVEGA, K), NVAR, rtol=1e-12, label="N_var")
    assert_close(variance_to_vega_notional(NVAR, K), NVEGA, rtol=1e-12, label="N_vega")
    # independent arithmetic: N_var = N_vega / (2K)
    assert_close(vega_to_variance_notional(NVEGA, K), O.notional_variance(NVEGA, K), rtol=1e-15)


def test_notional_round_trip_asymmetric_and_signed():
    for nv, k in ((123_456.7, 37.5), (-50_000.0, 15.25), (1.0, 1.0)):
        back = variance_to_vega_notional(vega_to_variance_notional(nv, k), k)
        assert_close(back, nv, rtol=1e-15, label=f"round trip {nv}, {k}")
        assert_close(vega_to_variance_notional(nv, k), nv / (2.0 * k), rtol=1e-15)


@pytest.mark.replication
def test_payoff_tangent_gap_table_g05():
    """Exact replication (spec §3.2 / VS1 / VS2): payoff N_var(s^2 - K^2), tangent N_vega(s - K),
    gap N_var(s - K)^2 at five realized vols."""
    exp = np.array([TABLE[s] for s in SIGMAS])
    pay = payoff(SIGMAS, strike_vol_pts=K, notional_variance=NVAR)
    tan = tangent_payoff(SIGMAS, strike_vol_pts=K, notional_variance=NVAR)
    gap = linearization_gap(SIGMAS, strike_vol_pts=K, notional_variance=NVAR)
    # the K row is exactly 0; elsewhere relative
    assert_close(pay, exp[:, 0], rtol=1e-12, atol=1e-9, label="payoff")
    assert_close(tan, exp[:, 1], rtol=1e-12, atol=1e-9, label="tangent")
    assert_close(gap, exp[:, 2], rtol=1e-12, atol=1e-9, label="gap")
    for s in SIGMAS:                            # scalar calls agree with the vectorized ones
        p, t, g = TABLE[s]
        assert_close(payoff(float(s), strike_vol_pts=K, notional_variance=NVAR), p,
                     rtol=1e-12, atol=1e-9)
        assert_close(tangent_payoff(float(s), strike_vol_pts=K, notional_variance=NVAR), t,
                     rtol=1e-12, atol=1e-9)
        assert_close(linearization_gap(float(s), strike_vol_pts=K, notional_variance=NVAR), g,
                     rtol=1e-12, atol=1e-9)


@pytest.mark.invariant
def test_payoff_dominates_tangent_equality_only_at_strike():
    grid = np.arange(1601) / 20.0                # 0 .. 80 step 0.05; i/20 hits K = 20 exactly
    pay = payoff(grid, strike_vol_pts=K, notional_variance=NVAR)
    tan = tangent_payoff(grid, strike_vol_pts=K, notional_variance=NVAR)
    gap = linearization_gap(grid, strike_vol_pts=K, notional_variance=NVAR)
    off = np.abs(grid - K) > 1e-12
    assert np.all(gap[off] > 0.0)
    assert np.all(pay[off] > tan[off])
    at = ~off
    assert at.sum() == 1
    assert_close(gap[at], 0.0, atol=1e-300)
    assert_close(pay[at], tan[at], atol=1e-9)
    # gap = exact minus tangent (VS2), relative to the payoff scale
    assert_close(gap, pay - tan, atol=1e-9 * NVAR * K**2, rtol=1e-13)


def test_short_side_negates_every_kernel():
    for f in (payoff, tangent_payoff, linearization_gap):
        long = f(SIGMAS, strike_vol_pts=K, notional_variance=NVAR)
        short = f(SIGMAS, strike_vol_pts=K, notional_variance=-NVAR)
        assert_close(short, -long, rtol=1e-15, atol=1e-300)


@pytest.mark.replication
def test_cap_g10():
    """Exact replication (VS14 verified): cap (2.5 K)^2 = 2,500 var pts; sigma_R 60 pays
    2500 (2500 - 400) = 5,250,000."""
    cap = VarSwapTerms(strike_vol_pts=K, notional_variance=NVAR, capped=True).cap_level_var_pts
    out = payoff(60.0, strike_vol_pts=K, notional_variance=NVAR, cap_level_var_pts=cap)
    assert_close(out, G["capped_payoff_sigma60"], rtol=1e-15, label="capped payoff")
    assert_close(out, float(O.capped_payoff(NVAR, 60.0, K)), rtol=1e-15)


@pytest.mark.invariant
def test_uncapped_limit_vs_c13():
    """VS.C13: the capped payoff equals the plain payoff for sigma_R <= cap_multiple K, and for a
    huge cap multiple everywhere on the grid."""
    grid = np.linspace(0.0, 50.0, 501)            # <= 2.5 K = 50
    cap = VarSwapTerms(strike_vol_pts=K, notional_variance=NVAR, capped=True).cap_level_var_pts
    plain = payoff(grid, strike_vol_pts=K, notional_variance=NVAR)
    capped = payoff(grid, strike_vol_pts=K, notional_variance=NVAR, cap_level_var_pts=cap)
    assert_close(capped, plain, rtol=1e-15, atol=1e-300)
    wide = np.linspace(0.0, 400.0, 401)
    huge = VarSwapTerms(strike_vol_pts=K, notional_variance=NVAR, capped=True,
                        cap_multiple=1e6).cap_level_var_pts
    assert_close(payoff(wide, strike_vol_pts=K, notional_variance=NVAR, cap_level_var_pts=huge),
                 payoff(wide, strike_vol_pts=K, notional_variance=NVAR), rtol=1e-15, atol=1e-300)
    # above the cap the payoff is flat
    above = payoff(np.array([60.0, 80.0, 200.0]), strike_vol_pts=K, notional_variance=NVAR,
                   cap_level_var_pts=cap)
    assert_close(above, G["capped_payoff_sigma60"], rtol=1e-15)


@pytest.mark.parametrize("cap, strike", [(100.0, K), (399.0, K), (np.array([2500.0, 399.0]), K),
                                         (2500.0, np.array([20.0, 60.0]))])
def test_payoff_refuses_a_cap_below_the_strike_variance(cap, strike):
    """R2-VS-07(b): a cap level below K² (a long that always loses: payoff(25, K 20, N_var 2500,
    cap 100) was −750,000) is refused naming cap_level_var_pts, mirroring VarSwapTerms
    (cap_multiple >= 1, i.e. cap >= K²); elementwise under broadcasting."""
    with pytest.raises(ValueError, match="cap_level_var_pts"):
        payoff(25.0, strike_vol_pts=strike, notional_variance=NVAR, cap_level_var_pts=cap)


def test_cap_at_the_strike_variance_is_accepted():
    """cap_multiple = 1 (the VarSwapTerms boundary): cap = K² exactly is allowed; the long then
    never gains: payoff = N_var (min(s², K²) − K²) <= 0."""
    cap = VarSwapTerms(strike_vol_pts=K, notional_variance=NVAR, capped=True,
                       cap_multiple=1.0).cap_level_var_pts
    assert_close(cap, K * K, rtol=1e-15, label="(1 K)^2")
    grid = np.array([0.0, 10.0, 20.0, 35.0])
    out = payoff(grid, strike_vol_pts=K, notional_variance=NVAR, cap_level_var_pts=cap)
    assert_close(out, NVAR * (np.minimum(grid**2, K * K) - K * K), rtol=1e-15, atol=1e-300)


def test_kernels_follow_r1():
    kw = dict(strike_vol_pts=K, notional_variance=NVAR)
    for f in (payoff, tangent_payoff, linearization_gap):
        assert type(f(25.0, **kw)) is float
        assert type(f(np.float64(25.0), **kw)) is float
        one = f(np.array([25.0]), **kw)
        assert isinstance(one, np.ndarray) and one.shape == (1,)
        two = f(np.full((2, 3), 25.0), **kw)
        assert two.shape == (2, 3)
        # broadcasting over the strike too
        grid = f(np.array([[10.0], [25.0]]), strike_vol_pts=np.array([15.0, 20.0, 30.0]),
                 notional_variance=NVAR)
        assert grid.shape == (2, 3)
        assert_close(grid[1, 1], f(25.0, **kw), rtol=1e-15)
    assert type(vega_to_variance_notional(NVEGA, K)) is float
    assert vega_to_variance_notional(np.array([NVEGA]), K).shape == (1,)
    assert type(variance_to_vega_notional(NVAR, K)) is float
    assert variance_to_vega_notional(NVAR, np.array([K, 2 * K])).shape == (2,)


@pytest.mark.parametrize("bad", [0.0, -20.0, math.nan, math.inf, None, "20",
                                 np.array([20.0, -1.0])])
def test_kernels_refuse_bad_strike(bad):
    with pytest.raises(ValueError, match="strike_vol_pts"):
        vega_to_variance_notional(NVEGA, bad)
    with pytest.raises(ValueError, match="strike_vol_pts"):
        variance_to_vega_notional(NVAR, bad)
    for f in (payoff, tangent_payoff, linearization_gap):
        with pytest.raises(ValueError, match="strike_vol_pts"):
            f(25.0, strike_vol_pts=bad, notional_variance=NVAR)


def test_kernels_transposed_units_guard():
    """A strike below 1 vol pt (0.2 = a decimal vol passed by mistake) raises unless
    allow_small_strike=True (decision V8)."""
    with pytest.raises(ValueError, match="strike_vol_pts"):
        vega_to_variance_notional(NVEGA, 0.2)
    with pytest.raises(ValueError, match="strike_vol_pts"):
        payoff(0.25, strike_vol_pts=0.2, notional_variance=NVAR)
    assert_close(vega_to_variance_notional(NVEGA, 0.2, allow_small_strike=True), NVEGA / 0.4,
                 rtol=1e-15)
    assert_close(payoff(0.25, strike_vol_pts=0.2, notional_variance=1.0,
                        allow_small_strike=True), 0.25**2 - 0.04, rtol=1e-14)


@pytest.mark.parametrize("bad", [-1.0, math.nan, math.inf, -math.inf, None, "25",
                                 np.array([25.0, np.nan])])
def test_kernels_refuse_bad_realized_vol(bad):
    for f in (payoff, tangent_payoff, linearization_gap):
        with pytest.raises(ValueError, match="realized_vol_pts"):
            f(bad, strike_vol_pts=K, notional_variance=NVAR)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf, None, "1"])
def test_kernels_refuse_bad_notionals(bad):
    with pytest.raises(ValueError, match="notional_vega"):
        vega_to_variance_notional(bad, K)
    with pytest.raises(ValueError, match="notional_variance"):
        variance_to_vega_notional(bad, K)
    for f in (payoff, tangent_payoff, linearization_gap):
        with pytest.raises(ValueError, match="notional_variance"):
            f(25.0, strike_vol_pts=K, notional_variance=bad)


@pytest.mark.parametrize("bad", [0.0, -2500.0, math.nan, math.inf, "2500"])
def test_payoff_refuses_bad_cap_level(bad):
    with pytest.raises(ValueError, match="cap_level_var_pts"):
        payoff(25.0, strike_vol_pts=K, notional_variance=NVAR, cap_level_var_pts=bad)


def test_module_exports():
    for name in ("vega_to_variance_notional", "variance_to_vega_notional", "payoff",
                 "tangent_payoff", "linearization_gap"):
        assert name in nt.__all__
