"""Validation tests for dlab.core.curves (Phase 2 contract §7; catalog ME.C01, ME.C02, ME.C19, HP.C13;
ERRATA HP-10, ME-23, GV-15).

Golden values come from closed forms evaluated here with ``math`` (exp/log/sqrt), hand sums or
independently stated ERRATA evidence, never from the code under test.
"""
from __future__ import annotations

import math
import warnings

import numpy as np
import pytest

from dlab.core import curves as cv
from dlab.core.curves import DiscountCurve, DividendSchedule, VarianceSpec
from dlab.tests._helpers import assert_close

TAUS = [0.0, 1e-6, 1 / 365, 30 / 365, 0.25, 0.5, 1.0, 367 / 365, 2.0, 5.0, 10.0, 30.0]


# ============================================================================================= #
# DiscountCurve
# ============================================================================================= #
@pytest.mark.parametrize("r", [0.0, 1e-4, 0.01, 0.0425, 0.05, 0.12, 0.3])
def test_flat_curve_reproduces_exp_minus_r_tau(r):
    """ME.C01 acceptance: a flat curve is exp(-r tau) to 1e-15 relative; P(0) = 1."""
    c = DiscountCurve.flat(r)
    got = c.df(np.array(TAUS))
    want = np.array([math.exp(-r * t) for t in TAUS])
    assert_close(got, want, rtol=1e-15)
    assert_close(c.df(0.0), 1.0, rtol=1e-15)
    assert isinstance(c.df(1.0), float)
    # zero, forward and P(t,T) of a flat curve are all r
    assert_close(c.zero(np.array(TAUS)), r, atol=1e-15)
    assert_close(c.forward_rate(0.5, 2.0), r, atol=1e-15)
    assert_close(c.fwd_df(0.5, 2.0), math.exp(-r * 1.5), rtol=1e-15)


def test_flat_negative_rate_warns_but_prices():
    with pytest.warns(cv.NegativeForwardWarning):
        c = DiscountCurve.flat(-0.005)
    assert_close(c.df(2.0), math.exp(0.01), rtol=1e-15)
    assert_close(c.zero(2.0), -0.005, atol=1e-16)


def test_p0_is_one_for_every_curve_kind():
    curves = [DiscountCurve.flat(0.03),
              DiscountCurve.from_discount_factors([0.5, 1.0, 2.0], [0.98, 0.955, 0.91]),
              DiscountCurve.from_zero_rates([0.25, 1.0], [0.04, 0.045]),
              DiscountCurve.from_zero_rates([0.25, 1.0], [0.04, 0.045], convention="semiannual")]
    for c in curves:
        assert_close(c.df(0.0), 1.0, rtol=1e-15)


PILLARS_T = np.array([0.25, 0.5, 1.0, 2.0, 5.0])
PILLARS_DF = np.array([0.9890, 0.9775, 0.9550, 0.9100, 0.7850])


def test_pillar_curve_hits_pillars_and_is_log_linear_between():
    c = DiscountCurve.from_discount_factors(PILLARS_T, PILLARS_DF)
    assert_close(c.df(PILLARS_T), PILLARS_DF, rtol=1e-15)
    # log-linear: at the arithmetic midpoint of a segment P is the geometric mean
    nodes_t = np.r_[0.0, PILLARS_T]
    nodes_p = np.r_[1.0, PILLARS_DF]
    mid = 0.5 * (nodes_t[:-1] + nodes_t[1:])
    assert_close(c.df(mid), np.sqrt(nodes_p[:-1] * nodes_p[1:]), rtol=1e-15)
    # at 1/4 of a segment: P = P0^(3/4) P1^(1/4)
    q = nodes_t[:-1] + 0.25 * np.diff(nodes_t)
    assert_close(c.df(q), nodes_p[:-1] ** 0.75 * nodes_p[1:] ** 0.25, rtol=1e-14)
    # instantaneous forward is piecewise constant = segment log-slope
    seg_fwd = -np.diff(np.log(nodes_p)) / np.diff(nodes_t)
    assert_close(c.instantaneous_forward(mid), seg_fwd, rtol=1e-13)
    # right-continuous at a pillar: the segment to the right applies
    assert_close(c.instantaneous_forward(PILLARS_T[:-1]), seg_fwd[1:], rtol=1e-13)


def test_pillar_curve_built_from_flat_dfs_is_exp_minus_r_tau():
    r = 0.0375
    t = np.array([0.1, 0.7, 1.0, 3.0, 10.0])
    c = DiscountCurve.from_discount_factors(t, np.exp(-r * t))
    grid = np.array(TAUS + [15.0, 40.0])        # includes extrapolation past 10y
    assert_close(c.df(grid), np.exp(-r * grid), rtol=5e-15)
    assert_close(c.zero(grid[1:]), r, rtol=1e-12)


def test_extrapolation_modes():
    t = np.array([1.0, 2.0])
    p = np.array([math.exp(-0.03), math.exp(-0.03 - 0.05)])     # fwd 3% then 5%; zero(2y) = 4%
    ff = DiscountCurve.from_discount_factors(t, p)              # default flat_forward
    assert ff.extrapolation == "flat_forward"
    assert_close(ff.df(5.0), math.exp(-0.08 - 0.05 * 3.0), rtol=1e-15)
    assert_close(ff.forward_rate(2.0, 7.0), 0.05, rtol=1e-13)
    fz = DiscountCurve.from_discount_factors(t, p, extrapolation="flat_zero")
    assert_close(fz.df(5.0), math.exp(-0.04 * 5.0), rtol=1e-15)
    assert_close(fz.zero(np.array([2.0, 3.0, 30.0])), 0.04, rtol=1e-13)
    # before the first pillar both modes hold the first zero rate (log-linear from P(0) = 1)
    for c in (ff, fz):
        assert_close(c.zero(np.array([1e-9, 0.5, 1.0])), 0.03, rtol=1e-12)
        assert_close(c.zero(0.0), 0.03, rtol=1e-13)       # t = 0 returns the short-rate limit
    with pytest.raises(ValueError, match="extrapolation"):
        DiscountCurve.from_discount_factors(t, p, extrapolation="linear_df")


def test_zero_rates_constructor_and_conventions():
    t = np.array([0.5, 1.0, 2.0])
    z = np.array([0.040, 0.042, 0.045])
    c = DiscountCurve.from_zero_rates(t, z)
    assert_close(c.df(t), np.exp(-z * t), rtol=1e-15)
    assert_close(c.zero(t), z, rtol=1e-14)
    s = DiscountCurve.from_zero_rates(t, z, convention="semiannual")
    assert_close(s.df(t), (1 + z / 2) ** (-2 * t), rtol=1e-15)
    m = DiscountCurve.from_zero_rates(t, z, convention="simple_act360")
    assert_close(m.df(t), 1 / (1 + z * t * 365 / 360), rtol=1e-15)


def test_fwd_df_and_forward_rate():
    c = DiscountCurve.from_discount_factors(PILLARS_T, PILLARS_DF)
    t0, t1 = np.array([0.0, 0.3, 1.0, 4.0]), np.array([0.3, 1.7, 1.0, 9.0])
    assert_close(c.fwd_df(t0, t1), c.df(t1) / c.df(t0), rtol=1e-15)
    f = c.forward_rate(t0, t1)
    gap = t1 - t0
    ok = gap > 0
    assert_close(np.exp(-f[ok] * gap[ok]), c.fwd_df(t0, t1)[ok], rtol=1e-14)
    # T == t: instantaneous forward, the continuous limit of forward_rate(t, t + h)
    assert_close(f[2], c.instantaneous_forward(1.0), rtol=1e-14)
    assert_close(c.forward_rate(1.0, 1.0 + 1e-7), f[2], rtol=1e-6)
    # forward in another convention: simple ACT/360 over the forward period
    fs = c.forward_rate(0.5, 1.0, convention="simple_act360")
    assert_close(fs, (c.df(0.5) / c.df(1.0) - 1) * 360 / (0.5 * 365), rtol=1e-13)
    with pytest.raises(ValueError, match="T >= t"):
        c.fwd_df(2.0, 1.0)
    with pytest.raises(ValueError, match="T >= t"):
        c.forward_rate(np.array([0.5, 2.0]), 1.0)


def test_increasing_df_warns_never_raises():
    """Negative rates are valid: an increasing DF segment warns (NegativeForwardWarning) only."""
    t = [0.5, 1.0, 2.0]
    p = [1.001, 1.0005, 0.99]       # negative short end, positive later
    with pytest.warns(cv.NegativeForwardWarning, match="increas"):
        c = DiscountCurve.from_discount_factors(t, p)
    assert c.negative_forward_segments == ((0.0, 0.5),)
    assert_close(c.df(0.5), 1.001, rtol=1e-15)
    assert c.zero(0.5) < 0.0
    # a monotone curve emits no warning at all
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        DiscountCurve.from_discount_factors(PILLARS_T, PILLARS_DF)


@pytest.mark.parametrize("times, dfs, msg", [
    ([1.0, 0.5], [0.95, 0.97], "strictly increasing"),
    ([0.5, 0.5], [0.97, 0.97], "duplicate"),
    ([0.0, 1.0], [1.0, 0.95], "> 0"),
    ([-0.5, 1.0], [1.0, 0.95], "> 0"),
    ([0.5, 1.0], [0.97, 0.0], "> 0"),
    ([0.5, 1.0], [0.97, -0.1], "> 0"),
    ([0.5, 1.0], [0.97, np.inf], "finite"),
    ([0.5, np.inf], [0.97, 0.95], "finite"),
    ([0.5, np.nan], [0.97, 0.95], "times"),
    ([0.5, 1.0], [0.97], "same length"),
    ([], [], "at least one"),
    ([[0.5, 1.0]], [[0.97, 0.95]], "1-d"),
    ([0.5, None], [0.97, 0.95], "None"),
])
def test_pillar_validation(times, dfs, msg):
    with pytest.raises(ValueError, match=msg):
        DiscountCurve.from_discount_factors(times, dfs)


def test_query_validation_and_nan_propagation():
    c = DiscountCurve.from_discount_factors(PILLARS_T, PILLARS_DF)
    for f in (c.df, c.zero, c.instantaneous_forward):
        with pytest.raises(ValueError, match="t"):
            f(-0.1)
        with pytest.raises(ValueError, match="finite"):
            f(np.inf)
        with pytest.raises(ValueError, match="None"):
            f(None)
    out = c.df(np.array([0.5, np.nan, 2.0]))
    assert np.isnan(out[1]) and np.all(np.isfinite(out[[0, 2]]))
    assert np.isnan(c.zero(np.nan))
    assert np.isnan(DiscountCurve.flat(np.nan).df(1.0))
    with pytest.raises(ValueError, match="finite"):
        DiscountCurve.flat(np.inf)
    with pytest.raises(ValueError, match="scalar"):
        DiscountCurve.flat([0.01, 0.02])
    with pytest.raises(ValueError, match="finite"):
        DiscountCurve.from_zero_rates([1.0], [np.inf])


def test_nan_pillar_df_propagates_only_to_its_segments():
    c = DiscountCurve.from_discount_factors([1.0, 2.0, 3.0], [0.97, np.nan, 0.91])
    out = c.df(np.array([0.5, 1.0, 1.5, 2.5]))
    assert np.all(np.isfinite(out[:2])) and np.all(np.isnan(out[2:]))


def test_r1_shapes_and_read_only_state():
    c = DiscountCurve.from_discount_factors(PILLARS_T, PILLARS_DF)
    assert isinstance(c.df(1.0), float) and isinstance(c.df(np.float64(1.0)), float)
    one = c.df([1.0])
    assert isinstance(one, np.ndarray) and one.shape == (1,)
    assert c.df(np.ones((2, 3))).shape == (2, 3)
    assert isinstance(c.fwd_df(0.5, 1.0), float)
    assert c.fwd_df([0.5], 1.0).shape == (1,)
    with pytest.raises(ValueError):
        c.times[0] = 99.0
    with pytest.raises(ValueError):
        c.dfs[0] = 0.5
    with pytest.raises(AttributeError):
        c.extrapolation = "flat_zero"


# ============================================================================================= #
# Rate-convention converters (HP.C13)
# ============================================================================================= #
CONVENTIONS = ["continuous", "simple_act360", "simple_act365", "annual", "semiannual"]
RATES = np.array([-0.03, -0.005, 0.0, 1e-6, 0.01, 0.05, 0.12, 0.25])
TENORS = np.array([1 / 365, 30 / 365, 0.25, 0.5, 1.0, 2.0, 10.0, 30.0])


@pytest.mark.parametrize("conv", CONVENTIONS)
def test_round_trip_rate_df_rate(conv):
    r, tau = np.meshgrid(RATES, TENORS, indexing="ij")
    df = cv.rate_to_df(r, tau, conv)
    # df itself is rounded: |d rate| ~ ulp(df) / tau ~ 4e-14 at a one-day tenor
    assert_close(cv.df_to_rate(df, tau, conv), r, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("a", CONVENTIONS)
@pytest.mark.parametrize("b", CONVENTIONS)
def test_round_trip_between_any_two_conventions(a, b):
    r, tau = np.meshgrid(RATES, TENORS, indexing="ij")
    there = cv.convert_rate(r, tau, a, b)
    back = cv.convert_rate(there, tau, b, a)
    assert_close(back, r, atol=1e-14, rtol=1e-12)
    # converted rates give the same discount factor
    assert_close(cv.rate_to_df(there, tau, b), cv.rate_to_df(r, tau, a), rtol=1e-14)


def test_converter_closed_forms():
    tau = 0.75
    assert_close(cv.rate_to_df(0.05, tau, "continuous"), math.exp(-0.0375), rtol=1e-15)
    assert_close(cv.rate_to_df(0.05, tau, "simple_act360"), 1 / (1 + 0.05 * tau * 365 / 360), rtol=1e-15)
    assert_close(cv.rate_to_df(0.05, tau, "simple_act365"), 1 / (1 + 0.05 * tau), rtol=1e-15)
    assert_close(cv.rate_to_df(0.05, tau, "annual"), 1.05 ** -tau, rtol=1e-15)
    assert_close(cv.rate_to_df(0.05, tau, "semiannual"), 1.025 ** (-2 * tau), rtol=1e-15)
    assert_close(cv.rate_to_df(0.05, tau, "bey"), cv.rate_to_df(0.05, tau, "semiannual"), rtol=1e-15)
    assert isinstance(cv.rate_to_df(0.05, tau), float)


def test_convention_gaps_match_errata_hp10():
    """ERRATA HP-10 evidence at a 5% continuous rate (to 0.1bp): ACT/360 simple minus continuous
    -5.8bp (30d) / +5.7bp (1y) / +18.7bp (2y); BEY minus continuous +6.3bp; ACT/360 minus BEY
    -12.1bp (30d) / +12.3bp (2y)."""
    bp = 1e4

    def gap(tau, a, b="continuous"):
        return (cv.convert_rate(0.05, tau, "continuous", a) - cv.convert_rate(0.05, tau, "continuous", b)) * bp

    assert_close(gap(30 / 365, "simple_act360"), -5.8, atol=0.1)
    assert_close(gap(1.0, "simple_act360"), 5.7, atol=0.1)
    assert_close(gap(2.0, "simple_act360"), 18.7, atol=0.1)
    assert_close(gap(1.0, "semiannual"), 6.3, atol=0.1)
    assert_close(gap(30 / 365, "simple_act360", "bey"), -12.1, atol=0.1)
    assert_close(gap(2.0, "simple_act360", "bey"), 12.3, atol=0.1)


def test_converter_validation():
    assert_close(cv.rate_to_df(0.05, 0.0, "annual"), 1.0, rtol=1e-15)
    with pytest.raises(ValueError, match="tau > 0"):
        cv.df_to_rate(1.0, 0.0)
    with pytest.raises(ValueError, match="tau"):
        cv.rate_to_df(0.05, -1.0)
    with pytest.raises(ValueError, match="df"):
        cv.df_to_rate(0.0, 1.0)
    with pytest.raises(ValueError, match="df"):
        cv.df_to_rate(-0.5, 1.0)
    with pytest.raises(ValueError, match="convention"):
        cv.rate_to_df(0.05, 1.0, "act/act")
    with pytest.raises(ValueError, match="1 \\+"):
        cv.rate_to_df(-1.5, 1.0, "annual")
    with pytest.raises(ValueError, match="1 \\+"):
        cv.rate_to_df(-2.0, 1.0, "simple_act360")
    with pytest.raises(ValueError, match="finite"):
        cv.rate_to_df(np.inf, 1.0)
    with pytest.raises(ValueError, match="finite"):
        cv.df_to_rate(0.9, np.inf)
    out = cv.rate_to_df(np.array([0.05, np.nan]), 1.0, "semiannual")
    assert np.isnan(out[1]) and np.isfinite(out[0])
    assert np.isnan(cv.df_to_rate(np.nan, 1.0, "annual"))


# ============================================================================================= #
# VarianceSpec (ME.C02)
# ============================================================================================= #
def test_flat_variance():
    v = VarianceSpec.flat(0.2)
    assert v.kind == "flat"
    assert_close(v.total_variance(np.array(TAUS)), 0.04 * np.array(TAUS), rtol=1e-15, atol=1e-300)
    assert_close(v.sigma_equivalent(np.array(TAUS)), 0.2, rtol=1e-15)
    assert isinstance(v.total_variance(1.0), float)


def test_piecewise_equals_flat_at_matched_integral():
    """ME.C02 acceptance: piecewise sigma == flat sigma at matched integral of sigma^2, to 1e-12."""
    knots = np.array([0.25, 0.5, 1.0])
    sig = np.array([0.10, 0.30, 0.20])
    integral = 0.01 * 0.25 + 0.09 * 0.25 + 0.04 * 0.5          # hand sum
    pw = VarianceSpec.piecewise(knots, sig)
    flat = VarianceSpec.flat(math.sqrt(integral / 1.0))
    assert_close(pw.total_variance(1.0), integral, rtol=1e-15)
    assert_close(pw.total_variance(1.0), flat.total_variance(1.0), rtol=1e-12)
    assert_close(pw.sigma_equivalent(1.0), flat.sigma_equivalent(1.0), rtol=1e-12)
    # and therefore a Black-Scholes price at the equivalent sigma (closed form here) matches to 1e-12
    from scipy.stats import norm

    def bs_call(S, K, T, r, s):
        d1 = (math.log(S / K) + (r + 0.5 * s * s) * T) / (s * math.sqrt(T))
        return S * norm.cdf(d1) - K * math.exp(-r * T) * norm.cdf(d1 - s * math.sqrt(T))

    assert_close(bs_call(100, 105, 1.0, 0.03, pw.sigma_equivalent(1.0)),
                 bs_call(100, 105, 1.0, 0.03, flat.sigma_equivalent(1.0)), rtol=1e-12)


def test_piecewise_profile_between_knots_and_extrapolation():
    pw = VarianceSpec.piecewise([0.25, 0.5, 1.0], [0.10, 0.30, 0.20])
    tau = np.array([0.0, 0.1, 0.25, 0.4, 0.75, 1.0, 1.5])
    want = np.array([0.0, 0.01 * 0.1, 0.0025, 0.0025 + 0.09 * 0.15, 0.025 + 0.04 * 0.25, 0.045,
                     0.045 + 0.04 * 0.5])     # beyond the last knot the last sigma continues
    assert_close(pw.total_variance(tau), want, rtol=1e-14, atol=1e-18)
    assert_close(pw.sigma_equivalent(0.0), 0.10, rtol=1e-15)     # tau -> 0 limit: first sigma


def test_callable_matches_closed_forms():
    const = VarianceSpec.from_callable(lambda t: 0.04)
    assert_close(const.total_variance(np.array([0.1, 1.0, 5.0])), 0.04 * np.array([0.1, 1.0, 5.0]),
                 rtol=1e-13)
    lin = VarianceSpec.from_callable(lambda t: 0.03 + 0.02 * t)
    tau = np.array([0.0, 0.5, 2.0, 10.0])
    assert_close(lin.total_variance(tau), 0.03 * tau + 0.01 * tau**2, rtol=1e-12, atol=1e-18)
    assert_close(lin.sigma_equivalent(0.0), math.sqrt(0.03), rtol=1e-12)
    expo = VarianceSpec.from_callable(lambda t: 0.04 + 0.05 * math.exp(-3.0 * t))
    assert_close(expo.total_variance(1.5), 0.04 * 1.5 + 0.05 * (1 - math.exp(-4.5)) / 3, rtol=1e-12)


def test_callable_with_breakpoints_matches_piecewise():
    pw = VarianceSpec.piecewise([0.25, 0.5, 1.0], [0.10, 0.30, 0.20])
    f = VarianceSpec.from_callable(lambda t: 0.01 if t <= 0.25 else (0.09 if t <= 0.5 else 0.04),
                                   points=[0.25, 0.5])
    assert_close(f.total_variance(np.array([0.2, 0.4, 0.9])), pw.total_variance(np.array([0.2, 0.4, 0.9])),
                 rtol=1e-12)


def test_bond_vol_variance_matches_vasicek_closed_form():
    """ME-23 / Merton Eq. 38: V^2(s) = sigma^2 + delta(s)^2 - 2 rho sigma delta(s); Vasicek bond vol
    delta(s) = (sr/a)(1 - e^{-a s}) gives a closed-form integral."""
    sigma, sr, a, rho = 0.2, 0.01, 0.5, -0.3
    v = VarianceSpec.with_bond_vol(sigma, lambda s: (sr / a) * (1 - math.exp(-a * s)), rho)
    tau = 3.0
    c = sr / a
    want = (sigma**2 * tau
            + c**2 * (tau - 2 * (1 - math.exp(-a * tau)) / a + (1 - math.exp(-2 * a * tau)) / (2 * a))
            - 2 * rho * sigma * c * (tau - (1 - math.exp(-a * tau)) / a))
    assert_close(v.total_variance(tau), want, rtol=1e-12)
    # delta = 0 reduces to the flat spec
    v0 = VarianceSpec.with_bond_vol(sigma, lambda s: 0.0, 0.5)
    assert_close(v0.total_variance(2.0), sigma**2 * 2.0, rtol=1e-13)
    with pytest.raises(ValueError, match="rho"):
        VarianceSpec.with_bond_vol(sigma, lambda s: 0.0, 1.5)


def test_t_eff_given():
    v = VarianceSpec.from_total(0.0441, tau=1.0)
    assert v.kind == "total"
    assert_close(v.total_variance(1.0), 0.0441, rtol=1e-15)
    assert_close(v.total_variance(), 0.0441, rtol=1e-15)
    assert_close(v.sigma_equivalent(1.0), 0.21, rtol=1e-15)
    with pytest.raises(ValueError, match="tau"):
        v.total_variance(0.5)
    free = VarianceSpec.from_total(0.0441)
    assert_close(free.total_variance(), 0.0441, rtol=1e-15)
    assert_close(free.sigma_equivalent(0.25), math.sqrt(0.0441 / 0.25), rtol=1e-15)
    with pytest.raises(ValueError, match="tau"):
        free.sigma_equivalent()
    with pytest.raises(ValueError, match="tau"):
        VarianceSpec.flat(0.2).total_variance()


@pytest.mark.parametrize("make, msg", [
    (lambda: VarianceSpec.from_total(-1e-6), "T_eff"),
    (lambda: VarianceSpec.from_total(np.array([0.04, -0.01])), "T_eff"),
    (lambda: VarianceSpec.from_total(0.01, tau=0.0), "tau = 0"),
    (lambda: VarianceSpec.flat(-0.2), "sigma"),
    (lambda: VarianceSpec.flat(np.inf), "finite"),
    (lambda: VarianceSpec.piecewise([0.5, 0.25], [0.1, 0.2]), "strictly increasing"),
    (lambda: VarianceSpec.piecewise([0.5, 0.5], [0.1, 0.2]), "duplicate"),
    (lambda: VarianceSpec.piecewise([0.0, 0.5], [0.1, 0.2]), "> 0"),
    (lambda: VarianceSpec.piecewise([0.25, 0.5], [0.1, -0.2]), "sigma"),
    (lambda: VarianceSpec.piecewise([0.25, 0.5], [0.1]), "same length"),
    (lambda: VarianceSpec.from_callable(0.04), "callable"),
])
def test_variance_spec_validation(make, msg):
    with pytest.raises(ValueError, match=msg):
        make()


def test_negative_integrated_variance_raises():
    v = VarianceSpec.from_callable(lambda t: -0.01)
    with pytest.raises(ValueError, match="negative"):
        v.total_variance(1.0)


def test_query_validation_and_nan():
    v = VarianceSpec.piecewise([0.5, 1.0], [0.2, 0.3])
    with pytest.raises(ValueError, match="tau"):
        v.total_variance(-0.1)
    with pytest.raises(ValueError, match="finite"):
        v.total_variance(np.inf)
    out = v.total_variance(np.array([0.5, np.nan]))
    assert np.isnan(out[1]) and np.isfinite(out[0])
    assert np.isnan(VarianceSpec.flat(np.nan).total_variance(1.0))
    assert np.isnan(VarianceSpec.from_callable(lambda t: 0.04).total_variance(np.nan))
    # flat spec with an array sigma broadcasts with tau (scenario grids)
    g = VarianceSpec.flat(np.array([0.1, 0.2])).total_variance(np.array([[1.0], [2.0]]))
    assert g.shape == (2, 2)
    assert_close(g, [[0.01, 0.04], [0.02, 0.08]], rtol=1e-15)


def test_failed_integration_returns_nan_with_warning():
    v = VarianceSpec.from_callable(lambda t: 1.0 / t if t > 0 else 1e300)   # not integrable at 0
    with pytest.warns(cv.VarianceIntegrationWarning):
        out = v.total_variance(1.0)
    assert np.isnan(out)


# ============================================================================================= #
# DividendSchedule (ME.C19, type only)
# ============================================================================================= #
def test_dividend_pv_flat_curve_hand_sum():
    d = DividendSchedule([0.1, 0.35, 0.6, 0.85], [1.0, 1.0, 1.2, 1.2])
    r = 0.04
    want_1y = sum(a * math.exp(-r * t) for t, a in [(0.1, 1.0), (0.35, 1.0), (0.6, 1.2), (0.85, 1.2)])
    want_half = sum(a * math.exp(-r * t) for t, a in [(0.1, 1.0), (0.35, 1.0)])
    assert_close(d.pv(1.0, DiscountCurve.flat(r)), want_1y, rtol=1e-15)
    assert_close(d.pv(1.0, r), want_1y, rtol=1e-15)                    # a scalar rate means flat
    out = d.pv(np.array([0.0, 0.5, 0.6, 1.0]), r)                      # ex-date == tau counts
    assert_close(out, [0.0, want_half, want_half + 1.2 * math.exp(-r * 0.6), want_1y],
                 rtol=1e-15, atol=1e-300)
    assert isinstance(d.pv(1.0, r), float)


def test_dividend_pv_pillar_curve_and_pay_dates():
    curve = DiscountCurve.from_discount_factors(PILLARS_T, PILLARS_DF)
    d = DividendSchedule([0.25, 1.0], [2.0, 2.0], pay_times=[0.3, 1.1])
    want = 2.0 * curve.df(0.3) + 2.0 * curve.df(1.1)
    assert_close(d.pv(1.0, curve), want, rtol=1e-15)
    # a dividend whose ex-date is after tau is excluded even if paid later
    assert_close(d.pv(0.9, curve), 2.0 * curve.df(0.3), rtol=1e-15)


def test_escrowed_spot_and_equivalent_yield():
    d = DividendSchedule([0.1, 0.6], [1.5, 1.5])
    r, S, tau = 0.03, 100.0, 1.0
    pv = 1.5 * math.exp(-r * 0.1) + 1.5 * math.exp(-r * 0.6)
    assert_close(d.escrowed_spot(S, tau, r), S - pv, rtol=1e-15)
    q = d.equivalent_yield(S, tau, r)
    assert_close(S * math.exp(-q * tau), S - pv, rtol=1e-14)
    assert_close(q, -math.log(1 - pv / S) / tau, rtol=1e-14)
    # no dividends before tau, or tau = 0: q = 0
    assert_close(d.equivalent_yield(S, np.array([0.0, 0.05]), r), [0.0, 0.0], atol=1e-300)
    out = d.escrowed_spot(np.array([100.0, np.nan]), tau, r)
    assert np.isnan(out[1])
    with pytest.raises(ValueError, match="exceeds"):
        d.escrowed_spot(2.0, tau, r)


def test_dividend_schedule_from_dates_uses_act365f():
    d = DividendSchedule.from_dates("2026-11-23", ["2026-12-18", "2027-03-19"], [1.8, 1.9])
    assert_close(d.times, [25 / 365, 116 / 365], rtol=1e-15)
    assert_close(d.amounts, [1.8, 1.9], rtol=1e-15)
    with pytest.raises(ValueError, match="after"):
        DividendSchedule.from_dates("2026-11-23", ["2026-11-23"], [1.0])


def test_empty_schedule():
    d = DividendSchedule([], [])
    assert_close(d.pv(1.0, 0.05), 0.0, atol=1e-300)
    assert_close(d.equivalent_yield(100.0, 1.0, 0.05), 0.0, atol=1e-300)


@pytest.mark.parametrize("times, amounts, kw, msg", [
    ([0.5, 0.2], [1.0, 1.0], {}, "strictly increasing"),
    ([0.5, 0.5], [1.0, 1.0], {}, "duplicate"),
    ([0.0, 0.5], [1.0, 1.0], {}, "> 0"),
    ([0.2, 0.5], [1.0, -1.0], {}, ">= 0"),
    ([0.2, 0.5], [1.0, np.inf], {}, "finite"),
    ([0.2, 0.5], [1.0], {}, "same length"),
    ([0.2, 0.5], [1.0, None], {}, "None"),
    ([0.2, 0.5], [1.0, 1.0], {"pay_times": [0.1, 0.6]}, "pay_times"),
    ([0.2, 0.5], [1.0, 1.0], {"pay_times": [0.3]}, "same length"),
])
def test_dividend_validation(times, amounts, kw, msg):
    with pytest.raises(ValueError, match=msg):
        DividendSchedule(times, amounts, **kw)


def test_dividend_query_validation():
    d = DividendSchedule([0.5], [1.0])
    with pytest.raises(ValueError, match="tau"):
        d.pv(-1.0, 0.05)
    with pytest.raises(ValueError, match="curve"):
        d.pv(1.0, "flat")
    assert np.isnan(d.pv(np.nan, 0.05))


# ============================================================================================= #
# Phase 2 review fix round
# ============================================================================================= #
@pytest.mark.parametrize("dfs, extrapolation, expected", [
    # last segment forward -ln(0.99/0.98) < 0, continued flat past t_n = 2
    ([0.98, 0.99], "flat_forward", ((1.0, 2.0), (2.0, math.inf))),
    # first segment negative, last positive: the flat-forward extrapolation is positive
    ([1.01, 0.99], "flat_forward", ((0.0, 1.0),)),
    # flat_zero: forward past t_n is z_n = -ln(1.01)/2 < 0
    ([0.98, 1.01], "flat_zero", ((1.0, 2.0), (2.0, math.inf))),
    # flat_zero: last segment negative but z_n = -ln(0.96)/2 > 0 -> no extrapolated entry
    ([0.95, 0.96], "flat_zero", ((1.0, 2.0),)),
])
def test_negative_forward_segments_include_the_extrapolated_region(dfs, extrapolation, expected):
    """Review m7: the region beyond the last pillar is listed when its forward is negative."""
    with pytest.warns(cv.NegativeForwardWarning):
        c = DiscountCurve.from_discount_factors([1.0, 2.0], dfs, extrapolation=extrapolation)
    assert c.negative_forward_segments == expected
    # cross-check the listing against the curve's own forward beyond the last pillar
    ext_negative = (math.log(c.df(3.0)) - math.log(c.df(2.5))) > 0      # P increasing
    assert ext_negative == (expected[-1][1] == math.inf)


def test_callable_variance_rate_negative_on_a_subinterval_raises():
    """Review m8: V^2(s) = 0.04 - 0.1 s is < 0 on (0.4, 0.5] although its integral over [0, 0.5]
    is 0.0075 > 0; the spec refuses it instead of returning a plausible total variance."""
    v = VarianceSpec.from_callable(lambda s: 0.04 - 0.1 * s)
    assert_close(v.total_variance(0.3), 0.04 * 0.3 - 0.05 * 0.3 ** 2, rtol=1e-12)  # V^2 >= 0 here
    with pytest.raises(ValueError, match=r"V\^2"):
        v.total_variance(0.5)
    with pytest.raises(ValueError, match=r"V\^2"):
        v.sigma_equivalent(np.array([0.3, 0.5]))
    # V^2(0) < 0: the tau -> 0 limit of sigma_equivalent is refused too
    with pytest.raises(ValueError, match=r"V\^2"):
        VarianceSpec.from_callable(lambda s: -0.01 + s).sigma_equivalent(0.0)


def test_callable_variance_rate_zero_up_to_rounding_is_accepted():
    """rho = 1 and delta(s) = sigma gives V^2 = 0 (up to rounding): not a negative variance."""
    v = VarianceSpec.with_bond_vol(0.2, lambda s: 0.2, 1.0)
    assert_close(v.total_variance(1.0), 0.0, atol=1e-15)
