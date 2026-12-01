"""dlab.analytics.performance against hand-computed values and the independent M02 oracle (M02 WP3).

Sources: docs/conventions.md section 14; docs/milestones/M02_visualization/PLAN.md WP3.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from scipy import stats as sps

from dlab.analytics import performance as P
from dlab.tests import _m02_oracle as O
from dlab.tests._helpers import assert_close

R = [0.10, -0.05, 0.02, -0.10, 0.05, 0.03]
A, RF = 12, 0.001


def test_hand_computed_series():
    s = P.return_stats(R, periods_per_year=A, risk_free=RF, target=0.0)
    assert (s.n, s.n_nan, s.measure) == (6, 0, "P")
    assert_close(s.mean, sum(R) / 6, rtol=1e-14)
    assert_close(s.vol, math.sqrt(sum((r - sum(R) / 6) ** 2 for r in R) / 5), rtol=1e-14)
    assert_close(s.ann_mean, A * s.mean, rtol=1e-14)
    assert_close(s.ann_vol, math.sqrt(A) * s.vol, rtol=1e-14)
    assert_close(s.sharpe, O.sharpe(R, RF, A), rtol=1e-12)
    assert_close(s.sortino, O.sortino(R, 0.0, A), rtol=1e-12)
    assert_close(s.max_drawdown, 1 - 0.95931 / 1.1, rtol=1e-12)
    assert s.max_drawdown_duration == 5
    assert_close(s.cagr, O.cagr(R, A), rtol=1e-12)
    assert_close(s.calmar, O.cagr(R, A) / (1 - 0.95931 / 1.1), rtol=1e-12)
    assert (s.n_positive, s.n_negative, s.n_zero) == (4, 2, 0)
    assert_close(s.hit_rate, 4 / 6, rtol=1e-15)


def test_moments_match_scipy_for_both_estimators():
    x = np.random.default_rng(3).standard_t(5, size=400) * 0.01
    s = P.return_stats(x, periods_per_year=252, risk_free=0.0, target=0.0)
    assert_close(s.skewness_g1, sps.skew(x, bias=True), rtol=1e-10)
    assert_close(s.skewness_G1, sps.skew(x, bias=False), rtol=1e-10)
    assert_close(s.excess_kurtosis_g2, sps.kurtosis(x, bias=True), rtol=1e-10)
    assert_close(s.excess_kurtosis_G2, sps.kurtosis(x, bias=False), rtol=1e-10)


def test_hit_rate_excludes_zero_periods():
    s = P.return_stats([0.01, 0.0, -0.02, 0.0, 0.03], periods_per_year=52, risk_free=0.0, target=0.0)
    assert (s.n_positive, s.n_negative, s.n_zero) == (2, 1, 2)
    assert_close(s.hit_rate, 2 / 3, rtol=1e-15)


def test_monotone_series_has_no_drawdown_and_a_nan_calmar_with_a_code():
    s = P.return_stats([0.01, 0.02, 0.0, 0.01], periods_per_year=12, risk_free=0.0, target=0.0)
    assert s.max_drawdown == 0.0 and s.max_drawdown_duration == 0
    assert math.isnan(s.calmar) and s.diagnostics["calmar_code"] == "no_drawdown"


def test_drawdown_path_matches_the_oracle():
    d = P.drawdown_path(R)
    assert_close(d.wealth, O.wealth(R), rtol=1e-14)
    assert_close(d.drawdown, O.drawdowns(R), rtol=1e-12, atol=1e-15)
    assert_close(d.max_drawdown, O.max_drawdown(R), rtol=1e-12)
    assert (d.peak_index, d.trough_index, d.recovery_index) == (0, 3, None)
    assert d.max_drawdown_duration == 5


def test_pnl_drawdown_in_currency():
    pnl = [5.0, -3.0, -4.0, 10.0, -2.0]
    d = P.pnl_drawdown(pnl)
    assert_close(d.cumulative, [5, 2, -2, 8, 6], rtol=1e-15)
    assert_close(d.max_drawdown, O.pnl_drawdown(pnl), rtol=1e-15)
    assert d.max_drawdown_duration == 2 and "currency" in d.units["max_drawdown"]


def test_turnover_two_way_and_one_way():
    w = [[0.5, 0.5], [0.6, 0.4], [0.2, 0.8]]
    t = P.turnover(w, periods_per_year=12)
    assert_close(t.per_rebalance, [0.2, 0.8], rtol=1e-14)
    assert_close(t.two_way_mean, O.turnover_two_way(w), rtol=1e-14)
    assert_close(t.one_way_mean, 0.25, rtol=1e-14)
    assert_close(t.annualized_two_way, 12 * 0.5, rtol=1e-14)


def test_nan_observations_are_dropped_and_counted_or_propagated():
    x = [0.01, float("nan"), -0.02, 0.03]
    s = P.return_stats(x, periods_per_year=12, risk_free=0.0, target=0.0)
    assert (s.n, s.n_nan) == (3, 1)
    assert_close(s.mean, (0.01 - 0.02 + 0.03) / 3, rtol=1e-14)
    p = P.return_stats(x, periods_per_year=12, risk_free=0.0, target=0.0, on_nan="propagate")
    assert math.isnan(p.sharpe) and p.diagnostics["code"] == "nan_propagated"


@pytest.mark.parametrize("kwargs, match", [
    (dict(returns=[0.01, float("inf")]), "returns"),
    (dict(returns=[True, False, True]), "returns"),
    (dict(returns=[[0.01, 0.02]]), "returns"),
    (dict(returns=[0.01]), "at least 2"),
    (dict(returns=[0.01, 0.02], periods_per_year=0), "periods_per_year"),
    (dict(returns=[0.01, 0.02], periods_per_year=True), "periods_per_year"),
    (dict(returns=[0.01, 0.02], risk_free=float("nan")), "risk_free"),
    (dict(returns=[0.01, -1.5]), "below -1"),
    (dict(returns=[0.01, 0.02], measure="Q-model: x"), "measure"),
    (dict(returns=[0.01, 0.02], on_nan="drop"), "on_nan"),
])
def test_invalid_input_raises_naming_the_argument(kwargs, match):
    args = dict(returns=[0.01, 0.02], periods_per_year=12, risk_free=0.0, target=0.0) | kwargs
    with pytest.raises(ValueError, match=match):
        P.return_stats(args.pop("returns"), **args)


def test_annualisation_has_no_default():
    with pytest.raises(TypeError):
        P.return_stats(R, risk_free=0.0, target=0.0)  # periods_per_year is required
    with pytest.raises(TypeError):
        P.turnover([[1.0], [0.5]])


# Returns on a 1e-8 grid: a return like -6e-106 is absorbed when a shift c is added ((x + c) - c == 0), which turns
# a huge but correct Sortino into an undefined one; that is floating-point absorption, not a property under test.
returns = st.lists(st.floats(-0.2, 0.2, allow_nan=False).map(lambda v: round(v, 8)), min_size=5, max_size=40).filter(
    lambda r: np.std(r) > 1e-6)


@settings(max_examples=60, deadline=None)
@given(returns, st.floats(0.1, 10.0))
def test_sharpe_is_scale_invariant_with_zero_risk_free(r, c):
    a = P.return_stats(r, periods_per_year=252, risk_free=0.0, target=0.0).sharpe
    b = P.return_stats([c * x for x in r if c * x > -1], periods_per_year=252, risk_free=0.0, target=0.0)
    if b.n == len(r):
        assert_close(b.sharpe, a, rtol=1e-9, atol=1e-12)


@settings(max_examples=60, deadline=None)
@given(returns, st.floats(-0.01, 0.01))
def test_shifting_returns_and_risk_free_together_leaves_sharpe_and_vol_unchanged(r, c):
    a = P.return_stats(r, periods_per_year=52, risk_free=0.0, target=0.0)
    b = P.return_stats([x + c for x in r], periods_per_year=52, risk_free=c, target=c)
    assert_close(b.sharpe, a.sharpe, rtol=1e-8, atol=1e-10)
    if math.isnan(a.sortino):  # no period below the target: Sortino undefined in both
        assert math.isnan(b.sortino) and a.diagnostics["sortino_code"] == "no_downside"
    else:
        assert_close(b.sortino, a.sortino, rtol=1e-8, atol=1e-10)
    assert_close(b.vol, a.vol, rtol=1e-9, atol=1e-15)
