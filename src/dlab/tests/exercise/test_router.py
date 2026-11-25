"""Exercise router ``dlab.models.exercise.route`` (contract §7.1, §7.5; decision M4; catalog ME.C10;
SPEC_MERTON §3.2 B19, §6.3; Merton (1973) Theorem 2, Eqs. 11-13).

Goldens (``dlab.tests._p5_oracle``, ``GOLDENS["GV-ME-15-19"]``): the Eq. 12 counterexample of ERRATA
ME-06 (checked just before every ex-date), the curve counterexample of ME-08 / ME-16
(max_t P(t, T) <= 1), the flat negative rate, Eq. 11 with calendar strikes (ME-07), and the exact
ME-26 flat gates (which supersede the catalog ME.C10 wording "r <= 0 never EUROPEAN_EXACT for calls").
Every NUMERICAL_REQUIRED counterexample is shown to carry a strict early-exercise premium on an
oracle lattice; every EUROPEAN_EXACT golden case has American = European on a lattice.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.core.curves import DiscountCurve, DividendSchedule, NegativeForwardWarning
from dlab.models import binomial
from dlab.models.approximations import _call_band, _call_gate
from dlab.models.exercise import (
    ROUTES,
    ConstantDollarDividend,
    RouteCheck,
    RouteResult,
    StrikeSchedule,
    route,
)
from dlab.tests import _p5_oracle as O
from dlab.tests._helpers import assert_close
from dlab.tests.exercise.test_router_property import flow_lattice

G = O.GOLDENS["GV-ME-15-19"].values
EX, NUM, PERP = ROUTES


def _check_at(res: RouteResult, t: float, prefix: str) -> RouteCheck:
    hits = [c for c in res.checks if c.name.startswith(prefix) and abs(c.t - t) < 1e-12]
    assert len(hits) == 1, (prefix, t, res.checks)
    return hits[0]


def _curve(times, fwds):
    """Pillar curve with piecewise-constant forwards fwds[k] on (times[k-1], times[k]]."""
    t = np.asarray(times, dtype=float)
    lnP = -np.cumsum(np.asarray(fwds) * np.diff(np.r_[0.0, t]))
    with pytest.warns(NegativeForwardWarning) if min(fwds) < 0 else _nullcontext():
        return DiscountCurve.from_discount_factors(t, np.exp(lnP))


class _nullcontext:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


# --------------------------------------------------------------------------------------------- #
# API shape
# --------------------------------------------------------------------------------------------- #
def test_routes_and_result_types():
    assert ROUTES == ("EUROPEAN_EXACT", "NUMERICAL_REQUIRED", "PERPETUAL_CLOSED_FORM")
    res = route("call", 100.0, 1.0, r=0.05)
    assert isinstance(res, RouteResult) and res.route == EX and res.right == "call"
    assert res.rule == "theorem2" and isinstance(res.reason, str) and res.reason
    assert isinstance(res.checks, tuple) and all(isinstance(c, RouteCheck) for c in res.checks)
    for c in res.checks:
        assert type(c.lhs) is float and type(c.rhs) is float and type(c.t) is float
        assert type(c.passed) is bool
    for k in ("checks.lhs", "checks.rhs", "checks.t"):
        assert k in res.units and res.units[k]
    with pytest.raises(TypeError):
        res.units["x"] = "y"
    with pytest.raises(dataclasses.FrozenInstanceError):
        res.route = NUM


def test_value_types_are_frozen_kw_only_and_compare_by_value():
    a = StrikeSchedule(times=(0.0, 1.0), strikes=(95.0, 100.0))
    assert a == StrikeSchedule(times=[0, 1], strikes=[95, 100.0])
    assert_close(a.times, (0.0, 1.0), atol=1e-300)
    assert all(type(x) is float for x in a.times + a.strikes)
    assert ConstantDollarDividend(d=3.0) == ConstantDollarDividend(d=3)
    with pytest.raises(dataclasses.FrozenInstanceError):
        a.times = (0.0,)
    with pytest.raises(TypeError):
        ConstantDollarDividend(3.0)   # keyword-only
    rc = RouteCheck(name="x", lhs=1.0, rhs=2.0, t=0.0, passed=True)
    assert rc == RouteCheck(name="x", lhs=1.0, rhs=2.0, t=0.0, passed=True)


# --------------------------------------------------------------------------------------------- #
# ME-06 (GV-ME-15): Eq. 12 just before every ex-date
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_me06_eq12_fails_just_before_the_ex_date():
    """Replication (exact, ERRATA ME-06): S 150, K 100, T 1, r 5%, D 3 at t .99. Today Eq. 12 holds
    (K(1 - P(1)) 4.877057549928598 > PV 2.8551154744093865); just before the ex-date it fails
    (0.0499875 < 3): NUMERICAL_REQUIRED."""
    res = route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([0.99], [3.0]))
    assert res.route == NUM and res.rule == "eq12"
    c0 = _check_at(res, 0.0, "eq12")
    assert_close(c0.rhs, G["me06_K_1mP1"], rtol=1e-12)
    assert_close(c0.lhs, G["me06_pv"], rtol=1e-12)
    assert c0.passed
    c1 = _check_at(res, 0.99, "eq12")
    assert_close(c1.rhs, G["me06_K_1mP001"], rtol=1e-12)
    assert_close(c1.lhs, 3.0, rtol=1e-15)
    assert not c1.passed
    assert "0.99" in res.reason


def test_me06_counterexample_has_an_early_exercise_premium_on_the_oracle_lattice():
    am = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.30, [(0.99, 3.0)], "call", american=True, n=2000)
    eu = O.crr_escrow(150.0, 100.0, 1.0, 0.05, 0.30, [(0.99, 3.0)], "call", american=False, n=2000)
    assert am > eu + 1.0   # 55.71 vs 53.17 at n 5000 (GOLDENS escrow_crr5000_am / _eu)
    assert_close(am, G["escrow_crr5000_am"], atol=5e-3)


def test_dividend_at_025_is_european_exact():
    res = route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([0.25], [3.0]))
    assert res.route == EX and res.rule == "eq12"
    c = _check_at(res, 0.25, "eq12")
    assert_close(c.rhs, G["div_025_K_1mP075"], rtol=1e-12)
    assert c.passed and all(ch.passed for ch in res.checks)


def test_eq12_pay_dates_and_several_dividends():
    """Remaining dividends are discounted from the check time to their pay dates (P(t, pay_j))."""
    divs = DividendSchedule([0.3, 0.6], [1.0, 1.0], pay_times=[0.35, 0.7])
    res = route("call", 100.0, 1.0, r=0.05, dividends=divs)
    c0 = _check_at(res, 0.0, "eq12")
    assert_close(c0.lhs, math.exp(-0.05 * 0.35) + math.exp(-0.05 * 0.7), rtol=1e-14)
    c1 = _check_at(res, 0.3, "eq12")
    assert_close(c1.lhs, math.exp(-0.05 * 0.05) + math.exp(-0.05 * 0.4), rtol=1e-14)
    c2 = _check_at(res, 0.6, "eq12")
    assert_close(c2.lhs, math.exp(-0.05 * 0.1), rtol=1e-14)
    assert_close(c2.rhs, 100.0 * -math.expm1(-0.05 * 0.4), rtol=1e-14)
    assert res.route == EX
    # Theorem 2 after the last ex-date
    assert any(c.name.startswith("theorem2") and c.t >= 0.6 for c in res.checks)


def test_eq12_ignores_dividends_after_expiry_and_zero_amounts():
    res = route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([0.5, 1.5], [0.0, 50.0]))
    assert res.route == EX and res.rule == "theorem2"


def test_eq12_ex_date_at_expiry_is_not_exact():
    """A dividend going ex at T can be captured by exercising just before it (rhs 0)."""
    res = route("call", 100.0, 1.0, r=0.05, dividends=DividendSchedule([1.0], [0.01]))
    assert res.route == NUM and res.rule == "eq12"


def test_eq12_with_a_curve_checks_pillars_and_ex_dates():
    """Curve: forwards 6% on (0, .5], 4% on (.5, 2]; D 3 at 1.9. Eq. 12 is checked at t = 0, at the
    pillar .5 (before the ex-date) and just before 1.9. At the pillar it passes (PV 3 e^{-.04 x 1.4}
    = 2.84 < 100 (1 - e^{-.04 x 1.5}) = 5.82); just before 1.9 K(1 - P(1.9, 2)) = 0.399 < 3 fails."""
    curve = _curve([0.5, 2.0], [0.06, 0.04])
    res = route("call", 100.0, 2.0, curve=curve, dividends=DividendSchedule([1.9], [3.0]))
    assert res.route == NUM and res.rule == "eq12"
    c0 = _check_at(res, 0.0, "eq12")
    assert c0.passed
    assert_close(c0.lhs, 3.0 * math.exp(-(0.06 * 0.5 + 0.04 * 1.4)), rtol=1e-12)
    c = _check_at(res, 0.5, "eq12")
    assert c.passed
    assert_close(c.lhs, 3.0 * math.exp(-0.04 * 1.4), rtol=1e-12)
    assert_close(c.rhs, 100.0 * -math.expm1(-0.04 * 1.5), rtol=1e-12)
    c1 = _check_at(res, 1.9, "eq12")
    assert not c1.passed
    assert_close(c1.rhs, 100.0 * -math.expm1(-0.04 * 0.1), rtol=1e-10)
    assert "1.9" in res.reason
    ok = route("call", 100.0, 2.0, curve=curve, dividends=DividendSchedule([0.25], [1.0]))
    assert ok.route == EX and ok.rule == "eq12"


def test_eq12_pillar_check_can_be_the_failing_one():
    """Forwards 6% on (0, .5], 0.1% on (.5, 2]; D 1 at 1.5: t = 0 passes (0.969 < 3.10) but at the
    pillar .5, before the ex-date, PV 1 e^{-.001} = 0.999 > 100 (1 - e^{-.0015}) = 0.150: a pillar
    between check points is itself a check point (g(t) is monotone only between pillars)."""
    curve = _curve([0.5, 2.0], [0.06, 0.001])
    res = route("call", 100.0, 2.0, curve=curve, dividends=DividendSchedule([1.5], [1.0]))
    assert res.route == NUM and res.rule == "eq12"
    assert _check_at(res, 0.0, "eq12").passed
    c = _check_at(res, 0.5, "eq12")
    assert not c.passed
    assert_close(c.rhs, 100.0 * -math.expm1(-0.001 * 1.5), rtol=1e-10)
    assert_close(c.lhs, math.exp(-0.001), rtol=1e-12)


# --------------------------------------------------------------------------------------------- #
# ME-08 / ME-16 (GV-ME-16): curve gate max_t P(t, T) <= 1
# --------------------------------------------------------------------------------------------- #
@pytest.mark.replication
def test_me08_curve_with_a_late_negative_forward_is_numerical():
    """Exact replication (ME-08): forwards 8% on [0, 1), -3% on [1, 2]: P(0, 2) 0.9512 < 1 but
    P(1, 2) 1.0305 > 1 -> NUMERICAL_REQUIRED (Theorem 2 needs max_t P(t, T) <= 1, ME-16)."""
    curve = _curve([1.0, 2.0], [0.08, -0.03])
    res = route("call", 100.0, 2.0, curve=curve)
    assert res.route == NUM and res.rule == "theorem2"
    assert_close(_check_at(res, 0.0, "theorem2").lhs, G["me08_P02"], rtol=1e-12)
    c1 = _check_at(res, 1.0, "theorem2")
    assert_close(c1.lhs, G["me08_P12"], rtol=1e-12)
    assert not c1.passed
    am = O.crr_time_dependent_rate(150.0, 100.0, 2.0, 0.30, lambda t: 0.08 if t < 1.0 else -0.03,
                                   "call", american=True, n=2000)
    eu = O.crr_time_dependent_rate(150.0, 100.0, 2.0, 0.30, lambda t: 0.08 if t < 1.0 else -0.03,
                                   "call", american=False, n=2000)
    assert am > eu + 1.0   # 60.0215 vs 58.4873 at n 4000


def test_me08_positive_forwards_are_exact_and_the_lattice_agrees():
    curve = _curve([1.0, 2.0], [0.08, 0.01])
    res = route("call", 100.0, 2.0, curve=curve)
    assert res.route == EX and res.rule == "theorem2"
    fwd = lambda t: 0.08 if t < 1.0 else 0.01  # noqa: E731
    am = O.crr_time_dependent_rate(150.0, 100.0, 2.0, 0.30, fwd, "call", american=True, n=2000)
    eu = O.crr_time_dependent_rate(150.0, 100.0, 2.0, 0.30, fwd, "call", american=False, n=2000)
    assert abs(am - eu) <= 1e-12 * 150.0
    assert_close(am, G["me08_fwd_8_1_crr2000"], rtol=1e-12)


def test_flat_curve_object_reduces_to_the_flat_gates():
    for r, q in ((0.03, 0.0), (0.0, 0.0), (-0.02, -0.03), (0.02, 0.05), (-0.02, 0.0)):
        with pytest.warns(NegativeForwardWarning) if r < 0 else _nullcontext():
            c = DiscountCurve.flat(r)
        for right in ("call", "put"):
            a, b = route(right, 100.0, 1.5, r=r, q=q), route(right, 100.0, 1.5, curve=c, q=q)
            assert (a.route, a.rule) == (b.route, b.rule), (r, q, right)


@pytest.mark.parametrize("fwds, q, right, expect", [
    ([0.03, 0.02], -0.01, "call", EX),       # q <= 0 and P e^{q(T-t)} <= 1 everywhere
    ([0.03, 0.02], 0.01, "call", NUM),       # q > 0
    ([0.03, -0.02], -0.03, "call", EX),      # negative forward offset by the negative yield
    ([0.03, -0.04], -0.03, "call", NUM),     # P(1, 2) e^{q} = e^{0.01} > 1
    ([-0.01, -0.02], 0.0, "put", EX),        # min_t P(t, T) >= 1
    ([0.01, -0.02], 0.0, "put", EX),
    ([0.03, -0.02], 0.0, "put", NUM),        # P(0, 2) = e^{-0.01} < 1
    ([-0.01, -0.02], -0.03, "put", NUM),     # P e^{q(T-t)} < 1
])
def test_curve_carry_gate(fwds, q, right, expect):
    """Contract §7.1 (b): sufficient conditions evaluated at {0} U pillars (log-linear DF)."""
    res = route(right, 100.0, 2.0, curve=_curve([1.0, 2.0], fwds), q=q)
    assert res.route == expect, res
    assert res.rule == ("theorem2" if (right == "call" and q == 0.0) else "curve_carry_gate")
    # independent evaluation of the stated conditions at t in {0, 1}
    P = {0.0: math.exp(-(fwds[0] + fwds[1])), 1.0: math.exp(-fwds[1])}
    if right == "call":
        ok = q <= 0 and all(P[t] * math.exp(q * (2.0 - t)) <= 1.0 for t in P)
    else:
        ok = all(P[t] >= 1.0 and P[t] * math.exp(q * (2.0 - t)) >= 1.0 for t in P)
    assert (res.route == EX) == ok


# --------------------------------------------------------------------------------------------- #
# Flat rates: GV-ME-17, GV-ME-19, ME-26 (supersedes ME.C10) and the wiring to approximations
# --------------------------------------------------------------------------------------------- #
def test_flat_negative_rate_call_is_numerical_gv_me_17():
    res = route("call", 100.0, 2.0, r=-0.02)
    assert res.route == NUM and res.rule == "theorem2"
    am = O.crr(150.0, 100.0, 2.0, -0.02, 0.20, 0.0, "call", american=True, n=2000)
    eu = O.crr(150.0, 100.0, 2.0, -0.02, 0.20, 0.0, "call", american=False, n=2000)
    assert am > eu + 1.0
    # golden pair: (oracle CRR-2000 American, closed-form European BS) = (50.0016, 47.5438)
    am_g, eu_bs = G["flat_neg_rate_crr2000"]
    assert_close(am, am_g, rtol=1e-10)
    assert_close(O.bs(150.0, 100.0, 2.0, -0.02, 0.20, 0.0, "call"), eu_bs, rtol=1e-12)
    assert_close(eu, eu_bs, atol=2e-3)   # CRR-2000 European vs BS: O(1/n)
    am_d = binomial.price(150.0, 100.0, 2.0, -0.02, 0.20, 0.0, "call", "american", steps=2000).price
    eu_d = binomial.price(150.0, 100.0, 2.0, -0.02, 0.20, 0.0, "call", "european", steps=2000).price
    assert am_d > eu_d


def test_put_r0_is_exact_gv_me_19():
    res = route("put", 100.0, 1.0, r=0.0)
    assert res.route == EX and res.rule == "me26_flat_gate"


@pytest.mark.parametrize("r, q", [(0.0, 0.0), (-0.02, -0.03)])
def test_me26_supersedes_the_catalog_wording(r, q):
    """ERRATA ME-26 supersedes ME.C10's "r <= 0 never EUROPEAN_EXACT for calls": a call is exact iff
    q <= min(r, 0), which includes r = 0 with q <= 0 and q <= r < 0."""
    res = route("call", 100.0, 1.0, r=r, q=q)
    assert res.route == EX
    for S in (80.0, 100.0, 150.0):
        am = binomial.price(S, 100.0, 1.0, r, 0.3, q, "call", "american", steps=201).price
        eu = binomial.price(S, 100.0, 1.0, r, 0.3, q, "call", "european", steps=201).price
        assert abs(am - eu) <= 1e-12 * S, (S, am - eu)


def test_wiring_flat_gates_equal_approximations_gates():
    """One source of truth (decision M4): on a dense (r, q) grid including r = 0 and q <= r < 0 the
    router's flat decisions equal approximations._call_gate / _call_band (put by symmetry)."""
    grid = np.unique(np.r_[np.linspace(-0.06, 0.06, 25), 0.0, -1e-12, 1e-12, -0.03, -0.0300000001])
    n_ex = n_band = 0
    for r in grid:
        for q in grid:
            r_, q_ = float(r), float(q)
            c = route("call", 100.0, 1.0, r=r_, q=q_)
            p = route("put", 100.0, 1.0, r=r_, q=q_)
            assert (c.route == EX) == _call_gate(r_, q_), (r_, q_)
            assert (c.rule == "band") == _call_band(r_, q_), (r_, q_)
            assert (p.route == EX) == _call_gate(q_, r_), (r_, q_)
            assert (p.rule == "band") == _call_band(q_, r_), (r_, q_)
            n_ex += (c.route == EX) + (p.route == EX)
            n_band += (c.rule == "band") + (p.rule == "band")
    assert n_ex > 200 and n_band > 50


def test_band_counterexample_has_a_premium_on_the_oracle_lattice():
    """ME-26 band regime (call r < q < 0): NUMERICAL_REQUIRED; CRR-1000 American 22.5477 > European
    21.6368 at S 120, T 2, r -5%, q -2%, sigma 20%."""
    res = route("call", 100.0, 2.0, r=-0.05, q=-0.02)
    assert res.route == NUM and res.rule == "band"
    am = O.crr(120.0, 100.0, 2.0, -0.05, 0.20, -0.02, "call", american=True, n=1000)
    eu = O.bs(120.0, 100.0, 2.0, -0.05, 0.20, -0.02, "call")
    assert am > eu + 0.5


@pytest.mark.parametrize("right, r, q, S", [("call", 0.05, 0.03, 150.0), ("put", 0.05, 0.0, 70.0),
                                            ("put", 0.02, -0.01, 80.0)])
def test_me26_numerical_cases_have_a_premium(right, r, q, S):
    res = route(right, 100.0, 1.0, r=r, q=q)
    assert res.route == NUM and res.rule == "me26_flat_gate"
    am = O.crr(S, 100.0, 1.0, r, 0.3, q, right, american=True, n=1000)
    eu = O.crr(S, 100.0, 1.0, r, 0.3, q, right, american=False, n=1000)
    assert am > eu + 1e-3


# --------------------------------------------------------------------------------------------- #
# Eq. 11 (GV-ME-18, ME-07) and Eq. 13
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("k_early, expect", [(95.2, EX), (96.0, EX), (95.0, NUM), (94.0, NUM)])
def test_eq11_calendar_strike_schedule(k_early, expect):
    """ME-07: with calendar strikes K_j (earlier) and K_{j+1} (in force on [t_{j+1}, t_{j+2})),
    no early exercise iff K_j / K_{j+1} > P(t_{j+1}, t_{j+2}); threshold P(1, 2) = 0.951229."""
    sched = StrikeSchedule(times=(0.0, 1.0), strikes=(k_early, 100.0))
    res = route("call", 100.0, 2.0, r=0.05, strike_schedule=sched)
    assert res.route == expect and res.rule == "eq11"
    c = _check_at(res, 1.0, "eq11")
    assert_close(c.lhs, k_early / 100.0, rtol=1e-15)
    assert_close(c.rhs, G["eq11_threshold_P1"], rtol=1e-12)
    am = O.crr_strike_schedule(100.0, 2.0, 0.05, 0.30, 1.0, k_early, 100.0, american=True, n=2000)
    eu = O.crr_strike_schedule(100.0, 2.0, 0.05, 0.30, 1.0, k_early, 100.0, american=False, n=2000)
    if expect == EX:
        assert abs(am - eu) <= 1e-12 * 100.0
    else:
        assert am > eu   # 8.694e-4 (95) / 5.761e-2 (94) at n 4000
        assert_close(am - eu, G["eq11_am_minus_eu_S100"][k_early], rtol=0.25)


def test_eq11_ignores_K_and_needs_theorem2_too():
    sched = StrikeSchedule(times=(0.0, 1.0), strikes=(96.0, 100.0))
    assert route("call", 1.0, 2.0, r=0.05, strike_schedule=sched).route == EX
    res = route("call", 100.0, 2.0, r=-0.01, strike_schedule=sched)
    assert res.route == NUM


def test_strike_schedule_outside_eq11_is_numerical():
    sched = StrikeSchedule(times=(0.0, 1.0), strikes=(96.0, 100.0))
    for kw in (dict(right="put"), dict(right="call", q=0.01),
               dict(right="call", dividends=DividendSchedule([0.5], [1.0]))):
        res = route(kw.pop("right"), 100.0, 2.0, r=0.05, strike_schedule=sched, **kw)
        assert res.route == NUM


def test_eq13_constant_dollar_dividend():
    """M10 (verified): Eq. 13 K > d/r (flat r > 0)."""
    ok = route("call", 100.0, 1.0, r=0.05, dividends=ConstantDollarDividend(d=3.0))
    assert ok.route == EX and ok.rule == "eq13"
    c = ok.checks[0]
    assert_close(c.lhs, 100.0, rtol=1e-15)
    assert_close(c.rhs, 60.0, rtol=1e-15)
    bad = route("call", 100.0, 1.0, r=0.05, dividends=ConstantDollarDividend(d=6.0))
    assert bad.route == NUM and bad.rule == "eq13"
    assert route("call", 100.0, 1.0, r=0.0, dividends=ConstantDollarDividend(d=1.0)).route == NUM
    assert route("call", 100.0, 1.0, r=0.05, dividends=ConstantDollarDividend(d=0.0)).rule == "theorem2"
    cv = route("call", 100.0, 1.0, curve=_curve([1.0], [0.05]), dividends=ConstantDollarDividend(d=1.0))
    assert cv.route == NUM and cv.rule == "eq13_curve_not_supported"


def test_eq13_counterexample_has_a_premium_on_the_flow_lattice():
    """K <= d/r: NUMERICAL_REQUIRED, and the continuous-flow escrowed lattice (in-test oracle) shows
    a strict early-exercise premium."""
    assert route("call", 100.0, 1.0, r=0.05, dividends=ConstantDollarDividend(d=8.0)).route == NUM
    am = flow_lattice(150.0, 100.0, 1.0, 0.05, 0.3, 8.0, american=True, n=400)
    eu = flow_lattice(150.0, 100.0, 1.0, 0.05, 0.3, 8.0, american=False, n=400)
    assert am > eu + 0.1


# --------------------------------------------------------------------------------------------- #
# T = infinity, missing dividends
# --------------------------------------------------------------------------------------------- #
def test_perpetual_routes():
    inf = math.inf
    for q in (0.0, 0.02):
        res = route("put", 100.0, inf, r=0.05, q=q)
        assert res.route == PERP and res.rule == "perpetual_put"
    assert route("put", 100.0, inf, r=0.0).route == NUM
    assert route("put", 100.0, inf, r=-0.01).route == NUM
    c = route("call", 100.0, inf, r=0.05)
    assert c.route == PERP and c.rule == "theorem3"
    e = route("call", 100.0, inf, r=0.05, dividends=ConstantDollarDividend(d=3.0))
    assert e.route == PERP and e.rule == "eq46"
    assert route("call", 100.0, inf, r=0.05, dividends=ConstantDollarDividend(d=6.0)).route == NUM
    assert route("call", 100.0, inf, r=0.05, q=0.02).route == NUM   # [X] perpetual call with q: deferred
    assert route("call", 100.0, inf, r=0.0).route == NUM
    assert route("put", 100.0, inf, r=0.05, dividends=DividendSchedule([1.0], [1.0])).route == NUM
    assert route("call", 100.0, inf, curve=_curve([1.0], [0.05])).route == NUM


@pytest.mark.parametrize("divs", [DividendSchedule([0.5], [math.nan]),
                                  DividendSchedule([0.25, 0.5], [1.0, math.nan]),
                                  ConstantDollarDividend(d=math.nan)])
@pytest.mark.parametrize("right", ["call", "put"])
def test_missing_dividend_data_is_numerical(divs, right):
    res = route(right, 100.0, 1.0, r=0.05, dividends=divs)
    assert res.route == NUM and res.rule == "dividend_data_missing"
    assert "dividend data missing" in res.reason


def test_puts_with_dividends_use_the_put_gate():
    """Dividends only make waiting better for a put: with P(t, T) >= 1 the put is exact."""
    assert route("put", 100.0, 1.0, r=-0.01, dividends=DividendSchedule([0.5], [1.0])).route == EX
    assert route("put", 100.0, 1.0, r=0.03, dividends=DividendSchedule([0.5], [1.0])).route == NUM
    assert route("put", 100.0, 1.0, r=0.0, dividends=ConstantDollarDividend(d=2.0)).route == EX


# --------------------------------------------------------------------------------------------- #
# Input policy
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("args, kw, name", [
    (("straddle", 100.0, 1.0), dict(r=0.05), "right"),
    (("call", 0.0, 1.0), dict(r=0.05), "K"),
    (("call", math.nan, 1.0), dict(r=0.05), "K"),
    (("call", math.inf, 1.0), dict(r=0.05), "K"),
    (("call", 100.0, 0.0), dict(r=0.05), "T"),
    (("call", 100.0, math.nan), dict(r=0.05), "T"),
    (("call", 100.0, -math.inf), dict(r=0.05), "T"),
    (("call", 100.0, 1.0), dict(), "r"),
    (("call", 100.0, 1.0), dict(r=0.05, curve=DiscountCurve.flat(0.05)), "curve"),
    (("call", 100.0, 1.0), dict(r=math.inf), "r"),
    (("call", 100.0, 1.0), dict(r=math.nan), "r"),
    (("call", 100.0, 1.0), dict(r=0.05, q=math.inf), "q"),
    (("call", 100.0, 1.0), dict(r=0.05, q=math.nan), "q"),
    (("call", 100.0, 1.0), dict(r=0.05, q=0.01, dividends=ConstantDollarDividend(d=1.0)), "q"),
    (("call", 100.0, 1.0), dict(r=0.05, dividends=3.0), "dividends"),
    (("call", 100.0, 1.0), dict(r=0.05, strike_schedule=(0.0, 1.0)), "strike_schedule"),
    (("call", 100.0, 1.0), dict(curve=0.05), "curve"),
    (("call", 100.0, 1.0), dict(r=np.array([0.05, 0.04])), "r"),
])
def test_invalid_inputs_raise_naming_the_argument(args, kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        route(*args, **kw)


@pytest.mark.parametrize("kw, name", [
    (dict(times=(0.5, 1.0), strikes=(95.0, 100.0)), "times"),
    (dict(times=(0.0, 1.0, 1.0), strikes=(95.0, 100.0, 101.0)), "times"),
    (dict(times=(0.0, 1.0), strikes=(95.0,)), "strikes"),
    (dict(times=(0.0, 1.0), strikes=(95.0, -1.0)), "strikes"),
    (dict(times=(0.0, math.nan), strikes=(95.0, 100.0)), "times"),
    (dict(times=(), strikes=()), "times"),
])
def test_strike_schedule_validation(kw, name):
    with pytest.raises(ValueError, match=rf"\b{name}\b"):
        StrikeSchedule(**kw)


def test_strike_schedule_times_must_be_before_T():
    with pytest.raises(ValueError, match="strike_schedule"):
        route("call", 100.0, 1.0, r=0.05, strike_schedule=StrikeSchedule(times=(0.0, 1.0),
                                                                         strikes=(95.0, 100.0)))


@pytest.mark.parametrize("d", [-1.0, math.inf, "3"])
def test_constant_dollar_dividend_validation(d):
    with pytest.raises(ValueError, match="d"):
        ConstantDollarDividend(d=d)
