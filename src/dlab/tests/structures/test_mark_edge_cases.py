"""Edge cases of the daily mark (SPEC §6.2 "spot deep through the cap or buffer: values pin to
parity-consistent bounds"; §8 Phase 2 edge-case coverage; Phase 4 interface contract §7).

Asymptotes are model-free closed forms (tier T1 limits), at tau = 307/365 on the F5 market:
* spot 3 K_c = 2596.47: every put is worthless and both calls are deep in the money, so the
  package -> (K_c - K_d) e^{-r tau} = 828.315910 (measured residual 3.4e-13);
* spot 0.3 K_b = 199.575: the cap call is worthless and both puts are deep in the money, so the
  package -> S e^{-q tau} + (K_a - K_b - K_d) e^{-r tau} = 261.824816 (measured 6.3e-11).
They guard SPEC §10 risk (b): signs silently flipping in aggregation.
Clock edges: a valuation before the trade date raises ClockError ("before_trade", naming both
instants); after expiry raises ("after_expiry"). A mark AT expiry (valuation 2027-05-21, a BS
pricer at T = 0) equals ``payoff_profile(..., pricing_rate=pricer.r).nav_T`` (atol 1e-12 S), at
a strike too: the D7 consistency of the two sleeve paths (sleeve at t = T_term with the same
r_s); the deep-leg check passes because BS at T = 0 equals the forward intrinsic.

Sources: Phase 4 interface contract §7 (edge cases), §2.3, §0.3 S2, S3, S5; SPEC §6.2, §10 risk
(b); catalog DO.C09, DO.C13; ERRATA DO-18, DO-23, DO-26.
"""
from __future__ import annotations

import math

import numpy as np
import pytest

from dlab.structures import _schema as SC
from dlab.structures import mark as MK
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

F5 = O.F5
TB = O.TICKET_B
TAU = 307 / 365
R, Q = F5["r"], F5["q"]
K_D, K_A, K_B, K_C = TB["strikes"]


@pytest.fixture(scope="module")
def tb():
    return P4.ticket_b()


@pytest.fixture(scope="module")
def f5p():
    return P4.f5_pricer()


def test_spot_deep_through_the_cap(tb, f5p):
    S = 3.0 * K_C
    res = MK.mark_structure(tb, f5p.with_market(spot=S), valuation=P4.F5_VALUATION)
    want = (K_C - K_D) * math.exp(-R * TAU)
    assert_close(want, O.F5_ASYMPTOTES["up"], rtol=1e-14)
    assert_close(res.package_value_share, want, atol=1e-8 * S)
    assert f"{res.package_value_share:.6f}" == "828.315910"
    assert res.diagnostics["outcome_region"] == "capped"
    assert res.deep_leg_ok is True
    print(f"\nspot 3 K_c: package - asymptote = {res.package_value_share - want:.2e}")


def test_spot_deep_through_the_buffer(tb, f5p):
    S = 0.3 * K_B
    res = MK.mark_structure(tb, f5p.with_market(spot=S), valuation=P4.F5_VALUATION)
    want = S * math.exp(-Q * TAU) + (K_A - K_B - K_D) * math.exp(-R * TAU)
    assert_close(want, O.F5_ASYMPTOTES["down"], rtol=1e-14)
    assert_close(res.package_value_share, want, atol=1e-8 * S)
    assert f"{res.package_value_share:.6f}" == "261.824816"
    assert res.diagnostics["outcome_region"] == "below_buffer_end"
    assert res.deep_leg_ok is True                    # ln(F/K_d) = 3.32 >= 3: checked, exact ref
    print(f"\nspot 0.3 K_b: package - asymptote = {res.package_value_share - want:.2e}")


def test_valuation_before_trade_date_raises(tb, f5p):
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p, valuation="2026-05-18")
    e = ei.value
    assert e.kind == "before_trade"
    assert e.values["valuation"] == np.datetime64("2026-05-18T20:00:00", "us")
    assert e.values["trade_instant"] == np.datetime64("2026-05-19T20:00:00", "us")
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p, t_elapsed=-1.0 / 365.0)
    assert ei.value.kind == "before_trade"


def test_valuation_after_expiry_raises(tb, f5p):
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p.with_market(T=0.0), valuation="2027-05-22")
    e = ei.value
    assert e.kind == "after_expiry"
    assert e.values["expiry_instant"] == np.datetime64("2027-05-21T20:00:00", "us")
    T_term = tb.term()[0]
    with pytest.raises(SC.ClockError) as ei:
        MK.mark_structure(tb, f5p.with_market(T=0.0), t_elapsed=T_term + 1e-9)
    assert ei.value.kind == "after_expiry"


@pytest.mark.parametrize("S", [600.0, 700.0, 739.17, 800.0, 900.0])
def test_mark_at_expiry_equals_payoff_profile(tb, f5p, S):
    """At expiry (T = 0) the mark's NAV equals the payoff profile's nav_T with the same sleeve
    rate (D7 consistency of the two sleeve paths), at a strike (739.17 = K_a) too; package = the
    contractual payoff (oracle)."""
    p0 = f5p.with_market(spot=S, T=0.0)
    res = MK.mark_structure(tb, p0, valuation="2027-05-21")
    prof = MK.payoff_profile(tb, S_T=[S], pricing_rate=p0.r)
    assert_close(res.fund_nav_per_ref_share, prof.nav_T[0], atol=1e-12 * S)
    pay = O.nav_T(S, TB["strikes"], TB["rights"], TB["sides"], 0.0)
    assert_close(res.package_value_share, pay, atol=1e-12 * S)
    assert_close(res.sleeve_per_share, prof.sleeve_T, rtol=1e-15)
    assert_close(res.T_years, 0.0, atol=1e-300)
    assert_close(res.outcome["T_remaining"], 0.0, atol=1e-12)
    assert_close(res.t_elapsed, tb.term()[0], rtol=1e-15)
    assert res.deep_leg_ok is True
    d = res.diagnostics["deep_leg"]
    assert d["ok"] is True and d["reference"] == "bs_closed_form"
    assert_close(d["residual"], 0.0, atol=1e-12)
    assert_close(d["forward_intrinsic"], S - K_D, rtol=1e-15)        # T = 0: undiscounted
    # the curve at expiry agrees too
    cur = MK.mark_curve(tb, p0, spots=[S], valuation="2027-05-21")
    assert_close(cur.fund_nav_per_ref_share[0], prof.nav_T[0], atol=1e-12 * S)


def test_outcome_regions(tb, f5p):
    """``diagnostics["outcome_region"]`` places the pricing spot against the kinks (contract §7
    outcome status; informational)."""
    want = {500.0: "below_buffer_end", 665.25: "buffer", 700.0: "buffer",
            739.17: "buffer", 800.0: "participation", 865.49: "capped", 3.0: "below_deep"}
    assert set(want.values()) == set(MK.OUTCOME_REGIONS)
    for S, region in want.items():
        res = MK.mark_structure(tb, f5p.with_market(spot=S), valuation=P4.F5_VALUATION,
                                on_deep_leg="flag")
        assert res.diagnostics["outcome_region"] == region, S
