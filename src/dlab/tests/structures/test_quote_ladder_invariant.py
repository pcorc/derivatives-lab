"""Invariant battery item 10, quote-ladder variant (Phase 6 contract §10.5; Phase 4 contract S11;
SPEC_DEFINED_OUTCOME_STRUCTURES §9 item 10).

"A QuoteLadder with an injected butterfly / call-spread arbitrage must be refused before the solve,
and LadderPricer must refuse extrapolation beyond the quoted range" (ERRATA DO-06, DO-20, DO-28;
catalog DO.C07, DO.C14). One test node, marked ``invariant`` and never skipped; the lead switches
``structures/test_invariant_battery.py`` BATTERY[10] to it at G9 (§10.6):

(a) the 5% ladder (0.70-1.50 L) solves to the oracle plug (|dcap| <= 1e-8);
(b) an injected node butterfly (+3.0 at 1.10 L) is refused by "B10.call_convex";
(c) an injected call spread (C(1.20 L) = C(1.15 L) + 0.5) is refused by "B6.call_monotone";
(d) the node-clean 10% ladder is refused by "interp.convexity" (DO-20);
(e) the node-clean 0.6-1.5 L step-0.1 ladder is refused with check_id "interp.slope" and a report
    that also lists "interp.convexity"; the G17b convex ladder is refused by "interp.slope" alone
    (DO-28);
(f) extrapolation (``call`` / ``price`` outside [K_min, K_max]) and an out-of-range bracket raise
    (the bracket before any pricing).

Goldens: ``dlab.tests._p6_oracle.greeks_ladder`` (plug, lambda-form node battery, interpolant
report), computed in the test.

Sources: Phase 6 interface contract §10.4, §10.5, QL2-QL6; SPEC_DEFINED_OUTCOME_STRUCTURES §6.1,
§9 item 10; ERRATA DO-06, DO-20, DO-28, ME-11.
"""
from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from dlab.structures import fixtures as FX
from dlab.structures.ladder import LadderArbitrageError, LadderPricer, QuoteLadder
from dlab.structures.roll import solve_plug
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
S0, R, Q, T, L = M["spot"], M["r"], M["q"], M["T"], M["level"]
MKT = dict(spot=S0, r=R, q=Q, T=T)


def _refused(K, C, **mkt):
    with pytest.raises(LadderArbitrageError) as ei:
        QuoteLadder(strikes=K, calls=C, **(mkt or MKT))
    return ei.value


@pytest.mark.invariant
def test_invariant_10_quote_ladder_safety():
    terms = FX.ticket_a_terms(term_years=1.0)
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)

    # (a) the 5% ladder solves to the oracle plug
    pricer = LadderPricer(ladder=QuoteLadder(strikes=K, calls=C, **MKT))
    roll = solve_plug(terms, pricer, bracket=(1.01, 1.50))
    want = O.ladder_plug(K, C, bracket=(1.01, 1.50))
    assert abs(roll.cap_vs_level - want["cap"]) <= 1e-8
    assert roll.measure == "Q-model:quote_ladder_sticky_strike"

    # (b) injected butterfly at a node -> B10
    Cb = C.copy()
    Cb[8] += 3.0
    e = _refused(K, Cb)
    assert e.check_id == "B10.call_convex" and e.magnitude > 0.0
    assert O.node_violation(K, Cb, S=S0, r=R, q=Q, T=T)["violated"] == ("B10.call_convex",)

    # (c) injected call spread -> B6 first
    Cs = C.copy()
    Cs[10] = Cs[9] + 0.5
    e = _refused(K, Cs)
    assert e.check_id == "B6.call_monotone" and e.magnitude > 0.0
    assert {x["check_id"] for x in e.report} >= {"B6.call_monotone", "B10.call_convex"}

    # (d) node-clean 10% ladder -> interp.convexity (PCHIP is not convexity-preserving, DO-20)
    K10, C10 = O.ladder_nodes(0.70, 1.50, 0.10)
    assert O.node_violation(K10, C10, S=S0, r=R, q=Q, T=T)["violated"] == ()
    e = _refused(K10, C10)
    assert e.check_id == "interp.convexity"
    assert e.check_id == O.interp_report(K10, C10, S=S0, r=R, T=T)["first"]["check_id"]

    # (e) slope refusal first in the precedence, convexity also reported (DO-28) ...
    K6, C6 = O.ladder_nodes(0.60, 1.50, 0.10)
    assert O.node_violation(K6, C6, S=S0, r=R, q=Q, T=T)["violated"] == ()
    e = _refused(K6, C6)
    assert e.check_id == "interp.slope"
    assert "interp.convexity" in {x["check_id"] for x in e.report}
    # ... and the convex G17b ladder breaches the slope bound alone
    g = O.GOLDENS["G17b"].setup
    e = _refused(np.array(g["K"]), np.array(g["C"]),
                 spot=g["S"], r=g["r"], q=g["q"], T=g["T"])
    assert e.check_id == "interp.slope" and [x["check_id"] for x in e.report] == ["interp.slope"]

    # (f) no extrapolation; an out-of-range bracket raises before any pricing
    lad = pricer.ladder
    for bad in (1.6 * L, np.array([800.0, 1.6 * L])):
        with pytest.raises(ValueError, match="K"):
            lad.call(bad)
    with pytest.raises(ValueError, match="K"):
        pricer.price(0.65 * L, "call", role=None)
    with pytest.raises(ValueError, match="bracket"):
        solve_plug(terms, pricer)                                   # default (1.01, 3.0) x L
    with pytest.raises(ValueError, match="bracket"):
        solve_plug(dataclasses.replace(terms), pricer, bracket=(1.01, 1.51))
