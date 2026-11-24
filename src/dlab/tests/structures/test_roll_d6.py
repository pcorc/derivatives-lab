"""``dlab.structures.roll.solve_plug`` under owner decision D6: three levels and two cap bases.

Ticket-B terms (contract §0.4 DO-24 / DO-11 clarification; G20): reference 734.53 (the budget
basis, budget = m ref, S1), strike-setting level L = 739.17 (INFERRED, ERRATA DO-11), fixed strikes
0.01 / 1.00 / 0.90 x L, the plug bracket (1.01, 3) x L, T = 367/365 by dates, mock skew
(.16, .55, .09) with F = spot e^{(r - q) T} re-anchored at the pricing spot
(``fixtures.ticket_b_d6_pricer``). The cap is reported on both bases, the strike level primary:
cap_vs_level = K/L - 1, cap_vs_reference = K/ref - 1. The pricing spot is the pricer's (never
inferred from ref or L) and recorded separately.

| spot | budget | plug | cap vs L | cap vs ref |
|---|---|---|---|---|
| 734.53 | m ref | 845.8980 | 14.4389% | 15.1618% |
| 739.17 | m ref | 836.4707 | 13.1635% | 13.8784% |
| 739.17 | m L | 855.8137 | 15.7804% | 16.5117% |   (informational: budget basis alternative)
| 734.53 | m L | 869.1608 | 17.5861% | 18.3288% |   (informational)

The m L rows are reproduced by terms whose ``reference`` is L (then budget = m L and the two cap
bases coincide at the L basis); the reference-basis cap of those rows is K/734.53 - 1 (oracle).
Values vs the runtime oracle at 1e-8 in cap (derived; G20).

Sources: Phase 4 interface contract §0.1 D6, §0.3 S1, §0.4 (DO-24 / DO-11 under D6), §6 ("D6"),
§15 #1, #20; SPEC §6.1, §7 item 2; catalog DO.C08; ERRATA DO-11, DO-24 and the DO reader flag
(no level argument; spot vs reference).
"""
from __future__ import annotations

import dataclasses
import math

import pytest

from dlab.structures import roll as RL
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

R, Q = O.MOCK["r"], O.MOCK["q"]
SK = O.MOCK["skew"]
TB = O.TICKET_B
REF, L, M = TB["reference"], TB["strike_setting_level"], TB["multiplier"]
T_B = 367 / 365                                       # integer-day arithmetic (ACT/365F)


def oracle_fn(spot: float):
    F = O.forward(spot, R, Q, T_B)
    return lambda K, cp: O.bs(spot, K, T_B, R, Q, O.skew(K, SK["atm"], SK["slope"], SK["floor"], F),
                              cp)


@pytest.mark.parametrize("spot", [734.53, 739.17])
def test_d6_ticket_b_terms_budget_on_reference(spot):
    terms = P4.ticket_b_terms()
    assert_close(terms.term()[0], T_B, rtol=1e-12)
    assert terms.term()[1] == "dates"
    assert_close((terms.level, terms.reference), (L, REF), rtol=1e-15)
    pricer = P4.ticket_b_d6_pricer(spot)
    assert_close(pricer.T, T_B, rtol=1e-12)
    r = RL.solve_plug(terms, pricer)
    o = O.oracle_solve_plug(oracle_fn(spot), REF, M, level=L)
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_reference, o["cap_vs_reference"], atol=1e-8)
    want = O.D6[(spot, "m*ref")]
    assert_close(r.cap_vs_level, want["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_reference, want["cap_vs_reference"], atol=1e-8)
    plug, cl, cr = {734.53: ("845.8980", "14.4389", "15.1618"),
                    739.17: ("836.4707", "13.1635", "13.8784")}[spot]
    assert f"{r.plug_strike:.4f}" == plug
    assert f"{100.0 * r.cap_vs_level:.4f}" == cl and f"{100.0 * r.cap_vs_reference:.4f}" == cr
    # both bases from the one plug (D6)
    assert_close(r.cap_vs_level, r.plug_strike / L - 1.0, rtol=1e-14)
    assert_close(r.cap_vs_reference, r.plug_strike / REF - 1.0, rtol=1e-14)
    # three levels recorded separately (S1): the pricing spot is the pricer's
    d = r.diagnostics
    assert d["spot"] == pytest.approx(spot, rel=1e-15) and r.spot == pytest.approx(spot, rel=1e-15)
    assert d["reference"] == pytest.approx(REF, rel=1e-15)
    assert d["strike_setting_level"] == pytest.approx(L, rel=1e-15)
    assert d["T_source"] == "dates"
    # fixed strikes off L, bracket off L, budget off ref
    assert_close(d["fixed_legs"]["strikes"], (0.01 * L, 1.00 * L, 0.90 * L), rtol=1e-15)
    assert_close(d["bracket_initial"], (1.01 * L, 3.0 * L), rtol=1e-15)
    assert_close(r.budget, M * REF, rtol=1e-15)
    assert_close(r.structure.strikes[:3], (0.01 * L, 1.00 * L, 0.90 * L), rtol=1e-15)
    assert_close(r.structure.strikes[3], r.plug_strike, rtol=1e-15)
    assert_close((r.structure.level, r.structure.reference), (L, REF), rtol=1e-15)


@pytest.mark.parametrize("spot", [734.53, 739.17])
def test_d6_budget_on_level_alternative_is_informational(spot):
    """The m L budget basis (owner question §15 #1): terms with reference = L give budget m L. The
    cap vs L equals the D6 'm*L' row; the reference-basis cap of that row is K/734.53 - 1."""
    terms = dataclasses.replace(P4.ticket_b_terms(), reference=L)
    r = RL.solve_plug(terms, P4.ticket_b_d6_pricer(spot))
    o = O.oracle_solve_plug(oracle_fn(spot), REF, M, level=L, budget=M * L)
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_level, O.D6[(spot, "m*L")]["cap_vs_level"], atol=1e-8)
    assert_close(r.plug_strike / REF - 1.0, O.D6[(spot, "m*L")]["cap_vs_reference"], atol=1e-8)
    gap = O.D6[(spot, "m*L")]["cap_vs_level"] - O.D6[(spot, "m*ref")]["cap_vs_level"]
    assert 0.01 < gap < 0.033                         # "up to about 3.2 points" (§15 #1)


def test_d6_observed_cap_bases():
    """Ticket B's realized cap 865.49: 17.8291% vs ref, 17.0894% vs L (a 73.96 bp gap; DO-11)."""
    s = P4.ticket_b()
    assert_close(s.cap_vs_reference, O.TICKET_B_CAP_VS_REFERENCE, rtol=1e-12)
    assert_close(s.cap_vs_level, O.TICKET_B_CAP_VS_LEVEL, rtol=1e-12)
    assert_close(s.cap_vs_reference, 865.49 / 734.53 - 1.0, rtol=1e-14)
    assert f"{100.0 * s.cap_vs_reference:.4f}" == "17.8291"
    assert f"{100.0 * s.cap_vs_level:.4f}" == "17.0894"
    assert_close((s.cap_vs_reference - s.cap_vs_level) * 1e4, 73.96, atol=5e-3)
    # the mock (D6 terms) does not reproduce the realized plug: the gap is reported, not hidden
    r = RL.solve_plug(P4.ticket_b_terms(), P4.ticket_b_d6_pricer(REF))
    assert not math.isclose(r.plug_strike, 865.49, abs_tol=1.0)
