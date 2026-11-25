"""Report wording of check_chain (review findings R4-05, R4-06; Phase 5 interface contract §8.1, §8.2).

R4-05: with style "american" and European marks for one right only, B8 never compares the other right.
The skip reason must say so ("no_european_call_marks" / "no_european_put_marks"), not that the router could
not rule out early exercise: at q = 0, r > 0 the router sends every call to EUROPEAN_EXACT (Theorem 2). When
B8 runs for one right, the other right's expiries are listed in ``diagnostics["partial_skips"]``.

R4-06: a B4 finding's ``strike_indices`` are (index of the strike in the shorter expiry's strike array,
index in the longer expiry's array) and ``expiry_index`` is the longer expiry; ``BoundsReport.units`` used
to call them "(shorter expiry index, longer expiry index)". The shorter expiry's index is now named in the
finding's detail.

Marks: oracle Black-Scholes (``_p5_oracle.bs``; an American call equals the European one at q = 0, r > 0,
Theorem 2) and the oracle CRR American put (``_p5_oracle.crr``); never the code under test.

Sources: review findings R4-05, R4-06 (<scratch>/review_p5/R4-bounds-structural/p_minor.py); Merton (1973)
Theorem 2, Eq. 4; SPEC_MERTON_1973 §3.2 (B4, B8); ERRATA ME-26; Phase 5 interface contract §8.
"""
from __future__ import annotations

import numpy as np

from dlab.diagnostics.rational_bounds import check_chain
from dlab.models import exercise
from dlab.tests import _p5_oracle as orc

S, T, R, SIG = 100.0, 1.0, 0.05, 0.3
K = np.array([80.0, 100.0, 120.0])


def _marks():
    F = np.asarray(orc.bs(S, K, T, R, SIG, 0.0, "call"), dtype=float)       # = American call (q = 0)
    G = np.array([orc.crr(S, k, T, R, SIG, 0.0, "put", american=True, n=400) for k in K])
    g = np.asarray(orc.bs(S, K, T, R, SIG, 0.0, "put"), dtype=float)
    return F, G, g


def test_b8_reason_names_the_right_without_european_marks():
    """Regression R4-05: American calls and puts, European puts only. The router routes every call
    EUROPEAN_EXACT here (q = 0, r 5%) and every put NUMERICAL_REQUIRED; B8 is skipped because there are no
    European CALL marks (the reason used to be 'no_european_exact_route ... cannot rule out early
    exercise'). A planted call excess is therefore not seen by B8, and is seen once european_calls is
    given."""
    assert exercise.route("call", 100.0, T, r=R, q=0.0).route == "EUROPEAN_EXACT"
    assert exercise.route("put", 100.0, T, r=R, q=0.0).route == "NUMERICAL_REQUIRED"
    F, G, g = _marks()
    Fbad = F.copy()
    Fbad[1] += 5.0
    rep = check_chain(S, K, T, Fbad, G, r=R, style="american", european_puts=g, measure="Q")
    reason = dict(rep.checks_skipped)["B8.european_exact"]
    assert reason.startswith("no_european_call_marks"), reason
    assert "put" in reason and "no_european_exact_route" in reason     # the routed right's outcome
    assert "B8.european_exact" not in {f.check_id for f in rep.findings}
    rep = check_chain(S, K, T, Fbad, G, r=R, style="american", european_calls=F, european_puts=g,
                      measure="Q")
    b8 = [f for f in rep.findings if f.check_id == "B8.european_exact"]
    assert len(b8) == 1 and b8[0].strike_indices == (1,)


def test_b8_partial_skip_for_the_right_without_marks():
    """B8 runs on the calls (European call marks, EUROPEAN_EXACT); the puts have no European marks, so each
    expiry records a partial skip 'no_european_put_marks'."""
    F, G, _ = _marks()
    rep = check_chain(S, [K, K], [T, 2.0], [F, np.asarray(orc.bs(S, K, 2.0, R, SIG, 0.0, "call"))],
                      [G, np.array([orc.crr(S, k, 2.0, R, SIG, 0.0, "put", american=True, n=400)
                                    for k in K])],
                      r=R, style="american",
                      european_calls=[F, np.asarray(orc.bs(S, K, 2.0, R, SIG, 0.0, "call"))])
    assert "B8.european_exact" in rep.checks_run and rep.passed, rep.findings
    parts = [dict(p) for p in rep.diagnostics["partial_skips"] if p["check_id"] == "B8.european_exact"]
    assert parts == [{"check_id": "B8.european_exact", "expiry_index": 0, "reason": "no_european_put_marks"},
                     {"check_id": "B8.european_exact", "expiry_index": 1, "reason": "no_european_put_marks"}]


def test_b8_no_european_marks_at_all_is_unchanged():
    F, G, _ = _marks()
    rep = check_chain(S, K, T, F, G, r=R, style="american")
    assert dict(rep.checks_skipped)["B8.european_exact"] == "no_european_marks"
    assert not [p for p in rep.diagnostics["partial_skips"] if p["check_id"] == "B8.european_exact"]


def test_b4_strike_indices_are_documented_and_both_expiries_named():
    """Regression R4-06: strikes [[80, 100], [100, 120]], taus [0.5, 1.0], an American call at K 100 whose
    1-year value is below its 0.5-year value: expiry_index 1 (the longer expiry), strike_indices (1, 0) =
    (position of K 100 in the shorter expiry's strikes, in the longer expiry's strikes); the detail names
    the shorter expiry's index 0; the units text says what the indices are."""
    F0 = np.asarray(orc.bs(S, np.array([80.0, 100.0]), 0.5, R, SIG, 0.0, "call"), dtype=float)
    F1 = np.asarray(orc.bs(S, np.array([100.0, 120.0]), 1.0, R, SIG, 0.0, "call"), dtype=float)
    F1[0] = F0[1] - 1.0
    rep = check_chain(S, [np.array([80.0, 100.0]), np.array([100.0, 120.0])], np.array([0.5, 1.0]),
                      [F0, F1], None, r=R, style="american")
    b4 = [f for f in rep.findings if f.check_id == "B4.maturity"]
    assert len(b4) == 1
    assert b4[0].expiry_index == 1 and b4[0].strike_indices == (1, 0)
    assert "expiry 0" in b4[0].detail and "expiry 1" in b4[0].detail
    text = rep.units["strike_indices"]
    assert "(shorter expiry index, longer expiry index)" not in text
    assert "shorter expiry's strike array" in text and "longer expiry's" in text
    assert "expiry_index is the longer expiry" in text
