"""``dlab.structures.roll.solve_plug`` is scale-free in the reference (review finding R3-01).

The budget post-check is relative (|fixed - C(K_plug) - budget| <= BUDGET_RTOL x ref) but the
brentq tolerance ``xtol`` is absolute (strike units). With the default xtol 1e-6 the budget
residual is bounded by |dC/dK| x 1e-6 <= e^{-rT} x 1e-6, which exceeds 1e-8 x ref once ref is
below about 100. The step-10 post-check then refused a well-posed solve that brentq had converged
to within xtol (reference 1: "budget identity failed ... 7.186e-08 > 1.000e-08"), and the cap
error xtol / L exceeded the 1e-8 anchor tolerance at references up to about 25. ERRATA DO-12 had
checked the bound only at S0 = 745.38.

The fix: brentq runs at xtol_effective = min(xtol, s x BUDGET_RTOL x min(ref, L)) with
s = ``roll._XTOL_SCALE`` = 1/2, so the budget residual is <= e^{-rT} x 0.5e-8 x ref and the cap
error is <= 0.5e-8 (when ref and L are close) at every scale. The requested xtol (an upper
bound, SPEC §3.3 "xtol <= 1e-6") is kept in ``diagnostics["xtol"]``. Above ref = L = 200 the effective tolerance is the requested one, so
the mock and every Phase 4 anchor solve exactly as before.

Goldens: ``dlab.tests._p4_oracle`` (independent BS and a brentq solve at xtol 1e-12, rtol 4 eps)
and planted strikes (input construction, tier T4: m = (fixed - C(K*)) / ref from the ORACLE's
prices, so the golden is the planted K*); never dlab.structures.

Sources: review R3-01; Phase 4 interface contract §6 steps 9-10, item 1; SPEC §3.3 (xtol <= 1e-6,
budget identity 1e-8 x S0); ERRATA DO-12 (the bound, checked at S0 only).
"""
from __future__ import annotations

import dataclasses
import itertools

import pytest

from dlab.structures import _schema as SC
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.structures import roll as RL
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

R, Q = O.MOCK["r"], O.MOCK["q"]


def _flat_case(ref: float, T: float, sig: float, m: float):
    terms = dataclasses.replace(P4.ticket_a_mock(), reference=ref, multiplier=m, term_years=T)
    pricer = PR.BSMarksPricer(spot=ref, r=R, q=Q, T=T, marks=MK.FlatVol(sig), name="flat_scale")

    def fn(K, cp):
        return O.bs(ref, K, T, R, Q, sig, cp)
    return terms, pricer, fn


def test_unit_reference_default_xtol_solves():
    """The review's repro: S = ref = L = 1, m .96, flat 16%, T 1. Before the fix the default call
    raised StructureError (residual 7.186e-08 > 1e-08). Oracle: plug 1.0599065729, cap
    5.990657%, c* 0.050860."""
    terms, pricer, fn = _flat_case(1.0, 1.0, 0.16, 0.96)
    o = O.oracle_solve_plug(fn, 1.0, 0.96)
    res = RL.solve_plug(terms, pricer)
    assert_close(res.plug_strike, o["plug"], atol=1e-8)
    assert_close(res.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(res.required_credit, o["c_star"], atol=1e-12)
    assert f"{res.plug_strike:.10f}" == "1.0599065729"
    assert f"{100.0 * res.cap_vs_level:.6f}" == "5.990657"
    assert f"{res.required_credit:.6f}" == "0.050860"
    d = res.diagnostics
    assert abs(d["budget_residual"]) <= SC.BUDGET_RTOL * 1.0
    assert abs(res.package_value - res.budget) <= SC.BUDGET_RTOL * 1.0
    assert_close(d["xtol"], SC.DEFAULT_XTOL, rtol=1e-15)               # requested, recorded
    assert_close(d["xtol_effective"], 0.5 * SC.BUDGET_RTOL * 1.0, rtol=1e-15)


#: well-conditioned planted plugs (C(K*) not negligible, so the root is determined to 1e-8 in cap)
_GRID = tuple(itertools.product((0.25, 1.0, 2.0), (0.16, 0.25), (1.03, 1.06, 1.1, 1.2)))


@pytest.mark.parametrize("ref", [1.0, 2.0, 5.0, 25.0])
def test_planted_plug_recovered_at_small_references(ref):
    """Tier T4 at small references (flat BS; T 0.25 / 1 / 2, sigma .16 / .25, K* / L 1.03 / 1.06
    / 1.1 / 1.2): every default solve returns, recovers the planted cap K*/L - 1 to 1e-8 and
    meets the budget identity to BUDGET_RTOL x ref. Before the fix ref 1 and 2 raised spurious
    "budget identity failed" errors and ref 5 missed the cap by up to 2.3e-8 (xtol / L)."""
    failures = []
    for T, sig, kr in _GRID:
        def fn(K, cp, T=T, sig=sig):
            return O.bs(ref, K, T, R, Q, sig, cp)
        fixed = fn(0.01 * ref, 1) + fn(ref, -1) - fn(0.9 * ref, -1)
        m = (fixed - fn(kr * ref, 1)) / ref                            # input construction
        terms, pricer, _ = _flat_case(ref, T, sig, m)
        try:
            res = RL.solve_plug(terms, pricer)
        except SC.StructureError as e:
            failures.append((T, sig, kr, f"{type(e).__name__}: {str(e)[:60]}"))
            continue
        dcap = abs(res.cap_vs_level - (kr - 1.0))
        resid = abs(res.diagnostics["budget_residual"])
        book = abs(res.package_value - m * ref)
        if not (dcap <= 1e-8 and resid <= SC.BUDGET_RTOL * ref and book <= SC.BUDGET_RTOL * ref):
            failures.append((T, sig, kr, f"dcap {dcap:.2e} resid {resid:.2e} book {book:.2e}"))
    assert not failures, failures


def test_realistic_scale_keeps_the_requested_xtol():
    """At the mock (ref = L = 745.38) 0.5 x BUDGET_RTOL x ref = 3.7e-6 > 1e-6: brentq runs at the
    requested xtol, so the Phase 4 anchors are untouched; a tighter request is honoured."""
    res = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_skew"])
    assert_close(res.diagnostics["xtol_effective"], SC.DEFAULT_XTOL, rtol=1e-15)
    tight = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_skew"], xtol=1e-12)
    assert_close(tight.diagnostics["xtol_effective"], 1e-12, rtol=1e-15)
    assert_close(tight.diagnostics["xtol"], 1e-12, rtol=1e-15)


def test_loose_xtol_is_tightened_to_the_budget_scale():
    """A loose request (xtol 5 strike units) runs at 0.5 x BUDGET_RTOL x min(ref, L) = 3.7269e-6
    and solves to the oracle cap (1e-8); before the fix it raised "budget identity failed" (the
    requested xtol is an upper bound, never a licence to return an unverifiable root)."""
    S0 = O.MOCK["spot"]
    res = RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_skew"], xtol=5.0)
    sk = O.MOCK["skew"]
    F = O.forward(S0, R, Q, 1.0)
    o = O.oracle_solve_plug(
        lambda K, cp: O.bs(S0, K, 1.0, R, Q, O.skew(K, sk["atm"], sk["slope"], sk["floor"], F),
                           cp), S0, O.MOCK["multiplier"])
    assert_close(res.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(res.diagnostics["xtol"], 5.0, rtol=1e-15)
    assert_close(res.diagnostics["xtol_effective"], 0.5 * SC.BUDGET_RTOL * S0, rtol=1e-15)
    assert abs(res.diagnostics["budget_residual"]) <= SC.BUDGET_RTOL * S0


def test_strike_level_below_reference_bounds_the_cap_error():
    """D6 with L < ref (L = 2, ref = 4): the effective tolerance uses min(ref, L), so the cap vs L
    is still within 1e-8 of the oracle (strike error / L <= 0.5e-8)."""
    ref, L, T, sig = 4.0, 2.0, 1.0, 0.2

    def fn(K, cp):
        return O.bs(L, K, T, R, Q, sig, cp)
    fixed = fn(0.01 * L, 1) + fn(L, -1) - fn(0.9 * L, -1)
    m = (fixed - fn(1.08 * L, 1)) / ref                                 # planted K* = 1.08 L
    terms = dataclasses.replace(P4.ticket_a_mock(), reference=ref, strike_setting_level=L,
                                multiplier=m, term_years=T)
    pricer = PR.BSMarksPricer(spot=L, r=R, q=Q, T=T, marks=MK.FlatVol(sig), name="flat_d6")
    res = RL.solve_plug(terms, pricer)
    assert_close(res.diagnostics["xtol_effective"], 0.5 * SC.BUDGET_RTOL * L, rtol=1e-15)
    assert_close(res.cap_vs_level, 0.08, atol=1e-8)
    assert_close(res.cap_vs_reference, 1.08 * L / ref - 1.0, atol=1e-8)
    assert abs(res.package_value - m * ref) <= SC.BUDGET_RTOL * ref
