"""``dlab.structures.roll.solve_plug``: existence, uniqueness and marks safety (contract §6, §10).

Existence (ERRATA DO-06, corrected diagnoses; G15). A plug exists globally iff 0 < c* < S e^{-qT},
and inside the bracket iff additionally C(K_lo) > c* and g(10 L) >= 0. Tests assert
``PlugExistenceError.case`` and ``.c_star`` / ``.threshold`` (attributes, never message text
across builders):
* case "a"  c* <= 0: budget >= fixed-leg cost, no short call needed (m = 1.01; atm .05 with floor
            .05 gives c* = -1.406722; control: floor .09 gives c* = +7.135328 and cap 11.5965%)
* case "b"  c* >= S e^{-qT}: unattainable (m = 0.01: c* 744.4365 >= 736.6362)
* case "c"  C(K_lo) <= c*: plug below K_lo, cap below the lower-bracket ratio (m = 0.93: c*
            58.6869 > C(1.01 S0) 54.7662251; bracket (1.0001, 3) then solves to 745.587696). Never
            "budget unattainably small" (the spec's wrong wording).
* case "d"  g(10 L) < 0: plug above 10 L (FlatVol 0.8 with m chosen so the oracle root is 12 L);
            with the oracle root at about 4 L the solve expands the bracket (``expanded``) and
            matches the oracle to 1e-8 in cap, also with strike-dependent marks (PerLegMarks flat
            at 0.8), whose S6 grid then reruns on the expanded range. Marks whose call-spread
            arbitrage lies only beyond 3 L (a vol spike at 3.5 L) are refused by that rerun
            (``.grid`` ends at 6 L; review R3-03).
Battery items owned here (contract §10):
* item 2  ``test_invariant_02_uniqueness_and_permuted_brackets`` (invariant): g < 0 at 1.05 S0
  (-25.553958) and g > 0 at 1.5 S0 (+14.733711); brackets (1.01, 3), (1.05, 2), (1.10, 1.30) and
  (1.001, 10) give the same root within 2 xtol (xtol 1e-12; measured spread <= 1.2e-10);
  dC/dK at the plug -0.214369 (central FD, h = 1e-3, on the pricer's role-"cap" price; 1e-6).
* item 10 ``test_invariant_10_marks_safety`` (invariant; S11 re-scope): slope -3 is refused by the
  S6 grid (``MarksArbitrageError.max_increase`` +1.0355e-2, rtol 1e-3, ``.at_K`` in the grid);
  slopes 0 / .55 / 1 / -1 pass S6 and S5 (slope 1 only because the bs_iv deep-leg reference is
  the exact BS closed form: deep put 1.4794e-6 > 1e-6, ERRATA DO-26); the first failing slope on a
  0.25 grid is -2.75 (+3.81e-3); ``PerLegMarks(extrapolation=None)`` that does not cover the
  bracket raises naming K and the range. The quote-ladder variant is a skipped placeholder (plan
  Phase 6).

Goldens: ``dlab.tests._p4_oracle`` (runtime oracle solves and its EXISTENCE / ITEM2 /
MONOTONICITY constants, all computed with the oracle's own BS); never dlab.structures.

Sources: Phase 4 interface contract §6 (steps 5-8, acceptance "Existence", item 2, item 10),
§0.3 S6, S11, §10; SPEC §3.3, §6.1, §9 items 2 and 10; catalog DO.C08; ERRATA DO-06, DO-20, DO-26.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.special import ndtr

from dlab.structures import _schema as SC
from dlab.structures import marks as MK
from dlab.structures import pricing as PR
from dlab.structures import roll as RL
from dlab.structures.definitions import BufferCapTerms
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q, T = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
M = O.MOCK["multiplier"]
SK = O.MOCK["skew"]
MKT = dict(spot=S0, r=R, q=Q, T=T)


def terms(**changes) -> BufferCapTerms:
    """The shared mock terms (Ticket A, term_years 1.0) with fields replaced."""
    import dataclasses
    return dataclasses.replace(P4.ticket_a_mock(), **changes)


def skew_pricer(*, atm=0.16, slope=0.55, floor=0.09, name="bs_skew_test"):
    marks = MK.LogMoneynessSkew(atm=atm, slope=slope, floor=floor, forward=O.MOCK_F0)
    return PR.BSMarksPricer(**MKT, marks=marks, name=name)


def oracle_skew_fn(*, atm=0.16, slope=0.55, floor=0.09):
    return lambda K, cp: O.bs(S0, K, T, R, Q, O.skew(K, atm, slope, floor, O.MOCK_F0), cp)


def oracle_flat_fn(sig):
    return lambda K, cp: O.bs(S0, K, T, R, Q, sig, cp)


def oracle_fixed(fn, L=S0):
    return fn(0.01 * L, 1) + fn(1.00 * L, -1) - fn(0.90 * L, -1)


# --------------------------------------------------------------------------------------------- #
# case a
# --------------------------------------------------------------------------------------------- #
def test_case_a_budget_exceeds_fixed_cost():
    """m = 1.01 >= m_no_short_call = 1.00873426 (oracle): c* <= 0."""
    assert 1.01 > O.EXISTENCE["m_no_short_call"]
    with pytest.raises(SC.PlugExistenceError) as ei:
        RL.solve_plug(terms(multiplier=1.01), P4.t1_pricers()["bs_skew"])
    e = ei.value
    assert e.case == "a" and isinstance(e, ValueError)
    assert_close(e.c_star, O.EXISTENCE["fixed"] - 1.01 * S0, atol=1e-9)
    assert e.c_star <= 0.0
    assert_close(e.threshold, 0.0, atol=1e-300)                # the case-"a" threshold is 0
    assert "no short call needed" in str(e)                    # own diagnosis (DO-06)


def test_case_a_low_vol_floor_and_control():
    """atm .05 with floor .05: c* = -1.406722 (case a). With the spec floor .09 the near-money vols
    floor at 9%, c* = +7.135328 and the solve gives cap 11.5965% (DO-06 caveat)."""
    with pytest.raises(SC.PlugExistenceError) as ei:
        RL.solve_plug(terms(), skew_pricer(atm=0.05, floor=0.05))
    assert ei.value.case == "a"
    fn = oracle_skew_fn(atm=0.05, floor=0.05)
    assert_close(ei.value.c_star, oracle_fixed(fn) - M * S0, atol=1e-9)
    assert_close(ei.value.c_star, O.EXISTENCE["atm_0.05_floor_0.05_c_star"], atol=1e-9)
    assert f"{ei.value.c_star:.6f}" == "-1.406722"
    r = RL.solve_plug(terms(), skew_pricer(atm=0.05, floor=0.09))
    o = O.oracle_solve_plug(oracle_skew_fn(atm=0.05, floor=0.09), S0, M)
    assert_close(r.required_credit, o["c_star"], atol=1e-9)
    assert f"{r.required_credit:.6f}" == "7.135328"
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_level, O.EXISTENCE["atm_0.05_floor_0.09_cap"], atol=1e-8)
    assert f"{100.0 * r.cap_vs_level:.4f}" == "11.5965"


# --------------------------------------------------------------------------------------------- #
# case b
# --------------------------------------------------------------------------------------------- #
def test_case_b_required_credit_unattainable():
    """m = 0.01: c* = 744.4365 >= S e^{-qT} = 736.6362 (m_unattainable 0.02046491)."""
    with pytest.raises(SC.PlugExistenceError) as ei:
        RL.solve_plug(terms(multiplier=0.01), P4.t1_pricers()["bs_skew"])
    e = ei.value
    assert e.case == "b"
    assert_close(e.c_star, O.EXISTENCE["m_0.01_c_star"], atol=1e-9)
    assert_close(e.threshold, S0 * math.exp(-Q * T), rtol=1e-14)
    assert_close(e.threshold, O.EXISTENCE["S_exp_minus_qT"], rtol=1e-14)
    assert e.c_star >= e.threshold
    assert "unattainable" in str(e)


# --------------------------------------------------------------------------------------------- #
# case c (plug below K_lo) and the in-bracket control
# --------------------------------------------------------------------------------------------- #
def test_case_c_plug_below_lower_bracket():
    """m = 0.93 <= m_plug_below_lower_bracket 0.93526003: c* 58.6869 > C(1.01 S0) 54.7662251. The
    diagnosis is "plug below K_lo", never "budget unattainably small"; lowering K_lo with bracket
    (1.0001, 3) solves to 745.587696."""
    with pytest.raises(SC.PlugExistenceError) as ei:
        RL.solve_plug(terms(multiplier=0.93), P4.t1_pricers()["bs_skew"])
    e = ei.value
    assert e.case == "c"
    assert_close(e.c_star, O.EXISTENCE["m_0.93_c_star"], atol=1e-9)
    fn = oracle_skew_fn()
    assert_close(e.threshold, fn(1.01 * S0, 1), atol=1e-9)
    assert_close(e.threshold, O.EXISTENCE["C_lower_bracket"], atol=1e-9)
    assert e.c_star >= e.threshold
    assert "plug below K_lo" in str(e) and "unattainably small" not in str(e)
    r = RL.solve_plug(terms(multiplier=0.93), P4.t1_pricers()["bs_skew"], bracket=(1.0001, 3.0))
    o = O.oracle_solve_plug(fn, S0, 0.93, bracket=(1.0001, 3.0))
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert_close(r.plug_strike, O.EXISTENCE["m_0.93_plug_bracket_1.0001"], atol=1e-5)
    assert f"{r.plug_strike:.4f}" == "745.5877"                   # 745.587696 (1e-5 above)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)


def test_in_bracket_m_0_94():
    """m = 0.94 (above the case-c threshold) solves inside the bracket: cap 1.9123%."""
    r = RL.solve_plug(terms(multiplier=0.94), P4.t1_pricers()["bs_skew"])
    o = O.oracle_solve_plug(oracle_skew_fn(), S0, 0.94)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.cap_vs_level, O.EXISTENCE["m_0.94_cap"], atol=1e-8)
    assert f"{100.0 * r.cap_vs_level:.4f}" == "1.9123"
    assert r.diagnostics["expanded"] is False


# --------------------------------------------------------------------------------------------- #
# case d and bracket expansion
# --------------------------------------------------------------------------------------------- #
def _m_for_plug_at(fn, ratio):
    """Input construction: the multiplier whose ORACLE plug is ``ratio`` x L (FlatVol 0.8)."""
    return (oracle_fixed(fn) - fn(ratio * S0, 1)) / S0


def test_case_d_expansion_solves_plug_near_4L():
    """FlatVol 0.8, m chosen by the oracle so the plug is about 4 L: g(3 L) < 0, the upper bracket
    doubles to 6 L (``expanded``) and the cap matches the oracle solved on (1.01, 10) to 1e-8."""
    fn = oracle_flat_fn(0.8)
    m = _m_for_plug_at(fn, 4.0)
    o = O.oracle_solve_plug(fn, S0, m, bracket=(1.01, 10.0))
    assert_close(o["plug"], 4.0 * S0, atol=1e-6)
    p = PR.BSMarksPricer(**MKT, marks=MK.FlatVol(0.8), name="flat80")
    assert p.has_marks is False
    r = RL.solve_plug(terms(multiplier=m), p)
    d = r.diagnostics
    assert d["expanded"] is True and d["expansions"] == 1
    assert_close(d["bracket"], (1.01 * S0, 6.0 * S0), rtol=1e-15)
    assert_close(d["bracket_initial"], (1.01 * S0, 3.0 * S0), rtol=1e-15)
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    assert_close(r.plug_strike, o["plug"], atol=1e-5)
    assert d["monotonicity_check"]["method"] == "probes-3"
    assert len(d["monotonicity_check"]["ranges"]) == 1
    assert abs(r.package_value - r.budget) <= SC.BUDGET_RTOL * S0


def test_case_d_plug_above_10L_raises():
    """m chosen so the oracle root is 12 L > 10 L: the bracket expands to 10 L and g(10 L) < 0
    (case "d", threshold g(10 L))."""
    fn = oracle_flat_fn(0.8)
    m = _m_for_plug_at(fn, 12.0)
    o = O.oracle_solve_plug(fn, S0, m, bracket=(1.01, 20.0))
    assert o["plug"] > SC.BRACKET_EXPANSION_CAP * S0
    p = PR.BSMarksPricer(**MKT, marks=MK.FlatVol(0.8), name="flat80")
    with pytest.raises(SC.PlugExistenceError) as ei:
        RL.solve_plug(terms(multiplier=m), p)
    e = ei.value
    assert e.case == "d"
    g10 = oracle_fixed(fn) - fn(10.0 * S0, 1) - m * S0
    assert g10 < 0.0
    assert_close(e.threshold, g10, atol=1e-9)
    assert "plug above 10" in str(e)


def test_expansion_with_marks_reruns_the_grid():
    """PerLegMarks flat at 0.8 (strike-dependent marks: has_marks True) with the same m as the
    4 L case: solves via expansion to the FlatVol 0.8 cap (1e-8), and the S6 grid record holds two
    ranges, the second ending at the final upper bracket."""
    fn = oracle_flat_fn(0.8)
    m = _m_for_plug_at(fn, 4.0)
    o = O.oracle_solve_plug(fn, S0, m, bracket=(1.01, 10.0))
    marks = MK.PerLegMarks(strikes=np.array([0.5 * S0, S0, 2.0 * S0]),
                           vols=np.array([0.8, 0.8, 0.8]), extrapolation="flat")
    p = PR.BSMarksPricer(**MKT, marks=marks, name="per_leg_80")
    assert p.has_marks is True
    r = RL.solve_plug(terms(multiplier=m), p)
    d = r.diagnostics
    assert d["expanded"] is True
    assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
    mc = d["monotonicity_check"]
    assert mc["method"] == "grid-400"
    assert len(mc["ranges"]) == 2
    assert_close(mc["ranges"][0], (1.01 * S0, 3.0 * S0), rtol=1e-15)
    assert_close(mc["ranges"][1], (1.01 * S0, d["bracket"][1]), rtol=1e-15)
    assert_close(d["bracket"][1], 6.0 * S0, rtol=1e-15)
    assert mc["max_increase"] <= SC.MONOTONICITY_RTOL * S0


def test_expansion_rerun_prices_the_expanded_range():
    """Review R3-03: the S6 rerun after an expansion must PRICE the expanded range. PerLegMarks
    flat at 0.8 up to 3.2 L with a vol spike to 1.6 at 3.5 L (linear in ln K, flat beyond the
    nodes) have no call-spread arbitrage on the original [1.01 L, 3 L] but do on [3.2 L, 4 L].
    With the 4 L multiplier, g(3 L) < 0 (sigma(3 L) = 0.8), the bracket doubles to 6 L and the
    rerun over [1.01 L, 6 L] raises MarksArbitrageError. Expected max increase and its strike:
    the oracle BS on the same 400-point grid with sigma(K) = np.interp(ln K, ln nodes, vols)."""
    fn = oracle_flat_fn(0.8)
    m = _m_for_plug_at(fn, 4.0)
    ks = np.array([0.005, 0.5, 1.0, 2.0, 3.2, 3.5, 4.0, 6.0, 10.0]) * S0
    vs = np.array([0.8, 0.8, 0.8, 0.8, 0.8, 1.6, 0.8, 0.8, 0.8])
    marks = MK.PerLegMarks(strikes=ks, vols=vs, extrapolation="flat")
    p = PR.BSMarksPricer(**MKT, marks=marks, name="spike")
    assert p.has_marks is True

    def oracle_grid(lo, hi):
        grid = np.linspace(lo, hi, SC.MONOTONICITY_POINTS)
        sig = np.interp(np.log(grid), np.log(ks), vs)
        C = np.array([O.bs(S0, k, T, R, Q, float(s), 1) for k, s in zip(grid, sig)])
        d = np.diff(C)
        i = int(np.argmax(d))
        return float(d[i]), float(grid[i + 1])

    first, _ = oracle_grid(1.01 * S0, 3.0 * S0)
    assert first <= SC.MONOTONICITY_RTOL * S0                  # no arbitrage before expansion
    assert oracle_fixed(fn) - fn(3.0 * S0, 1) - m * S0 < 0.0     # g(3 L) < 0: expansion fires
    want, want_K = oracle_grid(1.01 * S0, 6.0 * S0)
    assert want > SC.MONOTONICITY_RTOL * S0
    with pytest.raises(SC.MarksArbitrageError) as ei:
        RL.solve_plug(terms(multiplier=m), p)
    e = ei.value
    assert_close(e.grid, (1.01 * S0, 6.0 * S0), rtol=1e-15)     # the expanded range
    assert e.at_K > 3.0 * S0
    assert_close(e.at_K, want_K, rtol=1e-12)
    assert_close(e.max_increase, want, rtol=1e-9)


# --------------------------------------------------------------------------------------------- #
# item 2
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
def test_invariant_02_uniqueness_and_permuted_brackets():
    pricer = P4.t1_pricers()["bs_skew"]
    base = RL.solve_plug(terms(), pricer, xtol=1e-12)
    fixed = base.fixed_cost
    budget = base.budget

    def g(K):
        return fixed - pricer.price(K, "call", role="cap") - budget

    # g increasing: negative below the plug, positive above (oracle values; 1e-9 abs)
    assert_close(g(1.05 * S0), O.ITEM2["g_1.05"], atol=1e-9)
    assert_close(g(1.5 * S0), O.ITEM2["g_1.5"], atol=1e-9)
    fn = oracle_skew_fn()
    fx = oracle_fixed(fn)
    assert_close(g(1.05 * S0), fx - fn(1.05 * S0, 1) - M * S0, atol=1e-9)
    assert g(1.05 * S0) < 0.0 < g(1.5 * S0)
    # the 3-probe record of the solve shows g increasing
    pr = base.diagnostics["probes"]
    assert pr["g"][0] < pr["g"][1] <= pr["g"][2]
    # permuted brackets agree within 2 xtol: at the default xtol 1e-6 and at xtol 1e-12 (where
    # the contract measured a spread <= 1.2e-10)
    brackets = ((1.01, 3.0), (1.05, 2.0), (1.10, 1.30), (1.001, 10.0))
    spreads = {}
    for xtol in (SC.DEFAULT_XTOL, 1e-12):
        roots = [RL.solve_plug(terms(), pricer, bracket=br, xtol=xtol).plug_strike
                 for br in brackets]
        spreads[xtol] = max(roots) - min(roots)
        assert_close(roots, O.T1["bs_skew"]["plug"], atol=2.0 * xtol + 1e-10)
    assert spreads[SC.DEFAULT_XTOL] <= 2.0 * SC.DEFAULT_XTOL
    assert spreads[1e-12] <= 1.2e-10
    # dC/dK at the plug: central FD on the pricer's role-"cap" price (h = 1e-3) vs the oracle
    K = base.plug_strike
    h = 1e-3
    dcdk = (pricer.price(K + h, "call", role="cap") - pricer.price(K - h, "call", role="cap")) \
        / (2.0 * h)
    assert_close(dcdk, O.ITEM2["dCdK"], atol=1e-6)
    sig = O.skew(K, SK["atm"], SK["slope"], SK["floor"], O.MOCK_F0)
    gk = O.bs_greeks(S0, K, T, R, Q, sig, 1)
    carry = -math.exp(-R * T) * float(ndtr(gk["d2"]))
    smile = gk["vega"] * (-SK["slope"] * SK["atm"] / K)
    assert_close(carry, O.ITEM2["dCdK_carry"], atol=1e-6)
    assert_close(smile, O.ITEM2["dCdK_smile"], atol=1e-6)
    assert_close(dcdk, carry + smile, atol=1e-6)
    print(f"\nitem 2: root spread over 4 brackets {spreads[SC.DEFAULT_XTOL]:.2e} (xtol 1e-6), "
          f"{spreads[1e-12]:.2e} (xtol 1e-12); dC/dK {dcdk:.6f}")


# --------------------------------------------------------------------------------------------- #
# item 10: marks safety (S11)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
def test_invariant_10_marks_safety():
    # (a) slope -3 marks admit call-spread arbitrage on the bracket: refused before solving
    with pytest.raises(SC.MarksArbitrageError) as ei:
        RL.solve_plug(terms(), skew_pricer(slope=-3.0))
    e = ei.value
    want, want_K = O.MONOTONICITY[-3.0]
    assert_close(e.max_increase, want, rtol=1e-3)
    assert f"{e.max_increase:.4e}" == "1.0355e-02"
    assert_close(e.grid, (1.01 * S0, 3.0 * S0), rtol=1e-15)
    assert e.grid[0] <= e.at_K <= e.grid[1]
    assert_close(e.at_K, want_K, rtol=1e-12)
    assert e.max_increase > SC.MONOTONICITY_RTOL * S0
    # slopes 0, .55, 1, -1 pass S6 (max increase <= 1e-12 L) and S5 (deep leg vs the BS closed
    # form; slope 1 has a genuine deep put 1.4794e-6 > 1e-6 that FI would have refused, DO-26)
    for slope in (0.0, 0.55, 1.0, -1.0):
        r = RL.solve_plug(terms(), skew_pricer(slope=slope))
        mc = r.diagnostics["monotonicity_check"]
        assert mc["method"] == "grid-400" and mc["points"] == SC.MONOTONICITY_POINTS
        assert mc["max_increase"] <= SC.MONOTONICITY_RTOL * S0, (slope, mc["max_increase"])
        assert r.deep_leg_ok is True
        dl = r.diagnostics["deep_leg"]
        assert dl["ok"] is True and dl["reference"] == "bs_closed_form"
        o_inc, _ = O.MONOTONICITY[slope]
        if slope == -1.0:
            assert_close(mc["max_increase"], o_inc, atol=1e-9)
        else:
            assert mc["max_increase"] <= 0.0 or mc["max_increase"] <= 1e-12 * S0
        if slope == 1.0:
            assert_close(dl["deep_put_value"], O.DEEP_PUT["skew_slope_1"], atol=1e-10)
            assert dl["deep_put_value"] > SC.DEEP_LEG_ATOL
            o = O.oracle_solve_plug(oracle_skew_fn(slope=1.0), S0, M)
            assert_close(r.cap_vs_level, o["cap_vs_level"], atol=1e-8)
            assert f"{100.0 * r.cap_vs_level:.4f}" == "15.3695"
    # the first failing slope on a 0.25 grid is -2.75 (+3.81e-3); -2.5 passes
    RL.solve_plug(terms(), skew_pricer(slope=-2.5))
    with pytest.raises(SC.MarksArbitrageError) as ei:
        RL.solve_plug(terms(), skew_pricer(slope=-2.75))
    assert_close(ei.value.max_increase, O.MONOTONICITY[-2.75][0], rtol=1e-3)
    assert f"{ei.value.max_increase:.2e}" == "3.81e-03"
    # (b) PerLegMarks never extrapolates silently: nodes that stop short of the bracket raise
    # (the marks' own ValueError, naming K and the node range; not a structures error)
    marks = MK.PerLegMarks(strikes=np.array([0.005 * S0, 0.9 * S0, S0, 1.5 * S0]),
                           vols=np.array([0.5, 0.17, 0.16, 0.15]))
    with pytest.raises(ValueError) as ei2:
        RL.solve_plug(terms(), PR.BSMarksPricer(**MKT, marks=marks))
    assert not isinstance(ei2.value, SC.StructureError)
    # the same marks covering the bracket ("flat" declared) solve
    covered = MK.PerLegMarks(strikes=marks.strikes, vols=marks.vols, extrapolation="flat")
    assert math.isfinite(RL.solve_plug(terms(), PR.BSMarksPricer(**MKT, marks=covered))
                         .cap_vs_level)


@pytest.mark.skip(reason="QuoteLadder/LadderPricer are plan Phase 6 (S11)")
@pytest.mark.invariant
def test_invariant_10_quote_ladder_safety_deferred_to_p6():
    """Placeholder (contract S11, §14): a QuoteLadder with an injected butterfly / call-spread
    arbitrage must be refused before the solve, and LadderPricer must refuse extrapolation beyond
    the quoted range (ERRATA DO-06, DO-20; catalog DO.C07, DO.C14)."""
    raise AssertionError("QuoteLadder is plan Phase 6")


def test_s6_grid_record_matches_the_oracle_grid():
    """The S6 grid is the 400-point linspace over [1.01 L, 3 L] (contract S6): its max increase
    and location agree with the oracle grid for slope -1 (-5.13e-4 at 3 S0)."""
    r = RL.solve_plug(terms(), skew_pricer(slope=-1.0))
    mc = r.diagnostics["monotonicity_check"]
    grid = np.linspace(1.01 * S0, 3.0 * S0, SC.MONOTONICITY_POINTS)
    fn = oracle_skew_fn(slope=-1.0)
    C = np.array([fn(k, 1) for k in grid])
    d = np.diff(C)
    i = int(np.argmax(d))
    assert_close(mc["max_increase"], d[i], atol=1e-10)
    assert_close(mc["at_K"], grid[i + 1], rtol=1e-12)
    assert_close(mc["max_increase"], O.MONOTONICITY[-1.0][0], atol=1e-10)
    assert_close(mc["ranges"][0], (grid[0], grid[-1]), rtol=1e-15)
