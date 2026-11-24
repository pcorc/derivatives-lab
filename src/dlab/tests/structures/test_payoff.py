"""Expiry payoff profile of a defined-outcome structure: ``structures.mark.payoff_profile``.

Battery item 5 (``test_invariant_05_payoff_slopes_continuity_bounds``, tier T0): payoff slopes in
{0, 1} off the kinks, continuity, and the DO-04 corrected plateaus / bounds, generalized by the
D7 sleeve (Phase 4 interface contract §7, §10; SPEC §3.5, §9 item 5; catalog DO.C13).

Goldens come from ``dlab.tests._p4_oracle`` (``nav_T``, ``plateaus``, ``sleeve`` and the
``PLATEAUS`` constants) and in-test arithmetic, never from ``dlab.structures``:
* mock skew solve (plug 862.2231188, ref = L = 745.38, T 1): static (sleeve_rate 0)
  15.785644% / +0.110000% / +10.110000% (ERRATA DO-04); D7 (r_s = r = 4.2%) 15.833257% /
  +0.157613% / +10.157613% (sleeve_T 8.62861482);
* Ticket B (actual strikes 7.39 / 739.17 / 665.25 / 865.49, ref 734.53, T 367/365): static
  17.933002% / +0.735611% / +10.167493%; D7 (sleeve_T 8.50497091) 17.980882% / +0.783490% /
  +10.215372%.
The upside plateau is cap + (1 - m) e^{(r_s - e) T} - K_d / ref, NOT the spec's cap + (1 - m)
(ERRATA DO-04); the buffer plateau is +0.11% (not 0) and the 1:1 leg below K_b is shifted by
10.11% (not the 10% buffer width; ERRATA DO-19).

Sources: Phase 4 interface contract §7 (payoff_profile, item 5), §0.3 S2, §0.5 (measures), §10;
SPEC_DEFINED_OUTCOME_STRUCTURES §3.5, §9 item 5; catalog DO.C13; owner decision D7; ERRATA DO-04,
DO-18, DO-19.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.structures import mark as MK
from dlab.structures import roll as RL
from dlab.structures.definitions import SetStructure
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"]
M = O.MOCK["multiplier"]
TB = O.TICKET_B
T_B = 367 / 365                                         # integer-day arithmetic (ERRATA DO-11)


@pytest.fixture(scope="module")
def mock_structure() -> SetStructure:
    """The mock skew solve (Ticket-A mock terms, T 1): plug about 862.2231188."""
    return RL.solve_plug(P4.ticket_a_mock(), P4.t1_pricers()["bs_skew"]).structure


@pytest.fixture(scope="module")
def tb() -> SetStructure:
    return P4.ticket_b()


def _oracle_nav(structure, S_T, sleeve_T):
    return O.nav_T(S_T, structure.strikes.tolist(), structure.rights.tolist(),
                   structure.sides.tolist(), sleeve_T)


def _oracle_plateaus(structure, sleeve_T):
    K_d, K_a, K_b, K_c = structure.strikes.tolist()
    return O.plateaus(K_d, K_a, K_b, K_c, structure.reference, sleeve_T)


# --------------------------------------------------------------------------------------------- #
# battery item 5
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
def test_invariant_05_payoff_slopes_continuity_bounds(mock_structure, tb):
    """Item 5 (T0; exact model-free identities): (a) the DO-04 / D7 plateaus for the mock and Ticket
    B, static and accrued (rtol 1e-12 vs the oracle closed form at the structure's strikes; the
    plug-independent plateaus also vs the PLATEAUS constants, the upside vs the constant to 1e-8
    because the solve's plug carries the xtol 1e-6 error); (b) on a 2001-point S_T grid over
    0.3-1.6 ref the FD slope of nav_T is in {0, 1} to 1e-12 on every cell that does not straddle a
    kink, and equals the region's slope (1 below K_b and between K_a and K_c, 0 in the buffer and
    above the cap); (c) continuity |d nav| <= |d S_T| (1 + 1e-12) on every cell; (d) the fund
    return lies within [shift + (K_b/ref - 1), upside] = [buffer, upside] for S_T >= K_b."""
    cases = {
        ("mock", 0.0): dataclasses.replace(mock_structure, sleeve_rate=0.0),
        ("mock", 0.042): mock_structure,
        ("ticket_b", 0.0): dataclasses.replace(tb, sleeve_rate=0.0),
        ("ticket_b", 0.042): tb,
    }
    printed = {
        ("mock", 0.0): ("15.785644", "0.110000", "10.110000"),
        ("mock", 0.042): ("15.833257", "0.157613", "10.157613"),
        ("ticket_b", 0.0): ("17.933002", "0.735611", "10.167493"),
        ("ticket_b", 0.042): ("17.980882", "0.783490", "10.215372"),
    }
    for (name, r_s), st in cases.items():
        ref = st.reference
        T_term = 1.0 if name == "mock" else T_B
        S_T = np.linspace(0.3, 1.6, 2001) * ref
        prof = MK.payoff_profile(st, S_T=S_T, pricing_rate=0.042)
        want_sleeve = O.sleeve(ref, st.multiplier, T_term, r_s)
        assert_close(prof.sleeve_T, want_sleeve, rtol=1e-14, label=f"{name} sleeve_T")
        assert_close(prof.sleeve_T, O.PLATEAUS[(name, r_s)]["sleeve_T"], rtol=1e-12)
        assert prof.sleeve_rate_source == ("terms" if r_s == 0.0 else "pricing_rate")
        assert_close(prof.T_term, T_term, rtol=1e-15)

        # (a) plateaus: closed form at the structure's own strikes, and the constants
        want = _oracle_plateaus(st, want_sleeve)
        for k in ("upside", "buffer", "shift_below_buffer_end"):
            assert_close(prof.plateaus[k], want[k], rtol=1e-12, label=f"{name} {r_s} {k}")
        const = O.PLATEAUS[(name, r_s)]
        assert_close(prof.plateaus["buffer"], const["buffer"], rtol=1e-12)
        assert_close(prof.plateaus["shift_below_buffer_end"], const["shift_below_buffer_end"],
                     rtol=1e-12)
        if name == "mock":                                    # the plug carries xtol 1e-6
            assert_close(prof.plateaus["upside"], const["upside"], atol=1e-8)
        else:                                                 # observed strikes: exact inputs
            assert_close(prof.plateaus["upside"], const["upside"], rtol=1e-12)
        got = tuple(f"{100.0 * prof.plateaus[k]:.6f}"
                    for k in ("upside", "buffer", "shift_below_buffer_end"))
        assert got == printed[(name, r_s)], (name, r_s, got)

        # nav_T on the grid vs the oracle (identical closed form)
        assert_close(prof.nav_T, _oracle_nav(st, S_T, want_sleeve), rtol=1e-15, atol=1e-12)
        assert_close(prof.fund_return, prof.nav_T / ref - 1.0, rtol=1e-15, atol=1e-15)

        # (b) slopes off the kinks
        K_d, K_a, K_b, K_c = st.strikes.tolist()
        dS = np.diff(S_T)
        dnav = np.diff(prof.nav_T)
        slope = dnav / dS
        straddle = np.zeros(slope.shape, dtype=bool)
        for K in (K_d, K_b, K_a, K_c):
            straddle |= (S_T[:-1] < K) & (S_T[1:] > K)
        assert int(straddle.sum()) == 3                       # K_b, K_a, K_c (K_d < 0.3 ref)
        mid = 0.5 * (S_T[:-1] + S_T[1:])
        region = np.where((mid < K_b) | ((mid > K_a) & (mid < K_c)), 1.0, 0.0)
        off = ~straddle
        dev = np.abs(slope[off] - region[off])
        assert dev.max() <= 1e-12, (name, r_s, dev.max())
        # (c) continuity on every cell, straddling ones included
        assert np.all(np.abs(dnav) <= np.abs(dS) * (1.0 + 1e-12))
        # (d) bounds for S_T >= K_b (ERRATA DO-04): [buffer, upside]
        lo = want["shift_below_buffer_end"] + (K_b / ref - 1.0)
        assert_close(lo, want["buffer"], rtol=1e-12, atol=1e-15)
        sel = S_T >= K_b
        fr = prof.fund_return[sel]
        assert fr.min() >= lo - 1e-12 and fr.max() <= want["upside"] + 1e-12
        assert_close(fr.min(), lo, atol=1e-12)                # the buffer plateau is on the grid
        assert_close(fr.max(), want["upside"], atol=1e-12)    # and so is the capped region
        assert_close(prof.bounds["lower"], lo, rtol=1e-12, atol=1e-15)
        assert_close(prof.bounds["upper"], want["upside"], rtol=1e-12)
        print(f"\n{name} r_s={r_s}: max slope deviation {dev.max():.2e}; straddling-cell slopes "
              f"{np.round(slope[straddle], 4).tolist()} (excluded, not asserted)")


# --------------------------------------------------------------------------------------------- #
# DO-04: the corrected upper bound
# --------------------------------------------------------------------------------------------- #
def test_do04_upper_bound_is_cap_plus_sleeve_minus_deep_ratio(tb):
    """The upside plateau is cap_vs_reference + (1 - m) e^{(r_s - e) T} - K_d/ref (ERRATA DO-04
    generalized by D7), not the spec's cap + (1 - m): the gap is K_d/ref minus the sleeve
    accrual."""
    for st, r_s in ((dataclasses.replace(tb, sleeve_rate=0.0), 0.0), (tb, 0.042)):
        prof = MK.payoff_profile(st, S_T=[600.0, 900.0, 1000.0], pricing_rate=0.042)
        ref, m = st.reference, st.multiplier
        K_d, _, _, K_c = st.strikes.tolist()
        cap = K_c / ref - 1.0
        corrected = cap + (1.0 - m) * math.exp(r_s * T_B) - K_d / ref
        assert_close(prof.plateaus["upside"], corrected, rtol=1e-13)
        spec = cap + (1.0 - m)
        assert abs(prof.plateaus["upside"] - spec) > 0.009        # the spec bound is wrong
        assert_close(prof.fund_return[-1], corrected, rtol=1e-13)  # S_T = 1000 > K_c


def test_buffer_plateau_and_shift_mock_static(mock_structure):
    """ERRATA DO-04 / DO-19 on the mock (r_s = 0): buffer plateau (1 - m) - deep_ratio = +0.11%
    and the 1:1 leg below K_b shifted by 0.10 - 0.01 + 0.0111 = 10.11%, both plug-independent."""
    st = dataclasses.replace(mock_structure, sleeve_rate=0.0)
    S_T = np.array([0.5, 0.8, 0.95, 1.0]) * S0
    prof = MK.payoff_profile(st, S_T=S_T)
    assert_close(prof.plateaus["buffer"], (1.0 - M) - 0.01, rtol=1e-12)
    assert_close(prof.plateaus["shift_below_buffer_end"], 0.10 - 0.01 + (1.0 - M), rtol=1e-12)
    assert_close(prof.fund_return[:2], S_T[:2] / S0 - 1.0 + prof.plateaus[
        "shift_below_buffer_end"], rtol=1e-12, atol=1e-14)
    assert_close(prof.fund_return[2:], prof.plateaus["buffer"], rtol=1e-11, atol=1e-15)


# --------------------------------------------------------------------------------------------- #
# sleeve inputs (D7, S2)
# --------------------------------------------------------------------------------------------- #
def test_sleeve_rate_sources_and_expense_drag(tb):
    """r_s = sleeve_rate ("terms") when set (pricing_rate ignored), else the pricing rate
    ("pricing_rate"); the expense rate e reduces growth to e^{(r_s - e) T}."""
    p_terms = MK.payoff_profile(dataclasses.replace(tb, sleeve_rate=0.03), S_T=[700.0],
                                pricing_rate=0.042)
    assert p_terms.sleeve_rate_source == "terms"
    assert_close(p_terms.sleeve_rate, 0.03, rtol=1e-15)
    assert_close(p_terms.sleeve_T, O.sleeve(TB["reference"], TB["multiplier"], T_B, 0.03),
                 rtol=1e-14)
    p_rate = MK.payoff_profile(tb, S_T=[700.0], pricing_rate=0.05)
    assert p_rate.sleeve_rate_source == "pricing_rate"
    assert_close(p_rate.sleeve_rate, 0.05, rtol=1e-15)
    drag = MK.payoff_profile(dataclasses.replace(tb, expense_rate=0.0075), S_T=[700.0],
                             pricing_rate=0.042)
    assert_close(drag.expense_rate, 0.0075, rtol=1e-15)
    assert_close(drag.sleeve_T, O.sleeve(TB["reference"], TB["multiplier"], T_B, 0.042, 0.0075),
                 rtol=1e-14)
    assert drag.sleeve_T < MK.payoff_profile(tb, S_T=[700.0], pricing_rate=0.042).sleeve_T


def test_missing_sleeve_rate_raises(tb):
    with pytest.raises(ValueError, match="pricing_rate"):
        MK.payoff_profile(tb, S_T=[700.0])


@pytest.mark.parametrize("bad", [math.nan, math.inf, True, "0.04"])
def test_invalid_pricing_rate_raises_even_when_unused(tb, bad):
    with pytest.raises(ValueError, match="pricing_rate"):
        MK.payoff_profile(dataclasses.replace(tb, sleeve_rate=0.0), S_T=[700.0],
                          pricing_rate=bad)


# --------------------------------------------------------------------------------------------- #
# input policy and shapes
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("bad, match", [
    ([700.0, math.inf], "S_T"), ([-1.0, 700.0], "S_T"), ([[700.0, 800.0]], "S_T"),
    ([], "S_T"), (["700"], "S_T"), (None, "S_T"), ([True, False], "S_T"),
])
def test_invalid_S_T_raises(tb, bad, match):
    with pytest.raises(ValueError, match=match):
        MK.payoff_profile(tb, S_T=bad, pricing_rate=0.042)


def test_nan_S_T_propagates_cell_by_cell_and_scalar_gives_one_point(tb):
    prof = MK.payoff_profile(tb, S_T=[700.0, math.nan, 0.0], pricing_rate=0.042)
    assert prof.nav_T.shape == (3,)
    assert math.isnan(prof.nav_T[1]) and math.isnan(prof.fund_return[1])
    assert math.isfinite(prof.nav_T[0]) and math.isfinite(prof.nav_T[2])
    # S_T = 0: every call 0, the long put pays K_a, the short put costs K_b
    want0 = TB["strikes"][1] - TB["strikes"][2] + O.sleeve(TB["reference"], TB["multiplier"],
                                                           T_B, 0.042)
    assert_close(prof.nav_T[2], want0, rtol=1e-14)
    one = MK.payoff_profile(tb, S_T=700.0, pricing_rate=0.042)
    assert one.S_T.shape == (1,) and one.nav_T.shape == (1,)
    assert_close(one.nav_T[0], prof.nav_T[0], rtol=1e-15)


def test_structure_type_is_checked():
    with pytest.raises(ValueError, match="structure"):
        MK.payoff_profile(P4.ticket_a_mock(), S_T=[700.0], pricing_rate=0.042)


# --------------------------------------------------------------------------------------------- #
# the result type
# --------------------------------------------------------------------------------------------- #
def test_payoff_profile_labels_units_and_immutability(tb):
    """Mixed labels (contract §0.5): nav_T / fund_return / plateaus / bounds ("Q-model-free",
    "traded"); sleeve_T ("traded",); input grids get units only. No P label. Arrays are read-only
    copies, mappings read-only, the dataclass frozen and eq=False."""
    S_T = np.array([600.0, 700.0, 900.0])
    prof = MK.payoff_profile(tb, S_T=S_T, pricing_rate=0.042)
    assert prof.measures["nav_T"] == ("Q-model-free", "traded")
    assert prof.measures["fund_return"] == ("Q-model-free", "traded")
    assert prof.measures["plateaus"] == ("Q-model-free", "traded")
    assert prof.measures["bounds"] == ("Q-model-free", "traded")
    assert prof.measures["sleeve_T"] == ("traded",)
    assert not hasattr(prof, "measure")
    names = {f.name for f in dataclasses.fields(prof)}
    assert set(prof.measures) <= names
    assert not any(lab.startswith("P") for labs in prof.measures.values() for lab in labs)
    for f in ("S_T", "spot_return", "nav_T", "fund_return", "sleeve_T", "sleeve_rate",
              "expense_rate", "T_term", "plateaus", "kinks", "bounds"):
        assert f in prof.units, f
    for k in prof.plateaus:
        assert f"plateaus.{k}" in prof.units
    assert_close(prof.kinks, (7.39, 665.25, 739.17, 865.49), rtol=1e-15)   # K_d, K_b, K_a, K_c
    assert_close(prof.spot_return, S_T / TB["reference"] - 1.0, rtol=1e-15)
    assert "DO-04" in prof.note and "Q-model-free" in prof.note
    S_T[0] = 1.0                                            # the result holds its own copy
    assert prof.S_T[0] == pytest.approx(600.0, rel=1e-15)
    for f in ("S_T", "spot_return", "nav_T", "fund_return", "kinks"):
        arr = getattr(prof, f)
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 0.0
    with pytest.raises(TypeError):
        prof.plateaus["upside"] = 0.0                       # type: ignore[index]
    with pytest.raises(dataclasses.FrozenInstanceError):
        prof.sleeve_T = 0.0                                 # type: ignore[misc]
    other = MK.payoff_profile(tb, S_T=S_T, pricing_rate=0.042)
    assert (prof == other) is False and prof == prof        # eq=False: identity only
    for k in ("sleeve_T", "sleeve_rate", "expense_rate", "T_term"):
        assert type(getattr(prof, k)) is float
    assert all(type(v) is float for v in prof.plateaus.values())
