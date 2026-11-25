"""``roll.solve_plug`` with a ``LadderPricer``: the plug solve off a quote ladder, the QL6 range
guard, the blotter and the labels (Phase 6 contract §10.2, §10.3, §10.4 G11, G12, G13 blotter,
"extrapolation and bracket", "Book path and labels").

The plug solve itself is Phase 4's (unchanged for engines). With a pricer that exposes
``strike_range`` (K_min, K_max) the solve never extrapolates (QL6): the bracket [b0 L, b1 L] and the
buffer strikes must lie inside the range (ValueError naming ``bracket`` / the role, raised before
any pricing), the bracket expansion stops at K_max and g(K_max) < 0 is ``PlugExistenceError``
case "d" with the reason "plug above the highest quoted strike (no extrapolation)".

Goldens (in-test ``dlab.tests._p6_oracle.greeks_ladder``: own PCHIP, parity puts, forward-intrinsic
deep leg, brentq plug at xtol 1e-12; never the code under test):
* G11 5% ladder: fixed 751.8903437642 (FI 729.4889822720), plug 862.3117038434, cap 15.6875290246%
  (exact skew plug 862.2231188135, cap 15.6756444784%: ladder +1.1885 bp); 2.5% ladder plug
  862.2352324158 (+0.1625 bp); |dcap| <= 1e-8 vs the oracle;
* G12 T4 recovery: K* 857.187 (a node, 1.15 L) with m* 0.9874110424 and K* 872.0946 (between
  nodes) with m* 0.9915684668 are recovered with |K - K*| <= 2 xtol;
* G13 blotter (S7): cap-leg IV 0.149916285976, put legs 0.1626576 / 0.171929325378 (rtol 1e-9),
  deep iv None ("deep_leg_suppressed"); inception identity package = m ref to 1e-8 ref;
* labels: RollResult / blotter "Q-model:quote_ladder_sticky_strike" at the quote state and after
  ``with_market`` (QL5).

Sources: Phase 6 interface contract §10.2 (QL6), §10.3, §10.4, QL5; Phase 4 contract §6 (steps
1-11), S6, S7; SPEC_DEFINED_OUTCOME_STRUCTURES §3.3, §5.2, §6.1; catalog DO.C08, DO.C14; ERRATA
DO-06, DO-12, DO-14, DO-26.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.structures import _schema as SC
from dlab.structures import fixtures as FX
from dlab.structures.ladder import LadderPricer, QuoteLadder
from dlab.structures.roll import solve_plug
from dlab.tests._helpers import assert_close
from dlab.tests._p6_oracle import greeks_ladder as O

M = O.MOCK
S0, R, Q, T, L = M["spot"], M["r"], M["q"], M["T"], M["level"]
MKT = dict(spot=S0, r=R, q=Q, T=T)
LABEL = "Q-model:quote_ladder_sticky_strike"
MODEL_ID = "quote_ladder:pchip:sticky_strike"
BRACKET = (1.01, 1.50)


def pricer(lo=0.70, hi=1.50, step=0.05, **kw):
    K, C = O.ladder_nodes(lo, hi, step)
    return LadderPricer(ladder=QuoteLadder(strikes=K, calls=C, **MKT, **kw))


def terms(**changes):
    return dataclasses.replace(FX.ticket_a_terms(term_years=1.0), **changes)


class Spy:
    """A PackagePricer that records every pricing call of the wrapped LadderPricer."""

    def __init__(self, inner):
        self._inner = inner
        self.calls = []

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def price(self, K, right, *, role=None):
        self.calls.append(("price", K, right, role))
        return self._inner.price(K, right, role=role)

    def leg_sigma(self, K, *, role=None):
        self.calls.append(("leg_sigma", K, role))
        return self._inner.leg_sigma(K, role=role)

    def pricer_spec(self):
        return self._inner.pricer_spec()

    def with_market(self, **kw):
        return Spy(self._inner.with_market(**kw))

    # PackagePricer data attributes (the protocol check reads them as attributes)
    name = property(lambda s: s._inner.name)
    kind = property(lambda s: s._inner.kind)
    spot = property(lambda s: s._inner.spot)
    r = property(lambda s: s._inner.r)
    q = property(lambda s: s._inner.q)
    T = property(lambda s: s._inner.T)
    measure = property(lambda s: s._inner.measure)
    model_id = property(lambda s: s._inner.model_id)
    vega_kind = property(lambda s: s._inner.vega_kind)
    vol_basis = property(lambda s: s._inner.vol_basis)
    has_marks = property(lambda s: s._inner.has_marks)
    deep_leg_tol = property(lambda s: s._inner.deep_leg_tol)
    strike_range = property(lambda s: s._inner.strike_range)


# --------------------------------------------------------------------------------------------- #
# G11 plug and G12 recovery
# --------------------------------------------------------------------------------------------- #
@pytest.mark.parametrize("step, key", [(0.05, "plug"), (0.025, "plug_2p5")])
def test_g11_plug_off_the_ladder(step, key):
    K, C = O.ladder_nodes(0.70, 1.50, step)
    want = O.ladder_plug(K, C, bracket=BRACKET)
    g11 = O.GOLDENS["G11"].values
    assert_close(want["plug"], g11[key], rtol=1e-12)
    roll = solve_plug(terms(), pricer(step=step), bracket=BRACKET)
    assert abs(roll.cap_vs_level - want["cap"]) <= 1e-8
    assert abs(roll.cap_vs_reference - want["cap"]) <= 1e-8               # ref = L on the mock
    assert_close(roll.fixed_cost, want["fixed"], rtol=1e-12)
    prices = roll.diagnostics["fixed_legs"]["prices"]
    assert_close(prices, (want["FI"], want["P_a"], want["P_b"]), rtol=1e-12)
    assert_close(roll.budget, want["budget"], rtol=1e-15)
    exact = O.exact_skew_plug()
    dcap_bp = (roll.cap_vs_level - exact["cap"]) / SC.BP
    assert_close(dcap_bp, (want["cap"] - exact["cap"]) / SC.BP, atol=1e-4)
    if step == 0.05:
        assert_close(want["fixed"], g11["fixed"], rtol=1e-12)
        assert_close(want["FI"], g11["FI"], rtol=1e-12)
        assert_close(dcap_bp, g11["dcap_bp"], atol=1e-4)                   # +1.1885 bp
    else:
        assert_close(dcap_bp, g11["dcap_bp_2p5"], atol=1e-4)               # +0.1625 bp


@pytest.mark.parametrize("key", ["node_1.15L", "between_1.17L"])
def test_g12_t4_recovery_of_a_planted_plug(key):
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    K_star = O.GOLDENS["G12"].values[key]["K_star"]
    plant = O.ladder_plant(K, C, K_star, bracket=BRACKET)
    assert_close(plant["m_star"], O.GOLDENS["G12"].values[key]["m_star"], rtol=1e-11)
    xtol = 1e-6
    roll = solve_plug(terms(multiplier=plant["m_star"]), pricer(), bracket=BRACKET, xtol=xtol)
    assert abs(roll.plug_strike - K_star) <= 2.0 * xtol


# --------------------------------------------------------------------------------------------- #
# labels, blotter and diagnostics
# --------------------------------------------------------------------------------------------- #
def test_g13_blotter_and_inception_identity():
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    roll = solve_plug(terms(), pricer(), bracket=BRACKET)
    rows = {row.role: row for row in roll.blotter}
    g13 = O.GOLDENS["G13"].values["blotter"]
    want_cap = O.ladder_sigma(K, C, roll.plug_strike)
    assert_close(rows["cap"].iv, want_cap, rtol=1e-9)
    assert_close(want_cap, g13["cap_iv"], rtol=1e-6)        # at the oracle plug (xtol 1e-12)
    for role, gk in (("buffer_start", "put_iv_a"), ("buffer_end", "put_iv_b")):
        want = O.ladder_sigma(K, C, rows[role].strike, right="put")
        assert_close(rows[role].iv, want, rtol=1e-9, label=role)
        assert_close(want, g13[gk], rtol=1e-11)
    deep = rows["deep"]
    assert deep.iv is None and deep.iv_code == SC.IV_CODE_DEEP_SUPPRESSED
    assert deep.iv_engine_code and deep.iv_engine_code != SC.IV_CODE_DEEP_SUPPRESSED
    assert_close(deep.price, O.GOLDENS["G18"].values["FI"], rtol=1e-12)
    ref = float(terms().reference)
    assert abs(roll.package_value - M["multiplier"] * ref) <= 1e-8 * ref
    for row in roll.blotter:
        assert row.measure == LABEL and row.model_id == MODEL_ID


@pytest.mark.parametrize("moved", [False, True])
def test_roll_result_labels_and_ladder_diagnostics(moved):
    p = pricer()
    if moved:
        p = p.with_market(spot=1.02 * S0)
    roll = solve_plug(terms(), p, bracket=BRACKET)
    assert roll.measure == LABEL and roll.model_id == MODEL_ID
    assert roll.vega_kind == "sigma" and roll.vol_basis == "bs_iv"
    assert roll.pricer_kind == "quotes"
    d = roll.diagnostics
    assert_close(d["strike_range"], (0.7 * L, 1.5 * L), rtol=1e-15)
    lad = d["ladder"]
    assert lad["name"] == "quote_ladder" and lad["ladder_size"] == 17
    assert_close(lad["range"], (0.7 * L, 1.5 * L), rtol=1e-15)
    assert lad["interp_check"]["passed"] is True
    assert lad["quote_state"] is (not moved)
    assert lad["bounds_exceed_tolerance"] is True
    S1 = 1.02 * S0 if moved else S0
    K, C = O.ladder_nodes(0.70, 1.50, 0.05)
    assert_close(lad["deep_put_bounds"], O.deep_put_bounds(K, C, 0.01 * L), rtol=1e-12,
                 atol=1e-300)
    assert d["deep_leg"]["reference"] == "forward_intrinsic"
    assert d["monotonicity_check"]["method"] == f"grid-{SC.MONOTONICITY_POINTS}"  # has_marks
    rng = d["monotonicity_check"]["ranges"][0]
    assert 0.7 * L <= rng[0] and rng[1] <= 1.5 * L                     # S6 grid in range
    if moved:                       # sticky strike: the plug moves with BS at the frozen sigma_L
        sig = {k: O.ladder_sigma(K, C, k) for k in (L, 0.9 * L)}
        fi = S1 * math.exp(-Q * T) - 0.01 * L * math.exp(-R * T)
        fixed = (fi + O.bs(S1, L, T, R, sig[L], Q, "put")
                 - O.bs(S1, 0.9 * L, T, R, sig[0.9 * L], Q, "put"))
        assert_close(roll.fixed_cost, fixed, rtol=1e-9)


def test_engines_without_a_strike_range_are_unchanged():
    roll = solve_plug(terms(), FX.mock_pricers()["bs_skew"])          # default bracket (1.01, 3)
    assert "ladder" not in roll.diagnostics and "strike_range" not in roll.diagnostics
    exact = O.exact_skew_plug()
    assert abs(roll.plug_strike - exact["plug"]) <= 2e-6
    assert roll.measure == "Q"


# --------------------------------------------------------------------------------------------- #
# QL6: the range guard, before any pricing
# --------------------------------------------------------------------------------------------- #
def test_default_bracket_on_a_1p5_l_ladder_raises_before_any_pricing():
    spy = Spy(pricer())
    with pytest.raises(ValueError) as ei:
        solve_plug(terms(), spy)                                        # (1.01, 3.0) x L
    msg = str(ei.value)
    assert "bracket" in msg and f"{0.7 * L:.10g}" in msg and f"{1.5 * L:.10g}" in msg
    assert spy.calls == []
    with pytest.raises(ValueError, match="bracket"):
        solve_plug(terms(), spy, bracket=(1.01, 1.6))
    assert spy.calls == []
    roll = solve_plug(terms(), spy, bracket=BRACKET)                    # in range: solves
    assert spy.calls and roll.measure == LABEL


def test_buffer_strikes_outside_the_range_raise_naming_the_role():
    spy = Spy(pricer(lo=0.95))                                          # K_b = 0.90 L < K_min
    with pytest.raises(ValueError, match="buffer_end"):
        solve_plug(terms(), spy, bracket=BRACKET)
    assert spy.calls == []
    spy = Spy(pricer(lo=1.05, hi=1.50))                                 # K_a = L < K_min too
    with pytest.raises(ValueError, match="buffer_start"):
        solve_plug(terms(), spy, bracket=(1.06, 1.5))
    assert spy.calls == []


@pytest.mark.parametrize("bracket", [(1.01, 1.10), (1.01, 1.05)])
def test_plug_above_the_highest_quoted_strike_is_case_d(bracket):
    """A 0.7-1.1 L ladder: the plug (about 1.157 L) lies above K_max. The bracket expansion stops
    at K_max (from (1.01, 1.05) it doubles to 2.1 L, capped at 1.1 L) and g(K_max) < 0 raises
    case "d" with threshold g(K_max)."""
    K, C = O.ladder_nodes(0.70, 1.10, 0.05)
    p = LadderPricer(ladder=QuoteLadder(strikes=K, calls=C, **MKT))
    with pytest.raises(SC.PlugExistenceError) as ei:
        solve_plug(terms(), p, bracket=bracket)
    e = ei.value
    assert e.case == "d"
    fx = O.ladder_fixed(K, C)
    g_kmax = fx["fixed"] - float(O.Pchip(K, C)(K[-1])) - fx["budget"]
    assert g_kmax < 0.0
    assert_close(e.threshold, g_kmax, rtol=1e-9)
    assert_close(e.c_star, fx["fixed"] - fx["budget"], rtol=1e-12)
    assert e.detail["reason"] == "plug above the highest quoted strike (no extrapolation)"
    assert_close(e.detail["K_max"], K[-1], rtol=1e-15)
    assert_close(e.detail["hi"], K[-1], rtol=1e-15)


def test_greeks_opt_in_through_the_book_path():
    roll = solve_plug(terms(), pricer(), bracket=BRACKET, greeks=True, order=2)
    g = roll.greeks
    assert g is not None and g.vega_kind == "sigma" and g.vanna is not None
    assert roll.dollar_greeks is not None and "delta_dollars" in roll.dollar_greeks
    assert roll.measure == LABEL
    assert np.isfinite(g.delta) and np.isfinite(g.gamma) and np.isfinite(g.vega)
