"""Invariant battery items 6, 7 and 9 for the daily mark (Phase 4 interface contract §7, §10).

* Item 6 (T0, ``test_invariant_06_inception_identity_every_pricer``): marking a solved roll at its
  trade date with the same pricer reproduces package = m ref and NAV per reference share = ref to
  1e-8 ref, for every T1 pricer and the Ticket-B D6 mock at spot 739.17 (spot != ref; S1).
* Item 7 (T1, ``test_invariant_07_mark_to_payoff_as_t_to_zero``; corrected per ERRATA DO-07):
  at T = 1e-9 and spots at least 1% from every strike, |package - sum side payoff| <= 1e-6
  absolute per share (SPEC §9 item 7's own bound; measured <= 3.6e-8, a 28x margin); at T = 1e-13
  (the engine's T <= 1e-12 branch, ERRATA DO-23) the mark equals the payoff to 1e-12 S (a limit
  test, not convergence). Never at a spot equal to a strike (errors about 1.5e-3 at T 1e-9).
* Item 9 (``test_invariant_09_greeks_sanity_and_dollarization``): deep-leg vega |.| < 1e-8 S
  (measured 9.5e-14); package delta 0.546303 in (0.3, 0.8) and equal to the oracle per-leg sum
  +0.988269 - 0.390106 + 0.188702 - 0.240562 (atol 1e-9; ERRATA DO-05); dollar Greeks equal the
  hand arithmetic on the oracle Greeks (rtol 1e-12); the flat-16% variant +0.988269 / -0.389438 /
  +0.174822 / -0.248284, total 0.525369 (DO-05 clarification).
Goldens: ``dlab.tests._p4_oracle`` (runtime and its INCEPTION_GREEKS constants); the roll's plug
is input construction (item 6 asserts an identity, not a value).

Sources: Phase 4 interface contract §7 (items 6, 7, 9), §10, §0.3 S1, S8; SPEC §6.2, §9 items 6,
7, 9; catalog DO.C09, DO.C10; ERRATA DO-05, DO-07, DO-12, DO-22, DO-23.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from dlab.structures import fixtures as FX
from dlab.structures import mark as MK
from dlab.structures import roll as RL
from dlab.structures._schema import BUDGET_RTOL
from dlab.tests import _p4_oracle as O
from dlab.tests import _p4_structures as P4
from dlab.tests._helpers import assert_close

S0, R, Q, T1 = O.MOCK["spot"], O.MOCK["r"], O.MOCK["q"], O.MOCK["T"]
SK = O.MOCK["skew"]
TB = O.TICKET_B
ENGINES = ("bs_flat", "crr801", "lr801", "fdm301", "bs_skew", "merton", "heston")


# --------------------------------------------------------------------------------------------- #
# item 6: inception identity
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
@pytest.mark.parametrize("name", ENGINES + ("ticket_b_d6_739.17",))
def test_invariant_06_inception_identity_every_pricer(name):
    """r = solve_plug(terms, pricer); mark_structure(r.structure, r.pricer, valuation = trade
    date, t_elapsed = 0): |package - m ref| <= 1e-8 ref and |NAV - ref| <= 1e-8 ref (the sleeve
    at t = 0 is (1 - m) ref), including spot != ref (Ticket-B D6 mock at spot 739.17, ref
    734.53)."""
    if name.startswith("ticket_b_d6"):
        terms = P4.ticket_b_terms()
        pricer = P4.ticket_b_d6_pricer(739.17)
    else:
        terms, pricer = P4.ticket_a_mock(), P4.t1_pricers()[name]
    r = RL.solve_plug(terms, pricer)
    res = MK.mark_structure(r.structure, r.pricer, valuation=r.structure.trade_date,
                            t_elapsed=0.0)
    ref, m = terms.reference, terms.multiplier
    tol = BUDGET_RTOL * ref
    assert abs(res.package_value_share - m * ref) <= tol
    assert abs(res.fund_nav_per_ref_share - ref) <= tol
    assert_close(res.sleeve_per_share, (1.0 - m) * ref, rtol=1e-14)
    assert_close(res.t_elapsed, 0.0, atol=1e-300)
    assert_close(res.T_years, terms.term()[0], rtol=1e-15)
    assert res.as_of == terms.trade_instant and res.valuation == terms.trade_instant
    assert res.deep_leg_ok is True
    # the Book path of the roll and of the mark price the same legs at the same instant
    assert_close(res.package_value_share, r.package_value, rtol=1e-14)
    assert_close(res.fund_nav_usd, ref * terms.contracts * O.CONTRACT_MULTIPLIER,
                 rtol=BUDGET_RTOL)
    if name.startswith("ticket_b_d6"):
        assert res.spot != pytest.approx(ref, rel=1e-6)          # S1: spot is not the reference
    print(f"\n{name}: |package - m ref| {abs(res.package_value_share - m * ref):.2e}, "
          f"|NAV - ref| {abs(res.fund_nav_per_ref_share - ref):.2e} (tol {tol:.2e})")


# --------------------------------------------------------------------------------------------- #
# item 7: mark -> payoff as T -> 0 (ERRATA DO-07, DO-23)
# --------------------------------------------------------------------------------------------- #
@pytest.mark.invariant
def test_invariant_07_mark_to_payoff_as_t_to_zero():
    """Ticket-B legs, BS skew (.155, .55, .09) with F frozen at the F5 forward, on a term-years copy
    of the structure with t_elapsed = T_term - T so the clock is consistent. Away from strikes
    the residual is carry ((S q + sum K r) T), so the forward does not matter for the bound."""
    tb = P4.ticket_b()
    T_term = tb.term()[0]
    tby = dataclasses.replace(tb, term_years=T_term)
    marks = FX.f5_skew(307 / 365)
    from dlab.structures.pricing import BSMarksPricer

    spots = (600.0, 650.0, 700.0, 800.0, 900.0)
    for S in spots:                                     # >= 1% from every strike
        assert min(abs(S - k) / k for k in TB["strikes"]) >= 0.01
    payoff = {S: O.nav_T(S, TB["strikes"], TB["rights"], TB["sides"], 0.0) for S in spots}
    res9 = []
    for S in spots:
        p = BSMarksPricer(spot=S, r=0.042, q=0.0118, T=1e-9, marks=marks, name="t_to_zero")
        res = MK.mark_structure(tby, p, t_elapsed=T_term - 1e-9)
        assert res.clock == "term_years"
        resid = res.package_value_share - payoff[S]
        res9.append(resid)
        assert abs(resid) <= 1e-6, (S, resid)
        # the residual is carry, of order (S q + sum K r) T
        carry = (S * 0.0118 + sum(TB["strikes"]) * 0.042) * 1e-9
        assert abs(resid) <= 10.0 * carry, (S, resid, carry)
    print(f"\nT = 1e-9 residuals {['%.3e' % x for x in res9]} (bound 1e-6; DO-07 measured "
          "-9.87e-9 / -1.05e-8 / -3.07e-8 / -9.13e-9 / -3.60e-8)")
    for S in spots:                                     # T <= 1e-12: the intrinsic branch
        p = BSMarksPricer(spot=S, r=0.042, q=0.0118, T=1e-13, marks=marks, name="t_to_zero")
        res = MK.mark_structure(tby, p, t_elapsed=T_term - 1e-13)
        assert_close(res.package_value_share, payoff[S], atol=1e-12 * S)


# --------------------------------------------------------------------------------------------- #
# item 9: Greeks sanity and dollarization
# --------------------------------------------------------------------------------------------- #
def _oracle_leg_greeks(structure, sigmas):
    K = structure.strikes.tolist()
    return O.package_greeks(S0, K, structure.rights.tolist(), structure.sides.tolist(), T1, R, Q,
                            sigmas)


@pytest.mark.invariant
def test_invariant_09_greeks_sanity_and_dollarization():
    """Mock inception (mock skew solve; greeks=True): deep-leg vega |.| < 1e-8 S; package delta in
    (0.3, 0.8) = the oracle per-leg sum (atol 1e-9); per-leg side x delta vs the oracle (1e-9) and
    the printed DO-05 values (1e-6: the plug carries xtol 1e-6); dollar Greeks = the hand
    arithmetic on the oracle Greeks with Ticket-A contracts (N = 1,599,700; rtol 1e-12), including
    cash gamma under ConventionSet(gamma="cash_1pct"). Then the flat-16% variant (DO-05
    clarification)."""
    from dlab.greeks.units import ConventionSet

    terms = P4.ticket_a_mock()
    N = terms.contracts * O.CONTRACT_MULTIPLIER
    pricers = P4.t1_pricers()
    for name in ("bs_skew", "bs_flat"):
        r = RL.solve_plug(terms, pricers[name])
        st = r.structure
        res = MK.mark_structure(st, r.pricer, valuation=st.trade_date, greeks=True)
        if name == "bs_skew":
            sig = [O.skew(k, SK["atm"], SK["slope"], SK["floor"], O.MOCK_F0)
                   for k in st.strikes.tolist()]
        else:
            sig = [O.MOCK["flat_sigma"]] * 4
        og = _oracle_leg_greeks(st, sig)
        legs = res.diagnostics["leg_greeks"]
        sides = st.sides.tolist()
        # deep-leg vega ~ 0 (the deep leg's value is carry-driven)
        assert abs(legs["vega"][0]) < 1e-8 * S0
        assert_close(legs["vega"][0], og["legs"][0]["vega"], atol=1e-12)
        # package delta: band and oracle sum; per-leg side x delta
        d = res.greeks.delta
        assert 0.3 < d < 0.8
        assert_close(d, og["delta"], atol=1e-9)
        signed = [s * x for s, x in zip(sides, legs["delta"])]
        want = [s * g["delta"] for s, g in zip(sides, og["legs"])]
        assert_close(signed, want, atol=1e-9)
        assert_close(math.fsum(signed), d, atol=1e-12)
        assert_close(signed, O.INCEPTION_GREEKS[name]["leg_deltas"], atol=1e-6)
        assert_close(d, O.INCEPTION_GREEKS[name]["delta"], atol=1e-6)
        printed = {"bs_skew": ("+0.988269", "-0.390106", "+0.188702", "-0.240562", "0.546303"),
                   "bs_flat": ("+0.988269", "-0.389438", "+0.174822", "-0.248284", "0.525369")}
        assert tuple(f"{x:+.6f}" for x in signed) + (f"{d:.6f}",) == printed[name]
        # every raw Greek vs the oracle (per share)
        for f in ("gamma", "vega", "theta", "rho", "epsilon"):
            assert_close(getattr(res.greeks, f), og[f], rtol=1e-9, label=f"{name} {f}")
        # dollarization = the hand arithmetic on the oracle Greeks (ERRATA DO-22 keys)
        dg = res.dollar_greeks
        assert_close(dg["delta_dollars"], og["delta"] * S0 * N, rtol=1e-12)
        assert_close(dg["gamma_pnl_1pct"], 0.5 * og["gamma"] * (0.01 * S0) ** 2 * N, rtol=1e-12)
        assert_close(dg["vega"], og["vega"] * 0.01 * N, rtol=1e-12)
        assert_close(dg["theta"], og["theta"] / 365.0 * N, rtol=1e-12)
        assert_close(dg["rho"], og["rho"] * 0.01 * N, rtol=1e-12)
        assert_close(dg["epsilon"], og["epsilon"] * 0.01 * N, rtol=1e-12)
        assert_close(dg["rho_b"], og["rho_b"] * 0.01 * N, rtol=1e-12)
        assert not any(k.startswith("gamma_usd") for k in dg)
        if name == "bs_skew":                       # the contract's printed numbers (rtol 1e-7)
            assert_close(dg["delta_dollars"], 651_402_961.54, rtol=1e-7)
            assert_close(dg["gamma_pnl_1pct"], -77_009.807, rtol=1e-7)
            assert_close(dg["vega"], -2_362_517.34, rtol=1e-7)
            assert_close(dg["theta"], 132_020.89, rtol=1e-7)
            rc = MK.mark_structure(st, r.pricer, valuation=st.trade_date, greeks=True,
                                   conventions=ConventionSet(gamma="cash_1pct"))
            assert_close(rc.dollar_greeks["cash_gamma_1pct"], og["gamma"] * S0 ** 2 * 0.01 * N,
                         rtol=1e-12)
            assert_close(rc.dollar_greeks["cash_gamma_1pct"], -15_401_961.35, rtol=1e-7)
            assert "gamma_pnl_1pct" not in rc.dollar_greeks
        assert_close(res.exposure.table("structure").raw_net["delta"], N * d, rtol=1e-12)
        print(f"\n{name}: legs {[f'{x:+.6f}' for x in signed]} total {d:.6f}; deep vega "
              f"{legs['vega'][0]:.2e}")


def test_leg_greeks_diagnostics_shape_and_absence():
    """``diagnostics["leg_greeks"]`` holds the unsigned per-leg raw Greeks per share in role order
    (GREEK_FIELDS computed by the engine, plus rho_b) with greeks=True, and is None otherwise."""
    tb, f5p = P4.ticket_b(), P4.f5_pricer()
    off = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION)
    assert off.diagnostics["leg_greeks"] is None
    assert off.greeks is None and off.dollar_greeks is None and off.exposure is None
    on = MK.mark_structure(tb, f5p, valuation=P4.F5_VALUATION, greeks=True)
    lg = on.diagnostics["leg_greeks"]
    for f in ("delta", "gamma", "vega", "theta", "rho", "epsilon", "rho_b"):
        assert len(lg[f]) == 4 and all(isinstance(x, float) for x in lg[f])
    sides = tb.sides.tolist()
    assert_close(math.fsum(s * x for s, x in zip(sides, lg["delta"])), on.greeks.delta,
                 rtol=1e-14)
    assert_close(math.fsum(s * x for s, x in zip(sides, lg["rho_b"])),
                 on.greeks.extras["rho_b"], rtol=1e-14)
    assert np.all(np.isfinite(lg["vega"]))
